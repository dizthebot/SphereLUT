"""Phase 2 Milestone M2 (Target): Hybrid-Corpus PTQ Warm-Start, 15-Step VRAM/KL Probe & Full e2e_group_ste QAT on Qwen3-14B 5x K(4).

Stages (`--stage ptq|probe|qat|export|all`):
  1. `ptq`: Fresh hybrid-corpus PTQ on `Qwen/Qwen3-14B` (`5x K(4)`, `2.5625 bpd`, `n_seqs=64, seq_slice=1024`,
     QuaRot static R_1 + block-FWHT MLP + Group-FP8 Block-LDLQ + Hessian Cayley R_2). Caches QuaRot-folded
     BF16 decoder projection weights to a single safetensors file for zero-RAM lazy mmap access during QAT.
  2. `probe`: Mandatory fail-closed 15-step `e2e_group_ste` VRAM (`<= 12.5 GiB`) & KL probe on Group 0..2
     (`cpu_embed_tokens=True`, `microbatch=1`, `grad_accum=4`, `seq_len=1024`, joint `q_norm`/`k_norm`,
     frozen `K(4)` codebook `0.0` drift). Probes `pv_group_layers=2` first and cleanly falls back to
     `pv_group_layers=1` if peak VRAM exceeds `12.5 GiB` or hits CUDA OOM, locking the winning group size
     into `results/v2_2/qwen3_14b_qat_probe.json`.
  3. `qat`: Full LDLQ-anchored Direct E2E Group-STE + Global FP8 P-Polish (`~2.36M` tokens, atomic per-group
     resume checkpointing, strict `0.0` K(4) codebook drift, `0.0` dense-vs-packed L0 parity, joint
     `q_norm`/`k_norm` polish). Saves packed checkpoint to `results/v2_2/ckpt_qwen3_14b_k4_5st_qat/`.
  4. `export`: Exports `results/v2_2/ckpt_qwen3_14b_k4_5st_qat/qwen3_14b_k4_5st_2.56b_qat.slm` (`--with-kvhist`),
     copies `tokenizer.json`, and writes `results/v2_2/qwen3_14b_k4_5st_qat_report.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from lattice_llm.anytime_guard import atomic_write_json, sha256_file  # noqa: E402
from lattice_llm.eval_harness import set_deterministic_env  # noqa: E402
from lattice_llm.qat_trainer import (  # noqa: E402
    PackedQATConfig,
    SparseTeacherShardStream,
    prune_misplaced_packed_attrs,
    run_packed_sparse_qat,
)
from lattice_llm.rotations import fold_quarot_rotations  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    PackedCodeGroupScaleLinear,
    load_packed_checkpoint,
    load_splits_readonly,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
    streamed_evaluate_perplexity,
    verify_packed_vs_dense_parity,
)
from scripts.build_instruct_holdout_and_corpus import (  # noqa: E402
    BASE_HOLDOUT_MANIFEST,
    EXPECTED_BASE_HOLDOUT_SHA256,
)
from scripts.v22_phase1_qwen3_parity_kg0 import (  # noqa: E402
    _resolve_local_snapshot,
    wait_and_verify_gpu_quiescence,
)

RESEARCH_CACHE = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache")
V22_RESULTS_DIR = REPO_ROOT / "results" / "v2_2"
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B"
DEFAULT_CORPUS_PT = RESEARCH_CACHE / "v2_2" / "qwen3_hybrid_corpus" / "qwen3_hybrid_corpus_4096x1024_s20261217.pt"
DEFAULT_TEACHER_DIR = RESEARCH_CACHE / "v22_qwen3_teacher" / "Qwen__Qwen3-14B_topk128"
DEFAULT_FOLDED_ST = RESEARCH_CACHE / "v2_2" / "folded" / "Qwen__Qwen3-14B_quarot_s20261217.safetensors"
DEFAULT_PTQ_CKPT = V22_RESULTS_DIR / "ckpt_qwen3_14b_k4_5st_hybrid_ptq"
DEFAULT_QAT_CKPT = V22_RESULTS_DIR / "ckpt_qwen3_14b_k4_5st_qat"
DEFAULT_SLM_NAME = "qwen3_14b_k4_5st_2.56b_qat.slm"
DEFAULT_RESUME_PT = RESEARCH_CACHE / "v2_2" / "qat_resume" / "qwen3_14b_k4_5st_qat_resume.pt"

SEED = 20261217
PTQ_SPEC: dict[str, Any] = {
    "kind": "sphere_mstage",
    "multishell": "K4-5st",
    "scale_granularity": "group128",
    "scale_bits": 8,
    "use_ldlq": True,
    "fp8_aware_ldlq": True,
    "damp": 2e-2,
    "beam": 8,
    "cd_iters": 2,
}


class _LazySafetensorsMap(dict[str, torch.Tensor]):
    """Zero-RAM mmap-backed dict wrapper over a safetensors file for `extract_rotated_fp16_weight`."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = Path(path)
        self._handle: Any = safe_open(str(self._path), framework="pt", device="cpu")
        self._keys: set[str] = set(self._handle.keys())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._keys

    def __getitem__(self, key: str) -> torch.Tensor:
        if key not in self._keys:
            raise KeyError(key)
        return cast(torch.Tensor, self._handle.get_tensor(key))

    def close(self) -> None:
        self._handle = None
        self._keys.clear()


def _read_rotation_tensors(ckpt_dir: Path) -> dict[str, torch.Tensor | None]:
    out: dict[str, torch.Tensor | None] = {
        "signs_r1": None,
        "signs_mlp": None,
        "cayley_r1": None,
        "cayley_r2": None,
    }
    with safe_open(str(ckpt_dir / "packed_weights.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in out:
            if k in keys:
                out[k] = f.get_tensor(k).clone()
    return out


def _make_bf16_skeleton(snap_dir: Path) -> nn.Module:
    """Create a near-zero-RAM (`< 50 MiB`) BF16 architecture skeleton with exact RoPE `inv_freq`."""
    cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    with torch.device("meta"):
        skel = AutoModelForCausalLM.from_config(cfg)

    for mod in skel.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            mod.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                mod.bias = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
        elif hasattr(mod, "weight") and isinstance(getattr(mod, "weight"), nn.Parameter) and mod.weight.is_meta:
            mod.weight = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)

    inner: Any = getattr(skel, "model", None) or getattr(skel, "transformer", None)
    if inner is not None and hasattr(inner, "rotary_emb"):
        rot_cls = type(inner.rotary_emb)
        inner.rotary_emb = rot_cls(config=cfg)

    for name, t in list(skel.named_parameters()) + list(skel.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"Skeleton tensor {name} remained on meta device")

    skel.eval()
    return cast(nn.Module, skel)


def _load_ckpt_lean(snap_dir: Path, ckpt_dir: Path, *, device: str = "cuda", cpu_embed: bool = True) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate empty Qwen3-14B skeleton (< 50 MiB RAM) and populate packed weights directly."""
    skeleton = _make_bf16_skeleton(snap_dir)
    q_model, manifest = load_packed_checkpoint(
        skeleton_model=skeleton,
        ckpt_dir=ckpt_dir,
        device=device,
    )
    del skeleton
    prune_misplaced_packed_attrs(q_model)
    gc.collect()
    if cpu_embed and device.startswith("cuda"):
        inner: Any = getattr(q_model, "model", None)
        if inner is not None and getattr(inner, "embed_tokens", None) is not None:
            inner.embed_tokens.to("cpu")
            torch.cuda.empty_cache()
    return q_model, manifest


def _packed_size_gib(q_model: nn.Module) -> dict[str, float]:
    packed_b = 0
    for mod in q_model.modules():
        if isinstance(mod, PackedCodeGroupScaleLinear):
            packed_b += mod.packed_vram_bytes(include_train_scales=False)
    embed: Any = getattr(getattr(q_model, "model", None), "embed_tokens", None)
    lmh: Any = getattr(q_model, "lm_head", None)
    emb_b = int(embed.weight.numel()) * 2 if embed is not None else 0
    lmh_b = int(lmh.weight.numel()) * 2 if lmh is not None else 0
    if embed is not None and lmh is not None and embed.weight.data_ptr() == lmh.weight.data_ptr():
        lmh_b = 0
    return {
        "packed_body_gib": round(packed_b / (1024**3), 4),
        "packed_total_gib": round((packed_b + emb_b + lmh_b) / (1024**3), 4),
    }


def run_hybrid_ptq(
    *,
    model_id: str,
    corpus_pt: Path,
    folded_st_path: Path,
    ptq_ckpt_dir: Path,
    n_seqs: int = 64,
    seq_slice: int = 1024,
    wait_gpu_timeout: float = 1800.0,
    force: bool = False,
) -> dict[str, Any]:
    """Fresh hybrid-corpus Block-LDLQ PTQ warm-start + cached QuaRot-folded BF16 safetensors."""
    report_path = V22_RESULTS_DIR / "qwen3_14b_hybrid_ptq_report.json"
    if (
        not force
        and (ptq_ckpt_dir / "manifest.json").exists()
        and folded_st_path.exists()
        and report_path.exists()
    ):
        print(f"[m2-14b:ptq] Reusing verified hybrid-corpus PTQ checkpoint at {ptq_ckpt_dir}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="m2-14b-ptq")
    set_deterministic_env(SEED, strict_ref=True)
    snap_dir = _resolve_local_snapshot(model_id)
    model_rev = snap_dir.name

    blob = torch.load(corpus_pt, map_location="cpu", weights_only=False)
    cal_tokens = cast(torch.Tensor, blob["train_tokens"])[:n_seqs, :seq_slice].to(torch.long).contiguous()
    probe_tokens = cast(torch.Tensor, blob["val_tokens"])[:4, :64].to(torch.long).contiguous()
    del blob

    t0 = time.perf_counter()
    print(f"[m2-14b:ptq] Loading {model_id} BF16 (rev={model_rev}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap_dir),
        dtype=torch.bfloat16,
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()

    print(f"[m2-14b:ptq] Running QuaRot static R_1 + block-FWHT MLP folding (seed={SEED}) ...", flush=True)
    fold_info = fold_quarot_rotations(model, seed=SEED, register_hooks=False)
    signs_r1 = fold_info.get("signs_r1")
    signs_mlp = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp, torch.Tensor)

    # Save QuaRot-folded decoder linear weights to mmap-friendly safetensors (0 RAM during QAT!)
    if force or not folded_st_path.exists():
        t_sv = time.perf_counter()
        folded_st_path.parent.mkdir(parents=True, exist_ok=True)
        proj_tensors: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if ".layers." in k and k.endswith("_proj.weight"):
                proj_tensors[k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        tmp_st = folded_st_path.with_suffix(".safetensors.tmp")
        save_file(proj_tensors, str(tmp_st))
        os.replace(tmp_st, folded_st_path)
        del proj_tensors
        print(
            f"[m2-14b:ptq] Saved {folded_st_path.name} ({folded_st_path.stat().st_size / (1024**3):.2f} GiB) "
            f"in {time.perf_counter() - t_sv:.1f}s",
            flush=True,
        )

    print(
        f"[m2-14b:ptq] Running hybrid-corpus Streamed Block-LDLQ (K4-5st, n_seqs={n_seqs}, seq_slice={seq_slice}) ...",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded_cpu_model=model,
        cal_tokens=cal_tokens,
        spec=PTQ_SPEC,
        signs_mlp=signs_mlp,
        device="cuda",
        n_seqs=n_seqs,
        seq_slice=seq_slice,
        fp8_ste=True,
        keep_packed_on_gpu=False,
        train_codebook=False,
        train_gammas=True,
        use_cayley_r2=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    cayley_r2 = cast(torch.Tensor | None, getattr(q_model, "_lattice_cayley_r2", None))
    ptq_ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=ptq_ckpt_dir,
        model_id=model_id,
        model_rev=model_rev,
        run_id="qwen3_14b_k4_5st_hybrid_ptq",
        spec=PTQ_SPEC,
        signs_r1=signs_r1 if isinstance(signs_r1, torch.Tensor) else None,
        signs_mlp=signs_mlp,
        probe_tokens=probe_tokens,
        metrics={"stage": "m2_hybrid_ptq", "ptq_meta": q_meta},
        cayley_r2=cayley_r2,
        device="cpu",
    )
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "schema_version": "spherelut_v2_2_qwen3_14b_hybrid_ptq_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_rev": model_rev,
        "cal_n_seqs": n_seqs,
        "cal_seq_slice": seq_slice,
        "ptq_ckpt_dir": str(ptq_ckpt_dir),
        "folded_safetensors_path": str(folded_st_path),
        "manifest_sha256": sha256_file(ptq_ckpt_dir / "manifest.json"),
        "bpd_eff": manifest["bpd_eff"],
        "ptq_meta": q_meta,
        "quiescence_preflight": quiescence,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(report_path, rep)
    print(
        f"[m2-14b:ptq] DONE in {rep['wall_s']:.1f}s | peak_vram={q_meta['peak_vram_gib']:.3f} GiB",
        flush=True,
    )
    return rep


def run_vram_kl_probe(
    *,
    model_id: str,
    ptq_ckpt_dir: Path,
    folded_st_path: Path,
    teacher_dir: Path,
    max_vram_gib: float = 12.5,
    wait_gpu_timeout: float = 1800.0,
    force: bool = False,
) -> dict[str, Any]:
    """Mandatory fail-closed 15-step VRAM & KL probe (`pv_group_layers=2` -> fallback `1` if > 12.5 GiB)."""
    probe_report_path = V22_RESULTS_DIR / "qwen3_14b_qat_probe.json"
    if not force and probe_report_path.exists():
        prev = json.loads(probe_report_path.read_text(encoding="utf-8"))
        if prev.get("passed") is True and float(prev.get("peak_vram_gib", 99.0)) <= max_vram_gib:
            print(
                f"[m2-14b:probe] Reusing PASS probe (pv_group_layers={prev['selected_pv_group_layers']}, "
                f"peak_vram={prev['peak_vram_gib']:.3f} GiB, val_kl {prev['val_kl_start']:.5f}->{prev['val_kl_after']:.5f})",
                flush=True,
            )
            return prev

    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="m2-14b-probe")
    # Hard allocator ceiling (0.84 * 16 GiB = 13.4 GiB) prevents silent Windows WDDM shared-RAM thrashing
    torch.cuda.set_per_process_memory_fraction(0.84)
    snap_dir = _resolve_local_snapshot(model_id)
    shard_paths = sorted(teacher_dir.glob("train_shard_*.pt"))
    val_path = teacher_dir / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"Missing Qwen3-14B teacher shards in {teacher_dir}")

    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None

    for grp_layers in (2, 1):
        print(f"\n[m2-14b:probe] Testing pv_group_layers={grp_layers} (3 groups x 5 steps = 15 steps, cpu_embed_tokens=True) ...", flush=True)
        t_a = time.perf_counter()
        tmp_resume = RESEARCH_CACHE / "v2_2" / "qat_resume" / f"_probe_grp{grp_layers}.pt"
        if tmp_resume.exists():
            tmp_resume.unlink(missing_ok=True)
        q_model: nn.Module | None = None
        lazy_sd: _LazySafetensorsMap | None = None
        stream: SparseTeacherShardStream | None = None
        try:
            set_deterministic_env(SEED, strict_ref=True)
            q_model, _ = _load_ckpt_lean(snap_dir, ptq_ckpt_dir, device="cuda", cpu_embed=True)
            rot = _read_rotation_tensors(ptq_ckpt_dir)
            cb_before = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()
            lazy_sd = _LazySafetensorsMap(folded_st_path)
            stream = SparseTeacherShardStream(shard_paths=shard_paths[:2], val_path=val_path)

            groups_done = {"n": 0}

            def _stop_after_3_groups() -> str | None:
                groups_done["n"] += 1
                if groups_done["n"] >= 3:
                    return "probe_15_steps_done"
                return None

            cfg = PackedQATConfig(
                total_tokens=20 * 5 * 4096,
                microbatch_size=1,
                grad_accum=4,
                seq_len=1024,
                qat_mode="e2e_group_ste",
                lr_scales=2.5e-3 * 0.85,
                lr_norms=6.0e-4 * 0.85,
                lr_codebook=0.0,
                lr_gammas=1.5e-3 * 0.85,
                e2e_ste_lr_u=2.5e-3,
                e2e_ste_alpha=0.9,
                e2e_ste_warmup_p_steps=0,
                e2e_ste_group_steps=5,
                pv_group_layers=grp_layers,
                train_codebook=False,
                train_gammas=True,
                cpu_embed_tokens=True,
                val_every=5,
                val_max_seqs=16,
                lm_head_chunk_tokens=128,
                resume_ckpt_path=str(tmp_resume),
            )
            torch.cuda.reset_peak_memory_stats()
            try:
                run_packed_sparse_qat(
                    q_model,
                    stream,
                    cfg,
                    device="cuda",
                    folded_state_dict=lazy_sd,
                    cayley_r1=rot["cayley_r1"],
                    cayley_r2=rot["cayley_r2"],
                    stop_check_fn=_stop_after_3_groups,
                )
            except SystemExit as ex:
                if ex.code != 3:
                    raise

            peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            cb_after = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()
            cb_drift = float((cb_after - cb_before).abs().max().item())

            ck = torch.load(tmp_resume, map_location="cpu", weights_only=False)
            val_kl_start = float(ck["val_kl_start"])
            val_curve = list(ck["val_curve"])
            val_kl_after = float(val_curve[-1]["val_kl"])
            nan_steps = int(ck["nan_steps"])
            grp_hist = list(ck["group_history"])
            steps_run = int(ck["global_step"])
            del ck

            ok_vram = peak_vram <= max_vram_gib
            ok_kl = val_kl_after < val_kl_start
            ok_cb = cb_drift == 0.0
            ok_nan = nan_steps == 0
            rec: dict[str, Any] = {
                "pv_group_layers": grp_layers,
                "steps_run": steps_run,
                "peak_vram_gib": peak_vram,
                "val_kl_start": round(val_kl_start, 6),
                "val_kl_after": round(val_kl_after, 6),
                "val_kl_delta": round(val_kl_after - val_kl_start, 6),
                "nan_steps": nan_steps,
                "codebook_max_drift": cb_drift,
                "group_history": grp_hist,
                "ok_vram": ok_vram,
                "ok_kl": ok_kl,
                "ok_cb": ok_cb,
                "ok_nan": ok_nan,
                "passed": bool(ok_vram and ok_kl and ok_cb and ok_nan),
                "wall_s": round(time.perf_counter() - t_a, 2),
            }
            attempts.append(rec)
            print(
                f"[m2-14b:probe] pv_group_layers={grp_layers}: peak_vram={peak_vram:.3f} GiB (cap {max_vram_gib}) | "
                f"val_kl {val_kl_start:.5f} -> {val_kl_after:.5f} | cb_drift={cb_drift} | passed={rec['passed']}",
                flush=True,
            )
            if rec["passed"]:
                selected = rec
                break
        except torch.cuda.OutOfMemoryError as oom:
            attempts.append(
                {
                    "pv_group_layers": grp_layers,
                    "passed": False,
                    "error": f"CUDA OOM: {oom}",
                    "wall_s": round(time.perf_counter() - t_a, 2),
                }
            )
            print(f"[m2-14b:probe] pv_group_layers={grp_layers} hit CUDA OOM; falling back ...", flush=True)
        finally:
            if stream is not None:
                stream.close()
            if lazy_sd is not None:
                lazy_sd.close()
            if q_model is not None:
                del q_model
            if tmp_resume.exists():
                tmp_resume.unlink(missing_ok=True)
            gc.collect()
            torch.cuda.empty_cache()

    if selected is None:
        atomic_write_json(
            probe_report_path,
            {"passed": False, "attempts": attempts, "quiescence_preflight": quiescence},
        )
        raise RuntimeError(f"15-step VRAM/KL probe FAILED for all group sizes! Attempts: {attempts}")

    probe_summary = {
        "schema_version": "spherelut_v2_2_qwen3_14b_qat_probe_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "passed": True,
        "max_vram_gib_cap": max_vram_gib,
        "selected_pv_group_layers": int(selected["pv_group_layers"]),
        "peak_vram_gib": selected["peak_vram_gib"],
        "val_kl_start": selected["val_kl_start"],
        "val_kl_after": selected["val_kl_after"],
        "val_kl_delta": selected["val_kl_delta"],
        "codebook_max_drift": selected["codebook_max_drift"],
        "attempts": attempts,
        "quiescence_preflight": quiescence,
    }
    atomic_write_json(probe_report_path, probe_summary)
    return probe_summary


def run_full_qat_and_export(
    *,
    model_id: str,
    ptq_ckpt_dir: Path,
    folded_st_path: Path,
    teacher_dir: Path,
    qat_ckpt_dir: Path,
    resume_pt: Path,
    probe_summary: dict[str, Any],
    total_tokens: int = 2_359_296,
    wait_gpu_timeout: float = 1800.0,
    force: bool = False,
) -> dict[str, Any]:
    """Run full LDLQ-anchored Direct E2E Group-STE + Global FP8 P-Polish QAT & export `.slm` v1."""
    report_path = V22_RESULTS_DIR / "qwen3_14b_k4_5st_qat_report.json"
    slm_path = qat_ckpt_dir / DEFAULT_SLM_NAME
    if not force and report_path.exists() and slm_path.exists() and (qat_ckpt_dir / "manifest.json").exists():
        print(f"[m2-14b:qat] Reusing completed QAT checkpoint & .slm at {slm_path}", flush=True)
        return json.loads(report_path.read_text(encoding="utf-8"))

    if not probe_summary.get("passed"):
        raise RuntimeError("Refusing to run full 14B QAT without passing 15-step VRAM/KL probe!")

    pv_group_layers = int(probe_summary["selected_pv_group_layers"])
    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="m2-14b-qat")
    torch.cuda.set_per_process_memory_fraction(0.84)
    set_deterministic_env(SEED, strict_ref=True)

    holdout_sha_before = sha256_file(BASE_HOLDOUT_MANIFEST)
    assert holdout_sha_before == EXPECTED_BASE_HOLDOUT_SHA256

    snap_dir = _resolve_local_snapshot(model_id)
    model_rev = snap_dir.name
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)
    splits, _ = load_splits_readonly(
        model_id=model_id,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=BASE_HOLDOUT_MANIFEST,
    )

    shard_paths = sorted(teacher_dir.glob("train_shard_*.pt"))
    val_path = teacher_dir / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"Missing teacher shards in {teacher_dir}")

    t0 = time.perf_counter()
    print(
        f"[m2-14b:qat] Starting FULL Qwen3-14B 5x K(4) e2e_group_ste QAT "
        f"(pv_group_layers={pv_group_layers}, total_tokens={total_tokens:,}, cpu_embed_tokens=True) ...",
        flush=True,
    )
    q_model, _ = _load_ckpt_lean(snap_dir, ptq_ckpt_dir, device="cuda", cpu_embed=True)
    rot = _read_rotation_tensors(ptq_ckpt_dir)
    assert rot["signs_mlp"] is not None
    cb_before = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()

    qat_cfg = PackedQATConfig(
        total_tokens=total_tokens,
        microbatch_size=1,
        grad_accum=4,
        seq_len=1024,
        qat_mode="e2e_group_ste",
        lr_scales=2.5e-3 * 0.85,
        lr_norms=6.0e-4 * 0.85,
        lr_codebook=0.0,
        lr_gammas=1.5e-3 * 0.85,
        e2e_ste_lr_u=2.5e-3,
        e2e_ste_alpha=0.9,
        e2e_ste_warmup_p_steps=0,
        pv_group_layers=pv_group_layers,
        train_codebook=False,
        train_gammas=True,
        cpu_embed_tokens=True,
        scale_anchor_wd=0.01,
        val_every=32,
        val_max_seqs=32,
        lm_head_chunk_tokens=128,
        resume_ckpt_path=str(resume_pt),
    )

    # Use shards covering total_tokens (each shard is 256 x 1024 = 262,144 tokens; 9 shards = 2,359,296)
    n_sh_need = min(len(shard_paths), max(1, (total_tokens + 262_143) // 262_144))
    stream = SparseTeacherShardStream(shard_paths=shard_paths[:n_sh_need], val_path=val_path)
    lazy_sd = _LazySafetensorsMap(folded_st_path)
    try:
        qat_metrics = run_packed_sparse_qat(
            q_model,
            stream,
            qat_cfg,
            device="cuda",
            folded_state_dict=lazy_sd,
            cayley_r1=rot["cayley_r1"],
            cayley_r2=rot["cayley_r2"],
        )
    finally:
        stream.close()
        lazy_sd.close()

    # Verify strict 0.0 algebraic K(4) codebook invariance & dense-vs-packed L0 parity!
    cb_after = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()
    cb_max_diff = float((cb_after - cb_before).abs().max().item())
    assert cb_max_diff == 0.0, f"CRITICAL: K(4) codebook drifted by {cb_max_diff}!"

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] == 0.0, f"Dense-vs-packed L0 parity failed: {parity}"
    sz = _packed_size_gib(q_model)

    # Evaluate WT2 & C4 perplexity layer-streamed (read-only base splits)
    q_model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    print("[m2-14b:qat] Evaluating WT2 & C4 perplexity on read-only base splits ...", flush=True)
    wt2 = streamed_evaluate_perplexity(q_model, splits.wt2_tokens, device="cuda", max_blocks=None, batch_size=1, layer_stream=True)
    c4 = streamed_evaluate_perplexity(q_model, splits.c4_val_tokens, device="cuda", max_blocks=64, batch_size=1, layer_stream=True)

    # Save packed checkpoint
    qat_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_metrics = {
        "wt2_ppl": round(float(wt2["ppl"]), 4),
        "wt2_ppl_c2048_half": round(float(wt2["ppl_second_half"]), 4),
        "c4_ppl_64": round(float(c4["ppl"]), 4),
        "vram_packed_total_gib": sz["packed_total_gib"],
        "qat_tokens_trained": qat_metrics["tokens_trained"],
        "qat_val_kl_start": qat_metrics["val_kl_start"],
        "qat_val_kl_end": qat_metrics["val_kl_end"],
    }
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=qat_ckpt_dir,
        model_id=model_id,
        model_rev=model_rev,
        run_id="qwen3_14b_k4_5st_qat",
        spec=PTQ_SPEC,
        signs_r1=rot["signs_r1"],
        signs_mlp=rot["signs_mlp"],
        probe_tokens=splits.probe_tokens,
        metrics=ckpt_metrics,
        cayley_r1=rot["cayley_r1"],
        cayley_r2=rot["cayley_r2"],
        device="cpu",
    )
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    tok_src = snap_dir / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, qat_ckpt_dir / "tokenizer.json")

    print(f"[m2-14b:qat] Exporting .slm v1 (--with-kvhist) -> {slm_path} ...", flush=True)
    exp_cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        "--ckpt",
        str(qat_ckpt_dir),
        "--out",
        str(slm_path),
        "--with-kvhist",
        "--device",
        "cuda",
    ]
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if exp_proc.returncode != 0:
        raise RuntimeError(f".slm export failed:\nSTDOUT:\n{exp_proc.stdout}\nSTDERR:\n{exp_proc.stderr}")
    exp_summary = json.loads(exp_proc.stdout)

    if resume_pt.exists():
        resume_pt.unlink(missing_ok=True)

    assert sha256_file(BASE_HOLDOUT_MANIFEST) == EXPECTED_BASE_HOLDOUT_SHA256

    report = {
        "schema_version": "spherelut_v2_2_qwen3_14b_qat_report_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_rev": model_rev,
        "run_id": "qwen3_14b_k4_5st_qat",
        "bpd_eff": manifest["bpd_eff"],
        "pv_group_layers": pv_group_layers,
        "codebook_max_delta": cb_max_diff,
        "parity_dense_vs_packed": parity,
        "packed_body_gib": sz["packed_body_gib"],
        "packed_total_gib": sz["packed_total_gib"],
        "wt2": wt2,
        "c4_64": c4,
        "qat_metrics": qat_metrics,
        "probe_summary": probe_summary,
        "ckpt_dir": str(qat_ckpt_dir),
        "slm_path": str(slm_path),
        "slm_sha256": sha256_file(slm_path),
        "manifest_sha256": hashlib.sha256((qat_ckpt_dir / "manifest.json").read_bytes()).hexdigest(),
        "export_summary": exp_summary,
        "quiescence_preflight": quiescence,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(report_path, report)
    print(
        f"[m2-14b:qat] DONE | WT2={wt2['ppl']:.4f} (half={wt2['ppl_second_half']:.4f}) | "
        f"val_kl {qat_metrics['val_kl_start']:.5f}->{qat_metrics['val_kl_end']:.5f} | "
        f"flips={qat_metrics['total_code_flips']:,} ({qat_metrics['cumulative_flip_pct']:.2f}%) | "
        f"peak_vram={qat_metrics['peak_vram_gib']:.2f} GiB | slm={exp_summary['file_gib']:.4f} GiB | "
        f"wall={report['total_wall_s']:.1f}s",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="SphereLUT v2.2.0 M2: Qwen3-14B 5x K(4) Hybrid PTQ, Probe & Group-STE QAT")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--stage", choices=("ptq", "probe", "qat", "all"), default="all")
    ap.add_argument("--corpus-pt", type=Path, default=DEFAULT_CORPUS_PT)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--folded-st", type=Path, default=DEFAULT_FOLDED_ST)
    ap.add_argument("--ptq-ckpt", type=Path, default=DEFAULT_PTQ_CKPT)
    ap.add_argument("--qat-ckpt", type=Path, default=DEFAULT_QAT_CKPT)
    ap.add_argument("--resume-pt", type=Path, default=DEFAULT_RESUME_PT)
    ap.add_argument("--tokens", type=int, default=2_359_296)
    ap.add_argument("--ptq-seqs", type=int, default=64)
    ap.add_argument("--max-probe-vram-gib", type=float, default=12.5)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage in ("ptq", "all"):
        run_hybrid_ptq(
            model_id=args.model_id,
            corpus_pt=args.corpus_pt,
            folded_st_path=args.folded_st,
            ptq_ckpt_dir=args.ptq_ckpt,
            n_seqs=args.ptq_seqs,
            seq_slice=1024,
            wait_gpu_timeout=args.wait_gpu_timeout,
            force=args.force,
        )
    if args.stage == "ptq":
        return

    probe = run_vram_kl_probe(
        model_id=args.model_id,
        ptq_ckpt_dir=args.ptq_ckpt,
        folded_st_path=args.folded_st,
        teacher_dir=args.teacher_dir,
        max_vram_gib=args.max_probe_vram_gib,
        wait_gpu_timeout=args.wait_gpu_timeout,
        force=args.force,
    )
    if args.stage == "probe":
        return

    run_full_qat_and_export(
        model_id=args.model_id,
        ptq_ckpt_dir=args.ptq_ckpt,
        folded_st_path=args.folded_st,
        teacher_dir=args.teacher_dir,
        qat_ckpt_dir=args.qat_ckpt,
        resume_pt=args.resume_pt,
        probe_summary=probe,
        total_tokens=args.tokens,
        wait_gpu_timeout=args.wait_gpu_timeout,
        force=args.force,
    )


if __name__ == "__main__":
    main()
