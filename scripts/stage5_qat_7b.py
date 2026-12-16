"""Stage 5.2 Sparse-Logit Multi-Million-Token Progressive Layer-Group PV-QAT Frontier Runner (Qwen2.5-3B & Qwen2.5-7B).

Upgrades Stage 5.1 PTQ+E2E checkpoints (and builds ultra-low-bit 1.5625 bpd 3x K(4) from
Group-FP8 Block-LDLQ + Hessian Cayley R2) via streamed Top-128+tail sparse-logit Progressive Layer-Group PV-QAT:
  - Stage 1 (Warmup Body P-step + FP8 Align): smooth group scales + RMSNorms + biases + shared gammas
            (+ shared codebook on 8D-MultiShell; K(4) strictly frozen with 0.0 drift!) -> enable exact OCP FP8 E4M3FN
            `fp8_ste=True` BEFORE layer-group discrete optimization (`0.0000` Phase-3 snap jump!).
  - Stage 2 (Progressive Layer-Group Full-Rank V-rounds): mount temporary FP32 full-rank `u_lat` (`_BF16StateAdamW`,
            12 B/param) on contiguous layer groups -> Exact Fixed-Scale `d_block` Sigma-Delta `Block-LDLQ` discrete
            code absorption at `alpha=1.0` with strict held-out `val_kl` guard (rollback + fallback `0.70`), plus
            mid-run `P1_mid` refit and live upper-layer Cholesky refresh so later groups compensate earlier flips!
  - Stage 3 (Post-V FP8-STE Global P-step + Phase-3 FP8-Locked Polish): global co-adaptation across all newly flipped
            discrete codes, exact FP8 scale fold, and continuous polish with strict best-val rollback guard.

Hard invariants:
  - Strict zero holdout leakage (`0` exact 32-token overlaps vs WT2 test, C4 val, S=4096).
  - Read-only on `results/.holdout_manifest.json` and all Stage 5.1 checkpoints.
  - Peak VRAM strictly `<= 12 GiB` on RTX 4070 Ti SUPER 16 GiB (zero WDDM spill).
  - `0.0` dense-vs-packed L0 parity + SHA-256 `lattice_llm_packed_ckpt_v1` manifests.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT_INIT = Path(__file__).resolve().parents[1]
_SRC_DIR_INIT = _REPO_ROOT_INIT / "src"
if str(_REPO_ROOT_INIT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_INIT))
if str(_SRC_DIR_INIT) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR_INIT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from lattice_llm.anytime_guard import (  # noqa: E402
    AnytimeBudgetGuard,
    add_anytime_args,
    check_gpu_quiescent,
    sha256_file,
)
from lattice_llm.eval_harness import load_zero_shot_items, set_deterministic_env  # noqa: E402
from lattice_llm.qat_trainer import (  # noqa: E402
    PackedQATConfig,
    SparseTeacherShardStream,
    build_or_load_qat_corpus,
    prune_misplaced_packed_attrs,
    run_packed_sparse_qat,
    streamed_build_sparse_teacher_shards,
)
from lattice_llm.rotations import fold_quarot_rotations  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    PackedCodeGroupScaleLinear,
    load_packed_checkpoint,
    load_splits_readonly,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
    streamed_evaluate_perplexity,
    streamed_run_zero_shot_suite,
    verify_packed_vs_dense_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
STAGE5_ROOT = RESULTS_ROOT / "stage5"
QAT_OUT_ROOT = STAGE5_ROOT / "qat"
CKPT_ROOT = STAGE5_ROOT / "checkpoints"
CACHE_ROOT = REPO_ROOT / "cache"
RESEARCH_CACHE_DEFAULT = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache")
TEACHER_CACHE_ROOT = CACHE_ROOT / "stage5_qat_teacher"


def _resolve_cache_root(override: Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    if (CACHE_ROOT / "splits").exists():
        return CACHE_ROOT
    if (RESEARCH_CACHE_DEFAULT / "splits").exists():
        return RESEARCH_CACHE_DEFAULT
    return CACHE_ROOT

SEED = 20261208
CORPUS_TRAIN_SEQS = 8192  # 8192 * 512 = 4,194,304 train tokens (reused across 3B & all 7B runs)
CORPUS_VAL_SEQS = 64  # 64 * 512 = 32,768 held-out disjoint val tokens
CORPUS_SEQ_LEN = 512
SHARD_SEQS = 512  # 512 * 512 = 262,144 tokens/shard (~202 MiB RAM active)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_model_path(model_id: str) -> tuple[str, str]:
    from huggingface_hub import snapshot_download

    try:
        local_snap = str(snapshot_download(model_id, local_files_only=True))
    except Exception:
        local_snap = str(snapshot_download(model_id))
    rev = Path(local_snap).name
    return local_snap, rev


def _zs_avg_pct(zs: dict[str, Any]) -> float | None:
    vals = [float(v["accuracy"]) * 100.0 for v in zs.values() if isinstance(v, dict) and "accuracy" in v]
    return round(sum(vals) / len(vals), 2) if vals else None


def _packed_model_size_gib(q_model: nn.Module) -> dict[str, float]:
    packed_b = 0
    for mod in q_model.modules():
        if isinstance(mod, PackedCodeGroupScaleLinear):
            packed_b += mod.packed_vram_bytes(include_train_scales=False)
    embed: Any = getattr(getattr(q_model, "model", None), "embed_tokens", None)
    lmh: Any = getattr(q_model, "lm_head", None)
    emb_b = int(embed.weight.numel()) * 2 if embed is not None else 0
    lmh_b = int(lmh.weight.numel()) * 2 if lmh is not None else 0
    # Untied embeddings on 7B; tied on 3B? Check data_ptr!
    if embed is not None and lmh is not None and embed.weight.data_ptr() == lmh.weight.data_ptr():
        lmh_b = 0
    return {
        "packed_body_gib": round(packed_b / (1024**3), 4),
        "packed_total_gib": round((packed_b + emb_b + lmh_b) / (1024**3), 4),
    }


def _read_rotation_tensors_from_ckpt(ckpt_dir: Path) -> dict[str, torch.Tensor | None]:
    """Read ONLY QuaRot / Cayley rotation tensors from base checkpoint without duplicating full weights."""
    from safetensors import safe_open

    weights_p = ckpt_dir / "packed_weights.safetensors"
    out: dict[str, torch.Tensor | None] = {
        "signs_r1": None,
        "signs_mlp": None,
        "cayley_r1": None,
        "cayley_r2": None,
    }
    with safe_open(str(weights_p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in ("signs_r1", "signs_mlp", "cayley_r1", "cayley_r2"):
            if k in keys:
                out[k] = f.get_tensor(k).clone()
    return out


def _get_or_build_quarot_folded(
    ref_cpu_model: nn.Module,
    model_slug: str,
    cache_root: Path = CACHE_ROOT,
) -> tuple[nn.Module, dict[str, Any]]:
    folded_cache = cache_root / "folded" / f"{model_slug}_quarot_s{SEED}.pt"
    folded_cache.parent.mkdir(parents=True, exist_ok=True)
    folded_cpu = copy.deepcopy(ref_cpu_model)
    if folded_cache.exists():
        print(f"[stage5.2] Loading cached QuaRot-folded CPU model from {folded_cache} ...", flush=True)
        blob = torch.load(folded_cache, map_location="cpu", weights_only=False)
        inner: Any = getattr(folded_cpu, "model", None)
        lmh: Any = getattr(folded_cpu, "lm_head", None)
        if inner is not None and lmh is not None and lmh.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
            lmh.weight = nn.Parameter(lmh.weight.detach().clone())
        folded_cpu.load_state_dict(blob["state_dict"], strict=True)
        fold_info = blob["info"]
    else:
        print(f"[stage5.2] Folding QuaRot rotations on CPU for {model_slug} ...", flush=True)
        fold_info = fold_quarot_rotations(folded_cpu, seed=SEED, register_hooks=False)
        save_info = {k: v for k, v in fold_info.items() if k not in ("hooks", "remove_hooks")}
        torch.save({"state_dict": folded_cpu.state_dict(), "info": save_info}, folded_cache)
    return folded_cpu, fold_info


def _load_folded_state_dict_cpu(model_slug: str, cache_root: Path = CACHE_ROOT) -> dict[str, torch.Tensor] | None:
    """Load ONLY the cached QuaRot-folded CPU `state_dict` (~6.8 GiB 3B / ~14.2 GiB 7B) for on-demand FP16 anchoring."""
    folded_cache = cache_root / "folded" / f"{model_slug}_quarot_s{SEED}.pt"
    if not folded_cache.exists():
        print(f"[stage5.2] WARNING: Folded FP16 cache missing at {folded_cache}; falling back to u_ldlq init", flush=True)
        return None
    t0 = time.perf_counter()
    blob = torch.load(folded_cache, map_location="cpu", weights_only=False)
    sd = blob.get("state_dict")
    del blob
    if not isinstance(sd, dict):
        return None
    print(f"[stage5.2] Loaded folded FP16 state_dict ({len(sd)} tensors) from {folded_cache.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return sd


def _build_qat_catalog(is_7b: bool) -> dict[str, dict[str, Any]]:
    if not is_7b:
        return {
            "s5_ms8d_2.06b_qat": {
                "desc": "2x 8D-MultiShell-128 (2.0625 bpd) Stage 5.2 LDLQ-Anchored Direct E2E Group STE QAT (3B Validation Gate)",
                "base_ckpt_run": "s5_ms8d_2.06b_cayley_e2e",
                "from_ptq_init": False,
                "spec": {
                    "kind": "sphere_mstage",
                    "multishell": "8D-MultiShell-128",
                    "scale_granularity": "group128",
                    "scale_bits": 8,
                    "use_ldlq": True,
                    "fp8_aware_ldlq": True,
                    "damp": 2e-2,
                    "beam": 12,
                    "cd_iters": 3,
                },
                "bpd_code": 2.0,
                "bpd_scale": 0.0625,
                "bpd_eff": 2.0625,
                "train_codebook": True,
                "train_gammas": True,
                "default_tokens": 2_621_440,
                "pv_group_layers": 6,
                "e2e_ste_lr_u": 3.5e-3,
                "e2e_ste_warmup_p_steps": 0,
                "lr_group_u": 1.3e-3,
                "lora_rank": 128,
                "pv_n_v_rounds": 3,
                "default_microbatch": 4,
                "default_grad_accum": 2,
                "latent_on_gpu": True,
                "lr_mult": 1.0,
            },
        }
    return {
        "s5_ms8d_2.06b_qat": {
            "desc": "Run A: 2x 8D-MultiShell-128 (2.0625 bpd) LDLQ-Anchored Direct E2E Group STE QAT",
            "base_ckpt_run": "s5_ms8d_2.06b_cayley_e2e",
            "from_ptq_init": False,
            "spec": {
                "kind": "sphere_mstage",
                "multishell": "8D-MultiShell-128",
                "scale_granularity": "group128",
                "scale_bits": 8,
                "use_ldlq": True,
                "fp8_aware_ldlq": True,
                "damp": 2e-2,
                "beam": 12,
                "cd_iters": 3,
            },
            "bpd_code": 2.0,
            "bpd_scale": 0.0625,
            "bpd_eff": 2.0625,
            "train_codebook": True,
            "train_gammas": True,
            "default_tokens": 2_359_296,
            "pv_group_layers": 2,
            "e2e_ste_lr_u": 3.0e-3,
            "e2e_ste_warmup_p_steps": 0,
            "lr_group_u": 8.5e-4,
            "lora_rank": 96,
            "pv_n_v_rounds": 3,
            "default_microbatch": 2,
            "default_grad_accum": 4,
            "latent_on_gpu": False,
            "lr_mult": 0.9,
        },
        "s5_k4_4st_2.06b_qat": {
            "desc": "Run B: 4x K(4) (2.0625 bpd, zero-multiply 8xFWHT16) LDLQ-Anchored Direct E2E Group STE QAT",
            "base_ckpt_run": "s5_k4_4st_2.06b_cayley_e2e",
            "from_ptq_init": False,
            "spec": {
                "kind": "sphere_mstage",
                "codebooks": ["K4"] * 4,
                "gammas": [1.0, 0.75, 0.5625, 0.421875],
                "scale_granularity": "group128",
                "scale_bits": 8,
                "use_ldlq": True,
                "fp8_aware_ldlq": True,
                "damp": 2e-2,
                "beam": 8,
                "cd_iters": 2,
            },
            "bpd_code": 2.0,
            "bpd_scale": 0.0625,
            "bpd_eff": 2.0625,
            "train_codebook": False,  # CRITICAL: Preserve exact algebraic zero-multiply 8xFWHT16 Kerdock!
            "train_gammas": True,
            "default_tokens": 2_359_296,
            "pv_group_layers": 2,
            "e2e_ste_lr_u": 3.0e-3,
            "e2e_ste_warmup_p_steps": 0,
            "lr_group_u": 8.5e-4,
            "lora_rank": 96,
            "pv_n_v_rounds": 3,
            "default_microbatch": 2,
            "default_grad_accum": 4,
            "latent_on_gpu": False,
            "lr_mult": 0.9,
        },
        "s5_k4_5st_2.56b_qat": {
            "desc": "Run C: 5x K(4) (2.5625 bpd, zero-multiply 8xFWHT16) LDLQ-Anchored Direct E2E Group STE QAT",
            "base_ckpt_run": "s5_k4_5st_2.56b_cayley_e2e",
            "from_ptq_init": False,
            "spec": {
                "kind": "sphere_mstage",
                "multishell": "K4-5st",
                "scale_granularity": "group128",
                "scale_bits": 8,
                "use_ldlq": True,
                "fp8_aware_ldlq": True,
                "damp": 2e-2,
                "beam": 8,
                "cd_iters": 2,
            },
            "bpd_code": 2.5,
            "bpd_scale": 0.0625,
            "bpd_eff": 2.5625,
            "train_codebook": False,  # CRITICAL: Exact algebraic zero-multiply 8xFWHT16 Kerdock!
            "train_gammas": True,
            "default_tokens": 2_359_296,
            "pv_group_layers": 2,
            "e2e_ste_lr_u": 2.5e-3,
            "e2e_ste_warmup_p_steps": 0,
            "lr_group_u": 7.0e-4,
            "lora_rank": 96,
            "pv_n_v_rounds": 3,
            "default_microbatch": 2,
            "default_grad_accum": 4,
            "latent_on_gpu": False,
            "lr_mult": 0.85,
        },
        "s5_k4_3st_1.56b_qat": {
            "desc": "Run D: 3x K(4) (1.5625 bpd, zero-multiply 8xFWHT16) LDLQ+Cayley R2 + LDLQ-Anchored Direct E2E Group STE QAT",
            "base_ckpt_run": None,
            "from_ptq_init": True,
            "spec": {
                "kind": "sphere_mstage",
                "multishell": "K4-3st",
                "scale_granularity": "group128",
                "scale_bits": 8,
                "use_ldlq": True,
                "fp8_aware_ldlq": True,
                "damp": 2e-2,
                "beam": 8,
                "cd_iters": 2,
            },
            "bpd_code": 1.5,
            "bpd_scale": 0.0625,
            "bpd_eff": 1.5625,
            "train_codebook": False,  # CRITICAL: Exact algebraic zero-multiply 8xFWHT16 Kerdock!
            "train_gammas": True,
            "default_tokens": 2_621_440,
            "pv_group_layers": 2,
            "e2e_ste_lr_u": 3.5e-3,
            "e2e_ste_warmup_p_steps": 64,
            "lr_group_u": 1.0e-3,
            "lora_rank": 96,
            "pv_n_v_rounds": 4,
            "default_microbatch": 2,
            "default_grad_accum": 4,
            "latent_on_gpu": False,
            "lr_mult": 1.0,
        },
    }


def _evaluate_full_protocol(
    q_model: nn.Module,
    tokenizer: Any,
    splits: Any,
    task_items: dict[str, list[dict[str, Any]]],
    ref_zs_flags: dict[str, list[bool]] | None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Exact Stage 5.1 full-split evaluation protocol (CPU-offloaded `layer_stream=True` -> < 2.5 GiB VRAM!)."""
    t0 = time.perf_counter()
    was_cuda = any(p.device.type == "cuda" for p in q_model.parameters())
    if was_cuda:
        q_model.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    try:
        wt2_res = streamed_evaluate_perplexity(
            q_model,
            splits.wt2_tokens,
            device=device,
            max_blocks=None,
            batch_size=2,
            layer_stream=True,
        )
        c4_res = streamed_evaluate_perplexity(
            q_model,
            splits.c4_val_tokens,
            device=device,
            max_blocks=None,
            batch_size=2,
            layer_stream=True,
        )
        s4096_res = streamed_evaluate_perplexity(
            q_model,
            splits.s4096_tokens,
            device=device,
            max_blocks=None,
            batch_size=1,
            layer_stream=True,
        )
        zs_out: dict[str, Any] = {}
        if math.isfinite(wt2_res["ppl"]) and wt2_res["ppl"] < 500.0:
            zs_res, _ = streamed_run_zero_shot_suite(
                q_model,
                tokenizer,
                task_items,
                device=device,
                ref_flags=ref_zs_flags,
                layer_stream=True,
            )
            zs_out = {k: v.to_dict() for k, v in zs_res.items()}
    finally:
        if was_cuda:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            q_model.to(device)
    return {
        "wt2": wt2_res,
        "c4": c4_res,
        "s4096": s4096_res,
        "zero_shot": zs_out,
        "zs_avg_pct": _zs_avg_pct(zs_out),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }


def _make_bf16_skeleton(snap_path: str) -> nn.Module:
    """Create a near-zero-RAM (`< 50 MiB`) BF16 architecture skeleton with exact RoPE `inv_freq`."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(snap_path)
    with torch.device("meta"):
        skel = AutoModelForCausalLM.from_config(cfg)

    # Replace meta Linear/Embedding/RMSNorm parameters with tiny 2-byte BF16 CPU placeholders
    # (every single weight is immediately overwritten by `load_packed_checkpoint`!)
    for mod in skel.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            mod.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                mod.bias = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
        elif hasattr(mod, "weight") and isinstance(getattr(mod, "weight"), nn.Parameter) and mod.weight.is_meta:
            mod.weight = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)

    # Re-instantiate exact `rotary_emb` on CPU so `inv_freq` is bit-identical to `from_pretrained`
    inner: Any = getattr(skel, "model", None) or getattr(skel, "transformer", None)
    if inner is not None and hasattr(inner, "rotary_emb"):
        rot_cls = type(inner.rotary_emb)
        inner.rotary_emb = rot_cls(config=cfg)

    # Verify zero remaining meta tensors
    for name, t in list(skel.named_parameters()) + list(skel.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"Skeleton tensor {name} remained on meta device")

    skel.eval()
    return skel


def _load_ckpt_lean(snap_path: str, ckpt_dir: Path, device: str) -> tuple[nn.Module, dict[str, Any]]:
    """Load packed BF16 checkpoint onto `device` in ~2s with `< 50 MiB` skeleton overhead."""
    skel = _make_bf16_skeleton(snap_path)
    q_model, manifest = load_packed_checkpoint(skel, ckpt_dir, device=device)
    del skel
    prune_misplaced_packed_attrs(q_model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    embed: Any = getattr(getattr(q_model, "model", None), "embed_tokens", None)
    assert embed is not None and embed.weight.dtype == torch.bfloat16, (
        f"Expected BF16 packed model, got {getattr(embed.weight, 'dtype', None)}"
    )
    return q_model, manifest


def _load_or_build_ptq_init_for_run_d(
    snap_path: str,
    model_id: str,
    model_rev: str,
    model_slug: str,
    run_cfg: dict[str, Any],
    splits: Any,
    tokenizer: Any,
    task_items: dict[str, list[dict[str, Any]]],
    ref_zs_flags: dict[str, list[bool]] | None,
    device: str,
) -> tuple[nn.Module, dict[str, torch.Tensor | None], dict[str, Any]]:
    """Build or resume Stage 5.1 Group-FP8 Block-LDLQ + Hessian Cayley R2 init for 1.5625 bpd 3x K(4)."""
    from transformers import AutoModelForCausalLM

    init_ckpt_dir = TEACHER_CACHE_ROOT / f"ptq_init_{model_slug}_k4_3st_1.56b"
    init_json_p = QAT_OUT_ROOT / model_slug / "s5_k4_3st_1.56b_ptq_init.json"

    if (init_ckpt_dir / "manifest.json").exists():
        print(f"[stage5.2] Resuming cached 1.5625 bpd PTQ init from {init_ckpt_dir} ...", flush=True)
        q_model, _ = _load_ckpt_lean(snap_path, init_ckpt_dir, device=device)
        rot_tensors = _read_rotation_tensors_from_ckpt(init_ckpt_dir)
        init_meta = json.loads(init_json_p.read_text(encoding="utf-8")) if init_json_p.exists() else {}
        return q_model, rot_tensors, init_meta

    t_s = time.perf_counter()
    print(f"[stage5.2] Building Group-FP8 Block-LDLQ + Hessian Cayley R2 PTQ init for {model_slug} 3x K(4) (1.5625 bpd) ...", flush=True)
    ref_cpu = AutoModelForCausalLM.from_pretrained(snap_path, dtype=torch.bfloat16)
    ref_cpu.eval()
    folded_cpu, fold_info = _get_or_build_quarot_folded(ref_cpu, model_slug)
    del ref_cpu
    gc.collect()
    signs_r1 = fold_info.get("signs_r1")
    signs_mlp = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp, torch.Tensor)

    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded_cpu_model=folded_cpu,
        cal_tokens=splits.cal_tokens,
        spec=run_cfg["spec"],
        signs_mlp=signs_mlp,
        device=device,
        n_seqs=32,
        seq_slice=2048,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        train_codebook=False,
        train_gammas=True,
        use_cayley_r2=True,
    )
    del folded_cpu
    gc.collect()
    cayley_r2: torch.Tensor | None = getattr(q_model, "_lattice_cayley_r2", None)
    cayley_info = q_meta.get("cayley_r2_hessian")
    if cayley_info and cayley_info.get("enabled"):
        print(
            f"  [cayley-R2] Accepted {cayley_info['layers_accepted']}/{cayley_info['layers_total']} layers "
            f"(mean v/o Hessian MSE drop: {cayley_info['mean_vo_mse_drop_pct']}%)",
            flush=True,
        )

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] < 1e-4, f"PTQ init packed parity failed: {parity}"

    ev = _evaluate_full_protocol(q_model, tokenizer, splits, task_items, ref_zs_flags, device=device)
    sz = _packed_model_size_gib(q_model)
    print(
        f"  [PTQ-init 1.56b] WT2={ev['wt2']['ppl']:.4f} (half={ev['wt2']['ppl_second_half']:.4f}) "
        f"| C4={ev['c4']['ppl']:.4f} | S4096={ev['s4096']['ppl']:.4f} | ZS={ev['zs_avg_pct']}% "
        f"| body={sz['packed_body_gib']:.2f} GiB | {time.perf_counter() - t_s:.1f}s",
        flush=True,
    )

    init_record = {
        "run_id": "s5_k4_3st_1.56b_ptq_init",
        "model_id": model_id,
        "model_rev": model_rev,
        "desc": "Stage 5.1-equivalent Group-FP8 Block-LDLQ + Hessian Cayley R2 PTQ init for 3x K(4) (1.5625 bpd)",
        "bpd_code": 1.5,
        "bpd_scale": 0.0625,
        "bpd_eff": 1.5625,
        "wt2": ev["wt2"],
        "c4": ev["c4"],
        "s4096": ev["s4096"],
        "zero_shot": ev["zero_shot"],
        "zs_avg_pct": ev["zs_avg_pct"],
        "packed_body_gib": sz["packed_body_gib"],
        "packed_total_gib": sz["packed_total_gib"],
        "cayley_r2_hessian": cayley_info,
        "parity_dense_vs_packed": parity,
        "wall_s": round(time.perf_counter() - t_s, 2),
    }
    _atomic_write_json(init_json_p, init_record)

    save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=init_ckpt_dir,
        model_id=model_id,
        model_rev=model_rev,
        run_id="s5_k4_3st_1.56b_ptq_init",
        spec=run_cfg["spec"],
        signs_r1=signs_r1,
        signs_mlp=signs_mlp,
        probe_tokens=splits.probe_tokens,
        metrics={
            "wt2_ppl": round(float(ev["wt2"]["ppl"]), 4),
            "wt2_ppl_c2048_half": round(float(ev["wt2"]["ppl_second_half"]), 4),
            "c4_ppl": round(float(ev["c4"]["ppl"]), 4),
            "s4096_ppl": round(float(ev["s4096"]["ppl"]), 4),
            "zs_avg_pct": ev["zs_avg_pct"],
            "vram_packed_total_gib": sz["packed_total_gib"],
        },
        cayley_r1=None,
        cayley_r2=cayley_r2,
        trained_codebook_mirror_dir=None,
        device=device,
    )
    rot_tensors: dict[str, torch.Tensor | None] = {
        "signs_r1": signs_r1,
        "signs_mlp": signs_mlp,
        "cayley_r1": None,
        "cayley_r2": cayley_r2,
    }
    return q_model, rot_tensors, init_record


def run_stage5_2_model(
    model_id: str,
    runs: list[str] | None,
    args: argparse.Namespace,
) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = str(args.device)
    if device.startswith("cuda") and not args.prepare_corpus_only:
        quiesc = check_gpu_quiescent()
        print(f"[stage5.2] GPU quiescent: {quiesc}", flush=True)

    set_deterministic_env(SEED, strict_ref=True)
    model_slug = model_id.replace("/", "__")
    cache_root = _resolve_cache_root(args.cache_root)
    teacher_cache_root = Path(args.teacher_dir).parent if args.teacher_dir else (cache_root / "stage5_qat_teacher")
    qat_out_root = Path(args.out_dir) if args.out_dir is not None else QAT_OUT_ROOT
    ckpt_out_root = (Path(args.out_dir) / "checkpoints") if args.out_dir is not None else CKPT_ROOT
    base_ckpt_root = Path(args.base_ckpt_root) if args.base_ckpt_root is not None else ckpt_out_root
    out_dir = qat_out_root / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_path, model_rev = _resolve_model_path(model_id)
    print(f"\n[stage5.2] Initializing {model_id} @ {model_rev} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snap_path, use_fast=True)
    model_cfg = AutoConfig.from_pretrained(snap_path)
    is_7b = int(getattr(model_cfg, "hidden_size", 2048)) >= 3072

    # STRICT READ-ONLY holdout manifest load + SHA-256 + 0 32-token overlap verification
    holdout_sha_before = sha256_file(RESULTS_ROOT / ".holdout_manifest.json")
    splits, split_audit = load_splits_readonly(
        model_id=model_id,
        tokenizer=tokenizer,
        cache_root=cache_root,
        manifest_path=RESULTS_ROOT / ".holdout_manifest.json",
    )
    print(
        f"[stage5.2] Read-only holdout verified ({split_audit['manifest_slug_used']}): "
        f"0/{split_audit['overlap_32tok']['cal_windows']} 32-tok overlaps!",
        flush=True,
    )

    # Build or load zero-overlap 4.19M-token QAT corpus (sealed Hybrid if --corpus-dir else base 4M web)
    if args.corpus_dir is not None:
        cdir = Path(args.corpus_dir)
        cm_path = cdir / "corpus_manifest.json"
        if not cm_path.exists():
            raise FileNotFoundError(f"Missing corpus_manifest.json in {cdir}")
        corpus_audit = json.loads(cm_path.read_text(encoding="utf-8"))
        decon = corpus_audit.get("decontamination_verified") or {}
        if decon.get("rolling_16tok_overlaps", -1) != 0 or decon.get("exact_prompt_overlaps", -1) != 0:
            raise RuntimeError(f"Refusing unverified or contaminated Hybrid corpus: {decon}")
        pt_p = Path(corpus_audit["corpus_pt_path"])
        if not pt_p.exists():
            cands = sorted(cdir.glob("hybrid_corpus_*.pt"))
            if not cands:
                raise FileNotFoundError(f"Hybrid corpus tensor missing in {cdir}")
            pt_p = cands[0]
        blob = torch.load(pt_p, map_location="cpu", weights_only=False)
        train_tokens = blob["train_tokens"]
        val_tokens = blob["val_tokens"]
        corpus_manifest_sha = sha256_file(cm_path)
        corpus_seq_len = int(train_tokens.shape[1])
        shard_seqs = max(1, (512 * 512) // corpus_seq_len)
        print(
            f"[stage5.2] Loaded sealed 50/50 Hybrid corpus: train={list(train_tokens.shape)} "
            f"val={list(val_tokens.shape)} shard_seqs={shard_seqs} sha={corpus_manifest_sha[:12]}",
            flush=True,
        )
    else:
        corpus_cache = teacher_cache_root / f"qat_corpus_qwen25_4m_s{SEED}.pt"
        eval_splits_map = {
            "wt2_test": splits.wt2_tokens,
            "c4_val": splits.c4_val_tokens,
            "s4096": splits.s4096_tokens,
        }
        train_tokens, val_tokens, corpus_audit = build_or_load_qat_corpus(
            tokenizer=tokenizer,
            eval_splits=eval_splits_map,
            cache_path=corpus_cache,
            n_train_seqs=CORPUS_TRAIN_SEQS,
            n_val_seqs=CORPUS_VAL_SEQS,
            seq_len=CORPUS_SEQ_LEN,
            seed=SEED,
        )
        corpus_manifest_sha = str(corpus_audit["train_tokens_sha256"])
        corpus_seq_len = CORPUS_SEQ_LEN
        shard_seqs = SHARD_SEQS
        _atomic_write_json(qat_out_root / "corpus_holdout_audit.json", corpus_audit)
    if args.prepare_corpus_only:
        return

    catalog = _build_qat_catalog(is_7b=is_7b)
    run_list = runs if runs else list(catalog.keys())
    unknown = [r for r in run_list if r not in catalog]
    if unknown:
        raise ValueError(f"Unknown QAT run(s) for {model_id}: {unknown}. Available: {list(catalog.keys())}")

    guard = AnytimeBudgetGuard(
        stop_file=args.stop_file,
        wall_budget_sec=args.wall_budget_sec,
        resume_state_path=args.resume_state,
        lineage_payload={
            "script": "stage5_qat_7b.py",
            "model_id": model_id,
            "model_rev": model_rev,
            "holdout_manifest_sha256": holdout_sha_before,
            "corpus_manifest_sha256": corpus_manifest_sha,
            "seed": SEED,
            "runs": list(run_list),
            "tokens": args.tokens,
            "qat_mode": args.qat_mode,
            "seq_len": corpus_seq_len,
            "top_k": int(args.top_k),
            "mcq_5": bool(args.mcq_5),
        },
    )
    prev_resume = guard.load_resume_state()
    completed_runs: list[str] = list((prev_resume or {}).get("state", {}).get("completed_runs") or [])

    # Determine how many teacher shards are needed for requested runs
    if args.probe_7b_vram:
        needed_seqs = shard_seqs  # 1 shard = 262,144 tokens (plenty for VRAM/speed probe!)
    elif args.all_teacher_shards or args.prepare_teacher_only:
        needed_seqs = int(train_tokens.shape[0])
    else:
        max_toks = max(int(args.tokens or catalog[r]["default_tokens"]) for r in run_list)
        needed_seqs = min(int(train_tokens.shape[0]), max(shard_seqs, ((max_toks + corpus_seq_len - 1) // corpus_seq_len)))
        needed_seqs = min(int(train_tokens.shape[0]), ((needed_seqs + shard_seqs - 1) // shard_seqs) * shard_seqs)

    shard_dir = Path(args.teacher_dir) if args.teacher_dir else (teacher_cache_root / f"{model_slug}_topk{args.top_k}")
    n_needed_shards = (needed_seqs + shard_seqs - 1) // shard_seqs
    expected_shards = [shard_dir / f"train_shard_{i:04d}.pt" for i in range(n_needed_shards)]
    val_shard_p = shard_dir / "val_shard.pt"
    if val_shard_p.exists() and all(p.exists() for p in expected_shards):
        print(
            f"[stage5.2] Reusing {n_needed_shards} cached Top-{args.top_k}+tail teacher shards in {shard_dir} "
            f"(skipping 14 GiB teacher load!)",
            flush=True,
        )
        teacher_meta: dict[str, Any] = {
            "top_k": int(args.top_k),
            "seq_len": corpus_seq_len,
            "n_train_seqs": needed_seqs,
            "n_val_seqs": int(val_tokens.shape[0]),
            "shard_seqs": shard_seqs,
            "n_shards": n_needed_shards,
            "val_path": str(val_shard_p),
            "shard_paths": [str(p) for p in expected_shards],
        }
    else:
        guard.check_and_maybe_exit({"completed_runs": completed_runs, "stage": "before_teacher_shards"})
        teacher_bsz = max(1, (8 * 512) // corpus_seq_len)
        print(
            f"[stage5.2] Loading {model_id} BF16 teacher on CPU to build {needed_seqs * corpus_seq_len:,} tokens "
            f"({n_needed_shards} shards, seq_len={corpus_seq_len}, batch_sz={teacher_bsz}) of Top-{args.top_k}+tail sparse logits ...",
            flush=True,
        )
        ref_cpu = AutoModelForCausalLM.from_pretrained(snap_path, dtype=torch.bfloat16)
        ref_cpu.eval()
        teacher_meta = streamed_build_sparse_teacher_shards(
            ref_cpu_model=ref_cpu,
            train_tokens=train_tokens[:needed_seqs],
            val_tokens=val_tokens,
            shard_dir=shard_dir,
            top_k=int(args.top_k),
            shard_seqs=shard_seqs,
            device=device,
            layer_stream=is_7b,
            batch_sz=teacher_bsz,
        )
        del ref_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        guard.save_resume_state({"completed_runs": completed_runs, "teacher_shards_ready": n_needed_shards})
    if args.prepare_teacher_only:
        guard.save_resume_state({"completed_runs": completed_runs, "teacher_shards_ready": n_needed_shards}, status="completed")
        return

    # Optional 7B Peak VRAM & Throughput Probe
    if args.probe_7b_vram:
        probe_run = run_list[0]
        rcfg = catalog[probe_run]
        base_ckpt_dir = base_ckpt_root / model_slug / str(rcfg["base_ckpt_run"])
        print(f"\n[stage5.2-probe] Peak VRAM & speed probe ({args.qat_mode}) on {model_slug}/{probe_run} ...", flush=True)
        q_model, _ = _load_ckpt_lean(snap_path, base_ckpt_dir, device=device)
        rot_tensors = _read_rotation_tensors_from_ckpt(base_ckpt_dir)
        folded_sd = _load_folded_state_dict_cpu(model_slug, cache_root=cache_root) if str(args.qat_mode) == "e2e_group_ste" else None
        stream = SparseTeacherShardStream(
            shard_paths=[Path(p) for p in teacher_meta["shard_paths"]],
            val_path=Path(teacher_meta["val_path"]),
        )
        bs = int(args.microbatch or (1 if (is_7b and corpus_seq_len >= 1024) else rcfg["default_microbatch"]))
        ga = int(args.grad_accum or (4 if (is_7b and corpus_seq_len >= 1024) else rcfg["default_grad_accum"]))
        p_steps = 18 if str(args.qat_mode) == "e2e_group_ste" else 10
        p_cfg = PackedQATConfig(
            total_tokens=p_steps * bs * ga * corpus_seq_len,
            microbatch_size=bs,
            grad_accum=ga,
            seq_len=corpus_seq_len,
            qat_mode=str(args.qat_mode),
            lr_scales=float(args.lr_scales) * float(rcfg["lr_mult"]),
            lr_norms=float(args.lr_norms) * float(rcfg["lr_mult"]),
            lr_codebook=float(args.lr_codebook) * float(rcfg["lr_mult"]),
            lr_gammas=float(args.lr_gammas) * float(rcfg["lr_mult"]),
            e2e_ste_lr_u=float(args.e2e_ste_lr_u or rcfg["e2e_ste_lr_u"]),
            e2e_ste_alpha=float(args.e2e_ste_alpha),
            e2e_ste_group_steps=1 if str(args.qat_mode) == "e2e_group_ste" else 0,
            e2e_ste_warmup_p_steps=0,
            pv_group_layers=int(args.pv_group_layers or rcfg["pv_group_layers"]),
            lr_group_u=float(args.lr_group_u or rcfg["lr_group_u"]),
            group_sd_alpha=float(args.group_sd_alpha),
            group_sd_alpha_fallback=float(args.group_sd_alpha_fallback),
            lora_rank=int(args.lora_rank or rcfg["lora_rank"]),
            lr_lora=float(args.lr_lora) * float(rcfg["lr_mult"]),
            pv_n_v_rounds=1,
            sd_alpha=float(args.sd_alpha),
            sd_alpha_fallback=float(args.sd_alpha_fallback),
            sd_cd_iters=int(args.sd_cd_iters),
            hessian_seqs=8,
            hessian_cache_dir=str(teacher_cache_root / "_lchol_tmp"),
            train_codebook=bool(rcfg["train_codebook"]),
            train_gammas=bool(rcfg["train_gammas"]),
            scale_anchor_wd=float(args.scale_anchor_wd),
            val_every=4,
            val_max_seqs=min(16, int(val_tokens.shape[0])),
            lm_head_chunk_tokens=int(args.lm_head_chunk_tokens),
        )
        res = run_packed_sparse_qat(
            q_model,
            stream,
            p_cfg,
            device=device,
            folded_state_dict=folded_sd,
            cayley_r1=rot_tensors["cayley_r1"],
            cayley_r2=rot_tensors["cayley_r2"],
        )
        stream.close()
        del folded_sd
        parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
        print(
            f"[stage5.2-probe] RESULT mode={p_cfg.qat_mode} bs={bs}x{ga}x{corpus_seq_len} "
            f"grp={p_cfg.pv_group_layers} lr_u={p_cfg.e2e_ste_lr_u:.1e}: "
            f"peak_vram={res['peak_vram_gib']:.2f} GiB | {res['tokens_per_sec']:.0f} tok/s "
            f"| val_kl {res['val_kl_start']:.4f}->{res['val_kl_end']:.4f} "
            f"| flips={res['total_code_flips']:,} ({res['cumulative_flip_pct']:.3f}%) "
            f"| L0_parity={parity['max_abs_diff']:.2e}",
            flush=True,
        )
        del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return

    # Load full-split zero-shot items & FP16 reference flags for exact Stage 5.1 apples-to-apples evaluation
    if args.mcq_5:
        task_items = {
            "arc_easy": load_zero_shot_items("arc_easy", max_items=None, seed=SEED),
            "arc_challenge": load_zero_shot_items("arc_challenge", max_items=None, seed=SEED),
            "hellaswag": load_zero_shot_items("hellaswag", max_items=1000, seed=SEED),
            "piqa": load_zero_shot_items("piqa", max_items=None, seed=SEED),
            "winogrande": load_zero_shot_items("winogrande", max_items=None, seed=SEED),
        }
    else:
        task_items = {
            "lambada": load_zero_shot_items("lambada", max_items=1000, seed=SEED),
            "piqa": load_zero_shot_items("piqa", max_items=None, seed=SEED),
            "arc_easy": load_zero_shot_items("arc_easy", max_items=None, seed=SEED),
            "hellaswag": load_zero_shot_items("hellaswag", max_items=1000, seed=SEED),
        }
    ref_flags_path = (base_ckpt_root.parent / model_slug / "_ref_zs_flags.json") if args.base_ckpt_root else (STAGE5_ROOT / model_slug / "_ref_zs_flags.json")
    ref_zs_flags: dict[str, list[bool]] | None = None
    if ref_flags_path.exists():
        raw_fl = json.loads(ref_flags_path.read_text(encoding="utf-8"))
        ref_zs_flags = {str(k): [bool(x) for x in v] for k, v in raw_fl.items()}
        if any(len(ref_zs_flags.get(t, [])) != len(task_items[t]) for t in task_items):
            ref_zs_flags = None

    for run_id in run_list:
        guard.check_and_maybe_exit({"completed_runs": completed_runs, "next_run": run_id})
        rcfg = catalog[run_id]
        out_json = out_dir / f"{run_id}.json"
        ckpt_dir = ckpt_out_root / model_slug / run_id
        if out_json.exists() and (ckpt_dir / "manifest.json").exists() and not args.force:
            print(f"[skip] {model_slug}/{run_id} already completed", flush=True)
            if run_id not in completed_runs:
                completed_runs.append(run_id)
            continue

        t_run = time.perf_counter()
        print("\n========================================================================", flush=True)
        print(f"[stage5.2] STARTING {model_slug} :: {run_id}", flush=True)
        print(f"  {rcfg['desc']}", flush=True)
        print("========================================================================", flush=True)

        # 1. Warm-start from Stage 5.1 checkpoint OR build Run D 1.5625 bpd PTQ init
        ptq_init_meta: dict[str, Any] | None = None
        if rcfg["from_ptq_init"]:
            q_model, rot_tensors, ptq_init_meta = _load_or_build_ptq_init_for_run_d(
                snap_path=snap_path,
                model_id=model_id,
                model_rev=model_rev,
                model_slug=model_slug,
                run_cfg=rcfg,
                splits=splits,
                tokenizer=tokenizer,
                task_items=task_items,
                ref_zs_flags=ref_zs_flags,
                device=device,
            )
        else:
            base_ckpt_dir = base_ckpt_root / model_slug / str(rcfg["base_ckpt_run"])
            if not (base_ckpt_dir / "manifest.json").exists():
                raise FileNotFoundError(f"Missing Stage 5.1 base checkpoint: {base_ckpt_dir}")
            print(f"[stage5.2] Warm-starting from Stage 5.1 checkpoint: {base_ckpt_dir}", flush=True)
            q_model, _ = _load_ckpt_lean(snap_path, base_ckpt_dir, device=device)
            rot_tensors = _read_rotation_tensors_from_ckpt(base_ckpt_dir)

        assert rot_tensors["signs_mlp"] is not None, "Missing signs_mlp in base checkpoint!"
        cb_before = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()

        # 2. Run Stage 5.2 QAT (default: `e2e_group_ste` LDLQ-Anchored Direct E2E Group STE + Global FP8 P-Polish)
        n_tokens = int(args.tokens or rcfg["default_tokens"])
        lr_m = float(rcfg["lr_mult"])
        bs = int(args.microbatch or (1 if (is_7b and corpus_seq_len >= 1024) else rcfg["default_microbatch"]))
        ga = int(args.grad_accum or (4 if (is_7b and corpus_seq_len >= 1024) else rcfg["default_grad_accum"]))
        resume_pt_file = teacher_cache_root / f"_resume_{model_slug}_{run_id}_{guard.semantic_lineage_sha256[:8]}.pt"
        qat_cfg = PackedQATConfig(
            total_tokens=n_tokens,
            microbatch_size=bs,
            grad_accum=ga,
            seq_len=corpus_seq_len,
            qat_mode=str(args.qat_mode),
            lr_scales=float(args.lr_scales) * lr_m,
            lr_norms=float(args.lr_norms) * lr_m,
            lr_codebook=float(args.lr_codebook) * lr_m,
            lr_gammas=float(args.lr_gammas) * lr_m,
            e2e_ste_lr_u=float(args.e2e_ste_lr_u or rcfg["e2e_ste_lr_u"]),
            e2e_ste_alpha=float(args.e2e_ste_alpha),
            e2e_ste_warmup_p_steps=int(rcfg.get("e2e_ste_warmup_p_steps", 0)),
            pv_group_layers=int(args.pv_group_layers or rcfg["pv_group_layers"]),
            lr_group_u=float(args.lr_group_u or rcfg["lr_group_u"]),
            group_sd_alpha=float(args.group_sd_alpha),
            group_sd_alpha_fallback=float(args.group_sd_alpha_fallback),
            lora_rank=int(args.lora_rank or rcfg["lora_rank"]),
            lr_lora=float(args.lr_lora) * lr_m,
            pv_n_v_rounds=int(args.pv_n_v_rounds or rcfg["pv_n_v_rounds"]),
            sd_alpha=float(args.sd_alpha),
            sd_alpha_fallback=float(args.sd_alpha_fallback),
            sd_cd_iters=int(args.sd_cd_iters),
            hessian_seqs=int(args.hessian_seqs),
            hessian_cache_dir=str(teacher_cache_root / "_lchol_tmp"),
            lr_latent=float(args.lr_latent) * lr_m,
            kl_weight=float(args.kl_weight),
            ce_weight=float(args.ce_weight),
            train_codebook=bool(rcfg["train_codebook"]),
            train_gammas=bool(rcfg["train_gammas"]),
            enable_latent_ste=not bool(args.disable_latent_ste),
            latent_on_gpu=bool(rcfg["latent_on_gpu"]) and (not bool(args.force_cpu_latent)),
            reassign_every=int(args.reassign_every),
            cd_iters=int(args.cd_iters),
            cd_hysteresis=float(args.cd_hysteresis),
            fp8_ste_frac=float(args.fp8_ste_frac),
            fp8_snap_frac=float(args.fp8_snap_frac),
            scale_anchor_wd=float(args.scale_anchor_wd),
            latent_proximal_wd=float(args.latent_proximal_wd),
            val_every=int(args.val_every),
            val_max_seqs=min(int(args.val_max_seqs), int(val_tokens.shape[0])),
            lm_head_chunk_tokens=int(args.lm_head_chunk_tokens),
            resume_ckpt_path=str(resume_pt_file),
        )

        # Pick only the shard paths covering this run cleanly (wrapping if needed)
        n_sh_need = min(
            len(teacher_meta["shard_paths"]),
            max(1, (n_tokens + shard_seqs * corpus_seq_len - 1) // (shard_seqs * corpus_seq_len)),
        )
        stream = SparseTeacherShardStream(
            shard_paths=[Path(p) for p in teacher_meta["shard_paths"][:n_sh_need]],
            val_path=Path(teacher_meta["val_path"]),
        )
        folded_sd = _load_folded_state_dict_cpu(model_slug, cache_root=cache_root) if str(args.qat_mode) == "e2e_group_ste" else None

        def _stop_cb() -> str | None:
            r = guard.stop_reason()
            if r is not None:
                guard.save_resume_state(
                    {"completed_runs": completed_runs, "active_run": run_id, "resume_pt": str(resume_pt_file)},
                    status="paused_budget_or_stop",
                    reason=r,
                )
            return r

        qat_metrics = run_packed_sparse_qat(
            q_model,
            stream,
            qat_cfg,
            device=device,
            folded_state_dict=folded_sd,
            cayley_r1=rot_tensors["cayley_r1"],
            cayley_r2=rot_tensors["cayley_r2"],
            stop_check_fn=_stop_cb,
        )
        stream.close()
        del folded_sd
        gc.collect()

        # Verify K4 codebook bit-exact invariance when train_codebook=False!
        cb_after = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()
        cb_max_diff = float((cb_after - cb_before).abs().max().item())
        if not rcfg["train_codebook"]:
            assert cb_max_diff == 0.0, f"CRITICAL: K4 codebook drifted by {cb_max_diff} despite train_codebook=False!"

        # Verify strict 0.0 dense-vs-packed L0 parity!
        parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
        print(
            f"  [parity] Dense vs Packed L0 max_abs={parity['max_abs_diff']:.3e} | "
            f"codebook_max_delta={cb_max_diff:.5f}",
            flush=True,
        )
        assert parity["max_abs_diff"] == 0.0, f"Expected exact 0.0 L0 parity, got {parity}"

        # 3. Full-split Stage 5.1-identical evaluation
        ev = _evaluate_full_protocol(q_model, tokenizer, splits, task_items, ref_zs_flags, device=device)
        sz = _packed_model_size_gib(q_model)

        # 4. Save reusable packed checkpoint (`lattice_llm_packed_ckpt_v1`, never overwriting Stage 5.1!)
        ckpt_metrics = {
            "wt2_ppl": round(float(ev["wt2"]["ppl"]), 4),
            "wt2_ppl_c2048_half": round(float(ev["wt2"]["ppl_second_half"]), 4),
            "c4_ppl": round(float(ev["c4"]["ppl"]), 4),
            "s4096_ppl": round(float(ev["s4096"]["ppl"]), 4),
            "zs_avg_pct": ev["zs_avg_pct"],
            "vram_packed_total_gib": sz["packed_total_gib"],
            "qat_tokens_trained": qat_metrics["tokens_trained"],
            "qat_val_kl_start": qat_metrics["val_kl_start"],
            "qat_val_kl_end": qat_metrics["val_kl_end"],
        }
        manifest = save_packed_checkpoint(
            q_model=q_model,
            ckpt_dir=ckpt_dir,
            model_id=model_id,
            model_rev=model_rev,
            run_id=run_id,
            spec=rcfg["spec"],
            signs_r1=rot_tensors["signs_r1"],
            signs_mlp=rot_tensors["signs_mlp"],
            probe_tokens=splits.probe_tokens,
            metrics=ckpt_metrics,
            cayley_r1=rot_tensors["cayley_r1"],
            cayley_r2=rot_tensors["cayley_r2"],
            trained_codebook_mirror_dir=None,  # Respect strict Stage 5.2 write boundary!
            device=device,
        )
        manifest_sha = hashlib.sha256((ckpt_dir / "manifest.json").read_bytes()).hexdigest()

        record: dict[str, Any] = {
            "run_id": run_id,
            "model_id": model_id,
            "model_rev": model_rev,
            "desc": rcfg["desc"],
            "base_ckpt_run": rcfg["base_ckpt_run"] or "s5_k4_3st_1.56b_ptq_init",
            "bpd_code": rcfg["bpd_code"],
            "bpd_scale": rcfg["bpd_scale"],
            "bpd_eff": rcfg["bpd_eff"],
            "train_codebook": rcfg["train_codebook"],
            "train_gammas": rcfg["train_gammas"],
            "codebook_max_delta": round(cb_max_diff, 6),
            "wt2": ev["wt2"],
            "c4": ev["c4"],
            "s4096": ev["s4096"],
            "zero_shot": ev["zero_shot"],
            "zs_avg_pct": ev["zs_avg_pct"],
            "packed_body_gib": sz["packed_body_gib"],
            "packed_total_gib": sz["packed_total_gib"],
            "parity_dense_vs_packed": parity,
            "qat_metrics": qat_metrics,
            "ptq_init_summary": (
                {
                    "wt2_ppl": ptq_init_meta["wt2"]["ppl"],
                    "wt2_half": ptq_init_meta["wt2"]["ppl_second_half"],
                    "c4_ppl": ptq_init_meta["c4"]["ppl"],
                    "s4096_ppl": ptq_init_meta["s4096"]["ppl"],
                    "zs_avg_pct": ptq_init_meta["zs_avg_pct"],
                }
                if ptq_init_meta and "wt2" in ptq_init_meta
                else None
            ),
            "corpus_audit_sha256": corpus_audit["train_tokens_sha256"],
            "corpus_overlap_32tok": (
                corpus_audit["decontamination_verified"]["base_32tok_overlaps"]
                if "decontamination_verified" in corpus_audit
                else corpus_audit["overlap_32tok_verified"]["total_exact_overlaps"]
            ),
            "semantic_lineage_sha256": guard.semantic_lineage_sha256,
            "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)).replace("\\", "/") if ckpt_dir.is_relative_to(REPO_ROOT) else str(ckpt_dir),
            "has_cayley_r2": bool(manifest["rotations"]["has_cayley_r2"]),
            "manifest_sha256": manifest_sha,
            "eval_wall_s": ev["eval_wall_s"],
            "total_wall_s": round(time.perf_counter() - t_run, 2),
        }
        _atomic_write_json(out_json, record)
        if resume_pt_file.exists():
            resume_pt_file.unlink(missing_ok=True)
        if run_id not in completed_runs:
            completed_runs.append(run_id)
        guard.save_resume_state({"completed_runs": completed_runs})

        print(
            f"\n[stage5.2 DONE] {model_slug}/{run_id}: "
            f"WT2={ev['wt2']['ppl']:.4f} (half={ev['wt2']['ppl_second_half']:.4f}) | "
            f"C4={ev['c4']['ppl']:.4f} | S4096={ev['s4096']['ppl']:.4f} | "
            f"ZS={ev['zs_avg_pct']}% | val_kl {qat_metrics['val_kl_start']:.4f}->{qat_metrics['val_kl_end']:.4f} | "
            f"flips={qat_metrics['total_code_flips']:,} ({qat_metrics['cumulative_flip_pct']:.2f}%) | "
            f"peak_vram={qat_metrics['peak_vram_gib']:.2f} GiB | wall={record['total_wall_s']}s",
            flush=True,
        )

        del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    holdout_sha_after = sha256_file(RESULTS_ROOT / ".holdout_manifest.json")
    assert holdout_sha_after == holdout_sha_before, "Read-only results/.holdout_manifest.json mutated!"
    guard.save_resume_state({"completed_runs": completed_runs}, status="completed")


def _load_json_if_exists(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _fmt_f(val: Any, nd: int = 4) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    return f"{float(val):.{nd}f}"


def _fmt_delta(after: Any, before: Any, nd: int = 4, pct: bool = False) -> str:
    if after is None or before is None:
        return "—"
    d = float(after) - float(before)
    sign = "+" if d >= 0 else ""
    suf = " pp" if pct else ""
    return f"{sign}{d:.{nd}f}{suf}"


def build_stage5_2_scorecard() -> Path:
    """Generate `results/stage5/stage5_2_scorecard.md` comparing Stage 5.1 PTQ vs Stage 5.2 QAT vs llama.cpp."""
    lines: list[str] = [
        "# Stage 5.2 Scorecard — Sparse-Logit Multi-Million-Token LDLQ-Anchored Direct E2E Group STE QAT",
        "",
        "> **Protocol**: Exact Stage 5.1 frozen holdout splits (`WT2 Full`, `WT2 Half c=2048`, `C4 Val`, `S=4096`, "
        "`LAMBADA 1000`, `PIQA 1838`, `ARC-E 2376`, `HellaSwag 1000`). Streamed Top-128+tail pure sparse teacher KL "
        "(`ce_weight=0.0`, `< 0.25 GiB` active teacher RAM), LDLQ-Anchored Sub-Cell Direct E2E Group STE "
        "(Voronoi-safe FP16-anchored `u_lat`, smooth FP32 continuous scales + suffix `codebook`/`gammas` co-adaptation "
        "during sequential bottom-to-top `GroupSTE` with depth-tapered output group & strict monotone `val_kl` guard -> "
        "global OCP FP8 E4M3FN `P_final` polish + exact FP8 scale lock). Zero-multiply `K(4)` codebook strictly frozen "
        "(`0.0` drift); `8D-MultiShell-128` jointly refines centroids & gammas.",
        "",
    ]

    corpus_audit = _load_json_if_exists(QAT_OUT_ROOT / "corpus_holdout_audit.json")
    if corpus_audit is not None:
        ov = corpus_audit.get("overlap_32tok_verified", {})
        lines.extend(
            [
                "## Holdout Contamination & Corpus Audit",
                f"- **QAT Corpus**: `{corpus_audit['train_tokens_count']:,}` train tokens + `{corpus_audit['val_tokens_count']:,}` disjoint val tokens "
                f"(50/50 C4-train `{corpus_audit['sources']['c4_train_docs']}` docs + FineWeb-Edu `{corpus_audit['sources']['fineweb_edu_train_docs']}` docs, "
                f"seed `{corpus_audit['seed']}`).",
                f"- **32-Token Exact Holdout Overlaps** vs `WT2 test`, `C4 val`, `S=4096`: **`{ov.get('total_exact_overlaps', 'ERR')}`** "
                f"(dropped `{corpus_audit['dropped_overlap_seqs']}` candidate sequences during pre-filtering; `results/.holdout_manifest.json` untouched).",
                f"- **Train Corpus SHA-256**: `{corpus_audit['train_tokens_sha256']}`",
                "",
            ]
        )

    llama_all = _load_json_if_exists(STAGE5_ROOT / "llama_cpp_baselines.json") or {}

    for model_id in ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B"):
        slug = model_id.replace("/", "__")
        s51_dir = STAGE5_ROOT / slug
        s52_dir = QAT_OUT_ROOT / slug
        if not s52_dir.exists():
            continue

        fp16_ref = _load_json_if_exists(s51_dir / "s5_fp16_ref.json")
        lines.append(f"## {model_id}")
        lines.append("")
        lines.append(
            "| Method | bpd / bpw | WT2 Full | WT2 Half (c2048) | C4 Val | S=4096 | "
            "LAMBADA | PIQA | ARC-E | HellaSwag | ZS Avg | Δ WT2 Half vs 5.1 | Δ ZS vs 5.1 | "
            "Tokens | Flips % | Peak VRAM | Wall |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )

        def _extract_metrics(rec: dict[str, Any]) -> dict[str, Any]:
            if "metrics" in rec and isinstance(rec["metrics"], dict):
                m = rec["metrics"]
                return {
                    "wt2_f": m.get("wikitext2_ppl"),
                    "wt2_h": m.get("wikitext2_ppl_c2048_half"),
                    "c4_p": m.get("c4_val_ppl"),
                    "s4_p": m.get("s4096_ppl"),
                    "zs": m.get("zero_shot") or {},
                    "zsa": m.get("zs_avg_pct"),
                }
            return {
                "wt2_f": (rec.get("wt2") or {}).get("ppl"),
                "wt2_h": (rec.get("wt2") or {}).get("ppl_second_half"),
                "c4_p": (rec.get("c4") or {}).get("ppl"),
                "s4_p": (rec.get("s4096") or {}).get("ppl"),
                "zs": rec.get("zero_shot") or {},
                "zsa": rec.get("zs_avg_pct"),
            }

        def _row_from_json(label: str, bpd_s: str, rec: dict[str, Any], base_rec: dict[str, Any] | None = None) -> str:
            cur = _extract_metrics(rec)
            bas = _extract_metrics(base_rec) if base_rec is not None else {}
            zs = cur["zs"]
            lam = (zs.get("lambada") or {}).get("accuracy")
            piq = (zs.get("piqa") or {}).get("accuracy")
            arc = (zs.get("arc_easy") or {}).get("accuracy")
            hel = (zs.get("hellaswag") or {}).get("accuracy")
            qm = rec.get("qat_metrics") or {}
            toks_s = f"{qm['tokens_trained'] / 1e6:.2f}M" if "tokens_trained" in qm else "—"
            flip_s = f"{qm['cumulative_flip_pct']:.2f}%" if "cumulative_flip_pct" in qm else "—"
            vram_s = f"{qm['peak_vram_gib']:.2f} GiB" if "peak_vram_gib" in qm else "—"
            wall_s = f"{rec['total_wall_s'] / 60.0:.1f}m" if "total_wall_s" in rec else "—"
            dw = _fmt_delta(cur["wt2_h"], bas.get("wt2_h"), 4)
            dz = _fmt_delta(cur["zsa"], bas.get("zsa"), 2, pct=True)
            return (
                f"| {label} | {bpd_s} | {_fmt_f(cur['wt2_f'])} | {_fmt_f(cur['wt2_h'])} | {_fmt_f(cur['c4_p'])} | {_fmt_f(cur['s4_p'])} | "
                f"{_fmt_f(lam * 100 if lam is not None else None, 2)}% | "
                f"{_fmt_f(piq * 100 if piq is not None else None, 2)}% | "
                f"{_fmt_f(arc * 100 if arc is not None else None, 2)}% | "
                f"{_fmt_f(hel * 100 if hel is not None else None, 2)}% | "
                f"{_fmt_f(cur['zsa'], 2)}% | {dw} | {dz} | {toks_s} | {flip_s} | {vram_s} | {wall_s} |"
            )

        if fp16_ref is not None:
            lines.append(_row_from_json("BF16 Reference", "16.00", fp16_ref))

        pairs = (
            [("s5_ms8d_2.06b_cayley_e2e", "s5_ms8d_2.06b_qat", "2.0625", "8D-MS-128")]
            if "3B" in model_id
            else [
                ("s5_ms8d_2.06b_cayley_e2e", "s5_ms8d_2.06b_qat", "2.0625", "Run A: 8D-MS-128"),
                ("s5_k4_4st_2.06b_cayley_e2e", "s5_k4_4st_2.06b_qat", "2.0625", "Run B: 4x K(4) [0-mul]"),
                ("s5_k4_5st_2.56b_cayley_e2e", "s5_k4_5st_2.56b_qat", "2.5625", "Run C: 5x K(4) [0-mul]"),
                ("s5_k4_3st_1.56b_ptq_init", "s5_k4_3st_1.56b_qat", "1.5625", "Run D: 3x K(4) [0-mul]"),
            ]
        )

        for base_id, qat_id, bpd_s, nice in pairs:
            base_rec = _load_json_if_exists(s51_dir / f"{base_id}.json") or _load_json_if_exists(s52_dir / f"{base_id}.json")
            qat_rec = _load_json_if_exists(s52_dir / f"{qat_id}.json")
            if base_rec is not None:
                lines.append(_row_from_json(f"{nice} (5.1 PTQ)", bpd_s, base_rec))
            if qat_rec is not None:
                lines.append(_row_from_json(f"**{nice} (5.2 QAT)**", f"**{bpd_s}**", qat_rec, base_rec=base_rec))

        # Side-by-side llama.cpp base GGUF baselines (WT2 Half c=2048 reference!)
        ll_m = (llama_all.get("models") or {}).get(model_id) or {}
        for qname, ent in ll_m.items():
            if not isinstance(ent, dict):
                continue
            bpw = ent.get("bpw_total_file")
            pp = ent.get("perplexity") or {}
            ppl_h = pp.get("wt2_ppl_llamacpp_c2048")
            if ppl_h is None:
                continue
            lines.append(
                f"| `llama.cpp` {qname} (base GGUF) | {_fmt_f(bpw, 2)} | — | {_fmt_f(ppl_h)} | — | — | "
                f"— | — | — | — | — | — | — | — | — | — | — |"
            )

        lines.append("")
        lines.append(f"### Exported {model_id} QAT Checkpoints & Parity")
        lines.append("")
        lines.append("| Run ID | Checkpoint Path | Parity L0 (FP32) | Cayley R2 | K4 CB Drift | Body GiB | Manifest SHA-256 (12) |")
        lines.append("|---|---|---:|---|---:|---:|---|")
        for _, qat_id, _, _ in pairs:
            qat_rec = _load_json_if_exists(s52_dir / f"{qat_id}.json")
            if qat_rec is None:
                continue
            par = (qat_rec.get("parity_dense_vs_packed") or {}).get("max_abs_diff")
            msha = str(qat_rec.get("manifest_sha256", ""))[:12]
            lines.append(
                f"| `{qat_id}` | `{qat_rec.get('checkpoint_dir', '')}` | `{par}` | "
                f"`{qat_rec.get('has_cayley_r2')}` | `{qat_rec.get('codebook_max_delta', 0.0)}` | "
                f"{_fmt_f(qat_rec.get('packed_body_gib'), 3)} | `{msha}` |"
            )
        lines.append("")

    out_md = STAGE5_ROOT / "stage5_2_scorecard.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[stage5.2] Wrote scorecard: {out_md}", flush=True)
    return out_md


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 5.2 Sparse-Logit Multi-Million-Token Packed STE-QAT Frontier")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B"])
    ap.add_argument("--model-id", type=str, default=None, help="Single model ID override (e.g. Qwen/Qwen2.5-7B-Instruct)")
    ap.add_argument("--corpus-dir", type=Path, default=None, help="Optional sealed 50/50 Hybrid corpus directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional QAT output root directory")
    ap.add_argument("--base-ckpt-root", type=Path, default=None, help="Optional Stage 5.1 checkpoint root")
    ap.add_argument("--cache-root", type=Path, default=None, help="Optional cache root override")
    ap.add_argument("--teacher-dir", type=Path, default=None, help="Optional explicit Top-K teacher shard directory")
    ap.add_argument("--all-teacher-shards", action="store_true", help="Extract all corpus shards into teacher-dir")
    ap.add_argument("--mcq-5", action="store_true", help="Evaluate 5-task 0-shot MCQ (ARC-E/ARC-C/HellaSwag/PIQA/WinoGrande)")
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--tokens", type=int, default=None, help="Override tokens trained per run")
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--qat-mode", choices=["e2e_group_ste", "group_pv_sd_ldlq", "pv_sd_ldlq", "adafactor_ste"], default="e2e_group_ste")
    ap.add_argument("--microbatch", type=int, default=None, help="Override microbatch size (default: 4 on 3B, 1 on 7B)")
    ap.add_argument("--grad-accum", type=int, default=None, help="Override grad accum (default: 2 on 3B, 8 on 7B)")
    ap.add_argument("--lm-head-chunk-tokens", type=int, default=256)
    ap.add_argument("--lr-scales", type=float, default=2.5e-3)
    ap.add_argument("--lr-norms", type=float, default=6.0e-4)
    ap.add_argument("--lr-codebook", type=float, default=1.2e-3)
    ap.add_argument("--lr-gammas", type=float, default=1.5e-3)
    ap.add_argument("--e2e-ste-lr-u", type=float, default=None, help="Override e2e_group_ste u_lat LR (default: 3.5e-3 3B, 3.0e-3 7B)")
    ap.add_argument("--e2e-ste-alpha", type=float, default=0.9, help="LDLQ-anchored sub-cell residual weight alpha")
    ap.add_argument("--pv-group-layers", type=int, default=None, help="Override active layers per full-rank group (default: 6 on 3B, 2 on 7B)")
    ap.add_argument("--lr-group-u", type=float, default=None, help="Override legacy group_pv_sd_ldlq AdamW LR")
    ap.add_argument("--group-sd-alpha", type=float, default=1.0)
    ap.add_argument("--group-sd-alpha-fallback", type=float, default=0.70)
    ap.add_argument("--lora-rank", type=int, default=None, help="Override rsLoRA rank (default: 128 on 3B, 96 on 7B)")
    ap.add_argument("--lr-lora", type=float, default=5.5e-4)
    ap.add_argument("--pv-n-v-rounds", type=int, default=None, help="Override Phase-1 V-rounds (default: 3; 4 on Run D)")
    ap.add_argument("--sd-alpha", type=float, default=1.75)
    ap.add_argument("--sd-alpha-fallback", type=float, default=1.15)
    ap.add_argument("--sd-cd-iters", type=int, default=1)
    ap.add_argument("--hessian-seqs", type=int, default=16)
    ap.add_argument("--lr-latent", type=float, default=2.0e-3)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--reassign-every", type=int, default=32)
    ap.add_argument("--cd-iters", type=int, default=1)
    ap.add_argument("--cd-hysteresis", type=float, default=1e-4)
    ap.add_argument("--fp8-ste-frac", type=float, default=0.75)
    ap.add_argument("--fp8-snap-frac", type=float, default=0.88)
    ap.add_argument("--scale-anchor-wd", type=float, default=0.01)
    ap.add_argument("--latent-proximal-wd", type=float, default=0.02)
    ap.add_argument("--val-every", type=int, default=32)
    ap.add_argument("--val-max-seqs", type=int, default=64)
    ap.add_argument("--disable-latent-ste", action="store_true")
    ap.add_argument("--force-cpu-latent", action="store_true")
    ap.add_argument("--prepare-corpus-only", action="store_true")
    ap.add_argument("--prepare-teacher-only", action="store_true")
    ap.add_argument("--probe-7b-vram", action="store_true")
    ap.add_argument("--scorecard-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    add_anytime_args(ap)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.scorecard_only:
        build_stage5_2_scorecard()
        return

    model_ids = [args.model_id] if args.model_id else list(args.models)
    for model_id in model_ids:
        run_stage5_2_model(model_id=model_id, runs=args.runs, args=args)

    if args.out_dir is None and not args.prepare_corpus_only and not args.prepare_teacher_only and not args.probe_7b_vram:
        build_stage5_2_scorecard()


if __name__ == "__main__":
    main()
