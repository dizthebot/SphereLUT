"""Phase 2 Milestone M2a: Empirical QAT Smoke Gate & bf16_ref Batched Throughput Probe.

Executes in cleanly isolated stages (`--stage pfinal|export_ppl|smoke|bf16_probe|summary`) so that
`smoke` and `bf16_probe` run in fresh Python processes with ZERO PyTorch CUDA initialization:

  1. `pfinal`: Copies (never mutates!) the parked 4/40 Qwen3-14B Group-STE resume checkpoint
     (`val_kl=0.093735`), marks `completed_groups=40` in the copy, and runs Global FP8-STE
     `P_final` polish (scales + RMSNorms + q_norm/k_norm + shared gammas, exact FP8 scale lock,
     frozen algebraic K(4) codebook `0.0` drift, `cpu_embed_tokens=True`, `peak_vram <= 12.5 GiB`).
     Saves packed checkpoint to `results/v2_2/ckpt_qwen3_14b_k4_5st_m2a_pfinal/`.
  2. `export_ppl`: Exports `.slm` v1 binaries (`--with-kvhist`) for both `PTQ-only` and
     `parked+P_final`, and evaluates layer-streamed WT2 (full + second-half) & C4 (64 blocks)
     perplexity for `bf16_ref`, `spherelut_ptq`, and `spherelut_parked_pfinal`.
  3. `smoke` (no PyTorch): Evaluates all 5 models (`spherelut_ptq`, `spherelut_parked_pfinal`,
     `llamacpp_iq2_xs`, `llamacpp_q2_k`, `llamacpp_q4_k_m`) at `T = 0` on 50 evenly-spaced
     GSM8K (`enable_thinking=false`, `max_tokens=512`) and 50 level-stratified MATH-500
     (`enable_thinking=true`, `max_tokens=4096`, 10 items per level 1..5). GGUF outputs are
     appended directly into `cache/v2_2/eval_state/<engine>/{gsm8k,math_500}.jsonl` so 100%
     of GGUF smoke completions are reused in M3.
  4. `bf16_probe` (no PyTorch): Benchmarks `Qwen_Qwen3-14B-bf16.gguf` via `llama-server`
     continuous batching (`-np 4, 8, 12`) to measure aggregate completion tok/s and project
     wall-clock hours for full 6 suites vs adaptive `N=100` MATH-500 (`<= 8.0h` gate).
  5. `summary`: Writes `results/v2_2/m2a_empirical_gate.{json,md}` for user review before any
     multi-hour GPU compute.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

from lattice_llm.eval_harness import mcnemar_exact_p, wilson_ci_95  # noqa: E402
from lattice_llm.math500_grader import grade_math500_response  # noqa: E402

RESEARCH_CACHE = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache")
V22_DIR = REPO_ROOT / "results" / "v2_2"
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B"
DEFAULT_TEACHER_DIR = RESEARCH_CACHE / "v22_qwen3_teacher" / "Qwen__Qwen3-14B_topk128"
DEFAULT_FOLDED_ST = RESEARCH_CACHE / "v2_2" / "folded" / "Qwen__Qwen3-14B_quarot_s20261217.safetensors"
DEFAULT_PARKED_RESUME = RESEARCH_CACHE / "v2_2" / "qat_resume" / "qwen3_14b_k4_5st_qat_resume.pt"
DEFAULT_PFINAL_RESUME = RESEARCH_CACHE / "v2_2" / "qat_resume" / "qwen3_14b_k4_5st_m2a_pfinal_resume.pt"
DEFAULT_PTQ_CKPT = V22_DIR / "ckpt_qwen3_14b_k4_5st_hybrid_ptq"
DEFAULT_PTQ_SLM = DEFAULT_PTQ_CKPT / "qwen3_14b_k4_5st_2.56b_hybrid_ptq.slm"
DEFAULT_PFINAL_CKPT = V22_DIR / "ckpt_qwen3_14b_k4_5st_m2a_pfinal"
DEFAULT_PFINAL_SLM = DEFAULT_PFINAL_CKPT / "qwen3_14b_k4_5st_2.56b_m2a_pfinal.slm"
DEFAULT_PHASE1_DRAFT_SLM = V22_DIR / "ckpt_qwen3_0p6b_k4_8st_ptq" / "qwen3_0p6b_k4_8st_4.06b.slm"
DEFAULT_GGUF_MANIFEST = V22_DIR / "v22_models_gguf_manifest.json"
DEFAULT_EVAL_STATE_DIR = RESEARCH_CACHE / "v2_2" / "eval_state"
DEFAULT_M2A_SMOKE_DIR = RESEARCH_CACHE / "v2_2" / "m2a_smoke"
DEFAULT_OUT_JSON = V22_DIR / "m2a_empirical_gate.json"
DEFAULT_OUT_MD = V22_DIR / "m2a_empirical_gate.md"

SEED = 20261217
GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."
MATH500_SYSTEM = "You are a careful mathematics problem solver. Put your final answer within \\boxed{}."


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_gate_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schema_version": "spherelut_v2_2_m2a_empirical_gate_v1"}


def _sha256_file_fast(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_stage_pfinal(
    *,
    out_json: Path,
    pfinal_steps: int = 64,
    val_every: int = 16,
    wait_gpu_timeout: float = 1800.0,
    force: bool = False,
) -> dict[str, Any]:
    """Run Global FP8-STE P_final polish from a COPY of the parked 4/40 resume checkpoint."""
    import torch

    from lattice_llm.eval_harness import set_deterministic_env
    from lattice_llm.qat_trainer import PackedQATConfig, SparseTeacherShardStream, run_packed_sparse_qat
    from lattice_llm.streaming_7b import save_packed_checkpoint, verify_packed_vs_dense_parity
    from scripts.build_instruct_holdout_and_corpus import BASE_HOLDOUT_MANIFEST, EXPECTED_BASE_HOLDOUT_SHA256
    from scripts.v22_phase1_qwen3_parity_kg0 import _resolve_local_snapshot, wait_and_verify_gpu_quiescence
    from scripts.v22_train_qwen3_14b_qat import (
        PTQ_SPEC,
        _LazySafetensorsMap,
        _load_ckpt_lean,
        _packed_size_gib,
        _read_rotation_tensors,
    )

    rep = _load_gate_json(out_json)
    if (
        not force
        and (DEFAULT_PFINAL_CKPT / "manifest.json").is_file()
        and isinstance(rep.get("pfinal"), dict)
        and rep["pfinal"].get("passed") is True
    ):
        print(f"[m2a:pfinal] Reusing completed P_final checkpoint at {DEFAULT_PFINAL_CKPT}", flush=True)
        return rep["pfinal"]

    if not DEFAULT_PARKED_RESUME.is_file():
        raise FileNotFoundError(f"Parked 4/40 resume checkpoint missing: {DEFAULT_PARKED_RESUME}")

    parked_sha_before = _sha256_file_fast(DEFAULT_PARKED_RESUME)
    print(f"[m2a:pfinal] Parked 4/40 checkpoint SHA-256 (read-only): {parked_sha_before[:16]}...", flush=True)

    # Create a separate copy with completed_groups=40 so _run_e2e_group_ste_qat jumps straight to P_final
    if force or not DEFAULT_PFINAL_RESUME.is_file():
        ck = torch.load(DEFAULT_PARKED_RESUME, map_location="cpu", weights_only=False)
        assert str(ck.get("stage")) == "group_done", f"Unexpected parked stage: {ck.get('stage')}"
        assert int(ck.get("completed_groups", 0)) == 4, f"Unexpected parked groups: {ck.get('completed_groups')}"
        ck["completed_groups"] = 40
        ck["m2a_cloned_from_completed_groups"] = 4
        DEFAULT_PFINAL_RESUME.parent.mkdir(parents=True, exist_ok=True)
        tmp_r = DEFAULT_PFINAL_RESUME.with_suffix(".pt.tmp")
        torch.save(ck, tmp_r)
        os.replace(tmp_r, DEFAULT_PFINAL_RESUME)
        del ck
        gc.collect()
        print(f"[m2a:pfinal] Created separate P_final resume copy -> {DEFAULT_PFINAL_RESUME.name}", flush=True)

    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="m2a-pfinal")
    torch.cuda.set_per_process_memory_fraction(0.84)
    set_deterministic_env(SEED, strict_ref=True)
    assert _sha256_file_fast(BASE_HOLDOUT_MANIFEST) == EXPECTED_BASE_HOLDOUT_SHA256

    snap_dir = _resolve_local_snapshot(DEFAULT_MODEL_ID)
    model_rev = snap_dir.name
    shard_paths = sorted(DEFAULT_TEACHER_DIR.glob("train_shard_*.pt"))
    val_path = DEFAULT_TEACHER_DIR / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"Missing teacher shards in {DEFAULT_TEACHER_DIR}")

    t0 = time.perf_counter()
    print(
        f"[m2a:pfinal] Running Global FP8-STE P_final ({pfinal_steps} steps = {pfinal_steps * 4096:,} toks, "
        f"val_every={val_every}, cpu_embed_tokens=True) ...",
        flush=True,
    )
    q_model, _ = _load_ckpt_lean(snap_dir, DEFAULT_PTQ_CKPT, device="cuda", cpu_embed=True)
    rot = _read_rotation_tensors(DEFAULT_PTQ_CKPT)
    assert rot["signs_mlp"] is not None
    cb_before = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()

    # total_tokens = (40 groups * 1 step/group + pfinal_steps) * 4096 -> skips all 40 groups via resume copy, runs pfinal_steps of P_final!
    total_tokens_plan = (40 + int(pfinal_steps)) * 4096
    qat_cfg = PackedQATConfig(
        total_tokens=total_tokens_plan,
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
        e2e_ste_group_steps=1,
        pv_group_layers=1,
        train_codebook=False,
        train_gammas=True,
        cpu_embed_tokens=True,
        scale_anchor_wd=0.01,
        val_every=int(val_every),
        val_max_seqs=32,
        lm_head_chunk_tokens=128,
        resume_ckpt_path=str(DEFAULT_PFINAL_RESUME),
    )

    stream = SparseTeacherShardStream(shard_paths=shard_paths[:4], val_path=val_path)
    lazy_sd = _LazySafetensorsMap(DEFAULT_FOLDED_ST)
    torch.cuda.reset_peak_memory_stats()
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

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    cb_after = getattr(q_model, "_lattice_shared_codebook").detach().cpu().clone()
    cb_max_diff = float((cb_after - cb_before).abs().max().item())
    assert cb_max_diff == 0.0, f"CRITICAL: K(4) codebook drifted by {cb_max_diff}!"
    assert peak_vram <= 12.5, f"Peak VRAM {peak_vram} GiB exceeded 12.5 GiB cap!"

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] == 0.0, f"Dense-vs-packed L0 parity failed: {parity}"
    sz = _packed_size_gib(q_model)

    # Read val probe tokens from hybrid PTQ checkpoint's corpus for parity refs
    corpus_pt = RESEARCH_CACHE / "v2_2" / "qwen3_hybrid_corpus" / "qwen3_hybrid_corpus_4096x1024_s20261217.pt"
    cblob = torch.load(corpus_pt, map_location="cpu", weights_only=False)
    probe_tokens = cblob["val_tokens"][:4, :64].to(torch.long).contiguous()
    del cblob

    q_model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    DEFAULT_PFINAL_CKPT.mkdir(parents=True, exist_ok=True)
    save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=DEFAULT_PFINAL_CKPT,
        model_id=DEFAULT_MODEL_ID,
        model_rev=model_rev,
        run_id="qwen3_14b_k4_5st_m2a_pfinal",
        spec=PTQ_SPEC,
        signs_r1=rot["signs_r1"],
        signs_mlp=rot["signs_mlp"],
        probe_tokens=probe_tokens,
        metrics={
            "stage": "m2a_parked4_plus_pfinal",
            "pfinal_steps": int(pfinal_steps),
            "val_kl_start": float(qat_metrics["val_kl_start"]),
            "val_kl_end": float(qat_metrics["val_kl_end"]),
            "codebook_max_drift": cb_max_diff,
            "peak_vram_gib": peak_vram,
            **sz,
        },
        cayley_r2=rot["cayley_r2"],
        device="cpu",
    )
    tok_src = snap_dir / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, DEFAULT_PFINAL_CKPT / "tokenizer.json")
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    parked_sha_after = _sha256_file_fast(DEFAULT_PARKED_RESUME)
    assert parked_sha_after == parked_sha_before, "CRITICAL: Original parked 4/40 checkpoint was modified!"

    pfinal_out: dict[str, Any] = {
        "passed": True,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "pfinal_steps": int(pfinal_steps),
        "pfinal_tokens": int(pfinal_steps) * 4096,
        "peak_vram_gib": peak_vram,
        "val_kl_ptq_start": round(float(qat_metrics["val_kl_start"]), 6),
        "val_kl_after_parked4": 0.093735,
        "val_kl_after_pfinal": round(float(qat_metrics["val_kl_end"]), 6),
        "val_ce_after_pfinal": round(float(qat_metrics["val_ce_end"]), 6),
        "val_curve": qat_metrics.get("val_curve", []),
        "codebook_max_drift": cb_max_diff,
        "dense_vs_packed_l0_max_abs_diff": float(parity["max_abs_diff"]),
        "parked_4of40_sha256_preserved": parked_sha_after,
        "ckpt_dir": str(DEFAULT_PFINAL_CKPT),
        "wall_s": round(time.perf_counter() - t0, 2),
        "quiescence_preflight": quiescence,
        **sz,
    }
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["pfinal"] = pfinal_out
    _atomic_write_json(out_json, rep)
    print(
        f"[m2a:pfinal] PASS in {pfinal_out['wall_s']:.1f}s | val_kl: 0.142355 (PTQ) -> 0.093735 (L0-L3) -> "
        f"{pfinal_out['val_kl_after_pfinal']:.6f} (P_final) | peak_vram={peak_vram:.3f} GiB | cb_drift=0.0",
        flush=True,
    )
    return pfinal_out


def run_stage_export_ppl(
    *,
    out_json: Path,
    wait_gpu_timeout: float = 1800.0,
    force: bool = False,
) -> dict[str, Any]:
    """Export PTQ-only & parked+P_final .slm v1 binaries and compute WT2/C4 PPL (BF16 vs PTQ vs P_final)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lattice_llm.streaming_7b import load_splits_readonly, streamed_evaluate_perplexity
    from scripts.build_instruct_holdout_and_corpus import BASE_HOLDOUT_MANIFEST, EXPECTED_BASE_HOLDOUT_SHA256
    from scripts.v22_phase1_qwen3_parity_kg0 import _resolve_local_snapshot, wait_and_verify_gpu_quiescence
    from scripts.v22_train_qwen3_14b_qat import _load_ckpt_lean

    rep = _load_gate_json(out_json)
    raw_existing = rep.get("export_ppl")
    existing: dict[str, Any] = raw_existing if isinstance(raw_existing, dict) else {}
    if (
        not force
        and existing.get("passed") is True
        and DEFAULT_PTQ_SLM.is_file()
        and DEFAULT_PFINAL_SLM.is_file()
    ):
        print("[m2a:export_ppl] Reusing completed exports & WT2/C4 PPL measurements", flush=True)
        return existing

    wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="m2a-export-ppl")
    assert _sha256_file_fast(BASE_HOLDOUT_MANIFEST) == EXPECTED_BASE_HOLDOUT_SHA256
    snap_dir = _resolve_local_snapshot(DEFAULT_MODEL_ID)
    tok_src = snap_dir / "tokenizer.json"

    # 1. Export both .slm v1 binaries (--with-kvhist)
    exports: dict[str, dict[str, Any]] = {}
    for tag, ckpt_d, slm_p in (
        ("spherelut_ptq", DEFAULT_PTQ_CKPT, DEFAULT_PTQ_SLM),
        ("spherelut_parked_pfinal", DEFAULT_PFINAL_CKPT, DEFAULT_PFINAL_SLM),
    ):
        if tok_src.is_file() and not (ckpt_d / "tokenizer.json").is_file():
            shutil.copy2(tok_src, ckpt_d / "tokenizer.json")
        if force or not slm_p.is_file():
            t_e = time.perf_counter()
            print(f"[m2a:export] Exporting {tag} -> {slm_p.name} ...", flush=True)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(EXPORT_SCRIPT),
                    "--ckpt", str(ckpt_d),
                    "--out", str(slm_p),
                    "--with-kvhist",
                    "--device", "cuda",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Export failed for {tag} (rc={proc.returncode}):\n{proc.stderr[-3000:]}")
            print(
                f"[m2a:export] {tag}: {slm_p.stat().st_size / (1024**3):.4f} GiB in {time.perf_counter() - t_e:.1f}s",
                flush=True,
            )
        exports[tag] = {
            "slm_path": str(slm_p),
            "size_gib": round(slm_p.stat().st_size / (1024**3), 4),
            "sha256": _sha256_file_fast(slm_p),
        }

    # 2. Layer-streamed WT2 + C4 (64 blocks) perplexity on read-only base splits
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)
    splits, _ = load_splits_readonly(
        model_id=DEFAULT_MODEL_ID,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=BASE_HOLDOUT_MANIFEST,
    )

    ppl_results: dict[str, Any] = dict(existing.get("ppl") or {})

    def _eval_and_store(label: str, model_obj: Any) -> None:
        t_p = time.perf_counter()
        print(f"[m2a:ppl] Evaluating WT2 (full+half) & C4 (64 blks) for {label} ...", flush=True)
        wt2 = streamed_evaluate_perplexity(
            model_obj, splits.wt2_tokens, device="cuda", max_blocks=None, batch_size=2, layer_stream=True
        )
        c4 = streamed_evaluate_perplexity(
            model_obj, splits.c4_val_tokens, device="cuda", max_blocks=64, batch_size=2, layer_stream=True
        )
        ppl_results[label] = {
            "wt2_ppl": round(float(wt2["ppl"]), 4),
            "wt2_ppl_c2048_half": round(float(wt2["ppl_second_half"]), 4),
            "c4_ppl_64": round(float(c4["ppl"]), 4),
            "wall_s": round(time.perf_counter() - t_p, 1),
        }
        print(
            f"[m2a:ppl] {label}: WT2={ppl_results[label]['wt2_ppl']:.4f} "
            f"(half={ppl_results[label]['wt2_ppl_c2048_half']:.4f}) | "
            f"C4={ppl_results[label]['c4_ppl_64']:.4f} ({ppl_results[label]['wall_s']}s)",
            flush=True,
        )

    for label, ckpt_d in (
        ("spherelut_ptq", DEFAULT_PTQ_CKPT),
        ("spherelut_parked_pfinal", DEFAULT_PFINAL_CKPT),
    ):
        if force or label not in ppl_results:
            qm, _ = _load_ckpt_lean(snap_dir, ckpt_d, device="cpu", cpu_embed=False)
            _eval_and_store(label, qm)
            del qm
            gc.collect()
            torch.cuda.empty_cache()

    if force or "bf16_ref" not in ppl_results:
        print(f"[m2a:ppl] Loading {DEFAULT_MODEL_ID} BF16 on CPU for layer-streamed reference PPL ...", flush=True)
        bf_m = AutoModelForCausalLM.from_pretrained(
            str(snap_dir), dtype=torch.bfloat16, use_kernels=False, local_files_only=True
        )
        bf_m.eval()
        _eval_and_store("bf16_ref", bf_m)
        del bf_m
        gc.collect()
        torch.cuda.empty_cache()

    bf_wt2 = float(ppl_results["bf16_ref"]["wt2_ppl"])
    bf_c4 = float(ppl_results["bf16_ref"]["c4_ppl_64"])
    for k in ("spherelut_ptq", "spherelut_parked_pfinal"):
        ppl_results[k]["delta_wt2_vs_bf16"] = round(float(ppl_results[k]["wt2_ppl"]) - bf_wt2, 4)
        ppl_results[k]["delta_c4_vs_bf16"] = round(float(ppl_results[k]["c4_ppl_64"]) - bf_c4, 4)

    out_block = {
        "passed": True,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "exports": exports,
        "ppl": ppl_results,
    }
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["export_ppl"] = out_block
    _atomic_write_json(out_json, rep)
    return out_block


def _select_smoke_subsets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic 50-item evenly-spaced GSM8K + 50-item level-stratified MATH-500 (10 per level 1..5)."""
    from datasets import load_dataset

    from scripts.eval_v21_instruct_suite import extract_gsm8k_answer

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_all = [
        {"id": f"gsm8k_{i:04d}", "question": str(r["question"]), "gold": extract_gsm8k_answer(str(r["answer"]))}
        for i, r in enumerate(gsm_ds)
    ]
    gsm_50 = [gsm_all[(i * len(gsm_all)) // 50] for i in range(50)]

    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_all = [
        {
            "id": f"math500_{i:04d}",
            "unique_id": str(r["unique_id"]),
            "problem": str(r["problem"]),
            "gold": str(r["answer"]),
            "subject": str(r["subject"]),
            "level": int(r["level"]),
        }
        for i, r in enumerate(math_ds)
    ]
    math_50: list[dict[str, Any]] = []
    for lvl in (1, 2, 3, 4, 5):
        bucket = [m for m in math_all if m["level"] == lvl]
        for i in range(10):
            math_50.append(bucket[(i * len(bucket)) // 10])
    assert len(gsm_50) == 50 and len(math_50) == 50
    return gsm_50, math_50


def run_stage_smoke(
    *,
    out_json: Path,
    engines_csv: str = "spherelut_ptq,spherelut_parked_pfinal,llamacpp_iq2_xs,llamacpp_q2_k,llamacpp_q4_k_m",
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Run 5-way 50-item GSM8K + 50-item level-stratified MATH-500 smoke (ZERO PyTorch import)."""
    from scripts.eval_v21_instruct_suite import extract_gsm8k_answer
    from scripts.v22_eval_qwen3_suite import (
        _append_suite_record,
        _free_port,
        _load_qwen3_tokenizer,
        _load_suite_cache,
        _ManagedServer,
    )
    from scripts.v22_m2_parity_resweep_smoke import _wait_gpu_quiescent

    _wait_gpu_quiescent("m2a-smoke", timeout_s=wait_gpu_timeout)

    tok, tok_path = _load_qwen3_tokenizer()
    gguf_manifest = json.loads(DEFAULT_GGUF_MANIFEST.read_text(encoding="utf-8"))
    gsm_50, math_50 = _select_smoke_subsets()
    gsm_keys = [it["id"] for it in gsm_50]
    math_keys = [it["id"] for it in math_50]

    engines = [e.strip() for e in engines_csv.split(",") if e.strip()]

    def _state_dir_for(eng: str) -> Path:
        # GGUF engines write directly into canonical M3 eval_state so 0 completions are wasted!
        if eng.startswith("llamacpp_"):
            return DEFAULT_EVAL_STATE_DIR
        return DEFAULT_M2A_SMOKE_DIR

    def _server_cmd_for(eng: str, port: int) -> tuple[list[str], int, bool]:
        if eng in ("spherelut_ptq", "spherelut_parked_pfinal"):
            slm = DEFAULT_PTQ_SLM if eng == "spherelut_ptq" else DEFAULT_PFINAL_SLM
            if not slm.is_file():
                raise FileNotFoundError(f"Missing .slm for {eng}: {slm}")
            if not DEFAULT_PHASE1_DRAFT_SLM.is_file():
                raise FileNotFoundError(f"Missing Phase 1 0.6B draft .slm: {DEFAULT_PHASE1_DRAFT_SLM}")
            cmd = [
                str(CLI_EXE),
                "--model", str(slm),
                "--draft-model", str(DEFAULT_PHASE1_DRAFT_SLM),
                "--draft-k", "2",
                "--draft-head-mode", "mips10",
                "--tokenizer", str(tok_path),
                "--backend", "cuda",
                "--kv-mode", "fp16",
                "--max-context", "6144",
                "--thinking", "auto",
                "--no-verify-sha256",
                "--serve",
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            return cmd, 1, True

        gguf_path = Path(gguf_manifest["models"][eng]["local_path"])
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Missing GGUF for {eng}: {gguf_path}")
        np_slots = 4 if eng in ("llamacpp_iq2_xs", "llamacpp_q2_k") else 2
        ctx_tot = 6144 * np_slots
        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m", str(gguf_path),
            "-ngl", "99",
            "-fa", "on",
            "--jinja",
            "--reasoning-format", "deepseek",
            "-ctk", "f16",
            "-ctv", "f16",
            "-c", str(ctx_tot),
            "-np", str(np_slots),
            "--no-cache-prompt",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        return cmd, np_slots, False

    for eng in engines:
        sdir = _state_dir_for(eng)
        g_cache = _load_suite_cache(sdir, eng, "gsm8k")
        m_cache = _load_suite_cache(sdir, eng, "math_500")
        c3072_cache = (
            _load_suite_cache(sdir, eng, "math_500_cutoff3072") if eng == "spherelut_parked_pfinal" else {}
        )
        todo_g = [it for it in gsm_50 if it["id"] not in g_cache]
        todo_m = [it for it in math_50 if it["id"] not in m_cache]
        need_c3072 = eng == "spherelut_parked_pfinal" and any(k not in c3072_cache for k in math_keys)
        if not todo_g and not todo_m and not need_c3072:
            print(f"[m2a:smoke:{eng}] All 50 GSM8K + 50 MATH-500 items already cached", flush=True)
            continue

        port = _free_port()
        cmd, conc, is_sl = _server_cmd_for(eng, port)
        write_lock = threading.Lock()
        t_eng = time.perf_counter()
        print(
            f"[m2a:smoke:{eng}] Launching server on :{port} (conc={conc}, todo_gsm={len(todo_g)}, todo_math={len(todo_m)}) ...",
            flush=True,
        )
        with _ManagedServer(cmd, port, f"m2a_{eng}") as client:
            def _run_batch(suite_k: str, todo: list[dict[str, Any]], fn: Any, cache_d: dict[str, dict[str, Any]]) -> None:
                if not todo:
                    return
                t0 = time.perf_counter()
                done_n = 50 - len(todo)
                if conc <= 1:
                    for it in todo:
                        rec = fn(it)
                        _append_suite_record(sdir, eng, suite_k, it["id"], rec, write_lock)
                        cache_d[it["id"]] = rec
                        done_n += 1
                        if done_n % 10 == 0 or done_n == 50:
                            ok_so_far = sum(1 for k in (gsm_keys if suite_k == "gsm8k" else math_keys) if cache_d.get(k, {}).get("ok"))
                            print(
                                f"  [m2a:smoke:{eng}:{suite_k}] {done_n}/50 | ok={ok_so_far}/{done_n} ({time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                        futs = {ex.submit(fn, it): it["id"] for it in todo}
                        for fut in concurrent.futures.as_completed(futs):
                            key = futs[fut]
                            rec = fut.result()
                            _append_suite_record(sdir, eng, suite_k, key, rec, write_lock)
                            cache_d[key] = rec
                            done_n += 1
                            if done_n % 10 == 0 or done_n == 50:
                                ok_so_far = sum(1 for k in (gsm_keys if suite_k == "gsm8k" else math_keys) if cache_d.get(k, {}).get("ok"))
                                print(
                                    f"  [m2a:smoke:{eng}:{suite_k}] {done_n}/50 | ok={ok_so_far}/{done_n} ({time.perf_counter() - t0:.1f}s)",
                                    flush=True,
                                )

            def _do_gsm(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": GSM8K_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 512,
                    "temperature": 0.0,
                })
                txt = str(resp["choices"][0]["message"].get("content") or "")
                pred = extract_gsm8k_answer(txt)
                return {
                    "pred": pred,
                    "gold": it["gold"],
                    "ok": bool(pred is not None and pred == it["gold"]),
                    "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                }

            def _do_math(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": MATH500_SYSTEM},
                        {"role": "user", "content": it["problem"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": True},
                    "max_tokens": 4096,
                    "temperature": 0.0,
                })
                ch = resp["choices"][0]
                msg = ch["message"]
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                think_toks = len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                g = grade_math500_response(content, str(it["gold"]))
                return {
                    **g,
                    "level": int(it["level"]),
                    "subject": str(it["subject"]),
                    "finish_reason": str(ch.get("finish_reason") or ""),
                    "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                    "think_tokens": think_toks,
                    "content_empty": not bool(content.strip()),
                    "content_sha16": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
                    "reasoning_sha16": hashlib.sha256(reasoning.encode("utf-8")).hexdigest()[:16],
                }

            _run_batch("gsm8k", todo_g, _do_gsm, g_cache)
            _run_batch("math_500", todo_m, _do_math, m_cache)

            # Secondary max_think_tokens=3072 Jump-Forward check on parked+P_final
            if is_sl and eng == "spherelut_parked_pfinal" and need_c3072:
                re_run_n = 0
                for it in math_50:
                    key = it["id"]
                    if key in c3072_cache:
                        continue
                    base_r = m_cache[key]
                    exceeded = (
                        int(base_r.get("think_tokens", 0)) >= 3070
                        or bool(base_r.get("content_empty", False))
                        or str(base_r.get("finish_reason", "")) == "length"
                    )
                    if exceeded:
                        re_run_n += 1
                        resp = client.post_chat({
                            "messages": [
                                {"role": "system", "content": MATH500_SYSTEM},
                                {"role": "user", "content": it["problem"]},
                            ],
                            "chat_template_kwargs": {"enable_thinking": True},
                            "max_think_tokens": 3072,
                            "max_tokens": 4096,
                            "temperature": 0.0,
                        })
                        ch = resp["choices"][0]
                        msg = ch["message"]
                        content = str(msg.get("content") or "")
                        reasoning = str(msg.get("reasoning_content") or "")
                        g = grade_math500_response(content, str(it["gold"]))
                        tim = resp.get("timings") or {}
                        rec3 = {
                            **g,
                            "level": int(it["level"]),
                            "subject": str(it["subject"]),
                            "finish_reason": str(ch.get("finish_reason") or ""),
                            "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                            "think_tokens": int(
                                tim.get("crane_think_tokens", len(tok.encode(reasoning, add_special_tokens=False)) if reasoning else 0)
                            ),
                            "crane_forced_cutoff": bool(tim.get("crane_forced_cutoff", False)),
                            "rerun_reason": "exceeded_3072",
                        }
                    else:
                        rec3 = {**base_r, "crane_forced_cutoff": False, "rerun_reason": "exact_t0_copy"}
                    _append_suite_record(sdir, eng, "math_500_cutoff3072", key, rec3, write_lock)
                    c3072_cache[key] = rec3
                print(
                    f"  [m2a:smoke:{eng}:math_500_cutoff3072] done (re-ran {re_run_n} exceeded items)",
                    flush=True,
                )

        print(f"[m2a:smoke:{eng}] Completed in {time.perf_counter() - t_eng:.1f}s", flush=True)

    # Aggregate 5-way comparison
    summary_engines: dict[str, Any] = {}
    ok_vecs: dict[str, dict[str, list[bool]]] = {}
    for eng in engines:
        sdir = _state_dir_for(eng)
        gc_d = _load_suite_cache(sdir, eng, "gsm8k")
        mc_d = _load_suite_cache(sdir, eng, "math_500")
        g_rows = [gc_d[k] for k in gsm_keys if k in gc_d]
        m_rows = [mc_d[k] for k in math_keys if k in mc_d]
        g_ok = [bool(r.get("ok")) for r in g_rows]
        m_ok = [bool(r.get("ok")) for r in m_rows]
        ok_vecs[eng] = {"gsm8k": g_ok, "math_500": m_ok}

        g_lo, g_hi = wilson_ci_95(sum(g_ok), len(g_ok)) if g_ok else (0.0, 0.0)
        m_lo, m_hi = wilson_ci_95(sum(m_ok), len(m_ok)) if m_ok else (0.0, 0.0)

        by_level: dict[str, str] = {}
        for lvl in (1, 2, 3, 4, 5):
            lr = [r for r in m_rows if int(r.get("level", 0)) == lvl]
            by_level[f"L{lvl}"] = f"{sum(1 for r in lr if r.get('ok'))}/{len(lr)}"

        entry: dict[str, Any] = {
            "gsm8k_50": {
                "n": len(g_ok),
                "correct": sum(g_ok),
                "acc_pct": round(100.0 * sum(g_ok) / max(len(g_ok), 1), 2),
                "ci95_pct": [round(100.0 * g_lo, 2), round(100.0 * g_hi, 2)],
                "avg_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in g_rows) / max(len(g_rows), 1), 1),
            },
            "math500_50": {
                "n": len(m_ok),
                "correct": sum(m_ok),
                "acc_pct": round(100.0 * sum(m_ok) / max(len(m_ok), 1), 2),
                "ci95_pct": [round(100.0 * m_lo, 2), round(100.0 * m_hi, 2)],
                "by_level": by_level,
                "avg_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in m_rows) / max(len(m_rows), 1), 1),
                "avg_think_tokens": round(sum(int(r.get("think_tokens", 0)) for r in m_rows) / max(len(m_rows), 1), 1),
                "truncated_length_count": sum(1 for r in m_rows if str(r.get("finish_reason")) == "length"),
            },
        }
        if eng == "spherelut_parked_pfinal":
            c3 = _load_suite_cache(sdir, eng, "math_500_cutoff3072")
            c3_rows = [c3[k] for k in math_keys if k in c3]
            c3_ok = [bool(r.get("ok")) for r in c3_rows]
            entry["math500_50_cutoff3072"] = {
                "n": len(c3_ok),
                "correct": sum(c3_ok),
                "acc_pct": round(100.0 * sum(c3_ok) / max(len(c3_ok), 1), 2),
                "forced_cutoffs": sum(1 for r in c3_rows if r.get("crane_forced_cutoff")),
            }
        summary_engines[eng] = entry

    # Paired McNemar tests vs spherelut_parked_pfinal
    paired: dict[str, Any] = {}
    if "spherelut_parked_pfinal" in ok_vecs:
        base_v = ok_vecs["spherelut_parked_pfinal"]
        for other in engines:
            if other == "spherelut_parked_pfinal":
                continue
            ov = ok_vecs[other]
            p_res: dict[str, Any] = {}
            for sk in ("gsm8k", "math_500"):
                a, b = base_v[sk], ov[sk]
                if len(a) == len(b) and len(a) > 0:
                    b01 = sum(1 for x, y in zip(a, b) if x and not y)
                    b10 = sum(1 for x, y in zip(a, b) if (not x) and y)
                    p_res[sk] = {
                        "delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2),
                        "pfinal_only_ok": b01,
                        "other_only_ok": b10,
                        "mcnemar_p": round(float(mcnemar_exact_p(a, b)), 4),
                    }
            paired[f"parked_pfinal_vs_{other}"] = p_res

    smoke_out = {
        "passed": True,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "gsm8k_ids": gsm_keys,
        "math500_ids": math_keys,
        "engines": summary_engines,
        "paired_mcnemar": paired,
    }
    rep = _load_gate_json(out_json)
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["smoke"] = smoke_out
    _atomic_write_json(out_json, rep)
    return smoke_out


def run_stage_bf16_probe(
    *,
    out_json: Path,
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Benchmark batched `Qwen_Qwen3-14B-bf16.gguf` throughput (`-np 4, 8, 12`) and project wall-clock."""
    from scripts.v22_eval_qwen3_suite import _free_port, _ManagedServer
    from scripts.v22_m2_parity_resweep_smoke import _sample_gpu_telemetry, _wait_gpu_quiescent

    _wait_gpu_quiescent("m2a-bf16-probe", timeout_s=wait_gpu_timeout)
    gguf_manifest = json.loads(DEFAULT_GGUF_MANIFEST.read_text(encoding="utf-8"))
    bf16_gguf = Path(gguf_manifest["models"]["bf16_ref"]["local_path"])
    if not bf16_gguf.is_file():
        raise FileNotFoundError(f"Missing BF16 GGUF: {bf16_gguf}")

    _, math_50 = _select_smoke_subsets()
    rep = _load_gate_json(out_json)

    # Estimate exact total tokens for full 6 suites & adaptive N=100 MATH-500 using real Q4_K_M token averages if available
    q4_smoke = ((rep.get("smoke") or {}).get("engines") or {}).get("llamacpp_q4_k_m") or {}
    avg_gsm_tok = float((q4_smoke.get("gsm8k_50") or {}).get("avg_completion_tokens", 280.0))
    avg_math_tok = float((q4_smoke.get("math500_50") or {}).get("avg_completion_tokens", 2200.0))
    est_non_math_tokens = int(round(1319 * avg_gsm_tok + 541 * 450.0 + 64 * 120.0 + 50 * 80.0 + 64 * 260.0))
    est_full_tokens = est_non_math_tokens + int(round(500 * avg_math_tok))
    est_adaptive_tokens = est_non_math_tokens + int(round(100 * avg_math_tok))

    # Sweep safe (ngl, np, ctx_per_slot) pairs fitting 16 GiB GPU + 63 GiB RAM
    configs = [
        {"ngl": 14, "np": 4, "ctx_per_slot": 4096},
        {"ngl": 12, "np": 8, "ctx_per_slot": 4096},
        {"ngl": 10, "np": 12, "ctx_per_slot": 4096},
    ]
    probe_results: list[dict[str, Any]] = []

    for cfg in configs:
        ngl = cfg["ngl"]
        np_slots = cfg["np"]
        ctx_tot = cfg["ctx_per_slot"] * np_slots
        port = _free_port()
        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m", str(bf16_gguf),
            "-ngl", str(ngl),
            "-fa", "on",
            "--jinja",
            "--reasoning-format", "deepseek",
            "-ctk", "f16",
            "-ctv", "f16",
            "-c", str(ctx_tot),
            "-np", str(np_slots),
            "--no-cache-prompt",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        print(f"[m2a:bf16_probe] Testing ngl={ngl}, np={np_slots}, ctx={ctx_tot} ...", flush=True)
        try:
            with _ManagedServer(cmd, port, f"bf16_ngl{ngl}_np{np_slots}", startup_timeout_s=240.0) as client:
                # 1 short warmup request
                client.post_chat({
                    "messages": [
                        {"role": "system", "content": MATH500_SYSTEM},
                        {"role": "user", "content": math_50[0]["problem"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": True},
                    "max_tokens": 32,
                    "temperature": 0.0,
                })
                tel_warm = _sample_gpu_telemetry()

                # Run 1 full concurrent wave of `np_slots` prompts at max_tokens=256 (clean ~40-90s probe!)
                wave_items = math_50[1 : 1 + np_slots]

                def _one(it: dict[str, Any]) -> int:
                    r = client.post_chat({
                        "messages": [
                            {"role": "system", "content": MATH500_SYSTEM},
                            {"role": "user", "content": it["problem"]},
                        ],
                        "chat_template_kwargs": {"enable_thinking": True},
                        "max_tokens": 256,
                        "temperature": 0.0,
                    })
                    return int(r.get("usage", {}).get("completion_tokens", 0))

                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                    tok_counts = list(ex.map(_one, wave_items))
                wall_s = time.perf_counter() - t0
                tot_toks = sum(tok_counts)
                agg_tps = tot_toks / max(wall_s, 1e-6)
                proj_full_h = est_full_tokens / max(agg_tps * 3600.0, 1e-6)
                proj_adapt_h = est_adaptive_tokens / max(agg_tps * 3600.0, 1e-6)

                rec = {
                    "ngl": ngl,
                    "np": np_slots,
                    "ctx_total": ctx_tot,
                    "ok": True,
                    "wave_prompts": len(wave_items),
                    "total_completion_tokens": tot_toks,
                    "wall_s": round(wall_s, 2),
                    "aggregate_tok_per_s": round(agg_tps, 2),
                    "per_slot_tok_per_s": round(agg_tps / np_slots, 2),
                    "gpu_used_mib": tel_warm["used_mib"],
                    "projected_full_6suites_hours": round(proj_full_h, 2),
                    "projected_adaptive_math100_hours": round(proj_adapt_h, 2),
                }
                probe_results.append(rec)
                print(
                    f"  [m2a:bf16_probe] ngl={ngl} np={np_slots}: {agg_tps:.2f} agg tok/s "
                    f"({rec['per_slot_tok_per_s']:.2f}/slot, vram={tel_warm['used_mib']:.0f} MiB) | "
                    f"proj full={proj_full_h:.2f}h, adaptive_math100={proj_adapt_h:.2f}h",
                    flush=True,
                )
        except Exception as exc:
            probe_results.append({"ngl": ngl, "np": np_slots, "ctx_total": ctx_tot, "ok": False, "error": str(exc)})
            print(f"  [m2a:bf16_probe] ngl={ngl} np={np_slots} FAILED: {exc}", flush=True)

    ok_runs = [r for r in probe_results if r.get("ok")]
    if not ok_runs:
        raise RuntimeError(f"All bf16_ref probe configs failed: {probe_results}")
    best = max(ok_runs, key=lambda r: float(r["aggregate_tok_per_s"]))
    policy = "FULL_6_SUITES" if float(best["projected_full_6suites_hours"]) <= 8.0 else "ADAPTIVE_MATH100"

    probe_out = {
        "passed": True,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "token_budget_assumptions": {
            "avg_gsm8k_tokens": avg_gsm_tok,
            "avg_math500_tokens": avg_math_tok,
            "est_non_math_tokens": est_non_math_tokens,
            "est_full_6suites_tokens": est_full_tokens,
            "est_adaptive_math100_tokens": est_adaptive_tokens,
        },
        "configs": probe_results,
        "winner": best,
        "recommended_policy": policy,
    }
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["bf16_probe"] = probe_out
    _atomic_write_json(out_json, rep)
    print(
        f"[m2a:bf16_probe] WINNER: ngl={best['ngl']} np={best['np']} @ {best['aggregate_tok_per_s']:.2f} tok/s -> "
        f"policy={policy} (full={best['projected_full_6suites_hours']:.2f}h, adaptive={best['projected_adaptive_math100_hours']:.2f}h)",
        flush=True,
    )
    return probe_out


def write_summary_md(out_json: Path, out_md: Path) -> None:
    rep = _load_gate_json(out_json)
    lines: list[str] = [
        "# SphereLUT `v2.2.0` Milestone `M2a` — Empirical QAT Smoke Gate & `bf16_ref` Throughput Probe",
        "",
        f"Generated UTC: `{rep.get('updated_utc', '')}`",
        "",
    ]

    pf = rep.get("pfinal") or {}
    if pf:
        lines += [
            "## 1. Global FP8-STE `P_final` from Parked `4/40` Copy",
            "",
            f"- **Steps / Tokens:** `{pf.get('pfinal_steps')}` steps (`{pf.get('pfinal_tokens', 0):,}` tokens), wall `{pf.get('wall_s')} s`, peak VRAM **`{pf.get('peak_vram_gib')} GiB`** (`<= 12.5 GiB`)",
            f"- **Sparse `val_kl` trajectory:** `0.142355` (PTQ) → `0.093735` (parked `L0..L3`) → **`{pf.get('val_kl_after_pfinal')}`** (`P_final` FP8-locked)",
            f"- **Invariants:** K(4) codebook drift = `{pf.get('codebook_max_drift')}`, dense-vs-packed L0 max abs diff = `{pf.get('dense_vs_packed_l0_max_abs_diff')}`, original `4/40` resume SHA-256 preserved (`{str(pf.get('parked_4of40_sha256_preserved', ''))[:16]}...`)",
            "",
        ]

    ep = rep.get("export_ppl") or {}
    ppl = ep.get("ppl") or {}
    if ppl:
        lines += [
            "## 2. Perplexity (`WT2` Full / Second-Half & `C4` 64 Blocks, Read-Only Base Splits)",
            "",
            "| Model | WT2 Full | Δ vs BF16 | WT2 c2048 Half | C4 (64 blks) | Δ vs BF16 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, label in (
            ("bf16_ref", "`Qwen3-14B` BF16 Reference"),
            ("spherelut_ptq", "`SphereLUT 5x K(4)` Hybrid PTQ-only"),
            ("spherelut_parked_pfinal", "`SphereLUT 5x K(4)` Parked `L0..L3` + `P_final`"),
        ):
            r = ppl.get(k) or {}
            if not r:
                continue
            d_w = "—" if k == "bf16_ref" else f"{r.get('delta_wt2_vs_bf16'):+.4f}"
            d_c = "—" if k == "bf16_ref" else f"{r.get('delta_c4_vs_bf16'):+.4f}"
            lines.append(
                f"| {label} | {r.get('wt2_ppl'):.4f} | {d_w} | {r.get('wt2_ppl_c2048_half'):.4f} | {r.get('c4_ppl_64'):.4f} | {d_c} |"
            )
        lines.append("")

    sm = rep.get("smoke") or {}
    engs = sm.get("engines") or {}
    if engs:
        lines += [
            "## 3. 5-Way Empirical Smoke (`T = 0`, 50 GSM8K Thinking-OFF + 50 Level-Stratified MATH-500 Thinking-ON)",
            "",
            "| Engine | GSM8K-50 | Avg Tok | MATH-500-50 (`4096`) | L1..L5 Breakdown | Avg Think / Total Tok | Truncated |",
            "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
        ]
        for k in ("spherelut_ptq", "spherelut_parked_pfinal", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m"):
            e = engs.get(k)
            if not e:
                continue
            g = e["gsm8k_50"]
            m = e["math500_50"]
            bl = " ".join(f"{lv}:{m['by_level'].get(lv, '')}" for lv in ("L1", "L2", "L3", "L4", "L5"))
            lines.append(
                f"| `{k}` | **{g['correct']}/{g['n']} ({g['acc_pct']:.1f}%)** | {g['avg_completion_tokens']:.0f} | "
                f"**{m['correct']}/{m['n']} ({m['acc_pct']:.1f}%)** | `{bl}` | "
                f"{m['avg_think_tokens']:.0f} / {m['avg_completion_tokens']:.0f} | {m['truncated_length_count']} |"
            )
            if "math500_50_cutoff3072" in e:
                c3 = e["math500_50_cutoff3072"]
                lines.append(
                    f"| `↳ parked_pfinal (max_think=3072)` | — | — | **{c3['correct']}/{c3['n']} ({c3['acc_pct']:.1f}%)** | forced_cutoffs={c3['forced_cutoffs']} | — | — |"
                )
        lines.append("")

        pm = sm.get("paired_mcnemar") or {}
        if pm:
            lines += ["### Paired McNemar Tests (`spherelut_parked_pfinal` vs Baselines)", ""]
            for name, d in pm.items():
                g = d.get("gsm8k") or {}
                m = d.get("math_500") or {}
                lines.append(
                    f"- `{name}`: GSM8K Δ=`{g.get('delta_pp', 0):+.1f} pp` (p={g.get('mcnemar_p')}), "
                    f"MATH-500 Δ=`{m.get('delta_pp', 0):+.1f} pp` (p={m.get('mcnemar_p')})"
                )
            lines.append("")

    bp = rep.get("bf16_probe") or {}
    if bp:
        lines += [
            "## 4. `bf16_ref` (`Qwen_Qwen3-14B-bf16.gguf`) Batched Throughput Probe",
            "",
            f"- **Recommended M3 Policy (`<= 8.0h` gate):** **`{bp.get('recommended_policy')}`**",
            "",
            "| `-ngl` | `-np` | VRAM (MiB) | Aggregate tok/s | Per-Slot tok/s | Projected Full 6 Suites | Projected Adaptive (`N=100` MATH-500) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in bp.get("configs") or []:
            if c.get("ok"):
                lines.append(
                    f"| {c['ngl']} | {c['np']} | {c['gpu_used_mib']:.0f} | **{c['aggregate_tok_per_s']:.2f}** | "
                    f"{c['per_slot_tok_per_s']:.2f} | **{c['projected_full_6suites_hours']:.2f} h** | {c['projected_adaptive_math100_hours']:.2f} h |"
                )
            else:
                lines.append(f"| {c['ngl']} | {c['np']} | — | FAILED | — | — | `{c.get('error', '')[:80]}` |")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="SphereLUT v2.2.0 M2a Empirical QAT Gate & bf16_ref Probe")
    ap.add_argument("--stage", choices=["pfinal", "export_ppl", "smoke", "bf16_probe", "summary"], required=True)
    ap.add_argument("--pfinal-steps", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=16)
    ap.add_argument("--engines", type=str, default="spherelut_ptq,spherelut_parked_pfinal,llamacpp_iq2_xs,llamacpp_q2_k,llamacpp_q4_k_m")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "pfinal":
        run_stage_pfinal(
            out_json=args.out_json,
            pfinal_steps=args.pfinal_steps,
            val_every=args.val_every,
            wait_gpu_timeout=args.wait_gpu_timeout,
            force=args.force,
        )
    elif args.stage == "export_ppl":
        run_stage_export_ppl(
            out_json=args.out_json,
            wait_gpu_timeout=args.wait_gpu_timeout,
            force=args.force,
        )
    elif args.stage == "smoke":
        run_stage_smoke(
            out_json=args.out_json,
            engines_csv=args.engines,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )
    elif args.stage == "bf16_probe":
        run_stage_bf16_probe(
            out_json=args.out_json,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )
    write_summary_md(args.out_json, args.out_md)
    print(f"[m2a] Updated summary -> {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
