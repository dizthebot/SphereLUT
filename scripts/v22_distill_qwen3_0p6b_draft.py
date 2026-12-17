"""Phase 2 Milestone M2 (Draft): 14B-Distilled Qwen3-0.6B 8x K(4) (4.0625 bpd, mips10) Draft Builder.

Builds the KG0-winning lightweight (`~0.81 GiB <= 0.90 GiB`) exact zero-multiply `K(4)` Qwen3-0.6B
speculative draft model aligned directly to `Qwen/Qwen3-14B` via the shared zero-leakage 40/40/20
Hybrid Corpus Top-128 sparse teacher shards:

  Stage 1: Full-parameter BF16-autocast white-box 14B-logit distillation (`sparse_topk_tail_kl + 0.05 * CE`,
           280 steps x 8,192 tok/step = 2.29M tokens) against `Qwen__Qwen3-14B_topk128` shards.
  Stage 2: Static QuaRot fold (`H=1024`, `q_dim=2048`, `I=3072`, `mlp_fwht_block=512`) +
           Hybrid-Corpus Group-FP8 Block-LDLQ + Hessian Cayley R2 (`8x K(4)`, `4.0625 bpd`).
  Stage 3: Packed-STE QAT (`PackedCodeSTELinear` with `latent_on_gpu=True`, frozen algebraic `K(4)`
           codebook `0.0` drift, Warm-CD reassignment, FP32 scale/gamma/norm/q_norm/k_norm/head polish)
           against `Qwen3-14B`'s Top-128 shards.
  Stage 4: Exact `0.0` dense-vs-packed L0 parity, `0.0` codebook drift, WT2 eval, packed checkpoint save,
           and `.slm` v1 export (`--no-with-kvhist --with-mips --device cuda`).
"""

from __future__ import annotations

import argparse
import gc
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from lattice_llm.anytime_guard import atomic_write_json, sha256_file  # noqa: E402
from lattice_llm.eval_harness import set_deterministic_env  # noqa: E402
from lattice_llm.qat_trainer import (  # noqa: E402
    PackedCodeSTELinear,
    SparseTeacherShardStream,
    _BF16StateAdamW,
    prune_misplaced_packed_attrs,
)
from lattice_llm.rotations import _get_transformer_parts, fold_quarot_rotations  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    PROJS,
    PackedCodeGroupScaleLinear,
    load_splits_readonly,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
    streamed_evaluate_perplexity,
    verify_packed_vs_dense_parity,
)
from lattice_llm.telemetry import get_decoder_layers  # noqa: E402
from scripts.build_distill_draft_0p5b import (  # noqa: E402
    _chunked_kl_ce_backward,
    _cosine_lr,
    _eval_val_7b_agree,
    _forward_hidden,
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

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_CORPUS_PT = RESEARCH_CACHE / "v2_2" / "qwen3_hybrid_corpus" / "qwen3_hybrid_corpus_4096x1024_s20261217.pt"
DEFAULT_TEACHER_DIR = RESEARCH_CACHE / "v22_qwen3_teacher" / "Qwen__Qwen3-14B_topk128"
DEFAULT_BF16_CACHE = RESEARCH_CACHE / "v2_2" / "draft_0p6b" / "_cache_qwen3_0p6b_distill14b_bf16.pt"
DEFAULT_OUT_CKPT = V22_RESULTS_DIR / "ckpt_qwen3_0p6b_k4_8st_distill14b"
DEFAULT_SLM_NAME = "qwen3_0p6b_k4_8st_4.06b_distill14b.slm"
DEFAULT_REPORT = V22_RESULTS_DIR / "qwen3_0p6b_k4_8st_distill14b_report.json"

SEED = 20261217


def _distill_bf16_stage1(
    model: nn.Module,
    stream: SparseTeacherShardStream,
    val_shard: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    """Stage 1: Full-parameter BF16-autocast white-box distillation to Qwen3-14B Top-128 logits."""
    inner: Any = getattr(model, "model", None)
    lmh: Any = getattr(model, "lm_head", None)
    if inner is not None and lmh is not None and lmh.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
        lmh.weight = nn.Parameter(lmh.weight.detach().clone())

    model.to(device=device, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_before = _eval_val_7b_agree(model, val_shard, device)
    print(
        f"[draft-0.6b:stage1] init val_kl_14b={val_before['val_kl_7b']:.4f} "
        f"val_top1_agree_14b={val_before['val_top1_agree_7b'] * 100:.2f}%",
        flush=True,
    )

    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            p.requires_grad_(True)
            params.append(p)

    opt = _BF16StateAdamW(params, lr=lr, weight_decay=0.01)
    _, _, _, lm_head = _get_transformer_parts(model)

    best_kl = val_before["val_kl_7b"]
    best_sd: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup=min(15, max(steps // 10, 1)))
        opt.lr = cur_lr
        opt.zero_grad()

        kl_acc = 0.0
        ce_acc = 0.0
        ag_acc = 0.0
        for _ in range(grad_accum):
            inps_c, ids_c, lps_c, tails_c = stream.next_batch(batch_size)
            inps = inps_c.to(device=device, dtype=torch.long)
            ids = ids_c.to(device=device, dtype=torch.long)
            lps = lps_c.to(device=device)
            tails = tails_c.to(device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = _forward_hidden(model, inps, use_ckpt=True)
                seq_t = int(ids.shape[1])
                kl_v, ce_v, ag_v = _chunked_kl_ce_backward(
                    h_shift=h[:, :seq_t, :],
                    lm_head=lm_head,
                    topk_ids=ids,
                    topk_lp=lps,
                    tail_lp=tails,
                    targets=inps[:, 1 : 1 + seq_t],
                    kl_weight=1.0,
                    ce_weight=0.05,
                    grad_scale=1.0 / float(grad_accum),
                )
            kl_acc += kl_v / float(grad_accum)
            ce_acc += ce_v / float(grad_accum)
            ag_acc += ag_v / float(grad_accum)
            del h, inps, ids, lps, tails

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if (step + 1) % 40 == 0 or (step + 1) == steps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_cur = _eval_val_7b_agree(model, val_shard, device)
            el = time.perf_counter() - t0
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[draft-0.6b:stage1] step {step + 1}/{steps} ({el:.1f}s) lr={cur_lr:.2e} "
                f"tr_kl={kl_acc:.4f} tr_top1={ag_acc * 100:.2f}% | "
                f"val_kl={v_cur['val_kl_7b']:.4f} val_top1={v_cur['val_top1_agree_7b'] * 100:.2f}% | pk={pk:.2f}GiB",
                flush=True,
            )
            if v_cur["val_kl_7b"] < best_kl:
                best_kl = v_cur["val_kl_7b"]
                best_sd = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.to(dtype=torch.float32)
        model.load_state_dict(best_sd, strict=True)
        del best_sd
    else:
        model.to(dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_after = _eval_val_7b_agree(model, val_shard, device)
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "before": val_before,
        "after": val_after,
        "steps": steps,
        "tokens_trained": steps * batch_size * grad_accum * int(val_shard["input_ids"].shape[1]),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _packed_ste_qat_stage3(
    q_model: nn.Module,
    stream: SparseTeacherShardStream,
    val_shard: dict[str, torch.Tensor],
    steps: int,
    reassign_every: int,
    freeze_last_steps: int,
    batch_size: int,
    grad_accum: int,
    lr_scales: float,
    lr_norm_head: float,
    lr_latent: float,
    device: torch.device,
) -> dict[str, Any]:
    """Stage 3: Packed-STE QAT (`latent_on_gpu=True`, frozen `K(4)` codebook `0.0` drift, joint `q_norm`/`k_norm`)."""
    q_model.to(device)
    val_before = _eval_val_7b_agree(q_model, val_shard, device)
    print(
        f"[draft-0.6b:stage3] init val_kl_14b={val_before['val_kl_7b']:.4f} "
        f"val_top1_agree_14b={val_before['val_top1_agree_7b'] * 100:.2f}%",
        flush=True,
    )

    use_latent = lr_latent > 0.0
    ste_mods: list[PackedCodeSTELinear] = []
    cb_ref: torch.Tensor | None = None
    layers = get_decoder_layers(q_model)
    for l_idx, layer in enumerate(layers):
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    mod.shared_codebook.requires_grad_(False)
                    mod.train_codebook = False
                    mod.train_gammas = True
                    mod.shared_gammas.requires_grad_(True)
                    if cb_ref is None:
                        cb_ref = mod.shared_codebook.detach().cpu().clone()
                    ste = PackedCodeSTELinear(
                        mod,
                        enable_latent=use_latent,
                        latent_on_gpu=use_latent,
                        layer_key=f"layers.{l_idx}.{pname}",
                    )
                    ste.train_codebook = False
                    ste.train_gammas = True
                    setattr(cont, pname, ste)
                    ste_mods.append(ste)

    assert cb_ref is not None and len(ste_mods) > 0

    scale_params: list[nn.Parameter] = []
    norm_head_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for m in ste_mods:
        for p in (m.scales_mult, m.shared_gammas):
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                scale_params.append(p)
        if m.bias is not None and id(m.bias) not in seen:
            seen.add(id(m.bias))
            m.bias.requires_grad_(True)
            norm_head_params.append(m.bias)

    embed, _, final_norm, lm_head = _get_transformer_parts(q_model)
    embed.to(dtype=torch.float32)
    final_norm.to(dtype=torch.float32)
    lm_head.to(dtype=torch.float32)
    for mod_part in (embed, final_norm, lm_head):
        for p in mod_part.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                norm_head_params.append(p)

    # Jointly optimize input_layernorm, post_attention_layernorm, AND Qwen3 q_norm / k_norm in FP32!
    for layer in layers:
        for nname in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nname, None)
            if nm is not None:
                nm.to(dtype=torch.float32)
                for p in nm.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        p.requires_grad_(True)
                        norm_head_params.append(p)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None:
                    nm.to(dtype=torch.float32)
                    for p in nm.parameters():
                        if id(p) not in seen:
                            seen.add(id(p))
                            p.requires_grad_(True)
                            norm_head_params.append(p)

    for m in ste_mods:
        if m.bias is not None:
            m.bias.data = m.bias.data.to(torch.float32)

    all_opt_params = scale_params + norm_head_params
    opt_s = _BF16StateAdamW(scale_params, lr=lr_scales, weight_decay=0.0)
    opt_nh = _BF16StateAdamW(norm_head_params, lr=lr_norm_head, weight_decay=0.0)

    code_steps = max(0, steps - freeze_last_steps)
    best_kl = val_before["val_kl_7b"]
    best_state: dict[str, torch.Tensor] | None = None
    total_flips = 0
    t0 = time.perf_counter()

    def _snapshot_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}

    for step in range(steps):
        cur_lr_s = _cosine_lr(step, steps, lr_scales, warmup=min(10, max(steps // 15, 1)))
        cur_lr_n = _cosine_lr(step, steps, lr_norm_head, warmup=min(10, max(steps // 15, 1)))
        opt_s.lr = cur_lr_s
        opt_nh.lr = cur_lr_n

        if use_latent and step < code_steps:
            cur_lr_lat = _cosine_lr(step, max(code_steps, 1), lr_latent, warmup=5, min_ratio=0.15) / float(grad_accum)
            for m in ste_mods:
                m.latent_update_lr = cur_lr_lat
        elif use_latent and step == code_steps:
            for m in ste_mods:
                m.free_latent()

        opt_s.zero_grad()
        opt_nh.zero_grad()
        kl_acc = 0.0
        ag_acc = 0.0
        for _ in range(grad_accum):
            inps_c, ids_c, lps_c, tails_c = stream.next_batch(batch_size)
            inps = inps_c.to(device=device, dtype=torch.long)
            ids = ids_c.to(device=device, dtype=torch.long)
            lps = lps_c.to(device=device)
            tails = tails_c.to(device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = _forward_hidden(q_model, inps, use_ckpt=True)
                seq_t = int(ids.shape[1])
                kl_v, _, ag_v = _chunked_kl_ce_backward(
                    h_shift=h[:, :seq_t, :],
                    lm_head=lm_head,
                    topk_ids=ids,
                    topk_lp=lps,
                    tail_lp=tails,
                    targets=inps[:, 1 : 1 + seq_t],
                    kl_weight=1.0,
                    ce_weight=0.05,
                    grad_scale=1.0 / float(grad_accum),
                )
            kl_acc += kl_v / float(grad_accum)
            ag_acc += ag_v / float(grad_accum)
            del h, inps, ids, lps, tails

        torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
        opt_s.step()
        opt_nh.step()

        with torch.no_grad():
            for m in ste_mods:
                m.scales_mult.clamp_(0.2, 5.0)
            ste_mods[0].shared_gammas.clamp_(1e-4, 4.0)

        if use_latent and step < code_steps and reassign_every > 0 and ((step + 1) % reassign_every == 0 or (step + 1) == code_steps):
            flips_round = 0
            tot_codes = 0
            for m in ste_mods:
                st = m.reassign_codes_from_latent(cd_iters=2, hysteresis=1e-4)
                flips_round += int(st["flips"])
                tot_codes += int(st["total_codes"])
            total_flips += flips_round
            pct = 100.0 * flips_round / max(tot_codes, 1)
            print(f"[draft-0.6b:stage3] step {step + 1}: Warm-CD reassigned {flips_round:,} codes ({pct:.2f}%)", flush=True)

        if (step + 1) % 30 == 0 or (step + 1) == steps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_cur = _eval_val_7b_agree(q_model, val_shard, device)
            el = time.perf_counter() - t0
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[draft-0.6b:stage3] step {step + 1}/{steps} ({el:.1f}s) tr_kl={kl_acc:.4f} tr_top1={ag_acc * 100:.2f}% | "
                f"val_kl={v_cur['val_kl_7b']:.4f} val_top1={v_cur['val_top1_agree_7b'] * 100:.2f}% | pk={pk:.2f}GiB",
                flush=True,
            )
            if v_cur["val_kl_7b"] < best_kl:
                best_kl = v_cur["val_kl_7b"]
                best_state = _snapshot_cpu()

    if best_state is not None:
        q_model.load_state_dict(best_state, strict=True)
        del best_state

    cb_after = ste_mods[0].shared_codebook.detach().cpu()
    cb_drift = float((cb_after - cb_ref).abs().max().item())
    assert cb_drift == 0.0, f"K(4) codebook drifted: {cb_drift}"

    # Restore BF16 dtypes on embed/norms/q_norm/k_norm/lm_head/bias matching .slm v1!
    embed.to(dtype=torch.bfloat16)
    final_norm.to(dtype=torch.bfloat16)
    lm_head.to(dtype=torch.bfloat16)
    for layer in layers:
        for nname in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nname, None)
            if nm is not None:
                nm.to(dtype=torch.bfloat16)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None:
                    nm.to(dtype=torch.bfloat16)
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeSTELinear):
                    mod.free_latent()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data.to(torch.bfloat16)
                    setattr(cont, pname, mod.to_packed_linear(fp8_scales=True))

    prune_misplaced_packed_attrs(q_model)
    val_after = _eval_val_7b_agree(q_model, val_shard, device)
    del opt_s, opt_nh, ste_mods
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "before": val_before,
        "after": val_after,
        "steps": steps,
        "tokens_trained": steps * batch_size * grad_accum * int(val_shard["input_ids"].shape[1]),
        "total_code_flips": total_flips,
        "codebook_max_abs_drift": cb_drift,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SphereLUT v2.2.0 M2: Distill Qwen3-0.6B 8x K(4) draft on Qwen3-14B shards")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--stages", type=int, default=8)
    ap.add_argument("--bf16-steps", type=int, default=280)
    ap.add_argument("--qat-steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--bf16-lr", type=float, default=6e-5)
    ap.add_argument("--qat-lr-scales", type=float, default=8e-4)
    ap.add_argument("--qat-lr-norm-head", type=float, default=3e-5)
    ap.add_argument("--qat-lr-latent", type=float, default=8e-3)
    ap.add_argument("--ldlq-seqs", type=int, default=64)
    ap.add_argument("--corpus-pt", type=Path, default=DEFAULT_CORPUS_PT)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--bf16-cache", type=Path, default=DEFAULT_BF16_CACHE)
    ap.add_argument("--out-ckpt", type=Path, default=DEFAULT_OUT_CKPT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--max-slm-gib", type=float, default=0.90)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_slm = args.out_ckpt / DEFAULT_SLM_NAME
    if not args.force and args.report.exists() and out_slm.exists() and (args.out_ckpt / "manifest.json").exists():
        print(f"[draft-0.6b] Reusing completed distilled Qwen3-0.6B draft at {out_slm}", flush=True)
        return

    t_all = time.perf_counter()
    quiescence = wait_and_verify_gpu_quiescence(timeout_s=args.wait_gpu_timeout, label="m2-draft-0p6b")
    set_deterministic_env(SEED, strict_ref=True)

    holdout_sha_before = sha256_file(BASE_HOLDOUT_MANIFEST)
    assert holdout_sha_before == EXPECTED_BASE_HOLDOUT_SHA256

    snap_dir = _resolve_local_snapshot(args.model_id)
    model_rev = snap_dir.name
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)
    splits, _ = load_splits_readonly(
        model_id=args.model_id,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=BASE_HOLDOUT_MANIFEST,
    )

    corpus_blob = torch.load(args.corpus_pt, map_location="cpu", weights_only=False)
    cal_tokens = cast(torch.Tensor, corpus_blob["train_tokens"])[: args.ldlq_seqs, :1024].to(torch.long).contiguous()
    del corpus_blob

    shard_paths = sorted(args.teacher_dir.glob("train_shard_*.pt"))
    val_path = args.teacher_dir / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"Missing Qwen3-14B sparse teacher shards in {args.teacher_dir}")

    stream = SparseTeacherShardStream(shard_paths=shard_paths, val_path=val_path)
    val_shard = stream.get_val_shard()
    assert val_shard is not None

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    print(f"[draft-0.6b] Loading {args.model_id} in FP32 (rev={model_rev}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(str(snap_dir), dtype=torch.float32, use_kernels=False, local_files_only=True)

    # Stage 1: Full-parameter BF16-autocast 14B-logit distillation
    if args.bf16_steps > 0 and args.bf16_cache.exists() and not args.force:
        print(f"[draft-0.6b] Loading cached BF16 14B-distilled weights from {args.bf16_cache} ...", flush=True)
        blob = torch.load(args.bf16_cache, map_location="cpu", weights_only=False)
        inner: Any = getattr(model, "model", None)
        lmh: Any = getattr(model, "lm_head", None)
        if inner is not None and lmh is not None and lmh.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
            lmh.weight = nn.Parameter(lmh.weight.detach().clone())
        model.load_state_dict(blob["state_dict"], strict=True)
        stage1_stats = blob.get("stage1_stats", {"loaded_from_cache": True})
        del blob
    elif args.bf16_steps > 0:
        stage1_stats = _distill_bf16_stage1(
            model=model,
            stream=stream,
            val_shard=val_shard,
            steps=args.bf16_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.bf16_lr,
            device=device,
        )
        args.bf16_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = args.bf16_cache.with_suffix(".pt.tmp")
        torch.save(
            {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "stage1_stats": stage1_stats},
            tmp_c,
        )
        os.replace(tmp_c, args.bf16_cache)
        print(f"[draft-0.6b] Saved BF16 distilled cache -> {args.bf16_cache}", flush=True)
    else:
        stage1_stats = {"skipped": True}

    model.to("cpu")
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: QuaRot fold + Hybrid-Corpus Group-FP8 Block-LDLQ + Hessian Cayley R2
    print(f"[draft-0.6b] Stage 2: QuaRot fold + {args.stages}x K(4) Hybrid-Corpus Block-LDLQ ...", flush=True)
    fold_info = fold_quarot_rotations(model, seed=SEED, register_hooks=False)
    signs_r1 = fold_info.get("signs_r1")
    signs_mlp = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp, torch.Tensor)

    spec: dict[str, Any] = {
        "kind": "sphere_mstage",
        "multishell": f"K4-{args.stages}st",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
        "damp": 2e-2,
        "beam": 8,
        "cd_iters": 2,
    }
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded_cpu_model=model,
        cal_tokens=cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cuda",
        n_seqs=args.ldlq_seqs,
        seq_slice=1024,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        train_codebook=False,
        train_gammas=True,
        use_cayley_r2=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    cayley_r2 = cast(torch.Tensor | None, getattr(q_model, "_lattice_cayley_r2", None))

    # Stage 3: Packed-STE QAT Polish against Qwen3-14B Top-128 shards
    if args.qat_steps > 0:
        stage3_stats = _packed_ste_qat_stage3(
            q_model=q_model,
            stream=stream,
            val_shard=val_shard,
            steps=args.qat_steps,
            reassign_every=50,
            freeze_last_steps=min(60, max(args.qat_steps // 4, 20)),
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr_scales=args.qat_lr_scales,
            lr_norm_head=args.qat_lr_norm_head,
            lr_latent=args.qat_lr_latent,
            device=device,
        )
    else:
        v_ptq = _eval_val_7b_agree(q_model, val_shard, device)
        stage3_stats = {"skipped": True, "after": v_ptq, "codebook_max_abs_drift": 0.0}

    stream.close()
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    assert peak_vram_gib <= 12.0, f"Peak VRAM exceeded 12 GiB: {peak_vram_gib}"

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] < 1e-4, f"Packed parity failed: {parity}"

    q_model.to("cpu")
    torch.cuda.empty_cache()
    wt2 = streamed_evaluate_perplexity(q_model, splits.wt2_tokens, device="cuda", max_blocks=None, batch_size=2, layer_stream=True)
    print(
        f"[draft-0.6b] Final WT2 Full={wt2['ppl']:.4f}, WT2 Half={wt2['ppl_second_half']:.4f}, "
        f"parity={parity['max_abs_diff']:.2e}, peak_vram={peak_vram_gib:.3f} GiB",
        flush=True,
    )

    stage3_after = cast(dict[str, Any], stage3_stats.get("after") or {})
    q_model.to("cuda")
    args.out_ckpt.mkdir(parents=True, exist_ok=True)
    save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=args.out_ckpt,
        model_id=args.model_id,
        model_rev=model_rev,
        run_id="qwen3_0p6b_k4_8st_distill14b",
        spec=spec,
        signs_r1=signs_r1 if isinstance(signs_r1, torch.Tensor) else None,
        signs_mlp=signs_mlp,
        probe_tokens=splits.probe_tokens,
        metrics={
            "wt2_ppl": round(float(wt2["ppl"]), 4),
            "wt2_ppl_c2048_half": round(float(wt2["ppl_second_half"]), 4),
            "val_top1_agree_14b": stage3_after.get("val_top1_agree_7b"),
            "val_kl_14b": stage3_after.get("val_kl_7b"),
            "cayley_r2": q_meta.get("cayley_r2_hessian"),
        },
        cayley_r1=None,
        cayley_r2=cayley_r2,
        trained_codebook_mirror_dir=None,
        device="cuda",
    )
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    tok_src = snap_dir / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, args.out_ckpt / "tokenizer.json")

    print(f"[draft-0.6b] Stage 4: Exporting .slm v1 (--no-with-kvhist --with-mips) -> {out_slm} ...", flush=True)
    exp_cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        "--ckpt",
        str(args.out_ckpt),
        "--out",
        str(out_slm),
        "--no-with-kvhist",
        "--with-mips",
        "--device",
        "cuda",
    ]
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if exp_proc.returncode != 0:
        raise RuntimeError(f".slm export failed:\nSTDOUT:\n{exp_proc.stdout}\nSTDERR:\n{exp_proc.stderr}")
    slm_info = json.loads(exp_proc.stdout)
    slm_gib = round(out_slm.stat().st_size / (1024**3), 4)
    assert slm_gib <= float(args.max_slm_gib), f"Draft .slm exceeds {args.max_slm_gib} GiB cap: {slm_gib}"

    holdout_sha_after = sha256_file(BASE_HOLDOUT_MANIFEST)
    assert holdout_sha_after == holdout_sha_before, "Holdout manifest mutated!"

    summary = {
        "schema_version": "spherelut_v2_2_qwen3_0p6b_draft_distill14b_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "model_rev": model_rev,
        "stages": args.stages,
        "bpd_eff": 4.0625,
        "quiescence_preflight": quiescence,
        "stage1_bf16_distill": stage1_stats,
        "stage2_ptq_meta": q_meta,
        "stage3_packed_ste_qat": stage3_stats,
        "wt2": wt2,
        "parity": parity,
        "peak_vram_gib": peak_vram_gib,
        "out_ckpt": str(args.out_ckpt),
        "out_slm": str(out_slm),
        "out_slm_gib": slm_gib,
        "out_slm_sha256": sha256_file(out_slm),
        "slm_export": slm_info,
        "holdout_manifest_sha256": holdout_sha_after,
        "wall_s": round(time.perf_counter() - t_all, 2),
    }
    atomic_write_json(args.report, summary)
    print(
        f"[draft-0.6b] DONE | val_kl_14b={stage3_after.get('val_kl_7b')} | "
        f"val_top1_agree_14b={stage3_after.get('val_top1_agree_7b')} | "
        f"WT2={wt2['ppl']:.4f} | slm={slm_gib:.4f} GiB | wall={summary['wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
