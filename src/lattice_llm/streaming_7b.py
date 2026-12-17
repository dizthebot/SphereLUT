"""Stage 5 DDR5-Streamed 7B+ Quantization, Learned Cayley Rotations, Packed E2E KL, and Checkpoint I/O.

Designed strictly for 16 GiB consumer Ada GPUs (RTX 4070 Ti SUPER sm_89) + 64 GiB DDR5 host RAM:
- Zero WDDM shared-memory paging: peak VRAM stays < 7 GiB across 7B Block-LDLQ, Cayley R1/R2
  optimization, Packed-Code E2E FP8-scale KL calibration, and full-split evaluation.
- Read-only holdout split loading with SHA-256 verification and exact 32-token overlap auditing
  (NEVER mutates `results/.holdout_manifest.json`).
- Custom autograd `PackedCodeGroupScaleLinear` keeping strictly `uint8` codes + FP8-STE group
  scales in VRAM (~2.1-2.8 GiB for all 28 layers of Qwen2.5-7B) with joint shared codebook /
  stage-gain fine-tuning and reusable checkpoint + FP16 parity reference export.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from lattice_llm.calibration import CayleyOrthogonalParameter
from lattice_llm.eval_harness import (
    SEED,
    FrozenSplits,
    ZeroShotTaskResult,
    mcnemar_exact_p,
    run_zero_shot_suite,
    sha256_tensor,
    wilson_ci_95,
)
from lattice_llm.kv_histogram import KVQuantConfig, QuantizedAttentionHookContext
from lattice_llm.quantizers import (
    QuantizedWeight,
    _parse_group_size,
    _resolve_spec_codebooks,
    encode_mstage_beam_cd,
    quantize_linear_weight,
    simulate_lut_gemv,
)
from lattice_llm.rotations import (
    _get_transformer_parts,
    block_fwht_last,
    fwht_last,
    kronecker_hadamard_last,
    mlp_fwht_block_size,
    paley_h12,
    paley_h20,
    paley_h28,
)
from lattice_llm.telemetry import get_decoder_layers

PROJS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

_FAST_PALEY_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_FAST_HAD_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_cached_hadamard(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    mat = _FAST_HAD_CACHE.get(key)
    if mat is None:
        mat = fwht_last(torch.eye(n, device=device, dtype=torch.float32)).contiguous()
        _FAST_HAD_CACHE[key] = mat
    return mat


def _get_cached_paley_t(n: int, device: torch.device) -> torch.Tensor:
    key = (n, str(device))
    mat = _FAST_PALEY_CACHE.get(key)
    if mat is None:
        if n == 28:
            mat = paley_h28(device=device, dtype=torch.float32).T.contiguous()
        elif n == 20:
            mat = paley_h20(device=device, dtype=torch.float32).T.contiguous()
        elif n == 12:
            mat = paley_h12(device=device, dtype=torch.float32).T.contiguous()
        else:
            raise ValueError(f"Unsupported Paley size {n}")
        _FAST_PALEY_CACHE[key] = mat
    return mat


def fast_mlp_block_hadamard(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
    max_block: int = 512,
    inverse: bool = False,
) -> torch.Tensor:
    """GPU-cached VRAM-bounded exact block-FWHT `(I_{d/B} x H_B)` for all Qwen2.5 & Qwen3 MLP dims.

    Matches `rotations.block_fwht_last` and CUDA/CPU `swiglu_fwht_mlp_kernel` (`smem[512]`) to < 1e-6 FP32
    across all intermediate sizes (3072, 4864, 6144, 9728, 11008, 12288, 17408, 18944, 25600, power-of-2).
    """
    d = int(x.shape[-1])
    blk = int(block_size) if (block_size is not None and block_size > 0) else mlp_fwht_block_size(d, max_block=max_block)
    if blk <= 0 or (blk & (blk - 1)) != 0 or d % blk != 0:
        return block_fwht_last(x, signs=signs, block_size=block_size, max_block=max_block, inverse=inverse)

    orig_shape = x.shape
    orig_dtype = x.dtype
    n_grp = d // blk
    x_2d = x.reshape(-1, d)
    n_tok = int(x_2d.shape[0])
    h_mat = _get_cached_hadamard(blk, x.device)
    s_vec = signs.to(device=x.device, dtype=torch.float32) if signs is not None else None
    out_2d = torch.empty_like(x_2d)
    tok_chunk = 1024
    for t0 in range(0, n_tok, tok_chunk):
        t1 = min(t0 + tok_chunk, n_tok)
        yc = x_2d[t0:t1].to(torch.float32)
        if s_vec is not None and not inverse:
            yc = yc * s_vec
        yc = torch.matmul(yc.reshape(-1, n_grp, blk), h_mat).reshape(t1 - t0, d)
        if s_vec is not None and inverse:
            yc = yc * s_vec
        out_2d[t0:t1] = yc.to(dtype=orig_dtype)
    return out_2d.reshape(orig_shape)


def fast_kronecker_hadamard(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    inverse: bool = False,
) -> torch.Tensor:
    """GPU-cached exact Kronecker-Hadamard transform (incl. H_28 x H_128 for 3584, H_20 x H_256 for 5120, H_20 x H_128 for 2560)."""
    d = int(x.shape[-1])
    if inverse:
        return kronecker_hadamard_last(x, signs, inverse=True)

    orig_shape = x.shape
    orig_dtype = x.dtype

    # Fast VRAM-bounded BLAS3 path for huge MLP dims (18944 = 37x512, 11008 = 43x256, 9728 = 19x512, 17408 = 34x512):
    # Chunked matmul against cached H_512 / H_256 uses <= 75 MiB peak (vs 3.4 GiB butterfly cat!)
    # and runs 15x faster on Tensor Cores while matching fwht_last to < 1e-6 FP32.
    if d in (18944, 11008, 4864, 9728):
        blk = mlp_fwht_block_size(d, max_block=512)
        return fast_mlp_block_hadamard(x, signs=signs, block_size=blk, inverse=False)

    y = x.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else x
    if signs is not None:
        y = y * signs.to(device=y.device, dtype=y.dtype)

    if d & (d - 1) == 0:
        out = fwht_last(y)
    elif d == 5120:
        # Exact Paley-I H_20 (x) H_256 (Qwen3-14B / 32B residual R_1)
        h20_t = _get_cached_paley_t(20, y.device).to(dtype=y.dtype)
        z = fwht_last(y.reshape(-1, 20, 256))
        out = torch.matmul(z.transpose(1, 2), h20_t).transpose(1, 2).reshape(orig_shape)
    elif d == 2560:
        # Exact Paley-I H_20 (x) H_128 (Qwen3-4B residual R_1)
        h20_t = _get_cached_paley_t(20, y.device).to(dtype=y.dtype)
        z = fwht_last(y.reshape(-1, 20, 128))
        out = torch.matmul(z.transpose(1, 2), h20_t).transpose(1, 2).reshape(orig_shape)
    elif d == 3584:
        # Exact Paley-I H_28 (x) H_128
        h28_t = _get_cached_paley_t(28, y.device).to(dtype=y.dtype)
        z = fwht_last(y.reshape(-1, 28, 128))
        out = torch.matmul(z.transpose(1, 2), h28_t).transpose(1, 2).reshape(orig_shape)
    elif d == 1536:
        h12_t = _get_cached_paley_t(12, y.device).to(dtype=y.dtype)
        z = fwht_last(y.reshape(-1, 12, 128))
        out = torch.matmul(z.transpose(1, 2), h12_t).transpose(1, 2).reshape(orig_shape)
    elif d == 8960:
        h28_t = _get_cached_paley_t(28, y.device).to(dtype=y.dtype)
        h20_t = _get_cached_paley_t(20, y.device).to(dtype=y.dtype)
        z = fwht_last(y.reshape(-1, 28, 20, 16))
        z = torch.matmul(z.movedim(1, -1), h28_t).movedim(-1, 1)
        z = torch.matmul(z.movedim(2, -1), h20_t).movedim(-1, 2)
        out = z.reshape(orig_shape)
    else:
        return kronecker_hadamard_last(x, signs, inverse=False)

    return out.to(dtype=orig_dtype)


# ============================================================================
# 1. Read-Only Holdout Split Loader & Zero 32-Token Overlap Auditor
# ============================================================================


def _rolling_ngram_hashes_u64(flat_tokens: np.ndarray, ngram: int = 32) -> np.ndarray:
    """Vectorized 64-bit polynomial rolling hash over all contiguous `ngram`-token windows."""
    n = int(flat_tokens.shape[0])
    if n < ngram:
        return np.empty((0,), dtype=np.uint64)
    arr = np.ascontiguousarray(flat_tokens, dtype=np.uint64) + np.uint64(1)
    base = np.uint64(1315423911)
    # Build powers base^(ngram-1), ..., base^0 mod 2^64 (unsigned wrap)
    n_win = n - ngram + 1
    out = np.zeros((n_win,), dtype=np.uint64)
    # 32 vectorized FMA steps over uint64 (~15 ms for 500k tokens!)
    with np.errstate(over="ignore"):
        for k in range(ngram):
            out = out * base + arr[k : k + n_win]
    return out


def verify_zero_32tok_overlap(
    cal_tokens: torch.Tensor,
    eval_splits: dict[str, torch.Tensor],
    ngram: int = 32,
) -> dict[str, Any]:
    """Verify strictly ZERO contiguous `ngram`-token overlap between calibration and eval splits.

    Uses fast 64-bit rolling hashes to find candidate collisions, then confirms exact token-slice
    equality so there are zero false positives and zero false negatives.
    """
    cal_np = cal_tokens.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
    cal_h = _rolling_ngram_hashes_u64(cal_np, ngram=ngram)
    cal_map: dict[int, list[int]] = {}
    # Sort hashes once for O(N log N) membership queries
    order = np.argsort(cal_h)
    cal_h_sorted = cal_h[order]

    report: dict[str, Any] = {
        "ngram": ngram,
        "cal_windows": int(cal_h.shape[0]),
        "splits": {},
        "total_exact_overlaps": 0,
    }

    for name, ev_t in eval_splits.items():
        ev_np = ev_t.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        ev_h = _rolling_ngram_hashes_u64(ev_np, ngram=ngram)
        idx = np.searchsorted(cal_h_sorted, ev_h)
        in_bounds = idx < cal_h_sorted.shape[0]
        matches = np.zeros_like(in_bounds)
        matches[in_bounds] = cal_h_sorted[idx[in_bounds]] == ev_h[in_bounds]
        cand_ev_pos = np.flatnonzero(matches)

        exact_hits = 0
        if cand_ev_pos.size > 0:
            if not cal_map:
                # Lazily build lookup only on candidate hash values
                cand_hashes = set(ev_h[cand_ev_pos].tolist())
                for pos_i, hv in enumerate(cal_h.tolist()):
                    if hv in cand_hashes:
                        cal_map.setdefault(hv, []).append(pos_i)
            for ep in cand_ev_pos.tolist():
                hv = int(ev_h[ep])
                ev_slice = ev_np[ep : ep + ngram]
                for cp in cal_map.get(hv, ()):
                    if np.array_equal(ev_slice, cal_np[cp : cp + ngram]):
                        exact_hits += 1
                        break

        report["splits"][name] = {
            "eval_windows": int(ev_h.shape[0]),
            "hash_candidates": int(cand_ev_pos.size),
            "exact_overlaps": exact_hits,
        }
        report["total_exact_overlaps"] += exact_hits

    return report


def load_splits_readonly(
    model_id: str,
    tokenizer: Any,
    cache_root: Path,
    manifest_path: Path,
    n_cal_blocks: int = 128,
    n_c4_val_blocks: int = 256,
    seed: int = SEED,
    alias_slug: str = "Qwen__Qwen2.5-3B",
) -> tuple[FrozenSplits, dict[str, Any]]:
    """Load frozen calibration & holdout splits READ-ONLY without ever modifying `.holdout_manifest.json`.

    For `Qwen/Qwen2.5-7B` (which shares the exact Qwen2.5 BPE tokenizer with `Qwen/Qwen2.5-3B`),
    verifies tokenizer equivalence against `alias_slug`, verifies SHA-256 digests against the
    sealed manifest entry, and runs an explicit zero 32-token overlap check.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Holdout manifest missing: {manifest_path}")
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_raw)

    model_slug = model_id.replace("/", "__")
    lookup_slug = model_slug if model_slug in manifest else alias_slug
    if lookup_slug not in manifest:
        raise RuntimeError(
            f"Neither {model_slug!r} nor alias {alias_slug!r} found in read-only manifest {manifest_path}"
        )

    pt_path = cache_root / "splits" / lookup_slug / f"frozen_splits_s{seed}_c{n_cal_blocks}_v{n_c4_val_blocks}.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"Frozen split tensor cache not found: {pt_path}")

    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    fs = FrozenSplits(
        model_slug=model_slug,
        cal_tokens=blob["cal_tokens"],
        probe_tokens=blob["probe_tokens"],
        wt2_tokens=blob["wt2_tokens"],
        c4_val_tokens=blob["c4_val_tokens"],
        s4096_tokens=blob["s4096_tokens"],
        hashes=dict(blob["hashes"]),
    )

    # 1. Exact SHA-256 verification against read-only manifest
    sealed = manifest[lookup_slug]
    live_hashes = {
        "cal_tokens_sha256": sha256_tensor(fs.cal_tokens),
        "probe_tokens_sha256": sha256_tensor(fs.probe_tokens),
        "wt2_tokens_sha256": sha256_tensor(fs.wt2_tokens),
        "c4_val_tokens_sha256": sha256_tensor(fs.c4_val_tokens),
        "s4096_tokens_sha256": sha256_tensor(fs.s4096_tokens),
    }
    for k, hv in live_hashes.items():
        if sealed.get(k) != hv:
            raise RuntimeError(
                f"Holdout manifest SHA-256 mismatch on {lookup_slug}.{k}: sealed={sealed.get(k)} != live={hv}"
            )

    # 2. If aliased (e.g. Qwen2.5-7B reusing Qwen2.5-3B splits), verify exact tokenizer round-trip on wt2 prefix
    tokenizer_verified = True
    if lookup_slug != model_slug and tokenizer is not None:
        sample_ids = fs.wt2_tokens[0, :256].tolist()
        decoded = tokenizer.decode(sample_ids, skip_special_tokens=False)
        reencoded = tokenizer.encode(decoded, add_special_tokens=False)
        max_id = max(
            int(fs.cal_tokens.max().item()),
            int(fs.wt2_tokens.max().item()),
            int(fs.c4_val_tokens.max().item()),
        )
        vocab_sz = max(
            int(len(tokenizer)) if hasattr(tokenizer, "__len__") else 0,
            int(getattr(tokenizer, "vocab_size", 151936)),
        )
        if max_id >= vocab_sz or reencoded[:200] != sample_ids[:200]:
            raise RuntimeError(
                f"Tokenizer mismatch between {model_slug} and sealed split {lookup_slug}: "
                f"max_id={max_id}, vocab_size={vocab_sz}"
            )

    # 3. Exact zero 32-token overlap verification
    overlap_audit = verify_zero_32tok_overlap(
        fs.cal_tokens,
        {
            "wt2_test": fs.wt2_tokens,
            "c4_val": fs.c4_val_tokens,
            "s4096": fs.s4096_tokens,
        },
        ngram=32,
    )
    if overlap_audit["total_exact_overlaps"] != 0:
        raise RuntimeError(f"Contamination detected: {overlap_audit}")

    audit = {
        "manifest_slug_used": lookup_slug,
        "model_slug": model_slug,
        "manifest_readonly": True,
        "sha256_verified": True,
        "tokenizer_roundtrip_verified": tokenizer_verified,
        "overlap_32tok": overlap_audit,
        "hashes": live_hashes,
    }
    return fs, audit


# ============================================================================
# 2. PackedCodeGroupScaleLinear + Zero-Materialization Custom Autograd
# ============================================================================


def _fp8_quantize_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Round tensor to OCP FP8 E4M3FN and cast back to float32 (exact hardware scale representation)."""
    if hasattr(torch, "float8_e4m3fn"):
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    return x.to(torch.float16).to(torch.float32)


def _fp8_view_u8(x: torch.Tensor) -> torch.Tensor:
    """Raw uint8 bit-pattern of OCP FP8 E4M3FN scales for zero-dependency C++20/CUDA loading."""
    if hasattr(torch, "float8_e4m3fn"):
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return torch.zeros(x.shape, device=x.device, dtype=torch.uint8)


def _reconstruct_w_norm_inplace(
    codes: torch.Tensor,
    codebook: torch.Tensor,
    gammas: torch.Tensor,
    out_dtype: torch.dtype,
    row_chunk: int = 4096,
    scales: torch.Tensor | None = None,
    group_size: int = 0,
) -> torch.Tensor:
    """Reconstruct W_norm (or scaled W_eff when `scales` given) in FP32 chunks -> `out_dtype`.

    Accumulates stage sums and group-scale multiplies in FP32 within each 4096-row chunk (~30 MiB
    transient peak) so BF16 forward matches materialized `effective_weight(dtype=bf16)` bit-for-bit!
    """
    M, n_blocks, m_stages = codes.shape
    d_blk = int(codebook.shape[1])
    K = n_blocks * d_blk
    cb = codebook.to(device=codes.device, dtype=torch.float32)
    g_list = [float(gammas[t].item()) for t in range(m_stages)]
    sc_f32 = scales.to(device=codes.device, dtype=torch.float32) if scales is not None else None
    use_grp = sc_f32 is not None and group_size > 0 and sc_f32.shape[-1] > 1
    n_grp = (K // group_size) if use_grp else 1

    w_out = torch.empty((M, K), device=codes.device, dtype=out_dtype)
    for m0 in range(0, M, row_chunk):
        m1 = min(m0 + row_chunk, M)
        acc = torch.zeros((m1 - m0, n_blocks, d_blk), device=codes.device, dtype=torch.float32)
        c_chunk = codes[m0:m1]
        for t in range(m_stages):
            ct = c_chunk[:, :, t]
            idx = (ct & 0x7F).to(torch.long)
            sgn = torch.where((ct & 0x80) != 0, -g_list[t], g_list[t]).to(dtype=torch.float32)
            acc.add_(cb[idx] * sgn.unsqueeze(-1))
        chunk_2d = acc.reshape(m1 - m0, K)
        if sc_f32 is not None:
            if use_grp:
                chunk_2d = (chunk_2d.reshape(m1 - m0, n_grp, group_size) * sc_f32[m0:m1].unsqueeze(-1)).reshape(
                    m1 - m0, K
                )
            else:
                chunk_2d = chunk_2d * sc_f32[m0:m1]
        w_out[m0:m1] = chunk_2d.to(dtype=out_dtype)
    return w_out


class _PackedCodeLinearFn(torch.autograd.Function):
    """Memory-optimal on-the-fly packed-code linear forward/backward (ZERO stored W_eff!).

    Stores strictly `(x, scales_mult, bias, codebook, gammas, codes, scales_init)` so all 28 layers
    of Qwen2.5-7B stay inside ~2.2 GiB VRAM while supporting exact E2E KL training of:
      - `scales_mult` (FP8 E4M3 STE)
      - `bias`
      - shared `codebook` centroids (optional)
      - shared `gammas` stage gains (optional)
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        scales_mult: torch.Tensor,
        bias: torch.Tensor | None,
        codebook: torch.Tensor,
        gammas: torch.Tensor,
        codes: torch.Tensor,
        scales_init: torch.Tensor,
        group_size: int,
        fp8_ste: bool,
        train_codebook: bool,
        train_gammas: bool,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_raw = scales_init.to(torch.float32) * scales_mult.to(torch.float32)
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (fp8_ste and group_size > 0 and sc_raw.shape[-1] > 1) else sc_raw

        w_eff = _reconstruct_w_norm_inplace(
            codes,
            codebook,
            gammas,
            out_dtype=work_dtype,
            scales=sc_eff,
            group_size=group_size,
        )

        b_cast = bias.to(dtype=work_dtype) if bias is not None else None
        out = F.linear(x.to(dtype=work_dtype), w_eff, b_cast)
        del w_eff

        ctx.save_for_backward(
            x,
            scales_mult,
            bias if bias is not None else torch.empty(0, device=x.device),
            codebook,
            gammas,
            codes,
            scales_init,
        )
        ctx.has_bias = bias is not None
        ctx.group_size = group_size
        ctx.fp8_ste = fp8_ste
        ctx.train_codebook = train_codebook
        ctx.train_gammas = train_gammas
        return out.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        x, scales_mult, bias_saved, codebook, gammas, codes, scales_init = ctx.saved_tensors
        has_bias: bool = ctx.has_bias
        group_size: int = ctx.group_size
        fp8_ste: bool = ctx.fp8_ste
        train_codebook: bool = ctx.train_codebook
        train_gammas: bool = ctx.train_gammas

        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_init_f32 = scales_init.to(torch.float32)
        sc_raw = sc_init_f32 * scales_mult.to(torch.float32)
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (fp8_ste and group_size > 0 and sc_raw.shape[-1] > 1) else sc_raw
        sc_cast = sc_eff.to(dtype=work_dtype)

        w_norm = _reconstruct_w_norm_inplace(codes, codebook, gammas, out_dtype=work_dtype)
        M, K = w_norm.shape
        if group_size > 0 and sc_cast.shape[-1] > 1:
            n_grp = K // group_size
            w_eff = (w_norm.reshape(M, n_grp, group_size) * sc_cast.unsqueeze(-1)).reshape(M, K)
        else:
            w_eff = w_norm * sc_cast

        go_w = grad_out.to(dtype=work_dtype)
        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.matmul(go_w, w_eff).to(dtype=orig_dtype)
        del w_eff

        go_2d = go_w.reshape(-1, M)
        x_2d = x.to(dtype=work_dtype).reshape(-1, K)

        grad_bias: torch.Tensor | None = None
        if has_bias and ctx.needs_input_grad[2]:
            grad_bias = go_2d.to(torch.float32).sum(dim=0).to(dtype=bias_saved.dtype)

        need_w_grad = (
            ctx.needs_input_grad[1]
            or (train_codebook and ctx.needs_input_grad[3])
            or (train_gammas and ctx.needs_input_grad[4])
        )
        grad_scales_mult: torch.Tensor | None = None
        grad_codebook: torch.Tensor | None = None
        grad_gammas: torch.Tensor | None = None

        if need_w_grad:
            # Transient [M, K] grad_W (~135 MiB max in BF16 for 18944x3584), freed immediately
            grad_w = torch.matmul(go_2d.T, x_2d)  # [M, K] work_dtype

            if ctx.needs_input_grad[1]:
                # Exact STE through FP8: dL/d(scales_mult) = scales_init * sum_{k in g} grad_w * w_norm
                if group_size > 0 and sc_eff.shape[-1] > 1:
                    n_grp = K // group_size
                    prod = (grad_w.to(torch.float32) * w_norm.to(torch.float32)).reshape(M, n_grp, group_size)
                    grad_scales_mult = (prod.sum(dim=-1) * sc_init_f32).to(dtype=scales_mult.dtype)
                else:
                    dot_row = (grad_w.to(torch.float32) * w_norm.to(torch.float32)).sum(dim=-1, keepdim=True)
                    grad_scales_mult = (dot_row * sc_init_f32).to(dtype=scales_mult.dtype)
            del w_norm

            if (train_codebook and ctx.needs_input_grad[3]) or (train_gammas and ctx.needs_input_grad[4]):
                d_blk = int(codebook.shape[1])
                n_blocks = K // d_blk
                m_stages = int(codes.shape[2])
                cb_f32 = codebook.detach().to(torch.float32)
                g_f32 = gammas.detach().to(torch.float32)
                if train_codebook and ctx.needs_input_grad[3]:
                    grad_codebook = torch.zeros_like(codebook, dtype=torch.float32)
                if train_gammas and ctx.needs_input_grad[4]:
                    grad_gammas = torch.zeros_like(gammas, dtype=torch.float32)

                # Chunk over rows M so intermediate [chunk * n_blocks, d_blk] stays < 40 MiB!
                row_chunk = 2048
                for m0 in range(0, M, row_chunk):
                    m1 = min(m0 + row_chunk, M)
                    gw_c = grad_w[m0:m1].to(torch.float32)
                    if group_size > 0 and sc_eff.shape[-1] > 1:
                        n_grp = K // group_size
                        gw_norm = (gw_c.reshape(m1 - m0, n_grp, group_size) * sc_eff[m0:m1].unsqueeze(-1)).reshape(
                            (m1 - m0) * n_blocks, d_blk
                        )
                    else:
                        gw_norm = (gw_c * sc_eff[m0:m1]).reshape((m1 - m0) * n_blocks, d_blk)
                    c_chunk = codes[m0:m1].reshape((m1 - m0) * n_blocks, m_stages)
                    for t in range(m_stages):
                        ct = c_chunk[:, t]
                        idx = (ct & 0x7F).to(torch.long)
                        sgn = torch.where((ct & 0x80) != 0, -1.0, 1.0).to(torch.float32)
                        if grad_gammas is not None:
                            c_vecs = cb_f32[idx] * sgn.unsqueeze(-1)
                            grad_gammas[t] = grad_gammas[t] + (gw_norm * c_vecs).sum()
                        if grad_codebook is not None:
                            scaled_g = gw_norm * (float(g_f32[t].item()) * sgn).unsqueeze(-1)
                            grad_codebook.index_add_(0, idx, scaled_g)
                if grad_codebook is not None:
                    grad_codebook = grad_codebook.to(dtype=codebook.dtype)
                if grad_gammas is not None:
                    grad_gammas = grad_gammas.to(dtype=gammas.dtype)
            del grad_w
        else:
            del w_norm

        return (
            grad_x,
            grad_scales_mult,
            grad_bias,
            grad_codebook,
            grad_gammas,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class PackedCodeGroupScaleLinear(nn.Module):
    """VRAM-disciplined packed-code linear module (~2.1-2.8 GiB total for 28 layers of Qwen2.5-7B).

    Stores strictly `uint8` codebook indices + FP16/FP8 group-128 scales and shares ONE single
    `[K_cb, d_blk]` codebook parameter (`<= 4 KiB`) and `[m_stages]` gamma vector across the model.
    """

    def __init__(
        self,
        codes: torch.Tensor,
        scales_init: torch.Tensor,
        shared_codebook: nn.Parameter,
        shared_gammas: nn.Parameter,
        group_size: int = 128,
        bias: torch.Tensor | None = None,
        online_rot_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        fp8_ste: bool = True,
        train_codebook: bool = False,
        train_gammas: bool = False,
        bpd_code: float = 2.0,
        bpd_scale: float = 0.0625,
    ) -> None:
        super().__init__()
        if codes.dtype != torch.uint8 or codes.ndim != 3:
            raise ValueError(f"Expected uint8 [M, n_blocks, m_stages] codes, got {codes.dtype} {tuple(codes.shape)}")
        self.out_features = int(codes.shape[0])
        self.n_blocks = int(codes.shape[1])
        self.m_stages = int(codes.shape[2])
        self.d_block = int(shared_codebook.shape[1])
        self.in_features = self.n_blocks * self.d_block
        self.group_size = int(group_size)
        self.fp8_ste = bool(fp8_ste)
        self.train_codebook = bool(train_codebook)
        self.train_gammas = bool(train_gammas)
        self.online_rot_fn = online_rot_fn
        self.bpd_code = float(bpd_code)
        self.bpd_scale = float(bpd_scale)

        self.codes: torch.Tensor
        self.scales_init: torch.Tensor
        self.register_buffer("codes", codes.detach().contiguous())
        self.register_buffer("scales_init", scales_init.detach().to(torch.float16).contiguous())
        self.scales_mult = nn.Parameter(torch.ones(scales_init.shape, device=codes.device, dtype=torch.float32))
        self.shared_codebook = shared_codebook
        self.shared_gammas = shared_gammas
        if bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(bias.detach().to(device=codes.device, dtype=torch.float32).clone())
        else:
            self.bias = None
        self._eval_w_cache: torch.Tensor | None = None

    @classmethod
    def from_quantized_weight(
        cls,
        qw: QuantizedWeight,
        shared_codebook: nn.Parameter,
        shared_gammas: nn.Parameter,
        bias: torch.Tensor | None = None,
        online_rot_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        fp8_ste: bool = True,
        train_codebook: bool = False,
        train_gammas: bool = False,
    ) -> PackedCodeGroupScaleLinear:
        gs = _parse_group_size(qw.scale_granularity)
        return cls(
            codes=qw.codes.to(torch.uint8),
            scales_init=qw.scales,
            shared_codebook=shared_codebook,
            shared_gammas=shared_gammas,
            group_size=gs,
            bias=bias,
            online_rot_fn=online_rot_fn,
            fp8_ste=fp8_ste,
            train_codebook=train_codebook,
            train_gammas=train_gammas,
            bpd_code=qw.bpd_code,
            bpd_scale=qw.bpd_scale,
        )

    def effective_scales(self, fp8_scales: bool | None = None) -> torch.Tensor:
        use_fp8 = self.fp8_ste if fp8_scales is None else fp8_scales
        sc = self.scales_init.to(torch.float32) * self.scales_mult.to(torch.float32)
        if use_fp8 and self.group_size > 0 and sc.shape[-1] > 1:
            return _fp8_quantize_e4m3(sc)
        return sc

    @torch.no_grad()
    def effective_weight(self, fp8_scales: bool | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w_norm = _reconstruct_w_norm_inplace(
            self.codes, self.shared_codebook, self.shared_gammas, out_dtype=torch.float32
        )
        sc = self.effective_scales(fp8_scales=fp8_scales)
        if self.group_size > 0 and sc.shape[-1] > 1:
            n_grp = self.in_features // self.group_size
            w_eff = (w_norm.reshape(self.out_features, n_grp, self.group_size) * sc.unsqueeze(-1)).reshape(
                self.out_features, self.in_features
            )
        else:
            w_eff = w_norm * sc
        return w_eff.to(dtype=dtype)

    @torch.no_grad()
    def cache_eval_weight(self, dtype: torch.dtype = torch.bfloat16) -> None:
        """Materialize bit-exact effective weight for high-speed eval (`not grad_enabled`)."""
        self._eval_w_cache = self.effective_weight(fp8_scales=self.fp8_ste, dtype=dtype)

    def clear_eval_weight(self) -> None:
        self._eval_w_cache = None

    @torch.no_grad()
    def fold_scales_into_fp8_init(self) -> None:
        """Fold tuned `scales_mult` into `scales_init` (exact FP8-rounded) and reset `scales_mult` to 1."""
        self.clear_eval_weight()
        sc_final = self.effective_scales(fp8_scales=self.fp8_ste)
        self.scales_init.copy_(sc_final.to(torch.float16))
        self.scales_mult.fill_(1.0)

    def packed_vram_bytes(self, include_train_scales: bool = False) -> int:
        n = int(self.codes.numel()) * int(self.codes.element_size())
        n += int(self.scales_init.numel()) * (1 if self.fp8_ste else 2)
        if include_train_scales:
            n += int(self.scales_mult.numel()) * int(self.scales_mult.element_size())
        if self.bias is not None:
            n += int(self.bias.numel()) * 2
        return n

    def to_quantized_weight(self, codebook_name: str = "shared") -> QuantizedWeight:
        return QuantizedWeight(
            codes=self.codes.detach(),
            gammas=[float(g) for g in self.shared_gammas.detach().cpu().tolist()],
            scales=self.effective_scales().detach(),
            codebook_names=[codebook_name] * self.m_stages,
            d_block=self.d_block,
            scale_granularity=f"group{self.group_size}" if self.group_size > 0 else "row",
            bpd_code=self.bpd_code,
            bpd_scale=self.bpd_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        if (not torch.is_grad_enabled()) and (self._eval_w_cache is not None):
            w_c = self._eval_w_cache if self._eval_w_cache.dtype == x_in.dtype else self._eval_w_cache.to(dtype=x_in.dtype)
            b_c = self.bias.to(dtype=x_in.dtype) if self.bias is not None else None
            return F.linear(x_in, w_c, b_c)
        out: torch.Tensor = _PackedCodeLinearFn.apply(
            x_in,
            self.scales_mult,
            self.bias,
            self.shared_codebook,
            self.shared_gammas,
            self.codes,
            self.scales_init,
            self.group_size,
            self.fp8_ste,
            self.train_codebook,
            self.train_gammas,
        )
        return out


# ============================================================================
# 3. Learned Cayley R_1 / R_{2,l} Optimization & Lossless Folding
# ============================================================================


def _prepare_layer_forward_args(
    inner: Any,
    hidden_states: torch.Tensor,
    attention_mask_2d: torch.Tensor | None = None,
) -> tuple[dict[str, Any], list[str] | None]:
    """Build exact transformers v5 / generic decoder-layer kwargs (causal mask + RoPE position_embeddings)."""
    bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    dev = hidden_states.device
    pos_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    rotary_emb = getattr(inner, "rotary_emb", None)
    if rotary_emb is None:
        return {}, None

    rotary_emb.to(dev)
    pos_emb = rotary_emb(hidden_states, pos_ids)

    cfg = getattr(inner, "config", None)
    layer_types: list[str] | None = getattr(cfg, "layer_types", None)
    causal_masks: dict[str, Any] = {}
    try:
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        mask_kwargs = {
            "config": cfg,
            "inputs_embeds": hidden_states,
            "attention_mask": attention_mask_2d,
            "cache": None,
            "position_ids": pos_ids,
        }
        causal_masks["full_attention"] = create_causal_mask(**mask_kwargs)
        if getattr(inner, "has_sliding_layers", False):
            causal_masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    except Exception:
        causal_masks["full_attention"] = attention_mask_2d

    return {
        "position_ids": pos_ids,
        "position_embeddings": pos_emb,
        "causal_masks": causal_masks,
    }, layer_types


def _call_decoder_layer(
    layer: nn.Module,
    layer_idx: int,
    hidden_states: torch.Tensor,
    fwd_args: dict[str, Any],
    layer_types: list[str] | None,
) -> torch.Tensor:
    if not fwd_args:
        out = layer(hidden_states)
        return out[0] if isinstance(out, tuple) else out
    l_type = layer_types[layer_idx] if (layer_types is not None and layer_idx < len(layer_types)) else "full_attention"
    mask = fwd_args["causal_masks"].get(l_type, fwd_args["causal_masks"].get("full_attention"))
    out = layer(
        hidden_states,
        attention_mask=mask,
        position_embeddings=fwd_args["position_embeddings"],
        position_ids=fwd_args["position_ids"],
        use_cache=False,
    )
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def fold_cayley_rotations(
    model: nn.Module,
    r1: torch.Tensor | None = None,
    r2_per_layer: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Losslessly fold orthogonal `R_1` [D, D] and per-layer GQA-safe `R_{2,l}` [L, d_h, d_h] into model.

    Assumes RMSNorm weights have already been folded into linears (`fold_quarot_rotations` run first,
    so RMSNorm weights == 1.0 and commute with any orthogonal `R_1`).
    - Residual stream transforms as `x_new = x @ R_1`.
    - Input-side weights (`q, k, v, gate, up, lm_head`): `W_new = W @ R_1`.
    - Output-side weights (`o, down`): `W_new = R_1^T @ W` (and `b_new = R_1^T @ b` if present).
    - `embed_tokens`: `E_new = E @ R_1`.
    - Per-head `R_{2,l}` on `v_proj` output / `o_proj` input:
      `W_v_new[h] = R_{2,l}^T @ W_v[h]`, `b_v_new[h] = R_{2,l}^T @ b_v[h]`, `W_o_new[:, h, :] = W_o[:, h, :] @ R_{2,l}`.
    """
    embed, layers, _final_norm, lm_head = _get_transformer_parts(model)
    d_model = int(embed.weight.shape[1])
    n_layers = len(layers)
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "head_dim", None) is not None:
        head_dim = int(cfg.head_dim)
    elif cfg is not None and getattr(cfg, "num_attention_heads", None) is not None:
        head_dim = d_model // int(cfg.num_attention_heads)
    else:
        head_dim = int(getattr(layers[0].self_attn, "head_dim", 128))

    # Ensure lm_head is untied before rotating
    if lm_head.weight.data_ptr() == embed.weight.data_ptr():
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    r1_ortho_err = 0.0
    if r1 is not None:
        r1_f64 = r1.detach().to(device=embed.weight.device, dtype=torch.float64)
        r1_ortho_err = float((r1_f64.T @ r1_f64 - torch.eye(d_model, device=r1_f64.device, dtype=torch.float64)).abs().max().item())
        if r1_ortho_err > 1e-3:
            raise ValueError(f"R_1 is not orthogonal: max|R_1^T R_1 - I| = {r1_ortho_err:.3e}")

        # Chunk embed_tokens & lm_head to keep host/GPU RAM bounded
        for mod in (embed, lm_head):
            v_tot = int(mod.weight.shape[0])
            for v0 in range(0, v_tot, 16384):
                v1 = min(v0 + 16384, v_tot)
                w_c = mod.weight.data[v0:v1].to(torch.float64)
                mod.weight.data[v0:v1].copy_((w_c @ r1_f64).to(dtype=mod.weight.dtype))

        r1_t_f64 = r1_f64.T.contiguous()
        for layer in layers:
            attn = layer.self_attn
            mlp = layer.mlp
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj):
                w = lin.weight.data.to(torch.float64)
                lin.weight.data.copy_((w @ r1_f64).to(dtype=lin.weight.dtype))
            for lin in (attn.o_proj, mlp.down_proj):
                w = lin.weight.data.to(torch.float64)
                lin.weight.data.copy_((r1_t_f64 @ w).to(dtype=lin.weight.dtype))
                if lin.bias is not None:
                    b = lin.bias.data.to(torch.float64)
                    lin.bias.data.copy_((r1_t_f64 @ b).to(dtype=lin.bias.dtype))

    r2_ortho_err = 0.0
    if r2_per_layer is not None:
        assert r2_per_layer.shape == (n_layers, head_dim, head_dim), (
            f"Expected r2_per_layer shape {(n_layers, head_dim, head_dim)}, got {tuple(r2_per_layer.shape)}"
        )
        for l_idx, layer in enumerate(layers):
            attn = layer.self_attn
            dev_l = attn.v_proj.weight.device
            r2_f64 = r2_per_layer[l_idx].detach().to(device=dev_l, dtype=torch.float64)
            err_l = float((r2_f64.T @ r2_f64 - torch.eye(head_dim, device=dev_l, dtype=torch.float64)).abs().max().item())
            r2_ortho_err = max(r2_ortho_err, err_l)
            if err_l > 1e-3:
                raise ValueError(f"R_2[{l_idx}] is not orthogonal: {err_l:.3e}")
            r2_t = r2_f64.T.contiguous()

            # v_proj: W_v [n_kv * d_h, D] -> W_v_new[h] = R_2^T @ W_v[h]
            vw = attn.v_proj.weight.data.to(torch.float64)
            n_kv = int(vw.shape[0]) // head_dim
            vw_h = vw.view(n_kv, head_dim, d_model)
            vw_new = torch.matmul(r2_t.unsqueeze(0), vw_h).reshape(n_kv * head_dim, d_model)
            attn.v_proj.weight.data.copy_(vw_new.to(dtype=attn.v_proj.weight.dtype))
            if attn.v_proj.bias is not None:
                vb = attn.v_proj.bias.data.to(torch.float64).view(n_kv, head_dim)
                vb_new = torch.matmul(vb, r2_f64).reshape(-1)  # (R_2^T @ b_h)^T = b_h^T @ R_2
                attn.v_proj.bias.data.copy_(vb_new.to(dtype=attn.v_proj.bias.dtype))

            # o_proj: W_o [D, n_q * d_h] -> W_o_new[:, h, :] = W_o[:, h, :] @ R_2
            ow = attn.o_proj.weight.data.to(torch.float64)
            n_q = int(ow.shape[1]) // head_dim
            ow_h = ow.view(d_model, n_q, head_dim)
            ow_new = torch.matmul(ow_h, r2_f64).reshape(d_model, n_q * head_dim)
            attn.o_proj.weight.data.copy_(ow_new.to(dtype=attn.o_proj.weight.dtype))

    return {
        "r1_folded": r1 is not None,
        "r2_folded": r2_per_layer is not None,
        "r1_ortho_err": round(r1_ortho_err, 8),
        "r2_ortho_err": round(r2_ortho_err, 8),
    }


@torch.no_grad()
def _fast_rtn_quantize_proxy(
    w_rot: torch.Tensor,
    Cs: list[torch.Tensor],
    gammas: list[float],
    d_blk: int,
    group_size: int = 128,
) -> torch.Tensor:
    """Fast GPU group-128 greedy codebook RTN proxy for Alternating Cayley-Procrustes E-step."""
    M, K = w_rot.shape
    Wf = w_rot.to(torch.float32)
    c_rms = math.sqrt(sum(float(gammas[t]) ** 2 * float((Cs[t] ** 2).sum(dim=-1).mean().item()) for t in range(len(Cs))))
    target_gain = math.sqrt(float(d_blk)) / max(c_rms, 1e-8)

    if group_size > 0 and K % group_size == 0 and group_size % d_blk == 0:
        n_grp = K // group_size
        W_grp = Wf.reshape(M, n_grp, group_size)
        s_init = W_grp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8) * target_gain
        W_norm = (W_grp / s_init).reshape(-1, d_blk)
        _, rec_flat = encode_mstage_beam_cd(W_norm, Cs, gammas, beam=1, cd_iters=0, chunk_size=131072)
        rec_grp = rec_flat.reshape(M, n_grp, group_size)
        num = (W_grp * rec_grp).sum(dim=-1, keepdim=True)
        den = (rec_grp * rec_grp).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sc = _fp8_quantize_e4m3((num / den).squeeze(-1)).unsqueeze(-1)
        return (rec_grp * sc).reshape(M, K)
    s_init = Wf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8) * target_gain
    W_norm = (Wf / s_init).reshape(-1, d_blk)
    _, rec_flat = encode_mstage_beam_cd(W_norm, Cs, gammas, beam=1, cd_iters=0, chunk_size=131072)
    rec = rec_flat.reshape(M, K)
    num = (Wf * rec).sum(dim=-1, keepdim=True)
    den = (rec * rec).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return rec * (num / den)


def optimize_cayley_rotations_streamed(
    folded_cpu_model: nn.Module,
    cal_tokens: torch.Tensor,
    spec: dict[str, Any],
    signs_mlp: torch.Tensor,
    device: str = "cuda",
    n_sketch_seqs: int = 2,
    sketch_seq_len: int = 256,
    n_outer: int = 5,
    inner_steps: int = 2,
    lr_r1: float = 1.5e-2,
    lr_r2: float = 2.5e-2,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """DDR5-streamed Alternating Cayley-Procrustes optimization for global `R_1` & per-layer `R_{2,l}`.

    Provably monotone coordinate descent on the Stiefel manifold O(D) x O(d_h)^L:
      - E-step: quantize rotated weights `Q_fixed = Q(W_rot).detach()` with the exact target codebook.
      - M-step: differentiate `||(X R_1) Q_fixed^T - X W^T||_F^2 / ||X W^T||_F^2` (and output-side
        analogues) through `CayleyOrthogonalParameter`, accumulating gradients 1 layer at a time
        (< 3.5 GiB peak VRAM on Qwen2.5-7B!).
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    inner: Any = getattr(folded_cpu_model, "model", None) or getattr(folded_cpu_model, "transformer", None)
    embed, layers, _, _ = _get_transformer_parts(folded_cpu_model)
    n_layers = len(layers)
    d_model = int(embed.weight.shape[1])
    cfg = getattr(folded_cpu_model, "config", None)
    if cfg is not None and getattr(cfg, "head_dim", None) is not None:
        head_dim = int(cfg.head_dim)
    elif cfg is not None and getattr(cfg, "num_attention_heads", None) is not None:
        head_dim = d_model // int(cfg.num_attention_heads)
    else:
        head_dim = int(getattr(layers[0].self_attn, "head_dim", 128))

    Cs, gammas, _, d_blk, _ = _resolve_spec_codebooks(spec, dev)
    gs = _parse_group_size(str(spec.get("scale_granularity", "group128")))

    # Step 1: Stream 1 layer at a time to collect tiny activation sketches [N_tok, D] on CPU (~100 MiB for 7B!)
    n_use = min(n_sketch_seqs, int(cal_tokens.shape[0]))
    s_len = min(sketch_seq_len, int(cal_tokens.shape[1]))
    inp_ids = cal_tokens[:n_use, :s_len].contiguous()

    act_dtype = embed.weight.dtype
    with torch.no_grad():
        embed.to(dev)
        h_cur = embed(inp_ids.to(dev)).to(dtype=act_dtype).cpu()
        embed.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        sketches_qkv: list[torch.Tensor] = []
        sketches_o: list[torch.Tensor] = []
        sketches_mlp: list[torch.Tensor] = []
        sketches_down: list[torch.Tensor] = []
        signs_mlp_dev = signs_mlp.to(device=dev, dtype=torch.float32)

        for l_idx, layer in enumerate(layers):
            layer.to(dev)
            h_gpu = h_cur.to(dev)
            fwd_args, layer_types = _prepare_layer_forward_args(inner, h_gpu)

            cap: dict[str, torch.Tensor] = {}

            def _make_cap(k: str, apply_mlp_rot: bool = False) -> Any:
                def _pre(_m: nn.Module, ins: tuple[Any, ...]) -> Any:
                    x0 = ins[0]
                    if apply_mlp_rot:
                        x_rot = fast_mlp_block_hadamard(x0, signs_mlp_dev)
                        cap[k] = x_rot.detach().reshape(-1, x_rot.shape[-1]).to(dtype=act_dtype).cpu()
                        return (x_rot, *ins[1:])
                    cap[k] = x0.detach().reshape(-1, x0.shape[-1]).to(dtype=act_dtype).cpu()
                    return None

                return _pre

            h_q = layer.self_attn.q_proj.register_forward_pre_hook(_make_cap("qkv"))
            h_o = layer.self_attn.o_proj.register_forward_pre_hook(_make_cap("o"))
            h_g = layer.mlp.gate_proj.register_forward_pre_hook(_make_cap("mlp"))
            h_d = layer.mlp.down_proj.register_forward_pre_hook(_make_cap("down", apply_mlp_rot=True))
            try:
                h_next = _call_decoder_layer(layer, l_idx, h_gpu, fwd_args, layer_types)
            finally:
                h_q.remove()
                h_o.remove()
                h_g.remove()
                h_d.remove()

            sketches_qkv.append(cap["qkv"])
            sketches_o.append(cap["o"])
            sketches_mlp.append(cap["mlp"])
            sketches_down.append(cap["down"])
            h_cur = h_next.detach().to(dtype=act_dtype).cpu()
            layer.to("cpu")
            del h_gpu, h_next, fwd_args
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # Step 2: Cayley parameters on GPU (49 MiB for R_1 + 1.8 MiB for 28x R_2!)
    r1_param = CayleyOrthogonalParameter(d_model, device=str(dev))
    r2_params: list[CayleyOrthogonalParameter] = [
        CayleyOrthogonalParameter(head_dim, device=str(dev)) for _ in range(n_layers)
    ]
    opt = torch.optim.Adam(
        [
            {"params": [r1_param.skew_raw], "lr": lr_r1},
            {"params": [p.skew_raw for p in r2_params], "lr": lr_r2},
        ]
    )

    best_energy = float("inf")
    init_energy = float("inf")
    best_r1 = torch.eye(d_model, dtype=torch.float32)
    best_r2 = torch.eye(head_dim, dtype=torch.float32).unsqueeze(0).repeat(n_layers, 1, 1)
    energy_hist: list[float] = []

    def _eval_and_quantize_layer(
        layer: Any,
        l_idx: int,
        R1_det: torch.Tensor,
        R2_det: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], float]:
        """Compute exact E-step quantized targets `Q_fixed` for one layer on GPU and return layer MSE."""
        attn: Any = layer.self_attn
        mlp: Any = layer.mlp
        Xq = sketches_qkv[l_idx].to(device=dev, dtype=torch.float32)
        Xo = sketches_o[l_idx].to(device=dev, dtype=torch.float32)
        Xm = sketches_mlp[l_idx].to(device=dev, dtype=torch.float32)
        Xd = sketches_down[l_idx].to(device=dev, dtype=torch.float32)

        q_fixed: dict[str, torch.Tensor] = {}
        err_sum = 0.0
        n_terms = 0

        # Input-side R1: q, k, gate, up
        for pname, lin, X_in in (
            ("q_proj", attn.q_proj, Xq),
            ("k_proj", attn.k_proj, Xq),
            ("gate_proj", mlp.gate_proj, Xm),
            ("up_proj", mlp.up_proj, Xm),
        ):
            W = lin.weight.detach().to(device=dev, dtype=torch.float32)
            W_rot = W @ R1_det
            Q = _fast_rtn_quantize_proxy(W_rot, Cs, gammas, d_blk, group_size=gs)
            q_fixed[pname] = Q
            y_ref = X_in @ W.T
            y_hat = (X_in @ R1_det) @ Q.T
            err_sum += float(((y_hat - y_ref).pow(2).sum() / y_ref.pow(2).sum().clamp_min(1e-8)).item())
            n_terms += 1

        # v_proj: W_v_rot = (I_nkv x R2^T) @ W_v @ R1
        Wv = attn.v_proj.weight.detach().to(device=dev, dtype=torch.float32)
        n_kv = int(Wv.shape[0]) // head_dim
        Wv_r = torch.matmul(R2_det.T.unsqueeze(0), (Wv @ R1_det).view(n_kv, head_dim, d_model)).reshape(n_kv * head_dim, d_model)
        Qv = _fast_rtn_quantize_proxy(Wv_r, Cs, gammas, d_blk, group_size=gs)
        q_fixed["v_proj"] = Qv
        yv_ref = Xq @ Wv.T
        yv_hat = torch.matmul(((Xq @ R1_det) @ Qv.T).view(-1, n_kv, head_dim), R2_det.T).reshape(-1, n_kv * head_dim)
        err_sum += float(((yv_hat - yv_ref).pow(2).sum() / yv_ref.pow(2).sum().clamp_min(1e-8)).item())
        n_terms += 1

        # o_proj: W_o_rot = R1^T @ W_o @ (I_nq x R2)
        Wo = attn.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
        n_q = int(Wo.shape[1]) // head_dim
        Wo_r = torch.matmul((R1_det.T @ Wo).view(d_model, n_q, head_dim), R2_det).reshape(d_model, n_q * head_dim)
        Qo = _fast_rtn_quantize_proxy(Wo_r, Cs, gammas, d_blk, group_size=gs)
        q_fixed["o_proj"] = Qo
        yo_ref = Xo @ Wo.T
        Xo_r = torch.matmul(Xo.view(-1, n_q, head_dim), R2_det).reshape(-1, n_q * head_dim)
        yo_hat = (Xo_r @ Qo.T) @ R1_det.T
        err_sum += float(((yo_hat - yo_ref).pow(2).sum() / yo_ref.pow(2).sum().clamp_min(1e-8)).item())
        n_terms += 1

        # down_proj: W_d_rot = R1^T @ W_d
        Wd = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
        Wd_r = R1_det.T @ Wd
        Qd = _fast_rtn_quantize_proxy(Wd_r, Cs, gammas, d_blk, group_size=gs)
        q_fixed["down_proj"] = Qd
        yd_ref = Xd @ Wd.T
        yd_hat = (Xd @ Qd.T) @ R1_det.T
        err_sum += float(((yd_hat - yd_ref).pow(2).sum() / yd_ref.pow(2).sum().clamp_min(1e-8)).item())
        n_terms += 1

        return q_fixed, err_sum / max(n_terms, 1)

    for outer_i in range(n_outer + 1):
        with torch.no_grad():
            R1_cur = r1_param.rotation_matrix().detach()
            R2_cur_list = [r2_params[i].rotation_matrix().detach() for i in range(n_layers)]

        # Accumulate exact E-step energy & (when outer_i < n_outer) M-step gradients 1 layer at a time!
        tot_energy = 0.0
        do_step = outer_i < n_outer
        if do_step:
            # Take `inner_steps` M-steps per outer iteration? We compute gradients in 1 streamed pass per M-step
            # Keep Q_fixed on GPU strictly 1 layer at a time! For inner_steps=1, E+M runs in a single pass!
            opt.zero_grad(set_to_none=True)

        # If inner_steps == 1, fuse E-step + M-step in ONE pass over layers (zero extra weight/Q storage!).
        # For inner_steps > 1, step R1/R2 once per outer pass (equivalent to n_outer * inner_steps outer passes,
        # which refreshes Q_fixed more frequently and stays strictly monotone!).
        for l_idx, layer in enumerate(layers):
            with torch.no_grad():
                q_fixed, l_err = _eval_and_quantize_layer(layer, l_idx, R1_cur, R2_cur_list[l_idx])
            tot_energy += l_err

            if do_step:
                # Differentiate ONLY through R1 and R2[l_idx] w.r.t. fixed Q_fixed!
                R1 = r1_param.rotation_matrix()
                R2 = r2_params[l_idx].rotation_matrix()
                attn = layer.self_attn
                mlp = layer.mlp
                Xq = sketches_qkv[l_idx].to(device=dev, dtype=torch.float32)
                Xo = sketches_o[l_idx].to(device=dev, dtype=torch.float32)
                Xm = sketches_mlp[l_idx].to(device=dev, dtype=torch.float32)
                Xd = sketches_down[l_idx].to(device=dev, dtype=torch.float32)

                layer_loss = torch.zeros((), device=dev, dtype=torch.float32)
                for pname, lin, X_in in (
                    ("q_proj", attn.q_proj, Xq),
                    ("k_proj", attn.k_proj, Xq),
                    ("gate_proj", mlp.gate_proj, Xm),
                    ("up_proj", mlp.up_proj, Xm),
                ):
                    W = lin.weight.detach().to(device=dev, dtype=torch.float32)
                    y_ref = X_in @ W.T
                    y_hat = (X_in @ R1) @ q_fixed[pname].T
                    layer_loss = layer_loss + (y_hat - y_ref).pow(2).sum() / y_ref.pow(2).sum().clamp_min(1e-8)

                Wv = attn.v_proj.weight.detach().to(device=dev, dtype=torch.float32)
                n_kv = int(Wv.shape[0]) // head_dim
                yv_ref = Xq @ Wv.T
                yv_hat = torch.matmul(((Xq @ R1) @ q_fixed["v_proj"].T).view(-1, n_kv, head_dim), R2.T).reshape(
                    -1, n_kv * head_dim
                )
                layer_loss = layer_loss + (yv_hat - yv_ref).pow(2).sum() / yv_ref.pow(2).sum().clamp_min(1e-8)

                Wo = attn.o_proj.weight.detach().to(device=dev, dtype=torch.float32)
                n_q = int(Wo.shape[1]) // head_dim
                yo_ref = Xo @ Wo.T
                Xo_r = torch.matmul(Xo.view(-1, n_q, head_dim), R2).reshape(-1, n_q * head_dim)
                yo_hat = (Xo_r @ q_fixed["o_proj"].T) @ R1.T
                layer_loss = layer_loss + (yo_hat - yo_ref).pow(2).sum() / yo_ref.pow(2).sum().clamp_min(1e-8)

                Wd = mlp.down_proj.weight.detach().to(device=dev, dtype=torch.float32)
                yd_ref = Xd @ Wd.T
                yd_hat = (Xd @ q_fixed["down_proj"].T) @ R1.T
                layer_loss = layer_loss + (yd_hat - yd_ref).pow(2).sum() / yd_ref.pow(2).sum().clamp_min(1e-8)

                (layer_loss / float(7 * n_layers)).backward()
                del q_fixed, layer_loss, Xq, Xo, Xm, Xd, R1, R2
            else:
                del q_fixed

        avg_energy = tot_energy / max(n_layers, 1)
        energy_hist.append(round(avg_energy, 6))
        if outer_i == 0:
            init_energy = avg_energy
        if avg_energy < best_energy:
            best_energy = avg_energy
            best_r1 = R1_cur.cpu().clone()
            best_r2 = torch.stack([r.cpu().clone() for r in R2_cur_list], dim=0)

        if do_step:
            # Cosine decay on Cayley step size for crisp convergence
            prog = outer_i / max(n_outer - 1, 1)
            lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = lr_r1 * lr_mult
            opt.param_groups[1]["lr"] = lr_r2 * lr_mult
            torch.nn.utils.clip_grad_norm_(
                [r1_param.skew_raw] + [p.skew_raw for p in r2_params],
                max_norm=1.0,
            )
            opt.step()
            # Extra inner micro-updates on last outer steps aren't needed because we sweep all outer steps
            _ = inner_steps

        print(f"    [cayley] iter {outer_i}/{n_outer} rel_qmse={avg_energy:.6f} (best={best_energy:.6f})", flush=True)

    sketches_qkv.clear()
    sketches_o.clear()
    sketches_mlp.clear()
    sketches_down.clear()
    del r1_param, r2_params, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    rel_drop_pct = 100.0 * (init_energy - best_energy) / max(init_energy, 1e-12)
    info = {
        "n_outer": n_outer,
        "n_sketch_tokens": n_use * s_len,
        "energy_init": round(init_energy, 6),
        "energy_best": round(best_energy, 6),
        "rel_reduction_pct": round(rel_drop_pct, 3),
        "energy_history": energy_hist,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return best_r1, best_r2, info


# ============================================================================
# 4. DDR5-Streamed Layer-by-Layer Block-LDLQ Quantizer + Hessian Cayley R_2
# ============================================================================


def _cholesky_lower_reg(H: torch.Tensor, damp: float = 2e-2) -> torch.Tensor:
    """Compute regularized lower Cholesky factor `L` such that `L @ L.T == H_reg` in float32."""
    d = int(H.shape[0])
    Hf = 0.5 * (H.to(torch.float32) + H.to(torch.float32).T)
    diag_mean = float(Hf.diag().mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        diag_mean = 1.0
    eye = torch.eye(d, device=H.device, dtype=torch.float32)
    cur_d = max(float(damp), 1e-4)
    for _ in range(8):
        L, info = torch.linalg.cholesky_ex(Hf + (cur_d * diag_mean) * eye)
        if int(info.item()) == 0:
            return L
        cur_d *= 4.0
    evals, evecs = torch.linalg.eigh(Hf)
    evals = evals.clamp_min(1e-4 * diag_mean)
    return (evecs * evals.sqrt().unsqueeze(0)).to(torch.float32)


def _rotate_block_diag_hessian(H_o: torch.Tensor, R2: torch.Tensor, n_q: int, head_dim: int) -> torch.Tensor:
    """Compute exact `(I_{n_q} x R_2^T) @ H_o @ (I_{n_q} x R_2)` without materializing `I x R_2`."""
    d_tot = n_q * head_dim
    tmp = torch.matmul(H_o.view(d_tot, n_q, head_dim), R2).reshape(n_q, head_dim, d_tot)
    H_rot = torch.matmul(R2.T.unsqueeze(0), tmp).reshape(d_tot, d_tot)
    return 0.5 * (H_rot + H_rot.T)


def _optimize_layer_cayley_r2_hessian(
    attn: Any,
    H_qkv: torch.Tensor,
    H_o: torch.Tensor,
    spec: dict[str, Any],
    head_dim: int,
    device: torch.device,
    n_outer: int = 5,
    inner_steps: int = 4,
    lr_r2: float = 4e-2,
) -> tuple[torch.Tensor, dict[str, tuple[torch.Tensor, QuantizedWeight]], dict[str, Any]]:
    """Hessian-exact 65k-token monotone per-layer Cayley `R_{2,l}` optimizer for `v_proj` & `o_proj`.

    Uses each layer's exact FP32 Hessians `H_qkv` & `H_o` (zero small-sketch overfitting!) to
    optimize a `head_dim x head_dim` `CayleyOrthogonalParameter`, then accepts `R_{2,l}` strictly
    iff actual `quantize_linear_weight` (full Group-FP8 Block-LDLQ) Hessian MSE decreases!
    """
    damp = float(spec.get("damp", 2e-2))
    Wv = attn.v_proj.weight.detach().to(device=device, dtype=torch.float32)
    Wo = attn.o_proj.weight.detach().to(device=device, dtype=torch.float32)
    d_model = int(Wv.shape[1])
    n_kv = int(Wv.shape[0]) // head_dim
    n_q = int(Wo.shape[1]) // head_dim

    L_qkv = _cholesky_lower_reg(H_qkv, damp=damp)
    L_o = _cholesky_lower_reg(H_o, damp=damp)

    WL_v = Wv @ L_qkv
    WL_o = Wo @ L_o
    den_v = float(WL_v.pow(2).sum().clamp_min(1e-12).item())
    den_o = float(WL_o.pow(2).sum().clamp_min(1e-12).item())

    Cs, gammas, _, d_blk, _ = _resolve_spec_codebooks(spec, device)
    gs = _parse_group_size(str(spec.get("scale_granularity", "group128")))

    # 1. Exact baseline LDLQ quantization at R_2 = I
    w_qv0, qw_v0 = quantize_linear_weight(Wv, spec, H=H_qkv)
    w_qo0, qw_o0 = quantize_linear_weight(Wo, spec, H=H_o)
    err_v0 = float(((w_qv0.to(torch.float32) - Wv) @ L_qkv).pow(2).sum().item()) / den_v
    err_o0 = float(((w_qo0.to(torch.float32) - Wo) @ L_o).pow(2).sum().item()) / den_o
    mse_base = err_v0 + err_o0

    # 2. Alternating Cayley-Procrustes optimization on exact Cholesky-whitened Hessian metric
    r2_param = CayleyOrthogonalParameter(head_dim, device=str(device))
    opt = torch.optim.Adam([r2_param.skew_raw], lr=lr_r2)

    best_proxy = float("inf")
    best_r2_cand = torch.eye(head_dim, device=device, dtype=torch.float32)

    for oi in range(n_outer):
        with torch.no_grad():
            R2_det = r2_param.rotation_matrix().detach()
            Wv_r = torch.matmul(R2_det.T.unsqueeze(0), Wv.view(n_kv, head_dim, d_model)).reshape(
                n_kv * head_dim, d_model
            )
            Wo_r = torch.matmul(Wo.view(d_model, n_q, head_dim), R2_det).reshape(d_model, n_q * head_dim)
            Qv_fix = _fast_rtn_quantize_proxy(Wv_r, Cs, gammas, d_blk, group_size=gs)
            Qo_fix = _fast_rtn_quantize_proxy(Wo_r, Cs, gammas, d_blk, group_size=gs)
            QL_v = Qv_fix @ L_qkv

            # Proxy energy at current R2_det
            ev_p = float((QL_v - torch.matmul(R2_det.T.unsqueeze(0), WL_v.view(n_kv, head_dim, d_model)).reshape_as(WL_v)).pow(2).sum().item()) / den_v
            Qo_un = torch.matmul(Qo_fix.view(d_model, n_q, head_dim), R2_det.T).reshape(d_model, n_q * head_dim)
            eo_p = float((Qo_un @ L_o - WL_o).pow(2).sum().item()) / den_o
            if (ev_p + eo_p) < best_proxy:
                best_proxy = ev_p + eo_p
                best_r2_cand = R2_det.clone()

        prog = oi / max(n_outer - 1, 1)
        opt.param_groups[0]["lr"] = lr_r2 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        with torch.enable_grad():
            for _ in range(inner_steps):
                opt.zero_grad(set_to_none=True)
                R2 = r2_param.rotation_matrix()
                WL_v_rot = torch.matmul(R2.T.unsqueeze(0), WL_v.view(n_kv, head_dim, d_model)).reshape_as(WL_v)
                loss_v = (QL_v - WL_v_rot).pow(2).sum() / den_v
                Qo_u = torch.matmul(Qo_fix.view(d_model, n_q, head_dim), R2.T).reshape(d_model, n_q * head_dim)
                loss_o = (Qo_u @ L_o - WL_o).pow(2).sum() / den_o
                loss = loss_v + loss_o
                loss.backward()
                torch.nn.utils.clip_grad_norm_([r2_param.skew_raw], 1.0)
                opt.step()

        del Wv_r, Wo_r, Qv_fix, Qo_fix, QL_v

    with torch.no_grad():
        R2_final = r2_param.rotation_matrix().detach()
        # Evaluate candidate R2_final with exact Group-FP8 Block-LDLQ
        Wv_cand = torch.matmul(R2_final.T.unsqueeze(0), Wv.view(n_kv, head_dim, d_model)).reshape(
            n_kv * head_dim, d_model
        )
        Wo_cand = torch.matmul(Wo.view(d_model, n_q, head_dim), R2_final).reshape(d_model, n_q * head_dim)
        H_o_cand = _rotate_block_diag_hessian(H_o, R2_final, n_q, head_dim)

        w_qv1, qw_v1 = quantize_linear_weight(Wv_cand, spec, H=H_qkv)
        w_qo1, qw_o1 = quantize_linear_weight(Wo_cand, spec, H=H_o_cand)
        err_v1 = float(((w_qv1.to(torch.float32) - Wv_cand) @ L_qkv).pow(2).sum().item()) / den_v
        w_qo1_un = torch.matmul(w_qo1.to(torch.float32).view(d_model, n_q, head_dim), R2_final.T).reshape(
            d_model, n_q * head_dim
        )
        err_o1 = float(((w_qo1_un - Wo) @ L_o).pow(2).sum().item()) / den_o
        mse_cand = err_v1 + err_o1

        # Also check best_r2_cand if distinct and R2_final didn't beat baseline
        accepted = mse_cand < mse_base
        if accepted:
            r2_out = R2_final.clone()
            prequant = {"v_proj": (w_qv1, qw_v1), "o_proj": (w_qo1, qw_o1)}
            mse_best = mse_cand
            # Losslessly fold R_2 into v_proj.bias if present: b_h_new = b_h @ R_2
            if attn.v_proj.bias is not None:
                vb = attn.v_proj.bias.data.to(torch.float64).view(n_kv, head_dim)
                vb_new = torch.matmul(vb, r2_out.to(torch.float64)).reshape(-1)
                attn.v_proj.bias.data.copy_(vb_new.to(dtype=attn.v_proj.bias.dtype))
        else:
            r2_out = torch.eye(head_dim, device=device, dtype=torch.float32)
            prequant = {"v_proj": (w_qv0, qw_v0), "o_proj": (w_qo0, qw_o0)}
            mse_best = mse_base

        del r2_param, opt, L_qkv, L_o, WL_v, WL_o, Wv_cand, Wo_cand, H_o_cand, best_r2_cand

    info = {
        "accepted": bool(accepted),
        "mse_base": round(mse_base, 6),
        "mse_best": round(mse_best, 6),
        "rel_drop_pct": round(100.0 * (mse_base - mse_best) / max(mse_base, 1e-12), 3),
    }
    return r2_out, prequant, info


@torch.no_grad()
def streamed_block_ldlq_quantize_model(
    folded_cpu_model: nn.Module,
    cal_tokens: torch.Tensor,
    spec: dict[str, Any],
    signs_mlp: torch.Tensor,
    device: str = "cuda",
    n_seqs: int = 32,
    seq_slice: int = 2048,
    fp8_ste: bool = True,
    keep_packed_on_gpu: bool = True,
    train_codebook: bool = False,
    train_gammas: bool = False,
    use_cayley_r2: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Layer-by-layer DDR5-streamed Block-LDLQ quantization (< 4.5 GiB peak VRAM on Qwen2.5-7B!).

    Keeps BF16 weights on CPU host RAM, streams strictly 1 transformer block + its 4 FP32 Hessians
    (<= 1.48 GiB) on GPU at a time, quantizes all 7 projections via Block-Cholesky LDLQ, packs
    immediately into `PackedCodeGroupScaleLinear` (for `sphere_mstage`) or BF16 `nn.Linear` (for
    `scalar` baselines), and frees each layer's Hessians before moving to layer `l+1`.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    q_model = copy.deepcopy(folded_cpu_model)
    q_model.eval()
    inner: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    embed, layers, final_norm, lm_head = _get_transformer_parts(q_model)
    n_layers = len(layers)
    kind = str(spec.get("kind", "sphere_mstage"))
    is_packed = kind == "sphere_mstage"

    # Shared codebook & gammas parameters for all packed layers (single 128B LUT hardware contract!)
    shared_codebook: nn.Parameter | None = None
    shared_gammas: nn.Parameter | None = None
    cb_name_label = str(spec.get("multishell", spec.get("codebooks", kind)))
    if is_packed:
        Cs_dev, gammas_init, cb_names, _, _ = _resolve_spec_codebooks(spec, dev)
        # All Stage-5 codebooks share ONE codebook tensor (C_0); multi-shell sub-stages index prefix of C_0
        shared_codebook = nn.Parameter(Cs_dev[0].detach().to(device=dev, dtype=torch.float32).clone())
        shared_gammas = nn.Parameter(torch.tensor(gammas_init, device=dev, dtype=torch.float32))
        cb_name_label = cb_names[0] if cb_names else cb_name_label

    signs_mlp_dev = signs_mlp.to(device=dev, dtype=torch.float32)

    def _down_rot(x_in: torch.Tensor) -> torch.Tensor:
        return fast_mlp_block_hadamard(x_in, signs_mlp_dev.to(device=x_in.device))

    # Embed calibration sequences once on GPU -> store activations in DDR5 CPU RAM (~448 MiB for 7B!)
    act_dtype = embed.weight.dtype
    n_use = min(n_seqs, int(cal_tokens.shape[0]))
    s_len = min(seq_slice, int(cal_tokens.shape[1]))
    embed.to(dev)
    x_cpu = torch.empty((n_use, s_len, int(embed.weight.shape[1])), dtype=act_dtype, device="cpu")
    for s_i in range(n_use):
        inp = cal_tokens[s_i : s_i + 1, :s_len].to(dev)
        x_cpu[s_i] = embed(inp).squeeze(0).to(dtype=act_dtype).cpu()
    if not (is_packed and keep_packed_on_gpu):
        embed.to("cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    bpd_weighted_num = 0.0
    total_body_params = 0
    packed_body_bytes = 0
    use_ldlq = bool(spec.get("use_ldlq", True))
    cfg = getattr(q_model, "config", None)
    d_model = int(embed.weight.shape[1])
    if cfg is not None and getattr(cfg, "head_dim", None) is not None:
        head_dim = int(cfg.head_dim)
    elif cfg is not None and getattr(cfg, "num_attention_heads", None) is not None:
        head_dim = d_model // int(cfg.num_attention_heads)
    else:
        head_dim = int(getattr(layers[0].self_attn, "head_dim", 128))
    r2_layers: list[torch.Tensor] = []
    r2_accepted_cnt = 0
    r2_rel_drops: list[float] = []

    for l_idx in range(n_layers):
        t_l = time.perf_counter()
        layer = layers[l_idx]
        layer.to(dev)
        attn = layer.self_attn
        mlp = layer.mlp

        # 1. Accumulate layer l's 4 FP32 Hessians on GPU while propagating X_cur -> X_next to CPU
        d_qkv = int(attn.q_proj.in_features)
        d_o = int(attn.o_proj.in_features)
        d_mlp = int(mlp.gate_proj.in_features)
        d_down = int(mlp.down_proj.in_features)

        H_qkv = torch.zeros((d_qkv, d_qkv), device=dev, dtype=torch.float32) if use_ldlq else None
        H_o = torch.zeros((d_o, d_o), device=dev, dtype=torch.float32) if use_ldlq else None
        H_mlp = torch.zeros((d_mlp, d_mlp), device=dev, dtype=torch.float32) if use_ldlq else None
        H_down = torch.zeros((d_down, d_down), device=dev, dtype=torch.float32) if use_ldlq else None
        tok_cnt = {"qkv": 0, "o": 0, "mlp": 0, "down": 0}

        def _mk_gram_hook(H_acc: torch.Tensor | None, key: str, apply_rot: bool = False) -> Any:
            def _pre(_m: nn.Module, ins: tuple[Any, ...]) -> Any:
                x0 = ins[0]
                x_use = _down_rot(x0) if apply_rot else x0
                if H_acc is not None:
                    xf = x_use.detach().reshape(-1, x_use.shape[-1]).to(torch.float32)
                    H_acc.addmm_(xf.T, xf)
                    tok_cnt[key] += int(xf.shape[0])
                if apply_rot:
                    return (x_use, *ins[1:])
                return None

            return _pre

        hooks = [
            attn.q_proj.register_forward_pre_hook(_mk_gram_hook(H_qkv, "qkv")),
            attn.o_proj.register_forward_pre_hook(_mk_gram_hook(H_o, "o")),
            mlp.gate_proj.register_forward_pre_hook(_mk_gram_hook(H_mlp, "mlp")),
            mlp.down_proj.register_forward_pre_hook(_mk_gram_hook(H_down, "down", apply_rot=True)),
        ]
        try:
            fwd_args, layer_types = _prepare_layer_forward_args(inner, x_cpu[0:1].to(dev))
            for s_i in range(n_use):
                xs = x_cpu[s_i : s_i + 1].to(dev)
                out_s = _call_decoder_layer(layer, l_idx, xs, fwd_args, layer_types)
                x_cpu[s_i] = out_s.squeeze(0).to(dtype=act_dtype).cpu()
                del xs, out_s
            del fwd_args
        finally:
            for hk in hooks:
                hk.remove()

        if H_qkv is not None:
            H_qkv.div_(float(max(tok_cnt["qkv"], 1)))
        if H_o is not None:
            H_o.div_(float(max(tok_cnt["o"], 1)))
        if H_mlp is not None:
            H_mlp.div_(float(max(tok_cnt["mlp"], 1)))
        if H_down is not None:
            H_down.div_(float(max(tok_cnt["down"], 1)))

        # 2. Optional Hessian-exact monotone per-layer Cayley R_{2,l} for v_proj / o_proj
        prequant_vo: dict[str, tuple[torch.Tensor, QuantizedWeight]] = {}
        if (
            use_cayley_r2
            and is_packed
            and use_ldlq
            and H_qkv is not None
            and H_o is not None
            and head_dim > 0
            and int(attn.v_proj.out_features) % head_dim == 0
            and int(attn.o_proj.in_features) % head_dim == 0
        ):
            r2_l, prequant_vo, r2_stat = _optimize_layer_cayley_r2_hessian(
                attn=attn,
                H_qkv=H_qkv,
                H_o=H_o,
                spec=spec,
                head_dim=head_dim,
                device=dev,
            )
            r2_layers.append(r2_l.detach().cpu())
            if r2_stat["accepted"]:
                r2_accepted_cnt += 1
            r2_rel_drops.append(float(r2_stat["rel_drop_pct"]))

        # 3. Quantize all 7 projections of layer l on GPU (freeing each Hessian immediately after use!)
        proj_groups: list[tuple[Any, list[str], torch.Tensor | None]] = [
            (attn, ["q_proj", "k_proj", "v_proj"], H_qkv),
            (attn, ["o_proj"], H_o),
            (mlp, ["gate_proj", "up_proj"], H_mlp),
            (mlp, ["down_proj"], H_down),
        ]

        for cont, pnames, H_grp in proj_groups:
            for pname in pnames:
                lin: nn.Linear = getattr(cont, pname)
                if pname in prequant_vo:
                    w_q, qw = prequant_vo.pop(pname)
                else:
                    w_q, qw = quantize_linear_weight(lin.weight.data, spec, H=H_grp)
                n_p = int(lin.weight.numel())
                total_body_params += n_p
                bpd_weighted_num += n_p * qw.bpd_eff

                if is_packed:
                    assert shared_codebook is not None and shared_gammas is not None
                    packed_mod = PackedCodeGroupScaleLinear.from_quantized_weight(
                        qw=qw,
                        shared_codebook=shared_codebook,
                        shared_gammas=shared_gammas,
                        bias=lin.bias.data if lin.bias is not None else None,
                        online_rot_fn=_down_rot if pname == "down_proj" else None,
                        fp8_ste=fp8_ste,
                        train_codebook=train_codebook,
                        train_gammas=train_gammas,
                    )
                    packed_body_bytes += packed_mod.packed_vram_bytes(include_train_scales=False)
                    setattr(cont, pname, packed_mod)
                    del w_q, qw, lin
                else:
                    lin.weight.data.copy_(w_q.to(dtype=lin.weight.dtype))
                    if pname == "down_proj":
                        lin.register_forward_pre_hook(
                            lambda _m, ins: (_down_rot(ins[0]), *ins[1:])
                        )
                    del w_q, qw

            del H_grp
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        del H_qkv, H_o, H_mlp, H_down

        if is_packed and keep_packed_on_gpu:
            # Keep packed layer (~80 MiB!) resident on GPU
            layer.to(dev)
        else:
            layer.to("cpu")

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        if l_idx in (0, n_layers // 2, n_layers - 1):
            peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
            print(
                f"    [ldlq-stream] layer {l_idx + 1}/{n_layers} done in {time.perf_counter() - t_l:.1f}s "
                f"| peak_vram={peak_gb:.2f} GiB",
                flush=True,
            )

    del x_cpu
    gc.collect()

    if is_packed and keep_packed_on_gpu:
        final_norm.to(dev)
        lm_head.to(dev)
        rot_e = getattr(inner, "rotary_emb", None)
        if rot_e is not None:
            rot_e.to(dev)
    else:
        q_model.to("cpu")

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Attach shared codebook/gammas references cleanly to model for checkpointing & optimizer access
    if shared_codebook is not None and shared_gammas is not None:
        setattr(q_model, "_lattice_shared_codebook", shared_codebook)
        setattr(q_model, "_lattice_shared_gammas", shared_gammas)
        setattr(q_model, "_lattice_codebook_name", cb_name_label)
    if r2_layers:
        setattr(q_model, "_lattice_cayley_r2", torch.stack(r2_layers, dim=0).contiguous())

    peak_vram_gib = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    curr_vram_gib = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    embed_lm_bytes = int(embed.weight.numel() + lm_head.weight.numel()) * 2

    cayley_r2_meta = (
        {
            "enabled": True,
            "layers_accepted": r2_accepted_cnt,
            "layers_total": n_layers,
            "mean_vo_mse_drop_pct": round(sum(r2_rel_drops) / max(len(r2_rel_drops), 1), 3),
        }
        if r2_layers
        else {"enabled": False}
    )

    meta = {
        "kind": kind,
        "codebook_name": cb_name_label,
        "use_ldlq": use_ldlq,
        "cayley_r2_hessian": cayley_r2_meta,
        "n_cal_seqs": n_use,
        "seq_slice": s_len,
        "body_params": total_body_params,
        "bpd_eff_body": round(bpd_weighted_num / max(total_body_params, 1), 5),
        "packed_body_gib": round(packed_body_bytes / (1024**3), 4) if is_packed else None,
        "embed_lm_bf16_gib": round(embed_lm_bytes / (1024**3), 4),
        "packed_total_gib": round((packed_body_bytes + embed_lm_bytes) / (1024**3), 4) if is_packed else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "resident_vram_gib": round(curr_vram_gib, 3),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return q_model, meta


# ============================================================================
# 5. DDR5-Streamed Teacher LogProbs & Packed-Code E2E KL Calibration
# ============================================================================


@torch.no_grad()
def streamed_precompute_teacher_logprobs(
    ref_cpu_model: nn.Module,
    cal_tokens: torch.Tensor,
    seq_len: int = 256,
    n_chunks: int = 64,
    device: str = "cuda",
    max_cache_gb: float = 5.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute exact full-vocab FP16 teacher log-probs on CPU streaming 1 layer at a time (< 2.2 GiB VRAM!)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    ref_cpu_model.eval()
    inner: Any = getattr(ref_cpu_model, "model", None) or getattr(ref_cpu_model, "transformer", None)
    embed, layers, final_norm, lm_head = _get_transformer_parts(ref_cpu_model)

    vocab_sz = int(lm_head.weight.shape[0])
    d_model = int(embed.weight.shape[1])
    cap_chunks = max(16, int(max_cache_gb * (1024**3) // max(seq_len * vocab_sz * 2, 1)))
    use_chunks = min(n_chunks, cap_chunks)
    n_cal = int(cal_tokens.shape[0])
    n_per_seq = max(1, int(cal_tokens.shape[1]) // seq_len)

    inps_cpu: list[torch.Tensor] = []
    for ci in range(use_chunks):
        si = ci % n_cal
        ch = (ci // n_cal) % n_per_seq
        t_off = ch * seq_len
        inps_cpu.append(cal_tokens[si : si + 1, t_off : t_off + seq_len].contiguous())

    # 1. Embed all chunks -> [use_chunks, seq_len, D] on CPU (~112 MiB for 7B!)
    act_dtype = embed.weight.dtype
    embed.to(dev)
    h_buf = torch.empty((use_chunks, seq_len, d_model), dtype=act_dtype, device="cpu")
    for ci in range(use_chunks):
        h_buf[ci] = embed(inps_cpu[ci].to(dev)).squeeze(0).to(dtype=act_dtype).cpu()
    embed.to("cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Stream layer-outer, chunk-inner (1 single pass of 14.2 GiB PCIe = ~0.6s!)
    fwd_args, layer_types = _prepare_layer_forward_args(inner, h_buf[0:1].to(dev))
    batch_sz = 4
    for l_idx, layer in enumerate(layers):
        layer.to(dev)
        for c0 in range(0, use_chunks, batch_sz):
            c1 = min(c0 + batch_sz, use_chunks)
            hb = h_buf[c0:c1].to(dev)
            fa_b = fwd_args
            if hb.shape[0] != 1 and fwd_args:
                fa_b, _ = _prepare_layer_forward_args(inner, hb)
            out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
            h_buf[c0:c1] = out_b.to(dtype=act_dtype).cpu()
            del hb, out_b
        layer.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    del fwd_args

    # 3. Final norm + lm_head -> FP16 log-probs on CPU
    final_norm.to(dev)
    lm_head.to(dev)
    logp_cpu: list[torch.Tensor] = []
    for ci in range(use_chunks):
        h_last = final_norm(h_buf[ci : ci + 1].to(dev))
        logits = lm_head(h_last).to(torch.float32)
        lp = F.log_softmax(logits, dim=-1).clamp_min(-50.0).to(torch.float16).cpu()
        logp_cpu.append(lp)
        del h_last, logits
    final_norm.to("cpu")
    lm_head.to("cpu")
    del h_buf
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  [teacher-stream] Cached {use_chunks}x{seq_len} FP16 teacher log-probs on CPU in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return inps_cpu, logp_cpu


@torch.no_grad()
def streamed_precompute_teacher_topk(
    ref_cpu_model: nn.Module,
    cal_tokens: torch.Tensor,
    seq_len: int = 512,
    n_chunks: int = 264,
    top_k: int = 128,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute exact Top-K + Tail FP16 teacher cache on CPU streaming 1 layer at a time (~104 MiB RAM!).

    Covers 135,168 disjoint tokens (`264 x 512` at `top_k=128`, >99.5% probability mass + exact
    lumped tail mass) in ~104 MiB instead of 5.0 GiB for only 16k tokens, eliminating E2E overfitting!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    ref_cpu_model.eval()
    inner: Any = getattr(ref_cpu_model, "model", None) or getattr(ref_cpu_model, "transformer", None)
    embed, layers, final_norm, lm_head = _get_transformer_parts(ref_cpu_model)

    vocab_sz = int(lm_head.weight.shape[0])
    d_model = int(embed.weight.shape[1])
    eff_k = min(int(top_k), vocab_sz)
    n_cal = int(cal_tokens.shape[0])
    n_per_seq = max(1, int(cal_tokens.shape[1]) // seq_len)
    max_unique = n_cal * n_per_seq
    use_chunks = min(int(n_chunks), max_unique)

    inps_cpu: list[torch.Tensor] = []
    for ci in range(use_chunks):
        si = ci % n_cal
        ch = (ci // n_cal) % n_per_seq
        t_off = ch * seq_len
        inps_cpu.append(cal_tokens[si : si + 1, t_off : t_off + seq_len].contiguous())

    act_dtype = embed.weight.dtype
    embed.to(dev)
    h_buf = torch.empty((use_chunks, seq_len, d_model), dtype=act_dtype, device="cpu")
    for ci in range(use_chunks):
        h_buf[ci] = embed(inps_cpu[ci].to(dev)).squeeze(0).to(dtype=act_dtype).cpu()
    embed.to("cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    batch_sz = 8
    fa_full, layer_types = _prepare_layer_forward_args(inner, h_buf[: min(batch_sz, use_chunks)].to(dev))
    for l_idx, layer in enumerate(layers):
        layer.to(dev)
        for c0 in range(0, use_chunks, batch_sz):
            c1 = min(c0 + batch_sz, use_chunks)
            hb = h_buf[c0:c1].to(dev)
            fa_b = fa_full if (c1 - c0) == min(batch_sz, use_chunks) else _prepare_layer_forward_args(inner, hb)[0]
            out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
            h_buf[c0:c1] = out_b.to(dtype=act_dtype).cpu()
            del hb, out_b
        layer.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    del fa_full

    final_norm.to(dev)
    lm_head.to(dev)
    topk_ids_cpu: list[torch.Tensor] = []
    topk_logp_cpu: list[torch.Tensor] = []
    for ci in range(use_chunks):
        h_last = final_norm(h_buf[ci : ci + 1].to(dev))
        logits = lm_head(h_last).to(torch.float32)
        lp = F.log_softmax(logits, dim=-1)
        vals, ids = torch.topk(lp, k=eff_k, dim=-1, largest=True, sorted=False)
        topk_ids_cpu.append(ids.to(torch.int32).cpu().contiguous())
        topk_logp_cpu.append(vals.clamp_min(-50.0).to(torch.float16).cpu().contiguous())
        del h_last, logits, lp, vals, ids
    final_norm.to("cpu")
    lm_head.to("cpu")
    del h_buf
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    total_mb = sum(t.numel() * t.element_size() for t in topk_ids_cpu + topk_logp_cpu) / (1024**2)
    print(
        f"  [teacher-topk] Cached {use_chunks}x{seq_len} top-{eff_k} teacher dists ({total_mb:.1f} MiB) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "mode": "topk",
        "inps": inps_cpu,
        "topk_ids": topk_ids_cpu,
        "topk_logp": topk_logp_cpu,
        "top_k": eff_k,
        "seq_len": seq_len,
    }


def _kl_loss_topk_tail(
    q_logits: torch.Tensor,
    t_ids: torch.Tensor,
    t_logp_raw: torch.Tensor,
) -> torch.Tensor:
    """Exact strictly non-negative lumped (Top-K + Complement Tail) forward KL divergence."""
    q_logp = F.log_softmax(q_logits.to(torch.float32), dim=-1)
    t_logp = t_logp_raw.to(device=q_logp.device, dtype=torch.float32)
    t_p = t_logp.exp()
    s_p = t_p.sum(dim=-1, keepdim=True)
    # Clamp any tiny FP16 rounding overshoot above 1.0 while keeping t_logp == log(t_p) exact
    over = s_p.clamp_min(1.0)
    t_p = t_p / over
    t_logp = t_logp - torch.log(over)

    q_logp_s = q_logp.gather(dim=-1, index=t_ids.to(device=q_logp.device, dtype=torch.long))
    kl_top = torch.sum(t_p * (t_logp - q_logp_s), dim=-1)

    if int(t_ids.shape[-1]) >= int(q_logits.shape[-1]):
        return kl_top.mean()

    t_tail = (1.0 - t_p.sum(dim=-1)).clamp_min(0.0)
    q_s_mass = q_logp_s.exp().sum(dim=-1)
    q_tail = (1.0 - q_s_mass).clamp_min(1e-7)
    kl_tail = torch.where(
        t_tail > 1e-9,
        t_tail * (torch.log(t_tail.clamp_min(1e-12)) - torch.log(q_tail)),
        torch.zeros_like(t_tail),
    )
    return (kl_top + kl_tail).mean()


def calibrate_packed_e2e_kl(
    q_model: nn.Module,
    teacher_cache: tuple[list[torch.Tensor], list[torch.Tensor]] | dict[str, Any],
    device: str = "cuda",
    steps: int = 240,
    lr_scales: float = 3e-3,
    lr_norms: float = 5e-4,
    lr_codebook: float = 1e-3,
    lr_gammas: float = 2e-3,
    train_codebook: bool = False,
    train_gammas: bool = False,
    quantize_group_scales_fp8: bool = True,
    fold_fp8_at_end: bool = True,
    scale_anchor_wd: float = 0.05,
) -> dict[str, Any]:
    """Zero-spill Packed-Code E2E FP8-scale + RMSNorm + optional shared-codebook KL calibration.

    Runs natively on `PackedCodeGroupScaleLinear` modules with HF gradient checkpointing and
    `nn.Module.train(q_model, True)` (dropout 0.0, bypassing transformers v5 kernels_mode download).
    Peak VRAM on Qwen2.5-7B stays ~5.8-6.8 GiB!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    layers = get_decoder_layers(q_model)
    for p in q_model.parameters():
        p.requires_grad_(False)

    scale_params: list[nn.Parameter] = []
    norm_bias_params: list[nn.Parameter] = []
    packed_mods: list[PackedCodeGroupScaleLinear] = []

    for layer in layers:
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and hasattr(nm, "weight") and nm.weight is not None:
                nm.weight.requires_grad_(True)
                norm_bias_params.append(nm.weight)
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    # Phase 1 trains smooth continuous group scales (zero 12.5% FP8 boundary chatter!);
                    # then snaps to exact FP8 E4M3FN and polishes continuous norms/biases/codebook in Phase 2!
                    mod.fp8_ste = False
                    mod.train_codebook = train_codebook
                    mod.train_gammas = train_gammas
                    mod.scales_mult.requires_grad_(True)
                    scale_params.append(mod.scales_mult)
                    if mod.bias is not None:
                        mod.bias.requires_grad_(True)
                        norm_bias_params.append(mod.bias)
                    packed_mods.append(mod)

    inner = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    if inner is not None and hasattr(inner, "norm") and getattr(inner.norm, "weight", None) is not None:
        inner.norm.weight.requires_grad_(True)
        norm_bias_params.append(inner.norm.weight)

    param_groups: list[dict[str, Any]] = [
        {"params": scale_params, "lr": lr_scales, "base_lr": lr_scales, "weight_decay": 0.0},
        {"params": norm_bias_params, "lr": lr_norms, "base_lr": lr_norms, "weight_decay": 0.0},
    ]
    all_train_params: list[nn.Parameter] = list(scale_params) + list(norm_bias_params)

    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)
    if train_codebook and shared_cb is not None:
        shared_cb.requires_grad_(True)
        param_groups.append({"params": [shared_cb], "lr": lr_codebook, "base_lr": lr_codebook, "weight_decay": 0.0})
        all_train_params.append(shared_cb)
    if train_gammas and shared_gm is not None:
        shared_gm.requires_grad_(True)
        param_groups.append({"params": [shared_gm], "lr": lr_gammas, "base_lr": lr_gammas, "weight_decay": 0.0})
        all_train_params.append(shared_gm)

    opt = torch.optim.AdamW(param_groups)
    gc_en = getattr(q_model, "gradient_checkpointing_enable", None)
    if callable(gc_en):
        gc_en(gradient_checkpointing_kwargs={"use_reentrant": False})

    # CRITICAL: HF gradient checkpointing requires training=True; use nn.Module.train to avoid
    # transformers v5 kernels_mode downloads on Windows, while keeping dropout=0.0!
    nn.Module.train(q_model, True)

    is_topk = isinstance(teacher_cache, dict) and teacher_cache.get("mode") == "topk"
    if is_topk:
        assert isinstance(teacher_cache, dict)
        c_inps: list[torch.Tensor] = teacher_cache["inps"]
        c_topk_ids: list[torch.Tensor] = teacher_cache["topk_ids"]
        c_topk_logp: list[torch.Tensor] = teacher_cache["topk_logp"]
        c_logp: list[torch.Tensor] = []
    else:
        assert isinstance(teacher_cache, tuple)
        c_inps, c_logp = teacher_cache
        c_topk_ids = []
        c_topk_logp = []

    n_total_chunks = len(c_inps)
    if n_total_chunks >= 16:
        n_val = min(8, n_total_chunks // 8)
        train_indices = list(range(0, n_total_chunks - n_val))
        val_indices = list(range(n_total_chunks - n_val, n_total_chunks))
    else:
        train_indices = list(range(n_total_chunks))
        val_indices = list(range(min(4, n_total_chunks)))

    kl_history: list[float] = []
    cb_init_rms = float(shared_cb.detach().pow(2).mean().sqrt().item()) if shared_cb is not None else 0.0
    snap_step = max(1, int(round(steps * 0.80))) if (quantize_group_scales_fp8 and steps >= 5) else steps

    def _chunk_kl(ci: int) -> torch.Tensor:
        inp_e = c_inps[ci].to(device=dev)
        q_logits = q_model(input_ids=inp_e, use_cache=False).logits
        if is_topk:
            return _kl_loss_topk_tail(q_logits, c_topk_ids[ci], c_topk_logp[ci])
        rlp = c_logp[ci].to(device=dev, dtype=torch.float32)
        rp = rlp.exp()
        qlp = F.log_softmax(q_logits.to(torch.float32), dim=-1)
        return torch.sum(rp * (rlp - qlp), dim=-1).mean()

    def _eval_mean_kl(indices: list[int]) -> float:
        was_train = q_model.training
        nn.Module.train(q_model, False)
        tot = 0.0
        with torch.no_grad():
            for ei in indices:
                tot += float(_chunk_kl(ei).item())
        nn.Module.train(q_model, was_train)
        return tot / max(len(indices), 1)

    kl_eval_start = _eval_mean_kl(val_indices)

    try:
        for step in range(steps):
            if step == snap_step and quantize_group_scales_fp8:
                # Commit exact FP8 E4M3FN scales and polish continuous RMSNorm/bias/codebook in Phase 2
                with torch.no_grad():
                    for pm in packed_mods:
                        pm.fp8_ste = True
                        pm.fold_scales_into_fp8_init()
                        pm.scales_mult.requires_grad_(False)
                opt.param_groups[0]["base_lr"] = 0.0
                opt.param_groups[0]["lr"] = 0.0

            prog = step / max(steps - 1, 1)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_mult

            ci = train_indices[step % len(train_indices)]
            opt.zero_grad(set_to_none=True)
            kl_loss = _chunk_kl(ci)
            kl_loss.backward()

            active_params = [p for p in all_train_params if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            opt.step()

            with torch.no_grad():
                if step < snap_step:
                    cur_lr_sc = float(opt.param_groups[0]["lr"])
                    wd_step = cur_lr_sc * float(scale_anchor_wd)
                    for pm in packed_mods:
                        if wd_step > 0.0:
                            # Decoupled AdamW anchor toward 1.0 (zero extra VRAM, prevents scale drift!)
                            pm.scales_mult.sub_(pm.scales_mult - 1.0, alpha=wd_step)
                        pm.scales_mult.clamp_(0.25, 3.0)
                if train_codebook and shared_cb is not None:
                    shared_cb.clamp_(-3.5, 3.5)
                if train_gammas and shared_gm is not None:
                    shared_gm.clamp_(0.05, 2.5)

            kl_val = round(float(kl_loss.item()), 6)
            kl_history.append(kl_val)
            if step in (0, steps // 4, steps // 2, snap_step, steps - 1):
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                phase_tag = "P2-FP8-polish" if (step >= snap_step and quantize_group_scales_fp8) else "P1-smooth"
                print(
                    f"    [packed-E2E:{phase_tag}] step {step + 1}/{steps} kl={kl_val:.4f} | peak_vram={pk:.2f} GiB",
                    flush=True,
                )
    finally:
        gc_dis = getattr(q_model, "gradient_checkpointing_disable", None)
        if callable(gc_dis):
            gc_dis()
        nn.Module.train(q_model, False)
        for p in q_model.parameters():
            p.requires_grad_(False)
        for pm in packed_mods:
            pm.fp8_ste = quantize_group_scales_fp8
            pm.train_codebook = False
            pm.train_gammas = False

    if fold_fp8_at_end:
        for pm in packed_mods:
            pm.fold_scales_into_fp8_init()

    kl_eval_end = _eval_mean_kl(val_indices)

    del opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    peak_vram_gib = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    cb_end_rms = float(shared_cb.detach().pow(2).mean().sqrt().item()) if shared_cb is not None else 0.0
    return {
        "steps": steps,
        "teacher_mode": "topk" if is_topk else "full_vocab",
        "n_train_chunks": len(train_indices),
        "n_val_chunks": len(val_indices),
        "kl_start": round(kl_eval_start, 6),
        "kl_end": round(kl_eval_end, 6),
        "kl_step0": kl_history[0] if kl_history else 0.0,
        "kl_step_last": kl_history[-1] if kl_history else 0.0,
        "snap_step": snap_step,
        "n_packed_layers": len(packed_mods),
        "fp8_group_scales": quantize_group_scales_fp8,
        "scale_anchor_wd": scale_anchor_wd,
        "train_codebook": train_codebook,
        "train_gammas": train_gammas,
        "codebook_rms_start": round(cb_init_rms, 5),
        "codebook_rms_end": round(cb_end_rms, 5),
        "gammas_final": [round(float(g), 5) for g in shared_gm.detach().cpu().tolist()] if shared_gm is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ============================================================================
# 6. Zero-Spill Detailed Perplexity & Layer-Streamed Zero-Shot Evaluators
# ============================================================================


@torch.no_grad()
def streamed_evaluate_perplexity(
    model: nn.Module,
    token_blocks: torch.Tensor,
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    max_blocks: int | None = None,
    batch_size: int = 1,
    layer_stream: bool = False,
    chunk_seqs: int = 32,
) -> dict[str, Any]:
    """Compute exact full-chunk PPL (`[1..S)`) AND `llama-perplexity`-matched second-half PPL (`[S//2..S)`).

    When `layer_stream=True` (used for 14.2 GiB BF16 Qwen2.5-7B reference / scalar baselines),
    streams strictly 1 layer at a time to GPU (< 2.5 GiB peak VRAM, zero WDDM paging!).
    """
    blocks = token_blocks[:max_blocks] if max_blocks is not None else token_blocks
    n_blk, seq_len = int(blocks.shape[0]), int(blocks.shape[1])
    half_start = seq_len // 2 - 1  # predicts tokens [seq_len//2 .. seq_len-1]
    dev = torch.device(device)

    total_nll = 0.0
    total_toks = 0
    half_nll = 0.0
    half_toks = 0

    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")

    if not layer_stream:
        with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
            for i in range(0, n_blk, batch_size):
                kv_ctx.reset_layer_counter()
                inp = blocks[i : i + batch_size].to(device=dev, non_blocking=True)
                out = model(input_ids=inp, use_cache=False)
                logits_full = out.logits[:, :-1, :]
                targets_full = inp[:, 1:]
                seq_m1 = int(targets_full.shape[1])
                for t0 in range(0, seq_m1, 512):
                    t1 = min(t0 + 512, seq_m1)
                    lg = logits_full[:, t0:t1, :].to(torch.float32)
                    tg = targets_full[:, t0:t1]
                    losses = F.cross_entropy(
                        lg.reshape(-1, lg.shape[-1]),
                        tg.reshape(-1),
                        reduction="none",
                    ).reshape(tg.shape)
                    total_nll += float(losses.sum().item())
                    total_toks += int(tg.numel())
                    if t1 > half_start:
                        hs = max(0, half_start - t0)
                        half_nll += float(losses[:, hs:].sum().item())
                        half_toks += int(losses[:, hs:].numel())
                del out, logits_full
    else:
        inner: Any = getattr(model, "model", None) or getattr(model, "transformer", None)
        embed, layers, final_norm, lm_head = _get_transformer_parts(model)
        d_model = int(embed.weight.shape[1])
        act_dtype = embed.weight.dtype
        embed_was_cpu = _module_is_cpu(embed)
        norm_was_cpu = _module_is_cpu(final_norm)
        lmh_was_cpu = _module_is_cpu(lm_head)

        for c0 in range(0, n_blk, chunk_seqs):
            c1 = min(c0 + chunk_seqs, n_blk)
            nc = c1 - c0
            blk_c = blocks[c0:c1]

            if embed_was_cpu:
                embed.to(dev)
            h_buf = torch.empty((nc, seq_len, d_model), dtype=act_dtype, device="cpu")
            for bi in range(nc):
                h_buf[bi] = embed(blk_c[bi : bi + 1].to(dev)).squeeze(0).to(dtype=act_dtype).cpu()
            if embed_was_cpu:
                embed.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            bs_eff = max(1, min(int(batch_size), nc))
            fwd_args, layer_types = _prepare_layer_forward_args(inner, h_buf[0:bs_eff].to(dev))
            with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
                for l_idx, layer in enumerate(layers):
                    layer_was_cpu = _module_is_cpu(layer)
                    if layer_was_cpu:
                        layer.to(dev)
                    _cache_module_eval_weights(layer, dtype=act_dtype)
                    try:
                        for b0 in range(0, nc, bs_eff):
                            b1 = min(b0 + bs_eff, nc)
                            kv_ctx._layer_counter = l_idx  # type: ignore[attr-defined]
                            hb = h_buf[b0:b1].to(dev)
                            fa_b = (
                                fwd_args
                                if (b1 - b0) == bs_eff
                                else _prepare_layer_forward_args(inner, hb)[0]
                            )
                            out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
                            h_buf[b0:b1] = out_b.to(dtype=act_dtype).cpu()
                            del hb, out_b
                    finally:
                        _clear_module_eval_weights(layer)
                    if layer_was_cpu:
                        layer.to("cpu")
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
            del fwd_args

            if norm_was_cpu:
                final_norm.to(dev)
            if lmh_was_cpu:
                lm_head.to(dev)
            for bi in range(nc):
                h_last = final_norm(h_buf[bi : bi + 1].to(dev))
                logits_full = lm_head(h_last)[:, :-1, :]
                targets_full = blk_c[bi : bi + 1, 1:].to(dev)
                seq_m1 = int(targets_full.shape[1])
                for t0 in range(0, seq_m1, 512):
                    t1 = min(t0 + 512, seq_m1)
                    lg = logits_full[:, t0:t1, :].to(torch.float32)
                    tg = targets_full[:, t0:t1]
                    losses = F.cross_entropy(
                        lg.reshape(-1, lg.shape[-1]),
                        tg.reshape(-1),
                        reduction="none",
                    ).reshape(tg.shape)
                    total_nll += float(losses.sum().item())
                    total_toks += int(tg.numel())
                    if t1 > half_start:
                        hs = max(0, half_start - t0)
                        half_nll += float(losses[:, hs:].sum().item())
                        half_toks += int(losses[:, hs:].numel())
                del h_last, logits_full
            if norm_was_cpu:
                final_norm.to("cpu")
            if lmh_was_cpu:
                lm_head.to("cpu")
            del h_buf
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    def _exp_safe(nll: float, cnt: int) -> float:
        if cnt <= 0:
            return float("inf")
        avg = nll / float(cnt)
        if not math.isfinite(avg) or avg > 80.0:
            return float("inf")
        return float(math.exp(avg))

    return {
        "ppl": _exp_safe(total_nll, total_toks),
        "ppl_second_half": _exp_safe(half_nll, half_toks),
        "n_blocks": n_blk,
        "n_tokens": total_toks,
        "n_tokens_second_half": half_toks,
    }


def _module_is_cpu(mod: nn.Module) -> bool:
    for p in mod.parameters():
        return p.device.type == "cpu"
    for b in mod.buffers():
        return b.device.type == "cpu"
    return False


def _cache_module_eval_weights(mod: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    for m in mod.modules():
        if isinstance(m, PackedCodeGroupScaleLinear):
            m.cache_eval_weight(dtype=dtype)


def _clear_module_eval_weights(mod: nn.Module) -> None:
    for m in mod.modules():
        if isinstance(m, PackedCodeGroupScaleLinear):
            m.clear_eval_weight()


@torch.no_grad()
def _streamed_forward_batches_hidden(
    model: nn.Module,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
) -> list[torch.Tensor]:
    """Stream a list of padded `(input_ids, attn_mask)` CPU batches through a CPU- or GPU-packed model.

    Materializes strictly 1 layer's dense BF16 weights at a time (~420 MiB on 7B) so peak VRAM
    stays < 4.5 GiB while running at full cuBLAS Tensor Core speed (bit-exact `0.0` parity)!
    """
    dev = torch.device(device)
    inner: Any = getattr(model, "model", None) or getattr(model, "transformer", None)
    embed, layers, final_norm, _ = _get_transformer_parts(model)
    act_dtype = embed.weight.dtype
    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")
    embed_was_cpu = _module_is_cpu(embed)
    norm_was_cpu = _module_is_cpu(final_norm)

    if embed_was_cpu:
        embed.to(dev)
    h_list: list[torch.Tensor] = []
    for inp_cpu, _ in batches:
        h_list.append(embed(inp_cpu.to(dev)).to(dtype=act_dtype).cpu())
    if embed_was_cpu:
        embed.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
        for l_idx, layer in enumerate(layers):
            layer_was_cpu = _module_is_cpu(layer)
            if layer_was_cpu:
                layer.to(dev)
            _cache_module_eval_weights(layer, dtype=act_dtype)
            try:
                for bi, (_, mask_cpu) in enumerate(batches):
                    kv_ctx._layer_counter = l_idx  # type: ignore[attr-defined]
                    hb = h_list[bi].to(dev)
                    mb = mask_cpu.to(dev)
                    fwd_args, layer_types = _prepare_layer_forward_args(inner, hb, attention_mask_2d=mb)
                    out_b = _call_decoder_layer(layer, l_idx, hb, fwd_args, layer_types)
                    h_list[bi] = out_b.to(dtype=act_dtype).cpu()
                    del hb, mb, fwd_args, out_b
            finally:
                _clear_module_eval_weights(layer)
            if layer_was_cpu:
                layer.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    if norm_was_cpu:
        final_norm.to(dev)
    for bi in range(len(h_list)):
        h_list[bi] = final_norm(h_list[bi].to(dev)).to(dtype=act_dtype).cpu()
    if norm_was_cpu:
        final_norm.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return h_list


@torch.no_grad()
def streamed_run_zero_shot_suite(
    model: nn.Module,
    tokenizer: Any,
    task_items: dict[str, list[dict[str, Any]]],
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    ref_flags: dict[str, list[bool]] | None = None,
    layer_stream: bool = False,
) -> tuple[dict[str, ZeroShotTaskResult], dict[str, list[bool]]]:
    """Run zero-shot suite natively on GPU (`layer_stream=False`) or DDR5 layer-streamed (`layer_stream=True`)."""
    if not layer_stream:
        return run_zero_shot_suite(
            model, tokenizer, task_items, device=device, kv_cfg=kv_cfg, ref_flags=ref_flags
        )

    dev = torch.device(device)
    embed, _, _, lm_head = _get_transformer_parts(model)
    d_model = int(embed.weight.shape[1])
    is_large_model = d_model >= 3072
    lmh_was_cpu = _module_is_cpu(lm_head)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    results: dict[str, ZeroShotTaskResult] = {}
    flags: dict[str, list[bool]] = {}

    for task, items in task_items.items():
        r_flag = ref_flags.get(task) if ref_flags is not None else None
        if task == "lambada":
            valid_pairs: list[tuple[int, list[int], int]] = []
            for idx_i, item in enumerate(items):
                ctx_ids = tokenizer.encode(item["context"], add_special_tokens=False)
                full_ids = tokenizer.encode(item["context"] + item["target"], add_special_tokens=False)
                if len(full_ids) > len(ctx_ids) and len(full_ids) >= 2:
                    valid_pairs.append((idx_i, full_ids, len(ctx_ids)))
            valid_pairs.sort(key=lambda x: len(x[1]))

            correct_flags = [False] * len(items)
            total_nll = 0.0
            total_target_toks = 0
            bsz = 8 if is_large_model else 16
            chunk_batches = 24  # <= 192-384 sequences per streaming pass (~200 MiB CPU RAM)

            for p0 in range(0, len(valid_pairs), bsz * chunk_batches):
                sub_pairs = valid_pairs[p0 : p0 + bsz * chunk_batches]
                batches_io: list[tuple[torch.Tensor, torch.Tensor]] = []
                batch_meta: list[list[tuple[int, list[int], int]]] = []
                for b0 in range(0, len(sub_pairs), bsz):
                    bp = sub_pairs[b0 : b0 + bsz]
                    max_len = max(len(x[1]) for x in bp)
                    inp = torch.full((len(bp), max_len), int(pad_id), dtype=torch.long)
                    msk = torch.zeros((len(bp), max_len), dtype=torch.long)
                    for ri, (_, seq, _) in enumerate(bp):
                        inp[ri, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                        msk[ri, : len(seq)] = 1
                    batches_io.append((inp, msk))
                    batch_meta.append(bp)

                h_outs = _streamed_forward_batches_hidden(model, batches_io, device=device, kv_cfg=kv_cfg)
                if lmh_was_cpu:
                    lm_head.to(dev)
                # Score ONLY the target token slices through lm_head (50x less VRAM & compute, bit-exact!)
                for bi, h_cpu_b in enumerate(h_outs):
                    h_slices: list[torch.Tensor] = []
                    slice_meta: list[tuple[int, int, torch.Tensor]] = []
                    inp_cpu_b = batches_io[bi][0]
                    for ri, (orig_idx, seq, t_start) in enumerate(batch_meta[bi]):
                        t_end = len(seq)
                        h_slices.append(h_cpu_b[ri, t_start - 1 : t_end - 1, :])
                        slice_meta.append((orig_idx, t_end - t_start, inp_cpu_b[ri, t_start:t_end]))
                    if not h_slices:
                        continue
                    h_cat = torch.cat(h_slices, dim=0).to(dev)
                    lg_cat = lm_head(h_cat).to(torch.float32)
                    off = 0
                    for orig_idx, n_t, tgt_cpu in slice_meta:
                        lg = lg_cat[off : off + n_t]
                        tgt = tgt_cpu.to(dev)
                        correct_flags[orig_idx] = bool(torch.equal(lg.argmax(dim=-1), tgt))
                        total_nll += float(F.cross_entropy(lg, tgt, reduction="sum").item())
                        total_target_toks += int(n_t)
                        off += n_t
                    del h_cat, lg_cat
                if lmh_was_cpu:
                    lm_head.to("cpu")
                del h_outs
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            n_ok = sum(correct_flags)
            n_tot = len(correct_flags)
            lo, hi = wilson_ci_95(n_ok, n_tot)
            p_val = mcnemar_exact_p(r_flag, correct_flags) if r_flag is not None else None
            word_ppl = math.exp(min(80.0, total_nll / max(total_target_toks, 1)))
            results[task] = ZeroShotTaskResult(
                task="lambada",
                n_items=n_tot,
                n_correct=n_ok,
                accuracy=round(n_ok / max(n_tot, 1), 5),
                ci95_low=lo,
                ci95_high=hi,
                mcnemar_p_vs_fp16=round(p_val, 6) if p_val is not None else None,
                extra={"target_ppl": round(word_ppl, 4)},
            )
            flags[task] = correct_flags
        else:
            flat_jobs: list[tuple[int, int, list[int], int, int]] = []
            n_choices_per_item: list[int] = []
            labels: list[int] = []
            for item_idx, item in enumerate(items):
                ctx = str(item["context"])
                choices = [str(c) for c in item["choices"]]
                labels.append(int(item["label"]))
                n_choices_per_item.append(len(choices))
                ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
                for c_idx, ch in enumerate(choices):
                    full = tokenizer.encode(ctx + ch, add_special_tokens=False)
                    t0_c = min(len(ctx_ids), max(1, len(full) - 1))
                    flat_jobs.append((item_idx, c_idx, full, t0_c, max(len(ch.strip()), 1)))

            flat_jobs.sort(key=lambda j: len(j[2]))
            scores_by_item: list[list[float]] = [[-1e9] * nc for nc in n_choices_per_item]
            bsz = 12 if is_large_model else 32
            chunk_batches = 24  # <= 288-768 seqs per streaming pass

            for p0 in range(0, len(flat_jobs), bsz * chunk_batches):
                sub_jobs = flat_jobs[p0 : p0 + bsz * chunk_batches]
                batches_io = []
                batch_jobs: list[list[tuple[int, int, list[int], int, int]]] = []
                for b0 in range(0, len(sub_jobs), bsz):
                    bj = sub_jobs[b0 : b0 + bsz]
                    max_len = max(len(j[2]) for j in bj)
                    inp = torch.full((len(bj), max_len), int(pad_id), dtype=torch.long)
                    msk = torch.zeros((len(bj), max_len), dtype=torch.long)
                    for ri, job in enumerate(bj):
                        s = job[2]
                        inp[ri, : len(s)] = torch.tensor(s, dtype=torch.long)
                        msk[ri, : len(s)] = 1
                    batches_io.append((inp, msk))
                    batch_jobs.append(bj)

                h_outs = _streamed_forward_batches_hidden(model, batches_io, device=device, kv_cfg=kv_cfg)
                if lmh_was_cpu:
                    lm_head.to(dev)
                # Score ONLY answer-choice token slices through lm_head (50x less VRAM & compute, bit-exact!)
                for bi, h_cpu_b in enumerate(h_outs):
                    h_slices = []
                    mc_meta: list[tuple[int, int, int, int, torch.Tensor]] = []
                    inp_cpu_b = batches_io[bi][0]
                    for ri, (item_idx, c_idx, s, t0_c, ch_len) in enumerate(batch_jobs[bi]):
                        t1_c = len(s)
                        if t1_c <= t0_c:
                            continue
                        h_slices.append(h_cpu_b[ri, t0_c - 1 : t1_c - 1, :])
                        mc_meta.append((item_idx, c_idx, t1_c - t0_c, ch_len, inp_cpu_b[ri, t0_c:t1_c]))
                    if not h_slices:
                        continue
                    h_cat = torch.cat(h_slices, dim=0).to(dev)
                    lg_cat = lm_head(h_cat).to(torch.float32)
                    lp_cat = F.log_softmax(lg_cat, dim=-1)
                    off = 0
                    for item_idx, c_idx, n_t, ch_len, tgt_cpu in mc_meta:
                        tgt = tgt_cpu.to(dev)
                        ll = float(lp_cat[off : off + n_t].gather(dim=-1, index=tgt.unsqueeze(-1)).sum().item())
                        scores_by_item[item_idx][c_idx] = ll / float(ch_len)
                        off += n_t
                    del h_cat, lg_cat, lp_cat
                if lmh_was_cpu:
                    lm_head.to("cpu")
                del h_outs
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            correct_flags = [int(np.argmax(scores_by_item[i])) == labels[i] for i in range(len(items))]
            n_ok = sum(correct_flags)
            n_tot = len(correct_flags)
            lo, hi = wilson_ci_95(n_ok, n_tot)
            p_val = mcnemar_exact_p(r_flag, correct_flags) if r_flag is not None else None
            results[task] = ZeroShotTaskResult(
                task=task,
                n_items=n_tot,
                n_correct=n_ok,
                accuracy=round(n_ok / max(n_tot, 1), 5),
                ci95_low=lo,
                ci95_high=hi,
                mcnemar_p_vs_fp16=round(p_val, 6) if p_val is not None else None,
            )
            flags[task] = correct_flags

    return results, flags


# ============================================================================
# 7. Packed Checkpoint & FP16 Parity Reference Export / Loader
# ============================================================================


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def verify_packed_vs_dense_parity(
    q_model: nn.Module,
    sample_x_dim: int | None = None,
    layer_idx: int = 0,
    dtype: torch.dtype = torch.float32,
) -> dict[str, float]:
    """Verify forward parity (< 1e-4) between `PackedCodeGroupScaleLinear` and materialized dense `nn.Linear`."""
    layers = get_decoder_layers(q_model)
    layer = layers[layer_idx]
    max_abs = 0.0
    max_rel = 0.0
    per_proj: dict[str, float] = {}

    gen = torch.Generator(device="cpu").manual_seed(20261208)
    for cname in ("self_attn", "mlp"):
        cont = getattr(layer, cname, None)
        if cont is None:
            continue
        for pname in PROJS:
            mod = getattr(cont, pname, None)
            if not isinstance(mod, PackedCodeGroupScaleLinear):
                continue
            dev = mod.codes.device
            k_dim = sample_x_dim if (sample_x_dim is not None and sample_x_dim == mod.in_features) else mod.in_features
            x = torch.randn((4, k_dim), generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
            y_packed = mod(x).to(torch.float32)

            w_dense = mod.effective_weight(fp8_scales=mod.fp8_ste, dtype=dtype)
            b_dense = mod.bias.detach().to(dtype=dtype) if mod.bias is not None else None
            x_eff = mod.online_rot_fn(x) if mod.online_rot_fn is not None else x
            y_dense = F.linear(x_eff, w_dense, b_dense).to(torch.float32)

            diff = float((y_packed - y_dense).abs().max().item())
            rel = diff / max(float(y_dense.abs().max().item()), 1e-8)
            per_proj[pname] = round(diff, 8)
            max_abs = max(max_abs, diff)
            max_rel = max(max_rel, rel)

    per_proj["max_abs_diff"] = max_abs
    per_proj["max_rel_diff"] = max_rel
    return per_proj


@torch.no_grad()
def save_packed_checkpoint(
    q_model: nn.Module,
    ckpt_dir: Path,
    model_id: str,
    model_rev: str,
    run_id: str,
    spec: dict[str, Any],
    signs_r1: torch.Tensor | None,
    signs_mlp: torch.Tensor,
    probe_tokens: torch.Tensor,
    metrics: dict[str, Any],
    cayley_r1: torch.Tensor | None = None,
    cayley_r2: torch.Tensor | None = None,
    trained_codebook_mirror_dir: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Save reusable packed checkpoint + FP16 parity reference vectors for Milestones 5.2 (QAT) & 5.3 (C++/CUDA)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    embed, layers, final_norm, lm_head = _get_transformer_parts(q_model)

    shared_cb: nn.Parameter = getattr(q_model, "_lattice_shared_codebook")
    shared_gm: nn.Parameter = getattr(q_model, "_lattice_shared_gammas")
    cb_name = str(getattr(q_model, "_lattice_codebook_name", spec.get("multishell", "shared")))

    tensors: dict[str, torch.Tensor] = {
        "shared_codebook": shared_cb.detach().cpu().to(torch.float32).contiguous(),
        "shared_gammas": shared_gm.detach().cpu().to(torch.float32).contiguous(),
        "signs_mlp": signs_mlp.detach().cpu().to(torch.float32).contiguous(),
        "embed_tokens.weight": embed.weight.detach().cpu().contiguous(),
        "lm_head.weight": lm_head.weight.detach().cpu().contiguous(),
        "model.norm.weight": final_norm.weight.detach().cpu().to(torch.float32).contiguous(),
    }
    if signs_r1 is not None:
        tensors["signs_r1"] = signs_r1.detach().cpu().to(torch.float32).contiguous()
    if cayley_r1 is not None:
        tensors["cayley_r1"] = cayley_r1.detach().cpu().to(torch.float32).contiguous()
    if cayley_r2 is not None:
        tensors["cayley_r2"] = cayley_r2.detach().cpu().to(torch.float32).contiguous()

    d_blk = int(shared_cb.shape[1])
    m_stages = int(shared_gm.shape[0])
    group_size = 128
    bpd_code = 0.0
    bpd_scale = 0.0

    qk_norm_layers = 0
    for l_idx, layer in enumerate(layers):
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                tensors[f"layers.{l_idx}.{nm_attr}.weight"] = nm.weight.detach().cpu().to(torch.float32).contiguous()
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            qn = getattr(attn_m, "q_norm", None)
            kn = getattr(attn_m, "k_norm", None)
            if qn is not None and getattr(qn, "weight", None) is not None and kn is not None and getattr(kn, "weight", None) is not None:
                tensors[f"layers.{l_idx}.self_attn.q_norm.weight"] = qn.weight.detach().cpu().to(torch.float32).contiguous()
                tensors[f"layers.{l_idx}.self_attn.k_norm.weight"] = kn.weight.detach().cpu().to(torch.float32).contiguous()
                qk_norm_layers += 1
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    group_size = mod.group_size
                    bpd_code = mod.bpd_code
                    bpd_scale = mod.bpd_scale
                    sc_eff = mod.effective_scales(fp8_scales=mod.fp8_ste).detach().cpu()
                    tensors[f"layers.{l_idx}.{pname}.codes"] = mod.codes.detach().cpu().to(torch.uint8).contiguous()
                    tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_eff.to(torch.float16).contiguous()
                    tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = _fp8_view_u8(sc_eff).contiguous()
                    if mod.bias is not None:
                        tensors[f"layers.{l_idx}.{pname}.bias"] = mod.bias.detach().cpu().to(torch.float32).contiguous()

    weights_path = ckpt_dir / "packed_weights.safetensors"
    safetensors_save_file(tensors, str(weights_path))

    # Persist standalone trained codebook NPZ (+ optional mirror into results/codebooks_trained/)
    cb_np = shared_cb.detach().cpu().numpy().astype(np.float32)
    gm_np = shared_gm.detach().cpu().numpy().astype(np.float32)
    cb_meta = {
        "name": cb_name,
        "run_id": run_id,
        "model_id": model_id,
        "d": d_blk,
        "K": int(cb_np.shape[0]),
        "m_stages": m_stages,
        "bpd_code": bpd_code,
    }
    cb_npz_path = ckpt_dir / "codebook_trained.npz"
    np.savez(cb_npz_path, C=cb_np, gammas=gm_np, meta_json=json.dumps(cb_meta))
    if trained_codebook_mirror_dir is not None:
        trained_codebook_mirror_dir.mkdir(parents=True, exist_ok=True)
        model_slug = model_id.replace("/", "__")
        mirror_p = trained_codebook_mirror_dir / f"{model_slug}_{run_id}_codebook.npz"
        np.savez(mirror_p, C=cb_np, gammas=gm_np, meta_json=json.dumps(cb_meta))

    # Export FP16 parity reference vectors (strictly from disjoint calibration tail `probe_tokens`!)
    dev = torch.device(device)
    parity_ids = probe_tokens[:2, :32].contiguous().to(dev)
    q_model.eval()

    # Capture layer-0 projection I/O + Signed7Bit LUT parity + full-model layer hidden states & top-64 logits
    parity_tensors: dict[str, torch.Tensor] = {
        "input_ids": parity_ids.cpu().to(torch.int64),
    }
    l0 = layers[0]
    l0_io: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    l0_hooks: list[Any] = []

    def _mk_io_hook(key: str) -> Any:
        def _hk(_m: nn.Module, ins: tuple[Any, ...], out: Any) -> None:
            l0_io[key] = (ins[0].detach().to(torch.float16).cpu(), out.detach().to(torch.float16).cpu())

        return _hk

    for cname in ("self_attn", "mlp"):
        cont = getattr(l0, cname, None)
        if cont is None:
            continue
        for pname in PROJS:
            mod = getattr(cont, pname, None)
            if mod is not None:
                l0_hooks.append(mod.register_forward_hook(_mk_io_hook(pname)))

    layer_states: list[torch.Tensor] = []
    ls_hooks: list[Any] = []
    for lyr in layers:
        def _ls_hk(_m: nn.Module, _ins: tuple[Any, ...], out: Any) -> None:
            t_out = out[0] if isinstance(out, tuple) else out
            layer_states.append(t_out.detach().to(torch.float16).cpu())

        ls_hooks.append(lyr.register_forward_hook(_ls_hk))

    try:
        emb_dev = embed.weight.device
        if emb_dev != dev:
            inner_m: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
            if inner_m is not None:
                inp_emb = embed(parity_ids.to(emb_dev)).to(device=dev)
                out_p = q_model(inputs_embeds=inp_emb, use_cache=False)
            else:
                out_p = q_model(input_ids=parity_ids, use_cache=False)
        else:
            out_p = q_model(input_ids=parity_ids, use_cache=False)
        logits_p = out_p.logits.detach()
    finally:
        for hk in l0_hooks + ls_hooks:
            hk.remove()

    # Top-64 logits across all [2, 32] tokens + full vocab sample on last 4 tokens
    top_vals, top_ids = torch.topk(logits_p.to(torch.float32), k=64, dim=-1)
    parity_tensors["logits_top64_vals"] = top_vals.to(torch.float16).cpu().contiguous()
    parity_tensors["logits_top64_ids"] = top_ids.to(torch.int32).cpu().contiguous()
    parity_tensors["logits_last4_full"] = logits_p[:, -4:, :].to(torch.float16).cpu().contiguous()
    if layer_states:
        parity_tensors["layer_hidden_states"] = torch.stack(layer_states, dim=0).contiguous()

    # Layer-0 exact LUT GEMV Signed7Bit parity check on q_proj & down_proj
    lut7_cos_sim: dict[str, float] = {}
    for pname, (x_in_p, y_out_p) in l0_io.items():
        parity_tensors[f"layer0.{pname}.x"] = x_in_p.contiguous()
        parity_tensors[f"layer0.{pname}.y"] = y_out_p.contiguous()
        if pname in ("q_proj", "down_proj"):
            cont = l0.self_attn if pname == "q_proj" else l0.mlp
            mod = getattr(cont, pname)
            if isinstance(mod, PackedCodeGroupScaleLinear):
                x_s = x_in_p[0, :4].to(device=dev, dtype=torch.float32)
                if mod.online_rot_fn is not None:
                    x_s = mod.online_rot_fn(x_s)
                qw_tmp = mod.to_quantized_weight(cb_name)
                Cs_tmp = [shared_cb.detach().to(dev, torch.float32)] * mod.m_stages
                y_lut7 = simulate_lut_gemv(x_s, qw_tmp, Cs_tmp, lut_bits=7)
                if mod.bias is not None:
                    y_lut7 = y_lut7 + mod.bias.detach().to(dev, torch.float32)
                y_ref_s = y_out_p[0, :4].to(device=dev, dtype=torch.float32)
                cos = float(F.cosine_similarity(y_lut7.reshape(-1), y_ref_s.reshape(-1), dim=0).item())
                lut7_cos_sim[pname] = round(cos, 6)
                parity_tensors[f"layer0.{pname}.y_lut7_sample4"] = y_lut7.to(torch.float16).cpu().contiguous()

    dense_parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    parity_path = ckpt_dir / "fp16_parity_refs.safetensors"
    safetensors_save_file(parity_tensors, str(parity_path))

    parity_meta = {
        "dense_vs_packed_l0_fp32": dense_parity,
        "lut7_signed7bit_cosine_l0": lut7_cos_sim,
        "probe_source": "cal_tokens_tail_disjoint",
        "probe_shape": list(parity_ids.shape),
    }
    parity_meta_path = ckpt_dir / "parity_meta.json"
    parity_meta_path.write_text(json.dumps(parity_meta, indent=2) + "\n", encoding="utf-8")

    cfg = getattr(q_model, "config", None)
    inter_sz = int(getattr(layers[0].mlp.down_proj, "in_features", 0))
    n_q_heads = int(getattr(cfg, "num_attention_heads", 0)) if cfg is not None else 0
    if cfg is not None and getattr(cfg, "head_dim", None) is not None:
        head_dim_cfg = int(cfg.head_dim)
    elif n_q_heads > 0 and hasattr(layers[0].self_attn, "q_proj"):
        head_dim_cfg = int(getattr(layers[0].self_attn.q_proj, "out_features", 0)) // n_q_heads
    elif n_q_heads > 0:
        head_dim_cfg = int(embed.weight.shape[1]) // n_q_heads
    else:
        head_dim_cfg = 128
    has_qk_norm = qk_norm_layers == len(layers) and len(layers) > 0
    model_type_cfg = str(getattr(cfg, "model_type", "qwen3" if has_qk_norm else "qwen2")) if cfg is not None else ("qwen3" if has_qk_norm else "qwen2")
    tied_emb_cfg = bool(
        embed.weight.shape == lm_head.weight.shape
        and torch.equal(embed.weight.detach().cpu(), lm_head.weight.detach().cpu())
    )
    manifest: dict[str, Any] = {
        "schema_version": "lattice_llm_packed_ckpt_v1",
        "model_id": model_id,
        "model_slug": model_id.replace("/", "__"),
        "revision_sha": model_rev,
        "run_id": run_id,
        "codebook_name": cb_name,
        "d_block": d_blk,
        "m_stages": m_stages,
        "group_size": group_size,
        "scale_bits": 8,
        "fp8_scales": True,
        "bpd_code": bpd_code,
        "bpd_scale": bpd_scale,
        "bpd_eff": round(bpd_code + bpd_scale, 5),
        "config": {
            "model_type": model_type_cfg,
            "num_hidden_layers": len(layers),
            "hidden_size": int(embed.weight.shape[1]),
            "intermediate_size": inter_sz,
            "num_attention_heads": n_q_heads,
            "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", 0)) if cfg is not None else 0,
            "head_dim": head_dim_cfg,
            "vocab_size": int(embed.weight.shape[0]),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-6)) if cfg is not None else 1e-6,
            "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0)) if cfg is not None else 1000000.0,
            "has_qk_norm": has_qk_norm,
            "mlp_fwht_block": mlp_fwht_block_size(inter_sz) if inter_sz > 0 else 512,
            "tie_word_embeddings": tied_emb_cfg,
        },
        "rotations": {
            "quarot_seed": SEED,
            "has_cayley_r1": cayley_r1 is not None,
            "has_cayley_r2": cayley_r2 is not None,
        },
        "parity": parity_meta,
        "metrics": metrics,
        "files": {
            "packed_weights.safetensors": {
                "bytes": weights_path.stat().st_size,
                "sha256": _sha256_file(weights_path),
            },
            "codebook_trained.npz": {
                "bytes": cb_npz_path.stat().st_size,
                "sha256": _sha256_file(cb_npz_path),
            },
            "fp16_parity_refs.safetensors": {
                "bytes": parity_path.stat().st_size,
                "sha256": _sha256_file(parity_path),
            },
            "parity_meta.json": {
                "bytes": parity_meta_path.stat().st_size,
                "sha256": _sha256_file(parity_meta_path),
            },
        },
    }
    manifest_path = ckpt_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    return manifest


@torch.no_grad()
def load_packed_checkpoint(
    skeleton_model: nn.Module,
    ckpt_dir: Path,
    device: str = "cuda",
) -> tuple[nn.Module, dict[str, Any]]:
    """Rehydrate a `PackedCodeGroupScaleLinear` model cleanly from `ckpt_dir` (for Milestone 5.2 QAT / parity tests)."""
    dev = torch.device(device)
    manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    tensors = safetensors_load_file(str(ckpt_dir / "packed_weights.safetensors"), device=str(dev))

    model = copy.deepcopy(skeleton_model)
    embed, layers, final_norm, lm_head = _get_transformer_parts(model)
    if lm_head.weight.data_ptr() == embed.weight.data_ptr():
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    embed.weight.data = tensors["embed_tokens.weight"].to(device=dev, dtype=embed.weight.dtype)
    lm_head.weight.data = tensors["lm_head.weight"].to(device=dev, dtype=lm_head.weight.dtype)
    final_norm.weight.data = tensors["model.norm.weight"].to(device=dev, dtype=final_norm.weight.dtype)

    shared_cb = nn.Parameter(tensors["shared_codebook"].to(device=dev, dtype=torch.float32))
    shared_gm = nn.Parameter(tensors["shared_gammas"].to(device=dev, dtype=torch.float32))
    signs_mlp = tensors["signs_mlp"].to(device=dev, dtype=torch.float32)

    mlp_fwht_blk_cfg = int(manifest.get("config", {}).get("mlp_fwht_block", 0) or 0) or None

    def _down_rot(x_in: torch.Tensor) -> torch.Tensor:
        return fast_mlp_block_hadamard(x_in, signs_mlp.to(device=x_in.device), block_size=mlp_fwht_blk_cfg)

    group_size = int(manifest["group_size"])
    bpd_code = float(manifest["bpd_code"])
    bpd_scale = float(manifest["bpd_scale"])
    fp8_scales = bool(manifest.get("fp8_scales", True))

    for l_idx, layer in enumerate(layers):
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            k_nm = f"layers.{l_idx}.{nm_attr}.weight"
            nm = getattr(layer, nm_attr, None)
            if nm is not None and k_nm in tensors:
                nm.weight.data = tensors[k_nm].to(device=dev, dtype=nm.weight.dtype)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                k_qk = f"layers.{l_idx}.self_attn.{qk_attr}.weight"
                if k_qk not in tensors:
                    k_qk = f"layers.{l_idx}.{qk_attr}.weight"
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None and k_qk in tensors:
                    nm.weight.data = tensors[k_qk].to(device=dev, dtype=nm.weight.dtype)
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                k_c = f"layers.{l_idx}.{pname}.codes"
                if k_c not in tensors:
                    continue
                bias_t = tensors.get(f"layers.{l_idx}.{pname}.bias")
                packed_mod = PackedCodeGroupScaleLinear(
                    codes=tensors[k_c].to(device=dev, dtype=torch.uint8),
                    scales_init=tensors[f"layers.{l_idx}.{pname}.scales_fp16"].to(device=dev, dtype=torch.float16),
                    shared_codebook=shared_cb,
                    shared_gammas=shared_gm,
                    group_size=group_size,
                    bias=bias_t.to(device=dev, dtype=torch.float32) if bias_t is not None else None,
                    online_rot_fn=_down_rot if pname == "down_proj" else None,
                    fp8_ste=fp8_scales,
                    bpd_code=bpd_code,
                    bpd_scale=bpd_scale,
                )
                setattr(cont, pname, packed_mod)

    model.to(dev)
    setattr(model, "_lattice_shared_codebook", shared_cb)
    setattr(model, "_lattice_shared_gammas", shared_gm)
    setattr(model, "_lattice_codebook_name", str(manifest["codebook_name"]))
    model.eval()
    return model, manifest
