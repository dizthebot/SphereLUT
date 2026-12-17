"""Lattice-Native STE-QAT Engines: Stage 3 Lever 3D & Stage 5.2 7B Sparse-Logit Multi-Million-Token QAT.

Stage 5.2 upgrade for 7B+ scale inside <= 12 GiB VRAM on RTX 4070 Ti SUPER (16 GiB sm_89) + 64 GiB DDR5:
- Streamed Top-K + exact complement-tail sparse teacher shards (`int32 topk_ids`, `fp16 topk_logprobs`,
  `fp16 tail_logprob`) keeping active teacher cache RAM < 0.25 GiB across 2M-4M+ tokens.
- Zero-leakage corpus builder filtering and verifying strictly ZERO 32-token n-gram overlaps against
  read-only `results/.holdout_manifest.json` (`wt2_test`, `c4_val`, `s4096`).
- Contiguous signed-256 `F.embedding` packed-code forward/backward (`PackedCodeSTELinear`) with
  256-bucket `index_add_` codebook/gamma gradients, chunked `lm_head` KL+CE backward (< 0.3 GiB),
  Adafactor factored second-moment STE updates on DDR5/GPU continuous normalized latent weights,
  Warm-Started Coordinate-Descent discrete code reassignment, and 3-phase FP8-aware scale polish.
- Exact round-trip unwrap back to `PackedCodeGroupScaleLinear` preserving `0.0` dense-vs-packed parity.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.quantizers import quantize_activation_lattice, quantize_linear_weight
from lattice_llm.rotations import _get_transformer_parts
from lattice_llm.streaming_7b import (
    PROJS,
    PackedCodeGroupScaleLinear,
    _call_decoder_layer,
    _fp8_quantize_e4m3,
    _prepare_layer_forward_args,
    _rolling_ngram_hashes_u64,
    verify_zero_32tok_overlap,
)
from lattice_llm.telemetry import get_decoder_layers

# ============================================================================
# Stage 3 Lever 3D Legacy Interface (Preserved for stage3_pivot.py compatibility)
# ============================================================================


@dataclass
class QATConfig:
    """Hyperparameters for Lever 3D lightweight Lattice-Native STE-QAT."""

    weight_spec: dict[str, Any]
    act_spec: dict[str, Any] | None = None
    steps: int = 200
    refresh_every: int = 50
    seq_len: int = 512
    grad_accum: int = 4
    lr_weights: float = 2e-5
    lr_scales: float = 1e-3
    kl_weight: float = 1.0
    ce_weight: float = 0.1
    max_grad_norm: float = 1.0


class LatticeQATLinear(nn.Module):
    """Drop-in nn.Linear wrapper performing periodic discrete lattice re-projection + STE."""

    def __init__(
        self,
        orig: nn.Linear,
        weight_spec: dict[str, Any],
        act_spec: dict[str, Any] | None = None,
        H: torch.Tensor | None = None,
        layer_key: str = "",
        online_rot_fn: Any = None,
    ) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.weight_spec = dict(weight_spec)
        self.act_spec = dict(act_spec) if act_spec is not None else None
        self.layer_key = layer_key
        self.online_rot_fn = online_rot_fn

        self.weight = nn.Parameter(orig.weight.detach().to(torch.bfloat16).clone())
        if orig.bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(orig.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None

        self.alpha = nn.Parameter(torch.ones((self.out_features, 1), device=self.weight.device, dtype=torch.float32))
        self.w_quant_cached: torch.Tensor
        self.register_buffer("w_quant_cached", torch.zeros_like(self.weight, dtype=torch.bfloat16))
        self.refresh_quantized_weight(H=H)

    @torch.no_grad()
    def refresh_quantized_weight(self, H: torch.Tensor | None = None) -> None:
        """Re-solve discrete lattice codes from current master weight (optionally Hessian-aware LDLQ)."""
        w_q, _ = quantize_linear_weight(self.weight.detach(), self.weight_spec, H=H)
        self.w_quant_cached.copy_(w_q.to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.w_quant_cached.to(dtype=self.weight.dtype)
        w_ste = self.weight + (w_q - self.weight).detach()
        w_eff = (w_ste * self.alpha.to(dtype=w_ste.dtype)).to(dtype=x.dtype)

        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        if self.act_spec is not None:
            with torch.no_grad():
                x_q = quantize_activation_lattice(x_in.detach(), self.act_spec).to(dtype=x_in.dtype)
            x_in = x_in + (x_q - x_in).detach()

        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x_in, w_eff, b)


@torch.no_grad()
def _stochastic_round_bf16_update(param: nn.Parameter, grad: torch.Tensor, lr: float) -> None:
    """Unbiased FP32 -> BF16 stochastic rounding SGD step (zero permanent optimizer state VRAM)."""
    fp32_val = param.data.to(torch.float32) - lr * grad.to(torch.float32)
    u32 = fp32_val.view(torch.int32)
    rand16 = torch.randint(0, 1 << 16, u32.shape, device=u32.device, dtype=torch.int32)
    rounded = ((u32 + rand16) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
    param.data.copy_(rounded)


def wrap_model_for_qat(
    model: nn.Module,
    weight_spec: dict[str, Any],
    act_spec: dict[str, Any] | None = None,
    hessians: dict[str, Any] | None = None,
    down_proj_rot_fn: Any = None,
) -> list[LatticeQATLinear]:
    """Replace all decoder linear projections with LatticeQATLinear wrappers."""
    wrapped: list[LatticeQATLinear] = []
    layers = get_decoder_layers(model)

    for l_idx, layer in enumerate(layers):
        for container_name in ("self_attn", "mlp"):
            container = getattr(layer, container_name, None)
            if container is None:
                continue
            for p_name in PROJS:
                mod = getattr(container, p_name, None)
                if isinstance(mod, nn.Linear):
                    key = f"layers.{l_idx}.{p_name}"
                    h_gpu = (
                        hessians[key].H.to(device=mod.weight.device)
                        if (hessians is not None and key in hessians)
                        else None
                    )
                    qat_mod = LatticeQATLinear(
                        mod,
                        weight_spec=weight_spec,
                        act_spec=act_spec,
                        H=h_gpu,
                        layer_key=key,
                        online_rot_fn=down_proj_rot_fn if p_name == "down_proj" else None,
                    )
                    setattr(container, p_name, qat_mod)
                    wrapped.append(qat_mod)
                    del h_gpu
    return wrapped


def unwrap_qat_to_linear(model: nn.Module, hessians: dict[str, Any] | None = None) -> None:
    """Bake final quantized lattice weights * alpha back into plain BF16 nn.Linear modules."""
    layers = get_decoder_layers(model)

    with torch.no_grad():
        for l_idx, layer in enumerate(layers):
            for container_name in ("self_attn", "mlp"):
                container = getattr(layer, container_name, None)
                if container is None:
                    continue
                for p_name in PROJS:
                    mod = getattr(container, p_name, None)
                    if isinstance(mod, LatticeQATLinear):
                        key = mod.layer_key or f"layers.{l_idx}.{p_name}"
                        h_gpu = (
                            hessians[key].H.to(device=mod.weight.device)
                            if (hessians is not None and key in hessians)
                            else None
                        )
                        mod.refresh_quantized_weight(H=h_gpu)
                        del h_gpu
                        w_final = (mod.w_quant_cached.to(torch.float32) * mod.alpha).to(torch.bfloat16)
                        lin = nn.Linear(
                            mod.in_features,
                            mod.out_features,
                            bias=mod.bias is not None,
                            device=w_final.device,
                            dtype=torch.bfloat16,
                        )
                        lin.weight.copy_(w_final)
                        if mod.bias is not None and lin.bias is not None:
                            lin.bias.copy_(mod.bias.detach().to(torch.bfloat16))
                        setattr(container, p_name, lin)


def run_lever3d_qat(
    teacher_model: nn.Module,
    student_model: nn.Module,
    train_tokens: torch.Tensor,
    cfg: QATConfig,
    device: str = "cuda",
    hessians: dict[str, Any] | None = None,
    teacher_cache: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    down_proj_rot_fn: Any = None,
) -> dict[str, Any]:
    """Run lightweight zero-spill Lattice-Native STE-QAT with FP16-teacher logit KL distillation."""
    n_seqs = train_tokens.shape[0]
    if teacher_cache is not None:
        cached_inps, cached_log_p = teacher_cache
    else:
        teacher_model.eval()
        teacher_model.to(device)
        vocab_sz = int(getattr(getattr(teacher_model, "config", None), "vocab_size", 151936))
        max_chunks = max(16, min(64, int(4.5 * (1024**3) // max(cfg.seq_len * vocab_sz * 2, 1))))
        n_chunks_per_seq = max(1, train_tokens.shape[1] // cfg.seq_len)
        cached_inps = []
        cached_log_p = []
        with torch.no_grad():
            for ci in range(max_chunks):
                si = ci % n_seqs
                ch = (ci // n_seqs) % n_chunks_per_seq
                t0 = ch * cfg.seq_len
                inp_cpu = train_tokens[si : si + 1, t0 : t0 + cfg.seq_len].contiguous()
                t_logits = teacher_model(input_ids=inp_cpu.to(device), use_cache=False).logits.to(torch.float32)
                t_lp = F.log_softmax(t_logits[:, :-1, :], dim=-1).clamp_min(-50.0).to(torch.float16).cpu()
                del t_logits
                cached_inps.append(inp_cpu)
                cached_log_p.append(t_lp)
        teacher_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for p in student_model.parameters():
        p.requires_grad_(False)

    qat_modules = wrap_model_for_qat(
        student_model, cfg.weight_spec, cfg.act_spec, hessians=hessians, down_proj_rot_fn=down_proj_rot_fn
    )
    w_params: list[nn.Parameter] = []
    a_params: list[nn.Parameter] = []
    for m in qat_modules:
        m.weight.requires_grad_(True)
        m.alpha.requires_grad_(True)
        w_params.append(m.weight)
        a_params.append(m.alpha)
        if m.bias is not None:
            m.bias.requires_grad_(True)
            a_params.append(m.bias)

    for layer in get_decoder_layers(student_model):
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and hasattr(nm, "weight") and nm.weight is not None:
                nm.weight.requires_grad_(True)
                a_params.append(nm.weight)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None and hasattr(nm, "weight") and nm.weight is not None:
                    nm.weight.requires_grad_(True)
                    a_params.append(nm.weight)
    inner = getattr(student_model, "model", None)
    if inner is not None and hasattr(inner, "norm") and getattr(inner.norm, "weight", None) is not None:
        inner.norm.weight.requires_grad_(True)
        a_params.append(inner.norm.weight)

    gc_enable = getattr(student_model, "gradient_checkpointing_enable", None)
    if callable(gc_enable):
        gc_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    opt_a = torch.optim.AdamW(a_params, lr=cfg.lr_scales, weight_decay=0.0)

    nn.Module.train(student_model, True)
    losses: list[float] = []
    cursor = 0
    n_cache = len(cached_inps)

    for step in range(cfg.steps):
        if step > 0 and (step % cfg.refresh_every == 0):
            for m in qat_modules:
                h_gpu = (
                    hessians[m.layer_key].H.to(device=device)
                    if (hessians is not None and m.layer_key in hessians)
                    else None
                )
                m.refresh_quantized_weight(H=h_gpu)
                del h_gpu

        progress = step / max(cfg.steps - 1, 1)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        lr_w_now = float(cfg.lr_weights) * lr_mult
        opt_a.param_groups[0]["lr"] = float(cfg.lr_scales) * lr_mult

        for wp in w_params:
            wp.grad = None
        opt_a.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(cfg.grad_accum):
            c_idx = cursor % n_cache
            cursor += 1
            inp = cached_inps[c_idx].to(device=device)
            t_log_p = cached_log_p[c_idx].to(device=device, dtype=torch.float32)
            if t_log_p.shape[1] == inp.shape[1]:
                t_log_p = t_log_p[:, :-1, :]
            t_p = t_log_p.exp()

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                s_logits = student_model(input_ids=inp, use_cache=False).logits

            s_logits_f = s_logits[:, :-1, :].to(torch.float32)
            s_log_p = F.log_softmax(s_logits_f, dim=-1)
            kl = torch.sum(t_p * (t_log_p - s_log_p), dim=-1).mean()
            ce = F.cross_entropy(s_logits_f.reshape(-1, s_logits_f.shape[-1]), inp[:, 1:].reshape(-1))
            loss = (cfg.kl_weight * kl + cfg.ce_weight * ce) / float(cfg.grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            del t_log_p, t_p, s_logits, s_logits_f, s_log_p, loss

        torch.nn.utils.clip_grad_norm_(w_params + a_params, cfg.max_grad_norm)
        for wp in w_params:
            if wp.grad is not None:
                _stochastic_round_bf16_update(wp, wp.grad, lr_w_now)
                wp.grad = None
        opt_a.step()
        with torch.no_grad():
            for m in qat_modules:
                m.alpha.clamp_(0.35, 2.5)
        losses.append(round(step_loss, 5))
        if step in (0, cfg.refresh_every, 2 * cfg.refresh_every, cfg.steps - 1):
            print(f"    [3D-QAT] step {step + 1}/{cfg.steps} loss={step_loss:.4f}", flush=True)

    gc_disable = getattr(student_model, "gradient_checkpointing_disable", None)
    if callable(gc_disable):
        gc_disable()
    unwrap_qat_to_linear(student_model, hessians=hessians)
    nn.Module.train(student_model, False)

    return {
        "steps": cfg.steps,
        "refresh_every": cfg.refresh_every,
        "tokens_seen": cfg.steps * cfg.grad_accum * cfg.seq_len,
        "loss_start": losses[0] if losses else 0.0,
        "loss_end": losses[-1] if losses else 0.0,
    }


# ============================================================================
# Stage 5.2 Sparse Top-K + Tail Teacher Distillation & Zero-Leakage Corpus
# ============================================================================


def extract_sparse_topk_tail(
    logits: torch.Tensor,
    top_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract exact `(int32 topk_ids, fp16 topk_logprobs, fp16 tail_logprob)` from FP32 logits.

    Uses masked `logsumexp` over the complement `V \\ TopK` in FP32 so `tail_logprob` has ZERO
    catastrophic cancellation even when `p_tail ~ 1e-12`!
    """
    logits_f = logits.to(torch.float32)
    vocab_sz = int(logits_f.shape[-1])
    eff_k = min(int(top_k), vocab_sz)
    lp = F.log_softmax(logits_f, dim=-1)
    vals, ids = torch.topk(lp, k=eff_k, dim=-1, largest=True, sorted=False)

    if eff_k >= vocab_sz:
        tail_lp = torch.full(vals.shape[:-1], -50.0, device=vals.device, dtype=torch.float32)
    else:
        neg_inf = torch.full_like(vals, float("-inf"))
        lp_masked = lp.scatter(-1, ids, neg_inf)
        tail_lp = torch.logsumexp(lp_masked, dim=-1)

    return (
        ids.to(torch.int32).contiguous(),
        vals.clamp_min(-50.0).to(torch.float16).contiguous(),
        tail_lp.clamp_min(-50.0).to(torch.float16).contiguous(),
    )


def sparse_topk_tail_kl(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    tail_logprob: torch.Tensor,
) -> torch.Tensor:
    """Exact strictly non-negative lumped `(Top-K + Complement Tail)` forward KL divergence.

    Re-normalizes `(fp16 topk_logprobs, fp16 tail_logprob)` via FP32 `log_softmax` so the target
    lumped distribution sums to 1.0 exactly (guaranteeing `KL >= 0` by Gibbs' inequality), and
    computes `log(q_tail)` via masked `logsumexp` (zero cancellation and finite gradients even
    under extreme logit peaks!).
    """
    qf = student_logits.to(torch.float32)
    vocab_sz = int(qf.shape[-1])
    eff_k = int(topk_ids.shape[-1])
    dev = qf.device

    lse_all = torch.logsumexp(qf, dim=-1, keepdim=True)
    idx_l = topk_ids.to(device=dev, dtype=torch.long)
    q_lp_top = qf.gather(-1, idx_l) - lse_all

    if eff_k >= vocab_sz:
        t_lp_norm = F.log_softmax(topk_logprobs.to(device=dev, dtype=torch.float32), dim=-1)
        t_p_norm = t_lp_norm.exp()
        return torch.sum(t_p_norm * (t_lp_norm - q_lp_top), dim=-1).mean()

    neg_inf = torch.full_like(q_lp_top, float("-inf"))
    lse_tail = torch.logsumexp(qf.scatter(-1, idx_l, neg_inf), dim=-1, keepdim=True)
    q_lp_tail = (lse_tail - lse_all).clamp_min(-100.0)
    q_lp_cat = torch.cat([q_lp_top, q_lp_tail], dim=-1)

    t_cat_raw = torch.cat(
        [
            topk_logprobs.to(device=dev, dtype=torch.float32),
            tail_logprob.to(device=dev, dtype=torch.float32).unsqueeze(-1),
        ],
        dim=-1,
    )
    t_lp_norm = F.log_softmax(t_cat_raw, dim=-1)
    t_p_norm = t_lp_norm.exp()
    kl = torch.sum(t_p_norm * (t_lp_norm - q_lp_cat), dim=-1)
    return kl.mean()


def filter_sequences_zero_32tok_overlap(
    candidate_seqs: torch.Tensor,
    eval_splits: dict[str, torch.Tensor],
    ngram: int = 32,
) -> tuple[torch.Tensor, list[int]]:
    """Drop any sequence in `candidate_seqs` `[N, S]` that shares a contiguous `ngram`-token window
    with any holdout split in `eval_splits`.

    Uses exact 64-bit rolling hashes + exact token-slice confirmation (zero false positives and
    zero false negatives). Returns `(clean_seqs, dropped_indices)`.
    """
    if candidate_seqs.ndim != 2:
        raise ValueError(f"Expected 2D [N, S] tensor, got {tuple(candidate_seqs.shape)}")
    n_seq, seq_len = int(candidate_seqs.shape[0]), int(candidate_seqs.shape[1])
    if seq_len < ngram or n_seq == 0:
        return candidate_seqs, []

    # Build sorted hash table over ALL holdout splits ONCE
    eval_hash_list: list[np.ndarray] = []
    eval_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for ev_t in eval_splits.values():
        ev_np = ev_t.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
        ev_h = _rolling_ngram_hashes_u64(ev_np, ngram=ngram)
        if ev_h.size > 0:
            eval_hash_list.append(ev_h)
            eval_arrays.append((ev_np, ev_h))
    if not eval_hash_list:
        return candidate_seqs, []

    all_ev_h = np.sort(np.concatenate(eval_hash_list))
    eval_map: dict[int, list[tuple[int, int]]] = {}

    cand_np = candidate_seqs.detach().cpu().numpy().astype(np.int64, copy=False)
    flat_cand = cand_np.reshape(-1)
    cand_h = _rolling_ngram_hashes_u64(flat_cand, ngram=ngram)

    # Only windows lying strictly inside a single sequence matter, plus cross-boundary windows
    # if sequences are ever concatenated — checking ALL flat windows is even stricter!
    idx = np.searchsorted(all_ev_h, cand_h)
    in_bounds = idx < all_ev_h.shape[0]
    matches = np.zeros_like(in_bounds)
    matches[in_bounds] = all_ev_h[idx[in_bounds]] == cand_h[in_bounds]
    cand_pos = np.flatnonzero(matches)

    dropped_set: set[int] = set()
    if cand_pos.size > 0:
        hit_hashes = set(cand_h[cand_pos].tolist())
        for arr_i, (_, ev_h) in enumerate(eval_arrays):
            ev_idx = np.flatnonzero(np.isin(ev_h, list(hit_hashes)))
            for ep in ev_idx.tolist():
                eval_map.setdefault(int(ev_h[ep]), []).append((arr_i, ep))

        for cp in cand_pos.tolist():
            hv = int(cand_h[cp])
            c_slice = flat_cand[cp : cp + ngram]
            for arr_i, ep in eval_map.get(hv, ()):
                ev_np = eval_arrays[arr_i][0]
                if np.array_equal(c_slice, ev_np[ep : ep + ngram]):
                    s0 = cp // seq_len
                    s1 = (cp + ngram - 1) // seq_len
                    dropped_set.add(s0)
                    dropped_set.add(s1)
                    break

    dropped_indices = sorted(i for i in dropped_set if 0 <= i < n_seq)
    if not dropped_indices:
        return candidate_seqs.contiguous(), []
    keep_mask = np.ones((n_seq,), dtype=bool)
    keep_mask[dropped_indices] = False
    clean = candidate_seqs[torch.from_numpy(keep_mask)].contiguous()
    return clean, dropped_indices


def build_or_load_qat_corpus(
    tokenizer: Any,
    eval_splits: dict[str, torch.Tensor],
    cache_path: Path,
    n_train_seqs: int = 8192,
    n_val_seqs: int = 64,
    seq_len: int = 512,
    c4_skip_docs: int = 1200,
    seed: int = 20261208,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Stream interleaved C4-train + FineWeb-Edu-train corpus, filter out any holdout 32-tok overlaps,
    and verify strictly ZERO exact 32-token n-gram overlaps against `eval_splits`.

    Returns `(train_tokens [n_train_seqs, seq_len] int32, val_tokens [n_val_seqs, seq_len] int32, audit_dict)`.
    """
    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        tr = blob["train_tokens"]
        va = blob["val_tokens"]
        if (
            int(tr.shape[0]) >= n_train_seqs
            and int(tr.shape[1]) == seq_len
            and int(va.shape[0]) >= n_val_seqs
            and int(va.shape[1]) == seq_len
        ):
            tr_use = tr[:n_train_seqs].contiguous()
            va_use = va[:n_val_seqs].contiguous()
            # Always re-verify exact zero overlap on load so cached corpus is guaranteed clean
            audit_live = verify_zero_32tok_overlap(
                torch.cat([tr_use, va_use], dim=0),
                eval_splits,
                ngram=32,
            )
            if audit_live["total_exact_overlaps"] != 0:
                raise RuntimeError(f"Cached QAT corpus failed zero-overlap audit: {audit_live}")
            meta = dict(blob.get("audit", {}))
            meta["overlap_32tok_verified"] = audit_live
            meta["train_tokens_count"] = int(tr_use.numel())
            meta["val_tokens_count"] = int(va_use.numel())
            return tr_use, va_use, meta

    from datasets import load_dataset

    t0 = time.perf_counter()
    target_total_seqs = n_train_seqs + n_val_seqs
    # Over-collect ~4% buffer to survive any dropped overlap sequences cleanly
    buf_seqs = int(math.ceil(target_total_seqs * 1.04)) + 32
    eos_id = getattr(tokenizer, "eos_token_id", None)

    ds_c4 = load_dataset("allenai/c4", "en", split="train", streaming=True)
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    it_c4 = iter(ds_c4)
    it_fw = iter(ds_fw)

    # Advance C4 past PTQ calibration prefix so QAT sees completely fresh documents
    skipped = 0
    while skipped < c4_skip_docs:
        try:
            _ = next(it_c4)
            skipped += 1
        except StopIteration:
            break

    all_ids: list[int] = []
    docs_c4 = 0
    docs_fw = 0
    toks_c4 = 0
    toks_fw = 0
    target_tokens = buf_seqs * seq_len
    use_c4 = True

    while len(all_ids) < target_tokens:
        try:
            row = next(it_c4) if use_c4 else next(it_fw)
        except StopIteration:
            use_c4 = not use_c4
            try:
                row = next(it_c4) if use_c4 else next(it_fw)
            except StopIteration:
                break
        txt = str(row.get("text", "")).strip()
        if len(txt) < 300:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 64:
            continue
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(int(eos_id))
        if use_c4:
            docs_c4 += 1
            toks_c4 += len(ids)
        else:
            docs_fw += 1
            toks_fw += len(ids)
        # Keep token mix ~50/50 between C4-train and FineWeb-Edu-train
        use_c4 = toks_c4 <= toks_fw

    n_cand = len(all_ids) // seq_len
    if n_cand < target_total_seqs:
        raise RuntimeError(f"Insufficient streamed tokens: got {n_cand} seqs, need {target_total_seqs}")
    cand_t = torch.tensor(all_ids[: n_cand * seq_len], dtype=torch.int32).reshape(n_cand, seq_len)

    # Exact 32-token holdout overlap filter
    clean_t, dropped_idx = filter_sequences_zero_32tok_overlap(cand_t, eval_splits, ngram=32)
    if int(clean_t.shape[0]) < target_total_seqs:
        raise RuntimeError(
            f"After dropping {len(dropped_idx)} overlapping seqs, only {clean_t.shape[0]} remain (< {target_total_seqs})"
        )

    # Deterministically shuffle clean sequences so C4 and FineWeb-Edu mix evenly across train/val/shards
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(int(clean_t.shape[0]), generator=gen)
    clean_t = clean_t[perm[:target_total_seqs]].contiguous()
    val_tokens = clean_t[:n_val_seqs].contiguous()
    train_tokens = clean_t[n_val_seqs : n_val_seqs + n_train_seqs].contiguous()

    # Final full-corpus verification asserting strictly ZERO exact 32-token overlaps
    final_audit = verify_zero_32tok_overlap(
        torch.cat([train_tokens, val_tokens], dim=0),
        eval_splits,
        ngram=32,
    )
    if final_audit["total_exact_overlaps"] != 0:
        raise RuntimeError(f"Contamination remained after filtering: {final_audit}")

    tr_sha = hashlib.sha256(np.ascontiguousarray(train_tokens.numpy()).tobytes()).hexdigest()
    va_sha = hashlib.sha256(np.ascontiguousarray(val_tokens.numpy()).tobytes()).hexdigest()
    audit: dict[str, Any] = {
        "seed": seed,
        "seq_len": seq_len,
        "c4_skip_docs": c4_skip_docs,
        "sources": {
            "c4_train_docs": docs_c4,
            "c4_train_tokens": toks_c4,
            "fineweb_edu_train_docs": docs_fw,
            "fineweb_edu_train_tokens": toks_fw,
        },
        "candidate_seqs": n_cand,
        "dropped_overlap_seqs": len(dropped_idx),
        "train_seqs": n_train_seqs,
        "val_seqs": n_val_seqs,
        "train_tokens_count": int(train_tokens.numel()),
        "val_tokens_count": int(val_tokens.numel()),
        "train_tokens_sha256": tr_sha,
        "val_tokens_sha256": va_sha,
        "overlap_32tok_verified": final_audit,
        "build_wall_s": round(time.perf_counter() - t0, 2),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(".pt.tmp")
    torch.save({"train_tokens": train_tokens, "val_tokens": val_tokens, "audit": audit}, tmp_p)
    os.replace(tmp_p, cache_path)
    print(
        f"[qat-corpus] Built {train_tokens.numel():,} train + {val_tokens.numel():,} val tokens "
        f"(C4={docs_c4} docs, FW-Edu={docs_fw} docs, dropped_overlap={len(dropped_idx)}, "
        f"verified_overlaps=0) in {audit['build_wall_s']}s",
        flush=True,
    )
    return train_tokens, val_tokens, audit


@torch.no_grad()
def _compute_teacher_shard_tensors(
    ref_cpu_model: nn.Module,
    seq_tokens: torch.Tensor,
    top_k: int = 128,
    device: str = "cuda",
    layer_stream: bool = True,
    batch_sz: int = 8,
) -> dict[str, torch.Tensor]:
    """Compute exact `(input_ids, topk_ids, topk_logprobs, tail_logprob)` for one shard `[N, S]`."""
    dev = torch.device(device)
    ref_cpu_model.eval()
    n_seqs, seq_len = int(seq_tokens.shape[0]), int(seq_tokens.shape[1])
    pred_len = seq_len - 1

    topk_ids_out = torch.empty((n_seqs, pred_len, top_k), dtype=torch.int32, device="cpu")
    topk_lp_out = torch.empty((n_seqs, pred_len, top_k), dtype=torch.float16, device="cpu")
    tail_lp_out = torch.empty((n_seqs, pred_len), dtype=torch.float16, device="cpu")

    if not layer_stream:
        # Fast direct GPU path for <= 4B models (fits easily in < 8 GiB VRAM!)
        ref_cpu_model.to(dev)
        inner: Any = getattr(ref_cpu_model, "model", None) or getattr(ref_cpu_model, "transformer", None)
        lm_head: Any = getattr(ref_cpu_model, "lm_head", None)
        use_inner = inner is not None and lm_head is not None and (type(inner).forward is not nn.Module.forward)
        for s0 in range(0, n_seqs, batch_sz):
            s1 = min(s0 + batch_sz, n_seqs)
            inp = seq_tokens[s0:s1].to(device=dev, dtype=torch.long)
            if use_inner:
                out_in = inner(input_ids=inp, use_cache=False)
                h = (out_in.last_hidden_state if hasattr(out_in, "last_hidden_state") else out_in[0])[:, :-1, :]
                for bi in range(s1 - s0):
                    lg = lm_head(h[bi : bi + 1]).squeeze(0)
                    ids_b, vals_b, tail_b = extract_sparse_topk_tail(lg, top_k=top_k)
                    topk_ids_out[s0 + bi] = ids_b.cpu()
                    topk_lp_out[s0 + bi] = vals_b.cpu()
                    tail_lp_out[s0 + bi] = tail_b.cpu()
                    del lg, ids_b, vals_b, tail_b
                del h
            else:
                lg_b = ref_cpu_model(input_ids=inp, use_cache=False).logits[:, :-1, :]
                for bi in range(s1 - s0):
                    ids_b, vals_b, tail_b = extract_sparse_topk_tail(lg_b[bi], top_k=top_k)
                    topk_ids_out[s0 + bi] = ids_b.cpu()
                    topk_lp_out[s0 + bi] = vals_b.cpu()
                    tail_lp_out[s0 + bi] = tail_b.cpu()
                del lg_b
            del inp
        return {
            "input_ids": seq_tokens.to(torch.int32).cpu().contiguous(),
            "topk_ids": topk_ids_out,
            "topk_logprobs": topk_lp_out,
            "tail_logprob": tail_lp_out,
        }

    # DDR5 layer-streamed path for 7B+ (< 4.5 GiB peak VRAM, 1 PCIe pass over 28 layers per shard!)
    inner = getattr(ref_cpu_model, "model", None) or getattr(ref_cpu_model, "transformer", None)
    embed, layers, final_norm, lm_head = _get_transformer_parts(ref_cpu_model)
    d_model = int(embed.weight.shape[1])
    act_dtype = embed.weight.dtype

    embed.to(dev)
    h_buf = torch.empty((n_seqs, seq_len, d_model), dtype=act_dtype, device="cpu")
    for s0 in range(0, n_seqs, batch_sz):
        s1 = min(s0 + batch_sz, n_seqs)
        h_buf[s0:s1] = embed(seq_tokens[s0:s1].to(device=dev, dtype=torch.long)).to(dtype=act_dtype).cpu()
    embed.to("cpu")
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    bs_eff = min(batch_sz, n_seqs)
    fa_full, layer_types = _prepare_layer_forward_args(inner, h_buf[:bs_eff].to(dev))
    for l_idx, layer in enumerate(layers):
        layer.to(dev)
        for s0 in range(0, n_seqs, bs_eff):
            s1 = min(s0 + bs_eff, n_seqs)
            hb = h_buf[s0:s1].to(dev)
            fa_b = fa_full if (s1 - s0) == bs_eff else _prepare_layer_forward_args(inner, hb)[0]
            out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
            h_buf[s0:s1] = out_b.to(dtype=act_dtype).cpu()
            del hb, out_b
        layer.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    del fa_full

    final_norm.to(dev)
    lm_head.to(dev)
    for si in range(n_seqs):
        h_last = final_norm(h_buf[si : si + 1, :-1, :].to(dev))
        lg = lm_head(h_last).squeeze(0)
        ids_b, vals_b, tail_b = extract_sparse_topk_tail(lg, top_k=top_k)
        topk_ids_out[si] = ids_b.cpu()
        topk_lp_out[si] = vals_b.cpu()
        tail_lp_out[si] = tail_b.cpu()
        del h_last, lg, ids_b, vals_b, tail_b
    final_norm.to("cpu")
    lm_head.to("cpu")
    del h_buf
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "input_ids": seq_tokens.to(torch.int32).cpu().contiguous(),
        "topk_ids": topk_ids_out,
        "topk_logprobs": topk_lp_out,
        "tail_logprob": tail_lp_out,
    }


@torch.no_grad()
def streamed_build_sparse_teacher_shards(
    ref_cpu_model: nn.Module,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    shard_dir: Path,
    top_k: int = 128,
    shard_seqs: int = 512,
    device: str = "cuda",
    layer_stream: bool = True,
    batch_sz: int = 8,
) -> dict[str, Any]:
    """Build (or resume) disk-backed Top-K + exact complement-tail sparse teacher shards.

    Each shard stores `<= shard_seqs` sequences (~200 MiB RAM when loaded at `shard_seqs=512, S=512, K=128`),
    enabling multi-million-token QAT with `< 0.25 GiB` active teacher RAM!
    """
    shard_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_train = int(train_tokens.shape[0])
    seq_len = int(train_tokens.shape[1])
    n_shards = (n_train + shard_seqs - 1) // shard_seqs

    val_path = shard_dir / "val_shard.pt"
    if not val_path.exists():
        t_v = time.perf_counter()
        v_blob = _compute_teacher_shard_tensors(
            ref_cpu_model,
            val_tokens,
            top_k=top_k,
            device=device,
            layer_stream=layer_stream,
            batch_sz=batch_sz,
        )
        tmp_v = val_path.with_suffix(".pt.tmp")
        torch.save(v_blob, tmp_v)
        os.replace(tmp_v, val_path)
        print(
            f"  [teacher-shard] Saved val_shard.pt ({val_tokens.numel():,} toks, top-{top_k}) "
            f"in {time.perf_counter() - t_v:.1f}s",
            flush=True,
        )

    shard_paths: list[Path] = []
    for sh_i in range(n_shards):
        sp = shard_dir / f"train_shard_{sh_i:04d}.pt"
        shard_paths.append(sp)
        if sp.exists():
            continue
        s0 = sh_i * shard_seqs
        s1 = min(s0 + shard_seqs, n_train)
        t_s = time.perf_counter()
        blob = _compute_teacher_shard_tensors(
            ref_cpu_model,
            train_tokens[s0:s1],
            top_k=top_k,
            device=device,
            layer_stream=layer_stream,
            batch_sz=batch_sz,
        )
        tmp_p = sp.with_suffix(".pt.tmp")
        torch.save(blob, tmp_p)
        os.replace(tmp_p, sp)
        mb = sp.stat().st_size / (1024**2)
        print(
            f"  [teacher-shard] Saved {sp.name} ({sh_i + 1}/{n_shards}, {s1 - s0}x{seq_len} toks, {mb:.1f} MiB) "
            f"in {time.perf_counter() - t_s:.1f}s",
            flush=True,
        )

    if not layer_stream:
        ref_cpu_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "top_k": top_k,
        "seq_len": seq_len,
        "n_train_seqs": n_train,
        "n_val_seqs": int(val_tokens.shape[0]),
        "shard_seqs": shard_seqs,
        "n_shards": n_shards,
        "val_path": str(val_path),
        "shard_paths": [str(p) for p in shard_paths],
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (shard_dir / "shards_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class SparseTeacherShardStream:
    """Memory-bounded (`< 0.25 GiB` RAM) streaming reader over disk-backed sparse Top-K+tail shards."""

    def __init__(self, shard_paths: list[Path], val_path: Path | None = None) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty")
        self.shard_paths = [Path(p) for p in shard_paths]
        self.val_path = Path(val_path) if val_path is not None else None
        self._loaded_idx: int = -1
        self._shard: dict[str, torch.Tensor] | None = None
        self._val_shard: dict[str, torch.Tensor] | None = None
        self._cursor_shard: int = 0
        self._cursor_pos: int = 0

    def _ensure_shard(self, idx: int) -> dict[str, torch.Tensor]:
        idx = idx % len(self.shard_paths)
        if self._loaded_idx != idx or self._shard is None:
            self._shard = None
            gc.collect()
            self._shard = torch.load(self.shard_paths[idx], map_location="cpu", weights_only=False)
            self._loaded_idx = idx
        return self._shard

    def active_shard_ram_bytes(self) -> int:
        if self._shard is None:
            return 0
        return sum(int(v.numel()) * int(v.element_size()) for v in self._shard.values())

    def get_val_shard(self) -> dict[str, torch.Tensor] | None:
        if self.val_path is None:
            return None
        if self._val_shard is None:
            self._val_shard = torch.load(self.val_path, map_location="cpu", weights_only=False)
        return self._val_shard

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Yield next `(input_ids, topk_ids, topk_logprobs, tail_logprob)` batch of `batch_size` seqs."""
        inps: list[torch.Tensor] = []
        ids: list[torch.Tensor] = []
        lps: list[torch.Tensor] = []
        tails: list[torch.Tensor] = []
        need = int(batch_size)
        while need > 0:
            sh = self._ensure_shard(self._cursor_shard)
            n_sh = int(sh["input_ids"].shape[0])
            avail = n_sh - self._cursor_pos
            if avail <= 0:
                self._cursor_shard = (self._cursor_shard + 1) % len(self.shard_paths)
                self._cursor_pos = 0
                continue
            take = min(need, avail)
            p0, p1 = self._cursor_pos, self._cursor_pos + take
            inps.append(sh["input_ids"][p0:p1])
            ids.append(sh["topk_ids"][p0:p1])
            lps.append(sh["topk_logprobs"][p0:p1])
            tails.append(sh["tail_logprob"][p0:p1])
            self._cursor_pos = p1
            need -= take
            if self._cursor_pos >= n_sh:
                self._cursor_shard = (self._cursor_shard + 1) % len(self.shard_paths)
                self._cursor_pos = 0
        if len(inps) == 1:
            return inps[0], ids[0], lps[0], tails[0]
        return (
            torch.cat(inps, dim=0),
            torch.cat(ids, dim=0),
            torch.cat(lps, dim=0),
            torch.cat(tails, dim=0),
        )

    def close(self) -> None:
        self._shard = None
        self._val_shard = None
        self._loaded_idx = -1


# ============================================================================
# Stage 5.2 Fast Contiguous Packed-STE Linear + Adafactor Latent + Warm-CD
# ============================================================================


_LATENT_PINNED_BUF: torch.Tensor | None = None


def _get_pinned_fp16_buf(n_elem: int) -> torch.Tensor:
    """Single reusable pinned host FP16 DMA buffer (<= 34 MiB total -> zero WDDM cuMemHostAlloc OOM!)."""
    global _LATENT_PINNED_BUF
    if _LATENT_PINNED_BUF is None or int(_LATENT_PINNED_BUF.numel()) < n_elem:
        _LATENT_PINNED_BUF = torch.empty((n_elem,), dtype=torch.float16, pin_memory=True)
    return _LATENT_PINNED_BUF[:n_elem]


@torch.no_grad()
def stochastic_round_fp32_to_fp16(x_f32: torch.Tensor) -> torch.Tensor:
    """IEEE-754 exact unbiased FP32 -> FP16 stochastic rounding (zero drift on tiny STE updates)."""
    x_clamped = x_f32.clamp(-65504.0, 65504.0)
    q_lo_h = x_clamped.to(torch.float16)
    q_lo = q_lo_h.to(torch.float32)
    dir_h = torch.where(x_clamped >= q_lo, float("inf"), float("-inf")).to(torch.float16)
    q_hi = torch.nextafter(q_lo_h, dir_h).to(torch.float32)
    denom = (q_hi - q_lo).abs().clamp_min(1e-12)
    prob = ((x_clamped - q_lo).abs() / denom).clamp(0.0, 1.0)
    use_hi = torch.rand_like(prob) < prob
    return torch.where(use_hi, q_hi, q_lo).to(torch.float16)


def _build_signed_cb_256(cb: torch.Tensor) -> torch.Tensor:
    """Build `[256, d_blk]` signed lookup table mapping bit7=0 -> +cb[id] and bit7=1 -> -cb[id]."""
    k_cb, d_blk = int(cb.shape[0]), int(cb.shape[1])
    if k_cb == 128:
        return torch.cat([cb, -cb], dim=0)
    cb_256 = cb.new_zeros((256, d_blk))
    cb_256[:k_cb] = cb
    cb_256[128 : 128 + k_cb] = -cb
    return cb_256


def _fast_reconstruct_w_norm(
    codes_s: torch.Tensor,
    codebook: torch.Tensor,
    gammas: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """7.8x faster contiguous signed-256 `F.embedding` weight reconstruction `[M, K]`.

    `codes_s` has contiguous shape `[m_stages, M, n_blocks]` (`uint8`, bit7=sign, bits6..0=id).
    """
    m_stages, M, n_blocks = codes_s.shape
    d_blk = int(codebook.shape[1])
    K = n_blocks * d_blk
    cb_cast = codebook.to(device=codes_s.device, dtype=out_dtype)
    cb_256 = _build_signed_cb_256(cb_cast)  # [256, d_blk]

    g0 = float(gammas[0].item())
    acc = F.embedding(codes_s[0].to(torch.int32), cb_256 * g0)
    for t in range(1, m_stages):
        gt = float(gammas[t].item())
        acc.add_(F.embedding(codes_s[t].to(torch.int32), cb_256 * gt))
    return acc.reshape(M, K)


class _PackedCodeSTELinearFn(torch.autograd.Function):
    """Fast memory-bounded Packed-Code STE Linear forward/backward with Adafactor DDR5/GPU latent update.

    Avoids storing `W_eff` across layers AND computes:
      - `grad_x`
      - `grad_scales_mult` (exact FP8 STE)
      - `grad_bias`
      - `grad_codebook` & `grad_gammas` (exact 256-bucket `index_add_` identity)
      - Optional online Adafactor STE update directly into `module.u_lat` (DDR5 pinned or GPU)!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        scales_mult: torch.Tensor,
        bias: torch.Tensor | None,
        codebook: torch.Tensor,
        gammas: torch.Tensor,
        module_ref: PackedCodeSTELinear,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_raw = module_ref.scales_init.to(torch.float32) * scales_mult.to(torch.float32)
        use_grp = module_ref.group_size > 0 and sc_raw.shape[-1] > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (module_ref.fp8_ste and use_grp) else sc_raw

        w_norm = _fast_reconstruct_w_norm(module_ref.codes_s, codebook, gammas, out_dtype=work_dtype)
        M, K = w_norm.shape
        sc_w = sc_eff.to(dtype=work_dtype)
        if use_grp:
            w_eff = (w_norm.view(M, K // module_ref.group_size, module_ref.group_size) * sc_w.unsqueeze(-1)).view(M, K)
        else:
            w_eff = w_norm * sc_w
        del w_norm

        b_cast = bias.to(dtype=work_dtype) if bias is not None else None
        out = F.linear(x.to(dtype=work_dtype), w_eff, b_cast)
        del w_eff

        ctx.save_for_backward(
            x,
            scales_mult,
            bias if bias is not None else torch.empty(0, device=x.device),
            codebook,
            gammas,
        )
        ctx.has_bias = bias is not None
        ctx.module_ref = module_ref
        return out.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        x, scales_mult, bias_saved, codebook, gammas = ctx.saved_tensors
        has_bias: bool = ctx.has_bias
        mod: PackedCodeSTELinear = ctx.module_ref

        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_init_f32 = mod.scales_init.to(torch.float32)
        sc_raw = sc_init_f32 * scales_mult.to(torch.float32)
        use_grp = mod.group_size > 0 and sc_raw.shape[-1] > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (mod.fp8_ste and use_grp) else sc_raw
        sc_w = sc_eff.to(dtype=work_dtype)

        w_norm = _fast_reconstruct_w_norm(mod.codes_s, codebook, gammas, out_dtype=work_dtype)
        M, K = w_norm.shape
        if use_grp:
            n_grp = K // mod.group_size
            w_eff = (w_norm.view(M, n_grp, mod.group_size) * sc_w.unsqueeze(-1)).view(M, K)
        else:
            n_grp = 1
            w_eff = w_norm * sc_w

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

        want_scales = bool(ctx.needs_input_grad[1])
        want_cb = bool(mod.train_codebook and ctx.needs_input_grad[3])
        want_gm = bool(mod.train_gammas and ctx.needs_input_grad[4])
        want_latent = bool(mod.latent_update_lr > 0.0 and mod.u_lat is not None)

        grad_scales_mult: torch.Tensor | None = None
        grad_codebook: torch.Tensor | None = None
        grad_gammas: torch.Tensor | None = None

        if want_scales or want_cb or want_gm or want_latent:
            grad_w = torch.matmul(go_2d.T, x_2d)  # [M, K] work_dtype

            if want_scales:
                if use_grp:
                    prod_sum = (grad_w * w_norm).view(M, n_grp, mod.group_size).sum(dim=-1, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)
                else:
                    prod_sum = (grad_w * w_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)

            # Online Adafactor STE update on continuous normalized latent weights `u_lat`
            if want_latent:
                mod.apply_adafactor_latent_step(grad_w=grad_w, sc_eff=sc_eff, w_norm_cur=w_norm)
            del w_norm

            if want_cb or want_gm:
                d_blk = int(codebook.shape[1])
                m_stages = int(mod.codes_s.shape[0])
                cb_f32 = codebook.detach().to(torch.float32)
                g_f32 = gammas.detach().to(torch.float32)
                if want_cb:
                    grad_codebook = torch.zeros_like(codebook, dtype=torch.float32)
                if want_gm:
                    grad_gammas = torch.zeros_like(gammas, dtype=torch.float32)

                # Element-budgeted row chunking (<= 4M elems -> <= 16 MiB FP32 gw_norm, even on down_proj!)
                row_chunk = max(1, (4 * 1024 * 1024) // max(K, 1))
                for m0 in range(0, M, row_chunk):
                    m1 = min(m0 + row_chunk, M)
                    gw_c = grad_w[m0:m1].to(torch.float32)
                    if use_grp:
                        gw_norm = (gw_c.view(m1 - m0, n_grp, mod.group_size) * sc_eff[m0:m1].unsqueeze(-1)).reshape(
                            -1, d_blk
                        )
                    else:
                        gw_norm = (gw_c * sc_eff[m0:m1]).reshape(-1, d_blk)
                    k_cb = int(cb_f32.shape[0])
                    for t in range(m_stages):
                        ct = mod.codes_s[t, m0:m1].reshape(-1).to(torch.int64)
                        g_256 = torch.zeros((256, d_blk), device=grad_w.device, dtype=torch.float32)
                        g_256.index_add_(0, ct, gw_norm)
                        g_signed = g_256[:k_cb] - g_256[128 : 128 + k_cb]
                        if grad_gammas is not None:
                            grad_gammas[t] = grad_gammas[t] + (g_signed * cb_f32).sum()
                        if grad_codebook is not None:
                            grad_codebook.add_(g_signed, alpha=float(g_f32[t].item()))
                if grad_codebook is not None:
                    grad_codebook = grad_codebook.to(dtype=codebook.dtype)
                if grad_gammas is not None:
                    grad_gammas = grad_gammas.to(dtype=gammas.dtype)
            del grad_w
        else:
            del w_norm

        return grad_x, grad_scales_mult, grad_bias, grad_codebook, grad_gammas, None


class PackedCodeSTELinear(nn.Module):
    """High-throughput QAT wrapper around `PackedCodeGroupScaleLinear` with STE code reassignment.

    Stores:
      - `codes_s`: contiguous `[m_stages, M, n_blocks]` uint8 on GPU (7.8x faster `F.embedding` dequant)
      - `u_lat`: optional continuous normalized latent weight `[M, K]` float16 on GPU (3B) or pinned DDR5 (7B)
      - `ada_v_row [M]`, `ada_v_col [K]`: Adafactor factored second-moment state (< 4 MiB total for 7B!)
    """

    def __init__(
        self,
        src: PackedCodeGroupScaleLinear,
        enable_latent: bool = True,
        latent_on_gpu: bool = False,
        stage_max_lines: list[int] | None = None,
        adafactor_beta2: float = 0.98,
        adafactor_clip_rms: float = 1.0,
        latent_proximal_wd: float = 0.0,
        layer_key: str = "",
    ) -> None:
        super().__init__()
        self.out_features = src.out_features
        self.in_features = src.in_features
        self.n_blocks = src.n_blocks
        self.m_stages = src.m_stages
        self.d_block = src.d_block
        self.group_size = src.group_size
        self.fp8_ste = src.fp8_ste
        self.train_codebook = src.train_codebook
        self.train_gammas = src.train_gammas
        self.online_rot_fn = src.online_rot_fn
        self.bpd_code = src.bpd_code
        self.bpd_scale = src.bpd_scale
        self.layer_key = layer_key

        max_cb = int(src.shared_codebook.shape[0])
        if stage_max_lines is not None:
            self.stage_max_lines = [min(int(k), max_cb) for k in stage_max_lines]
        else:
            self.stage_max_lines = [max_cb] * self.m_stages

        # Contiguous [m_stages, M, n_blocks] layout for coalesced signed-256 embedding gathers
        codes_s = src.codes.detach().permute(2, 0, 1).contiguous()
        self.codes_s: torch.Tensor
        self.scales_init: torch.Tensor
        self.register_buffer("codes_s", codes_s)
        self.register_buffer("scales_init", src.scales_init.detach().to(torch.float32).clone())

        self.scales_mult = nn.Parameter(src.scales_mult.detach().clone())
        self.shared_codebook = src.shared_codebook
        self.shared_gammas = src.shared_gammas
        self.bias: nn.Parameter | None = (
            nn.Parameter(src.bias.detach().clone()) if src.bias is not None else None
        )

        # Adafactor factored second-moment state on GPU (tiny: M + K float32s!)
        dev = codes_s.device
        self.adafactor_beta2 = float(adafactor_beta2)
        self.adafactor_clip_rms = float(adafactor_clip_rms)
        self.latent_proximal_wd = float(latent_proximal_wd)
        self.latent_update_lr: float = 0.0
        self.latent_step_count: int = 0
        self.ada_v_row: torch.Tensor
        self.ada_v_col: torch.Tensor
        self.register_buffer("ada_v_row", torch.zeros(self.out_features, device=dev, dtype=torch.float32))
        self.register_buffer("ada_v_col", torch.zeros(self.in_features, device=dev, dtype=torch.float32))

        # Optional rsLoRA adapter for Alternating PV-QAT (`SD-LDLQ-QAT`) V-rounds
        # Allocated ONLY during V-rounds and freed immediately afterward -> zero persistent VRAM!
        self.lora_rank: int = 0
        self.lora_scale: float = 1.0
        self.lora_active: bool = False
        self.lora_A: nn.Parameter | None = None
        self.lora_B: nn.Parameter | None = None

        self.u_lat: torch.Tensor | None = None
        if enable_latent:
            with torch.no_grad():
                u_init = _fast_reconstruct_w_norm(
                    self.codes_s,
                    self.shared_codebook,
                    self.shared_gammas,
                    out_dtype=torch.float32,
                ).to(torch.float16)
                if latent_on_gpu:
                    self.u_lat = u_init.contiguous()
                else:
                    # Use pageable DDR5 host RAM (avoids Windows WDDM cuMemHostAlloc ~8 GiB pinned ceiling on 7B!)
                    self.u_lat = u_init.cpu().contiguous()
                del u_init

    @torch.no_grad()
    def attach_rslora(self, rank: int, dtype: torch.dtype = torch.float32) -> None:
        """Attach zero-init `rsLoRA` (`delta_W = (B @ A) / sqrt(r)`) for a continuous V-round."""
        r = max(1, min(int(rank), self.in_features, self.out_features))
        dev = self.codes_s.device
        self.lora_rank = r
        self.lora_scale = 1.0 / math.sqrt(float(r))
        a_init = torch.randn((r, self.in_features), device=dev, dtype=torch.float32) * (
            1.0 / math.sqrt(float(self.in_features))
        )
        b_init = torch.zeros((self.out_features, r), device=dev, dtype=torch.float32)
        self.lora_A = nn.Parameter(a_init.to(dtype=dtype))
        self.lora_B = nn.Parameter(b_init.to(dtype=dtype))
        self.lora_active = True

    @torch.no_grad()
    def detach_rslora(self) -> None:
        """Remove and free `rsLoRA` parameters cleanly after `SD-LDLQ` discrete absorption."""
        self.lora_active = False
        self.lora_A = None
        self.lora_B = None
        self.lora_rank = 0
        self.lora_scale = 1.0

    @torch.no_grad()
    def rslora_delta_w(self) -> torch.Tensor:
        """Materialize exact FP32 `delta_W = (B @ A) / sqrt(r)` of shape `[M, K]`."""
        if self.lora_A is None or self.lora_B is None:
            return torch.zeros((self.out_features, self.in_features), device=self.codes_s.device, dtype=torch.float32)
        return torch.matmul(self.lora_B.detach().to(torch.float32), self.lora_A.detach().to(torch.float32)).mul_(
            self.lora_scale
        )

    @torch.no_grad()
    def free_latent(self) -> None:
        """Release latent continuous buffer once discrete codes are frozen (Phase 3)."""
        self.u_lat = None
        self.latent_update_lr = 0.0

    @torch.no_grad()
    def apply_adafactor_latent_step(
        self,
        grad_w: torch.Tensor,
        sc_eff: torch.Tensor,
        w_norm_cur: torch.Tensor,
    ) -> None:
        """Apply 1 online Adafactor STE step to `u_lat` in bounded chunks (< 400 MiB VRAM, pinned DMA bounce)."""
        if self.u_lat is None or self.latent_update_lr <= 0.0:
            return
        M, K = grad_w.shape
        dev = grad_w.device
        use_grp = self.group_size > 0 and sc_eff.shape[-1] > 1
        n_grp = (K // self.group_size) if use_grp else 1
        # <= 16M elems/chunk (32 MiB FP16 DMA bounce, ~350 MiB peak transient FP32)
        row_chunk = max(1, (16 * 1024 * 1024) // max(K, 1))

        def _gu_chunk(m0: int, m1: int) -> torch.Tensor:
            gc_f = grad_w[m0:m1].to(torch.float32)
            if use_grp:
                return (gc_f.view(m1 - m0, n_grp, self.group_size) * sc_eff[m0:m1].unsqueeze(-1)).view(m1 - m0, K)
            return gc_f * sc_eff[m0:m1]

        # Pass 1: exact row_mean [M] & col_mean [K] of (sc_eff * grad_w)^2 in bounded VRAM
        row_mean = torch.empty((M,), device=dev, dtype=torch.float32)
        col_sum = torch.zeros((K,), device=dev, dtype=torch.float32)
        for m0 in range(0, M, row_chunk):
            m1 = min(m0 + row_chunk, M)
            gu_c = _gu_chunk(m0, m1)
            gu_sq = gu_c * gu_c
            row_mean[m0:m1] = gu_sq.mean(dim=-1)
            col_sum.add_(gu_sq.sum(dim=0))
            del gu_c, gu_sq
        col_mean = col_sum.div_(float(M))

        # Update Adafactor factored second moment (r_m, c_k) in FP32
        self.latent_step_count += 1
        beta2 = self.adafactor_beta2
        decay = min(beta2, 1.0 - 1.0 / float(self.latent_step_count + 1))
        if self.latent_step_count == 1:
            self.ada_v_row.copy_(row_mean)
            self.ada_v_col.copy_(col_mean)
        else:
            self.ada_v_row.mul_(decay).add_(row_mean, alpha=1.0 - decay)
            self.ada_v_col.mul_(decay).add_(col_mean, alpha=1.0 - decay)
        del row_mean, col_mean

        r_norm = self.ada_v_row / self.ada_v_row.mean().clamp_min(1e-16)
        c_vec = self.ada_v_col
        prox_alpha = self.latent_update_lr * self.latent_proximal_wd
        on_same_dev = self.u_lat.device == dev
        use_pin_bounce = (not on_same_dev) and (dev.type == "cuda")

        # Pass 2: fused per-chunk RMS-clipped Adafactor update + unbiased stochastic FP16 rounding
        for m0 in range(0, M, row_chunk):
            m1 = min(m0 + row_chunk, M)
            gu_c = _gu_chunk(m0, m1)
            v_c = r_norm[m0:m1].unsqueeze(1) * c_vec.unsqueeze(0)
            upd_c = gu_c * v_c.add_(1e-12).rsqrt_()
            del gu_c, v_c
            upd_rms = float(upd_c.pow(2).mean().sqrt().item())
            if not math.isfinite(upd_rms):
                del upd_c
                continue
            clip_scale = (self.adafactor_clip_rms / upd_rms) if upd_rms > self.adafactor_clip_rms else 1.0
            eff_lr = self.latent_update_lr * clip_scale

            if on_same_dev:
                u_gpu = self.u_lat[m0:m1].to(dtype=torch.float32)
            elif use_pin_bounce:
                n_el = (m1 - m0) * K
                p_buf = _get_pinned_fp16_buf(n_el).view(m1 - m0, K)
                p_buf.copy_(self.u_lat[m0:m1])
                u_gpu = p_buf.to(device=dev, non_blocking=False).to(torch.float32)
            else:
                u_gpu = self.u_lat[m0:m1].to(device=dev, dtype=torch.float32)

            if prox_alpha > 0.0:
                u_gpu.sub_(u_gpu - w_norm_cur[m0:m1].to(torch.float32), alpha=prox_alpha)
            u_gpu.add_(upd_c, alpha=-eff_lr)
            del upd_c
            u_gpu.clamp_(-6.0, 6.0)
            u_new_h = stochastic_round_fp32_to_fp16(u_gpu)
            del u_gpu
            if on_same_dev:
                self.u_lat[m0:m1].copy_(u_new_h)
            elif use_pin_bounce:
                n_el = (m1 - m0) * K
                p_buf = _get_pinned_fp16_buf(n_el).view(m1 - m0, K)
                p_buf.copy_(u_new_h, non_blocking=False)
                self.u_lat[m0:m1].copy_(p_buf)
            else:
                self.u_lat[m0:m1].copy_(u_new_h)
            del u_new_h

    @torch.no_grad()
    def reassign_codes_from_latent(
        self,
        cd_iters: int = 1,
        hysteresis: float = 1e-4,
        max_blocks_per_chunk: int = 131_072,
    ) -> dict[str, float]:
        """Warm-started Coordinate-Descent discrete code reassignment from `u_lat` (< 300 MiB VRAM peak!).

        Guarantees:
          - At `u_lat == u_q` (step 0): strictly `0` flips and `0.0` quantization jump!
          - For every accepted flip: strictly decreases `||u_lat - u_q||_2^2` by `> hysteresis`!
          - Respects per-stage line limits `stage_max_lines` (e.g., `[128, 128, 32]` for 2.75b).
        """
        if self.u_lat is None:
            return {"flips": 0, "total_codes": 0, "l2_before": 0.0, "l2_after": 0.0}

        dev = self.codes_s.device
        M = self.out_features
        nb = self.n_blocks
        d_blk = self.d_block
        m_st = self.m_stages
        row_chunk = max(1, int(max_blocks_per_chunk) // max(nb, 1))

        cb_pos = self.shared_codebook.detach().to(device=dev, dtype=torch.float32)  # [K_cb, d_blk]
        cb_256 = _build_signed_cb_256(cb_pos)
        c_norm2 = (cb_pos * cb_pos).sum(dim=-1)  # [K_cb]
        g_list = [float(self.shared_gammas[t].item()) for t in range(m_st)]

        total_flips = 0
        sq_before = 0.0
        sq_after = 0.0
        n_elem = float(M * self.in_features)

        for m0 in range(0, M, row_chunk):
            m1 = min(m0 + row_chunk, M)
            u_c = self.u_lat[m0:m1].to(device=dev, dtype=torch.float32).reshape(-1, d_blk)
            u_q = torch.zeros_like(u_c)
            c_list: list[torch.Tensor] = []
            for t in range(m_st):
                ct = self.codes_s[t, m0:m1].reshape(-1).to(torch.int32)
                c_list.append(ct)
                u_q.add_(F.embedding(ct, cb_256), alpha=g_list[t])

            res = u_c - u_q
            sq_before += float((res * res).sum().item())

            for _ in range(max(1, int(cd_iters))):
                for t in range(m_st):
                    gt = g_list[t]
                    kt = self.stage_max_lines[t]
                    ct_old = c_list[t]
                    old_vec = F.embedding(ct_old, cb_256)
                    res.add_(old_vec, alpha=gt)  # res_without_t = target for stage t

                    cb_t = cb_pos[:kt]
                    cn2_t = c_norm2[:kt]
                    dots = res @ cb_t.T  # [B, kt]
                    scores = (2.0 * gt) * dots.abs() - (gt * gt) * cn2_t.unsqueeze(0)
                    new_id = scores.argmax(dim=-1)
                    best_score = scores.gather(1, new_id.unsqueeze(1)).squeeze(1)

                    old_id = ct_old & 0x7F
                    old_sgn = torch.where((ct_old & 0x80) != 0, -1.0, 1.0)
                    old_dot = (res * cb_pos[old_id]).sum(dim=-1) * old_sgn
                    old_score = (2.0 * gt) * old_dot - (gt * gt) * c_norm2[old_id]

                    improve = best_score > (old_score + float(hysteresis))
                    if bool(improve.any().item()):
                        bd = dots.gather(1, new_id.unsqueeze(1)).squeeze(1)
                        new_neg = (bd < 0).to(torch.int32)
                        cand_c = new_id.to(torch.int32) | (new_neg << 7)
                        ct_new = torch.where(improve, cand_c, ct_old)
                        total_flips += int((ct_new != ct_old).sum().item())
                        c_list[t] = ct_new
                        res.add_(F.embedding(ct_new, cb_256), alpha=-gt)
                    else:
                        res.add_(old_vec, alpha=-gt)

            sq_after += float((res * res).sum().item())
            for t in range(m_st):
                self.codes_s[t, m0:m1] = c_list[t].to(torch.uint8).view(m1 - m0, nb)

        return {
            "flips": float(total_flips),
            "total_codes": float(M * nb * m_st),
            "l2_before": math.sqrt(sq_before / max(n_elem, 1.0)),
            "l2_after": math.sqrt(sq_after / max(n_elem, 1.0)),
        }

    def effective_scales(self, fp8_scales: bool | None = None) -> torch.Tensor:
        use_fp8 = self.fp8_ste if fp8_scales is None else fp8_scales
        sc = self.scales_init.to(torch.float32) * self.scales_mult.to(torch.float32)
        if use_fp8 and self.group_size > 0 and sc.shape[-1] > 1:
            return _fp8_quantize_e4m3(sc)
        return sc

    @torch.no_grad()
    def fold_scales_into_fp8_init(self) -> None:
        sc_final = self.effective_scales(fp8_scales=self.fp8_ste)
        self.scales_init.copy_(sc_final.to(dtype=self.scales_init.dtype))
        self.scales_mult.fill_(1.0)

    def to_packed_linear(self, fp8_scales: bool = True) -> PackedCodeGroupScaleLinear:
        """Convert cleanly back into an exact `PackedCodeGroupScaleLinear` (0.0 dense parity!)."""
        codes_orig = self.codes_s.detach().permute(1, 2, 0).contiguous()
        sc_eff = self.effective_scales(fp8_scales=fp8_scales).detach()
        mod = PackedCodeGroupScaleLinear(
            codes=codes_orig,
            scales_init=sc_eff.to(torch.float16),
            shared_codebook=self.shared_codebook,
            shared_gammas=self.shared_gammas,
            group_size=self.group_size,
            bias=self.bias.detach() if self.bias is not None else None,
            online_rot_fn=self.online_rot_fn,
            fp8_ste=fp8_scales,
            train_codebook=False,
            train_gammas=False,
            bpd_code=self.bpd_code,
            bpd_scale=self.bpd_scale,
        )
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        out: torch.Tensor = _PackedCodeSTELinearFn.apply(
            x_in,
            self.scales_mult,
            self.bias,
            self.shared_codebook,
            self.shared_gammas,
            self,
        )
        if self.lora_active and self.lora_A is not None and self.lora_B is not None:
            a_w = self.lora_A.to(dtype=x_in.dtype)
            b_w = self.lora_B.to(dtype=x_in.dtype)
            delta = F.linear(F.linear(x_in, a_w), b_w) * self.lora_scale
            out = out + delta.to(dtype=out.dtype)
        return out


class _BF16StateAdamW:
    """Memory-lean AdamW: FP32 weights/grads + BF16 (exact FP32-exponent!) moments -> 12 B/param.

    Uses `beta2 = 0.98` (`1 - beta2 = 0.02 >> 0.5 * bf16_ulp`) so second moments adapt cleanly over
    short 10-30 step layer-group segments without BF16 rounding stagnation or FP16 underflow.
    Updates in 8M-element FP32 chunks (<= 32 MiB transient scratch) for zero peak VRAM spikes.
    """

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0
        self.m: list[torch.Tensor] = [torch.zeros_like(p.detach(), dtype=torch.bfloat16) for p in self.params]
        self.v: list[torch.Tensor] = [torch.zeros_like(p.detach(), dtype=torch.bfloat16) for p in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1**self.step_count)
        bc2 = 1.0 - (b2**self.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        chunk_elems = 8 * 1024 * 1024

        for p, m_buf, v_buf in zip(self.params, self.m, self.v, strict=True):
            if p.grad is None:
                continue
            p_flat = p.data.reshape(-1)
            g_flat = p.grad.reshape(-1)
            m_flat = m_buf.reshape(-1)
            v_flat = v_buf.reshape(-1)
            n = int(p_flat.numel())
            for i0 in range(0, n, chunk_elems):
                i1 = min(i0 + chunk_elems, n)
                pf = p_flat[i0:i1]
                gf = g_flat[i0:i1].to(torch.float32)
                mf = m_flat[i0:i1].to(torch.float32)
                vf = v_flat[i0:i1].to(torch.float32)
                mf.mul_(b1).add_(gf, alpha=1.0 - b1)
                vf.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                m_flat[i0:i1].copy_(mf.to(torch.bfloat16))
                v_flat[i0:i1].copy_(vf.to(torch.bfloat16))
                if self.weight_decay > 0.0:
                    pf.mul_(1.0 - self.lr * self.weight_decay)
                denom = vf.sqrt_().mul_(inv_sqrt_bc2).add_(self.eps)
                pf.addcdiv_(mf, denom, value=-step_size)
                del gf, mf, vf, denom


class _FullRankGroupWrapper(nn.Module):
    """Temporary full-rank FP32 normalized-weight wrapper for one active layer group in `group_pv_sd_ldlq`.

    Holds ONLY `self.u_lat` (FP32) as a trainable parameter on GPU (zero duplicate `u_init` GPU copy!),
    freezes exact `sc_eff = src.effective_scales(fp8_scales=src.fp8_ste)` and `bias`, and extracts exact
    FP32 `delta_w = (u_lat - u_q_orig) * sc_eff` to CPU right before `exact_sd_ldlq_absorb_layer`.
    """

    def __init__(self, src: PackedCodeSTELinear) -> None:
        super().__init__()
        self._src_ref: list[PackedCodeSTELinear] = [src]  # Unregistered ref avoids double param/buffer tracking
        self.out_features = src.out_features
        self.in_features = src.in_features
        self.group_size = src.group_size
        self.online_rot_fn = src.online_rot_fn
        with torch.no_grad():
            u0 = _fast_reconstruct_w_norm(
                src.codes_s,
                src.shared_codebook.detach(),
                src.shared_gammas.detach(),
                out_dtype=torch.float32,
            )
            sc_eff = src.effective_scales(fp8_scales=src.fp8_ste).detach().to(torch.float32).contiguous()
        self.u_lat = nn.Parameter(u0)
        self.sc_eff: torch.Tensor
        self.register_buffer("sc_eff", sc_eff)
        self.use_grp = self.group_size > 0 and int(sc_eff.shape[-1]) > 1
        self.n_grp = (self.in_features // self.group_size) if self.use_grp else 1
        self._bias_ref: torch.Tensor | None = src.bias.detach() if src.bias is not None else None

    @property
    def src(self) -> PackedCodeSTELinear:
        return self._src_ref[0]

    @torch.no_grad()
    def extract_delta_w_cpu(self) -> tuple[torch.Tensor, float]:
        """Compute exact FP32 `delta_w = (u_lat - u_q_orig) * sc_eff` on CPU and return `(delta_w, du_rms)`."""
        src = self._src_ref[0]
        u_q = _fast_reconstruct_w_norm(
            src.codes_s,
            src.shared_codebook.detach(),
            src.shared_gammas.detach(),
            out_dtype=torch.float32,
        )
        du = self.u_lat.detach() - u_q
        del u_q
        du_rms = float(du.pow(2).mean().sqrt().item())
        M, K = self.out_features, self.in_features
        if self.use_grp:
            dw = (du.view(M, self.n_grp, self.group_size) * self.sc_eff.unsqueeze(-1)).view(M, K)
        else:
            dw = du * self.sc_eff
        del du
        return dw.cpu(), du_rms

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        work_dtype = x_in.dtype if x_in.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        M, K = self.out_features, self.in_features
        if self.use_grp:
            w_eff = (
                self.u_lat.view(M, self.n_grp, self.group_size) * self.sc_eff.unsqueeze(-1)
            ).view(M, K).to(dtype=work_dtype)
        else:
            w_eff = (self.u_lat * self.sc_eff).to(dtype=work_dtype)
        b_cast = self._bias_ref.to(dtype=work_dtype) if self._bias_ref is not None else None
        return F.linear(x_in.to(dtype=work_dtype), w_eff, b_cast).to(dtype=x.dtype)


# ============================================================================
# Stage 5.2 LDLQ-Anchored Sub-Cell Direct E2E Group STE (`e2e_group_ste`)
# ============================================================================


@torch.no_grad()
def warm_cd_encode_gpu(
    u_target: torch.Tensor,
    codes_s: torch.Tensor,
    cb_pos: torch.Tensor,
    gammas: torch.Tensor,
    stage_max_lines: list[int],
    cd_iters: int = 1,
    hysteresis: float = 1e-5,
    max_blocks_per_chunk: int = 262_144,
) -> int:
    """Fast chunked GPU/CPU vectorized Warm-CD updating `codes_s` in-place to match `u_target [M, K]`.

    Respects per-stage line limits (`stage_max_lines`) and guarantees every accepted flip strictly
    decreases `||u_target - u_q||_2^2` by `> hysteresis`. Peak scratch stays `< 128 MiB` even on 7B.
    """
    m_st, M, nb = codes_s.shape
    d_blk = int(cb_pos.shape[1])
    cb_f = cb_pos.detach().to(device=codes_s.device, dtype=torch.float32)
    cb_256 = _build_signed_cb_256(cb_f)
    c_norm2 = (cb_f * cb_f).sum(dim=-1)
    g_list = [float(gammas[t].item()) for t in range(m_st)]

    row_chunk = max(1, int(max_blocks_per_chunk) // max(nb, 1))
    total_flips = 0
    for m0 in range(0, M, row_chunk):
        m1 = min(m0 + row_chunk, M)
        u_c = u_target[m0:m1].to(device=codes_s.device, dtype=torch.float32).reshape(-1, d_blk)
        c_list = [codes_s[t, m0:m1].reshape(-1).to(torch.int32) for t in range(m_st)]
        u_q = F.embedding(c_list[0], cb_256) * g_list[0]
        for t in range(1, m_st):
            u_q.add_(F.embedding(c_list[t], cb_256), alpha=g_list[t])
        res = u_c - u_q
        del u_q

        for _ in range(max(1, int(cd_iters))):
            for t in range(m_st):
                gt = g_list[t]
                kt = int(stage_max_lines[t])
                ct_old = c_list[t]
                old_vec = F.embedding(ct_old, cb_256)
                res.add_(old_vec, alpha=gt)

                cb_t = cb_f[:kt]
                cn2_t = c_norm2[:kt]
                dots = res @ cb_t.T
                scores = (2.0 * gt) * dots.abs() - (gt * gt) * cn2_t.unsqueeze(0)
                new_id = scores.argmax(dim=-1)
                best_score = scores.gather(1, new_id.unsqueeze(1)).squeeze(1)

                old_id = ct_old & 0x7F
                old_sgn = torch.where((ct_old & 0x80) != 0, -1.0, 1.0)
                old_dot = (res * cb_f[old_id]).sum(dim=-1) * old_sgn
                old_score = (2.0 * gt) * old_dot - (gt * gt) * c_norm2[old_id]

                improve = best_score > (old_score + float(hysteresis))
                if bool(improve.any().item()):
                    bd = dots.gather(1, new_id.unsqueeze(1)).squeeze(1)
                    cand_c = new_id.to(torch.int32) | ((bd < 0).to(torch.int32) << 7)
                    ct_new = torch.where(improve, cand_c, ct_old)
                    total_flips += int((ct_new != ct_old).sum().item())
                    c_list[t] = ct_new
                    res.add_(F.embedding(ct_new, cb_256), alpha=-gt)
                else:
                    res.add_(old_vec, alpha=-gt)

        for t in range(m_st):
            codes_s[t, m0:m1] = c_list[t].to(torch.uint8).view(m1 - m0, nb)
    return total_flips


@torch.no_grad()
def extract_rotated_fp16_weight(
    folded_state_dict: dict[str, torch.Tensor] | None,
    layer_idx: int,
    container_name: str,
    proj_name: str,
    cayley_r1: torch.Tensor | None = None,
    cayley_r2: torch.Tensor | None = None,
    head_dim: int = 128,
) -> torch.Tensor | None:
    """Extract on-demand QuaRot + Cayley-R1/R2 rotated FP32 weight without duplicating a 15 GiB model.

    Matches `streaming_7b.fold_cayley_rotations` to exact FP64 precision (`< 1e-6`).
    """
    if folded_state_dict is None:
        return None
    w_raw: torch.Tensor | None = None
    for prefix in ("model.layers", "layers", "transformer.h"):
        key = f"{prefix}.{layer_idx}.{container_name}.{proj_name}.weight"
        if key in folded_state_dict:
            w_raw = folded_state_dict[key]
            break
    if w_raw is None:
        return None

    w64 = w_raw.detach().to(device="cpu", dtype=torch.float64)
    if cayley_r1 is not None:
        r1_f64 = cayley_r1.detach().to(device="cpu", dtype=torch.float64)
        if proj_name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
            w64 = w64 @ r1_f64
        elif proj_name in ("o_proj", "down_proj"):
            w64 = r1_f64.T @ w64

    if cayley_r2 is not None and proj_name in ("v_proj", "o_proj"):
        r2_l = cayley_r2[layer_idx].detach().to(device="cpu", dtype=torch.float64)
        dh = int(r2_l.shape[0]) if r2_l.ndim == 2 else int(head_dim)
        if proj_name == "v_proj" and int(w64.shape[0]) % dh == 0:
            n_kv = int(w64.shape[0]) // dh
            d_in = int(w64.shape[1])
            w64 = torch.matmul(r2_l.T.unsqueeze(0), w64.view(n_kv, dh, d_in)).reshape(n_kv * dh, d_in)
        elif proj_name == "o_proj" and int(w64.shape[1]) % dh == 0:
            d_out = int(w64.shape[0])
            n_q = int(w64.shape[1]) // dh
            w64 = torch.matmul(w64.view(d_out, n_q, dh), r2_l).reshape(d_out, n_q * dh)

    return w64.to(dtype=torch.float32).contiguous()


@torch.no_grad()
def compute_ldlq_anchored_u_init(
    w_fp16_rot: torch.Tensor | None,
    src: PackedCodeSTELinear,
    alpha: float = 0.9,
    cd_iters: int = 2,
) -> torch.Tensor:
    """Initialize normalized `u_lat = u_ldlq + alpha * (u_fp16 - u_cd(u_fp16))` in exact unit-scale space.

    Starts inside Stage 5.1's exact LDLQ Voronoi cell (preserving cross-column Hessian cancellation
    at step 0 with zero jump!) while restoring the exact FP16 sub-cell distance to Voronoi boundaries
    so stable E2E KL STE updates smoothly flip error-critical blocks across boundaries.
    """
    dev = src.codes_s.device
    cb = src.shared_codebook.detach().to(device=dev, dtype=torch.float32)
    gm = src.shared_gammas.detach().to(device=dev, dtype=torch.float32)
    u_ldlq = _fast_reconstruct_w_norm(src.codes_s, cb, gm, out_dtype=torch.float32)
    if w_fp16_rot is None or alpha <= 0.0:
        return u_ldlq.contiguous()

    sc = src.effective_scales(fp8_scales=src.fp8_ste).detach().to(device=dev, dtype=torch.float32)
    sc_safe = sc.clamp_min(1e-7)
    w_f = w_fp16_rot.detach().to(device=dev, dtype=torch.float32)
    M, K = src.out_features, src.in_features
    use_grp = src.group_size > 0 and int(sc.shape[-1]) > 1
    if use_grp:
        n_grp = K // src.group_size
        u_f = (w_f.view(M, n_grp, src.group_size) / sc_safe.unsqueeze(-1)).view(M, K)
    else:
        u_f = w_f / sc_safe
    del w_f

    codes_cd = src.codes_s.clone()
    warm_cd_encode_gpu(u_f, codes_cd, cb, gm, src.stage_max_lines, cd_iters=cd_iters, hysteresis=1e-5)
    u_cd = _fast_reconstruct_w_norm(codes_cd, cb, gm, out_dtype=torch.float32)
    del codes_cd
    u_init = u_ldlq.clone().add_(u_f.sub_(u_cd), alpha=float(alpha)).clamp_(-6.0, 6.0)
    del u_f, u_cd
    # Voronoi-safe pullback: ensure step-0 `warm_cd_encode_gpu(u_init)` stays inside exact Stage 5.1 cell (0 step-0 jump!)
    c_chk = src.codes_s.clone()
    warm_cd_encode_gpu(u_init, c_chk, cb, gm, src.stage_max_lines, cd_iters=1, hysteresis=1e-5)
    mismatch = (c_chk != src.codes_s).any(dim=0)
    if mismatch.any():
        mask = mismatch.unsqueeze(-1).expand(-1, -1, src.d_block).reshape(M, K)
        u_init = torch.where(mask, u_ldlq + 0.5 * (u_init - u_ldlq), u_init)
    del c_chk, u_ldlq
    return u_init.contiguous()


class _GroupE2ESTELinearFn(torch.autograd.Function):
    """Exact zero-weight-cache custom autograd for unit-scale `u_lat` STE + FP8-STE group scales.

    Forward value: `y = x @ (u_q * sc_fp8)^T + b` (exact discrete packed weight!).
    Exact STE gradients:
      - `grad_x = go @ (u_q * sc_fp8)`
      - `grad_u_lat = (go^T @ x) * sc_fp8` (exact unit-scale STE!)
      - `grad_scales_mult = sum_group((go^T @ x) * u_q) * scales_init`
      - `grad_bias = sum_tokens(go)`
    Saves ZERO `[M, K]` weight tensors across layers (`~1 GiB` lower peak VRAM & ~30% faster).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        u_lat: torch.Tensor,
        scales_mult: torch.Tensor,
        bias: torch.Tensor | None,
        module_ref: _GroupE2ESTELinear,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_raw = module_ref.scales_init.to(torch.float32) * scales_mult.to(torch.float32)
        use_grp = module_ref.group_size > 0 and int(sc_raw.shape[-1]) > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (module_ref.fp8_ste and use_grp) else sc_raw

        u_q = _fast_reconstruct_w_norm(
            module_ref.codes_s,
            module_ref.shared_codebook.detach(),
            module_ref.shared_gammas.detach(),
            out_dtype=work_dtype,
        )
        M, K = u_q.shape
        sc_w = sc_eff.to(dtype=work_dtype)
        if use_grp:
            n_grp = K // module_ref.group_size
            w_eff = (u_q.view(M, n_grp, module_ref.group_size) * sc_w.unsqueeze(-1)).view(M, K)
        else:
            w_eff = u_q * sc_w
        del u_q

        b_cast = bias.to(dtype=work_dtype) if bias is not None else None
        out = F.linear(x.to(dtype=work_dtype), w_eff, b_cast)
        del w_eff

        ctx.save_for_backward(
            x,
            scales_mult,
            bias if bias is not None else torch.empty(0, device=x.device),
        )
        ctx.has_bias = bias is not None
        ctx.module_ref = module_ref
        return out.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        x, scales_mult, bias_saved = ctx.saved_tensors
        has_bias: bool = ctx.has_bias
        mod: _GroupE2ESTELinear = ctx.module_ref

        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_init_f32 = mod.scales_init.to(torch.float32)
        sc_raw = sc_init_f32 * scales_mult.to(torch.float32)
        use_grp = mod.group_size > 0 and int(sc_raw.shape[-1]) > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (mod.fp8_ste and use_grp) else sc_raw
        sc_w = sc_eff.to(dtype=work_dtype)

        u_q = _fast_reconstruct_w_norm(
            mod.codes_s,
            mod.shared_codebook.detach(),
            mod.shared_gammas.detach(),
            out_dtype=work_dtype,
        )
        M, K = u_q.shape
        if use_grp:
            n_grp = K // mod.group_size
            w_eff = (u_q.view(M, n_grp, mod.group_size) * sc_w.unsqueeze(-1)).view(M, K)
        else:
            n_grp = 1
            w_eff = u_q * sc_w

        go_w = grad_out.to(dtype=work_dtype)
        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.matmul(go_w, w_eff).to(dtype=orig_dtype)
        del w_eff

        go_2d = go_w.reshape(-1, M)
        x_2d = x.to(dtype=work_dtype).reshape(-1, K)

        grad_bias: torch.Tensor | None = None
        if has_bias and ctx.needs_input_grad[3]:
            grad_bias = go_2d.to(torch.float32).sum(dim=0).to(dtype=bias_saved.dtype)

        want_u = bool(ctx.needs_input_grad[1])
        want_scales = bool(ctx.needs_input_grad[2])
        grad_u_lat: torch.Tensor | None = None
        grad_scales_mult: torch.Tensor | None = None

        if want_u or want_scales:
            grad_w = torch.matmul(go_2d.T, x_2d)  # [M, K] work_dtype
            if want_scales:
                if use_grp:
                    prod_sum = (grad_w * u_q).view(M, n_grp, mod.group_size).sum(dim=-1, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)
                else:
                    prod_sum = (grad_w * u_q).sum(dim=-1, keepdim=True, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)
            del u_q
            if want_u:
                if use_grp:
                    grad_u_lat = (
                        grad_w.view(M, n_grp, mod.group_size) * sc_w.unsqueeze(-1)
                    ).view(M, K).to(torch.float32)
                else:
                    grad_u_lat = (grad_w * sc_w).to(torch.float32)
            del grad_w
        else:
            del u_q

        return grad_x, grad_u_lat, grad_scales_mult, grad_bias, None


class _GroupE2ESTELinear(nn.Module):
    """Temporary LDLQ-Anchored Sub-Cell Direct E2E STE wrapper for one active layer group.

    Holds FP32 `u_lat` + live GPU Warm-CD `codes_s` + FP8-STE `scales_mult` + optional `bias`
    strictly for the active group (`<= 2` layers on 7B, `<= 6` layers on 3B), then commits exact
    discrete `codes_s` & FP8-folded scales cleanly back into its underlying `PackedCodeSTELinear`.
    """

    def __init__(
        self,
        src: PackedCodeSTELinear,
        u_init: torch.Tensor,
        fp8_ste: bool = True,
    ) -> None:
        super().__init__()
        self._src_ref: list[PackedCodeSTELinear] = [src]
        self.out_features = src.out_features
        self.in_features = src.in_features
        self.n_blocks = src.n_blocks
        self.m_stages = src.m_stages
        self.d_block = src.d_block
        self.group_size = src.group_size
        self.fp8_ste = bool(fp8_ste)
        self.online_rot_fn = src.online_rot_fn
        self.stage_max_lines = list(src.stage_max_lines)

        dev = src.codes_s.device
        self.codes_s: torch.Tensor
        self.scales_init: torch.Tensor
        self.register_buffer("codes_s", src.codes_s.detach().clone())
        sc_eff_init = src.effective_scales(fp8_scales=self.fp8_ste).detach().to(device=dev, dtype=torch.float32)
        self.register_buffer("scales_init", sc_eff_init.contiguous())
        self.scales_mult = nn.Parameter(torch.ones_like(sc_eff_init, dtype=torch.float32))
        self.shared_codebook = src.shared_codebook
        self.shared_gammas = src.shared_gammas
        self.bias: nn.Parameter | None = (
            nn.Parameter(src.bias.detach().to(device=dev, dtype=torch.float32).clone())
            if src.bias is not None
            else None
        )
        self.u_lat = nn.Parameter(u_init.detach().to(device=dev, dtype=torch.float32).contiguous())

    @property
    def src(self) -> PackedCodeSTELinear:
        return self._src_ref[0]

    @torch.no_grad()
    def sync_codes(self, cd_iters: int = 1, hysteresis: float = 1e-5) -> int:
        return warm_cd_encode_gpu(
            self.u_lat.detach(),
            self.codes_s,
            self.shared_codebook.detach(),
            self.shared_gammas.detach(),
            self.stage_max_lines,
            cd_iters=cd_iters,
            hysteresis=hysteresis,
        )

    @torch.no_grad()
    def commit_to_src(self) -> PackedCodeSTELinear:
        """Write final discrete `codes_s`, FP8-folded scales, and `bias` cleanly back into `src`."""
        src = self._src_ref[0]
        src.codes_s.copy_(self.codes_s)
        sc_raw = self.scales_init.to(torch.float32) * self.scales_mult.detach().to(torch.float32)
        use_grp = self.group_size > 0 and int(sc_raw.shape[-1]) > 1
        sc_final = _fp8_quantize_e4m3(sc_raw) if (self.fp8_ste and use_grp) else sc_raw
        src.scales_init.copy_(sc_final.to(dtype=src.scales_init.dtype))
        src.scales_mult.fill_(1.0)
        if src.bias is not None and self.bias is not None:
            src.bias.data.copy_(self.bias.detach().to(dtype=src.bias.dtype))
        return src

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        out: torch.Tensor = _GroupE2ESTELinearFn.apply(
            x_in,
            self.u_lat,
            self.scales_mult,
            self.bias,
            self,
        )
        return out


# ============================================================================
# Stage 5.2 Exact Fixed-Scale Sigma-Delta Block-LDLQ (`SD-LDLQ`) & Cholesky
# ============================================================================


@torch.no_grad()
def _cholesky_lower_reg_normalized(
    H: torch.Tensor,
    damp: float = 2e-2,
) -> torch.Tensor:
    """Compute scale-normalized regularized lower Cholesky `L` (`L @ L.T = H / mean_diag + damp * I`).

    Normalizing `H` by `mean_diag` leaves `L_inv @ L_off` 100% mathematically invariant while keeping
    entries `O(1)` so optional FP16 disk storage never overflows or underflows!
    """
    d = int(H.shape[0])
    dev = H.device
    Hf = 0.5 * (H.to(torch.float32) + H.to(torch.float32).T)
    diag0 = Hf.diagonal().clone()
    mean_diag = float(diag0.mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 1e-12:
        mean_diag = 1.0
    Hf.div_(mean_diag)
    diag_n = Hf.diagonal().clone()

    cur_d = max(float(damp), 1e-4)
    for _ in range(8):
        Hf.diagonal().copy_(diag_n + cur_d)
        L, info = torch.linalg.cholesky_ex(Hf)
        if int(info.item()) == 0:
            return L
        cur_d *= 4.0

    # Last-resort eigendecomposition fallback (always succeeds on symmetric matrices)
    Hf.diagonal().copy_(diag_n)
    evals, evecs = torch.linalg.eigh(Hf)
    evals = evals.clamp_min(1e-3)
    H_psd = (evecs * evals.unsqueeze(0)) @ evecs.T
    L, info = torch.linalg.cholesky_ex(0.5 * (H_psd + H_psd.T))
    if int(info.item()) == 0:
        return L
    return torch.eye(d, device=dev, dtype=torch.float32)


@torch.no_grad()
def _invert_lower_diag_blocks(L_chol: torch.Tensor, d_block: int) -> torch.Tensor:
    """Batched exact FP32 inverse of every `[d_block, d_block]` diagonal block of lower-triangular `L_chol`."""
    K = int(L_chol.shape[0])
    nb = K // d_block
    dev = L_chol.device
    ar = torch.arange(nb, device=dev)
    L_diag = L_chol.view(nb, d_block, nb, d_block)[ar, :, ar, :].to(torch.float32).contiguous()  # [nb, d, d]
    eye = torch.eye(d_block, device=dev, dtype=torch.float32).unsqueeze(0).expand(nb, -1, -1)
    return torch.linalg.solve_triangular(L_diag, eye, upper=False).contiguous()


@torch.no_grad()
def exact_sd_ldlq_absorb_layer(
    mod: PackedCodeSTELinear,
    L_chol: torch.Tensor,
    L_inv_all: torch.Tensor | None = None,
    delta_w: torch.Tensor | None = None,
    alpha: float = 1.75,
    cd_iters: int = 2,
    hysteresis: float = 1e-6,
    commit: bool = True,
) -> dict[str, Any]:
    """Branchless zero-sync exact `d_block` Fixed-Scale Sigma-Delta `Block-LDLQ` absorption.

    Holds `sc_eff = mod.effective_scales(fp8_scales=mod.fp8_ste)` strictly FIXED and solves the exact
    Hessian-weighted right-to-left Block-LDLQ objective for `W_tgt = W_q_orig + alpha * delta_w`:
        min_{codes} ||(W_q(codes, sc_eff) - W_tgt) @ L_chol||_F^2

    Exact mathematical guarantees:
      - At `alpha == 0.0` (or `delta_w == 0`): strictly `0` code flips and `0.0` weight change!
      - Respects `mod.stage_max_lines` and keeps `mod.shared_codebook` strictly read-only (`0.0` K4 drift!).
      - Zero GPU-CPU `.item()` syncs inside the `n_blocks` loop; contiguous `L_chol[s:e, :s]` `addmm_`!
      - Accepts FP16 `L_chol` paired with exact FP32 `L_inv_all` for `< 0.7 GiB` 7B `down_proj` footprint!
    """
    dev = mod.codes_s.device
    M = mod.out_features
    K = mod.in_features
    d_blk = mod.d_block
    nb = mod.n_blocks
    m_st = mod.m_stages

    L_dev = L_chol.to(device=dev, dtype=torch.float32, non_blocking=True)
    if L_inv_all is None:
        L_inv_dev = _invert_lower_diag_blocks(L_dev, d_blk)
    else:
        L_inv_dev = L_inv_all.to(device=dev, dtype=torch.float32, non_blocking=True)

    sc_eff = mod.effective_scales(fp8_scales=mod.fp8_ste).detach().to(device=dev, dtype=torch.float32)
    use_grp = mod.group_size > 0 and sc_eff.shape[-1] > 1
    n_grp = (K // mod.group_size) if use_grp else 1
    blocks_per_grp = (mod.group_size // d_blk) if use_grp else nb

    cb_pos = mod.shared_codebook.detach().to(device=dev, dtype=torch.float32)  # [K_cb, d_blk]
    cb_256 = _build_signed_cb_256(cb_pos)  # [256, d_blk]
    c_norm2 = (cb_pos * cb_pos).sum(dim=-1)  # [K_cb]
    c_norm2_256 = torch.zeros((256,), device=dev, dtype=torch.float32)
    k_cb = int(cb_pos.shape[0])
    c_norm2_256[:k_cb] = c_norm2
    c_norm2_256[128 : 128 + k_cb] = c_norm2

    g_list = [float(mod.shared_gammas[t].item()) for t in range(m_st)]
    stage_limits = list(mod.stage_max_lines)
    cb_256_g = [cb_256 * gt for gt in g_list]
    cb_t_list = [cb_pos[:kt].T.contiguous() for kt in stage_limits]
    g2_cn2_list = [((gt * gt) * c_norm2[:kt]).unsqueeze(0) for gt, kt in zip(g_list, stage_limits, strict=True)]
    g2_cn2_256 = [(gt * gt) * c_norm2_256 for gt in g_list]

    # Exact current discrete weight W_q_orig in FP32
    old_codes = mod.codes_s.detach()
    u_q_orig = _fast_reconstruct_w_norm(old_codes, cb_pos, mod.shared_gammas.detach(), out_dtype=torch.float32)
    if use_grp:
        W_tgt = (u_q_orig.view(M, n_grp, mod.group_size) * sc_eff.unsqueeze(-1)).reshape(M, K)
    else:
        W_tgt = u_q_orig * sc_eff
    del u_q_orig

    if float(alpha) != 0.0:
        dw = mod.rslora_delta_w() if delta_w is None else delta_w.detach().to(device=dev, dtype=torch.float32)
        W_tgt.add_(dw, alpha=float(alpha))
        del dw

    inv_sc_eff = sc_eff.clamp_min(1e-12).reciprocal()
    R_acc = torch.zeros((M, K), device=dev, dtype=torch.float32)
    new_codes = old_codes.clone()
    n_cd = max(1, int(cd_iters))
    hyst = float(hysteresis)

    for b in range(nb - 1, -1, -1):
        s = b * d_blk
        e = s + d_blk
        w_t = W_tgt[:, s:e]
        if b < nb - 1:
            target_b = w_t - torch.matmul(R_acc[:, s:e], L_inv_dev[b])
        else:
            target_b = w_t

        if use_grp:
            gi = b // blocks_per_grp
            sc_b = sc_eff[:, gi : gi + 1]
            inv_sc_b = inv_sc_eff[:, gi : gi + 1]
        else:
            sc_b = sc_eff
            inv_sc_b = inv_sc_eff
        u_tgt = target_b * inv_sc_b  # [M, d_blk]

        c_cur: list[torch.Tensor] = []
        u_q = torch.zeros_like(u_tgt)
        for t in range(m_st):
            ct = old_codes[t, :, b].to(torch.int32)
            c_cur.append(ct)
            u_q.add_(F.embedding(ct, cb_256_g[t]))

        res = u_tgt - u_q
        for _ in range(n_cd):
            for t in range(m_st):
                gt = g_list[t]
                ct_old = c_cur[t]
                old_vec_g = F.embedding(ct_old, cb_256_g[t])
                res.add_(old_vec_g)

                dots = torch.matmul(res, cb_t_list[t])  # [M, kt]
                scores = (2.0 * abs(gt)) * dots.abs() - g2_cn2_list[t]
                best_score, new_id = scores.max(dim=-1)

                old_score = 2.0 * (res * old_vec_g).sum(dim=-1) - g2_cn2_256[t][ct_old]
                improve = best_score > (old_score + hyst)

                bd = dots.gather(1, new_id.unsqueeze(1)).squeeze(1)
                want_neg = (bd < 0) if gt >= 0.0 else (bd > 0)
                cand_c = new_id.to(torch.int32) | (want_neg.to(torch.int32) << 7)
                ct_new = torch.where(improve, cand_c, ct_old)
                c_cur[t] = ct_new
                res.sub_(F.embedding(ct_new, cb_256_g[t]))

        u_q_new = F.embedding(c_cur[0], cb_256_g[0])
        for t in range(1, m_st):
            u_q_new.add_(F.embedding(c_cur[t], cb_256_g[t]))
        Q_b = u_q_new * sc_b

        for t in range(m_st):
            new_codes[t, :, b] = c_cur[t].to(torch.uint8)

        if s > 0:
            R_acc[:, :s].addmm_(Q_b - w_t, L_dev[s:e, :s])

    flips = int((new_codes != old_codes).sum().item())
    if commit:
        mod.codes_s.copy_(new_codes)

    del R_acc, W_tgt, new_codes, L_dev, L_inv_dev
    return {
        "flips": flips,
        "total_codes": M * nb * m_st,
    }


@torch.no_grad()
def collect_cholesky_factors(
    q_model: nn.Module,
    cal_input_ids: torch.Tensor,
    device: torch.device,
    damp: float = 2e-2,
    batch_size: int = 4,
    disk_cache_dir: Path | None = None,
    store_fp16_above_k: int = 4096,
    start_layer: int = 0,
) -> dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Collect exact layer-by-layer live input activation Cholesky factors `(L_chol, L_inv_all)`.

    Captures the 4 distinct input activation subspaces per decoder layer:
      - `"qkv"` (`q_proj`, `k_proj`, `v_proj`)
      - `"o"` (`o_proj`)
      - `"mlp"` (`gate_proj`, `up_proj`)
      - `"down"` (`down_proj`, AFTER `down_proj.online_rot_fn` so `H_down` is in exact rotated space!)

    When `disk_cache_dir` is provided, writes 1 file per layer (`layer_XXX.pt`) and frees each
    layer's `L_chol` immediately, keeping host DDR5 `< 1.0 GiB` and peak VRAM `<= 7.5 GiB` on 7B!
    When `start_layer > 0`, still propagates activations through layers `0..start_layer-1` but only
    accumulates/factorizes Cholesky factors for `l_idx >= start_layer` (2x faster mid-run refresh!).
    """
    was_train = q_model.training
    nn.Module.train(q_model, False)
    if disk_cache_dir is not None:
        disk_cache_dir.mkdir(parents=True, exist_ok=True)

    inner: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    embed, layers, _, _ = _get_transformer_parts(q_model)
    n_seqs, seq_len = int(cal_input_ids.shape[0]), int(cal_input_ids.shape[1])
    d_model = int(embed.weight.shape[1])
    act_dtype = embed.weight.dtype

    # Embed calibration tokens into a tiny CPU activation buffer (`16 x 512 x 3584` BF16 = 56 MiB!)
    h_buf = torch.empty((n_seqs, seq_len, d_model), dtype=act_dtype, device="cpu")
    bs_eff = max(1, min(int(batch_size), n_seqs))
    for s0 in range(0, n_seqs, bs_eff):
        s1 = min(s0 + bs_eff, n_seqs)
        inp_b = cal_input_ids[s0:s1].to(device=device, dtype=torch.long)
        h_buf[s0:s1] = embed(inp_b).to(dtype=act_dtype).cpu()
        del inp_b

    fa_full, layer_types = _prepare_layer_forward_args(inner, h_buf[:bs_eff].to(device))
    result: dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    for l_idx, layer in enumerate(layers):
        if l_idx < start_layer:
            for s0 in range(0, n_seqs, bs_eff):
                s1 = min(s0 + bs_eff, n_seqs)
                hb = h_buf[s0:s1].to(device=device, dtype=act_dtype)
                fa_b = fa_full if (s1 - s0) == bs_eff else _prepare_layer_forward_args(inner, hb)[0]
                out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
                h_buf[s0:s1] = out_b.to(dtype=act_dtype).cpu()
                del hb, out_b
            continue

        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        hook_targets: list[tuple[str, Any]] = []
        if attn is not None:
            if getattr(attn, "q_proj", None) is not None:
                hook_targets.append(("qkv", attn.q_proj))
            if getattr(attn, "o_proj", None) is not None:
                hook_targets.append(("o", attn.o_proj))
        if mlp is not None:
            if getattr(mlp, "gate_proj", None) is not None:
                hook_targets.append(("mlp", mlp.gate_proj))
            if getattr(mlp, "down_proj", None) is not None:
                hook_targets.append(("down", mlp.down_proj))

        h_acc: dict[str, torch.Tensor] = {}
        d_blk_map: dict[str, int] = {}
        handles: list[Any] = []

        for key, mod in hook_targets:
            k_in = int(getattr(mod, "in_features", d_model))
            d_blk_map[key] = int(getattr(mod, "d_block", 8))
            h_acc[key] = torch.zeros((k_in, k_in), device=device, dtype=torch.float32)

            def _make_hook(k_name: str, m_ref: Any) -> Callable[..., None]:
                def _pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
                    x_t: torch.Tensor = inputs[0].detach()
                    rot_fn = getattr(m_ref, "online_rot_fn", None)
                    if rot_fn is not None:
                        x_t = rot_fn(x_t)
                    x_2d = x_t.reshape(-1, int(x_t.shape[-1])).to(torch.float32)
                    h_acc[k_name].addmm_(x_2d.T, x_2d)

                return _pre_hook

            handles.append(mod.register_forward_pre_hook(_make_hook(key, mod)))

        try:
            for s0 in range(0, n_seqs, bs_eff):
                s1 = min(s0 + bs_eff, n_seqs)
                hb = h_buf[s0:s1].to(device=device, dtype=act_dtype)
                fa_b = fa_full if (s1 - s0) == bs_eff else _prepare_layer_forward_args(inner, hb)[0]
                out_b = _call_decoder_layer(layer, l_idx, hb, fa_b, layer_types)
                h_buf[s0:s1] = out_b.to(dtype=act_dtype).cpu()
                del hb, out_b
        finally:
            for h in handles:
                h.remove()

        # Factorize each H immediately on GPU, invert diagonal blocks in FP32, then offload!
        layer_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in list(h_acc.keys()):
            H_g = h_acc.pop(key)
            K_g = int(H_g.shape[0])
            L_f32 = _cholesky_lower_reg_normalized(H_g, damp=damp)
            del H_g
            L_inv = _invert_lower_diag_blocks(L_f32, d_blk_map[key]).cpu()
            if store_fp16_above_k > 0 and K_g >= store_fp16_above_k:
                L_store = L_f32.to(torch.float16).cpu()
            else:
                L_store = L_f32.cpu()
            del L_f32
            layer_factors[key] = (L_store, L_inv)

        if disk_cache_dir is not None:
            l_path = disk_cache_dir / f"layer_{l_idx:03d}.pt"
            torch.save(layer_factors, l_path)
            del layer_factors
            result[l_idx] = l_path
        else:
            result[l_idx] = layer_factors

        if device.type == "cuda":
            torch.cuda.empty_cache()

    del h_buf, fa_full
    if device.type == "cuda":
        torch.cuda.empty_cache()
    nn.Module.train(q_model, was_train)
    return result


@dataclass
class PackedQATConfig:
    """Hyperparameters for Stage 5.2 Multi-Million-Token Packed QAT (`e2e_group_ste`, `group_pv_sd_ldlq`, `pv_sd_ldlq`, `adafactor_ste`)."""

    total_tokens: int = 2_621_440
    microbatch_size: int = 4
    grad_accum: int = 2
    seq_len: int = 512
    qat_mode: str = "e2e_group_ste"  # "e2e_group_ste" | "group_pv_sd_ldlq" | "pv_sd_ldlq" | "adafactor_ste"
    # Continuous P-step LRs (scales_mult, RMSNorm+biases, shared codebook, shared gammas)
    lr_scales: float = 2.0e-3
    lr_norms: float = 5.0e-4
    lr_codebook: float = 1.0e-3
    lr_gammas: float = 1.5e-3
    # LDLQ-Anchored Sub-Cell Direct E2E Group STE (`e2e_group_ste`) hyperparameters
    e2e_ste_lr_u: float = 3.5e-3
    e2e_ste_alpha: float = 0.9
    e2e_ste_group_steps: int = 0  # 0 = auto-allocate ~82% of total_steps evenly across layer groups
    e2e_ste_warmup_p_steps: int = 0  # Optional Phase-0 warm P-polish (e.g. 64 for fresh PTQ Run D)
    e2e_ste_suffix_lr_ratio: float = 0.5
    e2e_ste_sync_every: int = 1
    e2e_ste_hysteresis: float = 1e-5
    # Progressive Layer-Group Full-Rank -> Exact Fixed-Scale SD-LDLQ (`group_pv_sd_ldlq`) hyperparameters
    pv_group_layers: int = 6
    lr_group_u: float = 1.3e-3
    group_sd_alpha: float = 1.0
    group_sd_alpha_fallback: float = 0.70
    group_steps_per_group: int = 0  # 0 = auto-allocate evenly from total_steps
    # Alternating rsLoRA PV-QAT (`pv_sd_ldlq`) hyperparameters
    lora_rank: int = 128
    lr_lora: float = 5.5e-4
    pv_n_v_rounds: int = 3
    sd_alpha: float = 1.75
    sd_alpha_fallback: float = 1.15
    sd_cd_iters: int = 1
    sd_hysteresis: float = 1e-6
    hessian_seqs: int = 16
    hessian_damp: float = 2e-2
    hessian_cache_dir: str | None = None
    # Legacy Adafactor STE latent hyperparameters (used only when qat_mode == "adafactor_ste")
    lr_latent: float = 2.0e-3
    enable_latent_ste: bool = True
    latent_on_gpu: bool = False
    reassign_every: int = 32
    cd_iters: int = 1
    cd_hysteresis: float = 1e-4
    fp8_ste_frac: float = 0.75
    fp8_snap_frac: float = 0.88
    latent_proximal_wd: float = 0.02
    adafactor_beta2: float = 0.98
    adafactor_clip_rms: float = 1.0
    # Shared distillation / regularization / eval settings
    kl_weight: float = 1.0
    ce_weight: float = 0.05
    train_codebook: bool = True
    train_gammas: bool = True
    scale_anchor_wd: float = 0.01
    max_grad_norm: float = 1.0
    lm_head_chunk_tokens: int = 256
    val_every: int = 32
    val_max_seqs: int = 32
    stage_max_lines: list[int] | None = None
    heartbeat_sec: float = 600.0
    resume_ckpt_path: str | None = None
    cpu_embed_tokens: bool = False

    @property
    def tokens_per_step(self) -> int:
        return self.microbatch_size * self.grad_accum * self.seq_len

    @property
    def total_steps(self) -> int:
        return max(1, int(round(self.total_tokens / max(self.tokens_per_step, 1))))


def _infer_stage_max_lines(q_model: nn.Module, default_k: int, m_stages: int) -> list[int]:
    cb_name = str(getattr(q_model, "_lattice_codebook_name", ""))
    if "2.75b" in cb_name and m_stages == 3:
        return [min(128, default_k), min(128, default_k), min(32, default_k)]
    return [default_k] * m_stages


_CONTAINER_PROJS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp", ("gate_proj", "up_proj", "down_proj")),
)


def prune_misplaced_packed_attrs(q_model: nn.Module) -> int:
    """Remove ghost cross-container attributes (e.g. `self_attn.gate_proj`) attached by `load_packed_checkpoint`."""
    layers = get_decoder_layers(q_model)
    removed = 0
    for layer in layers:
        for cname, valid_projs in _CONTAINER_PROJS:
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                if pname not in valid_projs and hasattr(cont, pname):
                    delattr(cont, pname)
                    removed += 1
    return removed


def wrap_packed_model_for_qat(
    q_model: nn.Module,
    cfg: PackedQATConfig,
) -> list[PackedCodeSTELinear]:
    """Replace all `PackedCodeGroupScaleLinear` modules with fast `PackedCodeSTELinear` QAT modules."""
    prune_misplaced_packed_attrs(q_model)
    layers = get_decoder_layers(q_model)
    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)
    k_cb = int(shared_cb.shape[0]) if shared_cb is not None else 128
    m_st = int(shared_gm.shape[0]) if shared_gm is not None else 2
    stage_limits = cfg.stage_max_lines or _infer_stage_max_lines(q_model, k_cb, m_st)

    use_latent = bool(cfg.enable_latent_ste and cfg.qat_mode == "adafactor_ste")
    wrapped: list[PackedCodeSTELinear] = []
    for l_idx, layer in enumerate(layers):
        for cname, pnames in _CONTAINER_PROJS:
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in pnames:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    ste_mod = PackedCodeSTELinear(
                        src=mod,
                        enable_latent=use_latent,
                        latent_on_gpu=cfg.latent_on_gpu,
                        stage_max_lines=stage_limits,
                        adafactor_beta2=cfg.adafactor_beta2,
                        adafactor_clip_rms=cfg.adafactor_clip_rms,
                        latent_proximal_wd=cfg.latent_proximal_wd,
                        layer_key=f"layers.{l_idx}.{pname}",
                    )
                    ste_mod.train_codebook = cfg.train_codebook
                    ste_mod.train_gammas = cfg.train_gammas
                    setattr(cont, pname, ste_mod)
                    wrapped.append(ste_mod)
                    del mod
    return wrapped


def unwrap_qat_to_packed_model(q_model: nn.Module, fp8_scales: bool = True) -> list[PackedCodeGroupScaleLinear]:
    """Restore every `PackedCodeSTELinear` back to an exact `PackedCodeGroupScaleLinear` (0.0 parity!)."""
    layers = get_decoder_layers(q_model)
    restored: list[PackedCodeGroupScaleLinear] = []
    for layer in layers:
        for cname, pnames in _CONTAINER_PROJS:
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in pnames:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeSTELinear):
                    mod.detach_rslora()
                    mod.free_latent()
                    packed = mod.to_packed_linear(fp8_scales=fp8_scales)
                    setattr(cont, pname, packed)
                    restored.append(packed)
                    del mod
    return restored


def _chunked_lm_head_loss_and_backward(
    q_model: nn.Module,
    input_ids: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    tail_logprob: torch.Tensor,
    kl_weight: float,
    ce_weight: float,
    grad_scale: float,
    chunk_tokens: int = 256,
    do_backward: bool = True,
) -> tuple[float, float, float]:
    """Exact chunked `lm_head` sparse-KL + CE loss (peak < 0.30 GiB even at B*S = 4096 tokens!)."""
    inner: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    lm_head: Any = getattr(q_model, "lm_head", None)
    use_inner = inner is not None and lm_head is not None and (type(inner).forward is not nn.Module.forward)

    if not use_inner:
        logits_all = q_model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
        kl_t = sparse_topk_tail_kl(logits_all, topk_ids, topk_logprobs, tail_logprob)
        ce_t = F.cross_entropy(logits_all.to(torch.float32).reshape(-1, logits_all.shape[-1]), input_ids[:, 1:].reshape(-1))
        loss_t = kl_weight * kl_t + ce_weight * ce_t
        if do_backward:
            (loss_t * grad_scale).backward()
        return float(loss_t.item()), float(kl_t.item()), float(ce_t.item())

    embed_mod: Any = getattr(inner, "embed_tokens", None) if inner is not None else None
    if embed_mod is not None and getattr(embed_mod, "weight", None) is not None and embed_mod.weight.device.type == "cpu" and input_ids.device.type != "cpu":
        with torch.no_grad():
            inputs_embeds = embed_mod(input_ids.detach().to("cpu")).to(device=input_ids.device)
        out_inner = inner(inputs_embeds=inputs_embeds, use_cache=False)
    else:
        out_inner = inner(input_ids=input_ids, use_cache=False)
    h_full = out_inner.last_hidden_state if hasattr(out_inner, "last_hidden_state") else out_inner[0]
    h_pred = h_full[:, :-1, :].reshape(-1, int(h_full.shape[-1]))
    n_tok = int(h_pred.shape[0])
    y_tgt = input_ids[:, 1:].reshape(-1)
    t_ids_f = topk_ids.reshape(n_tok, -1)
    t_lp_f = topk_logprobs.reshape(n_tok, -1)
    t_tl_f = tail_logprob.reshape(n_tok)

    tot_kl = 0.0
    tot_ce = 0.0
    tot_loss = 0.0

    if not do_backward:
        with torch.no_grad():
            for i0 in range(0, n_tok, chunk_tokens):
                i1 = min(i0 + chunk_tokens, n_tok)
                frac = float(i1 - i0) / float(n_tok)
                lg_c = lm_head(h_pred[i0:i1])
                kl_c = sparse_topk_tail_kl(lg_c, t_ids_f[i0:i1], t_lp_f[i0:i1], t_tl_f[i0:i1])
                ce_c = F.cross_entropy(lg_c.to(torch.float32), y_tgt[i0:i1])
                tot_kl += float(kl_c.item()) * frac
                tot_ce += float(ce_c.item()) * frac
                tot_loss += float((kl_weight * kl_c + ce_weight * ce_c).item()) * frac
                del lg_c, kl_c, ce_c
        return tot_loss, tot_kl, tot_ce

    h_leaf = h_pred.detach().requires_grad_(True)
    for i0 in range(0, n_tok, chunk_tokens):
        i1 = min(i0 + chunk_tokens, n_tok)
        frac = float(i1 - i0) / float(n_tok)
        lg_c = lm_head(h_leaf[i0:i1])
        kl_c = sparse_topk_tail_kl(lg_c, t_ids_f[i0:i1], t_lp_f[i0:i1], t_tl_f[i0:i1])
        ce_c = F.cross_entropy(lg_c.to(torch.float32), y_tgt[i0:i1])
        loss_c = kl_weight * kl_c + ce_weight * ce_c
        (loss_c * (frac * grad_scale)).backward()
        tot_kl += float(kl_c.item()) * frac
        tot_ce += float(ce_c.item()) * frac
        tot_loss += float(loss_c.item()) * frac
        del lg_c, kl_c, ce_c, loss_c

    assert h_leaf.grad is not None
    h_pred.backward(h_leaf.grad)
    del h_leaf, h_pred, h_full, out_inner
    return tot_loss, tot_kl, tot_ce


@torch.no_grad()
def _evaluate_sparse_val_kl(
    q_model: nn.Module,
    val_shard: dict[str, torch.Tensor] | None,
    device: torch.device,
    max_seqs: int = 32,
    microbatch_size: int = 4,
    chunk_tokens: int = 256,
) -> tuple[float, float]:
    """Evaluate exact held-out sparse Top-K+tail val KL and CE without mutating model weights."""
    if val_shard is None:
        return 0.0, 0.0
    was_train = q_model.training
    nn.Module.train(q_model, False)
    n_use = min(int(max_seqs), int(val_shard["input_ids"].shape[0]))
    tot_kl = 0.0
    tot_ce = 0.0
    tot_n = 0
    for s0 in range(0, n_use, microbatch_size):
        s1 = min(s0 + microbatch_size, n_use)
        inp = val_shard["input_ids"][s0:s1].to(device=device, dtype=torch.long)
        t_ids = val_shard["topk_ids"][s0:s1].to(device=device)
        t_lp = val_shard["topk_logprobs"][s0:s1].to(device=device)
        t_tl = val_shard["tail_logprob"][s0:s1].to(device=device)
        _, kl_v, ce_v = _chunked_lm_head_loss_and_backward(
            q_model=q_model,
            input_ids=inp,
            topk_ids=t_ids,
            topk_logprobs=t_lp,
            tail_logprob=t_tl,
            kl_weight=1.0,
            ce_weight=0.0,
            grad_scale=1.0,
            chunk_tokens=chunk_tokens,
            do_backward=False,
        )
        cnt = s1 - s0
        tot_kl += kl_v * cnt
        tot_ce += ce_v * cnt
        tot_n += cnt
        del inp, t_ids, t_lp, t_tl
    nn.Module.train(q_model, was_train)
    return tot_kl / max(tot_n, 1), tot_ce / max(tot_n, 1)


_PROJ_TO_HESS_KEY: dict[str, str] = {
    "q_proj": "qkv",
    "k_proj": "qkv",
    "v_proj": "qkv",
    "o_proj": "o",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "down",
}


def _peek_hessian_cal_ids(teacher_stream: SparseTeacherShardStream, n_seqs: int) -> torch.Tensor:
    """Deterministically gather `n_seqs` calibration sequences from shard 0 without advancing training cursor."""
    sh0 = torch.load(teacher_stream.shard_paths[0], map_location="cpu", weights_only=False)
    inp0: torch.Tensor = sh0["input_ids"]
    if int(inp0.shape[0]) >= n_seqs:
        return inp0[:n_seqs].contiguous()
    chunks = [inp0]
    got = int(inp0.shape[0])
    for sp in teacher_stream.shard_paths[1:]:
        if got >= n_seqs:
            break
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        take = min(n_seqs - got, int(sh["input_ids"].shape[0]))
        chunks.append(sh["input_ids"][:take])
        got += take
    return torch.cat(chunks, dim=0).contiguous()


def _run_pv_sd_ldlq_qat(
    q_model: nn.Module,
    teacher_stream: SparseTeacherShardStream,
    cfg: PackedQATConfig,
    device: str = "cuda",
    heartbeat_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 5.2 Alternating PV-QAT (`P-step` <-> `rsLoRA -> Exact Fixed-Scale SD-LDLQ`).

    Schedule:
      1. Warmup Body P-step (smooth scales + RMSNorms + biases + shared gammas [+ shared codebook]).
      2. Collect exact layer-by-layer live activation Cholesky factors `L_chol` (disk-backed on 7B).
      3. `pv_n_v_rounds` Phase-1 Alternating V-rounds:
         - Freeze P -> attach fresh zero-init `rsLoRA` (`1/sqrt(r)`) -> train `rsLoRA` ->
         - Exact fixed-scale `d_block` Sigma-Delta `Block-LDLQ` absorption with strict `val_kl` guard
           (tries `sd_alpha`, automatic rollback + retry `sd_alpha_fallback` if needed, `0` flips on reject!) ->
         - Detach `rsLoRA` -> short P-refit to re-align scales/norms/codebook to newly flipped discrete codes!
      4. Phase 2 (FP8-STE + Final FP8-Aware V-Round):
         - Enable `fp8_ste=True`, run FP8-STE P-step, refresh live `L_chol`, run final FP8-aware
           `rsLoRA -> SD-LDLQ` so discrete codes absorb exact FP8 group-scale rounding residuals!
      5. Phase 3 (FP8-Locked Polish):
         - `fold_scales_into_fp8_init()`, freeze codes & scales, polish continuous RMSNorms/biases/gammas
           (/codebook) with strict best-val rollback guard -> exact `0.0`-parity unwrap!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    for p in q_model.parameters():
        p.requires_grad_(False)

    ste_mods = wrap_packed_model_for_qat(q_model, cfg)
    if not ste_mods:
        raise RuntimeError("No PackedCodeGroupScaleLinear modules found in q_model for Stage 5.2 QAT")

    scale_params: list[nn.Parameter] = []
    norm_bias_params: list[nn.Parameter] = []
    for mod in ste_mods:
        mod.fp8_ste = False
        scale_params.append(mod.scales_mult)
        if mod.bias is not None:
            norm_bias_params.append(mod.bias)

    layers = get_decoder_layers(q_model)
    for layer in layers:
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                norm_bias_params.append(nm.weight)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    norm_bias_params.append(nm.weight)
    inner = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    if inner is not None and hasattr(inner, "norm") and getattr(inner.norm, "weight", None) is not None:
        norm_bias_params.append(inner.norm.weight)

    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)

    gc_en = getattr(q_model, "gradient_checkpointing_enable", None)
    if callable(gc_en):
        gc_en(gradient_checkpointing_kwargs={"use_reentrant": False})
    nn.Module.train(q_model, True)

    steps = cfg.total_steps
    val_shard = teacher_stream.get_val_shard()
    val_bs = min(4, cfg.microbatch_size)

    # Compute exact Alternating PV schedule summing cleanly to `steps`
    if steps < 120:
        n_p1_v = max(1, min(int(cfg.pv_n_v_rounds), max(1, steps // 16)))
        p_warm = max(2, int(round(steps * 0.16)))
        p_refit = max(1, int(round(steps * 0.04)))
        p_fp8 = max(1, int(round(steps * 0.04)))
        p_polish = max(1, int(round(steps * 0.10)))
        v_rem = max(2, steps - p_warm - n_p1_v * p_refit - p_fp8 - p_polish)
        if v_rem >= n_p1_v + 1:
            base_v, rem_v = divmod(v_rem, n_p1_v + 1)
            v_p1_steps = [base_v + (1 if i < rem_v else 0) for i in range(n_p1_v)]
            v_p2_steps = base_v
        else:
            v_p1_steps = [v_rem]
            n_p1_v = 1
            v_p2_steps = 0
    else:
        n_p1_v = max(1, int(cfg.pv_n_v_rounds))
        p_warm = max(16, int(round(steps * 0.15)))
        p_refit = max(8, min(20, int(round(steps * 0.025))))
        p_fp8 = max(8, min(24, int(round(steps * 0.032))))
        p_polish = max(16, min(64, int(round(steps * 0.075))))
        v_tot = max(n_p1_v + 1, steps - p_warm - n_p1_v * p_refit - p_fp8 - p_polish)
        base_v, rem_v = divmod(v_tot, n_p1_v + 1)
        v_p1_steps = [base_v + (1 if i < rem_v else 0) for i in range(n_p1_v)]
        v_p2_steps = base_v

    total_planned_steps = p_warm + sum(v_p1_steps) + n_p1_v * p_refit + p_fp8 + v_p2_steps + p_polish
    val_kl_start, val_ce_start = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    print(
        f"  [pv-sd-ldlq] Start: planned_steps={total_planned_steps} (tokens={total_planned_steps * cfg.tokens_per_step:,}, "
        f"bs={cfg.microbatch_size}x{cfg.grad_accum}x{cfg.seq_len}) | val_kl={val_kl_start:.4f} val_ce={val_ce_start:.4f} | "
        f"P_warm={p_warm}, {n_p1_v}x(V={v_p1_steps[0]}+P_refit={p_refit}), P2_fp8={p_fp8}+V_fp8={v_p2_steps}, P3_polish={p_polish} | "
        f"rsLoRA rank={cfg.lora_rank} lr={cfg.lr_lora:.1e} alpha={cfg.sd_alpha}/{cfg.sd_alpha_fallback}",
        flush=True,
    )

    val_curve: list[dict[str, Any]] = [
        {"step": 0, "tokens": 0, "val_kl": round(val_kl_start, 6), "val_ce": round(val_ce_start, 6), "phase": "init"}
    ]
    reassign_history: list[dict[str, Any]] = []
    train_losses: list[float] = []
    total_code_flips = 0
    total_stage_codes = sum(m.out_features * m.n_blocks * m.m_stages for m in ste_mods)
    global_step = 0
    nan_steps = 0
    last_hb = time.perf_counter()

    # Optional disk cache directory for 7B L_chol (cleaned up unconditionally in finally!)
    lchol_tmp_dir: Path | None = None
    if cfg.hessian_cache_dir is not None:
        base_hdir = Path(cfg.hessian_cache_dir)
        base_hdir.mkdir(parents=True, exist_ok=True)
        lchol_tmp_dir = Path(tempfile.mkdtemp(prefix="lchol_", dir=str(base_hdir)))

    def _maybe_heartbeat(msg: str, force: bool = False) -> None:
        nonlocal last_hb
        if heartbeat_fn is not None and (force or (time.perf_counter() - last_hb) >= cfg.heartbeat_sec):
            heartbeat_fn(msg.strip())
            last_hb = time.perf_counter()

    def _snapshot_continuous_params(include_scales: bool) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        if include_scales:
            for i, p in enumerate(scale_params):
                snap[f"sc_{i}"] = p.detach().cpu().clone()
        for i, p in enumerate(norm_bias_params):
            snap[f"nb_{i}"] = p.detach().cpu().clone()
        if cfg.train_codebook and shared_cb is not None:
            snap["cb"] = shared_cb.detach().cpu().clone()
        if cfg.train_gammas and shared_gm is not None:
            snap["gm"] = shared_gm.detach().cpu().clone()
        return snap

    def _restore_continuous_params(snap: dict[str, torch.Tensor], include_scales: bool) -> None:
        with torch.no_grad():
            if include_scales:
                for i, p in enumerate(scale_params):
                    if f"sc_{i}" in snap:
                        p.copy_(snap[f"sc_{i}"].to(device=p.device, dtype=p.dtype))
            for i, p in enumerate(norm_bias_params):
                p.copy_(snap[f"nb_{i}"].to(device=p.device, dtype=p.dtype))
            if cfg.train_codebook and shared_cb is not None and "cb" in snap:
                shared_cb.copy_(snap["cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))
            if cfg.train_gammas and shared_gm is not None and "gm" in snap:
                shared_gm.copy_(snap["gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))

    def _set_p_grads(enabled: bool, include_scales: bool) -> None:
        for p in scale_params:
            p.requires_grad_(enabled and include_scales)
            if not (enabled and include_scales):
                p.grad = None
        for p in norm_bias_params:
            p.requires_grad_(enabled)
            if not enabled:
                p.grad = None
        if shared_cb is not None:
            en_cb = bool(enabled and cfg.train_codebook)
            shared_cb.requires_grad_(en_cb)
            if not en_cb:
                shared_cb.grad = None
        if shared_gm is not None:
            en_gm = bool(enabled and cfg.train_gammas)
            shared_gm.requires_grad_(en_gm)
            if not en_gm:
                shared_gm.grad = None

    def _run_p_segment(
        n_seg: int,
        lr_mult_seg: float,
        phase_tag: str,
        fp8_locked: bool = False,
        min_lr_ratio: float = 0.1,
        best_val_rollback: bool = False,
    ) -> tuple[float, float]:
        nonlocal global_step, nan_steps
        if n_seg <= 0:
            return _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

        include_scales = not fp8_locked
        _set_p_grads(True, include_scales=include_scales)

        pgs: list[dict[str, Any]] = []
        active_params: list[nn.Parameter] = []
        if include_scales:
            pgs.append(
                {
                    "name": "scales",
                    "params": scale_params,
                    "lr": cfg.lr_scales * lr_mult_seg,
                    "base_lr": cfg.lr_scales * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.extend(scale_params)
        pgs.append(
            {
                "name": "norms",
                "params": norm_bias_params,
                "lr": cfg.lr_norms * lr_mult_seg,
                "base_lr": cfg.lr_norms * lr_mult_seg,
                "weight_decay": 0.0,
            }
        )
        active_params.extend(norm_bias_params)
        if cfg.train_codebook and shared_cb is not None:
            pgs.append(
                {
                    "name": "codebook",
                    "params": [shared_cb],
                    "lr": cfg.lr_codebook * lr_mult_seg,
                    "base_lr": cfg.lr_codebook * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.append(shared_cb)
        if cfg.train_gammas and shared_gm is not None:
            pgs.append(
                {
                    "name": "gammas",
                    "params": [shared_gm],
                    "lr": cfg.lr_gammas * lr_mult_seg,
                    "base_lr": cfg.lr_gammas * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.append(shared_gm)

        opt_p = torch.optim.AdamW(pgs)
        best_kl = float("inf")
        best_snap: dict[str, torch.Tensor] | None = None
        if best_val_rollback and val_shard is not None:
            v0_kl, _ = _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )
            best_kl = v0_kl
            best_snap = _snapshot_continuous_params(include_scales=include_scales)

        warmup_s = max(3, min(10, n_seg // 4)) if n_seg >= 6 else max(1, n_seg // 2)
        eval_int = min(cfg.val_every, max(4, n_seg // 2)) if (best_val_rollback and cfg.val_every > 0) else cfg.val_every
        grad_scale = 1.0 / float(cfg.grad_accum)

        for local_s in range(n_seg):
            if local_s < warmup_s:
                sched = float(local_s + 1) / float(warmup_s)
            else:
                prog = float(local_s - warmup_s) / float(max(n_seg - 1 - warmup_s, 1))
                sched = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_p.param_groups:
                pg["lr"] = float(pg["base_lr"]) * sched

            opt_p.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            for _ in range(cfg.grad_accum):
                inp_c, ids_c, lps_c, tail_c = teacher_stream.next_batch(cfg.microbatch_size)
                inp_g = inp_c.to(device=dev, dtype=torch.long, non_blocking=True)
                ids_g = ids_c.to(device=dev, non_blocking=True)
                lps_g = lps_c.to(device=dev, non_blocking=True)
                tail_g = tail_c.to(device=dev, non_blocking=True)
                l_v, k_v, c_v = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_g,
                    topk_ids=ids_g,
                    topk_logprobs=lps_g,
                    tail_logprob=tail_g,
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                step_ce += c_v * grad_scale
                del inp_g, ids_g, lps_g, tail_g

            global_step += 1
            if not math.isfinite(step_loss):
                nan_steps += 1
                opt_p.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            g_params = [p for p in active_params if p.requires_grad and p.grad is not None]
            if g_params:
                torch.nn.utils.clip_grad_norm_(g_params, cfg.max_grad_norm)
                opt_p.step()

            with torch.no_grad():
                if include_scales:
                    wd_step = float(opt_p.param_groups[0]["lr"]) * float(cfg.scale_anchor_wd)
                    for m in ste_mods:
                        if wd_step > 0.0:
                            m.scales_mult.sub_(m.scales_mult - 1.0, alpha=wd_step)
                        m.scales_mult.clamp_(0.25, 3.0)
                if cfg.train_codebook and shared_cb is not None:
                    shared_cb.clamp_(-3.5, 3.5)
                if cfg.train_gammas and shared_gm is not None:
                    shared_gm.clamp_(0.05, 2.5)

            train_losses.append(round(step_loss, 5))

            do_val = (local_s == n_seg - 1) or (eval_int > 0 and (local_s + 1) % eval_int == 0)
            if do_val:
                v_kl, v_ce = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                val_curve.append(
                    {
                        "step": global_step,
                        "tokens": global_step * cfg.tokens_per_step,
                        "val_kl": round(v_kl, 6),
                        "val_ce": round(v_ce, 6),
                        "phase": phase_tag,
                    }
                )
                if best_val_rollback and val_shard is not None and v_kl < best_kl:
                    best_kl = v_kl
                    best_snap = _snapshot_continuous_params(include_scales=include_scales)
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                rsv = (torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                tps = (global_step * cfg.tokens_per_step) / max(time.perf_counter() - t0, 1e-6)
                msg = (
                    f"  [qat:{phase_tag}] step {global_step}/{total_planned_steps} ({global_step * cfg.tokens_per_step:,} toks) "
                    f"| train_kl={step_kl:.4f} ce={step_ce:.4f} | val_kl={v_kl:.4f} val_ce={v_ce:.4f} "
                    f"| {tps:.0f} tok/s | peak_vram={pk:.2f}/{rsv:.2f} GiB"
                )
                print(msg, flush=True)
                _maybe_heartbeat(msg)

        if best_val_rollback and best_snap is not None:
            _restore_continuous_params(best_snap, include_scales=include_scales)

        del opt_p
        _set_p_grads(False, include_scales=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

    def _collect_lchol_now(tag: str) -> dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        t_h = time.perf_counter()
        cal_ids = _peek_hessian_cal_ids(teacher_stream, max(1, int(cfg.hessian_seqs)))
        factors = collect_cholesky_factors(
            q_model=q_model,
            cal_input_ids=cal_ids,
            device=dev,
            damp=cfg.hessian_damp,
            batch_size=min(4, max(1, cfg.microbatch_size)),
            disk_cache_dir=lchol_tmp_dir,
            store_fp16_above_k=4096,
        )
        pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        print(
            f"  [cholesky:{tag}] Collected exact live Cholesky factors ({cal_ids.shape[0]}x{cal_ids.shape[1]} toks, "
            f"{len(factors)} layers, disk={'yes' if lchol_tmp_dir is not None else 'no'}) "
            f"in {time.perf_counter() - t_h:.1f}s | peak_vram={pk:.2f} GiB",
            flush=True,
        )
        return factors

    def _run_v_round(
        v_tag: str,
        n_v_steps: int,
        lchol_map: dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]],
        alpha_primary: float,
        alpha_fallback: float,
    ) -> tuple[float, float]:
        nonlocal global_step, nan_steps, total_code_flips
        if n_v_steps <= 0:
            return _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

        # 1. Measure exact pure-discrete baseline BEFORE attaching rsLoRA
        val_kl_pre, val_ce_pre = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

        # 2. Freeze P params & attach fresh zero-init rsLoRA (FP32 AdamW for zero BF16 rounding stalls)
        _set_p_grads(False, include_scales=False)
        lora_params: list[nn.Parameter] = []
        for m in ste_mods:
            m.attach_rslora(rank=cfg.lora_rank, dtype=torch.float32)
            assert m.lora_A is not None and m.lora_B is not None
            lora_params.append(m.lora_A)
            lora_params.append(m.lora_B)

        opt_l = torch.optim.AdamW(lora_params, lr=cfg.lr_lora, weight_decay=0.0)
        warmup_v = max(1, min(10, n_v_steps // 12))
        grad_scale = 1.0 / float(cfg.grad_accum)

        for local_s in range(n_v_steps):
            if local_s < warmup_v:
                sched = float(local_s + 1) / float(warmup_v)
            else:
                prog = float(local_s - warmup_v) / float(max(n_v_steps - 1 - warmup_v, 1))
                sched = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_l.param_groups[0]["lr"] = float(cfg.lr_lora) * sched

            opt_l.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            for _ in range(cfg.grad_accum):
                inp_c, ids_c, lps_c, tail_c = teacher_stream.next_batch(cfg.microbatch_size)
                inp_g = inp_c.to(device=dev, dtype=torch.long, non_blocking=True)
                ids_g = ids_c.to(device=dev, non_blocking=True)
                lps_g = lps_c.to(device=dev, non_blocking=True)
                tail_g = tail_c.to(device=dev, non_blocking=True)
                l_v, k_v, c_v = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_g,
                    topk_ids=ids_g,
                    topk_logprobs=lps_g,
                    tail_logprob=tail_g,
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                step_ce += c_v * grad_scale
                del inp_g, ids_g, lps_g, tail_g

            global_step += 1
            if not math.isfinite(step_loss):
                nan_steps += 1
                opt_l.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            torch.nn.utils.clip_grad_norm_(lora_params, cfg.max_grad_norm)
            opt_l.step()
            train_losses.append(round(step_loss, 5))

            if (cfg.val_every > 0 and (local_s + 1) % cfg.val_every == 0) and (local_s + 1 < n_v_steps):
                c_kl, _ = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=min(16, cfg.val_max_seqs), microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                msg = (
                    f"  [rsLoRA:{v_tag}] step {local_s + 1}/{n_v_steps} (global {global_step}/{total_planned_steps}) "
                    f"| train_kl={step_kl:.4f} | cont_val_kl={c_kl:.4f} | peak_vram={pk:.2f} GiB"
                )
                print(msg, flush=True)
                _maybe_heartbeat(msg)

        # 3. Diagnostic continuous val_kl with rsLoRA active, then FREE AdamW optimizer before SD-LDLQ!
        cont_val_kl, _ = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )
        del opt_l, lora_params
        for m in ste_mods:
            if m.lora_A is not None:
                m.lora_A.grad = None
                m.lora_A.requires_grad_(False)
            if m.lora_B is not None:
                m.lora_B.grad = None
                m.lora_B.requires_grad_(False)
            m.lora_active = False  # Pure discrete forward from here on!
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 4. Exact Fixed-Scale Sigma-Delta Block-LDLQ absorption with strict val_kl acceptance & fallback
        if val_shard is not None and cont_val_kl >= (val_kl_pre - 1e-4):
            for m in ste_mods:
                m.detach_rslora()
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            rec_skip = {
                "step": global_step,
                "tag": v_tag,
                "accepted": False,
                "alpha": 0.0,
                "val_kl_pre": round(val_kl_pre, 6),
                "cont_val_kl": round(cont_val_kl, 6),
                "val_kl_after": round(val_kl_pre, 6),
                "delta_val_kl": 0.0,
                "flips": 0,
                "flip_pct": 0.0,
                "wall_s": 0.0,
            }
            reassign_history.append(rec_skip)
            print(
                f"  [sd-ldlq:{v_tag}] SKIP absorb (cont={cont_val_kl:.4f} >= pre={val_kl_pre:.4f}) -> kept discrete",
                flush=True,
            )
            return val_kl_pre, val_ce_pre

        codes_backup = [m.codes_s.detach().cpu().clone() for m in ste_mods]

        def _restore_codes_backup() -> None:
            with torch.no_grad():
                for m, cbk in zip(ste_mods, codes_backup, strict=True):
                    m.codes_s.copy_(cbk.to(device=m.codes_s.device))

        def _absorb_all_layers(alpha_val: float) -> tuple[int, float]:
            t_ab = time.perf_counter()
            flips_sum = 0
            for l_idx, layer in enumerate(layers):
                entry = lchol_map[l_idx]
                l_fac: dict[str, tuple[torch.Tensor, torch.Tensor]] = (
                    torch.load(entry, map_location="cpu", weights_only=False) if isinstance(entry, Path) else entry
                )
                for cname, pnames in _CONTAINER_PROJS:
                    cont = getattr(layer, cname, None)
                    if cont is None:
                        continue
                    for pname in pnames:
                        mod = getattr(cont, pname, None)
                        if not isinstance(mod, PackedCodeSTELinear):
                            continue
                        h_key = _PROJ_TO_HESS_KEY[pname]
                        L_c, L_inv = l_fac[h_key]
                        st = exact_sd_ldlq_absorb_layer(
                            mod=mod,
                            L_chol=L_c,
                            L_inv_all=L_inv,
                            delta_w=None,
                            alpha=alpha_val,
                            cd_iters=cfg.sd_cd_iters,
                            hysteresis=cfg.sd_hysteresis,
                            commit=True,
                        )
                        flips_sum += int(st["flips"])
                del l_fac
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            return flips_sum, time.perf_counter() - t_ab

        flips_1, wall_1 = _absorb_all_layers(alpha_primary)
        disc_kl_1, disc_ce_1 = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

        accepted = True
        chosen_alpha = alpha_primary
        chosen_flips = flips_1
        chosen_kl = disc_kl_1
        chosen_ce = disc_ce_1
        absorb_wall = wall_1

        if val_shard is not None and disc_kl_1 >= (val_kl_pre - 1e-6):
            # Primary alpha did not strictly improve val_kl -> rollback and try conservative fallback alpha!
            _restore_codes_backup()
            if alpha_fallback > 0.0 and abs(alpha_fallback - alpha_primary) > 1e-6:
                flips_2, wall_2 = _absorb_all_layers(alpha_fallback)
                absorb_wall += wall_2
                disc_kl_2, disc_ce_2 = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                if disc_kl_2 < (val_kl_pre - 1e-6):
                    chosen_alpha = alpha_fallback
                    chosen_flips = flips_2
                    chosen_kl = disc_kl_2
                    chosen_ce = disc_ce_2
                else:
                    _restore_codes_backup()
                    accepted = False
                    chosen_alpha = 0.0
                    chosen_flips = 0
                    chosen_kl = val_kl_pre
                    chosen_ce = val_ce_pre
            else:
                accepted = False
                chosen_alpha = 0.0
                chosen_flips = 0
                chosen_kl = val_kl_pre
                chosen_ce = val_ce_pre

        # 5. Free rsLoRA & CPU code backup completely!
        for m in ste_mods:
            m.detach_rslora()
        codes_backup.clear()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        total_code_flips += chosen_flips
        flip_pct = 100.0 * chosen_flips / max(total_stage_codes, 1)
        rec = {
            "step": global_step,
            "tag": v_tag,
            "accepted": accepted,
            "alpha": round(chosen_alpha, 3),
            "val_kl_pre": round(val_kl_pre, 6),
            "cont_val_kl": round(cont_val_kl, 6),
            "val_kl_after": round(chosen_kl, 6),
            "delta_val_kl": round(chosen_kl - val_kl_pre, 6),
            "flips": chosen_flips,
            "flip_pct": round(flip_pct, 4),
            "wall_s": round(absorb_wall, 2),
        }
        reassign_history.append(rec)
        val_curve.append(
            {
                "step": global_step,
                "tokens": global_step * cfg.tokens_per_step,
                "val_kl": round(chosen_kl, 6),
                "val_ce": round(chosen_ce, 6),
                "phase": f"sd_ldlq_{v_tag}",
            }
        )
        pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        msg = (
            f"  [sd-ldlq:{v_tag}] pre={val_kl_pre:.4f} -> cont={cont_val_kl:.4f} -> disc={chosen_kl:.4f} "
            f"({chosen_kl - val_kl_pre:+.4f}) | alpha={chosen_alpha:.2f} accepted={accepted} "
            f"| flips={chosen_flips:,} ({flip_pct:.2f}%) | absorb={absorb_wall:.1f}s | peak_vram={pk:.2f} GiB"
        )
        print(msg, flush=True)
        _maybe_heartbeat(msg)
        return chosen_kl, chosen_ce

    try:
        # Stage 1: Warmup Body P-step (smooth scales + RMSNorms + biases + gammas [+ codebook])
        _run_p_segment(p_warm, lr_mult_seg=1.0, phase_tag="P1_warm", fp8_locked=False, min_lr_ratio=0.10, best_val_rollback=True)

        # Stage 2: Exact live Cholesky factors post-P-warmup
        lchol_map = _collect_lchol_now("P1")

        # Stage 3: Phase-1 Alternating V-rounds (rsLoRA -> Exact Fixed-Scale SD-LDLQ -> short P-refit)
        for vi, n_vs in enumerate(v_p1_steps):
            _run_v_round(
                v_tag=f"P1_V{vi + 1}",
                n_v_steps=n_vs,
                lchol_map=lchol_map,
                alpha_primary=cfg.sd_alpha,
                alpha_fallback=cfg.sd_alpha_fallback,
            )
            _run_p_segment(
                p_refit,
                lr_mult_seg=0.45 * (0.9**vi),
                phase_tag=f"P1_refit{vi + 1}",
                fp8_locked=False,
                min_lr_ratio=0.05,
                best_val_rollback=True,
            )

        # Stage 4: Phase-2 FP8-STE + Final FP8-Aware V-Round (absorbs exact FP8 scale rounding error!)
        for m in ste_mods:
            m.fp8_ste = True
        print(f"  [pv-sd-ldlq] Entering Phase 2 (FP8-STE + FP8-aware SD-LDLQ) at step {global_step}/{total_planned_steps}", flush=True)
        _run_p_segment(p_fp8, lr_mult_seg=0.40, phase_tag="P2_fp8_P", fp8_locked=False, min_lr_ratio=0.05, best_val_rollback=True)

        if v_p2_steps > 0:
            if steps >= 40:
                lchol_map = _collect_lchol_now("P2_fp8")
            _run_v_round(
                v_tag="P2_V_fp8",
                n_v_steps=v_p2_steps,
                lchol_map=lchol_map,
                alpha_primary=max(1.0, cfg.sd_alpha * 0.92),
                alpha_fallback=max(0.8, cfg.sd_alpha_fallback * 0.90),
            )

        # Stage 5: Phase-3 Exact FP8 Scale Snap + Continuous Polish with Best-Val Rollback Guard
        with torch.no_grad():
            for m in ste_mods:
                m.fp8_ste = True
                m.fold_scales_into_fp8_init()
                m.scales_mult.requires_grad_(False)
        v_snap_kl, v_snap_ce = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )
        val_curve.append(
            {
                "step": global_step,
                "tokens": global_step * cfg.tokens_per_step,
                "val_kl": round(v_snap_kl, 6),
                "val_ce": round(v_snap_ce, 6),
                "phase": "P3_snap",
            }
        )
        print(
            f"  [pv-sd-ldlq] Entering Phase 3 (FP8-locked polish) at step {global_step}/{total_planned_steps} "
            f"| post-snap val_kl={v_snap_kl:.4f} val_ce={v_snap_ce:.4f}",
            flush=True,
        )
        _run_p_segment(
            p_polish,
            lr_mult_seg=0.35,
            phase_tag="P3_polish",
            fp8_locked=True,
            min_lr_ratio=0.05,
            best_val_rollback=True,
        )

    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if lchol_tmp_dir is not None and lchol_tmp_dir.exists():
            shutil.rmtree(lchol_tmp_dir, ignore_errors=True)
        gc_dis = getattr(q_model, "gradient_checkpointing_disable", None)
        if callable(gc_dis):
            gc_dis()
        nn.Module.train(q_model, False)
        for p in q_model.parameters():
            p.requires_grad_(False)
        unwrap_qat_to_packed_model(q_model, fp8_scales=True)

    val_kl_end, val_ce_end = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    ste_mods.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    tokens_trained = global_step * cfg.tokens_per_step

    return {
        "qat_mode": "pv_sd_ldlq",
        "steps": global_step,
        "tokens_trained": tokens_trained,
        "tokens_per_sec": round(tokens_trained / max(wall_s, 1e-6), 1),
        "microbatch_size": cfg.microbatch_size,
        "grad_accum": cfg.grad_accum,
        "seq_len": cfg.seq_len,
        "lora_rank": cfg.lora_rank,
        "sd_alpha": cfg.sd_alpha,
        "val_kl_start": round(val_kl_start, 6),
        "val_kl_end": round(val_kl_end, 6),
        "val_ce_start": round(val_ce_start, 6),
        "val_ce_end": round(val_ce_end, 6),
        "train_loss_start": train_losses[0] if train_losses else 0.0,
        "train_loss_end": train_losses[-1] if train_losses else 0.0,
        "nan_steps": nan_steps,
        "train_codebook": cfg.train_codebook,
        "train_gammas": cfg.train_gammas,
        "enable_latent_ste": False,
        "total_code_flips": total_code_flips,
        "total_stage_codes": total_stage_codes,
        "cumulative_flip_pct": round(100.0 * total_code_flips / max(total_stage_codes, 1), 3),
        "n_reassignments": len(reassign_history),
        "reassign_history": reassign_history,
        "val_curve": val_curve,
        "gammas_final": [round(float(g), 5) for g in shared_gm.detach().cpu().tolist()] if shared_gm is not None else None,
        "codebook_rms_final": round(float(shared_cb.detach().pow(2).mean().sqrt().item()), 5) if shared_cb is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "wall_s": round(wall_s, 2),
    }


def _run_group_pv_sd_ldlq_qat(
    q_model: nn.Module,
    teacher_stream: SparseTeacherShardStream,
    cfg: PackedQATConfig,
    device: str = "cuda",
    heartbeat_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 5.2 Progressive Layer-Group Full-Rank -> Exact Fixed-Scale `SD-LDLQ` QAT (`group_pv_sd_ldlq`).

    Achieves ~100% continuous-to-discrete absorption efficiency while keeping peak VRAM <= 10.5 GiB on 7B:
      1. `P1_warm`: Smooth continuous P-step (scales + RMSNorms + biases + gammas [+ codebook]) with rollback guard.
      2. `P1_fp8_align`: Enable exact OCP FP8 E4M3FN `fp8_ste=True` across all layers + short FP8-STE alignment so
         EVERY subsequent layer group optimizes & absorbs against exact hardware FP8 scales (`0.0000` Phase-3 snap!).
      3. Collect exact live layer-by-layer activation Cholesky factors `L_chol` (disk-backed on 7B).
      4. Sequential Layer Groups (`0..L-1` in chunks of `pv_group_layers`):
         - Mount `_FullRankGroupWrapper` ONLY on group `g` (FP32 `u_lat`, `_BF16StateAdamW`, `beta2=0.98`, warmup + cosine).
         - Extract exact FP32 `delta_w` to CPU, restore `PackedCodeSTELinear` and free optimizer/GPU `u_lat` BEFORE absorb.
         - Run `exact_sd_ldlq_absorb_layer` ONLY on group `g` with `group_sd_alpha=1.0` (strict `val_kl` guard;
           automatic rollback + retry `group_sd_alpha_fallback=0.70`, `0` flips on reject!).
         - Next group `g+1` immediately trains end-to-end KL on group `g`'s newly snapped discrete weights!
         - Mid-way (`g == n_groups // 2`): run `P1_mid` (`best_val_rollback=True`) + refresh live `L_chol` for upper layers!
      5. `P2_fp8_P` (`fp8_ste=True`, `best_val_rollback=True`) -> `fold_scales_into_fp8_init()` -> `P3_polish`
         (`fp8_locked=True`, `best_val_rollback=True`) -> exact `0.0`-parity unwrap!
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    for p in q_model.parameters():
        p.requires_grad_(False)

    ste_mods = wrap_packed_model_for_qat(q_model, cfg)
    if not ste_mods:
        raise RuntimeError("No PackedCodeGroupScaleLinear modules found in q_model for Stage 5.2 QAT")

    scale_params: list[nn.Parameter] = []
    norm_bias_params: list[nn.Parameter] = []
    for mod in ste_mods:
        mod.fp8_ste = False
        scale_params.append(mod.scales_mult)
        if mod.bias is not None:
            norm_bias_params.append(mod.bias)

    layers = get_decoder_layers(q_model)
    n_layers = len(layers)
    for layer in layers:
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                norm_bias_params.append(nm.weight)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    norm_bias_params.append(nm.weight)
    inner = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    if inner is not None and hasattr(inner, "norm") and getattr(inner.norm, "weight", None) is not None:
        norm_bias_params.append(inner.norm.weight)

    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)

    gc_en = getattr(q_model, "gradient_checkpointing_enable", None)
    if callable(gc_en):
        gc_en(gradient_checkpointing_kwargs={"use_reentrant": False})
    nn.Module.train(q_model, True)

    steps = cfg.total_steps
    val_shard = teacher_stream.get_val_shard()
    val_bs = min(4, cfg.microbatch_size)

    g_sz = max(1, min(int(cfg.pv_group_layers), n_layers))
    all_groups = [list(range(i, min(i + g_sz, n_layers))) for i in range(0, n_layers, g_sz)]
    n_all_groups = len(all_groups)

    # Budget allocation cleanly supports both short probes/unit tests and full multi-million-token runs!
    if steps < max(24, n_all_groups * 4 + 10):
        # Compact probe / smoke-test schedule: guarantee >= 1 full-rank group V-round + P-steps!
        p_warm = max(1, int(round(steps * 0.20)))
        p_fp8_align = 1 if steps >= 8 else 0
        p_post = 1 if steps >= 10 else 0
        p_polish = max(1, int(round(steps * 0.15)))
        v_rem = max(2, steps - p_warm - p_fp8_align - p_post - p_polish)
        n_active_groups = max(1, min(n_all_groups, v_rem // 3))
        active_groups = all_groups[:n_active_groups]
        p_mid = 1 if (n_active_groups >= 2 and v_rem >= n_active_groups * 3 + 1) else 0
        v_rem = max(n_active_groups, v_rem - p_mid)
        base_g, rem_g = divmod(v_rem, n_active_groups)
        g_steps = [base_g + (1 if i < rem_g else 0) for i in range(n_active_groups)]
    else:
        active_groups = all_groups
        n_active_groups = n_all_groups
        p_warm = max(4, int(round(steps * 0.13)))
        p_fp8_align = max(2, min(10, int(round(steps * 0.04))))
        p_mid = max(2, min(12, int(round(steps * 0.05)))) if n_active_groups >= 2 else 0
        p_post = max(2, min(14, int(round(steps * 0.05))))
        p_polish = max(2, min(20, int(round(steps * 0.07))))
        if cfg.group_steps_per_group > 0:
            g_steps = [int(cfg.group_steps_per_group)] * n_active_groups
        else:
            v_budget = max(n_active_groups, steps - p_warm - p_fp8_align - p_mid - p_post - p_polish)
            base_g, rem_g = divmod(v_budget, n_active_groups)
            g_steps = [base_g + (1 if i < rem_g else 0) for i in range(n_active_groups)]

    total_planned_steps = p_warm + p_fp8_align + sum(g_steps) + p_mid + p_post + p_polish
    val_kl_start, val_ce_start = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    print(
        f"  [group-pv-sd-ldlq] Start: planned_steps={total_planned_steps} "
        f"(tokens={total_planned_steps * cfg.tokens_per_step:,}, bs={cfg.microbatch_size}x{cfg.grad_accum}x{cfg.seq_len}) "
        f"| val_kl={val_kl_start:.4f} val_ce={val_ce_start:.4f} | groups={n_active_groups}/{n_all_groups} "
        f"(size={g_sz}, g_steps={g_steps[0]}..{g_steps[-1]}) | P_warm={p_warm} P_fp8={p_fp8_align} "
        f"P_mid={p_mid} P_post={p_post} P3_polish={p_polish} | lr_u={cfg.lr_group_u:.1e} "
        f"alpha={cfg.group_sd_alpha}/{cfg.group_sd_alpha_fallback}",
        flush=True,
    )

    val_curve: list[dict[str, Any]] = [
        {"step": 0, "tokens": 0, "val_kl": round(val_kl_start, 6), "val_ce": round(val_ce_start, 6), "phase": "init"}
    ]
    reassign_history: list[dict[str, Any]] = []
    train_losses: list[float] = []
    total_code_flips = 0
    total_stage_codes = sum(m.out_features * m.n_blocks * m.m_stages for m in ste_mods)
    global_step = 0
    nan_steps = 0
    last_hb = time.perf_counter()

    lchol_tmp_dir: Path | None = None
    if cfg.hessian_cache_dir is not None:
        base_hdir = Path(cfg.hessian_cache_dir)
        base_hdir.mkdir(parents=True, exist_ok=True)
        lchol_tmp_dir = Path(tempfile.mkdtemp(prefix="lchol_", dir=str(base_hdir)))

    def _maybe_heartbeat(msg: str, force: bool = False) -> None:
        nonlocal last_hb
        if heartbeat_fn is not None and (force or (time.perf_counter() - last_hb) >= cfg.heartbeat_sec):
            heartbeat_fn(msg.strip())
            last_hb = time.perf_counter()

    def _snapshot_continuous_params(include_scales: bool) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        if include_scales:
            for i, p in enumerate(scale_params):
                snap[f"sc_{i}"] = p.detach().cpu().clone()
        for i, p in enumerate(norm_bias_params):
            snap[f"nb_{i}"] = p.detach().cpu().clone()
        if cfg.train_codebook and shared_cb is not None:
            snap["cb"] = shared_cb.detach().cpu().clone()
        if cfg.train_gammas and shared_gm is not None:
            snap["gm"] = shared_gm.detach().cpu().clone()
        return snap

    def _restore_continuous_params(snap: dict[str, torch.Tensor], include_scales: bool) -> None:
        with torch.no_grad():
            if include_scales:
                for i, p in enumerate(scale_params):
                    if f"sc_{i}" in snap:
                        p.copy_(snap[f"sc_{i}"].to(device=p.device, dtype=p.dtype))
            for i, p in enumerate(norm_bias_params):
                p.copy_(snap[f"nb_{i}"].to(device=p.device, dtype=p.dtype))
            if cfg.train_codebook and shared_cb is not None and "cb" in snap:
                shared_cb.copy_(snap["cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))
            if cfg.train_gammas and shared_gm is not None and "gm" in snap:
                shared_gm.copy_(snap["gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))

    def _set_p_grads(enabled: bool, include_scales: bool) -> None:
        for p in scale_params:
            p.requires_grad_(enabled and include_scales)
            if not (enabled and include_scales):
                p.grad = None
        for p in norm_bias_params:
            p.requires_grad_(enabled)
            if not enabled:
                p.grad = None
        if shared_cb is not None:
            en_cb = bool(enabled and cfg.train_codebook)
            shared_cb.requires_grad_(en_cb)
            if not en_cb:
                shared_cb.grad = None
        if shared_gm is not None:
            en_gm = bool(enabled and cfg.train_gammas)
            shared_gm.requires_grad_(en_gm)
            if not en_gm:
                shared_gm.grad = None

    def _run_p_segment(
        n_seg: int,
        lr_mult_seg: float,
        phase_tag: str,
        fp8_locked: bool = False,
        min_lr_ratio: float = 0.05,
        best_val_rollback: bool = True,
    ) -> tuple[float, float]:
        nonlocal global_step, nan_steps
        if n_seg <= 0:
            return _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

        include_scales = not fp8_locked
        _set_p_grads(True, include_scales=include_scales)

        pgs: list[dict[str, Any]] = []
        active_params: list[nn.Parameter] = []
        if include_scales:
            pgs.append(
                {
                    "name": "scales",
                    "params": scale_params,
                    "lr": cfg.lr_scales * lr_mult_seg,
                    "base_lr": cfg.lr_scales * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.extend(scale_params)
        pgs.append(
            {
                "name": "norms",
                "params": norm_bias_params,
                "lr": cfg.lr_norms * lr_mult_seg,
                "base_lr": cfg.lr_norms * lr_mult_seg,
                "weight_decay": 0.0,
            }
        )
        active_params.extend(norm_bias_params)
        if cfg.train_codebook and shared_cb is not None:
            pgs.append(
                {
                    "name": "codebook",
                    "params": [shared_cb],
                    "lr": cfg.lr_codebook * lr_mult_seg,
                    "base_lr": cfg.lr_codebook * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.append(shared_cb)
        if cfg.train_gammas and shared_gm is not None:
            pgs.append(
                {
                    "name": "gammas",
                    "params": [shared_gm],
                    "lr": cfg.lr_gammas * lr_mult_seg,
                    "base_lr": cfg.lr_gammas * lr_mult_seg,
                    "weight_decay": 0.0,
                }
            )
            active_params.append(shared_gm)

        opt_p = torch.optim.AdamW(pgs)
        best_kl = float("inf")
        best_snap: dict[str, torch.Tensor] | None = None
        if best_val_rollback and val_shard is not None:
            v0_kl, _ = _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )
            best_kl = v0_kl
            best_snap = _snapshot_continuous_params(include_scales=include_scales)

        warmup_s = max(3, min(10, n_seg // 4)) if n_seg >= 6 else max(1, n_seg // 2)
        eval_int = min(cfg.val_every, max(4, n_seg // 2)) if (best_val_rollback and cfg.val_every > 0) else cfg.val_every
        grad_scale = 1.0 / float(cfg.grad_accum)

        for local_s in range(n_seg):
            if local_s < warmup_s:
                sched = float(local_s + 1) / float(warmup_s)
            else:
                prog = float(local_s - warmup_s) / float(max(n_seg - 1 - warmup_s, 1))
                sched = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_p.param_groups:
                pg["lr"] = float(pg["base_lr"]) * sched

            opt_p.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            for _ in range(cfg.grad_accum):
                inp_c, ids_c, lps_c, tail_c = teacher_stream.next_batch(cfg.microbatch_size)
                inp_g = inp_c.to(device=dev, dtype=torch.long, non_blocking=True)
                ids_g = ids_c.to(device=dev, non_blocking=True)
                lps_g = lps_c.to(device=dev, non_blocking=True)
                tail_g = tail_c.to(device=dev, non_blocking=True)
                l_v, k_v, c_v = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_g,
                    topk_ids=ids_g,
                    topk_logprobs=lps_g,
                    tail_logprob=tail_g,
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                step_ce += c_v * grad_scale
                del inp_g, ids_g, lps_g, tail_g

            global_step += 1
            if not math.isfinite(step_loss):
                nan_steps += 1
                opt_p.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            g_params = [p for p in active_params if p.requires_grad and p.grad is not None]
            if g_params:
                torch.nn.utils.clip_grad_norm_(g_params, cfg.max_grad_norm)
                opt_p.step()

            with torch.no_grad():
                if include_scales:
                    wd_step = float(opt_p.param_groups[0]["lr"]) * float(cfg.scale_anchor_wd)
                    for m in ste_mods:
                        if wd_step > 0.0:
                            m.scales_mult.sub_(m.scales_mult - 1.0, alpha=wd_step)
                        m.scales_mult.clamp_(0.25, 3.0)
                if cfg.train_codebook and shared_cb is not None:
                    shared_cb.clamp_(-3.5, 3.5)
                if cfg.train_gammas and shared_gm is not None:
                    shared_gm.clamp_(0.05, 2.5)

            train_losses.append(round(step_loss, 5))

            do_val = (local_s == n_seg - 1) or (eval_int > 0 and (local_s + 1) % eval_int == 0)
            if do_val:
                v_kl, v_ce = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                val_curve.append(
                    {
                        "step": global_step,
                        "tokens": global_step * cfg.tokens_per_step,
                        "val_kl": round(v_kl, 6),
                        "val_ce": round(v_ce, 6),
                        "phase": phase_tag,
                    }
                )
                if best_val_rollback and val_shard is not None and v_kl < best_kl:
                    best_kl = v_kl
                    best_snap = _snapshot_continuous_params(include_scales=include_scales)
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                rsv = (torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                tps = (global_step * cfg.tokens_per_step) / max(time.perf_counter() - t0, 1e-6)
                msg = (
                    f"  [qat:{phase_tag}] step {global_step}/{total_planned_steps} ({global_step * cfg.tokens_per_step:,} toks) "
                    f"| train_kl={step_kl:.4f} ce={step_ce:.4f} | val_kl={v_kl:.4f} val_ce={v_ce:.4f} "
                    f"| {tps:.0f} tok/s | peak_vram={pk:.2f}/{rsv:.2f} GiB"
                )
                print(msg, flush=True)
                _maybe_heartbeat(msg)

        if best_val_rollback and best_snap is not None:
            _restore_continuous_params(best_snap, include_scales=include_scales)

        del opt_p
        _set_p_grads(False, include_scales=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        return _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

    def _collect_lchol_now(
        tag: str,
        start_layer: int = 0,
    ) -> dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        t_h = time.perf_counter()
        cal_ids = _peek_hessian_cal_ids(teacher_stream, max(1, int(cfg.hessian_seqs)))
        factors = collect_cholesky_factors(
            q_model=q_model,
            cal_input_ids=cal_ids,
            device=dev,
            damp=cfg.hessian_damp,
            batch_size=min(4, max(1, cfg.microbatch_size)),
            disk_cache_dir=lchol_tmp_dir,
            store_fp16_above_k=4096,
            start_layer=start_layer,
        )
        pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        print(
            f"  [cholesky:{tag}] Collected live Cholesky factors (layers {start_layer}..{n_layers - 1}, "
            f"{cal_ids.shape[0]}x{cal_ids.shape[1]} toks, disk={'yes' if lchol_tmp_dir is not None else 'no'}) "
            f"in {time.perf_counter() - t_h:.1f}s | peak_vram={pk:.2f} GiB",
            flush=True,
        )
        return factors

    mounted_wrappers: list[tuple[Any, str, _FullRankGroupWrapper]] = []

    def _restore_mounted_wrappers() -> None:
        while mounted_wrappers:
            cont, pname, wrap = mounted_wrappers.pop()
            setattr(cont, pname, wrap.src)
            del wrap

    def _run_group_v_round(
        grp_idx: int,
        grp_layers: list[int],
        n_g_steps: int,
        lchol_map: dict[int, Path | dict[str, tuple[torch.Tensor, torch.Tensor]]],
    ) -> tuple[float, float]:
        nonlocal global_step, nan_steps, total_code_flips
        g_tag = f"G{grp_idx}_L{grp_layers[0]}-{grp_layers[-1]}"
        if n_g_steps <= 0:
            return _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

        # 1. Exact pure-discrete baseline BEFORE wrapping group `g`
        val_kl_pre, val_ce_pre = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

        # 2. Freeze P params & mount `_FullRankGroupWrapper` ONLY on `grp_layers`
        _set_p_grads(False, include_scales=False)
        u_params: list[nn.Parameter] = []
        grp_ste_mods: list[tuple[int, str, PackedCodeSTELinear]] = []
        for l_idx in grp_layers:
            layer = layers[l_idx]
            for cname, pnames in _CONTAINER_PROJS:
                cont = getattr(layer, cname, None)
                if cont is None:
                    continue
                for pname in pnames:
                    mod = getattr(cont, pname, None)
                    if isinstance(mod, PackedCodeSTELinear):
                        wrap = _FullRankGroupWrapper(mod)
                        setattr(cont, pname, wrap)
                        mounted_wrappers.append((cont, pname, wrap))
                        u_params.append(wrap.u_lat)
                        grp_ste_mods.append((l_idx, pname, mod))

        opt_g = _BF16StateAdamW(u_params, lr=cfg.lr_group_u, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
        warmup_g = max(2, min(4, n_g_steps // 4)) if n_g_steps >= 4 else 1
        grad_scale = 1.0 / float(cfg.grad_accum)
        t_g = time.perf_counter()

        for local_s in range(n_g_steps):
            if local_s < warmup_g:
                sched = float(local_s + 1) / float(warmup_g)
            else:
                prog = float(local_s - warmup_g) / float(max(n_g_steps - 1 - warmup_g, 1))
                sched = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_g.lr = float(cfg.lr_group_u) * sched

            opt_g.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            for _ in range(cfg.grad_accum):
                inp_c, ids_c, lps_c, tail_c = teacher_stream.next_batch(cfg.microbatch_size)
                inp_g = inp_c.to(device=dev, dtype=torch.long, non_blocking=True)
                ids_g = ids_c.to(device=dev, non_blocking=True)
                lps_g = lps_c.to(device=dev, non_blocking=True)
                tail_g = tail_c.to(device=dev, non_blocking=True)
                l_v, k_v, _ = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_g,
                    topk_ids=ids_g,
                    topk_logprobs=lps_g,
                    tail_logprob=tail_g,
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                del inp_g, ids_g, lps_g, tail_g

            global_step += 1
            if not math.isfinite(step_loss):
                nan_steps += 1
                opt_g.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            g_params = [p for p in u_params if p.grad is not None]
            if g_params:
                torch.nn.utils.clip_grad_norm_(g_params, cfg.max_grad_norm)
                opt_g.step()
            train_losses.append(round(step_loss, 5))

            if (cfg.val_every > 0 and (local_s + 1) % cfg.val_every == 0) and (local_s + 1 < n_g_steps):
                c_kl, _ = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=min(16, cfg.val_max_seqs), microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                msg = (
                    f"  [group-u:{g_tag}] step {local_s + 1}/{n_g_steps} (global {global_step}/{total_planned_steps}) "
                    f"| train_kl={step_kl:.4f} | cont_val_kl={c_kl:.4f} | peak_vram={pk:.2f} GiB"
                )
                print(msg, flush=True)
                _maybe_heartbeat(msg)

        # 3. Evaluate continuous val_kl, extract exact delta_w to CPU, unmount wrappers & free GPU AdamW BEFORE absorb!
        cont_val_kl, _ = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )
        train_wall_g = time.perf_counter() - t_g
        del opt_g, u_params

        delta_w_map: dict[tuple[int, str], torch.Tensor] = {}
        du_rms_acc = 0.0
        n_wrap = len(mounted_wrappers)
        for (l_idx, pname, _mod), (cont, p_m, wrap) in zip(grp_ste_mods, mounted_wrappers, strict=True):
            assert pname == p_m
            dw_cpu, du_r = wrap.extract_delta_w_cpu()
            delta_w_map[(l_idx, pname)] = dw_cpu
            du_rms_acc += du_r
            setattr(cont, p_m, wrap.src)
        mounted_wrappers.clear()
        du_rms_mean = du_rms_acc / max(n_wrap, 1)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 4. Exact Fixed-Scale SD-LDLQ absorption ONLY on `grp_layers` with strict val_kl acceptance & fallback!
        if val_shard is not None and cont_val_kl >= (val_kl_pre - 1e-4):
            delta_w_map.clear()
            gc.collect()
            rec_skip = {
                "step": global_step,
                "tag": g_tag,
                "accepted": False,
                "alpha": 0.0,
                "val_kl_pre": round(val_kl_pre, 6),
                "cont_val_kl": round(cont_val_kl, 6),
                "val_kl_after": round(val_kl_pre, 6),
                "delta_val_kl": 0.0,
                "du_rms": round(du_rms_mean, 5),
                "flips": 0,
                "flip_pct": 0.0,
                "train_s": round(train_wall_g, 1),
                "wall_s": 0.0,
            }
            reassign_history.append(rec_skip)
            print(
                f"  [group-sd:{g_tag}] SKIP absorb (cont={cont_val_kl:.4f} >= pre={val_kl_pre:.4f}, "
                f"du_rms={du_rms_mean:.4f}, train={train_wall_g:.1f}s) -> kept discrete",
                flush=True,
            )
            return val_kl_pre, val_ce_pre

        grp_codes_backup = [m.codes_s.detach().cpu().clone() for _, _, m in grp_ste_mods]

        def _restore_grp_codes() -> None:
            with torch.no_grad():
                for (_, _, m), cbk in zip(grp_ste_mods, grp_codes_backup, strict=True):
                    m.codes_s.copy_(cbk.to(device=m.codes_s.device))

        def _absorb_group(alpha_val: float) -> tuple[int, float]:
            t_ab = time.perf_counter()
            flips_sum = 0
            for l_idx in grp_layers:
                entry = lchol_map[l_idx]
                l_fac: dict[str, tuple[torch.Tensor, torch.Tensor]] = (
                    torch.load(entry, map_location="cpu", weights_only=False) if isinstance(entry, Path) else entry
                )
                layer = layers[l_idx]
                for cname, pnames in _CONTAINER_PROJS:
                    cont = getattr(layer, cname, None)
                    if cont is None:
                        continue
                    for pname in pnames:
                        mod = getattr(cont, pname, None)
                        if not isinstance(mod, PackedCodeSTELinear):
                            continue
                        h_key = _PROJ_TO_HESS_KEY[pname]
                        L_c, L_inv = l_fac[h_key]
                        st = exact_sd_ldlq_absorb_layer(
                            mod=mod,
                            L_chol=L_c,
                            L_inv_all=L_inv,
                            delta_w=delta_w_map[(l_idx, pname)],
                            alpha=alpha_val,
                            cd_iters=cfg.sd_cd_iters,
                            hysteresis=cfg.sd_hysteresis,
                            commit=True,
                        )
                        flips_sum += int(st["flips"])
                del l_fac
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            return flips_sum, time.perf_counter() - t_ab

        flips_1, wall_1 = _absorb_group(cfg.group_sd_alpha)
        disc_kl_1, disc_ce_1 = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

        accepted = True
        chosen_alpha = float(cfg.group_sd_alpha)
        chosen_flips = flips_1
        chosen_kl = disc_kl_1
        chosen_ce = disc_ce_1
        absorb_wall = wall_1

        if val_shard is not None and disc_kl_1 >= (val_kl_pre - 1e-6):
            _restore_grp_codes()
            fb = float(cfg.group_sd_alpha_fallback)
            if fb > 0.0 and abs(fb - chosen_alpha) > 1e-6:
                flips_2, wall_2 = _absorb_group(fb)
                absorb_wall += wall_2
                disc_kl_2, disc_ce_2 = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                if disc_kl_2 < (val_kl_pre - 1e-6):
                    chosen_alpha = fb
                    chosen_flips = flips_2
                    chosen_kl = disc_kl_2
                    chosen_ce = disc_ce_2
                else:
                    _restore_grp_codes()
                    accepted = False
                    chosen_alpha = 0.0
                    chosen_flips = 0
                    chosen_kl = val_kl_pre
                    chosen_ce = val_ce_pre
            else:
                accepted = False
                chosen_alpha = 0.0
                chosen_flips = 0
                chosen_kl = val_kl_pre
                chosen_ce = val_ce_pre

        delta_w_map.clear()
        grp_codes_backup.clear()
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        total_code_flips += chosen_flips
        grp_total_codes = sum(m.out_features * m.n_blocks * m.m_stages for _, _, m in grp_ste_mods)
        grp_flip_pct = 100.0 * chosen_flips / max(grp_total_codes, 1)
        glob_flip_pct = 100.0 * chosen_flips / max(total_stage_codes, 1)
        rec = {
            "step": global_step,
            "tag": g_tag,
            "accepted": accepted,
            "alpha": round(chosen_alpha, 3),
            "val_kl_pre": round(val_kl_pre, 6),
            "cont_val_kl": round(cont_val_kl, 6),
            "val_kl_after": round(chosen_kl, 6),
            "delta_val_kl": round(chosen_kl - val_kl_pre, 6),
            "du_rms": round(du_rms_mean, 5),
            "flips": chosen_flips,
            "grp_flip_pct": round(grp_flip_pct, 4),
            "flip_pct": round(glob_flip_pct, 4),
            "train_s": round(train_wall_g, 1),
            "wall_s": round(absorb_wall, 2),
        }
        reassign_history.append(rec)
        val_curve.append(
            {
                "step": global_step,
                "tokens": global_step * cfg.tokens_per_step,
                "val_kl": round(chosen_kl, 6),
                "val_ce": round(chosen_ce, 6),
                "phase": f"group_sd_{g_tag}",
            }
        )
        pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        rsv = (torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        msg = (
            f"  [group-sd:{g_tag}] pre={val_kl_pre:.4f} -> cont={cont_val_kl:.4f} -> disc={chosen_kl:.4f} "
            f"({chosen_kl - val_kl_pre:+.4f}) | alpha={chosen_alpha:.2f} ok={accepted} "
            f"| flips={chosen_flips:,} ({grp_flip_pct:.2f}% grp) | du={du_rms_mean:.4f} "
            f"| t={train_wall_g:.0f}s+{absorb_wall:.1f}s | peak_vram={pk:.2f}/{rsv:.2f} GiB"
        )
        print(msg, flush=True)
        _maybe_heartbeat(msg)
        return chosen_kl, chosen_ce

    try:
        # Stage 1A: Smooth continuous P-warmup (scales + norms + biases + gammas [+ codebook])
        _run_p_segment(p_warm, lr_mult_seg=1.0, phase_tag="P1_warm", fp8_locked=False, min_lr_ratio=0.10, best_val_rollback=True)

        # Stage 1B: Enable exact OCP FP8 E4M3FN scales BEFORE V-groups -> zero Phase-3 snap jump!
        for m in ste_mods:
            m.fp8_ste = True
        if p_fp8_align > 0:
            _run_p_segment(
                p_fp8_align,
                lr_mult_seg=0.45,
                phase_tag="P1_fp8_align",
                fp8_locked=False,
                min_lr_ratio=0.05,
                best_val_rollback=True,
            )

        # Stage 2: Exact live activation Cholesky factors for lower layers (disk-backed on 7B)
        lchol_map = _collect_lchol_now("P1", start_layer=0)

        # Stage 3: Sequential Layer-Group Full-Rank AdamW -> Exact Fixed-Scale SD-LDLQ
        mid_grp = n_active_groups // 2
        for gi, grp_layers in enumerate(active_groups):
            if gi == mid_grp and p_mid > 0 and n_active_groups >= 2:
                _run_p_segment(
                    p_mid,
                    lr_mult_seg=0.45,
                    phase_tag="P1_mid",
                    fp8_locked=False,
                    min_lr_ratio=0.05,
                    best_val_rollback=True,
                )
                lchol_upper = _collect_lchol_now("P1_mid", start_layer=grp_layers[0])
                lchol_map.update(lchol_upper)

            _run_group_v_round(
                grp_idx=gi,
                grp_layers=grp_layers,
                n_g_steps=g_steps[gi],
                lchol_map=lchol_map,
            )

        # Stage 4: Global Post-V FP8-STE P-step (co-adapts scales, norms, gammas, codebook across all new codes!)
        if p_post > 0:
            _run_p_segment(
                p_post,
                lr_mult_seg=0.40,
                phase_tag="P2_fp8_P",
                fp8_locked=False,
                min_lr_ratio=0.05,
                best_val_rollback=True,
            )

        # Stage 5: Exact FP8 Scale Fold (`0.0000` jump!) + FP8-Locked Continuous Polish
        with torch.no_grad():
            for m in ste_mods:
                m.fp8_ste = True
                m.fold_scales_into_fp8_init()
                m.scales_mult.requires_grad_(False)
        v_snap_kl, v_snap_ce = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )
        val_curve.append(
            {
                "step": global_step,
                "tokens": global_step * cfg.tokens_per_step,
                "val_kl": round(v_snap_kl, 6),
                "val_ce": round(v_snap_ce, 6),
                "phase": "P3_snap",
            }
        )
        print(
            f"  [group-pv-sd-ldlq] Entering Phase 3 (FP8-locked polish) at step {global_step}/{total_planned_steps} "
            f"| post-snap val_kl={v_snap_kl:.4f} val_ce={v_snap_ce:.4f}",
            flush=True,
        )
        _run_p_segment(
            p_polish,
            lr_mult_seg=0.35,
            phase_tag="P3_polish",
            fp8_locked=True,
            min_lr_ratio=0.05,
            best_val_rollback=True,
        )

    finally:
        _restore_mounted_wrappers()
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if lchol_tmp_dir is not None and lchol_tmp_dir.exists():
            shutil.rmtree(lchol_tmp_dir, ignore_errors=True)
        gc_dis = getattr(q_model, "gradient_checkpointing_disable", None)
        if callable(gc_dis):
            gc_dis()
        nn.Module.train(q_model, False)
        for p in q_model.parameters():
            p.requires_grad_(False)
        unwrap_qat_to_packed_model(q_model, fp8_scales=True)

    val_kl_end, val_ce_end = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    ste_mods.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    tokens_trained = global_step * cfg.tokens_per_step

    return {
        "qat_mode": "group_pv_sd_ldlq",
        "steps": global_step,
        "tokens_trained": tokens_trained,
        "tokens_per_sec": round(tokens_trained / max(wall_s, 1e-6), 1),
        "microbatch_size": cfg.microbatch_size,
        "grad_accum": cfg.grad_accum,
        "seq_len": cfg.seq_len,
        "pv_group_layers": g_sz,
        "lr_group_u": cfg.lr_group_u,
        "group_sd_alpha": cfg.group_sd_alpha,
        "val_kl_start": round(val_kl_start, 6),
        "val_kl_end": round(val_kl_end, 6),
        "val_ce_start": round(val_ce_start, 6),
        "val_ce_end": round(val_ce_end, 6),
        "train_loss_start": train_losses[0] if train_losses else 0.0,
        "train_loss_end": train_losses[-1] if train_losses else 0.0,
        "nan_steps": nan_steps,
        "train_codebook": cfg.train_codebook,
        "train_gammas": cfg.train_gammas,
        "enable_latent_ste": False,
        "total_code_flips": total_code_flips,
        "total_stage_codes": total_stage_codes,
        "cumulative_flip_pct": round(100.0 * total_code_flips / max(total_stage_codes, 1), 3),
        "n_reassignments": len(reassign_history),
        "reassign_history": reassign_history,
        "val_curve": val_curve,
        "gammas_final": [round(float(g), 5) for g in shared_gm.detach().cpu().tolist()] if shared_gm is not None else None,
        "codebook_rms_final": round(float(shared_cb.detach().pow(2).mean().sqrt().item()), 5) if shared_cb is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "wall_s": round(wall_s, 2),
    }


def _run_e2e_group_ste_qat(
    q_model: nn.Module,
    teacher_stream: SparseTeacherShardStream,
    cfg: PackedQATConfig,
    device: str = "cuda",
    heartbeat_fn: Callable[[str], None] | None = None,
    folded_state_dict: dict[str, torch.Tensor] | None = None,
    cayley_r1: torch.Tensor | None = None,
    cayley_r2: torch.Tensor | None = None,
    stop_check_fn: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Stage 5.2 LDLQ-Anchored Sub-Cell Direct E2E Group STE + Global FP8-STE P-Polish (`e2e_group_ste`).

    Architecture (strictly <= 11 GiB peak VRAM on Qwen2.5-7B with 2-layer groups, <= 8 GiB on 3B):
      0. Optional Phase 0 Warm P-Polish (`cfg.e2e_ste_warmup_p_steps > 0`, e.g., fresh Run D PTQ init).
      1. Phase 1 Bottom-to-Top Direct E2E Group STE (`G0 -> G1 -> ... -> G_{K-1}`):
         - Prefix layers `0..l0-1` are frozen (zero backward graph / checkpoint recompute!).
         - Active group `l0..l1-1` mounts `_GroupE2ESTELinear` initialized at
           `u_lat = u_ldlq + alpha * (u_fp16 - u_cd)` with `_BF16StateAdamW` (12 B/param), live GPU
           Warm-CD code sync every step, and FP8-STE group scales (`fp8_ste=True`).
         - Downstream suffix `l1..L-1` + `final_norm` co-adapt scales/norms/biases for zero extra
           backward layers.
         - Strict midpoint & end-of-group held-out `val_kl` guard keeps the global-best discrete
           snapshot on every single group (100% monotone `val_kl`!).
      2. Phase 2 Global FP8-STE P-Polish: jointly harmonizes all `L` layers' FP8-STE group scales,
         RMSNorms, biases, shared gammas, and (if `train_codebook=True`) shared codebook (`K(4)`
         strictly frozen with `0.0` drift!), with strict best-val checkpoint rollback.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    for p in q_model.parameters():
        p.requires_grad_(False)

    ste_mods = wrap_packed_model_for_qat(q_model, cfg)
    for m in ste_mods:
        m.fp8_ste = True
        m.fold_scales_into_fp8_init()

    layers = get_decoder_layers(q_model)
    n_layers = len(layers)
    inner: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    final_norm: Any = getattr(inner, "norm", None) if inner is not None else None
    embed_mod: Any = getattr(inner, "embed_tokens", None) if inner is not None else None
    if cfg.cpu_embed_tokens and embed_mod is not None and dev.type == "cuda":
        # Keep frozen embed_tokens on host RAM (saves ~1.56 GiB VRAM on Qwen3-14B!)
        embed_mod.to("cpu")
        torch.cuda.empty_cache()
    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)
    m_cfg: Any = getattr(q_model, "config", None)
    head_dim = int(getattr(m_cfg, "head_dim", 0) or 0)
    if head_dim <= 0 and m_cfg is not None:
        h_sz = int(getattr(m_cfg, "hidden_size", 0) or 0)
        n_hd = int(getattr(m_cfg, "num_attention_heads", 0) or 0)
        head_dim = (h_sz // n_hd) if (h_sz > 0 and n_hd > 0) else 128
    if head_dim <= 0:
        head_dim = 128

    # Record initial codes to report exact cumulative discrete flips vs baseline
    orig_codes_cpu: list[torch.Tensor] = [m.codes_s.detach().cpu().clone() for m in ste_mods]
    total_stage_codes = sum(int(m.codes_s.numel()) for m in ste_mods)

    val_shard = teacher_stream.get_val_shard()
    val_bs = max(1, min(4, cfg.microbatch_size))
    val_kl_start, val_ce_start = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    print(
        f"[stage5.2-e2e-ste] Start: {n_layers} layers | {len(ste_mods)} packed linears | "
        f"val_kl={val_kl_start:.5f} | val_ce={val_ce_start:.5f} | "
        f"folded_fp16={'yes' if folded_state_dict is not None else 'no'} (alpha={cfg.e2e_ste_alpha}) | "
        f"train_cb={cfg.train_codebook} train_gm={cfg.train_gammas}",
        flush=True,
    )

    # Partition layers into contiguous bottom-to-top groups
    grp_sz = max(1, min(int(cfg.pv_group_layers), n_layers))
    layer_groups: list[list[int]] = [
        list(range(i0, min(i0 + grp_sz, n_layers))) for i0 in range(0, n_layers, grp_sz)
    ]
    n_groups = len(layer_groups)

    total_budget = max(1, int(cfg.total_steps))
    n_p0 = max(0, int(cfg.e2e_ste_warmup_p_steps))
    rem_budget = max(n_groups, total_budget - n_p0)
    if cfg.e2e_ste_group_steps > 0:
        n_g_steps = int(cfg.e2e_ste_group_steps)
        n_p_final = max(0, rem_budget - n_groups * n_g_steps)
    else:
        n_p_final = max(4, min(128, int(round(0.18 * rem_budget)))) if rem_budget >= n_groups + 4 else 0
        n_g_steps = max(1, (rem_budget - n_p_final) // n_groups)
        n_p_final = max(0, rem_budget - n_groups * n_g_steps)
    total_planned_steps = n_p0 + n_groups * n_g_steps + n_p_final
    print(
        f"[stage5.2-e2e-ste] Plan: {total_planned_steps} steps ({total_planned_steps * cfg.tokens_per_step:,} toks) = "
        f"P0_warm({n_p0}) + {n_groups}x GroupSTE({n_g_steps} st/grp, grp_sz={grp_sz}, lr_u={cfg.e2e_ste_lr_u:.1e}) "
        f"+ P_final({n_p_final})",
        flush=True,
    )

    gc_en = getattr(q_model, "gradient_checkpointing_enable", None)
    if callable(gc_en):
        gc_en(gradient_checkpointing_kwargs={"use_reentrant": False})

    val_curve: list[dict[str, Any]] = [
        {"step": 0, "tokens": 0, "val_kl": round(val_kl_start, 6), "val_ce": round(val_ce_start, 6), "phase": "init"}
    ]
    group_history: list[dict[str, Any]] = []
    train_losses: list[float] = []
    global_step = 0
    nan_steps = 0
    prev_elapsed_s = 0.0
    prev_peak_vram_gib = 0.0
    resume_stage = ""
    resume_completed_groups = 0
    resume_p = Path(cfg.resume_ckpt_path) if cfg.resume_ckpt_path else None
    last_hb = time.perf_counter()

    def _maybe_heartbeat(msg: str) -> None:
        nonlocal last_hb
        if heartbeat_fn is not None and (time.perf_counter() - last_hb) >= cfg.heartbeat_sec:
            heartbeat_fn(msg.strip())
            last_hb = time.perf_counter()

    def _collect_layer_norm_params(layer_indices: list[int], include_final: bool) -> list[nn.Parameter]:
        out_p: list[nn.Parameter] = []
        for l_i in layer_indices:
            lyr = layers[l_i]
            for nm_attr in ("input_layernorm", "post_attention_layernorm"):
                nm = getattr(lyr, nm_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    out_p.append(nm.weight)
            attn_m = getattr(lyr, "self_attn", None)
            if attn_m is not None:
                for qk_attr in ("q_norm", "k_norm"):
                    nm = getattr(attn_m, qk_attr, None)
                    if nm is not None and getattr(nm, "weight", None) is not None:
                        out_p.append(nm.weight)
        if include_final and final_norm is not None and getattr(final_norm, "weight", None) is not None:
            out_p.append(final_norm.weight)
        return out_p

    def _run_global_p_phase(
        phase_tag: str,
        n_seg: int,
        lr_mult: float = 1.0,
        use_fp8_ste: bool = True,
    ) -> tuple[float, float]:
        nonlocal global_step, nan_steps
        if n_seg <= 0:
            return _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

        for p in q_model.parameters():
            p.requires_grad_(False)
        for m in ste_mods:
            m.fp8_ste = bool(use_fp8_ste)
            m.train_codebook = bool(cfg.train_codebook)
            m.train_gammas = bool(cfg.train_gammas)

        s_params: list[nn.Parameter] = [m.scales_mult for m in ste_mods]
        nb_params: list[nn.Parameter] = [m.bias for m in ste_mods if m.bias is not None]
        nb_params.extend(_collect_layer_norm_params(list(range(n_layers)), include_final=True))
        for p in s_params + nb_params:
            p.requires_grad_(True)

        param_groups: list[dict[str, Any]] = [
            {"params": s_params, "lr": float(cfg.lr_scales) * lr_mult, "base_lr": float(cfg.lr_scales) * lr_mult},
            {"params": nb_params, "lr": float(cfg.lr_norms) * lr_mult, "base_lr": float(cfg.lr_norms) * lr_mult},
        ]
        active_params: list[nn.Parameter] = list(s_params) + list(nb_params)
        if cfg.train_gammas and shared_gm is not None:
            shared_gm.requires_grad_(True)
            param_groups.append(
                {"params": [shared_gm], "lr": float(cfg.lr_gammas) * lr_mult, "base_lr": float(cfg.lr_gammas) * lr_mult}
            )
            active_params.append(shared_gm)
        if cfg.train_codebook and shared_cb is not None:
            shared_cb.requires_grad_(True)
            param_groups.append(
                {"params": [shared_cb], "lr": float(cfg.lr_codebook) * lr_mult, "base_lr": float(cfg.lr_codebook) * lr_mult}
            )
            active_params.append(shared_cb)

        def _snap_p() -> dict[str, Any]:
            snap: dict[str, Any] = {
                "s": [p.detach().cpu().clone() for p in s_params],
                "nb": [p.detach().cpu().clone() for p in nb_params],
            }
            if cfg.train_gammas and shared_gm is not None:
                snap["gm"] = shared_gm.detach().cpu().clone()
            if cfg.train_codebook and shared_cb is not None:
                snap["cb"] = shared_cb.detach().cpu().clone()
            return snap

        def _restore_p(snap: dict[str, Any]) -> None:
            with torch.no_grad():
                for p, t in zip(s_params, snap["s"]):
                    p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                for p, t in zip(nb_params, snap["nb"]):
                    p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                if "gm" in snap and shared_gm is not None:
                    shared_gm.data.copy_(snap["gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))
                if "cb" in snap and shared_cb is not None:
                    shared_cb.data.copy_(snap["cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))

        best_kl, _ = _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )
        best_snap = _snap_p() if val_shard is not None else None

        opt_p = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), weight_decay=0.0)
        warmup = max(2, min(12, n_seg // 4)) if n_seg >= 6 else 1
        grad_scale = 1.0 / float(cfg.grad_accum)
        eval_int = max(1, min(int(cfg.val_every), max(1, n_seg // 2))) if cfg.val_every > 0 else n_seg

        nn.Module.train(q_model, True)
        for local_s in range(n_seg):
            if local_s < warmup:
                sched = float(local_s + 1) / float(warmup)
            else:
                prog = float(local_s - warmup) / float(max(n_seg - 1 - warmup, 1))
                sched = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_p.param_groups:
                pg["lr"] = float(pg["base_lr"]) * sched

            opt_p.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            for _ in range(cfg.grad_accum):
                inp_b, ids_b, lps_b, tail_b = teacher_stream.next_batch(cfg.microbatch_size)
                l_v, k_v, c_v = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_b.to(device=dev, dtype=torch.long),
                    topk_ids=ids_b.to(device=dev),
                    topk_logprobs=lps_b.to(device=dev),
                    tail_logprob=tail_b.to(device=dev),
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                step_ce += c_v * grad_scale

            global_step += 1
            if not math.isfinite(step_loss):
                nan_steps += 1
                opt_p.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            with torch.no_grad():
                if cfg.scale_anchor_wd > 0.0:
                    for p in s_params:
                        if p.grad is not None:
                            p.grad.add_(p.data - 1.0, alpha=float(cfg.scale_anchor_wd))
            g_params = [p for p in active_params if p.requires_grad and p.grad is not None]
            if g_params:
                torch.nn.utils.clip_grad_norm_(g_params, cfg.max_grad_norm)
                opt_p.step()

            with torch.no_grad():
                for p in s_params:
                    p.clamp_(0.35, 3.0)
                if cfg.train_gammas and shared_gm is not None:
                    shared_gm.clamp_(0.05, 3.0)
                if cfg.train_codebook and shared_cb is not None:
                    shared_cb.clamp_(-3.5, 3.5)
            train_losses.append(round(step_loss, 5))

            if (local_s == n_seg - 1) or ((local_s + 1) % eval_int == 0):
                v_kl, v_ce = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                )
                val_curve.append(
                    {
                        "step": global_step,
                        "tokens": global_step * cfg.tokens_per_step,
                        "val_kl": round(v_kl, 6),
                        "val_ce": round(v_ce, 6),
                        "phase": phase_tag,
                    }
                )
                if val_shard is not None and v_kl < best_kl:
                    best_kl = v_kl
                    best_snap = _snap_p()
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                tps = (global_step * cfg.tokens_per_step) / max(time.perf_counter() - t0, 1e-6)
                msg = (
                    f"  [qat:{phase_tag}] step {global_step}/{total_planned_steps} ({global_step * cfg.tokens_per_step:,} toks) "
                    f"| train_kl={step_kl:.4f} ce={step_ce:.4f} | val_kl={v_kl:.5f} val_ce={v_ce:.4f} "
                    f"| {tps:.0f} tok/s | peak_vram={pk:.2f} GiB"
                )
                print(msg, flush=True)
                _maybe_heartbeat(msg)
                nn.Module.train(q_model, True)

        if best_snap is not None:
            _restore_p(best_snap)
        with torch.no_grad():
            for m in ste_mods:
                if use_fp8_ste:
                    m.fold_scales_into_fp8_init()
                else:
                    sc_raw = m.scales_init.to(torch.float32) * m.scales_mult.detach().to(torch.float32)
                    m.scales_init.copy_(sc_raw.to(dtype=m.scales_init.dtype))
                    m.scales_mult.fill_(1.0)
        del opt_p, best_snap
        for p in q_model.parameters():
            p.requires_grad_(False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return _evaluate_sparse_val_kl(
            q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
        )

    mounted_e2e: list[tuple[Any, str, _GroupE2ESTELinear]] = []

    def _restore_mounted_e2e(commit: bool = False) -> None:
        while mounted_e2e:
            cont, pname, wrap = mounted_e2e.pop()
            if commit:
                wrap.commit_to_src()
            setattr(cont, pname, wrap.src)
            del wrap

    def _save_resume_ckpt(stage_name: str, completed_groups: int) -> None:
        if resume_p is None:
            return
        t_sv = time.perf_counter()
        resume_p.parent.mkdir(parents=True, exist_ok=True)
        all_norms = _collect_layer_norm_params(list(range(n_layers)), include_final=True)
        pk_now = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
        payload = {
            "stage": stage_name,
            "completed_groups": int(completed_groups),
            "global_step": int(global_step),
            "nan_steps": int(nan_steps),
            "val_kl_start": float(val_kl_start),
            "val_ce_start": float(val_ce_start),
            "val_curve": list(val_curve),
            "group_history": list(group_history),
            "train_losses": list(train_losses),
            "elapsed_s": float(prev_elapsed_s + (time.perf_counter() - t0)),
            "peak_vram_gib": float(max(prev_peak_vram_gib, pk_now)),
            "stream_cursor_shard": int(teacher_stream._cursor_shard),
            "stream_cursor_pos": int(teacher_stream._cursor_pos),
            "ste_states": [
                (
                    m.codes_s.detach().cpu(),
                    m.scales_init.detach().cpu(),
                    m.bias.detach().cpu() if m.bias is not None else None,
                )
                for m in ste_mods
            ],
            "norm_states": [p.detach().cpu() for p in all_norms],
            "shared_cb": shared_cb.detach().cpu() if shared_cb is not None else None,
            "shared_gm": shared_gm.detach().cpu() if shared_gm is not None else None,
        }
        tmp_p = resume_p.with_suffix(".pt.tmp")
        torch.save(payload, tmp_p)
        os.replace(tmp_p, resume_p)
        print(
            f"  [qat:ckpt] Saved resume checkpoint ({stage_name}, groups={completed_groups}/{n_groups}, "
            f"step={global_step}/{total_planned_steps}) to {resume_p.name} in {time.perf_counter() - t_sv:.1f}s",
            flush=True,
        )

    if resume_p is not None and resume_p.exists():
        t_ld = time.perf_counter()
        ck = torch.load(resume_p, map_location="cpu", weights_only=False)
        all_norms = _collect_layer_norm_params(list(range(n_layers)), include_final=True)
        if len(ck.get("ste_states", [])) == len(ste_mods) and len(ck.get("norm_states", [])) == len(all_norms):
            with torch.no_grad():
                for m, (c_s, sc_i, b_i) in zip(ste_mods, ck["ste_states"]):
                    m.codes_s.copy_(c_s.to(device=m.codes_s.device, dtype=m.codes_s.dtype))
                    m.scales_init.copy_(sc_i.to(device=m.scales_init.device, dtype=m.scales_init.dtype))
                    m.scales_mult.fill_(1.0)
                    if m.bias is not None and b_i is not None:
                        m.bias.copy_(b_i.to(device=m.bias.device, dtype=m.bias.dtype))
                for p, np_t in zip(all_norms, ck["norm_states"]):
                    p.copy_(np_t.to(device=p.device, dtype=p.dtype))
                if shared_cb is not None and ck.get("shared_cb") is not None:
                    shared_cb.copy_(ck["shared_cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))
                if shared_gm is not None and ck.get("shared_gm") is not None:
                    shared_gm.copy_(ck["shared_gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))
            resume_stage = str(ck["stage"])
            resume_completed_groups = int(ck["completed_groups"])
            global_step = int(ck["global_step"])
            nan_steps = int(ck["nan_steps"])
            val_kl_start = float(ck["val_kl_start"])
            val_ce_start = float(ck["val_ce_start"])
            val_curve = list(ck["val_curve"])
            group_history = list(ck["group_history"])
            train_losses = list(ck["train_losses"])
            prev_elapsed_s = float(ck.get("elapsed_s", 0.0))
            prev_peak_vram_gib = float(ck.get("peak_vram_gib", 0.0))
            teacher_stream._cursor_shard = int(ck["stream_cursor_shard"])
            teacher_stream._cursor_pos = int(ck["stream_cursor_pos"])
            print(
                f"[stage5.2-e2e-ste] RESUMED from {resume_p.name} in {time.perf_counter() - t_ld:.1f}s: "
                f"stage={resume_stage} | groups={resume_completed_groups}/{n_groups} | "
                f"step={global_step}/{total_planned_steps}",
                flush=True,
            )
        del ck
        gc.collect()

    try:
        # Phase 0: Optional Warm P-Polish (for fresh PTQ-only inits like Run D; smooth continuous scales!)
        if n_p0 > 0 and resume_stage not in ("p0_done", "group_done", "p_final_done"):
            _run_global_p_phase("P0_warm", n_p0, lr_mult=1.25, use_fp8_ste=False)
            _save_resume_ckpt("p0_done", 0)

        # Phase 1: Bottom-to-Top Direct E2E Group STE (smooth continuous scales; FP8-STE deferred to P_final!)
        for m in ste_mods:
            m.fp8_ste = False

        for g_idx, grp_layers in enumerate(layer_groups):
            if resume_stage == "p_final_done" or g_idx < resume_completed_groups:
                continue
            t_g = time.perf_counter()
            l0, l1 = grp_layers[0], grp_layers[-1] + 1
            g_tag = f"G{g_idx}_L{l0}-{l1 - 1}"
            suffix_layers = list(range(l1, n_layers))

            val_kl_pre, _ = _evaluate_sparse_val_kl(
                q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
            )

            # Freeze ALL parameters (prefix 0..l0-1 stays completely frozen -> zero backward graph!)
            for p in q_model.parameters():
                p.requires_grad_(False)
            for m in ste_mods:
                m.fp8_ste = False
                m.train_codebook = False
                m.train_gammas = False

            # Mount `_GroupE2ESTELinear` on active group `l0..l1-1` with Voronoi-safe LDLQ-Anchored Sub-Cell Init!
            grp_wrappers: list[_GroupE2ESTELinear] = []
            u_params: list[nn.Parameter] = []
            act_s_params: list[nn.Parameter] = []
            act_nb_params: list[nn.Parameter] = []
            for l_i in grp_layers:
                lyr = layers[l_i]
                for cname, pnames in _CONTAINER_PROJS:
                    cont = getattr(lyr, cname, None)
                    if cont is None:
                        continue
                    for pname in pnames:
                        mod = getattr(cont, pname, None)
                        if isinstance(mod, PackedCodeSTELinear):
                            w_rot = extract_rotated_fp16_weight(
                                folded_state_dict=folded_state_dict,
                                layer_idx=l_i,
                                container_name=cname,
                                proj_name=pname,
                                cayley_r1=cayley_r1,
                                cayley_r2=cayley_r2,
                                head_dim=head_dim,
                            )
                            u_init = compute_ldlq_anchored_u_init(
                                w_fp16_rot=w_rot,
                                src=mod,
                                alpha=float(cfg.e2e_ste_alpha),
                                cd_iters=2,
                            )
                            del w_rot
                            wrap = _GroupE2ESTELinear(mod, u_init, fp8_ste=False)
                            del u_init
                            wrap.sync_codes(cd_iters=1, hysteresis=float(cfg.e2e_ste_hysteresis))
                            setattr(cont, pname, wrap)
                            mounted_e2e.append((cont, pname, wrap))
                            grp_wrappers.append(wrap)
                            wrap.u_lat.requires_grad_(True)
                            wrap.scales_mult.requires_grad_(True)
                            u_params.append(wrap.u_lat)
                            act_s_params.append(wrap.scales_mult)
                            if wrap.bias is not None:
                                wrap.bias.requires_grad_(True)
                                act_nb_params.append(wrap.bias)
            act_norms = _collect_layer_norm_params(grp_layers, include_final=(l1 >= n_layers))
            for p in act_norms:
                p.requires_grad_(True)
            act_nb_params.extend(act_norms)

            # Suffix co-adaptation (l1..L-1 + final_norm + shared codebook/gammas): zero prefix backward!
            suf_s_params: list[nn.Parameter] = []
            suf_nb_params: list[nn.Parameter] = []
            suf_ste_mods: list[PackedCodeSTELinear] = []
            for l_i in suffix_layers:
                lyr = layers[l_i]
                for cname, pnames in _CONTAINER_PROJS:
                    cont = getattr(lyr, cname, None)
                    if cont is None:
                        continue
                    for pname in pnames:
                        mod = getattr(cont, pname, None)
                        if isinstance(mod, PackedCodeSTELinear):
                            mod.fp8_ste = False
                            mod.train_codebook = bool(cfg.train_codebook)
                            mod.train_gammas = bool(cfg.train_gammas)
                            mod.scales_mult.requires_grad_(True)
                            suf_s_params.append(mod.scales_mult)
                            suf_ste_mods.append(mod)
                            if mod.bias is not None:
                                mod.bias.requires_grad_(True)
                                suf_nb_params.append(mod.bias)
            if suffix_layers:
                suf_norms = _collect_layer_norm_params(suffix_layers, include_final=True)
                for p in suf_norms:
                    p.requires_grad_(True)
                suf_nb_params.extend(suf_norms)

            train_cb_grp = bool(cfg.train_codebook and shared_cb is not None and len(suf_ste_mods) > 0)
            train_gm_grp = bool(cfg.train_gammas and shared_gm is not None and len(suf_ste_mods) > 0)
            if train_cb_grp and shared_cb is not None:
                shared_cb.requires_grad_(True)
            if train_gm_grp and shared_gm is not None:
                shared_gm.requires_grad_(True)

            all_s_params = act_s_params + suf_s_params
            all_nb_params = act_nb_params + suf_nb_params

            def _snap_group() -> dict[str, Any]:
                snap: dict[str, Any] = {
                    "codes": [w.codes_s.detach().cpu().clone() for w in grp_wrappers],
                    "s": [p.detach().cpu().clone() for p in all_s_params],
                    "nb": [p.detach().cpu().clone() for p in all_nb_params],
                }
                if train_cb_grp and shared_cb is not None:
                    snap["cb"] = shared_cb.detach().cpu().clone()
                if train_gm_grp and shared_gm is not None:
                    snap["gm"] = shared_gm.detach().cpu().clone()
                return snap

            def _restore_group(snap: dict[str, Any]) -> None:
                with torch.no_grad():
                    for w, c_t in zip(grp_wrappers, snap["codes"]):
                        w.codes_s.copy_(c_t.to(device=w.codes_s.device))
                    for p, t in zip(all_s_params, snap["s"]):
                        p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                    for p, t in zip(all_nb_params, snap["nb"]):
                        p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                    if "cb" in snap and shared_cb is not None:
                        shared_cb.data.copy_(snap["cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))
                    if "gm" in snap and shared_gm is not None:
                        shared_gm.data.copy_(snap["gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))

            # Step-0 rollback baseline uses exact original pre-group discrete codes!
            best_kl = val_kl_pre
            best_snap: dict[str, Any] = {
                "codes": [w.src.codes_s.detach().cpu().clone() for w in grp_wrappers],
                "s": [p.detach().cpu().clone() for p in all_s_params],
                "nb": [p.detach().cpu().clone() for p in all_nb_params],
            }
            if train_cb_grp and shared_cb is not None:
                best_snap["cb"] = shared_cb.detach().cpu().clone()
            if train_gm_grp and shared_gm is not None:
                best_snap["gm"] = shared_gm.detach().cpu().clone()

            # Depth-taper lr_u on final output layers (directly feeding lm_head) to prevent overshoot!
            lr_u_grp = float(cfg.e2e_ste_lr_u) * (0.65 if (n_groups > 1 and g_idx == n_groups - 1) else 1.0)
            opt_u = _BF16StateAdamW(u_params, lr=lr_u_grp, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
            suf_ratio = float(cfg.e2e_ste_suffix_lr_ratio)
            sn_groups: list[dict[str, Any]] = [
                {"params": act_s_params, "lr": float(cfg.lr_scales), "base_lr": float(cfg.lr_scales)},
                {"params": act_nb_params, "lr": float(cfg.lr_norms), "base_lr": float(cfg.lr_norms)},
            ]
            if suf_s_params:
                sn_groups.append(
                    {"params": suf_s_params, "lr": float(cfg.lr_scales) * suf_ratio, "base_lr": float(cfg.lr_scales) * suf_ratio}
                )
            if suf_nb_params:
                sn_groups.append(
                    {"params": suf_nb_params, "lr": float(cfg.lr_norms) * suf_ratio, "base_lr": float(cfg.lr_norms) * suf_ratio}
                )
            sn_extra_params: list[nn.Parameter] = []
            if train_cb_grp and shared_cb is not None:
                sn_groups.append(
                    {"params": [shared_cb], "lr": float(cfg.lr_codebook) * suf_ratio, "base_lr": float(cfg.lr_codebook) * suf_ratio}
                )
                sn_extra_params.append(shared_cb)
            if train_gm_grp and shared_gm is not None:
                sn_groups.append(
                    {"params": [shared_gm], "lr": float(cfg.lr_gammas) * suf_ratio, "base_lr": float(cfg.lr_gammas) * suf_ratio}
                )
                sn_extra_params.append(shared_gm)
            opt_sn = torch.optim.AdamW(sn_groups, betas=(0.9, 0.98), weight_decay=0.0)

            warmup_g = max(2, min(8, n_g_steps // 6)) if n_g_steps >= 6 else 1
            grad_scale = 1.0 / float(cfg.grad_accum)
            sync_every = max(1, int(cfg.e2e_ste_sync_every))
            mid_step = (n_g_steps // 2) - 1 if n_g_steps >= 8 else -1

            nn.Module.train(q_model, True)
            for local_s in range(n_g_steps):
                if local_s < warmup_g:
                    sched = float(local_s + 1) / float(warmup_g)
                else:
                    prog = float(local_s - warmup_g) / float(max(n_g_steps - 1 - warmup_g, 1))
                    sched = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt_u.lr = lr_u_grp * sched
                for pg in opt_sn.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * sched

                if local_s > 0 and (local_s % sync_every == 0):
                    for w in grp_wrappers:
                        w.sync_codes(cd_iters=1, hysteresis=float(cfg.e2e_ste_hysteresis))

                opt_u.zero_grad(set_to_none=True)
                opt_sn.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(cfg.grad_accum):
                    inp_b, ids_b, lps_b, tail_b = teacher_stream.next_batch(cfg.microbatch_size)
                    l_v, _, _ = _chunked_lm_head_loss_and_backward(
                        q_model=q_model,
                        input_ids=inp_b.to(device=dev, dtype=torch.long),
                        topk_ids=ids_b.to(device=dev),
                        topk_logprobs=lps_b.to(device=dev),
                        tail_logprob=tail_b.to(device=dev),
                        kl_weight=cfg.kl_weight,
                        ce_weight=cfg.ce_weight,
                        grad_scale=grad_scale,
                        chunk_tokens=cfg.lm_head_chunk_tokens,
                        do_backward=True,
                    )
                    step_loss += l_v * grad_scale

                global_step += 1
                if not math.isfinite(step_loss):
                    nan_steps += 1
                    opt_u.zero_grad(set_to_none=True)
                    opt_sn.zero_grad(set_to_none=True)
                    if nan_steps >= 5:
                        raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                    continue

                with torch.no_grad():
                    if cfg.scale_anchor_wd > 0.0:
                        for p in all_s_params:
                            if p.grad is not None:
                                p.grad.add_(p.data - 1.0, alpha=float(cfg.scale_anchor_wd))
                torch.nn.utils.clip_grad_norm_(u_params, cfg.max_grad_norm)
                sn_grads = [p for p in all_s_params + all_nb_params + sn_extra_params if p.grad is not None]
                if sn_grads:
                    torch.nn.utils.clip_grad_norm_(sn_grads, cfg.max_grad_norm)
                opt_u.step()
                opt_sn.step()

                with torch.no_grad():
                    for p in all_s_params:
                        p.clamp_(0.35, 3.0)
                    for p in u_params:
                        p.clamp_(-6.0, 6.0)
                    if train_gm_grp and shared_gm is not None:
                        shared_gm.clamp_(0.05, 3.0)
                    if train_cb_grp and shared_cb is not None:
                        shared_cb.clamp_(-3.5, 3.5)
                train_losses.append(round(step_loss, 5))

                # Mid-group & end-of-group held-out val_kl checkpoint
                if local_s == mid_step or local_s == n_g_steps - 1:
                    for w in grp_wrappers:
                        w.sync_codes(cd_iters=1, hysteresis=float(cfg.e2e_ste_hysteresis))
                    v_kl, v_ce = _evaluate_sparse_val_kl(
                        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
                    )
                    val_curve.append(
                        {
                            "step": global_step,
                            "tokens": global_step * cfg.tokens_per_step,
                            "val_kl": round(v_kl, 6),
                            "val_ce": round(v_ce, 6),
                            "phase": f"{g_tag}_{'mid' if local_s == mid_step else 'end'}",
                        }
                    )
                    if val_shard is None or v_kl < best_kl:
                        best_kl = v_kl
                        best_snap = _snap_group()
                    nn.Module.train(q_model, True)

            # Restore global-best snapshot for this group (strictly monotone val_kl!)
            _restore_group(best_snap)
            grp_flips = sum(int((w.codes_s != w.src.codes_s).sum().item()) for w in grp_wrappers)
            grp_codes = sum(int(w.codes_s.numel()) for w in grp_wrappers)
            accepted = best_kl < val_kl_pre or val_shard is None

            # Commit group codes & fold smooth continuous FP16 scales, then unwrap active group immediately!
            _restore_mounted_e2e(commit=True)
            with torch.no_grad():
                for m in suf_ste_mods:
                    sc_raw = m.scales_init.to(torch.float32) * m.scales_mult.detach().to(torch.float32)
                    m.scales_init.copy_(sc_raw.to(dtype=m.scales_init.dtype))
                    m.scales_mult.fill_(1.0)
            grp_wrappers.clear()
            u_params.clear()
            del opt_u, opt_sn, best_snap
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
            grp_wall = time.perf_counter() - t_g
            group_history.append(
                {
                    "group": g_idx,
                    "layers": f"{l0}-{l1 - 1}",
                    "steps": n_g_steps,
                    "val_kl_pre": round(val_kl_pre, 6),
                    "val_kl_post": round(best_kl, 6),
                    "delta_kl": round(best_kl - val_kl_pre, 6),
                    "accepted": accepted,
                    "flips": grp_flips,
                    "flip_pct": round(100.0 * grp_flips / max(grp_codes, 1), 3),
                    "wall_s": round(grp_wall, 1),
                }
            )
            msg = (
                f"  [qat:{g_tag}] ({g_idx + 1}/{n_groups}) kl: {val_kl_pre:.5f} -> {best_kl:.5f} "
                f"({best_kl - val_kl_pre:+.5f}) | flips={grp_flips:,} ({100.0 * grp_flips / max(grp_codes, 1):.2f}%) "
                f"| peak_vram={pk:.2f} GiB | {grp_wall:.1f}s"
            )
            print(msg, flush=True)
            _maybe_heartbeat(msg)
            if ((g_idx + 1) % 4 == 0) or (g_idx == n_groups - 1):
                _save_resume_ckpt("group_done", g_idx + 1)
            if stop_check_fn is not None:
                stop_r = stop_check_fn()
                if stop_r is not None:
                    _save_resume_ckpt("group_done", g_idx + 1)
                    raise SystemExit(3)

        # Phase 2: Global FP8-STE P-Polish across all L layers (+ codebook/gammas + exact FP8 scale lock!)
        if n_p_final > 0 and resume_stage != "p_final_done":
            if stop_check_fn is not None and stop_check_fn() is not None:
                _save_resume_ckpt("group_done", n_groups)
                raise SystemExit(3)
            _run_global_p_phase("P_final", n_p_final, lr_mult=0.85, use_fp8_ste=True)
            _save_resume_ckpt("p_final_done", n_groups)

    finally:
        _restore_mounted_e2e(commit=False)
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        gc_dis = getattr(q_model, "gradient_checkpointing_disable", None)
        if callable(gc_dis):
            gc_dis()
        nn.Module.train(q_model, False)
        for p in q_model.parameters():
            p.requires_grad_(False)
        total_code_flips = sum(
            int((m.codes_s.detach().cpu() != c0).sum().item()) for m, c0 in zip(ste_mods, orig_codes_cpu)
        )
        unwrap_qat_to_packed_model(q_model, fp8_scales=True)

    val_kl_end, val_ce_end = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=val_bs, chunk_tokens=cfg.lm_head_chunk_tokens
    )
    orig_codes_cpu.clear()
    ste_mods.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wall_s = prev_elapsed_s + (time.perf_counter() - t0)
    peak_vram_gib = max(
        prev_peak_vram_gib,
        (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0,
    )
    tokens_trained = global_step * cfg.tokens_per_step

    return {
        "qat_mode": "e2e_group_ste",
        "steps": global_step,
        "tokens_trained": tokens_trained,
        "tokens_per_sec": round(tokens_trained / max(wall_s, 1e-6), 1),
        "microbatch_size": cfg.microbatch_size,
        "grad_accum": cfg.grad_accum,
        "seq_len": cfg.seq_len,
        "val_kl_start": round(val_kl_start, 6),
        "val_kl_end": round(val_kl_end, 6),
        "val_ce_start": round(val_ce_start, 6),
        "val_ce_end": round(val_ce_end, 6),
        "train_loss_start": train_losses[0] if train_losses else 0.0,
        "train_loss_end": train_losses[-1] if train_losses else 0.0,
        "nan_steps": nan_steps,
        "train_codebook": cfg.train_codebook,
        "train_gammas": cfg.train_gammas,
        "enable_latent_ste": True,
        "e2e_ste_lr_u": cfg.e2e_ste_lr_u,
        "e2e_ste_alpha": cfg.e2e_ste_alpha,
        "pv_group_layers": grp_sz,
        "n_groups": n_groups,
        "total_code_flips": total_code_flips,
        "total_stage_codes": total_stage_codes,
        "cumulative_flip_pct": round(100.0 * total_code_flips / max(total_stage_codes, 1), 3),
        "n_reassignments": len(group_history),
        "group_history": group_history,
        "val_curve": val_curve,
        "gammas_final": [round(float(g), 5) for g in shared_gm.detach().cpu().tolist()] if shared_gm is not None else None,
        "codebook_rms_final": round(float(shared_cb.detach().pow(2).mean().sqrt().item()), 5) if shared_cb is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "wall_s": round(wall_s, 2),
    }


def run_packed_sparse_qat(
    q_model: nn.Module,
    teacher_stream: SparseTeacherShardStream,
    cfg: PackedQATConfig,
    device: str = "cuda",
    heartbeat_fn: Callable[[str], None] | None = None,
    folded_state_dict: dict[str, torch.Tensor] | None = None,
    cayley_r1: torch.Tensor | None = None,
    cayley_r2: torch.Tensor | None = None,
    stop_check_fn: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Run Stage 5.2 Multi-Million-Token Packed Sparse-Logit QAT (`e2e_group_ste`, `group_pv_sd_ldlq`, `pv_sd_ldlq`, or `adafactor_ste`)."""
    if cfg.qat_mode == "e2e_group_ste":
        return _run_e2e_group_ste_qat(
            q_model=q_model,
            teacher_stream=teacher_stream,
            cfg=cfg,
            device=device,
            heartbeat_fn=heartbeat_fn,
            folded_state_dict=folded_state_dict,
            cayley_r1=cayley_r1,
            cayley_r2=cayley_r2,
            stop_check_fn=stop_check_fn,
        )
    if cfg.qat_mode == "group_pv_sd_ldlq":
        return _run_group_pv_sd_ldlq_qat(
            q_model=q_model,
            teacher_stream=teacher_stream,
            cfg=cfg,
            device=device,
            heartbeat_fn=heartbeat_fn,
        )
    if cfg.qat_mode == "pv_sd_ldlq":
        return _run_pv_sd_ldlq_qat(
            q_model=q_model,
            teacher_stream=teacher_stream,
            cfg=cfg,
            device=device,
            heartbeat_fn=heartbeat_fn,
        )
    return _run_adafactor_ste_qat(
        q_model=q_model,
        teacher_stream=teacher_stream,
        cfg=cfg,
        device=device,
        heartbeat_fn=heartbeat_fn,
    )


def _run_adafactor_ste_qat(
    q_model: nn.Module,
    teacher_stream: SparseTeacherShardStream,
    cfg: PackedQATConfig,
    device: str = "cuda",
    heartbeat_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Legacy Stage 5.2 3-Phase Adafactor-STE + Warm-CD QAT (retained for ablations)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(dev)

    # Freeze everything (embeddings, lm_head, etc.), then selectively unfreeze QAT parameters
    for p in q_model.parameters():
        p.requires_grad_(False)

    ste_mods = wrap_packed_model_for_qat(q_model, cfg)
    if not ste_mods:
        raise RuntimeError("No PackedCodeGroupScaleLinear modules found in q_model for Stage 5.2 QAT")

    scale_params: list[nn.Parameter] = []
    norm_bias_params: list[nn.Parameter] = []

    for mod in ste_mods:
        mod.fp8_ste = False  # Phase 1: smooth continuous scales
        mod.scales_mult.requires_grad_(True)
        scale_params.append(mod.scales_mult)
        if mod.bias is not None:
            mod.bias.requires_grad_(True)
            norm_bias_params.append(mod.bias)

    layers = get_decoder_layers(q_model)
    for layer in layers:
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                nm.weight.requires_grad_(True)
                norm_bias_params.append(nm.weight)
        attn_m = getattr(layer, "self_attn", None)
        if attn_m is not None:
            for qk_attr in ("q_norm", "k_norm"):
                nm = getattr(attn_m, qk_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    nm.weight.requires_grad_(True)
                    norm_bias_params.append(nm.weight)
    inner = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    if inner is not None and hasattr(inner, "norm") and getattr(inner.norm, "weight", None) is not None:
        inner.norm.weight.requires_grad_(True)
        norm_bias_params.append(inner.norm.weight)

    param_groups: list[dict[str, Any]] = [
        {"name": "scales", "params": scale_params, "lr": cfg.lr_scales, "base_lr": cfg.lr_scales, "weight_decay": 0.0},
        {"name": "norms", "params": norm_bias_params, "lr": cfg.lr_norms, "base_lr": cfg.lr_norms, "weight_decay": 0.0},
    ]
    all_adam_params: list[nn.Parameter] = list(scale_params) + list(norm_bias_params)

    shared_cb: nn.Parameter | None = getattr(q_model, "_lattice_shared_codebook", None)
    shared_gm: nn.Parameter | None = getattr(q_model, "_lattice_shared_gammas", None)
    if cfg.train_codebook and shared_cb is not None:
        shared_cb.requires_grad_(True)
        param_groups.append(
            {"name": "codebook", "params": [shared_cb], "lr": cfg.lr_codebook, "base_lr": cfg.lr_codebook, "weight_decay": 0.0}
        )
        all_adam_params.append(shared_cb)
    if cfg.train_gammas and shared_gm is not None:
        shared_gm.requires_grad_(True)
        param_groups.append(
            {"name": "gammas", "params": [shared_gm], "lr": cfg.lr_gammas, "base_lr": cfg.lr_gammas, "weight_decay": 0.0}
        )
        all_adam_params.append(shared_gm)

    opt = torch.optim.AdamW(param_groups)

    # Enable gradient checkpointing & training=True (dropout=0.0, bypassing transformers v5 kernels_mode!)
    gc_en = getattr(q_model, "gradient_checkpointing_enable", None)
    if callable(gc_en):
        gc_en(gradient_checkpointing_kwargs={"use_reentrant": False})
    nn.Module.train(q_model, True)

    steps = cfg.total_steps
    fp8_ste_step = max(1, int(round(steps * cfg.fp8_ste_frac))) if steps >= 6 else steps
    fp8_snap_step = max(fp8_ste_step, int(round(steps * cfg.fp8_snap_frac))) if steps >= 6 else steps
    val_shard = teacher_stream.get_val_shard()

    val_kl_start, val_ce_start = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=min(4, cfg.microbatch_size), chunk_tokens=cfg.lm_head_chunk_tokens
    )
    print(
        f"  [stage5.2-qat] Start: steps={steps} (tokens={steps * cfg.tokens_per_step:,}, "
        f"bs={cfg.microbatch_size}x{cfg.grad_accum}x{cfg.seq_len}) | val_kl={val_kl_start:.4f} val_ce={val_ce_start:.4f} | "
        f"phases: P1[0..{fp8_ste_step}) P2_FP8[{fp8_ste_step}..{fp8_snap_step}) P3_polish[{fp8_snap_step}..{steps})",
        flush=True,
    )

    val_curve: list[dict[str, Any]] = [
        {"step": 0, "tokens": 0, "val_kl": round(val_kl_start, 6), "val_ce": round(val_ce_start, 6), "phase": "init"}
    ]
    reassign_history: list[dict[str, Any]] = []
    total_code_flips = 0
    total_stage_codes = sum(m.out_features * m.n_blocks * m.m_stages for m in ste_mods)
    train_losses: list[float] = []
    best_p3_val_kl = float("inf")
    best_p3_state: dict[str, torch.Tensor] | None = None
    last_hb = time.perf_counter()

    def _run_code_reassignment(step_idx: int, tag: str) -> dict[str, Any]:
        nonlocal total_code_flips
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        t_r = time.perf_counter()
        flips = 0
        l2_b_acc = 0.0
        l2_a_acc = 0.0
        for m in ste_mods:
            st = m.reassign_codes_from_latent(cd_iters=cfg.cd_iters, hysteresis=cfg.cd_hysteresis)
            flips += int(st["flips"])
            l2_b_acc += float(st["l2_before"])
            l2_a_acc += float(st["l2_after"])
        total_code_flips += flips
        flip_pct = 100.0 * flips / max(total_stage_codes, 1)
        rec = {
            "step": step_idx,
            "tag": tag,
            "flips": flips,
            "flip_pct": round(flip_pct, 4),
            "mean_l2_before": round(l2_b_acc / max(len(ste_mods), 1), 6),
            "mean_l2_after": round(l2_a_acc / max(len(ste_mods), 1), 6),
            "wall_s": round(time.perf_counter() - t_r, 2),
        }
        reassign_history.append(rec)
        print(
            f"    [warm-CD:{tag}] step {step_idx}/{steps}: flipped {flips:,} codes ({flip_pct:.3f}%) "
            f"| l2 {rec['mean_l2_before']:.5f}->{rec['mean_l2_after']:.5f} in {rec['wall_s']}s",
            flush=True,
        )
        return rec

    def _snapshot_p3_params() -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        for i, p in enumerate(norm_bias_params):
            snap[f"nb_{i}"] = p.detach().cpu().clone()
        if cfg.train_codebook and shared_cb is not None:
            snap["cb"] = shared_cb.detach().cpu().clone()
        if cfg.train_gammas and shared_gm is not None:
            snap["gm"] = shared_gm.detach().cpu().clone()
        return snap

    def _restore_p3_params(snap: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for i, p in enumerate(norm_bias_params):
                p.copy_(snap[f"nb_{i}"].to(device=p.device, dtype=p.dtype))
            if cfg.train_codebook and shared_cb is not None and "cb" in snap:
                shared_cb.copy_(snap["cb"].to(device=shared_cb.device, dtype=shared_cb.dtype))
            if cfg.train_gammas and shared_gm is not None and "gm" in snap:
                shared_gm.copy_(snap["gm"].to(device=shared_gm.device, dtype=shared_gm.dtype))

    nan_steps = 0
    try:
        for step in range(steps):
            # Phase transitions
            if step == fp8_ste_step and step < fp8_snap_step:
                if cfg.enable_latent_ste:
                    _run_code_reassignment(step, "pre-P2-fp8")
                for m in ste_mods:
                    m.fp8_ste = True
                print(f"  [stage5.2-qat] Entering Phase 2 (FP8-STE + code absorption) at step {step}/{steps}", flush=True)

            if step == fp8_snap_step and fp8_snap_step < steps:
                if cfg.enable_latent_ste:
                    _run_code_reassignment(step, "final-pre-snap")
                with torch.no_grad():
                    for m in ste_mods:
                        m.fp8_ste = True
                        m.fold_scales_into_fp8_init()
                        m.scales_mult.requires_grad_(False)
                        m.free_latent()
                opt.param_groups[0]["base_lr"] = 0.0
                opt.param_groups[0]["lr"] = 0.0
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                v_kl_snap, v_ce_snap = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=min(4, cfg.microbatch_size), chunk_tokens=cfg.lm_head_chunk_tokens
                )
                if val_shard is not None:
                    best_p3_val_kl = v_kl_snap
                    best_p3_state = _snapshot_p3_params()
                val_curve.append(
                    {
                        "step": step,
                        "tokens": step * cfg.tokens_per_step,
                        "val_kl": round(v_kl_snap, 6),
                        "val_ce": round(v_ce_snap, 6),
                        "phase": "P3_snap",
                    }
                )
                print(
                    f"  [stage5.2-qat] Entering Phase 3 (FP8-locked polish) at step {step}/{steps} "
                    f"| post-snap val_kl={v_kl_snap:.4f} val_ce={v_ce_snap:.4f}",
                    flush=True,
                )

            # Periodic Warm-Started CD code reassignment during Phase 1 & Phase 2
            if (
                cfg.enable_latent_ste
                and cfg.reassign_every > 0
                and step > 0
                and step < fp8_snap_step
                and step != fp8_ste_step
                and (step % cfg.reassign_every == 0)
            ):
                _run_code_reassignment(step, "periodic")

            # Warmup (3% of steps) + Cosine LR schedule
            warmup_steps = max(1, min(16, steps // 30))
            if step < warmup_steps:
                lr_mult = float(step + 1) / float(warmup_steps)
            else:
                prog = float(step - warmup_steps) / float(max(steps - 1 - warmup_steps, 1))
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            for pg in opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_mult

            # Configure online Adafactor STE latent step size (active strictly before fp8_snap_step)
            if cfg.enable_latent_ste and step < fp8_snap_step:
                # Taper latent LR gently down to 0 before fp8_snap_step so codes settle cleanly!
                p_lat = float(step) / float(max(fp8_snap_step - 1, 1))
                lat_mult = (float(step + 1) / float(warmup_steps)) if step < warmup_steps else (
                    0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p_lat))
                )
                lat_lr_now = (float(cfg.lr_latent) * lat_mult) / float(cfg.grad_accum)
            else:
                lat_lr_now = 0.0
            for m in ste_mods:
                m.latent_update_lr = lat_lr_now

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            grad_scale = 1.0 / float(cfg.grad_accum)

            for _ in range(cfg.grad_accum):
                inp_c, ids_c, lps_c, tail_c = teacher_stream.next_batch(cfg.microbatch_size)
                inp_g = inp_c.to(device=dev, dtype=torch.long, non_blocking=True)
                ids_g = ids_c.to(device=dev, non_blocking=True)
                lps_g = lps_c.to(device=dev, non_blocking=True)
                tail_g = tail_c.to(device=dev, non_blocking=True)

                l_v, k_v, c_v = _chunked_lm_head_loss_and_backward(
                    q_model=q_model,
                    input_ids=inp_g,
                    topk_ids=ids_g,
                    topk_logprobs=lps_g,
                    tail_logprob=tail_g,
                    kl_weight=cfg.kl_weight,
                    ce_weight=cfg.ce_weight,
                    grad_scale=grad_scale,
                    chunk_tokens=cfg.lm_head_chunk_tokens,
                    do_backward=True,
                )
                step_loss += l_v * grad_scale
                step_kl += k_v * grad_scale
                step_ce += c_v * grad_scale
                del inp_g, ids_g, lps_g, tail_g

            if not math.isfinite(step_loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True)
                if nan_steps >= 5:
                    raise RuntimeError(f"Aborted QAT: encountered {nan_steps} non-finite loss steps")
                continue

            active_params = [p for p in all_adam_params if p.requires_grad and p.grad is not None]
            if active_params:
                torch.nn.utils.clip_grad_norm_(active_params, cfg.max_grad_norm)
                opt.step()

            with torch.no_grad():
                if step < fp8_snap_step:
                    cur_lr_sc = float(opt.param_groups[0]["lr"])
                    wd_step = cur_lr_sc * float(cfg.scale_anchor_wd)
                    for m in ste_mods:
                        if wd_step > 0.0:
                            m.scales_mult.sub_(m.scales_mult - 1.0, alpha=wd_step)
                        m.scales_mult.clamp_(0.25, 3.0)
                if cfg.train_codebook and shared_cb is not None:
                    shared_cb.clamp_(-3.5, 3.5)
                if cfg.train_gammas and shared_gm is not None:
                    shared_gm.clamp_(0.05, 2.5)

            train_losses.append(round(step_loss, 5))

            # Periodic held-out val KL check
            is_val_step = (
                (cfg.val_every > 0 and (step + 1) % cfg.val_every == 0)
                or step == steps - 1
            )
            if is_val_step:
                v_kl, v_ce = _evaluate_sparse_val_kl(
                    q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=min(4, cfg.microbatch_size), chunk_tokens=cfg.lm_head_chunk_tokens
                )
                ph = "P3_polish" if step >= fp8_snap_step else ("P2_fp8" if step >= fp8_ste_step else "P1_ste")
                val_curve.append(
                    {
                        "step": step + 1,
                        "tokens": (step + 1) * cfg.tokens_per_step,
                        "val_kl": round(v_kl, 6),
                        "val_ce": round(v_ce, 6),
                        "phase": ph,
                    }
                )
                if val_shard is not None and step >= fp8_snap_step and v_kl < best_p3_val_kl:
                    best_p3_val_kl = v_kl
                    best_p3_state = _snapshot_p3_params()
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                rsv = (torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                elapsed = time.perf_counter() - t0
                tps = ((step + 1) * cfg.tokens_per_step) / max(elapsed, 1e-6)
                msg = (
                    f"  [qat:{ph}] step {step + 1}/{steps} ({(step + 1) * cfg.tokens_per_step:,} toks) "
                    f"| train_kl={step_kl:.4f} ce={step_ce:.4f} | val_kl={v_kl:.4f} val_ce={v_ce:.4f} "
                    f"| {tps:.0f} tok/s | peak_vram={pk:.2f}/{rsv:.2f} GiB"
                )
                print(msg, flush=True)
                if heartbeat_fn is not None and (time.perf_counter() - last_hb) >= cfg.heartbeat_sec:
                    heartbeat_fn(msg.strip())
                    last_hb = time.perf_counter()
            elif step in (0, 1, 4, 9) or (heartbeat_fn is not None and (time.perf_counter() - last_hb) >= cfg.heartbeat_sec):
                pk = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                rsv = (torch.cuda.max_memory_reserved(dev) / (1024**3)) if dev.type == "cuda" else 0.0
                elapsed = time.perf_counter() - t0
                tps = ((step + 1) * cfg.tokens_per_step) / max(elapsed, 1e-6)
                ph = "P3_polish" if step >= fp8_snap_step else ("P2_fp8" if step >= fp8_ste_step else "P1_ste")
                msg = (
                    f"  [qat:{ph}] step {step + 1}/{steps} ({(step + 1) * cfg.tokens_per_step:,} toks) "
                    f"| train_kl={step_kl:.4f} ce={step_ce:.4f} | {tps:.0f} tok/s | peak_vram={pk:.2f}/{rsv:.2f} GiB"
                )
                print(msg, flush=True)
                if heartbeat_fn is not None and (time.perf_counter() - last_hb) >= cfg.heartbeat_sec:
                    heartbeat_fn(msg.strip())
                    last_hb = time.perf_counter()

        # If final step wasn't >= fp8_snap_step (e.g. tiny step test), do final code reassignment + snap
        if fp8_snap_step >= steps:
            if cfg.enable_latent_ste:
                _run_code_reassignment(steps, "final")
            for m in ste_mods:
                m.fp8_ste = True
                m.fold_scales_into_fp8_init()
                m.free_latent()
        elif best_p3_state is not None:
            _restore_p3_params(best_p3_state)

    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        gc_dis = getattr(q_model, "gradient_checkpointing_disable", None)
        if callable(gc_dis):
            gc_dis()
        nn.Module.train(q_model, False)
        for p in q_model.parameters():
            p.requires_grad_(False)
        unwrap_qat_to_packed_model(q_model, fp8_scales=True)

    val_kl_end, val_ce_end = _evaluate_sparse_val_kl(
        q_model, val_shard, dev, max_seqs=cfg.val_max_seqs, microbatch_size=min(4, cfg.microbatch_size), chunk_tokens=cfg.lm_head_chunk_tokens
    )
    del opt
    ste_mods.clear()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wall_s = time.perf_counter() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    tokens_trained = steps * cfg.tokens_per_step

    return {
        "steps": steps,
        "tokens_trained": tokens_trained,
        "tokens_per_sec": round(tokens_trained / max(wall_s, 1e-6), 1),
        "microbatch_size": cfg.microbatch_size,
        "grad_accum": cfg.grad_accum,
        "seq_len": cfg.seq_len,
        "val_kl_start": round(val_kl_start, 6),
        "val_kl_end": round(val_kl_end, 6),
        "val_ce_start": round(val_ce_start, 6),
        "val_ce_end": round(val_ce_end, 6),
        "train_loss_start": train_losses[0] if train_losses else 0.0,
        "train_loss_end": train_losses[-1] if train_losses else 0.0,
        "nan_steps": nan_steps,
        "train_codebook": cfg.train_codebook,
        "train_gammas": cfg.train_gammas,
        "enable_latent_ste": cfg.enable_latent_ste,
        "total_code_flips": total_code_flips,
        "total_stage_codes": total_stage_codes,
        "cumulative_flip_pct": round(100.0 * total_code_flips / max(total_stage_codes, 1), 3),
        "n_reassignments": len(reassign_history),
        "reassign_history": reassign_history,
        "val_curve": val_curve,
        "gammas_final": [round(float(g), 5) for g in shared_gm.detach().cpu().tolist()] if shared_gm is not None else None,
        "codebook_rms_final": round(float(shared_cb.detach().pow(2).mean().sqrt().item()), 5) if shared_cb is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "wall_s": round(wall_s, 2),
    }
