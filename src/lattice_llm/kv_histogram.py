"""Quantized KV-cache attention codecs:
1. K(4) (D16_NR16) Q-LUT K-cache + Exact K(4) Codebook-Histogram P @ V (zero V dequantization in O(S)).
2. 2x 8D-MultiShell-128 2.0-bpd KV cache (2 KiB/head LUT + general 128-bin codebook-histogram P @ V).
3. E8 2-bit key baseline (arXiv:2610.15384 style online 2-bit E8 keys + asymmetric scoring).

All codecs run on GPU/CPU in PyTorch with deterministic rounding and explicit FP32 parity helpers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.codebooks import get_kerdock_masks, load_codebook, load_or_train_multishell
from lattice_llm.quantizers import encode_mstage_beam_cd, strict_nv_quantize
from lattice_llm.rotations import fwht_last


@dataclass(frozen=True)
class KVQuantConfig:
    """Configuration for quantized KV-cache attention."""

    codec: str = "fp16"  # "fp16" | "k4_1.0b" | "k4_1.5b" | "k4_0.5b" | "ms8d_2.0b" | "e8_2.0b_key"
    k_stages: int = 2
    v_stages: int = 2
    gammas: tuple[float, ...] = (1.0, 0.75)
    lut_bits: int = 7  # 7 => Signed7Bit [-63, +63]; 8 => [-127, +127]; 0 => exact FP32 LUT
    use_histogram_pv: bool = True
    pre_rotated_v: bool = False  # True when Hadamard-native residual stream already rotated V
    v_fp16_baseline: bool = False  # True for E8 2-bit keys + FP16 values comparison
    beam: int = 4
    cd_iters: int = 2
    scale_granularity: str = "per_token_head"  # 1 FP16 scale per (token, head) => 0.125 bpd @ d_h=128
    split_k_bias: bool = True  # Exact RoPE(k_proj.bias, s) subtraction (0 KV bytes, eliminates Qwen2.5 bias wall!)
    sink_tokens: int = 4       # StreamingLLM sink tokens kept FP16 (4/4096 = 0.1% => +0.015 bpd at S=4096)

    @property
    def k_bpd_code(self) -> float:
        if self.codec == "fp16":
            return 16.0
        if self.codec.startswith("k4"):
            return 0.5 * self.k_stages
        if self.codec == "ms8d_2.0b":
            return 2.0
        if self.codec == "e8_2.0b_key":
            return 2.0
        raise ValueError(f"Unknown KV codec: {self.codec}")

    @property
    def v_bpd_code(self) -> float:
        if self.codec == "fp16" or self.v_fp16_baseline:
            return 16.0
        if self.codec.startswith("k4"):
            return 0.5 * self.v_stages
        if self.codec == "ms8d_2.0b":
            return 2.0
        if self.codec == "e8_2.0b_key":
            return 2.0
        raise ValueError(f"Unknown KV codec: {self.codec}")

    def scale_bpd(self, head_dim: int = 128) -> float:
        if self.codec == "fp16":
            return 0.0
        # 1 FP16 scale per (token, head) across head_dim elements => 16 / head_dim bpd (0.125 @ d_h=128)
        return 16.0 / float(head_dim)

    def kv_bpd_eff(self, head_dim: int = 128) -> float:
        """Average effective bits per scalar across K and V combined."""
        s = self.scale_bpd(head_dim)
        k_eff = self.k_bpd_code + (0.0 if self.codec == "fp16" else s)
        v_eff = self.v_bpd_code + (0.0 if (self.codec == "fp16" or self.v_fp16_baseline) else s)
        return 0.5 * (k_eff + v_eff)

    def kv_mib_at_seq(
        self,
        seq_len: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> float:
        """Exact total KV-cache MiB across all layers for a single sequence of length seq_len."""
        n_sink = min(self.sink_tokens, seq_len) if self.codec != "fp16" else 0
        n_quant = max(seq_len - n_sink, 0)
        q_scalars = 2 * num_layers * n_quant * num_kv_heads * head_dim
        s_scalars = 2 * num_layers * n_sink * num_kv_heads * head_dim
        total_bytes = q_scalars * self.kv_bpd_eff(head_dim) / 8.0 + s_scalars * 2.0
        return total_bytes / (1024.0 * 1024.0)


def make_kv_config(name: str, pre_rotated_v: bool = False, lut_bits: int = 7) -> KVQuantConfig:
    """Factory for canonical Stage-1/Stage-3 KV-cache configurations."""
    if name == "fp16":
        return KVQuantConfig(codec="fp16", k_stages=0, v_stages=0, gammas=(), lut_bits=0)
    if name == "k4_0.5b":
        return KVQuantConfig(
            codec="k4_0.5b",
            k_stages=1,
            v_stages=1,
            gammas=(1.0,),
            lut_bits=lut_bits,
            pre_rotated_v=pre_rotated_v,
        )
    if name == "k4_1.0b":
        return KVQuantConfig(
            codec="k4_1.0b",
            k_stages=2,
            v_stages=2,
            gammas=(1.0, 0.75),
            lut_bits=lut_bits,
            pre_rotated_v=pre_rotated_v,
        )
    if name == "k4_1.5b":
        return KVQuantConfig(
            codec="k4_1.5b",
            k_stages=3,
            v_stages=3,
            gammas=(1.0, 0.75, 0.5625),
            lut_bits=lut_bits,
            pre_rotated_v=pre_rotated_v,
        )
    if name == "ms8d_2.0b":
        return KVQuantConfig(
            codec="ms8d_2.0b",
            k_stages=2,
            v_stages=2,
            gammas=(1.0, 0.62),
            lut_bits=lut_bits,
            pre_rotated_v=pre_rotated_v,
        )
    if name == "e8_2.0b_key_fp16v":
        return KVQuantConfig(
            codec="e8_2.0b_key",
            k_stages=2,
            v_stages=0,
            gammas=(1.0, 0.5),
            lut_bits=0,
            use_histogram_pv=False,
            v_fp16_baseline=True,
            pre_rotated_v=pre_rotated_v,
        )
    if name == "e8_2.0b_kv":
        return KVQuantConfig(
            codec="e8_2.0b_key",
            k_stages=2,
            v_stages=2,
            gammas=(1.0, 0.5),
            lut_bits=0,
            use_histogram_pv=False,
            v_fp16_baseline=False,
            pre_rotated_v=pre_rotated_v,
        )
    raise ValueError(f"Unknown KV config preset: {name}")


def _k4_codebook_from_masks(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct the exact 128-line antipodal Kerdock K(4) codebook [128, 16] with unit L2 norm rows.

    Row idx = 16 * r + j corresponds to (mask_r * H_16[j]) / 4 = FWHT_16_ortho(e_j) * mask_r.
    """
    masks = get_kerdock_masks(device=str(device)).to(dtype=dtype)  # [8, 16] in {-1, +1}
    eye16 = torch.eye(16, device=device, dtype=dtype)
    h16_ortho = fwht_last(eye16)  # [16, 16], rows are H_16[j] / 4
    # [8, 16, 16]: (r, j, coord) = masks[r, coord] * h16_ortho[j, coord]
    cb = masks[:, None, :] * h16_ortho[None, :, :]
    return cb.reshape(128, 16).contiguous()


def build_k4_query_lut(
    q_blocks: torch.Tensor,
    masks: torch.Tensor,
    lut_bits: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compile exact 128-entry K(4) query LUT via zero-multiply 8xFWHT16.

    Args:
        q_blocks: [..., G, 16] float32 query blocks.
        masks: [8, 16] +-1 Kerdock coset masks.
        lut_bits: 7 (Signed7Bit [-63,+63]), 8 ([-127,+127]), or 0 (exact float32).

    Returns:
        (lut_table [..., G, 128], lut_scale [..., G, 1]) where dequantized LUT is lut_table * lut_scale.
    """
    # q_masked: [..., G, 8, 16]
    q_masked = q_blocks.unsqueeze(-2) * masks.to(device=q_blocks.device, dtype=q_blocks.dtype)
    # 8x FWHT16: exact inner product <q, (mask_r * H_16[j]) / 4>
    lut_fp = fwht_last(q_masked).reshape(*q_blocks.shape[:-1], 128)
    if lut_bits <= 0:
        ones = torch.ones(*q_blocks.shape[:-1], 1, device=q_blocks.device, dtype=q_blocks.dtype)
        return lut_fp, ones

    qmax = float((1 << (lut_bits - 1)) - 1)  # 63 for Signed7Bit, 127 for Signed8Bit
    amax = lut_fp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    lut_q = torch.round(lut_fp / scale).clamp(-qmax, qmax)
    return lut_q, scale


def build_generic_query_lut(
    q_blocks: torch.Tensor,
    codebook: torch.Tensor,
    lut_bits: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compile a general M-entry antipodal query LUT [..., G, M] for any codebook [M, d_blk]."""
    lut_fp = torch.matmul(q_blocks, codebook.to(device=q_blocks.device, dtype=q_blocks.dtype).t())
    if lut_bits <= 0:
        ones = torch.ones(*q_blocks.shape[:-1], 1, device=q_blocks.device, dtype=q_blocks.dtype)
        return lut_fp, ones
    qmax = float((1 << (lut_bits - 1)) - 1)
    amax = lut_fp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    lut_q = torch.round(lut_fp / scale).clamp(-qmax, qmax)
    return lut_q, scale


def encode_antipodal_multistage(
    x_blocks: torch.Tensor,
    codebook: torch.Tensor,
    gammas: tuple[float, ...],
    beam: int = 4,
    cd_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode blocks [..., G, d_blk] into k-stage antipodal (indices, signs, scale).

    Per-head/group RMS normalization is factored cleanly out of the spherical code:
        x_hat_g = scale * sum_{m=0}^{k-1} gamma_m * sign_{g,m} * codebook[idx_{g,m}]

    Returns:
        indices: [..., G, k] int64 in [0, M-1]
        signs:   [..., G, k] float32 in {-1.0, +1.0}
        scale:   [..., 1, 1] float32 per-token-head optimal scalar scale
    """
    orig_shape = x_blocks.shape[:-2]
    g_cnt, d_blk = x_blocks.shape[-2], x_blocks.shape[-1]
    k_stages = len(gammas)
    x_fp = x_blocks.to(dtype=torch.float32)

    # Factor out per-(token, head) RMS scale normalized to exact multi-stage codebook RMS radius!
    flat_head = x_fp.reshape(-1, g_cnt * d_blk)
    rms = torch.sqrt(torch.mean(flat_head * flat_head, dim=-1, keepdim=True)).clamp_min(1e-8)
    cb_f = codebook.to(device=x_fp.device, dtype=torch.float32)
    cb_mean_n2 = float((cb_f * cb_f).sum(dim=-1).mean().item())
    c_rms = math.sqrt(max(sum(float(g) ** 2 for g in gammas) * cb_mean_n2, 1e-8))
    blk_norm_scale = rms * (math.sqrt(float(d_blk)) / c_rms)  # [N_heads, 1]
    x_norm = (x_fp.reshape(-1, g_cnt, d_blk) / blk_norm_scale.unsqueeze(-1)).reshape(-1, d_blk)

    cb = cb_f
    cs_list = [cb for _ in range(k_stages)]
    gamma_list = list(gammas)

    # Fast exact GPU-batched encoding via math-theorist's beam+CD pursuit when small enough,
    # or chunked to keep peak VRAM low on long S=4096 sequences.
    n_blk = x_norm.shape[0]
    chunk_sz = 65536
    idx_out = torch.empty((n_blk, k_stages), device=x_fp.device, dtype=torch.long)
    sgn_out = torch.empty((n_blk, k_stages), device=x_fp.device, dtype=torch.float32)
    recon_out = torch.empty_like(x_norm)

    for start in range(0, n_blk, chunk_sz):
        end = min(start + chunk_sz, n_blk)
        x_c = x_norm[start:end]
        codes_c, recon_c = _call_mstage_encoder(x_c, cs_list, gamma_list, beam=beam, cd_iters=cd_iters)
        # Signed antipodal code format: bit 7 (or sign) + index in [0, M-1]
        # _call_mstage_encoder returns (idx [B, k], sgn [B, k] in {-1, +1})
        idx_c, sgn_c = codes_c
        idx_out[start:end] = idx_c
        sgn_out[start:end] = sgn_c
        recon_out[start:end] = recon_c

    # Optimal scalar refit per (token, head) to eliminate radial shrinkage bias:
    # s* = <x, recon> / ||recon||^2
    recon_head = recon_out.reshape(-1, g_cnt * d_blk)
    num = torch.sum(flat_head * recon_head, dim=-1, keepdim=True)
    den = torch.sum(recon_head * recon_head, dim=-1, keepdim=True).clamp_min(1e-8)
    opt_scale = (num / den).to(dtype=torch.float16).to(dtype=torch.float32)

    indices = idx_out.reshape(*orig_shape, g_cnt, k_stages)
    signs = sgn_out.reshape(*orig_shape, g_cnt, k_stages)
    scale = opt_scale.reshape(*orig_shape, 1, 1)
    return indices, signs, scale


def _call_mstage_encoder(
    x: torch.Tensor,
    cs_list: list[torch.Tensor],
    gammas: list[float],
    beam: int,
    cd_iters: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Adapter calling encode_mstage_beam_cd and normalizing antipodal (idx, sgn) + recon."""
    res = encode_mstage_beam_cd(x, cs_list, gammas, beam=beam, cd_iters=cd_iters)
    # Support both tuple return conventions cleanly:
    # (codes_u8, recon) where bit7=sign (1 => negative), bits0..6=idx; or (idx, sgn, recon)
    if isinstance(res, tuple) and len(res) == 2:
        codes, recon = res
        if codes.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
            # Signed byte encoding: bit 7 is sign (1 => -1, 0 => +1), bits 0..6 is line id
            idx = (codes.to(torch.long) & 0x7F)
            sgn = torch.where((codes.to(torch.long) & 0x80) != 0, -1.0, 1.0).to(torch.float32)
            return (idx, sgn), recon.to(torch.float32)
    if isinstance(res, tuple) and len(res) == 3:
        idx, sgn, recon = res
        return (idx.to(torch.long), sgn.to(torch.float32)), recon.to(torch.float32)
    raise RuntimeError(f"Unexpected encode_mstage_beam_cd return structure: {type(res)}")


def k4_histogram_pv(
    probs: torch.Tensor,
    v_indices: torch.Tensor,
    v_signs: torch.Tensor,
    v_scales: torch.Tensor,
    gammas: tuple[float, ...],
    masks: torch.Tensor,
) -> torch.Tensor:
    """Exact K(4) Codebook-Histogram P @ V with ZERO per-token V dequantization in O(S).

    Algorithm (verified to <1e-6 FP32 / <1e-15 FP64 vs explicit dequant):
      1. Scatter-add signed weighted probabilities into 128-bin histogram H[B, H, Q, G, 128]:
             H[..., g, idx_{t,m}] += p_{q,t} * s_t * gamma_m * sgn_{t,m}
         (For batch-1 decode Q=1, this is strictly O(S * k) additions and zero multiplies on V!)
      2. Reshape H to [..., G, 8, 16], execute ONE 8xFWHT16 along dim -1,
         multiply by Kerdock coset masks [8, 16], and sum across the 8 cosets.

    Args:
        probs:     [B, H_q, Q, S] float32 softmax attention probabilities.
        v_indices: [B, H_q, S, G, k] int64 in [0, 127].
        v_signs:   [B, H_q, S, G, k] float32 in {-1.0, +1.0}.
        v_scales:  [B, H_q, S, 1, 1] float32 per-(token, head) scale.
        gammas:    tuple of k stage ratios (e.g. (1.0, 0.75) or (1.0, 0.75, 0.5625)).
        masks:     [8, 16] +-1 Kerdock masks.

    Returns:
        out: [B, H_q, Q, G * 16] float32 exact attention output.
    """
    bsz, n_heads, q_len, seq_len = probs.shape
    g_cnt = v_indices.shape[3]
    k_stages = v_indices.shape[4]
    device = probs.device

    hist = torch.zeros((bsz, n_heads, q_len, g_cnt, 128), device=device, dtype=torch.float32)
    gamma_t = torch.tensor(gammas, device=device, dtype=torch.float32)  # [k]

    # Exact O(S) accumulation per stage m.
    # For Q == 1 (batch-1 decode), scatter_add_ directly without materializing [Q, S, G] beyond Q=1.
    # For prefill/eval Q > 1, process in query tiles to keep VRAM bounded on S=4096!
    q_tile = 256 if q_len > 256 else q_len
    s_weights = v_scales.squeeze(-1).squeeze(-1)  # [B, H, S]

    for m in range(k_stages):
        idx_m = v_indices[:, :, :, :, m]  # [B, H, S, G]
        sgn_m = v_signs[:, :, :, :, m] * (gamma_t[m] * s_weights.unsqueeze(-1))  # [B, H, S, G]
        for q0 in range(0, q_len, q_tile):
            q1 = min(q0 + q_tile, q_len)
            p_blk = probs[:, :, q0:q1, :]  # [B, H, Qt, S]
            # Weighted contributions: [B, H, Qt, S, G] -> scatter into [B, H, Qt, G, 128]
            # Note: for Qt == 1 (decode), contrib is [B, H, 1, S, G] -> transpose to [B, H, 1, G, S]
            contrib = p_blk.unsqueeze(-1) * sgn_m.unsqueeze(2)  # [B, H, Qt, S, G]
            contrib_t = contrib.permute(0, 1, 2, 4, 3).contiguous()  # [B, H, Qt, G, S]
            idx_exp = idx_m.permute(0, 1, 3, 2).unsqueeze(2).expand(bsz, n_heads, q1 - q0, g_cnt, seq_len)
            hist[:, :, q0:q1, :, :].scatter_add_(dim=-1, index=idx_exp, src=contrib_t)

    # Single O(1) 8xFWHT16 synthesis per 16D subspace!
    h_cosets = hist.reshape(bsz, n_heads, q_len, g_cnt, 8, 16)
    synth = fwht_last(h_cosets) * masks.to(device=device, dtype=torch.float32)
    out = synth.sum(dim=-2).reshape(bsz, n_heads, q_len, g_cnt * 16)
    return out


def generic_histogram_pv(
    probs: torch.Tensor,
    v_indices: torch.Tensor,
    v_signs: torch.Tensor,
    v_scales: torch.Tensor,
    gammas: tuple[float, ...],
    codebook: torch.Tensor,
) -> torch.Tensor:
    """Exact M-bin Codebook-Histogram P @ V for general antipodal codebooks (e.g., 8D-MultiShell-128)."""
    bsz, n_heads, q_len, seq_len = probs.shape
    g_cnt = v_indices.shape[3]
    k_stages = v_indices.shape[4]
    m_size, d_blk = codebook.shape
    device = probs.device

    hist = torch.zeros((bsz, n_heads, q_len, g_cnt, m_size), device=device, dtype=torch.float32)
    gamma_t = torch.tensor(gammas, device=device, dtype=torch.float32)
    s_weights = v_scales.squeeze(-1).squeeze(-1)  # [B, H, S]
    q_tile = 256 if q_len > 256 else q_len

    for m in range(k_stages):
        idx_m = v_indices[:, :, :, :, m]  # [B, H, S, G]
        sgn_m = v_signs[:, :, :, :, m] * (gamma_t[m] * s_weights.unsqueeze(-1))  # [B, H, S, G]
        for q0 in range(0, q_len, q_tile):
            q1 = min(q0 + q_tile, q_len)
            p_blk = probs[:, :, q0:q1, :]
            contrib_t = (p_blk.unsqueeze(-1) * sgn_m.unsqueeze(2)).permute(0, 1, 2, 4, 3).contiguous()
            idx_exp = idx_m.permute(0, 1, 3, 2).unsqueeze(2).expand(bsz, n_heads, q1 - q0, g_cnt, seq_len)
            hist[:, :, q0:q1, :, :].scatter_add_(dim=-1, index=idx_exp, src=contrib_t)

    # Single O(1) codebook synthesis: [B, H, Q, G, M] @ [M, d_blk] -> [B, H, Q, G * d_blk]
    out = torch.matmul(hist, codebook.to(device=device, dtype=torch.float32))
    return out.reshape(bsz, n_heads, q_len, g_cnt * d_blk)


def q_lut_k_scores(
    q_lut: torch.Tensor,
    q_lut_scale: torch.Tensor,
    k_indices: torch.Tensor,
    k_signs: torch.Tensor,
    k_scales: torch.Tensor,
    gammas: tuple[float, ...],
) -> torch.Tensor:
    """Strategy-B asymmetric Q-LUT K-cache scoring: Q @ K^T without K dequantization.

    Args:
        q_lut:       [B, H_q, Q, G, M] (int-quantized float or exact float32)
        q_lut_scale: [B, H_q, Q, G, 1]
        k_indices:   [B, H_q, S, G, k]
        k_signs:     [B, H_q, S, G, k]
        k_scales:    [B, H_q, S, 1, 1]
        gammas:      stage weights

    Returns:
        scores: [B, H_q, Q, S] float32 inner products <q, k_hat>.
    """
    bsz, n_heads, q_len, g_cnt, _ = q_lut.shape
    seq_len = k_indices.shape[2]
    k_stages = k_indices.shape[4]
    device = q_lut.device

    scores = torch.zeros((bsz, n_heads, q_len, seq_len), device=device, dtype=torch.float32)
    gamma_t = torch.tensor(gammas, device=device, dtype=torch.float32)

    # Tile over Q to keep memory small on S=4096
    q_tile = 64 if q_len > 64 else q_len
    k_scale_flat = k_scales.squeeze(-1).squeeze(-1)  # [B, H, S]

    for q0 in range(0, q_len, q_tile):
        q1 = min(q0 + q_tile, q_len)
        qt = q1 - q0
        # [B, H, Qt, G, M]
        lut_blk = q_lut[:, :, q0:q1, :, :]
        sc_blk = q_lut_scale[:, :, q0:q1, :, 0]  # [B, H, Qt, G]
        acc_total = torch.zeros((bsz, n_heads, qt, seq_len), device=device, dtype=torch.float32)

        for m in range(k_stages):
            idx_m = k_indices[:, :, :, :, m].permute(0, 1, 3, 2)  # [B, H, G, S]
            sgn_m = k_signs[:, :, :, :, m].permute(0, 1, 3, 2)  # [B, H, G, S]
            idx_exp = idx_m.unsqueeze(2).expand(bsz, n_heads, qt, g_cnt, seq_len)
            # Gather: [B, H, Qt, G, S]
            vals = torch.gather(lut_blk, dim=-1, index=idx_exp)
            vals = vals * sgn_m.unsqueeze(2)
            # Apply per-subspace LUT scale, sum across subspaces G
            stage_sum = (vals * sc_blk.unsqueeze(-1)).sum(dim=-2)  # [B, H, Qt, S]
            acc_total = acc_total + gamma_t[m] * stage_sum

        scores[:, :, q0:q1, :] = acc_total * k_scale_flat.unsqueeze(2)

    return scores


def _tiled_qlut_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: KVQuantConfig,
    cb: torch.Tensor,
    gammas_k: tuple[float, ...],
    gammas_v: tuple[float, ...],
    masks: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    bk_rope: torch.Tensor | None = None,
    sink_tokens: int = 0,
) -> torch.Tensor:
    """Exact tiled Signed-LUT Q@K^T + GQA P@V with O(q_tile * S) VRAM (zero [B, Hq, S, S] allocation).

    Algebraically identical (< 1e-4 FP32) to `q_lut_k_scores` + `k4_histogram_pv`/`generic_histogram_pv`
    by contracting the exact quantized query LUT `[B, Hkv, rep*qt, G*M]` against the sparse one-hot
    key code indicator matrix `[B, Hkv, S, G*M]` on Tensor Cores, while folding `RoPE(k_bias, s)` and
    causal masking strictly per `q_tile` slice!
    """
    bsz, n_heads, q_len, d_h = q.shape
    n_kv_heads = k.shape[1]
    seq_len = k.shape[2]
    gqa_rep = n_heads // n_kv_heads if n_heads != n_kv_heads else 1
    d_blk = int(cb.shape[1])
    m_size = int(cb.shape[0])
    g_cnt = d_h // d_blk
    inv_sqrt_d = 1.0 / math.sqrt(float(d_h))
    device = q.device

    q_rot = fwht_last(q.float())
    k_rot = fwht_last(k.float())
    v_rot = v.float() if cfg.pre_rotated_v else fwht_last(v.float())

    k_idx, k_sgn, k_sc = encode_antipodal_multistage(
        k_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
        cb,
        gammas_k,
        beam=cfg.beam,
        cd_iters=cfg.cd_iters,
    )

    s_n = min(sink_tokens, seq_len) if sink_tokens > 0 else 0
    if cfg.v_fp16_baseline:
        v_hat = v_rot
    else:
        v_idx, v_sgn, v_sc = encode_antipodal_multistage(
            v_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
            cb,
            gammas_v,
            beam=cfg.beam,
            cd_iters=cfg.cd_iters,
        )
        v_hat = _reconstruct_antipodal(v_idx, v_sgn, v_sc, gammas_v, cb).reshape(bsz, n_kv_heads, seq_len, d_h)
        if s_n > 0:
            v_hat[:, :, :s_n, :] = v_rot[:, :, :s_n, :]
        del v_idx, v_sgn, v_sc

    # Build bounded one-hot key code matrix [B, Hkv, S, G*M] in FP16 (values strictly in [-2.5, +2.5] -> zero overflow)
    k_oh = torch.zeros((bsz, n_kv_heads, seq_len, g_cnt, m_size), device=device, dtype=torch.float32)
    for m_i, gm in enumerate(gammas_k):
        w_m = k_sgn[..., m_i] * float(gm)
        k_oh.scatter_add_(dim=-1, index=k_idx[..., m_i].unsqueeze(-1), src=w_m.unsqueeze(-1))
    k_oh_f16 = k_oh.reshape(bsz, n_kv_heads, seq_len, g_cnt * m_size).to(torch.float16)
    del k_oh, k_idx, k_sgn

    # k_sc_row: [B, Hkv, 1, S] multiplied after matmul (exact FP32 dynamic range!)
    k_sc_row = k_sc.squeeze(-1).squeeze(-1).unsqueeze(2) * inv_sqrt_d  # [B, Hkv, 1, S]
    k_sink = k_rot[:, :, :s_n, :] if s_n > 0 else None
    q_tile = max(16, (256 if seq_len >= 4096 else 512) // max(bsz, 1))
    diag_off = seq_len - q_len

    out_rot = torch.empty((bsz, n_heads, q_len, d_h), device=device, dtype=torch.float32)
    k_pos = torch.arange(seq_len, device=device).unsqueeze(0) if (is_causal and attn_mask is None and q_len > 1) else None

    for q0 in range(0, q_len, q_tile):
        q1 = min(q0 + q_tile, q_len)
        qt = q1 - q0
        q_blk = q_rot[:, :, q0:q1, :]  # [B, Hq, qt, D]
        q_blocks = q_blk.reshape(bsz, n_heads, qt, g_cnt, d_blk)
        if masks is not None:
            q_lut, q_sc = build_k4_query_lut(q_blocks, masks, lut_bits=cfg.lut_bits)
        else:
            q_lut, q_sc = build_generic_query_lut(q_blocks, cb, lut_bits=cfg.lut_bits)

        # Normalize per-query row before FP16 Tensor Core GEMM (zero underflow/overflow!)
        q_eff = (q_lut * q_sc).reshape(bsz, n_kv_heads, gqa_rep * qt, g_cnt * m_size)
        q_row_max = q_eff.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        q_f16 = (q_eff / q_row_max).to(torch.float16)
        del q_lut, q_sc, q_eff

        scores_g = torch.matmul(q_f16, k_oh_f16.transpose(-1, -2)).to(torch.float32)
        del q_f16
        scores_g.mul_(q_row_max).mul_(k_sc_row)

        if k_sink is not None:
            q_blk_g = q_blk.reshape(bsz, n_kv_heads, gqa_rep * qt, d_h)
            scores_g[:, :, :, :s_n] = torch.matmul(q_blk_g, k_sink.transpose(-1, -2)) * inv_sqrt_d

        if bk_rope is not None:
            q_orig_g = q[:, :, q0:q1, :].float().reshape(bsz, n_kv_heads, gqa_rep * qt, d_h)
            scores_g.add_(torch.matmul(q_orig_g, bk_rope.transpose(-1, -2)) * inv_sqrt_d)

        scores = scores_g.reshape(bsz, n_heads, qt, seq_len)
        if attn_mask is not None:
            m_sl = attn_mask[:, :, q0:q1, :] if attn_mask.shape[2] > 1 else attn_mask
            if m_sl.dtype == torch.bool:
                scores.masked_fill_(~m_sl, float("-inf"))
            else:
                scores.add_(m_sl.to(device=device, dtype=torch.float32))
        elif k_pos is not None:
            q_pos = torch.arange(q0, q1, device=device).unsqueeze(1) + diag_off
            scores.masked_fill_(k_pos > q_pos, float("-inf"))

        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        del scores, scores_g
        out_t = torch.matmul(probs.reshape(bsz, n_kv_heads, gqa_rep * qt, seq_len), v_hat)
        out_rot[:, :, q0:q1, :] = out_t.reshape(bsz, n_heads, qt, d_h)
        del probs, out_t

    del k_oh_f16, v_hat
    out = out_rot if cfg.pre_rotated_v else fwht_last(out_rot)
    return out.to(dtype=q.dtype)


def quantized_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: KVQuantConfig,
    attn_mask: torch.Tensor | None = None,
    codebook_cache: dict[str, Any] | None = None,
    sink_tokens: int = 0,
    return_probs: bool = True,
    is_causal: bool = False,
    bk_rope: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in quantized scaled dot-product attention returning (output, attn_probs).

    Inputs q, k, v have shape [B, H_q, Q/S, d_h] (after GQA repeat_kv and post-RoPE).
    For K(4) and 8D-MultiShell, applies online per-head FWHT to Q and K (and V unless pre_rotated_v=True),
    encodes K & V, scores Q @ K^T via Strategy-B LUT, and computes P @ V via exact Histogram P @ V!
    """
    bsz, n_heads, q_len, d_h = q.shape
    n_kv_heads = k.shape[1]
    seq_len = k.shape[2]
    gqa_rep = n_heads // n_kv_heads if n_heads != n_kv_heads else 1
    inv_sqrt_d = 1.0 / math.sqrt(float(d_h))
    cache = codebook_cache if codebook_cache is not None else {}

    if cfg.codec == "fp16":
        k_f = k.float().repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else k.float()
        v_f = v.float().repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v.float()
        scores = torch.matmul(q.float(), k_f.transpose(-1, -2)) * inv_sqrt_d
        if attn_mask is not None:
            scores = scores + attn_mask.to(device=scores.device, dtype=torch.float32)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        out = torch.matmul(probs, v_f).to(dtype=q.dtype)
        return out, probs

    device = q.device

    if cfg.codec.startswith("k4"):
        d_blk = 16
        assert d_h % d_blk == 0, f"head_dim {d_h} must be divisible by 16 for K(4)"
        g_cnt = d_h // d_blk
        if "k4_masks" not in cache:
            cache["k4_masks"] = get_kerdock_masks(device=str(device)).to(torch.float32)
            cache["k4_cb"] = _k4_codebook_from_masks(device, torch.float32)
        masks: torch.Tensor = cache["k4_masks"]
        cb: torch.Tensor = cache["k4_cb"]

        if (not return_probs) and (q_len > 16 or not cfg.use_histogram_pv):
            out_fast = _tiled_qlut_kv_attention(
                q=q,
                k=k,
                v=v,
                cfg=cfg,
                cb=cb,
                gammas_k=cfg.gammas[: cfg.k_stages],
                gammas_v=cfg.gammas[: cfg.v_stages],
                masks=masks,
                attn_mask=attn_mask,
                is_causal=is_causal,
                bk_rope=bk_rope,
                sink_tokens=sink_tokens,
            )
            return out_fast, None

        # Encode K/V on unique n_kv_heads BEFORE GQA expansion (6x faster on GQA models, bit-identical!)
        q_rot = fwht_last(q.float())
        k_rot = fwht_last(k.float())
        v_rot = v.float() if cfg.pre_rotated_v else fwht_last(v.float())

        k_idx, k_sgn, k_sc = encode_antipodal_multistage(
            k_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
            cb,
            cfg.gammas[: cfg.k_stages],
            beam=cfg.beam,
            cd_iters=cfg.cd_iters,
        )
        if gqa_rep > 1:
            k_idx = k_idx.repeat_interleave(gqa_rep, dim=1)
            k_sgn = k_sgn.repeat_interleave(gqa_rep, dim=1)
            k_sc = k_sc.repeat_interleave(gqa_rep, dim=1)
        q_lut, q_sc = build_k4_query_lut(
            q_rot.reshape(bsz, n_heads, q_len, g_cnt, d_blk),
            masks,
            lut_bits=cfg.lut_bits,
        )
        scores = q_lut_k_scores(q_lut, q_sc, k_idx, k_sgn, k_sc, cfg.gammas[: cfg.k_stages]) * inv_sqrt_d
        del q_lut, q_sc
        if sink_tokens > 0:
            s_n = min(sink_tokens, seq_len)
            k_sink = k_rot[:, :, :s_n, :]
            k_sink_exp = k_sink.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else k_sink
            scores[:, :, :, :s_n] = torch.matmul(q_rot, k_sink_exp.transpose(-1, -2)) * inv_sqrt_d
        if attn_mask is not None:
            scores.add_(attn_mask.to(device=device, dtype=torch.float32))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        del scores

        if cfg.v_fp16_baseline:
            v_exp = v_rot.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v_rot
            out_rot = torch.matmul(probs, v_exp)
        else:
            v_idx, v_sgn, v_sc = encode_antipodal_multistage(
                v_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
                cb,
                cfg.gammas[: cfg.v_stages],
                beam=cfg.beam,
                cd_iters=cfg.cd_iters,
            )
            if gqa_rep > 1:
                v_idx = v_idx.repeat_interleave(gqa_rep, dim=1)
                v_sgn = v_sgn.repeat_interleave(gqa_rep, dim=1)
                v_sc = v_sc.repeat_interleave(gqa_rep, dim=1)
            probs_q = probs
            out_sink: torch.Tensor | None = None
            if sink_tokens > 0:
                s_n = min(sink_tokens, seq_len)
                v_sink = v_rot[:, :, :s_n, :]
                v_sink_exp = v_sink.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v_sink
                out_sink = torch.matmul(probs[:, :, :, :s_n], v_sink_exp)
                if return_probs:
                    probs_q = probs.clone()
                probs_q[:, :, :, :s_n] = 0.0
            # Histogram P@V is algebraically identical (<1e-6) to probs @ v_hat; use O(1)-VRAM matmul
            # for long-sequence prefill/PPL eval (q_len > 256) and exact scatter histogram for decode/tests!
            if cfg.use_histogram_pv and q_len <= 16:
                out_rot = k4_histogram_pv(probs_q, v_idx, v_sgn, v_sc, cfg.gammas[: cfg.v_stages], masks)
            else:
                v_hat = _reconstruct_antipodal(v_idx, v_sgn, v_sc, cfg.gammas[: cfg.v_stages], cb)
                out_rot = torch.matmul(probs_q, v_hat.reshape(bsz, n_heads, seq_len, d_h))
                del v_hat
            if out_sink is not None:
                out_rot = out_rot + out_sink

        out = out_rot if cfg.pre_rotated_v else fwht_last(out_rot)
        return out.to(dtype=q.dtype), (probs if return_probs else None)

    if cfg.codec == "ms8d_2.0b":
        d_blk = 8
        assert d_h % d_blk == 0, f"head_dim {d_h} must be divisible by 8 for 8D-MultiShell"
        g_cnt = d_h // d_blk
        if "ms8d_cb" not in cache:
            from pathlib import Path

            cs_list, g_list, _ = load_or_train_multishell(
                "8D-MultiShell-128",
                cache_dir=Path("results/codebooks_trained"),
                device=str(device),
            )
            cache["ms8d_cb"] = cs_list[0].to(device=device, dtype=torch.float32)
            cache["ms8d_gammas"] = tuple(float(x) for x in g_list)
        cb_ms: torch.Tensor = cache["ms8d_cb"]
        gammas_ms: tuple[float, ...] = cache["ms8d_gammas"]

        if (not return_probs) and (q_len > 16 or not cfg.use_histogram_pv):
            out_fast = _tiled_qlut_kv_attention(
                q=q,
                k=k,
                v=v,
                cfg=cfg,
                cb=cb_ms,
                gammas_k=gammas_ms,
                gammas_v=gammas_ms,
                masks=None,
                attn_mask=attn_mask,
                is_causal=is_causal,
                bk_rope=bk_rope,
                sink_tokens=sink_tokens,
            )
            return out_fast, None

        q_rot = fwht_last(q.float())
        k_rot = fwht_last(k.float())
        v_rot = v.float() if cfg.pre_rotated_v else fwht_last(v.float())

        k_idx, k_sgn, k_sc = encode_antipodal_multistage(
            k_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
            cb_ms,
            gammas_ms,
            beam=cfg.beam,
            cd_iters=cfg.cd_iters,
        )
        if gqa_rep > 1:
            k_idx = k_idx.repeat_interleave(gqa_rep, dim=1)
            k_sgn = k_sgn.repeat_interleave(gqa_rep, dim=1)
            k_sc = k_sc.repeat_interleave(gqa_rep, dim=1)
        q_lut, q_sc = build_generic_query_lut(
            q_rot.reshape(bsz, n_heads, q_len, g_cnt, d_blk),
            cb_ms,
            lut_bits=cfg.lut_bits,
        )
        scores = q_lut_k_scores(q_lut, q_sc, k_idx, k_sgn, k_sc, gammas_ms) * inv_sqrt_d
        del q_lut, q_sc
        if sink_tokens > 0:
            s_n = min(sink_tokens, seq_len)
            k_sink = k_rot[:, :, :s_n, :]
            k_sink_exp = k_sink.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else k_sink
            scores[:, :, :, :s_n] = torch.matmul(q_rot, k_sink_exp.transpose(-1, -2)) * inv_sqrt_d
        if attn_mask is not None:
            scores.add_(attn_mask.to(device=device, dtype=torch.float32))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        del scores

        v_idx, v_sgn, v_sc = encode_antipodal_multistage(
            v_rot.reshape(bsz, n_kv_heads, seq_len, g_cnt, d_blk),
            cb_ms,
            gammas_ms,
            beam=cfg.beam,
            cd_iters=cfg.cd_iters,
        )
        if gqa_rep > 1:
            v_idx = v_idx.repeat_interleave(gqa_rep, dim=1)
            v_sgn = v_sgn.repeat_interleave(gqa_rep, dim=1)
            v_sc = v_sc.repeat_interleave(gqa_rep, dim=1)
        probs_q = probs
        out_sink_ms: torch.Tensor | None = None
        if sink_tokens > 0:
            s_n = min(sink_tokens, seq_len)
            v_sink = v_rot[:, :, :s_n, :]
            v_sink_exp = v_sink.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v_sink
            out_sink_ms = torch.matmul(probs[:, :, :, :s_n], v_sink_exp)
            if return_probs:
                probs_q = probs.clone()
            probs_q[:, :, :, :s_n] = 0.0
        if cfg.use_histogram_pv and q_len <= 16:
            out_rot = generic_histogram_pv(probs_q, v_idx, v_sgn, v_sc, gammas_ms, cb_ms)
        else:
            v_hat = _reconstruct_antipodal(v_idx, v_sgn, v_sc, gammas_ms, cb_ms)
            out_rot = torch.matmul(probs_q, v_hat.reshape(bsz, n_heads, seq_len, d_h))
            del v_hat
        if out_sink_ms is not None:
            out_rot = out_rot + out_sink_ms

        out = out_rot if cfg.pre_rotated_v else fwht_last(out_rot)
        return out.to(dtype=q.dtype), (probs if return_probs else None)

    if cfg.codec == "e8_2.0b_key":
        # Literature baseline (arXiv:2610.15384): online 2-bit E8 lattice keys + asymmetric scoring
        q_rot = fwht_last(q.float())
        k_rot = fwht_last(k.float())
        v_rot = v.float() if cfg.pre_rotated_v else fwht_last(v.float())

        k_hat = _quantize_e8_head(k_rot, rate_bpd=2.0)
        if sink_tokens > 0:
            s_n = min(sink_tokens, seq_len)
            k_hat[:, :, :s_n, :] = k_rot[:, :, :s_n, :]
        if gqa_rep > 1:
            k_hat = k_hat.repeat_interleave(gqa_rep, dim=1)
        scores = torch.matmul(q_rot, k_hat.transpose(-1, -2)) * inv_sqrt_d
        if attn_mask is not None:
            scores = scores + attn_mask.to(device=device, dtype=torch.float32)
        probs = F.softmax(scores, dim=-1, dtype=torch.float32)

        if cfg.v_fp16_baseline:
            v_exp = v_rot.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v_rot
            out_rot = torch.matmul(probs, v_exp)
        else:
            v_hat = _quantize_e8_head(v_rot, rate_bpd=2.0)
            if sink_tokens > 0:
                s_n = min(sink_tokens, seq_len)
                v_hat[:, :, :s_n, :] = v_rot[:, :, :s_n, :]
            if gqa_rep > 1:
                v_hat = v_hat.repeat_interleave(gqa_rep, dim=1)
            out_rot = torch.matmul(probs, v_hat)

        out = out_rot if cfg.pre_rotated_v else fwht_last(out_rot)
        return out.to(dtype=q.dtype), probs

    raise ValueError(f"Unsupported KV codec: {cfg.codec}")


def _reconstruct_antipodal(
    indices: torch.Tensor,
    signs: torch.Tensor,
    scales: torch.Tensor,
    gammas: tuple[float, ...],
    codebook: torch.Tensor,
) -> torch.Tensor:
    """Explicit reconstruction of k-stage antipodal tensor for unit-test parity verification."""
    cb = codebook.to(device=indices.device, dtype=torch.float32)
    out = torch.zeros((*indices.shape[:-1], cb.shape[1]), device=indices.device, dtype=torch.float32)
    for m, gm in enumerate(gammas):
        vecs = cb[indices[..., m]] * signs[..., m].unsqueeze(-1)
        out = out + float(gm) * vecs
    return out * scales


def _quantize_e8_head(x_rot: torch.Tensor, rate_bpd: float = 2.0) -> torch.Tensor:
    """Per-(token, head) normalized Strict-NV-E8 2-bit quantization for arXiv:2610.15384 baseline."""
    orig = x_rot.shape
    d_h = orig[-1]
    flat = x_rot.reshape(-1, d_h)
    rms = torch.sqrt(torch.mean(flat * flat, dim=-1, keepdim=True)).clamp_min(1e-8)
    x_norm = (flat / rms).reshape(-1, 8)
    q_nv = strict_nv_quantize(x_norm, lattice="E8", rate_bpd=rate_bpd)
    assert isinstance(q_nv, torch.Tensor)
    q_norm = q_nv.reshape(-1, d_h)
    # Optimal scalar refit per (token, head)
    num = torch.sum(flat * q_norm, dim=-1, keepdim=True)
    den = torch.sum(q_norm * q_norm, dim=-1, keepdim=True).clamp_min(1e-8)
    s_opt = (num / den).to(torch.float16).to(torch.float32)
    return (q_norm * s_opt).reshape(orig)


def make_causal_additive_mask(
    q_len: int,
    k_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard upper-triangular causal additive mask [1, 1, q_len, k_len]."""
    mask = torch.full((q_len, k_len), float("-inf"), device=device, dtype=dtype)
    # Support offset when q_len < k_len (incremental decode)
    diag = k_len - q_len
    mask = torch.triu(mask, diagonal=diag + 1)
    return mask.unsqueeze(0).unsqueeze(0)


class QuantizedAttentionHookContext:
    """Context manager monkey-patching HF eager/sdpa attention call for quantized KV evaluation.

    Works cleanly across Qwen2, Llama, and SmolLM2 decoder attention layers without modifying HF source.
    Records optional per-layer softmax probability tensors when a telemetry callback is attached.
    """

    def __init__(
        self,
        model: nn.Module,
        kv_cfg: KVQuantConfig,
        on_attn_probs: Any | None = None,
    ) -> None:
        self.model = model
        self.kv_cfg = kv_cfg
        self.on_attn_probs = on_attn_probs
        self._orig_sdpa: Any = None
        self._layer_counter = 0
        self._codebook_cache: dict[str, Any] = {}
        self._rope_kbias_cache: dict[tuple[int, int], torch.Tensor | None] = {}
        self._k_biases: list[torch.Tensor | None] = []
        self._rotary_emb: Any = None
        inner = getattr(model, "model", model)
        layers = getattr(inner, "layers", None)
        self._rotary_emb = getattr(inner, "rotary_emb", None)
        if layers is not None:
            for lyr in layers:
                sa = getattr(lyr, "self_attn", None)
                kp = getattr(sa, "k_proj", None) if sa is not None else None
                kb = getattr(kp, "bias", None) if kp is not None else None
                self._k_biases.append(kb.detach() if isinstance(kb, torch.Tensor) else None)

    def _get_rope_kbias(self, layer_i: int, seq_len: int, n_kv: int, d_h: int, device: torch.device) -> torch.Tensor | None:
        if not self.kv_cfg.split_k_bias or self._rotary_emb is None or not self._k_biases:
            return None
        li = layer_i % len(self._k_biases)
        kb = self._k_biases[li]
        if kb is None:
            return None
        n_kv_real = kb.numel() // d_h
        ckey = (li, seq_len)
        b_rope = self._rope_kbias_cache.get(ckey)
        if b_rope is None:
            pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
            dummy = torch.zeros((1, seq_len, d_h), device=device, dtype=torch.float32)
            cos, sin = self._rotary_emb(dummy, pos_ids)
            cos = cos.unsqueeze(1).to(torch.float32)  # [1, 1, S, d_h]
            sin = sin.unsqueeze(1).to(torch.float32)
            b_exp = kb.to(device=device, dtype=torch.float32).view(1, n_kv_real, 1, d_h).expand(1, n_kv_real, seq_len, d_h)
            half = d_h // 2
            b_rot_half = torch.cat((-b_exp[..., half:], b_exp[..., :half]), dim=-1)
            b_rope = (b_exp * cos + b_rot_half * sin).contiguous()
            if len(self._rope_kbias_cache) >= 64:
                self._rope_kbias_cache.clear()
            self._rope_kbias_cache[ckey] = b_rope
        if n_kv != n_kv_real and n_kv % n_kv_real == 0:
            return b_rope.repeat_interleave(n_kv // n_kv_real, dim=1)
        return b_rope

    def __enter__(self) -> QuantizedAttentionHookContext:
        if self.kv_cfg.codec == "fp16" and self.on_attn_probs is None:
            return self

        self._orig_sdpa = F.scaled_dot_product_attention
        ctx = self

        def _patched_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: float | None = None,
            enable_gqa: bool = False,
        ) -> torch.Tensor:
            q_in, k_in, v_in = query, key, value
            # Deduplicate pre-expanded GQA heads (when HF ran repeat_kv for attn_mask != None!) -> 6x-8x faster!
            v_for_q = v_in
            k_dedup = k_in
            if ctx.kv_cfg.codec != "fp16" and ctx._k_biases:
                kb0 = ctx._k_biases[ctx._layer_counter % len(ctx._k_biases)]
                if kb0 is not None:
                    n_kv_real = kb0.numel() // int(k_in.shape[3])
                    if int(k_in.shape[1]) > n_kv_real and (int(k_in.shape[1]) % n_kv_real == 0):
                        gqa_step = int(k_in.shape[1]) // n_kv_real
                        k_dedup = k_in[:, ::gqa_step].contiguous()
                        v_for_q = v_in[:, ::gqa_step].contiguous()

            need_p = ctx.on_attn_probs is not None
            use_tiled_fast = (
                (not need_p)
                and (q_in.shape[2] > 16 or not ctx.kv_cfg.use_histogram_pv)
                and (ctx.kv_cfg.codec.startswith("k4") or ctx.kv_cfg.codec == "ms8d_2.0b")
            )

            # Exact RoPE(k_proj.bias, s) decomposition for quantized KV (0 KV cache bytes!)
            k_for_q = k_dedup
            bk_rope_tiled: torch.Tensor | None = None
            eff_mask = attn_mask
            if ctx.kv_cfg.codec != "fp16" and ctx.kv_cfg.split_k_bias:
                bk_rope = ctx._get_rope_kbias(
                    ctx._layer_counter, int(k_dedup.shape[2]), int(k_dedup.shape[1]), int(k_dedup.shape[3]), k_dedup.device
                )
                if bk_rope is not None:
                    k_for_q = (k_dedup.float() - bk_rope).to(dtype=k_dedup.dtype)
                    if use_tiled_fast:
                        # Pass unexpanded [1, Hkv, S, D] bk_rope directly into tiled SDPA (avoids 3.8 GiB S=4096 mask!)
                        bk_rope_tiled = bk_rope
                    else:
                        rep = int(q_in.shape[1]) // int(k_dedup.shape[1])
                        bk_exp = bk_rope.repeat_interleave(rep, dim=1) if rep > 1 else bk_rope
                        bias_scores = torch.matmul(q_in.float(), bk_exp.transpose(-1, -2)) * (float(q_in.shape[-1]) ** -0.5)
                        if is_causal and eff_mask is None and q_in.shape[2] > 1:
                            eff_mask = make_causal_additive_mask(
                                q_in.shape[2], k_in.shape[2], device=q_in.device, dtype=torch.float32
                            )
                        elif eff_mask is not None and eff_mask.dtype == torch.bool:
                            eff_mask = torch.where(
                                eff_mask,
                                torch.zeros(1, device=q_in.device, dtype=torch.float32),
                                torch.full((1,), float("-inf"), device=q_in.device, dtype=torch.float32),
                            )
                        eff_mask = bias_scores if eff_mask is None else (eff_mask.to(torch.float32) + bias_scores)

            if not use_tiled_fast:
                if is_causal and eff_mask is None and q_in.shape[2] > 1:
                    eff_mask = make_causal_additive_mask(
                        q_in.shape[2], k_in.shape[2], device=q_in.device, dtype=torch.float32
                    )
                elif eff_mask is not None and eff_mask.dtype == torch.bool:
                    eff_mask = torch.where(
                        eff_mask,
                        torch.zeros(1, device=q_in.device, dtype=torch.float32),
                        torch.full((1,), float("-inf"), device=q_in.device, dtype=torch.float32),
                    )

            # StreamingLLM sink tokens (first 4 positions kept exact FP16; +0.015 bpd at S=4096)
            sink_n = ctx.kv_cfg.sink_tokens if (ctx.kv_cfg.codec != "fp16" and k_dedup.shape[2] > 8) else 0
            out, probs = quantized_sdpa(
                q_in,
                k_for_q,
                v_for_q,
                ctx.kv_cfg,
                attn_mask=eff_mask,
                codebook_cache=ctx._codebook_cache,
                sink_tokens=sink_n,
                return_probs=need_p,
                is_causal=is_causal,
                bk_rope=bk_rope_tiled,
            )
            if ctx.on_attn_probs is not None and probs is not None:
                ctx.on_attn_probs(ctx._layer_counter, probs)
            ctx._layer_counter += 1
            return out

        setattr(F, "scaled_dot_product_attention", _patched_sdpa)
        return self

    def reset_layer_counter(self) -> None:
        self._layer_counter = 0

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._orig_sdpa is not None:
            setattr(F, "scaled_dot_product_attention", self._orig_sdpa)
            self._orig_sdpa = None


def load_reference_e8_codebook(device: str = "cuda") -> torch.Tensor:
    """Convenience helper verifying E8Q-FS codebook availability from spherical_codes_frontier."""
    cb, _ = load_codebook("E8Q-FS_8d_1.000b", device=device)
    return cb
