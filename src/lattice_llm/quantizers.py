"""Multi-stage residual spherical quantizers, 56B Dual-Bent K(4) algebra, strict NV lattices, and LUT GEMV."""

from __future__ import annotations

import importlib
import math
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lattice_llm.codebooks import (
    build_kerdock_k4_lines,
    load_codebook,
    load_or_train_multishell,
)
from lattice_llm.rescaling import (
    block_ldlq_quantize_indexed,
    compute_rescaling_gain,
    group_fp8_ldlq_quantize,
)


@dataclass
class QuantizedWeight:
    """Packed representation of a lattice/spherical quantized linear weight matrix W (M, K)."""

    codes: torch.Tensor                  # (M, n_blocks, m_stages) uint8 (bit7=sign, bits6..0=id) or int32
    gammas: list[float]                  # Stage weights [gamma_0, ..., gamma_{m-1}]
    scales: torch.Tensor                 # (M, 1) per-row or (M, n_groups) group-128 scales
    codebook_names: list[str]
    d_block: int
    scale_granularity: str               # "row" or "group128"
    bpd_code: float
    bpd_scale: float
    bpd_outlier: float = 0.0
    outlier_cols: torch.Tensor | None = None   # 1D long indices of dense outlier columns
    outlier_vals: torch.Tensor | None = None   # (M, n_out) dense outlier column weights

    @property
    def bpd_eff(self) -> float:
        return float(self.bpd_code + self.bpd_scale + self.bpd_outlier)


def unpack_codes(codes: torch.Tensor, max_lines: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack uint8/int32 codes into (line_ids, signs in {-1.0, +1.0})."""
    if codes.dtype == torch.uint8:
        ids = (codes & 0x7F).to(torch.long)
        signs = torch.where((codes & 0x80) != 0, -1.0, 1.0)
        return ids, signs
    # General int32 encoding: bit 30 is sign bit, lower bits are line_id
    ids = (codes & 0x3FFFFFFF).to(torch.long)
    signs = torch.where((codes & 0x40000000) != 0, -1.0, 1.0)
    return ids, signs


def pack_codes(ids: torch.Tensor, signs: torch.Tensor, use_uint8: bool = True) -> torch.Tensor:
    """Pack line_ids and signs (+1/-1) into uint8 (bit7=neg) or int32 (bit30=neg)."""
    neg = signs < 0
    if use_uint8:
        return (ids.to(torch.uint8) & 0x7F) | (neg.to(torch.uint8) << 7)
    return (ids.to(torch.int32) & 0x3FFFFFFF) | (neg.to(torch.int32) << 30)


@torch.no_grad()
def encode_mstage_beam_cd(
    X: torch.Tensor,
    Cs: list[torch.Tensor],
    gammas: list[float],
    beam: int = 12,
    cd_iters: int = 3,
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-batched beam-search + coordinate-descent m-stage antipodal spherical encoder.

    Approximates each row x of X (N, d) by:
        x_hat = sum_{t=0}^{m-1} gammas[t] * s_t * Cs[t][id_t]

    Returns:
        (codes, recon) where codes has shape (N, m) (uint8 if max K <= 128 else int32)
        and recon has shape (N, d) float32 on X.device.
    """
    N, d = X.shape
    m = len(Cs)
    dev = X.device
    Cs_f = [c.to(device=dev, dtype=torch.float32) for c in Cs]
    use_u8 = all(c.shape[0] <= 128 for c in Cs_f)
    code_dtype = torch.uint8 if use_u8 else torch.int32
    codes_out = torch.empty((N, m), device=dev, dtype=code_dtype)
    recon_out = torch.empty((N, d), device=dev, dtype=torch.float32)

    # Precompute ||gamma_t * c||^2 for exact Euclidean distance (handles variable-radius VQ too!)
    c_norm2s = [(gammas[t] ** 2) * (Cs_f[t] * Cs_f[t]).sum(dim=-1) for t in range(m)]

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xb = X[start:end].to(torch.float32)
        B = xb.shape[0]

        if m == 1:
            g0 = float(gammas[0])
            C0 = Cs_f[0]
            dots = xb @ C0.T  # (B, K)
            # argmin ||x - g0 * s * c||^2 = argmin (g0^2 ||c||^2 - 2 g0 |x.c|)
            scores = 2.0 * g0 * dots.abs() - c_norm2s[0].unsqueeze(0)
            idx0 = scores.argmax(dim=-1)
            bd0 = dots.gather(1, idx0.unsqueeze(1)).squeeze(1)
            sgn0 = torch.where(bd0 >= 0, 1.0, -1.0)
            codes_out[start:end, 0] = pack_codes(idx0, sgn0, use_uint8=use_u8)
            recon_out[start:end] = (g0 * sgn0).unsqueeze(1) * C0[idx0]
            continue

        if beam <= 1:
            # Fast greedy pursuit + CD sweep (zero beam-expansion overhead!)
            ids = torch.empty((B, m), device=dev, dtype=torch.long)
            sgns = torch.empty((B, m), device=dev, dtype=torch.float32)
            res = xb.clone()
            for t in range(m):
                gt = float(gammas[t])
                Ct = Cs_f[t]
                dots_t = res @ Ct.T
                scores_t = 2.0 * gt * dots_t.abs() - c_norm2s[t].unsqueeze(0)
                it = scores_t.argmax(dim=-1)
                bd = dots_t.gather(1, it.unsqueeze(1)).squeeze(1)
                st = torch.where(bd >= 0, 1.0, -1.0)
                ids[:, t] = it
                sgns[:, t] = st
                res = res - (gt * st).unsqueeze(-1) * Ct[it]
        else:
            # Multi-stage beam search across stages t = 0..m-1
            k_beam = min(beam, int(Cs_f[0].shape[0]))
            g0 = float(gammas[0])
            d0 = xb @ Cs_f[0].T
            sc0 = 2.0 * g0 * d0.abs() - c_norm2s[0].unsqueeze(0)
            _, top_i0 = torch.topk(sc0, k=k_beam, dim=-1)  # (B, k_beam)
            top_bd0 = d0.gather(1, top_i0)
            top_s0 = torch.where(top_bd0 >= 0, 1.0, -1.0)

            beam_ids = torch.zeros((B, k_beam, m), device=dev, dtype=torch.long)
            beam_sgns = torch.ones((B, k_beam, m), device=dev, dtype=torch.float32)
            beam_ids[:, :, 0] = top_i0
            beam_sgns[:, :, 0] = top_s0
            beam_res = xb.unsqueeze(1) - (g0 * top_s0).unsqueeze(-1) * Cs_f[0][top_i0]  # (B, k_beam, d)

            for t in range(1, m):
                gt = float(gammas[t])
                Ct = Cs_f[t]
                Kt = int(Ct.shape[0])
                dots_t = torch.matmul(beam_res, Ct.T)  # (B, k_beam, Kt)
                scores_t = 2.0 * gt * dots_t.abs() - c_norm2s[t].view(1, 1, Kt)
                if t == m - 1:
                    best_it = scores_t.argmax(dim=-1)  # (B, k_beam)
                    best_bd = dots_t.gather(2, best_it.unsqueeze(-1)).squeeze(-1)
                    best_st = torch.where(best_bd >= 0, 1.0, -1.0)
                    beam_ids[:, :, t] = best_it
                    beam_sgns[:, :, t] = best_st
                    beam_res = beam_res - (gt * best_st).unsqueeze(-1) * Ct[best_it]
                else:
                    k_exp = min(2, Kt)
                    _, top_it = torch.topk(scores_t, k=k_exp, dim=-1)  # (B, k_beam, k_exp)
                    top_bd = dots_t.gather(2, top_it)
                    top_st = torch.where(top_bd >= 0, 1.0, -1.0)
                    cand_res = beam_res.unsqueeze(2) - (gt * top_st).unsqueeze(-1) * Ct[top_it]
                    cand_err = (cand_res * cand_res).sum(dim=-1).reshape(B, k_beam * k_exp)
                    _, keep = torch.topk(cand_err, k=k_beam, dim=-1, largest=False)
                    parent = keep // k_exp
                    child = keep % k_exp
                    arB = torch.arange(B, device=dev).unsqueeze(1)
                    beam_ids = beam_ids[arB, parent]
                    beam_sgns = beam_sgns[arB, parent]
                    beam_ids[:, :, t] = top_it[arB, parent, child]
                    beam_sgns[:, :, t] = top_st[arB, parent, child]
                    beam_res = cand_res.reshape(B, k_beam * k_exp, d)[arB, keep]

            # Pick winning beam path
            final_err = (beam_res * beam_res).sum(dim=-1)  # (B, k_beam)
            win = final_err.argmin(dim=-1)
            arB1 = torch.arange(B, device=dev)
            ids = beam_ids[arB1, win]    # (B, m)
            sgns = beam_sgns[arB1, win]  # (B, m)
            res = beam_res[arB1, win]    # (B, d)

        # Coordinate-descent refinement sweeps
        for _ in range(cd_iters):
            for t in range(m):
                gt = float(gammas[t])
                Ct = Cs_f[t]
                res = res + (gt * sgns[:, t]).unsqueeze(-1) * Ct[ids[:, t]]
                dots_t = res @ Ct.T
                scores_t = 2.0 * gt * dots_t.abs() - c_norm2s[t].unsqueeze(0)
                new_id = scores_t.argmax(dim=-1)
                new_bd = dots_t.gather(1, new_id.unsqueeze(1)).squeeze(1)
                new_s = torch.where(new_bd >= 0, 1.0, -1.0)
                ids[:, t] = new_id
                sgns[:, t] = new_s
                res = res - (gt * new_s).unsqueeze(-1) * Ct[new_id]

        recon = xb - res
        for t in range(m):
            codes_out[start:end, t] = pack_codes(ids[:, t], sgns[:, t], use_uint8=use_u8)
        recon_out[start:end] = recon

    return codes_out, recon_out


# ============================================================================
# Exact 56-Byte (padded 128-Byte) Dual-Bent Kerdock K(4) Code-to-Code Algebra
# ============================================================================

def build_dual_bent_k4_table() -> np.ndarray:
    """Build exact symmetric (8, 8) uint16 dual-bent sign LUT for Cone-RaBitQ's D16_NR16.

    28 unique unordered pairs * 16 bits = 448 bits = 56 bytes (padded 8x8 = 128 bytes).
    Bit (j_w ^ j_a) of table[r_w, r_a] equals 1 iff <c(0, r_w, j_w), c(0, r_a, j_a)> == -1/4.
    """
    C_lines = build_kerdock_k4_lines()  # (128, 16) = (8*16, 16)
    table = np.zeros((8, 8), dtype=np.uint16)
    for rw in range(8):
        for ra in range(8):
            if rw == ra:
                continue
            mask_val = 0
            v_a = C_lines[ra * 16]  # ja = 0
            for jd in range(16):
                dot = float(np.dot(C_lines[rw * 16 + jd], v_a))
                if dot < 0.0:
                    mask_val |= 1 << jd
            table[rw, ra] = np.uint16(mask_val)
    return table


def dual_bent_k4_inner_product(
    code_w: np.ndarray | torch.Tensor,
    code_a: np.ndarray | torch.Tensor,
    table: np.ndarray | None = None,
) -> np.ndarray | torch.Tensor:
    """Exact code-to-code 16D inner product in K(4) using ONLY the 56B/128B Dual-Bent LUT.

    Code layout (uint8): bit7 = sign s, bits6..4 = coset r in [0..7], bits3..0 = Walsh j in [0..15].
    Returns exact inner products in {-1.0, -0.25, 0.0, +0.25, +1.0}.
    """
    if table is None:
        table = build_dual_bent_k4_table()
    is_torch = isinstance(code_w, torch.Tensor)
    if is_torch:
        dev = code_w.device
        cw = code_w.to(torch.int64)
        ca = code_a.to(torch.int64) if isinstance(code_a, torch.Tensor) else torch.as_tensor(code_a, device=dev, dtype=torch.int64)
        sw = (cw >> 7) & 1
        rw = (cw >> 4) & 7
        jw = cw & 15
        sa = (ca >> 7) & 1
        ra = (ca >> 4) & 7
        ja = ca & 15
        sd = sw ^ sa
        jd = jw ^ ja
        t_gpu = torch.from_numpy(table.astype(np.int32)).to(device=dev)
        lut_word = t_gpu[rw, ra]
        bent_bit = (lut_word >> jd) & 1
        same_r = rw == ra
        same_j = jd == 0
        same_val = torch.where(same_j, torch.where(sd == 0, 1.0, -1.0), 0.0)
        diff_val = torch.where((sd ^ bent_bit) == 0, 0.25, -0.25)
        return torch.where(same_r, same_val, diff_val).to(torch.float32)

    cw_np = np.asarray(code_w, dtype=np.int64)
    ca_np = np.asarray(code_a, dtype=np.int64)
    sw = (cw_np >> 7) & 1
    rw = (cw_np >> 4) & 7
    jw = cw_np & 15
    sa = (ca_np >> 7) & 1
    ra = (ca_np >> 4) & 7
    ja = ca_np & 15
    sd = sw ^ sa
    jd = jw ^ ja
    bent_bit = (table[rw, ra].astype(np.int64) >> jd) & 1
    same_r = rw == ra
    same_val = np.where(jd == 0, np.where(sd == 0, 1.0, -1.0), 0.0)
    diff_val = np.where((sd ^ bent_bit) == 0, 0.25, -0.25)
    return np.where(same_r, same_val, diff_val).astype(np.float32)


@torch.no_grad()
def dual_bent_k4_matmul(
    W_codes: torch.Tensor,
    A_codes: torch.Tensor,
    scales_w: torch.Tensor,
    scales_a: torch.Tensor,
    gammas_w: list[float],
    gammas_a: list[float],
    table: np.ndarray | None = None,
) -> torch.Tensor:
    """Exact zero-dequantization compressed matmul Y = A_hat @ W_hat^T in m-stage Kerdock K(4).

    Args:
        W_codes:  (M, n_blocks, m_w) uint8
        A_codes:  (B, n_blocks, m_a) uint8
        scales_w: (M, 1) or (M, n_blocks) float32
        scales_a: (B, 1) or (B, n_blocks) float32
    Returns:
        Y of shape (B, M) float32.
    """
    if table is None:
        table = build_dual_bent_k4_table()
    dev = W_codes.device
    M, n_blk, m_w = W_codes.shape
    B, n_blk_a, m_a = A_codes.shape
    assert n_blk == n_blk_a

    # Expand scales cleanly to per-block or per-row
    sw = scales_w.to(device=dev, dtype=torch.float32)
    sa = scales_a.to(device=dev, dtype=torch.float32)
    per_row = (sw.shape[-1] == 1) and (sa.shape[-1] == 1)

    t_gpu = torch.from_numpy(table.astype(np.int32)).to(device=dev)
    Y = torch.zeros((B, M), device=dev, dtype=torch.float32)

    # Chunk over M to keep intermediate (B, m_chunk, n_blk) tiny in VRAM
    m_chunk = max(1, min(M, 4096 // max(1, B)))
    for m0 in range(0, M, m_chunk):
        m1 = min(m0 + m_chunk, M)
        acc = torch.zeros((B, m1 - m0, n_blk), device=dev, dtype=torch.float32)
        for pw in range(m_w):
            cw = W_codes[m0:m1, :, pw].unsqueeze(0).to(torch.int64)  # (1, mc, n_blk)
            s_w = (cw >> 7) & 1
            r_w = (cw >> 4) & 7
            j_w = cw & 15
            for pa in range(m_a):
                ca = A_codes[:, :, pa].unsqueeze(1).to(torch.int64)  # (B, 1, n_blk)
                sd = s_w ^ ((ca >> 7) & 1)
                ra = (ca >> 4) & 7
                jd = j_w ^ (ca & 15)
                bent = (t_gpu[r_w, ra] >> jd) & 1
                dot = torch.where(
                    r_w == ra,
                    torch.where(jd == 0, torch.where(sd == 0, 1.0, -1.0), 0.0),
                    torch.where((sd ^ bent) == 0, 0.25, -0.25),
                )
                acc += (float(gammas_w[pw]) * float(gammas_a[pa])) * dot
        if per_row:
            Y[:, m0:m1] = acc.sum(dim=-1) * sa * sw[m0:m1].T
        else:
            sw_blk = sw[m0:m1].unsqueeze(0)  # (1, mc, n_blk)
            sa_blk = sa.unsqueeze(1)         # (B, 1, n_blk)
            Y[:, m0:m1] = (acc * sw_blk * sa_blk).sum(dim=-1)
    return Y


# ============================================================================
# Strict Exact-2^(dR) Clipped Nested Voronoi Lattice Quantizer (E8 / BW16 / Leech24)
# ============================================================================

def _import_brd() -> Any:
    lqf_py = os.environ.get("SPHERELUT_LATTICE_QUANT_DIR", "")
    if lqf_py and lqf_py not in sys.path:
        sys.path.insert(0, lqf_py)
    return importlib.import_module("bench_rate_distortion")


def _q_d_np(X: np.ndarray) -> np.ndarray:
    """Exact nearest point in D_d (integer vectors with even coordinate sum) in FP64 NumPy."""
    Q = np.rint(X)
    diff = X - Q
    par = (np.sum(Q.astype(np.int64), axis=-1) & 1) != 0
    if np.any(par):
        rows = np.flatnonzero(par)
        j = np.argmax(np.abs(diff[rows]), axis=-1)
        d_j = diff[rows, j]
        Q[rows, j] += np.where(d_j >= 0.0, 1.0, -1.0)
    return Q


def _q_e8_np(X: np.ndarray) -> np.ndarray:
    """Exact nearest point in unimodular E8 = D8 U (D8 + 1/2) in FP64 NumPy."""
    q0 = _q_d_np(X)
    q1 = _q_d_np(X - 0.5) + 0.5
    d0 = np.sum((X - q0) ** 2, axis=-1, keepdims=True)
    d1 = np.sum((X - q1) ** 2, axis=-1, keepdims=True)
    return np.where(d0 <= d1, q0, q1)


def _build_rm14_codewords_np() -> np.ndarray:
    gen = np.zeros((5, 16), dtype=np.int64)
    gen[0, :] = 1
    for b in range(4):
        for i in range(16):
            gen[b + 1, i] = (i >> b) & 1
    bits = np.array([[((m >> k) & 1) for k in range(5)] for m in range(32)], dtype=np.int64)
    return ((bits @ gen) & 1).astype(np.float64)


def _q_bw16_np(X: np.ndarray) -> np.ndarray:
    """Exact nearest point in integral BW16 = RM(1,4) + 2*D16 in FP64 NumPy."""
    rm14 = _build_rm14_codewords_np()
    W = (X[:, None, :] - rm14[None, :, :]) * 0.5
    Q = np.rint(W)
    diff = W - Q
    par = (np.sum(Q.astype(np.int64), axis=-1) & 1) != 0
    if np.any(par):
        b_idx, c_idx = np.nonzero(par)
        j = np.argmax(np.abs(diff[b_idx, c_idx]), axis=-1)
        d_j = diff[b_idx, c_idx, j]
        Q[b_idx, c_idx, j] += np.where(d_j >= 0.0, 1.0, -1.0)
    cand = rm14[None, :, :] + 2.0 * Q
    d2 = np.sum((X[:, None, :] - cand) ** 2, axis=-1)
    best_c = np.argmin(d2, axis=-1)
    return cand[np.arange(X.shape[0]), best_c]


def _apply_s_np(X: np.ndarray, transpose: bool = False) -> np.ndarray:
    out = np.empty_like(X)
    a = X[:, 0::2]
    b = X[:, 1::2]
    if not transpose:
        out[:, 0::2] = a - b
        out[:, 1::2] = a + b
    else:
        out[:, 0::2] = a + b
        out[:, 1::2] = b - a
    return out


def _build_rm14_codewords_torch(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Exact 32 codewords of first-order Reed-Muller RM(1, 4) in {0.0, 1.0}^{32 x 16}."""
    gen = torch.zeros((5, 16), dtype=torch.int64)
    gen[0, :] = 1
    for b in range(4):
        for i in range(16):
            gen[b + 1, i] = (i >> b) & 1
    bits = torch.tensor([[((m >> k) & 1) for k in range(5)] for m in range(32)], dtype=torch.int64)
    cws = (bits @ gen) & 1
    return cws.to(device=device, dtype=dtype)


def _q_d_torch(X: torch.Tensor) -> torch.Tensor:
    """Exact nearest point in D_d (integer vectors with even coordinate sum) on GPU/CPU."""
    Q = torch.round(X)
    diff = X - Q
    par = (Q.to(torch.int64).sum(dim=-1) & 1) != 0
    if par.any():
        j = diff.abs().argmax(dim=-1, keepdim=True)
        d_j = diff.gather(-1, j)
        delta = torch.where(d_j >= 0, 1.0, -1.0).to(dtype=Q.dtype)
        # Apply flip only on odd-parity rows
        upd = torch.zeros_like(Q)
        upd.scatter_(-1, j, delta)
        Q = torch.where(par.unsqueeze(-1), Q + upd, Q)
    return Q


def _q_e8_torch(X: torch.Tensor) -> torch.Tensor:
    """Exact nearest point in unimodular E8 = D8 U (D8 + 1/2) on GPU/CPU."""
    q0 = _q_d_torch(X)
    q1 = _q_d_torch(X - 0.5) + 0.5
    d0 = ((X - q0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((X - q1) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, q0, q1)


def _q_bw16_torch(X: torch.Tensor, rm14: torch.Tensor) -> torch.Tensor:
    """Exact nearest point in integral BW16 = RM(1,4) + 2*D16 on GPU/CPU."""
    # X: (B, 16), rm14: (32, 16)
    W = (X.unsqueeze(1) - rm14.unsqueeze(0)) * 0.5  # (B, 32, 16)
    Q = torch.round(W)
    diff = W - Q
    par = (Q.to(torch.int64).sum(dim=-1) & 1) != 0  # (B, 32)
    if par.any():
        j = diff.abs().argmax(dim=-1, keepdim=True)  # (B, 32, 1)
        d_j = diff.gather(-1, j)
        delta = torch.where(d_j >= 0, 1.0, -1.0).to(dtype=Q.dtype)
        upd = torch.zeros_like(Q)
        upd.scatter_(-1, j, delta)
        Q = torch.where(par.unsqueeze(-1), Q + upd, Q)
    cand = rm14.unsqueeze(0) + 2.0 * Q  # (B, 32, 16)
    d2 = ((X.unsqueeze(1) - cand) ** 2).sum(dim=-1)  # (B, 32)
    best_c = d2.argmin(dim=-1)  # (B,)
    return cand[torch.arange(X.shape[0], device=X.device), best_c]


def _apply_s_torch(X: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Exact I_{d/2} (x) [[1, 1], [-1, 1]] (or transpose) on GPU/CPU."""
    out = torch.empty_like(X)
    a = X[:, 0::2]
    b = X[:, 1::2]
    if not transpose:
        out[:, 0::2] = a - b
        out[:, 1::2] = a + b
    else:
        out[:, 0::2] = a + b
        out[:, 1::2] = b - a
    return out


def strict_nv_quantize(
    X: torch.Tensor | np.ndarray,
    lattice: str,
    rate_bpd: float,
    beta: float | None = None,
    half_coset_shift: bool = True,
) -> torch.Tensor | np.ndarray:
    """Strict exact-2^(dR)-cardinality Nested Voronoi lattice quantizer (ZERO boundary rate leakage).

    Fixes IEEE round-to-even antipodal boundary leakage via deterministic asymmetric tie-breaking `eps`.
    Uses exact GPU/PyTorch Conway-Sloane CVP for E8 & BW16 (500x faster than CPU NumPy!), and
    `bench_rate_distortion` for Leech24 or NumPy inputs.
    """
    is_torch = isinstance(X, torch.Tensor)
    default_betas = {
        ("E8", 1.0): 1.25,
        ("E8", 1.5): 1.18,
        ("E8", 2.0): 0.92,
        ("BW16", 1.0): 1.30,
        ("BW16", 1.5): 1.22,
        ("BW16", 2.0): 0.95,
        ("Leech24", 1.0): 1.30,
        ("Leech24", 1.5): 1.22,
        ("Leech24", 2.0): 0.95,
    }
    first_24_primes = (
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
        41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
    )
    is_half = abs((rate_bpd * 2.0) - round(rate_bpd * 2.0)) < 1e-9 and (round(rate_bpd * 2.0) % 2 == 1)
    k = int(math.floor(rate_bpd))

    # Fast exact GPU/CPU PyTorch path for E8 and BW16 (100% bit-exact Conway-Sloane CVP!)
    if is_torch and lattice in ("E8", "BW16"):
        dev = X.device
        orig_dtype = X.dtype
        orig_shape = X.shape
        d = 8 if lattice == "E8" else 16
        scale_unit = 1.0 if lattice == "E8" else (2.0 ** (-0.75))
        if orig_shape[-1] % d != 0:
            raise ValueError(f"Last dim {orig_shape[-1]} not divisible by {d}")

        Xf = X.detach().to(torch.float32).reshape(-1, d)
        N = Xf.shape[0]
        rms = float(torch.sqrt(torch.mean(Xf * Xf)).item())
        rms = rms if rms > 1e-12 else 1.0
        b_val = beta if beta is not None else default_betas.get((lattice, round(rate_bpd * 2) / 2), 1.0)
        step = b_val * rms * scale_unit

        eps_t = torch.tensor([math.sqrt(float(p)) * 1e-5 for p in first_24_primes[:d]], device=dev, dtype=torch.float32)
        if half_coset_shift and abs(rate_bpd - 1.0) < 1e-6:
            shift_t = torch.full((d,), 0.25 if lattice == "E8" else 0.5, device=dev, dtype=torch.float32)
        else:
            shift_t = torch.zeros((d,), device=dev, dtype=torch.float32)

        rm14 = _build_rm14_codewords_torch(dev, torch.float32) if lattice == "BW16" else None

        def _q_gpu(z: torch.Tensor) -> torch.Tensor:
            if lattice == "E8":
                return _q_e8_torch(z)
            assert rm14 is not None
            return _q_bw16_torch(z, rm14)

        def _in_v_gpu(u_s: torch.Tensor) -> torch.Tensor:
            if not is_half:
                c = _q_gpu(u_s / float(1 << k) + eps_t)
            else:
                c = _q_gpu(_apply_s_torch(u_s, transpose=True) / float(1 << (k + 1)) + eps_t)
            return torch.all(c == 0, dim=1)

        Xh = torch.empty_like(Xf)
        chunk_sz = 65536 if lattice == "E8" else 16384
        origin_u = _q_gpu(-shift_t.unsqueeze(0)) + shift_t
        for s0 in range(0, N, chunk_sz):
            s1 = min(s0 + chunk_sz, N)
            yb = Xf[s0:s1] / step
            u = _q_gpu(yb - shift_t) + shift_t
            ok = _in_v_gpu(u)
            if not bool(torch.all(ok).item()):
                bad = torch.nonzero(~ok, as_tuple=False).squeeze(-1)
                lo = torch.zeros(bad.shape[0], device=dev, dtype=torch.float32)
                hi = torch.ones(bad.shape[0], device=dev, dtype=torch.float32)
                y_bad = yb[bad]
                best_u = origin_u.expand(bad.shape[0], d).clone()
                for _ in range(9):
                    mid = 0.5 * (lo + hi)
                    um = _q_gpu(y_bad * mid.unsqueeze(-1) - shift_t) + shift_t
                    m_ok = _in_v_gpu(um)
                    best_u = torch.where(m_ok.unsqueeze(-1), um, best_u)
                    lo = torch.where(m_ok, mid, lo)
                    hi = torch.where(m_ok, hi, mid)
                u[bad] = best_u
            Xh[s0:s1] = u * step

        g = float((Xf * Xh).sum().item() / max(float((Xh * Xh).sum().item()), 1e-12))
        return (g * Xh).reshape(orig_shape).to(dtype=orig_dtype)

    orig_dev = X.device if is_torch else None
    orig_dtype = X.dtype if is_torch else None
    X_np = X.detach().cpu().numpy().astype(np.float64) if is_torch else np.asarray(X, dtype=np.float64)
    orig_shape = X_np.shape

    if lattice == "E8":
        d, scale_unit, q_fn = 8, 1.0, _q_e8_np
    elif lattice == "BW16":
        d, scale_unit, q_fn = 16, 2.0 ** (-0.75), _q_bw16_np
    elif lattice == "Leech24":
        brd = _import_brd()
        d, scale_unit, q_fn = 24, 2.0 ** (-1.5), brd.q_leech24_int_batch
    else:
        raise ValueError(f"Unknown lattice {lattice!r}; expected 'E8', 'BW16', or 'Leech24'")
    if X_np.shape[-1] % d != 0:
        raise ValueError(f"Last dim {X_np.shape[-1]} not divisible by {d}")
    Xf = X_np.reshape(-1, d)

    eps = np.array([math.sqrt(float(p)) * 1e-7 for p in first_24_primes[:d]], dtype=np.float64)

    # Half-coset offset for integer R=1.0 prevents origin-centered V(2*Lambda) from bisecting Shell 1
    if half_coset_shift and abs(rate_bpd - 1.0) < 1e-6:
        shift = np.full(d, 0.25, dtype=np.float64) if lattice == "E8" else np.full(d, 0.5, dtype=np.float64)
    else:
        shift = np.zeros(d, dtype=np.float64)

    rms = float(np.sqrt(np.mean(Xf * Xf)))
    rms = rms if rms > 1e-12 else 1.0
    b_val = beta if beta is not None else default_betas.get((lattice, round(rate_bpd * 2) / 2), 1.0)
    step = b_val * rms * scale_unit

    def _in_voronoi_strict(u_shifted: np.ndarray) -> np.ndarray:
        if not is_half:
            c = q_fn(u_shifted / float(1 << k) + eps)
        else:
            c = q_fn(_apply_s_np(u_shifted, transpose=True) / float(1 << (k + 1)) + eps)
        return np.all(c == 0, axis=1)

    y = Xf / step
    u = q_fn(y - shift) + shift
    ok = _in_voronoi_strict(u)
    if not np.all(ok):
        bad = np.flatnonzero(~ok)
        lo = np.zeros(len(bad), dtype=np.float64)
        hi = np.ones(len(bad), dtype=np.float64)
        yb = y[bad]
        best_u = q_fn(-shift[None, :]) + shift
        best_u = np.repeat(best_u, len(bad), axis=0)
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            um = q_fn(yb * mid[:, None] - shift) + shift
            m_ok = _in_voronoi_strict(um)
            best_u = np.where(m_ok[:, None], um, best_u)
            lo = np.where(m_ok, mid, lo)
            hi = np.where(m_ok, hi, mid)
        u[bad] = best_u

    Xh = u * step
    # Optimal global scalar rescale
    g = float(np.sum(Xf * Xh) / max(float(np.sum(Xh * Xh)), 1e-12))
    out_np = (g * Xh).reshape(orig_shape)
    if is_torch:
        return torch.from_numpy(out_np).to(device=orig_dev, dtype=orig_dtype)
    return out_np


# ============================================================================
# Unified Weight & Activation Quantization + Hardware-Faithful LUT GEMV
# ============================================================================

def _resolve_spec_codebooks(spec: dict[str, Any], device: torch.device) -> tuple[list[torch.Tensor], list[float], list[str], int, float]:
    """Resolve `spec` dict into (Cs, gammas, names, d_block, bpd_code)."""
    if "multishell" in spec:
        cache_dir = spec.get("cache_dir", "results/codebooks_trained")
        seed = int(spec.get("seed", 20261208))
        Cs, gammas, meta = load_or_train_multishell(spec["multishell"], cache_dir=cache_dir, device=device, seed=seed)
        if "gammas" in spec:
            gammas = [float(g) for g in spec["gammas"]]
        names = [str(spec["multishell"])] * len(Cs)
        return Cs, gammas, names, int(meta["d"]), float(meta["bpd_code"])

    cb_names = spec.get("codebooks")
    if isinstance(cb_names, str):
        cb_names = [cb_names]
    if not cb_names:
        cb_names = ["K4"]
    Cs = []
    bpd_total = 0.0
    d_blk = 0
    for nm in cb_names:
        C, meta = load_codebook(nm, device=device)
        Cs.append(C)
        d_blk = int(meta["d"])
        bpd_total += float(meta["bpd"])
    gammas = [float(g) for g in spec.get("gammas", [1.0] * len(Cs))]
    if len(gammas) != len(Cs):
        raise ValueError(f"gammas length {len(gammas)} != codebooks length {len(Cs)}")
    return Cs, gammas, list(cb_names), d_blk, bpd_total


def _parse_group_size(scale_gran: str) -> int:
    """Parse group size from scale_granularity strings such as 'group32', 'group64', 'group128'."""
    if scale_gran.startswith("group"):
        suffix = scale_gran[5:].split("_", 1)[0]
        if suffix.isdigit():
            gs = int(suffix)
            if gs <= 0:
                raise ValueError(f"Invalid group size in scale_granularity={scale_gran!r}")
            return gs
    return 0


def _quantize_scalar_tensor(X: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Fast uniform symmetric scalar quantizer baseline (1b sign, 2b 4-level Lloyd-Max, or B-bit symmetric)."""
    orig_shape = X.shape
    Xf = X.to(torch.float32)
    K = Xf.shape[-1]
    if group_size > 0 and K % group_size == 0:
        Xg = Xf.reshape(-1, group_size)
    else:
        Xg = Xf.reshape(-1, K)
    if bits == 1:
        scale = Xg.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        Q = torch.where(Xg >= 0, 1.0, -1.0) * scale
    elif bits == 2:
        # Exact 4-level symmetric mid-riser grid {-1.5, -0.5, +0.5, +1.5} * delta
        # Gaussian Lloyd-Max optimal uniform step delta = 0.9957 * rms (~9.3 dB SNR vs 2.3 dB for broken qmax=1!)
        rms = Xg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        delta = rms * 0.9957
        q_idx = torch.clamp(torch.floor(Xg / delta) + 0.5, -1.5, 1.5)
        # Optimal least-squares group scale refit
        num = (Xg * q_idx).sum(dim=-1, keepdim=True)
        den = (q_idx * q_idx).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        Q = q_idx * (num / den)
    else:
        qmax = (1 << (bits - 1)) - 1
        scale = (Xg.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-8)
        Q = torch.clamp(torch.round(Xg / scale), -qmax, qmax) * scale
    return Q.reshape(orig_shape).to(dtype=X.dtype)


@torch.no_grad()
def quantize_linear_weight(
    W: torch.Tensor,
    spec: dict[str, Any],
    H: torch.Tensor | None = None,
    J: torch.Tensor | None = None,
) -> tuple[torch.Tensor, QuantizedWeight]:
    """Quantize linear weight W (M, K) per `spec` dict; returns (W_hat, QuantizedWeight).

    Supported spec["kind"]:
      - "sphere_mstage" (default): m-stage beam+CD spherical codebook (`multishell` or `codebooks`+`gammas`)
      - "strict_nv": strict exact-2^(dR) Nested Voronoi (`lattice` in E8/BW16/Leech24, `rate_bpd`)
      - "scalar": uniform symmetric scalar baseline (`bits` in 1/2/4)
    Optional spec keys:
      - `scale_granularity`: "row" (default, ~0.006 bpd) or "group128" (~0.0625 bpd FP8 / 0.125 FP16)
      - `scale_bits`: 16 (default) or 8
      - `outlier_frac`: e.g. 0.0 (default) or 0.005 or 0.01 (channel-structured dense column split)
      - `outlier_bits`: 16 (default) or 8
      - `rescaling_mode`: "none" (default LS), "unbiased", "rms_matched", "mmse"
      - `beam`: 12, `cd_iters`: 3
      - `use_ldlq`: True if H is passed
    """
    dev = W.device
    orig_dtype = W.dtype
    M, K = W.shape
    kind = spec.get("kind", "sphere_mstage")
    scale_gran = spec.get("scale_granularity", "row")
    scale_bits = int(spec.get("scale_bits", 16 if scale_gran == "row" else 8))
    outlier_frac = float(spec.get("outlier_frac", 0.0))
    outlier_bits = int(spec.get("outlier_bits", 16))
    beam = int(spec.get("beam", 12))
    cd_iters = int(spec.get("cd_iters", 3))
    rescaling_mode = spec.get("rescaling_mode", "none")

    W_work = W.detach().to(torch.float32)

    # Optional channel-structured outlier split (top columns by L2 norm kept dense)
    outlier_cols: torch.Tensor | None = None
    outlier_vals: torch.Tensor | None = None
    bpd_outlier = 0.0
    if outlier_frac > 0.0:
        n_out = max(1, int(round(K * outlier_frac)))
        col_energy = (W_work * W_work).sum(dim=0)
        outlier_cols = torch.topk(col_energy, k=n_out, largest=True).indices.sort().values
        outlier_vals = W_work[:, outlier_cols].clone()
        if outlier_bits == 8:
            outlier_vals = _quantize_scalar_tensor(outlier_vals, bits=8, group_size=0)
        W_work = W_work.clone()
        W_work[:, outlier_cols] = 0.0
        bpd_outlier = (n_out * float(outlier_bits)) / float(K)

    if kind == "scalar":
        bits = int(spec.get("bits", 2))
        gs = _parse_group_size(scale_gran)
        if gs == 0 and scale_gran != "row" and "group_size" in spec:
            gs = int(spec["group_size"])
        if H is not None and spec.get("use_ldlq", True) and bits == 2:
            # Exact Block-16 Cholesky LDLQ with 4-level Lloyd-Max 2-bit grid
            eff_gs = gs if (gs > 0 and K % gs == 0) else K
            n_grp = K // eff_gs
            delta = W_work.reshape(M, n_grp, eff_gs).pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * 0.9957

            def _sc2_blk(tb: torch.Tensor, s: int, _e: int) -> torch.Tensor:
                d_b = delta[:, s // eff_gs : s // eff_gs + 1]
                return torch.clamp(torch.floor(tb / d_b) + 0.5, -1.5, 1.5) * d_b

            Q = block_ldlq_quantize_indexed(
                W_work, H, _sc2_blk, d_block=16 if K % 16 == 0 else 8, J=J, damp=float(spec.get("damp", 1e-2))
            )
            # Exact Hessian-optimal per-row scale refit
            Hf32 = H.to(device=dev, dtype=torch.float32)
            H_eff32 = Hf32 + J.to(device=dev, dtype=torch.float32) if J is not None else Hf32
            num = ((W_work @ Hf32) * Q).sum(dim=-1, keepdim=True)
            den = ((Q @ H_eff32) * Q).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            Q = Q * (num / den).clamp(0.5, 2.0)
        else:
            Q = _quantize_scalar_tensor(W_work, bits=bits, group_size=gs)
        if outlier_cols is not None and outlier_vals is not None:
            Q[:, outlier_cols] = outlier_vals
        bpd_scale = (scale_bits / float(gs)) if gs > 0 else (scale_bits / float(K))
        qw = QuantizedWeight(
            codes=torch.empty((M, 0, 0), device=dev, dtype=torch.uint8),
            gammas=[1.0],
            scales=torch.ones((M, 1), device=dev, dtype=torch.float32),
            codebook_names=[f"scalar_{bits}b"],
            d_block=1,
            scale_granularity=scale_gran,
            bpd_code=float(bits),
            bpd_scale=bpd_scale,
            bpd_outlier=bpd_outlier,
            outlier_cols=outlier_cols,
            outlier_vals=outlier_vals,
        )
        return Q.to(dtype=orig_dtype), qw

    if kind == "strict_nv":
        lat = spec.get("lattice", "E8")
        rate = float(spec.get("rate_bpd", 1.5))
        d_blk = {"E8": 8, "BW16": 16, "Leech24": 24}[lat]
        row_rms = W_work.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        W_norm = W_work / row_rms
        Q_norm = strict_nv_quantize(W_norm, lat, rate, half_coset_shift=bool(spec.get("half_coset_shift", True)))
        assert isinstance(Q_norm, torch.Tensor)
        Q = Q_norm * row_rms
        if outlier_cols is not None and outlier_vals is not None:
            Q[:, outlier_cols] = outlier_vals
        bpd_scale = scale_bits / float(K)
        qw = QuantizedWeight(
            codes=torch.empty((M, 0, 0), device=dev, dtype=torch.uint8),
            gammas=[1.0],
            scales=row_rms,
            codebook_names=[f"NV-{lat}-{rate}b"],
            d_block=d_blk,
            scale_granularity="row",
            bpd_code=rate,
            bpd_scale=bpd_scale,
            bpd_outlier=bpd_outlier,
            outlier_cols=outlier_cols,
            outlier_vals=outlier_vals,
        )
        return Q.to(dtype=orig_dtype), qw

    # Default: sphere_mstage
    Cs, gammas, cb_names, d_blk, bpd_code = _resolve_spec_codebooks(spec, dev)
    if K % d_blk != 0:
        raise ValueError(f"Weight in_features K={K} must be divisible by d_block={d_blk}")
    n_blocks = K // d_blk

    # Compute per-row or group-<gs> scales (group32, group64, group128)
    gs = _parse_group_size(scale_gran)
    if gs > 0:
        if K % gs != 0 or gs % d_blk != 0:
            raise ValueError(f"{scale_gran} requires K ({K}) % {gs} == 0 and {gs} % d_block ({d_blk}) == 0")
        n_groups = K // gs
        W_grp = W_work.reshape(M, n_groups, gs)
        base_scale = W_grp.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)  # (M, n_groups, 1)
        bpd_scale = float(scale_bits) / float(gs)
    else:
        base_scale = W_work.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)  # (M, 1)
        bpd_scale = float(scale_bits) / float(K)

    # Calibrate optimal global target scale factor so unit-variance rows match codebook norm
    # (For unit-norm C with sum gamma_t ~ G, optimal scale s_opt matches sqrt(d_blk) / sqrt(sum gamma^2))
    c_rms = math.sqrt(sum(float(gammas[t]) ** 2 * float((Cs[t] ** 2).sum(dim=-1).mean().item()) for t in range(len(Cs))))
    target_gain = math.sqrt(float(d_blk)) / max(c_rms, 1e-8)

    if H is not None and spec.get("use_ldlq", True):
        # Exact right-to-left Block-Cholesky LDLQ + optional NestQuant QA-LDLQ Lemma 4.2
        if J is not None:
            h_d = torch.diag(H.to(device=dev, dtype=torch.float32)).clamp_min(1e-8)
            j_d = torch.diag(J.to(device=dev, dtype=torch.float32)).clamp_min(0.0)
            shrink_est = float((h_d / (h_d + j_d)).mean().item())
        else:
            shrink_est = 1.0

        use_grp = gs > 0 and K % gs == 0 and gs % d_blk == 0
        use_u8 = all(c.shape[0] <= 128 for c in Cs)
        codes = torch.empty((M, n_blocks, len(Cs)), device=dev, dtype=torch.uint8 if use_u8 else torch.int32)

        if use_grp and bool(spec.get("fp8_aware_ldlq", True)):
            def _norm_blk_encode(Wb_norm: torch.Tensor, s: int, _e: int) -> torch.Tensor:
                blk_idx = s // d_blk
                c_b, rec_n = encode_mstage_beam_cd(Wb_norm.to(torch.float32), Cs, gammas, beam=beam, cd_iters=cd_iters)
                codes[:, blk_idx, :] = c_b
                return rec_n.to(dtype=Wb_norm.dtype)

            Q, scales = group_fp8_ldlq_quantize(
                W_work,
                H,
                _norm_blk_encode,
                d_block=d_blk,
                group_size=gs,
                target_gain=target_gain * shrink_est,
                quantize_scale_fp8=(scale_bits == 8),
                J=J,
                damp=float(spec.get("damp", 2e-2)),
            )
            scale_gran_out = f"group{gs}"
            bpd_scale = float(scale_bits) / float(gs)
        else:
            if use_grp:
                n_groups = K // gs
                g_scales = (
                    W_work.reshape(M, n_groups, gs).pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                    * (target_gain * shrink_est)
                )  # (M, n_groups)
            else:
                g_scales = (
                    W_work.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    * (target_gain * shrink_est)
                )  # (M, 1)

            def _blk_encode(Wb: torch.Tensor, s: int, _e: int) -> torch.Tensor:
                blk_idx = s // d_blk
                sc_b = g_scales[:, s // gs : s // gs + 1] if use_grp else g_scales
                c_b, rec_n = encode_mstage_beam_cd(Wb.to(torch.float32) / sc_b, Cs, gammas, beam=beam, cd_iters=cd_iters)
                codes[:, blk_idx, :] = c_b
                return (rec_n * sc_b).to(dtype=Wb.dtype)

            Q_raw = block_ldlq_quantize_indexed(
                W_work, H, _blk_encode, d_block=d_blk, J=J, damp=float(spec.get("damp", 1e-2))
            )
            # Exact Hessian-optimal per-row scale refit folded into scales
            Hf32 = H.to(device=dev, dtype=torch.float32)
            H_eff32 = Hf32 + J.to(device=dev, dtype=torch.float32) if J is not None else Hf32
            num = ((W_work @ Hf32) * Q_raw).sum(dim=-1, keepdim=True)
            den = ((Q_raw @ H_eff32) * Q_raw).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            alpha = (num / den).clamp(0.5, 2.0)
            scales = g_scales * alpha
            Q = Q_raw * alpha
            scale_gran_out = f"group{gs}" if use_grp else "row"
            bpd_scale = (float(scale_bits) / float(gs)) if use_grp else (float(scale_bits) / float(K))
    else:
        if gs > 0:
            n_groups = K // gs
            s_init = base_scale * target_gain  # (M, n_groups, 1)
            W_norm = (W_work.reshape(M, n_groups, gs) / s_init).reshape(M * n_blocks, d_blk)
            codes_flat, recon_flat = encode_mstage_beam_cd(W_norm, Cs, gammas, beam=beam, cd_iters=cd_iters)
            codes = codes_flat.reshape(M, n_blocks, len(Cs))
            recon_grp = recon_flat.reshape(M, n_groups, gs)
            W_grp = W_work.reshape(M, n_groups, gs)
            num = (W_grp * recon_grp).sum(dim=-1, keepdim=True)
            den = (recon_grp * recon_grp).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            scales = (num / den).squeeze(-1)  # (M, n_groups)
            Q = (recon_grp * scales.unsqueeze(-1)).reshape(M, K)
            scale_gran_out = f"group{gs}"
        else:
            s_init = base_scale * target_gain  # (M, 1)
            W_norm = (W_work / s_init).reshape(M * n_blocks, d_blk)
            codes_flat, recon_flat = encode_mstage_beam_cd(W_norm, Cs, gammas, beam=beam, cd_iters=cd_iters)
            codes = codes_flat.reshape(M, n_blocks, len(Cs))
            recon_n = recon_flat.reshape(M, K)
            num = (W_work * recon_n).sum(dim=-1, keepdim=True)
            den = (recon_n * recon_n).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            scales = num / den  # (M, 1)
            Q = recon_n * scales
            scale_gran_out = "row"

    # Optional Cone-RaBitQ / RMS-matched / MMSE rescaling calibration
    if rescaling_mode != "none":
        # Q currently equals optimal LS (MMSE) projection Q_mmse; rho^2 = ||Q_mmse||^2 / ||W||^2
        w_e = float((W_work * W_work).sum().item())
        q_e = float((Q * Q).sum().item())
        rho2 = max(min(q_e / max(w_e, 1e-12), 1.0 - 1e-9), 1e-6)
        N_w = (1.0 - rho2) / rho2
        # Convert Q_mmse (= rho^2 * Q_unb) to desired rescaling mode
        factor = compute_rescaling_gain(N_w, rescaling_mode) * (1.0 + N_w)
        scales = scales * factor
        Q = Q * factor

    if outlier_cols is not None and outlier_vals is not None:
        Q[:, outlier_cols] = outlier_vals

    qw = QuantizedWeight(
        codes=codes,
        gammas=list(gammas),
        scales=scales,
        codebook_names=cb_names,
        d_block=d_blk,
        scale_granularity=scale_gran_out,
        bpd_code=bpd_code,
        bpd_scale=bpd_scale,
        bpd_outlier=bpd_outlier,
        outlier_cols=outlier_cols,
        outlier_vals=outlier_vals,
    )
    return Q.to(dtype=orig_dtype), qw


@torch.no_grad()
def quantize_activation_lattice(X: torch.Tensor, spec: dict[str, Any]) -> torch.Tensor:
    """Quantize activation tensor X (..., K) onto spherical/lattice codebook or scalar baseline."""
    orig_shape = X.shape
    orig_dtype = X.dtype
    K = orig_shape[-1]
    Xf = X.reshape(-1, K).to(torch.float32)
    kind = spec.get("kind", "sphere_mstage")
    rescaling_mode = spec.get("rescaling_mode", "rms_matched")

    if kind == "scalar":
        bits = int(spec.get("bits", 4))
        Q = _quantize_scalar_tensor(Xf, bits=bits, group_size=int(spec.get("group_size", 128)))
        return Q.reshape(orig_shape).to(dtype=orig_dtype)

    if kind == "strict_nv":
        lat = spec.get("lattice", "E8")
        rate = float(spec.get("rate_bpd", 1.5))
        row_rms = Xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        Q_nv = strict_nv_quantize(Xf / row_rms, lat, rate)
        assert isinstance(Q_nv, torch.Tensor)
        Q = Q_nv * row_rms
        return Q.reshape(orig_shape).to(dtype=orig_dtype)

    Cs, gammas, _, d_blk, _ = _resolve_spec_codebooks(spec, X.device)
    if K % d_blk != 0:
        raise ValueError(f"Activation dim K={K} not divisible by d_block={d_blk}")
    row_rms = Xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    c_rms = math.sqrt(sum(float(gammas[t]) ** 2 * float((Cs[t] ** 2).sum(dim=-1).mean().item()) for t in range(len(Cs))))
    s_init = row_rms * (math.sqrt(float(d_blk)) / max(c_rms, 1e-8))
    X_norm = (Xf / s_init).reshape(-1, d_blk)
    _, rec_flat = encode_mstage_beam_cd(
        X_norm,
        Cs,
        gammas,
        beam=int(spec.get("beam", 4)),
        cd_iters=int(spec.get("cd_iters", 1)),
    )
    rec = rec_flat.reshape(-1, K)
    num = (Xf * rec).sum(dim=-1, keepdim=True)
    den = (rec * rec).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    Q_mmse = rec * (num / den)

    if rescaling_mode != "mmse":
        x_e = (Xf * Xf).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q_e = (Q_mmse * Q_mmse).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        rho2 = (q_e / x_e).clamp(1e-5, 1.0)
        if rescaling_mode == "rms_matched":
            Q = Q_mmse / rho2.sqrt()
        elif rescaling_mode == "unbiased":
            Q = Q_mmse / rho2
        else:
            Q = Q_mmse
    else:
        Q = Q_mmse

    return Q.reshape(orig_shape).to(dtype=orig_dtype)


@torch.no_grad()
def simulate_lut_gemv(
    X: torch.Tensor,
    qw: QuantizedWeight,
    Cs: list[torch.Tensor],
    lut_bits: int = 7,
) -> torch.Tensor:
    """Bit-accurate simulation of Signed7Bit [-63,+63] / Signed8Bit [-127,+127] FastScan LUT GEMV.

    Mirrors silicon-architect's exact sm_89 & AVX-512 separate-stage int32 accumulator datapath:
      1. For each input token x and each d_block subspace b, build LUT[b, k] = <x_b, C_t[k]>
      2. Quantize LUT per-subspace to Signed(lut_bits) integers in [-qmax, +qmax]
      3. Accumulate signed LUT lookups across subspaces in exact int32 (separate accumulator per stage t)
      4. Apply FP32 epilogue: sum_t gamma_t * acc_t * scale_lut * weight_scale (+ dense outlier cols).
    """
    dev = X.device
    orig_shape = X.shape
    orig_dtype = X.dtype
    K = orig_shape[-1]
    Xf = X.reshape(-1, K).to(torch.float32)
    B = Xf.shape[0]
    M, n_blocks, m_stages = qw.codes.shape
    d_blk = qw.d_block
    assert n_blocks * d_blk == K

    qmax = (1 << (lut_bits - 1)) - 1  # 63 for Signed7Bit, 127 for Signed8Bit
    # Mask out dense outlier columns before LUT construction so lattice codewords do not double-count
    # activation spikes on outlier_cols (which are added via exact dense matmul Xf[:, oc] @ ov.T below).
    if qw.outlier_cols is not None and qw.outlier_vals is not None:
        oc_mask = qw.outlier_cols.to(dev)
        Xf_lut = Xf.clone()
        Xf_lut[:, oc_mask] = 0.0
    else:
        Xf_lut = Xf
    X_blk = Xf_lut.reshape(B, n_blocks, d_blk)

    # Check if all stages share one codebook (single LUT build!)
    shared = len(Cs) == 1 or all(Cs[t].data_ptr() == Cs[0].data_ptr() for t in range(1, m_stages))

    # Build per-stage (or shared) quantized LUTs: (B, n_blocks, K_t) int32 + lut_scale (B, n_blocks)
    # Note: for group128 we apply lut_scale per subspace before/inside group epilogue;
    # for row-wise scale we fold a single global per-token scale OR exact per-subspace float scale!
    # Hardware builds per-subspace scale OR per-row-of-subspaces (supergroup) scale:
    # Matching silicon-architect's exact Signed7Bit per-subspace / per-token quantized LUT:
    lut_ints: list[torch.Tensor] = []
    lut_scales: list[torch.Tensor] = []
    for t in range(1 if shared else m_stages):
        Ct = Cs[t].to(device=dev, dtype=torch.float32)  # (K_t, d_blk)
        lut_f = torch.matmul(X_blk, Ct.T)               # (B, n_blocks, K_t)
        # Single per-token-per-stage scale allows 100% pure int32 accumulation across all n_blocks!
        max_abs = lut_f.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)  # (B, 1, 1)
        sc = max_abs / float(qmax)
        lut_q = torch.clamp(torch.round(lut_f / sc), -qmax, qmax).to(torch.int32)
        lut_ints.append(lut_q)
        lut_scales.append(sc.squeeze(-1))  # (B, 1)

    Y = torch.zeros((B, M), device=dev, dtype=torch.float32)
    codes_dev = qw.codes.to(dev)
    scales_dev = qw.scales.to(device=dev, dtype=torch.float32)

    # Exact integer-preserving BLAS3 gather-accumulate:
    # Each lut_q entry is an exact integer in [-127, +127] and each signed one-hot weight is in {-1, 0, +1}.
    # Partial sums over chunk_blks <= 64 blocks satisfy |sum| <= 64 * 127 = 8128 << 2^24, so FP32 GEMM
    # (with allow_tf32=False or exact integer rounding) matches exact int32 accumulation bit-for-bit at 500x speed!
    def _exact_signed_lut_sum(
        lut_q_blk: torch.Tensor,  # (B, nb, K_t) int32
        ids_blk: torch.Tensor,    # (M, nb) int64
        sgns_blk: torch.Tensor,   # (M, nb) float32 in {-1, +1}
    ) -> torch.Tensor:
        nb = lut_q_blk.shape[1]
        kt = lut_q_blk.shape[2]
        onehot = torch.zeros((M, nb, kt), device=dev, dtype=torch.float32)
        onehot.scatter_(2, ids_blk.unsqueeze(-1), sgns_blk.unsqueeze(-1))
        # (B, nb*kt) @ (nb*kt, M) -> exact integer matrix (B, M)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            acc_f = torch.matmul(lut_q_blk.reshape(B, nb * kt).to(torch.float32), onehot.reshape(M, nb * kt).T)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return torch.round(acc_f).to(torch.int32)

    gs_lut = _parse_group_size(qw.scale_granularity)
    if gs_lut > 0:
        blks_per_grp = gs_lut // d_blk
        n_groups = n_blocks // blks_per_grp
        for t in range(m_stages):
            lut_q = lut_ints[0 if shared else t]        # (B, n_blocks, K_t) int32
            sc_t = lut_scales[0 if shared else t]       # (B, 1)
            ids_t, sgns_t = unpack_codes(codes_dev[:, :, t])  # (M, n_blocks)
            y_t = torch.zeros((B, M), device=dev, dtype=torch.float32)
            for g in range(n_groups):
                b0, b1 = g * blks_per_grp, (g + 1) * blks_per_grp
                acc_g = _exact_signed_lut_sum(lut_q[:, b0:b1, :], ids_t[:, b0:b1], sgns_t[:, b0:b1])
                y_t += acc_g.to(torch.float32) * scales_dev[:, g].unsqueeze(0)
            Y += float(qw.gammas[t]) * sc_t * y_t
    else:
        blk_chunk = 32
        for t in range(m_stages):
            lut_q = lut_ints[0 if shared else t]        # (B, n_blocks, K_t) int32
            sc_t = lut_scales[0 if shared else t]       # (B, 1)
            ids_t, sgns_t = unpack_codes(codes_dev[:, :, t])  # (M, n_blocks)
            acc = torch.zeros((B, M), device=dev, dtype=torch.int32)
            for b0 in range(0, n_blocks, blk_chunk):
                b1 = min(b0 + blk_chunk, n_blocks)
                acc += _exact_signed_lut_sum(lut_q[:, b0:b1, :], ids_t[:, b0:b1], sgns_t[:, b0:b1])
            Y += float(qw.gammas[t]) * sc_t * acc.to(torch.float32) * scales_dev.T

    if qw.outlier_cols is not None and qw.outlier_vals is not None:
        oc = qw.outlier_cols.to(dev)
        ov = qw.outlier_vals.to(device=dev, dtype=torch.float32)
        Y += Xf[:, oc] @ ov.T

    return Y.reshape(*orig_shape[:-1], M).to(dtype=orig_dtype)
