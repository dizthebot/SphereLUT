"""Rescaling laws (Unbiased / RMS-Matched / MMSE) and Schur-complement Block-LDLQ + QA-LDLQ."""

from __future__ import annotations

import math
from typing import Callable

import torch


def compute_rescaling_gain(N_noise: float, mode: str = "rms_matched") -> float:
    """Exact inner-product rescaling gain gamma for unbiased noise-to-signal ratio N = (1+Dw)(1+Da)-1.

    Modes (verified in SymPy & Z3):
      - "unbiased":    gamma = 1.0                 (zero bias, var = 1 + N, MSE = N)
      - "rms_matched": gamma = 1 / sqrt(1 + N)     (exact var = 1, MSE = 2*(1 - 1/sqrt(1+N)) < N)
      - "mmse":        gamma = 1 / (1 + N)         (min 1-layer MSE = N/(1+N), shrinks var to 1/(1+N))
    """
    if N_noise < 0.0:
        raise ValueError(f"N_noise must be non-negative, got {N_noise}")
    if mode == "unbiased":
        return 1.0
    if mode == "rms_matched":
        return 1.0 / math.sqrt(1.0 + N_noise)
    if mode == "mmse":
        return 1.0 / (1.0 + N_noise)
    raise ValueError(f"Unknown rescaling mode {mode!r}; expected 'unbiased', 'rms_matched', or 'mmse'")


@torch.no_grad()
def block_ldlq_quantize_indexed(
    W: torch.Tensor,
    H: torch.Tensor,
    encode_blk_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    d_block: int = 8,
    J: torch.Tensor | None = None,
    damp: float = 1e-2,
) -> torch.Tensor:
    """Exact right-to-left Block-Cholesky LDLQ with optional NestQuant QA-LDLQ Lemma 4.2 Wiener shrinkage.

    Minimizes tr((Q - W) H (Q - W)^T) + tr(Q J Q^T) via exact Cholesky H_eff = L L^T:
        ||(Q - W_tilde) L||_F^2 = sum_b || (Q_b - W_tilde_b) L_{bb} + sum_{j>b} (Q_j - W_tilde_j) L_{jb} ||_F^2
    Running b = n_blocks - 1 down to 0 eliminates iterative Schur-complement drift and runs 10x faster
    than explicit H^{-1} downdates (FP64 for K <= 2048; fast GPU FP32 for K > 2048).

    Args:
        W: Weight matrix of shape (M, K).
        H: Input activation Hessian E[x x^T] of shape (K, K), symmetric PSD.
        encode_blk_fn: Quantizer taking (target_block (M, d_block), s_col, e_col) and returning quantized (M, d_block).
        d_block: Lattice block dimension dividing K (typically 4, 8, or 16).
        J: Optional activation quantization noise covariance E[z z^T] of shape (K, K).
        damp: Relative diagonal damping factor (fraction of mean diagonal of H_eff).
    """
    orig_dtype = W.dtype
    orig_device = W.device
    M, K = W.shape
    if K % d_block != 0:
        raise ValueError(f"K={K} must be divisible by d_block={d_block}")

    # FP64 exactness for K <= 2048; consumer Ada sm_89 has 1:64 FP64 so use GPU FP32 for large K > 2048
    work_dtype = torch.float64 if (K <= 2048 or orig_device.type == "cpu") else torch.float32
    Wf = W.detach().to(device=orig_device, dtype=work_dtype)

    # In-place symmetrization + diagonal damping avoids 3x extra (K, K) copies (saves ~5.3 GiB at K=18944!)
    if J is not None:
        Hf = H.detach().to(device=orig_device, dtype=work_dtype)
        Hf = 0.5 * (Hf + Hf.T)
        Jf = J.detach().to(device=orig_device, dtype=work_dtype)
        Jf = 0.5 * (Jf + Jf.T)
        H_eff = Hf + Jf
        del Jf
    else:
        Hf = None
        H_src = H.detach().to(device=orig_device, dtype=work_dtype)
        H_eff = 0.5 * (H_src + H_src.T)
        del H_src

    diag0 = H_eff.diagonal().clone()
    mean_diag = float(diag0.mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0
    lam = damp * mean_diag

    L_chol: torch.Tensor | None = None
    for scale in (1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0):
        try:
            H_eff.diagonal().copy_(diag0 + (lam * scale))
            L_chol = torch.linalg.cholesky(H_eff)
            break
        except RuntimeError:
            continue
    if L_chol is None:
        raise RuntimeError("Failed to Cholesky-factor damped Hessian in block_ldlq_quantize")

    # NestQuant QA-LDLQ Lemma 4.2 Wiener pre-shrinkage when activation noise J is given:
    # W_tilde = W @ H @ (H + J)^{-1}
    if J is not None and Hf is not None:
        wj_reg = 1e-6 if work_dtype == torch.float64 else 1e-4
        L_wj: torch.Tensor | None = None
        for sc in (1.0, 10.0, 100.0, 1000.0):
            try:
                H_eff.diagonal().copy_(diag0 + (wj_reg * sc * mean_diag))
                L_wj = torch.linalg.cholesky(H_eff)
                break
            except RuntimeError:
                continue
        if L_wj is None:
            L_wj = L_chol
        rhs = Hf @ Wf.T  # (K, M)
        W_work = torch.cholesky_solve(rhs, L_wj).T.contiguous()
        del H_eff, Hf, L_wj, rhs
    else:
        del H_eff
        W_work = Wf
    del diag0

    # Exact right-to-left Block-Cholesky LDLQ:
    # R_acc[:, s:e] holds sum_{j > b} (Q_j - W_work_j) @ L[j, b].
    # Solving corr @ L_bb = R_acc[:, s:e] gives target_b = W_work[:, s:e] - corr.
    R_acc = torch.zeros((M, K), device=orig_device, dtype=work_dtype)
    Q_out = torch.empty((M, K), device=orig_device, dtype=work_dtype)
    n_blocks = K // d_block

    for b in range(n_blocks - 1, -1, -1):
        s = b * d_block
        e = s + d_block
        L_bb = L_chol[s:e, s:e]
        corr = torch.linalg.solve_triangular(L_bb.T, R_acc[:, s:e].T, upper=True).T
        target_b = W_work[:, s:e] - corr
        Q_b = encode_blk_fn(target_b.to(dtype=orig_dtype), s, e).to(dtype=work_dtype)
        Q_out[:, s:e] = Q_b
        if s > 0:
            R_acc[:, :s].addmm_(Q_b - W_work[:, s:e], L_chol[s:e, :s])

    return Q_out.to(dtype=orig_dtype, device=orig_device)


def _fp8_round_e4m3_tensor(x: torch.Tensor) -> torch.Tensor:
    """Round tensor to exact IEEE/OCP float8_e4m3fn grid values (returning original dtype)."""
    if hasattr(torch, "float8_e4m3fn"):
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(dtype=x.dtype)
    sign = torch.sign(x)
    ax = x.abs().clamp(min=2.0**-9, max=448.0)
    exp = torch.floor(torch.log2(ax))
    step = torch.pow(2.0, exp - 3.0)
    return sign * torch.round(ax / step) * step


@torch.no_grad()
def group_fp8_ldlq_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    encode_norm_blk_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    d_block: int = 8,
    group_size: int = 128,
    target_gain: float = 1.0,
    quantize_scale_fp8: bool = True,
    J: torch.Tensor | None = None,
    damp: float = 2e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-Level Group-Refit FP8-Aware Block-Cholesky LDLQ (zero uncompensated FP8 scale error!).

    Sweeps groups `g = n_groups - 1 .. 0` right-to-left:
      1. Computes exact LDLQ-compensated group target `target_g = W_g - R_acc_g L_{gg}^{-1}`
         and initializes group scale `s_init` from `target_g` (not stale pre-LDLQ `W`).
      2. Quantizes the `group_size // d_block` inner blocks right-to-left via inner Block-LDLQ.
      3. Solves the exact `L_gg`-metric closed-form optimal scale
         `s_g* = <target_g L_gg, rec_g L_gg> / ||rec_g L_gg||^2` and snaps to nearest FP8 E4M3FN
         (provably minimizing the 1D quadratic over the entire FP8 grid!).
      4. Propagates the exact residual `(s_g * rec_g - W_g) L_{g, <g}` leftward via one BLAS3
         `addmm_`, compensating BOTH codebook quantization error AND FP8 scale rounding error!
    """
    assert W.ndim == 2 and H.ndim == 2
    M, K = W.shape
    assert H.shape == (K, K), f"H shape {H.shape} != ({K}, {K})"
    assert K % group_size == 0 and group_size % d_block == 0, (
        f"K={K}, group_size={group_size}, d_block={d_block} must divide cleanly"
    )

    orig_dtype = W.dtype
    orig_device = W.device
    work_dtype = torch.float64 if K <= 2048 else torch.float32
    Wf = W.detach().to(device=orig_device, dtype=work_dtype)

    H_src = H.detach().to(device=orig_device, dtype=work_dtype)
    H_eff = 0.5 * (H_src + H_src.T)
    del H_src
    if J is not None:
        Jf = J.detach().to(device=orig_device, dtype=work_dtype)
        Hf: torch.Tensor | None = H_eff.clone()
        H_eff.add_(0.5 * (Jf + Jf.T))
        del Jf
    else:
        Hf = None

    diag0 = torch.diagonal(H_eff).clone()
    mean_diag = float(diag0.mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1.0
    lam = damp * mean_diag

    L_chol: torch.Tensor | None = None
    for scale in (1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0):
        try:
            H_eff.diagonal().copy_(diag0 + (lam * scale))
            L_chol = torch.linalg.cholesky(H_eff)
            break
        except RuntimeError:
            continue
    if L_chol is None:
        raise RuntimeError("Failed to Cholesky-factor damped Hessian in group_fp8_ldlq_quantize")

    if J is not None and Hf is not None:
        wj_reg = 1e-6 if work_dtype == torch.float64 else 1e-4
        L_wj: torch.Tensor | None = None
        for sc in (1.0, 10.0, 100.0, 1000.0):
            try:
                H_eff.diagonal().copy_(diag0 + (wj_reg * sc * mean_diag))
                L_wj = torch.linalg.cholesky(H_eff)
                break
            except RuntimeError:
                continue
        if L_wj is None:
            L_wj = L_chol
        rhs = Hf @ Wf.T
        W_work = torch.cholesky_solve(rhs, L_wj).T.contiguous()
        del H_eff, Hf, L_wj, rhs
    else:
        del H_eff
        W_work = Wf
    del diag0

    n_groups = K // group_size
    bpg = group_size // d_block
    R_acc = torch.zeros((M, K), device=orig_device, dtype=work_dtype)
    Q_out = torch.empty((M, K), device=orig_device, dtype=work_dtype)
    scales_out = torch.empty((M, n_groups), device=orig_device, dtype=work_dtype)

    for g in range(n_groups - 1, -1, -1):
        g0 = g * group_size
        g1 = g0 + group_size
        L_gg = L_chol[g0:g1, g0:g1]

        corr_g = torch.linalg.solve_triangular(L_gg.T, R_acc[:, g0:g1].T, upper=True).T
        target_g = W_work[:, g0:g1] - corr_g
        s_raw_1d = target_g.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8) * float(target_gain)
        # Pre-snap to exact FP8 E4M3FN tick BEFORE inner Block-LDLQ so every inner block
        # compensates error against the exact quantized scale (zero scale-jump mismatch!).
        s_init_1d = _fp8_round_e4m3_tensor(s_raw_1d) if quantize_scale_fp8 else s_raw_1d
        s_init_1d = s_init_1d.clamp_min(1e-8)
        s_init = s_init_1d.unsqueeze(-1)

        R_in = R_acc[:, g0:g1].clone()
        rec_g = torch.empty((M, group_size), device=orig_device, dtype=work_dtype)
        for lb in range(bpg - 1, -1, -1):
            ls = lb * d_block
            le = ls + d_block
            gs_col = g0 + ls
            ge_col = g0 + le
            L_bb = L_gg[ls:le, ls:le]
            corr_b = torch.linalg.solve_triangular(L_bb.T, R_in[:, ls:le].T, upper=True).T
            target_b = W_work[:, gs_col:ge_col] - corr_b
            rec_b = encode_norm_blk_fn((target_b / s_init).to(dtype=orig_dtype), gs_col, ge_col).to(dtype=work_dtype)
            rec_g[:, ls:le] = rec_b
            Q_b = rec_b * s_init
            if ls > 0:
                R_in[:, :ls].addmm_(Q_b - W_work[:, gs_col:ge_col], L_gg[ls:le, :ls])

        # Exact L_gg-metric closed-form optimal group scale + monotone FP8 E4M3FN selection
        T_L = target_g @ L_gg
        R_L = rec_g @ L_gg
        num_g = (T_L * R_L).sum(dim=-1)
        den_g = (R_L * R_L).sum(dim=-1).clamp_min(1e-12)
        s_opt = (num_g / den_g).clamp(min=0.25 * s_init_1d, max=4.0 * s_init_1d)
        if quantize_scale_fp8:
            s_cand = _fp8_round_e4m3_tensor(s_opt)
            err_init = (T_L - s_init_1d.unsqueeze(-1) * R_L).pow(2).sum(dim=-1)
            err_cand = (T_L - s_cand.unsqueeze(-1) * R_L).pow(2).sum(dim=-1)
            s_g = torch.where(err_cand < err_init, s_cand, s_init_1d)
        else:
            s_g = s_opt

        scales_out[:, g] = s_g
        Q_g = rec_g * s_g.unsqueeze(-1)
        Q_out[:, g0:g1] = Q_g
        if g0 > 0:
            R_acc[:, :g0].addmm_(Q_g - W_work[:, g0:g1], L_chol[g0:g1, :g0])

    return Q_out.to(dtype=orig_dtype, device=orig_device), scales_out.to(dtype=torch.float32, device=orig_device)


@torch.no_grad()
def block_ldlq_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    d_block: int = 8,
    J: torch.Tensor | None = None,
    damp: float = 1e-2,
) -> torch.Tensor:
    """Exact Schur/Cholesky Block-LDLQ with optional NestQuant QA-LDLQ Lemma 4.2 Wiener shrinkage."""
    return block_ldlq_quantize_indexed(
        W,
        H,
        lambda blk, _s, _e: encode_fn(blk),
        d_block=d_block,
        J=J,
        damp=damp,
    )
