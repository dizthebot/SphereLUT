"""Exact orthogonal Hadamard, Paley-I (H_12/H_20/H_28), Kronecker rotations, and QuaRot model folding."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch import nn

from lattice_llm.codebooks import resolve_device


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal normalized power-of-2 Fast Walsh-Hadamard Transform along the last dimension."""
    n = x.shape[-1]
    if n == 1:
        return x.clone()
    if n & (n - 1) != 0:
        raise ValueError(f"fwht_last requires power-of-2 last dim, got {n}")
    orig_shape = x.shape
    y = x.reshape(-1, n).contiguous()
    h = 1
    while h < n:
        y = y.view(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h <<= 1
    return (y * (1.0 / math.sqrt(n))).reshape(orig_shape)


@lru_cache(maxsize=8)
def _paley_prime_np(n: int) -> np.ndarray:
    """Exact normalized Paley-I skew-Hadamard matrix for n = p + 1, p prime = 3 (mod 4)."""
    p = n - 1
    assert p % 4 == 3
    qr = {(a * a) % p for a in range(1, p)}
    H = np.empty((n, n), dtype=np.float64)
    H[0, :] = 1.0
    H[1:, 0] = -1.0
    for i in range(p):
        for j in range(p):
            if i == j:
                H[i + 1, j + 1] = 1.0
            else:
                diff = (i - j) % p
                H[i + 1, j + 1] = 1.0 if diff in qr else -1.0
    H /= math.sqrt(float(n))
    return H


@lru_cache(maxsize=2)
def _paley_h28_np() -> np.ndarray:
    """Exact normalized 28x28 Paley-I Hadamard matrix over GF(27) = F_3[t]/(t^3 - t + 1).

    Verified exact: H28 @ H28.T == I_28 to machine precision.
    """
    # Elements of F_27 as triples (a, b, c) for a + b*t + c*t^2 over F_3.
    # t^3 = t - 1 = (2, 1, 0) mod 3; t^4 = t^2 - t = (0, 2, 1) mod 3.
    def mul_f27(u: tuple[int, int, int], v: tuple[int, int, int]) -> tuple[int, int, int]:
        a0, a1, a2 = u
        b0, b1, b2 = v
        c0 = a0 * b0
        c1 = a0 * b1 + a1 * b0
        c2 = a0 * b2 + a1 * b1 + a2 * b0
        c3 = a1 * b2 + a2 * b1
        c4 = a2 * b2
        # Reduce c3 * t^3 = c3 * (t - 1), c4 * t^4 = c4 * (t^2 - t)
        r0 = (c0 - c3) % 3
        r1 = (c1 + c3 - c4) % 3
        r2 = (c2 + c4) % 3
        return (r0, r1, r2)

    elems = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]
    qr = {mul_f27(u, u) for u in elems if u != (0, 0, 0)}
    assert len(qr) == 13
    H = np.empty((28, 28), dtype=np.float64)
    H[0, :] = 1.0
    H[1:, 0] = -1.0
    for i, ei in enumerate(elems):
        for j, ej in enumerate(elems):
            if i == j:
                H[i + 1, j + 1] = 1.0
            else:
                diff = ((ei[0] - ej[0]) % 3, (ei[1] - ej[1]) % 3, (ei[2] - ej[2]) % 3)
                H[i + 1, j + 1] = 1.0 if diff in qr else -1.0
    H /= math.sqrt(28.0)
    return H


def paley_h12(device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.from_numpy(_paley_prime_np(12)).to(device=resolve_device(device), dtype=dtype)


def paley_h20(device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.from_numpy(_paley_prime_np(20)).to(device=resolve_device(device), dtype=dtype)


def paley_h28(device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthogonal 28x28 Paley-I Hadamard matrix (H28 @ H28.T == I_28)."""
    return torch.from_numpy(_paley_h28_np()).to(device=resolve_device(device), dtype=dtype)


def _factor_kronecker_dim(d: int) -> tuple[list[int], int]:
    """Factor d = (prod of Paley/identity factors) * 2^m for exact zero-padding Kronecker-Hadamard.

    Explicit zero-padding support:
      - power-of-2: 128, 256, 512, 1024, 2048, 4096, 8192 -> ([], d)
      - 1536 = 12 * 128 -> ([12], 128)
      - 3072 = 12 * 256 -> ([12], 256)
      - 8960 = 28 * 20 * 16 -> ([28, 20], 16)
      - 11008 = 43 * 256 -> ([43], 256)  (I_43 (x) H_256)
      - 14336 = 28 * 512 -> ([28], 512)
    """
    if d & (d - 1) == 0:
        return [], d
    # Exact special cases for exact LLM hidden/MLP shapes
    if d == 8960:
        return [28, 20], 16
    if d == 11008:
        return [43], 256
    if d == 14336:
        return [28], 512
    if d == 1536:
        return [12], 128
    if d == 3072:
        return [12], 256
    if d == 3584:
        return [28], 128
    if d == 2560:
        return [20], 128
    if d == 5120:
        return [20], 256
    if d == 18944:
        return [37], 512

    # General exact greedy factoring into {28, 20, 12} * 2^m, with identity remainder if prime factor left
    rem = d
    pow2 = 1
    while rem % 2 == 0:
        rem //= 2
        pow2 *= 2

    factors: list[int] = []
    # Re-absorb factors of 4 from pow2 when rem has 7 (28=7*4), 5 (20=5*4), or 3 (12=3*4)
    for odd_p, h_sz in ((7, 28), (5, 20), (3, 12)):
        while rem % odd_p == 0 and pow2 >= 4:
            rem //= odd_p
            pow2 //= 4
            factors.append(h_sz)
    if rem > 1:
        factors.append(rem)
    return factors, pow2


def _get_factor_matrix(f: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if f == 28:
        return paley_h28(device=device, dtype=dtype)
    if f == 20:
        return paley_h20(device=device, dtype=dtype)
    if f == 12:
        return paley_h12(device=device, dtype=dtype)
    return None  # Identity block I_f


def kronecker_hadamard_last(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply exact orthogonal Kronecker-Hadamard transform along the last dim (zero padding).

    Forward (`inverse=False`): y = (x * signs) @ R^T, where R = H_{f1} (x) ... (x) H_{2^m}.
    Inverse (`inverse=True`):  x = (y @ R) * signs, exact inverse even for skew-Hadamard H_12/20/28.
    """
    d = x.shape[-1]
    orig_shape = x.shape
    orig_dtype = x.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    y = x.to(dtype=work_dtype)

    if signs is not None and not inverse:
        y = y * signs.to(device=y.device, dtype=work_dtype)

    factors, pow2 = _factor_kronecker_dim(d)
    if not factors:
        y = fwht_last(y)
    else:
        # Reshape into (batch, f_0, f_1, ..., pow2) and contract each mode orthogonally
        dims = list(factors) + [pow2]
        y = y.reshape(-1, *dims)
        # Power-of-2 Sylvester Hadamard (symmetric orthogonal) on the last mode
        if pow2 > 1:
            y = fwht_last(y)
        # Apply each Paley factor H_f along its mode (H^T for forward, H for inverse)
        for ax, f in enumerate(factors, start=1):
            H = _get_factor_matrix(f, device=y.device, dtype=work_dtype)
            if H is None:
                continue  # I_f block
            M = H if inverse else H.T
            # Move axis `ax` to last dim, matmul, move back
            y = torch.movedim(y, ax, -1)
            y = y @ M
            y = torch.movedim(y, -1, ax)
        y = y.reshape(orig_shape)

    if signs is not None and inverse:
        y = y * signs.to(device=y.device, dtype=work_dtype)

    return y.to(dtype=orig_dtype)


def mlp_fwht_block_size(d: int, max_block: int = 512) -> int:
    """Largest power-of-2 block size <= min(d, max_block) dividing `d` (exact runtime smem contract)."""
    if d <= 0:
        raise ValueError(f"Expected positive dimension, got {d}")
    largest_pow2 = d & -d
    return min(int(largest_pow2), int(max_block))


def block_fwht_last(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
    max_block: int = 512,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact orthogonal block-FWHT `(I_{d/B} x H_B)` along the last dim (matches CUDA/CPU `swiglu_fwht_mlp_kernel`).

    Forward (`inverse=False`): `y = (x * signs) @ (I_{d/B} x H_B)`.
    Inverse (`inverse=True`):  `x = (y @ (I_{d/B} x H_B)) * signs` (H_B is symmetric orthogonal).
    """
    d = int(x.shape[-1])
    blk = int(block_size) if (block_size is not None and block_size > 0) else mlp_fwht_block_size(d, max_block=max_block)
    if blk <= 0 or (blk & (blk - 1)) != 0 or d % blk != 0:
        raise ValueError(f"Invalid block_size={blk} for dim={d}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    y = x.to(dtype=work_dtype)
    if signs is not None and not inverse:
        y = y * signs.to(device=y.device, dtype=work_dtype)
    n_blk = d // blk
    y = fwht_last(y.reshape(-1, n_blk, blk)).reshape(orig_shape)
    if signs is not None and inverse:
        y = y * signs.to(device=y.device, dtype=work_dtype)
    return y.to(dtype=orig_dtype)


def make_random_signs(d: int, seed: int, device: str | torch.device = "cuda") -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (d,), generator=gen, dtype=torch.int64)
    signs = torch.where(bits == 0, 1.0, -1.0).to(dtype=torch.float32, device=resolve_device(device))
    return signs


def _get_transformer_parts(model: nn.Module) -> tuple[Any, Any, Any, Any]:
    inner: Any = getattr(model, "model", None) or getattr(model, "transformer", None)
    if inner is None:
        raise ValueError("Unsupported model structure: expected .model or .transformer attribute")
    return inner.embed_tokens, inner.layers, inner.norm, model.lm_head


@torch.no_grad()
def _fuse_rmsnorm_into_linears(norm: Any, linears: list[Any]) -> None:
    if not hasattr(norm, "weight") or norm.weight is None:
        return
    w_norm = norm.weight.detach().to(torch.float64)
    for lin in linears:
        w = lin.weight.detach().to(torch.float64)
        w.mul_(w_norm.unsqueeze(0))
        lin.weight.copy_(w.to(dtype=lin.weight.dtype))
    norm.weight.fill_(1.0)


@torch.no_grad()
def fold_quarot_rotations(
    model: nn.Module,
    seed: int = 20261208,
    register_hooks: bool = True,
    mlp_block_fwht: bool = True,
    mlp_max_block: int = 512,
) -> dict[str, Any]:
    """Fold exact orthogonal QuaRot/SpinQuant rotations statically into a Llama/Qwen2/Qwen3/SmolLM2 model.

    Statically folded (ZERO online rotation cost):
      1. All residual RMSNorm weights absorbed into adjacent linear layers (unties tied lm_head first!).
         Per-head QK-RMSNorm (`self_attn.q_norm`, `self_attn.k_norm` on Qwen3) is preserved untouched
         (exact invariance under `R_1` and `R_2` per Lean Theorem T6a).
      2. Global residual rotation R_1 (Kronecker-Hadamard on d_model, incl. Paley-I H_20 x H_256 for
         H=5120 and H_20 x H_128 for H=2560) folded into embed_tokens, q/k/v/o_proj, gate/up/down_proj,
         and lm_head.
      3. Per-head H_{d_h} folded statically into v_proj (output) and o_proj (input) — GQA-safe &
         decoupled `q_dim = n_q * head_dim != hidden_size` safe (Qwen3-0.6B!).
      4. MLP intermediate rotation R_mlp (`I_{I/B} x H_B`, `B = min(I & -I, 512)` when
         `mlp_block_fwht=True`, matching CUDA/CPU `swiglu_fwht_mlp_kernel` bit-for-bit across all
         Qwen2.5 & Qwen3 intermediate dims) folded into down_proj (input), paired with an online
         pre-hook on every down_proj (SwiGLU does not commute with R_mlp).

    Returns a metadata dict including `signs_r1`, `signs_mlp`, `head_dim`, `mlp_fwht_block`, `hooks`,
    and `remove_hooks`.
    """
    embed, layers, final_norm, lm_head = _get_transformer_parts(model)
    d_model = int(embed.weight.shape[1])
    device = embed.weight.device

    # CRITICAL: Untie lm_head from embed_tokens before mutating either!
    tied_initially = lm_head.weight.data_ptr() == embed.weight.data_ptr()
    if tied_initially:
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    # 1. Fuse all RMSNorm weights into downstream linears
    for layer in layers:
        attn = layer.self_attn
        mlp = layer.mlp
        _fuse_rmsnorm_into_linears(layer.input_layernorm, [attn.q_proj, attn.k_proj, attn.v_proj])
        _fuse_rmsnorm_into_linears(layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj])
    _fuse_rmsnorm_into_linears(final_norm, [lm_head])

    # 2. Generate deterministic orthogonal rotation signs
    signs_r1 = make_random_signs(d_model, seed=seed, device=device)
    signs_r1_f64 = signs_r1.to(torch.float64)

    d_intermediate = int(layers[0].mlp.down_proj.in_features)
    signs_mlp = make_random_signs(d_intermediate, seed=seed + 1009, device=device)
    signs_mlp_f64 = signs_mlp.to(torch.float64)

    # Infer head_dim cleanly across Qwen2 / Llama / SmolLM2 configs
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "head_dim", None) is not None:
        head_dim = int(cfg.head_dim)
    elif cfg is not None and getattr(cfg, "num_attention_heads", None) is not None:
        head_dim = d_model // int(cfg.num_attention_heads)
    else:
        head_dim = int(getattr(layers[0].self_attn, "head_dim", 128))

    # 3. Rotate embed_tokens & lm_head by R_1 along d_model
    e_w = embed.weight.detach().to(torch.float64)
    embed.weight.copy_(kronecker_hadamard_last(e_w, signs_r1_f64).to(dtype=embed.weight.dtype))

    lm_w = lm_head.weight.detach().to(torch.float64)
    lm_head.weight.copy_(kronecker_hadamard_last(lm_w, signs_r1_f64).to(dtype=lm_head.weight.dtype))

    hooks: list[Any] = []

    # 4. Fold per-layer rotations
    for layer in layers:
        attn = layer.self_attn
        mlp = layer.mlp

        # Input-side R_1 on q, k, v, gate, up: W' = kronecker(W, signs_r1) along in_features
        for lin in (attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj):
            w = lin.weight.detach().to(torch.float64)
            lin.weight.copy_(kronecker_hadamard_last(w, signs_r1_f64).to(dtype=lin.weight.dtype))

        # Output-side R_1 on o_proj and down_proj: W' = (kronecker(W^T, signs_r1))^T along out_features
        for lin in (attn.o_proj, mlp.down_proj):
            w = lin.weight.detach().to(torch.float64)
            w_rot = kronecker_hadamard_last(w.T, signs_r1_f64).T
            lin.weight.copy_(w_rot.to(dtype=lin.weight.dtype))
            if lin.bias is not None:
                b = lin.bias.detach().to(torch.float64)
                lin.bias.copy_(kronecker_hadamard_last(b, signs_r1_f64).to(dtype=lin.bias.dtype))

        # Head-wise H_{head_dim} statically folded into v_proj (out) and o_proj (in) — GQA-safe!
        if (head_dim & (head_dim - 1)) == 0:
            v_w = attn.v_proj.weight.detach().to(torch.float64)
            n_kv = v_w.shape[0] // head_dim
            v_w = v_w.view(n_kv, head_dim, d_model).transpose(1, 2)  # (n_kv, d_model, head_dim)
            v_w = fwht_last(v_w).transpose(1, 2).reshape(n_kv * head_dim, d_model)
            attn.v_proj.weight.copy_(v_w.to(dtype=attn.v_proj.weight.dtype))
            if attn.v_proj.bias is not None:
                v_b = attn.v_proj.bias.detach().to(torch.float64).view(n_kv, head_dim)
                attn.v_proj.bias.copy_(fwht_last(v_b).reshape(-1).to(dtype=attn.v_proj.bias.dtype))

            o_w = attn.o_proj.weight.detach().to(torch.float64)
            n_q = o_w.shape[1] // head_dim
            o_w = fwht_last(o_w.view(d_model, n_q, head_dim)).reshape(d_model, n_q * head_dim)
            attn.o_proj.weight.copy_(o_w.to(dtype=attn.o_proj.weight.dtype))

        # Input-side R_mlp folded into down_proj, matched by online pre-hook on SwiGLU output
        d_w = mlp.down_proj.weight.detach().to(torch.float64)
        mlp_blk = mlp_fwht_block_size(d_intermediate, max_block=mlp_max_block)
        if mlp_block_fwht:
            mlp.down_proj.weight.copy_(
                block_fwht_last(d_w, signs_mlp_f64, block_size=mlp_blk).to(dtype=mlp.down_proj.weight.dtype)
            )
        else:
            mlp.down_proj.weight.copy_(kronecker_hadamard_last(d_w, signs_mlp_f64).to(dtype=mlp.down_proj.weight.dtype))

        if register_hooks:
            def _make_down_hook(s_vec: torch.Tensor, use_blk: bool = mlp_block_fwht, blk_sz: int = mlp_blk):
                def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                    x_in = inputs[0]
                    if use_blk:
                        x_rot = block_fwht_last(x_in, s_vec.to(device=x_in.device), block_size=blk_sz)
                    else:
                        x_rot = kronecker_hadamard_last(x_in, s_vec.to(device=x_in.device))
                    return (x_rot, *inputs[1:])

                return _pre_hook

            hooks.append(mlp.down_proj.register_forward_pre_hook(_make_down_hook(signs_mlp)))

    def _remove_hooks() -> None:
        for h in hooks:
            h.remove()
        hooks.clear()

    return {
        "seed": seed,
        "d_model": d_model,
        "d_intermediate": d_intermediate,
        "head_dim": head_dim,
        "mlp_fwht_block": mlp_fwht_block_size(d_intermediate, max_block=mlp_max_block) if mlp_block_fwht else 0,
        "untied_lm_head": tied_initially,
        "signs_r1": signs_r1,
        "signs_mlp": signs_mlp,
        "online_down_proj_hook": register_hooks,
        "online_post_rope_qk_fwht_dim": head_dim,
        "hooks": hooks,
        "remove_hooks": _remove_hooks,
    }
