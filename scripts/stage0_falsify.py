"""Stage 0 Fast Analytical & Synthetic Falsification Gate (< 5 min).

Verifies:
  1. SHA-256 loading of all local codebooks + deterministic training of all 6 multi-shell VQ codebooks.
  2. Exact orthogonality & invertibility of FWHT, Paley H_12/H_20/H_28, and Kronecker-Hadamard across
     all target LLM dims (128..14336) + QuaRot folding parity (< 1e-4) on a synthetic GQA Transformer.
  3. Exhaustive 65,536-pair verification of the 56B Dual-Bent Kerdock K(4) inner-product table
     and exact matmul parity vs explicit reconstruction.
  4. Hardware-faithful Signed7Bit/Signed8Bit LUT GEMV parity vs explicit reconstruction.
  5. Strict exact-2^(dR) Nested Voronoi vs Multi-Stage Residual SphereScan rate-distortion table.
  6. Block-LDLQ + NestQuant QA-LDLQ Lemma 4.2 Wiener improvement under correlated Hessian + activation noise.
  7. 32-layer synthetic Pre-Norm SwiGLU + Softmax KL falsification comparing Unbiased / RMS-Matched / MMSE,
     FP16 vs Quantized residual stream, and Asymmetric Strategy B vs Symmetric W+A.

Writes results/stage0/stage0_report.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lattice_llm.codebooks import (
    build_kerdock_k4_lines,
    get_kerdock_masks,
    load_codebook,
    load_or_train_multishell,
    resolve_device,
)
from lattice_llm.quantizers import (
    build_dual_bent_k4_table,
    dual_bent_k4_inner_product,
    dual_bent_k4_matmul,
    encode_mstage_beam_cd,
    quantize_linear_weight,
    simulate_lut_gemv,
    strict_nv_quantize,
)
from lattice_llm.rescaling import compute_rescaling_gain
from lattice_llm.rotations import (
    fold_quarot_rotations,
    kronecker_hadamard_last,
    make_random_signs,
    paley_h12,
    paley_h20,
    paley_h28,
)

ROOT = Path(__file__).resolve().parents[1]


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class _TinyGQAAttn(nn.Module):
    def __init__(self, d_model: int, n_q: int, n_kv: int) -> None:
        super().__init__()
        self.head_dim = d_model // n_q
        self.n_q = n_q
        self.n_kv = n_kv
        self.q_proj = nn.Linear(d_model, n_q * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(n_q * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class _TinyMLP(nn.Module):
    def __init__(self, d_model: int, d_inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_inter, bias=False)
        self.up_proj = nn.Linear(d_model, d_inter, bias=False)
        self.down_proj = nn.Linear(d_inter, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int, d_inter: int, n_q: int, n_kv: int) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d_model)
        self.self_attn = _TinyGQAAttn(d_model, n_q, n_kv)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinyMLP(d_model, d_inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_inter: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        nn.init.normal_(self.embed_tokens.weight, std=0.05)
        self.layers = nn.ModuleList([_TinyLayer(d_model, d_inter, n_q=6, n_kv=2) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 384, d_inter: int = 896, n_layers: int = 2) -> None:
        super().__init__()
        self.model = _TinyInnerModel(vocab, d_model, d_inter, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        # Tie lm_head to embed_tokens to test untying safety!
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x: torch.Tensor = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return self.lm_head(self.model.norm(x))


def _sqnr_db(x: torch.Tensor | np.ndarray, xh: torch.Tensor | np.ndarray) -> tuple[float, float]:
    if isinstance(x, torch.Tensor):
        err = float(((x - xh) ** 2).mean().item())
        sig = float((x**2).mean().item())
    else:
        err = float(np.mean((x - xh) ** 2))
        sig = float(np.mean(x**2))
    d_mse = err / max(sig, 1e-12)
    snr = 10.0 * math.log10((1.0 - d_mse) / max(d_mse, 1e-12)) if d_mse < 1.0 else -10.0 * math.log10(max(d_mse, 1e-12))
    return d_mse, snr


def run_synthetic_32l_audit(seed: int = 20261208) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)

    def rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    def softmax(z: np.ndarray) -> np.ndarray:
        zm = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(zm)
        return e / np.sum(e, axis=-1, keepdims=True)

    configs = [
        ("1b-Cube W+A unbiased (FP16 res)", 0.5708, 0.5708, "unbiased", False, 0.0),
        ("1b-Cube W+A RMS-match (FP16 res)", 0.5708, 0.5708, "rms_matched", False, 0.0),
        ("1b-E8(240) W+A RMS-match (FP16 res)", 0.3928, 0.3928, "rms_matched", False, 0.0),
        ("1b-E8(240) W+A unbiased (QUANT res)", 0.3928, 0.3928, "unbiased", True, 0.3928),
        ("1.5b-BW16 W+A RMS-match (FP16 res)", 0.2200, 0.2200, "rms_matched", False, 0.0),
        ("2.0b-BW16 W+A RMS-match (FP16 res)", 0.1050, 0.1050, "rms_matched", False, 0.0),
        ("2.0b-BW16 W+A unbiased (QUANT res)", 0.1050, 0.1050, "unbiased", True, 0.1050),
        ("Asym W1.5(K4) + A-FP16 (RMS)", 0.2400, 0.0000, "rms_matched", False, 0.0),
        ("Asym W2.0(D8) + A-FP16 (RMS)", 0.1050, 0.0000, "rms_matched", False, 0.0),
    ]

    L, d, B = 32, 256, 64
    scale_w = 1.0 / math.sqrt(d)
    scale_down = math.sqrt(0.45) / math.sqrt(d)
    rows: list[dict[str, Any]] = []

    for name, Dw, Da, mode, qres, Dres in configs:
        r = np.random.default_rng(11)
        x0 = r.standard_normal((B, d))
        x_fp = x0.copy()
        x_q = x0.copy()
        gw = compute_rescaling_gain(Dw, mode)
        ga = compute_rescaling_gain(Da, mode)
        gr = compute_rescaling_gain(Dres, mode) if qres else 1.0

        def q_mm(xin: np.ndarray, W: np.ndarray) -> np.ndarray:
            sx = np.sqrt(np.mean(xin**2, axis=-1, keepdims=True))
            sw = math.sqrt(float(np.mean(W**2)))
            xa = ga * (xin + math.sqrt(Da) * r.standard_normal(xin.shape) * sx)
            Wq = gw * (W + math.sqrt(Dw) * r.standard_normal(W.shape) * sw)
            return xa @ Wq.T

        for _ in range(L):
            Wg = r.standard_normal((d, d)) * scale_w
            Wu = r.standard_normal((d, d)) * scale_w
            Wd = r.standard_normal((d, d)) * scale_down
            h_fp = rmsnorm(x_fp)
            g_fp, u_fp = h_fp @ Wg.T, h_fp @ Wu.T
            x_fp = x_fp + ((g_fp / (1.0 + np.exp(-g_fp))) * u_fp) @ Wd.T

            h_q = rmsnorm(x_q)
            g_q, u_q = q_mm(h_q, Wg), q_mm(h_q, Wu)
            x_q = x_q + q_mm((g_q / (1.0 + np.exp(-g_q))) * u_q, Wd)
            if qres:
                sr = np.sqrt(np.mean(x_q**2, axis=-1, keepdims=True))
                x_q = gr * (x_q + math.sqrt(Dres) * r.standard_normal(x_q.shape) * sr)

        def met(ref: np.ndarray, est: np.ndarray) -> tuple[float, float, float]:
            num = float(np.sum(ref * est))
            den = float(np.sum(ref * ref) * np.sum(est * est))
            rho2 = (num * num) / max(den, 1e-30)
            snr = 10.0 * math.log10(max(rho2, 1e-12) / max(1.0 - rho2, 1e-12))
            mse = float(np.mean((ref - est) ** 2) / np.mean(ref**2))
            nrat = math.sqrt(float(np.mean(est**2) / np.mean(ref**2)))
            return snr, mse, nrat

        sx, _, _ = met(x_fp, x_q)
        sdx, mdx, nrdx = met(x_fp - x0, x_q - x0)

        q = rng.standard_normal((200, 64))
        K = rng.standard_normal((512, 64))
        sc = 3.5 / 8.0
        p_fp = softmax((q @ K.T) * sc)
        qq = ga * (q + math.sqrt(Da) * rng.standard_normal(q.shape) * np.sqrt(np.mean(q**2, axis=-1, keepdims=True)))
        Kq = gw * (K + math.sqrt(Dw) * rng.standard_normal(K.shape) * np.sqrt(np.mean(K**2, axis=-1, keepdims=True)))
        p_q = softmax((qq @ Kq.T) * sc)
        kl = float(np.mean(np.sum(p_fp * np.log(np.maximum(p_fp, 1e-12) / np.maximum(p_q, 1e-12)), axis=-1)))
        rows.append(
            {
                "config": name,
                "snr_x32_db": round(sx, 3),
                "snr_dx32_db": round(sdx, 3),
                "mse_dx": round(mdx, 4),
                "dx_norm_ratio": round(nrdx, 4),
                "attn_kl": round(kl, 4),
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    dev = resolve_device("cuda")
    torch.manual_seed(20261208)
    np.random.seed(20261208)

    report: dict[str, Any] = {
        "schema_version": "stage0_falsify_v1",
        "device": str(dev),
        "checks": {},
    }

    # 1. Codebooks + Multi-shell VQ training
    cb_dir = ROOT / "results" / "codebooks_trained"
    k4_masks = get_kerdock_masks(device=dev)
    assert k4_masks.shape == (8, 16)
    loaded_meta = {}
    for nm in ("K4", "E8-Shell1", "BW16-Shell1", "D8_Lloyd", "E8Q-FS", "E8Q-C8", "E8Q-C4", "D16_NR16"):
        C, meta = load_codebook(nm, device=dev)
        loaded_meta[nm] = {"shape": list(C.shape), "bpd": round(float(meta["bpd"]), 4), "sha256": meta["sha256"][:16]}

    multishell_rd = {}
    ms_names = [
        "8D-MultiShell-128",
        "Dual-2x8D-64",
        "Dual-2x8D-128",
        "4D-GaussVQ-128",
        "4D-8lines",
        "Dual-8D-128-8",
        "K4-1st",
        "K4-2st",
        "K4-3st",
        "K4-4st",
        "D8-Lloyd-2st",
        "Nested-E8Q-FS-C4",
    ]
    gen_eval = torch.Generator(device="cpu").manual_seed(999)
    for nm in ms_names:
        Cs, gammas, meta = load_or_train_multishell(nm, cache_dir=cb_dir, device=dev, seed=20261208)
        d_blk = int(meta["d"])
        X_val = torch.randn((4096, d_blk), generator=gen_eval, dtype=torch.float32).to(dev)
        # Scale-normalize once via global optimal factor
        c_rms = math.sqrt(sum(gammas[t] ** 2 * float((Cs[t] ** 2).sum(dim=-1).mean().item()) for t in range(len(Cs))))
        s0 = math.sqrt(float(d_blk)) / max(c_rms, 1e-8)
        _, rec = encode_mstage_beam_cd(X_val / s0, Cs, gammas, beam=8, cd_iters=3)
        g = float((X_val * rec).sum().item() / (rec * rec).sum().clamp_min(1e-12).item())
        d_mse, snr_db = _sqnr_db(X_val, g * rec)
        multishell_rd[nm] = {
            "d": d_blk,
            "bpd_code": meta["bpd_code"],
            "gammas": [round(float(x), 4) for x in gammas],
            "D_MMSE": round(d_mse, 5),
            "SQNR_dB": round(snr_db, 3),
            "sha256": meta["sha256"][:16],
        }
    report["checks"]["codebooks_loaded"] = loaded_meta
    report["checks"]["multishell_rd"] = multishell_rd

    # 2. Rotations + Paley H12/H20/H28 + QuaRot folding parity
    rot_errs = {}
    for pname, fn in (("H12", paley_h12), ("H20", paley_h20), ("H28", paley_h28)):
        H = fn(device=dev, dtype=torch.float64)
        err = float((H @ H.T - torch.eye(H.shape[0], device=dev, dtype=torch.float64)).abs().max().item())
        assert err < 1e-12, f"{pname} orthogonality failed: {err}"
        rot_errs[pname] = err

    kron_dims = [128, 256, 512, 1024, 1536, 2048, 4096, 8192, 8960, 11008, 14336]
    kron_errs = {}
    for d_k in kron_dims:
        x_k = torch.randn((4, d_k), device=dev, dtype=torch.float64)
        s_k = make_random_signs(d_k, seed=42 + d_k, device=dev).to(torch.float64)
        y_k = kronecker_hadamard_last(x_k, s_k)
        x_rec = kronecker_hadamard_last(y_k, s_k, inverse=True)
        err_inv = float((x_k - x_rec).abs().max().item())
        err_norm = float((x_k.norm(dim=-1) - y_k.norm(dim=-1)).abs().max().item())
        assert err_inv < 1e-11 and err_norm < 1e-11
        kron_errs[str(d_k)] = {"inv_err": err_inv, "norm_err": err_norm}

    # QuaRot folding exactness on tiny GQA model with tied lm_head and biases!
    tiny = _TinyCausalLM(vocab=128, d_model=384, d_inter=896, n_layers=2).to(dev)
    tiny.eval()
    ids = torch.randint(0, 128, (2, 12), device=dev)
    with torch.no_grad():
        logits_orig = tiny(ids).clone()
    fold_info = fold_quarot_rotations(tiny, seed=20261208)
    with torch.no_grad():
        logits_folded = tiny(ids)
    fold_max_err = float((logits_orig - logits_folded).abs().max().item())
    fold_info["remove_hooks"]()
    assert fold_max_err < 1e-4, f"QuaRot fold error too large: {fold_max_err}"
    report["checks"]["rotations"] = {
        "paley_orthogonality_max_err": rot_errs,
        "kronecker_dims_verified": len(kron_dims),
        "kronecker_max_inv_err": max(v["inv_err"] for v in kron_errs.values()),
        "quarot_fold_max_err": fold_max_err,
        "quarot_untied_lm_head": fold_info["untied_lm_head"],
    }

    # 3. Exhaustive 65,536-pair Dual-Bent K(4) table + matmul parity
    table = build_dual_bent_k4_table()
    assert np.array_equal(table, table.T)
    C_k4 = build_kerdock_k4_lines()
    all_codes = np.arange(256, dtype=np.uint8)
    cw_grid, ca_grid = np.meshgrid(all_codes, all_codes, indexing="ij")
    pred_dots = dual_bent_k4_inner_product(cw_grid, ca_grid, table)
    # Build exact 256 vectors (+lines then -lines)
    C_256 = np.vstack([C_k4, -C_k4])
    exact_dots = (C_256 @ C_256.T).astype(np.float32)
    dual_bent_err = float(np.max(np.abs(pred_dots - exact_dots)))
    assert dual_bent_err == 0.0, f"Dual-bent mismatch: {dual_bent_err}"

    # Verify dual_bent_k4_matmul vs explicit float matmul
    W_t = torch.randn((32, 256), device=dev, dtype=torch.float32)
    A_t = torch.randn((4, 256), device=dev, dtype=torch.float32)
    W_hat, qw_k4 = quantize_linear_weight(W_t, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    A_hat, qa_k4 = quantize_linear_weight(A_t, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    Y_explicit = A_hat @ W_hat.T
    Y_compressed = dual_bent_k4_matmul(
        qw_k4.codes, qa_k4.codes, qw_k4.scales, qa_k4.scales, qw_k4.gammas, qa_k4.gammas, table
    )
    mm_err = float((Y_explicit - Y_compressed).abs().max().item())
    assert mm_err < 1e-4, f"Dual-bent matmul error: {mm_err}"
    report["checks"]["dual_bent_k4"] = {
        "pairs_checked": 65536,
        "table_bytes_symmetric": 56,
        "table_bytes_padded": 128,
        "max_pair_err": dual_bent_err,
        "matmul_max_abs_err": mm_err,
    }

    # 4. Signed7Bit / Signed8Bit LUT GEMV parity (+ SQNR loss dB)
    Cs_d8, _, _ = load_or_train_multishell("8D-MultiShell-128", cache_dir=cb_dir, device=dev)
    W_l = torch.randn((64, 256), device=dev, dtype=torch.float32)
    X_l = torch.randn((3, 256), device=dev, dtype=torch.float32)
    W_q_d8, qw_d8 = quantize_linear_weight(W_l, {"multishell": "8D-MultiShell-128", "scale_granularity": "group128"})
    Y_true = X_l @ W_l.T
    Y_ref = X_l @ W_q_d8.T
    Y_lut7 = simulate_lut_gemv(X_l, qw_d8, Cs_d8, lut_bits=7)
    Y_lut8 = simulate_lut_gemv(X_l, qw_d8, Cs_d8, lut_bits=8)
    rel_err7 = float((Y_ref - Y_lut7).norm().item() / Y_ref.norm().clamp_min(1e-12).item())
    rel_err8 = float((Y_ref - Y_lut8).norm().item() / Y_ref.norm().clamp_min(1e-12).item())
    _, sqnr_ref = _sqnr_db(Y_true, Y_ref)
    _, sqnr_lut7 = _sqnr_db(Y_true, Y_lut7)
    _, sqnr_lut8 = _sqnr_db(Y_true, Y_lut8)
    assert rel_err7 < 0.03 and rel_err8 < 0.015
    report["checks"]["lut_gemv_parity"] = {
        "signed7bit_rel_l2_err": round(rel_err7, 5),
        "signed8bit_rel_l2_err": round(rel_err8, 5),
        "signed7bit_sqnr_loss_db": round(sqnr_ref - sqnr_lut7, 4),
        "signed8bit_sqnr_loss_db": round(sqnr_ref - sqnr_lut8, 4),
    }

    # 5. Strict exact-2^(dR) NV lattices (zero boundary leakage + Besicovitch <=256 cardinality gate)
    nv_check: dict[str, Any] = {}
    X_e8_40k = np.random.default_rng(20261208).standard_normal((40000, 8))
    for hshift in (True, False):
        Xh_40k = strict_nv_quantize(X_e8_40k, "E8", 1.0, half_coset_shift=hshift)
        n_uniq = int(len(np.unique(np.round(Xh_40k, 6), axis=0)))
        assert n_uniq <= 256, f"E8 R=1.0 cardinality leak (shift={hshift}): {n_uniq} > 256"
        nv_check[f"E8_1.0b_shift{int(hshift)}_unique_40k"] = n_uniq
    for lat, d_lat in (("E8", 8), ("BW16", 16)):
        X_nv = np.random.default_rng(42).standard_normal((1000, d_lat))
        for rate in (1.0, 1.5, 2.0):
            Xh = strict_nv_quantize(X_nv, lat, rate, half_coset_shift=True)
            d_mse, snr_db = _sqnr_db(X_nv, Xh)
            shannon = 2.0 ** (-2.0 * rate)
            assert d_mse >= shannon - 0.015, f"Shannon violation {lat} R={rate}: {d_mse}"
            nv_check[f"{lat}_{rate:.1f}b"] = {"D_MMSE": round(d_mse, 5), "SQNR_dB": round(snr_db, 3)}
    report["checks"]["strict_nv"] = nv_check

    # 6. Block-LDLQ + NestQuant QA-LDLQ Lemma 4.2 verification
    K_h, M_h = 128, 32
    rng_h = torch.Generator(device="cpu").manual_seed(77)
    A_corr = torch.randn((512, K_h), generator=rng_h)
    # Introduce strong eigenvalue spread (correlated Hessian!)
    eig_w = torch.logspace(0.0, 2.0, K_h)
    A_corr = A_corr * eig_w.unsqueeze(0)
    H_mat = (A_corr.T @ A_corr) / 512.0
    W_h = torch.randn((M_h, K_h), generator=rng_h)
    W_rtn, _ = quantize_linear_weight(W_h, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    W_ldlq, _ = quantize_linear_weight(W_h, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2}, H=H_mat)
    err_rtn = float((((W_h - W_rtn) @ H_mat) * (W_h - W_rtn)).sum().item())
    err_ldlq = float((((W_h - W_ldlq) @ H_mat) * (W_h - W_ldlq)).sum().item())
    # QA-LDLQ test with noisy activations (J = 0.25 * diag(H))
    J_mat = 0.25 * torch.diag(torch.diag(H_mat))
    W_qaldlq, _ = quantize_linear_weight(W_h, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2}, H=H_mat, J=J_mat)
    # Total expected output error E[||W x - Q (x + z)||^2] = tr((W-Q) H (W-Q)^T) + tr(Q J Q^T)
    def noisy_risk(Q: torch.Tensor) -> float:
        e1 = float((((W_h - Q) @ H_mat) * (W_h - Q)).sum().item())
        e2 = float(((Q @ J_mat) * Q).sum().item())
        return e1 + e2

    risk_ldlq_naive = noisy_risk(W_ldlq)
    risk_qaldlq = noisy_risk(W_qaldlq)
    assert err_ldlq < err_rtn, f"LDLQ should beat RTN: {err_ldlq} vs {err_rtn}"
    assert risk_qaldlq < risk_ldlq_naive, f"QA-LDLQ should beat naive LDLQ under activation noise: {risk_qaldlq} vs {risk_ldlq_naive}"
    report["checks"]["block_ldlq"] = {
        "hessian_err_rtn": round(err_rtn, 4),
        "hessian_err_ldlq": round(err_ldlq, 4),
        "ldlq_reduction_pct": round(100.0 * (1.0 - err_ldlq / err_rtn), 2),
        "noisy_risk_naive_ldlq": round(risk_ldlq_naive, 4),
        "noisy_risk_qa_ldlq": round(risk_qaldlq, 4),
        "qa_ldlq_reduction_pct": round(100.0 * (1.0 - risk_qaldlq / risk_ldlq_naive), 2),
    }

    # 7. Synthetic 32L Pre-Norm SwiGLU + Softmax KL falsification
    report["checks"]["synthetic_32l_audit"] = run_synthetic_32l_audit()
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["status"] = "PASS"

    out_dir = ROOT / "results" / "stage0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[stage0_falsify] PASS in {report['elapsed_sec']}s -> {out_path}")
    print("  QuaRot fold max err:", fold_max_err)
    print("  Dual-Bent K(4) 65,536-pair err:", dual_bent_err, "| matmul err:", mm_err)
    print("  Signed7Bit/8Bit LUT GEMV rel err:", rel_err7, "/", rel_err8)
    print("  Block-LDLQ vs RTN:", f"-{report['checks']['block_ldlq']['ldlq_reduction_pct']}% Hessian err")
    print("  QA-LDLQ vs naive LDLQ (noisy A):", f"-{report['checks']['block_ldlq']['qa_ldlq_reduction_pct']}% total risk")


if __name__ == "__main__":
    main()
