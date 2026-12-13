"""Unit and formal parity tests for Stage 0 lattice math core."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from lattice_llm.codebooks import (
    build_kerdock_k4_lines,
    get_kerdock_masks,
    load_codebook,
    load_or_train_multishell,
)
from lattice_llm.quantizers import (
    build_dual_bent_k4_table,
    dual_bent_k4_inner_product,
    dual_bent_k4_matmul,
    quantize_activation_lattice,
    quantize_linear_weight,
    simulate_lut_gemv,
    strict_nv_quantize,
)
from lattice_llm.rescaling import compute_rescaling_gain
from lattice_llm.rotations import (
    fold_quarot_rotations,
    fwht_last,
    kronecker_hadamard_last,
    make_random_signs,
    paley_h12,
    paley_h20,
    paley_h28,
)


def test_kerdock_masks_and_codebook_parity() -> None:
    masks = get_kerdock_masks(device="cpu")
    assert masks.shape == (8, 16)
    assert set(torch.unique(masks).tolist()) == {-1.0, 1.0}

    C_alg, m_alg = load_codebook("K4", device="cpu")
    C_bin, m_bin = load_codebook("D16_NR16", device="cpu")
    assert C_alg.shape == (128, 16)
    assert C_bin.shape == (128, 16)
    # Gram spectrum of K(4) must be strictly {0, 0.25, 1.0}
    G = (C_alg @ C_alg.T).abs().numpy()
    uniq = set(np.unique(np.round(G, 5)).tolist())
    assert uniq == {0.0, 0.25, 1.0}
    assert len(m_bin["sha256"]) == 64

    C_e8, _ = load_codebook("E8-Shell1", device="cpu")
    assert C_e8.shape == (120, 8)
    C_bw, _ = load_codebook("BW16-Shell1", device="cpu")
    assert C_bw.shape == (2160, 16)


def test_dual_bent_k4_exhaustive_65536_and_matmul() -> None:
    table = build_dual_bent_k4_table()
    assert table.shape == (8, 8)
    assert table.dtype == np.uint16
    assert np.array_equal(table, table.T)
    assert np.all(np.diag(table) == 0)

    C_k4 = build_kerdock_k4_lines()
    C_256 = np.vstack([C_k4, -C_k4])
    exact = (C_256 @ C_256.T).astype(np.float32)

    all_c = np.arange(256, dtype=np.uint8)
    cw, ca = np.meshgrid(all_c, all_c, indexing="ij")
    pred = dual_bent_k4_inner_product(cw, ca, table)
    assert np.max(np.abs(pred - exact)) == 0.0

    torch.manual_seed(123)
    W = torch.randn((16, 128), dtype=torch.float32)
    A = torch.randn((4, 128), dtype=torch.float32)
    W_hat, qw = quantize_linear_weight(W, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    A_hat, qa = quantize_linear_weight(A, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    Y_ref = A_hat @ W_hat.T
    Y_db = dual_bent_k4_matmul(qw.codes, qa.codes, qw.scales, qa.scales, qw.gammas, qa.gammas, table)
    assert float((Y_ref - Y_db).abs().max().item()) < 1e-4


@pytest.mark.parametrize("d", [128, 256, 512, 1024, 1536, 2048, 3584, 4096, 8192, 8960, 11008, 14336, 18944])
def test_kronecker_hadamard_exact_orthogonality(d: int) -> None:
    torch.manual_seed(d)
    x = torch.randn((2, d), dtype=torch.float64)
    signs = make_random_signs(d, seed=d, device="cpu").to(torch.float64)
    y = kronecker_hadamard_last(x, signs)
    x_rec = kronecker_hadamard_last(y, signs, inverse=True)
    assert float((x - x_rec).abs().max().item()) < 1e-11
    assert float((x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item()) < 1e-11


def test_paley_hadamards_and_fwht() -> None:
    for fn, n in ((paley_h12, 12), (paley_h20, 20), (paley_h28, 28)):
        H = fn(device="cpu", dtype=torch.float64)
        assert H.shape == (n, n)
        err = float((H @ H.T - torch.eye(n, dtype=torch.float64)).abs().max().item())
        assert err < 1e-12
    x = torch.randn((5, 64), dtype=torch.float64)
    assert float((fwht_last(fwht_last(x)) - x).abs().max().item()) < 1e-12


def test_quarot_folding_exact_parity_with_tied_head() -> None:
    from scripts.stage0_falsify import _TinyCausalLM

    torch.manual_seed(7)
    model = _TinyCausalLM(vocab=64, d_model=384, d_inter=896, n_layers=2)
    model.eval()
    ids = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        ref = model(ids).clone()
    info = fold_quarot_rotations(model, seed=20261208)
    assert info["untied_lm_head"] is True
    with torch.no_grad():
        out = model(ids)
    info["remove_hooks"]()
    assert float((ref - out).abs().max().item()) < 1e-4


def test_multishell_and_lut_gemv_parity(tmp_path: Path) -> None:
    Cs, gammas, meta = load_or_train_multishell("4D-8lines", cache_dir=tmp_path, device="cpu", seed=1234)
    assert len(Cs) == 2 and meta["bpd_code"] == 2.0
    # Second call must hit cache cleanly
    Cs2, gammas2, meta2 = load_or_train_multishell("4D-8lines", cache_dir=tmp_path, device="cpu", seed=1234)
    assert meta["sha256"] == meta2["sha256"]
    assert gammas == gammas2

    torch.manual_seed(11)
    W = torch.randn((32, 128), dtype=torch.float32)
    X = torch.randn((2, 128), dtype=torch.float32)
    W_q, qw = quantize_linear_weight(
        W,
        {"multishell": "4D-8lines", "cache_dir": str(tmp_path), "seed": 1234, "scale_granularity": "group128"},
    )
    Y_ref = X @ W_q.T
    Y_lut = simulate_lut_gemv(X, qw, Cs2, lut_bits=8)
    rel = float((Y_ref - Y_lut).norm().item() / Y_ref.norm().clamp_min(1e-12).item())
    assert rel < 0.015

    X_q = quantize_activation_lattice(X, {"multishell": "K4-2st", "rescaling_mode": "rms_matched"})
    assert X_q.shape == X.shape
    # RMS-matched activation preserves norm!
    norm_ratio = float(X_q.norm().item() / X.norm().item())
    assert abs(norm_ratio - 1.0) < 1e-3


def test_strict_nv_no_shannon_violation_and_zero_boundary_leak() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((500, 8))
    for rate in (1.0, 1.5, 2.0):
        Xh = strict_nv_quantize(X, "E8", rate, half_coset_shift=True)
        d_mse = float(np.mean((X - Xh) ** 2) / np.mean(X**2))
        assert d_mse >= (2.0 ** (-2.0 * rate)) - 0.02

    # Besicovitch tie-breaking gate: strictly <= 256 unique codewords (0 coset collisions) on 40k samples
    X40k = np.random.default_rng(20261208).standard_normal((40000, 8))
    for hshift in (True, False):
        Xh40k = strict_nv_quantize(X40k, "E8", 1.0, half_coset_shift=hshift)
        n_uniq = len(np.unique(np.round(Xh40k, 6), axis=0))
        assert n_uniq <= 256, f"E8 R=1.0 leaked boundary cosets (shift={hshift}): {n_uniq} > 256"


def test_simulate_lut_gemv_outlier_split_no_double_counting() -> None:
    torch.manual_seed(321)
    M, K = 32, 256
    W = torch.randn((M, K), dtype=torch.float32)
    X = torch.randn((4, K), dtype=torch.float32)
    # Inject strong 3x weight + 50x activation outlier spikes on columns 3 & 17
    W[:, [3, 17]] *= 3.0
    X[:, [3, 17]] *= 50.0
    Cs, _, _ = load_or_train_multishell("K4-2st", device="cpu")
    W_q, qw = quantize_linear_weight(W, {"multishell": "K4-2st", "outlier_frac": 0.01, "beam": 4, "cd_iters": 2})
    assert qw.outlier_cols is not None and 3 in qw.outlier_cols.tolist() and 17 in qw.outlier_cols.tolist()
    Y_ref = X @ W_q.T
    Y_lut8 = simulate_lut_gemv(X, qw, Cs, lut_bits=8)
    rel = float((Y_ref - Y_lut8).norm().item() / Y_ref.norm().clamp_min(1e-12).item())
    assert rel < 0.005, f"Outlier-split LUT GEMV double-counting error: {rel}"


def test_rescaling_and_block_ldlq_qa_ldlq() -> None:
    for N in (0.1, 0.5, 1.5):
        g_unb = compute_rescaling_gain(N, "unbiased")
        g_rms = compute_rescaling_gain(N, "rms_matched")
        g_mmse = compute_rescaling_gain(N, "mmse")
        assert g_mmse < g_rms < g_unb == 1.0
        assert math.isclose(g_rms * g_rms * (1.0 + N), 1.0, rel_tol=1e-12)

    torch.manual_seed(99)
    K, M = 64, 16
    A = torch.randn((256, K)) * torch.logspace(0.0, 1.5, K).unsqueeze(0)
    H = (A.T @ A) / 256.0
    J = 0.25 * torch.diag(torch.diag(H))
    W = torch.randn((M, K))
    W_rtn, _ = quantize_linear_weight(W, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2})
    W_ldlq, _ = quantize_linear_weight(W, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2}, H=H)
    W_qa, _ = quantize_linear_weight(W, {"multishell": "K4-2st", "beam": 4, "cd_iters": 2}, H=H, J=J)
    e_rtn = float((((W - W_rtn) @ H) * (W - W_rtn)).sum().item())
    e_ldlq = float((((W - W_ldlq) @ H) * (W - W_ldlq)).sum().item())
    assert e_ldlq < e_rtn
    r_naive = float((((W - W_ldlq) @ H) * (W - W_ldlq)).sum().item() + ((W_ldlq @ J) * W_ldlq).sum().item())
    r_qa = float((((W - W_qa) @ H) * (W - W_qa)).sum().item() + ((W_qa @ J) * W_qa).sum().item())
    assert r_qa < r_naive


def test_to_quantizer_spec_preserves_group32_fp16_negative_control() -> None:
    """Regression test: negative-control 'group32_fp16' must NOT be coerced to 'group128'."""
    from scripts.stage1_scout import _fast_kronecker_hadamard_fwd, _to_quantizer_spec

    spec_g32 = _to_quantizer_spec(
        codebook="k4",
        bpd_code=1.5,
        k_stages=3,
        gammas=(1.0, 0.75, 0.5625),
        scale_granularity="group32_fp16",
        rescaling="none",
    )
    assert spec_g32["scale_granularity"] == "group32"
    assert spec_g32["scale_bits"] == 16

    spec_g64 = _to_quantizer_spec(
        codebook="scalar_4b",
        bpd_code=4.0,
        k_stages=1,
        gammas=(1.0,),
        scale_granularity="group64_fp8",
        rescaling="none",
    )
    assert spec_g64["scale_granularity"] == "group64"
    assert spec_g64["scale_bits"] == 8
    assert spec_g64["group_size"] == 64

    spec_g128 = _to_quantizer_spec(
        codebook="k4",
        bpd_code=1.5,
        k_stages=3,
        gammas=(1.0, 0.75, 0.5625),
        scale_granularity="group128_fp8",
        rescaling="none",
    )
    assert spec_g128["scale_granularity"] == "group128"
    assert spec_g128["scale_bits"] == 8

    # End-to-end check: quantize_linear_weight actually produces (M, K // 32) scales with bpd_scale = 0.5
    torch.manual_seed(77)
    W = torch.randn((16, 128), dtype=torch.float32)
    W_q, qw = quantize_linear_weight(W, spec_g32)
    assert W_q.shape == W.shape
    assert qw.scale_granularity == "group32"
    assert qw.scales.shape == (16, 4)
    assert math.isclose(qw.bpd_scale, 0.5, rel_tol=1e-9)

    # Verify fast GPU-cached Kronecker-Hadamard matches exact kronecker_hadamard_last on 7B dims
    for d in (3584, 18944):
        x = torch.randn((2, d), dtype=torch.float32)
        s = make_random_signs(d, seed=d, device="cpu")
        y_ref = kronecker_hadamard_last(x, s, inverse=False)
        y_fast = _fast_kronecker_hadamard_fwd(x, s)
        assert float((y_ref - y_fast).abs().max().item()) < 1e-4
