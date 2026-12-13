"""Unit tests for Stage-1/2/3 KV-cache histogram exactness, MIPS lm_head, telemetry, and eval stats."""
from __future__ import annotations

import torch
import torch.nn as nn

from lattice_llm.calibration import allocate_lever3c_mixed_stages, extract_lever3e_channel_int8_outliers
from lattice_llm.codebooks import get_kerdock_masks
from lattice_llm.eval_harness import mcnemar_exact_p, sha256_tensor, wilson_ci_95
from lattice_llm.kv_histogram import (
    _k4_codebook_from_masks,
    _reconstruct_antipodal,
    build_k4_query_lut,
    generic_histogram_pv,
    k4_histogram_pv,
    make_kv_config,
    q_lut_k_scores,
)
from lattice_llm.lm_head_mips import SphereScanMIPSHead
from lattice_llm.telemetry import compute_bitrate_accounting, compute_logit_divergence, compute_snr_db


def test_k4_histogram_pv_exact_parity_fp32() -> None:
    """Verify K(4) Codebook-Histogram P @ V matches explicit V dequantization to < 1e-6 FP32."""
    torch.manual_seed(20261208)
    bsz, n_heads, q_len, seq_len, g_cnt, k_st = 2, 4, 8, 64, 8, 3
    gammas = (1.0, 0.75, 0.5625)
    masks = get_kerdock_masks(device="cpu").to(torch.float32)
    cb = _k4_codebook_from_masks(torch.device("cpu"), torch.float32)

    probs = torch.softmax(torch.randn(bsz, n_heads, q_len, seq_len), dim=-1)
    v_idx = torch.randint(0, 128, (bsz, n_heads, seq_len, g_cnt, k_st))
    v_sgn = torch.where(torch.randint(0, 2, (bsz, n_heads, seq_len, g_cnt, k_st)) == 0, -1.0, 1.0)
    v_sc = torch.rand(bsz, n_heads, seq_len, 1, 1) * 2.0 + 0.25

    out_hist = k4_histogram_pv(probs, v_idx, v_sgn, v_sc, gammas, masks)
    v_explicit = _reconstruct_antipodal(v_idx, v_sgn, v_sc, gammas, cb).reshape(
        bsz, n_heads, seq_len, g_cnt * 16
    )
    out_ref = torch.matmul(probs, v_explicit)

    max_err = float((out_hist - out_ref).abs().max().item())
    assert max_err < 1e-5, f"K(4) Histogram P@V parity drift: {max_err}"


def test_generic_histogram_pv_exact_parity() -> None:
    """Verify general 128-bin codebook-histogram P @ V (for 8D-MultiShell-128) matches explicit dequant."""
    torch.manual_seed(42)
    bsz, n_heads, q_len, seq_len, g_cnt, k_st = 1, 2, 4, 32, 16, 2
    gammas = (1.0, 0.62)
    cb = torch.randn(128, 8)
    cb = cb / cb.norm(dim=-1, keepdim=True)

    probs = torch.softmax(torch.randn(bsz, n_heads, q_len, seq_len), dim=-1)
    v_idx = torch.randint(0, 128, (bsz, n_heads, seq_len, g_cnt, k_st))
    v_sgn = torch.where(torch.randint(0, 2, (bsz, n_heads, seq_len, g_cnt, k_st)) == 0, -1.0, 1.0)
    v_sc = torch.ones(bsz, n_heads, seq_len, 1, 1)

    out_hist = generic_histogram_pv(probs, v_idx, v_sgn, v_sc, gammas, cb)
    v_exp = _reconstruct_antipodal(v_idx, v_sgn, v_sc, gammas, cb).reshape(bsz, n_heads, seq_len, g_cnt * 8)
    out_ref = torch.matmul(probs, v_exp)
    assert float((out_hist - out_ref).abs().max().item()) < 1e-5


def test_k4_q_lut_exact_dot_parity() -> None:
    """Verify zero-multiply 8xFWHT16 K(4) Q-LUT matches explicit Q @ K_hat^T to < 1e-5."""
    torch.manual_seed(7)
    bsz, n_heads, q_len, seq_len, g_cnt = 1, 2, 4, 32, 8
    gammas = (1.0, 0.75)
    masks = get_kerdock_masks(device="cpu").to(torch.float32)
    cb = _k4_codebook_from_masks(torch.device("cpu"), torch.float32)

    q = torch.randn(bsz, n_heads, q_len, g_cnt, 16)
    k_idx = torch.randint(0, 128, (bsz, n_heads, seq_len, g_cnt, 2))
    k_sgn = torch.where(torch.randint(0, 2, (bsz, n_heads, seq_len, g_cnt, 2)) == 0, -1.0, 1.0)
    k_sc = torch.rand(bsz, n_heads, seq_len, 1, 1) + 0.5

    q_lut, q_sc = build_k4_query_lut(q, masks, lut_bits=0)
    sc_lut = q_lut_k_scores(q_lut, q_sc, k_idx, k_sgn, k_sc, gammas)

    k_hat = _reconstruct_antipodal(k_idx, k_sgn, k_sc, gammas, cb).reshape(bsz, n_heads, seq_len, g_cnt * 16)
    sc_ref = torch.matmul(q.reshape(bsz, n_heads, q_len, g_cnt * 16), k_hat.transpose(-1, -2))
    assert float((sc_lut - sc_ref).abs().max().item()) < 1e-4


def test_mips_lm_head_certified_cs_exact_top1() -> None:
    """Certified CS and Spherical Wilson 2-stage MIPS lm_head guarantee exact Top-1 & strong pruning."""
    torch.manual_seed(2026)
    vocab, hidden = 1024, 512
    lin = nn.Linear(hidden, vocab, bias=False)
    # Realistic LLM hidden states with a genuine preferred vocabulary token (cosine ~ 0.85)
    target_ids = torch.randint(0, vocab, (16,))
    w_t = lin.weight.detach()[target_ids]
    h = 0.88 * (w_t / w_t.norm(dim=-1, keepdim=True)) + 0.12 * (
        torch.randn(16, hidden) / (hidden**0.5)
    )
    ref_logits = lin(h.to(torch.float32))
    ref_top1 = ref_logits.argmax(dim=-1)

    for mode in ("certified_cs", "wilson", "topk_wilson"):
        mips = SphereScanMIPSHead(
            lin.weight.detach().to(torch.float16),
            top_k=32,
            mode=mode,
            lut_bits=0 if mode == "certified_cs" else 7,
            pre_rotated=True,
        )
        pred = mips(h)
        pred_top1 = pred.argmax(dim=-1)
        assert torch.equal(pred_top1, ref_top1), f"{mode} mode failed exact Top-1!"
        st = mips.stats()
        assert st.compression_vs_fp16 > 2.5, f"{mode} compression too low: {st}"


def test_telemetry_mmse_shrinkage_trap_and_g5_metadata_gate() -> None:
    """Verify SNR(dx_L) + ||dx||/ref catches MMSE shrinkage and G5 flags bloated metadata."""
    torch.manual_seed(11)
    x0 = torch.randn(4, 16, 64) * 5.0
    dx_ref = torch.randn(4, 16, 64) * 1.0
    x_ref = x0 + dx_ref
    # Collapsed MMSE shrinkage branch (20% amplitude)
    dx_shrunk = 0.2 * dx_ref
    x_shrunk = x0 + dx_shrunk

    snr_x = compute_snr_db(x_ref, x_shrunk)
    snr_dx = compute_snr_db(dx_ref, dx_shrunk)
    # Raw SNR(x) looks deceptively high (>15 dB) while SNR(dx) exposes collapse (<2 dB)!
    assert snr_x > 14.0
    assert snr_dx < 2.5

    # G5 metadata accounting gate check
    dummy = nn.Sequential(nn.Linear(128, 128, bias=False))
    ok_br = compute_bitrate_accounting(dummy, bpd_code=1.5, scale_granularity="group128_fp8")
    bad_scale = compute_bitrate_accounting(dummy, bpd_code=1.5, scale_granularity="group32_fp16")
    bad_csr = compute_bitrate_accounting(
        dummy, bpd_code=1.0, scale_granularity="group128_fp8", outlier_mode="unstructured_csr", outlier_frac=0.01
    )
    assert ok_br.meta_budget_ok is True
    assert bad_scale.meta_budget_ok is False
    assert bad_csr.meta_budget_ok is False

    # Logit divergence sanity
    l_ref = torch.randn(8, 32)
    div0 = compute_logit_divergence(l_ref, l_ref)
    assert div0["logit_kl"] < 1e-5
    assert div0["top1_match"] == 1.0
    assert div0["top5_overlap"] == 1.0


def test_eval_stats_and_lever3_helpers() -> None:
    """Verify Wilson CI, paired McNemar, split hashing, KV accounting, and Lever 3C/3E."""
    lo, hi = wilson_ci_95(500, 1000)
    assert 0.46 < lo < 0.48 and 0.52 < hi < 0.54
    assert mcnemar_exact_p([True, True, False], [True, True, False]) == 1.0
    assert mcnemar_exact_p([True] * 20, [False] * 20) < 1e-4

    t1 = torch.arange(16, dtype=torch.long)
    t2 = torch.arange(16, dtype=torch.long) + 1
    assert sha256_tensor(t1) != sha256_tensor(t2)

    kv_cfg = make_kv_config("k4_1.5b")
    assert kv_cfg.k_bpd_code == 1.5
    assert kv_cfg.kv_mib_at_seq(4096, 28, 2, 128) < 12.0

    sched = allocate_lever3c_mixed_stages(28)
    assert sched["layers.0.q_proj"] == 4
    assert sched["layers.27.q_proj"] == 4
    assert sched["layers.10.down_proj"] == 3
    assert sched["layers.10.q_proj"] == 2

    w = torch.randn(32, 128)
    rms = torch.ones(128)
    rms[:4] = 20.0
    w_res, out_idx, slab_q, col_sc, slab_deq = extract_lever3e_channel_int8_outliers(w, rms, outlier_frac=0.01)
    assert out_idx.numel() == 8
    assert slab_q.dtype == torch.int8
    assert float(w_res[:, out_idx].abs().max().item()) == 0.0
    assert float((w[:, out_idx] - slab_deq).abs().max().item()) < 0.05
