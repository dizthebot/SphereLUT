"""Stage 1 Live 1B-3B Open-Weight Model Scout Runner (RTX 4070 Ti SUPER).

Resume-safe atomic JSON runner (`schema_version: "lattice_llm_scout_v1"`) executing:
- Tier 0: FP16/BF16 reference, naive/Hadamard scalar W4A4/W2A4/W2A2/W1A1, W4A16/W2A16 anchors.
- Tier 1 (Track A): Direct user-quote falsification — dual-compressed W+A on E8/BW16/K(4)/Leech24,
  56B Dual-Bent K(4), outlier split regimes (0%/1% CSR/channel-INT8/FWHT), rescaling (Unbiased/RMS/MMSE),
  and quantized vs. FP16 residual stream.
- Tier 2 (Track B): KKT-optimal Strategy B 128B FastScan LUT (1.5b 3x K(4), 1.5b Nested E8Q-FS+C4,
  1.75b Dual 2x8D-64, 2.0b 2x D8-Lloyd, 2.0b 2x 8D-MultiShell-128, 2.0b 1x 4D-GaussVQ-128,
  2.0b 2x 4D-8lines, Signed7Bit LUT simulation, scale granularity, and QA-LDLQ Lemma 4.2).
- Tier 3: Unified decode stack — K(4) Histogram P@V + Q-LUT K-cache vs. E8 2b Keys (arXiv:2610.15384)
  and 0.5b K(4) SphereScan MIPS 2-stage lm_head.
- Tier 4: Deep-36L Qwen2.5-3B and cross-family SmolLM2-1.7B / Llama-3.2-1B finalist confirmation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.calibration import (
    collect_layer_hessians,
    extract_lever3e_channel_int8_outliers,
)
from lattice_llm.codebooks import load_codebook, load_or_train_multishell
from lattice_llm.eval_harness import (
    SEED,
    build_or_load_frozen_splits,
    evaluate_perplexity,
    load_zero_shot_items,
    run_zero_shot_suite,
    set_deterministic_env,
)
from lattice_llm.kv_histogram import KVQuantConfig, make_kv_config
from lattice_llm.lm_head_mips import SphereScanMIPSHead, benchmark_mips_head_exactness
from lattice_llm.quantizers import (
    quantize_activation_lattice,
    quantize_linear_weight,
    simulate_lut_gemv,
)
from lattice_llm.rotations import (
    fold_quarot_rotations,
    fwht_last,
    kronecker_hadamard_last,
    paley_h12,
    paley_h20,
    paley_h28,
)
from lattice_llm.telemetry import (
    capture_reference_trajectory,
    collect_quantized_telemetry,
    compute_bitrate_accounting,
    get_decoder_layers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
CACHE_ROOT = REPO_ROOT / "cache"


@dataclass
class ScoutRunSpec:
    """Complete declarative specification for a single Stage-1 ablation run."""

    run_id: str
    tier: int
    track: str  # "baseline" | "track_a_dual_wa" | "track_b_strategy_b" | "track_c_unified"
    description: str
    strategy: str  # "fp16" | "strategy_a" | "strategy_b" | "scalar"
    w_codebook: str  # "fp16" | "scalar_4b" | "scalar_2b" | "scalar_1b" | "k4" | "d8_lloyd" | ...
    w_bpd_code: float
    w_k_stages: int = 1
    w_gammas: tuple[float, ...] = (1.0,)
    a_codebook: str | None = None  # None => FP16 activation (Strategy B); else Strategy A / scalar
    a_bpd_code: float = 16.0
    a_k_stages: int = 1
    a_gammas: tuple[float, ...] = (1.0,)
    use_hadamard: bool = True
    rescaling: str = "rms_matched"  # "none" | "unbiased" | "rms_matched" | "mmse"
    scale_granularity: str = "group128_fp8"
    outlier_mode: str = "none"  # "none" | "channel_int8" | "channel_fp16" | "unstructured_csr"
    outlier_frac: float = 0.0
    quantize_residual: bool = False
    lut_sim_bits: int = 0  # 0 => exact FP32 dot of quantized W; 7 => Signed7Bit LUT GEMV simulation!
    use_ldlq: bool = False
    use_qa_wiener: bool = False
    kv_preset: str = "fp16"
    mips_lm_head_k: int = 0  # 0 => FP16 lm_head; >0 => 0.5b K(4) 2-stage MIPS with top_k
    mips_lm_head_mode: str = "topk_wilson"
    run_zeroshot: bool = True
    run_s4096: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def build_scout_matrix(include_leech: bool = True) -> list[ScoutRunSpec]:
    """Build the complete Tiers 0-3 ablation matrix locked to coordinator #19 & math-theorist #9."""
    runs: list[ScoutRunSpec] = []

    # ---- TIER 0: Reference & Scalar Baselines ----
    runs.extend(
        [
            ScoutRunSpec(
                run_id="t0_fp16_ref",
                tier=0,
                track="baseline",
                description="Exact BF16/FP16 reference (allow_tf32=False)",
                strategy="fp16",
                w_codebook="fp16",
                w_bpd_code=16.0,
                use_hadamard=False,
                rescaling="none",
                scale_granularity="none",
                run_zeroshot=True,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t0_naive_w4a4_g128",
                tier=0,
                track="baseline",
                description="Unrotated naive scalar W4A4 (group-128 FP8 scales)",
                strategy="scalar",
                w_codebook="scalar_4b",
                w_bpd_code=4.0,
                a_codebook="scalar_4b",
                a_bpd_code=4.0,
                use_hadamard=False,
                rescaling="none",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t0_naive_w2a4_g128",
                tier=0,
                track="baseline",
                description="Unrotated naive scalar W2A4",
                strategy="scalar",
                w_codebook="scalar_2b",
                w_bpd_code=2.0,
                a_codebook="scalar_4b",
                a_bpd_code=4.0,
                use_hadamard=False,
                rescaling="none",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t0_naive_w1a1_g128",
                tier=0,
                track="baseline",
                description="Unrotated naive 1-bit XNOR-style W1A1",
                strategy="scalar",
                w_codebook="scalar_1b",
                w_bpd_code=1.0,
                a_codebook="scalar_1b",
                a_bpd_code=1.0,
                use_hadamard=False,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t0_had_scalar_w4a4_g128",
                tier=0,
                track="baseline",
                description="Hadamard-rotated QuaRot-style scalar W4A4",
                strategy="scalar",
                w_codebook="scalar_4b",
                w_bpd_code=4.0,
                a_codebook="scalar_4b",
                a_bpd_code=4.0,
                use_hadamard=True,
                rescaling="none",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t0_had_scalar_w2a4_g128",
                tier=0,
                track="baseline",
                description="Hadamard-rotated scalar W2A4",
                strategy="scalar",
                w_codebook="scalar_2b",
                w_bpd_code=2.0,
                a_codebook="scalar_4b",
                a_bpd_code=4.0,
                use_hadamard=True,
                rescaling="rms_matched",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t0_had_scalar_w2a2_g128",
                tier=0,
                track="baseline",
                description="Hadamard-rotated scalar W2A2",
                strategy="scalar",
                w_codebook="scalar_2b",
                w_bpd_code=2.0,
                a_codebook="scalar_2b",
                a_bpd_code=2.0,
                use_hadamard=True,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t0_had_scalar_w1a1_g128",
                tier=0,
                track="baseline",
                description="Hadamard-rotated 1-bit hypercube W1A1",
                strategy="scalar",
                w_codebook="scalar_1b",
                w_bpd_code=1.0,
                a_codebook="scalar_1b",
                a_bpd_code=1.0,
                use_hadamard=True,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t0_had_w4a16_g128",
                tier=0,
                track="baseline",
                description="Strong W-only anchor: Hadamard W4A16 (group-128)",
                strategy="scalar",
                w_codebook="scalar_4b",
                w_bpd_code=4.0,
                a_codebook=None,
                use_hadamard=True,
                rescaling="none",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t0_had_w2a16_ldlq_g128",
                tier=0,
                track="baseline",
                description="Strong W-only anchor: Hadamard scalar W2A16 + Block-LDLQ",
                strategy="scalar",
                w_codebook="scalar_2b",
                w_bpd_code=2.0,
                a_codebook=None,
                use_hadamard=True,
                rescaling="rms_matched",
                use_ldlq=True,
                run_zeroshot=True,
            ),
        ]
    )

    # ---- TIER 1: Track A — Direct User-Quote Falsification (Dual-Compressed W+A) ----
    runs.extend(
        [
            ScoutRunSpec(
                run_id="t1_wa_e8_shell1_1.0b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A E8-Shell1 (240 roots, 0.988b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_d8lloyd_1.0b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A SphereScan-8D-Lloyd (1.0b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="d8_lloyd",
                w_bpd_code=1.0,
                a_codebook="d8_lloyd",
                a_bpd_code=1.0,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_nv_e8_1.5b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A Strict-NV-E8 (1.5b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="strict_nv_e8",
                w_bpd_code=1.5,
                a_codebook="strict_nv_e8",
                a_bpd_code=1.5,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_2xd8lloyd_2.0b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A 2-stage D8-Lloyd 2:1 (2.0b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="d8_lloyd",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.5),
                a_codebook="d8_lloyd",
                a_bpd_code=2.0,
                a_k_stages=2,
                a_gammas=(1.0, 0.5),
                rescaling="rms_matched",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t1_wa_bw16_shell1_0.75b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A BW16-Shell1 (4320 min, 0.755b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="bw16_shell1",
                w_bpd_code=0.755,
                a_codebook="bw16_shell1",
                a_bpd_code=0.755,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_nv_bw16_1.5b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A Strict-NV-BW16 (1.5b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="strict_nv_bw16",
                w_bpd_code=1.5,
                a_codebook="strict_nv_bw16",
                a_bpd_code=1.5,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_nv_bw16_2.0b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Dual W+A Strict-NV-BW16 (2.0b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="strict_nv_bw16",
                w_bpd_code=2.0,
                a_codebook="strict_nv_bw16",
                a_bpd_code=2.0,
                rescaling="rms_matched",
                run_zeroshot=True,
            ),
            # 56-Byte Dual-Bent K(4) exact code-to-code inner product
            ScoutRunSpec(
                run_id="t1_wa_k4_dualbent_0.5b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="56B Dual-Bent K(4) W+A 1-stage (0.5b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="k4",
                w_bpd_code=0.5,
                w_k_stages=1,
                w_gammas=(1.0,),
                a_codebook="k4",
                a_bpd_code=0.5,
                a_k_stages=1,
                a_gammas=(1.0,),
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_k4_dualbent_1.0b_43_rms",
                tier=1,
                track="track_a_dual_wa",
                description="56B Dual-Bent K(4) W+A 2-stage 4:3 (1.0b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="k4",
                w_bpd_code=1.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.75),
                a_codebook="k4",
                a_bpd_code=1.0,
                a_k_stages=2,
                a_gammas=(1.0, 0.75),
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_k4_dualbent_1.5b_16129_rms",
                tier=1,
                track="track_a_dual_wa",
                description="56B Dual-Bent K(4) W+A 3-stage 16:12:9 (1.5b), Hadamard FP16 res, RMS-matched",
                strategy="strategy_a",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                a_codebook="k4",
                a_bpd_code=1.5,
                a_k_stages=3,
                a_gammas=(1.0, 0.75, 0.5625),
                rescaling="rms_matched",
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t1_wa_k4_dualbent_2.0b_64483627_rms",
                tier=1,
                track="track_a_dual_wa",
                description="56B Dual-Bent K(4) W+A 4-stage 64:48:36:27 (2.0b), Hadamard FP16 res",
                strategy="strategy_a",
                w_codebook="k4",
                w_bpd_code=2.0,
                w_k_stages=4,
                w_gammas=(1.0, 0.75, 0.5625, 0.421875),
                a_codebook="k4",
                a_bpd_code=2.0,
                a_k_stages=4,
                a_gammas=(1.0, 0.75, 0.5625, 0.421875),
                rescaling="rms_matched",
                run_zeroshot=True,
            ),
            # Outlier split micro-ablation (directly tests user quote's "1% outlier split" vs FWHT!)
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_raw_0pct",
                tier=1,
                track="track_a_dual_wa",
                description="Outlier ablation: Unrotated raw E8 1.0b W+A, 0% outliers",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                use_hadamard=False,
                outlier_mode="none",
                outlier_frac=0.0,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_csr_1pct",
                tier=1,
                track="track_a_dual_wa",
                description="Outlier ablation: Unrotated E8 1.0b W+A + 1% unstructured CSR (+0.32b meta!)",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                use_hadamard=False,
                outlier_mode="unstructured_csr",
                outlier_frac=0.01,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_ch_int8_1pct",
                tier=1,
                track="track_a_dual_wa",
                description="Outlier ablation: Unrotated E8 1.0b W+A + 1% channel INT8 (+0.08b coalesced)",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                use_hadamard=False,
                outlier_mode="channel_int8",
                outlier_frac=0.01,
                rescaling="rms_matched",
                run_zeroshot=False,
            ),
            # Rescaling & Quantized-Residual micro-ablation
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_unbiased",
                tier=1,
                track="track_a_dual_wa",
                description="Rescaling ablation: E8 1.0b W+A Unbiased Cone-RaBitQ (gamma=1)",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                rescaling="unbiased",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_mmse",
                tier=1,
                track="track_a_dual_wa",
                description="Rescaling ablation: E8 1.0b W+A MMSE shrinkage (gamma=1/(1+N))",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                rescaling="mmse",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_e8_1.0b_quant_res",
                tier=1,
                track="track_a_dual_wa",
                description="Residual ablation: E8 1.0b W+A with QUANTIZED residual stream",
                strategy="strategy_a",
                w_codebook="e8_shell1",
                w_bpd_code=0.988,
                a_codebook="e8_shell1",
                a_bpd_code=0.988,
                rescaling="rms_matched",
                quantize_residual=True,
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t1_wa_nv_bw16_2.0b_quant_res",
                tier=1,
                track="track_a_dual_wa",
                description="Residual ablation: Strict-NV-BW16 2.0b W+A with QUANTIZED residual stream",
                strategy="strategy_a",
                w_codebook="strict_nv_bw16",
                w_bpd_code=2.0,
                a_codebook="strict_nv_bw16",
                a_bpd_code=2.0,
                rescaling="rms_matched",
                quantize_residual=True,
                run_zeroshot=False,
            ),
        ]
    )
    if include_leech:
        runs.append(
            ScoutRunSpec(
                run_id="t1_wa_nv_leech24_1.5b_rms",
                tier=1,
                track="track_a_dual_wa",
                description="Theoretical ceiling check: Dual W+A Strict-NV-Leech24 (1.5b)",
                strategy="strategy_a",
                w_codebook="strict_nv_leech24",
                w_bpd_code=1.5,
                a_codebook="strict_nv_leech24",
                a_bpd_code=1.5,
                rescaling="rms_matched",
                run_zeroshot=False,
            )
        )

    # ---- TIER 2: Track B — KKT-Optimal Breakthrough: Strategy B 128B FastScan LUT ----
    runs.extend(
        [
            ScoutRunSpec(
                run_id="t2_sb_k4_0.5b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 1-stage K(4) (0.5b + 0.0625b FP8 scale, L3 V-Cache target)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=0.5,
                w_k_stages=1,
                w_gammas=(1.0,),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_k4_1.0b_43_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 2-stage K(4) 4:3 (1.0b + 0.0625b scale)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.75),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_k4_1.5b_16129_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 3-stage K(4) 16:12:9 (1.5b, optimal gamma*=3/4)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_k4_1.5b_421_dyadic_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Gamma ratio ablation: 3-stage K(4) naive dyadic 4:2:1 (1.5b)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.5, 0.25),
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t2_sb_k4_2.0b_64483627_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 4-stage K(4) 64:48:36:27 (2.0b)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=2.0,
                w_k_stages=4,
                w_gammas=(1.0, 0.75, 0.5625, 0.421875),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_nested_e8qfs_c4_1.5b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 1.5b Nested-E8Q-FS-C4 (E8Q-FS 1.0b + E8Q-C4 0.5b)",
                strategy="strategy_b",
                w_codebook="Nested-E8Q-FS-C4",
                w_bpd_code=1.5,
                w_k_stages=2,
                w_gammas=(1.0, 0.56),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_dual_8d128_8_1.5b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 1.5b Trained Dual-8D-128-8 (128-line + 8-line residual)",
                strategy="strategy_b",
                w_codebook="Dual-8D-128-8",
                w_bpd_code=1.5,
                w_k_stages=2,
                w_gammas=(1.0, 0.56),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_dual_2x8d64_1.75b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 1.75b Dual-2x8D-64 (pure 1-inst VPERMB / 64B LUT)",
                strategy="strategy_b",
                w_codebook="Dual-2x8D-64",
                w_bpd_code=1.75,
                w_k_stages=2,
                w_gammas=(1.0, 0.55),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_d8lloyd_1.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 1-stage SphereScan-8D-Lloyd (1.0b)",
                strategy="strategy_b",
                w_codebook="d8_lloyd",
                w_bpd_code=1.0,
                w_k_stages=1,
                w_gammas=(1.0,),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_2xd8lloyd_2.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 2-stage SphereScan-8D-Lloyd 2:1 (2.0b, beats NV-E8!)",
                strategy="strategy_b",
                w_codebook="d8_lloyd",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.5),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_2x8d_multishell128_2.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 2.0b 2x 8D-MultiShell-128 (g2=0.62, 1 shared 128B LUT)",
                strategy="strategy_b",
                w_codebook="8D-MultiShell-128",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.62),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_4d_gaussvq128_2.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 2.0b 1x 4D-GaussVQ-128 (single lookup, 0 residual stages)",
                strategy="strategy_b",
                w_codebook="4D-GaussVQ-128",
                w_bpd_code=2.0,
                w_k_stages=1,
                w_gammas=(1.0,),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_2x4d_8lines_2.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Strategy B 2.0b 2x 4D-8lines (16B register PRMT, 0B SMEM)",
                strategy="strategy_b",
                w_codebook="4D-8lines",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.5),
                run_zeroshot=True,
            ),
            ScoutRunSpec(
                run_id="t2_sb_nv_e8_2.0b_g128",
                tier=2,
                track="track_b_strategy_b",
                description="Lattice CVP comparator: Strategy B Strict-NV-E8 (2.0b)",
                strategy="strategy_b",
                w_codebook="strict_nv_e8",
                w_bpd_code=2.0,
                run_zeroshot=True,
            ),
            # Deployed Signed7Bit int8[-63,+63] LUT exactness check (Gate G4!)
            ScoutRunSpec(
                run_id="t2_sb_k4_1.5b_lut7b_sim",
                tier=2,
                track="track_b_strategy_b",
                description="G4 LUT parity: 3-stage K(4) 1.5b with deployed Signed7Bit int8 LUT GEMV",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                lut_sim_bits=7,
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t2_sb_2x8d_multishell128_2.0b_lut7b_sim",
                tier=2,
                track="track_b_strategy_b",
                description="G4 LUT parity: 2x 8D-MultiShell-128 2.0b with deployed Signed7Bit int8 LUT",
                strategy="strategy_b",
                w_codebook="8D-MultiShell-128",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.62),
                lut_sim_bits=7,
                run_zeroshot=False,
            ),
            # Scale metadata & QA-LDLQ checks
            ScoutRunSpec(
                run_id="t2_sb_k4_1.5b_perrow",
                tier=2,
                track="track_b_strategy_b",
                description="Scale ablation: 3-stage K(4) 1.5b per-row FP16 (+0.006b meta)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                scale_granularity="per_row_fp16",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t2_sb_k4_1.5b_g32_fp16",
                tier=2,
                track="track_b_strategy_b",
                description="Scale bloat trap: 3-stage K(4) 1.5b group-32 FP16 (+0.50b meta => G5 FAIL)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                scale_granularity="group32_fp16",
                run_zeroshot=False,
            ),
            ScoutRunSpec(
                run_id="t2_asym_k4_1.5b_a4_qaldlq",
                tier=2,
                track="track_b_strategy_b",
                description="Asymmetric W1.5(K4) + A4b-INT4 with NestQuant QA-LDLQ Lemma 4.2 Wiener",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                a_codebook="scalar_4b",
                a_bpd_code=4.0,
                use_ldlq=True,
                use_qa_wiener=True,
                run_zeroshot=True,
            ),
        ]
    )

    # ---- TIER 3: Unified End-to-End Decode Stack (KV-Cache + 0.5b MIPS lm_head) ----
    runs.extend(
        [
            ScoutRunSpec(
                run_id="t3_kv_e8_2.0b_key_fp16w",
                tier=3,
                track="track_c_unified",
                description="KV literature baseline (arXiv:2610.15384): E8 2-bit keys + FP16 V on FP16 W",
                strategy="fp16",
                w_codebook="fp16",
                w_bpd_code=16.0,
                use_hadamard=False,
                rescaling="none",
                scale_granularity="none",
                kv_preset="e8_2.0b_key_fp16v",
                run_zeroshot=False,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t3_kv_k4_1.0b_hist_fp16w",
                tier=3,
                track="track_c_unified",
                description="KV codec: K(4) 1.0b (4:3) Q-LUT K + Exact Histogram P@V on FP16 W",
                strategy="fp16",
                w_codebook="fp16",
                w_bpd_code=16.0,
                use_hadamard=False,
                rescaling="none",
                scale_granularity="none",
                kv_preset="k4_1.0b",
                run_zeroshot=False,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t3_kv_k4_1.5b_hist_fp16w",
                tier=3,
                track="track_c_unified",
                description="KV codec: K(4) 1.5b (16:12:9) Q-LUT K + Exact Histogram P@V on FP16 W",
                strategy="fp16",
                w_codebook="fp16",
                w_bpd_code=16.0,
                use_hadamard=False,
                rescaling="none",
                scale_granularity="none",
                kv_preset="k4_1.5b",
                run_zeroshot=False,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t3_kv_ms8d_2.0b_hist_fp16w",
                tier=3,
                track="track_c_unified",
                description="KV codec: 2x 8D-MultiShell-128 2.0b (2 KiB/head LUT + Histogram P@V)",
                strategy="fp16",
                w_codebook="fp16",
                w_bpd_code=16.0,
                use_hadamard=False,
                rescaling="none",
                scale_granularity="none",
                kv_preset="ms8d_2.0b",
                run_zeroshot=False,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t3_unified_k4_1.5b_w_kv_mips128",
                tier=3,
                track="track_c_unified",
                description="Full unified stack: 1.5b K(4) W + 1.5b K(4) Hist KV + 0.5b MIPS lm_head (K=128)",
                strategy="strategy_b",
                w_codebook="k4",
                w_bpd_code=1.5,
                w_k_stages=3,
                w_gammas=(1.0, 0.75, 0.5625),
                kv_preset="k4_1.5b",
                mips_lm_head_k=128,
                run_zeroshot=True,
                run_s4096=True,
            ),
            ScoutRunSpec(
                run_id="t3_unified_ms8d_2.0b_w_k4_1.5b_kv_mips128",
                tier=3,
                track="track_c_unified",
                description="Full unified stack: 2.0b 8D-MultiShell-128 W + 1.5b K(4) Hist KV + 0.5b MIPS head",
                strategy="strategy_b",
                w_codebook="8D-MultiShell-128",
                w_bpd_code=2.0,
                w_k_stages=2,
                w_gammas=(1.0, 0.62),
                kv_preset="k4_1.5b",
                mips_lm_head_k=128,
                run_zeroshot=True,
                run_s4096=True,
            ),
        ]
    )
    return runs


def tier4_finalist_ids() -> list[str]:
    """Curated deep-36L (Qwen2.5-3B) & cross-family (SmolLM2-1.7B) finalist subset."""
    return [
        "t0_fp16_ref",
        "t0_had_w4a16_g128",
        "t0_had_scalar_w4a4_g128",
        "t0_had_w2a16_ldlq_g128",
        "t1_wa_k4_dualbent_1.5b_16129_rms",
        "t1_wa_2xd8lloyd_2.0b_rms",
        "t2_sb_k4_1.5b_16129_g128",
        "t2_sb_2x8d_multishell128_2.0b_g128",
        "t3_kv_k4_1.5b_hist_fp16w",
        "t3_unified_ms8d_2.0b_w_k4_1.5b_kv_mips128",
    ]


_PALEY_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_H_POW2_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_cached_h_pow2(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, str(device), dtype)
    mat = _H_POW2_CACHE.get(key)
    if mat is None:
        eye = torch.eye(n, device=device, dtype=dtype)
        mat = fwht_last(eye).contiguous()
        _H_POW2_CACHE[key] = mat
    return mat


def _get_cached_paley_t(f: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (f, str(device), dtype)
    mat = _PALEY_CACHE.get(key)
    if mat is None:
        if f == 28:
            h = paley_h28(device=device, dtype=dtype)
        elif f == 20:
            h = paley_h20(device=device, dtype=dtype)
        elif f == 12:
            h = paley_h12(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unexpected Paley size {f}")
        mat = h.T.contiguous()
        _PALEY_CACHE[key] = mat
    return mat


def _fast_kronecker_hadamard_fwd(x: torch.Tensor, signs: torch.Tensor | None) -> torch.Tensor:
    """Bit-identical GPU-cached Kronecker-Hadamard forward pass (uses Tensor-Core BLAS3, 0 CPU rebuilds)."""
    d = x.shape[-1]
    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.to(dtype=torch.float32)
    if signs is not None:
        y = y * signs.to(device=y.device, dtype=torch.float32)
    if (d & (d - 1)) == 0:
        if d <= 512:
            return (y @ _get_cached_h_pow2(d, y.device, torch.float32)).to(dtype=orig_dtype)
        return fwht_last(y).to(dtype=orig_dtype)
    if d == 8960:
        factors, pow2 = (28, 20), 16
    elif d == 11008:
        factors, pow2 = (43,), 256
    elif d == 14336:
        factors, pow2 = (28,), 512
    elif d == 1536:
        factors, pow2 = (12,), 128
    elif d == 3072:
        factors, pow2 = (12,), 256
    elif d == 3584:
        factors, pow2 = (28,), 128
    elif d == 18944:
        factors, pow2 = (37,), 512
    else:
        return kronecker_hadamard_last(x, signs, inverse=False)

    y = y.reshape(-1, *factors, pow2)
    if pow2 > 1:
        y = y @ _get_cached_h_pow2(pow2, y.device, torch.float32)
    for ax, f in enumerate(factors, start=1):
        if f in (12, 20, 28):
            m_t = _get_cached_paley_t(f, y.device, torch.float32)
            y = torch.movedim(y, ax, -1)
            y = y @ m_t
            y = torch.movedim(y, -1, ax)
    return y.reshape(orig_shape).to(dtype=orig_dtype)


class _OnlineQuantLinearWrapper(nn.Module):
    """Lightweight runtime wrapper supporting online FWHT, activation lattice quantization,
    deployed Signed7Bit LUT GEMV simulation, and RMS-matched/Unbiased/MMSE rescaling.
    """

    def __init__(
        self,
        weight_q: torch.Tensor,
        bias: torch.Tensor | None,
        act_spec: dict[str, Any] | None = None,
        online_fwht_signs: torch.Tensor | None = None,
        lut_sim_info: tuple[Any, list[torch.Tensor], int] | None = None,
        outlier_slab: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.weight: torch.Tensor
        self.register_buffer("weight", weight_q.detach().contiguous())
        self.bias: torch.Tensor | None
        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.bias = None
        self.act_spec = act_spec
        self.online_fwht_signs = online_fwht_signs
        self.lut_sim_info = lut_sim_info  # (QuantizedWeight, Cs, lut_bits)
        self.outlier_slab = outlier_slab  # (out_idx, slab_q_i8, col_scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x
        if self.online_fwht_signs is not None:
            x_in = _fast_kronecker_hadamard_fwd(x_in, self.online_fwht_signs)

        y_outlier: torch.Tensor | None = None
        if self.outlier_slab is not None:
            out_idx, slab_q, col_sc = self.outlier_slab
            x_sub = x_in[..., out_idx].to(torch.float32)
            w_sub = slab_q.to(torch.float32) * col_sc.unsqueeze(0)
            y_outlier = F.linear(x_sub, w_sub)

        if self.act_spec is not None:
            x_in = quantize_activation_lattice(x_in.to(torch.float32), self.act_spec).to(dtype=x.dtype)

        if self.lut_sim_info is not None:
            qw, cs_list, lut_bits = self.lut_sim_info
            y = simulate_lut_gemv(x_in.to(torch.float32), qw, cs_list, lut_bits=lut_bits).to(dtype=x.dtype)
            if self.bias is not None:
                y = y + self.bias.to(dtype=y.dtype)
        else:
            b = self.bias.to(dtype=x_in.dtype) if self.bias is not None else None
            y = F.linear(x_in, self.weight.to(dtype=x_in.dtype), b)

        if y_outlier is not None:
            y = y + y_outlier.to(dtype=y.dtype)
        return y


_MULTISHELL_NAMES = {
    "8D-MultiShell-128",
    "8D-MultiShell-2.75b",
    "3x-8D-MS-2.75b",
    "3x-8D-64",
    "2x-4D-16lines",
    "Dual-2x8D-64",
    "Dual-2x8D-128",
    "4D-GaussVQ-128",
    "4D-8lines",
    "Dual-8D-128-8",
    "Nested-E8Q-FS-C4",
}


def _to_quantizer_spec(
    codebook: str,
    bpd_code: float,
    k_stages: int,
    gammas: tuple[float, ...],
    scale_granularity: str,
    rescaling: str,
    outlier_mode: str = "none",
    outlier_frac: float = 0.0,
    is_activation: bool = False,
) -> dict[str, Any]:
    """Translate ScoutRunSpec fields to math-theorist's exact quantizers.py spec dict."""
    if scale_granularity in ("per_row_fp16", "none", "per_tensor", "row"):
        s_gran = "row"
        s_group_size = 0
    elif scale_granularity.startswith("group"):
        prefix = scale_granularity.split("_", 1)[0]
        if not prefix[5:].isdigit():
            raise ValueError(f"Unsupported scale_granularity: {scale_granularity!r}")
        s_gran = prefix
        s_group_size = int(prefix[5:])
    else:
        raise ValueError(f"Unsupported scale_granularity: {scale_granularity!r}")
    s_bits = 8 if "fp8" in scale_granularity else 16
    res_mode = "none" if rescaling == "none" else rescaling
    base: dict[str, Any] = {
        "scale_granularity": s_gran,
        "scale_bits": s_bits,
        "rescaling_mode": res_mode,
        "beam": 1 if is_activation else 6,
        "cd_iters": 1 if is_activation else 2,
    }
    if not is_activation and outlier_mode in ("channel_int8", "channel_fp16") and outlier_frac > 0.0:
        base["outlier_frac"] = outlier_frac
        base["outlier_bits"] = 8 if outlier_mode == "channel_int8" else 16

    if codebook.startswith("scalar_"):
        bits = int(codebook.split("_")[1].rstrip("b"))
        base["kind"] = "scalar"
        base["bits"] = bits
        base["group_size"] = s_group_size
        return base

    if codebook.startswith("strict_nv_"):
        lat_map = {"strict_nv_e8": "E8", "strict_nv_bw16": "BW16", "strict_nv_leech24": "Leech24"}
        base["kind"] = "strict_nv"
        base["lattice"] = lat_map[codebook]
        base["rate_bpd"] = float(bpd_code)
        base["half_coset_shift"] = True
        return base

    base["kind"] = "sphere_mstage"
    if codebook in _MULTISHELL_NAMES:
        base["multishell"] = codebook
        base["cache_dir"] = str(RESULTS_ROOT / "codebooks_trained")
        if gammas:
            base["gammas"] = list(gammas)
        return base

    cb_alias = {
        "k4": "K4",
        "d8_lloyd": "SphereScan-8D-Lloyd_1.000b",
        "e8_shell1": "E8-Shell1",
        "bw16_shell1": "BW16-Shell1",
    }
    cname = cb_alias.get(codebook, codebook)
    base["codebooks"] = [cname] * max(1, k_stages)
    base["gammas"] = list(gammas) if len(gammas) == max(1, k_stages) else [1.0] * max(1, k_stages)
    return base


def _resolve_cs_for_lut_sim(spec_dict: dict[str, Any], device: str) -> list[torch.Tensor] | None:
    if spec_dict.get("kind") != "sphere_mstage":
        return None
    if "multishell" in spec_dict:
        cs, _, _ = load_or_train_multishell(
            spec_dict["multishell"],
            cache_dir=Path(spec_dict.get("cache_dir", str(RESULTS_ROOT / "codebooks_trained"))),
            device=device,
        )
        return cs
    cs_list: list[torch.Tensor] = []
    for nm in spec_dict.get("codebooks", []):
        c_t, _ = load_codebook(nm, device=device)
        cs_list.append(c_t)
    return cs_list if cs_list else None


def _estimated_distortion_n(spec: ScoutRunSpec) -> float:
    """Analytical relative noise variance N = (1+D_w)(1+D_a) - 1 for rescaling law computation."""
    d_table = {
        "fp16": 0.0,
        "scalar_4b": 0.0095,
        "scalar_2b": 0.1174,
        "scalar_1b": 0.5708,
        "e8_shell1": 0.3928,
        "d8_lloyd": 0.3874 if spec.w_k_stages == 1 else 0.1119,
        "bw16_shell1": 0.6586,
        "strict_nv_e8": 0.2435 if spec.w_bpd_code <= 1.6 else 0.1154,
        "strict_nv_bw16": 0.2270 if spec.w_bpd_code <= 1.6 else 0.1004,
        "strict_nv_leech24": 0.1977 if spec.w_bpd_code <= 1.6 else 0.0930,
        "k4": {1: 1.3220, 2: 0.5033, 3: 0.2430, 4: 0.1292}.get(spec.w_k_stages, 0.2430),
        "8D-MultiShell-128": 0.105,
        "Dual-2x8D-64": 0.138,
        "Dual-8D-128-8": 0.195,
        "4D-GaussVQ-128": 0.125,
        "4D-8lines": 0.145,
    }
    dw = d_table.get(spec.w_codebook, 0.15)
    da = 0.0 if spec.a_codebook is None else d_table.get(spec.a_codebook, 0.15)
    return (1.0 + dw) * (1.0 + da) - 1.0


def _git_sha_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _resolve_model_path(model_id: str) -> tuple[str, str]:
    """Resolve pinned local snapshot from results/models_manifest.json if present."""
    manifest_p = RESULTS_ROOT / "models_manifest.json"
    if manifest_p.exists():
        data = json.loads(manifest_p.read_text(encoding="utf-8"))
        entries = data.get("models", data) if isinstance(data, dict) else {}
        if isinstance(entries, dict) and model_id in entries:
            entry = entries[model_id]
            snap = entry.get("local_path") or entry.get("snapshot_path") or model_id
            rev = entry.get("revision") or entry.get("revision_sha") or entry.get("commit_sha") or "main"
            if Path(str(snap)).exists():
                return str(snap), str(rev)
        elif isinstance(entries, list):
            for entry in entries:
                if entry.get("model_id") == model_id or entry.get("repo_id") == model_id:
                    snap = entry.get("local_path") or entry.get("snapshot_path") or model_id
                    rev = entry.get("revision") or entry.get("revision_sha") or entry.get("commit_sha") or "main"
                    if Path(str(snap)).exists():
                        return str(snap), str(rev)
    return model_id, "main"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _apply_quantization_to_model(
    model: nn.Module,
    spec: ScoutRunSpec,
    hessians: dict[str, Any] | None = None,
    device: str = "cuda",
    pre_folded_info: dict[str, Any] | None = None,
    cal_h_lm_head: torch.Tensor | None = None,
) -> tuple[dict[str, Any], Any | None, list[Any]]:
    """Apply Hadamard folding (or use pre-folded CPU copy), weight/activation quantization,
    residual quant hooks, and MIPS lm_head.

    Returns (fold_info, residual_inverse_fn, active_hook_handles).
    """
    fold_info: dict[str, Any] = {}
    residual_inv_fn: Any | None = None
    extra_handles: list[Any] = []

    if spec.use_hadamard and spec.strategy != "fp16":
        if pre_folded_info is not None:
            fold_info = pre_folded_info
        else:
            # Always fold on CPU to avoid 11+ GiB FP64 VRAM spikes on embed/lm_head!
            orig_dev = next(model.parameters()).device
            model.to("cpu")
            fold_info = fold_quarot_rotations(model, seed=SEED, register_hooks=False)
            model.to(orig_dev)
        signs_r1 = fold_info.get("signs_r1")

        def _inv_r1(t: torch.Tensor) -> torch.Tensor:
            s = signs_r1.to(device=t.device, dtype=torch.float32) if signs_r1 is not None else None
            out_t: torch.Tensor = kronecker_hadamard_last(t.to(torch.float32), s, inverse=True)
            return out_t

        residual_inv_fn = _inv_r1

    if spec.strategy == "fp16":
        if spec.mips_lm_head_k > 0 and hasattr(model, "lm_head"):
            orig_head = getattr(model, "lm_head")
            if isinstance(orig_head, nn.Linear):
                mips_head = SphereScanMIPSHead(
                    orig_head.weight.detach(),
                    bias=orig_head.bias.detach() if orig_head.bias is not None else None,
                    top_k=spec.mips_lm_head_k,
                    mode="topk_score",
                    lut_bits=7,
                    pre_rotated=False,
                    center_mean=True,
                    codebook_kind="k4",
                    k_stages=2 if cal_h_lm_head is not None else 1,
                    cal_h=cal_h_lm_head,
                    low_rank_r=32 if cal_h_lm_head is not None else 0,
                    use_diag_rms=cal_h_lm_head is not None,
                )
                setattr(model, "lm_head", mips_head)
        return fold_info, residual_inv_fn, extra_handles

    w_spec = _to_quantizer_spec(
        codebook=spec.w_codebook,
        bpd_code=spec.w_bpd_code,
        k_stages=spec.w_k_stages,
        gammas=spec.w_gammas,
        scale_granularity=spec.scale_granularity,
        rescaling=spec.rescaling,
        outlier_mode=spec.outlier_mode,
        outlier_frac=spec.outlier_frac,
        is_activation=False,
    )
    a_spec: dict[str, Any] | None = None
    if spec.a_codebook is not None:
        a_spec = _to_quantizer_spec(
            codebook=spec.a_codebook,
            bpd_code=spec.a_bpd_code,
            k_stages=spec.a_k_stages,
            gammas=spec.a_gammas,
            scale_granularity=spec.scale_granularity,
            rescaling=spec.rescaling,
            is_activation=True,
        )

    lut_cs_list = _resolve_cs_for_lut_sim(w_spec, device=device) if spec.lut_sim_bits > 0 else None
    signs_mlp = fold_info.get("signs_mlp")

    layers = get_decoder_layers(model)
    proj_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    with torch.no_grad():
        for l_idx, layer in enumerate(layers):
            for container_name in ("self_attn", "mlp"):
                container = getattr(layer, container_name, None)
                if container is None:
                    continue
                for p_name in proj_names:
                    mod = getattr(container, p_name, None)
                    if not isinstance(mod, nn.Linear):
                        continue
                    key = f"layers.{l_idx}.{p_name}"
                    w_fp = mod.weight.detach().to(device=device, dtype=torch.float32)

                    outlier_slab = None
                    csr_mask: torch.Tensor | None = None
                    csr_vals: torch.Tensor | None = None
                    w_spec_cur = w_spec
                    if spec.outlier_mode in ("channel_int8", "channel_fp16") and spec.outlier_frac > 0.0:
                        if hessians is not None and key in hessians:
                            act_rms = torch.sqrt(torch.diag(hessians[key].H).clamp_min(1e-8))
                        else:
                            act_rms = torch.ones(w_fp.shape[1], device=device, dtype=torch.float32)
                        w_fp, out_idx, slab_q, col_sc, _ = extract_lever3e_channel_int8_outliers(
                            w_fp, act_rms, outlier_frac=spec.outlier_frac
                        )
                        outlier_slab = (out_idx, slab_q, col_sc)
                        w_spec_cur = dict(w_spec, outlier_frac=0.0)
                    elif spec.outlier_mode == "unstructured_csr" and spec.outlier_frac > 0.0:
                        # Exact unstructured 1% magnitude CSR outlier preservation (+0.32 bpd meta!)
                        n_out = max(1, int(round(w_fp.numel() * spec.outlier_frac)))
                        thresh = torch.topk(w_fp.abs().reshape(-1), k=n_out, largest=True).values[-1]
                        csr_mask = w_fp.abs() >= thresh
                        csr_vals = w_fp[csr_mask].to(torch.float16).to(torch.float32)
                        w_fp = w_fp.clone()
                        w_fp[csr_mask] = 0.0
                        w_spec_cur = dict(w_spec, outlier_frac=0.0)

                    h_stat = hessians.get(key) if hessians is not None else None
                    h_arg = h_stat.H.to(device=device) if (spec.use_ldlq and h_stat is not None) else None
                    j_arg = (
                        h_stat.J.to(device=device)
                        if (spec.use_ldlq and h_stat is not None and h_stat.J is not None and spec.use_qa_wiener)
                        else None
                    )
                    w_q, qw_meta = quantize_linear_weight(w_fp, w_spec_cur, H=h_arg, J=j_arg)
                    if csr_mask is not None and csr_vals is not None:
                        w_q = w_q.clone()
                        w_q[csr_mask] = csr_vals.to(dtype=w_q.dtype)

                    down_signs = signs_mlp if (spec.use_hadamard and p_name == "down_proj") else None
                    lut_sim_info = (
                        (qw_meta, lut_cs_list, spec.lut_sim_bits)
                        if (spec.lut_sim_bits > 0 and qw_meta is not None and lut_cs_list is not None)
                        else None
                    )

                    need_wrapper = (
                        a_spec is not None
                        or down_signs is not None
                        or lut_sim_info is not None
                        or outlier_slab is not None
                    )
                    if need_wrapper:
                        wrapped = _OnlineQuantLinearWrapper(
                            w_q.to(dtype=mod.weight.dtype),
                            mod.bias,
                            act_spec=a_spec,
                            online_fwht_signs=down_signs,
                            lut_sim_info=lut_sim_info,
                            outlier_slab=outlier_slab,
                        )
                        setattr(container, p_name, wrapped)
                    else:
                        mod.weight.copy_(w_q.to(dtype=mod.weight.dtype))

            # Optional quantized residual stream stress hook (reproduces math-theorist's -26 to -48 dB collapse!)
            if spec.quantize_residual and a_spec is not None:
                def _make_res_hook(aspec: dict[str, Any]) -> Any:
                    def _rhook(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> Any:
                        if isinstance(out, tuple):
                            h0 = quantize_activation_lattice(out[0].to(torch.float32), aspec).to(
                                dtype=out[0].dtype
                            )
                            return (h0, *out[1:])
                        return quantize_activation_lattice(out.to(torch.float32), aspec).to(dtype=out.dtype)

                    return _rhook

                extra_handles.append(layer.register_forward_hook(_make_res_hook(a_spec)))

    # Optional Cone-RaBitQ mean-centered + H-OptLR MIPS 2-stage lm_head
    if spec.mips_lm_head_k > 0 and hasattr(model, "lm_head"):
        orig_head = getattr(model, "lm_head")
        if isinstance(orig_head, nn.Linear):
            # When model is QuaRot-folded, final_norm.weight was fused into lm_head -> unscale before R_1!
            cal_h_eff = cal_h_lm_head
            if cal_h_eff is not None and spec.use_hadamard and fold_info.get("signs_r1") is not None:
                s_r1 = fold_info["signs_r1"].to(device=cal_h_eff.device, dtype=torch.float32)
                cal_h_eff = kronecker_hadamard_last(cal_h_eff.to(torch.float32), s_r1)
            mips_head = SphereScanMIPSHead(
                orig_head.weight.detach(),
                bias=orig_head.bias.detach() if orig_head.bias is not None else None,
                top_k=spec.mips_lm_head_k,
                mode="topk_score",
                lut_bits=7,
                pre_rotated=spec.use_hadamard,
                center_mean=True,
                codebook_kind="k4",
                k_stages=2 if cal_h_eff is not None else 1,
                cal_h=cal_h_eff,
                low_rank_r=32 if cal_h_eff is not None else 0,
                use_diag_rms=cal_h_eff is not None,
            )
            setattr(model, "lm_head", mips_head)

    return fold_info, residual_inv_fn, extra_handles


def run_scout_for_model(
    model_id: str,
    tiers: set[int],
    only_runs: set[str] | None,
    fast_scout: bool,
    device: str = "cuda",
) -> None:
    """Execute selected Stage-1 tiers for one model using a single CPU BF16 master copy."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_deterministic_env(SEED, strict_ref=True)
    model_slug = model_id.replace("/", "__")
    out_dir = RESULTS_ROOT / "stage1" / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_path, model_rev = _resolve_model_path(model_id)
    print(f"[stage1] Loading {model_id} from {snap_path} (rev={model_rev})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snap_path, use_fast=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        snap_path,
        dtype=torch.bfloat16,
        device_map=None,
    )
    base_model.eval()
    # Keep pristine BF16 master state_dict on CPU so each run resets in ~0.5s with zero disk reads!
    master_cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in base_model.state_dict().items()}
    base_model.to(device)

    cfg = base_model.config
    n_layers = int(getattr(cfg, "num_hidden_layers"))
    d_model = int(getattr(cfg, "hidden_size"))
    d_ff = int(getattr(cfg, "intermediate_size"))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads")))
    head_dim = int(getattr(cfg, "head_dim", d_model // int(getattr(cfg, "num_attention_heads"))))

    splits = build_or_load_frozen_splits(
        tokenizer=tokenizer,
        model_slug=model_slug,
        cache_root=CACHE_ROOT,
        manifest_path=RESULTS_ROOT / ".holdout_manifest.json",
        n_cal_blocks=128,
        n_c4_val_blocks=256,
        n_s4096_blocks=32,
        seed=SEED,
    )

    zs_limit = 300 if fast_scout else 1000
    task_items = {
        "lambada": load_zero_shot_items("lambada", max_items=zs_limit, seed=SEED),
        "piqa": load_zero_shot_items("piqa", max_items=zs_limit if fast_scout else None, seed=SEED),
        "arc_easy": load_zero_shot_items("arc_easy", max_items=zs_limit if fast_scout else None, seed=SEED),
        "hellaswag": load_zero_shot_items("hellaswag", max_items=zs_limit, seed=SEED),
    }

    # Use 4x256=1024 diagnostic probe tokens (1.57M activations/layer; <2s telemetry!)
    probe_gpu = splits.probe_tokens[:4, :256].to(device)
    ref_traj = capture_reference_trajectory(base_model, probe_gpu, capture_attn_probs=True)

    # Capture disjoint calibration hidden states for Cone-RaBitQ + H-OptLR MIPS lm_head (4096 cal tokens)
    cal_h_lm_head: torch.Tensor | None = None
    lm_head_bench_path = out_dir / "lm_head_mips_ablation.json"
    if hasattr(base_model, "lm_head"):
        cal_h_chunks: list[torch.Tensor] = []
        eval_h_chunks: list[torch.Tensor] = []
        inner = getattr(base_model, "model", base_model)
        norm_mod = getattr(inner, "norm", None)
        if norm_mod is not None:
            h_norm = norm_mod.register_forward_hook(
                lambda _m, _i, o: cal_h_chunks.append(o.detach().to("cpu", dtype=torch.float32).reshape(-1, d_model))
            )
            with torch.no_grad():
                for ci in range(8):
                    _ = base_model(input_ids=splits.cal_tokens[ci : ci + 1, :512].to(device), use_cache=False)
            h_norm.remove()
            if cal_h_chunks:
                cal_h_lm_head = torch.cat(cal_h_chunks, dim=0)

            if not lm_head_bench_path.exists():
                h_ev = norm_mod.register_forward_hook(
                    lambda _m, _i, o: eval_h_chunks.append(o.detach().to(torch.float32).reshape(-1, d_model))
                )
                with torch.no_grad():
                    _ = base_model(input_ids=splits.wt2_tokens[:2, :256].to(device), use_cache=False)
                h_ev.remove()
                if eval_h_chunks and cal_h_lm_head is not None:
                    head_bench = benchmark_mips_head_exactness(
                        getattr(base_model, "lm_head"),
                        eval_h_chunks[0],
                        top_k_list=(64, 128, 256),
                        modes=("topk_score",),
                        lut_bits=7,
                        pre_rotated=False,
                        cal_h=cal_h_lm_head.to(device),
                    )
                    # Also measure exact WT2 PPL delta (32 blocks) for champion OptLR32 1.0b K(4) K=256!
                    orig_lm = getattr(base_model, "lm_head")
                    ppl_ref_32 = evaluate_perplexity(base_model, splits.wt2_tokens, device=device, max_blocks=32, batch_size=2)
                    champ_head = SphereScanMIPSHead(
                        orig_lm.weight.detach(),
                        bias=orig_lm.bias.detach() if orig_lm.bias is not None else None,
                        top_k=256,
                        mode="topk_score",
                        lut_bits=7,
                        pre_rotated=False,
                        center_mean=True,
                        codebook_kind="k4",
                        k_stages=2,
                        cal_h=cal_h_lm_head.to(device),
                        low_rank_r=32,
                        use_diag_rms=True,
                    )
                    setattr(base_model, "lm_head", champ_head)
                    ppl_mips_32 = evaluate_perplexity(base_model, splits.wt2_tokens, device=device, max_blocks=32, batch_size=1)
                    setattr(base_model, "lm_head", orig_lm)
                    _atomic_write_json(
                        lm_head_bench_path,
                        {
                            "model_id": model_id,
                            "wt2_32blk_fp16_ppl": round(ppl_ref_32, 4),
                            "wt2_32blk_optlr32_1.0b_k4_k256_ppl": round(ppl_mips_32, 4),
                            "wt2_32blk_ppl_delta": round(ppl_mips_32 - ppl_ref_32, 4),
                            "benchmarks": head_bench,
                        },
                    )

    # CRITICAL: Move base_model to CPU & clear CUDA cache before per-run loop!
    base_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pre-fold QuaRot rotations ONCE on CPU and persist to cache/folded/ (reloads in 1s on all future runs!)
    folded_cache_path = CACHE_ROOT / "folded" / f"{model_slug}_quarot_s{SEED}.pt"
    folded_cache_path.parent.mkdir(parents=True, exist_ok=True)
    folded_base_cpu = copy.deepcopy(base_model)
    if folded_cache_path.exists():
        print(f"[stage1] Loading cached CPU QuaRot-folded model from {folded_cache_path}...", flush=True)
        blob_f = torch.load(folded_cache_path, map_location="cpu", weights_only=False)
        # Untie lm_head before loading folded weights!
        if hasattr(folded_base_cpu, "lm_head") and hasattr(folded_base_cpu, "model"):
            emb = getattr(getattr(folded_base_cpu, "model"), "embed_tokens")
            lmh = getattr(folded_base_cpu, "lm_head")
            if lmh.weight.data_ptr() == emb.weight.data_ptr():
                lmh.weight = nn.Parameter(lmh.weight.detach().clone())
        folded_base_cpu.load_state_dict(blob_f["state_dict"], strict=True)
        pre_folded_info = blob_f["info"]
    else:
        print("[stage1] Pre-folding QuaRot orthogonal rotations once on CPU & caching...", flush=True)
        pre_folded_info = fold_quarot_rotations(folded_base_cpu, seed=SEED, register_hooks=False)
        save_info = {k: v for k, v in pre_folded_info.items() if k not in ("hooks", "remove_hooks")}
        torch.save({"state_dict": folded_base_cpu.state_dict(), "info": save_info}, folded_cache_path)
    gc.collect()

    include_leech = (d_model % 24 == 0) and (not fast_scout)
    all_runs = build_scout_matrix(include_leech=include_leech)
    if 4 in tiers and tiers == {4}:
        t4_set = set(tier4_finalist_ids())
        selected = [r for r in all_runs if r.run_id in t4_set]
    else:
        selected = [r for r in all_runs if r.tier in tiers]
    if only_runs is not None:
        selected = [r for r in selected if r.run_id in only_runs]

    ref_zs_flags_path = out_dir / "_ref_zs_flags.json"
    ref_zs_flags: dict[str, list[bool]] | None = None
    if ref_zs_flags_path.exists():
        raw_fl = json.loads(ref_zs_flags_path.read_text(encoding="utf-8"))
        ref_zs_flags = {str(k): [bool(x) for x in v] for k, v in raw_fl.items()}
    cached_hessians_had: dict[str, Any] | None = None
    cached_hessians_a4: dict[str, Any] | None = None

    env_meta = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "git_sha": _git_sha_short(),
        "seed": SEED,
        "fast_scout": fast_scout,
    }

    for idx_r, spec in enumerate(selected, start=1):
        out_path = out_dir / f"{spec.run_id}.json"
        if out_path.exists():
            print(f"[{idx_r}/{len(selected)}] SKIP existing {spec.run_id}", flush=True)
            if spec.run_id == "t0_fp16_ref":
                # Re-run fast zero-shot flags only if needed for paired McNemar on subsequent runs
                pass
            continue

        print(f"[{idx_r}/{len(selected)}] RUN {spec.run_id}: {spec.description}", flush=True)
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Lazy-collect disjoint calibration Hessians BEFORE moving work_model to GPU (strict 1-model VRAM cap!)
        h_use = None
        if spec.use_ldlq:
            if spec.use_qa_wiener and spec.a_codebook is not None:
                if cached_hessians_a4 is None:
                    tmp_h_model = copy.deepcopy(folded_base_cpu if spec.use_hadamard else base_model)
                    tmp_h_model.to(device)
                    if spec.use_hadamard:
                        s_mlp = pre_folded_info["signs_mlp"]
                        for lyr in get_decoder_layers(tmp_h_model):
                            dp = getattr(getattr(lyr, "mlp"), "down_proj")
                            dp.register_forward_pre_hook(
                                lambda _m, inp, sm=s_mlp: (_fast_kronecker_hadamard_fwd(inp[0], sm), *inp[1:])
                            )
                    cached_hessians_a4 = collect_layer_hessians(
                        tmp_h_model,
                        splits.cal_tokens,
                        device=device,
                        n_seqs=16 if fast_scout else 32,
                        seq_slice=512,
                        act_quant_spec=_to_quantizer_spec(
                            spec.a_codebook,
                            spec.a_bpd_code,
                            spec.a_k_stages,
                            spec.a_gammas,
                            spec.scale_granularity,
                            spec.rescaling,
                            is_activation=True,
                        ),
                    )
                    del tmp_h_model
                    gc.collect()
                    torch.cuda.empty_cache()
                h_use = cached_hessians_a4
            else:
                if cached_hessians_had is None:
                    h_n_seqs = 32 if d_ff >= 11008 else 64
                    h_bsz = 1 if d_ff >= 11008 else 2
                    h_cache_p = CACHE_ROOT / "hessians" / f"{model_slug}_had_{h_n_seqs}x2048_s{SEED}.pt"
                    if h_cache_p.exists():
                        cached_hessians_had = collect_layer_hessians(
                            folded_base_cpu,
                            splits.cal_tokens,
                            device=device,
                            n_seqs=h_n_seqs,
                            seq_slice=2048,
                            cache_path=h_cache_p,
                        )
                    else:
                        tmp_h_model = copy.deepcopy(folded_base_cpu if spec.use_hadamard else base_model)
                        tmp_h_model.to(device)
                        if spec.use_hadamard:
                            s_mlp = pre_folded_info["signs_mlp"]
                            for lyr in get_decoder_layers(tmp_h_model):
                                dp = getattr(getattr(lyr, "mlp"), "down_proj")
                                dp.register_forward_pre_hook(
                                    lambda _m, inp, sm=s_mlp: (_fast_kronecker_hadamard_fwd(inp[0], sm), *inp[1:])
                                )
                        cached_hessians_had = collect_layer_hessians(
                            tmp_h_model,
                            splits.cal_tokens,
                            device=device,
                            n_seqs=h_n_seqs,
                            seq_slice=2048,
                            batch_size=h_bsz,
                            cache_path=h_cache_p if spec.use_hadamard else None,
                        )
                        del tmp_h_model
                        gc.collect()
                        torch.cuda.empty_cache()
                h_use = cached_hessians_had

        # Reconstruct clean BF16 model on CPU (using pre-folded copy when Hadamard enabled!) -> SINGLE GPU copy!
        src_cpu = folded_base_cpu if (spec.use_hadamard and spec.strategy != "fp16") else base_model
        work_model = copy.deepcopy(src_cpu)
        work_model.to(device)
        work_model.eval()

        _, res_inv_fn, active_hooks = _apply_quantization_to_model(
            work_model,
            spec,
            hessians=h_use,
            device=device,
            pre_folded_info=pre_folded_info if (spec.use_hadamard and spec.strategy != "fp16") else None,
            cal_h_lm_head=cal_h_lm_head.to(device) if (cal_h_lm_head is not None and spec.mips_lm_head_k > 0) else None,
        )
        kv_cfg: KVQuantConfig = make_kv_config(
            spec.kv_preset,
            pre_rotated_v=bool(spec.use_hadamard and spec.strategy != "fp16"),
            lut_bits=7,
        )

        # 1. Layer-by-layer telemetry on diagnostic probe
        layer_tel, logit_div = collect_quantized_telemetry(
            work_model,
            probe_gpu,
            ref_traj,
            kv_cfg=kv_cfg,
            residual_inverse_fn=res_inv_fn,
        )

        # 2. Perplexity (WikiText-2 test, C4 val, optional S=4096)
        # GPU Strategy B runs always evaluate FULL WikiText-2 (146 blocks = 299K tok).
        # Slow CPU-NumPy Strict-NV / Python-loop LUT7B sim use 32/16 blocks;
        # exploratory online W+A runs in --fast-scout use 64 WT2 (131K tok) / 32 C4 (65K tok).
        is_nv_online = (
            spec.a_codebook is not None and spec.a_codebook.startswith("strict_nv_")
        )
        is_slow_sim = (
            spec.lut_sim_bits > 0
            or spec.w_codebook == "strict_nv_leech24"
            or is_nv_online
        )
        is_online_a = spec.a_codebook is not None
        is_quant_kv = spec.kv_preset != "fp16"
        if is_nv_online:
            wt2_max_blk: int | None = 4
            c4_max_blk: int | None = 2
            s4096_max_blk: int | None = 2
        elif is_slow_sim:
            wt2_max_blk = 32
            c4_max_blk = 16
            s4096_max_blk = 8
        elif fast_scout and is_online_a:
            wt2_max_blk = 16
            c4_max_blk = 8
            s4096_max_blk = 4
        elif fast_scout and is_quant_kv:
            wt2_max_blk = 64
            c4_max_blk = 32
            s4096_max_blk = 8
        else:
            wt2_max_blk = None
            c4_max_blk = 64 if fast_scout else None
            s4096_max_blk = 16 if fast_scout else None
        wt2_ppl = evaluate_perplexity(
            work_model,
            splits.wt2_tokens,
            device=device,
            kv_cfg=kv_cfg,
            max_blocks=wt2_max_blk,
            batch_size=2 if kv_cfg.codec == "fp16" else 1,
        )
        c4_ppl = evaluate_perplexity(
            work_model,
            splits.c4_val_tokens,
            device=device,
            kv_cfg=kv_cfg,
            max_blocks=c4_max_blk,
            batch_size=2 if kv_cfg.codec == "fp16" else 1,
        )
        s4096_ppl = (
            evaluate_perplexity(
                work_model, splits.s4096_tokens, device=device, kv_cfg=kv_cfg, max_blocks=s4096_max_blk
            )
            if spec.run_s4096
            else None
        )

        # 3. Zero-shot downstream suite (skip automatically if PPL catastrophically exploded > 500)
        zs_out: dict[str, Any] = {}
        if spec.run_zeroshot and math.isfinite(wt2_ppl) and wt2_ppl < 500.0:
            zs_res, zs_flags = run_zero_shot_suite(
                work_model,
                tokenizer,
                task_items,
                device=device,
                kv_cfg=kv_cfg,
                ref_flags=ref_zs_flags,
            )
            if spec.run_id == "t0_fp16_ref":
                ref_zs_flags = zs_flags
                ref_zs_flags_path.write_text(json.dumps(zs_flags), encoding="utf-8")
            zs_out = {k: v.to_dict() for k, v in zs_res.items()}

        # 4. Honest bitrate & memory accounting
        lm_head_mib = None
        lm_head_stats = None
        if spec.mips_lm_head_k > 0 and isinstance(getattr(work_model, "lm_head", None), SphereScanMIPSHead):
            st = getattr(work_model, "lm_head").stats()
            lm_head_mib = st.effective_mib_per_tok
            lm_head_stats = st.__dict__

        kv_4k_mib = kv_cfg.kv_mib_at_seq(4096, n_layers, n_kv_heads, head_dim)
        bitrate = compute_bitrate_accounting(
            base_model,
            bpd_code=spec.w_bpd_code,
            scale_granularity=spec.scale_granularity,
            outlier_mode=spec.outlier_mode,
            outlier_frac=spec.outlier_frac,
            lm_head_mib=lm_head_mib,
            kv_4k_mib=kv_4k_mib,
        )

        wall_s = round(time.perf_counter() - t0, 2)
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else 0.0
        )

        record = {
            "schema_version": "lattice_llm_scout_v1",
            "run_id": spec.run_id,
            "tier": spec.tier,
            "track": spec.track,
            "description": spec.description,
            "env": env_meta,
            "model": {
                "id": model_id,
                "revision": model_rev,
                "num_layers": n_layers,
                "d_model": d_model,
                "d_ff": d_ff,
                "num_kv_heads": n_kv_heads,
                "head_dim": head_dim,
            },
            "split_hashes": splits.hashes,
            "config": {
                "strategy": spec.strategy,
                "w_codebook": spec.w_codebook,
                "w_bpd_code": spec.w_bpd_code,
                "w_k_stages": spec.w_k_stages,
                "w_gammas": list(spec.w_gammas),
                "a_codebook": spec.a_codebook,
                "a_bpd_code": spec.a_bpd_code,
                "use_hadamard": spec.use_hadamard,
                "rescaling": spec.rescaling,
                "scale_granularity": spec.scale_granularity,
                "outlier_mode": spec.outlier_mode,
                "outlier_frac": spec.outlier_frac,
                "quantize_residual": spec.quantize_residual,
                "lut_sim_bits": spec.lut_sim_bits,
                "use_ldlq": spec.use_ldlq,
                "use_qa_wiener": spec.use_qa_wiener,
                "kv_preset": spec.kv_preset,
                "mips_lm_head_k": spec.mips_lm_head_k,
            },
            "bitrate": bitrate.to_dict(),
            "lm_head_mips": lm_head_stats,
            "metrics": {
                "wt2_ppl": round(wt2_ppl, 4) if math.isfinite(wt2_ppl) else None,
                "c4_ppl": round(c4_ppl, 4) if math.isfinite(c4_ppl) else None,
                "s4096_ppl": round(s4096_ppl, 4) if (s4096_ppl is not None and math.isfinite(s4096_ppl)) else None,
                "logit_kl": logit_div["logit_kl"],
                "top1_match": logit_div["top1_match"],
                "top5_overlap": logit_div["top5_overlap"],
                "zeroshot": zs_out,
                "final_layer_snr_x_db": layer_tel[-1].snr_x_db if layer_tel else None,
                "final_layer_snr_dx_db": layer_tel[-1].snr_dx_db if layer_tel else None,
                "final_layer_dx_norm_ratio": layer_tel[-1].dx_norm_ratio if layer_tel else None,
                "mean_attn_kl": round(
                    sum(t.attn_kl_mean for t in layer_tel) / max(len(layer_tel), 1), 6
                ),
                "max_attn_kl": round(max((t.attn_kl_mean for t in layer_tel), default=0.0), 6),
            },
            "layers": [t.to_dict() for t in layer_tel],
            "wall_s": wall_s,
            "peak_vram_mib": peak_vram,
        }
        _atomic_write_json(out_path, record)

        print(
            f"    -> WT2={record['metrics']['wt2_ppl']} | C4={record['metrics']['c4_ppl']} | "
            f"SNR(dxL)={record['metrics']['final_layer_snr_dx_db']} dB | "
            f"bpd_eff={bitrate.bpd_eff} | {wall_s}s",
            flush=True,
        )

        for h in active_hooks:
            h.remove()
        del work_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del base_model, master_cpu_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Live 1B-3B Lattice Scout Runner")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--tiers", type=str, default="0,1,2,3", help="Comma-separated tier numbers (0-4)")
    parser.add_argument("--runs", type=str, default="", help="Optional comma-separated run_id filter")
    parser.add_argument("--fast-scout", action="store_true", help="Faster C4/zero-shot slice for rapid sweep")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tiers = {int(x.strip()) for x in args.tiers.split(",") if x.strip()}
    only_runs = {x.strip() for x in args.runs.split(",") if x.strip()} if args.runs.strip() else None
    run_scout_for_model(
        model_id=args.model,
        tiers=tiers,
        only_runs=only_runs,
        fast_scout=args.fast_scout,
        device=args.device,
    )


if __name__ == "__main__":
    main()
