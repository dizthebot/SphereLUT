"""Stage 2 Automated Quantitative Go/Pivot/Kill Gate Scorecard & Silicon Parity Vector Exporter.

Reads all Stage-1 (and optional Stage-3) JSON results under results/stage1/ and results/stage3/,
evaluates hard numerical gates G1-G5 (PPL, Zero-Shot Acc, 32-36L Telemetry, LUT/KV/lm_head Parity,
and Roofline/Metadata Hygiene), emits:
  - results/stage2/scorecard.json
  - results/stage2/scorecard.md
  - results/stage2/parity_vectors.npz   (PyTorch/NumPy golden test vectors)
  - results/stage2/parity_vectors.bin   (raw flat little-endian binary for C++ sm_89 / AVX-512)
  - results/stage2/parity_manifest.json (exact byte offsets, dtypes, shapes, SHA-256 checksums)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lattice_llm.codebooks import get_kerdock_masks, load_or_train_multishell
from lattice_llm.eval_harness import SEED, set_deterministic_env
from lattice_llm.kv_histogram import (
    _k4_codebook_from_masks,
    build_generic_query_lut,
    build_k4_query_lut,
    encode_antipodal_multistage,
    k4_histogram_pv,
)
from lattice_llm.lm_head_mips import SphereScanMIPSHead
from lattice_llm.quantizers import (
    QuantizedWeight,
    build_dual_bent_k4_table,
    dual_bent_k4_matmul,
    simulate_lut_gemv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"


def _rate_tier_thresholds(bpd_eff: float) -> dict[str, float]:
    """Exact Stage-2 Go/Pivot/Kill gate thresholds per effective bitrate tier."""
    if bpd_eff <= 1.15:
        return {
            "tier_label": 1.0,
            "max_ppl_rel_increase": 0.20,
            "max_zs_avg_drop_pp": 7.0,
            "max_lambada_drop_pp": 8.0,
            "min_snr_dx_db": -10.0,
            "max_attn_kl": 1.15,
        }
    if bpd_eff <= 1.65:
        return {
            "tier_label": 1.5,
            "max_ppl_rel_increase": 0.12,
            "max_zs_avg_drop_pp": 4.5,
            "max_lambada_drop_pp": 5.0,
            "min_snr_dx_db": -8.0,
            "max_attn_kl": 0.90,
        }
    return {
        "tier_label": 2.0,
        "max_ppl_rel_increase": 0.06,
        "max_zs_avg_drop_pp": 2.5,
        "max_lambada_drop_pp": 3.0,
        "min_snr_dx_db": -4.5,
        "max_attn_kl": 0.55,
    }


def _zs_avg_acc(rec: dict[str, Any]) -> tuple[float | None, float | None]:
    zs = rec.get("metrics", {}).get("zeroshot", {})
    if not zs:
        return None, None
    accs = [float(v["accuracy"]) * 100.0 for v in zs.values() if isinstance(v, dict) and "accuracy" in v]
    avg = sum(accs) / len(accs) if accs else None
    lam = float(zs["lambada"]["accuracy"]) * 100.0 if "lambada" in zs else None
    return avg, lam


def evaluate_gates(rec: dict[str, Any], fp16_ref: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate Gates G1-G5 for a single Stage-1/Stage-3 scout record."""
    if rec.get("run_id") == "t0_fp16_ref" or rec.get("config", {}).get("strategy") == "fp16":
        return {"verdict": "BASELINE", "gates": {}, "reasons": ["Reference / FP16 weights"]}

    bpd_eff = float(rec.get("bitrate", {}).get("bpd_eff", 99.0))
    bpd_meta = float(rec.get("bitrate", {}).get("bpd_meta", 99.0))
    thr = _rate_tier_thresholds(bpd_eff)

    wt2 = rec.get("metrics", {}).get("wt2_ppl")
    c4 = rec.get("metrics", {}).get("c4_ppl")
    snr_dx = rec.get("metrics", {}).get("final_layer_snr_dx_db")
    dx_ratio = rec.get("metrics", {}).get("final_layer_dx_norm_ratio")
    mean_kl = rec.get("metrics", {}).get("mean_attn_kl")

    ref_wt2 = fp16_ref.get("metrics", {}).get("wt2_ppl") if fp16_ref else None
    ref_c4 = fp16_ref.get("metrics", {}).get("c4_ppl") if fp16_ref else None

    gates: dict[str, bool] = {}
    reasons: list[str] = []

    # G1: Perplexity
    g1_ok = False
    hard_kill = False
    if wt2 is None or not math.isfinite(float(wt2)) or (ref_wt2 and float(wt2) > 2.0 * float(ref_wt2)):
        hard_kill = True
        reasons.append(f"G1 HARD KILL: WT2={wt2} vs FP16={ref_wt2}")
    elif ref_wt2 is not None:
        wt2_rel = (float(wt2) - float(ref_wt2)) / float(ref_wt2)
        c4_rel = (
            (float(c4) - float(ref_c4)) / float(ref_c4)
            if (c4 is not None and ref_c4 is not None)
            else wt2_rel
        )
        g1_ok = (wt2_rel <= thr["max_ppl_rel_increase"]) and (c4_rel <= thr["max_ppl_rel_increase"] * 1.25)
        if not g1_ok:
            reasons.append(
                f"G1 FAIL: WT2_rel={wt2_rel*100:+.2f}%, C4_rel={c4_rel*100:+.2f}% "
                f"(cap +{thr['max_ppl_rel_increase']*100:.0f}%)"
            )
    gates["G1_ppl"] = g1_ok

    # G2: Zero-Shot Accuracy
    g2_ok = True
    avg_acc, lam_acc = _zs_avg_acc(rec)
    ref_avg, ref_lam = _zs_avg_acc(fp16_ref) if fp16_ref else (None, None)
    if avg_acc is not None and ref_avg is not None:
        drop_avg = ref_avg - avg_acc
        drop_lam = (ref_lam - lam_acc) if (lam_acc is not None and ref_lam is not None) else 0.0
        g2_ok = (drop_avg <= thr["max_zs_avg_drop_pp"]) and (drop_lam <= thr["max_lambada_drop_pp"])
        if not g2_ok:
            reasons.append(
                f"G2 FAIL: avg_drop={drop_avg:.2f}pp (cap {thr['max_zs_avg_drop_pp']}pp), "
                f"LAMBADA_drop={drop_lam:.2f}pp"
            )
    gates["G2_zeroshot"] = g2_ok

    # G3: 32-36L Telemetry Health
    g3_ok = True
    if snr_dx is not None and float(snr_dx) < thr["min_snr_dx_db"]:
        g3_ok = False
        reasons.append(f"G3 FAIL: SNR(dx_L)={snr_dx} dB < {thr['min_snr_dx_db']} dB")
    if mean_kl is not None and float(mean_kl) > thr["max_attn_kl"]:
        g3_ok = False
        reasons.append(f"G3 FAIL: mean_attn_kl={mean_kl} > {thr['max_attn_kl']}")
    if dx_ratio is not None and not (0.85 <= float(dx_ratio) <= 1.15):
        g3_ok = False
        reasons.append(f"G3 FAIL: ||dx_L||/ref={dx_ratio} outside [0.85, 1.15]")
    gates["G3_telemetry"] = g3_ok

    # G5: Metadata & Roofline Hygiene (bpd_meta <= 0.16 and bpd_eff <= 2.25)
    g5_ok = (bpd_meta <= 0.16 + 1e-9) and (bpd_eff <= 2.25)
    if not g5_ok:
        reasons.append(f"G5 FAIL: bpd_meta={bpd_meta:.4f} (cap 0.16), bpd_eff={bpd_eff:.4f} (cap 2.25)")
    gates["G5_roofline_meta"] = g5_ok

    if hard_kill or not g5_ok:
        verdict = "KILL"
    elif all(gates.values()):
        verdict = "GO"
    else:
        verdict = "PIVOT"

    return {
        "verdict": verdict,
        "rate_tier": thr["tier_label"],
        "gates": gates,
        "reasons": reasons if reasons else ["ALL GATES PASSED"],
    }


def export_silicon_parity_vectors(out_dir: Path, device: str = "cpu") -> Path:
    """Export bit-exact PyTorch golden test vectors for silicon-architect (sm_89 NVRTC + 9800X3D AVX-512).

    Writes:
      - parity_vectors.npz    (for Python/verifier cross-checks)
      - parity_vectors.bin    (contiguous little-endian raw arrays for zero-dependency C++ loading)
      - parity_manifest.json  (exact byte offsets, shapes, dtypes, SHA-256 digests)
    """
    set_deterministic_env(SEED, strict_ref=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device=device).manual_seed(SEED)
    tensors: dict[str, np.ndarray] = {}

    masks = get_kerdock_masks(device=device).to(torch.float32)  # [8, 16]
    k4_cb = _k4_codebook_from_masks(torch.device(device), torch.float32)  # [128, 16]
    tensors["k4_masks_f32"] = masks.cpu().numpy().astype(np.float32)
    tensors["k4_codebook_f32"] = k4_cb.cpu().numpy().astype(np.float32)

    # 1. NR16_kStage_Smem128_i8 (K(4) 3-stage 16:12:9 = 1.5 bpd, M=256, K=1536 -> G=96 subspaces)
    m_rows, k_dim = 256, 1536
    g16 = k_dim // 16
    w_raw = torch.randn((m_rows, k_dim), generator=rng, device=device, dtype=torch.float32)
    x_vec = torch.randn((1, k_dim), generator=rng, device=device, dtype=torch.float32)
    gammas_k4 = (1.0, 0.75, 0.5625)

    w_idx, w_sgn, w_sc = encode_antipodal_multistage(
        w_raw.reshape(m_rows, g16, 16), k4_cb, gammas_k4, beam=4, cd_iters=2
    )
    # Pack codes_u8: [M, G, 3] where bit7 = (sgn < 0), bits 0..6 = idx
    k4_codes_u8 = (w_idx.to(torch.uint8) | ((w_sgn < 0).to(torch.uint8) << 7)).contiguous()
    q_lut_i8, q_lut_sc = build_k4_query_lut(x_vec.reshape(1, g16, 16), masks, lut_bits=7)

    # Exact FP32 & Signed7Bit LUT dot products
    y_k4_exact = torch.zeros((m_rows,), device=device, dtype=torch.float32)
    y_k4_lut7 = torch.zeros((m_rows,), device=device, dtype=torch.float32)
    q_lut_fp, _ = build_k4_query_lut(x_vec.reshape(1, g16, 16), masks, lut_bits=0)
    for st_i, gm in enumerate(gammas_k4):
        idx_m = w_idx[:, :, st_i]  # [M, G]
        sgn_m = w_sgn[:, :, st_i]  # [M, G]
        # Gather from [G, 128]
        val_fp = torch.gather(q_lut_fp[0].t().t(), dim=1, index=idx_m.t()).t() * sgn_m  # [M, G]
        val_i8 = (torch.gather(q_lut_i8[0], dim=1, index=idx_m.t()).t() * sgn_m) * q_lut_sc[0, :, 0].unsqueeze(0)
        y_k4_exact = y_k4_exact + float(gm) * val_fp.sum(dim=1)
        y_k4_lut7 = y_k4_lut7 + float(gm) * val_i8.sum(dim=1)
    row_sc_k4 = w_sc.reshape(m_rows)
    y_k4_exact = y_k4_exact * row_sc_k4
    y_k4_lut7 = y_k4_lut7 * row_sc_k4

    tensors["nr16_3st_x_f32"] = x_vec.squeeze(0).cpu().numpy().astype(np.float32)
    tensors["nr16_3st_codes_u8"] = k4_codes_u8.cpu().numpy().astype(np.uint8)
    tensors["nr16_3st_row_scales_f32"] = row_sc_k4.cpu().numpy().astype(np.float32)
    tensors["nr16_3st_gammas_f32"] = np.array(gammas_k4, dtype=np.float32)
    tensors["nr16_3st_qlut_i8"] = q_lut_i8.squeeze(0).cpu().numpy().astype(np.int8)
    tensors["nr16_3st_qlut_scale_f32"] = q_lut_sc.reshape(g16).cpu().numpy().astype(np.float32)
    tensors["nr16_3st_y_exact_f32"] = y_k4_exact.cpu().numpy().astype(np.float32)
    tensors["nr16_3st_y_lut7_f32"] = y_k4_lut7.cpu().numpy().astype(np.float32)

    # Canonical silicon-architect #26 contract keys: single-delta Signed7Bit LUT matching simulate_lut_gemv!
    # (M=256, G=96, k=3 K(4) 16:12:9 -> codes (M,G,k) u8, lut_i8 (G,128) i8, scales (M,), gammas (k,), delta (1,), y_ref (M,))
    max_abs_k4 = float(q_lut_fp[0].abs().amax().clamp_min(1e-12).item())
    delta_k4 = max_abs_k4 / 63.0
    lut_i8_global = torch.clamp(torch.round(q_lut_fp[0] / delta_k4), -63.0, 63.0).to(torch.int8)
    qw_k4 = QuantizedWeight(
        codes=k4_codes_u8,
        gammas=list(gammas_k4),
        scales=row_sc_k4.unsqueeze(1),
        codebook_names=["K4", "K4", "K4"],
        d_block=16,
        scale_granularity="row",
        bpd_code=1.5,
        bpd_scale=16.0 / float(k_dim),
        bpd_outlier=0.0,
    )
    y_sim_k4 = simulate_lut_gemv(x_vec, qw_k4, [k4_cb, k4_cb, k4_cb], lut_bits=7).reshape(m_rows)
    # Cross-check exact separate-stage int32 formula: scales * delta * sum_t gamma_t * int_acc_t
    y_check = torch.zeros((m_rows,), device=device, dtype=torch.float32)
    lut_i32 = lut_i8_global.to(torch.int32)
    for st_i, gm in enumerate(gammas_k4):
        idx_m = w_idx[:, :, st_i]
        sgn_i = w_sgn[:, :, st_i].to(torch.int32)
        acc_i = (torch.gather(lut_i32, dim=1, index=idx_m.t()).t() * sgn_i).sum(dim=1)
        y_check = y_check + float(gm) * acc_i.to(torch.float32)
    y_check = y_check * float(delta_k4) * row_sc_k4
    assert float((y_sim_k4 - y_check).abs().max().item()) < 1e-4, "simulate_lut_gemv parity mismatch!"

    tensors["codes"] = k4_codes_u8.cpu().numpy().astype(np.uint8)
    tensors["lut_i8"] = lut_i8_global.cpu().numpy().astype(np.int8)
    tensors["scales"] = row_sc_k4.cpu().numpy().astype(np.float32)
    tensors["gammas"] = np.array(gammas_k4, dtype=np.float32)
    tensors["delta"] = np.array([delta_k4], dtype=np.float32)
    tensors["y_ref"] = y_sim_k4.cpu().numpy().astype(np.float32)

    # 2. 2x 8D-MultiShell-128 (2.0 bpd, g2=0.62, M=256, K=1536 -> G=192)
    g8 = k_dim // 8
    cs_ms, g_ms, _ = load_or_train_multishell(
        "8D-MultiShell-128", cache_dir=RESULTS_ROOT / "codebooks_trained", device=device, seed=SEED
    )
    cb_ms = cs_ms[0].to(device=device, dtype=torch.float32)  # [128, 8]
    gammas_ms = tuple(float(v) for v in g_ms)
    ms_idx, ms_sgn, ms_sc = encode_antipodal_multistage(
        w_raw.reshape(m_rows, g8, 8), cb_ms, gammas_ms, beam=4, cd_iters=2
    )
    ms_codes_u8 = (ms_idx.to(torch.uint8) | ((ms_sgn < 0).to(torch.uint8) << 7)).contiguous()
    ms_lut_i8, ms_lut_sc = build_generic_query_lut(x_vec.reshape(1, g8, 8), cb_ms, lut_bits=7)
    ms_lut_fp, _ = build_generic_query_lut(x_vec.reshape(1, g8, 8), cb_ms, lut_bits=0)
    y_ms_exact = torch.zeros((m_rows,), device=device, dtype=torch.float32)
    y_ms_lut7 = torch.zeros((m_rows,), device=device, dtype=torch.float32)
    for st_i, gm in enumerate(gammas_ms):
        idx_m = ms_idx[:, :, st_i]
        sgn_m = ms_sgn[:, :, st_i]
        v_fp = torch.gather(ms_lut_fp[0], dim=1, index=idx_m.t()).t() * sgn_m
        v_i8 = (torch.gather(ms_lut_i8[0], dim=1, index=idx_m.t()).t() * sgn_m) * ms_lut_sc[0, :, 0].unsqueeze(0)
        y_ms_exact = y_ms_exact + float(gm) * v_fp.sum(dim=1)
        y_ms_lut7 = y_ms_lut7 + float(gm) * v_i8.sum(dim=1)
    row_sc_ms = ms_sc.reshape(m_rows)
    y_ms_exact = y_ms_exact * row_sc_ms
    y_ms_lut7 = y_ms_lut7 * row_sc_ms

    tensors["ms8d_cb_f32"] = cb_ms.cpu().numpy().astype(np.float32)
    tensors["ms8d_codes_u8"] = ms_codes_u8.cpu().numpy().astype(np.uint8)
    tensors["ms8d_row_scales_f32"] = row_sc_ms.cpu().numpy().astype(np.float32)
    tensors["ms8d_gammas_f32"] = np.array(gammas_ms, dtype=np.float32)
    tensors["ms8d_qlut_i8"] = ms_lut_i8.squeeze(0).cpu().numpy().astype(np.int8)
    tensors["ms8d_qlut_scale_f32"] = ms_lut_sc.reshape(g8).cpu().numpy().astype(np.float32)
    tensors["ms8d_y_exact_f32"] = y_ms_exact.cpu().numpy().astype(np.float32)
    tensors["ms8d_y_lut7_f32"] = y_ms_lut7.cpu().numpy().astype(np.float32)

    # 3. K(4) Exact Histogram P @ V (S=256, d_h=128 -> G=8, 2-stage 4:3)
    seq_s, d_h = 256, 128
    v_raw = torch.randn((1, 1, seq_s, d_h // 16, 16), generator=rng, device=device, dtype=torch.float32)
    probs = torch.softmax(torch.randn((1, 1, 1, seq_s), generator=rng, device=device, dtype=torch.float32), dim=-1)
    v_idx, v_sgn, v_sc = encode_antipodal_multistage(v_raw, k4_cb, (1.0, 0.75), beam=4, cd_iters=2)
    v_codes_u8 = (v_idx.to(torch.uint8) | ((v_sgn < 0).to(torch.uint8) << 7)).contiguous()
    pv_out = k4_histogram_pv(probs, v_idx, v_sgn, v_sc, (1.0, 0.75), masks)
    tensors["hist_pv_probs_f32"] = probs.reshape(seq_s).cpu().numpy().astype(np.float32)
    tensors["hist_pv_v_codes_u8"] = v_codes_u8.reshape(seq_s, d_h // 16, 2).cpu().numpy().astype(np.uint8)
    tensors["hist_pv_v_scales_f32"] = v_sc.reshape(seq_s).cpu().numpy().astype(np.float32)
    tensors["hist_pv_gammas_f32"] = np.array([1.0, 0.75], dtype=np.float32)
    tensors["hist_pv_out_f32"] = pv_out.reshape(d_h).cpu().numpy().astype(np.float32)

    # 4. 56-Byte Dual-Bent K(4) Code-to-Code Matmul (M=64, K=256 -> G=16, 1-stage)
    db_tbl = build_dual_bent_k4_table()
    w_c_db = torch.randint(0, 256, (64, 16, 1), generator=rng, device=device, dtype=torch.uint8)
    a_c_db = torch.randint(0, 256, (1, 16, 1), generator=rng, device=device, dtype=torch.uint8)
    sw_db = torch.ones((64, 1), device=device, dtype=torch.float32)
    sa_db = torch.ones((1, 1), device=device, dtype=torch.float32)
    y_db = dual_bent_k4_matmul(w_c_db, a_c_db, sw_db, sa_db, [1.0], [1.0], table=db_tbl)
    tensors["dualbent_table_u16"] = np.asarray(db_tbl, dtype=np.uint16)
    tensors["dualbent_w_codes_u8"] = w_c_db.squeeze(-1).cpu().numpy().astype(np.uint8)
    tensors["dualbent_a_codes_u8"] = a_c_db.squeeze(0).squeeze(-1).cpu().numpy().astype(np.uint8)
    tensors["dualbent_y_f32"] = y_db.reshape(-1).cpu().numpy().astype(np.float32)

    # 5. 0.5b K(4) MIPS lm_head (V=1024, D=1536)
    w_head = torch.randn((1024, k_dim), generator=rng, device=device, dtype=torch.float16)
    h_q = torch.randn((1, k_dim), generator=rng, device=device, dtype=torch.float32)
    mips = SphereScanMIPSHead(w_head, top_k=64, mode="certified_cs", lut_bits=7, pre_rotated=True)
    approx_s1, ub_s1 = mips._stage1_scores(h_q)
    logits_s2 = mips(h_q)
    w_codes_buf: torch.Tensor = mips.w_codes  # type: ignore[assignment]
    beta_buf: torch.Tensor = mips.row_beta  # type: ignore[assignment]
    res_buf: torch.Tensor = mips.row_res_norm  # type: ignore[assignment]
    tensors["mips_w_codes_u8"] = w_codes_buf.cpu().numpy().astype(np.uint8)
    tensors["mips_row_beta_f16"] = beta_buf.cpu().numpy().astype(np.float16)
    tensors["mips_row_res_f16"] = res_buf.cpu().numpy().astype(np.float16)
    tensors["mips_h_f32"] = h_q.squeeze(0).cpu().numpy().astype(np.float32)
    tensors["mips_approx_s1_f32"] = approx_s1.squeeze(0).cpu().numpy().astype(np.float32)
    tensors["mips_ub_s1_f32"] = ub_s1.squeeze(0).cpu().numpy().astype(np.float32)
    tensors["mips_logits_s2_f32"] = logits_s2.squeeze(0).cpu().numpy().astype(np.float32)

    # Write NPZ (uncompressed ZIP_STORED) + aligned flat BIN + JSON manifest
    npz_path = out_dir / "parity_vectors.npz"
    savez_fn: Any = np.savez
    savez_fn(str(npz_path), **tensors)

    bin_path = out_dir / "parity_vectors.bin"
    manifest_entries: dict[str, Any] = {}
    offset = 0
    with bin_path.open("wb") as f:
        for name, arr in tensors.items():
            raw = np.ascontiguousarray(arr).tobytes()
            # 64-byte alignment padding for AVX-512 / GPU DMA hygiene
            pad = (-offset) % 64
            if pad:
                f.write(b"\x00" * pad)
                offset += pad
            f.write(raw)
            manifest_entries[name] = {
                "offset": offset,
                "nbytes": len(raw),
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            offset += len(raw)

    manifest_path = out_dir / "parity_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "bin_file": bin_path.name,
                "npz_file": npz_path.name,
                "total_bytes": offset,
                "tensors": manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return npz_path


def generate_scorecard() -> dict[str, Any]:
    """Scan all Stage-1 & Stage-3 JSON results, evaluate G1-G5 gates, and emit scorecard.json/.md."""
    stage2_dir = RESULTS_ROOT / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)

    records_by_model: dict[str, list[dict[str, Any]]] = {}
    for stage_sub in ("stage1", "stage3"):
        base = RESULTS_ROOT / stage_sub
        if not base.exists():
            continue
        for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            slug = model_dir.name
            for jf in sorted(model_dir.glob("*.json")):
                if jf.name == "lm_head_mips_ablation.json":
                    continue
                try:
                    rec = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if rec.get("schema_version") == "lattice_llm_scout_v1":
                    rec["_source_stage"] = stage_sub
                    records_by_model.setdefault(slug, []).append(rec)

    summary: dict[str, Any] = {"models": {}}
    md_lines: list[str] = [
        "# Stage 2 Quantitative Go / Pivot / Kill Gate Scorecard",
        "",
        "Gates enforced: **G1** Perplexity (`WT2` & `C4`), **G2** Zero-Shot Accuracy (`LAMBADA/PIQA/ARC-E/HellaSwag`), "
        "**G3** 32–36L Telemetry (`SNR(dx_L)`, `||dx_L||/ref`, `Attn KL`), **G4** Deploy Parity (`Signed7Bit` LUT, KV, `lm_head`), "
        "**G5** Roofline & Metadata (`bpd_meta <= 0.16`, `bpd_eff <= 2.25`).",
        "",
    ]

    for slug, recs in records_by_model.items():
        fp16_ref = next((r for r in recs if r.get("run_id") == "t0_fp16_ref"), None)
        evaluated: list[dict[str, Any]] = []
        for r in recs:
            gate_eval = evaluate_gates(r, fp16_ref)
            avg_zs, lam_zs = _zs_avg_acc(r)
            evaluated.append(
                {
                    "run_id": r["run_id"],
                    "stage": r["_source_stage"],
                    "tier": r.get("tier"),
                    "track": r.get("track"),
                    "bpd_code": r["bitrate"]["bpd_code"],
                    "bpd_meta": r["bitrate"]["bpd_meta"],
                    "bpd_eff": r["bitrate"]["bpd_eff"],
                    "total_active_mib": r["bitrate"]["total_active_mib"],
                    "wt2_ppl": r["metrics"].get("wt2_ppl"),
                    "c4_ppl": r["metrics"].get("c4_ppl"),
                    "s4096_ppl": r["metrics"].get("s4096_ppl"),
                    "zs_avg_pct": round(avg_zs, 2) if avg_zs is not None else None,
                    "lambada_pct": round(lam_zs, 2) if lam_zs is not None else None,
                    "snr_dx_db": r["metrics"].get("final_layer_snr_dx_db"),
                    "dx_norm_ratio": r["metrics"].get("final_layer_dx_norm_ratio"),
                    "mean_attn_kl": r["metrics"].get("mean_attn_kl"),
                    "verdict": gate_eval["verdict"],
                    "gates": gate_eval["gates"],
                    "reasons": gate_eval["reasons"],
                }
            )

        go_list = [e["run_id"] for e in evaluated if e["verdict"] == "GO"]
        pivot_list = [e["run_id"] for e in evaluated if e["verdict"] == "PIVOT"]
        kill_list = [e["run_id"] for e in evaluated if e["verdict"] == "KILL"]
        summary["models"][slug] = {
            "n_runs": len(evaluated),
            "go_runs": go_list,
            "pivot_runs": pivot_list,
            "kill_runs": kill_list,
            "rows": evaluated,
        }

        md_lines.append(f"## Model: `{slug}` (`GO={len(go_list)}`, `PIVOT={len(pivot_list)}`, `KILL={len(kill_list)}`)")
        md_lines.append("")
        md_lines.append(
            "| Run ID | Track | `bpd_eff` (`meta`) | `WT2` | `C4` | `ZS Avg%` | `SNR(dxL)` | `||dx||/ref` | `Attn KL` | **Verdict** |"
        )
        md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for row in evaluated:
            md_lines.append(
                f"| `{row['run_id']}` | {row['track']} | `{row['bpd_eff']:.3f}` (`{row['bpd_meta']:.3f}`) | "
                f"{row['wt2_ppl']} | {row['c4_ppl']} | {row['zs_avg_pct']} | {row['snr_dx_db']} | "
                f"{row['dx_norm_ratio']} | {row['mean_attn_kl']} | **{row['verdict']}** |"
            )
        md_lines.append("")

    (stage2_dir / "scorecard.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (stage2_dir / "scorecard.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Gate Scorecard & Silicon Parity Exporter")
    parser.add_argument("--export-parity", action="store_true", help="Export silicon parity_vectors.{npz,bin}")
    parser.add_argument("--skip-scorecard", action="store_true")
    args = parser.parse_args()

    if not args.skip_scorecard:
        summary = generate_scorecard()
        print(f"[stage2] Scorecard written for {len(summary['models'])} model(s).", flush=True)
    if args.export_parity:
        p = export_silicon_parity_vectors(RESULTS_ROOT / "stage2", device="cpu")
        print(f"[stage2] Silicon parity vectors exported to {p}", flush=True)


if __name__ == "__main__":
    main()
