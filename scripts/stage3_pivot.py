"""Stage 3 Sealed-Holdout Breakthrough Pivot Runner (Levers 3A, 3B, 3C, 3D, 3E + Unified Stack).

All calibration/optimization runs strictly on frozen disjoint `cal_tokens` (`C4-train` / `FineWeb-Edu`),
with WikiText-2 test, C4 validation, S=4096, and zero-shot benchmarks verified against
`results/.holdout_manifest.json` and paired McNemar p-values against FP16 reference.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from typing import Any

import torch
import torch.nn as nn

from lattice_llm.calibration import (
    FrozenCodeGroupScaleLinear,
    allocate_lever3c_mixed_stages,
    calibrate_lever3b_e2e_scales,
    collect_layer_hessians,
    extract_lever3e_channel_int8_outliers,
    precompute_teacher_log_probs,
)
from lattice_llm.eval_harness import (
    SEED,
    build_or_load_frozen_splits,
    evaluate_perplexity,
    load_zero_shot_items,
    run_zero_shot_suite,
    set_deterministic_env,
)
from lattice_llm.kv_histogram import make_kv_config
from lattice_llm.lm_head_mips import SphereScanMIPSHead
from lattice_llm.qat_trainer import QATConfig, run_lever3d_qat
from lattice_llm.quantizers import quantize_linear_weight
from lattice_llm.rotations import fold_quarot_rotations, kronecker_hadamard_last
from lattice_llm.telemetry import (
    capture_reference_trajectory,
    collect_quantized_telemetry,
    compute_bitrate_accounting,
    get_decoder_layers,
)
from scripts.stage1_scout import (
    CACHE_ROOT,
    RESULTS_ROOT,
    _atomic_write_json,
    _fast_kronecker_hadamard_fwd,
    _git_sha_short,
    _OnlineQuantLinearWrapper,
    _resolve_model_path,
    _to_quantizer_spec,
)

PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

QUALITATIVE_PROMPTS = [
    "Explain in one concise paragraph why orthogonal Hadamard rotations eliminate activation outliers before low-bit quantization:",
    "The fundamental theorem of calculus establishes a direct relationship between",
    "In computer architecture, CPU L3 cache bandwidth differs from main DDR5 memory bandwidth because",
]


@torch.no_grad()
def _generate_qualitative_samples(
    model: nn.Module,
    tokenizer: Any,
    device: str = "cuda",
    max_new_tokens: int = 64,
) -> list[dict[str, str]]:
    """Deterministic greedy text generation samples to verify qualitative coherence."""
    out_samples: list[dict[str, str]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for prompt in QUALITATIVE_PROMPTS:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        gen_fn: Any = getattr(model, "generate")
        gen = gen_fn(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos_id if eos_id is not None else 0,
        )
        completion = tokenizer.decode(gen[0, ids.shape[1] :], skip_special_tokens=True)
        out_samples.append({"prompt": prompt, "completion": completion.strip()})
    return out_samples


def _make_down_rot_fn(signs_mlp: torch.Tensor) -> Any:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        return _fast_kronecker_hadamard_fwd(x, signs_mlp)

    return _rot


def _quantize_model_ldlq_to_frozen_wrappers(
    q_mod: nn.Module,
    hessians: dict[str, Any],
    spec_per_key: dict[str, dict[str, Any]],
    signs_mlp: torch.Tensor,
    device: str = "cuda",
    outlier_frac: float = 0.0,
    act_spec: dict[str, Any] | None = None,
    use_qa_wiener: bool = False,
) -> list[tuple[Any, str, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]]:
    """Quantize all decoder projections via exact Block-Cholesky LDLQ and install zero-spill
    `FrozenCodeGroupScaleLinear` wrappers for E2E KL scale calibration.

    Returns list of (container, proj_name, outlier_slab) for post-calibration restoration.
    """
    outlier_records: list[tuple[Any, str, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]] = []
    with torch.no_grad():
        for l_idx, layer in enumerate(get_decoder_layers(q_mod)):
            for cname in ("self_attn", "mlp"):
                cont = getattr(layer, cname, None)
                if cont is None:
                    continue
                for pname in PROJS:
                    lin = getattr(cont, pname, None)
                    if not isinstance(lin, nn.Linear):
                        continue
                    key = f"layers.{l_idx}.{pname}"
                    w_spec = dict(spec_per_key[key])
                    w_fp = lin.weight.detach().to(device=device, dtype=torch.float32)

                    slab_info = None
                    if outlier_frac > 0.0:
                        act_rms = torch.sqrt(torch.diag(hessians[key].H).clamp_min(1e-8))
                        w_fp, out_idx, slab_q, col_sc, _ = extract_lever3e_channel_int8_outliers(
                            w_fp, act_rms, outlier_frac=outlier_frac
                        )
                        slab_info = (out_idx, slab_q, col_sc)
                        w_spec["outlier_frac"] = 0.0

                    h_stat = hessians[key]
                    h_gpu = h_stat.H.to(device=device)
                    j_gpu = (
                        h_stat.J.to(device=device)
                        if (use_qa_wiener and h_stat.J is not None)
                        else None
                    )
                    w_q, qw = quantize_linear_weight(w_fp, w_spec, H=h_gpu, J=j_gpu)

                    # Factor exact normalized discrete-code weight W_norm = W_q / scales (0 int64 autograd!)
                    m_dim, k_dim = w_q.shape
                    sc = qw.scales.to(device=device, dtype=torch.float32)
                    if qw.scale_granularity == "group128" and sc.ndim == 2 and sc.shape[1] > 1:
                        n_grp = k_dim // 128
                        sc_safe = sc.abs().clamp_min(1e-8) * torch.where(sc >= 0, 1.0, -1.0)
                        w_norm = (w_q.to(torch.float32).reshape(m_dim, n_grp, 128) / sc_safe.unsqueeze(-1)).reshape(
                            m_dim, k_dim
                        )
                        gs = 128
                    else:
                        sc_safe = sc.abs().clamp_min(1e-8) * torch.where(sc >= 0, 1.0, -1.0)
                        w_norm = w_q.to(torch.float32) / sc_safe
                        gs = 0

                    rot_fn = _make_down_rot_fn(signs_mlp) if pname == "down_proj" else None
                    if slab_info is not None:
                        out_idx, slab_q, col_sc = slab_info
                        w_fixed = torch.zeros_like(w_norm)
                        w_fixed[:, out_idx] = slab_q.to(torch.float32) * col_sc.unsqueeze(0)
                        w_norm[:, out_idx] = 0.0
                        wrapper = FrozenCodeGroupScaleLinear(
                            w_norm, sc, group_size=gs, bias=lin.bias, online_rot_fn=rot_fn, w_fixed=w_fixed
                        )
                        setattr(cont, pname, wrapper)
                        outlier_records.append((cont, pname, (out_idx, slab_q, col_sc)))
                    else:
                        wrapper = FrozenCodeGroupScaleLinear(
                            w_norm, sc, group_size=gs, bias=lin.bias, online_rot_fn=rot_fn
                        )
                        setattr(cont, pname, wrapper)
                        outlier_records.append((cont, pname, None))
    return outlier_records


def _restore_outlier_and_act_wrappers(
    q_mod: nn.Module,
    outlier_records: list[tuple[Any, str, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]],
    signs_mlp: torch.Tensor,
    act_spec: dict[str, Any] | None = None,
) -> None:
    """After `calibrate_lever3b_e2e_scales` bakes FP8 group scales back into nn.Linear, attach any
    exact channel-INT8 outlier slabs and/or online activation quantizers cleanly.
    """
    with torch.no_grad():
        for cont, pname, slab in outlier_records:
            lin = getattr(cont, pname, None)
            if not isinstance(lin, nn.Linear):
                continue
            if slab is not None:
                # effective_weight(include_fixed=True) already baked exact INT8 slab into lin.weight;
                # zeroing it out only when separating via wrapper avoids double-counting!
                out_idx, _, _ = slab
                lin.weight.data[:, out_idx] = 0.0
            if slab is not None or act_spec is not None:
                # Remove pre-hook if calibrate_lever3b attached one (wrapper runs online_fwht_signs directly!)
                lin._forward_pre_hooks.clear()
                down_signs = signs_mlp if pname == "down_proj" else None
                wrapped = _OnlineQuantLinearWrapper(
                    lin.weight.detach(),
                    lin.bias.detach() if lin.bias is not None else None,
                    act_spec=act_spec,
                    online_fwht_signs=down_signs,
                    outlier_slab=slab,
                )
                setattr(cont, pname, wrapped)


def run_stage3_pivot(
    model_id: str,
    levers: list[str],
    fast_scout: bool = False,
    force: bool = False,
    save_qualitative: bool = False,
    only_specs: set[str] | None = None,
    device: str = "cuda",
) -> None:
    """Run Stage-3 sealed-holdout breakthrough levers and emit lattice_llm_scout_v1 JSONs."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_deterministic_env(SEED, strict_ref=True)
    model_slug = model_id.replace("/", "__")
    out_dir = RESULTS_ROOT / "stage3" / model_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = RESULTS_ROOT / "stage1" / model_slug

    snap_path, model_rev = _resolve_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(snap_path, use_fast=True)
    ref_model = AutoModelForCausalLM.from_pretrained(snap_path, dtype=torch.bfloat16)
    ref_model.eval()
    ref_model.to(device)

    cfg = ref_model.config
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
    probe_gpu = splits.probe_tokens[:4, :256].to(device)
    ref_traj = capture_reference_trajectory(ref_model, probe_gpu, capture_attn_probs=True)

    # Save FP16 qualitative baseline samples if requested
    qual_path = RESULTS_ROOT / "stage2" / "qualitative_samples.json"
    qual_data: dict[str, Any] = {}
    if qual_path.exists():
        try:
            qual_data = json.loads(qual_path.read_text(encoding="utf-8"))
        except Exception:
            qual_data = {}
    if save_qualitative:
        qual_data.setdefault(model_slug, {})
        if "t0_fp16_ref" not in qual_data[model_slug]:
            qual_data[model_slug]["t0_fp16_ref"] = _generate_qualitative_samples(ref_model, tokenizer, device=device)
            _atomic_write_json(qual_path, qual_data)

    zs_limit = 300 if fast_scout else 1000
    task_items = {
        "lambada": load_zero_shot_items("lambada", max_items=zs_limit, seed=SEED),
        "piqa": load_zero_shot_items("piqa", max_items=zs_limit if fast_scout else None, seed=SEED),
        "arc_easy": load_zero_shot_items("arc_easy", max_items=zs_limit if fast_scout else None, seed=SEED),
        "hellaswag": load_zero_shot_items("hellaswag", max_items=zs_limit, seed=SEED),
    }

    ref_zs_flags: dict[str, list[bool]] | None = None
    ref_flags_p = s1_dir / "_ref_zs_flags.json"
    if ref_flags_p.exists():
        raw_fl = json.loads(ref_flags_p.read_text(encoding="utf-8"))
        ref_zs_flags = {str(k): [bool(x) for x in v] for k, v in raw_fl.items()}
        # Ensure length matches zs_limit
        if any(len(ref_zs_flags.get(t, [])) != len(task_items[t]) for t in task_items):
            ref_zs_flags = None

    # Pre-compute teacher log-probs on CPU for large models (>=2.2B) or when 3D QAT is requested (zero WDDM spill!)
    n_total_params = sum(p.numel() for p in ref_model.parameters())
    teacher_cache: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
    if n_total_params > 2_200_000_000 or ("3d" in levers):
        print(f"[stage3] Pre-computing FP16 teacher log-probs on CPU for zero-spill E2E/QAT ({model_id})...", flush=True)
        teacher_cache = precompute_teacher_log_probs(
            ref_model, splits.cal_tokens, seq_len=256, n_chunks=64, device=device
        )

    # Load or build cached QuaRot-folded CPU model
    ref_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    folded_cache_path = CACHE_ROOT / "folded" / f"{model_slug}_quarot_s{SEED}.pt"
    folded_cache_path.parent.mkdir(parents=True, exist_ok=True)
    folded_base_cpu = copy.deepcopy(ref_model)
    if folded_cache_path.exists():
        blob_f = torch.load(folded_cache_path, map_location="cpu", weights_only=False)
        if hasattr(folded_base_cpu, "lm_head") and hasattr(folded_base_cpu, "model"):
            emb = getattr(getattr(folded_base_cpu, "model"), "embed_tokens")
            lmh = getattr(folded_base_cpu, "lm_head")
            if lmh.weight.data_ptr() == emb.weight.data_ptr():
                lmh.weight = nn.Parameter(lmh.weight.detach().clone())
        folded_base_cpu.load_state_dict(blob_f["state_dict"], strict=True)
        fold_info = blob_f["info"]
    else:
        fold_info = fold_quarot_rotations(folded_base_cpu, seed=SEED, register_hooks=False)
        save_info = {k: v for k, v in fold_info.items() if k not in ("hooks", "remove_hooks")}
        torch.save({"state_dict": folded_base_cpu.state_dict(), "info": save_info}, folded_cache_path)

    signs_r1 = fold_info.get("signs_r1")
    signs_mlp_raw = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp_raw, torch.Tensor), "fold_info missing signs_mlp tensor"
    signs_mlp: torch.Tensor = signs_mlp_raw

    def _inv_r1(t: torch.Tensor) -> torch.Tensor:
        s = signs_r1.to(device=t.device, dtype=torch.float32) if signs_r1 is not None else None
        res_t: torch.Tensor = kronecker_hadamard_last(t.to(torch.float32), s, inverse=True)
        return res_t

    # Load or collect cached disjoint Hessians (64x2048 for <=2B, 32x2048 for 3B+ to keep RAM/time crisp!)
    h_n_seqs = 32 if d_ff >= 11008 else 64
    h_bsz = 1 if d_ff >= 11008 else 2
    h_cache_path = CACHE_ROOT / "hessians" / f"{model_slug}_had_{h_n_seqs}x2048_s{SEED}.pt"
    if h_cache_path.exists():
        print(f"[stage3] Loading cached {h_n_seqs}x2048 Hessians from {h_cache_path}...", flush=True)
        hessians = collect_layer_hessians(
            folded_base_cpu, splits.cal_tokens, device=device, n_seqs=h_n_seqs, seq_slice=2048, cache_path=h_cache_path
        )
    else:
        print(f"[stage3] Collecting {h_n_seqs}x2048 disjoint Hessians for {model_id}...", flush=True)
        folded_ref = copy.deepcopy(folded_base_cpu).to(device)
        for lyr in get_decoder_layers(folded_ref):
            dp = getattr(getattr(lyr, "mlp"), "down_proj")
            dp.register_forward_pre_hook(
                lambda _m, inp, sm=signs_mlp: (_fast_kronecker_hadamard_fwd(inp[0], sm), *inp[1:])
            )
        hessians = collect_layer_hessians(
            folded_ref,
            splits.cal_tokens,
            device=device,
            n_seqs=h_n_seqs,
            seq_slice=2048,
            batch_size=h_bsz,
            cache_path=h_cache_path,
        )
        del folded_ref
        gc.collect()
        torch.cuda.empty_cache()

    def _eval_and_save(
        run_id: str,
        desc: str,
        model_q: nn.Module,
        bpd_code: float,
        extra_info: dict[str, Any],
        t_start: float,
        outlier_mode: str = "none",
        outlier_frac: float = 0.0,
        kv_preset: str = "fp16",
        run_s4096: bool = False,
        gen_qual: bool = False,
    ) -> None:
        kv_cfg = make_kv_config(kv_preset, pre_rotated_v=True, lut_bits=7)
        layer_tel, logit_div = collect_quantized_telemetry(
            model_q, probe_gpu, ref_traj, kv_cfg=kv_cfg, residual_inverse_fn=_inv_r1
        )
        wt2_lim = 32 if (fast_scout and kv_preset != "fp16") else None
        c4_lim = 16 if (fast_scout and kv_preset != "fp16") else (64 if fast_scout else None)
        s4096_lim = 8 if fast_scout else None
        wt2_ppl = evaluate_perplexity(
            model_q,
            splits.wt2_tokens,
            device=device,
            kv_cfg=kv_cfg,
            max_blocks=wt2_lim,
            batch_size=2 if kv_preset == "fp16" else 1,
        )
        c4_ppl = evaluate_perplexity(
            model_q,
            splits.c4_val_tokens,
            device=device,
            kv_cfg=kv_cfg,
            max_blocks=c4_lim,
            batch_size=2 if kv_preset == "fp16" else 1,
        )
        s4096_ppl = (
            evaluate_perplexity(
                model_q, splits.s4096_tokens, device=device, kv_cfg=kv_cfg, max_blocks=s4096_lim
            )
            if run_s4096
            else None
        )
        zs_out: dict[str, Any] = {}
        if math.isfinite(wt2_ppl) and wt2_ppl < 500.0:
            zs_res, _ = run_zero_shot_suite(
                model_q, tokenizer, task_items, device=device, kv_cfg=kv_cfg, ref_flags=ref_zs_flags
            )
            zs_out = {k: v.to_dict() for k, v in zs_res.items()}

        lm_head_mib = None
        lm_head_stats = None
        if isinstance(getattr(model_q, "lm_head", None), SphereScanMIPSHead):
            st = getattr(model_q, "lm_head").stats()
            lm_head_mib = st.effective_mib_per_tok
            lm_head_stats = st.__dict__

        br = compute_bitrate_accounting(
            ref_model,
            bpd_code=bpd_code,
            scale_granularity="group128_fp8",
            outlier_mode=outlier_mode,
            outlier_frac=outlier_frac,
            lm_head_mib=lm_head_mib,
            kv_4k_mib=kv_cfg.kv_mib_at_seq(4096, n_layers, n_kv_heads, head_dim),
        )

        if gen_qual and save_qualitative and kv_preset == "fp16":
            qual_data.setdefault(model_slug, {})
            qual_data[model_slug][run_id] = _generate_qualitative_samples(model_q, tokenizer, device=device)
            _atomic_write_json(qual_path, qual_data)

        payload = {
            "schema_version": "lattice_llm_scout_v1",
            "run_id": run_id,
            "tier": 3,
            "track": "stage3_pivot",
            "description": desc,
            "env": {
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "torch": torch.__version__,
                "python": sys.version.split()[0],
                "git_sha": _git_sha_short(),
                "seed": SEED,
                "fast_scout": fast_scout,
            },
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
            "config": extra_info,
            "bitrate": br.to_dict(),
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
                "mean_attn_kl": round(sum(t.attn_kl_mean for t in layer_tel) / max(len(layer_tel), 1), 6),
                "max_attn_kl": round(max((t.attn_kl_mean for t in layer_tel), default=0.0), 6),
            },
            "layers": [t.to_dict() for t in layer_tel],
            "wall_s": round(time.perf_counter() - t_start, 2),
        }
        _atomic_write_json(out_dir / f"{run_id}.json", payload)
        zs_avg = (
            round(sum(v["accuracy"] for v in zs_out.values()) / max(len(zs_out), 1) * 100.0, 2)
            if zs_out
            else None
        )
        print(
            f"[stage3] {run_id}: WT2={payload['metrics']['wt2_ppl']} | C4={payload['metrics']['c4_ppl']} | "
            f"ZS={zs_avg}% | SNR(dxL)={payload['metrics']['final_layer_snr_dx_db']}dB | "
            f"bpd_eff={br.bpd_eff} | {payload['wall_s']}s",
            flush=True,
        )

    e2e_steps = 240 if fast_scout else 360

    # ---- LEVER 3A + 3B: Exact Block-Cholesky LDLQ + Zero-Spill E2E Group-Scale/Norm KL Calibration ----
    if "3a_3b" in levers:
        specs_3ab = [
            ("s3_3ab_ms8d_2.0b_ldlq_e2e", "8D-MultiShell-128", 2.0, 2, (1.0, 0.62), True),
            ("s3_3ab_gvq4d_2.0b_ldlq_e2e", "4D-GaussVQ-128", 2.0, 1, (1.0,), True),
            ("s3_3ab_k4_2.0b_ldlq_e2e", "k4", 2.0, 4, (1.0, 0.75, 0.5625, 0.421875), False),
            ("s3_3ab_dual_2x8d64_1.75b_ldlq_e2e", "Dual-2x8D-64", 1.75, 2, (1.0, 0.577), False),
            ("s3_3ab_k4_1.5b_ldlq_e2e", "k4", 1.5, 3, (1.0, 0.75, 0.5625), True),
            ("s3_3ab_nested_e8qfs_c4_1.5b_ldlq_e2e", "Nested-E8Q-FS-C4", 1.5, 2, (1.0, 0.56), False),
        ]
        for tag, cb_name, bpd_val, k_st, gammas, do_qual in specs_3ab:
            if only_specs is not None and tag not in only_specs:
                continue
            if (out_dir / f"{tag}.json").exists() and not force:
                print(f"[stage3] SKIP existing {tag}", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"[stage3] RUN {tag}: LDLQ + {e2e_steps}-step E2E FP8-group-scale KL calibration...", flush=True)
            q_mod = copy.deepcopy(folded_base_cpu).to(device)
            w_spec = _to_quantizer_spec(
                codebook=cb_name,
                bpd_code=bpd_val,
                k_stages=k_st,
                gammas=gammas,
                scale_granularity="group128_fp8",
                rescaling="none",
            )
            w_spec["beam"] = 2 if k_st > 1 else 1
            w_spec["cd_iters"] = 1 if k_st > 1 else 0
            w_spec["damp"] = 0.02
            spec_map = {f"layers.{li}.{p}": w_spec for li in range(n_layers) for p in PROJS}
            out_recs = _quantize_model_ldlq_to_frozen_wrappers(q_mod, hessians, spec_map, signs_mlp, device=device)
            if teacher_cache is None:
                ref_model.to(device)
            cal_info = calibrate_lever3b_e2e_scales(
                ref_model,
                q_mod,
                splits.cal_tokens,
                device=device,
                steps=e2e_steps,
                seq_len=512 if teacher_cache is None else 256,
                teacher_cache=teacher_cache,
            )
            if teacher_cache is None:
                ref_model.to("cpu")
            torch.cuda.empty_cache()
            _restore_outlier_and_act_wrappers(q_mod, out_recs, signs_mlp)
            _eval_and_save(
                tag,
                f"Stage 3 Levers 3A (Block-Cholesky LDLQ) + 3B (E2E FP8 group-scale KL) on {cb_name} {bpd_val}b",
                q_mod,
                bpd_val,
                {"lever": "3A+3B", "w_codebook": cb_name, "bpd_code": bpd_val, "cal_info": cal_info},
                t0,
                gen_qual=do_qual,
            )
            del q_mod
            gc.collect()
            torch.cuda.empty_cache()

    # ---- LEVER 3C: Mixed-Stage K(4) Sensitivity Allocation (~1.35b code) + LDLQ + E2E KL ----
    if "3c" in levers:
        tag = "s3_3c_k4_mixed_stage_ldlq_e2e"
        if not ((out_dir / f"{tag}.json").exists() and not force):
            t0 = time.perf_counter()
            print(f"[stage3] RUN {tag}: Sensitivity-allocated mixed-stage K(4) + LDLQ + E2E KL...", flush=True)
            q_mod = copy.deepcopy(folded_base_cpu).to(device)
            # Protect Layer 0, L-2 (massive-activation cliff!), L-1 at k=4 (2.0b); down_proj/v_proj/up_proj at k=3 (1.5b); bulk at k=2 (1.0b)
            sens_map = {n_layers - 2: 10.0, 1: 5.0, 14: 4.0, 15: 4.0}
            sched = allocate_lever3c_mixed_stages(
                n_layers, layer_sensitivity=sens_map, interior_stages=2, sensitive_stages=3, edge_stages=4
            )
            for p_name in PROJS:
                sched[f"layers.{n_layers - 2}.{p_name}"] = 4
            gamma_map = {
                2: (1.0, 0.75),
                3: (1.0, 0.75, 0.5625),
                4: (1.0, 0.75, 0.5625, 0.421875),
            }
            spec_map: dict[str, dict[str, Any]] = {}
            tot_p, tot_b = 0, 0.0
            for l_i, layer in enumerate(get_decoder_layers(q_mod)):
                for cname in ("self_attn", "mlp"):
                    cont = getattr(layer, cname, None)
                    if cont is None:
                        continue
                    for pname in PROJS:
                        lin = getattr(cont, pname, None)
                        if not isinstance(lin, nn.Linear):
                            continue
                        key = f"layers.{l_i}.{pname}"
                        ks = sched[key]
                        ws = _to_quantizer_spec(
                            codebook="k4",
                            bpd_code=0.5 * ks,
                            k_stages=ks,
                            gammas=gamma_map[ks],
                            scale_granularity="group128_fp8",
                            rescaling="none",
                        )
                        ws["beam"] = 2
                        ws["cd_iters"] = 1
                        ws["damp"] = 0.02
                        spec_map[key] = ws
                        n_p = int(lin.weight.numel())
                        tot_p += n_p
                        tot_b += n_p * (0.5 * ks)
            avg_bpd = round(tot_b / max(tot_p, 1), 4)
            out_recs = _quantize_model_ldlq_to_frozen_wrappers(q_mod, hessians, spec_map, signs_mlp, device=device)
            ref_model.to(device)
            cal_info = calibrate_lever3b_e2e_scales(
                ref_model, q_mod, splits.cal_tokens, device=device, steps=e2e_steps, seq_len=512
            )
            ref_model.to("cpu")
            torch.cuda.empty_cache()
            _restore_outlier_and_act_wrappers(q_mod, out_recs, signs_mlp)
            _eval_and_save(
                tag,
                f"Stage 3 Lever 3C mixed-stage K(4) ({avg_bpd:.3f}b code) + LDLQ + E2E KL",
                q_mod,
                avg_bpd,
                {"lever": "3C+3A+3B", "avg_bpd_code": avg_bpd, "cal_info": cal_info},
                t0,
            )
            del q_mod
            gc.collect()
            torch.cuda.empty_cache()

    # ---- LEVER 3E: 0.5% Channel-INT8 Outlier Guard (+0.04 bpd, meta=0.1025 <= 0.16 G5 PASS!) ----
    if "3e" in levers:
        for tag, cb_name, bpd_val, k_st, gammas in [
            ("s3_3e_k4_1.5b_ch_int8_05pct_ldlq_e2e", "k4", 1.5, 3, (1.0, 0.75, 0.5625)),
            ("s3_3e_ms8d_2.0b_ch_int8_05pct_ldlq_e2e", "8D-MultiShell-128", 2.0, 2, (1.0, 0.62)),
        ]:
            if (out_dir / f"{tag}.json").exists() and not force:
                print(f"[stage3] SKIP existing {tag}", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"[stage3] RUN {tag}: 0.5% Channel-INT8 outlier guard + LDLQ + E2E KL...", flush=True)
            q_mod = copy.deepcopy(folded_base_cpu).to(device)
            w_spec = _to_quantizer_spec(
                codebook=cb_name,
                bpd_code=bpd_val,
                k_stages=k_st,
                gammas=gammas,
                scale_granularity="group128_fp8",
                rescaling="none",
            )
            w_spec["beam"] = 2
            w_spec["cd_iters"] = 1
            w_spec["damp"] = 0.02
            spec_map = {f"layers.{li}.{p}": w_spec for li in range(n_layers) for p in PROJS}
            out_recs = _quantize_model_ldlq_to_frozen_wrappers(
                q_mod, hessians, spec_map, signs_mlp, device=device, outlier_frac=0.005
            )
            ref_model.to(device)
            cal_info = calibrate_lever3b_e2e_scales(
                ref_model, q_mod, splits.cal_tokens, device=device, steps=e2e_steps, seq_len=512
            )
            ref_model.to("cpu")
            torch.cuda.empty_cache()
            _restore_outlier_and_act_wrappers(q_mod, out_recs, signs_mlp)
            _eval_and_save(
                tag,
                f"Stage 3 Lever 3E 0.5% channel-INT8 outlier guard + LDLQ + E2E KL on {cb_name} {bpd_val}b",
                q_mod,
                bpd_val,
                {"lever": "3E+3A+3B", "w_codebook": cb_name, "outlier_frac": 0.005, "cal_info": cal_info},
                t0,
                outlier_mode="channel_int8",
                outlier_frac=0.005,
            )
            del q_mod
            gc.collect()
            torch.cuda.empty_cache()

    # ---- LEVER 3D: Lightweight Zero-Spill Lattice-Native STE-QAT + Teacher KL Distillation (1.5b & 1.0b K(4)) ----
    if "3d" in levers:
        for tag, bpd_val, k_st, gammas, qat_steps in [
            ("s3_3d_k4_1.5b_ste_qat", 1.5, 3, (1.0, 0.75, 0.5625), 120 if fast_scout else 180),
            ("s3_3d_k4_1.0b_ste_qat", 1.0, 2, (1.0, 0.75), 120 if fast_scout else 180),
        ]:
            if only_specs is not None and tag not in only_specs:
                continue
            if (out_dir / f"{tag}.json").exists() and not force:
                print(f"[stage3] SKIP existing {tag}", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"[stage3] RUN {tag}: {qat_steps}-step LDLQ-init STE-QAT + FP16 KL distillation...", flush=True)
            q_mod = copy.deepcopy(folded_base_cpu).to(device)
            for lyr in get_decoder_layers(q_mod):
                dp = getattr(getattr(lyr, "mlp"), "down_proj")
                dp.register_forward_pre_hook(
                    lambda _m, inp, sm=signs_mlp: (_fast_kronecker_hadamard_fwd(inp[0], sm), *inp[1:])
                )
            w_spec = _to_quantizer_spec(
                codebook="k4",
                bpd_code=bpd_val,
                k_stages=k_st,
                gammas=gammas,
                scale_granularity="group128_fp8",
                rescaling="none",
            )
            w_spec["beam"] = 2
            w_spec["cd_iters"] = 1
            w_spec["damp"] = 0.02
            qat_cfg = QATConfig(
                weight_spec=w_spec,
                steps=qat_steps,
                refresh_every=60 if fast_scout else 90,
                seq_len=256,
                grad_accum=2,
                lr_weights=2e-4,
                lr_scales=2e-3,
            )
            qat_stats = run_lever3d_qat(
                ref_model,
                q_mod,
                splits.cal_tokens,
                qat_cfg,
                device=device,
                hessians=hessians,
                teacher_cache=teacher_cache,
                down_proj_rot_fn=_make_down_rot_fn(signs_mlp),
            )
            torch.cuda.empty_cache()
            # Re-attach down_proj pre-hooks since unwrap_qat_to_linear replaced nn.Linear modules
            for lyr in get_decoder_layers(q_mod):
                dp = getattr(getattr(lyr, "mlp"), "down_proj")
                dp.register_forward_pre_hook(
                    lambda _m, inp, sm=signs_mlp: (_fast_kronecker_hadamard_fwd(inp[0], sm), *inp[1:])
                )
            _eval_and_save(
                tag,
                f"Stage 3 Lever 3D Lattice-Native STE-QAT + FP16 KL distillation on {bpd_val}b K(4)",
                q_mod,
                bpd_val,
                {"lever": "3D", "w_codebook": "k4", "bpd_code": bpd_val, "qat_stats": qat_stats},
                t0,
                gen_qual=(bpd_val == 1.5),
            )
            del q_mod
            gc.collect()
            torch.cuda.empty_cache()

    # ---- UNIFIED CHAMPION STACK: LDLQ+E2E W + Histogram KV + Exact-Basis OptLR32 1.0b K(4) MIPS lm_head ----
    if "unified" in levers:
        unified_specs = [
            ("s3_unified_ms8d_2.0b_ldlq_e2e_kv20_mips", "8D-MultiShell-128", 2.0, 2, (1.0, 0.62), "ms8d_2.0b"),
            ("s3_unified_ms8d_2.0b_ldlq_e2e_kv15_mips", "8D-MultiShell-128", 2.0, 2, (1.0, 0.62), "k4_1.5b"),
            ("s3_unified_k4_1.5b_ldlq_e2e_kv15_mips", "k4", 1.5, 3, (1.0, 0.75, 0.5625), "k4_1.5b"),
        ]
        for tag, cb_name, bpd_val, k_st, gammas, kv_pre in unified_specs:
            if only_specs is not None and tag not in only_specs:
                continue
            if (out_dir / f"{tag}.json").exists() and not force:
                print(f"[stage3] SKIP existing {tag}", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"[stage3] RUN {tag}: Full Unified Champion Stack (W + {kv_pre} Hist KV + OptLR32 MIPS)...", flush=True)
            q_mod = copy.deepcopy(folded_base_cpu).to(device)
            w_spec = _to_quantizer_spec(
                codebook=cb_name,
                bpd_code=bpd_val,
                k_stages=k_st,
                gammas=gammas,
                scale_granularity="group128_fp8",
                rescaling="none",
            )
            w_spec["beam"] = 2
            w_spec["cd_iters"] = 1
            w_spec["damp"] = 0.02
            spec_map = {f"layers.{li}.{p}": w_spec for li in range(n_layers) for p in PROJS}
            out_recs = _quantize_model_ldlq_to_frozen_wrappers(q_mod, hessians, spec_map, signs_mlp, device=device)
            if teacher_cache is None:
                ref_model.to(device)
            cal_info = calibrate_lever3b_e2e_scales(
                ref_model,
                q_mod,
                splits.cal_tokens,
                device=device,
                steps=e2e_steps,
                seq_len=512 if teacher_cache is None else 256,
                teacher_cache=teacher_cache,
            )
            if teacher_cache is None:
                ref_model.to("cpu")
            torch.cuda.empty_cache()
            _restore_outlier_and_act_wrappers(q_mod, out_recs, signs_mlp)

            # Capture exact post-fold, post-E2E hidden states entering q_mod.lm_head on disjoint cal_tokens!
            if hasattr(q_mod, "lm_head") and isinstance(getattr(q_mod, "lm_head"), nn.Linear):
                orig_lm = getattr(q_mod, "lm_head")
                q_inner = getattr(q_mod, "model", q_mod)
                q_norm = getattr(q_inner, "norm", None)
                cal_h_q_chunks: list[torch.Tensor] = []
                if q_norm is not None:
                    hq = q_norm.register_forward_hook(
                        lambda _m, _i, o: cal_h_q_chunks.append(o.detach().to("cpu", dtype=torch.float32).reshape(-1, d_model))
                    )
                    with torch.no_grad():
                        for ci in range(8):
                            _ = q_mod(input_ids=splits.cal_tokens[ci : ci + 1, :512].to(device), use_cache=False)
                    hq.remove()
                cal_h_exact = torch.cat(cal_h_q_chunks, dim=0).to(device) if cal_h_q_chunks else None
                mips_head = SphereScanMIPSHead(
                    orig_lm.weight.detach(),
                    bias=orig_lm.bias.detach() if orig_lm.bias is not None else None,
                    top_k=256,
                    mode="topk_score",
                    lut_bits=7,
                    pre_rotated=True,
                    center_mean=True,
                    codebook_kind="k4",
                    k_stages=2,
                    cal_h=cal_h_exact,
                    low_rank_r=32 if cal_h_exact is not None else 0,
                    use_diag_rms=cal_h_exact is not None,
                )
                setattr(q_mod, "lm_head", mips_head)

            _eval_and_save(
                tag,
                f"Full Unified Stack: {cb_name} {bpd_val}b LDLQ+E2E W + {kv_pre} Hist KV + OptLR32 1.0b MIPS lm_head (K=256)",
                q_mod,
                bpd_val,
                {
                    "lever": "Unified+3A+3B",
                    "w_codebook": cb_name,
                    "bpd_code": bpd_val,
                    "kv_preset": kv_pre,
                    "mips_lm_head_k": 256,
                    "cal_info": cal_info,
                },
                t0,
                kv_preset=kv_pre,
                run_s4096=True,
            )
            del q_mod
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Sealed-Holdout Pivot Runner")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--levers", type=str, default="3a_3b,3c,3e,3d,unified", help="Comma-separated levers")
    parser.add_argument("--fast-scout", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-qualitative", action="store_true")
    parser.add_argument("--specs", type=str, default="", help="Optional comma-separated run_id filter")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    levers = [x.strip() for x in args.levers.split(",") if x.strip()]
    only_specs = {x.strip() for x in args.specs.split(",") if x.strip()} if args.specs.strip() else None
    run_stage3_pivot(
        args.model,
        levers=levers,
        fast_scout=args.fast_scout,
        force=args.force,
        save_qualitative=args.save_qualitative,
        only_specs=only_specs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
