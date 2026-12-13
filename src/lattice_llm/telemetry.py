"""Layer-by-layer SNR, attention Softmax KL, heavy-tail kurtosis, and honest bitrate telemetry.

Key anti-trap invariant (from math-theorist #9):
  Raw SNR(x_l) can be fooled by MMSE shrinkage collapsing residual branches toward x_0.
  This module ALWAYS logs BOTH SNR(x_l) AND SNR(Delta x_l = x_l - x_0) alongside
  branch norm ratio ||Delta x_l|| / ||Delta x_{l,ref}|| and per-layer Attention Softmax KL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.rotations import fwht_last, kronecker_hadamard_last


@dataclass
class BitrateAccounting:
    """Honest effective-bitrate & memory-footprint accounting (no hidden metadata)."""

    bpd_code: float
    bpd_scale: float
    bpd_outlier_val: float
    bpd_outlier_idx: float
    bpd_eff: float
    bpd_meta: float
    body_params: int
    body_mib: float
    lm_head_mib: float
    kv_4k_mib: float
    total_active_mib: float
    fits_9800x3d_l3_96mib: bool
    meta_budget_ok: bool  # True iff bpd_meta <= 0.16 (silicon-architect #11 G5 gate)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayerTelemetry:
    """Per-layer quantitative signal, attention, and heavy-tail diagnostics."""

    layer_idx: int
    snr_x_db: float
    snr_dx_db: float
    dx_norm_ratio: float
    attn_kl_mean: float = 0.0
    attn_kl_p95: float = 0.0
    attn_kl_max: float = 0.0
    sublayer_snr_db: dict[str, float] = field(default_factory=dict)
    kurtosis_pre_fwht: float = 0.0
    kurtosis_post_fwht: float = 0.0
    crest_pre_fwht: float = 0.0
    crest_post_fwht: float = 0.0
    outlier_05pct_energy_pre: float = 0.0
    outlier_1pct_energy_pre: float = 0.0
    outlier_1pct_energy_post: float = 0.0
    channel_var_cv_pre: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_snr_db(ref: torch.Tensor, approx: torch.Tensor, eps: float = 1e-12) -> float:
    """Exact signal-to-quantization-noise ratio in dB: 10 log10(||ref||^2 / ||ref - approx||^2)."""
    r = ref.detach().to(torch.float32)
    a = approx.detach().to(torch.float32)
    sig = float(torch.sum(r * r, dtype=torch.float64).item())
    err = float(torch.sum((r - a).pow(2), dtype=torch.float64).item())
    if sig <= eps:
        return 0.0
    if err <= eps * sig:
        return 120.0
    return float(10.0 * torch.log10(torch.tensor(sig / err)).item())


def compute_heavy_tail_stats(x: torch.Tensor) -> dict[str, float]:
    """Compute excess kurtosis, max/RMS crest factor, top-0.5%/1% energy share, and channel-var CV."""
    xf = x.detach().to(torch.float32)
    flat = xf.reshape(-1)
    mean = flat.mean()
    centered = flat - mean
    var = (centered * centered).mean().clamp_min(1e-12)
    kurt_excess = float(((centered**4).mean() / (var * var) - 3.0).item())
    rms = float(torch.sqrt((flat * flat).mean().clamp_min(1e-12)).item())
    crest = float((flat.abs().max().item()) / max(rms, 1e-12))

    # Top-0.5% and top-1% energy fractions
    sq = (flat * flat).sort(descending=True).values
    tot = float(sq.sum().clamp_min(1e-12).item())
    n = sq.numel()
    k05 = max(1, int(round(0.005 * n)))
    k10 = max(1, int(round(0.010 * n)))
    e05 = float(sq[:k05].sum().item() / tot)
    e10 = float(sq[:k10].sum().item() / tot)

    # Channel variance CV along last dim
    ch_var = xf.reshape(-1, xf.shape[-1]).var(dim=0, unbiased=False)
    ch_cv = float((ch_var.std(unbiased=False) / ch_var.mean().clamp_min(1e-12)).item())

    return {
        "kurtosis_excess": round(kurt_excess, 4),
        "crest_factor": round(crest, 4),
        "outlier_05pct_energy": round(e05, 5),
        "outlier_1pct_energy": round(e10, 5),
        "channel_var_cv": round(ch_cv, 4),
    }


def compute_softmax_kl(p_ref: torch.Tensor, p_q: torch.Tensor, eps: float = 1e-9) -> tuple[float, float, float]:
    """Exact KL(P_ref || P_q) in nats across attention rows -> (mean, p95, max)."""
    pr = p_ref.detach().to(torch.float32).clamp_min(eps)
    pq = p_q.detach().to(torch.float32).clamp_min(eps)
    kl = torch.sum(pr * (torch.log(pr) - torch.log(pq)), dim=-1).clamp_min(0.0).reshape(-1)
    if kl.numel() == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(kl.mean().item())
    p95_v = float(torch.quantile(kl, 0.95).item())
    max_v = float(kl.max().item())
    return mean_v, p95_v, max_v


def compute_logit_divergence(
    ref_logits: torch.Tensor,
    q_logits: torch.Tensor,
) -> dict[str, float]:
    """Compute final-layer Logit KL(P_FP16 || P_quant), Top-1 agreement, and Top-5 overlap."""
    r = ref_logits.detach().to(torch.float32).reshape(-1, ref_logits.shape[-1])
    q = q_logits.detach().to(torch.float32).reshape(-1, q_logits.shape[-1])
    log_pr = F.log_softmax(r, dim=-1)
    log_pq = F.log_softmax(q, dim=-1)
    pr = log_pr.exp()
    kl = float(torch.sum(pr * (log_pr - log_pq), dim=-1).clamp_min(0.0).mean().item())

    top1_r = r.argmax(dim=-1)
    top1_q = q.argmax(dim=-1)
    top1_match = float((top1_r == top1_q).float().mean().item())

    top5_r = torch.topk(r, k=5, dim=-1).indices
    top5_q = torch.topk(q, k=5, dim=-1).indices
    # Vectorized exact Top-5 overlap: [N, 5, 1] == [N, 1, 5]
    ov = (top5_r.unsqueeze(-1) == top5_q.unsqueeze(-2)).any(dim=-1).float().mean().item()

    return {
        "logit_kl": round(kl, 6),
        "top1_match": round(top1_match, 6),
        "top5_overlap": round(float(ov), 6),
    }


def compute_bitrate_accounting(
    model: nn.Module,
    bpd_code: float,
    scale_granularity: str = "group128_fp8",
    outlier_mode: str = "none",
    outlier_frac: float = 0.0,
    lm_head_mib: float | None = None,
    kv_4k_mib: float = 0.0,
) -> BitrateAccounting:
    """Compute exact, cheat-proof effective bpd & active MiB matching silicon-architect #11."""
    # Scale metadata bits per scalar weight
    scale_map = {
        "none": 0.0,
        "per_tensor": 0.0,
        "per_row_fp16": 0.006,
        "group128_fp8": 8.0 / 128.0,  # 0.0625 bpd
        "group128_fp16": 16.0 / 128.0,  # 0.125 bpd
        "group64_fp8": 8.0 / 64.0,  # 0.125 bpd
        "group32_fp16": 16.0 / 32.0,  # 0.500 bpd (FATAL per G5!)
    }
    bpd_scale = scale_map.get(scale_granularity, 0.0625)

    # Exact outlier value + index metadata (silicon-architect #11 §1.4)
    if outlier_mode in ("none", "hadamard") or outlier_frac <= 0.0:
        bpd_oval, bpd_oidx = 0.0, 0.0
    elif outlier_mode == "channel_int8":
        bpd_oval, bpd_oidx = 8.0 * outlier_frac, 0.0
    elif outlier_mode == "channel_fp16":
        bpd_oval, bpd_oidx = 16.0 * outlier_frac, 0.0
    elif outlier_mode == "unstructured_csr":
        # FP16 value + u16 col index (naive CSR; also suffers 4-8x L2 sector amp!)
        bpd_oval, bpd_oidx = 16.0 * outlier_frac, 16.0 * outlier_frac
    elif outlier_mode == "unstructured_ell32":
        # Coalesced ELL-32 (+35% warp pad overhead)
        bpd_oval, bpd_oidx = 16.0 * outlier_frac * 1.35, 16.0 * outlier_frac * 1.35
    elif outlier_mode == "unstructured_coo":
        # FP16 value + u32 coord index
        bpd_oval, bpd_oidx = 16.0 * outlier_frac, 32.0 * outlier_frac
    else:
        raise ValueError(f"Unknown outlier_mode: {outlier_mode}")

    bpd_meta = bpd_scale + bpd_oval + bpd_oidx
    bpd_eff = bpd_code + bpd_meta

    # Count decoder body linear parameters (exclude embed_tokens and lm_head)
    body_params = 0
    vocab_size = 0
    hidden_size = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            if "lm_head" in name:
                vocab_size, hidden_size = mod.weight.shape
                continue
            body_params += int(mod.weight.numel())

    mib = 1024.0 * 1024.0
    body_mib = (body_params * bpd_eff / 8.0) / mib
    eff_head_mib = lm_head_mib if lm_head_mib is not None else ((vocab_size * hidden_size * 2.0) / mib)
    total_active_mib = body_mib + eff_head_mib + kv_4k_mib

    return BitrateAccounting(
        bpd_code=round(bpd_code, 4),
        bpd_scale=round(bpd_scale, 4),
        bpd_outlier_val=round(bpd_oval, 4),
        bpd_outlier_idx=round(bpd_oidx, 4),
        bpd_eff=round(bpd_eff, 4),
        bpd_meta=round(bpd_meta, 4),
        body_params=body_params,
        body_mib=round(body_mib, 3),
        lm_head_mib=round(eff_head_mib, 3),
        kv_4k_mib=round(kv_4k_mib, 3),
        total_active_mib=round(total_active_mib, 3),
        fits_9800x3d_l3_96mib=bool(total_active_mib <= 88.0),
        meta_budget_ok=bool(bpd_meta <= 0.16 + 1e-9),
        notes=(
            "PASS: bpd_meta <= 0.16"
            if bpd_meta <= 0.16 + 1e-9
            else f"G5 VIOLATION: bpd_meta={bpd_meta:.4f} > 0.16 ({scale_granularity}, {outlier_mode})"
        ),
    )


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers on Qwen2, Llama, or SmolLM2 models."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise AttributeError(f"Could not locate decoder .layers on {type(model).__name__}")
    return layers


class ReferenceTrajectory:
    """CPU-cached FP16/BF16 reference snapshots on a fixed diagnostic probe batch."""

    def __init__(self) -> None:
        self.x0: torch.Tensor | None = None
        self.layer_x: dict[int, torch.Tensor] = {}
        self.sublayer_y: dict[tuple[int, str], torch.Tensor] = {}
        self.attn_probs: dict[int, torch.Tensor] = {}
        self.heavy_tail: dict[int, dict[str, float]] = {}
        self.logits: torch.Tensor | None = None


@torch.no_grad()
def capture_reference_trajectory(
    model: nn.Module,
    probe_input_ids: torch.Tensor,
    capture_attn_probs: bool = True,
) -> ReferenceTrajectory:
    """Run one forward pass of the reference FP16/BF16 model and cache CPU FP32 snapshots."""
    from lattice_llm.kv_histogram import KVQuantConfig, QuantizedAttentionHookContext

    traj = ReferenceTrajectory()
    layers = get_decoder_layers(model)
    handles: list[Any] = []

    def _on_layer0_pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        if traj.x0 is None and len(args) > 0 and isinstance(args[0], torch.Tensor):
            traj.x0 = args[0].detach().to("cpu", dtype=torch.float32)

    handles.append(layers[0].register_forward_pre_hook(_on_layer0_pre))

    sub_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    for idx, layer in enumerate(layers):
        def _make_layer_hook(l_idx: int) -> Any:
            def _hook(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                h_out = out[0] if isinstance(out, tuple) else out
                traj.layer_x[l_idx] = h_out.detach().to("cpu", dtype=torch.float32)
                if len(inp) > 0 and isinstance(inp[0], torch.Tensor):
                    pre = compute_heavy_tail_stats(inp[0])
                    rot = kronecker_hadamard_last(inp[0].detach().to(torch.float32))
                    post = compute_heavy_tail_stats(rot)
                    traj.heavy_tail[l_idx] = {
                        "kurtosis_pre_fwht": pre["kurtosis_excess"],
                        "kurtosis_post_fwht": post["kurtosis_excess"],
                        "crest_pre_fwht": pre["crest_factor"],
                        "crest_post_fwht": post["crest_factor"],
                        "outlier_05pct_energy_pre": pre["outlier_05pct_energy"],
                        "outlier_1pct_energy_pre": pre["outlier_1pct_energy"],
                        "outlier_1pct_energy_post": post["outlier_1pct_energy"],
                        "channel_var_cv_pre": pre["channel_var_cv"],
                    }
            return _hook

        handles.append(layer.register_forward_hook(_make_layer_hook(idx)))

        for sname in sub_names:
            sub = _find_sublayer(layer, sname)
            if sub is not None:
                def _make_sub_hook(l_idx: int, sn: str) -> Any:
                    def _shook(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> None:
                        y = out[0] if isinstance(out, tuple) else out
                        traj.sublayer_y[(l_idx, sn)] = y.detach().to("cpu", dtype=torch.float32)
                    return _shook

                handles.append(sub.register_forward_hook(_make_sub_hook(idx, sname)))

    def _on_probs(layer_i: int, probs: torch.Tensor) -> None:
        if layer_i < len(layers):
            traj.attn_probs[layer_i] = probs.detach().to("cpu", dtype=torch.float32)

    try:
        kv_ctx = QuantizedAttentionHookContext(
            model,
            KVQuantConfig(codec="fp16"),
            on_attn_probs=_on_probs if capture_attn_probs else None,
        )
        with kv_ctx:
            out = model(input_ids=probe_input_ids, use_cache=False)
            traj.logits = out.logits.detach().to("cpu", dtype=torch.float32)
    finally:
        for h in handles:
            h.remove()

    return traj


@torch.no_grad()
def collect_quantized_telemetry(
    model: nn.Module,
    probe_input_ids: torch.Tensor,
    ref: ReferenceTrajectory,
    kv_cfg: Any | None = None,
    residual_inverse_fn: Any | None = None,
) -> tuple[list[LayerTelemetry], dict[str, float]]:
    """Run diagnostic probe pass on a quantized (possibly Hadamard-folded) model vs. ReferenceTrajectory.

    If `residual_inverse_fn` is provided (when model residual stream lives in Hadamard coordinates R1),
    it maps `x_rot -> x_orig` before comparing against reference FP16 `x_l` and `Delta x_l`.
    """
    from lattice_llm.kv_histogram import KVQuantConfig, QuantizedAttentionHookContext

    layers = get_decoder_layers(model)
    n_layers = len(layers)
    handles: list[Any] = []
    q_x0: list[torch.Tensor] = []
    layer_records: dict[int, LayerTelemetry] = {}
    sub_snrs: dict[int, dict[str, float]] = {i: {} for i in range(n_layers)}
    attn_kls: dict[int, tuple[float, float, float]] = {}

    def _unrot(t: torch.Tensor) -> torch.Tensor:
        if residual_inverse_fn is None:
            return t
        return residual_inverse_fn(t)

    def _on_layer0_pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        if not q_x0 and len(args) > 0 and isinstance(args[0], torch.Tensor):
            q_x0.append(_unrot(args[0].detach().to(torch.float32)).to("cpu"))

    handles.append(layers[0].register_forward_pre_hook(_on_layer0_pre))

    sub_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for idx, layer in enumerate(layers):
        def _make_layer_hook(l_idx: int) -> Any:
            def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                h_out = out[0] if isinstance(out, tuple) else out
                x_q = _unrot(h_out.detach().to(torch.float32)).to("cpu")
                x_r = ref.layer_x[l_idx]
                assert ref.x0 is not None
                x0_q = q_x0[0] if q_x0 else ref.x0
                dx_r = x_r - ref.x0
                dx_q = x_q - x0_q
                snr_x = compute_snr_db(x_r, x_q)
                snr_dx = compute_snr_db(dx_r, dx_q)
                n_r = float(torch.linalg.vector_norm(dx_r.double()).item())
                n_q = float(torch.linalg.vector_norm(dx_q.double()).item())
                ratio = n_q / max(n_r, 1e-12)
                ht = ref.heavy_tail.get(l_idx, {})
                layer_records[l_idx] = LayerTelemetry(
                    layer_idx=l_idx,
                    snr_x_db=round(snr_x, 3),
                    snr_dx_db=round(snr_dx, 3),
                    dx_norm_ratio=round(ratio, 4),
                    kurtosis_pre_fwht=ht.get("kurtosis_pre_fwht", 0.0),
                    kurtosis_post_fwht=ht.get("kurtosis_post_fwht", 0.0),
                    crest_pre_fwht=ht.get("crest_pre_fwht", 0.0),
                    crest_post_fwht=ht.get("crest_post_fwht", 0.0),
                    outlier_05pct_energy_pre=ht.get("outlier_05pct_energy_pre", 0.0),
                    outlier_1pct_energy_pre=ht.get("outlier_1pct_energy_pre", 0.0),
                    outlier_1pct_energy_post=ht.get("outlier_1pct_energy_post", 0.0),
                    channel_var_cv_pre=ht.get("channel_var_cv_pre", 0.0),
                )
            return _hook

        handles.append(layer.register_forward_hook(_make_layer_hook(idx)))

        # Record sublayer SNR in the common unrotated basis (unrotate o_proj/down_proj by R_1 and v_proj by H_{d_h})
        cfg_m = getattr(model, "config", None)
        d_m_tel = int(getattr(cfg_m, "hidden_size", 0) or 0)
        n_h_tel = int(getattr(cfg_m, "num_attention_heads", 1) or 1)
        head_dim_tel = int(getattr(cfg_m, "head_dim", 0) or (d_m_tel // max(n_h_tel, 1)))
        for sname in sub_names:
            sub = _find_sublayer(layer, sname)
            if sub is not None and (idx, sname) in ref.sublayer_y:
                def _make_sub_hook(l_idx: int, sn: str, dh: int) -> Any:
                    def _shook(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> None:
                        y = out[0] if isinstance(out, tuple) else out
                        yf = y.detach().to(torch.float32)
                        if sn in ("o_proj", "down_proj") and residual_inverse_fn is not None:
                            yf = residual_inverse_fn(yf)
                        elif (
                            sn == "v_proj"
                            and residual_inverse_fn is not None
                            and dh > 0
                            and (dh & (dh - 1)) == 0
                            and yf.shape[-1] % dh == 0
                        ):
                            n_kv = yf.shape[-1] // dh
                            yf = fwht_last(yf.reshape(*yf.shape[:-1], n_kv, dh)).reshape_as(yf)
                        sub_snrs[l_idx][sn] = round(compute_snr_db(ref.sublayer_y[(l_idx, sn)], yf.to("cpu")), 3)
                    return _shook

                handles.append(sub.register_forward_hook(_make_sub_hook(idx, sname, head_dim_tel)))

    def _on_probs(layer_i: int, probs: torch.Tensor) -> None:
        if layer_i in ref.attn_probs:
            attn_kls[layer_i] = compute_softmax_kl(ref.attn_probs[layer_i], probs.to("cpu"))

    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")
    try:
        with QuantizedAttentionHookContext(model, eff_kv, on_attn_probs=_on_probs):
            out = model(input_ids=probe_input_ids, use_cache=False)
            q_logits = out.logits.detach().to("cpu", dtype=torch.float32)
    finally:
        for h in handles:
            h.remove()

    ordered: list[LayerTelemetry] = []
    for i in range(n_layers):
        rec = layer_records[i]
        rec.sublayer_snr_db = sub_snrs[i]
        if i in attn_kls:
            m_kl, p95_kl, max_kl = attn_kls[i]
            rec.attn_kl_mean = round(m_kl, 6)
            rec.attn_kl_p95 = round(p95_kl, 6)
            rec.attn_kl_max = round(max_kl, 6)
        ordered.append(rec)

    assert ref.logits is not None
    logit_div = compute_logit_divergence(ref.logits, q_logits)
    return ordered, logit_div


def _find_sublayer(layer: nn.Module, name: str) -> nn.Module | None:
    """Resolve projection module inside self_attn or mlp."""
    attn = getattr(layer, "self_attn", None)
    if attn is not None and hasattr(attn, name):
        return getattr(attn, name)
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, name):
        return getattr(mlp, name)
    return None
