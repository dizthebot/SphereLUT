"""Stage 6 (Branch 1B): Blockwise Stop-Gradient Prefix-Distilled Matryoshka K(4) QAT.

Trains `Qwen2.5-7B 5x K(4)` (`2.5625 bpd`, exact zero-multiply `K(4)` codebook strictly frozen)
so its prefix-stage + layer-pruned self-speculative draft subnetwork `(d_stages, L_draft, kappa)`
aligns with the full 5-stage 28-layer target distribution under strictly stop-gradient Matryoshka KL:

    L = L_full(W^(5)) + lambda * KL(sg(p^(5)) || p^(d_stages, L_draft))

Architecture & Hard Invariants:
  - Strictly `stop_gradient(p^(5))`: Pass 1 (full 5-stage, 28-layer) runs forward + backward and
    frees its autograd graph completely before Pass 2 (draft `d_stages`, `L_draft` layers) runs
    against detached `h_full_det` through chunked `lm_head` exact full-vocab KL.
  - Peak VRAM strictly `<= 12.0 GiB` on RTX 4070 Ti SUPER (16 GiB): gradient checkpointing +
    chunked `lm_head` (`<= 0.30 GiB`) + `_BF16StateAdamW` (12 B/param) + 1-layer-at-a-time
    Matryoshka prefix/suffix `(u_pref, u_suff)` discrete `K(4)` coordinate absorption.
  - `K(4)` algebraic codebook strictly frozen (`0.0` drift).
  - Read-only `results/.holdout_manifest.json` (SHA-256 verified before and after) and zero
    32-token overlap verified via `load_splits_readonly` + cached Stage 5.2 Top-128 shards.
  - Strict `<= +0.05` WT2 Half PPL rollback guard with saved best-valid CPU snapshot.
  - Full `SOLVER_LAW_ANYTIME_LINEAGE` support (`--stop-file`, `--wall-budget-sec`, `--resume-state`,
    `semantic_lineage_sha256`, atomic JSON checkpointing, fail-closed `rc = 3`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.qat_trainer import (  # noqa: E402
    SparseTeacherShardStream,
    _BF16StateAdamW,
    _fast_reconstruct_w_norm,
    prune_misplaced_packed_attrs,
    sparse_topk_tail_kl,
)
from lattice_llm.rotations import _get_transformer_parts  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    PROJS,
    PackedCodeGroupScaleLinear,
    _call_decoder_layer,
    _fp8_quantize_e4m3,
    _prepare_layer_forward_args,
    load_packed_checkpoint,
    load_splits_readonly,
    save_packed_checkpoint,
    streamed_evaluate_perplexity,
)

RESEARCH_ROOT = Path(r"C:\Antigravity\Research\lattice_llm_frontier")
DEFAULT_BASE_CKPT = (
    RESEARCH_ROOT / "results" / "stage5" / "checkpoints" / "Qwen__Qwen2.5-7B" / "s5_k4_5st_2.56b_qat"
)
DEFAULT_TEACHER_DIR = RESEARCH_ROOT / "cache" / "stage5_qat_teacher" / "Qwen__Qwen2.5-7B_topk128"
DEFAULT_CACHE_ROOT = RESEARCH_ROOT / "cache"
HOLDOUT_MANIFEST = REPO_ROOT / "results" / ".holdout_manifest.json"

RC_STOPPED = 3
SEED = 20261208


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _check_gpu_quiescent() -> dict[str, Any]:
    """Fail-closed GPU quiescence check (effective SM <= 5%, free >= 10000 MiB, pmon C == 0, Ollama == 0)."""
    # 1. Check competing processes via Win32_Process
    ps_cmd = (
        "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    proc = subprocess.run(
        ["pwsh.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    my_pid = os.getpid()
    parent_pid = os.getppid()
    if proc.returncode == 0 and proc.stdout.strip():
        items = json.loads(proc.stdout)
        if isinstance(items, dict):
            items = [items]
        for it in items:
            pid = int(it.get("ProcessId") or 0)
            if pid in (my_pid, parent_pid):
                continue
            name = str(it.get("Name") or "").lower()
            cmd = str(it.get("CommandLine") or "").lower()
            if name in ("pwsh.exe", "powershell.exe", "cmd.exe"):
                continue
            for bad in ("run_prover_falsifier", "run_hippo_ablation", "p102_gpu_", "wave4"):
                if bad in cmd or bad in name:
                    raise RuntimeError(f"Competing GPU job active: pid={pid} name={name}")
            if "llama-server" in name and "--models-preset" not in cmd:
                raise RuntimeError(f"Active llama-server worker running: pid={pid}")

    # 2. Check nvidia-smi telemetry
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,clocks.current.sm,clocks.max.sm,power.draw,memory.used,memory.free,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    parts = [float(x.strip()) for x in smi.stdout.strip().splitlines()[0].split(",")]
    raw_sm, cur_clk, max_clk, power_w, used_mib, free_mib, total_mib, temp_c = parts
    eff_sm = raw_sm * (cur_clk / max(max_clk, 1.0))
    if eff_sm > 5.0:
        raise RuntimeError(f"GPU not quiescent: effective SM={eff_sm:.2f}% (raw={raw_sm:.1f}% @ {cur_clk:.0f}/{max_clk:.0f} MHz)")
    if free_mib < 10000.0:
        raise RuntimeError(f"Insufficient free VRAM: {free_mib:.0f} MiB < 10000 MiB")

    # 3. Check nvidia-smi pmon for any type == C compute process
    pmon = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if pmon.returncode == 0:
        for line in pmon.stdout.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) >= 3 and cols[2] == "C":
                raise RuntimeError(f"Active CUDA compute process in nvidia-smi pmon: {s}")

    # 4. Check Ollama size_vram == 0
    ollama_vram = 0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for m in payload.get("models") or []:
            ollama_vram += int(m.get("size_vram") or 0)
    except Exception:
        ollama_vram = 0
    if ollama_vram != 0:
        raise RuntimeError(f"Ollama holds GPU VRAM: size_vram={ollama_vram}")

    return {
        "sm_util_raw_pct": round(raw_sm, 2),
        "sm_util_effective_pct": round(eff_sm, 2),
        "clocks_sm_mhz": cur_clk,
        "clocks_max_sm_mhz": max_clk,
        "power_w": round(power_w, 2),
        "used_mib": round(used_mib, 1),
        "free_mib": round(free_mib, 1),
        "total_mib": round(total_mib, 1),
        "temp_c": round(temp_c, 1),
        "ollama_size_vram": ollama_vram,
    }


def compute_draft_layer_mask(num_layers: int, draft_layers: int) -> list[bool]:
    """Exact bit-identical port of `compute_draft_layer_mask` in `runtime/spherelut_engine.hpp`."""
    mask = [False] * max(0, num_layers)
    if num_layers <= 0:
        return mask
    if draft_layers <= 0 or draft_layers >= num_layers:
        return [True] * num_layers
    mask[0] = True
    if draft_layers == 1:
        return mask
    mask[num_layers - 1] = True
    if draft_layers == 2:
        return mask
    interior = draft_layers - 2
    span = num_layers - 2
    for k in range(interior):
        idx = 1 + (k * span) // interior
        if 1 <= idx < num_layers - 1:
            mask[idx] = True
    return mask


def compute_prefix_kappa_rms(gammas: torch.Tensor, d_stages: int) -> float:
    s_tot = int(gammas.shape[0])
    if d_stages <= 0 or d_stages >= s_tot:
        return 1.0
    g2 = gammas.detach().to(torch.float64).pow(2)
    s_full = float(g2.sum().item())
    s_pref = float(g2[:d_stages].sum().item())
    if s_pref <= 1e-30:
        return 1.0
    return math.sqrt(s_full / s_pref)


def _resolve_model_path(model_id: str) -> tuple[str, str]:
    from huggingface_hub import snapshot_download

    local_snap = snapshot_download(model_id, local_files_only=True)
    return local_snap, Path(local_snap).name


def _make_bf16_skeleton(snap_path: str) -> nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(snap_path)
    with torch.device("meta"):
        skel = AutoModelForCausalLM.from_config(cfg)

    for mod in skel.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            mod.weight = nn.Parameter(torch.empty((1, 1), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                mod.bias = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)
        elif hasattr(mod, "weight") and isinstance(getattr(mod, "weight"), nn.Parameter) and mod.weight.is_meta:
            mod.weight = nn.Parameter(torch.empty((1,), dtype=torch.bfloat16, device="cpu"), requires_grad=False)

    inner: Any = getattr(skel, "model", None) or getattr(skel, "transformer", None)
    if inner is not None and hasattr(inner, "rotary_emb"):
        rot_cls = type(inner.rotary_emb)
        inner.rotary_emb = rot_cls(config=cfg)

    for name, t in list(skel.named_parameters()) + list(skel.named_buffers()):
        if t.is_meta:
            raise RuntimeError(f"Skeleton tensor {name} remained on meta device")

    skel.eval()
    return skel


def _load_ckpt_lean(snap_path: str, ckpt_dir: Path, device: str) -> tuple[nn.Module, dict[str, Any]]:
    skel = _make_bf16_skeleton(snap_path)
    q_model, manifest = load_packed_checkpoint(skel, ckpt_dir, device=device)
    del skel
    prune_misplaced_packed_attrs(q_model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return q_model, manifest


def _read_rotation_tensors_from_ckpt(ckpt_dir: Path) -> dict[str, torch.Tensor | None]:
    from safetensors import safe_open

    weights_p = ckpt_dir / "packed_weights.safetensors"
    out: dict[str, torch.Tensor | None] = {
        "signs_r1": None,
        "signs_mlp": None,
        "cayley_r1": None,
        "cayley_r2": None,
    }
    with safe_open(str(weights_p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in ("signs_r1", "signs_mlp", "cayley_r1", "cayley_r2"):
            if k in keys:
                out[k] = f.get_tensor(k).clone()
    return out


class MatryoshkaModeState:
    """Shared mutable switch toggling all wrapped linears between full (S stages) and draft (d stages)."""

    def __init__(self, d_stages: int, kappa_mode: str = "ones") -> None:
        self.d_stages = int(d_stages)
        self.kappa_mode = str(kappa_mode)
        self.draft_mode: bool = False
        self.kappa_val: float = 1.0


class _FastMatryoshkaLinearFn(torch.autograd.Function):
    """7.8x faster contiguous signed-256 `F.embedding` forward/backward for full & prefix Matryoshka passes."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        scales_mult: torch.Tensor,
        bias: torch.Tensor | None,
        codebook: torch.Tensor,
        gammas: torch.Tensor,
        codes_s_view: torch.Tensor,
        scales_init: torch.Tensor,
        group_size: int,
        fp8_ste: bool,
        train_gammas: bool,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_raw = scales_init.to(torch.float32) * scales_mult.to(torch.float32)
        use_grp = group_size > 0 and sc_raw.shape[-1] > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (fp8_ste and use_grp) else sc_raw

        w_norm = _fast_reconstruct_w_norm(codes_s_view, codebook, gammas, out_dtype=work_dtype)
        m_rows, k_cols = w_norm.shape
        sc_w = sc_eff.to(dtype=work_dtype)
        if use_grp:
            w_eff = (w_norm.view(m_rows, k_cols // group_size, group_size) * sc_w.unsqueeze(-1)).view(m_rows, k_cols)
        else:
            w_eff = w_norm * sc_w
        del w_norm

        b_cast = bias.to(dtype=work_dtype) if bias is not None else None
        out = F.linear(x.to(dtype=work_dtype), w_eff, b_cast)
        del w_eff

        ctx.save_for_backward(
            x,
            scales_mult,
            bias if bias is not None else torch.empty(0, device=x.device),
            codebook,
            gammas,
            codes_s_view,
            scales_init,
        )
        ctx.has_bias = bias is not None
        ctx.group_size = group_size
        ctx.fp8_ste = fp8_ste
        ctx.train_gammas = train_gammas
        return out.to(dtype=orig_dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        grad_out: torch.Tensor = grad_outputs[0]
        x, scales_mult, bias_saved, codebook, gammas, codes_s_view, scales_init = ctx.saved_tensors
        has_bias: bool = ctx.has_bias
        group_size: int = ctx.group_size
        fp8_ste: bool = ctx.fp8_ste
        train_gammas: bool = ctx.train_gammas

        orig_dtype = x.dtype
        work_dtype = orig_dtype if orig_dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        sc_init_f32 = scales_init.to(torch.float32)
        sc_raw = sc_init_f32 * scales_mult.to(torch.float32)
        use_grp = group_size > 0 and sc_raw.shape[-1] > 1
        sc_eff = _fp8_quantize_e4m3(sc_raw) if (fp8_ste and use_grp) else sc_raw
        sc_w = sc_eff.to(dtype=work_dtype)

        w_norm = _fast_reconstruct_w_norm(codes_s_view, codebook, gammas, out_dtype=work_dtype)
        m_rows, k_cols = w_norm.shape
        if use_grp:
            n_grp = k_cols // group_size
            w_eff = (w_norm.view(m_rows, n_grp, group_size) * sc_w.unsqueeze(-1)).view(m_rows, k_cols)
        else:
            n_grp = 1
            w_eff = w_norm * sc_w

        go_w = grad_out.to(dtype=work_dtype)
        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.matmul(go_w, w_eff).to(dtype=orig_dtype)
        del w_eff

        go_2d = go_w.reshape(-1, m_rows)
        x_2d = x.to(dtype=work_dtype).reshape(-1, k_cols)

        grad_bias: torch.Tensor | None = None
        if has_bias and ctx.needs_input_grad[2]:
            grad_bias = go_2d.to(torch.float32).sum(dim=0).to(dtype=bias_saved.dtype)

        want_scales = bool(ctx.needs_input_grad[1])
        want_gm = bool(train_gammas and ctx.needs_input_grad[4])
        grad_scales_mult: torch.Tensor | None = None
        grad_gammas: torch.Tensor | None = None

        if want_scales or want_gm:
            grad_w = torch.matmul(go_2d.T, x_2d)
            if want_scales:
                if use_grp:
                    prod_sum = (grad_w * w_norm).view(m_rows, n_grp, group_size).sum(dim=-1, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)
                else:
                    prod_sum = (grad_w * w_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
                    grad_scales_mult = (prod_sum * sc_init_f32).to(dtype=scales_mult.dtype)
            del w_norm

            if want_gm:
                d_blk = int(codebook.shape[1])
                m_stages = int(codes_s_view.shape[0])
                cb_f32 = codebook.detach().to(torch.float32)
                k_cb = int(cb_f32.shape[0])
                grad_gammas = torch.zeros_like(gammas, dtype=torch.float32)
                row_chunk = max(1, (4 * 1024 * 1024) // max(k_cols, 1))
                for m0 in range(0, m_rows, row_chunk):
                    m1 = min(m0 + row_chunk, m_rows)
                    gw_c = grad_w[m0:m1].to(torch.float32)
                    if use_grp:
                        gw_norm = (gw_c.view(m1 - m0, n_grp, group_size) * sc_eff[m0:m1].unsqueeze(-1)).reshape(
                            -1, d_blk
                        )
                    else:
                        gw_norm = (gw_c * sc_eff[m0:m1]).reshape(-1, d_blk)
                    for t in range(m_stages):
                        ct = codes_s_view[t, m0:m1].reshape(-1).to(torch.int64)
                        g_256 = torch.zeros((256, d_blk), device=grad_w.device, dtype=torch.float32)
                        g_256.index_add_(0, ct, gw_norm)
                        g_signed = g_256[:k_cb] - g_256[128 : 128 + k_cb]
                        grad_gammas[t] = grad_gammas[t] + (g_signed * cb_f32).sum()
                grad_gammas = grad_gammas.to(dtype=gammas.dtype)
            del grad_w
        else:
            del w_norm

        return (grad_x, grad_scales_mult, grad_bias, None, grad_gammas, None, None, None, None, None)


class MatryoshkaPackedLinear(nn.Module):
    """High-throughput wrapper around `PackedCodeGroupScaleLinear` using contiguous `codes_s` (`[S, M, n_blocks]`)."""

    def __init__(self, base: PackedCodeGroupScaleLinear, state: MatryoshkaModeState) -> None:
        super().__init__()
        self.base = base
        self.state = state
        codes_s = base.codes.detach().permute(2, 0, 1).contiguous()
        self.codes_s: torch.Tensor
        self.register_buffer("codes_s", codes_s)
        # Offload duplicate base.codes to CPU while wrapped (saves ~2.0 GiB VRAM on 7B!)
        base.codes = base.codes.detach().cpu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.base
        x_in = b.online_rot_fn(x) if b.online_rot_fn is not None else x
        if self.state.draft_mode:
            d = self.state.d_stages
            g_use = b.shared_gammas[:d]
            if self.state.kappa_val != 1.0:
                g_use = g_use * float(self.state.kappa_val)
            c_view = self.codes_s[:d]
        else:
            g_use = b.shared_gammas
            c_view = self.codes_s
        out: torch.Tensor = _FastMatryoshkaLinearFn.apply(
            x_in,
            b.scales_mult,
            b.bias,
            b.shared_codebook,
            g_use,
            c_view,
            b.scales_init,
            b.group_size,
            b.fp8_ste,
            b.train_gammas,
        )
        return out


class MatryoshkaDualLatentLinear(nn.Module):
    """Temporary 1-layer FP32 prefix+suffix continuous latent wrapper for Matryoshka discrete absorption.

    - In `draft_mode=True`:  W = (u_pref * kappa) * sc_eff
    - In `draft_mode=False`: W = (u_pref + u_suff) * sc_eff

    Thus `u_pref` absorbs gradients from BOTH `L_full` and `lambda * KL(sg(p^(5)) || p^(draft))`,
    while `u_suff` receives gradients ONLY from `L_full` and automatically cancels any `u_pref` shift
    that would degrade full 5-stage perplexity!
    """

    def __init__(self, orig_wrap: MatryoshkaPackedLinear, state: MatryoshkaModeState) -> None:
        super().__init__()
        base = orig_wrap.base
        self._wrap_ref: list[MatryoshkaPackedLinear] = [orig_wrap]
        self.state = state
        self.out_features = base.out_features
        self.in_features = base.in_features
        self.group_size = base.group_size
        self.online_rot_fn = base.online_rot_fn
        d = state.d_stages
        with torch.no_grad():
            u_pref0 = _fast_reconstruct_w_norm(
                orig_wrap.codes_s[:d],
                base.shared_codebook.detach(),
                base.shared_gammas.detach()[:d],
                out_dtype=torch.float32,
            )
            u_suff0 = _fast_reconstruct_w_norm(
                orig_wrap.codes_s[d:],
                base.shared_codebook.detach(),
                base.shared_gammas.detach()[d:],
                out_dtype=torch.float32,
            )
            sc_eff = base.effective_scales(fp8_scales=base.fp8_ste).detach().to(torch.float32).contiguous()
        self.u_pref = nn.Parameter(u_pref0)
        self.u_suff = nn.Parameter(u_suff0)
        self.sc_eff: torch.Tensor
        self.register_buffer("sc_eff", sc_eff)
        self.use_grp = self.group_size > 0 and int(sc_eff.shape[-1]) > 1
        self.bias_frozen: torch.Tensor | None
        if base.bias is not None:
            self.register_buffer("bias_frozen", base.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias_frozen = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.online_rot_fn(x) if self.online_rot_fn is not None else x
        work_dtype = x_in.dtype
        if self.state.draft_mode:
            u = self.u_pref * float(self.state.kappa_val) if self.state.kappa_val != 1.0 else self.u_pref
        else:
            u = self.u_pref + self.u_suff
        if self.use_grp:
            n_grp = self.in_features // self.group_size
            w_eff = (u.reshape(self.out_features, n_grp, self.group_size) * self.sc_eff.unsqueeze(-1)).reshape(
                self.out_features, self.in_features
            )
        else:
            w_eff = u * self.sc_eff
        b = self.bias_frozen.to(dtype=work_dtype) if self.bias_frozen is not None else None
        return F.linear(x_in, w_eff.to(dtype=work_dtype), b)


@torch.no_grad()
def _quantize_k4_stages_cd(
    target_norm: torch.Tensor,
    codebook: torch.Tensor,
    gammas_slice: torch.Tensor,
    init_codes: torch.Tensor | None = None,
    cd_iters: int = 2,
    row_chunk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact multi-stage K(4) antipodal encoding with coordinate-descent refinement on CUDA.

    `target_norm`: `[M, K]` float32 normalized target weight.
    `codebook`: `[128, 16]` float32 K(4) centroids (unit-norm).
    `gammas_slice`: `[S]` float32 stage gains.
    Returns `(codes_u8 [M, n_blocks, S], w_quant_norm [M, K] fp32)`.
    """
    dev = target_norm.device
    m_rows, k_cols = int(target_norm.shape[0]), int(target_norm.shape[1])
    d_blk = int(codebook.shape[1])
    n_blocks = k_cols // d_blk
    n_stages = int(gammas_slice.shape[0])

    cb = codebook.detach().to(device=dev, dtype=torch.float32).contiguous()  # [128, 16]
    cb_t = cb.t().contiguous()  # [16, 128]
    g_list = [float(gammas_slice[t].item()) for t in range(n_stages)]

    codes_out = torch.empty((m_rows, n_blocks, n_stages), device=dev, dtype=torch.uint8)
    w_rec_out = torch.empty((m_rows, k_cols), device=dev, dtype=torch.float32)

    for m0 in range(0, m_rows, row_chunk):
        m1 = min(m0 + row_chunk, m_rows)
        c_rows = m1 - m0
        wn = target_norm[m0:m1].reshape(c_rows * n_blocks, d_blk).contiguous()

        stage_idx: list[torch.Tensor] = []
        stage_sgn: list[torch.Tensor] = []
        stage_vec: list[torch.Tensor] = []
        rem = wn.clone()

        if init_codes is not None:
            ic = init_codes[m0:m1].reshape(c_rows * n_blocks, n_stages)
            for t in range(n_stages):
                gt = g_list[t]
                ct = ic[:, t]
                idx = (ct & 0x7F).to(torch.long)
                sgn = torch.where((ct & 0x80) != 0, -1.0, 1.0).to(torch.float32)
                vec = cb[idx] * (sgn * gt).unsqueeze(-1)
                rem.sub_(vec)
                stage_idx.append(idx)
                stage_sgn.append(sgn)
                stage_vec.append(vec)
        else:
            for t in range(n_stages):
                gt = g_list[t]
                dots = torch.matmul(rem, cb_t)
                idx = dots.abs().argmax(dim=-1)
                best = dots.gather(1, idx.unsqueeze(-1)).squeeze(-1)
                sgn = torch.where(best < 0.0, -1.0, 1.0)
                vec = cb[idx] * (sgn * gt).unsqueeze(-1)
                rem.sub_(vec)
                stage_idx.append(idx)
                stage_sgn.append(sgn)
                stage_vec.append(vec)

        for _ in range(max(1, cd_iters)):
            for t in range(n_stages):
                gt = g_list[t]
                rem.add_(stage_vec[t])
                dots = torch.matmul(rem, cb_t)
                idx = dots.abs().argmax(dim=-1)
                best = dots.gather(1, idx.unsqueeze(-1)).squeeze(-1)
                sgn = torch.where(best < 0.0, -1.0, 1.0)
                vec = cb[idx] * (sgn * gt).unsqueeze(-1)
                rem.sub_(vec)
                stage_idx[t] = idx
                stage_sgn[t] = sgn
                stage_vec[t] = vec

        w_rec_out[m0:m1] = (wn - rem).reshape(c_rows, k_cols)
        for t in range(n_stages):
            neg_bit = (stage_sgn[t] < 0.0).to(torch.uint8) << 7
            codes_out[m0:m1, :, t] = (stage_idx[t].to(torch.uint8) | neg_bit).reshape(c_rows, n_blocks)

    return codes_out, w_rec_out


def _wrap_model_matryoshka(
    q_model: nn.Module, state: MatryoshkaModeState
) -> tuple[list[PackedCodeGroupScaleLinear], list[MatryoshkaPackedLinear]]:
    _, layers, _, _ = _get_transformer_parts(q_model)
    bases: list[PackedCodeGroupScaleLinear] = []
    wraps: list[MatryoshkaPackedLinear] = []
    for layer in layers:
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    mod.clear_eval_weight()
                    w = MatryoshkaPackedLinear(mod, state)
                    setattr(cont, pname, w)
                    bases.append(mod)
                    wraps.append(w)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bases, wraps


def _unwrap_model_matryoshka(q_model: nn.Module) -> None:
    _, layers, _, _ = _get_transformer_parts(q_model)
    for layer in layers:
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, MatryoshkaDualLatentLinear):
                    mod = mod._wrap_ref[0]
                if isinstance(mod, MatryoshkaPackedLinear):
                    mod.base.codes = mod.codes_s.detach().permute(1, 2, 0).contiguous()
                    mod.base.clear_eval_weight()
                    setattr(cont, pname, mod.base)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _forward_transformer_body(
    q_model: nn.Module,
    input_ids: torch.Tensor,
    layer_mask: list[bool] | None,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact decoder-layer loop matching C++ `compute_draft_layer_mask` residual identity skip."""
    inner: Any = getattr(q_model, "model", None) or getattr(q_model, "transformer", None)
    embed, layers, final_norm, _ = _get_transformer_parts(q_model)
    h = embed(input_ids)
    fwd_args, layer_types = _prepare_layer_forward_args(inner, h)
    do_ckpt = bool(use_checkpoint and torch.is_grad_enabled())

    for l_idx, layer in enumerate(layers):
        if layer_mask is not None and not layer_mask[l_idx]:
            continue
        if do_ckpt:
            def _run_layer(hs: torch.Tensor, _l: nn.Module = layer, _i: int = l_idx) -> torch.Tensor:
                return _call_decoder_layer(_l, _i, hs, fwd_args, layer_types)

            h = torch.utils.checkpoint.checkpoint(_run_layer, h, use_reentrant=False)
        else:
            h = _call_decoder_layer(layer, l_idx, h, fwd_args, layer_types)

    h = final_norm(h)
    return h


def _matryoshka_step_forward_backward(
    q_model: nn.Module,
    mode_state: MatryoshkaModeState,
    draft_layer_mask: list[bool],
    input_ids: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    tail_logprob: torch.Tensor,
    kl_full_weight: float,
    ce_full_weight: float,
    lambda_draft: float,
    grad_scale: float,
    chunk_tokens: int = 128,
    do_backward: bool = True,
) -> dict[str, float]:
    """Execute Pass 1 (full 5-stage, 28-layer) + Pass 2 (draft d-stage, L_draft-layer) with strict `sg(p^(5))`."""
    lm_head: Any = getattr(q_model, "lm_head")
    shared_gm: nn.Parameter = getattr(q_model, "_lattice_shared_gammas")

    # ---- Pass 1: Full Target (5 stages, all 28 layers) ----
    mode_state.draft_mode = False
    mode_state.kappa_val = 1.0
    if do_backward:
        h_full = _forward_transformer_body(q_model, input_ids, layer_mask=None, use_checkpoint=True)
    else:
        with torch.no_grad():
            h_full = _forward_transformer_body(q_model, input_ids, layer_mask=None, use_checkpoint=False)

    h_full_pred = h_full[:, :-1, :].reshape(-1, int(h_full.shape[-1]))
    h_full_det = h_full_pred.detach()
    n_tok = int(h_full_pred.shape[0])
    y_tgt = input_ids[:, 1:].reshape(-1)
    t_ids_f = topk_ids.reshape(n_tok, -1)
    t_lp_f = topk_logprobs.reshape(n_tok, -1)
    t_tl_f = tail_logprob.reshape(n_tok)

    tot_full_kl = 0.0
    tot_full_ce = 0.0

    if not do_backward:
        with torch.no_grad():
            for i0 in range(0, n_tok, chunk_tokens):
                i1 = min(i0 + chunk_tokens, n_tok)
                frac = float(i1 - i0) / float(n_tok)
                lg_c = lm_head(h_full_det[i0:i1])
                kl_c = sparse_topk_tail_kl(lg_c, t_ids_f[i0:i1], t_lp_f[i0:i1], t_tl_f[i0:i1])
                ce_c = F.cross_entropy(lg_c.to(torch.float32), y_tgt[i0:i1])
                tot_full_kl += float(kl_c.item()) * frac
                tot_full_ce += float(ce_c.item()) * frac
                del lg_c, kl_c, ce_c
    else:
        h_leaf = h_full_pred.detach().requires_grad_(True)
        for i0 in range(0, n_tok, chunk_tokens):
            i1 = min(i0 + chunk_tokens, n_tok)
            frac = float(i1 - i0) / float(n_tok)
            lg_c = lm_head(h_leaf[i0:i1])
            kl_c = sparse_topk_tail_kl(lg_c, t_ids_f[i0:i1], t_lp_f[i0:i1], t_tl_f[i0:i1])
            ce_c = F.cross_entropy(lg_c.to(torch.float32), y_tgt[i0:i1])
            loss_c = kl_full_weight * kl_c + ce_full_weight * ce_c
            (loss_c * (frac * grad_scale)).backward()
            tot_full_kl += float(kl_c.item()) * frac
            tot_full_ce += float(ce_c.item()) * frac
            del lg_c, kl_c, ce_c, loss_c
        assert h_leaf.grad is not None
        h_full_pred.backward(h_leaf.grad)
        del h_leaf

    # Completely free Pass 1 autograd graph BEFORE Pass 2 -> mathematically guarantees `stop_gradient(p^(5))`!
    del h_full_pred, h_full

    # ---- Pass 2: Prefix + Layer-Pruned Draft (`d_stages`, `L_draft`) vs `sg(p^(5))` ----
    mode_state.draft_mode = True
    mode_state.kappa_val = (
        compute_prefix_kappa_rms(shared_gm, mode_state.d_stages) if mode_state.kappa_mode == "rms" else 1.0
    )

    if do_backward and lambda_draft > 0.0:
        h_draft = _forward_transformer_body(q_model, input_ids, layer_mask=draft_layer_mask, use_checkpoint=True)
    else:
        with torch.no_grad():
            h_draft = _forward_transformer_body(q_model, input_ids, layer_mask=draft_layer_mask, use_checkpoint=False)

    h_draft_pred = h_draft[:, :-1, :].reshape(-1, int(h_draft.shape[-1]))
    tot_draft_kl = 0.0
    agree_cnt = 0

    if not do_backward or lambda_draft <= 0.0:
        with torch.no_grad():
            for i0 in range(0, n_tok, chunk_tokens):
                i1 = min(i0 + chunk_tokens, n_tok)
                frac = float(i1 - i0) / float(n_tok)
                lg_t = lm_head(h_full_det[i0:i1]).to(torch.float32)
                lg_d = lm_head(h_draft_pred[i0:i1]).to(torch.float32)
                log_pt = F.log_softmax(lg_t, dim=-1)
                pt = log_pt.exp()
                log_pd = F.log_softmax(lg_d, dim=-1)
                kl_d = torch.sum(pt * (log_pt - log_pd), dim=-1).mean()
                tot_draft_kl += float(kl_d.item()) * frac
                agree_cnt += int((lg_t.argmax(dim=-1) == lg_d.argmax(dim=-1)).sum().item())
                del lg_t, lg_d, log_pt, pt, log_pd, kl_d
    else:
        h_d_leaf = h_draft_pred.detach().requires_grad_(True)
        for i0 in range(0, n_tok, chunk_tokens):
            i1 = min(i0 + chunk_tokens, n_tok)
            frac = float(i1 - i0) / float(n_tok)
            with torch.no_grad():
                lg_t = lm_head(h_full_det[i0:i1]).to(torch.float32)
                log_pt = F.log_softmax(lg_t, dim=-1)
                pt = log_pt.exp()
                t_top1 = lg_t.argmax(dim=-1)
                del lg_t
            lg_d = lm_head(h_d_leaf[i0:i1]).to(torch.float32)
            log_pd = F.log_softmax(lg_d, dim=-1)
            kl_d = torch.sum(pt * (log_pt - log_pd), dim=-1).mean()
            (kl_d * (lambda_draft * frac * grad_scale)).backward()
            tot_draft_kl += float(kl_d.item()) * frac
            agree_cnt += int((t_top1 == lg_d.detach().argmax(dim=-1)).sum().item())
            del log_pt, pt, t_top1, lg_d, log_pd, kl_d
        assert h_d_leaf.grad is not None
        h_draft_pred.backward(h_d_leaf.grad)
        del h_d_leaf

    del h_draft_pred, h_draft, h_full_det
    mode_state.draft_mode = False
    mode_state.kappa_val = 1.0

    return {
        "full_kl": tot_full_kl,
        "full_ce": tot_full_ce,
        "draft_kl": tot_draft_kl,
        "top1_agree": float(agree_cnt) / float(max(n_tok, 1)),
    }


@torch.no_grad()
def _evaluate_matryoshka_val(
    q_model: nn.Module,
    mode_state: MatryoshkaModeState,
    draft_layer_mask: list[bool],
    val_shard: dict[str, torch.Tensor],
    device: torch.device,
    max_seqs: int = 16,
    microbatch: int = 2,
    chunk_tokens: int = 128,
) -> dict[str, float]:
    n_tot = min(int(val_shard["input_ids"].shape[0]), int(max_seqs))
    acc_fkl = 0.0
    acc_fce = 0.0
    acc_dkl = 0.0
    acc_ag = 0.0
    n_seen = 0
    for i0 in range(0, n_tot, microbatch):
        i1 = min(i0 + microbatch, n_tot)
        bs = i1 - i0
        inp = val_shard["input_ids"][i0:i1].to(device=device, dtype=torch.long)
        t_ids = val_shard["topk_ids"][i0:i1].to(device=device)
        t_lp = val_shard["topk_logprobs"][i0:i1].to(device=device)
        t_tl = val_shard["tail_logprob"][i0:i1].to(device=device)
        res = _matryoshka_step_forward_backward(
            q_model=q_model,
            mode_state=mode_state,
            draft_layer_mask=draft_layer_mask,
            input_ids=inp,
            topk_ids=t_ids,
            topk_logprobs=t_lp,
            tail_logprob=t_tl,
            kl_full_weight=1.0,
            ce_full_weight=0.05,
            lambda_draft=1.0,
            grad_scale=1.0,
            chunk_tokens=chunk_tokens,
            do_backward=False,
        )
        acc_fkl += res["full_kl"] * bs
        acc_fce += res["full_ce"] * bs
        acc_dkl += res["draft_kl"] * bs
        acc_ag += res["top1_agree"] * bs
        n_seen += bs
        del inp, t_ids, t_lp, t_tl
    denom = float(max(n_seen, 1))
    return {
        "val_full_kl": round(acc_fkl / denom, 5),
        "val_full_ce": round(acc_fce / denom, 5),
        "val_draft_kl": round(acc_dkl / denom, 5),
        "val_top1_agree": round(acc_ag / denom, 5),
    }


def _snapshot_trainable_cpu(q_model: nn.Module, wraps: list[MatryoshkaPackedLinear]) -> dict[str, Any]:
    """Compact CPU snapshot of all mutable tensors (codes_s + scales + gammas + norms + biases, ~3.4 GiB RAM)."""
    _, layers, final_norm, _ = _get_transformer_parts(q_model)
    shared_gm: nn.Parameter = getattr(q_model, "_lattice_shared_gammas")
    snap: dict[str, Any] = {
        "shared_gammas": shared_gm.detach().cpu().clone(),
        "final_norm": final_norm.weight.detach().cpu().clone(),
        "layer_norms": [],
        "wraps": [],
    }
    for layer in layers:
        ln_pair = {}
        for nm_attr in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                ln_pair[nm_attr] = nm.weight.detach().cpu().clone()
        snap["layer_norms"].append(ln_pair)
    for w in wraps:
        b = w.base
        snap["wraps"].append(
            {
                "codes_s": w.codes_s.detach().cpu().clone(),
                "scales_init": b.scales_init.detach().cpu().clone(),
                "scales_mult": b.scales_mult.detach().cpu().clone(),
                "bias": b.bias.detach().cpu().clone() if b.bias is not None else None,
            }
        )
    return snap


@torch.no_grad()
def _restore_trainable_cpu(q_model: nn.Module, wraps: list[MatryoshkaPackedLinear], snap: dict[str, Any]) -> None:
    _, layers, final_norm, _ = _get_transformer_parts(q_model)
    shared_gm: nn.Parameter = getattr(q_model, "_lattice_shared_gammas")
    shared_gm.data.copy_(snap["shared_gammas"].to(device=shared_gm.device, dtype=shared_gm.dtype))
    final_norm.weight.data.copy_(snap["final_norm"].to(device=final_norm.weight.device, dtype=final_norm.weight.dtype))
    for layer, ln_pair in zip(layers, snap["layer_norms"], strict=True):
        for nm_attr, wt in ln_pair.items():
            nm = getattr(layer, nm_attr, None)
            if nm is not None and getattr(nm, "weight", None) is not None:
                nm.weight.data.copy_(wt.to(device=nm.weight.device, dtype=nm.weight.dtype))
    for w, st in zip(wraps, snap["wraps"], strict=True):
        b = w.base
        b.clear_eval_weight()
        w.codes_s.copy_(st["codes_s"].to(device=w.codes_s.device, dtype=w.codes_s.dtype))
        b.scales_init.copy_(st["scales_init"].to(device=b.scales_init.device, dtype=b.scales_init.dtype))
        b.scales_mult.data.copy_(st["scales_mult"].to(device=b.scales_mult.device, dtype=b.scales_mult.dtype))
        if b.bias is not None and st["bias"] is not None:
            b.bias.data.copy_(st["bias"].to(device=b.bias.device, dtype=b.bias.dtype))


def _eval_wt2_half_ppl(q_model: nn.Module, wt2_tokens: torch.Tensor, device: str) -> dict[str, Any]:
    """Evaluate exact WT2 Full & Half PPL with temporary CPU offload (`layer_stream=True`, < 3 GiB VRAM)."""
    _unwrap_model_matryoshka(q_model)
    q_model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        res = streamed_evaluate_perplexity(
            q_model,
            wt2_tokens,
            device=device,
            max_blocks=None,
            batch_size=2,
            layer_stream=True,
        )
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        q_model.to(device)
    return res


def _check_anytime_stop(stop_file: Path | None, t_start: float, wall_budget_sec: float) -> str | None:
    if stop_file is not None and stop_file.exists():
        return f"stop_file_triggered:{stop_file}"
    if wall_budget_sec > 0.0 and (time.perf_counter() - t_start) >= wall_budget_sec:
        return f"wall_budget_exceeded:{wall_budget_sec:.1f}s"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 6 (Branch 1B): Stop-Gradient Matryoshka K(4) Prefix QAT")
    ap.add_argument("--base-ckpt", type=Path, default=DEFAULT_BASE_CKPT)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B")
    ap.add_argument("--d-stages", type=int, default=3)
    ap.add_argument("--l-draft", type=int, default=21)
    ap.add_argument("--kappa-mode", choices=["ones", "rms"], default="ones")
    ap.add_argument("--lambda-draft", type=float, default=0.12)
    ap.add_argument("--lambda-draft-b", type=float, default=0.50)
    ap.add_argument("--stage-a-steps", type=int, default=30, help="Global Matryoshka P-step iterations")
    ap.add_argument("--stage-b-steps-per-layer", type=int, default=6, help="Per-active-layer discrete refinement steps")
    ap.add_argument("--stage-b-max-layers", type=int, default=8, help="Max active layers to refine in Stage B")
    ap.add_argument("--stage-b-projs", type=str, default="o_proj,down_proj", help="Projections refined in Stage B (keeps VRAM <= 8 GiB)")
    ap.add_argument("--stage-c-steps", type=int, default=12, help="Post-discrete FP8-locked polish steps")
    ap.add_argument("--microbatch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lm-head-chunk", type=int, default=128)
    ap.add_argument("--lr-scales", type=float, default=1.2e-3)
    ap.add_argument("--lr-norms", type=float, default=4.0e-4)
    ap.add_argument("--lr-gammas", type=float, default=1.0e-3)
    ap.add_argument("--lr-latent", type=float, default=1.5e-2)
    ap.add_argument("--max-wt2-delta", type=float, default=0.05)
    ap.add_argument("--val-full-kl-slack", type=float, default=0.008)
    ap.add_argument("--out-ckpt", type=Path, default=REPO_ROOT / "results" / "v2" / "ckpt_matryoshka_qat_d3_l21")
    ap.add_argument("--out-slm", type=Path, default=REPO_ROOT / "results" / "v2" / "qwen25_7b_k4_5st_2.56b_matryoshka_qat.slm")
    ap.add_argument("--out-report", type=Path, default=REPO_ROOT / "results" / "v2" / "stage6_matryoshka_qat_report.json")
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--wall-budget-sec", type=float, default=1800.0)
    ap.add_argument("--resume-state", type=Path, default=None)
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # 1. Fail-closed GPU quiescence + read-only holdout manifest verification
    quiescence = _check_gpu_quiescent()
    holdout_sha_before = _sha256_file(HOLDOUT_MANIFEST)
    base_manifest_sha = _sha256_file(args.base_ckpt / "manifest.json")

    lineage_obj = {
        "script": "stage6_matryoshka_k4_qat.py",
        "base_manifest_sha256": base_manifest_sha,
        "holdout_manifest_sha256": holdout_sha_before,
        "d_stages": args.d_stages,
        "l_draft": args.l_draft,
        "kappa_mode": args.kappa_mode,
        "lambda_draft": args.lambda_draft,
        "stage_a_steps": args.stage_a_steps,
        "stage_b_steps_per_layer": args.stage_b_steps_per_layer,
        "stage_c_steps": args.stage_c_steps,
        "max_wt2_delta": args.max_wt2_delta,
        "seed": SEED,
    }
    lineage_sha = hashlib.sha256(json.dumps(lineage_obj, sort_keys=True).encode("utf-8")).hexdigest()

    resume_path = args.resume_state or args.out_report.with_suffix(".state.json")
    print(
        f"[stage6] Starting Branch 1B Matryoshka QAT: d={args.d_stages}, L={args.l_draft}, "
        f"kappa={args.kappa_mode}, lambda={args.lambda_draft}, wall_budget={args.wall_budget_sec}s",
        flush=True,
    )
    print(f"[stage6] GPU quiescent: {quiescence}", flush=True)

    # 2. Load tokenizer + frozen holdout splits READ-ONLY
    from transformers import AutoTokenizer

    snap_path, model_rev = _resolve_model_path(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(snap_path, local_files_only=True)
    splits, splits_audit = load_splits_readonly(
        model_id=args.model_id,
        tokenizer=tokenizer,
        cache_root=args.cache_root,
        manifest_path=HOLDOUT_MANIFEST,
    )
    print(f"[stage6] Holdout splits verified READ-ONLY (overlap=0): {splits_audit['manifest_slug_used']}", flush=True)

    # 3. Load cached Top-128 sparse teacher shards
    shard_paths = sorted(args.teacher_dir.glob("train_shard_*.pt"))
    val_path = args.teacher_dir / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"Teacher shards missing in {args.teacher_dir}")
    stream = SparseTeacherShardStream(shard_paths=shard_paths, val_path=val_path)
    val_shard = stream.get_val_shard()
    assert val_shard is not None

    # 4. Load base packed 7B checkpoint onto CUDA
    device = "cuda"
    dev_t = torch.device(device)
    torch.cuda.reset_peak_memory_stats(dev_t)
    q_model, _base_manifest = _load_ckpt_lean(snap_path, args.base_ckpt, device=device)
    rot_tensors = _read_rotation_tensors_from_ckpt(args.base_ckpt)

    shared_cb: nn.Parameter = getattr(q_model, "_lattice_shared_codebook")
    shared_gm: nn.Parameter = getattr(q_model, "_lattice_shared_gammas")
    cb_orig_cpu = shared_cb.detach().cpu().clone()
    shared_cb.requires_grad_(False)  # CRITICAL: K(4) strictly frozen!
    shared_gm.requires_grad_(True)

    _, layers, final_norm, lm_head = _get_transformer_parts(q_model)
    num_layers = len(layers)
    draft_layer_mask = compute_draft_layer_mask(num_layers, args.l_draft)
    active_layer_indices = [i for i, fl in enumerate(draft_layer_mask) if fl]
    skipped_layer_indices = [i for i, fl in enumerate(draft_layer_mask) if not fl]
    print(
        f"[stage6] Layers={num_layers}, active={len(active_layer_indices)}, skipped={skipped_layer_indices}",
        flush=True,
    )

    # Freeze embed_tokens & lm_head
    embed, _, _, _ = _get_transformer_parts(q_model)
    for p in embed.parameters():
        p.requires_grad_(False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    # 5. Measure exact initial WT2 Half PPL before any mutation
    wt2_before = _eval_wt2_half_ppl(q_model, splits.wt2_tokens, device=device)
    wt2_half_before = float(wt2_before["ppl_second_half"])
    print(
        f"[stage6] Baseline WT2 Full={wt2_before['ppl']:.4f}, WT2 Half={wt2_half_before:.4f}",
        flush=True,
    )

    # Wrap linears for Matryoshka full/draft switching
    mode_state = MatryoshkaModeState(d_stages=args.d_stages, kappa_mode=args.kappa_mode)
    bases, wraps = _wrap_model_matryoshka(q_model, mode_state)
    for b in bases:
        b.train_codebook = False
        b.train_gammas = True
        b.fp8_ste = True

    # Baseline validation KL & top-1 agreement
    val_start = _evaluate_matryoshka_val(
        q_model, mode_state, draft_layer_mask, val_shard, dev_t, max_seqs=16, microbatch=2, chunk_tokens=args.lm_head_chunk
    )
    print(f"[stage6] Baseline val: {val_start}", flush=True)

    baseline_snap = _snapshot_trainable_cpu(q_model, wraps)
    stage_a_snap: dict[str, Any] | None = None
    best_valid_snap = baseline_snap
    best_valid_val = dict(val_start)
    best_valid_stage = "baseline"

    report: dict[str, Any] = {
        "schema_version": "spherelut_v2_stage6_matryoshka_qat_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_lineage_sha256": lineage_sha,
        "holdout_manifest_sha256_before": holdout_sha_before,
        "base_ckpt": str(args.base_ckpt),
        "base_manifest_sha256": base_manifest_sha,
        "d_stages": args.d_stages,
        "l_draft": args.l_draft,
        "kappa_mode": args.kappa_mode,
        "active_layers": active_layer_indices,
        "skipped_layers": skipped_layer_indices,
        "lambda_draft": args.lambda_draft,
        "quiescence_preflight": quiescence,
        "wt2_before": wt2_before,
        "val_start": val_start,
        "stages": {},
        "status": "running",
    }
    _atomic_write_json(resume_path, report)

    def _collect_p_params() -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        scale_ps: list[nn.Parameter] = []
        norm_bias_ps: list[nn.Parameter] = []
        gamma_ps: list[nn.Parameter] = [shared_gm]
        for b in bases:
            b.scales_mult.requires_grad_(True)
            scale_ps.append(b.scales_mult)
            if b.bias is not None:
                b.bias.requires_grad_(True)
                norm_bias_ps.append(b.bias)
        for layer in layers:
            for nm_attr in ("input_layernorm", "post_attention_layernorm"):
                nm = getattr(layer, nm_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    nm.weight.requires_grad_(True)
                    norm_bias_ps.append(nm.weight)
        if getattr(final_norm, "weight", None) is not None:
            final_norm.weight.requires_grad_(True)
            norm_bias_ps.append(final_norm.weight)
        shared_gm.requires_grad_(True)
        return scale_ps, norm_bias_ps, gamma_ps

    def _freeze_all_p_params() -> None:
        for b in bases:
            b.scales_mult.requires_grad_(False)
            if b.bias is not None:
                b.bias.requires_grad_(False)
        for layer in layers:
            for nm_attr in ("input_layernorm", "post_attention_layernorm"):
                nm = getattr(layer, nm_attr, None)
                if nm is not None and getattr(nm, "weight", None) is not None:
                    nm.weight.requires_grad_(False)
        if getattr(final_norm, "weight", None) is not None:
            final_norm.weight.requires_grad_(False)
        shared_gm.requires_grad_(False)

    tokens_trained = 0
    stopped_reason: str | None = None

    # ========================================================================
    # Stage A: Global Matryoshka Continuous P-Step (scales + norms + biases + gammas)
    # ========================================================================
    scale_ps, norm_bias_ps, gamma_ps = _collect_p_params()
    opt_s = _BF16StateAdamW(scale_ps, lr=args.lr_scales)
    opt_nb = _BF16StateAdamW(norm_bias_ps, lr=args.lr_norms)
    opt_g = _BF16StateAdamW(gamma_ps, lr=args.lr_gammas)
    all_p = scale_ps + norm_bias_ps + gamma_ps

    stage_a_log: list[dict[str, Any]] = []
    t_a0 = time.perf_counter()
    for step in range(args.stage_a_steps):
        stopped_reason = _check_anytime_stop(args.stop_file, t_start, args.wall_budget_sec)
        if stopped_reason is not None:
            break

        prog = float(step) / float(max(args.stage_a_steps - 1, 1))
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt_s.lr = args.lr_scales * lr_mult
        opt_nb.lr = args.lr_norms * lr_mult
        opt_g.lr = args.lr_gammas * lr_mult

        opt_s.zero_grad(set_to_none=True)
        opt_nb.zero_grad(set_to_none=True)
        opt_g.zero_grad(set_to_none=True)

        m_fkl = m_fce = m_dkl = m_ag = 0.0
        for _ in range(args.grad_accum):
            inp_c, tids_c, tlp_c, ttl_c = stream.next_batch(args.microbatch)
            inp_g = inp_c.to(device=dev_t, dtype=torch.long)
            tids_g = tids_c.to(device=dev_t)
            tlp_g = tlp_c.to(device=dev_t)
            ttl_g = ttl_c.to(device=dev_t)
            st = _matryoshka_step_forward_backward(
                q_model=q_model,
                mode_state=mode_state,
                draft_layer_mask=draft_layer_mask,
                input_ids=inp_g,
                topk_ids=tids_g,
                topk_logprobs=tlp_g,
                tail_logprob=ttl_g,
                kl_full_weight=1.0,
                ce_full_weight=0.05,
                lambda_draft=args.lambda_draft,
                grad_scale=1.0 / float(args.grad_accum),
                chunk_tokens=args.lm_head_chunk,
                do_backward=True,
            )
            m_fkl += st["full_kl"] / float(args.grad_accum)
            m_fce += st["full_ce"] / float(args.grad_accum)
            m_dkl += st["draft_kl"] / float(args.grad_accum)
            m_ag += st["top1_agree"] / float(args.grad_accum)
            tokens_trained += int(inp_g.numel())
            del inp_g, tids_g, tlp_g, ttl_g

        torch.nn.utils.clip_grad_norm_(all_p, 1.0)
        opt_s.step()
        opt_nb.step()
        opt_g.step()
        with torch.no_grad():
            for b in bases:
                b.scales_mult.clamp_(0.35, 2.5)
            shared_gm.clamp_(0.05, 3.0)

        if step in (0, args.stage_a_steps // 2, args.stage_a_steps - 1) or (step + 1) % 12 == 0:
            peak_gb = torch.cuda.max_memory_allocated(dev_t) / (1024.0**3)
            rec = {
                "step": step + 1,
                "full_kl": round(m_fkl, 4),
                "draft_kl": round(m_dkl, 4),
                "top1_agree": round(m_ag, 4),
                "peak_vram_gib": round(peak_gb, 3),
            }
            stage_a_log.append(rec)
            print(
                f"  [Stage A] step {step + 1}/{args.stage_a_steps} full_kl={m_fkl:.4f} "
                f"draft_kl={m_dkl:.4f} top1={m_ag:.4f} vram={peak_gb:.2f}GiB",
                flush=True,
            )

    del opt_s, opt_nb, opt_g
    gc.collect()
    torch.cuda.empty_cache()

    val_after_a = _evaluate_matryoshka_val(
        q_model, mode_state, draft_layer_mask, val_shard, dev_t, max_seqs=16, microbatch=2, chunk_tokens=args.lm_head_chunk
    )
    print(f"[stage6] After Stage A ({time.perf_counter() - t_a0:.1f}s): {val_after_a}", flush=True)
    report["stages"]["stage_a"] = {
        "wall_s": round(time.perf_counter() - t_a0, 2),
        "val": val_after_a,
        "log": stage_a_log,
    }
    if val_after_a["val_full_kl"] <= val_start["val_full_kl"] + args.val_full_kl_slack and (
        val_after_a["val_draft_kl"] < best_valid_val["val_draft_kl"]
    ):
        stage_a_snap = _snapshot_trainable_cpu(q_model, wraps)
        best_valid_snap = stage_a_snap
        best_valid_val = dict(val_after_a)
        best_valid_stage = "stage_a"
    _atomic_write_json(resume_path, report)

    if stopped_reason is not None:
        report["status"] = "interrupted"
        report["interrupt_reason"] = stopped_reason
        _atomic_write_json(resume_path, report)
        sys.exit(RC_STOPPED)

    # ========================================================================
    # Stage B: 1-Layer-at-a-Time Matryoshka Prefix/Suffix Discrete K(4) Refinement
    # ========================================================================
    _freeze_all_p_params()
    t_b0 = time.perf_counter()
    stage_b_layers_log: list[dict[str, Any]] = []
    accepted_layers = 0
    total_flipped_codes = 0
    total_checked_codes = 0

    # Fold scales before discrete pass so scales_init holds exact FP8 E4M3 scales
    for b in bases:
        b.fold_scales_into_fp8_init()

    val_cur = _evaluate_matryoshka_val(
        q_model, mode_state, draft_layer_mask, val_shard, dev_t, max_seqs=16, microbatch=2, chunk_tokens=args.lm_head_chunk
    )
    # Prioritize active layers adjacent to skipped layers first (highest residual-compensation leverage)
    stage_b_proj_set = {p.strip() for p in args.stage_b_projs.split(",") if p.strip()}
    skipped_set = set(skipped_layer_indices)
    ordered_active = sorted(
        active_layer_indices,
        key=lambda i: (0 if ((i - 1) in skipped_set or (i + 1) in skipped_set) else 1, i),
    )[: max(0, int(args.stage_b_max_layers))]

    for ord_idx, l_idx in enumerate(ordered_active):
        stopped_reason = _check_anytime_stop(args.stop_file, t_start, args.wall_budget_sec - 240.0)
        if stopped_reason is not None:
            print(f"[stage6] Stage B budget reserve reached ({stopped_reason}); moving to Stage C + export", flush=True)
            stopped_reason = None
            break

        layer = layers[l_idx]
        # Mount MatryoshkaDualLatentLinear ONLY on target residual projections (keeps peak VRAM <= 8 GiB!)
        mounted: list[tuple[Any, str, MatryoshkaPackedLinear, MatryoshkaDualLatentLinear]] = []
        lat_params: list[nn.Parameter] = []
        orig_codes_cpu: list[torch.Tensor] = []

        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                if pname not in stage_b_proj_set:
                    continue
                mod = getattr(cont, pname, None)
                if isinstance(mod, MatryoshkaPackedLinear):
                    dual = MatryoshkaDualLatentLinear(mod, mode_state)
                    setattr(cont, pname, dual)
                    mounted.append((cont, pname, mod, dual))
                    lat_params.extend([dual.u_pref, dual.u_suff])
                    orig_codes_cpu.append(mod.codes_s.detach().cpu().clone())

        opt_lat = _BF16StateAdamW(lat_params, lr=args.lr_latent)
        for st_i in range(args.stage_b_steps_per_layer):
            prog_l = float(st_i) / float(max(args.stage_b_steps_per_layer - 1, 1))
            opt_lat.lr = args.lr_latent * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog_l)))
            opt_lat.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                inp_c, tids_c, tlp_c, ttl_c = stream.next_batch(args.microbatch)
                inp_g = inp_c.to(device=dev_t, dtype=torch.long)
                tids_g = tids_c.to(device=dev_t)
                tlp_g = tlp_c.to(device=dev_t)
                ttl_g = ttl_c.to(device=dev_t)
                _matryoshka_step_forward_backward(
                    q_model=q_model,
                    mode_state=mode_state,
                    draft_layer_mask=draft_layer_mask,
                    input_ids=inp_g,
                    topk_ids=tids_g,
                    topk_logprobs=tlp_g,
                    tail_logprob=ttl_g,
                    kl_full_weight=1.0,
                    ce_full_weight=0.05,
                    lambda_draft=args.lambda_draft_b,
                    grad_scale=1.0 / float(args.grad_accum),
                    chunk_tokens=args.lm_head_chunk,
                    do_backward=True,
                )
                tokens_trained += int(inp_g.numel())
                del inp_g, tids_g, tlp_g, ttl_g
            torch.nn.utils.clip_grad_norm_(lat_params, 1.0)
            opt_lat.step()

        # Absorb (u_pref -> codes[:,:,:d], (u_pref+u_suff - w_pref_q) -> codes[:,:,d:]) via exact K(4) CD!
        d_st = args.d_stages
        cb_f32 = shared_cb.detach()
        gm_f32 = shared_gm.detach()
        layer_flips = 0
        layer_total = 0

        with torch.no_grad():
            for cont, pname, orig_wrap, dual in mounted:
                base_mod = orig_wrap.base
                c_pref_init = orig_wrap.codes_s[:d_st].permute(1, 2, 0).contiguous()
                c_suff_init = orig_wrap.codes_s[d_st:].permute(1, 2, 0).contiguous()
                c_pref_new, w_pref_q = _quantize_k4_stages_cd(
                    dual.u_pref.detach(),
                    cb_f32,
                    gm_f32[:d_st],
                    init_codes=c_pref_init,
                    cd_iters=2,
                )
                target_suff = (dual.u_pref.detach() + dual.u_suff.detach()) - w_pref_q
                c_suff_new, _ = _quantize_k4_stages_cd(
                    target_suff,
                    cb_f32,
                    gm_f32[d_st:],
                    init_codes=c_suff_init,
                    cd_iters=2,
                )
                new_codes_s = torch.cat([c_pref_new, c_suff_new], dim=-1).permute(2, 0, 1).contiguous()
                layer_flips += int((new_codes_s != orig_wrap.codes_s).sum().item())
                layer_total += int(new_codes_s.numel())
                orig_wrap.codes_s.copy_(new_codes_s)
                base_mod.clear_eval_weight()
                setattr(cont, pname, orig_wrap)
                del c_pref_init, c_suff_init, c_pref_new, w_pref_q, target_suff, c_suff_new, new_codes_s

        del opt_lat, lat_params, mounted
        gc.collect()
        torch.cuda.empty_cache()

        # Held-out validation gate for this layer's discrete flip
        val_try = _evaluate_matryoshka_val(
            q_model, mode_state, draft_layer_mask, val_shard, dev_t, max_seqs=16, microbatch=2, chunk_tokens=args.lm_head_chunk
        )
        accept = (val_try["val_draft_kl"] < val_cur["val_draft_kl"]) and (
            val_try["val_full_kl"] <= val_start["val_full_kl"] + args.val_full_kl_slack
        )
        if accept:
            val_cur = val_try
            accepted_layers += 1
            total_flipped_codes += layer_flips
            total_checked_codes += layer_total
            best_valid_snap = _snapshot_trainable_cpu(q_model, wraps)
            best_valid_val = dict(val_cur)
            best_valid_stage = f"stage_b_L{l_idx}"
        else:
            # Roll back discrete codes on this layer
            c_i = 0
            for cname in ("self_attn", "mlp"):
                cont = getattr(layer, cname, None)
                if cont is None:
                    continue
                for pname in PROJS:
                    if pname not in stage_b_proj_set:
                        continue
                    mod = getattr(cont, pname, None)
                    if isinstance(mod, MatryoshkaPackedLinear):
                        mod.codes_s.copy_(orig_codes_cpu[c_i].to(device=dev_t))
                        mod.base.clear_eval_weight()
                        c_i += 1
        del orig_codes_cpu

        peak_gb = torch.cuda.max_memory_allocated(dev_t) / (1024.0**3)
        l_rec = {
            "order": ord_idx + 1,
            "layer_idx": l_idx,
            "accepted": accept,
            "flip_pct": round(100.0 * layer_flips / max(layer_total, 1), 3),
            "val_full_kl": val_try["val_full_kl"],
            "val_draft_kl": val_try["val_draft_kl"],
            "val_top1_agree": val_try["val_top1_agree"],
            "peak_vram_gib": round(peak_gb, 3),
        }
        stage_b_layers_log.append(l_rec)
        print(
            f"  [Stage B {ord_idx + 1}/{len(ordered_active)}] L{l_idx:02d} "
            f"{'ACCEPT' if accept else 'REJECT'} flip={l_rec['flip_pct']:.2f}% "
            f"full_kl={val_try['val_full_kl']:.4f} draft_kl={val_try['val_draft_kl']:.4f} "
            f"top1={val_try['val_top1_agree']:.4f} vram={peak_gb:.2f}GiB",
            flush=True,
        )
        report["stages"]["stage_b"] = {
            "wall_s": round(time.perf_counter() - t_b0, 2),
            "accepted_layers": accepted_layers,
            "total_layers_tried": len(stage_b_layers_log),
            "flip_pct_accepted": round(100.0 * total_flipped_codes / max(total_checked_codes, 1), 3),
            "val_end": val_cur,
            "layers": stage_b_layers_log,
        }
        _atomic_write_json(resume_path, report)

    # ========================================================================
    # Stage C: Post-Discrete FP8-Locked Global Co-Adaptation Polish
    # ========================================================================
    t_c0 = time.perf_counter()
    if args.stage_c_steps > 0:
        scale_ps, norm_bias_ps, gamma_ps = _collect_p_params()
        opt_s = _BF16StateAdamW(scale_ps, lr=args.lr_scales * 0.5)
        opt_nb = _BF16StateAdamW(norm_bias_ps, lr=args.lr_norms * 0.5)
        opt_g = _BF16StateAdamW(gamma_ps, lr=args.lr_gammas * 0.5)
        all_p = scale_ps + norm_bias_ps + gamma_ps

        for step in range(args.stage_c_steps):
            if _check_anytime_stop(args.stop_file, t_start, args.wall_budget_sec - 120.0) is not None:
                break
            prog = float(step) / float(max(args.stage_c_steps - 1, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_s.lr = args.lr_scales * 0.5 * lr_mult
            opt_nb.lr = args.lr_norms * 0.5 * lr_mult
            opt_g.lr = args.lr_gammas * 0.5 * lr_mult

            opt_s.zero_grad(set_to_none=True)
            opt_nb.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                inp_c, tids_c, tlp_c, ttl_c = stream.next_batch(args.microbatch)
                inp_g = inp_c.to(device=dev_t, dtype=torch.long)
                tids_g = tids_c.to(device=dev_t)
                tlp_g = tlp_c.to(device=dev_t)
                ttl_g = ttl_c.to(device=dev_t)
                _matryoshka_step_forward_backward(
                    q_model=q_model,
                    mode_state=mode_state,
                    draft_layer_mask=draft_layer_mask,
                    input_ids=inp_g,
                    topk_ids=tids_g,
                    topk_logprobs=tlp_g,
                    tail_logprob=ttl_g,
                    kl_full_weight=1.0,
                    ce_full_weight=0.05,
                    lambda_draft=args.lambda_draft * 0.85,
                    grad_scale=1.0 / float(args.grad_accum),
                    chunk_tokens=args.lm_head_chunk,
                    do_backward=True,
                )
                tokens_trained += int(inp_g.numel())
                del inp_g, tids_g, tlp_g, ttl_g
            torch.nn.utils.clip_grad_norm_(all_p, 1.0)
            opt_s.step()
            opt_nb.step()
            opt_g.step()
            with torch.no_grad():
                for b in bases:
                    b.scales_mult.clamp_(0.35, 2.5)
                shared_gm.clamp_(0.05, 3.0)

        del opt_s, opt_nb, opt_g
        gc.collect()
        torch.cuda.empty_cache()

    for b in bases:
        b.fold_scales_into_fp8_init()

    val_after_c = _evaluate_matryoshka_val(
        q_model, mode_state, draft_layer_mask, val_shard, dev_t, max_seqs=16, microbatch=2, chunk_tokens=args.lm_head_chunk
    )
    print(f"[stage6] After Stage C ({time.perf_counter() - t_c0:.1f}s): {val_after_c}", flush=True)
    report["stages"]["stage_c"] = {"wall_s": round(time.perf_counter() - t_c0, 2), "val": val_after_c}

    if val_after_c["val_full_kl"] > val_start["val_full_kl"] + args.val_full_kl_slack or (
        val_after_c["val_draft_kl"] > best_valid_val["val_draft_kl"] + 0.002
    ):
        print(f"[stage6] Stage C regressed vs {best_valid_stage}; restoring best valid snapshot", flush=True)
        _restore_trainable_cpu(q_model, wraps, best_valid_snap)
        val_final = dict(best_valid_val)
    else:
        val_final = dict(val_after_c)
        best_valid_stage = "stage_c"

    # ========================================================================
    # Strict <= +0.05 WT2 Half PPL Rollback Guard + K(4) Zero-Drift Check
    # ========================================================================
    cb_max_drift = float((shared_cb.detach().cpu() - cb_orig_cpu).abs().max().item())
    assert cb_max_drift == 0.0, f"K(4) codebook drifted by {cb_max_drift}!"

    wt2_after = _eval_wt2_half_ppl(q_model, splits.wt2_tokens, device=device)
    wt2_half_after = float(wt2_after["ppl_second_half"])
    wt2_delta = wt2_half_after - wt2_half_before
    rolled_back = False

    if wt2_delta > args.max_wt2_delta:
        candidates: list[tuple[str, dict[str, Any], dict[str, float]]] = [
            (best_valid_stage, best_valid_snap, best_valid_val),
        ]
        if stage_a_snap is not None and best_valid_stage != "stage_a":
            candidates.append(("stage_a", stage_a_snap, val_after_a))
        candidates.append(("baseline", baseline_snap, val_start))

        for cand_name, cand_snap, cand_val in candidates:
            print(
                f"[stage6] WT2 Half guard triggered (delta={wt2_delta:+.4f} > +{args.max_wt2_delta:.4f}); "
                f"testing rollback candidate '{cand_name}'",
                flush=True,
            )
            _, wraps_re = _wrap_model_matryoshka(q_model, mode_state)
            _restore_trainable_cpu(q_model, wraps_re, cand_snap)
            _unwrap_model_matryoshka(q_model)
            wt2_after = _eval_wt2_half_ppl(q_model, splits.wt2_tokens, device=device)
            wt2_half_after = float(wt2_after["ppl_second_half"])
            wt2_delta = wt2_half_after - wt2_half_before
            rolled_back = True
            if wt2_delta <= args.max_wt2_delta:
                best_valid_stage = cand_name
                val_final = dict(cand_val)
                break
        if wt2_delta > args.max_wt2_delta:
            raise RuntimeError(
                f"Even baseline rollback exceeded WT2 delta guard: {wt2_delta:+.4f} > +{args.max_wt2_delta:.4f}"
            )

    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev_t) / (1024.0**3), 4)
    print(
        f"[stage6] FINAL: WT2 Half {wt2_half_before:.4f} -> {wt2_half_after:.4f} (delta={wt2_delta:+.4f}), "
        f"val_draft_kl {val_start['val_draft_kl']:.4f} -> {val_final['val_draft_kl']:.4f}, "
        f"val_top1 {val_start['val_top1_agree']:.4f} -> {val_final['val_top1_agree']:.4f}, "
        f"peak_vram={peak_vram_gib:.3f} GiB",
        flush=True,
    )

    # Save packed checkpoint (`lattice_llm_packed_ckpt_v1`)
    assert rot_tensors["signs_mlp"] is not None
    spec_out = {
        "kind": "sphere_mstage",
        "multishell": "K4-5st",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
    }
    ckpt_metrics = {
        "wt2_ppl": round(float(wt2_after["ppl"]), 4),
        "wt2_ppl_c2048_half": round(wt2_half_after, 4),
        "wt2_half_delta": round(wt2_delta, 4),
        "matryoshka_d_stages": args.d_stages,
        "matryoshka_l_draft": args.l_draft,
        "matryoshka_val_draft_kl_start": val_start["val_draft_kl"],
        "matryoshka_val_draft_kl_end": val_final["val_draft_kl"],
        "matryoshka_val_top1_start": val_start["val_top1_agree"],
        "matryoshka_val_top1_end": val_final["val_top1_agree"],
        "tokens_trained": tokens_trained,
        "peak_vram_gib": peak_vram_gib,
    }
    save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=args.out_ckpt,
        model_id=args.model_id,
        model_rev=model_rev,
        run_id=f"s6_k4_5st_matryoshka_d{args.d_stages}_l{args.l_draft}",
        spec=spec_out,
        signs_r1=rot_tensors["signs_r1"],
        signs_mlp=rot_tensors["signs_mlp"],
        probe_tokens=splits.probe_tokens,
        metrics=ckpt_metrics,
        cayley_r1=rot_tensors["cayley_r1"],
        cayley_r2=rot_tensors["cayley_r2"],
        trained_codebook_mirror_dir=None,
        device=device,
    )

    # Free GPU memory before exporting `.slm` v1 with `--with-kvhist --with-mips`
    stream.close()
    del q_model, best_valid_snap, baseline_snap, stage_a_snap
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[stage6] Exporting valid .slm v1 -> {args.out_slm} ...", flush=True)
    exp_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "export_slm_checkpoint.py"),
        "--ckpt",
        str(args.out_ckpt),
        "--out",
        str(args.out_slm),
        "--with-kvhist",
        "--with-mips",
        "--device",
        "cuda",
    ]
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, check=True)
    slm_export = json.loads(exp_proc.stdout)

    holdout_sha_after = _sha256_file(HOLDOUT_MANIFEST)
    assert holdout_sha_after == holdout_sha_before, "Holdout manifest mutated!"

    report.update(
        {
            "status": "completed",
            "selected_stage": best_valid_stage,
            "rolled_back_for_wt2_guard": rolled_back,
            "codebook_max_drift": cb_max_drift,
            "wt2_after": wt2_after,
            "wt2_half_delta": round(wt2_delta, 4),
            "val_final": val_final,
            "tokens_trained": tokens_trained,
            "peak_vram_gib": peak_vram_gib,
            "out_ckpt": str(args.out_ckpt),
            "out_slm": str(args.out_slm),
            "slm_export": slm_export,
            "holdout_manifest_sha256_after": holdout_sha_after,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        }
    )
    _atomic_write_json(args.out_report, report)
    _atomic_write_json(resume_path, report)
    print(f"[stage6] Complete! Report saved to {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
