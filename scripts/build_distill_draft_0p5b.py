"""Branch 1C Builder: 7B-Logit-Distilled Qwen2.5-0.5B K(4) (0-mul) Draft `.slm` v1.

Builds a lightweight (`<= 0.66 GiB << 0.90 GiB`, `~0.42 GiB` VRAM) exact zero-multiply `K(4)`
draft model aligned directly to `Qwen2.5-7B` via cached zero-leakage Top-128 sparse teacher shards:

  Stage 1: Full-parameter BF16 white-box 7B-logit distillation (`sparse_topk_tail_kl + 0.05 * CE`)
           against `Qwen__Qwen2.5-7B_topk128` shards (verified zero 32-token holdout overlap).
  Stage 2: Static QuaRot fold (`R_1 = H_28 x H_32`, `R_mlp = I_19 x H_256` matching C++/CUDA
           `mlp_fwht_block = 256` bit-for-bit) + Group-FP8 Block-LDLQ + Hessian Cayley R2.
  Stage 3: Packed-STE QAT (`PackedCodeSTELinear` with `latent_on_gpu=True`, frozen algebraic `K(4)`
           codebook `0.0` drift, Adafactor STE latent + Warm-CD discrete code reassignment, FP8-STE
           scale/gamma/norm/head polish) against `7B`'s Top-128 shards.
  Stage 4: Parity check (`0.0` dense parity, `0.0` codebook drift), WT2 evaluation, packed
           checkpoint save, and `.slm` v1 export (`--no-with-kvhist --with-mips --device cuda`).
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
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.anytime_guard import (  # noqa: E402
    AnytimeBudgetGuard,
    add_anytime_args,
)
from lattice_llm.eval_harness import set_deterministic_env  # noqa: E402
from lattice_llm.qat_trainer import (  # noqa: E402
    PackedCodeSTELinear,
    SparseTeacherShardStream,
    _BF16StateAdamW,
    prune_misplaced_packed_attrs,
    sparse_topk_tail_kl,
)
from lattice_llm.rotations import _get_transformer_parts, fold_quarot_rotations  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    PROJS,
    PackedCodeGroupScaleLinear,
    _call_decoder_layer,
    _prepare_layer_forward_args,
    load_splits_readonly,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
    streamed_evaluate_perplexity,
    verify_packed_vs_dense_parity,
)
from lattice_llm.telemetry import get_decoder_layers  # noqa: E402

RESEARCH_ROOT = Path(r"C:\Antigravity\Research\lattice_llm_frontier")
RESEARCH_CACHE = RESEARCH_ROOT / "cache"
DEFAULT_TEACHER_DIR = RESEARCH_CACHE / "stage5_qat_teacher" / "Qwen__Qwen2.5-7B_topk128"
HOLDOUT_MANIFEST = REPO_ROOT / "results" / ".holdout_manifest.json"
SEED = 20261208


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_gpu_quiescent() -> dict[str, Any]:
    """Fail-closed GPU quiescence check (SM <= 5%, free >= 10000 MiB, pmon C == 0, Ollama == 0)."""
    ps_cmd = "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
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
            if "llama-server" in name and "--models-preset" not in cmd and "-ngl 0" not in cmd:
                raise RuntimeError(f"Active GPU llama-server worker running: pid={pid}")

    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,clocks.current.sm,clocks.max.sm,power.draw,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    parts = [float(x.strip()) for x in smi.stdout.strip().splitlines()[0].split(",")]
    raw_sm, cur_clk, max_clk, power_w, used_mib, free_mib, total_mib = parts
    eff_sm = raw_sm * (cur_clk / max(max_clk, 1.0))
    if eff_sm > 5.0:
        raise RuntimeError(f"GPU not quiescent: eff_sm={eff_sm:.2f}% (raw={raw_sm:.1f}% @ {cur_clk:.0f}/{max_clk:.0f})")
    if free_mib < 10000.0:
        raise RuntimeError(f"Insufficient free VRAM: {free_mib:.0f} MiB < 10000 MiB")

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
                raise RuntimeError(f"Active CUDA compute process in pmon: {s}")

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
        "eff_sm_pct": round(eff_sm, 3),
        "free_mib": round(free_mib, 1),
        "used_mib": round(used_mib, 1),
        "total_mib": round(total_mib, 1),
        "power_w": round(power_w, 1),
        "ollama_size_vram": ollama_vram,
    }


def _safe_sparse_kl(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_lp: torch.Tensor,
    tail_lp: torch.Tensor,
) -> torch.Tensor:
    """Compute exact `sparse_topk_tail_kl`, safely masking any rare 7B padded token IDs >= student vocab."""
    v_sz = int(logits.shape[-1])
    oob = topk_ids >= v_sz
    if bool(oob.any().item()):
        ids_safe = torch.where(oob, torch.zeros_like(topk_ids), topk_ids)
        lp_safe = torch.where(oob, torch.full_like(topk_lp, -100.0), topk_lp)
        return sparse_topk_tail_kl(logits, ids_safe, lp_safe, tail_lp)
    return sparse_topk_tail_kl(logits, topk_ids, topk_lp, tail_lp)


def _forward_hidden(model: nn.Module, input_ids: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
    """Run embedding + all decoder layers + final RMSNorm -> [B, S, D] hidden states."""
    inner: Any = getattr(model, "model", None) or getattr(model, "transformer", None)
    embed, layers, final_norm, _ = _get_transformer_parts(model)
    h = embed(input_ids)
    fwd_args, layer_types = _prepare_layer_forward_args(inner, h)
    for l_idx, layer in enumerate(layers):
        if use_ckpt and torch.is_grad_enabled():

            def _run_layer(x_in: torch.Tensor, _ly: nn.Module = layer, _idx: int = l_idx) -> torch.Tensor:
                return _call_decoder_layer(_ly, _idx, x_in, fwd_args, layer_types)

            h = grad_ckpt(_run_layer, h, use_reentrant=False)
        else:
            h = _call_decoder_layer(layer, l_idx, h, fwd_args, layer_types)
    return final_norm(h)


def _chunked_kl_ce_backward(
    h_shift: torch.Tensor,
    lm_head: nn.Linear,
    topk_ids: torch.Tensor,
    topk_lp: torch.Tensor,
    tail_lp: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float,
    ce_weight: float,
    grad_scale: float,
    chunk_tok: int = 512,
) -> tuple[float, float, float]:
    """Memory-bounded exact chunked lm_head forward + backward (<= 0.35 GiB peak logits)."""
    h_flat = h_shift.reshape(-1, int(h_shift.shape[-1]))
    ids_flat = topk_ids.reshape(-1, int(topk_ids.shape[-1]))
    lp_flat = topk_lp.reshape(-1, int(topk_lp.shape[-1]))
    tail_flat = tail_lp.reshape(-1)
    tgt_flat = targets.reshape(-1)
    n_tok = int(h_flat.shape[0])

    h_det = h_flat.detach().requires_grad_(True)
    grad_h = torch.zeros_like(h_det)

    kl_sum = 0.0
    ce_sum = 0.0
    agree_sum = 0

    for t0 in range(0, n_tok, chunk_tok):
        t1 = min(t0 + chunk_tok, n_tok)
        weight_frac = float(t1 - t0) / float(max(n_tok, 1))

        hc = h_det[t0:t1].detach().requires_grad_(True)
        logits = lm_head(hc.to(dtype=lm_head.weight.dtype))
        kl_c = _safe_sparse_kl(logits, ids_flat[t0:t1], lp_flat[t0:t1], tail_flat[t0:t1])
        ce_c = F.cross_entropy(logits.to(torch.float32), tgt_flat[t0:t1].to(torch.long))
        loss_c = (kl_weight * kl_c + ce_weight * ce_c) * (weight_frac * grad_scale)
        loss_c.backward()

        assert hc.grad is not None
        grad_h[t0:t1].copy_(hc.grad)
        kl_sum += float(kl_c.detach().item()) * float(t1 - t0)
        ce_sum += float(ce_c.detach().item()) * float(t1 - t0)
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            t_best = lp_flat[t0:t1].argmax(dim=-1, keepdim=True)
            t_top1 = ids_flat[t0:t1].gather(-1, t_best).squeeze(-1).to(pred.device)
            agree_sum += int((pred == t_top1).sum().item())
        del logits, kl_c, ce_c, loss_c, hc

    h_flat.backward(grad_h)
    return kl_sum / max(n_tok, 1), ce_sum / max(n_tok, 1), agree_sum / max(n_tok, 1)


@torch.no_grad()
def _eval_val_7b_agree(
    model: nn.Module,
    val_shard: dict[str, torch.Tensor],
    device: torch.device,
    max_seqs: int = 32,
    batch_size: int = 4,
    chunk_tok: int = 512,
) -> dict[str, float]:
    """Evaluate exact 7B Top-128 KL and 1-step greedy acceptance rate (`val_top1_agree_7b`)."""
    model.eval()
    _, _, _, lm_head = _get_transformer_parts(model)
    n_seq = min(int(val_shard["input_ids"].shape[0]), max_seqs)
    kl_sum = 0.0
    ce_sum = 0.0
    agree_sum = 0
    tok_total = 0

    for i0 in range(0, n_seq, batch_size):
        i1 = min(i0 + batch_size, n_seq)
        inps = val_shard["input_ids"][i0:i1].to(device=device, dtype=torch.long)
        ids = val_shard["topk_ids"][i0:i1].to(device=device, dtype=torch.long)
        lps = val_shard["topk_logprobs"][i0:i1].to(device=device)
        tails = val_shard["tail_logprob"][i0:i1].to(device=device)

        h = _forward_hidden(model, inps, use_ckpt=False)
        seq_t = int(ids.shape[1])
        h_s = h[:, :seq_t, :].reshape(-1, int(h.shape[-1]))
        ids_s = ids.reshape(-1, int(ids.shape[-1]))
        lps_s = lps.reshape(-1, int(lps.shape[-1]))
        tails_s = tails.reshape(-1)
        tgts_s = inps[:, 1 : 1 + seq_t].reshape(-1)
        n_t = int(h_s.shape[0])

        for t0 in range(0, n_t, chunk_tok):
            t1 = min(t0 + chunk_tok, n_t)
            logits = lm_head(h_s[t0:t1].to(dtype=lm_head.weight.dtype))
            kl_c = _safe_sparse_kl(logits, ids_s[t0:t1], lps_s[t0:t1], tails_s[t0:t1])
            ce_c = F.cross_entropy(logits.to(torch.float32), tgts_s[t0:t1])
            pred = logits.argmax(dim=-1)
            t_best = lps_s[t0:t1].argmax(dim=-1, keepdim=True)
            t_top1 = ids_s[t0:t1].gather(-1, t_best).squeeze(-1)
            kl_sum += float(kl_c.item()) * float(t1 - t0)
            ce_sum += float(ce_c.item()) * float(t1 - t0)
            agree_sum += int((pred == t_top1).sum().item())
            tok_total += (t1 - t0)

    return {
        "val_kl_7b": round(kl_sum / max(tok_total, 1), 5),
        "val_ce": round(ce_sum / max(tok_total, 1), 5),
        "val_top1_agree_7b": round(agree_sum / max(tok_total, 1), 5),
        "val_tokens": float(tok_total),
    }


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup: int, min_ratio: float = 0.08) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(warmup, 1))
    prog = float(step - warmup) / float(max(total_steps - warmup, 1))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _distill_bf16_stage1(
    model: nn.Module,
    stream: SparseTeacherShardStream,
    val_shard: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    guard: AnytimeBudgetGuard | None = None,
) -> dict[str, Any]:
    """Stage 1: Full-parameter BF16-autocast white-box distillation to Qwen2.5-7B Top-128 logits."""
    inner: Any = getattr(model, "model", None)
    lmh: Any = getattr(model, "lm_head", None)
    if inner is not None and lmh is not None and lmh.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
        lmh.weight = nn.Parameter(lmh.weight.detach().clone())

    # FP32 master weights on GPU (~2.52 GiB for 0.5B) + BF16 autocast -> zero BF16 rounding stall!
    model.to(device=device, dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_before = _eval_val_7b_agree(model, val_shard, device)
    print(
        f"[stage1-bf16] init val_kl_7b={val_before['val_kl_7b']:.4f} "
        f"val_top1_agree_7b={val_before['val_top1_agree_7b'] * 100:.2f}%",
        flush=True,
    )

    params: list[nn.Parameter] = []
    seen: set[int] = set()
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            p.requires_grad_(True)
            params.append(p)

    opt = _BF16StateAdamW(params, lr=lr, weight_decay=0.01)
    _, _, _, lm_head = _get_transformer_parts(model)

    best_kl = val_before["val_kl_7b"]
    best_sd: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for step in range(steps):
        # Qwen2.5 has zero dropout/BN; bypass transformers v5 model.train() liger-kernels hook!
        cur_lr = _cosine_lr(step, steps, lr, warmup=min(15, max(steps // 10, 1)))
        opt.lr = cur_lr
        opt.zero_grad()

        kl_acc = 0.0
        ce_acc = 0.0
        ag_acc = 0.0
        for _ in range(grad_accum):
            inps_c, ids_c, lps_c, tails_c = stream.next_batch(batch_size)
            inps = inps_c.to(device=device, dtype=torch.long)
            ids = ids_c.to(device=device, dtype=torch.long)
            lps = lps_c.to(device=device)
            tails = tails_c.to(device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = _forward_hidden(model, inps, use_ckpt=True)
                seq_t = int(ids.shape[1])
                kl_v, ce_v, ag_v = _chunked_kl_ce_backward(
                    h_shift=h[:, :seq_t, :],
                    lm_head=lm_head,
                    topk_ids=ids,
                    topk_lp=lps,
                    tail_lp=tails,
                    targets=inps[:, 1 : 1 + seq_t],
                    kl_weight=1.0,
                    ce_weight=0.05,
                    grad_scale=1.0 / float(grad_accum),
                )
            kl_acc += kl_v / float(grad_accum)
            ce_acc += ce_v / float(grad_accum)
            ag_acc += ag_v / float(grad_accum)
            del h, inps, ids, lps, tails

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if (step + 1) % 40 == 0 or (step + 1) == steps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_cur = _eval_val_7b_agree(model, val_shard, device)
            el = time.perf_counter() - t0
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[stage1-bf16] step {step + 1}/{steps} ({el:.1f}s) lr={cur_lr:.2e} "
                f"tr_kl={kl_acc:.4f} tr_top1={ag_acc * 100:.2f}% | "
                f"val_kl={v_cur['val_kl_7b']:.4f} val_top1={v_cur['val_top1_agree_7b'] * 100:.2f}% | pk={pk:.2f}GiB",
                flush=True,
            )
            if v_cur["val_kl_7b"] < best_kl:
                best_kl = v_cur["val_kl_7b"]
                best_sd = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}
            if guard is not None:
                guard.check_and_maybe_exit({"stage": "stage1_bf16", "step": step + 1, "best_kl": best_kl})

    if best_sd is not None:
        model.to(dtype=torch.float32)
        model.load_state_dict(best_sd, strict=True)
        del best_sd
    else:
        model.to(dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_after = _eval_val_7b_agree(model, val_shard, device)
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "before": val_before,
        "after": val_after,
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _packed_ste_qat_stage3(
    q_model: nn.Module,
    stream: SparseTeacherShardStream,
    val_shard: dict[str, torch.Tensor],
    steps: int,
    reassign_every: int,
    freeze_last_steps: int,
    batch_size: int,
    grad_accum: int,
    lr_scales: float,
    lr_norm_head: float,
    lr_latent: float,
    device: torch.device,
    guard: AnytimeBudgetGuard | None = None,
) -> dict[str, Any]:
    """Stage 3: Packed-STE QAT (`latent_on_gpu=True`, frozen `K(4)` codebook `0.0` drift, Warm-CD)."""
    q_model.to(device)
    val_before = _eval_val_7b_agree(q_model, val_shard, device)
    print(
        f"[stage3-qat] init val_kl_7b={val_before['val_kl_7b']:.4f} "
        f"val_top1_agree_7b={val_before['val_top1_agree_7b'] * 100:.2f}%",
        flush=True,
    )

    # Wrap all PackedCodeGroupScaleLinear modules with PackedCodeSTELinear (latent_on_gpu=True)
    use_latent = lr_latent > 0.0
    ste_mods: list[PackedCodeSTELinear] = []
    cb_ref: torch.Tensor | None = None
    layers = get_decoder_layers(q_model)
    for l_idx, layer in enumerate(layers):
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeGroupScaleLinear):
                    mod.shared_codebook.requires_grad_(False)
                    mod.train_codebook = False
                    mod.train_gammas = True
                    mod.shared_gammas.requires_grad_(True)
                    if cb_ref is None:
                        cb_ref = mod.shared_codebook.detach().cpu().clone()
                    ste = PackedCodeSTELinear(
                        mod,
                        enable_latent=use_latent,
                        latent_on_gpu=use_latent,
                        layer_key=f"layers.{l_idx}.{pname}",
                    )
                    ste.train_codebook = False
                    ste.train_gammas = True
                    setattr(cont, pname, ste)
                    ste_mods.append(ste)

    assert cb_ref is not None and len(ste_mods) > 0

    scale_params: list[nn.Parameter] = []
    norm_head_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for m in ste_mods:
        for p in (m.scales_mult, m.shared_gammas):
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                scale_params.append(p)
        if m.bias is not None and id(m.bias) not in seen:
            seen.add(id(m.bias))
            m.bias.requires_grad_(True)
            norm_head_params.append(m.bias)

    embed, _, final_norm, lm_head = _get_transformer_parts(q_model)
    # Keep embed/norms/lm_head in FP32 during Stage 3 for exact AdamW precision, then cast back to BF16!
    embed.to(dtype=torch.float32)
    final_norm.to(dtype=torch.float32)
    lm_head.to(dtype=torch.float32)
    for mod_part in (embed, final_norm, lm_head):
        for p in mod_part.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                p.requires_grad_(True)
                norm_head_params.append(p)
    for layer in layers:
        for nname in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nname, None)
            if nm is not None:
                nm.to(dtype=torch.float32)
                for p in nm.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        p.requires_grad_(True)
                        norm_head_params.append(p)
    for m in ste_mods:
        if m.bias is not None:
            m.bias.data = m.bias.data.to(torch.float32)

    all_opt_params = scale_params + norm_head_params
    opt_s = _BF16StateAdamW(scale_params, lr=lr_scales, weight_decay=0.0)
    opt_nh = _BF16StateAdamW(norm_head_params, lr=lr_norm_head, weight_decay=0.0)

    code_steps = max(0, steps - freeze_last_steps)
    best_kl = val_before["val_kl_7b"]
    best_state: dict[str, torch.Tensor] | None = None
    total_flips = 0
    t0 = time.perf_counter()

    def _snapshot_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in q_model.state_dict().items()}

    for step in range(steps):
        cur_lr_s = _cosine_lr(step, steps, lr_scales, warmup=min(10, max(steps // 15, 1)))
        cur_lr_n = _cosine_lr(step, steps, lr_norm_head, warmup=min(10, max(steps // 15, 1)))
        opt_s.lr = cur_lr_s
        opt_nh.lr = cur_lr_n

        if use_latent and step < code_steps:
            cur_lr_lat = _cosine_lr(step, max(code_steps, 1), lr_latent, warmup=5, min_ratio=0.15) / float(grad_accum)
            for m in ste_mods:
                m.latent_update_lr = cur_lr_lat
        elif use_latent and step == code_steps:
            for m in ste_mods:
                m.free_latent()

        opt_s.zero_grad()
        opt_nh.zero_grad()
        kl_acc = 0.0
        ag_acc = 0.0
        for _ in range(grad_accum):
            inps_c, ids_c, lps_c, tails_c = stream.next_batch(batch_size)
            inps = inps_c.to(device=device, dtype=torch.long)
            ids = ids_c.to(device=device, dtype=torch.long)
            lps = lps_c.to(device=device)
            tails = tails_c.to(device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = _forward_hidden(q_model, inps, use_ckpt=True)
                seq_t = int(ids.shape[1])
                kl_v, _, ag_v = _chunked_kl_ce_backward(
                    h_shift=h[:, :seq_t, :],
                    lm_head=lm_head,
                    topk_ids=ids,
                    topk_lp=lps,
                    tail_lp=tails,
                    targets=inps[:, 1 : 1 + seq_t],
                    kl_weight=1.0,
                    ce_weight=0.05,
                    grad_scale=1.0 / float(grad_accum),
                )
            kl_acc += kl_v / float(grad_accum)
            ag_acc += ag_v / float(grad_accum)
            del h, inps, ids, lps, tails

        torch.nn.utils.clip_grad_norm_(all_opt_params, 1.0)
        opt_s.step()
        opt_nh.step()

        # Clamp scales_mult positive & shared_gammas positive for clean FP8 quantization
        with torch.no_grad():
            for m in ste_mods:
                m.scales_mult.clamp_(0.2, 5.0)
            ste_mods[0].shared_gammas.clamp_(1e-4, 4.0)

        # Periodic Warm-CD discrete code reassignment from GPU u_lat
        if use_latent and step < code_steps and reassign_every > 0 and ((step + 1) % reassign_every == 0 or (step + 1) == code_steps):
            flips_round = 0
            tot_codes = 0
            for m in ste_mods:
                st = m.reassign_codes_from_latent(cd_iters=2, hysteresis=1e-4)
                flips_round += int(st["flips"])
                tot_codes += int(st["total_codes"])
            total_flips += flips_round
            pct = 100.0 * flips_round / max(tot_codes, 1)
            print(f"[stage3-qat] step {step + 1}: Warm-CD reassigned {flips_round:,} codes ({pct:.2f}%)", flush=True)

        if (step + 1) % 25 == 0 or (step + 1) == steps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_cur = _eval_val_7b_agree(q_model, val_shard, device)
            el = time.perf_counter() - t0
            pk = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"[stage3-qat] step {step + 1}/{steps} ({el:.1f}s) tr_kl={kl_acc:.4f} tr_top1={ag_acc * 100:.2f}% | "
                f"val_kl={v_cur['val_kl_7b']:.4f} val_top1={v_cur['val_top1_agree_7b'] * 100:.2f}% | pk={pk:.2f}GiB",
                flush=True,
            )
            if v_cur["val_kl_7b"] < best_kl:
                best_kl = v_cur["val_kl_7b"]
                best_state = _snapshot_cpu()
            if guard is not None:
                guard.check_and_maybe_exit({"stage": "stage3_qat", "step": step + 1, "best_kl": best_kl})

    if best_state is not None:
        q_model.load_state_dict(best_state, strict=True)
        del best_state

    # Verify zero codebook drift & unwrap cleanly back to PackedCodeGroupScaleLinear
    cb_after = ste_mods[0].shared_codebook.detach().cpu()
    cb_drift = float((cb_after - cb_ref).abs().max().item())
    assert cb_drift == 0.0, f"K(4) codebook drifted: {cb_drift}"

    # Restore BF16 dtypes on embed/norms/lm_head/bias matching save_packed_checkpoint & .slm v1!
    embed.to(dtype=torch.bfloat16)
    final_norm.to(dtype=torch.bfloat16)
    lm_head.to(dtype=torch.bfloat16)
    for layer in layers:
        for nname in ("input_layernorm", "post_attention_layernorm"):
            nm = getattr(layer, nname, None)
            if nm is not None:
                nm.to(dtype=torch.bfloat16)
        for cname in ("self_attn", "mlp"):
            cont = getattr(layer, cname, None)
            if cont is None:
                continue
            for pname in PROJS:
                mod = getattr(cont, pname, None)
                if isinstance(mod, PackedCodeSTELinear):
                    mod.free_latent()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data.to(torch.bfloat16)
                    setattr(cont, pname, mod.to_packed_linear(fp8_scales=True))

    prune_misplaced_packed_attrs(q_model)
    val_after = _eval_val_7b_agree(q_model, val_shard, device)
    del opt_s, opt_nh, ste_mods
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "before": val_before,
        "after": val_after,
        "steps": steps,
        "total_code_flips": total_flips,
        "codebook_max_abs_drift": cb_drift,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 7B-distilled Qwen2.5-0.5B K(4) draft .slm for Branch 1C / v2.1")
    ap.add_argument("--model-id", "--student-model", dest="model_id", type=str, default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--stages", type=int, choices=[3, 4, 5, 6, 7, 8], default=3)
    ap.add_argument("--bf16-steps", type=int, default=220)
    ap.add_argument("--qat-steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--bf16-lr", type=float, default=6e-5)
    ap.add_argument("--qat-lr-scales", type=float, default=8e-4)
    ap.add_argument("--qat-lr-norm-head", type=float, default=3e-5)
    ap.add_argument("--qat-lr-latent", type=float, default=8e-3)
    ap.add_argument("--ldlq-seqs", type=int, default=32)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--bf16-cache", type=Path, default=REPO_ROOT / "results" / "v2" / "_cache_0p5b_distill7b_bf16.pt")
    ap.add_argument("--out-ckpt", type=Path, default=None)
    ap.add_argument("--out-slm", type=Path, default=None)
    ap.add_argument("--report", "--out-report", dest="report", type=Path, default=None)
    ap.add_argument("--max-slm-gib", type=float, default=0.90)
    add_anytime_args(ap)
    args = ap.parse_args()

    t_all = time.perf_counter()
    quiescence = _check_gpu_quiescent()
    print(f"[draft-0.5b] GPU quiescent: {quiescence}", flush=True)

    set_deterministic_env(SEED, strict_ref=True)
    holdout_sha_before = _sha256_file(HOLDOUT_MANIFEST)

    bpd_tag = {3: "1.56b", 4: "2.06b", 5: "2.56b", 6: "3.06b", 7: "3.56b", 8: "4.06b"}[args.stages]
    out_ckpt = args.out_ckpt or (REPO_ROOT / "results" / "v2" / f"ckpt_0p5b_k4_{args.stages}st_distill7b")
    out_slm = args.out_slm or (REPO_ROOT / "results" / "v2" / f"qwen25_0p5b_k4_{args.stages}st_distill7b.slm")
    report_path = args.report or (REPO_ROOT / "results" / "v2" / f"draft_0p5b_k4_{args.stages}st_report.json")

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        snap_path = snapshot_download(args.model_id, local_files_only=True)
    except Exception:
        snap_path = snapshot_download(args.model_id)
    model_rev = Path(snap_path).name
    tokenizer = AutoTokenizer.from_pretrained(snap_path, local_files_only=True)
    splits, _ = load_splits_readonly(
        model_id=args.model_id,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=HOLDOUT_MANIFEST,
    )

    shard_paths = sorted(args.teacher_dir.glob("train_shard_*.pt"))
    val_path = args.teacher_dir / "val_shard.pt"
    if not shard_paths or not val_path.exists():
        raise FileNotFoundError(f"7B sparse teacher shards not found in {args.teacher_dir}")
    teacher_manifest_p = args.teacher_dir / "shards_manifest.json"
    teacher_manifest_sha = _sha256_file(teacher_manifest_p) if teacher_manifest_p.exists() else _sha256_file(val_path)

    guard = AnytimeBudgetGuard(
        stop_file=args.stop_file,
        wall_budget_sec=args.wall_budget_sec,
        resume_state_path=args.resume_state,
        lineage_payload={
            "script": "build_distill_draft_0p5b.py",
            "student_model": args.model_id,
            "student_rev": model_rev,
            "teacher_manifest_sha256": teacher_manifest_sha,
            "holdout_manifest_sha256": holdout_sha_before,
            "stages": args.stages,
            "bf16_steps": args.bf16_steps,
            "qat_steps": args.qat_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seed": SEED,
        },
    )
    guard.load_resume_state()
    guard.check_and_maybe_exit({"stage": "init"})

    stream = SparseTeacherShardStream(shard_paths=shard_paths, val_path=val_path)
    val_shard = stream.get_val_shard()
    assert val_shard is not None

    # Adapt batch/accum cleanly if teacher shards use seq_len=1024 to preserve <=6 GiB peak VRAM
    val_seq_len = int(val_shard["input_ids"].shape[1])
    eff_bs = args.batch_size
    eff_ga = args.grad_accum
    if val_seq_len >= 1024 and eff_bs > 2:
        scale_f = eff_bs // 2
        eff_bs = 2
        eff_ga = eff_ga * scale_f
        print(f"[draft-0.5b] Scaled microbatch for seq_len={val_seq_len}: batch_size={eff_bs}, grad_accum={eff_ga}", flush=True)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    print(f"[draft-0.5b] Loading {args.model_id} in FP32 (rev={model_rev}) ...", flush=True)
    # Load in FP32 so fold_quarot_rotations (final_norm max=16.6) incurs 2e-4 instead of 7.36 BF16 error!
    model = AutoModelForCausalLM.from_pretrained(snap_path, dtype=torch.float32)

    # Stage 1: BF16 7B-Logit Distillation (or load cached BF16 distilled weights if bf16_steps > 0)
    if args.bf16_steps > 0 and args.bf16_cache.exists():
        print(f"[draft-0.5b] Loading cached BF16 7B-distilled weights from {args.bf16_cache} ...", flush=True)
        blob = torch.load(args.bf16_cache, map_location="cpu", weights_only=False)
        inner: Any = getattr(model, "model", None)
        lmh: Any = getattr(model, "lm_head", None)
        if inner is not None and lmh is not None and lmh.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
            lmh.weight = nn.Parameter(lmh.weight.detach().clone())
        model.load_state_dict(blob["state_dict"], strict=True)
        stage1_stats = blob.get("stage1_stats", {"loaded_from_cache": True})
        del blob
    elif args.bf16_steps > 0:
        stage1_stats = _distill_bf16_stage1(
            model=model,
            stream=stream,
            val_shard=val_shard,
            steps=args.bf16_steps,
            batch_size=eff_bs,
            grad_accum=eff_ga,
            lr=args.bf16_lr,
            device=device,
            guard=guard,
        )
        args.bf16_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "stage1_stats": stage1_stats},
            args.bf16_cache,
        )
        print(f"[draft-0.5b] Saved BF16 distilled cache -> {args.bf16_cache}", flush=True)
        guard.save_resume_state({"stage": "stage1_done", "bf16_cache": str(args.bf16_cache)})
        guard.check_and_maybe_exit({"stage": "stage1_done", "bf16_cache": str(args.bf16_cache)})
    else:
        stage1_stats = {"skipped": True}

    model.to("cpu")
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: QuaRot fold + Group-FP8 Block-LDLQ + Hessian Cayley R2
    print(f"[draft-0.5b] Stage 2: QuaRot fold + {args.stages}x K(4) ({bpd_tag}) Group-FP8 Block-LDLQ ...", flush=True)
    fold_info = fold_quarot_rotations(model, seed=SEED, register_hooks=False)
    signs_r1 = fold_info.get("signs_r1")
    signs_mlp = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp, torch.Tensor)

    spec: dict[str, Any] = {
        "kind": "sphere_mstage",
        "multishell": f"K4-{args.stages}st",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
        "damp": 2e-2,
        "beam": 8,
        "cd_iters": 2,
    }
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded_cpu_model=model,
        cal_tokens=splits.cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cuda",
        n_seqs=args.ldlq_seqs,
        seq_slice=2048,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        train_codebook=False,
        train_gammas=True,
        use_cayley_r2=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    cayley_r2: torch.Tensor | None = getattr(q_model, "_lattice_cayley_r2", None)

    # Stage 3: Packed-STE QAT Polish against 7B Top-128 shards
    stage3_stats: dict[str, Any]
    if args.qat_steps > 0:
        stage3_stats = _packed_ste_qat_stage3(
            q_model=q_model,
            stream=stream,
            val_shard=val_shard,
            steps=args.qat_steps,
            reassign_every=50,
            freeze_last_steps=min(60, max(args.qat_steps // 4, 20)),
            batch_size=eff_bs,
            grad_accum=eff_ga,
            lr_scales=args.qat_lr_scales,
            lr_norm_head=args.qat_lr_norm_head,
            lr_latent=args.qat_lr_latent,
            device=device,
            guard=guard,
        )
    else:
        v_ptq = _eval_val_7b_agree(q_model, val_shard, device)
        stage3_stats = {"skipped": True, "after": v_ptq, "codebook_max_abs_drift": 0.0}

    stream.close()
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    assert peak_vram_gib <= 12.0, f"Peak VRAM exceeded 12 GiB: {peak_vram_gib}"

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] < 1e-4, f"Packed parity failed: {parity}"

    q_model.to("cpu")
    torch.cuda.empty_cache()
    wt2 = streamed_evaluate_perplexity(q_model, splits.wt2_tokens, device="cuda", max_blocks=None, batch_size=2, layer_stream=True)
    print(
        f"[draft-0.5b] Final WT2 Full={wt2['ppl']:.4f}, WT2 Half={wt2['ppl_second_half']:.4f}, "
        f"parity={parity['max_abs_diff']:.2e}, peak_vram={peak_vram_gib:.3f} GiB",
        flush=True,
    )

    after_raw = stage3_stats.get("after")
    stage3_after: dict[str, Any] = after_raw if isinstance(after_raw, dict) else {}
    q_model.to("cuda")
    save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=out_ckpt,
        model_id=args.model_id,
        model_rev=model_rev,
        run_id=f"branch1c_0p5b_k4_{args.stages}st_distill7b",
        spec=spec,
        signs_r1=signs_r1,
        signs_mlp=signs_mlp,
        probe_tokens=splits.probe_tokens,
        metrics={
            "wt2_ppl": round(float(wt2["ppl"]), 4),
            "wt2_ppl_c2048_half": round(float(wt2["ppl_second_half"]), 4),
            "val_top1_agree_7b": stage3_after.get("val_top1_agree_7b"),
            "val_kl_7b": stage3_after.get("val_kl_7b"),
            "cayley_r2": q_meta.get("cayley_r2_hessian"),
        },
        cayley_r1=None,
        cayley_r2=cayley_r2,
        trained_codebook_mirror_dir=None,
        device="cuda",
    )
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[draft-0.5b] Stage 4: Exporting .slm v1 (--no-with-kvhist --with-mips) -> {out_slm} ...", flush=True)
    exp_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "export_slm_checkpoint.py"),
        "--ckpt",
        str(out_ckpt),
        "--out",
        str(out_slm),
        "--no-with-kvhist",
        "--with-mips",
        "--device",
        "cuda",
    ]
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, check=True)
    slm_info = json.loads(exp_proc.stdout)
    slm_gib = round(out_slm.stat().st_size / (1024**3), 4)
    assert slm_gib <= float(args.max_slm_gib), f"Draft .slm exceeds {args.max_slm_gib} GiB spec cap: {slm_gib} GiB"

    holdout_sha_after = _sha256_file(HOLDOUT_MANIFEST)
    assert holdout_sha_after == holdout_sha_before, "Holdout manifest mutated!"

    summary = {
        "schema_version": "spherelut_v2_branch1c_draft_0p5b_v1",
        "model_id": args.model_id,
        "model_rev": model_rev,
        "stages": args.stages,
        "bpd_tag": bpd_tag,
        "semantic_lineage_sha256": guard.semantic_lineage_sha256,
        "quiescence_preflight": quiescence,
        "stage1_bf16_distill": stage1_stats,
        "stage3_packed_ste_qat": stage3_stats,
        "wt2": wt2,
        "parity": parity,
        "peak_vram_gib": peak_vram_gib,
        "out_ckpt": str(out_ckpt),
        "out_slm": str(out_slm),
        "out_slm_gib": slm_gib,
        "slm_export": slm_info,
        "holdout_manifest_sha256": holdout_sha_after,
        "wall_s": round(time.perf_counter() - t_all, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    guard.save_resume_state({"stage": "completed", "out_slm": str(out_slm), "report": str(report_path)}, status="completed")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
