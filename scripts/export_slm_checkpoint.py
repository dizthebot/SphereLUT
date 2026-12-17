"""Export Stage 5.1/5.2 packed checkpoints to standalone SphereLUT Model v1 (.slm) binaries.

SLM1 binary format matches `runtime/slm_format.hpp` byte-for-byte:
- 256-byte fixed header (`SLM1\\0\\0\\0\\0`, version=1, flags, offsets, fixed model config, SHA-256)
- UTF-8 JSON manifest header
- 64-byte aligned 128-byte tensor directory entries
- 64-byte aligned little-endian raw tensor payloads
- Full-file SHA-256 over `bytes[0..224) || bytes[256..EOF)` so any 1-byte tamper fails on load.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.codebooks import load_codebook  # noqa: E402
from lattice_llm.quantizers import load_or_train_multishell  # noqa: E402

SLM_MAGIC = b"SLM1\x00\x00\x00\x00"
SLM_VERSION = 1

FLAG_HAS_KVHIST = 1 << 0
FLAG_HAS_MIPS = 1 << 1
FLAG_EXACT_K4_FWHT = 1 << 2
FLAG_CAYLEY_R2_FOLDED = 1 << 3
FLAG_HAS_QK_NORM = 1 << 4
FLAG_TIED_EMBEDDINGS = 1 << 5

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_U8 = 3
DTYPE_I8 = 4
DTYPE_FP8_E4M3FN = 5
DTYPE_I32 = 6

ALIGN_BYTES = 64

# Canonical projection short names in SLM tensors
PROJ_MAP: tuple[tuple[str, str], ...] = (
    ("q_proj", "q"),
    ("k_proj", "k"),
    ("v_proj", "v"),
    ("o_proj", "o"),
    ("gate_proj", "gate"),
    ("up_proj", "up"),
    ("down_proj", "down"),
)


def _align_up(offset: int, align: int = ALIGN_BYTES) -> int:
    return (offset + align - 1) & ~(align - 1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hadamard_matrix_ortho(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(n))).contiguous()


def _block128_fwht(x: torch.Tensor, signs: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 128 == 0, f"hidden_size {d} must be divisible by 128"
    y = x.reshape(-1, d) * signs.unsqueeze(0)
    y = torch.matmul(y.reshape(-1, d // 128, 128), h128)
    return y.reshape(orig_shape)


@torch.no_grad()
def _build_mips_optlr32_index(
    lm_head_bf16: torch.Tensor,
    rank: int = 32,
    k_stages: int = 2,
    top_k: int = 512,
    device: str = "cpu",
    parity_refs_path: Path | None = None,
    final_norm_w: torch.Tensor | None = None,
    rms_eps: float = 1e-6,
) -> tuple[dict[str, tuple[int, tuple[int, ...], bytes]], dict[str, Any]]:
    """Build OptLR32 1.0b K(4) MIPS lm_head index (mean-centered + rank-32 INT8 + 2-stage K(4))."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    vocab_size, hidden_size = int(lm_head_bf16.shape[0]), int(lm_head_bf16.shape[1])
    assert hidden_size % 128 == 0
    g_cnt = hidden_size // 16

    w_f32 = lm_head_bf16.to(device=dev, dtype=torch.float32)

    # 1. Exact shift-invariant mean centering
    mu = w_f32.mean(dim=0)  # [D]
    w_c = w_f32 - mu.unsqueeze(0)

    # 2. Rank-r top subspace extraction (Frobenius-optimal right singular vectors of W_c)
    gram = torch.zeros((hidden_size, hidden_size), device=dev, dtype=torch.float32)
    chunk_g = 16384
    for v0 in range(0, vocab_size, chunk_g):
        wb = w_c[v0 : min(v0 + chunk_g, vocab_size)]
        gram.addmm_(wb.T, wb)
    gram.div_(float(vocab_size))
    gram = 0.5 * (gram + gram.T)
    _, evecs = torch.linalg.eigh(gram)
    b_r = evecs.flip(1)[:, :rank].contiguous()  # [D, r]

    p_r = torch.empty((vocab_size, rank), device=dev, dtype=torch.float32)
    for v0 in range(0, vocab_size, chunk_g):
        v1 = min(v0 + chunk_g, vocab_size)
        p_r[v0:v1] = torch.matmul(w_c[v0:v1], b_r)

    p_sc_f32 = (p_r.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.float16).to(torch.float32)
    p_i8 = torch.round(p_r / p_sc_f32).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    p_sc_f16 = p_sc_f32.squeeze(-1).to(torch.float16).contiguous()
    b_r_f16 = b_r.to(torch.float16).contiguous()
    b_r_eff = b_r_f16.to(torch.float32)

    # 3. Block-128 randomized Hadamard rotation for residual incoherence
    gen = torch.Generator(device="cpu").manual_seed(20260503)
    rot_signs = (torch.randint(0, 2, (hidden_size,), generator=gen, dtype=torch.int32).to(torch.float32) * 2.0 - 1.0).to(
        dev
    )
    h128 = _hadamard_matrix_ortho(128, dev)

    # 4. 2-stage K(4) antipodal encoding (1.0 bpd) with 1 coordinate-descent refinement pass
    c_k4_raw, _ = load_codebook("K4")
    c_k4 = c_k4_raw.to(device=dev, dtype=torch.float32).contiguous()  # [128, 16]
    c_k4_t = c_k4.t().contiguous()  # [16, 128]
    gammas_tuple = tuple(0.75**t for t in range(k_stages))
    c_rms = math.sqrt(sum(g * g for g in gammas_tuple))
    target_gain = math.sqrt(16.0) / max(c_rms, 1e-8)

    codes_u8 = torch.empty((vocab_size, g_cnt, k_stages), device="cpu", dtype=torch.uint8)
    row_beta_f16 = torch.empty((vocab_size,), device="cpu", dtype=torch.float16)

    chunk_e = 4096
    for v0 in range(0, vocab_size, chunk_e):
        v1 = min(v0 + chunk_e, vocab_size)
        p_deq = p_i8[v0:v1].to(torch.float32) * p_sc_f32[v0:v1]
        w_res = w_c[v0:v1] - torch.matmul(p_deq, b_r_eff.T)
        w_rot = _block128_fwht(w_res, rot_signs, h128)  # [C, D]

        r_rms = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        s_init = r_rms * target_gain  # [C, 1]
        wn = (w_rot / s_init).reshape(-1, 16)  # [C*G, 16]

        stage_idx: list[torch.Tensor] = []
        stage_sgn: list[torch.Tensor] = []
        stage_vec: list[torch.Tensor] = []
        rem = wn.clone()
        for t in range(k_stages):
            gt = gammas_tuple[t]
            dots = torch.matmul(rem, c_k4_t)  # [C*G, 128]
            idx = dots.abs().argmax(dim=-1)
            best = dots.gather(1, idx.unsqueeze(-1)).squeeze(-1)
            sgn = torch.where(best < 0.0, -1.0, 1.0)
            vec = c_k4[idx] * (sgn * gt).unsqueeze(-1)
            rem = rem - vec
            stage_idx.append(idx)
            stage_sgn.append(sgn)
            stage_vec.append(vec)

        # 1 coordinate-descent refinement pass across all stages
        if k_stages >= 2:
            for t in range(k_stages):
                gt = gammas_tuple[t]
                rem = rem + stage_vec[t]
                dots = torch.matmul(rem, c_k4_t)
                idx = dots.abs().argmax(dim=-1)
                best = dots.gather(1, idx.unsqueeze(-1)).squeeze(-1)
                sgn = torch.where(best < 0.0, -1.0, 1.0)
                vec = c_k4[idx] * (sgn * gt).unsqueeze(-1)
                rem = rem - vec
                stage_idx[t] = idx
                stage_sgn[t] = sgn
                stage_vec[t] = vec

        rec = (wn - rem).reshape(v1 - v0, hidden_size)
        ip_wr = (w_rot * rec).sum(dim=-1)
        rec_n2 = (rec * rec).sum(dim=-1).clamp_min(1e-12)
        beta = (ip_wr / rec_n2).to(torch.float16)
        row_beta_f16[v0:v1] = beta.cpu()

        for t in range(k_stages):
            neg_bit = (stage_sgn[t] < 0.0).to(torch.uint8) << 7
            cb_u8 = stage_idx[t].to(torch.uint8) | neg_bit
            codes_u8[v0:v1, :, t] = cb_u8.reshape(v1 - v0, g_cnt).cpu()

    # Optional sanity check of Stage-1 recall@top_k on parity_refs hidden states
    recall_info: dict[str, Any] = {}
    if parity_refs_path is not None and parity_refs_path.exists() and final_norm_w is not None:
        with safe_open(str(parity_refs_path), framework="pt", device="cpu") as pf:
            if "layer_hidden_states" in pf.keys():
                hs_last = pf.get_tensor("layer_hidden_states")[-1].reshape(-1, hidden_size).to(dev, torch.float32)
                fn_w = final_norm_w.to(dev, torch.float32)
                inv_rms = torch.rsqrt(hs_last.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
                h_norm = hs_last * inv_rms * fn_w.unsqueeze(0)  # [N, D]
                exact_logits = torch.matmul(h_norm, w_f32.T)
                exact_top1 = exact_logits.argmax(dim=-1)  # [N]

                # Stage-1 approximate scores
                mu_term = torch.matmul(h_norm, mu).unsqueeze(-1)  # [N, 1]
                h_lr = torch.matmul(h_norm, b_r_eff)  # [N, r]
                h_rot = _block128_fwht(h_norm, rot_signs, h128)  # [N, D]
                h_lut = torch.matmul(h_rot.reshape(-1, g_cnt, 16), c_k4_t)  # [N, G, 128]
                n_tok = int(h_norm.shape[0])
                s1 = torch.empty((n_tok, vocab_size), device=dev, dtype=torch.float32)
                for v0 in range(0, vocab_size, 16384):
                    v1 = min(v0 + 16384, vocab_size)
                    lr_sc = torch.matmul(h_lr, (p_i8[v0:v1].to(torch.float32) * p_sc_f32[v0:v1]).T)
                    c_blk = codes_u8[v0:v1].to(dev)
                    k4_acc = torch.zeros((n_tok, v1 - v0), device=dev, dtype=torch.float32)
                    for t in range(k_stages):
                        gt = gammas_tuple[t]
                        ct = c_blk[:, :, t]
                        idx_t = (ct & 0x7F).to(torch.long)  # [C, G]
                        sgn_t = torch.where((ct & 0x80) != 0, -gt, gt).to(torch.float32)  # [C, G]
                        # Gather LUT: h_lut [N, G, 128] -> gather idx_t^T [G, C]
                        # Expand cleanly over G chunks
                        for g_i in range(g_cnt):
                            vals = h_lut[:, g_i, idx_t[:, g_i]]  # [N, C]
                            k4_acc.add_(vals * sgn_t[:, g_i].unsqueeze(0))
                    beta_c = row_beta_f16[v0:v1].to(dev, torch.float32).unsqueeze(0)
                    s1[:, v0:v1] = mu_term + lr_sc + k4_acc * beta_c

                _, topk_ids = torch.topk(s1, k=min(top_k, vocab_size), dim=-1)
                hit_top1 = (topk_ids == exact_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
                recall_info = {
                    "probe_tokens": n_tok,
                    "top_k": top_k,
                    "top1_in_topk_recall": round(float(hit_top1), 6),
                }

    gammas_arr = np.asarray(gammas_tuple, dtype=np.float32)
    tensors_out: dict[str, tuple[int, tuple[int, ...], bytes]] = {
        "mips.mu": (DTYPE_F32, (hidden_size,), mu.detach().cpu().numpy().astype("<f4", copy=False).tobytes()),
        "mips.lr_B": (
            DTYPE_F16,
            (hidden_size, rank),
            b_r_f16.detach().cpu().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes(),
        ),
        "mips.lr_P_i8": (DTYPE_I8, (vocab_size, rank), p_i8.detach().cpu().numpy().astype("i1", copy=False).tobytes()),
        "mips.lr_P_scale": (
            DTYPE_F16,
            (vocab_size,),
            p_sc_f16.detach().cpu().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes(),
        ),
        "mips.rot_signs": (
            DTYPE_F32,
            (hidden_size,),
            rot_signs.detach().cpu().numpy().astype("<f4", copy=False).tobytes(),
        ),
        "mips.codes": (
            DTYPE_U8,
            (vocab_size, g_cnt, k_stages),
            codes_u8.numpy().astype("u1", copy=False).tobytes(),
        ),
        "mips.gammas": (DTYPE_F32, (k_stages,), gammas_arr.astype("<f4", copy=False).tobytes()),
        "mips.row_beta": (
            DTYPE_F16,
            (vocab_size,),
            row_beta_f16.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes(),
        ),
    }

    index_bytes = sum(len(v[2]) for v in tensors_out.values())
    meta_out = {
        "enabled": True,
        "variant": "OptLR32_K4_1.0b",
        "rank": rank,
        "k_stages": k_stages,
        "gammas": list(gammas_tuple),
        "top_k": top_k,
        "rot_mode": "block128_fwht",
        "index_mib": round(index_bytes / (1024.0 * 1024.0), 3),
        "build_wall_s": round(time.perf_counter() - t0, 2),
        "parity_probe_recall": recall_info,
    }
    return tensors_out, meta_out


def _tensor_to_raw(t: torch.Tensor, target_dtype: int) -> bytes:
    tc = t.detach().cpu().contiguous()
    if target_dtype == DTYPE_F32:
        return tc.to(torch.float32).numpy().astype("<f4", copy=False).tobytes()
    if target_dtype == DTYPE_F16:
        return tc.to(torch.float16).view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
    if target_dtype == DTYPE_BF16:
        return tc.to(torch.bfloat16).view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
    if target_dtype in (DTYPE_U8, DTYPE_FP8_E4M3FN):
        return tc.to(torch.uint8).numpy().astype("u1", copy=False).tobytes()
    if target_dtype == DTYPE_I8:
        return tc.to(torch.int8).numpy().astype("i1", copy=False).tobytes()
    if target_dtype == DTYPE_I32:
        return tc.to(torch.int32).numpy().astype("<i4", copy=False).tobytes()
    raise ValueError(f"Unsupported SLM dtype id: {target_dtype}")


def export_slm(
    ckpt_dir: Path,
    out_path: Path,
    with_kvhist: bool = True,
    with_mips: bool = False,
    mips_rank: int = 32,
    mips_k_stages: int = 2,
    mips_top_k: int = 512,
    device: str = "cpu",
    verify_input_sha256: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    manifest_path = ckpt_dir / "manifest.json"
    weights_path = ckpt_dir / "packed_weights.safetensors"
    if not manifest_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint missing manifest.json or packed_weights.safetensors in {ckpt_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify_input_sha256:
        expected_sha = manifest.get("files", {}).get("packed_weights.safetensors", {}).get("sha256")
        if expected_sha:
            actual_sha = _sha256_file(weights_path)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Input packed_weights.safetensors SHA-256 mismatch: expected={expected_sha} got={actual_sha}"
                )

    cfg = manifest["config"]
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_q_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or (hidden_size // num_q_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    d_block = int(manifest["d_block"])
    m_stages = int(manifest["m_stages"])
    group_size = int(manifest["group_size"])
    bpd_eff = float(manifest["bpd_eff"])

    # Determine online MLP FWHT block size (exact match with streaming_7b.fast_kronecker_hadamard;
    # capped at 512 to match CUDA smem[512] in runtime/spherelut_sm89_decode.cu).
    if intermediate_size == 18944:
        mlp_fwht_block = 512
    elif intermediate_size == 11008:
        mlp_fwht_block = 256
    elif (intermediate_size & (intermediate_size - 1)) == 0:
        mlp_fwht_block = min(intermediate_size, 512)
    else:
        # Largest power-of-2 factor up to 512
        blk = 512
        while blk > 1 and (intermediate_size % blk) != 0:
            blk //= 2
        mlp_fwht_block = blk

    # Tensor registry: list of (name, dtype_id, shape_tuple, raw_bytes)
    tensor_records: list[tuple[str, int, tuple[int, ...], bytes]] = []
    flags = 0
    if manifest.get("rotations", {}).get("has_cayley_r2", False):
        flags |= FLAG_CAYLEY_R2_FOLDED

    c_k4_alg, _ = load_codebook("K4")
    c_k4_np = c_k4_alg.cpu().numpy().astype(np.float32)

    lm_head_bf16: torch.Tensor | None = None
    final_norm_f32: torch.Tensor | None = None
    codebook_size = 128
    is_tied_embeddings = False
    has_qk_norm = False

    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())

        cb_t = f.get_tensor("shared_codebook").to(torch.float32).contiguous()
        codebook_size = int(cb_t.shape[0])
        assert int(cb_t.shape[1]) == d_block
        is_exact_k4 = False
        if cb_t.shape == c_k4_alg.shape:
            max_k4_diff = float(np.max(np.abs(cb_t.numpy() - c_k4_np)))
            is_exact_k4 = max_k4_diff <= 1e-6
        if is_exact_k4:
            flags |= FLAG_EXACT_K4_FWHT

        gm_t = f.get_tensor("shared_gammas").to(torch.float32).contiguous()
        assert int(gm_t.shape[0]) == m_stages
        signs_mlp_t = f.get_tensor("signs_mlp").to(torch.float32).contiguous()
        assert int(signs_mlp_t.shape[0]) == intermediate_size
        embed_t = f.get_tensor("embed_tokens.weight").to(torch.bfloat16).contiguous()
        if "lm_head.weight" in all_keys:
            lm_head_bf16 = f.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()
            if (
                bool(cfg.get("tie_word_embeddings", False))
                and lm_head_bf16.shape == embed_t.shape
                and bool(torch.equal(lm_head_bf16, embed_t))
            ):
                is_tied_embeddings = True
                flags |= FLAG_TIED_EMBEDDINGS
        else:
            lm_head_bf16 = embed_t
            is_tied_embeddings = True
            flags |= FLAG_TIED_EMBEDDINGS
        final_norm_f32 = f.get_tensor("model.norm.weight").to(torch.float32).contiguous()

        tensor_records.append(("shared_codebook", DTYPE_F32, tuple(int(x) for x in cb_t.shape), _tensor_to_raw(cb_t, DTYPE_F32)))
        tensor_records.append(("shared_gammas", DTYPE_F32, tuple(int(x) for x in gm_t.shape), _tensor_to_raw(gm_t, DTYPE_F32)))
        tensor_records.append(("signs_mlp", DTYPE_F32, tuple(int(x) for x in signs_mlp_t.shape), _tensor_to_raw(signs_mlp_t, DTYPE_F32)))
        tensor_records.append(("embed_tokens.weight", DTYPE_BF16, tuple(int(x) for x in embed_t.shape), _tensor_to_raw(embed_t, DTYPE_BF16)))
        if not is_tied_embeddings:
            tensor_records.append(("lm_head.weight", DTYPE_BF16, tuple(int(x) for x in lm_head_bf16.shape), _tensor_to_raw(lm_head_bf16, DTYPE_BF16)))
        tensor_records.append(("model.norm.weight", DTYPE_F32, tuple(int(x) for x in final_norm_f32.shape), _tensor_to_raw(final_norm_f32, DTYPE_F32)))

        qk_norm_layers = 0
        for l_idx in range(num_layers):
            n_attn = f.get_tensor(f"layers.{l_idx}.input_layernorm.weight").to(torch.float32).contiguous()
            n_mlp = f.get_tensor(f"layers.{l_idx}.post_attention_layernorm.weight").to(torch.float32).contiguous()
            tensor_records.append((f"L{l_idx}.norm_attn", DTYPE_F32, (hidden_size,), _tensor_to_raw(n_attn, DTYPE_F32)))
            tensor_records.append((f"L{l_idx}.norm_mlp", DTYPE_F32, (hidden_size,), _tensor_to_raw(n_mlp, DTYPE_F32)))

            qn_key = (
                f"layers.{l_idx}.self_attn.q_norm.weight"
                if f"layers.{l_idx}.self_attn.q_norm.weight" in all_keys
                else (f"layers.{l_idx}.q_norm.weight" if f"layers.{l_idx}.q_norm.weight" in all_keys else None)
            )
            kn_key = (
                f"layers.{l_idx}.self_attn.k_norm.weight"
                if f"layers.{l_idx}.self_attn.k_norm.weight" in all_keys
                else (f"layers.{l_idx}.k_norm.weight" if f"layers.{l_idx}.k_norm.weight" in all_keys else None)
            )
            if (qn_key is None) != (kn_key is None):
                raise ValueError(f"Layer {l_idx} has only one of q_norm/k_norm (qn={qn_key}, kn={kn_key})")
            if qn_key is not None and kn_key is not None:
                qn_t = f.get_tensor(qn_key).to(torch.float32).contiguous()
                kn_t = f.get_tensor(kn_key).to(torch.float32).contiguous()
                if tuple(int(x) for x in qn_t.shape) != (head_dim,) or tuple(int(x) for x in kn_t.shape) != (head_dim,):
                    raise ValueError(
                        f"Layer {l_idx} q_norm/k_norm shape mismatch: qn={tuple(qn_t.shape)} kn={tuple(kn_t.shape)} expected=({head_dim},)"
                    )
                tensor_records.append((f"L{l_idx}.q_norm", DTYPE_F32, (head_dim,), _tensor_to_raw(qn_t, DTYPE_F32)))
                tensor_records.append((f"L{l_idx}.k_norm", DTYPE_F32, (head_dim,), _tensor_to_raw(kn_t, DTYPE_F32)))
                qk_norm_layers += 1

            for pname, pshort in PROJ_MAP:
                k_codes = f"layers.{l_idx}.{pname}.codes"
                k_sc8 = f"layers.{l_idx}.{pname}.scales_fp8_u8"
                k_sc16 = f"layers.{l_idx}.{pname}.scales_fp16"
                k_bias = f"layers.{l_idx}.{pname}.bias"

                c_t = f.get_tensor(k_codes).to(torch.uint8).contiguous()
                if k_sc8 in all_keys:
                    sc8_t = f.get_tensor(k_sc8).to(torch.uint8).contiguous()
                else:
                    sc16_t = f.get_tensor(k_sc16).to(torch.float32)
                    sc8_t = sc16_t.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()

                tensor_records.append((f"L{l_idx}.{pshort}.codes", DTYPE_U8, tuple(int(x) for x in c_t.shape), _tensor_to_raw(c_t, DTYPE_U8)))
                tensor_records.append((f"L{l_idx}.{pshort}.scales", DTYPE_FP8_E4M3FN, tuple(int(x) for x in sc8_t.shape), _tensor_to_raw(sc8_t, DTYPE_FP8_E4M3FN)))
                if k_bias in all_keys:
                    b_t = f.get_tensor(k_bias).to(torch.float32).contiguous()
                    tensor_records.append((f"L{l_idx}.{pshort}.bias", DTYPE_F32, tuple(int(x) for x in b_t.shape), _tensor_to_raw(b_t, DTYPE_F32)))

        if qk_norm_layers == num_layers and num_layers > 0:
            has_qk_norm = True
            flags |= FLAG_HAS_QK_NORM
        elif qk_norm_layers != 0:
            raise ValueError(f"Partial q_norm/k_norm across layers: {qk_norm_layers}/{num_layers}")

    # Optional KV-hist 2.0b metadata (8D-MultiShell-128 codebook + gammas [1.0, 0.62], 4 sink tokens)
    kv_sink_tokens = 0
    kv_d_block = 0
    kv_m_stages = 0
    kvhist_meta: dict[str, Any] = {"enabled": False}
    if with_kvhist:
        flags |= FLAG_HAS_KVHIST
        cs_kv, g_kv, _ = load_or_train_multishell(
            "8D-MultiShell-128",
            cache_dir=REPO_ROOT / "results" / "codebooks_trained",
            device="cpu",
        )
        kv_cb = cs_kv[0].detach().cpu().to(torch.float32).contiguous()  # [128, 8]
        kv_gm_list = [float(x) for x in g_kv]
        kv_gm = torch.tensor(kv_gm_list, dtype=torch.float32)
        kv_sink_tokens = 4
        kv_d_block = int(kv_cb.shape[1])
        kv_m_stages = len(kv_gm_list)
        tensor_records.append(("kv.codebook", DTYPE_F32, tuple(int(x) for x in kv_cb.shape), _tensor_to_raw(kv_cb, DTYPE_F32)))
        tensor_records.append(("kv.gammas", DTYPE_F32, (kv_m_stages,), _tensor_to_raw(kv_gm, DTYPE_F32)))
        kvhist_meta = {
            "enabled": True,
            "codec": "ms8d_2.0b",
            "d_block": kv_d_block,
            "m_stages": kv_m_stages,
            "gammas": kv_gm_list,
            "sink_tokens": kv_sink_tokens,
            "pre_rotated_v": True,
            "rope_kbias_analytical_split": True,
        }

    # Optional OptLR32 1.0b MIPS lm_head index
    mips_meta: dict[str, Any] = {"enabled": False}
    eff_mips_rank = 0
    eff_mips_k = 0
    eff_mips_topk = 0
    if with_mips:
        assert lm_head_bf16 is not None and final_norm_f32 is not None
        flags |= FLAG_HAS_MIPS
        eff_mips_rank = mips_rank
        eff_mips_k = mips_k_stages
        eff_mips_topk = mips_top_k
        parity_refs_p = ckpt_dir / "fp16_parity_refs.safetensors"
        mips_tensors, mips_meta = _build_mips_optlr32_index(
            lm_head_bf16=lm_head_bf16,
            rank=mips_rank,
            k_stages=mips_k_stages,
            top_k=mips_top_k,
            device=device,
            parity_refs_path=parity_refs_p if parity_refs_p.exists() else None,
            final_norm_w=final_norm_f32,
            rms_eps=rms_norm_eps,
        )
        for tname, (tdtype, tshape, tbytes) in mips_tensors.items():
            tensor_records.append((tname, tdtype, tshape, tbytes))

    # Build JSON manifest header
    header_json_obj = {
        "schema_version": "slm_v1",
        "model_id": manifest.get("model_id", ""),
        "model_slug": manifest.get("model_slug", ""),
        "run_id": manifest.get("run_id", ckpt_dir.name),
        "codebook_name": manifest.get("codebook_name", ""),
        "is_exact_k4_fwht": is_exact_k4,
        "has_qk_norm": has_qk_norm,
        "tied_embeddings": is_tied_embeddings,
        "head_dim": head_dim,
        "q_dim": num_q_heads * head_dim,
        "d_block": d_block,
        "m_stages": m_stages,
        "group_size": group_size,
        "bpd_eff": bpd_eff,
        "config": cfg,
        "kvhist": kvhist_meta,
        "mips": mips_meta,
        "source_packed_weights_sha256": manifest.get("files", {}).get("packed_weights.safetensors", {}).get("sha256", ""),
        "metrics": manifest.get("metrics", {}),
    }
    header_json_bytes = (json.dumps(header_json_obj, indent=2) + "\n").encode("utf-8")

    # Compute exact layout offsets
    header_json_offset = 256
    tensor_table_offset = _align_up(header_json_offset + len(header_json_bytes), ALIGN_BYTES)
    num_tensors = len(tensor_records)
    tensor_table_size = num_tensors * 128
    payload_offset = _align_up(tensor_table_offset + tensor_table_size, ALIGN_BYTES)

    # Assign 64-byte aligned offsets to each tensor
    cur_off = payload_offset
    table_blobs: list[bytes] = []
    tensor_offsets: list[int] = []
    for name, dt, shape, raw in tensor_records:
        cur_off = _align_up(cur_off, ALIGN_BYTES)
        tensor_offsets.append(cur_off)
        name_b = name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
        name_padded = name_b + b"\x00" * (64 - len(name_b))
        shp4 = list(shape) + [0] * (4 - len(shape))
        entry = struct.pack(
            "<64sII4QQQQ",
            name_padded,
            dt,
            len(shape),
            shp4[0],
            shp4[1],
            shp4[2],
            shp4[3],
            cur_off,
            len(raw),
            0,
        )
        assert len(entry) == 128
        table_blobs.append(entry)
        cur_off += len(raw)

    total_file_size = _align_up(cur_off, ALIGN_BYTES)
    payload_bytes = total_file_size - payload_offset

    # Pack first 224 bytes of header (before file_sha256[32])
    hdr_prefix = struct.pack(
        "<8sII6Q18I3f3I64s",
        SLM_MAGIC,
        SLM_VERSION,
        flags,
        header_json_offset,
        len(header_json_bytes),
        tensor_table_offset,
        num_tensors,
        payload_offset,
        payload_bytes,
        num_layers,
        hidden_size,
        intermediate_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        vocab_size,
        d_block,
        m_stages,
        group_size,
        codebook_size,
        mlp_fwht_block,
        eff_mips_rank,
        eff_mips_k,
        eff_mips_topk,
        kv_sink_tokens,
        kv_d_block,
        kv_m_stages,
        rms_norm_eps,
        rope_theta,
        bpd_eff,
        0,
        0,
        0,
        b"\x00" * 64,
    )
    assert len(hdr_prefix) == 224, f"Expected 224-byte header prefix, got {len(hdr_prefix)}"

    # Stream write to temp file while computing exact full-file SHA-256
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    sha = hashlib.sha256()
    sha.update(hdr_prefix)

    with tmp_path.open("wb") as f:
        # Placeholder 256-byte header (rewritten at end with final SHA-256)
        f.write(hdr_prefix)
        f.write(b"\x00" * 32)

        def _write_and_hash(chunk: bytes) -> None:
            if chunk:
                f.write(chunk)
                sha.update(chunk)

        _write_and_hash(header_json_bytes)
        pad1 = tensor_table_offset - (header_json_offset + len(header_json_bytes))
        _write_and_hash(b"\x00" * pad1)

        for tb in table_blobs:
            _write_and_hash(tb)

        pad2 = payload_offset - (tensor_table_offset + tensor_table_size)
        _write_and_hash(b"\x00" * pad2)

        pos = payload_offset
        for idx, (_, _, _, raw) in enumerate(tensor_records):
            target_off = tensor_offsets[idx]
            if target_off > pos:
                _write_and_hash(b"\x00" * (target_off - pos))
                pos = target_off
            _write_and_hash(raw)
            pos += len(raw)

        if total_file_size > pos:
            _write_and_hash(b"\x00" * (total_file_size - pos))
            pos = total_file_size

        assert pos == total_file_size
        digest = sha.digest()
        f.seek(224)
        f.write(digest)
        f.flush()

    os.replace(tmp_path, out_path)
    wall_s = time.perf_counter() - t_start

    summary = {
        "out_path": str(out_path),
        "file_bytes": total_file_size,
        "file_gib": round(total_file_size / (1024.0**3), 4),
        "num_tensors": num_tensors,
        "sha256": digest.hex(),
        "is_exact_k4_fwht": is_exact_k4,
        "has_qk_norm": has_qk_norm,
        "tied_embeddings": is_tied_embeddings,
        "head_dim": head_dim,
        "q_dim": num_q_heads * head_dim,
        "with_kvhist": with_kvhist,
        "with_mips": with_mips,
        "mips_meta": mips_meta,
        "wall_s": round(wall_s, 2),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Stage 5 packed checkpoint to standalone .slm binary")
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint directory containing manifest.json & packed_weights.safetensors")
    parser.add_argument("--out", type=Path, required=True, help="Output .slm file path")
    parser.add_argument("--with-kvhist", action=argparse.BooleanOptionalAction, default=True, help="Embed 2.0b 8D-MS KV-hist codebook metadata")
    parser.add_argument("--with-mips", action="store_true", help="Build & embed OptLR32 1.0b K(4) MIPS lm_head index")
    parser.add_argument("--mips-rank", type=int, default=32)
    parser.add_argument("--mips-k-stages", type=int, default=2)
    parser.add_argument("--mips-top-k", type=int, default=512)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--no-verify-input", action="store_true")
    args = parser.parse_args()

    res = export_slm(
        ckpt_dir=args.ckpt,
        out_path=args.out,
        with_kvhist=args.with_kvhist,
        with_mips=args.with_mips,
        mips_rank=args.mips_rank,
        mips_k_stages=args.mips_k_stages,
        mips_top_k=args.mips_top_k,
        device=args.device,
        verify_input_sha256=not args.no_verify_input,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
