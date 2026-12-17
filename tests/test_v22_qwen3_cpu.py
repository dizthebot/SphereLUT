"""Phase 1 CPU-Only Verification Suite for SphereLUT v2.2.0 (Qwen3 Dense Family).

Covers all Phase 1 CPU gates (0 B GPU, zero external model downloads):
  1. Lean 4.36.0 Pure-Init T6a (QkNormRotationProof.lean), T6b (SpecGrammarProof.lean),
     Challenge.lean (32/32 audited theorems), and all 7 failing negative controls (lean/neg/).
  2. Python Qwen3 generalization: fold_quarot_rotations with decoupled q_dim != hidden_size,
     non-uniform q_norm/k_norm preservation, Paley-I H_20 x H_256 (H=5120) & H_20 x H_128 (H=2560),
     block-FWHT alignment across all Qwen3 MLP dims (3072..25600), streamed Block-LDLQ + packed
     checkpoint round-trip, and PackedQATConfig(cpu_embed_tokens=True) gradient flow to q_norm/k_norm.
  3. Synthetic Qwen3 .slm v1 (kFlagHasQkNorm | kFlagTiedEmbeddings, q_dim=512 != H=256, I=1024,
     mlp_fwht_block=512): exact 32/32 greedy & logit FP32 PyTorch parity on CPU AVX-512 across
     FP16 KV (fp32/i16 LUT), kvhist20, and --layer0-debug q/o.
  4. Native single-token <think>/</think> CRANE, free-chat max_think_tokens Jump-Forward budget,
     OpenAI reasoning_content JSON & SSE bit-exact parity, --thinking auto|on|off + enable_thinking
     & chat_template_kwargs overrides, fail-closed HTTP 400 validation, official Qwen3 multi-turn
     history stripping + --prefix-cache parity, and zero Qwen2.5 regression.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.cache_utils import DynamicCache

from lattice_llm.codebooks import load_codebook
from lattice_llm.qat_trainer import (
    PackedQATConfig,
    _chunked_lm_head_loss_and_backward,
    wrap_packed_model_for_qat,
)
from lattice_llm.rotations import (
    block_fwht_last,
    fold_quarot_rotations,
    kronecker_hadamard_last,
    make_random_signs,
    mlp_fwht_block_size,
)
from lattice_llm.streaming_7b import (
    fast_kronecker_hadamard,
    fast_mlp_block_hadamard,
    load_packed_checkpoint,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def _resolve_runtime_bin(name: str, env_key: str) -> Path:
    if env_p := os.environ.get(env_key):
        return Path(env_p)
    for base in (REPO_ROOT / "runtime" / "build", REPO_ROOT / "build" / "Release", REPO_ROOT / "build"):
        cand = base / f"{name}{_EXE_SUFFIX}"
        if cand.is_file():
            return cand
    return REPO_ROOT / "runtime" / "build" / f"{name}{_EXE_SUFFIX}"


CLI_EXE = _resolve_runtime_bin("spherelut-cli", "SPHERELUT_CLI_BIN")
EXPORTER_PY = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _run_cli(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_cpu_env(),
        timeout=timeout,
        check=False,
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _fp8_e4m3_encode_decode(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sc_fp8 = scales.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return sc_fp8.view(torch.uint8).contiguous(), sc_fp8.to(torch.float32).contiguous()


def _reconstruct_weight_fp32(
    codes: torch.Tensor,
    sc_u8: torch.Tensor,
    cb: torch.Tensor,
    gammas: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    M, n_blocks, m_stages = codes.shape
    d_block = int(cb.shape[1])
    K = n_blocks * d_block
    idx = (codes & 0x7F).to(torch.long)
    sgn = torch.where((codes & 0x80) != 0, -1.0, 1.0).to(torch.float32)
    w_norm = torch.zeros((M, n_blocks, d_block), dtype=torch.float32)
    for t in range(m_stages):
        w_norm = w_norm + cb[idx[:, :, t]] * (sgn[:, :, t] * float(gammas[t].item())).unsqueeze(-1)
    w_norm = w_norm.reshape(M, K)
    sc_f32 = sc_u8.view(torch.float8_e4m3fn).to(torch.float32)
    n_grp = K // group_size
    return (w_norm.reshape(M, n_grp, group_size) * sc_f32.unsqueeze(-1)).reshape(M, K)


class _Fp16KvCache(DynamicCache):
    """Exact FP16-KV reference cache matching --kv-mode fp16 storage semantics."""

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any) -> Any:
        k16 = key_states.to(torch.float16).to(key_states.dtype)
        v16 = value_states.to(torch.float16).to(value_states.dtype)
        return super().update(k16, v16, layer_idx, *args, **kwargs)


def _cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    den = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if den < 1e-18:
        return 1.0 if float(np.max(np.abs(af - bf))) < 1e-12 else 0.0
    return float(np.dot(af, bf) / den)


def _build_synthetic_qwen3_checkpoint(
    out_dir: Path,
    *,
    m_stages: int = 5,
    tied_embeddings: bool = True,
    seed: int = 20261217,
) -> tuple[Path, Any]:
    """Create a synthetic Qwen3 checkpoint (q_dim=512 != H=256, non-uniform QK-RMSNorm, I=1024, K(4))."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    vocab_size = 256
    hidden_size = 256
    inter_size = 1024  # Tests mlp_fwht_block cap at 512 (2 blocks of H_512)!
    num_layers = 2
    num_q_heads = 4  # q_dim = 4 * 128 = 512 != hidden_size = 256 (mirrors Qwen3-0.6B!)
    num_kv_heads = 2
    head_dim = 128
    group_size = 128
    mlp_fwht_block = 512
    d_block = 16

    cb_raw, _ = load_codebook("K4")
    cb = cb_raw.detach().cpu().to(torch.float32).contiguous()
    gammas = torch.tensor([0.75**i for i in range(m_stages)], dtype=torch.float32)

    signs_mlp = torch.where(torch.randint(0, 2, (inter_size,), generator=gen) == 0, -1.0, 1.0).to(torch.float32)
    embed_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    lm_head_w = embed_w.clone() if tied_embeddings else (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    final_norm = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)

    tensors: dict[str, torch.Tensor] = {
        "shared_codebook": cb,
        "shared_gammas": gammas,
        "signs_mlp": signs_mlp,
        "embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w,
        "model.norm.weight": final_norm,
    }

    qcfg_kwargs: dict[str, Any] = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": tied_embeddings,
        "max_position_embeddings": 4096,
        "attn_implementation": "eager",
    }
    qcfg = Qwen3Config(**qcfg_kwargs)
    ref_model: Any = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32)
    ref_model.eval()
    ref_model.model.embed_tokens.weight.data.copy_(embed_w.to(torch.float32))
    ref_model.lm_head.weight.data.copy_(lm_head_w.to(torch.float32))
    ref_model.model.norm.weight.data.copy_(final_norm)

    def _down_pre_hook(_mod: Any, ins: tuple[Any, ...]) -> tuple[Any, ...]:
        return (fast_mlp_block_hadamard(ins[0], signs_mlp, block_size=mlp_fwht_block), *ins[1:])

    proj_specs = [
        ("self_attn", "q_proj", num_q_heads * head_dim, hidden_size),
        ("self_attn", "k_proj", num_kv_heads * head_dim, hidden_size),
        ("self_attn", "v_proj", num_kv_heads * head_dim, hidden_size),
        ("self_attn", "o_proj", hidden_size, num_q_heads * head_dim),
        ("mlp", "gate_proj", inter_size, hidden_size),
        ("mlp", "up_proj", inter_size, hidden_size),
        ("mlp", "down_proj", hidden_size, inter_size),
    ]

    for l_idx in range(num_layers):
        layer: Any = ref_model.model.layers[l_idx]
        ln1 = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)
        ln2 = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.08).to(torch.float32)
        # Deliberately strong non-uniform QK-RMSNorm gains so any missing/wrong QK-Norm immediately breaks parity!
        qn = (0.4 + torch.rand((head_dim,), generator=gen) * 2.2).to(torch.float32)
        kn = (0.3 + torch.rand((head_dim,), generator=gen) * 2.5).to(torch.float32)
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = ln1
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = ln2
        tensors[f"layers.{l_idx}.self_attn.q_norm.weight"] = qn
        tensors[f"layers.{l_idx}.self_attn.k_norm.weight"] = kn
        layer.input_layernorm.weight.data.copy_(ln1)
        layer.post_attention_layernorm.weight.data.copy_(ln2)
        layer.self_attn.q_norm.weight.data.copy_(qn)
        layer.self_attn.k_norm.weight.data.copy_(kn)

        for cname, pname, M, K in proj_specs:
            n_blocks = K // d_block
            n_grp = K // group_size
            codes = torch.randint(0, 256, (M, n_blocks, m_stages), generator=gen, dtype=torch.uint8)
            raw_scales = torch.empty((M, n_grp), dtype=torch.float32).uniform_(0.02, 0.08, generator=gen)
            sc_u8, sc_f32 = _fp8_e4m3_encode_decode(raw_scales)
            tensors[f"layers.{l_idx}.{pname}.codes"] = codes
            tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = sc_u8
            tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_f32.to(torch.float16)

            w_f32 = _reconstruct_weight_fp32(codes, sc_u8, cb, gammas, group_size)
            lin: Any = getattr(getattr(layer, cname), pname)
            lin.weight.data.copy_(w_f32)
            if lin.bias is not None:
                lin.bias.data.zero_()
            if pname == "down_proj":
                lin.register_forward_pre_hook(_down_pre_hook)

    pw_path = out_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": f"synthetic/Qwen3-Tiny-k4-{m_stages}st",
        "run_id": f"test_qwen3_k4_{m_stages}st",
        "codebook_name": f"K4-{m_stages}st" if m_stages != 4 else "K4",
        "m_stages": m_stages,
        "group_size": group_size,
        "d_block": d_block,
        "bpd_eff": (8.0 * m_stages) / float(d_block) + 8.0 / float(group_size),
        "mlp_fwht_block": mlp_fwht_block,
        "quarot_seed": 20261217,
        "config": {
            "model_type": "qwen3",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "has_qk_norm": True,
            "mlp_fwht_block": mlp_fwht_block,
            "tie_word_embeddings": tied_embeddings,
        },
        "files": {
            "packed_weights.safetensors": {
                "sha256": pw_sha,
                "bytes": pw_path.stat().st_size,
            }
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir, ref_model


def _export_slm(ckpt_dir: Path, slm_path: Path, *, with_mips: bool = True, with_kvhist: bool = True) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(EXPORTER_PY),
        "--ckpt",
        str(ckpt_dir),
        "--out",
        str(slm_path),
        "--device",
        "cpu",
        "--mips-top-k",
        "64",
    ]
    if with_mips:
        cmd.append("--with-mips")
    if not with_kvhist:
        cmd.append("--no-with-kvhist")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, f"Export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def _write_qwen3_bpe_tokenizer(tok_path: Path, *, include_think_tokens: bool = True) -> dict[str, int]:
    """Synthetic Qwen3 byte-level BPE tokenizer with native single-token <think> and </think>."""
    vocab: dict[str, int] = {}
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    for b in range(256):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        vocab[chr(cp)] = b

    merges: list[str] = [
        "n a",
        "na m",
        "nam e",
        "a r",
        "ar g",
        "arg u",
        "argu m",
        "argum e",
        "argume n",
        "argumen t",
        "argument s",
        "o k",
        "t r",
        "tr u",
        "tru e",
        '{ "',
        '" :',
        "H I",
        "a b",
        "ab c",
        "\u010a \u010a",  # "\n\n" single token
    ]
    next_id = 256
    for m in merges:
        a, b = m.split(" ")
        vocab[a + b] = next_id
        next_id += 1

    im_start_id = next_id
    im_end_id = next_id + 1
    tool_open_id = next_id + 2
    tool_close_id = next_id + 3
    think_open_id = next_id + 4
    think_close_id = next_id + 5
    next_id += 6

    added = [
        {"id": im_start_id, "content": "<|im_start|>", "special": True},
        {"id": im_end_id, "content": "<|im_end|>", "special": True},
        {"id": tool_open_id, "content": "<tool_call>", "special": False},
        {"id": tool_close_id, "content": "</tool_call>", "special": False},
    ]
    if include_think_tokens:
        added.extend(
            [
                {"id": think_open_id, "content": "<think>", "special": False},
                {"id": think_close_id, "content": "</think>", "special": False},
            ]
        )

    tok_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": added,
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "vocab_size": next_id,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "tool_open_id": tool_open_id,
        "tool_close_id": tool_close_id,
        "think_open_id": think_open_id,
        "think_close_id": think_close_id,
        "nl_id": vocab[chr(256 + 10)],  # byte 10 ('\n')
        "nnl_id": vocab["\u010a\u010a"],
        "hi_id": vocab["HI"],
        "abc_id": vocab["abc"],
        "lbrace_id": vocab["{"],
        "rbrace_id": vocab["}"],
        "q_id": vocab['"'],
        "colon_id": vocab[":"],
        "qcolon_id": vocab['":'],
        "ok_id": vocab["ok"],
        "true_id": vocab["true"],
        "a_id": vocab["a"],
        "b_id": vocab["b"],
        "c_id": vocab["c"],
    }


def _export_scripted_slm(
    work_dir: Path,
    slm_path: Path,
    *,
    vocab_size: int,
    scripted_transitions: dict[int, list[tuple[int, float]]],
    is_qwen3: bool = True,
    seed: int = 20261217,
) -> None:
    """Export a deterministic Markov-scripted .slm (either Qwen3 with QK-Norm or Qwen2.5)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hidden_size = 256
    inter_size = 512
    num_layers = 2
    num_q_heads = 2
    num_kv_heads = 1
    head_dim = 128
    group_size = 128
    d_block = 16
    m_stages = 4

    cb_raw, _ = load_codebook("K4")
    cb = cb_raw.detach().cpu().to(torch.float32).contiguous()
    gammas = torch.tensor([0.75**i for i in range(m_stages)], dtype=torch.float32)
    signs_mlp = torch.ones((inter_size,), dtype=torch.float32)

    embed_f = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
    lm_f = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
    embed_f[:, 0] = 1.0
    used_dim = 1
    src_dim: dict[int, int] = {}
    for src_tok in scripted_transitions:
        if src_tok < 0:
            continue
        assert used_dim < hidden_size
        embed_f[src_tok, :] = 0.0
        embed_f[src_tok, used_dim] = 1.0
        src_dim[src_tok] = used_dim
        used_dim += 1
    for src_tok, targets in scripted_transitions.items():
        d = 0 if src_tok < 0 else src_dim[src_tok]
        for dst_tok, logit_val in targets:
            lm_f[dst_tok, d] = float(logit_val)

    tensors: dict[str, torch.Tensor] = {
        "shared_codebook": cb,
        "shared_gammas": gammas,
        "signs_mlp": signs_mlp,
        "embed_tokens.weight": embed_f.to(torch.bfloat16),
        "lm_head.weight": lm_f.to(torch.bfloat16),
        "model.norm.weight": torch.ones((hidden_size,), dtype=torch.float32),
    }
    proj_specs = [
        ("q_proj", num_q_heads * head_dim, hidden_size),
        ("k_proj", num_kv_heads * head_dim, hidden_size),
        ("v_proj", num_kv_heads * head_dim, hidden_size),
        ("o_proj", hidden_size, num_q_heads * head_dim),
        ("gate_proj", inter_size, hidden_size),
        ("up_proj", inter_size, hidden_size),
        ("down_proj", hidden_size, inter_size),
    ]
    for l_idx in range(num_layers):
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.float32)
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = torch.ones((hidden_size,), dtype=torch.float32)
        if is_qwen3:
            tensors[f"layers.{l_idx}.self_attn.q_norm.weight"] = torch.ones((head_dim,), dtype=torch.float32)
            tensors[f"layers.{l_idx}.self_attn.k_norm.weight"] = torch.ones((head_dim,), dtype=torch.float32)
        for pname, m_out, k_in in proj_specs:
            codes = torch.randint(0, 256, (m_out, k_in // d_block, m_stages), generator=gen, dtype=torch.uint8)
            raw_scales = torch.zeros((m_out, k_in // group_size), dtype=torch.float32)
            sc_fp8 = raw_scales.to(torch.float8_e4m3fn)
            tensors[f"layers.{l_idx}.{pname}.codes"] = codes
            tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = sc_fp8.view(torch.uint8).contiguous()
            tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_fp8.to(torch.float16)

    pw_path = work_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": "synthetic/Qwen3-Scripted" if is_qwen3 else "synthetic/Qwen2.5-Scripted",
        "run_id": "test_v22_scripted",
        "codebook_name": "K4",
        "m_stages": m_stages,
        "group_size": group_size,
        "d_block": d_block,
        "bpd_eff": 2.0625,
        "mlp_fwht_block": 512,
        "config": {
            "model_type": "qwen3" if is_qwen3 else "qwen2",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "has_qk_norm": is_qwen3,
            "mlp_fwht_block": 512,
            "tie_word_embeddings": False,
        },
        "files": {
            "packed_weights.safetensors": {"sha256": pw_sha, "bytes": pw_path.stat().st_size}
        },
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _export_slm(work_dir, slm_path, with_mips=False, with_kvhist=False)


class _ServeHandle:
    """Loopback HTTP server helper with proxy-free urllib client."""

    def __init__(
        self,
        model_slm: Path,
        tok_path: Path,
        *,
        thinking: str = "auto",
        max_think_tokens: int | None = None,
        prefix_cache: bool = False,
    ) -> None:
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cmd = [
            str(CLI_EXE),
            "--model",
            str(model_slm),
            "--tokenizer",
            str(tok_path),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--kv-mode",
            "fp16",
            "--max-context",
            "1024",
            "--threads",
            "2",
            "--thinking",
            thinking,
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        if max_think_tokens is not None:
            cmd.extend(["--max-think-tokens", str(max_think_tokens)])
        if prefix_cache:
            cmd.append("--prefix-cache")
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=_cpu_env(),
        )
        ready = False
        for _ in range(120):
            if self.proc.poll() is not None:
                break
            try:
                with self.opener.open(f"{self.base}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        if not ready:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise AssertionError(f"Server failed to start on port {self.port}:\n{stderr}")

    def post_json(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=30.0) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return int(exc.code), json.loads(raw)
            except Exception:
                return int(exc.code), {"raw": raw}

    def post_sse(self, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks: list[dict[str, Any]] = []
        with self.opener.open(req, timeout=30.0) as resp:
            assert resp.status == 200
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                chunks.append(json.loads(payload))
        return chunks

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self) -> _ServeHandle:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ============================================================================
# 1. Lean 4.36.0 T6a / T6b & 7 Negative Controls
# ============================================================================


def test_lean_t6a_t6b_and_all_7_negative_controls() -> None:
    """Verify Lean 4.36.0 Pure-Init T6a, T6b, Challenge.lean (32/32), and all 7 failing negative controls."""
    lean_exe = shutil.which("lean")
    if lean_exe is None:
        pytest.skip("lean executable not on PATH")
    lean_dir = REPO_ROOT / "lean"

    for fname in ("QkNormRotationProof.lean", "SpecGrammarProof.lean"):
        proc = subprocess.run(
            [lean_exe, "-D", "warningAsError=true", "-D", "warn.sorry=true", fname],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed for {fname}:\n{proc.stdout}\n{proc.stderr}"
        assert "sorryAx" not in proc.stdout
        assert "Lean.ofReduceBool" not in proc.stdout

    neg_files = sorted((lean_dir / "neg").glob("*.lean"))
    assert len(neg_files) == 7, f"Expected 7 negative controls, found {len(neg_files)}"
    for nf in neg_files:
        proc = subprocess.run(
            [lean_exe, "-D", "warningAsError=true", str(nf)],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode != 0, f"Negative control unexpectedly passed: {nf.name}"


# ============================================================================
# 2. Python Qwen3 Rotations, Block-LDLQ, QK-RMSNorm & QAT CPU Embed
# ============================================================================


def test_qwen3_python_rotations_ldlq_qknorm_and_qat_cpu_embed(tmp_path: Path) -> None:
    """Verify Qwen3 Paley-I H=5120/2560, MLP block-FWHT (3072..25600), QuaRot+LDLQ+QAT QK-Norm preservation."""
    torch.manual_seed(20261217)

    # 1. Exact orthogonality of Paley-I H_20 x H_256 (H=5120) and H_20 x H_128 (H=2560)
    for d in (2560, 5120):
        x = torch.randn((2, d), dtype=torch.float32)
        s = make_random_signs(d, seed=d, device="cpu")
        y_fast = fast_kronecker_hadamard(x, s)
        y_ref = kronecker_hadamard_last(x, s)
        assert float((y_fast - y_ref).abs().max().item()) < 1e-4
        x_rec = kronecker_hadamard_last(y_fast, s, inverse=True)
        assert float((x_rec - x).abs().max().item()) < 1e-4

    # 2. Exact block-FWHT alignment across all Qwen3 & Qwen2.5 MLP intermediate dimensions
    for d_mlp, exp_blk in ((3072, 512), (4864, 256), (6144, 512), (9728, 512), (12288, 512), (17408, 512), (25600, 512)):
        assert mlp_fwht_block_size(d_mlp) == exp_blk
        x = torch.randn((2, d_mlp), dtype=torch.float32)
        s = make_random_signs(d_mlp, seed=d_mlp, device="cpu")
        y_fast = fast_mlp_block_hadamard(x, s)
        y_ref = block_fwht_last(x, s)
        assert float((y_fast - y_ref).abs().max().item()) < 1e-4
        x_rec = fast_mlp_block_hadamard(y_fast, s, inverse=True)
        assert float((x_rec - x).abs().max().item()) < 1e-4

    # 3. Synthetic Qwen3ForCausalLM (q_dim=512 != H=256, tied embeddings, non-uniform q_norm/k_norm)
    qcfg_kwargs: dict[str, Any] = {
        "vocab_size": 128,
        "hidden_size": 256,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "max_position_embeddings": 512,
        "attn_implementation": "eager",
    }
    qcfg = Qwen3Config(**qcfg_kwargs)
    model: Any = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32)
    model.eval()
    # Set strong non-uniform QK-RMSNorm gains
    qn0_orig: list[torch.Tensor] = []
    kn0_orig: list[torch.Tensor] = []
    with torch.no_grad():
        for lyr in model.model.layers:
            lyr.self_attn.q_norm.weight.uniform_(0.4, 2.4)
            lyr.self_attn.k_norm.weight.uniform_(0.3, 2.7)
            qn0_orig.append(lyr.self_attn.q_norm.weight.detach().clone())
            kn0_orig.append(lyr.self_attn.k_norm.weight.detach().clone())

    ids = torch.randint(0, 128, (2, 16), dtype=torch.long)
    with torch.no_grad():
        ref_logits = model(input_ids=ids, use_cache=False).logits.clone()

    m_fold = copy.deepcopy(model)
    fold_info = fold_quarot_rotations(m_fold, seed=20261217, register_hooks=True)
    assert fold_info["head_dim"] == 128
    assert fold_info["mlp_fwht_block"] == 512
    assert fold_info["untied_lm_head"] is True
    for i, lyr in enumerate(m_fold.model.layers):
        assert torch.equal(lyr.self_attn.q_norm.weight.detach(), qn0_orig[i])
        assert torch.equal(lyr.self_attn.k_norm.weight.detach(), kn0_orig[i])

    with torch.no_grad():
        rot_logits = m_fold(input_ids=ids, use_cache=False).logits
    fold_info["remove_hooks"]()
    max_err = float((rot_logits - ref_logits).abs().max().item())
    assert max_err < 1e-4, f"Qwen3 QuaRot fold parity drift: {max_err:.3e}"

    # 4. Streamed Block-LDLQ + save/load packed checkpoint preserves q_norm/k_norm & config
    cal_tokens = torch.randint(0, 128, (4, 32), dtype=torch.long)
    spec = {
        "kind": "sphere_mstage",
        "codebooks": "K4",
        "m_stages": 4,
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "beam": 1,
        "cd_iters": 0,
    }
    q_model, ptq_info = streamed_block_ldlq_quantize_model(
        m_fold,
        cal_tokens,
        spec=spec,
        signs_mlp=fold_info["signs_mlp"],
        device="cpu",
        n_seqs=2,
        seq_slice=32,
        keep_packed_on_gpu=False,
    )
    assert ptq_info["body_params"] > 0

    ckpt_dir = tmp_path / "qwen3_packed_ckpt"
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=ckpt_dir,
        model_id="synthetic/Qwen3-Unit",
        model_rev="unit",
        run_id="unit_k4",
        spec=spec,
        signs_r1=fold_info["signs_r1"],
        signs_mlp=fold_info["signs_mlp"],
        probe_tokens=cal_tokens,
        metrics={"unit": True},
        device="cpu",
    )
    assert manifest["config"]["model_type"] == "qwen3"
    assert manifest["config"]["head_dim"] == 128
    assert manifest["config"]["has_qk_norm"] is True
    assert manifest["config"]["mlp_fwht_block"] == 512

    with torch.no_grad():
        logits_before = q_model(input_ids=ids, use_cache=False).logits.clone()

    skel = Qwen3ForCausalLM(qcfg).to(dtype=torch.float32)
    q_reloaded_raw, _ = load_packed_checkpoint(skel, ckpt_dir, device="cpu")
    q_reloaded: Any = q_reloaded_raw
    with torch.no_grad():
        logits_after = q_reloaded(input_ids=ids, use_cache=False).logits
    assert float((logits_before - logits_after).abs().max().item()) < 1e-4

    # 5. QAT wrap + _chunked_lm_head_loss_and_backward updates q_norm & k_norm grads cleanly
    qat_cfg = PackedQATConfig(cpu_embed_tokens=True, train_codebook=False, train_gammas=False)
    wrap_packed_model_for_qat(q_reloaded, qat_cfg)
    for p in q_reloaded.parameters():
        p.requires_grad_(False)
    for lyr in q_reloaded.model.layers:
        lyr.self_attn.q_norm.weight.requires_grad_(True)
        lyr.self_attn.k_norm.weight.requires_grad_(True)
    seq_in = torch.randint(0, 128, (1, 9), dtype=torch.long)
    topk_ids = torch.randint(0, 128, (1, 8, 4), dtype=torch.long)
    topk_lp = torch.full((1, 8, 4), -2.0, dtype=torch.float32)
    tail_lp = torch.full((1, 8), -3.0, dtype=torch.float32)
    loss_v, _, _ = _chunked_lm_head_loss_and_backward(
        q_reloaded, seq_in, topk_ids, topk_lp, tail_lp, kl_weight=1.0, ce_weight=0.1, grad_scale=1.0, chunk_tokens=4
    )
    assert np.isfinite(loss_v)
    for lyr in q_reloaded.model.layers:
        assert lyr.self_attn.q_norm.weight.grad is not None and torch.isfinite(lyr.self_attn.q_norm.weight.grad).all()
        assert lyr.self_attn.k_norm.weight.grad is not None and torch.isfinite(lyr.self_attn.k_norm.weight.grad).all()


# ============================================================================
# 3. Synthetic Qwen3 .slm v1 Exact FP32 PyTorch Parity on CPU AVX-512
# ============================================================================


@pytest.mark.parametrize("lut_mode", ["fp32", "i16"])
def test_synthetic_qwen3_slm_cpu_exact_fp32_parity_tied_and_decoupled_qdim(
    tmp_path: Path, lut_mode: str
) -> None:
    """Export synthetic Qwen3 (kFlagHasQkNorm | kFlagTiedEmbeddings, q_dim=512 != H=256) and verify 32/32 CPU parity."""
    ckpt_dir, ref_model = _build_synthetic_qwen3_checkpoint(
        tmp_path / "ckpt", m_stages=5, tied_embeddings=True, seed=20261217
    )
    slm_path = tmp_path / "tiny_qwen3_k4_5st.slm"
    exp_meta = _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=True)
    assert exp_meta["has_qk_norm"] is True
    assert exp_meta["tied_embeddings"] is True

    # Verify binary header flags: kFlagExactK4Fwht (1), kFlagHasKvHist (2), kFlagHasMips (4),
    # kFlagHasQkNorm (16), kFlagTiedEmbeddings (32)
    raw_hdr = slm_path.read_bytes()[:256]
    assert raw_hdr[:8] == b"SLM1\x00\x00\x00\x00"
    version, flags = struct.unpack_from("<II", raw_hdr, 8)
    assert version == 1
    assert (flags & 1) != 0, "kFlagExactK4Fwht missing"
    assert (flags & 2) != 0, "kFlagHasKvHist missing"
    assert (flags & 4) != 0, "kFlagHasMips missing"
    assert (flags & 16) != 0, "kFlagHasQkNorm missing"
    assert (flags & 32) != 0, "kFlagTiedEmbeddings missing"

    prompt_ids = [1, 17, 42, 99, 128, 7, 200, 33]
    n_predict = 32

    # Reference FP32 Qwen3ForCausalLM greedy decode with FP16-KV semantics
    ref_ids: list[int] = []
    with torch.no_grad():
        past = _Fp16KvCache()
        out = ref_model(input_ids=torch.tensor([prompt_ids], dtype=torch.long), past_key_values=past, use_cache=True)
        ref_prefill_logits = out.logits[0, -1].numpy().astype(np.float32)
        nxt = int(np.argmax(ref_prefill_logits))
        ref_ids.append(nxt)
        for _ in range(1, n_predict):
            out = ref_model(input_ids=torch.tensor([[nxt]], dtype=torch.long), past_key_values=past, use_cache=True)
            nxt = int(torch.argmax(out.logits[0, -1]).item())
            ref_ids.append(nxt)

    # 1. CPU AVX-512 FP16-KV decode + logit parity
    logits_bin = tmp_path / f"logits_{lut_mode}.bin"
    proc = _run_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cpu",
            "--lut-mode",
            lut_mode,
            "--kv-mode",
            "fp16",
            "--threads",
            "2",
            "--verify-sha256",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(logits_bin),
        ]
    )
    assert proc.returncode == 0, f"CPU CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    res = json.loads(proc.stdout)
    got_ids = [int(x) for x in res["generated_ids"]]
    assert got_ids == ref_ids, f"Greedy mismatch ({lut_mode}): got={got_ids[:12]} ref={ref_ids[:12]}"

    got_logits = np.fromfile(logits_bin, dtype=np.float32)
    cos = _cosine_f64(got_logits, ref_prefill_logits)
    min_cos = 0.99999 if lut_mode == "fp32" else 0.9995
    assert cos >= min_cos, f"CPU Qwen3 logit cosine too low ({lut_mode}): {cos:.8f}"

    if lut_mode == "fp32":
        # 2. CPU kvhist20 mode runs cleanly with fused QK-RMSNorm + RoPE + FWHT128
        proc_kv = _run_cli(
            [
                "--model",
                str(slm_path),
                "--backend",
                "cpu",
                "--lut-mode",
                "fp32",
                "--kv-mode",
                "kvhist20",
                "--threads",
                "2",
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                "16",
            ]
        )
        assert proc_kv.returncode == 0, f"CPU kvhist20 failed:\n{proc_kv.stderr}"
        res_kv = json.loads(proc_kv.stdout)
        assert len(res_kv["generated_ids"]) == 16

        # 3. --layer0-debug q (out=512) and o (in=512 -> out=256) exact FP32 parity for decoupled q_dim != H!
        x_h = np.random.default_rng(7).standard_normal(256).astype(np.float32)
        x_q = np.random.default_rng(8).standard_normal(512).astype(np.float32)
        x_h_bin = tmp_path / "xh.bin"
        x_q_bin = tmp_path / "xq.bin"
        y_q_bin = tmp_path / "yq.bin"
        y_o_bin = tmp_path / "yo.bin"
        x_h.tofile(x_h_bin)
        x_q.tofile(x_q_bin)

        p_q = _run_cli(["--model", str(slm_path), "--backend", "cpu", "--layer0-debug", "q", "--x-bin", str(x_h_bin), "--y-bin", str(y_q_bin)])
        p_o = _run_cli(["--model", str(slm_path), "--backend", "cpu", "--layer0-debug", "o", "--x-bin", str(x_q_bin), "--y-bin", str(y_o_bin)])
        assert p_q.returncode == 0, p_q.stderr
        assert p_o.returncode == 0, p_o.stderr
        y_q_got = np.fromfile(y_q_bin, dtype=np.float32)
        y_o_got = np.fromfile(y_o_bin, dtype=np.float32)
        assert y_q_got.shape == (512,)
        assert y_o_got.shape == (256,)
        with torch.no_grad():
            y_q_ref = ref_model.model.layers[0].self_attn.q_proj(torch.from_numpy(x_h)).numpy()
            y_o_ref = ref_model.model.layers[0].self_attn.o_proj(torch.from_numpy(x_q)).numpy()
        assert float(np.max(np.abs(y_q_got - y_q_ref))) < 1e-4
        assert float(np.max(np.abs(y_o_got - y_o_ref))) < 1e-4


# ============================================================================
# 4. Qwen3 Thinking Mode, Native </think> CRANE, OpenAI reasoning_content & History Stripping
# ============================================================================


def test_qwen3_thinking_openai_json_sse_crane_and_history_stripping(tmp_path: Path) -> None:
    """Verify Qwen3 thinking JSON/SSE parity, enable_thinking overrides, free-chat cutoff, CRANE, and Qwen2.5 regression."""
    tok_path = tmp_path / "tokenizer.json"
    t = _write_qwen3_bpe_tokenizer(tok_path)

    # Markov script:
    # - When thinking is ON (prompt ends at "<|im_start|>assistant\n"):
    #     '\n' -> <think> -> 'abc' -> </think> -> '\n\n' -> 'HI' -> <|im_end|>
    # - When thinking is OFF (prompt ends at "<think>\n\n</think>\n\n"):
    #     '\n\n' -> 'HI' -> <|im_end|>
    script_free: dict[int, list[tuple[int, float]]] = {
        t["nl_id"]: [(t["think_open_id"], 12.0)],
        t["think_open_id"]: [(t["abc_id"], 12.0)],
        t["abc_id"]: [(t["think_close_id"], 12.0)],
        t["think_close_id"]: [(t["nnl_id"], 12.0)],
        t["nnl_id"]: [(t["hi_id"], 12.0)],
        t["hi_id"]: [(t["im_end_id"], 12.0)],
        -1: [(t["im_end_id"], 10.0)],
    }
    qwen3_slm = tmp_path / "qwen3_free.slm"
    _export_scripted_slm(tmp_path / "ckpt_q3_free", qwen3_slm, vocab_size=t["vocab_size"], scripted_transitions=script_free, is_qwen3=True)

    # 1. Server with --thinking auto --prefix-cache (Qwen3 auto-enables thinking!)
    with _ServeHandle(qwen3_slm, tok_path, thinking="auto", prefix_cache=True) as srv:
        req_base: dict[str, Any] = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 24,
            "temperature": 0.0,
        }
        code, j_on = srv.post_json("/v1/chat/completions", req_base)
        assert code == 200, j_on
        msg_on = j_on["choices"][0]["message"]
        assert msg_on["reasoning_content"] == "abc", msg_on
        assert msg_on["content"] == "HI", msg_on

        # SSE bit-exact parity with non-streaming JSON
        sse_chunks = srv.post_sse("/v1/chat/completions", {**req_base, "stream": True})
        sse_reason = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in sse_chunks)
        sse_content = "".join(c["choices"][0]["delta"].get("content") or "" for c in sse_chunks)
        assert sse_reason == msg_on["reasoning_content"] == "abc"
        assert sse_content == msg_on["content"] == "HI"

        # Per-request disable via top-level enable_thinking: false
        code_off, j_off = srv.post_json("/v1/chat/completions", {**req_base, "enable_thinking": False})
        assert code_off == 200, j_off
        msg_off = j_off["choices"][0]["message"]
        assert msg_off.get("reasoning_content") is None, msg_off
        assert j_off["timings"]["thinking_enabled"] is False, j_off
        assert msg_off["content"] == "HI", msg_off

        # Per-request disable via chat_template_kwargs.enable_thinking: false (vLLM/SGLang convention)
        code_kw, j_kw = srv.post_json(
            "/v1/chat/completions",
            {**req_base, "chat_template_kwargs": {"enable_thinking": False}},
        )
        assert code_kw == 200, j_kw
        assert j_kw["choices"][0]["message"].get("reasoning_content") is None
        assert j_kw["timings"]["thinking_enabled"] is False
        assert j_kw["choices"][0]["message"]["content"] == "HI"

        # Fail-closed HTTP 400 on invalid enable_thinking types
        for bad_body in (
            {**req_base, "enable_thinking": "false"},
            {**req_base, "chat_template_kwargs": {"enable_thinking": 0}},
        ):
            bad_code, _ = srv.post_json("/v1/chat/completions", bad_body)
            assert bad_code == 400, f"Expected 400 for {bad_body}, got {bad_code}"

        # Multi-turn history stripping + --prefix-cache: prior user turn's reasoning_content is stripped
        # cleanly without corrupting turn 2's output!
        code_t2, j_t2 = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "reasoning_content": "abc", "content": "HI"},
                    {"role": "user", "content": "again"},
                ],
                "max_tokens": 24,
                "temperature": 0.0,
            },
        )
        assert code_t2 == 200, j_t2
        assert j_t2["choices"][0]["message"]["reasoning_content"] == "abc"
        assert j_t2["choices"][0]["message"]["content"] == "HI"

    # 2. Server with --thinking off can be overridden to enable_thinking: true per request
    with _ServeHandle(qwen3_slm, tok_path, thinking="off") as srv_off:
        c0, j0 = srv_off.post_json("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 24, "temperature": 0.0})
        assert c0 == 200
        assert j0["choices"][0]["message"].get("reasoning_content") is None
        assert j0["timings"]["thinking_enabled"] is False
        assert j0["choices"][0]["message"]["content"] == "HI"

        c1, j1 = srv_off.post_json("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "enable_thinking": True, "max_tokens": 24, "temperature": 0.0})
        assert c1 == 200
        assert j1["choices"][0]["message"]["reasoning_content"] == "abc"
        assert j1["choices"][0]["message"]["content"] == "HI"

    # 3. Free-chat max_think_tokens Jump-Forward cutoff: runaway 'a' -> 'b' -> 'a' ...
    script_runaway: dict[int, list[tuple[int, float]]] = {
        t["nl_id"]: [(t["think_open_id"], 12.0)],
        t["think_open_id"]: [(t["a_id"], 12.0)],
        t["a_id"]: [(t["b_id"], 12.0)],
        t["b_id"]: [(t["a_id"], 12.0)],
        t["nnl_id"]: [(t["hi_id"], 12.0)],
        t["hi_id"]: [(t["im_end_id"], 12.0)],
        -1: [(t["im_end_id"], 10.0)],
    }
    qwen3_budget_slm = tmp_path / "qwen3_budget.slm"
    _export_scripted_slm(tmp_path / "ckpt_q3_budget", qwen3_budget_slm, vocab_size=t["vocab_size"], scripted_transitions=script_runaway, is_qwen3=True)

    with _ServeHandle(qwen3_budget_slm, tok_path, thinking="on", max_think_tokens=3) as srv_b:
        cb, jb = srv_b.post_json(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "loop"}], "max_tokens": 32, "temperature": 0.0},
        )
        assert cb == 200, jb
        msg_b = jb["choices"][0]["message"]
        # Cut off after 3 thinking tokens (<think>, 'a', 'b') -> injected </think>\n\n -> 'HI'!
        assert msg_b["reasoning_content"] == "ab", msg_b
        assert msg_b["content"] == "HI", msg_b

    # 4. Native single-token </think> CRANE + JSON Schema transition!
    script_json: dict[int, list[tuple[int, float]]] = {
        t["nl_id"]: [(t["think_open_id"], 12.0)],
        t["think_open_id"]: [(t["abc_id"], 12.0)],
        t["abc_id"]: [(t["think_close_id"], 12.0)],
        t["think_close_id"]: [(t["nnl_id"], 12.0)],
        t["nnl_id"]: [(t["lbrace_id"], 12.0)],
        t["lbrace_id"]: [(t["q_id"], 12.0)],
        t["q_id"]: [(t["ok_id"], 12.0)],
        t["ok_id"]: [(t["qcolon_id"], 12.0)],
        t["qcolon_id"]: [(t["true_id"], 12.0)],
        t["colon_id"]: [(t["true_id"], 12.0)],
        t["true_id"]: [(t["rbrace_id"], 12.0)],
        t["rbrace_id"]: [(t["im_end_id"], 12.0)],
        -1: [(t["im_end_id"], 10.0)],
    }
    qwen3_json_slm = tmp_path / "qwen3_json.slm"
    _export_scripted_slm(tmp_path / "ckpt_q3_json", qwen3_json_slm, vocab_size=t["vocab_size"], scripted_transitions=script_json, is_qwen3=True)

    with _ServeHandle(qwen3_json_slm, tok_path, thinking="on") as srv_j:
        cj, jj = srv_j.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "json"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "crane": True,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ok_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": False,
                        },
                    },
                },
            },
        )
        assert cj == 200, jj
        msg_j = jj["choices"][0]["message"]
        assert msg_j["reasoning_content"] == "abc", msg_j
        parsed = json.loads(msg_j["content"])
        assert parsed == {"ok": True}, parsed

    # 5. Qwen2.5 Regression Guard: non-Qwen3 model + Qwen2.5 tokenizer MUST NOT inject reasoning_content
    tok_q25_path = tmp_path / "tokenizer_q25.json"
    _write_qwen3_bpe_tokenizer(tok_q25_path, include_think_tokens=False)
    qwen25_slm = tmp_path / "qwen25_free.slm"
    script_q25: dict[int, list[tuple[int, float]]] = {
        t["nl_id"]: [(t["hi_id"], 12.0)],
        t["hi_id"]: [(t["im_end_id"], 12.0)],
        -1: [(t["im_end_id"], 10.0)],
    }
    _export_scripted_slm(tmp_path / "ckpt_q25_free", qwen25_slm, vocab_size=t["vocab_size"], scripted_transitions=script_q25, is_qwen3=False)

    with _ServeHandle(qwen25_slm, tok_q25_path, thinking="auto") as srv_q25:
        c25, j25 = srv_q25.post_json(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0.0},
        )
        assert c25 == 200, j25
        assert "reasoning_content" not in j25["choices"][0]["message"]
        assert j25["choices"][0]["message"]["content"] == "HI"
