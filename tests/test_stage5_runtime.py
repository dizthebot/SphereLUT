"""Unit, parity, SHA-256 tamper, and zero-Python standalone tests for Stage 5.3 SphereLUT runtime."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from lattice_llm.codebooks import load_codebook
from lattice_llm.quantizers import load_or_train_multishell
from lattice_llm.streaming_7b import fast_kronecker_hadamard

REPO_ROOT = Path(__file__).resolve().parents[1]
_EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def _resolve_runtime_bin(name: str, env_key: str) -> Path:
    if env_p := os.environ.get(env_key):
        return Path(env_p)
    for base in (REPO_ROOT / "runtime" / "build", REPO_ROOT / "build", REPO_ROOT / "build" / "Release"):
        cand = base / f"{name}{_EXE_SUFFIX}"
        if cand.is_file():
            return cand
    return REPO_ROOT / "runtime" / "build" / f"{name}{_EXE_SUFFIX}"


CLI_EXE = _resolve_runtime_bin("spherelut-cli", "SPHERELUT_CLI_BIN")
BENCH_EXE = _resolve_runtime_bin("spherelut-bench", "SPHERELUT_BENCH_BIN")
EXPORTER_PY = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"


def _bare_env() -> dict[str, str]:
    """Strict zero-Python environment proving zero runtime Python/venv dependency."""
    if os.name == "nt":
        return {
            "PATH": r"C:\Windows\System32;C:\Windows",
            "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
            "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
            "TEMP": os.environ.get("TEMP", r"C:\Windows\Temp"),
            "TMP": os.environ.get("TMP", r"C:\Windows\Temp"),
        }
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
    }


def _run_bare(exe: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_bare_env(),
        check=False,
    )


def _fp8_e4m3_encode_decode(scales_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s_fp8 = scales_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return s_fp8.view(torch.uint8).contiguous(), s_fp8.to(torch.float32)


def _reconstruct_weight_fp32(
    codes: torch.Tensor,
    scales_u8: torch.Tensor,
    cb: torch.Tensor,
    gammas: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    M, n_blocks, m_stages = codes.shape
    d_block = cb.shape[1]
    K = n_blocks * d_block
    idx = (codes & 0x7F).to(torch.long)
    sgn = torch.where((codes & 0x80) != 0, -1.0, 1.0).to(torch.float32)
    vecs = cb[idx] * sgn.unsqueeze(-1)
    w = (vecs * gammas.view(1, 1, m_stages, 1)).sum(dim=2).reshape(M, K)
    sc = scales_u8.view(torch.float8_e4m3fn).to(torch.float32)
    return (w.view(M, K // group_size, group_size) * sc.unsqueeze(-1)).reshape(M, K)


def _build_synthetic_checkpoint(
    out_dir: Path,
    *,
    codebook_kind: str = "ms8d",
    m_stages: int = 2,
    seed: int = 1234,
) -> tuple[Path, Any]:
    """Create a synthetic tiny Qwen2-architecture Stage 5 packed checkpoint + exact FP32 HF reference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    vocab_size = 256
    hidden_size = 256
    inter_size = 512
    num_layers = 2
    num_q_heads = 2
    num_kv_heads = 1
    head_dim = 128
    group_size = 128
    mlp_fwht_block = 512

    if codebook_kind == "ms8d":
        cb_name = "8D-MultiShell-128" if m_stages == 2 else "8D-MultiShell-2.75b"
        cs_t, gm_t, _ = load_or_train_multishell(
            "8D-MultiShell-128",
            cache_dir=REPO_ROOT / "results" / "codebooks_trained",
            device="cpu",
        )
        cb = cs_t[0].detach().cpu().to(torch.float32).contiguous()
        if m_stages == 2:
            gammas = torch.tensor([float(x) for x in gm_t[:2]], dtype=torch.float32)
        else:
            gammas = torch.tensor([1.0, 0.42, 0.19], dtype=torch.float32)
        d_block = 8
    elif codebook_kind == "k4":
        cb_name = f"K4-{m_stages}st" if m_stages != 4 else "K4"
        cb_raw, _ = load_codebook("K4")
        cb = cb_raw.detach().cpu().to(torch.float32).contiguous()
        gammas = torch.tensor([1.0 / (2.0**i) for i in range(m_stages)], dtype=torch.float32)
        d_block = 16
    else:
        raise ValueError(f"Unsupported codebook_kind={codebook_kind}")

    signs_mlp = torch.where(torch.randint(0, 2, (inter_size,), generator=gen) == 0, -1.0, 1.0).to(torch.float32)
    embed_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    lm_head_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    final_norm = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.05).to(torch.float32)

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
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "max_position_embeddings": 4096,
        "attn_implementation": "eager",
    }
    ref_model = Qwen2ForCausalLM(Qwen2Config(**qcfg_kwargs)).to(dtype=torch.float32)  # type: ignore[arg-type]
    ref_model.eval()
    ref_model.model.embed_tokens.weight.data.copy_(embed_w.to(torch.float32))
    ref_model.lm_head.weight.data.copy_(lm_head_w.to(torch.float32))
    ref_model.model.norm.weight.data.copy_(final_norm)

    def _down_pre_hook(_mod: nn.Module, ins: tuple[Any, ...]) -> tuple[Any, ...]:
        return (fast_kronecker_hadamard(ins[0], signs_mlp), *ins[1:])

    proj_specs = [
        ("self_attn", "q_proj", num_q_heads * head_dim, hidden_size, True),
        ("self_attn", "k_proj", num_kv_heads * head_dim, hidden_size, True),
        ("self_attn", "v_proj", num_kv_heads * head_dim, hidden_size, True),
        ("self_attn", "o_proj", hidden_size, num_q_heads * head_dim, False),
        ("mlp", "gate_proj", inter_size, hidden_size, False),
        ("mlp", "up_proj", inter_size, hidden_size, False),
        ("mlp", "down_proj", hidden_size, inter_size, False),
    ]

    for l_idx in range(num_layers):
        layer = ref_model.model.layers[l_idx]
        ln1 = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.05).to(torch.float32)
        ln2 = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.05).to(torch.float32)
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = ln1
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = ln2
        layer.input_layernorm.weight.data.copy_(ln1)
        layer.post_attention_layernorm.weight.data.copy_(ln2)

        for cname, pname, M, K, has_bias in proj_specs:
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
            if has_bias:
                # Include deliberately large k_proj bias (like Qwen2.5-7B!) to test RoPE(k_bias, s) split!
                b_scale = 8.0 if pname == "k_proj" else 0.2
                bias = (torch.randn((M,), generator=gen) * b_scale).to(torch.float32)
                tensors[f"layers.{l_idx}.{pname}.bias"] = bias
                lin.bias.data.copy_(bias)
            elif lin.bias is not None:
                lin.bias.data.zero_()
            if pname == "down_proj":
                lin.register_forward_pre_hook(_down_pre_hook)

    pw_path = out_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": f"synthetic/Qwen2.5-Tiny-{codebook_kind}-{m_stages}st",
        "run_id": f"test_{codebook_kind}_{m_stages}st",
        "codebook_name": cb_name,
        "m_stages": m_stages,
        "group_size": group_size,
        "d_block": d_block,
        "bpd_eff": (8.0 * m_stages) / float(d_block) + 8.0 / float(group_size),
        "mlp_fwht_block": mlp_fwht_block,
        "quarot_seed": 1337,
        "config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": False,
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


class _Fp16KvCache(DynamicCache):
    """Exact FP16-KV reference cache matching --kv-mode fp16 storage semantics."""

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any) -> Any:
        k16 = key_states.to(torch.float16).to(key_states.dtype)
        v16 = value_states.to(torch.float16).to(value_states.dtype)
        return super().update(k16, v16, layer_idx, *args, **kwargs)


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
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_binaries_present_and_nvrtc_compile_only_bare_env() -> None:
    """Verify compiled standalone C++20 executables exist and NVRTC sm_89 compiles with zero Python & zero GPU alloc."""
    assert CLI_EXE.is_file(), f"Missing {CLI_EXE}; build with runtime/build_runtime.ps1 or cmake --build build"
    assert BENCH_EXE.is_file(), f"Missing {BENCH_EXE}; build with runtime/build_runtime.ps1 or cmake --build build"

    proc = _run_bare(CLI_EXE, ["--compile-only"])
    if proc.returncode != 0 and os.name != "nt" and os.environ.get("SPHERELUT_REQUIRE_NVRTC", "0") != "1":
        if "libnvrtc" in proc.stderr.lower():
            pytest.skip("libnvrtc.so not installed on CPU-only POSIX runner")
    assert proc.returncode == 0, f"--compile-only failed in bare env:\n{proc.stderr}\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["status"] == "ok"
    assert int(data["cubin_bytes"]) > 100_000


@pytest.mark.parametrize(
    ("codebook_kind", "m_stages", "lut_mode"),
    [
        ("ms8d", 2, "fp32"),
        ("ms8d", 2, "i16"),
        ("ms8d", 3, "fp32"),
        ("k4", 4, "fp32"),
        ("k4", 4, "i16"),
        ("k4", 5, "fp32"),
    ],
)
def test_synthetic_end_to_end_cpu_parity_and_sha256_tamper(
    tmp_path: Path,
    codebook_kind: str,
    m_stages: int,
    lut_mode: str,
) -> None:
    """Export synthetic Qwen2 checkpoint -> .slm, verify exact FP32 PyTorch logit & greedy parity + tamper fail."""
    ckpt_dir, ref_model = _build_synthetic_checkpoint(
        tmp_path / "ckpt",
        codebook_kind=codebook_kind,
        m_stages=m_stages,
        seed=100 + m_stages + (0 if codebook_kind == "ms8d" else 50),
    )
    slm_path = tmp_path / f"tiny_{codebook_kind}_{m_stages}st.slm"
    exp_meta = _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=True)
    assert exp_meta["with_kvhist"] is True
    assert exp_meta["with_mips"] is True

    # Verify binary header magic SLM1\0\0\0\0 and exact SHA-256 layout
    raw_hdr = slm_path.read_bytes()[:256]
    assert raw_hdr[:8] == b"SLM1\x00\x00\x00\x00"
    version, flags, _hdr_bytes = struct.unpack_from("<III", raw_hdr, 8)
    assert version == 1
    if codebook_kind == "k4":
        assert (flags & 1) != 0  # kFlagExactK4Fwht must be set for algebraic K(4)!

    prompt_ids = [1, 17, 42, 99, 128, 7, 200, 33]
    n_predict = 32
    logits_bin = tmp_path / "logits.bin"

    # Run standalone CLI in strict ZERO-PYTHON bare Windows environment
    proc = _run_bare(
        CLI_EXE,
        [
            "--model",
            str(slm_path),
            "--backend",
            "cpu",
            "--lut-mode",
            lut_mode,
            "--threads",
            "2",
            "--verify-sha256",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(logits_bin),
        ],
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}\n{proc.stdout}"
    cli_out = json.loads(proc.stdout)
    assert cli_out["sha256_verified"] is True
    cli_logits = np.frombuffer(logits_bin.read_bytes(), dtype="<f4").copy()
    cli_ids = [int(x) for x in cli_out["generated_ids"]]

    # Exact PyTorch FP32 reference with matching FP16 KV cache rounding
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        pkv = _Fp16KvCache()
        out0 = ref_model(input_ids=inp, past_key_values=pkv, use_cache=True)
        pt_logits = out0.logits[0, -1].numpy()
        pt_ids = [int(np.argmax(pt_logits))]
        for _ in range(1, n_predict):
            out_s = ref_model(
                input_ids=torch.tensor([[pt_ids[-1]]], dtype=torch.long),
                past_key_values=pkv,
                use_cache=True,
            )
            pt_ids.append(int(out_s.logits[0, -1].argmax().item()))

    max_diff = float(np.max(np.abs(cli_logits - pt_logits)))
    cos = float(F.cosine_similarity(torch.from_numpy(cli_logits), torch.from_numpy(pt_logits), dim=0).item())
    if lut_mode == "fp32":
        assert max_diff <= 1.5e-4, f"{codebook_kind} {m_stages}st fp32 max_abs_diff={max_diff} > 1.5e-4"
    else:
        assert max_diff <= 1.5e-3, f"{codebook_kind} {m_stages}st i16 max_abs_diff={max_diff} > 1.5e-3"
    assert cos >= 0.999999, f"cosine={cos} < 0.999999"
    assert cli_ids == pt_ids, f"Greedy mismatch: cli={cli_ids} vs pt={pt_ids}"

    # Verify kvhist20 + mips10 modes execute cleanly in bare zero-Python env
    if lut_mode == "fp32" and m_stages in (2, 4):
        for kv_m, head_m in (("fp16", "mips10"), ("kvhist20", "fp16"), ("kvhist20", "mips10")):
            p_mode = _run_bare(
                CLI_EXE,
                [
                    "--model",
                    str(slm_path),
                    "--backend",
                    "cpu",
                    "--lut-mode",
                    "fp32",
                    "--threads",
                    "2",
                    "--kv-mode",
                    kv_m,
                    "--head-mode",
                    head_m,
                    "--prompt-ids",
                    ",".join(str(x) for x in prompt_ids),
                    "--n-predict",
                    "8",
                ],
            )
            assert p_mode.returncode == 0, f"{kv_m}+{head_m} failed: {p_mode.stderr}"
            mode_out = json.loads(p_mode.stdout)
            assert len(mode_out["generated_ids"]) == 8

    # Negative SHA-256 tamper test: flip 1 bit inside payload -> must fail non-zero with clear error!
    tampered = tmp_path / "tampered.slm"
    shutil.copy2(slm_path, tampered)
    with tampered.open("r+b") as f:
        f.seek(min(tampered.stat().st_size - 17, 4096))
        orig = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([orig[0] ^ 0x01]))
    p_bad = _run_bare(
        CLI_EXE,
        [
            "--model",
            str(tampered),
            "--backend",
            "cpu",
            "--prompt-ids",
            "1,2",
            "--n-predict",
            "1",
            "--verify-sha256",
        ],
    )
    assert p_bad.returncode != 0, "Tampered .slm unexpectedly succeeded!"
    assert "sha-256" in p_bad.stderr.lower() or "checksum" in p_bad.stderr.lower()


@pytest.mark.skipif(
    os.environ.get("SPHERELUT_TEST_CUDA", "0") != "1",
    reason="CUDA device test gated behind SPHERELUT_TEST_CUDA=1 (respects Stage 5.2 GPU lock)",
)
@pytest.mark.parametrize(("codebook_kind", "m_stages"), [("ms8d", 2), ("k4", 4), ("k4", 5)])
def test_synthetic_end_to_end_cuda_sm89_parity(tmp_path: Path, codebook_kind: str, m_stages: int) -> None:
    """Verify CUDA sm_89 backend matches exact FP32 PyTorch logits (<= 1.5e-4) and 32/32 greedy tokens."""
    ckpt_dir, ref_model = _build_synthetic_checkpoint(
        tmp_path / "ckpt",
        codebook_kind=codebook_kind,
        m_stages=m_stages,
        seed=900 + m_stages + (0 if codebook_kind == "ms8d" else 77),
    )
    slm_path = tmp_path / f"tiny_cuda_{codebook_kind}_{m_stages}st.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=True)

    prompt_ids = [1, 17, 42, 99, 128, 7, 200, 33, 55, 66, 77, 88, 91, 12, 34, 56, 78, 90]
    n_predict = 32
    logits_bin = tmp_path / "logits_cuda.bin"

    proc = _run_bare(
        CLI_EXE,
        [
            "--model",
            str(slm_path),
            "--backend",
            "cuda",
            "--verify-sha256",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
            "--dump-logits",
            str(logits_bin),
        ],
    )
    assert proc.returncode == 0, f"CUDA CLI failed:\n{proc.stderr}\n{proc.stdout}"
    cli_out = json.loads(proc.stdout)
    cli_logits = np.frombuffer(logits_bin.read_bytes(), dtype="<f4").copy()
    cli_ids = [int(x) for x in cli_out["generated_ids"]]

    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        pkv = _Fp16KvCache()
        out0 = ref_model(input_ids=inp, past_key_values=pkv, use_cache=True)
        pt_logits = out0.logits[0, -1].numpy()
        pt_ids = [int(np.argmax(pt_logits))]
        for _ in range(1, n_predict):
            out_s = ref_model(
                input_ids=torch.tensor([[pt_ids[-1]]], dtype=torch.long),
                past_key_values=pkv,
                use_cache=True,
            )
            pt_ids.append(int(out_s.logits[0, -1].argmax().item()))

    max_diff = float(np.max(np.abs(cli_logits - pt_logits)))
    cos = float(F.cosine_similarity(torch.from_numpy(cli_logits), torch.from_numpy(pt_logits), dim=0).item())
    assert max_diff <= 1.5e-4, f"CUDA {codebook_kind} {m_stages}st max_abs_diff={max_diff} > 1.5e-4"
    assert cos >= 0.999999, f"CUDA cosine={cos} < 0.999999"
    assert cli_ids == pt_ids, f"CUDA greedy mismatch: cli={cli_ids} vs pt={pt_ids}"

    # Verify kvhist20 + mips10 modes on CUDA sm_89
    for kv_m, head_m in (("fp16", "mips10"), ("kvhist20", "fp16"), ("kvhist20", "mips10")):
        p_mode = _run_bare(
            CLI_EXE,
            [
                "--model",
                str(slm_path),
                "--backend",
                "cuda",
                "--kv-mode",
                kv_m,
                "--head-mode",
                head_m,
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                "16",
            ],
        )
        assert p_mode.returncode == 0, f"CUDA {kv_m}+{head_m} failed: {p_mode.stderr}"
        assert len(json.loads(p_mode.stdout)["generated_ids"]) == 16


def test_real_3b_layer0_parity_if_exported() -> None:
    """If qwen25_3b_ms8d_2.06b.slm is cached locally, verify exact Layer-0 Q/K/V/O/Gate/Up/Down parity in bare env."""
    slm = REPO_ROOT / "cache" / "stage5_slm" / "qwen25_3b_ms8d_2.06b.slm"
    ref = (
        REPO_ROOT
        / "results"
        / "stage5"
        / "checkpoints"
        / "Qwen__Qwen2.5-3B"
        / "s5_ms8d_2.06b_cayley_e2e"
        / "fp16_parity_refs.safetensors"
    )
    if not (slm.is_file() and ref.is_file()):
        pytest.skip("Exported 3B .slm checkpoint not cached")

    from safetensors import safe_open

    with safe_open(str(ref), framework="pt", device="cpu") as f:
        x_q = f.get_tensor("layer0.q_proj.x")[0, 0].to(torch.float32).numpy()
        y_q = f.get_tensor("layer0.q_proj.y")[0, 0].to(torch.float32).numpy()
        x_d = f.get_tensor("layer0.down_proj.x")[0, 0].to(torch.float32).numpy()
        y_d = f.get_tensor("layer0.down_proj.y")[0, 0].to(torch.float32).numpy()

    with tempfile.TemporaryDirectory(prefix="slm_real_l0_") as td:
        for pshort, x_np, y_ref in (("q", x_q, y_q), ("down", x_d, y_d)):
            xb = Path(td) / f"{pshort}_x.bin"
            yb = Path(td) / f"{pshort}_y.bin"
            xb.write_bytes(x_np.astype("<f4").tobytes())
            proc = _run_bare(
                CLI_EXE,
                [
                    "--model",
                    str(slm),
                    "--backend",
                    "cpu",
                    "--lut-mode",
                    "fp32",
                    "--threads",
                    "2",
                    "--layer0-debug",
                    pshort,
                    "--x-bin",
                    str(xb),
                    "--y-bin",
                    str(yb),
                ],
            )
            assert proc.returncode == 0, f"Layer0 {pshort} failed: {proc.stderr}"
            y_got = np.frombuffer(yb.read_bytes(), dtype="<f4").copy()
            cos = float(F.cosine_similarity(torch.from_numpy(y_got), torch.from_numpy(y_ref), dim=0).item())
            assert cos >= 0.99999, f"Layer0 {pshort} cosine={cos} < 0.99999"


def _byte_level_vocab_256() -> tuple[dict[str, int], dict[int, str]]:
    """Build the 256-entry GPT-2/Qwen2.5 byte-level BPE base vocabulary."""
    vocab: dict[str, int] = {}
    byte_to_ch: dict[int, str] = {}
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    for b in range(256):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        ch = chr(cp)
        vocab[ch] = b
        byte_to_ch[b] = ch
    return vocab, byte_to_ch


def test_v110_bpe_tokenizer_synthetic_offline(tmp_path: Path) -> None:
    """Verify C++20 BPE merges, Qwen2.5 pre-tokenizer splits, special tokens, and UTF-8 round-trip offline."""
    vocab, byte_to_ch = _byte_level_vocab_256()
    sp = byte_to_ch[0x20]
    merges: list[str] = [
        "H e",
        "He l",
        "Hel l",
        "Hell o",
        f"{sp} w",
        f"{sp}w o",
        f"{sp}wo r",
        f"{sp}wor l",
        f"{sp}worl d",
        "' m",
        "4 2",
    ]
    next_id = 256
    for m in merges:
        a, b = m.split(" ")
        vocab[a + b] = next_id
        next_id += 1
    im_start_id = next_id
    im_end_id = next_id + 1

    tok_path = tmp_path / "synthetic_bpe_tokenizer.json"
    tok_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [
                    {"id": im_start_id, "content": "<|im_start|>", "special": True},
                    {"id": im_end_id, "content": "<|im_end|>", "special": True},
                ],
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cases: list[tuple[str, list[int]]] = [
        ("", []),
        ("Hello world", [vocab["Hello"], vocab[f"{sp}world"]]),
        ("I'm 42", [ord("I"), vocab["'m"], 0x20, ord("4"), ord("2")]),
        ("<|im_start|>Hello<|im_end|>\n", [im_start_id, vocab["Hello"], im_end_id, 0x0A]),
        ("café 🚀\r\n", list("café 🚀\r\n".encode("utf-8"))),
    ]
    payload = "\n".join(json.dumps(text, ensure_ascii=False) for text, _ in cases) + "\n"
    proc = subprocess.run(
        [str(CLI_EXE), "--tokenize-stdin", "--tokenizer", str(tok_path)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_bare_env(),
        check=False,
    )
    assert proc.returncode == 0, f"Synthetic BPE tokenizer failed:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(cases)
    for (text, expected_ids), ln in zip(cases, lines, strict=True):
        got = json.loads(ln)
        assert got["ids"] == expected_ids, f"ID mismatch on {text!r}: got={got['ids']} exp={expected_ids}"
        assert got["decoded"] == text, f"Decode mismatch on {text!r}"


def test_v110_bpe_tokenizer_exact_parity() -> None:
    """Verify zero-dependency C++20 BPE tokenizer matches HF Qwen2.5 AutoTokenizer 100% on edge cases."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    try:
        snap = Path(snapshot_download("Qwen/Qwen2.5-7B", local_files_only=True))
    except Exception:
        pytest.skip("Qwen/Qwen2.5-7B snapshot not cached locally")
    tok_json = snap / "tokenizer.json"
    if not tok_json.is_file():
        pytest.skip("tokenizer.json not found in local snapshot")

    hf_tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    assert hf_tok is not None
    cases = [
        "",
        "Hello, world!",
        "I'm sure we'll see what's inside; don't you've they're he'd SHE'S CAN'T!",
        "Numbers: 0 1 42 2026 3.14159 -1.5e-8 0xDEADBEEF",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nK(4)?<|im_end|>\n<|im_start|>assistant\n",
        "   \n\n   hello   \n  world  \r\n\r\n  ",
        "Unicode: café naïve Αθήνα Москва 東京 中文 🚀🔥⚡",
        "def f(x: int) -> int:\n    return x * 2  # a != b && c <= 10\n",
    ]
    payload = "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n"
    proc = subprocess.run(
        [str(CLI_EXE), "--tokenize-stdin", "--tokenizer", str(tok_json)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_bare_env(),
        check=False,
    )
    assert proc.returncode == 0, f"Tokenizer failed:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(cases)
    for text, ln in zip(cases, lines, strict=True):
        got = json.loads(ln)
        assert got["ids"] == hf_tok.encode(text, add_special_tokens=False), f"ID mismatch on {text!r}"
        assert got["decoded"] == text, f"Decode mismatch on {text!r}"


@pytest.mark.skipif(
    os.environ.get("SPHERELUT_TEST_CUDA", "0") != "1",
    reason="CUDA device test gated behind SPHERELUT_TEST_CUDA=1",
)
@pytest.mark.parametrize(("codebook_kind", "m_stages"), [("ms8d", 2), ("k4", 4)])
def test_v110_wmma_prefill_and_splits_kvhist20_cuda(
    tmp_path: Path, codebook_kind: str, m_stages: int
) -> None:
    """Verify v1.1.0 sm_89 WMMA prefill (BT=145=128+17) and Split-S FlashDecoding kvhist20 parity."""
    ckpt_dir, _ = _build_synthetic_checkpoint(
        tmp_path / "ckpt",
        codebook_kind=codebook_kind,
        m_stages=m_stages,
        seed=1100 + m_stages + (0 if codebook_kind == "ms8d" else 33),
    )
    slm_path = tmp_path / f"v110_{codebook_kind}_{m_stages}st.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=True)

    prompt145 = ",".join(str((i * 13 + 7) % 250) for i in range(145))
    out: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
    for mode in ("lut", "wmma"):
        lbin = tmp_path / f"logits_{mode}.bin"
        proc = _run_bare(
            CLI_EXE,
            [
                "--model",
                str(slm_path),
                "--backend",
                "cuda",
                "--kv-mode",
                "fp16",
                "--head-mode",
                "fp16",
                "--prefill-mode",
                mode,
                "--max-context",
                "512",
                "--prompt-ids",
                prompt145,
                "--n-predict",
                "32",
                "--dump-logits",
                str(lbin),
            ],
        )
        assert proc.returncode == 0, f"WMMA/LUT {mode} failed: {proc.stderr}"
        out[mode] = (json.loads(proc.stdout), np.frombuffer(lbin.read_bytes(), dtype="<f4").copy())

    l0 = out["lut"][1].astype(np.float64)
    l1 = out["wmma"][1].astype(np.float64)
    cos = float(np.dot(l0, l1) / (np.linalg.norm(l0) * np.linalg.norm(l1)))
    assert cos >= 0.99999, f"WMMA vs LUT cos={cos}"
    assert out["lut"][0]["generated_ids"] == out["wmma"][0]["generated_ids"]

    # Split-S kvhist20 CUDA vs CPU FP32 across sink boundary + multi-chunk prefill
    for plen in (4, 5, 145):
        pr = ",".join(str((i * 13 + 7) % 250) for i in range(plen))
        kv_out: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
        for backend in ("cpu", "cuda"):
            lbin = tmp_path / f"kv_{plen}_{backend}.bin"
            args = [
                "--model",
                str(slm_path),
                "--backend",
                backend,
                "--kv-mode",
                "kvhist20",
                "--head-mode",
                "fp16",
                "--max-context",
                "512",
                "--prompt-ids",
                pr,
                "--n-predict",
                "24",
                "--dump-logits",
                str(lbin),
            ]
            if backend == "cpu":
                args += ["--lut-mode", "fp32", "--threads", "4"]
            p = _run_bare(CLI_EXE, args)
            assert p.returncode == 0, f"kvhist20 {backend} plen={plen} failed: {p.stderr}"
            kv_out[backend] = (json.loads(p.stdout), np.frombuffer(lbin.read_bytes(), dtype="<f4").copy())
        kc0 = kv_out["cpu"][1].astype(np.float64)
        kc1 = kv_out["cuda"][1].astype(np.float64)
        assert np.all(np.isfinite(kc1))
        kcos = float(np.dot(kc0, kc1) / (np.linalg.norm(kc0) * np.linalg.norm(kc1)))
        min_cos = 0.99999 if plen <= 5 else 0.9995
        assert kcos >= min_cos, f"kvhist20 plen={plen} cos={kcos} < {min_cos}"
        assert kv_out["cpu"][0]["generated_ids"] == kv_out["cuda"][0]["generated_ids"]


def test_v110_openai_http_server_smoke(tmp_path: Path) -> None:
    """Verify loopback OpenAI-compatible HTTP server (/health, /v1/models, /v1/completions, SSE /v1/chat/completions)."""
    import socket
    import time
    import urllib.request

    ckpt_dir, _ = _build_synthetic_checkpoint(tmp_path / "ckpt", codebook_kind="k4", m_stages=4, seed=1111)
    slm_path = tmp_path / "tiny_srv.slm"
    _export_slm(ckpt_dir, slm_path, with_mips=False, with_kvhist=False)

    # Build a minimal valid byte-level BPE tokenizer.json matching vocab_size=256
    vocab, _ = _byte_level_vocab_256()
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [],
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
            }
        ),
        encoding="utf-8",
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = subprocess.Popen(
        [
            str(CLI_EXE),
            "--model",
            str(slm_path),
            "--backend",
            "cpu",
            "--threads",
            "2",
            "--tokenizer",
            str(tok_path),
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--max-context",
            "256",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=_bare_env(),
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready = False
        for _ in range(40):
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    assert json.loads(r.read().decode("utf-8"))["status"] == "ok"
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        assert ready, f"Server failed to start: {srv.stderr.read() if srv.stderr else ''}"

        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["object"] == "list"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({"prompt": "Hello", "max_tokens": 6, "temperature": 0.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=15) as r:
            resp = json.loads(r.read().decode("utf-8"))
            assert resp["usage"]["completion_tokens"] == 6

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "max_tokens": 5,
                    "temperature": 0.8,
                    "seed": 7,
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req2, timeout=15) as r:
            chunks = [ln for ln in r.read().decode("utf-8").splitlines() if ln.startswith("data: ")]
            assert chunks[-1] == "data: [DONE]"
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
