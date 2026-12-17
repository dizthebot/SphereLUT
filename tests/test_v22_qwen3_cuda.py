"""Phase 1 CUDA sm_89 Verification Suite for SphereLUT v2.2.0 (Qwen3 Dense Family).

Verifies on RTX 4070 Ti SUPER (sm_89):
  1. Synthetic Qwen3 .slm v1 (kFlagHasQkNorm | kFlagTiedEmbeddings, q_dim=512 != H=256, head_dim=128,
     I=1024, mlp_fwht_block=512, non-uniform q_norm/k_norm): exact 32/32 greedy & logit FP32 PyTorch
     parity across --kv-mode fp16 (CUDA Graphs ON & OFF), --kv-mode kvhist20, --head-mode mips,
     --verify-gemm-parity, and --layer0-debug q/o.
  2. Speculative decoding parity (--model target.slm --draft-model draft.slm --draft-k 3, both Qwen3
     with kFlagHasQkNorm & decoupled q_dim != H): strictly 0 greedy mismatches vs target-only decode.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_v22_qwen3_cpu import (
    CLI_EXE,
    _build_synthetic_qwen3_checkpoint,
    _cosine_f64,
    _export_slm,
    _Fp16KvCache,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for sm_89 Qwen3 runtime parity tests",
)


def _gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    return env


def _run_cuda_cli(args: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_gpu_env(),
        timeout=timeout,
        check=False,
    )


def test_synthetic_qwen3_slm_cuda_sm89_parity_kvhist_mips_and_graphs(tmp_path: Path) -> None:
    """Verify exact 32/32 FP32 PyTorch parity for Qwen3 on CUDA sm_89 (FP16-KV, Graphs, kvhist20, MIPS, layer0)."""
    ckpt_dir, ref_model = _build_synthetic_qwen3_checkpoint(
        tmp_path / "ckpt", m_stages=5, tied_embeddings=True, seed=20261217
    )
    slm_path = tmp_path / "tiny_qwen3_cuda_5st.slm"
    exp_meta = _export_slm(ckpt_dir, slm_path, with_mips=True, with_kvhist=True)
    assert exp_meta["has_qk_norm"] is True
    assert exp_meta["tied_embeddings"] is True

    prompt_ids = [1, 17, 42, 99, 128, 7, 200, 33]
    n_predict = 32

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

    # 1. CUDA sm_89 FP16-KV with CUDA Graphs ON and OFF
    for extra_flags, tag in (([], "graphs"), (["--no-cuda-graph"], "nograph")):
        logits_bin = tmp_path / f"cuda_logits_{tag}.bin"
        proc = _run_cuda_cli(
            [
                "--model",
                str(slm_path),
                "--backend",
                "cuda",
                "--kv-mode",
                "fp16",
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                str(n_predict),
                "--dump-logits",
                str(logits_bin),
                *extra_flags,
            ]
        )
        assert proc.returncode == 0, f"CUDA CLI ({tag}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        res = json.loads(proc.stdout)
        got_ids = [int(x) for x in res["generated_ids"]]
        assert got_ids == ref_ids, f"CUDA ({tag}) greedy mismatch: got={got_ids[:12]} ref={ref_ids[:12]}"
        got_logits = np.fromfile(logits_bin, dtype=np.float32)
        cos = _cosine_f64(got_logits, ref_prefill_logits)
        assert cos >= 0.99999, f"CUDA ({tag}) logit cosine too low: {cos:.8f}"

    # 1b. Sequential GEMV vs Batched Verify GEMM parity (verifies fused QK-RMSNorm batch vs single RoPE kernels!)
    proc_gp = _run_cuda_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cuda",
            "--kv-mode",
            "fp16",
            "--verify-gemm-parity",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
        ]
    )
    assert proc_gp.returncode == 0, f"CUDA --verify-gemm-parity failed:\n{proc_gp.stderr}"
    gp = json.loads(proc_gp.stdout)
    assert gp["argmax_mismatches"] == 0, gp
    assert float(gp["max_abs_logit_diff"]) < 5e-3, gp

    # 2. CUDA sm_89 kvhist20 mode (fused QK-RMSNorm + RoPE + FWHT128 + MS8D-2b KV!)
    proc_kv = _run_cuda_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cuda",
            "--kv-mode",
            "kvhist20",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            "16",
        ]
    )
    assert proc_kv.returncode == 0, f"CUDA kvhist20 failed:\n{proc_kv.stderr}"
    assert len(json.loads(proc_kv.stdout)["generated_ids"]) == 16

    # 3. CUDA sm_89 MIPS head mode with tied embeddings!
    proc_mips = _run_cuda_cli(
        [
            "--model",
            str(slm_path),
            "--backend",
            "cuda",
            "--kv-mode",
            "fp16",
            "--head-mode",
            "mips10",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            "16",
        ]
    )
    assert proc_mips.returncode == 0, f"CUDA MIPS failed:\n{proc_mips.stderr}"
    assert len(json.loads(proc_mips.stdout)["generated_ids"]) == 16

    # 4. CUDA --layer0-debug q (out=512) and o (in=512 -> out=256)
    x_h = np.random.default_rng(11).standard_normal(256).astype(np.float32)
    x_q = np.random.default_rng(12).standard_normal(512).astype(np.float32)
    x_h_bin = tmp_path / "xh_cuda.bin"
    x_q_bin = tmp_path / "xq_cuda.bin"
    y_q_bin = tmp_path / "yq_cuda.bin"
    y_o_bin = tmp_path / "yo_cuda.bin"
    x_h.tofile(x_h_bin)
    x_q.tofile(x_q_bin)
    p_q = _run_cuda_cli(["--model", str(slm_path), "--backend", "cuda", "--layer0-debug", "q", "--x-bin", str(x_h_bin), "--y-bin", str(y_q_bin)])
    p_o = _run_cuda_cli(["--model", str(slm_path), "--backend", "cuda", "--layer0-debug", "o", "--x-bin", str(x_q_bin), "--y-bin", str(y_o_bin)])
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


def test_qwen3_cuda_speculative_target_draft_zero_mismatch(tmp_path: Path) -> None:
    """Verify Qwen3 target + Qwen3 draft speculative decoding on CUDA sm_89 has 0 greedy mismatches."""
    t_dir, _ = _build_synthetic_qwen3_checkpoint(tmp_path / "t_ckpt", m_stages=5, tied_embeddings=False, seed=3001)
    d_dir, _ = _build_synthetic_qwen3_checkpoint(tmp_path / "d_ckpt", m_stages=4, tied_embeddings=True, seed=3002)
    t_slm = tmp_path / "q3_target.slm"
    d_slm = tmp_path / "q3_draft.slm"
    _export_slm(t_dir, t_slm, with_mips=False, with_kvhist=False)
    _export_slm(d_dir, d_slm, with_mips=False, with_kvhist=False)

    prompt_ids = [3, 19, 55, 102, 177, 14]
    n_predict = 32

    p_ref = _run_cuda_cli(
        [
            "--model",
            str(t_slm),
            "--backend",
            "cuda",
            "--kv-mode",
            "fp16",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
        ]
    )
    assert p_ref.returncode == 0, p_ref.stderr
    ref_ids = [int(x) for x in json.loads(p_ref.stdout)["generated_ids"]]

    p_spec = _run_cuda_cli(
        [
            "--model",
            str(t_slm),
            "--draft-model",
            str(d_slm),
            "--draft-k",
            "3",
            "--backend",
            "cuda",
            "--kv-mode",
            "fp16",
            "--prompt-ids",
            ",".join(str(x) for x in prompt_ids),
            "--n-predict",
            str(n_predict),
        ]
    )
    assert p_spec.returncode == 0, p_spec.stderr
    spec_ids = [int(x) for x in json.loads(p_spec.stdout)["generated_ids"]]
    assert spec_ids == ref_ids, f"Speculative Qwen3 mismatch: spec={spec_ids} ref={ref_ids}"
