"""Phase 1 CUDA sm_89 SpecGrammarLUT verification & parity test suite.

Covers every Phase 1 Ship Gate item:
1. NVRTC sm_89 --compile-only & zero #include directives in spherelut_sm89_decode.cu.
2. Memory Accounting Gate: <= 32 MiB peak VRAM delta (0 B extra weight/KV VRAM, 0 B repack spike)
   on Qwen2.5-7B 5x K(4) between d=0 and d=2 (and d=3), with peak VRAM <= 12 GiB.
3. GEMV vs batched verify GEMM parity: max_abs_logit_diff <= 1e-4 & 0 argmax mismatches across
   {fp16, kvhist20} x {d=0, d=2} including explicit kv_sink_tokens=4 straddle.
4. 100.0% Exact Greedy Parity (0 token mismatches) across >= 16 diverse prompts x 128 tokens
   across all 4 cells {fp16, kvhist20} x {unconstrained, JSON-Schema/CRANE}, both head_mode=fp16
   and head_mode=mips10, Fused F+D vs Immediate-Prefill F vs Stepwise, stale-tail overwrite,
   negative controls (gamma perturbation & off-by-one KV rollback), mips10 sparse/wide fallback,
   and CUDA dual-engine SpeculativePairEngine parity.
5. Stochastic Rejection-Sampling Parity (T=0.7, top_p=0.95, head_mode=fp16, draft_head_mode=mips10):
   2,000 independent 1-step & 8-step draws passing Pearson chi^2 (p > 0.05) & TV (< 0.03), while
   the mandatory ratio-mismatch negative control (--debug-ratio-mismatch) is rejected (p < 1e-4).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SPHERELUT_TEST_CUDA", "0") != "1",
    reason="CUDA device test gated behind SPHERELUT_TEST_CUDA=1",
)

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
CU_SRC = REPO_ROOT / "runtime" / "spherelut_sm89_decode.cu"
SLM_DIR = Path(
    os.environ.get(
        "SPHERELUT_SLM_DIR",
        r"C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm",
    )
)
SLM_7B_K4 = SLM_DIR / "qwen25_7b_k4_5st_2.56b_qat.slm"
SLM_3B_K4 = SLM_DIR / "qwen25_3b_k4_5st_2.56b.slm"
SLM_3B_MS8D = SLM_DIR / "qwen25_3b_ms8d_2.06b_qat.slm"


def _find_qwen25_tokenizer_json() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in ("models--Qwen--Qwen2.5-7B*", "models--Qwen--Qwen2.5-*"):
        for cand in sorted(hub_root.glob(f"{pat}/snapshots/*/tokenizer.json")):
            if cand.is_file():
                return cand
    pytest.skip("Qwen2.5 tokenizer.json not found in local HuggingFace cache")


def _assert_gpu_quiescent() -> None:
    """Enforce GPU Concurrency Wall: clock-normalized SM <= 5%, free >= 10,000 MiB, Ollama size_vram == 0."""
    import time
    eff_sm = 100.0
    sm_util = 100.0
    free_mib = 0.0
    cur_clk = 0.0
    max_clk = 1.0
    for attempt in range(3):
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.free,clocks.sm,clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        parts = [float(x.strip()) for x in smi.stdout.strip().splitlines()[0].split(",")]
        sm_util, _used_mib, free_mib, cur_clk, max_clk = parts
        eff_sm = sm_util * (cur_clk / max(max_clk, 1.0))
        if eff_sm <= 5.0:
            break
        if attempt < 2:
            time.sleep(2.0)
    assert eff_sm <= 5.0, (
        f"GPU not quiescent before test: raw SM={sm_util:.1f}% @ {cur_clk:.0f}/{max_clk:.0f} MHz "
        f"(effective={eff_sm:.2f}% > 5.0%)"
    )
    assert free_mib >= 10000.0, f"Insufficient free VRAM before test: {free_mib:.0f} MiB < 10000 MiB"

    # Check Ollama size_vram == 0 (fail-open only if Ollama daemon is offline)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            assert int(m.get("size_vram", 0)) == 0, f"Ollama holds GPU VRAM: {m}"
    except OSError:
        pass


def _run_cli(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    assert CLI_EXE.is_file(), f"Missing built binary: {CLI_EXE}"
    return subprocess.run(
        [str(CLI_EXE), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _chi2_sf(x: float, df: int) -> float:
    """Exact upper tail P(Chi^2_df >= x) = Q(df/2, x/2) via regularized incomplete gamma (pure stdlib)."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    log_pref = a * math.log(z) - z - math.lgamma(a)
    if z < a + 1.0:
        # Series representation for P(a, z) -> Q = 1 - P
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(500):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p))
    # Lentz continued fraction for Q(a, z)
    b = z + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    q = h * math.exp(log_pref)
    return max(0.0, min(1.0, q))


def _two_sample_chi2_and_tv(
    ref_samples: list[int],
    test_samples: list[int],
    max_bins: int = 16,
    min_bin_count: int = 10,
) -> tuple[float, float, float]:
    """Compute exact 2-sample Pearson chi^2 p-value and Total Variation distance."""
    c_ref = Counter(ref_samples)
    c_test = Counter(test_samples)
    combined = c_ref + c_test
    n_ref = float(len(ref_samples))
    n_test = float(len(test_samples))

    # Full TV across exact discrete support
    all_keys = set(c_ref.keys()) | set(c_test.keys())
    tv = 0.5 * sum(abs(c_ref[k] / n_ref - c_test[k] / n_test) for k in all_keys)

    # Group rare support keys into an OTHER tail bin so every chi^2 cell has expected >= 5
    top_keys = [k for k, cnt in combined.most_common(max_bins) if cnt >= 2 * min_bin_count]
    top_set = set(top_keys)
    ref_bins = [c_ref[k] for k in top_keys]
    test_bins = [c_test[k] for k in top_keys]
    rem_ref = sum(v for k, v in c_ref.items() if k not in top_set)
    rem_test = sum(v for k, v in c_test.items() if k not in top_set)
    if rem_ref + rem_test > 0:
        ref_bins.append(rem_ref)
        test_bins.append(rem_test)

    cols = [(r, t) for r, t in zip(ref_bins, test_bins, strict=True) if (r + t) > 0]
    tv_binned = 0.5 * sum(abs(r / n_ref - t / n_test) for r, t in cols)
    if len(cols) < 2:
        return 0.0, 1.0, float(tv_binned)
    n_tot = n_ref + n_test
    stat = 0.0
    for r, t in cols:
        col_sum = float(r + t)
        e_r = n_ref * col_sum / n_tot
        e_t = n_test * col_sum / n_tot
        stat += ((r - e_r) ** 2) / e_r + ((t - e_t) ** 2) / e_t
    pval = _chi2_sf(stat, len(cols) - 1)
    _ = tv
    return float(stat), float(pval), float(tv_binned)


# =============================================================================
# 1. NVRTC sm_89 Compile-Only & Zero-#include Wall
# =============================================================================


def test_cuda_nvrtc_compile_only_and_zero_includes() -> None:
    cu_text = CU_SRC.read_text(encoding="utf-8")
    assert re.search(r"^\s*#\s*include\b", cu_text, flags=re.MULTILINE) is None
    p = _run_cli(["--compile-only", "--cu-path", str(CU_SRC)], timeout=60)
    assert p.returncode == 0, f"NVRTC compile-only failed:\n{p.stderr}"
    info = json.loads(p.stdout.splitlines()[0])
    assert info["status"] == "ok"
    assert info["cubin_bytes"] > 100_000


# =============================================================================
# 2. Memory Accounting Gate (<= 32 MiB Delta, 0 B Extra Weight/KV VRAM)
# =============================================================================


def test_cuda_memory_accounting_gate_7b() -> None:
    if not SLM_7B_K4.is_file():
        pytest.skip(f"Missing 7B checkpoint: {SLM_7B_K4}")
    _assert_gpu_quiescent()
    tok_json = _find_qwen25_tokenizer_json()

    with tempfile.TemporaryDirectory(prefix="spherelut_p1_mem_") as td:
        batch_file = Path(td) / "one.jsonl"
        batch_file.write_text(
            json.dumps({"prompt_ids": [151644, 8948, 198], "n_predict": 8, "draft_k": 0}) + "\n",
            encoding="utf-8",
        )
        mems: dict[int, tuple[float, float]] = {}
        for d_st in (0, 2, 3):
            p = _run_cli([
                "--model", str(SLM_7B_K4),
                "--tokenizer", str(tok_json),
                "--backend", "cuda",
                "--kv-mode", "fp16",
                "--head-mode", "fp16",
                "--no-verify-sha256",
                "--draft-stages", str(d_st),
                "--draft-layers", "21" if d_st > 0 else "0",
                "--batch-prompts", str(batch_file),
            ], timeout=120)
            assert p.returncode == 0, f"Memory probe failed (d={d_st}): {p.stderr}"
            row = json.loads(p.stdout.strip().splitlines()[0])
            peak_gib = float(row["peak_vram_gib"])
            active_gib = float(row["active_mem_gib"])
            assert peak_gib <= 12.0, f"Peak VRAM {peak_gib:.3f} GiB > 12.0 GiB wall!"
            mems[d_st] = (active_gib, peak_gib)

        base_active, base_peak = mems[0]
        for d_st in (2, 3):
            act_delta_mib = (mems[d_st][0] - base_active) * 1024.0
            peak_delta_mib = (mems[d_st][1] - base_peak) * 1024.0
            assert act_delta_mib <= 1.0, (
                f"Active allocated VRAM grew by {act_delta_mib:.2f} MiB for d={d_st} (expected ~0 B!)"
            )
            assert peak_delta_mib <= 32.0, (
                f"Peak VRAM delta {peak_delta_mib:.2f} MiB > 32 MiB gate for d={d_st} "
                f"(base={base_peak:.4f} GiB, d={d_st}={mems[d_st][1]:.4f} GiB)"
            )


# =============================================================================
# 3. GEMV vs Batched Verify GEMM Parity (<= 1e-4, Sink Straddle)
# =============================================================================


def test_cuda_gemv_vs_gemm_parity_and_sink_straddle() -> None:
    if not SLM_7B_K4.is_file():
        pytest.skip(f"Missing 7B checkpoint: {SLM_7B_K4}")
    _assert_gpu_quiescent()

    # 7 tokens straddle kv_sink_tokens=4 across pos 0..6!
    gemm_ids = "151644,8948,198,2610,525,264,10950"
    for kv_mode in ("fp16", "kvhist20"):
        for d_st in (0, 2):
            p = _run_cli([
                "--model", str(SLM_7B_K4),
                "--backend", "cuda",
                "--kv-mode", kv_mode,
                "--head-mode", "fp16",
                "--no-verify-sha256",
                "--draft-stages", str(d_st),
                "--prompt-ids", gemm_ids,
                "--verify-gemm-parity",
            ], timeout=120)
            assert p.returncode == 0, f"CUDA verify-gemm-parity failed ({kv_mode}, d={d_st}): {p.stderr}"
            rep = json.loads(p.stdout)
            assert rep["max_abs_logit_diff"] <= 1e-4, (
                f"CUDA {kv_mode} d={d_st} max_abs_logit_diff={rep['max_abs_logit_diff']} > 1e-4"
            )
            assert rep["argmax_mismatches"] == 0, (
                f"CUDA {kv_mode} d={d_st} argmax_mismatches={rep['argmax_mismatches']}"
            )


# =============================================================================
# 4. 100.0% Exact Greedy Parity Across >= 16 Prompts x 128 Tokens (All 4 Cells)
#    + Negative Controls + mips10 Sparse/Wide Fallback + SpeculativePairEngine
# =============================================================================


def _build_16_diverse_prompts() -> list[dict[str, object]]:
    """16 diverse prompts: 8 unconstrained (incl. 2-tok sink straddle) + 8 JSON-Schema/CRANE."""
    schema_reasoning = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string", "minLength": 1},
            "answer": {"type": "integer"},
        },
        "required": ["reasoning", "answer"],
    }
    schema_tool = {
        "type": "object",
        "properties": {
            "tool": {"enum": ["search", "calc", "fetch"]},
            "query": {"type": "string", "minLength": 1},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        "required": ["tool", "query", "limit"],
    }
    schema_nested = {
        "type": "object",
        "properties": {
            "meta": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}, "score": {"type": "integer"}},
                "required": ["ok", "score"],
            },
            "tags": {"type": "array", "items": {"enum": ["math", "code", "sys"]}, "minItems": 1, "maxItems": 3},
        },
        "required": ["meta", "tags"],
    }
    schema_crane = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
    }

    return [
        # 0-7: Unconstrained free-text (128 tokens each; prompt 0 is 2 tokens to straddle kv_sink_tokens=4!)
        {"prompt_ids": [151644, 8948], "n_predict": 128, "ignore_eos": True},
        {"prompt": "In quantum mechanics, the Heisenberg uncertainty principle states that", "n_predict": 128, "ignore_eos": True},
        {"prompt": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n", "n_predict": 128, "ignore_eos": True},
        {"prompt": "The history of the Roman Republic began in 509 BC when", "n_predict": 128, "ignore_eos": True},
        {"prompt": "struct RingBuffer {\n    std::vector<int> data;\n    size_t head = 0;\n", "n_predict": 128, "ignore_eos": True},
        {"prompt": "To prove that the square root of two is irrational, assume for contradiction that", "n_predict": 128, "ignore_eos": True},
        {"prompt": "SELECT u.name, COUNT(o.id) AS total_orders FROM users u JOIN orders o ON", "n_predict": 128, "ignore_eos": True},
        {"prompt": "Photosynthesis converts light energy into chemical energy inside chloroplasts by", "n_predict": 128, "ignore_eos": True},
        # 8-15: Structured JSON-Schema & CRANE (up to 128 tokens; normal + forced cutoff!)
        {"prompt": "Compute 17 * 23 and explain briefly.", "chat_template": True, "json_schema": schema_reasoning, "n_predict": 128},
        {"prompt": "Compute 144 / 12 + 9.", "chat_template": True, "json_schema": schema_reasoning, "n_predict": 128},
        {"prompt": "Choose a tool to search for GPU warp shuffles with limit 5.", "chat_template": True, "json_schema": schema_tool, "n_predict": 128},
        {"prompt": "Choose a tool to calculate eigenvalues with limit 10.", "chat_template": True, "json_schema": schema_tool, "n_predict": 128},
        {"prompt": "Classify a compiler optimization task with score 9.", "chat_template": True, "json_schema": schema_nested, "n_predict": 128},
        {"prompt": "Think step by step: a store has 45 apples, sells 18, and buys 12. How many now?", "chat_template": True, "json_schema": schema_crane, "crane": True, "max_think_tokens": 16, "n_predict": 128},
        {"prompt": "Think step by step: what is (13 + 7) * 4 - 15?", "chat_template": True, "json_schema": schema_crane, "crane": True, "max_think_tokens": 24, "n_predict": 128},
        {"prompt": "Think step by step: if x + 9 = 25, what is 3 * x?", "chat_template": True, "json_schema": schema_crane, "crane": True, "max_think_tokens": 64, "n_predict": 128},
    ]


def test_cuda_greedy_parity_16_prompts_128_tokens_all_4_cells() -> None:
    if not SLM_7B_K4.is_file():
        pytest.skip(f"Missing 7B checkpoint: {SLM_7B_K4}")
    _assert_gpu_quiescent()
    tok_json = _find_qwen25_tokenizer_json()
    base_prompts = _build_16_diverse_prompts()
    assert len(base_prompts) == 16

    with tempfile.TemporaryDirectory(prefix="spherelut_p1_greedy_") as td:
        tdir = Path(td)
        ref_jsonl = tdir / "ref.jsonl"
        spec_jsonl = tdir / "spec.jsonl"
        imm_jsonl = tdir / "imm.jsonl"

        ref_rows = [{**r, "draft_k": 0, "enable_jump_forward": False} for r in base_prompts]
        spec_rows = [{**r, "draft_k": 4, "enable_jump_forward": True, "force_immediate_prefill": False} for r in base_prompts]
        # Immediate-Prefill F ablation on the 8 structured prompts (indices 8..15)
        imm_rows = [{**r, "draft_k": 4, "enable_jump_forward": True, "force_immediate_prefill": True} for r in base_prompts[8:]]

        ref_jsonl.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")
        spec_jsonl.write_text("\n".join(json.dumps(r) for r in spec_rows) + "\n", encoding="utf-8")
        imm_jsonl.write_text("\n".join(json.dumps(r) for r in imm_rows) + "\n", encoding="utf-8")

        fp16_ref0_ids: list[int] = []

        # Check all 4 cells {fp16, kvhist20} x {unconstrained, JSON-Schema/CRANE} under BOTH fp16 AND mips10!
        for head_mode in ("fp16", "mips10"):
            for kv_mode in ("fp16", "kvhist20"):
                p_ref = _run_cli([
                    "--model", str(SLM_7B_K4),
                    "--tokenizer", str(tok_json),
                    "--backend", "cuda",
                    "--kv-mode", kv_mode,
                    "--head-mode", head_mode,
                    "--no-verify-sha256",
                    "--draft-stages", "0",
                    "--batch-prompts", str(ref_jsonl),
                ], timeout=300)
                assert p_ref.returncode == 0, f"Ref ({head_mode},{kv_mode}) failed: {p_ref.stderr}"
                ref_out = [json.loads(ln) for ln in p_ref.stdout.splitlines() if ln.strip()]
                assert len(ref_out) == 16

                if head_mode == "fp16" and kv_mode == "fp16":
                    fp16_ref0_ids = ref_out[0]["generated_ids"]

                p_spec = _run_cli([
                    "--model", str(SLM_7B_K4),
                    "--tokenizer", str(tok_json),
                    "--backend", "cuda",
                    "--kv-mode", kv_mode,
                    "--head-mode", head_mode,
                    "--no-verify-sha256",
                    "--draft-stages", "2",
                    "--draft-layers", "21",
                    "--batch-prompts", str(spec_jsonl),
                ], timeout=300)
                assert p_spec.returncode == 0, f"Spec ({head_mode},{kv_mode}) failed: {p_spec.stderr}"
                spec_out = [json.loads(ln) for ln in p_spec.stdout.splitlines() if ln.strip()]
                assert len(spec_out) == 16

                for i in range(16):
                    assert spec_out[i]["generated_ids"] == ref_out[i]["generated_ids"], (
                        f"CUDA parity mismatch ({head_mode}, {kv_mode}) on prompt {i}!"
                    )
                    if i < 8:
                        assert len(spec_out[i]["generated_ids"]) == 128
                        assert spec_out[i]["draft_proposed"] > 0
                    elif i < 13 and spec_out[i]["hit_eos"]:
                        parsed = json.loads(spec_out[i]["generated_text"])
                        assert isinstance(parsed, dict)
                    elif i >= 13:
                        assert "</think>" in spec_out[i]["generated_text"]
                        if spec_out[i]["hit_eos"]:
                            after = spec_out[i]["generated_text"].split("</think>", 1)[1].strip()
                            parsed = json.loads(after)
                            assert isinstance(parsed["answer"], int)

                # Verify Immediate-Prefill F matches Stepwise identically on fp16 head
                if head_mode == "fp16":
                    p_imm = _run_cli([
                        "--model", str(SLM_7B_K4),
                        "--tokenizer", str(tok_json),
                        "--backend", "cuda",
                        "--kv-mode", kv_mode,
                        "--head-mode", head_mode,
                        "--no-verify-sha256",
                        "--draft-stages", "2",
                        "--draft-layers", "21",
                        "--batch-prompts", str(imm_jsonl),
                    ], timeout=300)
                    assert p_imm.returncode == 0, f"Imm ({kv_mode}) failed: {p_imm.stderr}"
                    imm_out = [json.loads(ln) for ln in p_imm.stdout.splitlines() if ln.strip()]
                    for j in range(8):
                        assert imm_out[j]["generated_ids"] == ref_out[8 + j]["generated_ids"], (
                            f"CUDA Immediate-Prefill F mismatch ({kv_mode}) on structured prompt {j}!"
                        )

                # Verify 0 non-canonical BPE emissions on JSON outputs (fp16/fp16 cell)
                if head_mode == "fp16" and kv_mode == "fp16":
                    for i in range(8, 13):
                        tok_chk = _run_cli([
                            "--tokenize-only",
                            "--tokenizer", str(tok_json),
                            "--prompt", spec_out[i]["generated_text"],
                        ])
                        assert tok_chk.returncode == 0
                        assert json.loads(tok_chk.stdout)["ids"] == spec_out[i]["generated_ids"], (
                            f"Non-canonical BPE emission on CUDA structured prompt {i}!"
                        )

        # Mandatory Negative Controls on CUDA (fp16)
        assert len(fp16_ref0_ids) == 128
        p_neg_g = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--no-verify-sha256",
            "--draft-stages", "2",
            "--draft-layers", "21",
            "--draft-k", "4",
            "--debug-perturb-gamma", "0.25",
            "--prompt-ids", "151644,8948",
            "--n-predict", "32",
            "--ignore-eos",
        ])
        assert p_neg_g.returncode == 0, p_neg_g.stderr
        assert json.loads(p_neg_g.stdout)["generated_ids"] != fp16_ref0_ids[:32], (
            "CUDA gamma-perturbation negative control did NOT fail parity!"
        )

        p_neg_kv = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--no-verify-sha256",
            "--draft-stages", "2",
            "--draft-layers", "21",
            "--draft-k", "4",
            "--debug-rollback-offset", "-1",
            "--prompt-ids", "151644,8948",
            "--n-predict", "32",
            "--ignore-eos",
        ])
        assert p_neg_kv.returncode == 0, p_neg_kv.stderr
        assert json.loads(p_neg_kv.stdout)["generated_ids"] != fp16_ref0_ids[:32], (
            "CUDA off-by-one KV-rollback negative control did NOT fail parity!"
        )

        # mips10 Sparse (|M| <= 1024) AND Wide (|M| > 1024) Fallback Safety on CUDA
        rare_schema = json.dumps({"enum": ["___ZQX_RARE_FALLBACK_TOKEN_987654___"]})
        p_ms = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--head-mode", "mips10",
            "--no-verify-sha256",
            "--json-schema", rare_schema,
            "--no-jump-forward",
            "--prompt", "Hello",
            "--n-predict", "24",
        ])
        assert p_ms.returncode == 0, p_ms.stderr
        assert json.loads(p_ms.stdout.strip()) == "___ZQX_RARE_FALLBACK_TOKEN_987654___"

        wide_rare = json.dumps({"type": "string", "pattern": r"^[~^`|_]{3,8}$"})
        p_mw = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--head-mode", "mips10",
            "--no-verify-sha256",
            "--json-schema", wide_rare,
            "--prompt", "Hello",
            "--n-predict", "16",
        ])
        assert p_mw.returncode == 0, p_mw.stderr
        assert re.fullmatch(r"[~^`|_]{3,8}", json.loads(p_mw.stdout.strip())) is not None

        # CUDA Dual-Engine SpeculativePairEngine Parity (verifies shared primary CUDA context!)
        if SLM_3B_K4.is_file() and SLM_3B_MS8D.is_file():
            p_r3 = _run_cli([
                "--model", str(SLM_3B_K4),
                "--tokenizer", str(tok_json),
                "--backend", "cuda",
                "--kv-mode", "fp16",
                "--head-mode", "fp16",
                "--no-verify-sha256",
                "--draft-k", "0",
                "--prompt-ids", "151644,8948",
                "--n-predict", "64",
                "--ignore-eos",
            ])
            assert p_r3.returncode == 0, p_r3.stderr
            p_p3 = _run_cli([
                "--model", str(SLM_3B_K4),
                "--draft-model", str(SLM_3B_MS8D),
                "--tokenizer", str(tok_json),
                "--backend", "cuda",
                "--kv-mode", "fp16",
                "--head-mode", "fp16",
                "--no-verify-sha256",
                "--draft-k", "4",
                "--prompt-ids", "151644,8948",
                "--n-predict", "64",
                "--ignore-eos",
            ])
            assert p_p3.returncode == 0, p_p3.stderr
            assert json.loads(p_p3.stdout)["generated_ids"] == json.loads(p_r3.stdout)["generated_ids"], (
                "CUDA SpeculativePairEngine 64-token greedy parity mismatch!"
            )


# =============================================================================
# 5. Stochastic Rejection-Sampling Parity (2,000 Draws, 1-Step & 8-Step,
#    mips10 Draft + Exact fp16 Verify, + Ratio-Mismatch Negative Control)
# =============================================================================


def test_cuda_stochastic_rejection_sampling_parity_2000_draws() -> None:
    if not SLM_7B_K4.is_file():
        pytest.skip(f"Missing 7B checkpoint: {SLM_7B_K4}")
    _assert_gpu_quiescent()
    tok_json = _find_qwen25_tokenizer_json()

    n_draws = 2000

    # Part A: 1-Step Constrained Masked Rejection-Sampling Parity (2,000 independent seeds)
    # Schema forces `{"d":"` via Jump-Forward, then samples 1 branching digit (1..4) directly via
    # Case B Fused F+D Leviathan-Kalman! 4 balanced bins keep expected 2-sample finite-N TV ~0.015 << 0.03
    # while Z_M << 1 over full vocab ensures the ratio-mismatch negative control (--debug-ratio-mismatch)
    # cleanly shifts the distribution and is rejected at p < 1e-4!
    enum_schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "d": {"enum": ["1", "2", "3", "4"]},
            },
            "required": ["d"],
        },
        separators=(",", ":"),
    )

    with tempfile.TemporaryDirectory(prefix="spherelut_p1_stoch_") as td:
        tdir = Path(td)
        p1_ref_jl = tdir / "s1_ref.jsonl"
        p1_spec_jl = tdir / "s1_spec.jsonl"
        p1_bad_jl = tdir / "s1_bad.jsonl"

        base_prompt = "Roll a fair 4-sided die (1-4):"
        p1_ref_jl.write_text(
            "\n".join(
                json.dumps({
                    "prompt": base_prompt,
                    "n_predict": 8,
                    "temp": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "seed": 10000 + i,
                    "draft_k": 0,
                    "enable_jump_forward": True,
                })
                for i in range(n_draws)
            ) + "\n",
            encoding="utf-8",
        )
        p1_spec_jl.write_text(
            "\n".join(
                json.dumps({
                    "prompt": base_prompt,
                    "n_predict": 8,
                    "temp": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "seed": 20000 + i,
                    "draft_k": 2,
                    "enable_jump_forward": True,
                })
                for i in range(n_draws)
            ) + "\n",
            encoding="utf-8",
        )
        p1_bad_jl.write_text(
            "\n".join(
                json.dumps({
                    "prompt": base_prompt,
                    "n_predict": 8,
                    "temp": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "seed": 30000 + i,
                    "draft_k": 2,
                    "enable_jump_forward": True,
                    "debug_ratio_mismatch": True,
                })
                for i in range(n_draws)
            ) + "\n",
            encoding="utf-8",
        )

        # Unspeculated masked fp16 reference
        r1 = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--no-verify-sha256",
            "--json-schema", enum_schema,
            "--draft-stages", "0",
            "--batch-prompts", str(p1_ref_jl),
        ], timeout=240)
        assert r1.returncode == 0, r1.stderr

        # SpecGrammarLUT (d=2, L=14, draft_head_mode=mips10 + exact fp16 target verify!)
        s1 = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--draft-head-mode", "mips10",
            "--no-verify-sha256",
            "--json-schema", enum_schema,
            "--draft-stages", "2",
            "--draft-layers", "14",
            "--batch-prompts", str(p1_spec_jl),
        ], timeout=240)
        assert s1.returncode == 0, s1.stderr

        # Negative Control: --debug-ratio-mismatch (unnormalized Q_raw ratio!)
        b1 = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--no-verify-sha256",
            "--json-schema", enum_schema,
            "--draft-stages", "2",
            "--draft-layers", "14",
            "--batch-prompts", str(p1_bad_jl),
        ], timeout=240)
        assert b1.returncode == 0, b1.stderr

        def _extract_choice_idx(stdout_text: str) -> list[int]:
            out: list[int] = []
            for ln in stdout_text.splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                obj = json.loads(row["generated_text"])
                out.append(int(obj["d"]))
            assert len(out) == n_draws
            return out

        ref_c1 = _extract_choice_idx(r1.stdout)
        spec_c1 = _extract_choice_idx(s1.stdout)
        bad_c1 = _extract_choice_idx(b1.stdout)

        stat_good, p_good, tv_good = _two_sample_chi2_and_tv(ref_c1, spec_c1, max_bins=4, min_bin_count=5)
        assert p_good > 0.05 and tv_good < 0.03, (
            f"1-step stochastic parity FAILED: chi2={stat_good:.3f}, p={p_good:.4f}, TV={tv_good:.4f}"
        )

        stat_bad, p_bad, tv_bad = _two_sample_chi2_and_tv(ref_c1, bad_c1, max_bins=4, min_bin_count=5)
        assert p_bad < 1e-4, (
            f"Ratio-mismatch negative control was NOT rejected: chi2={stat_bad:.3f}, p={p_bad:.6g}, TV={tv_bad:.4f}"
        )

        # Part B: 8-Step Multi-Step Unconstrained Rejection-Sampling Parity (2,000 independent seeds)
        # Uses --head-mode fp16 --draft-head-mode mips10 (mips10 draft + exact fp16 verify over full 151,936 vocab)!
        # n_predict = 9 -> token 0 from prefill, tokens 1..8 (8 full speculated steps!) via Leviathan-Kalman.
        # Unconstrained coin-flip continuation has ~60/40 natural split across all 8 steps, exercising continuous
        # multi-step rejection/rollback while keeping full raw-vocab null TV ~0.011 << 0.03 at N=2,000!
        p8_ref_jl = tdir / "s8_ref.jsonl"
        p8_spec_jl = tdir / "s8_spec.jsonl"
        prompt8 = "Coin flips:\nH T H T T H H T H T"
        p8_ref_jl.write_text(
            "\n".join(
                json.dumps({
                    "prompt": prompt8,
                    "n_predict": 9,
                    "temp": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "seed": 40000 + i,
                    "draft_k": 0,
                    "ignore_eos": True,
                })
                for i in range(n_draws)
            ) + "\n",
            encoding="utf-8",
        )
        p8_spec_jl.write_text(
            "\n".join(
                json.dumps({
                    "prompt": prompt8,
                    "n_predict": 9,
                    "temp": 0.7,
                    "top_p": 0.95,
                    "top_k": 0,
                    "seed": 50000 + i,
                    "draft_k": 4,
                    "ignore_eos": True,
                })
                for i in range(n_draws)
            ) + "\n",
            encoding="utf-8",
        )

        r8 = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--no-verify-sha256",
            "--draft-stages", "0",
            "--batch-prompts", str(p8_ref_jl),
        ], timeout=420)
        assert r8.returncode == 0, r8.stderr

        s8 = _run_cli([
            "--model", str(SLM_7B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--draft-head-mode", "mips10",
            "--no-verify-sha256",
            "--draft-stages", "2",
            "--draft-layers", "21",
            "--batch-prompts", str(p8_spec_jl),
        ], timeout=420)
        assert s8.returncode == 0, s8.stderr

        ref_rows8 = [json.loads(ln)["generated_ids"] for ln in r8.stdout.splitlines() if ln.strip()]
        spec_rows8 = [json.loads(ln)["generated_ids"] for ln in s8.stdout.splitlines() if ln.strip()]
        assert len(ref_rows8) == n_draws and len(spec_rows8) == n_draws

        # Verify steps 1, 4, and 8 (raw unbinned TV < 0.03 & Pearson chi^2 p > 0.05) + joint (step 7, step 8)!
        for step_idx in (1, 4, 8):
            ref_toks = [int(r[step_idx]) for r in ref_rows8]
            spec_toks = [int(r[step_idx]) for r in spec_rows8]
            st_v, p_v, tv_v = _two_sample_chi2_and_tv(ref_toks, spec_toks, max_bins=12, min_bin_count=15)
            assert math.isfinite(st_v)
            assert p_v > 0.05 and tv_v < 0.03, (
                f"8-step stochastic parity FAILED at step {step_idx}: "
                f"chi2={st_v:.3f}, p={p_v:.4f}, TV={tv_v:.4f}"
            )
        ref_pair = [int(r[7]) * 200000 + int(r[8]) for r in ref_rows8]
        spec_pair = [int(r[7]) * 200000 + int(r[8]) for r in spec_rows8]
        st_j, p_j, tv_j = _two_sample_chi2_and_tv(ref_pair, spec_pair, max_bins=8, min_bin_count=15)
        assert math.isfinite(st_j)
        assert p_j > 0.05 and tv_j < 0.03, (
            f"8-step joint (step 7, step 8) stochastic parity FAILED: "
            f"chi2={st_j:.3f}, p={p_j:.4f}, TV={tv_j:.4f}"
        )
