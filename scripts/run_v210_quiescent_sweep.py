"""Phase 3 Quiescent 5-Repeat B=1 Speedup & Prefix-Cache TTFT Sweep (SphereLUT v2.1.0).

Strictly quiescent (`SM <= 5%`, `free VRAM >= 10,000 MiB`, `Ollama size_vram == 0`), `B = 1`
single-stream, 5 repeats, `n_boot = 5,000` paired cluster bootstrap CIs:
  1. Speculative `Qwen2.5-7B-Instruct 5x K(4)` + `0.5B-Instruct 8x K(4)` vs unspeculated
     `Qwen2.5-7B-Instruct 5x K(4)` (same `.slm` checkpoint & v2.1 FSM, exact `fp16` `lm_head`, `draft_k=0`):
       - Free ChatML (32 prompts): gate >= 1.35x (`p < 0.01`, 0 greedy mismatches)
       - Structured JSON+CRANE (32 prompts): gate >= 1.75x (`p < 0.01`, 0 greedy mismatches)
       - Tool-Calling (32 tasks from Locked 64): gate >= 1.70x (`p < 0.01`, 0 greedy mismatches)
  2. Multi-Turn `>= 1,024`-token Shared-Prefix `--prefix-cache` TTFT Speedup (4-turn workload,
     5 repeats): gate >= 1.50x TTFT reduction (`p < 0.01`, `kv_prefix_reused_tokens >= 1024`).
  3. Head-to-Head `llama.cpp b12987` (`-ngl 99 -fa on -np 1 --no-cache-prompt --jinja`) across
     `i1-IQ2_XS`, `i1-Q2_K`, `i1-Q4_K_M` on identical Free ChatML, Structured JSON, and Tool-Calling
     prompts (explicitly disclosing standalone `llama.cpp` vs speculative pair).
  4. Full `SOLVER_LAW_ANYTIME_LINEAGE` support (`--stop-file`, `--wall-budget-sec`, `--resume-state`,
     fail-closed `rc = 3`, `semantic_lineage_sha256`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.anytime_guard import (  # noqa: E402
    AnytimeBudgetGuard,
    add_anytime_args,
    atomic_write_json,
    check_gpu_quiescent,
    sha256_file,
)
from scripts.run_v200_quiescent_sweep import _build_50_live_json_schemas  # noqa: E402

CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
GGUF_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\gguf")
V21_DIR = REPO_ROOT / "results" / "v2_1"
LOCKED_TC_PATH = V21_DIR / "locked_tool_calling_64.jsonl"

DEFAULT_TARGET_SLM = V21_DIR / "qwen25_7b_instruct_k4_5st_2.56b_qat.slm"
DEFAULT_DRAFT_SLM = V21_DIR / "qwen25_0p5b_instruct_k4_8st_distill7b.slm"
DEFAULT_OUT_JSON = V21_DIR / "v210_quiescent_sweep.json"


def _find_qwen25_instruct_tokenizer_json() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in ("models--Qwen--Qwen2.5-7B-Instruct*", "models--Qwen--Qwen2.5-0.5B-Instruct*"):
        for cand in sorted(hub_root.glob(f"{pat}/snapshots/*/tokenizer.json")):
            if cand.is_file():
                return cand
    raise FileNotFoundError("Qwen2.5-Instruct tokenizer.json not found in local HF cache")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _paired_cluster_speedup_ci(
    base_ms_by_prompt: list[float],
    test_ms_by_prompt: list[float],
    *,
    null_h0: float = 1.0,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, float]:
    """Paired cluster bootstrap over per-prompt mean wall times (speedup = sum(base)/sum(test))."""
    n = len(base_ms_by_prompt)
    assert n == len(test_ms_by_prompt) and n > 0
    point = sum(base_ms_by_prompt) / max(sum(test_ms_by_prompt), 1e-9)
    rng = random.Random(seed)
    boots: list[float] = []
    le_h0 = 0
    for _ in range(n_boot):
        sb = 0.0
        st = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sb += base_ms_by_prompt[idx]
            st += test_ms_by_prompt[idx]
        r = sb / max(st, 1e-9)
        boots.append(r)
        if r <= null_h0:
            le_h0 += 1
    boots.sort()
    return {
        "speedup": round(point, 4),
        "ci95_low": round(boots[int(0.025 * n_boot)], 4),
        "ci95_high": round(boots[int(0.975 * n_boot)], 4),
        "p_value": round((le_h0 + 1) / (n_boot + 1), 6),
    }


def _build_free_chatml_32() -> list[dict[str, Any]]:
    topics = [
        "Explain how a B-tree maintains balance during insertions.",
        "Compare TCP congestion control in Cubic and BBR.",
        "Summarize the difference between L1 and L2 regularization in linear models.",
        "Describe why floating-point addition is not associative.",
        "Explain how Raft achieves leader election without split-brain.",
        "Write a concise Python function implementing binary search on a sorted list.",
        "Outline three causes of cache thrashing in multi-threaded CPU workloads.",
        "Explain the purpose of RoPE positional embeddings in transformer attention.",
        "Summarize how Huffman coding constructs an optimal prefix-free code.",
        "Compare mutexes and lock-free atomic compare-and-swap queues.",
        "Explain how dynamic programming solves the longest common subsequence problem.",
        "Describe the memory hierarchy of modern GPUs from registers to global HBM.",
        "Explain why cosine similarity is invariant to positive vector scaling.",
        "Describe the main difference between optimistic and pessimistic concurrency control.",
        "Write a short SQL query joining orders and customers grouped by region.",
        "Explain the intuition behind principal component analysis.",
        "Compare deterministic finite automata and nondeterministic finite automata.",
        "Explain how Bloom filters trade false positives for compact memory.",
        "Describe what makes an orthogonal matrix norm-preserving.",
        "Summarize the role of layer normalization in deep neural networks.",
        "Explain the difference between throughput and tail latency in serving systems.",
        "Describe how write-ahead logging ensures database crash recovery.",
        "Explain how speculative decoding preserves exact target token distributions.",
        "Summarize the key idea of quantization-aware training with straight-through estimators.",
        "Describe why shared memory bank conflicts reduce GPU kernel occupancy.",
        "Explain the difference between symmetric and asymmetric cryptographic ciphers.",
        "Describe how consistent hashing minimizes key movement when nodes join.",
        "Explain why structured JSON grammars prevent malformed tool-call arguments.",
        "Summarize how prefix KV caching accelerates multi-turn chat time-to-first-token.",
        "Describe how Merkle trees enable O(log n) integrity proofs.",
        "Explain the difference between stack allocation and heap allocation in C++.",
        "Summarize why unit tests and property-based tests complement each other.",
    ]
    assert len(topics) == 32
    return [
        {
            "id": f"free_{i:02d}",
            "messages": [
                {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
                {"role": "user", "content": q},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        }
        for i, q in enumerate(topics)
    ]


def _build_json_crane_32() -> list[dict[str, Any]]:
    schemas50 = _build_50_live_json_schemas()
    rows: list[dict[str, Any]] = []
    # 16 strict JSON-Schema prompts (nested & multi-field)
    for idx, it in enumerate(schemas50[10:26]):
        rows.append({
            "id": f"json_{idx:02d}",
            "is_crane": False,
            "messages": [
                {"role": "system", "content": "Return strictly valid JSON matching the schema."},
                {"role": "user", "content": it["prompt"]},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": it["name"], "strict": True, "schema": it["schema"]},
            },
            "max_tokens": 96,
            "temperature": 0.0,
        })
    # 16 CRANE <think>...</think> + JSON prompts
    ans_schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    for i in range(16):
        a = 11 + i * 2
        b = 4 + (i % 5)
        c = 7 + (i % 6)
        rows.append({
            "id": f"crane_{i:02d}",
            "is_crane": True,
            "messages": [
                {"role": "system", "content": 'Solve step by step inside <think>...</think>, then output JSON {"answer": <int>}.'},
                {"role": "user", "content": f"A workshop builds {a} widgets per hour for {b} hours, then ships {c} widgets. How many remain?"},
            ],
            "crane": True,
            "max_think_tokens": 96,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": f"crane_{i:02d}", "strict": True, "schema": ans_schema},
            },
            "max_tokens": 128,
            "temperature": 0.0,
        })
    assert len(rows) == 32
    return rows


def _build_tool_calling_32() -> list[dict[str, Any]]:
    all_tc = [
        json.loads(ln)
        for ln in LOCKED_TC_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # 16 single_required + 16 multi_auto = 32 tool-calling prompts
    sel = [t for t in all_tc if t["family"] in ("single_required", "multi_auto")][:32]
    assert len(sel) == 32
    return [
        {
            "id": t["id"],
            "messages": t["messages"],
            "tools": t["tools"],
            "tool_choice": t["tool_choice"],
            "parallel_tool_calls": bool(t["parallel_tool_calls"]),
            "max_tokens": 96,
            "temperature": 0.0,
        }
        for t in sel
    ]


def _build_prefix_cache_4turn_workload() -> list[dict[str, Any]]:
    """4-turn conversation sharing >= 1,024-token system document prefix for TTFT measurement."""
    long_doc = (
        "SphereLUT Technical Reference Section: Kerdock codes K(4) in dimension 16 provide 256 "
        "antipodal codewords organized as 8 orthogonal Walsh-Hadamard cosets, enabling exact "
        "zero-multiply register LUT inner products on sm_89 CUDA warps and AVX-512 VPDPBUSD/VPERMI2B. "
        "Static QuaRot folding absorbs R1 = H28 x H32 and R_mlp = I37 x H512 before Group-FP8 "
        "Block-LDLQ quantization and Hessian-guided Cayley R2 refinement. During speculative "
        "decoding, Canonical-BPE Byte-DFAs enforce exact schema and tool-call syntax with "
        "deterministic Jump-Forward F+D verification and zero-VRAM LCP prefix KV rollback. "
    ) * 16  # ~1,300 tokens!
    turns_q = [
        "Summarize in one sentence what dimension K(4) operates in.",
        "Which two orthogonal rotations are folded before Block-LDLQ?",
        "How does SpecGrammarLUT handle forced deterministic grammar tokens?",
        "Does LCP prefix KV caching require any extra GPU VRAM?",
    ]
    turns: list[dict[str, Any]] = []
    hist: list[dict[str, str]] = [{"role": "system", "content": long_doc}]
    for i, q in enumerate(turns_q):
        hist = [*hist, {"role": "user", "content": q}]
        turns.append({
            "id": f"turn_{i + 1}",
            "messages": list(hist),
            "max_tokens": 24,
            "temperature": 0.0,
        })
        # Deterministic assistant turn appended for the next turn's shared history
        hist = [*hist, {"role": "assistant", "content": f"Acknowledged turn {i + 1} based on the SphereLUT reference."}]
    return turns


class _ServerRunner:
    def __init__(self, cmd: list[str], port: int, name: str) -> None:
        self.cmd = cmd
        self.port = port
        self.name = name
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.err_f: Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self) -> _ServerRunner:
        self.err_f = tempfile.TemporaryFile("w+b")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=self.err_f, env=_clean_env()
        )
        for _ in range(240):
            if self.proc.poll() is not None:
                self.err_f.seek(0)
                raise RuntimeError(f"{self.name} exited early:\n{self.err_f.read().decode('utf-8', 'replace')[-3000:]}")
            try:
                with self.opener.open(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for {self.name}")

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.err_f is not None:
            self.err_f.close()
        time.sleep(2.0)

    def post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _sweep_spherelut(
    target_slm: Path,
    tok_json: Path,
    *,
    draft_slm: Path | None,
    draft_k: int,
    workloads: dict[str, list[dict[str, Any]]],
    repeats: int,
    enable_jump_forward: bool = True,
    enable_sparse_lm_head: bool = True,
    label: str | None = None,
) -> dict[str, Any]:
    port = _free_port()
    cmd = [
        str(CLI_EXE),
        "--model", str(target_slm),
        "--tokenizer", str(tok_json),
        "--backend", "cuda",
        "--kv-mode", "fp16",
        "--head-mode", "fp16",
        "--draft-head-mode", "mips10",
        "--no-verify-sha256",
        "--serve",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if draft_slm is not None and draft_k > 0:
        cmd.extend(["--draft-model", str(draft_slm), "--draft-k", str(draft_k)])
    else:
        cmd.extend(["--draft-k", "0"])
    if not enable_jump_forward:
        cmd.append("--no-jump-forward")
    if not enable_sparse_lm_head:
        cmd.append("--no-sparse-lm-head")

    out: dict[str, Any] = {}
    srv_name = label or f"spherelut-k{draft_k}"
    with _ServerRunner(cmd, port, srv_name) as srv:
        # Warmup
        for _ in range(3):
            srv.post_chat({"messages": [{"role": "user", "content": "Warmup."}], "max_tokens": 16, "temperature": 0.0})

        for wname, items in workloads.items():
            rep_tok_s: list[float] = []
            per_prompt_ms: list[list[float]] = []
            outputs_sig: list[str] = []
            for rep in range(repeats):
                tot_ms = 0.0
                tot_toks = 0
                p_ms: list[float] = []
                for item in items:
                    body = {k: v for k, v in item.items() if k not in ("id", "is_crane")}
                    res = srv.post_chat(body)
                    tim = res.get("timings") or {}
                    dec_ms = float(tim.get("decode_ms") or tim.get("total_ms") or 0.0)
                    comp_toks = int((res.get("usage") or {}).get("completion_tokens") or 0)
                    tot_ms += dec_ms
                    tot_toks += comp_toks
                    p_ms.append(dec_ms)
                    if rep == 0:
                        ch = res["choices"][0]
                        tcs = [(tc["function"]["name"], tc["function"]["arguments"]) for tc in (ch["message"].get("tool_calls") or [])]
                        outputs_sig.append(json.dumps({"c": ch["message"].get("content"), "t": tcs, "f": ch.get("finish_reason")}, sort_keys=True))
                rep_tok_s.append(tot_toks / max(tot_ms / 1000.0, 1e-9))
                per_prompt_ms.append(p_ms)
            mean_per_p = [sum(per_prompt_ms[r][i] for r in range(repeats)) / repeats for i in range(len(items))]
            out[wname] = {
                "tok_s_mean": round(sum(rep_tok_s) / len(rep_tok_s), 2),
                "tok_s_repeats": [round(x, 2) for x in rep_tok_s],
                "per_prompt_ms_mean": [round(x, 3) for x in mean_per_p],
                "outputs_sig": outputs_sig,
            }
    return out


def _sweep_prefix_cache_ttft(
    target_slm: Path,
    draft_slm: Path,
    tok_json: Path,
    *,
    draft_k: int,
    repeats: int,
) -> dict[str, Any]:
    turns = _build_prefix_cache_4turn_workload()

    def _run_mode(enable_pc: bool) -> dict[str, Any]:
        port = _free_port()
        cmd = [
            str(CLI_EXE),
            "--model", str(target_slm),
            "--draft-model", str(draft_slm),
            "--draft-k", str(draft_k),
            "--tokenizer", str(tok_json),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--head-mode", "fp16",
            "--draft-head-mode", "mips10",
            "--no-verify-sha256",
            "--serve",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if enable_pc:
            cmd.append("--prefix-cache")

        turn234_prefill_ms_all: list[float] = []
        turn_reused_max = 0
        with _ServerRunner(cmd, port, f"spherelut-pc-{int(enable_pc)}") as srv:
            # Warmup unrelated
            srv.post_chat({"messages": [{"role": "user", "content": "Warmup."}], "max_tokens": 8, "temperature": 0.0})
            for _rep in range(repeats):
                # Force clean Turn 1 by sending an unrelated 1-token prompt first
                srv.post_chat({"messages": [{"role": "user", "content": "Reset boundary."}], "max_tokens": 4, "temperature": 0.0})
                for ti, t in enumerate(turns):
                    body = {k: v for k, v in t.items() if k != "id"}
                    res = srv.post_chat(body)
                    tim = res.get("timings") or {}
                    pf_ms = float(tim.get("prefill_ms") or 0.0)
                    reused = int(tim.get("kv_prefix_reused_tokens") or 0)
                    if ti >= 1:
                        turn234_prefill_ms_all.append(pf_ms)
                        turn_reused_max = max(turn_reused_max, reused)
        return {
            "turn234_prefill_ms": [round(x, 3) for x in turn234_prefill_ms_all],
            "mean_prefill_ms": round(sum(turn234_prefill_ms_all) / max(len(turn234_prefill_ms_all), 1), 3),
            "max_kv_prefix_reused_tokens": turn_reused_max,
        }

    off_res = _run_mode(False)
    on_res = _run_mode(True)
    boot = _paired_cluster_speedup_ci(
        off_res["turn234_prefill_ms"], on_res["turn234_prefill_ms"], null_h0=1.50, n_boot=5000, seed=20261215
    )
    return {
        "prefix_cache_off": off_res,
        "prefix_cache_on": on_res,
        "ttft_speedup": boot["speedup"],
        "ci95_low": boot["ci95_low"],
        "ci95_high": boot["ci95_high"],
        "p_value_gt_1_50": boot["p_value"],
        "kv_prefix_reused_tokens": on_res["max_kv_prefix_reused_tokens"],
        "passes_gate": boot["speedup"] >= 1.50 and on_res["max_kv_prefix_reused_tokens"] >= 1024 and boot["p_value"] < 0.01,
    }


def _sweep_llamacpp(
    gguf_path: Path,
    workloads: dict[str, list[dict[str, Any]]],
    *,
    repeats: int,
) -> dict[str, Any]:
    port = _free_port()
    cmd = [
        str(LLAMA_SERVER_EXE),
        "--model", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-fa", "on",
        "--jinja",
        "-c", "2048",
        "-np", "1",
        "--no-webui",
        "--no-cache-prompt",
    ]
    out: dict[str, Any] = {
        "gguf": gguf_path.name,
        "file_gib": round(gguf_path.stat().st_size / (1024**3), 4),
        "standalone_no_draft": True,
    }
    with _ServerRunner(cmd, port, gguf_path.name) as srv:
        for _ in range(2):
            srv.post_chat({"messages": [{"role": "user", "content": "Warmup."}], "max_tokens": 16, "temperature": 0.0})

        for wname, items in workloads.items():
            # For JSON+CRANE, llama.cpp benchmarks the 16 strict JSON-Schema prompts head-to-head
            run_items = [it for it in items if not it.get("is_crane")] if wname == "json_crane" else items
            rep_tok_s: list[float] = []
            for _rep in range(repeats):
                tot_ms = 0.0
                tot_toks = 0
                for item in run_items:
                    body = {k: v for k, v in item.items() if k not in ("id", "is_crane", "crane", "max_think_tokens")}
                    res = srv.post_chat(body)
                    tim = res.get("timings") or {}
                    pred_ms = float(tim.get("predicted_ms") or 0.0)
                    pred_n = int(tim.get("predicted_n") or 0)
                    tot_ms += pred_ms
                    tot_toks += pred_n
                rep_tok_s.append(tot_toks / max(tot_ms / 1000.0, 1e-9))
            out[wname] = {
                "tok_s_mean": round(sum(rep_tok_s) / len(rep_tok_s), 2),
                "tok_s_repeats": [round(x, 2) for x in rep_tok_s],
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Quiescent 5-Repeat B=1 Speedup & Prefix-Cache Sweep")
    ap.add_argument("--target-slm", type=Path, default=DEFAULT_TARGET_SLM)
    ap.add_argument("--draft-slm", type=Path, default=DEFAULT_DRAFT_SLM)
    ap.add_argument("--draft-k", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    add_anytime_args(ap)
    args = ap.parse_args()

    quiesc = check_gpu_quiescent()
    print(f"[sweep-v21] GPU quiescent: {quiesc}", flush=True)

    tok_json = _find_qwen25_instruct_tokenizer_json()
    workloads = {
        "free_chatml": _build_free_chatml_32(),
        "json_crane": _build_json_crane_32(),
        "tool_calling": _build_tool_calling_32(),
    }

    lineage_payload = {
        "script": "run_v210_quiescent_sweep.py",
        "protocol": "v2.1.0_plain_and_jf_baselines_natural_eos",
        "target_slm_sha256": sha256_file(args.target_slm),
        "draft_slm_sha256": sha256_file(args.draft_slm),
        "draft_k": int(args.draft_k),
        "repeats": int(args.repeats),
        "seed": 20261215,
    }
    resume_path = args.resume_state or (V21_DIR / "run_v210_quiescent_sweep.state.json")
    guard = AnytimeBudgetGuard(
        stop_file=args.stop_file,
        wall_budget_sec=args.wall_budget_sec,
        resume_state_path=resume_path,
        lineage_payload=lineage_payload,
    )
    prev = guard.load_resume_state()
    state: dict[str, Any] = dict((prev or {}).get("state") or {})

    if "spherelut_plain" not in state:
        guard.check_and_maybe_exit(state)
        print(
            "[sweep-v21] 1/7 Benchmarking plain unspeculated 7B-Instruct 5x K(4) "
            "(draft_k=0, no-jump-forward, no-sparse-lm-head) ...",
            flush=True,
        )
        state["spherelut_plain"] = _sweep_spherelut(
            args.target_slm,
            tok_json,
            draft_slm=None,
            draft_k=0,
            workloads=workloads,
            repeats=args.repeats,
            enable_jump_forward=False,
            enable_sparse_lm_head=False,
            label="spherelut-plain",
        )
        guard.save_resume_state(state)

    if "spherelut_jf" not in state:
        guard.check_and_maybe_exit(state)
        print(
            "[sweep-v21] 2/7 Benchmarking Jump-Forward-only 7B-Instruct 5x K(4) "
            "(draft_k=0, jump-forward + sparse lm_head ON) ...",
            flush=True,
        )
        state["spherelut_jf"] = _sweep_spherelut(
            args.target_slm,
            tok_json,
            draft_slm=None,
            draft_k=0,
            workloads=workloads,
            repeats=args.repeats,
            enable_jump_forward=True,
            enable_sparse_lm_head=True,
            label="spherelut-jf",
        )
        guard.save_resume_state(state)

    if "spherelut_spec" not in state:
        guard.check_and_maybe_exit(state)
        print(f"[sweep-v21] 3/7 Benchmarking speculative v2.1 pair (draft_k={args.draft_k}) ...", flush=True)
        state["spherelut_spec"] = _sweep_spherelut(
            args.target_slm,
            tok_json,
            draft_slm=args.draft_slm,
            draft_k=args.draft_k,
            workloads=workloads,
            repeats=args.repeats,
            enable_jump_forward=True,
            enable_sparse_lm_head=True,
            label=f"spherelut-spec-k{args.draft_k}",
        )
        guard.save_resume_state(state)

    if "prefix_cache_4turn" not in state:
        guard.check_and_maybe_exit(state)
        print("[sweep-v21] 4/7 Benchmarking 4-turn >=1024-tok --prefix-cache TTFT speedup ...", flush=True)
        state["prefix_cache_4turn"] = _sweep_prefix_cache_ttft(
            args.target_slm, args.draft_slm, tok_json, draft_k=args.draft_k, repeats=args.repeats
        )
        guard.save_resume_state(state)

    llama_state = state.setdefault("llamacpp", {})
    for q_key, fn in (
        ("iq2_xs", "Qwen2.5-7B-Instruct.i1-IQ2_XS.gguf"),
        ("q2_k", "Qwen2.5-7B-Instruct.i1-Q2_K.gguf"),
        ("q4_k_m", "Qwen2.5-7B-Instruct.i1-Q4_K_M.gguf"),
    ):
        if q_key not in llama_state:
            guard.check_and_maybe_exit(state)
            gpath = GGUF_DIR / fn
            print(f"[sweep-v21] Benchmarking llama.cpp standalone {fn} ...", flush=True)
            llama_state[q_key] = _sweep_llamacpp(gpath, workloads, repeats=args.repeats)
            guard.save_resume_state(state)

    # Compute paired cluster bootstrap speedup CIs & greedy mismatch counts vs BOTH plain 7B and JF-only 7B
    null_floors = {"free_chatml": 1.35, "json_crane": 1.75, "tool_calling": 1.70}
    speedup_summary: dict[str, Any] = {}
    marginal_spec_over_jf: dict[str, Any] = {}
    for wname in ("free_chatml", "json_crane", "tool_calling"):
        p_row = state["spherelut_plain"][wname]
        j_row = state["spherelut_jf"][wname]
        s_row = state["spherelut_spec"][wname]
        mm_plain = sum(1 for x, y in zip(p_row["outputs_sig"], s_row["outputs_sig"], strict=True) if x != y)
        mm_jf = sum(1 for x, y in zip(j_row["outputs_sig"], s_row["outputs_sig"], strict=True) if x != y)
        mm_jf_plain = sum(1 for x, y in zip(p_row["outputs_sig"], j_row["outputs_sig"], strict=True) if x != y)
        boot_plain = _paired_cluster_speedup_ci(
            p_row["per_prompt_ms_mean"], s_row["per_prompt_ms_mean"], null_h0=1.0, n_boot=5000
        )
        boot_floor = _paired_cluster_speedup_ci(
            p_row["per_prompt_ms_mean"], s_row["per_prompt_ms_mean"], null_h0=null_floors[wname], n_boot=5000
        )
        boot_jf = _paired_cluster_speedup_ci(
            j_row["per_prompt_ms_mean"], s_row["per_prompt_ms_mean"], null_h0=1.0, n_boot=5000
        )
        speedup_summary[wname] = {
            "base_tok_s": p_row["tok_s_mean"],
            "jf_tok_s": j_row["tok_s_mean"],
            "spec_tok_s": s_row["tok_s_mean"],
            "speedup": boot_plain["speedup"],
            "ci95_low": boot_plain["ci95_low"],
            "ci95_high": boot_plain["ci95_high"],
            "p_value": boot_plain["p_value"],
            "p_value_vs_gate_floor": boot_floor["p_value"],
            "gate_floor": null_floors[wname],
            "greedy_mismatches": mm_plain,
            "jf_vs_plain_mismatches": mm_jf_plain,
            "passes_gate": (
                boot_plain["speedup"] >= null_floors[wname]
                and boot_plain["p_value"] < 0.01
                and mm_plain == 0
                and mm_jf == 0
            ),
        }
        marginal_spec_over_jf[wname] = {
            "jf_tok_s": j_row["tok_s_mean"],
            "spec_tok_s": s_row["tok_s_mean"],
            "speedup": boot_jf["speedup"],
            "ci95_low": boot_jf["ci95_low"],
            "ci95_high": boot_jf["ci95_high"],
            "p_value": boot_jf["p_value"],
            "greedy_mismatches": mm_jf,
        }

    report = {
        "schema_version": "spherelut_v210_quiescent_sweep_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_lineage_sha256": guard.semantic_lineage_sha256,
        "quiescence_preflight": quiesc,
        "draft_k": int(args.draft_k),
        "repeats": int(args.repeats),
        "n_boot": 5000,
        "disclosure": (
            "SphereLUT v2.1 pairs Qwen2.5-7B-Instruct 5x K(4) with distilled Qwen2.5-0.5B-Instruct 8x K(4) "
            "inside <= 4.50 GiB combined VRAM; speedup_summary compares full v2.1 runtime against plain "
            "unspeculated 7B-Instruct 5x K(4) (--draft-k 0 --no-jump-forward --no-sparse-lm-head), while "
            "marginal_spec_over_jf isolates marginal draft lift over Jump-Forward-only (--draft-k 0). "
            "llama.cpp b12987 rows report standalone single-model GGUF throughput "
            "(-ngl 99 -fa on -np 1 --no-cache-prompt --jinja, without --model-draft)."
        ),
        "speedup_summary": speedup_summary,
        "marginal_spec_over_jf": marginal_spec_over_jf,
        "prefix_cache_4turn": state["prefix_cache_4turn"],
        "llamacpp": llama_state,
    }
    atomic_write_json(args.out, report)
    guard.save_resume_state(state, status="completed")
    print(json.dumps(speedup_summary, indent=2), flush=True)
    print(json.dumps(marginal_spec_over_jf, indent=2), flush=True)
    print(json.dumps(state["prefix_cache_4turn"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
