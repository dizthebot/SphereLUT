"""Phase 2 Live-Silicon Quiescent KG0: 2D Self-Speculation Prefix-Acceptance Probe.

Measures true multi-step prefix-KV drift acceptance, live silicon cost ratios (r_hat, b_hat),
realized wall speedup S_free, and paired cluster bootstrap 95% CIs (n_boot=5,000, H0: S <= 1.20)
across the 2D self-speculation grid:
  (d in {1, 2, 3}) x (L_draft in {14, 21, 28}) x (kappa_mode in {ones, rms}) x (K in {2, 3, 4, 5})
on Qwen2.5-7B 5x K(4) (`qwen25_7b_k4_5st_2.56b_qat.slm`) using compiled `spherelut-cli.exe`.

Primary Decision Split (strictly disjoint free-text):
  32 prompts (16 encyclopedic prose + 16 Python code, 64 decode steps each, T=0 primary + T=0.7 secondary).
Secondary Diagnostic (reported separately, NEVER pooled into free-text decision gate):
  32 JSON-Schema + CRANE prompts.

Tautological 3-Branch Decision Partition (Zero Dead Zones):
  PASS_1A := (S_free >= 1.25 and CI95_lo > 1.20 and p < 0.01)
  - Branch 1A: PASS_1A -> Zero-Shot Self-Spec Go (skip QAT, advance to Phase 3).
  - Branch 1B: !PASS_1A AND exists config with r_hat <= 0.45 -> Blockwise Stop-Gradient Prefix-Distilled QAT
               on the single (d, L_draft) config with r_hat <= 0.45 and highest zero-shot S_free.
  - Branch 1C: (no config has r_hat <= 0.45) OR (post-QAT !PASS_1A) -> record SELF_SPEC_FALSIFIED verbatim
               and pivot to SpeculativePairEngine (dual-engine 1.5B/0.5B 3x K(4) draft + 7B 5x K(4) target).

Implements SOLVER_LAW_ANYTIME_LINEAGE (--stop-file, --wall-budget-sec, --resume-state,
atomic JSON persistence with semantic_lineage_sha256, fail-closed exit code 3 on stop/budget).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
DEFAULT_MODEL = Path(
    r"C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm\qwen25_7b_k4_5st_2.56b_qat.slm"
)
DEFAULT_OUT = REPO_ROOT / "results" / "v2" / "kg0_prefix_acceptance.json"
HOLDOUT_MANIFEST = REPO_ROOT / "results" / ".holdout_manifest.json"


# ---------------------------------------------------------------------------
# Prompt Suites (Strictly Disjoint Primary Free-Text 32 + Diagnostic Structured 32)
# ---------------------------------------------------------------------------

FREE_TEXT_PROMPTS: list[dict[str, Any]] = [
    # 16 Encyclopedic / Technical Prose Prompts
    {"id": "wt_00", "domain": "prose", "prompt": "In differential geometry, a Riemannian manifold is equipped with a smoothly varying inner product on each tangent space, which allows"},
    {"id": "wt_01", "domain": "prose", "prompt": "The construction of the Panama Canal in the early twentieth century transformed global maritime trade by"},
    {"id": "wt_02", "domain": "prose", "prompt": "In molecular biology, messenger RNA carries genetic information transcribed from DNA in the cell nucleus to ribosomes, where"},
    {"id": "wt_03", "domain": "prose", "prompt": "The Treaty of Westphalia in 1648 ended the Thirty Years War and established a diplomatic framework centered on"},
    {"id": "wt_04", "domain": "prose", "prompt": "Superconductivity occurs in certain materials below a critical temperature when electrical resistance drops to zero and magnetic flux fields"},
    {"id": "wt_05", "domain": "prose", "prompt": "During the Meiji Restoration, Japan rapidly modernized its industrial infrastructure, legal institutions, and educational system in order to"},
    {"id": "wt_06", "domain": "prose", "prompt": "In information theory, Claude Shannon defined the entropy of a discrete random variable to quantify the minimum average number of bits"},
    {"id": "wt_07", "domain": "prose", "prompt": "Plate tectonics explains how Earth's rigid outer lithosphere moves across the ductile asthenosphere, driving mountain building, volcanism, and"},
    {"id": "wt_08", "domain": "prose", "prompt": "The Gothic cathedrals of twelfth-century northern France introduced pointed arches, ribbed vaults, and flying buttresses so that walls could"},
    {"id": "wt_09", "domain": "prose", "prompt": "In macroeconomics, central banks adjust short-term nominal interest rates and open-market operations to balance price stability against"},
    {"id": "wt_10", "domain": "prose", "prompt": "Radio telescopes combine signals from widely separated parabolic antennas using interferometry to achieve angular resolution comparable to"},
    {"id": "wt_11", "domain": "prose", "prompt": "The Silk Road was not a single highway but an interconnected network of caravan trails and sea lanes linking East Asia with"},
    {"id": "wt_12", "domain": "prose", "prompt": "In statistical mechanics, the Boltzmann distribution relates the probability of a system occupying a microstate of energy E to"},
    {"id": "wt_13", "domain": "prose", "prompt": "Coral reefs support roughly a quarter of all marine species despite covering less than one percent of the ocean floor, primarily because"},
    {"id": "wt_14", "domain": "prose", "prompt": "The invention of movable metal type in fifteenth-century Europe dramatically reduced the cost of reproducing manuscripts and accelerated"},
    {"id": "wt_15", "domain": "prose", "prompt": "In classical thermodynamics, the Carnot cycle defines the maximum theoretical efficiency achievable by any heat engine operating between"},
    # 16 Python Code Prompts
    {"id": "py_00", "domain": "code", "prompt": "def merge_sort(nums: list[int]) -> list[int]:\n    if len(nums) <= 1:\n        return nums\n    mid = len(nums) // 2\n"},
    {"id": "py_01", "domain": "code", "prompt": "import heapq\n\ndef dijkstra(graph: dict[int, list[tuple[int, float]]], start: int) -> dict[int, float]:\n    dist = {start: 0.0}\n"},
    {"id": "py_02", "domain": "code", "prompt": "class LRUCache:\n    def __init__(self, capacity: int) -> None:\n        self.capacity = capacity\n        self.cache = {}\n"},
    {"id": "py_03", "domain": "code", "prompt": "def binary_search_left(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)\n    while lo < hi:\n"},
    {"id": "py_04", "domain": "code", "prompt": "def topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n    indeg = [0] * num_nodes\n    adj = [[] for _ in range(num_nodes)]\n"},
    {"id": "py_05", "domain": "code", "prompt": "def edit_distance(a: str, b: str) -> int:\n    m, n = len(a), len(b)\n    dp = [[0] * (n + 1) for _ in range(m + 1)]\n"},
    {"id": "py_06", "domain": "code", "prompt": "class UnionFind:\n    def __init__(self, n: int) -> None:\n        self.parent = list(range(n))\n        self.rank = [0] * n\n"},
    {"id": "py_07", "domain": "code", "prompt": "def flatten_nested(items: list) -> list:\n    result = []\n    for item in items:\n"},
    {"id": "py_08", "domain": "code", "prompt": "def parse_csv_line(line: str) -> list[str]:\n    fields: list[str] = []\n    buf: list[str] = []\n    in_quotes = False\n"},
    {"id": "py_09", "domain": "code", "prompt": "def matrix_multiply(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:\n    rows_a, cols_a = len(A), len(A[0])\n    cols_b = len(B[0])\n"},
    {"id": "py_10", "domain": "code", "prompt": "def sieve_of_eratosthenes(limit: int) -> list[int]:\n    if limit < 2:\n        return []\n    is_prime = [True] * (limit + 1)\n"},
    {"id": "py_11", "domain": "code", "prompt": "def longest_increasing_subsequence(nums: list[int]) -> int:\n    import bisect\n    tails: list[int] = []\n"},
    {"id": "py_12", "domain": "code", "prompt": "def run_length_encode(text: str) -> list[tuple[str, int]]:\n    if not text:\n        return []\n    encoded = []\n"},
    {"id": "py_13", "domain": "code", "prompt": "class TrieNode:\n    def __init__(self) -> None:\n        self.children: dict[str, TrieNode] = {}\n        self.is_end = False\n\nclass Trie:\n"},
    {"id": "py_14", "domain": "code", "prompt": "def kmp_search(text: str, pattern: str) -> list[int]:\n    if not pattern:\n        return []\n    lps = [0] * len(pattern)\n"},
    {"id": "py_15", "domain": "code", "prompt": "def reservoir_sample(stream, k: int, seed: int = 0) -> list:\n    import random\n    rng = random.Random(seed)\n    sample = []\n"},
]


def _build_structured_32_prompts() -> list[dict[str, Any]]:
    """Secondary diagnostic split: 16 JSON-Schema + 16 CRANE prompts (never pooled into free-text gate)."""
    schema_reason = {
        "type": "object",
        "properties": {
            "reasoning_summary": {"type": "string", "minLength": 1, "maxLength": 48},
            "category": {"enum": ["math", "science", "code", "history"]},
            "final_answer": {"type": "integer"},
        },
        "required": ["reasoning_summary", "category", "final_answer"],
    }
    schema_tool = {
        "type": "object",
        "properties": {
            "tool_name": {"enum": ["search_docs", "run_calc", "query_db", "fetch_url"]},
            "argument_query": {"type": "string", "minLength": 1, "maxLength": 48},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
            "strict_mode": {"type": "boolean"},
        },
        "required": ["tool_name", "argument_query", "max_results", "strict_mode"],
    }
    schema_crane = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
    }

    rows: list[dict[str, Any]] = []
    for i in range(8):
        a, b = 12 + i * 3, 7 + i * 2
        rows.append({
            "id": f"json_reason_{i:02d}",
            "domain": "json_schema",
            "prompt": f"Compute {a} * {b} + {i + 5} and return structured JSON.",
            "chat_template": True,
            "json_schema": schema_reason,
        })
    tool_tasks = [
        "Search documentation for CUDA warp shuffle intrinsics (limit 10).",
        "Calculate the determinant of a 3x3 diagonal matrix (limit 5).",
        "Query database table active_orders sorted by timestamp (limit 20).",
        "Fetch release notes for Python 3.14 stable branch (limit 3).",
        "Search docs for AVX-512 VPERMI2W latency tables (limit 8).",
        "Run calculator for compound interest over 10 years (limit 4).",
        "Query database for top customer regions this quarter (limit 15).",
        "Fetch benchmark telemetry JSON from local build server (limit 6).",
    ]
    for i, task in enumerate(tool_tasks):
        rows.append({
            "id": f"json_tool_{i:02d}",
            "domain": "json_schema",
            "prompt": f"Select the best tool call for: {task}",
            "chat_template": True,
            "json_schema": schema_tool,
        })
    for i in range(16):
        x, y, z = 15 + i * 4, 6 + (i % 5) * 3, 4 + i
        rows.append({
            "id": f"crane_{i:02d}",
            "domain": "crane",
            "prompt": f"Think step by step: a warehouse has {x} boxes, ships {y}, and receives {z * 2}. How many boxes remain?",
            "chat_template": True,
            "json_schema": schema_crane,
            "crane": True,
            "max_think_tokens": 48,
        })
    assert len(rows) == 32
    return rows


# ---------------------------------------------------------------------------
# Utilities: Quiescence, Atomic Write, Paired Cluster Bootstrap
# ---------------------------------------------------------------------------


def _find_qwen25_tokenizer_json() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in ("models--Qwen--Qwen2.5-7B*", "models--Qwen--Qwen2.5-*"):
        for cand in sorted(hub_root.glob(f"{pat}/snapshots/*/tokenizer.json")):
            if cand.is_file():
                return cand
    raise FileNotFoundError("Qwen2.5 tokenizer.json not found in local HuggingFace cache")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_gpu_quiescent(strict_sm: bool = True) -> dict[str, Any]:
    # Check no competing prover/benchmark/active GPU worker processes (allow idle 0-VRAM --models-preset router)
    ps_cmd = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { ($_.CommandLine -match 'run_prover_falsifier|run_v110_quiescent|wave4_dual_witness' "
        "-or ($_.CommandLine -match 'llama-server' -and $_.CommandLine -notmatch 'Ollama\\\\lib\\\\ollama' -and $_.CommandLine -notmatch '--models-preset')) "
        "-and ($_.ProcessId -ne $PID) } | "
        "Select-Object ProcessId, Name, CommandLine | ConvertTo-Json -Compress"
    )
    ps = subprocess.run(["pwsh", "-NoLogo", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, check=False)
    if ps.stdout.strip():
        raise RuntimeError(f"Competing GPU job active: {ps.stdout.strip()[:400]}")

    # Check nvidia-smi pmon for ANY active pure-compute ('C') CUDA process (catches low-VRAM 99%-SM jobs!)
    pmon = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if pmon.returncode == 0:
        for ln in pmon.stdout.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) >= 9 and cols[2] == "C":
                raise RuntimeError(f"Active CUDA compute process detected via pmon: {s}")

    def _sample_gpu() -> tuple[float, float, float, float, float, float, float, float]:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,clocks.sm,clocks.max.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        parts = [float(x.strip()) for x in smi.stdout.strip().splitlines()[0].split(",")]
        return parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], parts[7]

    sm_util, used_mib, free_mib, total_mib, temp_c, cur_clk, max_clk, power_w = _sample_gpu()
    eff_sm = sm_util * (cur_clk / max(max_clk, 1.0))
    if strict_sm and eff_sm > 5.0:
        time.sleep(2.0)
        sm_util, used_mib, free_mib, total_mib, temp_c, cur_clk, max_clk, power_w = _sample_gpu()
        eff_sm = sm_util * (cur_clk / max(max_clk, 1.0))
    if strict_sm and eff_sm > 5.0:
        raise RuntimeError(
            f"GPU SM utilization not quiescent: raw={sm_util:.1f}% @ {cur_clk:.0f}/{max_clk:.0f} MHz "
            f"(effective={eff_sm:.2f}% > 5.0%, power={power_w:.1f}W)"
        )
    if free_mib < 10000.0:
        raise RuntimeError(f"Insufficient free VRAM: {free_mib:.0f} MiB < 10,000 MiB")

    ollama_vram = 0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models", []):
            ollama_vram += int(m.get("size_vram", 0))
    except OSError:
        pass
    if ollama_vram != 0:
        raise RuntimeError(f"Ollama holds non-zero GPU VRAM: {ollama_vram} B")

    return {
        "sm_util_raw_pct": sm_util,
        "sm_util_effective_pct": round(eff_sm, 2),
        "clocks_sm_mhz": cur_clk,
        "clocks_max_sm_mhz": max_clk,
        "power_w": power_w,
        "used_mib": used_mib,
        "free_mib": free_mib,
        "total_mib": total_mib,
        "temp_c": temp_c,
        "ollama_size_vram": ollama_vram,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _paired_cluster_bootstrap_speedup(
    base_ms: list[float],
    test_ms: list[float],
    null_h0: float = 1.20,
    n_boot: int = 5000,
    seed: int = 20261214,
) -> dict[str, float]:
    """Paired cluster bootstrap over prompts for ratio-of-totals wall speedup S = sum(base)/sum(test)."""
    n = len(base_ms)
    assert n == len(test_ms) and n > 0
    sum_b = sum(base_ms)
    sum_t = sum(test_ms)
    point = sum_b / max(sum_t, 1e-9)

    rng = random.Random(seed)
    boots: list[float] = []
    le_null = 0
    for _ in range(n_boot):
        sb = 0.0
        st = 0.0
        for _j in range(n):
            idx = rng.randrange(n)
            sb += base_ms[idx]
            st += test_ms[idx]
        s = sb / max(st, 1e-9)
        boots.append(s)
        if s <= null_h0:
            le_null += 1
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    p_val = (le_null + 1) / (n_boot + 1)
    return {
        "speedup": point,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_value_gt_h0": p_val,
        "null_h0": null_h0,
        "n_boot": float(n_boot),
    }


def _run_batch_cli(
    model_path: Path,
    tok_path: Path,
    rows: list[dict[str, Any]],
    *,
    draft_stages: int,
    draft_layers: int,
    draft_kappa: str,
    head_mode: str,
    draft_head_mode: str,
    kv_mode: str = "fp16",
    timeout: int = 300,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="spherelut_kg0_") as td:
        jl = Path(td) / "batch.jsonl"
        jl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        cmd = [
            str(CLI_EXE),
            "--model", str(model_path),
            "--tokenizer", str(tok_path),
            "--backend", "cuda",
            "--kv-mode", kv_mode,
            "--head-mode", head_mode,
            "--draft-head-mode", draft_head_mode,
            "--no-verify-sha256",
            "--draft-stages", str(draft_stages),
            "--draft-layers", str(draft_layers),
            "--draft-kappa", draft_kappa,
            "--batch-prompts", str(jl),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"spherelut-cli failed (rc={proc.returncode}):\n{proc.stderr}")
        out = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        if len(out) != len(rows):
            raise RuntimeError(f"Expected {len(rows)} JSONL output rows, got {len(out)}")
        return out


def _summarize_free_run(
    base_rows: list[dict[str, Any]],
    spec_rows: list[dict[str, Any]],
    k_val: int,
) -> dict[str, Any]:
    base_ms = [float(r["decode_ms"]) for r in base_rows]
    spec_ms = [float(r["decode_ms"]) for r in spec_rows]
    base_toks = sum(int(r["n_predict"]) for r in base_rows)
    spec_toks = sum(int(r["n_predict"]) for r in spec_rows)
    total_base_ms = sum(base_ms)
    total_spec_ms = sum(spec_ms)

    draft_body_ms = sum(float(r["draft_body_ms"]) for r in spec_rows)
    verify_ms = sum(float(r["verify_batch_ms"]) for r in spec_rows)
    draft_passes = sum(int(r["draft_passes"]) for r in spec_rows)
    verify_rounds = sum(int(r["fused_fd_events"]) for r in spec_rows)
    proposed = sum(int(r["draft_proposed"]) for r in spec_rows)
    accepted = sum(int(r["draft_accepted"]) for r in spec_rows)
    peak_vram = max(float(r["peak_vram_gib"]) for r in spec_rows)

    t_target_per_tok = total_base_ms / max(base_toks, 1)
    t_draft_per_step = draft_body_ms / max(draft_passes, 1)
    t_verify_per_round = verify_ms / max(verify_rounds, 1)

    r_hat = t_draft_per_step / max(t_target_per_tok, 1e-9)
    b_hat = t_verify_per_round / max(t_target_per_tok, 1e-9)
    alpha_acc = accepted / max(proposed, 1)
    mean_acc = accepted / max(verify_rounds, 1)
    s_pred = (mean_acc + 1.0) / max(b_hat + k_val * r_hat, 1e-9)
    boot = _paired_cluster_bootstrap_speedup(base_ms, spec_ms, null_h0=1.20, n_boot=5000)

    # Verify exact greedy parity vs baseline whenever T==0!
    mismatches = sum(
        1 for br, sr in zip(base_rows, spec_rows, strict=True) if br["generated_ids"] != sr["generated_ids"]
    )

    return {
        "n_prompts": len(spec_rows),
        "tokens_total": spec_toks,
        "base_tok_s": base_toks / max(total_base_ms / 1000.0, 1e-9),
        "spec_tok_s": spec_toks / max(total_spec_ms / 1000.0, 1e-9),
        "t_target_ms": t_target_per_tok,
        "t_draft_step_ms": t_draft_per_step,
        "t_verify_round_ms": t_verify_per_round,
        "r_hat": r_hat,
        "b_hat": b_hat,
        "alpha_acc": alpha_acc,
        "mean_accept_len": mean_acc,
        "s_pred": s_pred,
        "s_free": boot["speedup"],
        "ci95_lo": boot["ci95_lo"],
        "ci95_hi": boot["ci95_hi"],
        "p_value_gt_120": boot["p_value_gt_h0"],
        "pass_1a": bool(boot["speedup"] >= 1.25 and boot["ci95_lo"] > 1.20 and boot["p_value_gt_h0"] < 0.01),
        "greedy_prompt_mismatches": mismatches,
        "peak_vram_gib": peak_vram,
    }


def _check_budget_or_stop(t_start: float, wall_budget_sec: float, stop_file: Path | None) -> str | None:
    if stop_file is not None and stop_file.exists():
        return f"stop_file_triggered:{stop_file}"
    if wall_budget_sec > 0 and (time.monotonic() - t_start) >= wall_budget_sec:
        return f"wall_budget_exceeded:{wall_budget_sec}s"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="SphereLUT v2 Phase 2 Live-Silicon KG0 Probe")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--head-mode", choices=("fp16", "mips10"), default="fp16")
    ap.add_argument("--draft-head-mode", choices=("auto", "fp16", "mips10"), default="mips10")
    ap.add_argument("--kv-mode", choices=("fp16", "kvhist20"), default="fp16")
    ap.add_argument("--n-predict", type=int, default=64)
    ap.add_argument("--d-grid", type=str, default="1,2,3")
    ap.add_argument("--l-grid", type=str, default="14,21,28")
    ap.add_argument("--kappa-grid", type=str, default="ones,rms")
    ap.add_argument("--k-grid", type=str, default="2,3,4,5")
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--wall-budget-sec", type=float, default=900.0)
    ap.add_argument("--resume-state", type=Path, default=None)
    ap.add_argument("--tag", type=str, default="zero_shot")
    args = ap.parse_args()

    t_start = time.monotonic()
    tok_path = args.tokenizer if args.tokenizer is not None else _find_qwen25_tokenizer_json()
    d_grid = [int(x) for x in args.d_grid.split(",") if x.strip()]
    l_grid = [int(x) for x in args.l_grid.split(",") if x.strip()]
    kappa_grid = [x.strip() for x in args.kappa_grid.split(",") if x.strip()]
    k_grid = [int(x) for x in args.k_grid.split(",") if x.strip()]

    structured_prompts = _build_structured_32_prompts()
    holdout_sha = _file_sha256(HOLDOUT_MANIFEST) if HOLDOUT_MANIFEST.is_file() else "missing"

    # Compute semantic_lineage_sha256 (model file header + prompt suites + grid hyperparams)
    h_lin = hashlib.sha256()
    with args.model.open("rb") as mf:
        h_lin.update(mf.read(65536))  # header + SHA-256 metadata inside SlmHeader
    h_lin.update(str(args.model.stat().st_size).encode("utf-8"))
    h_lin.update(json.dumps({
        "free_prompts": FREE_TEXT_PROMPTS,
        "structured_prompts": structured_prompts,
        "head_mode": args.head_mode,
        "draft_head_mode": args.draft_head_mode,
        "kv_mode": args.kv_mode,
        "n_predict": args.n_predict,
        "d_grid": d_grid,
        "l_grid": l_grid,
        "kappa_grid": kappa_grid,
        "k_grid": k_grid,
        "tag": args.tag,
    }, sort_keys=True).encode("utf-8"))
    lineage_sha = h_lin.hexdigest()

    # Pre-flight GPU quiescence gate
    quiescence = _check_gpu_quiescent(strict_sm=True)
    print(f"[kg0] GPU quiescent: {quiescence}", flush=True)

    # Load or initialize resumable checkpoint state
    state: dict[str, Any] = {
        "schema_version": "spherelut_v2_kg0_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "tag": args.tag,
        "model_path": str(args.model),
        "tokenizer_path": str(tok_path),
        "holdout_manifest_sha256_before": holdout_sha,
        "semantic_lineage_sha256": lineage_sha,
        "head_mode": args.head_mode,
        "draft_head_mode": args.draft_head_mode,
        "kv_mode": args.kv_mode,
        "n_predict": args.n_predict,
        "quiescence_preflight": quiescence,
        "completed_groups": {},
        "baseline_free_t0": None,
        "baseline_free_t07": None,
        "baseline_structured_t0": None,
        "grid_results": [],
        "secondary_t07_winner": None,
        "secondary_structured_diagnostic": [],
        "status": "in_progress",
    }
    if args.resume_state is not None and args.resume_state.is_file():
        loaded = json.loads(args.resume_state.read_text(encoding="utf-8"))
        if loaded.get("semantic_lineage_sha256") != lineage_sha:
            raise RuntimeError("Resume checkpoint semantic_lineage_sha256 mismatch — refusing stale resume!")
        state = loaded
        print(f"[kg0] Resumed cleanly from {args.resume_state} ({len(state['completed_groups'])} groups done)", flush=True)

    def _save_and_check_stop() -> bool:
        state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
        reason = _check_budget_or_stop(t_start, args.wall_budget_sec, args.stop_file)
        if reason is not None:
            state["status"] = "interrupted"
            state["interrupt_reason"] = reason
            _atomic_write_json(args.out, state)
            if args.resume_state is not None and args.resume_state != args.out:
                _atomic_write_json(args.resume_state, state)
            print(f"[kg0] Anytime fail-closed stop ({reason}); checkpointed -> {args.out}", flush=True)
            return True
        _atomic_write_json(args.out, state)
        if args.resume_state is not None and args.resume_state != args.out:
            _atomic_write_json(args.resume_state, state)
        return False

    # 1. Measure v1.1 Baseline (d=0, K=0) on Primary 32 Free-Text Prompts (T=0) + 1 warmup prompt!
    warmup_row = {"prompt": "Warmup pass.", "n_predict": 16, "draft_k": 0, "ignore_eos": True}
    free_rows_t0 = [
        {"prompt": p["prompt"], "n_predict": args.n_predict, "draft_k": 0, "temp": 0.0, "ignore_eos": True}
        for p in FREE_TEXT_PROMPTS
    ]
    if state["baseline_free_t0"] is None:
        print("[kg0] Running v1.1 baseline (d=0, K=0) on 32 free-text prompts (T=0)...", flush=True)
        out_b = _run_batch_cli(
            args.model, tok_path, [warmup_row, *free_rows_t0],
            draft_stages=0, draft_layers=0, draft_kappa="rms",
            head_mode=args.head_mode, draft_head_mode="fp16", kv_mode=args.kv_mode,
        )
        base_rows = out_b[1:]
        base_toks = sum(int(r["n_predict"]) for r in base_rows)
        base_ms_tot = sum(float(r["decode_ms"]) for r in base_rows)
        state["baseline_free_t0"] = {
            "tok_s": base_toks / max(base_ms_tot / 1000.0, 1e-9),
            "ms_per_tok": base_ms_tot / max(base_toks, 1),
            "peak_vram_gib": max(float(r["peak_vram_gib"]) for r in base_rows),
            "rows": [
                {"decode_ms": r["decode_ms"], "n_predict": r["n_predict"], "generated_ids": r["generated_ids"]}
                for r in base_rows
            ],
        }
        print(
            f"[kg0] Baseline free-text v1.1: {state['baseline_free_t0']['tok_s']:.2f} tok/s "
            f"({state['baseline_free_t0']['ms_per_tok']:.3f} ms/tok, VRAM={state['baseline_free_t0']['peak_vram_gib']:.3f} GiB)",
            flush=True,
        )
        if _save_and_check_stop():
            return 3

    base_free_rows: list[dict[str, Any]] = state["baseline_free_t0"]["rows"]

    # 2. Sweep 2D Grid (d x L_draft x kappa) — single model reload per triple, sweeping all K in 1 batch!
    completed_groups: dict[str, bool] = state["completed_groups"]
    grid_results: list[dict[str, Any]] = state["grid_results"]

    for d_st in d_grid:
        for l_dr in l_grid:
            for kap in kappa_grid:
                gkey = f"d{d_st}_L{l_dr}_{kap}"
                if completed_groups.get(gkey):
                    continue
                if _save_and_check_stop():
                    return 3
                try:
                    _check_gpu_quiescent(strict_sm=True)
                except RuntimeError as qerr:
                    state["status"] = "interrupted"
                    state["interrupt_reason"] = f"gpu_contention_mid_sweep:{qerr}"
                    state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
                    _atomic_write_json(args.out, state)
                    if args.resume_state is not None and args.resume_state != args.out:
                        _atomic_write_json(args.resume_state, state)
                    print(f"[kg0] Mid-sweep GPU contention ({qerr}); fail-closed checkpointed (rc=3) -> {args.out}", flush=True)
                    return 3

                # Pack 1 warmup + all K in k_grid x 32 prompts into a single CLI process (1 reload!)
                batch: list[dict[str, Any]] = [
                    {"prompt": "Warmup pass.", "n_predict": 16, "draft_k": k_grid[0], "ignore_eos": True}
                ]
                for kv in k_grid:
                    for p in FREE_TEXT_PROMPTS:
                        batch.append({
                            "prompt": p["prompt"],
                            "n_predict": args.n_predict,
                            "draft_k": kv,
                            "temp": 0.0,
                            "ignore_eos": True,
                        })

                out_g = _run_batch_cli(
                    args.model, tok_path, batch,
                    draft_stages=d_st, draft_layers=l_dr, draft_kappa=kap,
                    head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
                    timeout=480,
                )
                pos = 1
                for kv in k_grid:
                    sub = out_g[pos : pos + len(FREE_TEXT_PROMPTS)]
                    pos += len(FREE_TEXT_PROMPTS)
                    summ = _summarize_free_run(base_free_rows, sub, kv)
                    rec = {
                        "d_stages": d_st,
                        "l_draft": l_dr,
                        "kappa_mode": kap,
                        "k_draft": kv,
                        **summ,
                    }
                    grid_results.append(rec)
                    print(
                        f"[kg0] d={d_st} L={l_dr:2d} kap={kap:4s} K={kv}: "
                        f"S_free={summ['s_free']:.3f}x [{summ['ci95_lo']:.3f},{summ['ci95_hi']:.3f}] "
                        f"p={summ['p_value_gt_120']:.4f} | r={summ['r_hat']:.3f} b={summ['b_hat']:.3f} "
                        f"alpha={summ['alpha_acc']:.3f} E[acc]={summ['mean_accept_len']:.2f} "
                        f"S_pred={summ['s_pred']:.3f}x mismatch={summ['greedy_prompt_mismatches']}",
                        flush=True,
                    )
                    if int(summ["greedy_prompt_mismatches"]) != 0:
                        raise RuntimeError(f"EXACT PARITY BROKEN in KG0 ({gkey} K={kv}): {summ['greedy_prompt_mismatches']} mismatches!")

                completed_groups[gkey] = True
                if _save_and_check_stop():
                    return 3

    # 3. Evaluate Tautological 3-Branch Decision Partition on Primary Free-Text Split
    best_overall = max(grid_results, key=lambda r: float(r["s_free"]))
    passing_1a = [r for r in grid_results if bool(r["pass_1a"])]
    r_le_045 = [r for r in grid_results if float(r["r_hat"]) <= 0.45]

    if passing_1a:
        winner = max(passing_1a, key=lambda r: float(r["s_free"]))
        branch = "BRANCH_1A_ZERO_SHOT_GO"
        status_tag = "PASS_1A"
        branch_1b_target = None
    elif r_le_045:
        winner = best_overall
        branch = "BRANCH_1B_PREFIX_QAT"
        status_tag = "FAIL_1A_R_LE_045_TRIGGER_1B"
        branch_1b_target = max(r_le_045, key=lambda r: float(r["s_free"]))
    else:
        winner = best_overall
        branch = "BRANCH_1C_SPECULATIVE_PAIR"
        status_tag = "SELF_SPEC_FALSIFIED"
        branch_1b_target = None

    # 4. Secondary T=0.7 Diagnostic on Winning Config (Free-Text 32 prompts)
    if state["secondary_t07_winner"] is None and not _save_and_check_stop():
        print(f"[kg0] Running secondary T=0.7 check on winner (d={winner['d_stages']}, L={winner['l_draft']}, kap={winner['kappa_mode']}, K={winner['k_draft']})...", flush=True)
        b_t07 = _run_batch_cli(
            args.model, tok_path,
            [warmup_row, *[{"prompt": p["prompt"], "n_predict": args.n_predict, "draft_k": 0, "temp": 0.7, "top_p": 0.95, "seed": 700 + i, "ignore_eos": True} for i, p in enumerate(FREE_TEXT_PROMPTS)]],
            draft_stages=0, draft_layers=0, draft_kappa="rms",
            head_mode=args.head_mode, draft_head_mode="fp16", kv_mode=args.kv_mode,
        )[1:]
        s_t07 = _run_batch_cli(
            args.model, tok_path,
            [warmup_row, *[{"prompt": p["prompt"], "n_predict": args.n_predict, "draft_k": int(winner["k_draft"]), "temp": 0.7, "top_p": 0.95, "seed": 800 + i, "ignore_eos": True} for i, p in enumerate(FREE_TEXT_PROMPTS)]],
            draft_stages=int(winner["d_stages"]), draft_layers=int(winner["l_draft"]), draft_kappa=str(winner["kappa_mode"]),
            head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )[1:]
        boot_t07 = _paired_cluster_bootstrap_speedup(
            [float(r["decode_ms"]) for r in b_t07],
            [float(r["decode_ms"]) for r in s_t07],
            null_h0=1.20,
            n_boot=5000,
        )
        prop07 = sum(int(r["draft_proposed"]) for r in s_t07)
        acc07 = sum(int(r["draft_accepted"]) for r in s_t07)
        state["secondary_t07_winner"] = {
            "d_stages": winner["d_stages"],
            "l_draft": winner["l_draft"],
            "kappa_mode": winner["kappa_mode"],
            "k_draft": winner["k_draft"],
            "alpha_acc": acc07 / max(prop07, 1),
            "s_free_t07": boot_t07["speedup"],
            "ci95_lo": boot_t07["ci95_lo"],
            "ci95_hi": boot_t07["ci95_hi"],
            "p_value_gt_120": boot_t07["p_value_gt_h0"],
        }

    # 5. Secondary Structured Diagnostic (32 JSON-Schema + CRANE prompts, NEVER pooled into free-text gate!)
    if not state["secondary_structured_diagnostic"] and not _save_and_check_stop():
        print("[kg0] Running secondary 32-prompt JSON-Schema + CRANE diagnostic (reported separately)...", flush=True)
        struct_base_rows = [{**r, "n_predict": 96, "draft_k": 0, "enable_jump_forward": False} for r in structured_prompts]
        b_st = _run_batch_cli(
            args.model, tok_path, [warmup_row, *struct_base_rows],
            draft_stages=0, draft_layers=0, draft_kappa="rms",
            head_mode=args.head_mode, draft_head_mode="fp16", kv_mode=args.kv_mode,
        )[1:]
        struct_spec_rows = [{**r, "n_predict": 96, "draft_k": int(winner["k_draft"]), "enable_jump_forward": True} for r in structured_prompts]
        s_st = _run_batch_cli(
            args.model, tok_path, [warmup_row, *struct_spec_rows],
            draft_stages=int(winner["d_stages"]), draft_layers=int(winner["l_draft"]), draft_kappa=str(winner["kappa_mode"]),
            head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )[1:]
        boot_st = _paired_cluster_bootstrap_speedup(
            [float(r["decode_ms"]) for r in b_st],
            [float(r["decode_ms"]) for r in s_st],
            null_h0=1.65,
            n_boot=5000,
        )
        mism_st = sum(1 for br, sr in zip(b_st, s_st, strict=True) if br["generated_ids"] != sr["generated_ids"])
        state["secondary_structured_diagnostic"] = [{
            "d_stages": winner["d_stages"],
            "l_draft": winner["l_draft"],
            "kappa_mode": winner["kappa_mode"],
            "k_draft": winner["k_draft"],
            "s_structured": boot_st["speedup"],
            "ci95_lo": boot_st["ci95_lo"],
            "ci95_hi": boot_st["ci95_hi"],
            "p_value_gt_165": boot_st["p_value_gt_h0"],
            "forced_jumped_total": sum(int(r["forced_jumped"]) for r in s_st),
            "sparse_lm_head_calls": sum(int(r["sparse_lm_head_calls"]) for r in s_st),
            "greedy_prompt_mismatches": mism_st,
        }]

    state["decision"] = {
        "branch": branch,
        "status_tag": status_tag,
        "pass_1a": bool(passing_1a),
        "best_overall": best_overall,
        "winner": winner,
        "branch_1b_target": branch_1b_target,
        "num_configs_total": len(grid_results),
        "num_configs_r_le_045": len(r_le_045),
        "num_configs_pass_1a": len(passing_1a),
    }
    state["holdout_manifest_sha256_after"] = _file_sha256(HOLDOUT_MANIFEST) if HOLDOUT_MANIFEST.is_file() else "missing"
    assert state["holdout_manifest_sha256_before"] == state["holdout_manifest_sha256_after"]
    state["status"] = "completed"
    state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    _atomic_write_json(args.out, state)
    print(f"[kg0] DONE ({state['elapsed_sec']:.1f}s) -> {branch} ({status_tag}) | saved to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
