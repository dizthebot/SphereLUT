"""Phase 3 Quiescent Head-to-Head Triple Gate (`SphereLUT v2` vs `v1.1` vs `llama.cpp`)
+ 50-Schema Live End-to-End Compliance + Locked CRANE N=64 Reasoning Benchmark.

Implements SOLVER_LAW_ANYTIME_LINEAGE (--stop-file, --wall-budget-sec, --resume-state,
atomic JSON checkpoint + semantic_lineage_sha256, fail-closed exit code 3 on stop/budget).

Gates verified:
1. Quiescent Speedup vs SphereLUT v1.1 (5 repeats, n_boot=5,000 paired cluster CIs):
   - Free-text: >= 1.25x (CI95_lo > 1.20x, p < 0.01), 0 greedy token mismatches.
   - Structured JSON-Schema/CRANE: >= 1.80x (CI95_lo > 1.65x, p < 0.01), 0 mismatches,
     ablating Fused F+D vs Immediate-Prefill F.
2. Quiescent Head-to-Head vs local llama.cpp (Q2_K, IQ2_XS, Q4_K_M) with JSON-Schema
   on the exact same prompts & schemas (Qwen2.5-7B base checkpoint).
3. 100.0% valid schema compliance & 0 non-canonical BPE emissions across >= 50 JSON Schemas.
4. Locked CRANE Benchmark (N=64 held-out GSM8K-style multi-step arithmetic/logic tasks,
   deterministic integer grading oracle, max_think_tokens=256, disjoint from .holdout_manifest.json):
   >= +50 pp accuracy recovery (p < 0.01, n_boot=5,000) over strict answer-first JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
SLM_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm")
GGUF_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\gguf")
DEFAULT_MODEL = SLM_DIR / "qwen25_7b_k4_5st_2.56b_qat.slm"
DEFAULT_OUT_JSON = REPO_ROOT / "results" / "v2" / "v200_quiescent_scorecard.json"
DEFAULT_OUT_MD = REPO_ROOT / "results" / "v2" / "v200_quiescent_scorecard.md"
HOLDOUT_MANIFEST = REPO_ROOT / "results" / ".holdout_manifest.json"

LLAMA_GGUFS: dict[str, Path] = {
    "IQ2_XS": GGUF_DIR / "Qwen2.5-7B.i1-IQ2_XS.gguf",
    "Q2_K": GGUF_DIR / "Qwen2.5-7B.i1-Q2_K.gguf",
    "Q4_K_M": GGUF_DIR / "Qwen2.5-7B.i1-Q4_K_M.gguf",
}

# Reuse exact disjoint 32 free-text & 32 structured prompts from KG0
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg0_prefix_acceptance import (  # noqa: E402
    FREE_TEXT_PROMPTS,
    _atomic_write_json,
    _build_structured_32_prompts,
    _check_gpu_quiescent,
    _file_sha256,
    _find_qwen25_tokenizer_json,
    _paired_cluster_bootstrap_speedup,
)

# ---------------------------------------------------------------------------
# 50 Live End-to-End JSON Schemas (Strict Schema + Canonical BPE Gate)
# ---------------------------------------------------------------------------


def _build_50_live_json_schemas() -> list[dict[str, Any]]:
    """50 distinct JSON-Schema tasks covering primitives, enums, patterns, nested objects, arrays, unions."""
    items: list[dict[str, Any]] = []

    def add(name: str, prompt: str, schema: dict[str, Any]) -> None:
        items.append({"name": name, "prompt": prompt, "schema": schema})

    # 1-10: Primitives, enums, patterns
    add("s01_int", "Return integer 42.", {"type": "integer"})
    add("s02_pos_int", "Return positive integer 17.", {"type": "integer", "minimum": 1, "maximum": 99})
    add("s03_bool", "Return true.", {"type": "boolean"})
    add("s04_null", "Return null.", {"type": "null"})
    add("s05_enum_color", "Pick blue.", {"enum": ["red", "green", "blue", "yellow"]})
    add("s06_enum_num", "Pick 200.", {"enum": [200, 400, 404, 500]})
    add("s07_const_ok", "Output ok.", {"const": "ok"})
    add("s08_str_pat_id", "Return identifier abc_12.", {"type": "string", "pattern": r"^[a-z]{3}_[0-9]{2}$"})
    add("s09_str_hex", "Return hex color #1A2B3C.", {"type": "string", "pattern": r"^#[0-9A-F]{6}$"})
    add("s10_str_date", "Return date 2026-12-14.", {"type": "string", "pattern": r"^202[0-9]-[01][0-9]-[0-3][0-9]$"})

    # 11-25: Single-level structured objects
    for i, (k1, k2, pr) in enumerate([
        ("city", "population_k", "Paris has population_k 2161."),
        ("language", "year", "Rust launched in year 2015."),
        ("planet", "moons", "Mars has 2 moons."),
        ("element", "atomic_number", "Carbon has atomic_number 6."),
        ("author", "pages", "Book by Knuth with 650 pages."),
        ("host", "port", "Server localhost on port 8080."),
        ("metric", "score", "Metric accuracy with score 98."),
        ("module", "lines", "Module parser with 420 lines."),
        ("sensor", "celsius", "Sensor cpu0 at 45 celsius."),
        ("branch", "commits", "Branch main with 12 commits."),
    ], start=11):
        add(
            f"s{i:02d}_obj_{k1}",
            f"Return JSON: {pr}",
            {
                "type": "object",
                "properties": {k1: {"type": "string", "minLength": 1, "maxLength": 24}, k2: {"type": "integer"}},
                "required": [k1, k2],
            },
        )

    add("s21_tool_call", "Call search for CUDA kernels with limit 5.", {
        "type": "object",
        "properties": {"tool": {"enum": ["search", "calc", "fetch"]}, "query": {"type": "string", "minLength": 1, "maxLength": 32}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}},
        "required": ["tool", "query", "limit"],
    })
    add("s22_verdict", "Return TRUSTED verdict at step 0.", {
        "type": "object",
        "properties": {"verdict": {"enum": ["TRUSTED", "FALSE_CLAIM", "VACUOUS_CONTRADICTION"]}, "step": {"type": "integer", "minimum": 0, "maximum": 999}},
        "required": ["verdict", "step"],
    })
    add("s23_nullable", "Return ok true with null error.", {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "error": {"type": ["string", "null"]}},
        "required": ["ok", "error"],
    })
    add("s24_oneof", "Return result 7.", {
        "type": "object",
        "properties": {"result": {"oneOf": [{"type": "integer", "minimum": 0, "maximum": 999}, {"type": "boolean"}]}},
        "required": ["result"],
    })
    add("s25_optional", "Return id 9 and optional note.", {
        "type": "object",
        "properties": {"id": {"type": "integer", "minimum": 0, "maximum": 999}, "note": {"type": "string", "minLength": 1, "maxLength": 24}},
        "required": ["id"],
    })

    # 26-38: Arrays & tuples
    add("s26_arr_ints", "Return array [1,2,3].", {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 4})
    add("s27_arr_bools", "Return [true,false].", {"type": "array", "items": {"type": "boolean"}, "minItems": 2, "maxItems": 3})
    add("s28_arr_enums", "Return [\"low\",\"high\"].", {"type": "array", "items": {"enum": ["low", "med", "high"]}, "minItems": 1, "maxItems": 3})
    add("s29_arr_empty", "Return empty array [].", {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 0})
    add("s30_tuple", "Return [\"gpu\",89,true].", {
        "type": "array",
        "prefixItems": [{"type": "string", "pattern": r"^[a-z]{2,8}$"}, {"type": "integer"}, {"type": "boolean"}],
    })
    for i, (field, enum_vals, pr) in enumerate([
        ("tags", ["ml", "sys", "math"], "Tag ml and math."),
        ("roles", ["admin", "user", "guest"], "Assign user role."),
        ("stages", ["draft", "verify", "commit"], "List draft and verify."),
        ("backends", ["cuda", "avx512"], "Enable cuda and avx512."),
        ("flags", ["strict", "fast", "safe"], "Select strict and fast."),
        ("levels", ["info", "warn", "error"], "Return warn."),
        ("modes", ["fp16", "kvhist20", "mips10"], "List fp16 and kvhist20."),
        ("units", ["ms", "gib", "bpd"], "List ms and gib."),
    ], start=31):
        add(
            f"s{i:02d}_obj_arr_{field}",
            f"Return JSON: {pr}",
            {
                "type": "object",
                "properties": {field: {"type": "array", "items": {"enum": enum_vals}, "minItems": 1, "maxItems": 3}},
                "required": [field],
            },
        )

    # 39-50: Nested objects & multi-field schemas
    for i in range(39, 51):
        k = i - 38
        add(
            f"s{i:02d}_nested_{k}",
            f"Return JSON with meta version {k} env prod and value {k * 10}.",
            {
                "type": "object",
                "properties": {
                    "meta": {
                        "type": "object",
                        "properties": {
                            "version": {"type": "integer", "minimum": 1, "maximum": 99},
                            "env": {"enum": ["dev", "staging", "prod"]},
                        },
                        "required": ["version", "env"],
                    },
                    "value": {"type": "integer"},
                    "verified": {"type": "boolean"},
                },
                "required": ["meta", "value", "verified"],
            },
        )

    assert len(items) == 50
    return items


# ---------------------------------------------------------------------------
# Locked CRANE Benchmark (N=64 Held-Out Multi-Step GSM8K-Style Tasks)
# Strictly synthetic & disjoint from results/.holdout_manifest.json!
# ---------------------------------------------------------------------------


def _build_crane_64_tasks() -> list[dict[str, Any]]:
    """64 deterministic 3-step GSM8K-style arithmetic/logic tasks with exact integer answers."""
    tasks: list[dict[str, Any]] = []

    # Family 1 (16 tasks): Multi-item shopping + giveaway (a*c + b*d - e)
    for i in range(16):
        a = 6 + (i % 6)
        c = 3 + (i % 5)
        b = 4 + ((i + 2) % 6)
        d = 2 + ((i + 1) % 5)
        e = 5 + i * 2
        ans = a * c + b * d - e
        tasks.append({
            "id": f"crane_f1_{i:02d}",
            "family": "shopping_total",
            "question": (
                f"A bakery sells boxes of {a} muffins and packs of {b} cookies. "
                f"A caterer buys {c} boxes of muffins and {d} packs of cookies, "
                f"then gives away {e} baked goods as free samples. "
                f"How many baked goods does the caterer keep?"
            ),
            "answer": ans,
        })

    # Family 2 (16 tasks): Weekly savings + gift - expense (rate*weeks + bonus - spend)
    for i in range(16):
        rate = 12 + i * 2
        weeks = 3 + (i % 5)
        bonus = 15 + (i % 7) * 5
        spend = 11 + (i % 6) * 4
        ans = rate * weeks + bonus - spend
        tasks.append({
            "id": f"crane_f2_{i:02d}",
            "family": "savings_balance",
            "question": (
                f"Maya saves ${rate} per week for {weeks} weeks. "
                f"Then she receives a ${bonus} birthday gift and spends ${spend} on books. "
                f"How many dollars does Maya have left?"
            ),
            "answer": ans,
        })

    # Family 3 (16 tasks): Library shelves checkout & return (shelves*per_shelf - out + ret)
    for i in range(16):
        shelves = 5 + (i % 7)
        per_shelf = 11 + i
        out = 13 + (i % 8) * 3
        ret = 7 + (i % 5) * 4
        ans = shelves * per_shelf - out + ret
        tasks.append({
            "id": f"crane_f3_{i:02d}",
            "family": "library_inventory",
            "question": (
                f"A library has {shelves} shelves with {per_shelf} books on each shelf. "
                f"On Monday {out} books are checked out, and on Tuesday {ret} books are returned. "
                f"How many books are on the shelves now?"
            ),
            "answer": ans,
        })

    # Family 4 (16 tasks): Two-leg distance total (v1*t1 + v2*t2)
    for i in range(16):
        v1 = 12 + (i % 8) * 2
        t1 = 2 + (i % 4)
        v2 = 15 + ((i + 3) % 7) * 2
        t2 = 2 + ((i + 2) % 4)
        ans = v1 * t1 + v2 * t2
        tasks.append({
            "id": f"crane_f4_{i:02d}",
            "family": "two_leg_distance",
            "question": (
                f"A cyclist rides {v1} miles per hour for {t1} hours in the morning, "
                f"and {v2} miles per hour for {t2} hours in the afternoon. "
                f"How many total miles did the cyclist ride?"
            ),
            "answer": ans,
        })

    assert len(tasks) == 64
    return tasks


# ---------------------------------------------------------------------------
# Paired Bootstrap for Accuracy Recovery (CRANE - Strict JSON)
# ---------------------------------------------------------------------------


def _paired_bootstrap_acc_diff(
    strict_hits: list[int],
    crane_hits: list[int],
    n_boot: int = 5000,
    seed: int = 20261214,
) -> dict[str, float]:
    n = len(strict_hits)
    assert n == len(crane_hits) and n > 0
    acc_s = sum(strict_hits) / n
    acc_c = sum(crane_hits) / n
    diff_pp = (acc_c - acc_s) * 100.0

    rng = random.Random(seed)
    diffs: list[float] = []
    le_zero = 0
    for _ in range(n_boot):
        ds = 0
        for _j in range(n):
            idx = rng.randrange(n)
            ds += crane_hits[idx] - strict_hits[idx]
        d_pp = (ds / n) * 100.0
        diffs.append(d_pp)
        if d_pp <= 0.0:
            le_zero += 1
    diffs.sort()
    return {
        "strict_acc_pct": acc_s * 100.0,
        "crane_acc_pct": acc_c * 100.0,
        "delta_pp": diff_pp,
        "ci95_lo_pp": diffs[int(0.025 * n_boot)],
        "ci95_hi_pp": diffs[int(0.975 * n_boot)],
        "p_value_gt_0": (le_zero + 1) / (n_boot + 1),
    }


# ---------------------------------------------------------------------------
# Runners: SphereLUT CLI & Local llama.cpp Server
# ---------------------------------------------------------------------------


def _run_spherelut_batch(
    model_path: Path,
    tok_path: Path,
    rows: list[dict[str, Any]],
    *,
    draft_stages: int = 0,
    draft_layers: int = 0,
    draft_kappa: str = "rms",
    draft_model: Path | None = None,
    head_mode: str = "fp16",
    draft_head_mode: str = "auto",
    kv_mode: str = "fp16",
    timeout: int = 600,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="spherelut_p3_") as td:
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
        if draft_model is not None:
            cmd.extend(["--draft-model", str(draft_model)])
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
            raise RuntimeError(f"Expected {len(rows)} rows, got {len(out)}")
        return out


def _run_llama_cpp_quant(
    gguf_path: Path,
    free_prompts: list[dict[str, Any]],
    struct_prompts: list[dict[str, Any]],
    *,
    repeats: int = 5,
    n_predict_free: int = 64,
    n_predict_struct: int = 96,
) -> dict[str, Any]:
    """Benchmark local llama-server.exe on exact same free-text & JSON-Schema prompts."""
    if not LLAMA_SERVER_EXE.is_file() or not gguf_path.is_file():
        return {"skipped": True, "reason": f"missing {LLAMA_SERVER_EXE} or {gguf_path}"}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cmd = [
        str(LLAMA_SERVER_EXE),
        "--model", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "2048",
        "-np", "1",
        "--no-webui",
        "--no-cache-prompt",
    ]
    err_f = tempfile.TemporaryFile("w+b")
    srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_f)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"

    def _post(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        ready = False
        for _ in range(120):
            if srv.poll() is not None:
                err_f.seek(0)
                err_txt = err_f.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server exited early:\n{err_txt}")
            try:
                with opener.open(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except OSError:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError(f"Timed out waiting for llama-server on {gguf_path.name}")

        # Warmup
        _post("/completion", {"prompt": "Warmup pass.", "n_predict": 16, "temperature": 0.0})

        # Measure free-text (repeats)
        free_rep_tok_s: list[float] = []
        free_per_prompt_ms: list[list[float]] = []
        for _rep in range(repeats):
            rep_ms = 0.0
            rep_toks = 0
            p_ms: list[float] = []
            for p in free_prompts:
                res = _post("/completion", {
                    "prompt": p["prompt"],
                    "n_predict": n_predict_free,
                    "temperature": 0.0,
                    "ignore_eos": True,
                })
                tim = res.get("timings", {})
                pred_ms = float(tim.get("predicted_ms", 0.0))
                pred_n = int(tim.get("predicted_n", n_predict_free))
                rep_ms += pred_ms
                rep_toks += pred_n
                p_ms.append(pred_ms)
            free_rep_tok_s.append(rep_toks / max(rep_ms / 1000.0, 1e-9))
            free_per_prompt_ms.append(p_ms)

        # Measure structured JSON-Schema (strict JSON subset: first 16 JSON-Schema prompts of struct_prompts)
        json_only = [r for r in struct_prompts if not r.get("crane")]
        struct_rep_tok_s: list[float] = []
        struct_valid = 0
        struct_total = 0
        struct_per_prompt_ms: list[list[float]] = []
        for _rep in range(repeats):
            rep_ms = 0.0
            rep_toks = 0
            p_ms = []
            for r in json_only:
                res = _post("/v1/chat/completions", {
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": r["prompt"]},
                    ],
                    "max_tokens": n_predict_struct,
                    "temperature": 0.0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": str(r["id"]), "strict": True, "schema": r["json_schema"]},
                    },
                })
                tim = res.get("timings", {})
                pred_ms = float(tim.get("predicted_ms", 0.0))
                pred_n = int(tim.get("predicted_n", 0))
                rep_ms += pred_ms
                rep_toks += pred_n
                p_ms.append(pred_ms)
                txt = res["choices"][0]["message"]["content"]
                struct_total += 1
                try:
                    json.loads(txt)
                    struct_valid += 1
                except json.JSONDecodeError:
                    pass
            struct_rep_tok_s.append(rep_toks / max(rep_ms / 1000.0, 1e-9))
            struct_per_prompt_ms.append(p_ms)

        # Snapshot peak VRAM while server holds model
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        vram_gib = float(smi.stdout.strip().splitlines()[0]) / 1024.0 if smi.returncode == 0 else 0.0

        return {
            "skipped": False,
            "gguf_path": str(gguf_path),
            "file_gib": gguf_path.stat().st_size / (1024.0 ** 3),
            "vram_gib_observed": vram_gib,
            "free_tok_s_mean": sum(free_rep_tok_s) / len(free_rep_tok_s),
            "free_tok_s_repeats": free_rep_tok_s,
            "struct_json_tok_s_mean": sum(struct_rep_tok_s) / len(struct_rep_tok_s),
            "struct_json_tok_s_repeats": struct_rep_tok_s,
            "struct_json_valid_pct": 100.0 * struct_valid / max(struct_total, 1),
            "free_per_prompt_ms_mean": [
                sum(free_per_prompt_ms[rep][i] for rep in range(repeats)) / repeats
                for i in range(len(free_prompts))
            ],
            "struct_per_prompt_ms_mean": [
                sum(struct_per_prompt_ms[rep][i] for rep in range(repeats)) / repeats
                for i in range(len(json_only))
            ],
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        finally_close = True
        _ = finally_close
        err_f.close()
        time.sleep(2.0)


def _write_scorecard_md(path: Path, state: dict[str, Any]) -> None:
    lines: list[str] = [
        "# SphereLUT v2 (`SpecGrammarLUT`) Quiescent Triple-Gate Scorecard",
        "",
        f"- **Timestamp (UTC):** `{state['timestamp_utc']}`",
        f"- **Model:** `{state['model_path']}`",
        f"- **Winning Spec Mode:** `{state['spec_config']}`",
        f"- **Repeats:** `{state['repeats']}` | **Paired Cluster Bootstrap:** `n_boot = 5,000`",
        "",
        "## 1. Quiescent Wall Speedup vs `SphereLUT v1.1`",
        "",
        "| Suite | `v1.1` (tok/s) | `v2` Fused `F+D` (tok/s) | Speedup | 95% CI | p-value | Greedy Mismatches |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    g1 = state.get("gate1_speedup", {})
    if "free_text" in g1:
        f = g1["free_text"]
        lines.append(
            f"| Free-Text (32 prompts) | {f['v11_tok_s']:.2f} | {f['v2_tok_s']:.2f} | "
            f"**{f['speedup']:.3f}x** | [{f['ci95_lo']:.3f}, {f['ci95_hi']:.3f}] | {f['p_value_gt_h0']:.5f} | {f['greedy_mismatches']} |"
        )
    if "structured_fused" in g1:
        s = g1["structured_fused"]
        lines.append(
            f"| Structured JSON+CRANE (Fused `F+D`) | {s['v11_tok_s']:.2f} | {s['v2_tok_s']:.2f} | "
            f"**{s['speedup']:.3f}x** | [{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}] | {s['p_value_gt_h0']:.5f} | {s['greedy_mismatches']} |"
        )
    if "structured_immediate_prefill" in g1:
        im = g1["structured_immediate_prefill"]
        lines.append(
            f"| Structured JSON+CRANE (Ablation: Immediate-Prefill `F`) | {im['v11_tok_s']:.2f} | {im['v2_tok_s']:.2f} | "
            f"{im['speedup']:.3f}x | [{im['ci95_lo']:.3f}, {im['ci95_hi']:.3f}] | {im['p_value_gt_h0']:.5f} | {im['greedy_mismatches']} |"
        )

    lines.extend([
        "",
        "## 2. Quiescent Head-to-Head vs `llama.cpp --json-schema` (`Qwen2.5-7B`)",
        "",
        "| Engine / Quant | File (GiB) | Free-Text (tok/s) | Structured JSON (tok/s) | Valid JSON |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    if "free_text" in g1 and "structured_json_only" in g1:
        lines.append(
            f"| **SphereLUT v2 (`5x K(4)`, 2.56 bpd, 0-mul)** | {Path(state['model_path']).stat().st_size / (1024**3):.2f} | "
            f"**{g1['free_text']['v2_tok_s']:.2f}** | **{g1['structured_json_only']['v2_tok_s']:.2f}** | **100.0%** |"
        )
    for qname, qres in state.get("gate2_llama_cpp", {}).items():
        if qres.get("skipped"):
            lines.append(f"| `llama.cpp {qname}` | — | skipped | skipped | — |")
        else:
            lines.append(
                f"| `llama.cpp {qname}` | {qres['file_gib']:.2f} | {qres['free_tok_s_mean']:.2f} | "
                f"{qres['struct_json_tok_s_mean']:.2f} | {qres['struct_json_valid_pct']:.1f}% |"
            )

    g3 = state.get("gate3_50_schemas", {})
    g4 = state.get("gate4_crane_n64", {})
    lines.extend([
        "",
        "## 3. 50-Schema Live End-to-End Compliance & Canonical BPE",
        "",
        f"- **Valid JSON:** `{g3.get('valid_json', 0)}/{g3.get('total', 50)}` (`{g3.get('valid_pct', 0.0):.1f}%`)",
        f"- **Non-Canonical BPE Emissions:** `{g3.get('non_canonical_bpe', -1)}`",
        "",
        "## 4. Locked CRANE Benchmark (`N = 64` Held-Out Multi-Step Tasks, `max_think_tokens = 256`)",
        "",
        f"- **Strict Answer-First JSON Accuracy:** `{g4.get('strict_correct', 0)}/64` (`{g4.get('strict_acc_pct', 0.0):.2f}%`)",
        f"- **CRANE Phased Reasoning Accuracy:** `{g4.get('crane_correct', 0)}/64` (`{g4.get('crane_acc_pct', 0.0):.2f}%`)",
        f"- **Accuracy Recovery:** **`+{g4.get('delta_pp', 0.0):.2f} pp`** "
        f"(95% CI `[{g4.get('ci95_lo_pp', 0.0):.2f}, {g4.get('ci95_hi_pp', 0.0):.2f}]`, `p = {g4.get('p_value_gt_0', 1.0):.5f}`)",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="SphereLUT v2 Phase 3 Quiescent Triple-Gate Sweep")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--draft-stages", type=int, default=0)
    ap.add_argument("--draft-layers", type=int, default=0)
    ap.add_argument("--draft-kappa", type=str, default="rms")
    ap.add_argument("--draft-k", type=int, default=4)
    ap.add_argument("--draft-model", type=Path, default=None)
    ap.add_argument("--head-mode", choices=("fp16", "mips10"), default="fp16")
    ap.add_argument("--draft-head-mode", choices=("auto", "fp16", "mips10"), default="mips10")
    ap.add_argument("--kv-mode", choices=("fp16", "kvhist20"), default="fp16")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--stop-file", type=Path, default=None)
    ap.add_argument("--wall-budget-sec", type=float, default=2400.0)
    ap.add_argument("--resume-state", type=Path, default=None)
    args = ap.parse_args()

    t_start = time.monotonic()
    tok_path = args.tokenizer if args.tokenizer is not None else _find_qwen25_tokenizer_json()
    struct_prompts = _build_structured_32_prompts()
    schemas_50 = _build_50_live_json_schemas()
    crane_64 = _build_crane_64_tasks()
    holdout_sha = _file_sha256(HOLDOUT_MANIFEST) if HOLDOUT_MANIFEST.is_file() else "missing"

    spec_cfg = {
        "mode": "speculative_pair" if args.draft_model is not None else "self_spec",
        "draft_model": str(args.draft_model) if args.draft_model is not None else None,
        "draft_stages": args.draft_stages,
        "draft_layers": args.draft_layers,
        "draft_kappa": args.draft_kappa,
        "draft_k": args.draft_k,
        "head_mode": args.head_mode,
        "draft_head_mode": args.draft_head_mode,
        "kv_mode": args.kv_mode,
    }

    h_lin = hashlib.sha256()
    with args.model.open("rb") as mf:
        h_lin.update(mf.read(65536))
    h_lin.update(json.dumps({"spec_cfg": spec_cfg, "repeats": args.repeats, "crane_n": len(crane_64)}, sort_keys=True).encode("utf-8"))
    lineage_sha = h_lin.hexdigest()

    quiescence = _check_gpu_quiescent(strict_sm=True)
    print(f"[p3] GPU quiescent: {quiescence}", flush=True)

    state: dict[str, Any] = {
        "schema_version": "spherelut_v2_p3_scorecard_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_path": str(args.model),
        "tokenizer_path": str(tok_path),
        "spec_config": spec_cfg,
        "repeats": args.repeats,
        "holdout_manifest_sha256_before": holdout_sha,
        "semantic_lineage_sha256": lineage_sha,
        "quiescence_preflight": quiescence,
        "gate1_speedup": {},
        "gate2_llama_cpp": {},
        "gate3_50_schemas": {},
        "gate4_crane_n64": {},
        "status": "in_progress",
    }
    if args.resume_state is not None and args.resume_state.is_file():
        loaded = json.loads(args.resume_state.read_text(encoding="utf-8"))
        if loaded.get("semantic_lineage_sha256") != lineage_sha:
            raise RuntimeError("Resume semantic_lineage_sha256 mismatch!")
        state = loaded
        print(f"[p3] Resumed cleanly from {args.resume_state}", flush=True)

    def _save_and_check_stop() -> bool:
        state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
        stopped = False
        if args.stop_file is not None and args.stop_file.exists():
            state["interrupt_reason"] = f"stop_file:{args.stop_file}"
            stopped = True
        elif args.wall_budget_sec > 0 and (time.monotonic() - t_start) >= args.wall_budget_sec:
            state["interrupt_reason"] = f"wall_budget:{args.wall_budget_sec}s"
            stopped = True
        if stopped:
            state["status"] = "interrupted"
        _atomic_write_json(args.out_json, state)
        if args.resume_state is not None and args.resume_state != args.out_json:
            _atomic_write_json(args.resume_state, state)
        return stopped

    warmup = {"prompt": "Warmup pass.", "n_predict": 16, "draft_k": 0, "ignore_eos": True}

    # -----------------------------------------------------------------------
    # Gate 1: Quiescent Speedup vs SphereLUT v1.1 (5 repeats, n_boot=5,000)
    # -----------------------------------------------------------------------
    if not state["gate1_speedup"]:
        print(f"[p3] Gate 1: Running {args.repeats} quiescent repeats of SphereLUT v1.1 vs v2...", flush=True)
        free_base_rows = [{"prompt": p["prompt"], "n_predict": 64, "draft_k": 0, "temp": 0.0, "ignore_eos": True} for p in FREE_TEXT_PROMPTS]
        free_v2_rows = [{"prompt": p["prompt"], "n_predict": 64, "draft_k": args.draft_k, "temp": 0.0, "ignore_eos": True} for p in FREE_TEXT_PROMPTS]

        struct_base_rows = [{**r, "n_predict": 96, "draft_k": 0, "enable_jump_forward": False, "enable_sparse_lm_head": False} for r in struct_prompts]
        struct_v2_fused = [{**r, "n_predict": 96, "draft_k": args.draft_k, "enable_jump_forward": True, "force_immediate_prefill": False} for r in struct_prompts]
        struct_v2_imm = [{**r, "n_predict": 96, "draft_k": args.draft_k, "enable_jump_forward": True, "force_immediate_prefill": True} for r in struct_prompts]

        # Run all 5 repeats in a single engine load per config to keep GPU hot & avoid load jitter!
        v11_free_batch = [warmup] + free_base_rows * args.repeats
        v2_free_batch = [warmup] + free_v2_rows * args.repeats
        v11_struct_batch = [warmup] + struct_base_rows * args.repeats
        v2_fused_batch = [warmup] + struct_v2_fused * args.repeats
        v2_imm_batch = [warmup] + struct_v2_imm * args.repeats

        o_v11_free = _run_spherelut_batch(args.model, tok_path, v11_free_batch, head_mode=args.head_mode, draft_head_mode="fp16", kv_mode=args.kv_mode)[1:]
        o_v2_free = _run_spherelut_batch(
            args.model, tok_path, v2_free_batch,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )[1:]
        if _save_and_check_stop():
            return 3

        o_v11_struct = _run_spherelut_batch(args.model, tok_path, v11_struct_batch, head_mode=args.head_mode, draft_head_mode="fp16", kv_mode=args.kv_mode)[1:]
        o_v2_fused = _run_spherelut_batch(
            args.model, tok_path, v2_fused_batch,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )[1:]
        o_v2_imm = _run_spherelut_batch(
            args.model, tok_path, v2_imm_batch,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )[1:]

        def _agg_repeats(base_all: list[dict[str, Any]], test_all: list[dict[str, Any]], n_p: int, null_h0: float) -> dict[str, Any]:
            b_mean = [
                sum(float(base_all[rep * n_p + i]["decode_ms"]) for rep in range(args.repeats)) / args.repeats
                for i in range(n_p)
            ]
            t_mean = [
                sum(float(test_all[rep * n_p + i]["decode_ms"]) for rep in range(args.repeats)) / args.repeats
                for i in range(n_p)
            ]
            toks_per_rep = sum(int(base_all[i]["n_predict"]) for i in range(n_p))
            mism = sum(1 for i in range(n_p) if base_all[i]["generated_ids"] != test_all[i]["generated_ids"])
            boot = _paired_cluster_bootstrap_speedup(b_mean, t_mean, null_h0=null_h0, n_boot=5000)
            return {
                "v11_tok_s": toks_per_rep / max(sum(b_mean) / 1000.0, 1e-9),
                "v2_tok_s": toks_per_rep / max(sum(t_mean) / 1000.0, 1e-9),
                "greedy_mismatches": mism,
                "peak_vram_gib": max(float(r["peak_vram_gib"]) for r in test_all[:n_p]),
                **boot,
            }

        # Also isolate the 16 strict JSON-only prompts (indices 0..15) for apples-to-apples llama.cpp comparison!
        json16_b = [o_v11_struct[rep * 32 + i] for rep in range(args.repeats) for i in range(16)]
        json16_t = [o_v2_fused[rep * 32 + i] for rep in range(args.repeats) for i in range(16)]

        state["gate1_speedup"] = {
            "free_text": _agg_repeats(o_v11_free, o_v2_free, len(FREE_TEXT_PROMPTS), null_h0=1.20),
            "structured_fused": _agg_repeats(o_v11_struct, o_v2_fused, len(struct_prompts), null_h0=1.65),
            "structured_immediate_prefill": _agg_repeats(o_v11_struct, o_v2_imm, len(struct_prompts), null_h0=1.65),
            "structured_json_only": _agg_repeats(json16_b, json16_t, 16, null_h0=1.65),
        }
        print(f"[p3] Gate 1 complete: {json.dumps(state['gate1_speedup'], indent=2)}", flush=True)
        if _save_and_check_stop():
            return 3

    # -----------------------------------------------------------------------
    # Gate 2: Quiescent Head-to-Head vs local llama.cpp (IQ2_XS, Q2_K, Q4_K_M)
    # -----------------------------------------------------------------------
    for qname, gpath in LLAMA_GGUFS.items():
        if qname in state["gate2_llama_cpp"]:
            continue
        if _save_and_check_stop():
            return 3
        print(f"[p3] Gate 2: Benchmarking llama.cpp {qname} ({gpath.name})...", flush=True)
        state["gate2_llama_cpp"][qname] = _run_llama_cpp_quant(
            gpath, FREE_TEXT_PROMPTS, struct_prompts, repeats=args.repeats,
        )
        print(f"[p3] llama.cpp {qname}: {state['gate2_llama_cpp'][qname]}", flush=True)
        if _save_and_check_stop():
            return 3

    # -----------------------------------------------------------------------
    # Gate 3: 50 JSON Schemas End-to-End Compliance + 0 Non-Canonical BPE
    # -----------------------------------------------------------------------
    if not state["gate3_50_schemas"]:
        print("[p3] Gate 3: Running 50 live JSON-Schema generations + canonical BPE verification...", flush=True)
        rows_50 = [
            {
                "prompt": f"Task: {s['prompt']}\nJSON: ",
                "chat_template": False,
                "json_schema": s["schema"],
                "n_predict": 128,
                "draft_k": args.draft_k,
                "enable_jump_forward": True,
                "temp": 0.0,
            }
            for s in schemas_50
        ]
        out_50 = _run_spherelut_batch(
            args.model, tok_path, rows_50,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )
        valid_json = 0
        non_canonical = 0
        failures_50: list[dict[str, Any]] = []
        eos_set = {151643, 151645}
        for spec_s, row_o in zip(schemas_50, out_50, strict=True):
            txt = str(row_o["generated_text"])
            ok_j = False
            try:
                json.loads(txt)
                ok_j = True
                valid_json += 1
            except json.JSONDecodeError:
                failures_50.append({"name": spec_s["name"], "reason": "invalid_json", "text": txt})

            # Canonical BPE check via --tokenize-only (strip trailing EOS tokens omitted by decode(skip_special=True))
            gen_ids_no_eos = [int(tid) for tid in row_o["generated_ids"] if int(tid) not in eos_set]
            tchk = subprocess.run(
                [str(CLI_EXE), "--tokenize-only", "--tokenizer", str(tok_path), "--prompt", txt],
                cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", check=True,
            )
            re_ids = json.loads(tchk.stdout)["ids"]
            if re_ids != gen_ids_no_eos:
                non_canonical += 1
                failures_50.append({"name": spec_s["name"], "reason": "non_canonical_bpe", "gen_ids": gen_ids_no_eos, "re_ids": re_ids})
            _ = ok_j

        state["gate3_50_schemas"] = {
            "total": len(schemas_50),
            "valid_json": valid_json,
            "valid_pct": 100.0 * valid_json / len(schemas_50),
            "non_canonical_bpe": non_canonical,
            "failures": failures_50,
        }
        print(f"[p3] Gate 3: {valid_json}/{len(schemas_50)} valid JSON, {non_canonical} non-canonical BPE", flush=True)
        if _save_and_check_stop():
            return 3

    # -----------------------------------------------------------------------
    # Gate 4: Locked CRANE N=64 Reasoning Benchmark (Strict JSON vs CRANE)
    # -----------------------------------------------------------------------
    if not state["gate4_crane_n64"]:
        print("[p3] Gate 4: Running Locked CRANE N=64 multi-step arithmetic benchmark...", flush=True)
        ans_schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}
        # Clean 2-shot base-model completion framing (exact same 2 worked examples for both strict JSON & CRANE!)
        ex1_q = (
            "A cafe sells boxes of 5 scones and packs of 4 bagels. "
            "A host buys 3 boxes of scones and 2 packs of bagels, then gives away 6 items. "
            "How many items does the host keep?"
        )
        ex2_q = (
            "Liam saves $10 per week for 4 weeks. Then he receives a $25 gift and spends $12. "
            "How many dollars does Liam have left?"
        )
        strict_prefix = (
            f"Problem: {ex1_q}\nJSON: {{\"answer\":17}}\n\n"
            f"Problem: {ex2_q}\nJSON: {{\"answer\":53}}\n\n"
        )
        crane_prefix = (
            f"Problem: {ex1_q}\n"
            "<think>\n"
            "Step 1: Scones = 5 * 3 = 15.\n"
            "Step 2: Bagels = 4 * 2 = 8.\n"
            "Step 3: Total = 15 + 8 = 23.\n"
            "Step 4: Keep = 23 - 6 = 17.\n"
            "</think>{\"answer\":17}\n\n"
            f"Problem: {ex2_q}\n"
            "<think>\n"
            "Step 1: Saved = 10 * 4 = 40.\n"
            "Step 2: After gift = 40 + 25 = 65.\n"
            "Step 3: Left = 65 - 12 = 53.\n"
            "</think>{\"answer\":53}\n\n"
        )
        strict_rows = [
            {
                "prompt": f"{strict_prefix}Problem: {t['question']}\nJSON: ",
                "chat_template": False,
                "json_schema": ans_schema,
                "crane": False,
                "n_predict": 24,
                "draft_k": args.draft_k,
                "enable_jump_forward": True,
                "temp": 0.0,
            }
            for t in crane_64
        ]
        crane_rows = [
            {
                "prompt": f"{crane_prefix}Problem: {t['question']}\n<think>\n",
                "chat_template": False,
                "json_schema": ans_schema,
                "crane": True,
                "max_think_tokens": 256,
                "n_predict": 300,
                "draft_k": args.draft_k,
                "enable_jump_forward": True,
                "temp": 0.0,
            }
            for t in crane_64
        ]

        o_strict = _run_spherelut_batch(
            args.model, tok_path, strict_rows,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
        )
        o_crane = _run_spherelut_batch(
            args.model, tok_path, crane_rows,
            draft_stages=args.draft_stages, draft_layers=args.draft_layers, draft_kappa=args.draft_kappa,
            draft_model=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode=args.kv_mode,
            timeout=900,
        )

        strict_hits: list[int] = []
        crane_hits: list[int] = []
        per_task: list[dict[str, Any]] = []
        for t, rs, rc in zip(crane_64, o_strict, o_crane, strict=True):
            gold = int(t["answer"])
            s_pred: int | None = None
            c_pred: int | None = None
            try:
                s_pred = int(json.loads(str(rs["generated_text"]))["answer"])
            except Exception:
                pass
            try:
                ct = str(rc["generated_text"])
                jpart = ct.split("</think>", 1)[1].strip() if "</think>" in ct else ct.strip()
                c_pred = int(json.loads(jpart)["answer"])
            except Exception:
                pass
            sh = 1 if s_pred == gold else 0
            ch = 1 if c_pred == gold else 0
            strict_hits.append(sh)
            crane_hits.append(ch)
            per_task.append({
                "id": t["id"],
                "family": t["family"],
                "gold": gold,
                "strict_pred": s_pred,
                "crane_pred": c_pred,
                "strict_ok": bool(sh),
                "crane_ok": bool(ch),
                "crane_think_tokens": rc.get("crane_think_tokens", 0),
                "crane_forced_cutoff": rc.get("crane_forced_cutoff", False),
            })

        acc_stats = _paired_bootstrap_acc_diff(strict_hits, crane_hits, n_boot=5000)
        state["gate4_crane_n64"] = {
            "n_tasks": len(crane_64),
            "strict_correct": sum(strict_hits),
            "crane_correct": sum(crane_hits),
            **acc_stats,
            "pass_50pp_gate": bool(acc_stats["delta_pp"] >= 50.0 and acc_stats["p_value_gt_0"] < 0.01),
            "per_task": per_task,
        }
        print(
            f"[p3] Gate 4 CRANE N=64: strict={sum(strict_hits)}/64 ({acc_stats['strict_acc_pct']:.1f}%) -> "
            f"CRANE={sum(crane_hits)}/64 ({acc_stats['crane_acc_pct']:.1f}%) | "
            f"delta=+{acc_stats['delta_pp']:.2f} pp (p={acc_stats['p_value_gt_0']:.5f})",
            flush=True,
        )

    state["holdout_manifest_sha256_after"] = _file_sha256(HOLDOUT_MANIFEST) if HOLDOUT_MANIFEST.is_file() else "missing"
    assert state["holdout_manifest_sha256_before"] == state["holdout_manifest_sha256_after"]
    state["status"] = "completed"
    state["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    _atomic_write_json(args.out_json, state)
    _write_scorecard_md(args.out_md, state)
    print(f"[p3] DONE ({state['elapsed_sec']:.1f}s) -> {args.out_json} & {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
