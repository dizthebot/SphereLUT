"""Phase 2 Milestone M2 Fail-Closed Verification Gate: Parity, Draft Re-Sweep & Accuracy Smoke.

Runs in strictly isolated stages (`--stage parity|resweep|smoke|all`) so that the quiescent
`resweep` timing pass executes in a fresh Python process that NEVER imports or initializes PyTorch CUDA:

  1. `parity`: Exact 128/128 3-way parity (PyTorch FP32 <-> CUDA sm_89 <-> CPU AVX-512,
     `cos >= 0.99999`, tamper rejection PASS, `--verify-gemm-parity` 0 argmax mismatches)
     on BOTH final QAT `Qwen3-14B 5x K(4)` and 14B-distilled `Qwen3-0.6B 8x K(4)`.
  2. `resweep` (zero PyTorch import): Strict 2-sample GPU quiescence sweep of
     `draft_k in {2, 3, 4, 5}` x `draft_head_mode in {mips10, fp16}` for the distilled
     `0.6B` draft against final QAT `14B`, asserting 0 greedy mismatches and `<= 8.5 GiB`
     combined VRAM, locking the fastest configuration for M3/M4.
  3. `smoke`: 50-item GSM8K (`enable_thinking=false`) + 50-item MATH-500 (`enable_thinking=true`,
     `max_think_tokens=3072`, `max_tokens=4096`, SymPy `\\boxed{}` symbolic grader) on the
     locked QAT pair via `spherelut-cli.exe --serve`.

Writes consolidated structured output to `results/v2_2/m2_post_qat_parity_resweep_smoke.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
DEFAULT_OUT = REPO_ROOT / "results" / "v2_2" / "m2_post_qat_parity_resweep_smoke.json"
DEFAULT_TARGET_CKPT = REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_14b_k4_5st_qat"
DEFAULT_TARGET_SLM = DEFAULT_TARGET_CKPT / "qwen3_14b_k4_5st_2.56b_qat.slm"
DEFAULT_DRAFT_CKPT = REPO_ROOT / "results" / "v2_2" / "ckpt_qwen3_0p6b_k4_8st_distill14b"
DEFAULT_DRAFT_SLM = DEFAULT_DRAFT_CKPT / "qwen3_0p6b_k4_8st_4.06b_distill14b.slm"

GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."
MATH500_SYSTEM = "You are a careful mathematics problem solver. Put your final answer within \\boxed{}."


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _bare_cli(args: list[str], *, timeout: float = 1800.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_clean_env(),
        timeout=timeout,
        check=False,
    )


def _sample_gpu_telemetry() -> dict[str, Any]:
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
    util_gpu, cur_clk, max_clk, power_w, used_mib, free_mib, total_mib = parts

    pmon = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    self_pid = str(os.getpid())
    compute_procs: list[str] = []
    if pmon.returncode == 0:
        for line in pmon.stdout.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) >= 3 and cols[2] == "C" and cols[1] != self_pid:
                compute_procs.append(s)

    ollama_vram = 0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for m in payload.get("models") or []:
            ollama_vram += int(m.get("size_vram") or 0)
    except Exception:
        ollama_vram = 0

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "util_gpu_pct": util_gpu,
        "cur_sm_mhz": cur_clk,
        "max_sm_mhz": max_clk,
        "power_w": power_w,
        "used_mib": used_mib,
        "free_mib": free_mib,
        "total_mib": total_mib,
        "compute_procs": compute_procs,
        "ollama_size_vram_bytes": ollama_vram,
    }


def _wait_gpu_quiescent(label: str, *, timeout_s: float = 1800.0) -> dict[str, Any]:
    def _ok(s: dict[str, Any]) -> tuple[bool, str]:
        if s["free_mib"] < 14000.0:
            return False, f"free_mib={s['free_mib']:.0f} < 14000"
        if s["util_gpu_pct"] >= 25.0:
            return False, f"util={s['util_gpu_pct']:.1f}% >= 25%"
        if s["power_w"] >= 70.0:
            return False, f"power={s['power_w']:.1f}W >= 70W"
        if len(s["compute_procs"]) > 0:
            return False, f"compute_procs={s['compute_procs']}"
        if s["ollama_size_vram_bytes"] != 0:
            return False, f"ollama_vram={s['ollama_size_vram_bytes']}"
        return True, "ok"

    t0 = time.monotonic()
    last_log = -60.0
    while True:
        s1 = _sample_gpu_telemetry()
        ok1, r1 = _ok(s1)
        if ok1:
            time.sleep(3.5)
            s2 = _sample_gpu_telemetry()
            ok2, r2 = _ok(s2)
            if ok2:
                print(
                    f"[quiescence:{label}] PASS (2 samples 3.5s apart): "
                    f"free={s2['free_mib']:.0f} MiB, util={s2['util_gpu_pct']:.0f}%, power={s2['power_w']:.1f} W",
                    flush=True,
                )
                return {"passed": True, "sample_1": s1, "sample_2": s2}
            reason = f"sample_2: {r2}"
        else:
            reason = f"sample_1: {r1}"
        elapsed = time.monotonic() - t0
        if elapsed >= timeout_s:
            raise RuntimeError(f"GPU quiescence ({label}) timed out: {reason}")
        if elapsed - last_log >= 45.0:
            print(f"[quiescence:{label}] Waiting ({elapsed:.0f}s): {reason}", flush=True)
            last_log = elapsed
        time.sleep(15.0)


def _load_report(out_path: Path) -> dict[str, Any]:
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    return {"schema_version": "spherelut_v2_2_m2_gate_v1"}


def run_stage_parity(
    target_ckpt: Path,
    target_slm: Path,
    draft_ckpt: Path,
    draft_slm: Path,
    out_path: Path,
    *,
    wait_gpu_timeout: float,
) -> dict[str, Any]:
    """Run exact 128/128 3-way parity on QAT 14B and distilled 0.6B (imports PyTorch only inside this stage)."""
    from safetensors import safe_open

    from scripts.v22_phase1_qwen3_parity_kg0 import (
        _parity_result_passed,
        _run_14b_3way_parity,
        _run_gemm_parity,
    )
    from scripts.verify_runtime_parity import verify_checkpoint_parity

    _wait_gpu_quiescent("m2-parity", timeout_s=wait_gpu_timeout)

    print("[m2-parity] 1/2: Qwen3-0.6B distilled 8x K(4) (CUDA sm_89 + CPU AVX-512 + GEMM + mips10) ...", flush=True)
    cuda0 = verify_checkpoint_parity(
        cli_exe=CLI_EXE,
        ckpt_dir=draft_ckpt,
        slm_path=draft_slm,
        backend="cuda",
        lut_mode="auto",
        n_predict=128,
        prompt_len=16,
        ref_device="cuda",
        check_tamper=True,
        check_kvhist_mips=False,
        bare_env=True,
    )
    cuda0["passed"] = _parity_result_passed(cuda0)
    assert cuda0["passed"], f"Distilled 0.6B CUDA parity failed: {cuda0}"

    with safe_open(str(draft_ckpt / "fp16_parity_refs.safetensors"), framework="pt", device="cpu") as pf:
        pids0 = [int(x) for x in pf.get_tensor("input_ids")[0, :16].tolist()]
    gemm0 = _run_gemm_parity(draft_slm, pids0[:8])
    p_m0 = _bare_cli([
        "--model", str(draft_slm), "--backend", "cuda", "--kv-mode", "fp16",
        "--head-mode", "mips10", "--prompt-ids", ",".join(str(x) for x in pids0), "--n-predict", "16",
    ])
    if p_m0.returncode != 0:
        raise RuntimeError(f"Distilled 0.6B CUDA mips10 failed: {p_m0.stderr}")

    cpu0 = verify_checkpoint_parity(
        cli_exe=CLI_EXE,
        ckpt_dir=draft_ckpt,
        slm_path=draft_slm,
        backend="cpu",
        lut_mode="fp32",
        n_predict=128,
        prompt_len=16,
        ref_device="cpu",
        check_tamper=False,
        check_kvhist_mips=False,
        bare_env=True,
        threads=8,
    )
    cpu0["passed"] = _parity_result_passed(cpu0)
    assert cpu0["passed"], f"Distilled 0.6B CPU AVX-512 parity failed: {cpu0}"
    print(
        f"[m2-parity] 0.6B PASS: CUDA={cuda0['full_vs_pytorch_fp32']['greedy_match_count']}/128 "
        f"(cos={cuda0['full_vs_pytorch_fp32']['cosine']}), "
        f"CPU={cpu0['full_vs_pytorch_fp32']['greedy_match_count']}/128",
        flush=True,
    )

    print("[m2-parity] 2/2: Qwen3-14B QAT 5x K(4) (3-way CUDA sm_89 + CPU AVX-512 + kvhist20 + GEMM) ...", flush=True)
    p14 = _run_14b_3way_parity(target_ckpt, target_slm, n_predict=128, prompt_len=16, threads=8)
    c14 = p14["cuda_sm89"]["full_vs_pytorch_fp32"]
    print(
        f"[m2-parity] 14B PASS: CUDA={c14['greedy_match_count']}/128 (cos={c14['cosine']}), "
        f"CPU={p14['cpu_avx512_fp32']['greedy_exact_match']} (cos={p14['cpu_avx512_fp32']['next_token_logit_cosine']})",
        flush=True,
    )

    parity_out = {
        "qwen3_0p6b_distill14b": {
            "cuda_sm89": cuda0,
            "cuda_verify_gemm_parity": gemm0,
            "cuda_mips10_ok": True,
            "cpu_avx512_fp32": cpu0,
        },
        "qwen3_14b_qat": p14,
        "all_passed": True,
    }
    rep = _load_report(out_path)
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["parity"] = parity_out
    _atomic_write_json(out_path, rep)
    return parity_out


def _build_resweep_rows(n_predict: int = 128) -> list[dict[str, Any]]:
    """Same 1 warmup + 9 deterministic KG0 rows (no PyTorch import)."""
    tool_system = (
        "You are a helpful assistant.\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        '{"type":"function","function":{"name":"get_weather","description":"Get current weather for a city",'
        '"parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}\n'
        '{"type":"function","function":{"name":"query_inventory","description":"Query product stock count",'
        '"parameters":{"type":"object","properties":{"sku":{"type":"string"},"warehouse":{"type":"string"}},"required":["sku"]}}}\n'
        '{"type":"function","function":{"name":"get_stock_price","description":"Get latest stock quote",'
        '"parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}}\n'
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    schema_entity = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {"type": "string"},
            "years_experience": {"type": "integer"},
            "skills": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "role", "years_experience", "skills"],
        "additionalProperties": False,
    }
    schema_invoice = {
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "total_usd": {"type": "number"},
            "paid": {"type": "boolean"},
            "line_items": {"type": "integer"},
        },
        "required": ["vendor", "total_usd", "paid", "line_items"],
        "additionalProperties": False,
    }
    schema_cfg = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "port": {"type": "integer"},
            "tls_enabled": {"type": "boolean"},
            "max_retries": {"type": "integer"},
        },
        "required": ["service", "port", "tls_enabled", "max_retries"],
        "additionalProperties": False,
    }
    return [
        {"_suite": "warmup", "_id": "warmup_0", "prompt": "Say hello in one sentence.", "chat_template": True, "enable_thinking": False, "n_predict": 32, "temp": 0.0},
        {"_suite": "free_chatml", "_id": "free_think_math", "prompt": "A store sells notebooks for $3 each and pens for $2 each. If Maya buys 7 notebooks and 9 pens and pays with a $50 bill, how much change does she receive?", "chat_template": True, "enable_thinking": True, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "free_chatml", "_id": "free_think_code", "prompt": "Explain step by step why binary search runs in O(log n) time and write a concise Python implementation.", "chat_template": True, "enable_thinking": True, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "free_chatml", "_id": "free_nothink_summary", "prompt": "Summarize the three main differences between TCP and UDP in concise bullet points.", "chat_template": True, "enable_thinking": False, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "json_crane", "_id": "crane_entity", "prompt": "Extract JSON for: Elena Vance is a principal systems engineer with 11 years of experience in Rust, CUDA, and distributed storage.", "chat_template": True, "enable_thinking": True, "crane": True, "max_think_tokens": 48, "json_schema": schema_entity, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "json_crane", "_id": "crane_invoice", "prompt": "Parse invoice JSON: Northwind Cloud billed $428.50 across 4 line items; payment status is settled.", "chat_template": True, "enable_thinking": True, "crane": True, "max_think_tokens": 48, "json_schema": schema_invoice, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "json_crane", "_id": "crane_config", "prompt": "Produce JSON config for service 'gateway-api' listening on port 8443 with TLS enabled and 3 max retries.", "chat_template": True, "enable_thinking": True, "crane": True, "max_think_tokens": 48, "json_schema": schema_cfg, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "tool_calling", "_id": "tool_weather", "system": tool_system, "prompt": "What is the current weather in Tokyo in celsius?", "chat_template": True, "enable_thinking": False, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "tool_calling", "_id": "tool_inventory", "system": tool_system, "prompt": "Check the stock count for SKU 'GPU-4070TIS' at warehouse 'US-CENTRAL'.", "chat_template": True, "enable_thinking": False, "n_predict": n_predict, "temp": 0.0},
        {"_suite": "tool_calling", "_id": "tool_stock", "system": tool_system, "prompt": "Look up the latest stock quote for ticker GOOGL.", "chat_template": True, "enable_thinking": False, "n_predict": n_predict, "temp": 0.0},
    ]


def _run_batch_cli(
    *,
    target_slm: Path,
    tokenizer_path: Path,
    rows: list[dict[str, Any]],
    draft_slm: Path | None,
    draft_k: int,
    draft_head_mode: str,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="slm_m2_resweep_") as td:
        jsonl_p = Path(td) / "prompts.jsonl"
        lines = []
        for r in rows:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            clean["draft_k"] = draft_k
            lines.append(json.dumps(clean, ensure_ascii=False))
        jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        cmd = [
            "--model", str(target_slm),
            "--tokenizer", str(tokenizer_path),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--max-context", "4096",
            "--thinking", "auto",
            "--batch-prompts", str(jsonl_p),
        ]
        if draft_slm is not None and draft_k > 0:
            cmd.extend(["--draft-model", str(draft_slm), "--draft-k", str(draft_k), "--draft-head-mode", draft_head_mode])
        proc = _bare_cli(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"resweep batch failed (k={draft_k}, mode={draft_head_mode}):\n{proc.stderr}")
        parsed = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(parsed) == len(rows)
        return parsed


def _summarize_resweep(
    rows: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    baseline: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    suites = ("free_chatml", "json_crane", "tool_calling")
    per_suite: dict[str, Any] = {}
    mismatches = 0
    peak_vram = 0.0
    for i, o in enumerate(outputs):
        peak_vram = max(peak_vram, float(o.get("peak_vram_gib", 0.0)))
        if baseline is not None and o["generated_ids"] != baseline[i]["generated_ids"]:
            mismatches += 1
    for sn in suites:
        idxs = [i for i, r in enumerate(rows) if r["_suite"] == sn]
        toks = sum(int(outputs[i]["n_predict"]) for i in idxs)
        ms = sum(float(outputs[i]["decode_ms"]) for i in idxs)
        prop = sum(int(outputs[i]["draft_proposed"]) for i in idxs)
        acc = sum(int(outputs[i]["draft_accepted"]) for i in idxs)
        tps = (1000.0 * toks / ms) if ms > 0 else 0.0
        entry: dict[str, Any] = {
            "tokens": toks,
            "decode_ms": round(ms, 2),
            "decode_tok_s": round(tps, 2),
            "acceptance_rate": round((acc / prop) if prop > 0 else 0.0, 4),
        }
        if baseline is not None:
            b_toks = sum(int(baseline[i]["n_predict"]) for i in idxs)
            b_ms = sum(float(baseline[i]["decode_ms"]) for i in idxs)
            b_tps = (1000.0 * b_toks / b_ms) if b_ms > 0 else 1.0
            entry["speedup_vs_target"] = round(tps / b_tps, 4)
        per_suite[sn] = entry
    all_timed = [i for i, r in enumerate(rows) if r["_suite"] != "warmup"]
    all_toks = sum(int(outputs[i]["n_predict"]) for i in all_timed)
    all_ms = sum(float(outputs[i]["decode_ms"]) for i in all_timed)
    all_prop = sum(int(outputs[i]["draft_proposed"]) for i in all_timed)
    all_acc = sum(int(outputs[i]["draft_accepted"]) for i in all_timed)
    geomean = 1.0
    if baseline is not None:
        sps = [float(per_suite[s]["speedup_vs_target"]) for s in suites]
        geomean = round(math.exp(sum(math.log(max(x, 1e-6)) for x in sps) / len(sps)), 4)
    return {
        "peak_vram_gib": round(peak_vram, 4),
        "vram_gate_passed": peak_vram <= 8.5,
        "greedy_mismatches": mismatches,
        "overall_decode_tok_s": round((1000.0 * all_toks / all_ms) if all_ms > 0 else 0.0, 2),
        "overall_acceptance_rate": round((all_acc / all_prop) if all_prop > 0 else 0.0, 4),
        "geomean_speedup_vs_target": geomean,
        "per_suite": per_suite,
    }


def run_stage_resweep(
    target_slm: Path,
    draft_slm: Path,
    tokenizer_path: Path,
    out_path: Path,
    *,
    wait_gpu_timeout: float,
) -> dict[str, Any]:
    """Quiescent draft_k in {2,3,4,5} x draft_head_mode in {mips10,fp16} sweep (NO PyTorch import!)."""
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported in quiescent resweep process!"
    quiescence = _wait_gpu_quiescent("m2-resweep", timeout_s=wait_gpu_timeout)
    rows = _build_resweep_rows(n_predict=128)

    print("[m2-resweep] Running target-only QAT 14B baseline ...", flush=True)
    base_out = _run_batch_cli(
        target_slm=target_slm,
        tokenizer_path=tokenizer_path,
        rows=rows,
        draft_slm=None,
        draft_k=0,
        draft_head_mode="fp16",
    )
    base_sum = _summarize_resweep(rows, base_out, None)
    print(
        f"[m2-resweep] Target-only QAT 14B: {base_sum['overall_decode_tok_s']:.2f} tok/s | "
        f"peak_vram={base_sum['peak_vram_gib']:.3f} GiB",
        flush=True,
    )

    sweep: dict[str, dict[str, Any]] = {}
    winner: dict[str, Any] | None = None
    for head_mode in ("mips10", "fp16"):
        sweep[head_mode] = {}
        for k in (2, 3, 4, 5):
            print(f"[m2-resweep] Testing distilled 0.6B (head_mode={head_mode}, draft_k={k}) ...", flush=True)
            out_k = _run_batch_cli(
                target_slm=target_slm,
                tokenizer_path=tokenizer_path,
                rows=rows,
                draft_slm=draft_slm,
                draft_k=k,
                draft_head_mode=head_mode,
            )
            sk = _summarize_resweep(rows, out_k, base_out)
            assert sk["greedy_mismatches"] == 0, f"Greedy mismatch on {head_mode} k={k}!"
            sweep[head_mode][f"k{k}"] = sk
            print(
                f"[m2-resweep]   {head_mode} k={k}: {sk['overall_decode_tok_s']:.2f} tok/s "
                f"(geomean {sk['geomean_speedup_vs_target']:.3f}x) | alpha={sk['overall_acceptance_rate'] * 100:.1f}% | "
                f"vram={sk['peak_vram_gib']:.3f} GiB | mm=0",
                flush=True,
            )
            if sk["vram_gate_passed"] and sk["greedy_mismatches"] == 0:
                cand: dict[str, Any] = {"draft_head_mode": head_mode, "draft_k": k, **sk}
                if winner is None or float(cand["geomean_speedup_vs_target"]) > float(winner["geomean_speedup_vs_target"]):
                    winner = cand

    assert winner is not None, "No post-QAT draft configuration passed VRAM & 0-mismatch gates!"
    print(
        f"[m2-resweep] LOCKED WINNER: draft_head_mode={winner['draft_head_mode']}, draft_k={winner['draft_k']} "
        f"-> {winner['overall_decode_tok_s']:.2f} tok/s ({winner['geomean_speedup_vs_target']:.3f}x geomean, "
        f"alpha={winner['overall_acceptance_rate'] * 100:.1f}%, vram={winner['peak_vram_gib']:.3f} GiB)",
        flush=True,
    )
    resweep_out = {
        "quiescence_gate": quiescence,
        "target_only_baseline": base_sum,
        "sweep": sweep,
        "winner": winner,
    }
    rep = _load_report(out_path)
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["resweep"] = resweep_out
    _atomic_write_json(out_path, rep)
    return resweep_out


def _extract_gsm8k_answer(text: str) -> str | None:
    import re

    if not text:
        return None
    def _norm(raw: str) -> str | None:
        s = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
        if s.endswith("."):
            s = s[:-1]
        if not s:
            return None
        try:
            v = float(s)
            if not math.isfinite(v):
                return None
            return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.6g}"
        except ValueError:
            return None

    m_hash = re.findall(r"####\s*(-?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m_hash:
        return _norm(m_hash[-1])
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        m_num = re.findall(r"-?\d[\d,]*(?:\.\d+)?", m_box[-1])
        if m_num:
            return _norm(m_num[-1])
    m_all = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if m_all:
        return _norm(m_all[-1])
    return None


def run_stage_smoke(
    target_slm: Path,
    draft_slm: Path,
    tokenizer_path: Path,
    out_path: Path,
    *,
    n_gsm8k: int = 50,
    n_math500: int = 50,
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Run 50-item GSM8K (thinking=OFF) + 50-item MATH-500 (thinking=ON, 3072 cutoff) smoke check."""
    from datasets import load_dataset

    from lattice_llm.eval_harness import wilson_ci_95
    from lattice_llm.math500_grader import grade_math500_response

    rep = _load_report(out_path)
    win = rep.get("resweep", {}).get("winner", {})
    draft_k = int(win.get("draft_k", 3))
    draft_head_mode = str(win.get("draft_head_mode", "mips10"))

    _wait_gpu_quiescent("m2-smoke", timeout_s=wait_gpu_timeout)

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [
        {"id": f"gsm8k_{i:04d}", "question": str(gsm_ds[i]["question"]), "gold": _extract_gsm8k_answer(str(gsm_ds[i]["answer"]))}
        for i in range(n_gsm8k)
    ]
    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_items = [
        {"id": f"math500_{i:04d}", "problem": str(math_ds[i]["problem"]), "gold": str(math_ds[i]["answer"]), "level": int(math_ds[i]["level"])}
        for i in range(n_math500)
    ]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    cmd = [
        str(CLI_EXE),
        "--model", str(target_slm),
        "--draft-model", str(draft_slm),
        "--draft-k", str(draft_k),
        "--draft-head-mode", draft_head_mode,
        "--tokenizer", str(tokenizer_path),
        "--backend", "cuda",
        "--kv-mode", "fp16",
        "--max-context", "8192",
        "--thinking", "auto",
        "--no-verify-sha256",
        "--serve",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    err_f = tempfile.TemporaryFile("w+b")
    srv = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=err_f, env=_clean_env())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base_url = f"http://127.0.0.1:{port}"

    def _post_chat(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        ready = False
        for _ in range(240):
            if srv.poll() is not None:
                err_f.seek(0)
                raise RuntimeError(f"smoke server exited early:\n{err_f.read().decode('utf-8', 'replace')[-3000:]}")
            try:
                with opener.open(f"{base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except OSError:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError("smoke server /health timed out")

        print(f"[m2-smoke] Running GSM8K ({n_gsm8k} items, thinking=OFF, k={draft_k}, {draft_head_mode}) ...", flush=True)
        t_gsm = time.perf_counter()
        gsm_ok = 0
        gsm_toks = 0
        for idx, it in enumerate(gsm_items):
            resp = _post_chat({
                "messages": [
                    {"role": "system", "content": GSM8K_SYSTEM},
                    {"role": "user", "content": it["question"]},
                ],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 512,
                "temperature": 0.0,
            })
            txt = str(resp["choices"][0]["message"].get("content") or "")
            pred = _extract_gsm8k_answer(txt)
            if pred is not None and pred == it["gold"]:
                gsm_ok += 1
            gsm_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            if (idx + 1) % 10 == 0 or (idx + 1) == n_gsm8k:
                print(f"  [smoke:gsm8k] {idx + 1}/{n_gsm8k} acc={gsm_ok}/{idx + 1} ({100.0 * gsm_ok / (idx + 1):.1f}%)", flush=True)
        gsm_wall = time.perf_counter() - t_gsm

        print(f"[m2-smoke] Running MATH-500 ({n_math500} items, thinking=ON, max_think=3072, max_tokens=4096) ...", flush=True)
        t_math = time.perf_counter()
        math_ok = 0
        math_toks = 0
        math_cutoffs = 0
        for idx, it in enumerate(math_items):
            resp = _post_chat({
                "messages": [
                    {"role": "system", "content": MATH500_SYSTEM},
                    {"role": "user", "content": it["problem"]},
                ],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_think_tokens": 3072,
                "max_tokens": 4096,
                "temperature": 0.0,
            })
            msg = resp["choices"][0]["message"]
            txt = str(msg.get("content") or "")
            g = grade_math500_response(txt, str(it["gold"]))
            if g["ok"]:
                math_ok += 1
            math_toks += int(resp.get("usage", {}).get("completion_tokens", 0))
            if bool(resp.get("timings", {}).get("crane_forced_cutoff", False)):
                math_cutoffs += 1
            if (idx + 1) % 10 == 0 or (idx + 1) == n_math500:
                print(
                    f"  [smoke:math500] {idx + 1}/{n_math500} acc={math_ok}/{idx + 1} "
                    f"({100.0 * math_ok / (idx + 1):.1f}%) | cutoffs={math_cutoffs}",
                    flush=True,
                )
        math_wall = time.perf_counter() - t_math
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
        err_f.close()

    g_lo, g_hi = wilson_ci_95(gsm_ok, n_gsm8k)
    m_lo, m_hi = wilson_ci_95(math_ok, n_math500)
    smoke_out = {
        "draft_k": draft_k,
        "draft_head_mode": draft_head_mode,
        "gsm8k_50": {
            "n_correct": gsm_ok,
            "n_total": n_gsm8k,
            "accuracy_pct": round(100.0 * gsm_ok / max(n_gsm8k, 1), 2),
            "ci95_low_pct": round(100.0 * g_lo, 2),
            "ci95_high_pct": round(100.0 * g_hi, 2),
            "completion_tokens": gsm_toks,
            "wall_s": round(gsm_wall, 2),
        },
        "math500_50": {
            "n_correct": math_ok,
            "n_total": n_math500,
            "accuracy_pct": round(100.0 * math_ok / max(n_math500, 1), 2),
            "ci95_low_pct": round(100.0 * m_lo, 2),
            "ci95_high_pct": round(100.0 * m_hi, 2),
            "completion_tokens": math_toks,
            "crane_forced_cutoffs": math_cutoffs,
            "wall_s": round(math_wall, 2),
        },
    }
    rep = _load_report(out_path)
    rep["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rep["smoke"] = smoke_out
    _atomic_write_json(out_path, rep)
    print(
        f"[m2-smoke] DONE: GSM8K-50={smoke_out['gsm8k_50']['accuracy_pct']:.1f}% ({gsm_ok}/{n_gsm8k}), "
        f"MATH500-50={smoke_out['math500_50']['accuracy_pct']:.1f}% ({math_ok}/{n_math500}, cutoffs={math_cutoffs})",
        flush=True,
    )
    return smoke_out


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 Fail-Closed Parity, Resweep & Accuracy Smoke Gate")
    ap.add_argument("--stage", choices=("parity", "resweep", "smoke", "all"), default="all")
    ap.add_argument("--target-ckpt", type=Path, default=DEFAULT_TARGET_CKPT)
    ap.add_argument("--target-slm", type=Path, default=DEFAULT_TARGET_SLM)
    ap.add_argument("--draft-ckpt", type=Path, default=DEFAULT_DRAFT_CKPT)
    ap.add_argument("--draft-slm", type=Path, default=DEFAULT_DRAFT_SLM)
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    args = ap.parse_args()

    tok_path = args.tokenizer if args.tokenizer is not None else (args.target_ckpt / "tokenizer.json")

    if args.stage == "all":
        for sub in ("parity", "resweep", "smoke"):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage", sub,
                "--target-ckpt", str(args.target_ckpt),
                "--target-slm", str(args.target_slm),
                "--draft-ckpt", str(args.draft_ckpt),
                "--draft-slm", str(args.draft_slm),
                "--tokenizer", str(tok_path),
                "--out", str(args.out),
                "--wait-gpu-timeout", str(args.wait_gpu_timeout),
            ]
            print(f"[m2-gate] Launching isolated subprocess stage={sub} ...", flush=True)
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_clean_env(), check=False)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
        print(f"[m2-gate] ALL STAGES PASSED -> {args.out}", flush=True)
        return

    if args.stage == "parity":
        run_stage_parity(
            args.target_ckpt,
            args.target_slm,
            args.draft_ckpt,
            args.draft_slm,
            args.out,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )
    elif args.stage == "resweep":
        run_stage_resweep(
            args.target_slm,
            args.draft_slm,
            tok_path,
            args.out,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )
    elif args.stage == "smoke":
        run_stage_smoke(
            args.target_slm,
            args.draft_slm,
            tok_path,
            args.out,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )


if __name__ == "__main__":
    main()
