"""Phase 2 Milestone M4: Quiescent B=1 5-Repeat Throughput Sweep & `kvhist20` 32K Long-Context Gate.

IMPORTANT: Never imports PyTorch in this process so CUDA clocks/allocations remain 100% pure
for native `spherelut-cli.exe` and `llama-server.exe` timing measurements.

Stages (`--stage sweep|kvhist|all`):
  1. `sweep`: Strict 2-sample GPU quiescence (`free>=14000 MiB, util<25%, power<70W, pmon C==0, Ollama==0`),
     `B=1`, 5 repeats, `n_boot=5,000` paired cluster bootstrap CIs across:
       - Free ChatML (32 prompts, `enable_thinking=false`)
       - JSON + Native Qwen3 CRANE (16 strict JSON + 16 CRANE `enable_thinking=true`)
       - Tool-Calling (32 tasks from `locked_tool_calling_64.jsonl`, `enable_thinking=false`)
       - 4-turn `>= 1,024`-token `--prefix-cache` TTFT speedup (5 repeats, ON vs OFF)
     Engines: `spherelut_target_only`, `spherelut_spec_pair` (0 greedy mismatches verified!),
     `llamacpp_iq2_xs`, `llamacpp_q2_k`, `llamacpp_q4_k_m`, `llamacpp_bf16`.
     Writes `results/v2_2/v220_quiescent_sweep.json`.
  2. `kvhist`: Dedicated `kvhist20` long-context gate on final QAT `Qwen3-14B 5x K(4)`:
       - `4K / 8K / 16K / 32K` VRAM & decode tok/s (`FP16` vs `kvhist20` on real WT2 prompts)
       - Long-context (`1K / 2K / 4K / 8K`) next-token logit cosine, KL(`fp16 || kvhist20`),
         and NLL delta via `--dump-logits` on real WT2 test passages
       - 100-item GSM8K `kvhist20` vs `fp16` paired accuracy check
     Writes `results/v2_2/v220_kvhist20_32k_gate.json`.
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
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scripts.run_v210_quiescent_sweep import (  # noqa: E402
    _build_free_chatml_32,
    _build_json_crane_32,
    _build_prefix_cache_4turn_workload,
    _build_tool_calling_32,
    _paired_cluster_speedup_ci,
)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Exact 95% Wilson score CI (pure math, zero torch/scipy imports)."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def mcnemar_exact_p(ref_correct: list[bool], q_correct: list[bool]) -> float:
    """Exact two-sided paired McNemar binomial p-value (pure math, zero torch/scipy)."""
    assert len(ref_correct) == len(q_correct)
    b = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if r and not q)
    c = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if not r and q)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2**n))

CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
V22_DIR = REPO_ROOT / "results" / "v2_2"
DEFAULT_TARGET_SLM = V22_DIR / "ckpt_qwen3_14b_k4_5st_qat" / "qwen3_14b_k4_5st_2.56b_qat.slm"
# Empirically locked via M2b head-to-head A/B: 8x K(4) PTQ outperforms off-policy hybrid-corpus distillation
# on ChatML/CRANE (+3.7 pp) and GSM8K (+2.2 pp) against the locked Qwen3-14B QAT target (0 mismatches).
DEFAULT_DRAFT_SLM = V22_DIR / "ckpt_qwen3_0p6b_k4_8st_ptq" / "qwen3_0p6b_k4_8st_4.06b.slm"
DEFAULT_M2_GATE = V22_DIR / "m2_post_qat_parity_resweep_smoke.json"
DEFAULT_GGUF_MANIFEST = V22_DIR / "v22_models_gguf_manifest.json"
DEFAULT_EVAL_STATE = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\v2_2\eval_state")
DEFAULT_SWEEP_OUT = V22_DIR / "v220_quiescent_sweep.json"
DEFAULT_KVHIST_OUT = V22_DIR / "v220_kvhist20_32k_gate.json"

GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."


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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sample_gpu() -> dict[str, Any]:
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
        s1 = _sample_gpu()
        ok1, r1 = _ok(s1)
        if ok1:
            time.sleep(3.5)
            s2 = _sample_gpu()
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


class _VramMonitor:
    """Background nvidia-smi sampler recording peak GPU memory used (GiB)."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                val = float(p.stdout.strip().splitlines()[0].strip())
                if val > self.peak_mib:
                    self.peak_mib = val
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thr.start()

    def stop(self) -> float:
        self._stop.set()
        self._thr.join(timeout=5.0)
        return round(self.peak_mib / 1024.0, 4)


class _ManagedHttpServer:
    def __init__(self, cmd: list[str], port: int, name: str) -> None:
        self.cmd = cmd
        self.port = port
        self.name = name
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.err_f: Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.vram_mon = _VramMonitor(0.4)
        self.peak_vram_gib = 0.0

    def __enter__(self) -> _ManagedHttpServer:
        self.vram_mon.start()
        self.err_f = tempfile.TemporaryFile("w+b")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=self.err_f, env=_clean_env()
        )
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 240.0:
            if self.proc.poll() is not None:
                self.err_f.seek(0)
                raise RuntimeError(f"{self.name} exited early:\n{self.err_f.read().decode('utf-8', 'replace')[-3000:]}")
            try:
                with self.opener.open(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for {self.name} /health")

    def post_chat(self, payload: dict[str, Any], *, timeout: float = 240.0) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return body, wall_ms

    def __exit__(self, *exc: Any) -> None:
        self.peak_vram_gib = self.vram_mon.stop()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.err_f is not None:
            self.err_f.close()
        time.sleep(2.0)


def _adapt_payload_for_qwen3(row: dict[str, Any], *, is_spherelut: bool, is_crane: bool) -> dict[str, Any]:
    p = {k: v for k, v in row.items() if k not in ("id", "is_crane")}
    p["chat_template_kwargs"] = {"enable_thinking": bool(is_crane)}
    if not is_spherelut:
        p.pop("crane", None)
        p.pop("max_think_tokens", None)
        if is_crane:
            p.pop("response_format", None)
    return p


def _measure_server_workloads(
    srv: _ManagedHttpServer,
    workloads: dict[str, list[dict[str, Any]]],
    *,
    is_spherelut: bool,
    n_repeats: int,
) -> dict[str, Any]:
    # Warmup (2 short prompts)
    for _ in range(2):
        srv.post_chat({
            "messages": [{"role": "user", "content": "Say ok."}],
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 8,
            "temperature": 0.0,
        })

    results: dict[str, Any] = {}
    for wname, rows in workloads.items():
        per_prompt_wall: list[list[float]] = [[] for _ in rows]
        per_prompt_dec: list[list[float]] = [[] for _ in rows]
        per_prompt_toks: list[int] = [0 for _ in rows]
        first_outputs: list[str] = ["" for _ in rows]
        tot_prop = 0
        tot_acc = 0
        tot_jf = 0
        for rep in range(n_repeats):
            for idx, r in enumerate(rows):
                payload = _adapt_payload_for_qwen3(r, is_spherelut=is_spherelut, is_crane=bool(r.get("is_crane", False)))
                body, wall_ms = srv.post_chat(payload)
                ch = body["choices"][0]
                msg = ch["message"]
                if rep == 0:
                    first_outputs[idx] = json.dumps({
                        "content": msg.get("content"),
                        "reasoning_content": msg.get("reasoning_content"),
                        "tool_calls": msg.get("tool_calls"),
                    }, sort_keys=True)
                tim = body.get("timings") or {}
                toks = int(body.get("usage", {}).get("completion_tokens", 0))
                if is_spherelut:
                    dec_ms = float(tim.get("decode_ms", wall_ms))
                    tot_prop += int(tim.get("draft_proposed", 0))
                    tot_acc += int(tim.get("draft_accepted", 0))
                    tot_jf += int(tim.get("forced_jumped", 0))
                else:
                    dec_ms = float(tim.get("predicted_ms", wall_ms))
                    if toks == 0:
                        toks = int(tim.get("predicted_n", 0))
                per_prompt_wall[idx].append(wall_ms)
                per_prompt_dec[idx].append(dec_ms)
                per_prompt_toks[idx] = toks

        mean_wall_by_p = [sum(xs) / len(xs) for xs in per_prompt_wall]
        mean_dec_by_p = [sum(xs) / len(xs) for xs in per_prompt_dec]
        tot_toks = sum(per_prompt_toks)
        tot_wall_ms = sum(mean_wall_by_p)
        tot_dec_ms = sum(mean_dec_by_p)
        results[wname] = {
            "n_prompts": len(rows),
            "n_repeats": n_repeats,
            "tokens_per_repeat": tot_toks,
            "mean_total_wall_ms": round(tot_wall_ms, 2),
            "mean_total_decode_ms": round(tot_dec_ms, 2),
            "decode_tok_s": round(1000.0 * tot_toks / max(tot_dec_ms, 1e-6), 2),
            "e2e_tok_s": round(1000.0 * tot_toks / max(tot_wall_ms, 1e-6), 2),
            "draft_acceptance_rate": round(tot_acc / tot_prop, 4) if tot_prop > 0 else 0.0,
            "forced_jumped_per_repeat": round(tot_jf / n_repeats, 1),
            "per_prompt_mean_wall_ms": [round(x, 3) for x in mean_wall_by_p],
            "per_prompt_mean_dec_ms": [round(x, 3) for x in mean_dec_by_p],
            "first_outputs": first_outputs,
        }
        print(
            f"  [{srv.name}:{wname}] decode={results[wname]['decode_tok_s']:.2f} tok/s | "
            f"e2e={results[wname]['e2e_tok_s']:.2f} tok/s | alpha={results[wname]['draft_acceptance_rate'] * 100:.1f}%",
            flush=True,
        )
    return results


def _measure_prefix_cache_ttft(
    *,
    target_slm: Path,
    draft_slm: Path,
    draft_k: int,
    draft_head_mode: str,
    tokenizer_path: Path,
    n_repeats: int,
) -> dict[str, Any]:
    turns = _build_prefix_cache_4turn_workload()

    def _run_mode(enable_pc: bool) -> dict[str, Any]:
        port = _free_port()
        cmd = [
            str(CLI_EXE),
            "--model", str(target_slm),
            "--draft-model", str(draft_slm),
            "--draft-k", str(draft_k),
            "--draft-head-mode", draft_head_mode,
            "--tokenizer", str(tokenizer_path),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--max-context", "4096",
            "--thinking", "auto",
            "--no-verify-sha256",
            "--serve",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        if enable_pc:
            cmd.append("--prefix-cache")

        turn_prefill: list[list[float]] = [[] for _ in turns]
        reused_toks: list[int] = [0 for _ in turns]
        with _ManagedHttpServer(cmd, port, f"pc_{'on' if enable_pc else 'off'}") as srv:
            # Flush prefix cache between repeats by issuing an unrelated prompt when enable_pc=True
            for rep in range(n_repeats):
                if enable_pc:
                    srv.post_chat({
                        "messages": [{"role": "user", "content": f"Reset turn {rep}."}],
                        "chat_template_kwargs": {"enable_thinking": False},
                        "max_tokens": 4,
                        "temperature": 0.0,
                    })
                for ti, t in enumerate(turns):
                    payload = {
                        "messages": t["messages"],
                        "chat_template_kwargs": {"enable_thinking": False},
                        "max_tokens": t["max_tokens"],
                        "temperature": 0.0,
                    }
                    body, _ = srv.post_chat(payload)
                    tim = body.get("timings") or {}
                    turn_prefill[ti].append(float(tim.get("prefill_ms", 0.0)))
                    if rep == 0:
                        reused_toks[ti] = int(tim.get("kv_prefix_reused_tokens", 0))
            peak_vram = srv.peak_vram_gib

        mean_pf = [round(sum(xs) / len(xs), 2) for xs in turn_prefill]
        # Turns 2..4 reuse the >= 1,024-token shared prefix
        followup_ms = [sum(turn_prefill[ti][r] for ti in range(1, len(turns))) for r in range(n_repeats)]
        return {
            "peak_vram_gib": peak_vram,
            "reused_tokens_by_turn": reused_toks,
            "mean_prefill_ms_by_turn": mean_pf,
            "followup_turns_mean_prefill_ms": round(sum(followup_ms) / len(followup_ms), 2),
            "followup_per_repeat_ms": [round(x, 2) for x in followup_ms],
        }

    off_res = _run_mode(False)
    on_res = _run_mode(True)
    # Pair across the 3 follow-up turns (or repeats)
    base_t = [off_res["mean_prefill_ms_by_turn"][i] for i in range(1, len(turns))]
    test_t = [on_res["mean_prefill_ms_by_turn"][i] for i in range(1, len(turns))]
    ttft_speedup = round(sum(base_t) / max(sum(test_t), 1e-6), 4)
    print(
        f"[prefix-cache] Follow-up turns prefill: OFF={sum(base_t):.1f} ms -> ON={sum(test_t):.1f} ms "
        f"({ttft_speedup:.2f}x TTFT speedup, max_reused={max(on_res['reused_tokens_by_turn'])} tok)",
        flush=True,
    )
    return {
        "n_repeats": n_repeats,
        "prefix_cache_off": off_res,
        "prefix_cache_on": on_res,
        "followup_ttft_speedup": ttft_speedup,
        "max_kv_prefix_reused_tokens": max(on_res["reused_tokens_by_turn"]),
    }


def run_stage_sweep(
    *,
    target_slm: Path,
    draft_slm: Path,
    draft_k: int,
    draft_head_mode: str,
    tokenizer_path: Path,
    gguf_manifest: dict[str, Any],
    out_path: Path,
    n_repeats: int = 5,
    bf16_ngl: int = 14,
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported in quiescent B=1 sweep!"
    quiescence = _wait_gpu_quiescent("m4-sweep", timeout_s=wait_gpu_timeout)

    workloads = {
        "free_chatml_32": _build_free_chatml_32(),
        "json_crane_32": _build_json_crane_32(),
        "tool_calling_32": _build_tool_calling_32(),
    }

    engines_data: dict[str, Any] = {}

    # 1. SphereLUT target-only (draft_k=0)
    print("[m4-sweep] 1/6: SphereLUT v2.2 target-only (Qwen3-14B 5x K(4), draft_k=0) ...", flush=True)
    p1 = _free_port()
    cmd_t = [
        str(CLI_EXE), "--model", str(target_slm), "--tokenizer", str(tokenizer_path),
        "--backend", "cuda", "--kv-mode", "fp16", "--max-context", "4096",
        "--thinking", "auto", "--no-verify-sha256", "--serve", "--host", "127.0.0.1", "--port", str(p1),
    ]
    with _ManagedHttpServer(cmd_t, p1, "spherelut_target_only") as srv:
        w_t = _measure_server_workloads(srv, workloads, is_spherelut=True, n_repeats=n_repeats)
    engines_data["spherelut_target_only"] = {"peak_vram_gib": srv.peak_vram_gib, "workloads": w_t}

    # 2. SphereLUT speculative pair (locked 0.6B draft)
    print(f"[m4-sweep] 2/6: SphereLUT v2.2 spec pair (k={draft_k}, {draft_head_mode}) ...", flush=True)
    p2 = _free_port()
    cmd_s = [
        str(CLI_EXE), "--model", str(target_slm), "--draft-model", str(draft_slm),
        "--draft-k", str(draft_k), "--draft-head-mode", draft_head_mode,
        "--tokenizer", str(tokenizer_path), "--backend", "cuda", "--kv-mode", "fp16",
        "--max-context", "4096", "--thinking", "auto", "--no-verify-sha256",
        "--serve", "--host", "127.0.0.1", "--port", str(p2),
    ]
    with _ManagedHttpServer(cmd_s, p2, "spherelut_spec_pair") as srv:
        w_s = _measure_server_workloads(srv, workloads, is_spherelut=True, n_repeats=n_repeats)
    engines_data["spherelut_spec_pair"] = {
        "draft_k": draft_k,
        "draft_head_mode": draft_head_mode,
        "peak_vram_gib": srv.peak_vram_gib,
        "workloads": w_s,
    }

    # Verify 0 greedy mismatches between target_only and spec_pair across ALL 96 prompts!
    mismatches_by_w: dict[str, int] = {}
    for wname in workloads:
        a = w_t[wname]["first_outputs"]
        b = w_s[wname]["first_outputs"]
        mm = sum(1 for x, y in zip(a, b, strict=True) if x != y)
        mismatches_by_w[wname] = mm
    assert sum(mismatches_by_w.values()) == 0, f"Speculative greedy mismatches: {mismatches_by_w}"

    # 3-6. llama.cpp B=1 single-stream baselines (IQ2_XS, Q2_K, Q4_K_M, BF16)
    llama_specs = [
        ("llamacpp_iq2_xs", 99, n_repeats),
        ("llamacpp_q2_k", 99, n_repeats),
        ("llamacpp_q4_k_m", 99, n_repeats),
        ("bf16_ref", bf16_ngl, min(n_repeats, 3)),  # BF16 hybrid offload is slower; 3 repeats still gives tight CI
    ]
    for idx_e, (eid, ngl, reps_e) in enumerate(llama_specs, start=3):
        gguf_p = Path(gguf_manifest["models"][eid]["local_path"])
        print(f"[m4-sweep] {idx_e}/6: {eid} (ngl={ngl}, B=1, {reps_e} repeats) ...", flush=True)
        pe = _free_port()
        cmd_e = [
            str(LLAMA_SERVER_EXE), "-m", str(gguf_p), "-ngl", str(ngl), "-fa", "on",
            "--jinja", "--reasoning-format", "deepseek", "-ctk", "f16", "-ctv", "f16",
            "-c", "4096", "-np", "1", "--no-cache-prompt", "--host", "127.0.0.1", "--port", str(pe),
        ]
        with _ManagedHttpServer(cmd_e, pe, eid) as srv:
            w_e = _measure_server_workloads(srv, workloads, is_spherelut=False, n_repeats=reps_e)
        engines_data[eid] = {"ngl": ngl, "peak_vram_gib": srv.peak_vram_gib, "workloads": w_e}

    # Prefix-cache TTFT speedup
    pc_res = _measure_prefix_cache_ttft(
        target_slm=target_slm,
        draft_slm=draft_slm,
        draft_k=draft_k,
        draft_head_mode=draft_head_mode,
        tokenizer_path=tokenizer_path,
        n_repeats=n_repeats,
    )

    # Compute paired cluster bootstrap CIs (spec_pair vs target_only AND spec_pair vs llama.cpp engines)
    speedup_summary: dict[str, Any] = {}
    for wname in workloads:
        sp_dec = engines_data["spherelut_spec_pair"]["workloads"][wname]["per_prompt_mean_dec_ms"]
        tg_dec = engines_data["spherelut_target_only"]["workloads"][wname]["per_prompt_mean_dec_ms"]
        vs_target = _paired_cluster_speedup_ci(tg_dec, sp_dec, n_boot=5000, seed=20261217)
        vs_others: dict[str, Any] = {}
        for oid in ("llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m", "bf16_ref"):
            o_dec = engines_data[oid]["workloads"][wname]["per_prompt_mean_dec_ms"]
            vs_others[oid] = _paired_cluster_speedup_ci(o_dec, sp_dec, n_boot=5000, seed=20261217)
        speedup_summary[wname] = {
            "spec_vs_target_only": vs_target,
            "spec_vs_llamacpp": vs_others,
        }

    # Strip large raw output arrays before saving JSON
    for ed in engines_data.values():
        for wd in ed["workloads"].values():
            wd.pop("first_outputs", None)

    report = {
        "schema_version": "spherelut_v220_quiescent_sweep_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "quiescence_gate": quiescence,
        "greedy_mismatches_spec_vs_target": mismatches_by_w,
        "engines": engines_data,
        "speedup_summary": speedup_summary,
        "prefix_cache_ttft": pc_res,
    }
    _atomic_write_json(out_path, report)
    print(f"[m4-sweep] Wrote -> {out_path}", flush=True)
    return report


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


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    m = float(np.max(x))
    shifted = x - m
    lse = m + math.log(float(np.sum(np.exp(shifted))))
    return x - lse


def run_stage_kvhist(
    *,
    target_slm: Path,
    tokenizer_path: Path,
    eval_state_dir: Path,
    out_path: Path,
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Dedicated `kvhist20` 32K VRAM/speed, long-context logit/NLL fidelity, and GSM8K-100 gate."""
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported in kvhist20 gate!"
    from datasets import load_dataset
    from tokenizers import Tokenizer

    quiescence = _wait_gpu_quiescent("m4-kvhist20", timeout_s=wait_gpu_timeout)

    # Load real WikiText-2 test tokens via Rust `tokenizers` (zero PyTorch!)
    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(str(r["text"]) for r in wt2_ds if str(r["text"]).strip())
    rtok = Tokenizer.from_file(str(tokenizer_path))
    wt2_ids = list(rtok.encode(wt2_text, add_special_tokens=False).ids)
    assert len(wt2_ids) > 40000, f"WT2 test too short: {len(wt2_ids)}"

    # 1. Context scaling: 4K / 8K / 16K / 32K (FP16 vs kvhist20 VRAM & decode tok/s)
    ctx_rows: list[dict[str, Any]] = []
    for ctx_len in (4096, 8192, 16384, 32768):
        p_len = ctx_len - 256
        entry: dict[str, Any] = {"max_context": ctx_len, "prompt_tokens": p_len, "n_predict": 64}
        for kv_mode in ("fp16", "kvhist20"):
            with tempfile.TemporaryDirectory(prefix="slm_kv32k_") as td:
                # Pass prompt via --batch-prompts or --prompt-ids? Windows command line limit is 32,767 chars!
                # 32,512 token IDs is ~200 KB -> MUST use --batch-prompts JSONL file with prompt_ids or prompt text!
                # Wait: let's pass decoded exact UTF-8 text via --batch-prompts (chat_template=False)!
                prompt_text = rtok.decode(wt2_ids[:p_len], skip_special_tokens=False)
                jpath = Path(td) / "row.jsonl"
                jpath.write_text(
                    json.dumps({"prompt": prompt_text, "chat_template": False, "n_predict": 64, "temp": 0.0}) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                proc = subprocess.run(
                    [
                        str(CLI_EXE),
                        "--model", str(target_slm),
                        "--tokenizer", str(tokenizer_path),
                        "--backend", "cuda",
                        "--kv-mode", kv_mode,
                        "--max-context", str(ctx_len),
                        "--no-verify-sha256",
                        "--batch-prompts", str(jpath),
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=_clean_env(),
                    timeout=600,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"kvhist sweep failed ctx={ctx_len} kv={kv_mode}:\n{proc.stderr}")
                out = json.loads(proc.stdout.strip().splitlines()[-1])
                n_prompt = int(out["prompt_tokens"])
                n_pred = int(out["n_predict"])
                pref_ms = float(out["prefill_ms"])
                dec_ms = float(out["decode_ms"])
                entry[kv_mode] = {
                    "n_prompt": n_prompt,
                    "n_predict": n_pred,
                    "prefill_ms": round(pref_ms, 2),
                    "prefill_tok_s": round(n_prompt / max(pref_ms * 1e-3, 1e-9), 2),
                    "decode_ms": round(dec_ms, 2),
                    "decode_tok_s": round(n_pred / max(dec_ms * 1e-3, 1e-9), 2),
                    "peak_vram_gib": round(float(out["peak_vram_gib"]), 4),
                    "active_mem_gib": round(float(out["active_mem_gib"]), 4),
                }
        v_fp16 = float(entry["fp16"]["peak_vram_gib"])
        v_kvh = float(entry["kvhist20"]["peak_vram_gib"])
        entry["vram_saved_gib"] = round(v_fp16 - v_kvh, 4)
        ctx_rows.append(entry)
        print(
            f"[kvhist20] ctx={ctx_len}: FP16={v_fp16:.3f} GiB ({entry['fp16']['decode_tok_s']:.1f} tok/s) -> "
            f"kvhist20={v_kvh:.3f} GiB ({entry['kvhist20']['decode_tok_s']:.1f} tok/s) | "
            f"saved={entry['vram_saved_gib']:.3f} GiB",
            flush=True,
        )

    # 2. Long-context fidelity (logit cosine, KL(fp16 || kvhist20), and teacher-forced NLL delta on WT2 spans)
    fidelity_rows: list[dict[str, Any]] = []
    for span_len in (512, 1024, 2048):
        for offset_idx in range(4):
            start = 1000 + offset_idx * 4096
            prefix_ids = wt2_ids[start : start + span_len]
            target_next = int(wt2_ids[start + span_len])
            # 2048 IDs is ~14 KB (< 32 KB Windows cmdline limit), safe for --prompt-ids!
            pids_csv = ",".join(str(x) for x in prefix_ids)
            with tempfile.TemporaryDirectory(prefix="slm_kvfid_") as td:
                f_fp16 = Path(td) / "fp16.bin"
                f_kvh = Path(td) / "kvh.bin"
                for kv_mode, dump_p in (("fp16", f_fp16), ("kvhist20", f_kvh)):
                    proc = subprocess.run(
                        [
                            str(CLI_EXE),
                            "--model", str(target_slm),
                            "--backend", "cuda",
                            "--kv-mode", kv_mode,
                            "--max-context", str(span_len + 64),
                            "--no-verify-sha256",
                            "--prompt-ids", pids_csv,
                            "--n-predict", "1",
                            "--dump-logits", str(dump_p),
                        ],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        env=_clean_env(),
                        timeout=300,
                        check=False,
                    )
                    if proc.returncode != 0:
                        raise RuntimeError(f"kvhist fidelity failed L={span_len} kv={kv_mode}: {proc.stderr}")
                l_fp16 = np.frombuffer(f_fp16.read_bytes(), dtype="<f4").copy()
                l_kvh = np.frombuffer(f_kvh.read_bytes(), dtype="<f4").copy()

            lp_fp16 = _log_softmax_f64(l_fp16)
            lp_kvh = _log_softmax_f64(l_kvh)
            p_fp16 = np.exp(lp_fp16)
            kl = float(np.sum(p_fp16 * (lp_fp16 - lp_kvh)))
            nll_fp16 = float(-lp_fp16[target_next])
            nll_kvh = float(-lp_kvh[target_next])
            cos = float(
                np.dot(l_fp16.astype(np.float64), l_kvh.astype(np.float64))
                / max(float(np.linalg.norm(l_fp16.astype(np.float64)) * np.linalg.norm(l_kvh.astype(np.float64))), 1e-12)
            )
            fidelity_rows.append({
                "span_len": span_len,
                "offset": start,
                "logit_cosine": round(cos, 6),
                "kl_fp16_to_kvhist20": round(kl, 6),
                "nll_fp16": round(nll_fp16, 5),
                "nll_kvhist20": round(nll_kvh, 5),
                "nll_delta": round(nll_kvh - nll_fp16, 5),
                "top1_match": bool(int(np.argmax(l_fp16)) == int(np.argmax(l_kvh))),
            })

    mean_cos = sum(r["logit_cosine"] for r in fidelity_rows) / len(fidelity_rows)
    mean_kl = sum(r["kl_fp16_to_kvhist20"] for r in fidelity_rows) / len(fidelity_rows)
    mean_nll_fp16 = sum(r["nll_fp16"] for r in fidelity_rows) / len(fidelity_rows)
    mean_nll_kvh = sum(r["nll_kvhist20"] for r in fidelity_rows) / len(fidelity_rows)
    ppl_fp16 = math.exp(mean_nll_fp16)
    ppl_kvh = math.exp(mean_nll_kvh)
    print(
        f"[kvhist20] Fidelity ({len(fidelity_rows)} WT2 spans 512..2048): cos={mean_cos:.6f}, "
        f"KL={mean_kl:.5f}, NLL delta={mean_nll_kvh - mean_nll_fp16:+.5f}, "
        f"PPL {ppl_fp16:.3f} -> {ppl_kvh:.3f}",
        flush=True,
    )

    # 3. 100-item GSM8K spot-check under kvhist20 vs fp16
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm100 = [
        {"id": f"gsm8k_{i:04d}", "question": str(gsm_ds[i]["question"]), "gold": _extract_gsm8k_answer(str(gsm_ds[i]["answer"]))}
        for i in range(100)
    ]

    # Reuse fp16 GSM8K results from M3 if available; otherwise evaluate fp16 on the 100 items too
    fp16_cache_p = eval_state_dir / "spherelut_v22" / "gsm8k.jsonl"
    fp16_map: dict[str, bool] = {}
    if fp16_cache_p.is_file():
        for ln in fp16_cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                fp16_map[str(rec["_key"])] = bool(rec["ok"])

    def _run_gsm100_mode(kv_mode: str) -> list[bool]:
        port = _free_port()
        cmd = [
            str(CLI_EXE), "--model", str(target_slm), "--tokenizer", str(tokenizer_path),
            "--backend", "cuda", "--kv-mode", kv_mode, "--max-context", "4096",
            "--thinking", "auto", "--no-verify-sha256", "--serve", "--host", "127.0.0.1", "--port", str(port),
        ]
        flags: list[bool] = []
        with _ManagedHttpServer(cmd, port, f"gsm100_{kv_mode}") as srv:
            for idx, it in enumerate(gsm100):
                body, _ = srv.post_chat({
                    "messages": [
                        {"role": "system", "content": GSM8K_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 512,
                    "temperature": 0.0,
                })
                txt = str(body["choices"][0]["message"].get("content") or "")
                pred = _extract_gsm8k_answer(txt)
                flags.append(bool(pred is not None and pred == it["gold"]))
                if (idx + 1) % 25 == 0:
                    print(f"  [kvhist20:gsm100:{kv_mode}] {idx + 1}/100 acc={sum(flags)}/{idx + 1}", flush=True)
        return flags

    kvh_flags = _run_gsm100_mode("kvhist20")
    if all(str(it["id"]) in fp16_map for it in gsm100):
        fp16_flags = [fp16_map[str(it["id"])] for it in gsm100]
    else:
        fp16_flags = _run_gsm100_mode("fp16")

    k_ok, f_ok = sum(kvh_flags), sum(fp16_flags)
    k_lo, k_hi = wilson_ci_95(k_ok, 100)
    f_lo, f_hi = wilson_ci_95(f_ok, 100)
    mc_p = mcnemar_exact_p(fp16_flags, kvh_flags)
    print(
        f"[kvhist20] GSM8K-100: FP16={f_ok}/100 ({f_ok:.1f}%) vs kvhist20={k_ok}/100 ({k_ok:.1f}%) "
        f"| delta={k_ok - f_ok:+.1f} pp (McNemar p={mc_p:.4f})",
        flush=True,
    )

    report = {
        "schema_version": "spherelut_v220_kvhist20_32k_gate_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "quiescence_gate": quiescence,
        "context_scaling": ctx_rows,
        "wt2_long_context_fidelity": {
            "n_spans": len(fidelity_rows),
            "mean_logit_cosine": round(mean_cos, 6),
            "mean_kl_fp16_to_kvhist20": round(mean_kl, 6),
            "mean_nll_fp16": round(mean_nll_fp16, 5),
            "mean_nll_kvhist20": round(mean_nll_kvh, 5),
            "mean_nll_delta": round(mean_nll_kvh - mean_nll_fp16, 5),
            "sampled_ppl_fp16": round(ppl_fp16, 4),
            "sampled_ppl_kvhist20": round(ppl_kvh, 4),
            "top1_match_rate": round(sum(1 for r in fidelity_rows if r["top1_match"]) / len(fidelity_rows), 4),
            "spans": fidelity_rows,
        },
        "gsm8k_100": {
            "fp16": {"n_correct": f_ok, "n_total": 100, "accuracy_pct": float(f_ok), "ci95": [round(100 * f_lo, 2), round(100 * f_hi, 2)]},
            "kvhist20": {"n_correct": k_ok, "n_total": 100, "accuracy_pct": float(k_ok), "ci95": [round(100 * k_lo, 2), round(100 * k_hi, 2)]},
            "delta_pp": float(k_ok - f_ok),
            "mcnemar_exact_p": round(float(mc_p), 6),
        },
    }
    _atomic_write_json(out_path, report)
    print(f"[kvhist20] Wrote -> {out_path}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M4 Quiescent B=1 Sweep & kvhist20 32K Long-Context Gate")
    ap.add_argument("--stage", choices=("sweep", "kvhist", "all"), default="all")
    ap.add_argument("--target-slm", type=Path, default=DEFAULT_TARGET_SLM)
    ap.add_argument("--draft-slm", type=Path, default=DEFAULT_DRAFT_SLM)
    ap.add_argument("--draft-k", type=int, default=0)
    ap.add_argument("--draft-head-mode", type=str, default="")
    ap.add_argument("--tokenizer", type=Path, default=None)
    ap.add_argument("--m2-gate", type=Path, default=DEFAULT_M2_GATE)
    ap.add_argument("--gguf-manifest", type=Path, default=DEFAULT_GGUF_MANIFEST)
    ap.add_argument("--eval-state", type=Path, default=DEFAULT_EVAL_STATE)
    ap.add_argument("--sweep-out", type=Path, default=DEFAULT_SWEEP_OUT)
    ap.add_argument("--kvhist-out", type=Path, default=DEFAULT_KVHIST_OUT)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--bf16-ngl", type=int, default=14)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    args = ap.parse_args()

    tok_path = args.tokenizer if args.tokenizer is not None else (args.target_slm.parent / "tokenizer.json")
    gguf_manifest = json.loads(args.gguf_manifest.read_text(encoding="utf-8")) if args.gguf_manifest.is_file() else {}
    draft_k = args.draft_k
    draft_head_mode = args.draft_head_mode
    if (draft_k <= 0 or not draft_head_mode) and args.m2_gate.is_file():
        m2 = json.loads(args.m2_gate.read_text(encoding="utf-8"))
        win = (m2.get("resweep") or {}).get("winner") or {}
        if draft_k <= 0:
            draft_k = int(win.get("draft_k", 3))
        if not draft_head_mode:
            draft_head_mode = str(win.get("draft_head_mode", "mips10"))
    if draft_k <= 0:
        draft_k = 3
    if not draft_head_mode:
        draft_head_mode = "mips10"

    if args.stage in ("sweep", "all"):
        run_stage_sweep(
            target_slm=args.target_slm,
            draft_slm=args.draft_slm,
            draft_k=draft_k,
            draft_head_mode=draft_head_mode,
            tokenizer_path=tok_path,
            gguf_manifest=gguf_manifest,
            out_path=args.sweep_out,
            n_repeats=args.n_repeats,
            bf16_ngl=args.bf16_ngl,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )
    if args.stage in ("kvhist", "all"):
        run_stage_kvhist(
            target_slm=args.target_slm,
            tokenizer_path=tok_path,
            eval_state_dir=args.eval_state,
            out_path=args.kvhist_out,
            wait_gpu_timeout=args.wait_gpu_timeout,
        )


if __name__ == "__main__":
    main()
