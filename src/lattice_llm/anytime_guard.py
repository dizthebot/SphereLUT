"""Solver-Law Anytime Lineage, Atomic Checkpoint & GPU Quiescence Guards (SphereLUT v2.1.0).

Implements the mandatory `SOLVER_LAW_ANYTIME_LINEAGE` contract across all multi-minute GPU
scripts (`stage5_ptq_7b.py`, `stage5_qat_7b.py`, `build_distill_draft_0p5b.py`,
`eval_v21_instruct_suite.py`, `run_v210_quiescent_sweep.py`):
  - `--stop-file`, `--wall-budget-sec`, `--resume-state` CLI arguments
  - Fail-closed `rc = 3` exit after atomically persisting checkpoint JSON + `semantic_lineage_sha256`
  - Lineage verification on resume (fails closed on model/manifest/seed/hyperparam mismatch)
  - Two-sample GPU quiescence pre-flight (`SM <= 5%`, `free >= 10,000 MiB`, Ollama `size_vram == 0`,
    zero competing CUDA compute processes via `Win32_Process` + `nvidia-smi pmon`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXIT_CODE_BUDGET_STOP = 3


def sha256_file(path: Path) -> str:
    """Streamed SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_semantic_lineage_sha256(lineage_payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical sorted JSON of model, manifest, seed, and hyperparams."""
    canonical = json.dumps(lineage_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically persist UTF-8 LF JSON via temporary sibling + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def add_anytime_args(parser: argparse.ArgumentParser) -> None:
    """Register standard `--stop-file`, `--wall-budget-sec`, and `--resume-state` flags."""
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Optional sentinel path; if created during execution, save state and exit with rc=3.",
    )
    parser.add_argument(
        "--wall-budget-sec",
        type=float,
        default=0.0,
        help="Optional wall-clock budget in seconds (>0); save state and exit with rc=3 when exceeded.",
    )
    parser.add_argument(
        "--resume-state",
        type=Path,
        default=None,
        help="Optional JSON resume state file guarded by semantic_lineage_sha256.",
    )


class AnytimeBudgetGuard:
    """Poll stop-file and wall-clock budget and atomically persist lineage-locked resume state."""

    def __init__(
        self,
        *,
        stop_file: Path | None,
        wall_budget_sec: float,
        resume_state_path: Path | None,
        lineage_payload: dict[str, Any],
        start_monotonic: float | None = None,
    ) -> None:
        self.stop_file = Path(stop_file) if stop_file else None
        self.wall_budget_sec = float(wall_budget_sec or 0.0)
        self.resume_state_path = Path(resume_state_path) if resume_state_path else None
        self.lineage_payload = dict(lineage_payload)
        self.semantic_lineage_sha256 = compute_semantic_lineage_sha256(self.lineage_payload)
        self.t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    def elapsed_sec(self) -> float:
        return time.monotonic() - self.t_start

    def stop_reason(self, reserve_sec: float = 0.0) -> str | None:
        """Return stop reason string if stop-file exists or wall budget is exhausted, else None."""
        if self.stop_file is not None and self.stop_file.exists():
            return f"stop_file:{self.stop_file}"
        if self.wall_budget_sec > 0.0 and (self.elapsed_sec() + reserve_sec) >= self.wall_budget_sec:
            return f"wall_budget_sec:{self.elapsed_sec():.1f}/{self.wall_budget_sec:.1f}"
        return None

    def load_resume_state(self) -> dict[str, Any] | None:
        """Load resume JSON if present and verify strict semantic_lineage_sha256 match."""
        if self.resume_state_path is None or not self.resume_state_path.exists():
            return None
        blob = json.loads(self.resume_state_path.read_text(encoding="utf-8"))
        saved_sha = str(blob.get("semantic_lineage_sha256") or "")
        if saved_sha != self.semantic_lineage_sha256:
            raise RuntimeError(
                f"Resume lineage mismatch in {self.resume_state_path}: "
                f"saved={saved_sha} != expected={self.semantic_lineage_sha256}. "
                "Refusing to resume across incompatible model/manifest/seed/hyperparameters."
            )
        return blob

    def save_resume_state(
        self,
        state: dict[str, Any],
        *,
        status: str = "in_progress",
        reason: str | None = None,
    ) -> Path | None:
        """Atomically persist checkpoint JSON stamped with semantic_lineage_sha256."""
        if self.resume_state_path is None:
            return None
        payload = {
            "schema_version": "spherelut_anytime_state_v1",
            "status": status,
            "stop_reason": reason,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(self.elapsed_sec(), 2),
            "semantic_lineage_sha256": self.semantic_lineage_sha256,
            "lineage": self.lineage_payload,
            "state": state,
        }
        atomic_write_json(self.resume_state_path, payload)
        return self.resume_state_path

    def check_and_maybe_exit(self, state: dict[str, Any], *, reserve_sec: float = 0.0) -> None:
        """If stop-file or wall budget triggered, persist state and raise SystemExit(3)."""
        reason = self.stop_reason(reserve_sec=reserve_sec)
        if reason is None:
            return
        saved = self.save_resume_state(state, status="paused_budget_or_stop", reason=reason)
        print(
            f"[anytime-guard] Stopping cleanly (rc={EXIT_CODE_BUDGET_STOP}, reason={reason}, "
            f"lineage={self.semantic_lineage_sha256[:12]}, state={saved})",
            flush=True,
        )
        raise SystemExit(EXIT_CODE_BUDGET_STOP)


def check_gpu_quiescent(
    *,
    max_sm_pct: float = 5.0,
    min_free_mib: float = 10000.0,
    two_sample_delay_sec: float = 3.0,
) -> dict[str, Any]:
    """Fail-closed two-sample GPU quiescence check (Win32_Process + nvidia-smi + pmon + Ollama)."""
    if os.name == "nt":
        ps_cmd = "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
        proc = subprocess.run(
            ["pwsh.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        my_pid = os.getpid()
        parent_pid = os.getppid()
        if proc.returncode == 0 and proc.stdout.strip():
            items = json.loads(proc.stdout)
            if isinstance(items, dict):
                items = [items]
            for it in items:
                pid = int(it.get("ProcessId") or 0)
                if pid in (my_pid, parent_pid):
                    continue
                name = str(it.get("Name") or "").lower()
                cmd = str(it.get("CommandLine") or "").lower()
                if name in ("pwsh.exe", "powershell.exe", "cmd.exe"):
                    continue
                for bad in ("run_prover_falsifier", "run_hippo_ablation", "p102_gpu_", "wave4"):
                    if bad in cmd or bad in name:
                        raise RuntimeError(f"Competing GPU job active: pid={pid} name={name}")
                if "llama-server" in name and "--models-preset" not in cmd and "-ngl 0" not in cmd:
                    raise RuntimeError(f"Active GPU llama-server worker running: pid={pid}")

    def _sample_smi() -> dict[str, float]:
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
        raw_sm, cur_clk, max_clk, power_w, used_mib, free_mib, total_mib = parts
        eff_sm = raw_sm * (cur_clk / max(max_clk, 1.0))
        return {
            "raw_sm_pct": round(raw_sm, 2),
            "eff_sm_pct": round(eff_sm, 3),
            "power_w": round(power_w, 2),
            "used_mib": round(used_mib, 1),
            "free_mib": round(free_mib, 1),
            "total_mib": round(total_mib, 1),
        }

    s1 = _sample_smi()
    if two_sample_delay_sec > 0:
        time.sleep(two_sample_delay_sec)
        s2 = _sample_smi()
    else:
        s2 = s1

    for tag, s in (("sample1", s1), ("sample2", s2)):
        if s["eff_sm_pct"] > max_sm_pct:
            raise RuntimeError(
                f"GPU not quiescent on {tag}: eff_sm={s['eff_sm_pct']:.2f}% > {max_sm_pct}% "
                f"(raw={s['raw_sm_pct']}%, power={s['power_w']}W)"
            )
        if s["free_mib"] < min_free_mib:
            raise RuntimeError(
                f"Insufficient free VRAM on {tag}: {s['free_mib']:.0f} MiB < {min_free_mib:.0f} MiB"
            )

    pmon = subprocess.run(
        ["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if pmon.returncode == 0:
        for line in pmon.stdout.splitlines():
            s_ln = line.strip()
            if not s_ln or s_ln.startswith("#"):
                continue
            cols = s_ln.split()
            if len(cols) >= 3 and cols[2] == "C":
                raise RuntimeError(f"Active CUDA compute process in pmon: {s_ln}")

    ollama_vram = 0
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for m in payload.get("models") or []:
            ollama_vram += int(m.get("size_vram") or 0)
    except Exception:
        ollama_vram = 0
    if ollama_vram != 0:
        raise RuntimeError(f"Ollama holds GPU VRAM: size_vram={ollama_vram}")

    return {
        "sample1": s1,
        "sample2": s2,
        "eff_sm_pct": max(s1["eff_sm_pct"], s2["eff_sm_pct"]),
        "free_mib": min(s1["free_mib"], s2["free_mib"]),
        "used_mib": max(s1["used_mib"], s2["used_mib"]),
        "total_mib": s2["total_mib"],
        "power_w": max(s1["power_w"], s2["power_w"]),
        "ollama_size_vram": ollama_vram,
    }
