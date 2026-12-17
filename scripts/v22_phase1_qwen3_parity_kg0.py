"""Phase 1 Real-Model Verification & KG0 Speculative Draft Gate for SphereLUT v2.2.0 (Qwen3 Dense).

Executes cleanly in resumable stages (`--stage ptq|parity|kg0|all`):
  1. `ptq`: Streamed Block-LDLQ + Hessian Cayley R2 + .slm v1 export for:
       - `Qwen/Qwen3-0.6B` (8x K(4), 4.0625 bpd, --no-with-kvhist --with-mips)
       - `Qwen/Qwen3-1.7B` (8x K(4), 4.0625 bpd, --no-with-kvhist --with-mips)
       - `Qwen/Qwen3-14B`  (5x K(4), 2.5625 bpd, --with-kvhist, peak PTQ VRAM < 6 GiB)
  2. `parity`: Exact 128/128 greedy + logit FP32 PyTorch parity verification on:
       - `Qwen3-0.6B` (CUDA sm_89 + CPU AVX-512 + tamper rejection + --verify-gemm-parity)
       - `Qwen3-1.7B` (CUDA sm_89 + --verify-gemm-parity)
       - `Qwen3-14B`  (CUDA sm_89 + CPU AVX-512 3-way parity + kvhist20 + tamper + --verify-gemm-parity)
  3. `kg0`: Empirical KG0 speculative draft gate (`Qwen3-0.6B` vs `Qwen3-1.7B`, `draft_k in {2,3,4}`)
     against `Qwen3-14B 5x K(4)` on quiescent RTX 4070 Ti SUPER (`<= 8.5 GiB` combined VRAM,
     strictly `0` greedy mismatches across Free ChatML, JSON+CRANE, and Tool-Calling suites;
     tie-break to `Qwen3-0.6B` within 5% geometric-mean speedup).

Writes final structured empirical report to `results/v2_2/phase1_parity_and_kg0_gate.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from lattice_llm.eval_harness import set_deterministic_env  # noqa: E402
from lattice_llm.rotations import fold_quarot_rotations  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
)
from scripts.verify_runtime_parity import (  # noqa: E402
    _cosine_f64,
    _Fp16KvCache,
    _run_cli,
    build_pytorch_ref_model,
    verify_checkpoint_parity,
)

SEED = 20261217
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
EXPORT_SCRIPT = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"
DEFAULT_CAL_SPLITS = Path(
    r"C:\Antigravity\Research\lattice_llm_frontier\cache\splits\Qwen__Qwen2.5-3B\frozen_splits_s20261208_c128_v256.pt"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "v2_2"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "0p6b": {
        "model_id": "Qwen/Qwen3-0.6B",
        "run_id": "qwen3_0p6b_k4_8st_ptq",
        "multishell": "K4-8st",
        "load_dtype": torch.float32,
        "keep_packed_on_gpu": True,
        "save_device": "cuda",
        "with_kvhist": False,
        "with_mips": True,
        "slm_name": "qwen3_0p6b_k4_8st_4.06b.slm",
    },
    "1p7b": {
        "model_id": "Qwen/Qwen3-1.7B",
        "run_id": "qwen3_1p7b_k4_8st_ptq",
        "multishell": "K4-8st",
        "load_dtype": torch.float32,
        "keep_packed_on_gpu": True,
        "save_device": "cuda",
        "with_kvhist": False,
        "with_mips": True,
        "slm_name": "qwen3_1p7b_k4_8st_4.06b.slm",
    },
    "14b": {
        "model_id": "Qwen/Qwen3-14B",
        "run_id": "qwen3_14b_k4_5st_ptq",
        "multishell": "K4-5st",
        "load_dtype": torch.bfloat16,
        "keep_packed_on_gpu": False,
        "save_device": "cpu",
        "with_kvhist": True,
        "with_mips": False,
        "slm_name": "qwen3_14b_k4_5st_2.56b.slm",
    },
}


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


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


def _is_sample_quiescent(s: dict[str, Any], *, min_free_mib: float, max_util_pct: float, max_power_w: float) -> tuple[bool, str]:
    if s["free_mib"] < min_free_mib:
        return False, f"free_mib={s['free_mib']:.0f} < {min_free_mib:.0f}"
    if s["util_gpu_pct"] >= max_util_pct:
        return False, f"util={s['util_gpu_pct']:.1f}% >= {max_util_pct:.1f}%"
    if s["power_w"] >= max_power_w:
        return False, f"power={s['power_w']:.1f}W >= {max_power_w:.1f}W"
    if len(s["compute_procs"]) > 0:
        return False, f"active compute proc(s): {s['compute_procs']}"
    if s["ollama_size_vram_bytes"] != 0:
        return False, f"ollama_size_vram={s['ollama_size_vram_bytes']}"
    return True, "ok"


def wait_and_verify_gpu_quiescence(
    *,
    timeout_s: float = 1800.0,
    min_free_mib: float = 14000.0,
    max_util_pct: float = 25.0,
    max_power_w: float = 70.0,
    sample_gap_s: float = 3.5,
    poll_s: float = 15.0,
    label: str = "gpu",
) -> dict[str, Any]:
    """Enforce strict two-sample GPU quiescence gate (>= 3s apart) before GPU compute/timing."""
    t_start = time.monotonic()
    last_log = -60.0
    while True:
        s1 = _sample_gpu_telemetry()
        ok1, r1 = _is_sample_quiescent(s1, min_free_mib=min_free_mib, max_util_pct=max_util_pct, max_power_w=max_power_w)
        if ok1:
            time.sleep(sample_gap_s)
            s2 = _sample_gpu_telemetry()
            ok2, r2 = _is_sample_quiescent(s2, min_free_mib=min_free_mib, max_util_pct=max_util_pct, max_power_w=max_power_w)
            if ok2:
                print(
                    f"[quiescence:{label}] PASS (2 samples {sample_gap_s:.1f}s apart): "
                    f"free={s2['free_mib']:.0f} MiB, util={s2['util_gpu_pct']:.0f}%, power={s2['power_w']:.1f} W",
                    flush=True,
                )
                return {"passed": True, "sample_gap_s": sample_gap_s, "sample_1": s1, "sample_2": s2}
            reason = f"sample_2: {r2}"
        else:
            reason = f"sample_1: {r1}"

        elapsed = time.monotonic() - t_start
        if elapsed >= timeout_s:
            raise RuntimeError(f"GPU quiescence gate ({label}) timed out after {elapsed:.1f}s: {reason}")
        if elapsed - last_log >= 45.0:
            print(f"[quiescence:{label}] Waiting ({elapsed:.0f}s/{timeout_s:.0f}s): {reason}", flush=True)
            last_log = elapsed
        time.sleep(poll_s)


def _load_cal_tokens(cal_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    blob = torch.load(cal_path, map_location="cpu", weights_only=False)
    cal = blob["cal_tokens"] if isinstance(blob, dict) else blob.cal_tokens
    probe = blob.get("probe_tokens") if isinstance(blob, dict) else getattr(blob, "probe_tokens", None)
    if probe is None:
        probe = cal[-4:, :64].clone()
    return cal.to(torch.long).contiguous(), probe.to(torch.long).contiguous()


def _resolve_local_snapshot(model_id: str) -> Path:
    p = snapshot_download(
        repo_id=model_id,
        local_files_only=True,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
    )
    return Path(p)


def run_ptq_for_model(
    tag: str,
    *,
    out_dir: Path,
    cal_tokens: torch.Tensor,
    probe_tokens: torch.Tensor,
    n_seqs: int,
    seq_slice: int,
    wait_gpu_timeout: float,
    force: bool,
) -> dict[str, Any]:
    cfg = MODEL_SPECS[tag]
    ckpt_dir = out_dir / f"ckpt_{cfg['run_id']}"
    slm_path = ckpt_dir / cfg["slm_name"]
    meta_path = ckpt_dir / "ptq_export_summary.json"
    if not force and slm_path.exists() and meta_path.exists() and (ckpt_dir / "manifest.json").exists():
        print(f"[ptq:{tag}] Reusing existing {slm_path}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    snap_dir = _resolve_local_snapshot(cfg["model_id"])
    model_rev = snap_dir.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label=f"ptq-{tag}")

    t0 = time.perf_counter()
    print(f"[ptq:{tag}] Loading {cfg['model_id']} (rev={model_rev}, dtype={cfg['load_dtype']}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap_dir),
        dtype=cfg["load_dtype"],
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()

    print(f"[ptq:{tag}] Running QuaRot static R_1 + block-FWHT MLP folding (seed={SEED}) ...", flush=True)
    fold_info = fold_quarot_rotations(model, seed=SEED, register_hooks=False)
    signs_r1 = fold_info.get("signs_r1")
    signs_mlp = fold_info.get("signs_mlp")
    assert isinstance(signs_mlp, torch.Tensor)
    print(
        f"[ptq:{tag}] Folded: head_dim={fold_info['head_dim']}, mlp_fwht_block={fold_info['mlp_fwht_block']}, "
        f"untied_lm_head={fold_info['untied_lm_head']}",
        flush=True,
    )

    spec: dict[str, Any] = {
        "kind": "sphere_mstage",
        "multishell": cfg["multishell"],
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
        "damp": 2e-2,
        "beam": 8,
        "cd_iters": 2,
    }
    print(
        f"[ptq:{tag}] Streamed Block-LDLQ ({cfg['multishell']}, n_seqs={n_seqs}, seq_slice={seq_slice}, "
        f"keep_packed_on_gpu={cfg['keep_packed_on_gpu']}) ...",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded_cpu_model=model,
        cal_tokens=cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cuda",
        n_seqs=n_seqs,
        seq_slice=seq_slice,
        fp8_ste=True,
        keep_packed_on_gpu=bool(cfg["keep_packed_on_gpu"]),
        train_codebook=False,
        train_gammas=True,
        use_cayley_r2=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    cayley_r2: torch.Tensor | None = getattr(q_model, "_lattice_cayley_r2", None)
    print(f"[ptq:{tag}] Saving packed checkpoint -> {ckpt_dir} (device={cfg['save_device']}) ...", flush=True)
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=ckpt_dir,
        model_id=cfg["model_id"],
        model_rev=model_rev,
        run_id=cfg["run_id"],
        spec=spec,
        signs_r1=signs_r1 if isinstance(signs_r1, torch.Tensor) else None,
        signs_mlp=signs_mlp,
        probe_tokens=probe_tokens,
        metrics={"stage": "phase1_ptq", "ptq_meta": q_meta},
        cayley_r2=cayley_r2,
        device=str(cfg["save_device"]),
    )
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    # Copy tokenizer.json alongside .slm for automatic runtime discovery
    tok_src = snap_dir / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, ckpt_dir / "tokenizer.json")

    # Export standalone .slm v1 binary
    exp_cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        "--ckpt",
        str(ckpt_dir),
        "--out",
        str(slm_path),
        "--device",
        "cuda",
    ]
    if cfg["with_kvhist"]:
        exp_cmd.append("--with-kvhist")
    else:
        exp_cmd.append("--no-with-kvhist")
    if cfg["with_mips"]:
        exp_cmd.append("--with-mips")
    print(f"[ptq:{tag}] Exporting .slm v1 -> {slm_path} ...", flush=True)
    exp_proc = subprocess.run(exp_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if exp_proc.returncode != 0:
        raise RuntimeError(f".slm export failed for {tag}:\nSTDOUT:\n{exp_proc.stdout}\nSTDERR:\n{exp_proc.stderr}")
    exp_summary = json.loads(exp_proc.stdout)

    result = {
        "tag": tag,
        "model_id": cfg["model_id"],
        "revision_sha": model_rev,
        "ckpt_dir": str(ckpt_dir),
        "slm_path": str(slm_path),
        "tokenizer_path": str(ckpt_dir / "tokenizer.json"),
        "config": manifest["config"],
        "bpd_eff": manifest["bpd_eff"],
        "ptq_meta": q_meta,
        "export_summary": exp_summary,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(meta_path, result)
    print(
        f"[ptq:{tag}] DONE in {result['total_wall_s']:.1f}s | slm={exp_summary['file_gib']:.4f} GiB | "
        f"ptq_peak_vram={q_meta['peak_vram_gib']:.3f} GiB | has_qk_norm={exp_summary['has_qk_norm']}",
        flush=True,
    )
    return result


def _run_gemm_parity(slm_path: Path, prompt_ids: list[int]) -> dict[str, Any]:
    proc = _run_cli(
        CLI_EXE,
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
        ],
        bare_env=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"--verify-gemm-parity failed for {slm_path}: {proc.stderr}")
    out = json.loads(proc.stdout)
    assert int(out["argmax_mismatches"]) == 0, f"GEMM parity argmax mismatch: {out}"
    return out


def _parity_result_passed(res: dict[str, Any], *, min_cosine: float = 0.99999) -> bool:
    pv = res["full_vs_pytorch_fp32"]
    tamper = res.get("tamper_test")
    return bool(
        res.get("sha256_verified", False)
        and int(pv["greedy_match_count"]) == int(pv["greedy_total"])
        and float(pv["cosine"]) >= min_cosine
        and (tamper is None or bool(tamper.get("passed", False)))
    )


def _run_14b_3way_parity(
    ckpt_dir: Path,
    slm_path: Path,
    *,
    n_predict: int = 128,
    prompt_len: int = 16,
    threads: int = 8,
) -> dict[str, Any]:
    """Run exact 128/128 3-way parity (PyTorch FP32 <-> CUDA sm_89 <-> CPU AVX-512) for Qwen3-14B."""
    # 1. Full CUDA sm_89 parity via verify_checkpoint_parity (incl. Layer-0 7/7, tamper, 128-tok FP32 PyTorch ref)
    cuda_res = verify_checkpoint_parity(
        cli_exe=CLI_EXE,
        ckpt_dir=ckpt_dir,
        slm_path=slm_path,
        backend="cuda",
        lut_mode="auto",
        n_predict=n_predict,
        prompt_len=prompt_len,
        ref_device="cuda",
        check_tamper=True,
        check_kvhist_mips=False,
        bare_env=True,
        threads=threads,
    )
    cuda_res["passed"] = _parity_result_passed(cuda_res)
    assert cuda_res["passed"], f"Qwen3-14B CUDA parity failed: {json.dumps(cuda_res, indent=2)}"

    # Extract exact prompt_ids & run CUDA kvhist20 smoke + GEMV-vs-GEMM parity
    with safe_open(str(ckpt_dir / "fp16_parity_refs.safetensors"), framework="pt", device="cpu") as pf:
        input_ids_all = pf.get_tensor("input_ids")
    prompt_ids = [int(x) for x in input_ids_all[0, :prompt_len].tolist()]

    gemm_p = _run_gemm_parity(slm_path, prompt_ids[:8])

    proc_kv = _run_cli(
        CLI_EXE,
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
        ],
        bare_env=True,
    )
    if proc_kv.returncode != 0:
        raise RuntimeError(f"Qwen3-14B kvhist20 failed: {proc_kv.stderr}")
    kv_out = json.loads(proc_kv.stdout)

    # 2. CPU AVX-512 FP32 128/128 exact parity against the SAME PyTorch FP32 reference!
    # Recompute exact FP32 PyTorch prompt logits & 128 greedy IDs once on GPU (~15s), then compare CPU AVX-512 output!
    ref_model, _ = build_pytorch_ref_model(ckpt_dir, ref_device="cuda", ref_dtype=torch.float32)
    with torch.no_grad():
        dev = torch.device("cuda")
        pkv = _Fp16KvCache()
        out0 = ref_model(input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True)
        pt_logits = out0.logits[0, -1].detach().cpu().to(torch.float32).numpy()
        pt_ids: list[int] = [int(np.argmax(pt_logits))]
        for _ in range(1, n_predict):
            os_ = ref_model(input_ids=torch.tensor([[pt_ids[-1]]], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True)
            pt_ids.append(int(os_.logits[0, -1].argmax().item()))
    del ref_model
    gc.collect()
    torch.cuda.empty_cache()

    kv_match = sum(1 for a, b in zip(kv_out["generated_ids"], pt_ids[: len(kv_out["generated_ids"])], strict=True) if int(a) == int(b))

    with tempfile.TemporaryDirectory(prefix="slm_q3_14b_cpu_") as td:
        cpu_logits_bin = Path(td) / "cpu_logits.bin"
        t_cpu = time.perf_counter()
        proc_cpu = _run_cli(
            CLI_EXE,
            [
                "--model",
                str(slm_path),
                "--backend",
                "cpu",
                "--lut-mode",
                "fp32",
                "--kv-mode",
                "fp16",
                "--threads",
                str(threads),
                "--verify-sha256",
                "--prompt-ids",
                ",".join(str(x) for x in prompt_ids),
                "--n-predict",
                str(n_predict),
                "--dump-logits",
                str(cpu_logits_bin),
            ],
            bare_env=True,
        )
        cpu_wall_s = time.perf_counter() - t_cpu
        if proc_cpu.returncode != 0:
            raise RuntimeError(f"Qwen3-14B CPU AVX-512 parity failed: {proc_cpu.stderr}")
        cpu_out = json.loads(proc_cpu.stdout)
        cpu_ids = [int(x) for x in cpu_out["generated_ids"]]
        cpu_logits = np.frombuffer(cpu_logits_bin.read_bytes(), dtype="<f4").copy()

    cpu_match = sum(1 for a, b in zip(cpu_ids, pt_ids, strict=True) if a == b)
    cpu_first_mm = next((i for i, (a, b) in enumerate(zip(cpu_ids, pt_ids, strict=True)) if a != b), -1)
    cpu_cos = _cosine_f64(cpu_logits, pt_logits)
    cpu_max_abs = float(np.abs(cpu_logits - pt_logits).max())
    cpu_passed = (cpu_match == n_predict) and (cpu_cos >= 0.99999)
    assert cpu_passed, (
        f"Qwen3-14B CPU AVX-512 128-tok parity failed: match={cpu_match}/{n_predict}, "
        f"first_mismatch={cpu_first_mm}, cos={cpu_cos:.8f}, max_abs={cpu_max_abs:.6f}"
    )

    return {
        "cuda_sm89": cuda_res,
        "cuda_verify_gemm_parity": gemm_p,
        "cuda_kvhist20_smoke": {
            "n_tokens": len(kv_out["generated_ids"]),
            "match_vs_fp16_first16": kv_match,
            "peak_vram_gib": kv_out.get("peak_vram_gib"),
        },
        "cpu_avx512_fp32": {
            "passed": cpu_passed,
            "greedy_exact_match": f"{cpu_match}/{n_predict}",
            "greedy_match_count": cpu_match,
            "n_predict": n_predict,
            "first_mismatch_idx": cpu_first_mm,
            "next_token_logit_cosine": round(cpu_cos, 10),
            "next_token_logit_max_abs_diff": round(cpu_max_abs, 6),
            "wall_s": round(cpu_wall_s, 2),
        },
    }


def run_parity_stage(ptq_results: dict[str, dict[str, Any]], *, wait_gpu_timeout: float) -> dict[str, Any]:
    wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="parity")
    parity: dict[str, Any] = {}

    # 1. Qwen3-0.6B: CUDA sm_89 + CPU AVX-512 FP32 + CPU i16 + MIPS + GEMM parity
    if "0p6b" in ptq_results:
        r0 = ptq_results["0p6b"]
        ckpt0, slm0 = Path(r0["ckpt_dir"]), Path(r0["slm_path"])
        print("[parity:0p6b] Running CUDA sm_89 128/128 exact parity ...", flush=True)
        cuda0 = verify_checkpoint_parity(
            cli_exe=CLI_EXE,
            ckpt_dir=ckpt0,
            slm_path=slm0,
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
        assert cuda0["passed"], f"Qwen3-0.6B CUDA parity failed: {cuda0}"

        with safe_open(str(ckpt0 / "fp16_parity_refs.safetensors"), framework="pt", device="cpu") as pf:
            pids0 = [int(x) for x in pf.get_tensor("input_ids")[0, :16].tolist()]
        gemm0 = _run_gemm_parity(slm0, pids0[:8])

        # Verify CUDA mips10 head mode works cleanly on 0.6B draft
        p_m0 = _run_cli(
            CLI_EXE,
            [
                "--model",
                str(slm0),
                "--backend",
                "cuda",
                "--kv-mode",
                "fp16",
                "--head-mode",
                "mips10",
                "--prompt-ids",
                ",".join(str(x) for x in pids0),
                "--n-predict",
                "16",
            ],
            bare_env=True,
        )
        if p_m0.returncode != 0:
            raise RuntimeError(f"Qwen3-0.6B CUDA mips10 failed: {p_m0.stderr}")

        print("[parity:0p6b] Running CPU AVX-512 FP32 128/128 exact parity ...", flush=True)
        cpu0 = verify_checkpoint_parity(
            cli_exe=CLI_EXE,
            ckpt_dir=ckpt0,
            slm_path=slm0,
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
        assert cpu0["passed"], f"Qwen3-0.6B CPU AVX-512 parity failed: {cpu0}"
        parity["qwen3_0p6b"] = {
            "cuda_sm89": cuda0,
            "cuda_verify_gemm_parity": gemm0,
            "cuda_mips10_ok": True,
            "cpu_avx512_fp32": cpu0,
        }
        c0_pv = cuda0["full_vs_pytorch_fp32"]
        u0_pv = cpu0["full_vs_pytorch_fp32"]
        print(
            f"[parity:0p6b] PASS: CUDA={c0_pv['greedy_match_count']}/{c0_pv['greedy_total']} "
            f"(cos={c0_pv['cosine']}), "
            f"CPU={u0_pv['greedy_match_count']}/{u0_pv['greedy_total']} "
            f"(cos={u0_pv['cosine']})",
            flush=True,
        )

    # 2. Qwen3-1.7B: CUDA sm_89 128/128 exact parity + GEMM parity
    if "1p7b" in ptq_results:
        r1 = ptq_results["1p7b"]
        ckpt1, slm1 = Path(r1["ckpt_dir"]), Path(r1["slm_path"])
        print("[parity:1p7b] Running CUDA sm_89 128/128 exact parity ...", flush=True)
        cuda1 = verify_checkpoint_parity(
            cli_exe=CLI_EXE,
            ckpt_dir=ckpt1,
            slm_path=slm1,
            backend="cuda",
            lut_mode="auto",
            n_predict=128,
            prompt_len=16,
            ref_device="cuda",
            check_tamper=False,
            check_kvhist_mips=False,
            bare_env=True,
        )
        cuda1["passed"] = _parity_result_passed(cuda1)
        assert cuda1["passed"], f"Qwen3-1.7B CUDA parity failed: {cuda1}"
        with safe_open(str(ckpt1 / "fp16_parity_refs.safetensors"), framework="pt", device="cpu") as pf:
            pids1 = [int(x) for x in pf.get_tensor("input_ids")[0, :8].tolist()]
        gemm1 = _run_gemm_parity(slm1, pids1)
        parity["qwen3_1p7b"] = {"cuda_sm89": cuda1, "cuda_verify_gemm_parity": gemm1}
        c1_pv = cuda1["full_vs_pytorch_fp32"]
        print(
            f"[parity:1p7b] PASS: CUDA={c1_pv['greedy_match_count']}/{c1_pv['greedy_total']} "
            f"(cos={c1_pv['cosine']})",
            flush=True,
        )

    # 3. Qwen3-14B: Full 3-way 128/128 exact parity (PyTorch FP32 <-> CUDA sm_89 <-> CPU AVX-512) + kvhist20 + GEMM
    if "14b" in ptq_results:
        r14 = ptq_results["14b"]
        ckpt14, slm14 = Path(r14["ckpt_dir"]), Path(r14["slm_path"])
        print("[parity:14b] Running 3-way 128/128 exact parity (CUDA sm_89 + CPU AVX-512 + kvhist20) ...", flush=True)
        p14 = _run_14b_3way_parity(ckpt14, slm14, n_predict=128, prompt_len=16, threads=8)
        parity["qwen3_14b"] = p14
        c14_pv = p14["cuda_sm89"]["full_vs_pytorch_fp32"]
        print(
            f"[parity:14b] PASS: CUDA={c14_pv['greedy_match_count']}/{c14_pv['greedy_total']} "
            f"(cos={c14_pv['cosine']}), "
            f"CPU={p14['cpu_avx512_fp32']['greedy_exact_match']} "
            f"(cos={p14['cpu_avx512_fp32']['next_token_logit_cosine']})",
            flush=True,
        )

    return parity


def _build_kg0_prompt_rows(n_predict: int = 128) -> list[dict[str, Any]]:
    """Build 1 warmup + 9 deterministic KG0 rows spanning Free ChatML, JSON+CRANE, and Tool-Calling."""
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
        # Row 0: Warmup (excluded from timing averages, still checked for 0 mismatches)
        {
            "_suite": "warmup",
            "_id": "warmup_0",
            "prompt": "Say hello in one sentence.",
            "chat_template": True,
            "enable_thinking": False,
            "n_predict": 32,
            "temp": 0.0,
        },
        # Suite 1: Free ChatML (mix of thinking=ON and thinking=OFF)
        {
            "_suite": "free_chatml",
            "_id": "free_think_math",
            "prompt": "A store sells notebooks for $3 each and pens for $2 each. If Maya buys 7 notebooks and 9 pens and pays with a $50 bill, how much change does she receive?",
            "chat_template": True,
            "enable_thinking": True,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "free_chatml",
            "_id": "free_think_code",
            "prompt": "Explain step by step why binary search runs in O(log n) time and write a concise Python implementation.",
            "chat_template": True,
            "enable_thinking": True,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "free_chatml",
            "_id": "free_nothink_summary",
            "prompt": "Summarize the three main differences between TCP and UDP in concise bullet points.",
            "chat_template": True,
            "enable_thinking": False,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        # Suite 2: JSON Schema + CRANE (native Qwen3 </think> transition!)
        {
            "_suite": "json_crane",
            "_id": "crane_entity",
            "prompt": "Extract JSON for: Elena Vance is a principal systems engineer with 11 years of experience in Rust, CUDA, and distributed storage.",
            "chat_template": True,
            "enable_thinking": True,
            "crane": True,
            "max_think_tokens": 48,
            "json_schema": schema_entity,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "json_crane",
            "_id": "crane_invoice",
            "prompt": "Parse invoice JSON: Northwind Cloud billed $428.50 across 4 line items; payment status is settled.",
            "chat_template": True,
            "enable_thinking": True,
            "crane": True,
            "max_think_tokens": 48,
            "json_schema": schema_invoice,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "json_crane",
            "_id": "crane_config",
            "prompt": "Produce JSON config for service 'gateway-api' listening on port 8443 with TLS enabled and 3 max retries.",
            "chat_template": True,
            "enable_thinking": True,
            "crane": True,
            "max_think_tokens": 48,
            "json_schema": schema_cfg,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        # Suite 3: Tool-Calling (official Qwen3 <tools> prompt, thinking=OFF)
        {
            "_suite": "tool_calling",
            "_id": "tool_weather",
            "system": tool_system,
            "prompt": "What is the current weather in Tokyo in celsius?",
            "chat_template": True,
            "enable_thinking": False,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "tool_calling",
            "_id": "tool_inventory",
            "system": tool_system,
            "prompt": "Check the stock count for SKU 'GPU-4070TIS' at warehouse 'US-CENTRAL'.",
            "chat_template": True,
            "enable_thinking": False,
            "n_predict": n_predict,
            "temp": 0.0,
        },
        {
            "_suite": "tool_calling",
            "_id": "tool_stock",
            "system": tool_system,
            "prompt": "Look up the latest stock quote for ticker GOOGL.",
            "chat_template": True,
            "enable_thinking": False,
            "n_predict": n_predict,
            "temp": 0.0,
        },
    ]


def _run_batch_config(
    *,
    target_slm: Path,
    tokenizer_path: Path,
    rows: list[dict[str, Any]],
    draft_slm: Path | None,
    draft_k: int,
    draft_head_mode: str = "mips10",
    max_context: int = 4096,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="slm_kg0_") as td:
        jsonl_p = Path(td) / "prompts.jsonl"
        lines: list[str] = []
        for r in rows:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            clean["draft_k"] = draft_k
            lines.append(json.dumps(clean, ensure_ascii=False))
        jsonl_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

        cmd = [
            "--model",
            str(target_slm),
            "--tokenizer",
            str(tokenizer_path),
            "--backend",
            "cuda",
            "--kv-mode",
            "fp16",
            "--max-context",
            str(max_context),
            "--thinking",
            "auto",
            "--batch-prompts",
            str(jsonl_p),
        ]
        if draft_slm is not None and draft_k > 0:
            cmd.extend(["--draft-model", str(draft_slm), "--draft-k", str(draft_k), "--draft-head-mode", draft_head_mode])

        proc = _run_cli(CLI_EXE, cmd, bare_env=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"KG0 batch run failed (draft={draft_slm}, k={draft_k}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        parsed = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(parsed) == len(rows), f"Expected {len(rows)} rows, got {len(parsed)}"
        return parsed


def _summarize_kg0_run(
    rows: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    baseline_outputs: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    suites = ("free_chatml", "json_crane", "tool_calling")
    per_suite: dict[str, dict[str, Any]] = {}
    total_mismatches = 0
    peak_vram_gib = 0.0
    active_mem_gib = 0.0

    for i, (r, o) in enumerate(zip(rows, outputs, strict=True)):
        peak_vram_gib = max(peak_vram_gib, float(o.get("peak_vram_gib", 0.0)))
        active_mem_gib = max(active_mem_gib, float(o.get("active_mem_gib", 0.0)))
        if baseline_outputs is not None:
            if o["generated_ids"] != baseline_outputs[i]["generated_ids"]:
                total_mismatches += 1

    for sname in suites:
        idxs = [i for i, r in enumerate(rows) if r["_suite"] == sname]
        tot_toks = sum(int(outputs[i]["n_predict"]) for i in idxs)
        tot_dec_ms = sum(float(outputs[i]["decode_ms"]) for i in idxs)
        tot_prop = sum(int(outputs[i]["draft_proposed"]) for i in idxs)
        tot_acc = sum(int(outputs[i]["draft_accepted"]) for i in idxs)
        tot_jf = sum(int(outputs[i]["forced_jumped"]) for i in idxs)
        tps = (1000.0 * tot_toks / tot_dec_ms) if tot_dec_ms > 0.0 else 0.0
        alpha = (tot_acc / tot_prop) if tot_prop > 0 else 0.0
        entry: dict[str, Any] = {
            "tokens": tot_toks,
            "decode_ms": round(tot_dec_ms, 2),
            "decode_tok_s": round(tps, 2),
            "draft_proposed": tot_prop,
            "draft_accepted": tot_acc,
            "acceptance_rate": round(alpha, 4),
            "forced_jumped": tot_jf,
        }
        if baseline_outputs is not None:
            b_toks = sum(int(baseline_outputs[i]["n_predict"]) for i in idxs)
            b_ms = sum(float(baseline_outputs[i]["decode_ms"]) for i in idxs)
            b_tps = (1000.0 * b_toks / b_ms) if b_ms > 0.0 else 1.0
            entry["speedup_vs_target"] = round(tps / b_tps, 4)
        per_suite[sname] = entry

    all_timed = [i for i, r in enumerate(rows) if r["_suite"] != "warmup"]
    all_toks = sum(int(outputs[i]["n_predict"]) for i in all_timed)
    all_ms = sum(float(outputs[i]["decode_ms"]) for i in all_timed)
    all_prop = sum(int(outputs[i]["draft_proposed"]) for i in all_timed)
    all_acc = sum(int(outputs[i]["draft_accepted"]) for i in all_timed)

    geomean_speedup = 1.0
    if baseline_outputs is not None:
        sps = [float(per_suite[s]["speedup_vs_target"]) for s in suites]
        geomean_speedup = round(math.exp(sum(math.log(max(x, 1e-6)) for x in sps) / len(sps)), 4)

    return {
        "peak_vram_gib": round(peak_vram_gib, 4),
        "active_mem_gib": round(active_mem_gib, 4),
        "vram_gate_passed": peak_vram_gib <= 8.5,
        "greedy_mismatches": total_mismatches,
        "overall_tokens": all_toks,
        "overall_decode_ms": round(all_ms, 2),
        "overall_decode_tok_s": round((1000.0 * all_toks / all_ms) if all_ms > 0.0 else 0.0, 2),
        "overall_acceptance_rate": round((all_acc / all_prop) if all_prop > 0 else 0.0, 4),
        "geomean_speedup_vs_target": geomean_speedup,
        "per_suite": per_suite,
    }


def run_kg0_gate(ptq_results: dict[str, dict[str, Any]], *, wait_gpu_timeout: float) -> dict[str, Any]:
    target_slm = Path(ptq_results["14b"]["slm_path"])
    tok_path = Path(ptq_results["14b"]["tokenizer_path"])
    draft_0p6b = Path(ptq_results["0p6b"]["slm_path"])
    draft_1p7b = Path(ptq_results["1p7b"]["slm_path"])

    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="kg0")
    rows = _build_kg0_prompt_rows(n_predict=128)

    print("[kg0] Running target-only baseline: Qwen3-14B 5x K(4) (max_context=4096, FP16-KV) ...", flush=True)
    base_out = _run_batch_config(
        target_slm=target_slm,
        tokenizer_path=tok_path,
        rows=rows,
        draft_slm=None,
        draft_k=0,
    )
    base_summary = _summarize_kg0_run(rows, base_out, baseline_outputs=None)
    print(
        f"[kg0] Target-only baseline: {base_summary['overall_decode_tok_s']:.2f} tok/s | "
        f"peak_vram={base_summary['peak_vram_gib']:.3f} GiB",
        flush=True,
    )

    sweep: dict[str, dict[str, Any]] = {}
    best_by_draft: dict[str, dict[str, Any]] = {}
    for dname, dpath in (("qwen3_0p6b", draft_0p6b), ("qwen3_1p7b", draft_1p7b)):
        sweep[dname] = {}
        best_entry: dict[str, Any] | None = None
        for k in (2, 3, 4):
            print(f"[kg0] Running {dname} (draft_k={k}, draft_head_mode=mips10) ...", flush=True)
            out_k = _run_batch_config(
                target_slm=target_slm,
                tokenizer_path=tok_path,
                rows=rows,
                draft_slm=dpath,
                draft_k=k,
                draft_head_mode="mips10",
            )
            summ_k = _summarize_kg0_run(rows, out_k, baseline_outputs=base_out)
            assert summ_k["greedy_mismatches"] == 0, f"KG0 greedy mismatch on {dname} k={k}!"
            sweep[dname][f"k{k}"] = summ_k
            print(
                f"[kg0]   {dname} k={k}: {summ_k['overall_decode_tok_s']:.2f} tok/s "
                f"(geomean {summ_k['geomean_speedup_vs_target']:.3f}x) | alpha={summ_k['overall_acceptance_rate'] * 100:.1f}% | "
                f"peak_vram={summ_k['peak_vram_gib']:.3f} GiB (<=8.5: {summ_k['vram_gate_passed']}) | mismatches=0",
                flush=True,
            )
            if summ_k["vram_gate_passed"] and summ_k["greedy_mismatches"] == 0:
                if best_entry is None or summ_k["geomean_speedup_vs_target"] > best_entry["geomean_speedup_vs_target"]:
                    best_entry = {"draft": dname, "draft_k": k, **summ_k}
        if best_entry is not None:
            best_by_draft[dname] = best_entry

    # Locked KG0 selection rule: highest geometric-mean speedup under <=8.5 GiB & 0 mismatches; tie-break to 0.6B within 5%
    b0 = best_by_draft.get("qwen3_0p6b")
    b1 = best_by_draft.get("qwen3_1p7b")
    if b0 is not None and b1 is not None:
        s0 = float(b0["geomean_speedup_vs_target"])
        s1 = float(b1["geomean_speedup_vs_target"])
        rel_adv_1p7 = (s1 - s0) / max(s0, 1e-6)
        if rel_adv_1p7 > 0.05:
            winner = b1
            reason = f"qwen3_1p7b (k={b1['draft_k']}) beats qwen3_0p6b (k={b0['draft_k']}) by +{rel_adv_1p7 * 100:.2f}% (> 5% tie-break threshold) under <=8.5 GiB VRAM."
        else:
            winner = b0
            reason = (
                f"qwen3_0p6b (k={b0['draft_k']}) wins (tie-break within 5%: qwen3_1p7b delta = {rel_adv_1p7 * 100:+.2f}%) "
                f"with lower VRAM ({b0['peak_vram_gib']:.3f} GiB vs {b1['peak_vram_gib']:.3f} GiB)."
            )
    elif b0 is not None:
        winner = b0
        reason = "qwen3_0p6b is the only candidate passing <= 8.5 GiB VRAM and 0-mismatch gates."
    elif b1 is not None:
        winner = b1
        reason = "qwen3_1p7b is the only candidate passing <= 8.5 GiB VRAM and 0-mismatch gates."
    else:
        raise RuntimeError("No KG0 draft candidate passed <= 8.5 GiB VRAM and 0-mismatch gates!")

    print(f"[kg0] WINNER: {winner['draft']} (k={winner['draft_k']}) -> {reason}", flush=True)
    return {
        "quiescence_gate": quiescence,
        "max_context": 4096,
        "vram_limit_gib": 8.5,
        "tie_break_pct": 5.0,
        "prompt_count_timed": sum(1 for r in rows if r["_suite"] != "warmup"),
        "target_only_baseline": base_summary,
        "sweep": sweep,
        "best_by_draft": best_by_draft,
        "winner": winner,
        "decision_reason": reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Qwen3 PTQ, 128/128 Parity & KG0 Speculative Gate")
    parser.add_argument("--stage", choices=["ptq", "parity", "kg0", "all"], default="all")
    parser.add_argument("--models", type=str, default="0p6b,1p7b,14b")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cal-splits", type=Path, default=DEFAULT_CAL_SPLITS)
    parser.add_argument("--n-seqs", type=int, default=32)
    parser.add_argument("--seq-slice", type=int, default=1024)
    parser.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    set_deterministic_env(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "phase1_parity_and_kg0_gate.json"
    report: dict[str, Any] = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    )
    report["schema_version"] = "spherelut_v2_2_phase1_v1"
    report["updated_utc"] = datetime.now(timezone.utc).isoformat()
    report.setdefault("ptq", {})

    tags = [t.strip() for t in args.models.split(",") if t.strip()]
    for t in tags:
        if t not in MODEL_SPECS:
            raise ValueError(f"Unknown model tag: {t}")

    if args.stage in ("ptq", "all"):
        cal_tokens, probe_tokens = _load_cal_tokens(args.cal_splits)
        for t in tags:
            report["ptq"][t] = run_ptq_for_model(
                t,
                out_dir=args.out_dir,
                cal_tokens=cal_tokens,
                probe_tokens=probe_tokens,
                n_seqs=args.n_seqs,
                seq_slice=args.seq_slice,
                wait_gpu_timeout=args.wait_gpu_timeout,
                force=args.force,
            )
            _atomic_write_json(report_path, report)
    else:
        for t in tags:
            cfg = MODEL_SPECS[t]
            mp = args.out_dir / f"ckpt_{cfg['run_id']}" / "ptq_export_summary.json"
            if mp.exists():
                report["ptq"][t] = json.loads(mp.read_text(encoding="utf-8"))

    if args.stage in ("parity", "all"):
        report["parity"] = run_parity_stage(report["ptq"], wait_gpu_timeout=args.wait_gpu_timeout)
        _atomic_write_json(report_path, report)

    if args.stage in ("kg0", "all"):
        report["kg0_gate"] = run_kg0_gate(report["ptq"], wait_gpu_timeout=args.wait_gpu_timeout)
        _atomic_write_json(report_path, report)

    print(f"\n[phase1] Complete! Report written to {report_path}", flush=True)


if __name__ == "__main__":
    main()
