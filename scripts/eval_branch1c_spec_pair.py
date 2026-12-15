"""Branch 1C Evaluation: SpeculativePairEngine (Qwen2.5-7B 5x K(4) + Qwen2.5-1.5B K(4) Draft).

Runs quiescent live-silicon sweep across K in {2,3,4,5,6} on the exact KG0 32 free-text prompts
(T=0 primary + T=0.7 secondary), 32 structured JSON-Schema/CRANE prompts, and kvhist20 parity,
verifying 0 greedy mismatches, peak_vram_gib <= 6.5 GiB, and S_free >= 1.25x (CI95_lo > 1.20x, p < 0.01).
Merges post-QAT KG0 + Branch 1C results into `results/v2/kg0_prefix_acceptance.json` with
`status_tag = "SELF_SPEC_FALSIFIED"` and `branch = "BRANCH_1C_SPECULATIVE_PAIR"` verbatim.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
DEFAULT_TARGET = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm\qwen25_7b_k4_5st_2.56b_qat.slm")
DEFAULT_DRAFT = REPO_ROOT / "results" / "v2" / "qwen25_1p5b_k4_3st_1.56b.slm"
KG0_JSON = REPO_ROOT / "results" / "v2" / "kg0_prefix_acceptance.json"
POST_QAT_JSON = REPO_ROOT / "results" / "v2" / "kg0_post_qat.json"
OUT_JSON = REPO_ROOT / "results" / "v2" / "branch1c_spec_pair.json"
HOLDOUT_MANIFEST = REPO_ROOT / "results" / ".holdout_manifest.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg0_prefix_acceptance import (  # noqa: E402
    FREE_TEXT_PROMPTS,
    _atomic_write_json,
    _build_structured_32_prompts,
    _check_gpu_quiescent,
    _file_sha256,
    _find_qwen25_tokenizer_json,
    _paired_cluster_bootstrap_speedup,
    _summarize_free_run,
)


def _run_cli_batch(
    target_slm: Path,
    tok_path: Path,
    rows: list[dict[str, Any]],
    *,
    draft_slm: Path | None = None,
    head_mode: str = "fp16",
    draft_head_mode: str = "mips10",
    kv_mode: str = "fp16",
    timeout: int = 600,
) -> list[dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for r in rows:
            tf.write(json.dumps(r) + "\n")
        batch_path = Path(tf.name)
    try:
        cmd = [
            str(CLI_EXE),
            "--model", str(target_slm),
            "--tokenizer", str(tok_path),
            "--backend", "cuda",
            "--head-mode", head_mode,
            "--draft-head-mode", draft_head_mode,
            "--kv-mode", kv_mode,
            "--no-verify-sha256",
            "--batch-prompts", str(batch_path),
        ]
        if draft_slm is not None:
            cmd.extend(["--draft-model", str(draft_slm)])
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"spherelut-cli failed (rc={proc.returncode}):\n{proc.stderr}")
        out = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
        if len(out) != len(rows):
            raise RuntimeError(f"Expected {len(rows)} JSONL rows, got {len(out)}\nstderr:\n{proc.stderr}")
        return out
    finally:
        batch_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Branch 1C SpeculativePairEngine on live silicon")
    ap.add_argument("--target-model", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--draft-model", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--k-grid", type=str, default="2,3,4,5,6")
    ap.add_argument("--head-mode", choices=("fp16", "mips10"), default="fp16")
    ap.add_argument("--draft-head-mode", choices=("auto", "fp16", "mips10"), default="mips10")
    ap.add_argument("--merge-kg0", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    t0 = time.monotonic()
    tok_path = _find_qwen25_tokenizer_json()
    k_grid = [int(x.strip()) for x in args.k_grid.split(",") if x.strip()]
    holdout_sha_before = _file_sha256(HOLDOUT_MANIFEST)
    quiescence = _check_gpu_quiescent(strict_sm=True)
    print(f"[b1c] GPU quiescent: {quiescence}", flush=True)

    warmup = {"prompt": "Warmup pass.", "n_predict": 16, "draft_k": 0, "ignore_eos": True}
    free_base_rows = [
        {"prompt": p["prompt"], "n_predict": 64, "draft_k": 0, "temp": 0.0, "ignore_eos": True}
        for p in FREE_TEXT_PROMPTS
    ]

    print("[b1c] Running v1.1 baseline (7B target only, T=0)...", flush=True)
    base_out = _run_cli_batch(
        args.target_model, tok_path, [warmup, *free_base_rows],
        draft_slm=None, head_mode=args.head_mode, draft_head_mode="fp16", kv_mode="fp16",
    )[1:]
    base_toks = sum(int(r["n_predict"]) for r in base_out)
    base_ms_tot = sum(float(r["decode_ms"]) for r in base_out)
    base_tok_s = base_toks / max(base_ms_tot / 1000.0, 1e-9)
    base_vram = max(float(r["peak_vram_gib"]) for r in base_out)
    print(f"[b1c] Baseline v1.1: {base_tok_s:.2f} tok/s ({base_ms_tot / base_toks:.3f} ms/tok, VRAM={base_vram:.3f} GiB)", flush=True)

    # Sweep K in a single dual-engine load!
    pair_batch: list[dict[str, Any]] = [
        {"prompt": "Warmup pass.", "n_predict": 16, "draft_k": k_grid[0], "ignore_eos": True}
    ]
    for kv in k_grid:
        for p in FREE_TEXT_PROMPTS:
            pair_batch.append({
                "prompt": p["prompt"],
                "n_predict": 64,
                "draft_k": kv,
                "temp": 0.0,
                "ignore_eos": True,
            })

    print(f"[b1c] Running SpeculativePairEngine sweep K={k_grid} ({args.draft_model.name})...", flush=True)
    pair_out = _run_cli_batch(
        args.target_model, tok_path, pair_batch,
        draft_slm=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode="fp16",
        timeout=900,
    )

    k_results: list[dict[str, Any]] = []
    pos = 1
    for kv in k_grid:
        sub = pair_out[pos : pos + len(FREE_TEXT_PROMPTS)]
        pos += len(FREE_TEXT_PROMPTS)
        summ = _summarize_free_run(base_out, sub, kv)
        rec = {"k_draft": kv, **summ}
        k_results.append(rec)
        print(
            f"[b1c] K={kv}: S_free={summ['s_free']:.3f}x [{summ['ci95_lo']:.3f},{summ['ci95_hi']:.3f}] "
            f"p={summ['p_value_gt_120']:.4f} | tok/s={summ['spec_tok_s']:.2f} r={summ['r_hat']:.3f} "
            f"b={summ['b_hat']:.3f} alpha={summ['alpha_acc']:.3f} E[acc]={summ['mean_accept_len']:.2f} "
            f"VRAM={summ['peak_vram_gib']:.3f}GiB mismatch={summ['greedy_prompt_mismatches']}",
            flush=True,
        )

    winner = max(k_results, key=lambda r: float(r["s_free"]))
    win_k = int(winner["k_draft"])

    # Secondary T=0.7 check on winner K
    print(f"[b1c] Running T=0.7 check on K={win_k}...", flush=True)
    t07_base_rows = [
        {"prompt": p["prompt"], "n_predict": 64, "draft_k": 0, "temp": 0.7, "top_p": 0.9, "seed": 20261214 + i, "ignore_eos": True}
        for i, p in enumerate(FREE_TEXT_PROMPTS)
    ]
    t07_pair_rows = [
        {"prompt": p["prompt"], "n_predict": 64, "draft_k": win_k, "temp": 0.7, "top_p": 0.9, "seed": 20261214 + i, "ignore_eos": True}
        for i, p in enumerate(FREE_TEXT_PROMPTS)
    ]
    o_t07_b = _run_cli_batch(args.target_model, tok_path, [warmup, *t07_base_rows], head_mode=args.head_mode, draft_head_mode="fp16")[1:]
    o_t07_p = _run_cli_batch(args.target_model, tok_path, [warmup, *t07_pair_rows], draft_slm=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode)[1:]
    b_t07_ms = [float(r["decode_ms"]) for r in o_t07_b]
    p_t07_ms = [float(r["decode_ms"]) for r in o_t07_p]
    boot_t07 = _paired_cluster_bootstrap_speedup(b_t07_ms, p_t07_ms, null_h0=1.20, n_boot=5000)
    t07_acc = sum(int(r.get("draft_accepted", 0)) for r in o_t07_p) / max(sum(int(r.get("draft_proposed", 0)) for r in o_t07_p), 1)
    t07_summary = {"k_draft": win_k, "alpha_acc": t07_acc, "s_free_t07": boot_t07["speedup"], **boot_t07}
    print(f"[b1c] T=0.7 K={win_k}: S_free={t07_summary['s_free_t07']:.3f}x [{t07_summary['ci95_lo']:.3f},{t07_summary['ci95_hi']:.3f}] alpha={t07_acc:.3f}", flush=True)

    # Structured 32-prompt parity + speedup preview on winner K
    print(f"[b1c] Running 32-prompt structured JSON/CRANE parity & speedup on K={win_k}...", flush=True)
    struct_prompts = _build_structured_32_prompts()
    sb_rows = [{**r, "n_predict": 96, "draft_k": 0, "enable_jump_forward": False, "enable_sparse_lm_head": False} for r in struct_prompts]
    sp_rows = [{**r, "n_predict": 96, "draft_k": win_k, "enable_jump_forward": True, "force_immediate_prefill": False} for r in struct_prompts]
    o_sb = _run_cli_batch(args.target_model, tok_path, [warmup, *sb_rows], head_mode=args.head_mode, draft_head_mode="fp16")[1:]
    o_sp = _run_cli_batch(args.target_model, tok_path, [warmup, *sp_rows], draft_slm=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode)[1:]
    struct_mism = sum(1 for a, b in zip(o_sb, o_sp, strict=True) if a["generated_ids"] != b["generated_ids"])
    boot_st = _paired_cluster_bootstrap_speedup(
        [float(r["decode_ms"]) for r in o_sb],
        [float(r["decode_ms"]) for r in o_sp],
        null_h0=1.65,
        n_boot=5000,
    )
    struct_toks = sum(int(r["n_predict"]) for r in o_sb)
    struct_summary = {
        "k_draft": win_k,
        "v11_tok_s": struct_toks / max(sum(float(r["decode_ms"]) for r in o_sb) / 1000.0, 1e-9),
        "v2_tok_s": struct_toks / max(sum(float(r["decode_ms"]) for r in o_sp) / 1000.0, 1e-9),
        "greedy_mismatches": struct_mism,
        **boot_st,
    }
    print(
        f"[b1c] Structured 32p K={win_k}: S={struct_summary['speedup']:.3f}x [{struct_summary['ci95_lo']:.3f},{struct_summary['ci95_hi']:.3f}] "
        f"p={struct_summary['p_value_gt_h0']:.4f} tok/s={struct_summary['v2_tok_s']:.2f} mismatch={struct_mism}",
        flush=True,
    )

    # kvhist20 greedy parity verification (8 free + 4 structured)
    print(f"[b1c] Verifying kvhist20 greedy parity on K={win_k}...", flush=True)
    kv_b_rows = free_base_rows[:8] + sb_rows[:4]
    kv_p_rows = [
        {"prompt": p["prompt"], "n_predict": 64, "draft_k": win_k, "temp": 0.0, "ignore_eos": True}
        for p in FREE_TEXT_PROMPTS[:8]
    ] + sp_rows[:4]
    o_kv_b = _run_cli_batch(args.target_model, tok_path, [warmup, *kv_b_rows], head_mode=args.head_mode, draft_head_mode="fp16", kv_mode="kvhist20")[1:]
    o_kv_p = _run_cli_batch(args.target_model, tok_path, [warmup, *kv_p_rows], draft_slm=args.draft_model, head_mode=args.head_mode, draft_head_mode=args.draft_head_mode, kv_mode="kvhist20")[1:]
    kv_mism = sum(1 for a, b in zip(o_kv_b, o_kv_p, strict=True) if a["generated_ids"] != b["generated_ids"])
    print(f"[b1c] kvhist20 parity: {kv_mism}/12 mismatches", flush=True)

    holdout_sha_after = _file_sha256(HOLDOUT_MANIFEST)
    assert holdout_sha_after == holdout_sha_before, "Holdout manifest mutated!"

    result: dict[str, Any] = {
        "schema_version": "spherelut_v2_branch1c_spec_pair_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "target_model": str(args.target_model),
        "draft_model": str(args.draft_model),
        "draft_file_gib": round(args.draft_model.stat().st_size / (1024.0**3), 4),
        "head_mode": args.head_mode,
        "draft_head_mode": args.draft_head_mode,
        "quiescence_preflight": quiescence,
        "baseline_free_t0": {"tok_s": base_tok_s, "peak_vram_gib": base_vram},
        "k_sweep": k_results,
        "winner": winner,
        "t07_winner": t07_summary,
        "structured_32p": struct_summary,
        "kvhist20_parity_mismatches": kv_mism,
        "pass_free_gate": bool(
            winner["pass_1a"]
            and winner["greedy_prompt_mismatches"] == 0
            and float(winner["peak_vram_gib"]) <= 6.5
            and kv_mism == 0
            and struct_mism == 0
        ),
        "holdout_manifest_sha256": holdout_sha_after,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(args.out, result)
    print(f"[b1c] Saved Branch 1C report -> {args.out}", flush=True)

    if args.merge_kg0 and KG0_JSON.is_file():
        kg0 = json.loads(KG0_JSON.read_text(encoding="utf-8"))
        if POST_QAT_JSON.is_file():
            pq = json.loads(POST_QAT_JSON.read_text(encoding="utf-8"))
            kg0["post_qat_branch_1b"] = {
                "model_path": pq.get("model_path"),
                "baseline_free_t0_tok_s": (pq.get("baseline_free_t0") or {}).get("tok_s"),
                "grid_results": pq.get("grid_results"),
                "secondary_t07_winner": pq.get("secondary_t07_winner"),
                "secondary_structured_diagnostic": pq.get("secondary_structured_diagnostic"),
                "winner": (pq.get("decision") or {}).get("winner"),
                "pass_1a": bool((pq.get("decision") or {}).get("pass_1a", False)),
            }
        kg0["branch_1c_speculative_pair"] = result
        kg0["decision"] = {
            **kg0.get("decision", {}),
            "zero_shot_branch": "BRANCH_1B_PREFIX_QAT",
            "branch": "BRANCH_1C_SPECULATIVE_PAIR",
            "status_tag": "SELF_SPEC_FALSIFIED",
            "post_qat_pass_1a": False,
            "branch_1c_winner": {
                "draft_model": str(args.draft_model),
                "k_draft": win_k,
                "s_free": winner["s_free"],
                "ci95_lo": winner["ci95_lo"],
                "ci95_hi": winner["ci95_hi"],
                "p_value_gt_120": winner["p_value_gt_120"],
                "alpha_acc": winner["alpha_acc"],
                "peak_vram_gib": winner["peak_vram_gib"],
                "pass_free_gate": result["pass_free_gate"],
            },
        }
        kg0["holdout_manifest_sha256_after"] = holdout_sha_after
        _atomic_write_json(KG0_JSON, kg0)
        print(f"[b1c] Merged SELF_SPEC_FALSIFIED + Branch 1C into {KG0_JSON}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
