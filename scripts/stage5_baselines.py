"""Stage 5.0 Apples-to-Apples llama.cpp Baselines (Qwen2.5-7B & Qwen2.5-3B base GGUFs).

Downloads strictly base-model GGUF files (`Qwen/Qwen2.5-7B` and `Qwen/Qwen2.5-3B` — NEVER -Instruct!),
verifies GGUF metadata headers, runs quiescent `llama-bench.exe` on RTX 4070 Ti SUPER (`-ngl 99`)
and Ryzen 7 9800X3D AVX-512 (`-ngl 0 -t 8`) across pp512/tg128 + context depths S=128, 1024, 4096,
and measures WikiText-2 test perplexity via `llama-perplexity.exe -c 2048` on the exact same
WikiText-2 test text used by `src/lattice_llm/eval_harness.py`.

Persists all raw results atomically and resume-safely to `results/stage5/llama_cpp_baselines.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

from huggingface_hub import hf_hub_download  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_GGUF_DIR = REPO_ROOT / "cache" / "gguf"
OUT_JSON = REPO_ROOT / "results" / "stage5" / "llama_cpp_baselines.json"
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", "llama.cpp"))

# Strictly verified base-model GGUF catalogs (base_model == Qwen/Qwen2.5-7B or Qwen/Qwen2.5-3B)
GGUF_CATALOG: dict[str, list[dict[str, str]]] = {
    "Qwen/Qwen2.5-7B": [
        {
            "quant": "IQ2_XXS",
            "repo_id": "mradermacher/Qwen2.5-7B-i1-GGUF",
            "filename": "Qwen2.5-7B.i1-IQ2_XXS.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "IQ2_XS",
            "repo_id": "mradermacher/Qwen2.5-7B-i1-GGUF",
            "filename": "Qwen2.5-7B.i1-IQ2_XS.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q2_K",
            "repo_id": "mradermacher/Qwen2.5-7B-i1-GGUF",
            "filename": "Qwen2.5-7B.i1-Q2_K.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q2_K_static",
            "repo_id": "mradermacher/Qwen2.5-7B-GGUF",
            "filename": "Qwen2.5-7B.Q2_K.gguf",
            "imatrix": "no",
        },
        {
            "quant": "Q3_K_S",
            "repo_id": "mradermacher/Qwen2.5-7B-i1-GGUF",
            "filename": "Qwen2.5-7B.i1-Q3_K_S.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q4_K_M",
            "repo_id": "mradermacher/Qwen2.5-7B-i1-GGUF",
            "filename": "Qwen2.5-7B.i1-Q4_K_M.gguf",
            "imatrix": "yes",
        },
    ],
    "Qwen/Qwen2.5-3B": [
        {
            "quant": "IQ2_XXS",
            "repo_id": "mradermacher/Qwen2.5-3B-i1-GGUF",
            "filename": "Qwen2.5-3B.i1-IQ2_XXS.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "IQ2_XS",
            "repo_id": "mradermacher/Qwen2.5-3B-i1-GGUF",
            "filename": "Qwen2.5-3B.i1-IQ2_XS.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q2_K",
            "repo_id": "mradermacher/Qwen2.5-3B-i1-GGUF",
            "filename": "Qwen2.5-3B.i1-Q2_K.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q3_K_S",
            "repo_id": "mradermacher/Qwen2.5-3B-i1-GGUF",
            "filename": "Qwen2.5-3B.i1-Q3_K_S.gguf",
            "imatrix": "yes",
        },
        {
            "quant": "Q4_K_M",
            "repo_id": "mradermacher/Qwen2.5-3B-i1-GGUF",
            "filename": "Qwen2.5-3B.i1-Q4_K_M.gguf",
            "imatrix": "yes",
        },
    ],
}

EXPECTED_ARCH_SHAPES: dict[str, dict[str, int]] = {
    "Qwen/Qwen2.5-7B": {
        "block_count": 28,
        "embedding_length": 3584,
        "feed_forward_length": 18944,
        "head_count": 28,
        "head_count_kv": 4,
    },
    "Qwen/Qwen2.5-3B": {
        "block_count": 36,
        "embedding_length": 2048,
        "feed_forward_length": 11008,
        "head_count": 16,
        "head_count_kv": 2,
    },
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_gguf_metadata_subset(gguf_path: Path) -> dict[str, Any]:
    """Minimal zero-dependency GGUF v2/v3 header reader to verify exact base model architecture."""
    meta: dict[str, Any] = {}
    scalar_fmts: dict[int, tuple[str, int]] = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }

    def _read_str(f: Any) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def _skip_val(f: Any, vtype: int) -> Any:
        if vtype in scalar_fmts:
            fmt, sz = scalar_fmts[vtype]
            return struct.unpack(fmt, f.read(sz))[0]
        if vtype == 8:
            return _read_str(f)
        if vtype == 9:
            elem_type, count = struct.unpack("<IQ", f.read(12))
            if elem_type in scalar_fmts:
                _, sz = scalar_fmts[elem_type]
                f.seek(sz * count, os.SEEK_CUR)
            elif elem_type == 8:
                for _ in range(count):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_val(f, elem_type)
            return f"<array[{count}]>"
        raise ValueError(f"Unknown GGUF value type: {vtype}")

    keep_keys = {
        "general.architecture",
        "general.name",
        "general.basename",
        "general.quantization_version",
        "general.file_type",
        "qwen2.block_count",
        "qwen2.embedding_length",
        "qwen2.feed_forward_length",
        "qwen2.attention.head_count",
        "qwen2.attention.head_count_kv",
        "qwen2.context_length",
        "tokenizer.chat_template",
    }

    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta["gguf_version"] = version
        meta["n_tensors"] = n_tensors
        for _ in range(n_kv):
            k = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _skip_val(f, vtype)
            if k in keep_keys:
                if k == "tokenizer.chat_template" and isinstance(val, str):
                    meta[k] = val[:160]
                else:
                    meta[k] = val
    return meta


def verify_base_gguf(gguf_path: Path, model_id: str) -> dict[str, Any]:
    """Verify GGUF matches the exact base Qwen2.5 architecture (never -Instruct)."""
    meta = _read_gguf_metadata_subset(gguf_path)
    name_str = str(meta.get("general.name", "")) + " " + str(meta.get("general.basename", ""))
    if "instruct" in name_str.lower():
        raise RuntimeError(f"REFUSING -Instruct GGUF {gguf_path}: general.name={name_str!r}")
    exp = EXPECTED_ARCH_SHAPES[model_id]
    checks = {
        "block_count": meta.get("qwen2.block_count"),
        "embedding_length": meta.get("qwen2.embedding_length"),
        "feed_forward_length": meta.get("qwen2.feed_forward_length"),
        "head_count": meta.get("qwen2.attention.head_count"),
        "head_count_kv": meta.get("qwen2.attention.head_count_kv"),
    }
    for k, want in exp.items():
        if checks.get(k) != want:
            raise RuntimeError(f"GGUF shape mismatch on {gguf_path} ({model_id}): {k}={checks.get(k)} != {want}")
    return meta


def export_wikitext2_test_file(out_path: Path) -> dict[str, Any]:
    """Export exact WikiText-2 test text matching `eval_harness.py` line 234."""
    from datasets import load_dataset

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt2_text = "\n\n".join(str(x["text"]) for x in wt2_ds)
        out_path.write_text(wt2_text, encoding="utf-8", newline="\n")
    raw = out_path.read_bytes()
    return {
        "path": str(out_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def download_gguf(entry: dict[str, str], dest_dir: Path) -> Path:
    """Download a verified base GGUF directly into cache/gguf/."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_p = dest_dir / entry["filename"]
    if local_p.exists() and local_p.stat().st_size > 100_000_000:
        return local_p
    print(f"[gguf-dl] Downloading {entry['repo_id']} :: {entry['filename']} ...", flush=True)
    p = hf_hub_download(
        repo_id=entry["repo_id"],
        filename=entry["filename"],
        local_dir=str(dest_dir),
    )
    return Path(p)


def run_llama_bench(gguf_path: Path, backend: str, reps: int = 3) -> dict[str, Any]:
    """Run quiescent llama-bench.exe for pp512/tg128 + context depths S=128,1024,4096."""
    bench_exe = str(LLAMA_CPP_DIR / "llama-bench.exe")
    if backend == "gpu_sm89":
        hw_flags = ["-ngl", "99", "-fa", "on"]
        dep_reps = reps
    elif backend == "cpu_avx512":
        hw_flags = ["-ngl", "0", "-t", "8", "-fa", "on"]
        dep_reps = min(reps, 2)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    # 1. Standard pp512 & tg128 at depth 0
    cmd_std = [bench_exe, "-m", str(gguf_path), "-o", "json", "-r", str(reps), "-p", "512", "-n", "128", *hw_flags]
    proc_std = subprocess.run(cmd_std, capture_output=True, text=True, check=True)
    rows_std = json.loads(proc_std.stdout)

    # 2. Context depth sweep: tg128 at S=128, 1024, 4096
    cmd_dep = [
        bench_exe,
        "-m",
        str(gguf_path),
        "-o",
        "json",
        "-r",
        str(dep_reps),
        "-p",
        "0",
        "-n",
        "128",
        "-d",
        "128,1024,4096",
        *hw_flags,
    ]
    proc_dep = subprocess.run(cmd_dep, capture_output=True, text=True, check=True)
    rows_dep = json.loads(proc_dep.stdout)

    summary: dict[str, Any] = {"raw_std": rows_std, "raw_depth": rows_dep}
    for r in rows_std:
        if r.get("n_prompt", 0) == 512 and r.get("n_gen", 0) == 0:
            summary["pp512_tok_s"] = round(float(r["avg_ts"]), 2)
            summary["pp512_std"] = round(float(r["stddev_ts"]), 2)
        elif r.get("n_prompt", 0) == 0 and r.get("n_gen", 0) == 128 and r.get("n_depth", 0) == 0:
            summary["tg128_tok_s"] = round(float(r["avg_ts"]), 2)
            summary["tg128_std"] = round(float(r["stddev_ts"]), 2)
        if "model_size" in r:
            summary["model_size_bytes"] = int(r["model_size"])
            summary["model_n_params"] = int(r["model_n_params"])
    depth_map: dict[str, float] = {}
    for r in rows_dep:
        dep = int(r.get("n_depth", 0))
        if dep in (128, 1024, 4096) and r.get("n_gen", 0) == 128:
            depth_map[f"S{dep}_tg128_tok_s"] = round(float(r["avg_ts"]), 2)
    summary["depth_tg128"] = depth_map
    return summary


def run_llama_perplexity(gguf_path: Path, wt2_file: Path, ctx_size: int = 2048) -> dict[str, Any]:
    """Measure WikiText-2 test perplexity via llama-perplexity."""
    ppl_exe = str(LLAMA_CPP_DIR / "llama-perplexity.exe")
    cmd = [
        ppl_exe,
        "-m",
        str(gguf_path),
        "-f",
        str(wt2_file),
        "-c",
        str(ctx_size),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-b",
        "2048",
        "-ub",
        "512",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_s = round(time.perf_counter() - t0, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")

    # Parse `Final estimate: PPL = 6.7234 +/- 0.04123`
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
    if m_ppl is None:
        # Fallback: last `[N]X.XXXX` chunk printout
        chunks = re.findall(r"\[(\d+)\]([0-9.]+)", combined)
        if not chunks:
            raise RuntimeError(f"Could not parse PPL from llama-perplexity output:\n{combined[-1500:]}")
        ppl_val = float(chunks[-1][1])
        ppl_err = None
    else:
        ppl_val = float(m_ppl.group(1))
        ppl_err = float(m_ppl.group(2))

    m_chunks = re.search(r"calculating perplexity over (\d+) chunks", combined)
    m_toks = re.search(r"(\d+)\s+tokens", combined)
    # Parse GPU VRAM allocation reported by llama.cpp CUDA backend
    m_vram = re.findall(r"CUDA0 model buffer size\s*=\s*([0-9.]+)\s*MiB", combined)
    m_kv = re.findall(r"CUDA0 KV buffer size\s*=\s*([0-9.]+)\s*MiB", combined)

    return {
        "wt2_ppl_llamacpp_c2048": round(ppl_val, 4),
        "wt2_ppl_stderr": round(ppl_err, 5) if ppl_err is not None else None,
        "ctx_size": ctx_size,
        "chunks": int(m_chunks.group(1)) if m_chunks else None,
        "reported_tokens": int(m_toks.group(1)) if m_toks else None,
        "cuda_model_mib": round(float(m_vram[-1]), 2) if m_vram else None,
        "cuda_kv_mib": round(float(m_kv[-1]), 2) if m_kv else None,
        "wall_s": wall_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5.0 Apples-to-Apples llama.cpp GGUF baselines")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-3B"],
        choices=list(GGUF_CATALOG.keys()),
    )
    parser.add_argument("--quants", nargs="*", default=None, help="Optional subset of quant names")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    wt2_info = export_wikitext2_test_file(CACHE_GGUF_DIR / "wikitext2_test.txt")

    payload: dict[str, Any] = {}
    if OUT_JSON.exists():
        try:
            payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    ver_proc = subprocess.run([str(LLAMA_CPP_DIR / "llama-bench.exe"), "--version"], capture_output=True, text=True)
    payload["schema_version"] = "lattice_llm_stage5_llamacpp_v1"
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["llama_cpp_version"] = (ver_proc.stdout + "\n" + ver_proc.stderr).strip()
    payload["wikitext2_file"] = wt2_info
    payload.setdefault("models", {})

    for model_id in args.models:
        payload["models"].setdefault(model_id, {})
        for entry in GGUF_CATALOG[model_id]:
            q_name = entry["quant"]
            if args.quants and q_name not in args.quants:
                continue
            existing = payload["models"][model_id].get(q_name)
            if existing and not args.force and existing.get("perplexity") and existing.get("bench_cpu_avx512"):
                print(f"[skip] {model_id} :: {q_name} already completed", flush=True)
                continue

            gguf_p = download_gguf(entry, CACHE_GGUF_DIR)
            meta = verify_base_gguf(gguf_p, model_id)
            size_bytes = gguf_p.stat().st_size

            print(f"[bench-gpu] {model_id} :: {q_name} ({size_bytes / (1024**3):.3f} GiB) ...", flush=True)
            b_gpu = run_llama_bench(gguf_p, "gpu_sm89", reps=args.reps)
            print(
                f"  GPU sm_89: pp512={b_gpu.get('pp512_tok_s')} tok/s | "
                f"tg128={b_gpu.get('tg128_tok_s')} tok/s | depths={b_gpu.get('depth_tg128')}",
                flush=True,
            )

            print(f"[bench-cpu] {model_id} :: {q_name} (9800X3D AVX-512 -t 8) ...", flush=True)
            b_cpu = run_llama_bench(gguf_p, "cpu_avx512", reps=args.reps)
            print(
                f"  CPU 9800X3D: pp512={b_cpu.get('pp512_tok_s')} tok/s | "
                f"tg128={b_cpu.get('tg128_tok_s')} tok/s | depths={b_cpu.get('depth_tg128')}",
                flush=True,
            )

            print(f"[ppl] {model_id} :: {q_name} WikiText-2 c=2048 ...", flush=True)
            ppl = run_llama_perplexity(gguf_p, Path(wt2_info["path"]), ctx_size=2048)
            print(
                f"  WT2 PPL={ppl['wt2_ppl_llamacpp_c2048']} +/- {ppl['wt2_ppl_stderr']} | "
                f"VRAM model={ppl['cuda_model_mib']} MiB | {ppl['wall_s']}s",
                flush=True,
            )

            n_params = b_gpu.get("model_n_params") or (7_615_616_512 if "7B" in model_id else 3_085_938_688)
            bpw_total = round((size_bytes * 8.0) / float(n_params), 4)

            payload["models"][model_id][q_name] = {
                "repo_id": entry["repo_id"],
                "filename": entry["filename"],
                "imatrix": entry["imatrix"] == "yes",
                "file_size_bytes": size_bytes,
                "file_size_gib": round(size_bytes / (1024**3), 4),
                "model_n_params": n_params,
                "bpw_total_file": bpw_total,
                "gguf_metadata": meta,
                "bench_gpu_sm89": b_gpu,
                "bench_cpu_avx512": b_cpu,
                "perplexity": ppl,
            }
            _atomic_write_json(OUT_JSON, payload)

    print(f"[DONE] Saved llama.cpp baselines to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
