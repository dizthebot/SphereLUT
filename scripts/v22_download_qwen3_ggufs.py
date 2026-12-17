"""Phase 2 Milestone M3: Download & SHA-256-Verify Qwen3-14B GGUF Baselines (bartowski imatrix + lossless BF16).

Downloads all four canonical `bartowski/Qwen_Qwen3-14B-GGUF` baselines (`IQ2_XS`, `Q2_K`, `Q4_K_M`,
and lossless `bf16`) from one verified HF commit, checks local SHA-256 digests against the HF LFS
SHA-256 metadata, and writes `results/v2_2/v22_models_gguf_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GGUF_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\gguf")
DEFAULT_MANIFEST = REPO_ROOT / "results" / "v2_2" / "v22_models_gguf_manifest.json"
DEFAULT_HF_REPO = "bartowski/Qwen_Qwen3-14B-GGUF"

TARGETS: dict[str, str] = {
    "llamacpp_iq2_xs": "Qwen_Qwen3-14B-IQ2_XS.gguf",
    "llamacpp_q2_k": "Qwen_Qwen3-14B-Q2_K.gguf",
    "llamacpp_q4_k_m": "Qwen_Qwen3-14B-Q4_K_M.gguf",
    "bf16_ref": "Qwen_Qwen3-14B-bf16.gguf",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download & verify Qwen3-14B GGUF baselines")
    ap.add_argument("--repo-id", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--gguf-dir", type=Path, default=DEFAULT_GGUF_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()

    args.gguf_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(args.repo_id, files_metadata=True)
    rev_sha = str(info.sha)
    sib_map = {s.rfilename: s for s in (info.siblings or [])}

    entries: dict[str, Any] = {}
    for engine_id, fname in TARGETS.items():
        if fname not in sib_map:
            raise FileNotFoundError(f"{fname} not found in {args.repo_id}")
        sib = sib_map[fname]
        expected_sha = str(getattr(sib.lfs, "sha256", "") or "")
        expected_size = int(sib.size or 0)
        dest = args.gguf_dir / fname

        t0 = time.perf_counter()
        if dest.is_file() and dest.stat().st_size == expected_size:
            print(f"[gguf] Found existing {fname} ({expected_size / (1024**3):.3f} GiB), verifying SHA-256 ...", flush=True)
        else:
            print(f"[gguf] Downloading {args.repo_id}/{fname} ({expected_size / (1024**3):.3f} GiB) ...", flush=True)
            hf_hub_download(
                repo_id=args.repo_id,
                filename=fname,
                revision=rev_sha,
                local_dir=str(args.gguf_dir),
            )
            assert dest.is_file(), f"Download missing at {dest}"

        actual_size = dest.stat().st_size
        actual_sha = _sha256_file(dest)
        if expected_size > 0 and actual_size != expected_size:
            raise RuntimeError(f"Size mismatch for {fname}: got {actual_size}, expected {expected_size}")
        if expected_sha and actual_sha.lower() != expected_sha.lower():
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual_sha}, expected {expected_sha}")

        dt = time.perf_counter() - t0
        entries[engine_id] = {
            "hf_repo": args.repo_id,
            "revision_sha": rev_sha,
            "filename": fname,
            "local_path": str(dest),
            "size_bytes": actual_size,
            "size_gib": round(actual_size / (1024**3), 4),
            "sha256": actual_sha,
            "lfs_sha256_verified": bool(expected_sha and actual_sha.lower() == expected_sha.lower()),
        }
        print(
            f"[gguf] VERIFIED {engine_id}: {fname} ({actual_size / (1024**3):.3f} GiB, "
            f"sha256={actual_sha[:16]}...) in {dt:.1f}s",
            flush=True,
        )

    manifest = {
        "schema_version": "spherelut_v2_2_gguf_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_family": args.repo_id,
        "source_revision_sha": rev_sha,
        "imatrix_calibrated": True,
        "models": entries,
    }
    _atomic_write_json(args.manifest, manifest)
    print(f"[gguf] Wrote manifest -> {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
