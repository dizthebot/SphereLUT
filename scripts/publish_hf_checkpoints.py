#!/usr/bin/env python3
"""Verify SHA-256 digests and upload SphereLUT `.slm` checkpoints to HuggingFace Hub.

Usage:
  1. Authenticate once: `hf auth login` (or `huggingface-cli login`)
  2. Dry-run verify:    `python scripts/publish_hf_checkpoints.py --slm-dir <dir> --dry-run`
  3. Upload subset:     `python scripts/publish_hf_checkpoints.py --slm-dir results/v2 --only qwen25_0p5b_k4_8st_distill7b.slm`
  4. Upload all:        `python scripts/publish_hf_checkpoints.py --slm-dir <dir>`
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_DIR = REPO_ROOT / "hf"
DEFAULT_REPO_ID = "jdendres93/SphereLUT-Qwen2.5"


def parse_checksums(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, fname = line.split(maxsplit=1)
        items.append((fname.strip(), digest.strip().lower()))
    return items


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_slm_path(slm_dir: Path, fname: str) -> Path | None:
    direct = slm_dir / fname
    if direct.is_file():
        return direct
    matches = sorted(p for p in slm_dir.rglob(fname) if p.is_file())
    return matches[0] if matches else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload SphereLUT .slm checkpoints to HuggingFace Hub")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--hf-dir", type=Path, default=HF_DIR, help="Directory containing README.md and SHA256SUMS.txt")
    parser.add_argument("--slm-dir", type=Path, required=True, help="Directory (searched recursively) containing the .slm file(s) to upload")
    parser.add_argument("--version", type=str, default="v2.2.0", help="Release version label for HF commit messages")
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Optional subset of checkpoint filenames to verify & upload")
    parser.add_argument("--skip-hash", action="store_true", help="Skip pre-upload SHA-256 check (not recommended)")
    parser.add_argument("--dry-run", action="store_true", help="Verify files and hashes without uploading")
    args = parser.parse_args()

    sums_path = args.hf_dir / "SHA256SUMS.txt"
    readme_path = args.hf_dir / "README.md"
    expected = parse_checksums(sums_path)
    if args.only:
        want = set(args.only)
        expected = [(fn, sha) for fn, sha in expected if fn in want]
        unknown = want - {fn for fn, _ in expected}
        if unknown:
            print(f"ERROR: unknown --only checkpoint(s) not in {sums_path}: {sorted(unknown)}", file=sys.stderr)
            sys.exit(1)

    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for fn, _ in expected:
        p = resolve_slm_path(args.slm_dir, fn)
        if p is None:
            missing.append(fn)
        else:
            resolved[fn] = p
    if missing:
        print(f"ERROR: missing .slm files under {args.slm_dir}: {missing}", file=sys.stderr)
        sys.exit(1)

    if not args.skip_hash:
        for fn, exp_sha in expected:
            p = resolved[fn]
            print(f"[hash] Verifying {fn} ({p.stat().st_size / (1024**3):.2f} GiB)...", flush=True)
            got = sha256_file(p)
            if got != exp_sha:
                print(f"ERROR: SHA-256 mismatch for {fn}: expected {exp_sha}, got {got}", file=sys.stderr)
                sys.exit(2)
        print(f"[hash] All {len(expected)} .slm SHA-256 digest(s) verified!", flush=True)

    if args.dry_run:
        print(f"[dry-run] Ready to upload README.md, SHA256SUMS.txt, and {len(expected)} .slm files to {args.repo_id}.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for local_p, path_in_repo in [(readme_path, "README.md"), (sums_path, "SHA256SUMS.txt")]:
        print(f"[upload] {path_in_repo} -> {args.repo_id}", flush=True)
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=path_in_repo,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Update {path_in_repo} for SphereLUT {args.version}",
        )
    for fn, _ in expected:
        p = resolved[fn]
        print(f"[upload] {fn} ({p.stat().st_size / (1024**3):.2f} GiB) -> {args.repo_id}", flush=True)
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=fn,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {fn} (SphereLUT {args.version}, SHA-256 verified)",
        )
    print(f"[done] Uploaded all checkpoints cleanly to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
