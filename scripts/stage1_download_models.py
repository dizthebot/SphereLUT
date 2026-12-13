"""Download ungated 1B-3B BF16 models for Stage 1 and emit results/models_manifest.json."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Must be set before importing huggingface_hub so Xet transport is disabled on Windows.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "results" / "models_manifest.json"

TARGET_MODELS: list[dict[str, str]] = [
    {
        "repo_id": "Qwen/Qwen2.5-1.5B",
        "role": "primary_fast_sweep",
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B",
        "role": "stress_test_36L",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B",
        "role": "cross_family_ungated",
    },
]

OPTIONAL_GATED_MODEL = "meta-llama/Llama-3.2-1B"

# Exclude non-PyTorch weights (ONNX/GGUF/Flax/TF/original duplicate .pth) to stay lean & fast.
IGNORE_PATTERNS = [
    "*.onnx",
    "*.onnx_data",
    "*.gguf",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "original/*",
    "onnx/*",
]


def _resolve_file_size(path: Path) -> int:
    """Return real target byte size (following symlinks/junctions cleanly on Windows)."""
    try:
        return path.resolve().stat().st_size
    except OSError:
        return path.stat().st_size


def _summarize_snapshot(repo_id: str, role: str, snapshot_dir: Path, api: HfApi) -> dict[str, Any]:
    commit_sha = snapshot_dir.name
    try:
        info = api.model_info(repo_id)
        if info.sha:
            commit_sha = str(info.sha)
    except Exception:
        pass

    config_path = snapshot_dir / "config.json"
    config_summary: dict[str, Any] = {}
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "model_type",
            "architectures",
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "max_position_embeddings",
            "torch_dtype",
            "tie_word_embeddings",
        ):
            if key in cfg:
                config_summary[key] = cfg[key]

    safetensors_files: list[dict[str, Any]] = []
    total_bytes = 0
    file_count = 0
    for item in sorted(snapshot_dir.rglob("*")):
        if item.is_file():
            sz = _resolve_file_size(item)
            total_bytes += sz
            file_count += 1
            if item.suffix == ".safetensors":
                safetensors_files.append(
                    {
                        "name": str(item.relative_to(snapshot_dir)).replace("\\", "/"),
                        "size_bytes": sz,
                    }
                )

    verified = config_path.is_file() and len(safetensors_files) > 0 and all(
        f["size_bytes"] > 0 for f in safetensors_files
    )
    return {
        "repo_id": repo_id,
        "role": role,
        "revision_sha": commit_sha,
        "snapshot_path": str(snapshot_dir.resolve()),
        "file_count": file_count,
        "safetensors_files": safetensors_files,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024**3), 4),
        "config_summary": config_summary,
        "verified": verified,
    }


def _check_optional_gated(api: HfApi) -> dict[str, Any]:
    token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if not token_present:
        return {
            "repo_id": OPTIONAL_GATED_MODEL,
            "hf_token_env_present": False,
            "accessible": False,
            "status": "skipped_no_hf_token",
        }
    try:
        info = api.model_info(OPTIONAL_GATED_MODEL)
        return {
            "repo_id": OPTIONAL_GATED_MODEL,
            "hf_token_env_present": True,
            "accessible": True,
            "revision_sha": str(info.sha) if info.sha else None,
            "status": "accessible_not_downloaded",
        }
    except Exception as exc:
        return {
            "repo_id": OPTIONAL_GATED_MODEL,
            "hf_token_env_present": True,
            "accessible": False,
            "status": f"inaccessible:{type(exc).__name__}",
        }


def main() -> None:
    api = HfApi()
    entries: list[dict[str, Any]] = []
    for spec in TARGET_MODELS:
        repo_id = spec["repo_id"]
        role = spec["role"]
        print(f"[download] {repo_id} ({role}) ...", flush=True)
        local_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                ignore_patterns=IGNORE_PATTERNS,
            )
        )
        summary = _summarize_snapshot(repo_id, role, local_dir, api)
        print(
            f"[verified={summary['verified']}] {repo_id} @ {summary['revision_sha'][:12]} "
            f"({summary['total_size_gb']:.3f} GiB, {len(summary['safetensors_files'])} safetensors)",
            flush=True,
        )
        entries.append(summary)

    optional_gated = _check_optional_gated(api)

    manifest = {
        "schema_version": "lattice_llm_models_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET", ""),
        "models": entries,
        "optional_gated": optional_gated,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, MANIFEST_PATH)
    print(f"[manifest] wrote {MANIFEST_PATH}", flush=True)

    missing = [m["repo_id"] for m in entries if not m["verified"]]
    if missing:
        raise SystemExit(f"Verification failed for models: {missing}")


if __name__ == "__main__":
    main()
