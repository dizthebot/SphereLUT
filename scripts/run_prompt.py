#!/usr/bin/env python3
"""Thin text prompt wrapper around the zero-Python C++20 `spherelut-cli` executable.

Tokenizes text using a HuggingFace tokenizer (local dir or HF repo ID), invokes
`spherelut-cli --prompt-ids ...` in a subprocess, and decodes the generated token IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _find_cli_binary(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Specified --cli binary not found: {explicit}")
        return explicit
    repo_root = Path(__file__).resolve().parents[1]
    exe_name = "spherelut-cli.exe" if os.name == "nt" else "spherelut-cli"
    candidates = [
        repo_root / "runtime" / "build" / exe_name,
        repo_root / "build" / exe_name,
        repo_root / "build" / "Release" / exe_name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Could not find {exe_name}. Build with runtime/build_runtime.ps1 (Windows) or cmake --build build (Linux/macOS)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a text prompt through standalone spherelut-cli")
    parser.add_argument("--model", type=Path, required=True, help="Path to .slm model binary")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="HuggingFace tokenizer ID or local tokenizer directory (default: Qwen/Qwen2.5-7B)",
    )
    parser.add_argument("--prompt", type=str, required=True, help="Input text prompt")
    parser.add_argument("--backend", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--kv-mode", type=str, default="fp16", choices=["fp16", "kvhist20"])
    parser.add_argument("--head-mode", type=str, default="mips10", choices=["fp16", "mips10"])
    parser.add_argument("--lut-mode", type=str, default="auto", choices=["auto", "fp32", "i16", "i8"])
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-context", type=int, default=0, help="0 = auto")
    parser.add_argument("--no-verify-sha256", action="store_true")
    parser.add_argument("--cli", type=Path, default=None, help="Explicit path to spherelut-cli binary")
    parser.add_argument("--json", action="store_true", help="Emit full JSON result including decoded text")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    cli_bin = _find_cli_binary(args.cli)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    prompt_ids: list[int] = tok.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("Tokenizer produced empty prompt_ids for --prompt")

    cmd: list[str] = [
        str(cli_bin),
        "--model",
        str(args.model),
        "--backend",
        args.backend,
        "--kv-mode",
        args.kv_mode,
        "--head-mode",
        args.head_mode,
        "--lut-mode",
        args.lut_mode,
        "--n-predict",
        str(args.n_predict),
        "--threads",
        str(args.threads),
        "--prompt-ids",
        ",".join(str(x) for x in prompt_ids),
    ]
    if args.max_context > 0:
        cmd.extend(["--max-context", str(args.max_context)])
    if args.no_verify_sha256:
        cmd.append("--no-verify-sha256")
    else:
        cmd.append("--verify-sha256")

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)

    res: dict[str, Any] = json.loads(proc.stdout)
    gen_ids: list[int] = [int(x) for x in res["generated_ids"]]
    decoded: str = tok.decode(gen_ids, skip_special_tokens=False)

    if args.json:
        res["prompt"] = args.prompt
        res["prompt_ids"] = prompt_ids
        res["generated_text"] = decoded
        print(json.dumps(res, indent=2))
    else:
        print(args.prompt + decoded)
        sys.stderr.write(
            f"\n[spherelut] backend={res['backend']} kv={res['kv_mode']} head={res['head_mode']} "
            f"prefill={res['prefill_ms']:.1f}ms gen={res['gen_tok_s']:.2f} tok/s "
            f"active_mem={res['active_mem_gib']:.2f} GiB peak_vram={res['peak_vram_gib']:.2f} GiB\n"
        )


if __name__ == "__main__":
    main()
