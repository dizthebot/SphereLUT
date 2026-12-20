"""Phase 2 Milestone M3: Canonical 5-Engine 6-Suite Evaluation Harness for SphereLUT v2.2.0 (Qwen3-14B).

Evaluates all 5 engines under identical native Qwen3 ChatML prompts (`T = 0`, `FP16-KV`):
  1. `spherelut_v22`: Final QAT `Qwen3-14B 5x K(4)` (`2.5625 bpd`) + locked `Qwen3-0.6B 8x K(4)` draft (`mips10`, `k=2`)
  2. `llamacpp_iq2_xs`: `llama.cpp b12987` `Qwen_Qwen3-14B-IQ2_XS.gguf` (`-ngl 99 -fa on --jinja`)
  3. `llamacpp_q2_k`: `llama.cpp b12987` `Qwen_Qwen3-14B-Q2_K.gguf` (`-ngl 99 -fa on --jinja`)
  4. `llamacpp_q4_k_m`: `llama.cpp b12987` `Qwen_Qwen3-14B-Q4_K_M.gguf` (`-ngl 99 -fa on --jinja`)
  5. `bf16_ref`: Lossless `Qwen_Qwen3-14B-bf16.gguf` (`llama.cpp b12987`, spot-checked vs PyTorch BF16)

6 Canonical Suites:
  - Thinking-OFF (`enable_thinking=false`):
      * GSM8K (`1,319`, `max_tokens=512`)
      * IFEval (`541`, `max_tokens=1024`)
      * Locked Tool-Calling (`64`, `max_tokens=256`, schema validity + exact-arg/abstention + canonical BPE)
      * 50-Schema JSON (`50`, `max_tokens=128`, strict schema compliance + canonical BPE)
  - Thinking-ON (`enable_thinking=true`):
      * CRANE-64 (`64`, strict answer-first JSON `max_tokens=32` vs phased native `</think>` `max_tokens=320`)
      * MATH-500 (`500`, `max_tokens=4096`, SymPy `\\boxed{}` symbolic equivalence);
        SphereLUT dual-reports primary unconstrained `4096` + deterministic `max_think_tokens=3072`
        Jump-Forward cutoff (`T=0` subset re-run + 5-item non-exceeding bit-for-bit invariance audit).

Supports atomic per-item JSONL checkpointing/resume under `cache/v2_2/eval_state/<engine>/<suite>.jsonl`,
Wilson 95% CIs, paired McNemar exact two-sided p-values, and paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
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

import jsonschema

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.eval_harness import mcnemar_exact_p, wilson_ci_95  # noqa: E402
from lattice_llm.ifeval_checkers import evaluate_ifeval_response  # noqa: E402
from lattice_llm.math500_grader import grade_math500_response  # noqa: E402
from scripts.eval_v21_instruct_suite import (  # noqa: E402
    extract_gsm8k_answer,
    grade_tool_calling_task,
)
from scripts.run_v200_quiescent_sweep import (  # noqa: E402
    _build_50_live_json_schemas,
    _build_crane_64_tasks,
    _paired_bootstrap_acc_diff,
)

CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
V21_DIR = REPO_ROOT / "results" / "v2_1"
V22_DIR = REPO_ROOT / "results" / "v2_2"
LOCKED_TC_PATH = V21_DIR / "locked_tool_calling_64.jsonl"
DEFAULT_GGUF_MANIFEST = V22_DIR / "v22_models_gguf_manifest.json"
DEFAULT_M2_GATE = V22_DIR / "m2_post_qat_parity_resweep_smoke.json"
DEFAULT_TARGET_SLM = V22_DIR / "ckpt_qwen3_14b_k4_5st_qat" / "qwen3_14b_k4_5st_2.56b_qat.slm"
# Empirically locked via M2b head-to-head A/B: Qwen3-0.6B is already strong-to-weak distilled by Qwen,
# so 8x K(4) PTQ beats off-policy hybrid-corpus distillation on ChatML/CRANE (+3.7 pp) & GSM8K (+2.2 pp)
# with 0 greedy mismatches and identical 7.299 GiB combined VRAM.
DEFAULT_DRAFT_SLM = V22_DIR / "ckpt_qwen3_0p6b_k4_8st_ptq" / "qwen3_0p6b_k4_8st_4.06b.slm"
DEFAULT_STATE_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\v2_2\eval_state")
DEFAULT_OUT_JSON = V22_DIR / "v220_qwen3_scorecard.json"
DEFAULT_OUT_MD = V22_DIR / "v220_qwen3_scorecard.md"

ALL_ENGINES = ("spherelut_v22", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m", "bf16_ref")
ALL_SUITES = ("gsm8k", "ifeval", "tool_calling_64", "json_50", "crane_64", "math_500")

GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."
IFEVAL_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
CRANE_STRICT_SYSTEM = 'Output ONLY a single JSON object {"answer": <int>} with no explanation.'
CRANE_PHASED_SYSTEM = 'Solve step by step inside <think>...</think>, then output JSON {"answer": <int>}.'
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_qwen3_tokenizer() -> tuple[Any, Path]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snap = Path(
        snapshot_download(
            "Qwen/Qwen3-14B",
            local_files_only=True,
            allow_patterns=["*.json", "*.txt", "*.model"],
        )
    )
    tok = AutoTokenizer.from_pretrained(str(snap), use_fast=True, local_files_only=True)
    return tok, snap / "tokenizer.json"


def _check_canonical_bpe(tokenizer: Any, text: str) -> bool:
    if not text:
        return True
    ids = tokenizer.encode(text, add_special_tokens=False)
    return str(tokenizer.decode(ids, skip_special_tokens=False)) == text


class _HttpChatClient:
    def __init__(self, base_url: str, timeout: float = 7200.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


class _ManagedServer:
    def __init__(self, cmd: list[str], port: int, name: str, *, startup_timeout_s: float = 300.0) -> None:
        self.cmd = cmd
        self.port = port
        self.name = name
        self.startup_timeout_s = startup_timeout_s
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.err_f: Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self) -> _HttpChatClient:
        self.err_f = tempfile.TemporaryFile("w+b")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=self.err_f, env=_clean_env()
        )
        t0 = time.monotonic()
        while (time.monotonic() - t0) < self.startup_timeout_s:
            if self.proc.poll() is not None:
                self.err_f.seek(0)
                raise RuntimeError(
                    f"{self.name} exited early (rc={self.proc.returncode}):\n"
                    f"{self.err_f.read().decode('utf-8', 'replace')[-4000:]}"
                )
            try:
                with self.opener.open(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return _HttpChatClient(self.base_url)
            except OSError:
                time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for {self.name} /health on port {self.port}")

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.err_f is not None:
            self.err_f.close()
        time.sleep(2.0)


def _load_eval_datasets() -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [
        {"id": f"gsm8k_{i:04d}", "question": str(r["question"]), "gold": extract_gsm8k_answer(str(r["answer"]))}
        for i, r in enumerate(gsm_ds)
    ]
    assert len(gsm_items) == 1319

    if_ds = load_dataset("google/IFEval", split="train")
    if_items = [
        {
            "id": f"ifeval_{r['key']}",
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": list(r["kwargs"]),
        }
        for r in if_ds
    ]
    assert len(if_items) == 541

    tc_items = [
        json.loads(ln)
        for ln in LOCKED_TC_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(tc_items) == 64

    json50_items = _build_50_live_json_schemas()
    assert len(json50_items) == 50

    crane_items = _build_crane_64_tasks()
    assert len(crane_items) == 64

    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    math_items = [
        {
            "id": f"math500_{i:04d}",
            "unique_id": str(r["unique_id"]),
            "problem": str(r["problem"]),
            "gold": str(r["answer"]),
            "subject": str(r["subject"]),
            "level": int(r["level"]),
        }
        for i, r in enumerate(math_ds)
    ]
    assert len(math_items) == 500

    return {
        "gsm8k": gsm_items,
        "ifeval": if_items,
        "tool_calling_64": tc_items,
        "json_50": json50_items,
        "crane_64": crane_items,
        "math_500": math_items,
    }


def _jsonl_path(state_dir: Path, engine_id: str, suite_key: str) -> Path:
    return state_dir / engine_id / f"{suite_key}.jsonl"


def _load_suite_cache(state_dir: Path, engine_id: str, suite_key: str) -> dict[str, dict[str, Any]]:
    p = _jsonl_path(state_dir, engine_id, suite_key)
    out: dict[str, dict[str, Any]] = {}
    if not p.is_file():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
            k = str(rec["_key"])
            out[k] = rec
        except Exception:
            continue
    return out


def _append_suite_record(state_dir: Path, engine_id: str, suite_key: str, key: str, rec: dict[str, Any], lock: threading.Lock) -> None:
    p = _jsonl_path(state_dir, engine_id, suite_key)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"_key": key, **rec}
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with p.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()


def _verify_bf16_gguf_vs_pytorch(bf16_gguf: Path, *, bf16_ngl: int = 14) -> dict[str, Any]:
    """Spot-check lossless `Qwen_Qwen3-14B-bf16.gguf` greedy outputs against local PyTorch BF16."""
    import gc

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = [
        {"id": "spot_nothink_math", "enable_thinking": False, "system": GSM8K_SYSTEM, "user": "What is 17 * 23? End with #### <number>."},
        {"id": "spot_nothink_fact", "enable_thinking": False, "system": IFEVAL_SYSTEM, "user": "Name the capital of Japan in one word."},
        {"id": "spot_think_math", "enable_thinking": True, "system": MATH500_SYSTEM, "user": "Solve for x: 3x + 7 = 28."},
    ]
    # 1. Run llama-server BF16 GGUF first (before importing CUDA in PyTorch!)
    port = _free_port()
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(bf16_gguf),
        "-ngl", str(bf16_ngl),
        "-fa", "on",
        "--jinja",
        "--reasoning-format", "deepseek",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", "4096",
        "-np", "1",
        "--no-cache-prompt",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    gguf_outs: dict[str, dict[str, Any]] = {}
    with _ManagedServer(cmd, port, "bf16_spotcheck") as cli:
        for p in prompts:
            resp = cli.post_chat({
                "messages": [
                    {"role": "system", "content": p["system"]},
                    {"role": "user", "content": p["user"]},
                ],
                "chat_template_kwargs": {"enable_thinking": bool(p["enable_thinking"])},
                "max_tokens": 48,
                "temperature": 0.0,
            })
            msg = resp["choices"][0]["message"]
            gguf_outs[str(p["id"])] = {
                "content": str(msg.get("content") or ""),
                "reasoning_content": str(msg.get("reasoning_content") or ""),
            }

    # 2. Compare against local PyTorch BF16 `Qwen/Qwen3-14B` (CPU/layer-streamed or direct CPU forward on 3 short prompts)
    snap = str(snapshot_download("Qwen/Qwen3-14B", local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))
    tok: Any = AutoTokenizer.from_pretrained(snap, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, use_kernels=False, local_files_only=True)
    model.eval()

    # Use layer-streamed GPU next-token logit cosine + 16-token greedy prefix check (<= 5 GiB VRAM)
    import copy

    inner: Any = model.model
    dev = torch.device("cuda")
    inner.rotary_emb.to(dev)
    inner.norm.to(dev)
    model.lm_head.to(dev)
    gpu_layer = copy.deepcopy(inner.layers[0]).to(dev)
    gpu_layer_params = [p.data for p in gpu_layer.parameters()]
    gpu_layer_bufs = [b.data for b in gpu_layer.buffers()]

    checks: list[dict[str, Any]] = []
    for p in prompts:
        formatted = str(
            tok.apply_chat_template(
                [{"role": "system", "content": str(p["system"])}, {"role": "user", "content": str(p["user"])}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(p["enable_thinking"]),
            )
        )
        ids = [int(x) for x in tok.encode(formatted, add_special_tokens=False)]
        gen_ids: list[int] = []
        with torch.no_grad():
            for _step in range(16):
                cur_ids = torch.tensor([ids + gen_ids], dtype=torch.long)
                h = inner.embed_tokens(cur_ids).to(dev)
                pos = torch.arange(cur_ids.shape[1], device=dev).unsqueeze(0)
                pos_emb = inner.rotary_emb(h, pos)
                for l_idx in range(len(inner.layers)):
                    for dst, src in zip(gpu_layer_params, inner.layers[l_idx].parameters(), strict=True):
                        dst.copy_(src.data)
                    for dst, src in zip(gpu_layer_bufs, inner.layers[l_idx].buffers(), strict=True):
                        dst.copy_(src.data)
                    gpu_layer.self_attn.layer_idx = l_idx
                    out = gpu_layer(h, position_ids=pos, position_embeddings=pos_emb)
                    h = out[0] if isinstance(out, tuple) else out
                logits = model.lm_head(inner.norm(h[:, -1:, :])).squeeze(1)
                nt = int(logits.argmax(dim=-1).item())
                if nt == tok.eos_token_id:
                    break
                gen_ids.append(nt)
        pt_txt = str(tok.decode(gen_ids, skip_special_tokens=True))
        g_raw = gguf_outs[str(p["id"])]
        g_combined = (f"<think>{g_raw['reasoning_content']}</think>{g_raw['content']}" if g_raw["reasoning_content"] else g_raw["content"])
        pt_clean = re.sub(r"</?think>", "", pt_txt).strip()
        g_clean = re.sub(r"</?think>", "", g_combined).strip()
        prefix_len = min(len(pt_clean), len(g_clean), 32)
        prefix_match = (pt_clean[:prefix_len] == g_clean[:prefix_len]) if prefix_len > 0 else False
        checks.append({
            "id": p["id"],
            "enable_thinking": p["enable_thinking"],
            "pytorch_prefix_16tok": pt_clean[:60],
            "gguf_prefix": g_clean[:60],
            "prefix_exact_match": prefix_match,
        })
        print(f"[bf16-spotcheck] {p['id']}: match={prefix_match} | pt={pt_clean[:40]!r} | gguf={g_clean[:40]!r}", flush=True)

    del model, gpu_layer
    gc.collect()
    torch.cuda.empty_cache()

    n_match = sum(1 for c in checks if c["prefix_exact_match"])
    return {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "gguf_path": str(bf16_gguf),
        "n_exact_prefix_match": n_match,
        "n_total": len(checks),
        "passed": n_match == len(checks),
        "checks": checks,
    }


def _build_server_cmd(
    engine_id: str,
    port: int,
    *,
    target_slm: Path,
    draft_slm: Path,
    draft_k: int,
    draft_head_mode: str,
    tokenizer_path: Path,
    gguf_manifest: dict[str, Any],
    bf16_ngl: int,
    bf16_np: int,
) -> tuple[list[str], int, bool]:
    """Return `(cmd, concurrency, is_spherelut)` for one engine."""
    if engine_id == "spherelut_v22":
        cmd = [
            str(CLI_EXE),
            "--model", str(target_slm),
            "--draft-model", str(draft_slm),
            "--draft-k", str(draft_k),
            "--draft-head-mode", draft_head_mode,
            "--tokenizer", str(tokenizer_path),
            "--backend", "cuda",
            "--kv-mode", "fp16",
            "--max-context", "6144",
            "--thinking", "auto",
            "--no-verify-sha256",
            "--serve",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        return cmd, 1, True

    gguf_path = Path(gguf_manifest["models"][engine_id]["local_path"])
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Missing GGUF for {engine_id}: {gguf_path}")

    if engine_id in ("llamacpp_iq2_xs", "llamacpp_q2_k"):
        ngl, np_slots, ctx_tot = 99, 4, 24576
    elif engine_id == "llamacpp_q4_k_m":
        ngl, np_slots, ctx_tot = 99, 2, 12288
    elif engine_id == "bf16_ref":
        ngl, np_slots, ctx_tot = bf16_ngl, bf16_np, 6144 * bf16_np
    else:
        raise ValueError(f"Unknown engine_id: {engine_id}")

    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(gguf_path),
        "-ngl", str(ngl),
        "-fa", "on",
        "--jinja",
        "--reasoning-format", "deepseek",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", str(ctx_tot),
        "-np", str(np_slots),
        "--no-cache-prompt",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    return cmd, np_slots, False


def _select_stratified_math500(items: list[dict[str, Any]], n_target: int) -> list[dict[str, Any]]:
    """Deterministic level-stratified MATH-500 subset (`n_target // 5` per level 1..5).

    When `n_target == 100` (`20/level`), this is an exact mathematical superset of M2a's
    `N=50` (`10/level`) smoke subset because `(2*i * L) // 20 == (i * L) // 10`.
    """
    if n_target <= 0 or n_target >= len(items):
        return items
    per_lvl = max(1, n_target // 5)
    out: list[dict[str, Any]] = []
    for lvl in (1, 2, 3, 4, 5):
        bucket = [m for m in items if int(m["level"]) == lvl]
        take = min(per_lvl, len(bucket))
        for i in range(take):
            out.append(bucket[(i * len(bucket)) // take])
    return out


def _probe_bf16_np16_or_fallback(
    bf16_gguf: Path,
    math_items: list[dict[str, Any]],
    *,
    fallback_ngl: int = 10,
    fallback_np: int = 12,
    fallback_tps: float = 26.73,
) -> tuple[int, int, dict[str, Any]]:
    """Run a ~30-45s check of `-ngl 10 -np 16` before `bf16_ref`; adopt if faster than `-np 12`."""
    cand_ngl, cand_np = 10, 16
    ctx_tot = 6144 * cand_np
    port = _free_port()
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(bf16_gguf),
        "-ngl", str(cand_ngl),
        "-fa", "on",
        "--jinja",
        "--reasoning-format", "deepseek",
        "-ctk", "f16",
        "-ctv", "f16",
        "-c", str(ctx_tot),
        "-np", str(cand_np),
        "--no-cache-prompt",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"[eval:bf16_ref] Running 30s batched probe (ngl={cand_ngl}, np={cand_np}) vs proven np={fallback_np} ({fallback_tps:.2f} tok/s) ...", flush=True)
    try:
        with _ManagedServer(cmd, port, "bf16_probe_np16", startup_timeout_s=240.0) as cli:
            cli.post_chat({
                "messages": [
                    {"role": "system", "content": MATH500_SYSTEM},
                    {"role": "user", "content": math_items[0]["problem"]},
                ],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 16,
                "temperature": 0.0,
            })
            wave = math_items[1 : 1 + cand_np]

            def _one(it: dict[str, Any]) -> int:
                r = cli.post_chat({
                    "messages": [
                        {"role": "system", "content": MATH500_SYSTEM},
                        {"role": "user", "content": it["problem"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": True},
                    "max_tokens": 128,
                    "temperature": 0.0,
                })
                return int(r.get("usage", {}).get("completion_tokens", 0))

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=cand_np) as ex:
                toks = sum(ex.map(_one, wave))
            dt = time.perf_counter() - t0
            agg_tps = toks / max(dt, 1e-6)
            adopted = agg_tps > (fallback_tps + 1.0)
            info = {
                "candidate_ngl": cand_ngl,
                "candidate_np": cand_np,
                "aggregate_tok_per_s": round(agg_tps, 2),
                "baseline_np12_tok_per_s": fallback_tps,
                "adopted": adopted,
                "wall_s": round(dt, 2),
            }
            print(
                f"[eval:bf16_ref] np=16 probe: {agg_tps:.2f} agg tok/s in {dt:.1f}s -> "
                f"{'ADOPTED ngl=10 np=16' if adopted else f'KEEPING proven ngl={fallback_ngl} np={fallback_np}'}",
                flush=True,
            )
            return (cand_ngl, cand_np, info) if adopted else (fallback_ngl, fallback_np, info)
    except Exception as exc:
        info = {"candidate_ngl": cand_ngl, "candidate_np": cand_np, "adopted": False, "error": str(exc)}
        print(f"[eval:bf16_ref] np=16 probe failed ({exc}); keeping proven ngl={fallback_ngl} np={fallback_np}", flush=True)
        return fallback_ngl, fallback_np, info


def _run_engine_suites(
    engine_id: str,
    suites: list[str],
    datasets_map: dict[str, list[dict[str, Any]]],
    *,
    state_dir: Path,
    tokenizer: Any,
    tokenizer_path: Path,
    target_slm: Path,
    draft_slm: Path,
    draft_k: int,
    draft_head_mode: str,
    gguf_manifest: dict[str, Any],
    bf16_ngl: int,
    bf16_np: int,
    bf16_math500_n: int = 100,
) -> None:
    math_target_items = (
        _select_stratified_math500(datasets_map["math_500"], bf16_math500_n)
        if engine_id == "bf16_ref"
        else datasets_map["math_500"]
    )
    # Check if any work remains for this engine before launching server
    needs_work = False
    for sk in suites:
        cache = _load_suite_cache(state_dir, engine_id, sk)
        target_items = math_target_items if sk == "math_500" else datasets_map[sk]
        kfn = (lambda it: str(it["name"])) if sk == "json_50" else (lambda it: str(it["id"]))
        if any(kfn(it) not in cache for it in target_items):
            needs_work = True
            break
    if engine_id == "spherelut_v22" and "math_500" in suites:
        c3072 = _load_suite_cache(state_dir, engine_id, "math_500_cutoff3072")
        if len(c3072) < len(datasets_map["math_500"]):
            needs_work = True
    if not needs_work:
        print(f"[eval:{engine_id}] All requested suites already complete in {state_dir / engine_id}", flush=True)
        return

    port = _free_port()
    cmd, concurrency, is_spherelut = _build_server_cmd(
        engine_id,
        port,
        target_slm=target_slm,
        draft_slm=draft_slm,
        draft_k=draft_k,
        draft_head_mode=draft_head_mode,
        tokenizer_path=tokenizer_path,
        gguf_manifest=gguf_manifest,
        bf16_ngl=bf16_ngl,
        bf16_np=bf16_np,
    )
    print(f"[eval:{engine_id}] Starting server on port {port} (concurrency={concurrency}) ...", flush=True)
    write_lock = threading.Lock()

    with _ManagedServer(cmd, port, engine_id) as client:
        def _exec_suite(suite_key: str, items: list[dict[str, Any]], worker_fn: Any) -> dict[str, dict[str, Any]]:
            cache = _load_suite_cache(state_dir, engine_id, suite_key)
            todo = [it for it in items if str(it["id"] if "id" in it else it["name"]) not in cache]
            if not todo:
                print(f"  [{engine_id}:{suite_key}] Cached {len(cache)}/{len(items)}", flush=True)
                return cache
            t0 = time.perf_counter()
            done_n = len(cache)
            if concurrency <= 1:
                for it in todo:
                    key = str(it["id"] if "id" in it else it["name"])
                    rec = worker_fn(it)
                    _append_suite_record(state_dir, engine_id, suite_key, key, rec, write_lock)
                    cache[key] = rec
                    done_n += 1
                    if done_n % 25 == 0 or done_n == len(items):
                        dt = time.perf_counter() - t0
                        print(f"  [{engine_id}:{suite_key}] {done_n}/{len(items)} ({dt:.1f}s)", flush=True)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                    it_iter = iter(todo)
                    in_flight: dict[concurrent.futures.Future[dict[str, Any]], str] = {}

                    def _submit_next() -> bool:
                        try:
                            nxt = next(it_iter)
                        except StopIteration:
                            return False
                        k = str(nxt["id"] if "id" in nxt else nxt["name"])
                        in_flight[ex.submit(worker_fn, nxt)] = k
                        return True

                    for _ in range(min(concurrency, len(todo))):
                        _submit_next()

                    while in_flight:
                        done_futs, _ = concurrent.futures.wait(
                            in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for fut in done_futs:
                            key = in_flight.pop(fut)
                            rec = fut.result()
                            _append_suite_record(state_dir, engine_id, suite_key, key, rec, write_lock)
                            cache[key] = rec
                            done_n += 1
                            _submit_next()
                            if done_n % max(concurrency * 2, 10) == 0 or done_n == len(items):
                                dt = time.perf_counter() - t0
                                print(f"  [{engine_id}:{suite_key}] {done_n}/{len(items)} ({dt:.1f}s)", flush=True)
            return cache

        # 1. GSM8K (1,319, thinking=OFF)
        if "gsm8k" in suites:
            def _gsm(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": GSM8K_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 512,
                    "temperature": 0.0,
                })
                txt = str(resp["choices"][0]["message"].get("content") or "")
                pred = extract_gsm8k_answer(txt)
                return {
                    "pred": pred,
                    "gold": it["gold"],
                    "ok": bool(pred is not None and pred == it["gold"]),
                    "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                }

            _exec_suite("gsm8k", datasets_map["gsm8k"], _gsm)

        # 2. IFEval (541, thinking=OFF)
        if "ifeval" in suites:
            def _ifeval(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": IFEVAL_SYSTEM},
                        {"role": "user", "content": it["prompt"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 1024,
                    "temperature": 0.0,
                })
                txt = str(resp["choices"][0]["message"].get("content") or "")
                p_ok, inst_flags = evaluate_ifeval_response(txt, it["instruction_id_list"], it["kwargs"])
                return {
                    "ok": bool(p_ok),
                    "inst_ok": sum(inst_flags),
                    "inst_total": len(inst_flags),
                    "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                }

            _exec_suite("ifeval", datasets_map["ifeval"], _ifeval)

        # 3. Locked Tool-Calling 64 (thinking=OFF)
        if "tool_calling_64" in suites:
            def _tc(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": it["messages"],
                    "tools": it["tools"],
                    "tool_choice": it["tool_choice"],
                    "parallel_tool_calls": bool(it["parallel_tool_calls"]),
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 256,
                    "temperature": 0.0,
                })
                ch = resp["choices"][0]
                msg = ch["message"]
                content = str(msg.get("content") or "")
                raw_tcs = msg.get("tool_calls") or []
                norm_tcs: list[dict[str, Any]] = []
                non_canon = False
                for tc in raw_tcs:
                    fn = tc.get("function") or {}
                    arg_str = str(fn.get("arguments") or "{}")
                    if not _check_canonical_bpe(tokenizer, arg_str):
                        non_canon = True
                    norm_tcs.append({"name": fn.get("name"), "arguments": arg_str})
                g = grade_tool_calling_task(
                    it, content=content, tool_calls=norm_tcs, finish_reason=str(ch.get("finish_reason") or "")
                )
                g["non_canonical_bpe"] = non_canon
                return g

            _exec_suite("tool_calling_64", datasets_map["tool_calling_64"], _tc)

        # 4. 50-Schema JSON (thinking=OFF)
        if "json_50" in suites:
            def _j50(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": "Return strictly valid JSON matching the requested schema."},
                        {"role": "user", "content": it["prompt"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": it["name"], "strict": True, "schema": it["schema"]},
                    },
                    "max_tokens": 128,
                    "temperature": 0.0,
                })
                txt = str(resp["choices"][0]["message"].get("content") or "").strip()
                valid = False
                try:
                    obj = json.loads(txt)
                    jsonschema.validate(instance=obj, schema=it["schema"])
                    valid = True
                except Exception:
                    valid = False
                non_canon = not _check_canonical_bpe(tokenizer, txt)
                return {"valid": valid, "non_canonical_bpe": non_canon}

            _exec_suite("json_50", datasets_map["json_50"], _j50)

        # 5. CRANE-64 (Strict answer-first JSON thinking=OFF vs Phased native </think> thinking=ON)
        if "crane_64" in suites:
            ans_schema = {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
                "additionalProperties": False,
            }

            def _crane(it: dict[str, Any]) -> dict[str, Any]:
                r_s = client.post_chat({
                    "messages": [
                        {"role": "system", "content": CRANE_STRICT_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "ans", "strict": True, "schema": ans_schema},
                    },
                    "max_tokens": 32,
                    "temperature": 0.0,
                })
                s_txt = str(r_s["choices"][0]["message"].get("content") or "").strip()
                s_ok = False
                try:
                    s_ok = int(json.loads(s_txt)["answer"]) == int(it["answer"])
                except Exception:
                    s_ok = False

                if is_spherelut:
                    r_c = client.post_chat({
                        "messages": [
                            {"role": "system", "content": CRANE_PHASED_SYSTEM},
                            {"role": "user", "content": it["question"]},
                        ],
                        "chat_template_kwargs": {"enable_thinking": True},
                        "crane": True,
                        "max_think_tokens": 256,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "ans", "strict": True, "schema": ans_schema},
                        },
                        "max_tokens": 320,
                        "temperature": 0.0,
                    })
                    c_txt = str(r_c["choices"][0]["message"].get("content") or "")
                    j_part = c_txt.split("</think>", 1)[1].strip() if "</think>" in c_txt else c_txt.strip()
                    c_ok = False
                    try:
                        c_ok = int(json.loads(j_part)["answer"]) == int(it["answer"])
                    except Exception:
                        c_ok = False
                else:
                    r_c = client.post_chat({
                        "messages": [
                            {"role": "system", "content": CRANE_PHASED_SYSTEM},
                            {"role": "user", "content": it["question"]},
                        ],
                        "chat_template_kwargs": {"enable_thinking": True},
                        "max_tokens": 320,
                        "temperature": 0.0,
                    })
                    c_txt = str(r_c["choices"][0]["message"].get("content") or "")
                    m_j = re.findall(r"\{\s*\"answer\"\s*:\s*(-?\d+)\s*\}", c_txt)
                    c_ok = bool(m_j and int(m_j[-1]) == int(it["answer"]))
                    if not c_ok:
                        c_ok = extract_gsm8k_answer(c_txt) == str(int(it["answer"]))
                return {"strict_ok": s_ok, "crane_ok": c_ok, "gold": int(it["answer"])}

            _exec_suite("crane_64", datasets_map["crane_64"], _crane)

        # 6. MATH-500 (500, thinking=ON, max_tokens=4096)
        if "math_500" in suites:
            def _math(it: dict[str, Any]) -> dict[str, Any]:
                resp = client.post_chat({
                    "messages": [
                        {"role": "system", "content": MATH500_SYSTEM},
                        {"role": "user", "content": it["problem"]},
                    ],
                    "chat_template_kwargs": {"enable_thinking": True},
                    "max_tokens": 4096,
                    "temperature": 0.0,
                })
                ch = resp["choices"][0]
                msg = ch["message"]
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                think_toks = len(tokenizer.encode(reasoning, add_special_tokens=False)) if reasoning else 0
                g = grade_math500_response(content, str(it["gold"]))
                return {
                    **g,
                    "level": int(it["level"]),
                    "subject": str(it["subject"]),
                    "finish_reason": str(ch.get("finish_reason") or ""),
                    "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                    "think_tokens": think_toks,
                    "content_empty": not bool(content.strip()),
                    "content_sha16": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
                    "reasoning_sha16": hashlib.sha256(reasoning.encode("utf-8")).hexdigest()[:16],
                }

            math_unconstrained = _exec_suite("math_500", math_target_items, _math)

            # SphereLUT Secondary MATH-500: Deterministic max_think_tokens=3072 Jump-Forward cutoff
            # Exact T=0 equivalence: copy non-exceeding items (< 3070 think tokens & stop & non-empty),
            # re-run every exceeding/truncated item + spot-check 5 non-exceeding items bit-for-bit!
            if is_spherelut:
                c3072 = _load_suite_cache(state_dir, engine_id, "math_500_cutoff3072")
                if len(c3072) < len(datasets_map["math_500"]):
                    spot_checked = 0
                    re_run_n = 0
                    spot_mismatches = 0
                    t0 = time.perf_counter()
                    for it in datasets_map["math_500"]:
                        key = str(it["id"])
                        if key in c3072:
                            continue
                        base_r = math_unconstrained[key]
                        exceeded = (
                            int(base_r.get("think_tokens", 0)) >= 3070
                            or bool(base_r.get("content_empty", False))
                            or str(base_r.get("finish_reason", "")) == "length"
                        )
                        do_spot = (not exceeded) and (spot_checked < 5)
                        if exceeded or do_spot:
                            resp = client.post_chat({
                                "messages": [
                                    {"role": "system", "content": MATH500_SYSTEM},
                                    {"role": "user", "content": it["problem"]},
                                ],
                                "chat_template_kwargs": {"enable_thinking": True},
                                "max_think_tokens": 3072,
                                "max_tokens": 4096,
                                "temperature": 0.0,
                            })
                            ch = resp["choices"][0]
                            msg = ch["message"]
                            content = str(msg.get("content") or "")
                            reasoning = str(msg.get("reasoning_content") or "")
                            g = grade_math500_response(content, str(it["gold"]))
                            tim = resp.get("timings") or {}
                            rec3 = {
                                **g,
                                "level": int(it["level"]),
                                "subject": str(it["subject"]),
                                "finish_reason": str(ch.get("finish_reason") or ""),
                                "completion_tokens": int(resp.get("usage", {}).get("completion_tokens", 0)),
                                "think_tokens": int(tim.get("crane_think_tokens", len(tokenizer.encode(reasoning, add_special_tokens=False)) if reasoning else 0)),
                                "crane_forced_cutoff": bool(tim.get("crane_forced_cutoff", False)),
                                "rerun_reason": "exceeded_3072" if exceeded else "invariance_spotcheck",
                            }
                            if do_spot:
                                spot_checked += 1
                                c_same = (hashlib.sha256(content.encode("utf-8")).hexdigest()[:16] == str(base_r.get("content_sha16")))
                                r_same = (hashlib.sha256(reasoning.encode("utf-8")).hexdigest()[:16] == str(base_r.get("reasoning_sha16")))
                                rec3["spotcheck_bit_exact"] = bool(c_same and r_same)
                                if not (c_same and r_same):
                                    spot_mismatches += 1
                            else:
                                re_run_n += 1
                        else:
                            rec3 = {
                                "pred": base_r["pred"],
                                "gold": base_r["gold"],
                                "ok": bool(base_r["ok"]),
                                "level": int(base_r["level"]),
                                "subject": str(base_r["subject"]),
                                "finish_reason": str(base_r["finish_reason"]),
                                "completion_tokens": int(base_r["completion_tokens"]),
                                "think_tokens": int(base_r["think_tokens"]),
                                "crane_forced_cutoff": False,
                                "rerun_reason": "invariant_copy_under_3070",
                            }
                        _append_suite_record(state_dir, engine_id, "math_500_cutoff3072", key, rec3, write_lock)
                        c3072[key] = rec3
                    print(
                        f"  [{engine_id}:math_500_cutoff3072] DONE 500/500 in {time.perf_counter() - t0:.1f}s "
                        f"(re-ran {re_run_n} exceeding + {spot_checked} invariance spot-checks, spot_mismatches={spot_mismatches})",
                        flush=True,
                    )
                    assert spot_mismatches == 0, f"MATH-500 3072 cutoff non-exceeding spot-check mismatch ({spot_mismatches})!"


def _summarize_binary(flags: list[bool]) -> dict[str, Any]:
    n = len(flags)
    k = sum(1 for x in flags if x)
    lo, hi = wilson_ci_95(k, n)
    return {
        "n_correct": k,
        "n_total": n,
        "accuracy_pct": round(100.0 * k / max(n, 1), 2),
        "ci95_low_pct": round(100.0 * lo, 2),
        "ci95_high_pct": round(100.0 * hi, 2),
    }


def build_scorecard(
    state_dir: Path,
    datasets_map: dict[str, list[dict[str, Any]]],
    *,
    gguf_manifest: dict[str, Any],
    bf16_spotcheck: dict[str, Any] | None,
    bf16_math500_n: int = 100,
    bf16_np16_probe: dict[str, Any] | None = None,
    spherelut_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    engines_raw: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for eng in ALL_ENGINES:
        er: dict[str, dict[str, dict[str, Any]]] = {}
        for sk in (*ALL_SUITES, "math_500_cutoff3072"):
            c = _load_suite_cache(state_dir, eng, sk)
            if c:
                er[sk] = c
        if er:
            engines_raw[eng] = er

    engines_summary: dict[str, Any] = {}
    for eng in ALL_ENGINES:
        raw = engines_raw.get(eng) or {}
        if not raw:
            continue
        es: dict[str, Any] = {}

        if "gsm8k" in raw and len(raw["gsm8k"]) == len(datasets_map["gsm8k"]):
            flags = [bool(raw["gsm8k"][it["id"]]["ok"]) for it in datasets_map["gsm8k"]]
            es["gsm8k"] = _summarize_binary(flags)

        if "ifeval" in raw and len(raw["ifeval"]) == len(datasets_map["ifeval"]):
            flags = [bool(raw["ifeval"][it["id"]]["ok"]) for it in datasets_map["ifeval"]]
            es["ifeval_prompt_strict"] = _summarize_binary(flags)
            i_ok = sum(int(raw["ifeval"][it["id"]]["inst_ok"]) for it in datasets_map["ifeval"])
            i_tot = sum(int(raw["ifeval"][it["id"]]["inst_total"]) for it in datasets_map["ifeval"])
            lo_i, hi_i = wilson_ci_95(i_ok, i_tot)
            es["ifeval_inst_strict"] = {
                "n_correct": i_ok,
                "n_total": i_tot,
                "accuracy_pct": round(100.0 * i_ok / max(i_tot, 1), 2),
                "ci95_low_pct": round(100.0 * lo_i, 2),
                "ci95_high_pct": round(100.0 * hi_i, 2),
            }

        if "tool_calling_64" in raw and len(raw["tool_calling_64"]) == len(datasets_map["tool_calling_64"]):
            items = datasets_map["tool_calling_64"]
            val_flags = [bool(raw["tool_calling_64"][it["id"]]["schema_valid"]) for it in items]
            acc_flags = [bool(raw["tool_calling_64"][it["id"]]["exact_ok"]) for it in items]
            non_canon = sum(1 for it in items if raw["tool_calling_64"][it["id"]].get("non_canonical_bpe"))
            by_fam = {
                fam: _summarize_binary([bool(raw["tool_calling_64"][it["id"]]["exact_ok"]) for it in items if it["family"] == fam])
                for fam in ("single_required", "multi_auto", "parallel_multiturn", "no_tool_abstention")
            }
            es["tool_calling_64"] = {
                "schema_valid": _summarize_binary(val_flags),
                "exact_arg_and_abstention": _summarize_binary(acc_flags),
                "non_canonical_bpe_emissions": non_canon,
                "by_family": by_fam,
            }

        if "json_50" in raw and len(raw["json_50"]) == len(datasets_map["json_50"]):
            items = datasets_map["json_50"]
            v_flags = [bool(raw["json_50"][it["name"]]["valid"]) for it in items]
            non_canon = sum(1 for it in items if raw["json_50"][it["name"]].get("non_canonical_bpe"))
            es["json_50"] = {**_summarize_binary(v_flags), "non_canonical_bpe_emissions": non_canon}

        if "crane_64" in raw and len(raw["crane_64"]) == len(datasets_map["crane_64"]):
            items = datasets_map["crane_64"]
            s_hits = [1 if raw["crane_64"][it["id"]]["strict_ok"] else 0 for it in items]
            c_hits = [1 if raw["crane_64"][it["id"]]["crane_ok"] else 0 for it in items]
            boot = _paired_bootstrap_acc_diff(s_hits, c_hits, n_boot=5000, seed=20261217)
            es["crane_64"] = {
                "strict_json": _summarize_binary([bool(x) for x in s_hits]),
                "crane_phased": _summarize_binary([bool(x) for x in c_hits]),
                "recovery_pp": round(float(boot["delta_pp"]), 2),
                "recovery_ci95_pp": [round(float(boot["ci95_lo_pp"]), 2), round(float(boot["ci95_hi_pp"]), 2)],
                "p_value_gt_0": round(float(boot["p_value_gt_0"]), 5),
            }

        if "math_500" in raw:
            m_items = (
                _select_stratified_math500(datasets_map["math_500"], bf16_math500_n)
                if eng == "bf16_ref" and len(raw["math_500"]) < len(datasets_map["math_500"])
                else datasets_map["math_500"]
            )
            if all(it["id"] in raw["math_500"] for it in m_items):
                flags = [bool(raw["math_500"][it["id"]]["ok"]) for it in m_items]
                non_t = [bool(raw["math_500"][it["id"]]["ok"]) for it in m_items if raw["math_500"][it["id"]].get("finish_reason") != "length"]
                n_len = len(m_items) - len(non_t)
                mean_tok = sum(int(raw["math_500"][it["id"]].get("completion_tokens", 0)) for it in m_items) / len(m_items)
                es["math_500"] = {
                    **_summarize_binary(flags),
                    "subset": f"stratified_{len(m_items)}_20_per_level" if len(m_items) < len(datasets_map["math_500"]) else "full_500",
                    "non_truncated": _summarize_binary(non_t) if non_t else None,
                    "n_hit_max_tokens_4096": n_len,
                    "mean_completion_tokens": round(mean_tok, 1),
                }

        if "math_500_cutoff3072" in raw and len(raw["math_500_cutoff3072"]) == len(datasets_map["math_500"]):
            items = datasets_map["math_500"]
            flags3 = [bool(raw["math_500_cutoff3072"][it["id"]]["ok"]) for it in items]
            non_t3 = [bool(raw["math_500_cutoff3072"][it["id"]]["ok"]) for it in items if raw["math_500_cutoff3072"][it["id"]].get("finish_reason") != "length"]
            n_cut = sum(1 for it in items if raw["math_500_cutoff3072"][it["id"]].get("crane_forced_cutoff"))
            n_spot = sum(1 for it in items if raw["math_500_cutoff3072"][it["id"]].get("rerun_reason") == "invariance_spotcheck")
            n_spot_ok = sum(1 for it in items if raw["math_500_cutoff3072"][it["id"]].get("spotcheck_bit_exact"))
            es["math_500_cutoff3072"] = {
                **_summarize_binary(flags3),
                "non_truncated": _summarize_binary(non_t3) if non_t3 else None,
                "n_forced_cutoffs": n_cut,
                "invariance_spotcheck_exact": f"{n_spot_ok}/{n_spot}",
            }

        engines_summary[eng] = es

    # Paired exact McNemar & paired bootstrap diffs: SphereLUT v2.2 vs every other engine
    paired_vs_spherelut: dict[str, Any] = {}
    sl_raw = engines_raw.get("spherelut_v22") or {}
    for other in ("bf16_ref", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m"):
        oraw = engines_raw.get(other) or {}
        if not oraw or not sl_raw:
            continue
        comp: dict[str, Any] = {}
        for sk, field in (
            ("gsm8k", "ok"),
            ("ifeval", "ok"),
            ("tool_calling_64", "exact_ok"),
            ("json_50", "valid"),
            ("crane_64", "crane_ok"),
            ("math_500", "ok"),
        ):
            items = (
                _select_stratified_math500(datasets_map["math_500"], bf16_math500_n)
                if sk == "math_500" and other == "bf16_ref" and len(oraw.get("math_500", {})) < len(datasets_map["math_500"])
                else datasets_map[sk]
            )
            kfn = (lambda it: str(it["name"])) if sk == "json_50" else (lambda it: str(it["id"]))
            if sk in sl_raw and sk in oraw and all(kfn(it) in sl_raw[sk] for it in items) and all(kfn(it) in oraw[sk] for it in items):
                sl_f = [bool(sl_raw[sk][kfn(it)][field]) for it in items]
                ot_f = [bool(oraw[sk][kfn(it)][field]) for it in items]
                boot = _paired_bootstrap_acc_diff([int(x) for x in ot_f], [int(x) for x in sl_f], n_boot=5000, seed=20261217)
                comp[sk] = {
                    "n_paired": len(items),
                    "spherelut_minus_other_pp": round(float(boot["delta_pp"]), 2),
                    "ci95_pp": [round(float(boot["ci95_lo_pp"]), 2), round(float(boot["ci95_hi_pp"]), 2)],
                    "mcnemar_exact_p": round(float(mcnemar_exact_p(ot_f, sl_f)), 6),
                }
            if sk == "math_500" and "math_500_cutoff3072" in sl_raw and sk in oraw and all(kfn(it) in sl_raw["math_500_cutoff3072"] for it in items) and all(kfn(it) in oraw[sk] for it in items):
                sl3_f = [bool(sl_raw["math_500_cutoff3072"][kfn(it)]["ok"]) for it in items]
                ot_f = [bool(oraw[sk][kfn(it)]["ok"]) for it in items]
                boot3 = _paired_bootstrap_acc_diff([int(x) for x in ot_f], [int(x) for x in sl3_f], n_boot=5000, seed=20261217)
                comp["math_500_cutoff3072_vs_other_unconstrained"] = {
                    "n_paired": len(items),
                    "spherelut3072_minus_other_pp": round(float(boot3["delta_pp"]), 2),
                    "ci95_pp": [round(float(boot3["ci95_lo_pp"]), 2), round(float(boot3["ci95_hi_pp"]), 2)],
                    "mcnemar_exact_p": round(float(mcnemar_exact_p(ot_f, sl3_f)), 6),
                }
        paired_vs_spherelut[other] = comp

    return {
        "schema_version": "spherelut_v220_qwen3_scorecard_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spherelut_config": spherelut_config or {},
        "gguf_manifest_source": gguf_manifest.get("source_family"),
        "bf16_gguf_vs_pytorch_spotcheck": bf16_spotcheck,
        "bf16_np16_probe": bf16_np16_probe,
        "bf16_math500_policy": f"stratified_{bf16_math500_n}" if 0 < bf16_math500_n < 500 else "full_500",
        "engines": engines_summary,
        "paired_spherelut_vs_baselines": paired_vs_spherelut,
    }


def write_scorecard_md(scorecard: dict[str, Any], out_md: Path) -> None:
    labels = {
        "bf16_ref": "**BF16 `Qwen3-14B` (Lossless Ref)**",
        "spherelut_v22": "**SphereLUT v2.2 (`5x K(4)`, 2.5625 bpd, 0-mul)**",
        "llamacpp_iq2_xs": "`llama.cpp IQ2_XS` (4.37 GiB)",
        "llamacpp_q2_k": "`llama.cpp Q2_K` (5.36 GiB)",
        "llamacpp_q4_k_m": "`llama.cpp Q4_K_M` (8.38 GiB)",
    }

    def _fb(d: dict[str, Any] | None) -> str:
        if not d:
            return "—"
        return f"{d['n_correct']}/{d['n_total']} ({d['accuracy_pct']:.2f}%)"

    lines = [
        "# SphereLUT v2.2.0 (`Qwen/Qwen3-14B` `5x K(4)` + `0.6B` `8x K(4)` Draft) Canonical 5-Engine 6-Suite Scorecard",
        "",
        f"- **Generated UTC:** `{scorecard['generated_utc']}`",
        "- **Protocol:** Identical native Qwen3 ChatML prompts (`T = 0`, `FP16-KV`): Thinking-OFF on GSM8K (`1,319`), IFEval (`541`), Tool-Calling (`64`), 50-Schema JSON (`50`); Thinking-ON on CRANE-64 (`64`) and MATH-500 (`500`, `max_tokens=4096`).",
        "",
        "| Engine | GSM8K (`1,319`, off) | IFEval Prompt (`541`, off) | Tool-Calling Schema (`64`) | Tool-Calling Exact (`64`) | 50-Schema JSON (`50`) | CRANE-64 (`64`, on) | MATH-500 (`500`, on, 4096) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for eng in ("bf16_ref", "spherelut_v22", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m"):
        es = (scorecard.get("engines") or {}).get(eng)
        if not es:
            continue
        tc = es.get("tool_calling_64") or {}
        cr = es.get("crane_64") or {}
        cr_s = f"{cr['strict_json']['accuracy_pct']:.1f}% -> {cr['crane_phased']['accuracy_pct']:.1f}% (`+{cr['recovery_pp']:.1f} pp`)" if cr else "—"
        m5_d = es.get("math_500")
        m5 = _fb(m5_d)
        if m5_d and m5_d.get("non_truncated"):
            nt = m5_d["non_truncated"]
            m5 += f" [non-trunc: {nt['n_correct']}/{nt['n_total']} ({nt['accuracy_pct']:.1f}%)]"
        if "math_500_cutoff3072" in es:
            c3 = es["math_500_cutoff3072"]
            m5 += f" / 3072-JF: {c3['n_correct']}/{c3['n_total']} ({c3['accuracy_pct']:.2f}%)"
        lines.append(
            f"| {labels.get(eng, eng)} | {_fb(es.get('gsm8k'))} | {_fb(es.get('ifeval_prompt_strict'))} | "
            f"{_fb(tc.get('schema_valid'))} | {_fb(tc.get('exact_arg_and_abstention'))} | "
            f"{_fb(es.get('json_50'))} | {cr_s} | {m5} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="M3 5-Engine 6-Suite Qwen3-14B Evaluation Suite")
    ap.add_argument("--engines", type=str, default=",".join(ALL_ENGINES))
    ap.add_argument("--suites", type=str, default=",".join(ALL_SUITES))
    ap.add_argument("--target-slm", type=Path, default=DEFAULT_TARGET_SLM)
    ap.add_argument("--draft-slm", type=Path, default=DEFAULT_DRAFT_SLM)
    ap.add_argument("--draft-k", type=int, default=0, help="0 = auto-read from M2 gate winner")
    ap.add_argument("--draft-head-mode", type=str, default="", help="empty = auto-read from M2 gate winner")
    ap.add_argument("--gguf-manifest", type=Path, default=DEFAULT_GGUF_MANIFEST)
    ap.add_argument("--m2-gate", type=Path, default=DEFAULT_M2_GATE)
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--bf16-ngl", type=int, default=10)
    ap.add_argument("--bf16-np", type=int, default=12)
    ap.add_argument("--bf16-math500-n", type=int, default=100, help="Stratified MATH-500 subset size for bf16_ref (100=20/level; 500=full)")
    ap.add_argument("--bf16-probe-np16", action=argparse.BooleanOptionalAction, default=True, help="Run 30s -np 16 check before bf16_ref")
    ap.add_argument("--spotcheck-bf16", action="store_true", help="Run BF16 GGUF vs PyTorch spot-check first")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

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

    tok, tok_path = _load_qwen3_tokenizer()
    datasets_map = _load_eval_datasets()

    spot_path = args.state_dir / "bf16_spotcheck.json"
    bf16_spot: dict[str, Any] | None = json.loads(spot_path.read_text(encoding="utf-8")) if spot_path.is_file() else None
    if args.spotcheck_bf16 and not args.aggregate_only:
        bf16_gguf = Path(gguf_manifest["models"]["bf16_ref"]["local_path"])
        bf16_spot = _verify_bf16_gguf_vs_pytorch(bf16_gguf, bf16_ngl=args.bf16_ngl)
        _atomic_write_json(spot_path, bf16_spot)
        assert bf16_spot["passed"], f"BF16 GGUF spot-check vs PyTorch failed: {bf16_spot}"

    bf16_np16_probe: dict[str, Any] | None = None
    np16_path = args.state_dir / "bf16_np16_probe.json"
    if np16_path.is_file():
        bf16_np16_probe = json.loads(np16_path.read_text(encoding="utf-8"))

    spherelut_cfg = {
        "target_slm": str(args.target_slm),
        "draft_slm": str(args.draft_slm),
        "draft_k": int(draft_k),
        "draft_head_mode": str(draft_head_mode),
    }
    if not args.aggregate_only:
        engines = [e.strip() for e in args.engines.split(",") if e.strip()]
        suites = [s.strip() for s in args.suites.split(",") if s.strip()]
        eff_bf16_ngl = int(args.bf16_ngl)
        eff_bf16_np = int(args.bf16_np)
        for eng in engines:
            if eng == "bf16_ref" and args.bf16_probe_np16 and bf16_np16_probe is None:
                bf16_gguf = Path(gguf_manifest["models"]["bf16_ref"]["local_path"])
                eff_bf16_ngl, eff_bf16_np, bf16_np16_probe = _probe_bf16_np16_or_fallback(
                    bf16_gguf, datasets_map["math_500"], fallback_ngl=eff_bf16_ngl, fallback_np=eff_bf16_np
                )
                _atomic_write_json(np16_path, bf16_np16_probe)
            elif eng == "bf16_ref" and bf16_np16_probe and bf16_np16_probe.get("adopted"):
                eff_bf16_ngl = int(bf16_np16_probe["candidate_ngl"])
                eff_bf16_np = int(bf16_np16_probe["candidate_np"])

            _run_engine_suites(
                eng,
                suites,
                datasets_map,
                state_dir=args.state_dir,
                tokenizer=tok,
                tokenizer_path=tok_path,
                target_slm=args.target_slm,
                draft_slm=args.draft_slm,
                draft_k=draft_k,
                draft_head_mode=draft_head_mode,
                gguf_manifest=gguf_manifest,
                bf16_ngl=eff_bf16_ngl,
                bf16_np=eff_bf16_np,
                bf16_math500_n=args.bf16_math500_n,
            )
            # Incrementally refresh scorecard after each engine finishes
            sc = build_scorecard(
                args.state_dir,
                datasets_map,
                gguf_manifest=gguf_manifest,
                bf16_spotcheck=bf16_spot,
                bf16_math500_n=args.bf16_math500_n,
                bf16_np16_probe=bf16_np16_probe,
                spherelut_config=spherelut_cfg,
            )
            _atomic_write_json(args.out_json, sc)
            write_scorecard_md(sc, args.out_md)

    sc = build_scorecard(
        args.state_dir,
        datasets_map,
        gguf_manifest=gguf_manifest,
        bf16_spotcheck=bf16_spot,
        bf16_math500_n=args.bf16_math500_n,
        bf16_np16_probe=bf16_np16_probe,
        spherelut_config=spherelut_cfg,
    )
    _atomic_write_json(args.out_json, sc)
    write_scorecard_md(sc, args.out_md)
    print(f"[eval] Wrote scorecard -> {args.out_json} & {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
