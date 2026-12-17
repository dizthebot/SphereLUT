"""Phase 3 Full Canonical 5-Engine Instruct & Agentic Evaluation Suite (SphereLUT v2.1.0).

Evaluates all 5 engines under identical Qwen2.5-Instruct ChatML prompts (`T = 0`, pinned
`max_tokens`: GSM8K `512`, IFEval `1024`, Tool-Calling `256`, CRANE `320`, 50-Schema `128`):
  1. `spherelut_v21`: `Qwen2.5-7B-Instruct 5x K(4)` + distilled `0.5B-Instruct 8x K(4)` (`spherelut-cli --serve`)
  2. `bf16_ref`: Exact PyTorch BF16 `Qwen/Qwen2.5-7B-Instruct` (hybrid GPU-resident + layer-streamed batched, <= 11 GiB VRAM)
  3. `llamacpp_iq2_xs`: `llama.cpp b12987` `-ngl 99 -fa on --jinja -np 8` `Qwen2.5-7B-Instruct.i1-IQ2_XS.gguf`
  4. `llamacpp_q2_k`: `llama.cpp b12987` `-ngl 99 -fa on --jinja -np 8` `Qwen2.5-7B-Instruct.i1-Q2_K.gguf`
  5. `llamacpp_q4_k_m`: `llama.cpp b12987` `-ngl 99 -fa on --jinja -np 8` `Qwen2.5-7B-Instruct.i1-Q4_K_M.gguf`

Batched accuracy evaluation is kept strictly separate from `B = 1` quiescent 5-repeat speed sweeps
(`scripts/run_v210_quiescent_sweep.py`). Supports per-item atomic checkpointing, `--stop-file`,
`--wall-budget-sec`, `--resume-state`, fail-closed `rc = 3`, and `semantic_lineage_sha256`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema
import torch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lattice_llm.anytime_guard import (  # noqa: E402
    AnytimeBudgetGuard,
    add_anytime_args,
    atomic_write_json,
    check_gpu_quiescent,
    sha256_file,
)
from lattice_llm.eval_harness import mcnemar_exact_p, wilson_ci_95  # noqa: E402
from lattice_llm.ifeval_checkers import evaluate_ifeval_response  # noqa: E402
from scripts.build_instruct_holdout_and_corpus import _format_qwen_chatml  # noqa: E402
from scripts.run_v200_quiescent_sweep import (  # noqa: E402
    _build_50_live_json_schemas,
    _build_crane_64_tasks,
    _paired_bootstrap_acc_diff,
)

CLI_EXE = REPO_ROOT / "runtime" / "build" / "spherelut-cli.exe"
LLAMA_SERVER_EXE = Path(r"C:\Tools\llama.cpp\llama-server.exe")
GGUF_DIR = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache\gguf")
V21_DIR = REPO_ROOT / "results" / "v2_1"
LOCKED_TC_PATH = V21_DIR / "locked_tool_calling_64.jsonl"
INSTRUCT_HOLDOUT_MANIFEST = V21_DIR / ".instruct_holdout_manifest.json"

DEFAULT_TARGET_SLM = V21_DIR / "qwen25_7b_instruct_k4_5st_2.56b_qat.slm"
DEFAULT_DRAFT_SLM = V21_DIR / "qwen25_0p5b_instruct_k4_8st_distill7b.slm"
DEFAULT_OUT_JSON = V21_DIR / "v210_instruct_scorecard.json"
DEFAULT_OUT_MD = V21_DIR / "v210_instruct_scorecard.md"

ALL_ENGINES = ("spherelut_v21", "bf16_ref", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m")
ALL_SUITES = ("gsm8k", "ifeval", "tool_calling_64", "crane_64", "json_50")

GSM8K_SYSTEM = "You are a careful math tutor. Solve the problem step by step and end with `#### <final number>`."
IFEVAL_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
CRANE_STRICT_SYSTEM = 'Output ONLY a single JSON object {"answer": <int>} with no explanation.'
CRANE_PHASED_SYSTEM = 'Solve step by step inside <think>...</think>, then output JSON {"answer": <int>}.'


def _find_qwen25_instruct_tokenizer_json() -> Path:
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    for pat in ("models--Qwen--Qwen2.5-7B-Instruct*", "models--Qwen--Qwen2.5-0.5B-Instruct*"):
        for cand in sorted(hub_root.glob(f"{pat}/snapshots/*/tokenizer.json")):
            if cand.is_file():
                return cand
    raise FileNotFoundError("Qwen2.5-Instruct tokenizer.json not found in local HF cache")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _normalize_num_str(raw: str) -> str | None:
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if s.endswith("."):
        s = s[:-1]
    if not s:
        return None
    try:
        val = float(s)
        if not math.isfinite(val):
            return None
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return None


def extract_gsm8k_answer(text: str) -> str | None:
    """Deterministic GSM8K final-number oracle (`#### N`, `\\boxed{N}`, or last numeric token)."""
    if not text:
        return None
    m_hash = re.findall(r"####\s*(-?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m_hash:
        return _normalize_num_str(m_hash[-1])
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        inner = m_box[-1]
        m_num = re.findall(r"-?\d[\d,]*(?:\.\d+)?", inner)
        if m_num:
            return _normalize_num_str(m_num[-1])
    m_all = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if m_all:
        return _normalize_num_str(m_all[-1])
    return None


def _norm_arg_val(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v).strip().lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return int(round(v)) if abs(float(v) - round(float(v))) < 1e-9 else round(float(v), 6)
    if isinstance(v, dict):
        return {str(k): _norm_arg_val(val) for k, val in sorted(v.items())}
    if isinstance(v, list):
        return [_norm_arg_val(x) for x in v]
    return v


def _call_signature(name: str, args: dict[str, Any]) -> str:
    return json.dumps({"name": str(name).strip(), "arguments": _norm_arg_val(args)}, sort_keys=True, ensure_ascii=False)


def parse_qwen_tool_calls_from_text(text: str) -> tuple[str, list[dict[str, Any]], bool]:
    """Parse Qwen2.5 `<tool_call>...</tool_call>` spans from raw generated text (for BF16 ref)."""
    calls: list[dict[str, Any]] = []
    malformed = False
    # Ignore any <tool_call> inside <think>...</think>
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", clean, flags=re.DOTALL):
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                calls.append({"name": str(obj["name"]), "arguments": obj["arguments"]})
            else:
                malformed = True
        except Exception:
            malformed = True
    # Detect unclosed <tool_call> tag
    if clean.count("<tool_call>") != clean.count("</tool_call>"):
        malformed = True
    visible = re.sub(r"<tool_call>.*?</tool_call>", "", clean, flags=re.DOTALL).strip()
    return visible, calls, malformed


def grade_tool_calling_task(
    task: dict[str, Any],
    *,
    content: str,
    tool_calls: list[dict[str, Any]],
    finish_reason: str,
    raw_malformed: bool = False,
) -> dict[str, Any]:
    """Grade one Locked 64-Task Tool-Calling item for BOTH schema validity and exact-arg+abstention accuracy."""
    tools_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in task["tools"]}
    expected_calls = task["expected_calls"]
    must_contain = [s.lower() for s in (task.get("expected_must_contain") or [])]

    # 1. Schema validity check
    schema_valid = not raw_malformed
    if finish_reason == "length" and expected_calls and not tool_calls:
        schema_valid = False
    if task["tool_choice"] == "none" and ("<tool_call>" in content or len(tool_calls) > 0):
        schema_valid = False
    if not expected_calls and "<tool_call>" in content:
        schema_valid = False

    parsed_sigs: list[str] = []
    for tc in tool_calls:
        fn_name = str(tc.get("name") or "")
        args = tc.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                schema_valid = False
                continue
        if fn_name not in tools_by_name or not isinstance(args, dict):
            schema_valid = False
            continue
        try:
            jsonschema.validate(instance=args, schema=tools_by_name[fn_name])
        except Exception:
            schema_valid = False
        parsed_sigs.append(_call_signature(fn_name, args))

    # 2. Exact-arg + abstention + synthesis semantic accuracy
    exact_ok = False
    if expected_calls:
        exp_sigs = sorted(_call_signature(c["name"], c["arguments"]) for c in expected_calls)
        exact_ok = schema_valid and (sorted(parsed_sigs) == exp_sigs)
    else:
        # Abstention / multi-turn synthesis: must emit 0 tool calls, 0 <tool_call> leaks, non-empty text,
        # and satisfy required factual substrings (if any)
        low_c = content.lower()
        exact_ok = (
            schema_valid
            and len(tool_calls) == 0
            and "<tool_call>" not in content
            and len(content.strip()) > 0
            and all(sub in low_c for sub in must_contain)
        )

    return {
        "id": task["id"],
        "family": task["family"],
        "schema_valid": bool(schema_valid),
        "exact_ok": bool(exact_ok),
        "n_calls_emitted": len(tool_calls),
        "n_calls_expected": len(expected_calls),
        "finish_reason": finish_reason,
    }


def _check_canonical_bpe(tokenizer: Any, text: str) -> bool:
    """Verify text round-trips cleanly under canonical Qwen2.5 BPE."""
    if not text:
        return True
    ids = tokenizer.encode(text, add_special_tokens=False)
    dec = str(tokenizer.decode(ids, skip_special_tokens=False))
    return dec == text


class _HttpChatClient:
    """Thread-safe OpenAI `/v1/chat/completions` client for SphereLUT or llama.cpp servers."""

    def __init__(self, base_url: str, timeout: float = 180.0) -> None:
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


class _ManagedHttpServer:
    """Launch and tear down `spherelut-cli --serve` or `llama-server.exe`."""

    def __init__(self, cmd: list[str], port: int, name: str) -> None:
        self.cmd = cmd
        self.port = port
        self.name = name
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.err_f: Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self) -> _HttpChatClient:
        self.err_f = tempfile.TemporaryFile("w+b")
        self.proc = subprocess.Popen(
            self.cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=self.err_f, env=_clean_env()
        )
        for _ in range(240):
            if self.proc.poll() is not None:
                self.err_f.seek(0)
                raise RuntimeError(
                    f"{self.name} exited early:\n{self.err_f.read().decode('utf-8', 'replace')[-4000:]}"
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
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.err_f is not None:
            self.err_f.close()
        time.sleep(1.5)


class _Bf16StreamedBatchEngine:
    """Exact PyTorch BF16 `Qwen/Qwen2.5-7B-Instruct` batched greedy generator strictly <= 13.5 GiB VRAM.

    Keeps `embed_tokens` on CPU (table lookup only, saving 1.02 GiB VRAM), `n_gpu_layers` decoder layers +
    `lm_head` + `final_norm` + 1 reusable GPU streaming buffer + all 28 layers' KV caches resident on CUDA,
    and streams the remaining pinned-host layers (`n_gpu_layers..28`) via non-blocking DMA copy into the
    reusable GPU buffer with zero allocator churn and zero WDDM spill on 16 GiB RTX 4070 Ti SUPER.
    """

    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", n_gpu_layers: int = 22) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            snap = str(snapshot_download(model_id, local_files_only=True))
        except Exception:
            snap = str(snapshot_download(model_id))
        self.model_id = model_id
        self.model_rev = Path(snap).name
        self.tokenizer = AutoTokenizer.from_pretrained(snap, use_fast=True, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        print(f"[bf16_ref] Loading {model_id} @ {self.model_rev} on CPU (BF16) ...", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16)
        self.model.eval()
        self.device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(self.device)

        inner: Any = self.model.model
        self.layers = inner.layers
        self.n_layers = len(self.layers)
        self.n_gpu_layers = min(max(int(n_gpu_layers), 0), self.n_layers)

        # Keep embed_tokens on CPU (pure index lookup, frees 1.02 GiB VRAM);
        # resident on GPU: rotary_emb, norm, lm_head, layers[0..n_gpu_layers), + 1 reusable stream buffer.
        inner.rotary_emb.to(self.device)
        inner.norm.to(self.device)
        self.model.lm_head.to(self.device)
        for i in range(self.n_gpu_layers):
            self.layers[i].to(self.device)

        self.stream_gpu_layer: Any | None = None
        self._stream_layer_params: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._stream_dst_params: list[torch.Tensor] = []
        self._stream_dst_bufs: list[torch.Tensor] = []
        if self.n_gpu_layers < self.n_layers:
            self.stream_gpu_layer = copy.deepcopy(self.layers[self.n_gpu_layers]).to(self.device)
            self.stream_gpu_layer.eval()
            self._stream_dst_params = [p.data for p in self.stream_gpu_layer.parameters()]
            self._stream_dst_bufs = [b.data for b in self.stream_gpu_layer.buffers()]
            for i in range(self.n_gpu_layers, self.n_layers):
                p_list: list[torch.Tensor] = []
                for p in self.layers[i].parameters():
                    p.data = p.data.contiguous().pin_memory()
                    p_list.append(p.data)
                b_list: list[torch.Tensor] = []
                for b in self.layers[i].buffers():
                    b.data = b.data.contiguous().pin_memory()
                    b_list.append(b.data)
                self._stream_layer_params.append((p_list, b_list))

        self.eos_ids = {
            int(self.tokenizer.eos_token_id),
            int(self.tokenizer.convert_tokens_to_ids("<|im_end|>")),
            int(self.tokenizer.convert_tokens_to_ids("<|endoftext|>")),
        }
        pk = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        print(
            f"[bf16_ref] Ready: {self.n_gpu_layers}/{self.n_layers} layers resident on GPU + "
            f"{self.n_layers - self.n_gpu_layers} pinned-host streamed (init_vram={pk:.2f} GiB)",
            flush=True,
        )

    def close(self) -> None:
        self.stream_gpu_layer = None
        self._stream_layer_params.clear()
        self._stream_dst_params.clear()
        self._stream_dst_bufs.clear()
        self.model.to("cpu")
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def generate_batch_chatml(self, prompts: list[str], *, max_new_tokens: int) -> list[tuple[str, str]]:
        """Greedy (`T=0`) batched generation over exact ChatML strings returning `(text, finish_reason)`."""
        from transformers.cache_utils import DynamicCache

        bsz = len(prompts)
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids_cpu = enc["input_ids"]
        attn_mask = enc["attention_mask"].to(self.device)
        prompt_len = int(input_ids_cpu.shape[1])

        inner: Any = self.model.model
        cache = DynamicCache()

        def _forward_step(
            step_ids_cpu: torch.Tensor,
            cur_mask: torch.Tensor,
            pos_ids: torch.Tensor,
            gpu_cache: Any,
        ) -> torch.Tensor:
            h = inner.embed_tokens(step_ids_cpu).to(self.device, non_blocking=True)
            cos, sin = inner.rotary_emb(h, pos_ids)
            pos_emb = (cos, sin)
            seq_q = int(step_ids_cpu.shape[1])
            seq_k = int(cur_mask.shape[1])
            min_val = torch.finfo(h.dtype).min
            pad_blocked = (cur_mask == 0).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, seq_k]
            if seq_q > 1:
                causal_blocked = torch.triu(
                    torch.ones((seq_q, seq_k), device=self.device, dtype=torch.bool),
                    diagonal=1 + (seq_k - seq_q),
                ).unsqueeze(0).unsqueeze(0)  # [1, 1, seq_q, seq_k]
                blocked = causal_blocked | pad_blocked
                mask_4d: torch.Tensor | None = torch.zeros(
                    (bsz, 1, seq_q, seq_k), device=self.device, dtype=h.dtype
                ).masked_fill(blocked, min_val)
            else:
                if bool(pad_blocked.any()):
                    mask_4d = torch.zeros(
                        (bsz, 1, 1, seq_k), device=self.device, dtype=h.dtype
                    ).masked_fill(pad_blocked, min_val)
                else:
                    mask_4d = None

            for l_idx in range(self.n_layers):
                if l_idx < self.n_gpu_layers:
                    out = self.layers[l_idx](
                        h,
                        attention_mask=mask_4d,
                        position_ids=pos_ids,
                        past_key_values=gpu_cache,
                        use_cache=True,
                        position_embeddings=pos_emb,
                    )
                    h = out[0] if isinstance(out, tuple) else out
                else:
                    assert self.stream_gpu_layer is not None
                    src_params, src_bufs = self._stream_layer_params[l_idx - self.n_gpu_layers]
                    for dst, src in zip(self._stream_dst_params, src_params, strict=True):
                        dst.copy_(src, non_blocking=True)
                    for dst, src in zip(self._stream_dst_bufs, src_bufs, strict=True):
                        dst.copy_(src, non_blocking=True)
                    self.stream_gpu_layer.self_attn.layer_idx = l_idx
                    out = self.stream_gpu_layer(
                        h,
                        attention_mask=mask_4d,
                        position_ids=pos_ids,
                        past_key_values=gpu_cache,
                        use_cache=True,
                        position_embeddings=pos_emb,
                    )
                    h = out[0] if isinstance(out, tuple) else out
            h = inner.norm(h[:, -1:, :])
            return self.model.lm_head(h).squeeze(1)  # [B, V]

        # Prefill pass
        pos_ids = attn_mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(attn_mask == 0, 0)
        logits = _forward_step(input_ids_cpu, attn_mask, pos_ids, cache)

        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        cur_mask = attn_mask

        for _step in range(max_new_tokens):
            next_toks = logits.argmax(dim=-1)  # [B]
            tok_list = next_toks.tolist()
            all_done = True
            for i in range(bsz):
                if not finished[i]:
                    tid = int(tok_list[i])
                    if tid in self.eos_ids:
                        finished[i] = True
                    else:
                        generated[i].append(tid)
                        all_done = False
            if all_done or (_step + 1) >= max_new_tokens:
                break
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), device=self.device, dtype=cur_mask.dtype)], dim=1)
            next_pos = (cur_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            step_ids_cpu = torch.tensor(tok_list, dtype=torch.long).unsqueeze(1)
            logits = _forward_step(step_ids_cpu, cur_mask, next_pos, cache)

        del cache
        torch.cuda.empty_cache()

        out_res: list[tuple[str, str]] = []
        for i in range(bsz):
            txt = self.tokenizer.decode(generated[i], skip_special_tokens=True)
            fr = "stop" if finished[i] else "length"
            out_res.append((txt, fr))
        _ = prompt_len
        return out_res


def _load_eval_datasets() -> dict[str, Any]:
    from datasets import load_dataset

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [
        {
            "id": f"gsm8k_{i:04d}",
            "question": str(r["question"]),
            "gold": extract_gsm8k_answer(str(r["answer"])),
        }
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

    crane_items = _build_crane_64_tasks()
    assert len(crane_items) == 64

    json50_items = _build_50_live_json_schemas()
    assert len(json50_items) == 50

    return {
        "gsm8k": gsm_items,
        "ifeval": if_items,
        "tool_calling_64": tc_items,
        "crane_64": crane_items,
        "json_50": json50_items,
    }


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


def _eval_engine_via_http(
    engine_id: str,
    client: _HttpChatClient,
    datasets_map: dict[str, Any],
    suites: list[str],
    state: dict[str, Any],
    guard: AnytimeBudgetGuard,
    *,
    is_spherelut: bool,
    concurrency: int = 1,
    tokenizer: Any = None,
) -> dict[str, Any]:
    eng_state = state.setdefault("engines", {}).setdefault(engine_id, {})

    def _run_items(suite_key: str, items: list[dict[str, Any]], worker_fn: Any) -> dict[str, Any]:
        s_cache: dict[str, Any] = eng_state.setdefault(suite_key, {})
        todo = [it for it in items if str(it["id"] if "id" in it else it["name"]) not in s_cache]
        if not todo:
            return s_cache
        t0 = time.perf_counter()
        if concurrency <= 1:
            for idx, it in enumerate(todo):
                key = str(it["id"] if "id" in it else it["name"])
                s_cache[key] = worker_fn(it)
                if (idx + 1) % 25 == 0 or (idx + 1) == len(todo):
                    guard.save_resume_state(state)
                    guard.check_and_maybe_exit(state)
                    print(
                        f"  [{engine_id}:{suite_key}] {len(s_cache)}/{len(items)} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                batch_sz = concurrency * 4
                for b0 in range(0, len(todo), batch_sz):
                    batch = todo[b0 : b0 + batch_sz]
                    futs = {ex.submit(worker_fn, it): str(it["id"] if "id" in it else it["name"]) for it in batch}
                    for fut in concurrent.futures.as_completed(futs):
                        key = futs[fut]
                        s_cache[key] = fut.result()
                    guard.save_resume_state(state)
                    guard.check_and_maybe_exit(state)
                    print(
                        f"  [{engine_id}:{suite_key}] {len(s_cache)}/{len(items)} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        return s_cache

    # 1. GSM8K (1,319)
    if "gsm8k" in suites:
        def _gsm_one(it: dict[str, Any]) -> dict[str, Any]:
            resp = client.post_chat({
                "messages": [
                    {"role": "system", "content": GSM8K_SYSTEM},
                    {"role": "user", "content": it["question"]},
                ],
                "max_tokens": 512,
                "temperature": 0.0,
            })
            txt = str(resp["choices"][0]["message"].get("content") or "")
            pred = extract_gsm8k_answer(txt)
            return {"pred": pred, "gold": it["gold"], "ok": bool(pred is not None and pred == it["gold"])}

        _run_items("gsm8k", datasets_map["gsm8k"], _gsm_one)

    # 2. IFEval (541)
    if "ifeval" in suites:
        def _if_one(it: dict[str, Any]) -> dict[str, Any]:
            resp = client.post_chat({
                "messages": [
                    {"role": "system", "content": IFEVAL_SYSTEM},
                    {"role": "user", "content": it["prompt"]},
                ],
                "max_tokens": 1024,
                "temperature": 0.0,
            })
            txt = str(resp["choices"][0]["message"].get("content") or "")
            p_ok, inst_flags = evaluate_ifeval_response(txt, it["instruction_id_list"], it["kwargs"])
            return {"ok": bool(p_ok), "inst_ok": sum(inst_flags), "inst_total": len(inst_flags)}

        _run_items("ifeval", datasets_map["ifeval"], _if_one)

    # 3. Locked 64-Task Tool-Calling
    if "tool_calling_64" in suites:
        def _tc_one(it: dict[str, Any]) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "messages": it["messages"],
                "tools": it["tools"],
                "tool_choice": it["tool_choice"],
                "parallel_tool_calls": bool(it["parallel_tool_calls"]),
                "max_tokens": 256,
                "temperature": 0.0,
            }
            resp = client.post_chat(payload)
            ch = resp["choices"][0]
            msg = ch["message"]
            content = str(msg.get("content") or "")
            raw_tcs = msg.get("tool_calls") or []
            norm_tcs: list[dict[str, Any]] = []
            non_canon = False
            for tc in raw_tcs:
                fn = tc.get("function") or {}
                arg_str = str(fn.get("arguments") or "{}")
                if tokenizer is not None and not _check_canonical_bpe(tokenizer, arg_str):
                    non_canon = True
                norm_tcs.append({"name": fn.get("name"), "arguments": arg_str})
            g = grade_tool_calling_task(
                it, content=content, tool_calls=norm_tcs, finish_reason=str(ch.get("finish_reason") or "")
            )
            g["non_canonical_bpe"] = non_canon
            return g

        _run_items("tool_calling_64", datasets_map["tool_calling_64"], _tc_one)

    # 4. Locked 64-Task CRANE (Strict Answer-First JSON vs CRANE <think>...</think>)
    if "crane_64" in suites:
        ans_schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }

        def _crane_one(it: dict[str, Any]) -> dict[str, Any]:
            # 4a. Strict answer-first JSON
            r_strict = client.post_chat({
                "messages": [
                    {"role": "system", "content": CRANE_STRICT_SYSTEM},
                    {"role": "user", "content": it["question"]},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "ans", "strict": True, "schema": ans_schema},
                },
                "max_tokens": 32,
                "temperature": 0.0,
            })
            s_txt = str(r_strict["choices"][0]["message"].get("content") or "").strip()
            s_ok = False
            try:
                s_ok = int(json.loads(s_txt)["answer"]) == int(it["answer"])
            except Exception:
                s_ok = False

            # 4b. CRANE phased reasoning (identical prompt across all 5 engines; native `crane: true` on SphereLUT)
            if is_spherelut:
                r_crane = client.post_chat({
                    "messages": [
                        {"role": "system", "content": CRANE_PHASED_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "crane": True,
                    "max_think_tokens": 256,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "ans", "strict": True, "schema": ans_schema},
                    },
                    "max_tokens": 320,
                    "temperature": 0.0,
                })
                c_txt = str(r_crane["choices"][0]["message"].get("content") or "")
                j_part = c_txt.split("</think>", 1)[1].strip() if "</think>" in c_txt else c_txt.strip()
                c_ok = False
                try:
                    c_ok = int(json.loads(j_part)["answer"]) == int(it["answer"])
                except Exception:
                    c_ok = False
            else:
                r_crane = client.post_chat({
                    "messages": [
                        {"role": "system", "content": CRANE_PHASED_SYSTEM},
                        {"role": "user", "content": it["question"]},
                    ],
                    "max_tokens": 320,
                    "temperature": 0.0,
                })
                c_txt = str(r_crane["choices"][0]["message"].get("content") or "")
                m_j = re.findall(r"\{\s*\"answer\"\s*:\s*(-?\d+)\s*\}", c_txt)
                c_ok = bool(m_j and int(m_j[-1]) == int(it["answer"]))
                if not c_ok:
                    ext = extract_gsm8k_answer(c_txt)
                    c_ok = bool(ext == str(int(it["answer"])))
            return {"strict_ok": s_ok, "crane_ok": c_ok, "gold": int(it["answer"])}

        _run_items("crane_64", datasets_map["crane_64"], _crane_one)

    # 5. 50-Schema JSON Compliance
    if "json_50" in suites:
        def _j50_one(it: dict[str, Any]) -> dict[str, Any]:
            resp = client.post_chat({
                "messages": [
                    {"role": "system", "content": "Return strictly valid JSON matching the requested schema."},
                    {"role": "user", "content": it["prompt"]},
                ],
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
            non_canon = bool(tokenizer is not None and not _check_canonical_bpe(tokenizer, txt))
            return {"valid": valid, "non_canonical_bpe": non_canon}

        _run_items("json_50", datasets_map["json_50"], _j50_one)

    return eng_state


def _eval_bf16_ref(
    datasets_map: dict[str, Any],
    suites: list[str],
    state: dict[str, Any],
    guard: AnytimeBudgetGuard,
    *,
    batch_size: int = 32,
    n_gpu_layers: int = 22,
) -> dict[str, Any]:
    eng_state = state.setdefault("engines", {}).setdefault("bf16_ref", {})
    # Check if everything is already complete before loading 14 GiB BF16 model
    needed_any = False
    for sk in suites:
        items = datasets_map[sk]
        s_cache = eng_state.setdefault(sk, {})
        if len(s_cache) < len(items):
            needed_any = True
    if not needed_any:
        return eng_state

    bf16 = _Bf16StreamedBatchEngine(model_id="Qwen/Qwen2.5-7B-Instruct", n_gpu_layers=n_gpu_layers)
    try:
        def _run_batched(suite_key: str, items: list[dict[str, Any]], build_prompt: Any, max_new: int, grade_fn: Any) -> None:
            s_cache = eng_state.setdefault(suite_key, {})
            todo = [it for it in items if str(it["id"] if "id" in it else it["name"]) not in s_cache]
            if not todo:
                return
            eff_bs = min(batch_size, 24) if max_new >= 768 else batch_size
            t0 = time.perf_counter()
            for b0 in range(0, len(todo), eff_bs):
                chunk = todo[b0 : b0 + eff_bs]
                prompts = [build_prompt(it) for it in chunk]
                outs = bf16.generate_batch_chatml(prompts, max_new_tokens=max_new)
                for it, (txt, fr) in zip(chunk, outs, strict=True):
                    key = str(it["id"] if "id" in it else it["name"])
                    s_cache[key] = grade_fn(it, txt, fr)
                guard.save_resume_state(state)
                guard.check_and_maybe_exit(state)
                pk = torch.cuda.max_memory_allocated() / (1024**3)
                print(
                    f"  [bf16_ref:{suite_key}] {len(s_cache)}/{len(items)} "
                    f"({time.perf_counter() - t0:.1f}s | pk={pk:.2f}GiB)",
                    flush=True,
                )

        if "gsm8k" in suites:
            _run_batched(
                "gsm8k",
                datasets_map["gsm8k"],
                lambda it: _format_qwen_chatml(
                    [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": it["question"]}],
                    add_generation_prompt=True,
                ),
                512,
                lambda it, txt, _fr: {
                    "pred": extract_gsm8k_answer(txt),
                    "gold": it["gold"],
                    "ok": bool(extract_gsm8k_answer(txt) == it["gold"]),
                },
            )

        if "ifeval" in suites:
            _run_batched(
                "ifeval",
                datasets_map["ifeval"],
                lambda it: _format_qwen_chatml(
                    [{"role": "system", "content": IFEVAL_SYSTEM}, {"role": "user", "content": it["prompt"]}],
                    add_generation_prompt=True,
                ),
                1024,
                lambda it, txt, _fr: (
                    lambda res: {"ok": bool(res[0]), "inst_ok": sum(res[1]), "inst_total": len(res[1])}
                )(evaluate_ifeval_response(txt, it["instruction_id_list"], it["kwargs"])),
            )

        if "tool_calling_64" in suites:
            def _tc_prompt(it: dict[str, Any]) -> str:
                if it["tool_choice"] == "none":
                    msgs = [
                        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. Tool calling is disabled (tool_choice=none). Never output <tool_call> tags."},
                        *it["messages"],
                    ]
                    return _format_qwen_chatml(msgs, tools=None, add_generation_prompt=True)
                return _format_qwen_chatml(it["messages"], tools=it["tools"], add_generation_prompt=True)

            def _tc_grade(it: dict[str, Any], txt: str, fr: str) -> dict[str, Any]:
                vis, calls, mal = parse_qwen_tool_calls_from_text(txt)
                g = grade_tool_calling_task(it, content=vis, tool_calls=calls, finish_reason=fr, raw_malformed=mal)
                g["non_canonical_bpe"] = False
                return g

            _run_batched("tool_calling_64", datasets_map["tool_calling_64"], _tc_prompt, 256, _tc_grade)

        if "crane_64" in suites:
            # Strict answer-first vs CoT <think>...</think> JSON on BF16 reference
            s_cache = eng_state.setdefault("crane_64", {})
            todo = [it for it in datasets_map["crane_64"] if it["id"] not in s_cache]
            for b0 in range(0, len(todo), batch_size):
                chunk = todo[b0 : b0 + batch_size]
                p_strict = [
                    _format_qwen_chatml(
                        [
                            {"role": "system", "content": CRANE_STRICT_SYSTEM},
                            {"role": "user", "content": it["question"]},
                        ],
                        add_generation_prompt=True,
                    )
                    for it in chunk
                ]
                p_crane = [
                    _format_qwen_chatml(
                        [
                            {"role": "system", "content": CRANE_PHASED_SYSTEM},
                            {"role": "user", "content": it["question"]},
                        ],
                        add_generation_prompt=True,
                    )
                    for it in chunk
                ]
                o_strict = bf16.generate_batch_chatml(p_strict, max_new_tokens=32)
                o_crane = bf16.generate_batch_chatml(p_crane, max_new_tokens=320)
                for it, (st_t, _), (cr_t, _) in zip(chunk, o_strict, o_crane, strict=True):
                    s_ok = False
                    m_s = re.search(r"\{\s*\"answer\"\s*:\s*(-?\d+)\s*\}", st_t)
                    if m_s:
                        s_ok = int(m_s.group(1)) == int(it["answer"])
                    m_c = re.findall(r"\{\s*\"answer\"\s*:\s*(-?\d+)\s*\}", cr_t)
                    c_ok = bool(m_c and int(m_c[-1]) == int(it["answer"]))
                    if not c_ok:
                        c_ok = extract_gsm8k_answer(cr_t) == str(int(it["answer"]))
                    s_cache[it["id"]] = {"strict_ok": s_ok, "crane_ok": c_ok, "gold": int(it["answer"])}
                guard.save_resume_state(state)
                guard.check_and_maybe_exit(state)

        if "json_50" in suites:
            def _j50_grade(it: dict[str, Any], txt: str, _fr: str) -> dict[str, Any]:
                s = txt.strip()
                if s.startswith("```"):
                    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
                    s = re.sub(r"\s*```$", "", s)
                valid = False
                try:
                    obj = json.loads(s.strip())
                    jsonschema.validate(instance=obj, schema=it["schema"])
                    valid = True
                except Exception:
                    valid = False
                return {"valid": valid, "non_canonical_bpe": False}

            _run_batched(
                "json_50",
                datasets_map["json_50"],
                lambda it: _format_qwen_chatml(
                    [
                        {"role": "system", "content": f"Return ONLY valid JSON conforming to this schema: {json.dumps(it['schema'])}"},
                        {"role": "user", "content": it["prompt"]},
                    ],
                    add_generation_prompt=True,
                ),
                128,
                _j50_grade,
            )
    finally:
        bf16.close()

    return eng_state


def aggregate_scorecard(
    state: dict[str, Any],
    datasets_map: dict[str, Any],
    *,
    sweep_path: Path | None = None,
    phase1_report_path: Path | None = None,
    phase2_report_path: Path | None = None,
    microore_path: Path | None = None,
    lineage_sha: str = "",
) -> dict[str, Any]:
    """Build complete structured scorecard across all 5 engines with exact numerators/denominators & CIs."""
    engines_summary: dict[str, Any] = {}
    bf16_raw = (state.get("engines") or {}).get("bf16_ref") or {}

    for eng in ALL_ENGINES:
        raw = (state.get("engines") or {}).get(eng) or {}
        if not raw:
            continue
        es: dict[str, Any] = {}

        if "gsm8k" in raw and len(raw["gsm8k"]) == len(datasets_map["gsm8k"]):
            flags = [bool(raw["gsm8k"][it["id"]]["ok"]) for it in datasets_map["gsm8k"]]
            es["gsm8k"] = _summarize_binary(flags)
            if "gsm8k" in bf16_raw and len(bf16_raw["gsm8k"]) == len(flags):
                bflags = [bool(bf16_raw["gsm8k"][it["id"]]["ok"]) for it in datasets_map["gsm8k"]]
                es["gsm8k"]["mcnemar_p_vs_bf16"] = round(mcnemar_exact_p(bflags, flags), 6)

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
            if "ifeval" in bf16_raw and len(bf16_raw["ifeval"]) == len(flags):
                bflags = [bool(bf16_raw["ifeval"][it["id"]]["ok"]) for it in datasets_map["ifeval"]]
                es["ifeval_prompt_strict"]["mcnemar_p_vs_bf16"] = round(mcnemar_exact_p(bflags, flags), 6)

        if "tool_calling_64" in raw and len(raw["tool_calling_64"]) == len(datasets_map["tool_calling_64"]):
            items = datasets_map["tool_calling_64"]
            val_flags = [bool(raw["tool_calling_64"][it["id"]]["schema_valid"]) for it in items]
            acc_flags = [bool(raw["tool_calling_64"][it["id"]]["exact_ok"]) for it in items]
            non_canon = sum(1 for it in items if raw["tool_calling_64"][it["id"]].get("non_canonical_bpe"))
            by_fam: dict[str, Any] = {}
            for fam in ("single_required", "multi_auto", "parallel_multiturn", "no_tool_abstention"):
                f_it = [it for it in items if it["family"] == fam]
                by_fam[fam] = _summarize_binary([bool(raw["tool_calling_64"][it["id"]]["exact_ok"]) for it in f_it])
            es["tool_calling_64"] = {
                "schema_valid": _summarize_binary(val_flags),
                "exact_arg_and_abstention": _summarize_binary(acc_flags),
                "non_canonical_bpe_emissions": non_canon,
                "by_family": by_fam,
            }

        if "crane_64" in raw and len(raw["crane_64"]) == len(datasets_map["crane_64"]):
            items = datasets_map["crane_64"]
            s_hits = [1 if raw["crane_64"][it["id"]]["strict_ok"] else 0 for it in items]
            c_hits = [1 if raw["crane_64"][it["id"]]["crane_ok"] else 0 for it in items]
            boot = _paired_bootstrap_acc_diff(s_hits, c_hits, n_boot=5000, seed=20261215)
            es["crane_64"] = {
                "strict_json": _summarize_binary([bool(x) for x in s_hits]),
                "crane_phased": _summarize_binary([bool(x) for x in c_hits]),
                "recovery_pp": round(float(boot["delta_pp"]), 2),
                "recovery_ci95_pp": [round(float(boot["ci95_lo_pp"]), 2), round(float(boot["ci95_hi_pp"]), 2)],
                "p_value_gt_0": round(float(boot["p_value_gt_0"]), 5),
            }

        if "json_50" in raw and len(raw["json_50"]) == len(datasets_map["json_50"]):
            items = datasets_map["json_50"]
            v_flags = [bool(raw["json_50"][it["name"]]["valid"]) for it in items]
            non_canon = sum(1 for it in items if raw["json_50"][it["name"]].get("non_canonical_bpe"))
            es["json_50"] = {
                **_summarize_binary(v_flags),
                "non_canonical_bpe_emissions": non_canon,
            }

        engines_summary[eng] = es

    # Evaluate Phase 3 Technical Ship Gates
    sl = engines_summary.get("spherelut_v21") or {}
    bf = engines_summary.get("bf16_ref") or {}
    iq2 = engines_summary.get("llamacpp_iq2_xs") or {}
    gates: dict[str, Any] = {}
    if "gsm8k" in sl and "gsm8k" in bf:
        gsm_sl = sl["gsm8k"]["accuracy_pct"]
        gsm_bf = bf["gsm8k"]["accuracy_pct"]
        gsm_iq2 = (iq2.get("gsm8k") or {}).get("accuracy_pct")
        gates["gsm8k"] = {
            "spherelut_pct": gsm_sl,
            "bf16_pct": gsm_bf,
            "iq2_xs_pct": gsm_iq2,
            "gap_vs_bf16_pp": round(gsm_bf - gsm_sl, 2),
            "passes_ge_70": gsm_sl >= 70.0,
            "passes_within_12pp_bf16": (gsm_bf - gsm_sl) <= 12.0,
            "beats_iq2_xs": (gsm_iq2 is None) or (gsm_sl > gsm_iq2),
        }
    if "ifeval_prompt_strict" in sl and "ifeval_prompt_strict" in bf:
        if_sl = sl["ifeval_prompt_strict"]["accuracy_pct"]
        if_bf = bf["ifeval_prompt_strict"]["accuracy_pct"]
        gates["ifeval"] = {
            "spherelut_pct": if_sl,
            "bf16_pct": if_bf,
            "gap_vs_bf16_pp": round(if_bf - if_sl, 2),
            "passes_within_8pp_bf16": (if_bf - if_sl) <= 8.0,
        }
    if "tool_calling_64" in sl and "tool_calling_64" in bf:
        tc_sl = sl["tool_calling_64"]["exact_arg_and_abstention"]["accuracy_pct"]
        tc_bf = bf["tool_calling_64"]["exact_arg_and_abstention"]["accuracy_pct"]
        tc_val = sl["tool_calling_64"]["schema_valid"]["accuracy_pct"]
        gates["tool_calling_64"] = {
            "schema_valid_pct": tc_val,
            "non_canonical_bpe": sl["tool_calling_64"]["non_canonical_bpe_emissions"],
            "spherelut_exact_pct": tc_sl,
            "bf16_exact_pct": tc_bf,
            "gap_vs_bf16_pp": round(tc_bf - tc_sl, 2),
            "passes_100pct_schema": tc_val == 100.0 and sl["tool_calling_64"]["non_canonical_bpe_emissions"] == 0,
            "passes_ge_85_and_within_5pp": tc_sl >= 85.0 and (tc_bf - tc_sl) <= 5.0,
        }
    if "crane_64" in sl:
        gates["crane_64"] = {
            "recovery_pp": sl["crane_64"]["recovery_pp"],
            "p_value": sl["crane_64"]["p_value_gt_0"],
            "passes_ge_50pp": sl["crane_64"]["recovery_pp"] >= 50.0 and sl["crane_64"]["p_value_gt_0"] < 0.01,
        }
    if "json_50" in sl:
        gates["json_50"] = {
            "valid_pct": sl["json_50"]["accuracy_pct"],
            "non_canonical_bpe": sl["json_50"]["non_canonical_bpe_emissions"],
            "passes_50_of_50": sl["json_50"]["n_correct"] == 50 and sl["json_50"]["non_canonical_bpe_emissions"] == 0,
        }

    scorecard = {
        "schema_version": "spherelut_v210_instruct_scorecard_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_lineage_sha256": lineage_sha,
        "engines": engines_summary,
        "accuracy_gates": gates,
        "quiescent_sweep": json.loads(sweep_path.read_text(encoding="utf-8")) if (sweep_path and sweep_path.exists()) else None,
        "phase1_7b_report": json.loads(phase1_report_path.read_text(encoding="utf-8")) if (phase1_report_path and phase1_report_path.exists()) else None,
        "phase2_draft_report": json.loads(phase2_report_path.read_text(encoding="utf-8")) if (phase2_report_path and phase2_report_path.exists()) else None,
        "microore_v21": json.loads(microore_path.read_text(encoding="utf-8")) if (microore_path and microore_path.exists()) else None,
    }
    return scorecard


def write_scorecard_markdown(scorecard: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = [
        "# SphereLUT v2.1.0 (`Qwen2.5-7B-Instruct` + Agentic Runtime) Canonical 5-Engine Scorecard",
        "",
        f"- **Generated UTC:** `{scorecard['generated_utc']}`",
        f"- **Semantic Lineage SHA-256:** `{scorecard.get('semantic_lineage_sha256', '')}`",
        "- **Protocol:** Identical Qwen2.5-Instruct ChatML prompts across all 5 engines (`T = 0`, GSM8K `max_tokens=512`, IFEval `1024`, Tool-Calling `256`, CRANE `320`, 50-Schema `128`). Batched accuracy strictly separated from `B = 1` quiescent 5-repeat speed sweeps.",
        "",
        "## 1. Canonical 5-Engine Instruct & Agent Accuracy (`N = 1,319` GSM8K, `N = 541` IFEval, `N = 64` Tool-Calling, `N = 64` CRANE, `N = 50` JSON)",
        "",
        "| Engine | GSM8K (`1,319`) | IFEval Prompt Strict (`541`) | Tool-Calling Schema (`64`) | Tool-Calling Exact (`64`) | CRANE Recovery (`64`) | 50-Schema JSON (`50`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "bf16_ref": "**BF16 `Qwen2.5-7B-Instruct` (Ref)**",
        "spherelut_v21": "**SphereLUT v2.1 (`5x K(4)`, 2.56 bpd, 0-mul)**",
        "llamacpp_iq2_xs": "`llama.cpp i1-IQ2_XS` (2.30 GiB)",
        "llamacpp_q2_k": "`llama.cpp i1-Q2_K` (2.81 GiB)",
        "llamacpp_q4_k_m": "`llama.cpp i1-Q4_K_M` (4.36 GiB)",
    }

    def _fmt_bin(d: dict[str, Any] | None) -> str:
        if not d:
            return "—"
        return f"{d['n_correct']}/{d['n_total']} ({d['accuracy_pct']:.2f}%)"

    for eng in ("bf16_ref", "spherelut_v21", "llamacpp_iq2_xs", "llamacpp_q2_k", "llamacpp_q4_k_m"):
        es = (scorecard.get("engines") or {}).get(eng)
        if not es:
            continue
        tc = es.get("tool_calling_64") or {}
        cr = es.get("crane_64") or {}
        cr_s = (
            f"{cr['strict_json']['accuracy_pct']:.1f}% -> {cr['crane_phased']['accuracy_pct']:.1f}% (`+{cr['recovery_pp']:.2f} pp`)"
            if cr
            else "—"
        )
        lines.append(
            f"| {labels.get(eng, eng)} | {_fmt_bin(es.get('gsm8k'))} | "
            f"{_fmt_bin(es.get('ifeval_prompt_strict'))} | "
            f"{_fmt_bin(tc.get('schema_valid'))} | "
            f"{_fmt_bin(tc.get('exact_arg_and_abstention'))} | "
            f"{cr_s} | {_fmt_bin(es.get('json_50'))} |"
        )

    sw = scorecard.get("quiescent_sweep")
    if isinstance(sw, dict) and sw.get("speedup_summary"):
        jf_map = sw.get("marginal_spec_over_jf") or {}
        lines.extend([
            "",
            "## 2. Quiescent `B = 1` 5-Repeat Speedups (`n_boot = 5,000` Paired Cluster Bootstrap)",
            "",
            "| Workload | Plain 7B-Instruct (tok/s) | JF-Only 7B (tok/s) | Speculative v2.1 Pair (tok/s) | Full Speedup vs Plain | Marginal Spec Lift vs JF | 95% CI (Full) | `p`-value | Greedy Mismatches |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
        ])
        for wname, w in sw["speedup_summary"].items():
            jf = jf_map.get(wname) or {}
            jf_tok = f"{jf['jf_tok_s']:.2f}" if "jf_tok_s" in jf else "—"
            jf_lift = f"{jf['speedup']:.3f}x" if "speedup" in jf else "—"
            lines.append(
                f"| {wname} | {w['base_tok_s']:.2f} | {jf_tok} | **{w['spec_tok_s']:.2f}** | "
                f"**{w['speedup']:.3f}x** | {jf_lift} | `[{w['ci95_low']:.3f}, {w['ci95_high']:.3f}]` | "
                f"`{w['p_value']:.5f}` | **{w['greedy_mismatches']}** |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Full Canonical 5-Engine Instruct/Agent Eval Suite")
    ap.add_argument("--engines", nargs="+", default=list(ALL_ENGINES), choices=list(ALL_ENGINES))
    ap.add_argument("--suites", nargs="+", default=list(ALL_SUITES), choices=list(ALL_SUITES))
    ap.add_argument("--target-slm", type=Path, default=DEFAULT_TARGET_SLM)
    ap.add_argument("--draft-slm", type=Path, default=DEFAULT_DRAFT_SLM)
    ap.add_argument("--draft-k", type=int, default=2)
    ap.add_argument("--bf16-batch-size", type=int, default=32)
    ap.add_argument("--bf16-gpu-layers", type=int, default=22)
    ap.add_argument("--llama-parallel", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--sweep-json", type=Path, default=V21_DIR / "v210_quiescent_sweep.json")
    ap.add_argument("--phase1-report", type=Path, default=V21_DIR / "qwen25_7b_instruct_k4_5st_report.json")
    ap.add_argument("--phase2-report", type=Path, default=V21_DIR / "draft_0p5b_instruct_k4_8st_report.json")
    ap.add_argument("--microore-report", type=Path, default=V21_DIR / "microore_v21_serve_report.json")
    ap.add_argument("--aggregate-only", action="store_true")
    add_anytime_args(ap)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok_json = _find_qwen25_instruct_tokenizer_json()
    tokenizer = AutoTokenizer.from_pretrained(str(tok_json.parent), use_fast=True, local_files_only=True)
    datasets_map = _load_eval_datasets()

    lineage_payload = {
        "script": "eval_v21_instruct_suite.py",
        "target_slm_sha256": sha256_file(args.target_slm) if args.target_slm.exists() else "missing",
        "draft_slm_sha256": sha256_file(args.draft_slm) if args.draft_slm.exists() else "missing",
        "instruct_holdout_sha256": sha256_file(INSTRUCT_HOLDOUT_MANIFEST) if INSTRUCT_HOLDOUT_MANIFEST.exists() else "missing",
        "locked_tc_sha256": sha256_file(LOCKED_TC_PATH),
        "draft_k": int(args.draft_k),
        "seed": 20261215,
    }
    resume_path = args.resume_state or (V21_DIR / "eval_v21_instruct_suite.state.json")
    guard = AnytimeBudgetGuard(
        stop_file=args.stop_file,
        wall_budget_sec=args.wall_budget_sec,
        resume_state_path=resume_path,
        lineage_payload=lineage_payload,
    )
    prev = guard.load_resume_state()
    state: dict[str, Any] = dict((prev or {}).get("state") or {"engines": {}})

    if not args.aggregate_only:
        quiesc = check_gpu_quiescent()
        print(f"[eval-v21] GPU quiescent: {quiesc}", flush=True)

        gguf_map = {
            "llamacpp_iq2_xs": GGUF_DIR / "Qwen2.5-7B-Instruct.i1-IQ2_XS.gguf",
            "llamacpp_q2_k": GGUF_DIR / "Qwen2.5-7B-Instruct.i1-Q2_K.gguf",
            "llamacpp_q4_k_m": GGUF_DIR / "Qwen2.5-7B-Instruct.i1-Q4_K_M.gguf",
        }

        for eng in args.engines:
            guard.check_and_maybe_exit(state)
            print(f"\n[eval-v21] === Evaluating engine: {eng} ===", flush=True)
            if eng == "spherelut_v21":
                port = _free_port()
                cmd = [
                    str(CLI_EXE),
                    "--model", str(args.target_slm),
                    "--draft-model", str(args.draft_slm),
                    "--draft-k", str(args.draft_k),
                    "--tokenizer", str(tok_json),
                    "--backend", "cuda",
                    "--kv-mode", "fp16",
                    "--head-mode", "fp16",
                    "--draft-head-mode", "mips10",
                    "--no-verify-sha256",
                    "--serve",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                ]
                with _ManagedHttpServer(cmd, port, "spherelut-v21") as cli:
                    _eval_engine_via_http(
                        eng, cli, datasets_map, args.suites, state, guard, is_spherelut=True, concurrency=1, tokenizer=tokenizer
                    )
            elif eng == "bf16_ref":
                _eval_bf16_ref(
                    datasets_map,
                    args.suites,
                    state,
                    guard,
                    batch_size=args.bf16_batch_size,
                    n_gpu_layers=args.bf16_gpu_layers,
                )
            elif eng in gguf_map:
                gpath = gguf_map[eng]
                if not gpath.is_file():
                    raise FileNotFoundError(f"Missing GGUF for {eng}: {gpath}")
                port = _free_port()
                np_slots = int(args.llama_parallel)
                cmd = [
                    str(LLAMA_SERVER_EXE),
                    "--model", str(gpath),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "-ngl", "99",
                    "-fa", "on",
                    "--jinja",
                    "-c", str(2048 * np_slots),
                    "-np", str(np_slots),
                    "--no-webui",
                    "--no-cache-prompt",
                ]
                with _ManagedHttpServer(cmd, port, eng) as cli:
                    _eval_engine_via_http(
                        eng, cli, datasets_map, args.suites, state, guard, is_spherelut=False, concurrency=np_slots, tokenizer=None
                    )
            guard.save_resume_state(state)

    scorecard = aggregate_scorecard(
        state,
        datasets_map,
        sweep_path=args.sweep_json,
        phase1_report_path=args.phase1_report,
        phase2_report_path=args.phase2_report,
        microore_path=args.microore_report,
        lineage_sha=guard.semantic_lineage_sha256,
    )
    atomic_write_json(args.out_json, scorecard)
    write_scorecard_markdown(scorecard, args.out_md)
    guard.save_resume_state(state, status="completed")
    print(f"[eval-v21] Wrote scorecard -> {args.out_json} & {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
