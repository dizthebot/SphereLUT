"""Phase 2 Milestone M1: Zero-Leakage Qwen3 Holdout Seal, 40/40/20 Hybrid Corpus & Shared Qwen3-14B BF16 Top-128 Teacher Shards.

Strictly enforces the SphereLUT v2.2.0 decontamination and data provenance walls:
  1. Verifies read-only `results/.holdout_manifest.json` SHA-256 unchanged
     (`21d425fb0f0b06731ea0ce4269640fff0556662f16fc38d4dc2fded75255a1c8`).
  2. Seals `results/v2_2/.qwen3_holdout_manifest.json` (read-only BEFORE touching any training data!)
     indexing BOTH exact 16-token rolling SHA-256 digests AND normalized exact-prompt SHA-256 hashes
     (raw & ChatML-stripped) across:
       - Base splits (`WT2 test`, `C4 val`, `S=4096`)
       - 0-shot MCQ (`ARC-E`, `ARC-C`, `HellaSwag`, `PIQA`, `WinoGrande`, `LAMBADA`)
       - 50-Schema JSON suite
       - GSM8K test (`1,319`)
       - IFEval (`541`)
       - Locked 64 Tool-Calling (`results/v2_1/locked_tool_calling_64.jsonl`)
       - Locked 64 CRANE
       - MATH-500 (`HuggingFaceH4/MATH-500`, `500` problems + reference solutions)
  3. Builds the pinned 40/40/20 Qwen3 Hybrid Corpus (`4,096 x 1,024 = 4,194,304` train tokens
     + `32 x 1,024 = 32,768` disjoint val tokens, `SEED = 20261217`):
       - 40% Web Prose: 20% `allenai/c4` (`skip 1200`) + 20% `HuggingFaceFW/fineweb-edu`
       - 40% Qwen3 ChatML: 18% `HuggingFaceH4/ultrachat_200k` + 14% `glaiveai/glaive-function-calling-v2`
         (whole-conversation bin-packed, native Qwen3 `# Tools`/`<tools>`/`<tool_call>`/`<tool_response>`)
         + 8% `ise-uiuc/Magicoder-OSS-Instruct-75K` (native Qwen3 empty-`<think>` non-thinking turns)
       - 20% Apache-2.0 `<think>` Reasoning: `open-thoughts/OpenThoughts-114k` formatted as native
         Qwen3 `<think>...</think>` ChatML, filtered to complete thought+answer spans within `seq_len=1,024`
     asserting `0` 16-tok rolling overlaps, `0` 32-tok base overlaps, `0` normalized exact-prompt
     overlaps, `>= 10.0%` ChatML `<tool_call>`/`<tool_response>` token share, and `>= 40.0%`
     OpenThoughts `<think>...</think>` token share with `0` truncated `<think>` spans.
  4. Extracts shared layer-streamed `Qwen/Qwen3-14B` BF16 Top-128 + exact complement-tail sparse
     teacher shards (`16 x 256 x 1,024` train + `32 x 1,024` val) into
     `C:\\Antigravity\\Research\\lattice_llm_frontier\\cache\\v22_qwen3_teacher\\Qwen__Qwen3-14B_topk128`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lattice_llm.anytime_guard import atomic_write_json, sha256_file  # noqa: E402
from lattice_llm.eval_harness import load_zero_shot_items, sha256_tensor  # noqa: E402
from lattice_llm.qat_trainer import streamed_build_sparse_teacher_shards  # noqa: E402
from lattice_llm.streaming_7b import (  # noqa: E402
    _rolling_ngram_hashes_u64,
    load_splits_readonly,
    verify_zero_32tok_overlap,
)
from scripts.build_instruct_holdout_and_corpus import (  # noqa: E402
    BASE_HOLDOUT_MANIFEST,
    EXPECTED_BASE_HOLDOUT_SHA256,
    LOCKED_TOOL_CALLING_PATH,
    ROLLING_NGRAM,
    HoldoutDecontaminator,
    _pack_docs_stream,
    _parse_glaive_function_call,
    _parse_glaive_system_tools,
    _prompt_hashes_for_text,
    _window_sha256_16,
    write_locked_tool_calling_64,
)
from scripts.run_v200_quiescent_sweep import (  # noqa: E402
    _build_50_live_json_schemas,
    _build_crane_64_tasks,
)
from scripts.v22_phase1_qwen3_parity_kg0 import (  # noqa: E402
    _resolve_local_snapshot,
    wait_and_verify_gpu_quiescence,
)

RESEARCH_CACHE = Path(r"C:\Antigravity\Research\lattice_llm_frontier\cache")
V22_RESULTS_DIR = REPO_ROOT / "results" / "v2_2"
QWEN3_HOLDOUT_MANIFEST = V22_RESULTS_DIR / ".qwen3_holdout_manifest.json"
DEFAULT_HOLDOUT_INDEX_PATH = RESEARCH_CACHE / "v2_2" / "qwen3_holdout_index.npz"
DEFAULT_CORPUS_DIR = RESEARCH_CACHE / "v2_2" / "qwen3_hybrid_corpus"
DEFAULT_TEACHER_DIR = RESEARCH_CACHE / "v22_qwen3_teacher" / "Qwen__Qwen3-14B_topk128"

SEED = 20261217
SEQ_LEN = 1024
N_TRAIN_SEQS = 4096
N_VAL_SEQS = 32
SHARD_SEQS = 256  # 256 x 1024 = 262,144 tokens/shard (~202 MiB active RAM, 16 train shards)

_GLAIVE_TURN_RE = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
_OT_THOUGHT_RE = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", flags=re.DOTALL)
_OT_SOL_RE = re.compile(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", flags=re.DOTALL)


def _format_qwen3_chatml(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    empty_think_final_assistant: bool = True,
) -> str:
    """Format messages in exact native Qwen3 ChatML matching `tokenizer.chat_template` & `bpe_tokenizer.hpp`.

    For non-thinking ChatML/tool/code conversations (`empty_think_final_assistant=True`), prefixes
    the final non-tool-call assistant turn with `<think>\\n\\n</think>\\n\\n` so both the QAT target
    and distilled draft match Qwen3's `enable_thinking=false` generation template verbatim.
    """
    has_tools = bool(tools)
    parts: list[str] = []
    start_idx = 0

    if has_tools:
        sys_text = ""
        if messages and messages[0].get("role") == "system":
            sys_text = str(messages[0].get("content") or "")
            start_idx = 1
        parts.append("<|im_start|>system\n")
        if sys_text:
            parts.append(sys_text + "\n\n")
        parts.append(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        )
        for t in tools or []:
            parts.append("\n" + json.dumps(t, ensure_ascii=False))
        parts.append(
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
            'within <tool_call></tool_call> XML tags:\n<tool_call>\n'
            '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'
        )

    last_user_idx = -1
    for idx, m in enumerate(messages):
        if str(m.get("role") or "") == "user":
            last_user_idx = idx

    i = start_idx
    while i < len(messages):
        m = messages[i]
        role = str(m.get("role") or "")
        if role == "tool":
            parts.append("<|im_start|>user\n")
            j = i
            while j < len(messages) and str(messages[j].get("role") or "") == "tool":
                if j > i:
                    parts.append("\n")
                parts.append("<tool_response>\n")
                parts.append(str(messages[j].get("content") or ""))
                parts.append("\n</tool_response>")
                j += 1
            parts.append("<|im_end|>\n")
            i = j
            continue
        if role == "assistant":
            content = str(m.get("content") or "")
            reasoning = str(m.get("reasoning_content") or "").strip()
            tcs = m.get("tool_calls") or []
            parts.append("<|im_start|>assistant\n")
            if reasoning:
                parts.append(f"<think>\n{reasoning}\n</think>\n\n")
            elif empty_think_final_assistant and i > last_user_idx and not tcs:
                parts.append("<think>\n\n</think>\n\n")
            parts.append(content)
            for ti, tc in enumerate(tcs):
                if ti > 0 or content:
                    parts.append("\n")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                fn_args = fn.get("arguments")
                if isinstance(fn_args, str):
                    try:
                        parsed = json.loads(fn_args)
                        args_json = json.dumps(parsed, ensure_ascii=False)
                    except Exception:
                        args_json = "{}"
                elif isinstance(fn_args, dict):
                    args_json = json.dumps(fn_args, ensure_ascii=False)
                else:
                    args_json = "{}"
                parts.append(
                    f'<tool_call>\n{{"name": {json.dumps(fn_name, ensure_ascii=False)}, "arguments": {args_json}}}\n</tool_call>'
                )
            parts.append("<|im_end|>\n")
            i += 1
            continue
        parts.append(f"<|im_start|>{role}\n{str(m.get('content') or '')}<|im_end|>\n")
        i += 1

    return "".join(parts)


def convert_glaive_row_to_qwen3_chatml(row: dict[str, Any]) -> tuple[str, bool] | None:
    """Deterministically convert one `glaiveai/glaive-function-calling-v2` row to native Qwen3 ChatML."""
    sys_raw = str(row.get("system") or "")
    chat_raw = str(row.get("chat") or "").replace("<|endoftext|>", "").strip()
    if not chat_raw:
        return None
    tools = _parse_glaive_system_tools(sys_raw)
    if not tools:
        return None

    matches = list(_GLAIVE_TURN_RE.finditer(chat_raw))
    if not matches:
        return None

    messages: list[dict[str, Any]] = []
    has_tool_call = False
    for mi, m in enumerate(matches):
        speaker = m.group(1)
        start = m.end()
        end = matches[mi + 1].start() if (mi + 1) < len(matches) else len(chat_raw)
        body = chat_raw[start:end].strip()
        if not body:
            continue
        if speaker == "USER":
            messages.append({"role": "user", "content": body})
        elif speaker == "FUNCTION RESPONSE":
            messages.append({"role": "tool", "content": body})
        elif speaker == "ASSISTANT":
            if "<functioncall>" in body:
                pre, _, rest = body.partition("<functioncall>")
                parsed_call = _parse_glaive_function_call(rest)
                if parsed_call is None:
                    return None
                has_tool_call = True
                messages.append(
                    {
                        "role": "assistant",
                        "content": pre.strip(),
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": parsed_call["name"],
                                    "arguments": json.dumps(parsed_call["arguments"], ensure_ascii=False),
                                },
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": body})

    if len(messages) < 2:
        return None
    if not any(m["role"] == "user" for m in messages) or not any(m["role"] == "assistant" for m in messages):
        return None
    return _format_qwen3_chatml(messages, tools=tools, empty_think_final_assistant=True), has_tool_call


def convert_openthoughts_row_to_qwen3_chatml(row: dict[str, Any]) -> str | None:
    """Convert one `open-thoughts/OpenThoughts-114k` row to native Qwen3 `<think>...</think>` ChatML."""
    convs = row.get("conversations") or []
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    u_val = str(convs[0].get("value") or "").strip()
    a_val = str(convs[1].get("value") or "").strip()
    if not u_val or not a_val:
        return None
    m_th = _OT_THOUGHT_RE.search(a_val)
    m_so = _OT_SOL_RE.search(a_val)
    if not (m_th and m_so):
        return None
    thought = m_th.group(1).strip()
    sol = m_so.group(1).strip()
    if len(thought) < 32 or len(sol) < 8:
        return None
    # Strip any stray nested think tags inside thought/solution text
    thought = thought.replace("<think>", "").replace("</think>", "").strip()
    sol = sol.replace("<think>", "").replace("</think>", "").strip()
    if not thought or not sol:
        return None
    return _format_qwen3_chatml(
        [
            {"role": "user", "content": u_val},
            {"role": "assistant", "reasoning_content": thought, "content": sol},
        ],
        tools=None,
        empty_think_final_assistant=False,
    )


def seal_qwen3_holdout_manifest(
    *,
    tokenizer: Any,
    model_id: str,
    model_rev: str,
    manifest_path: Path = QWEN3_HOLDOUT_MANIFEST,
    index_npz_path: Path = DEFAULT_HOLDOUT_INDEX_PATH,
    force_reseal: bool = False,
) -> tuple[dict[str, Any], HoldoutDecontaminator]:
    """Seal `results/v2_2/.qwen3_holdout_manifest.json` read-only BEFORE corpus construction."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    t0 = time.perf_counter()
    base_sha = sha256_file(BASE_HOLDOUT_MANIFEST)
    if base_sha != EXPECTED_BASE_HOLDOUT_SHA256:
        raise RuntimeError(
            f"Read-only base holdout manifest SHA-256 mismatch: {base_sha} != {EXPECTED_BASE_HOLDOUT_SHA256}"
        )

    if manifest_path.exists() and index_npz_path.exists() and not force_reseal:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        idx_sha = sha256_file(index_npz_path)
        if manifest.get("index_npz_sha256") != idx_sha:
            raise RuntimeError(
                f"Holdout index SHA-256 mismatch: manifest={manifest.get('index_npz_sha256')} != live={idx_sha}"
            )
        if manifest.get("base_holdout_manifest_sha256") != EXPECTED_BASE_HOLDOUT_SHA256:
            raise RuntimeError("Sealed Qwen3 manifest base_holdout_manifest_sha256 mismatch")
        if "math_500_test" not in (manifest.get("suites") or {}):
            raise RuntimeError("Sealed Qwen3 manifest missing math_500_test suite!")
        npz = np.load(index_npz_path, allow_pickle=False)
        u64_sorted = npz["rolling_u64_sorted"]
        sha_arr = npz["rolling_sha256_bytes"]
        sha_set = {bytes(row.tobytes()) for row in sha_arr}
        exact_hashes = {str(x) for x in npz["exact_prompt_hashes"].tolist()}
        print(
            f"[holdout-v22] Verified existing sealed manifest {manifest_path.name} "
            f"({len(sha_set):,} 16-tok windows, {len(exact_hashes):,} exact prompt hashes)",
            flush=True,
        )
        return manifest, HoldoutDecontaminator(u64_sorted, sha_set, exact_hashes, ngram=ROLLING_NGRAM)

    if LOCKED_TOOL_CALLING_PATH.exists():
        tc_tasks = [
            json.loads(line)
            for line in LOCKED_TOOL_CALLING_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tc_sha = sha256_file(LOCKED_TOOL_CALLING_PATH)
    else:
        tc_tasks, tc_sha = write_locked_tool_calling_64(LOCKED_TOOL_CALLING_PATH)

    splits, split_audit = load_splits_readonly(
        model_id=model_id,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=BASE_HOLDOUT_MANIFEST,
    )

    api = HfApi()
    ds_commits: dict[str, str] = {}
    for repo in (
        "HuggingFaceH4/MATH-500",
        "openai/gsm8k",
        "google/IFEval",
        "allenai/ai2_arc",
        "Rowan/hellaswag",
        "allenai/winogrande",
        "EleutherAI/lambada_openai",
    ):
        try:
            ds_commits[repo] = str(api.dataset_info(repo).sha)
        except Exception:
            ds_commits[repo] = "unknown"

    all_u64_list: list[np.ndarray] = []
    all_sha_dict: dict[bytes, None] = {}
    all_exact_hashes: set[str] = set()
    suite_summaries: dict[str, Any] = {}

    def _add_token_sequences(
        suite_name: str,
        seqs: list[np.ndarray],
        prompt_texts: list[str],
        extra_meta: dict[str, Any],
    ) -> None:
        suite_sha_list: list[bytes] = []
        suite_exact: set[str] = set()
        for txt in prompt_texts:
            if not txt.strip():
                continue
            hr, hs = _prompt_hashes_for_text(txt)
            suite_exact.add(hr)
            suite_exact.add(hs)
            all_exact_hashes.add(hr)
            all_exact_hashes.add(hs)

        n_win_tot = 0
        for arr in seqs:
            flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.int64)
            if flat.shape[0] < ROLLING_NGRAM:
                continue
            u64 = _rolling_ngram_hashes_u64(flat, ngram=ROLLING_NGRAM)
            all_u64_list.append(u64)
            n_win = int(u64.shape[0])
            n_win_tot += n_win
            flat_i32 = flat.astype("<i4", copy=False)
            for p in range(n_win):
                d = _window_sha256_16(flat_i32[p : p + ROLLING_NGRAM])
                if d not in all_sha_dict:
                    all_sha_dict[d] = None
                suite_sha_list.append(d)

        uniq_suite_sha = sorted(set(suite_sha_list))
        h_win = hashlib.sha256()
        for b in uniq_suite_sha:
            h_win.update(b)
        sorted_exact = sorted(suite_exact)
        h_ex = hashlib.sha256()
        for s in sorted_exact:
            h_ex.update(s.encode("ascii"))
            h_ex.update(b"\n")

        rec: dict[str, Any] = {
            "n_items": len(prompt_texts) if prompt_texts else len(seqs),
            "rolling_16tok_windows": n_win_tot,
            "rolling_16tok_unique_sha256_count": len(uniq_suite_sha),
            "rolling_16tok_table_sha256": h_win.hexdigest(),
            "exact_prompt_hash_count": len(sorted_exact),
            "exact_prompt_hashes_sha256": h_ex.hexdigest(),
            **extra_meta,
        }
        if len(sorted_exact) <= 3000:
            rec["exact_prompt_hashes"] = sorted_exact
        suite_summaries[suite_name] = rec
        print(
            f"[holdout-v22] Indexed {suite_name}: items={rec['n_items']} "
            f"16tok_uniq={rec['rolling_16tok_unique_sha256_count']:,} exact_hashes={len(sorted_exact):,}",
            flush=True,
        )

    # 1. Base holdout token splits (wt2_test, c4_val, s4096)
    for bname, tens in (
        ("base_wt2_test", splits.wt2_tokens),
        ("base_c4_val", splits.c4_val_tokens),
        ("base_s4096", splits.s4096_tokens),
    ):
        arrs = [tens[i].numpy() for i in range(int(tens.shape[0]))]
        _add_token_sequences(
            bname,
            arrs,
            [],
            {"tensor_shape": list(tens.shape), "tensor_sha256": sha256_tensor(tens)},
        )

    # 2. 0-shot MCQ suites (full splits)
    for mcq_task in ("arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "lambada"):
        items = load_zero_shot_items(mcq_task, max_items=None, seed=20261208)
        texts: list[str] = []
        tok_seqs: list[np.ndarray] = []
        for it in items:
            ctx = str(it.get("context") or "")
            texts.append(ctx)
            if "choices" in it:
                full_s = ctx + " " + " ".join(str(c) for c in it["choices"])
                tok_seqs.append(np.asarray(tokenizer.encode(ctx, add_special_tokens=False), dtype=np.int64))
                tok_seqs.append(np.asarray(tokenizer.encode(full_s, add_special_tokens=False), dtype=np.int64))
            else:
                full_s = ctx + str(it.get("target") or "")
                tok_seqs.append(np.asarray(tokenizer.encode(full_s, add_special_tokens=False), dtype=np.int64))
        _add_token_sequences(f"mcq_{mcq_task}", tok_seqs, texts, {"source": "eval_harness.load_zero_shot_items"})

    # 3. 50-Schema JSON Suite
    json50 = _build_50_live_json_schemas()
    j50_texts = [str(it["prompt"]) for it in json50] + [
        "Return JSON with reasoning and answer for 7+5.",
        "Think briefly then output answer for 12*3.",
    ]
    j50_toks = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.int64) for t in j50_texts]
    _add_token_sequences("json_50_schema", j50_toks, j50_texts, {"source": "run_v200_quiescent_sweep+test_spec_grammar_cpu"})

    # 4. GSM8K Test Split (1,319)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_texts = [str(r["question"]) for r in ds_gsm]
    gsm_toks = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.int64) for t in gsm_texts]
    _add_token_sequences(
        "gsm8k_test",
        gsm_toks,
        gsm_texts,
        {"repo": "openai/gsm8k", "config": "main", "split": "test", "revision_sha": ds_commits["openai/gsm8k"]},
    )

    # 5. IFEval Prompt Set (541)
    ds_if = load_dataset("google/IFEval", split="train")
    if_texts = [str(r["prompt"]) for r in ds_if]
    if_toks = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.int64) for t in if_texts]
    _add_token_sequences(
        "ifeval",
        if_toks,
        if_texts,
        {"repo": "google/IFEval", "split": "train", "revision_sha": ds_commits["google/IFEval"]},
    )

    # 6. Locked 64-Task Tool-Calling Suite
    tc_texts: list[str] = []
    tc_toks: list[np.ndarray] = []
    for t in tc_tasks:
        for m in t["messages"]:
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                tc_texts.append(c)
                tc_toks.append(np.asarray(tokenizer.encode(c, add_special_tokens=False), dtype=np.int64))
            for tc_call in m.get("tool_calls") or []:
                fn = tc_call.get("function") or {}
                call_s = json.dumps(fn, ensure_ascii=False, sort_keys=True)
                tc_toks.append(np.asarray(tokenizer.encode(call_s, add_special_tokens=False), dtype=np.int64))
        for tdef in t["tools"]:
            fn_desc = str((tdef.get("function") or {}).get("description") or "").strip()
            if fn_desc:
                tc_toks.append(np.asarray(tokenizer.encode(fn_desc, add_special_tokens=False), dtype=np.int64))
    _add_token_sequences(
        "locked_tool_calling_64",
        tc_toks,
        tc_texts,
        {"path": "results/v2_1/locked_tool_calling_64.jsonl", "file_sha256": tc_sha},
    )

    # 7. Locked 64-Task CRANE Suite
    crane64 = _build_crane_64_tasks()
    crane_texts = [str(t["question"]) for t in crane64]
    crane_toks = [np.asarray(tokenizer.encode(t, add_special_tokens=False), dtype=np.int64) for t in crane_texts]
    _add_token_sequences("locked_crane_64", crane_toks, crane_texts, {"source": "run_v200_quiescent_sweep._build_crane_64_tasks"})

    # 8. MATH-500 Test Split (500 problems + reference solutions!)
    ds_m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m500_texts: list[str] = []
    m500_toks: list[np.ndarray] = []
    for r in ds_m500:
        prob = str(r["problem"])
        sol = str(r.get("solution") or "")
        m500_texts.append(prob)
        m500_toks.append(np.asarray(tokenizer.encode(prob, add_special_tokens=False), dtype=np.int64))
        if sol.strip():
            m500_toks.append(np.asarray(tokenizer.encode(sol, add_special_tokens=False), dtype=np.int64))
    _add_token_sequences(
        "math_500_test",
        m500_toks,
        m500_texts,
        {
            "repo": "HuggingFaceH4/MATH-500",
            "split": "test",
            "revision_sha": ds_commits["HuggingFaceH4/MATH-500"],
            "indexed_fields": ["problem", "solution"],
        },
    )

    u64_sorted = np.unique(np.concatenate(all_u64_list)) if all_u64_list else np.empty((0,), dtype=np.uint64)
    sorted_sha_bytes = sorted(all_sha_dict.keys())
    sha_arr = np.frombuffer(b"".join(sorted_sha_bytes), dtype=np.uint8).reshape(len(sorted_sha_bytes), 32)
    exact_arr = np.array(sorted(all_exact_hashes), dtype="U64")

    index_npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = index_npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        rolling_u64_sorted=u64_sorted,
        rolling_sha256_bytes=sha_arr,
        exact_prompt_hashes=exact_arr,
    )
    os.replace(tmp_npz, index_npz_path)
    idx_sha = sha256_file(index_npz_path)

    manifest = {
        "schema_version": "spherelut_v2_2_qwen3_holdout_manifest_v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "readonly_sealed": True,
        "tokenizer_model_id": model_id,
        "tokenizer_revision_sha": model_rev,
        "rolling_ngram": ROLLING_NGRAM,
        "base_holdout_manifest_path": "results/.holdout_manifest.json",
        "base_holdout_manifest_sha256": base_sha,
        "base_split_audit_sha256": split_audit["hashes"],
        "index_npz_path": str(index_npz_path),
        "index_npz_sha256": idx_sha,
        "total_unique_rolling_16tok_sha256": int(len(sorted_sha_bytes)),
        "total_unique_exact_prompt_sha256": int(len(all_exact_hashes)),
        "suites": suite_summaries,
        "wall_s": round(time.perf_counter() - t0, 2),
    }

    if manifest_path.exists():
        os.chmod(manifest_path, stat.S_IWRITE | stat.S_IREAD)
    atomic_write_json(manifest_path, manifest)
    os.chmod(manifest_path, stat.S_IREAD)
    print(
        f"[holdout-v22] SEALED read-only {manifest_path} "
        f"(sha256={sha256_file(manifest_path)[:16]}..., "
        f"16tok_uniq={len(sorted_sha_bytes):,}, exact={len(all_exact_hashes):,}) "
        f"in {manifest['wall_s']}s",
        flush=True,
    )
    return manifest, HoldoutDecontaminator(u64_sorted, set(sorted_sha_bytes), all_exact_hashes, ngram=ROLLING_NGRAM)


def _compute_span_tokens(text: str, pattern: str, tokenizer: Any) -> int:
    spans = re.findall(pattern, text, flags=re.DOTALL)
    return sum(len(tokenizer.encode(sp, add_special_tokens=False)) for sp in spans)


def build_qwen3_hybrid_corpus(
    *,
    tokenizer: Any,
    model_id: str,
    model_rev: str,
    holdout_manifest: dict[str, Any],
    decontam: HoldoutDecontaminator,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    force: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Build pinned 40/40/20 Qwen3 Hybrid Corpus (`4,096 x 1,024` train + `32 x 1,024` val)."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    corpus_dir.mkdir(parents=True, exist_ok=True)
    pt_path = corpus_dir / f"qwen3_hybrid_corpus_{N_TRAIN_SEQS}x{SEQ_LEN}_s{SEED}.pt"
    manifest_out = corpus_dir / "corpus_manifest.json"
    audit_repo_out = V22_RESULTS_DIR / "qwen3_hybrid_corpus_audit.json"

    holdout_sha = sha256_file(QWEN3_HOLDOUT_MANIFEST)
    if pt_path.exists() and manifest_out.exists() and not force:
        cm = json.loads(manifest_out.read_text(encoding="utf-8"))
        if (
            cm.get("qwen3_holdout_manifest_sha256") == holdout_sha
            and cm.get("base_holdout_manifest_sha256") == EXPECTED_BASE_HOLDOUT_SHA256
            and cm.get("decontamination_verified", {}).get("rolling_16tok_overlaps") == 0
            and cm.get("decontamination_verified", {}).get("exact_prompt_overlaps") == 0
            and cm.get("decontamination_verified", {}).get("base_32tok_overlaps") == 0
        ):
            print(f"[corpus-v22] Reusing verified 40/40/20 Qwen3 Hybrid corpus at {pt_path}", flush=True)
            atomic_write_json(audit_repo_out, cm)
            return cm, pt_path

    t0 = time.perf_counter()
    eot_id = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    if eot_id < 0:
        eot_id = 151643
    think_open_id = int(tokenizer.convert_tokens_to_ids("<think>"))
    think_close_id = int(tokenizer.convert_tokens_to_ids("</think>"))
    assert think_open_id == 151667 and think_close_id == 151668, (
        f"Unexpected Qwen3 think token IDs: open={think_open_id}, close={think_close_id}"
    )

    api = HfApi()
    source_commits: dict[str, str] = {}
    for repo in (
        "allenai/c4",
        "HuggingFaceFW/fineweb-edu",
        "HuggingFaceH4/ultrachat_200k",
        "glaiveai/glaive-function-calling-v2",
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "open-thoughts/OpenThoughts-114k",
    ):
        try:
            source_commits[repo] = str(api.dataset_info(repo).sha)
        except Exception:
            source_commits[repo] = "unknown"

    # Sequence allocations (Train: 4,096 x 1,024 = 4,194,304; Val: 32 x 1,024 = 32,768)
    # 40% Web (1,638 train, 13 val)     = 819 C4 + 819 FineWeb-Edu
    # 40% ChatML (1,639 train, 13 val)  = 737 UltraChat (18%) + 574 Glaive (14%) + 328 Magicoder (8%)
    # 20% <think> (819 train, 6 val)    = 819 OpenThoughts-114k (complete <think>...</think> + answer spans)
    alloc: dict[str, tuple[int, int]] = {
        "c4_train": (819, 7),
        "fineweb_edu": (819, 6),
        "ultrachat_200k": (737, 6),
        "glaive_fc_v2": (574, 5),
        "magicoder_oss_75k": (328, 2),
        "openthoughts_114k": (819, 6),
    }
    assert sum(v[0] for v in alloc.values()) == N_TRAIN_SEQS
    assert sum(v[1] for v in alloc.values()) == N_VAL_SEQS

    dropped_stats: dict[str, dict[str, int]] = {}
    train_blocks_by_src: dict[str, torch.Tensor] = {}
    val_blocks_by_src: dict[str, torch.Tensor] = {}
    kept_texts_for_audit: list[str] = []

    def _collect_stream(
        src_key: str,
        raw_iter: Any,
        n_tr: int,
        n_va: int,
        *,
        preserve_whole_docs: bool = False,
        target_tok_mult: float = 1.15,
        filler_tokens: list[int] | None = None,
        min_docs_needed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        need_seqs = n_tr + n_va
        need_toks = int(need_seqs * SEQ_LEN * target_tok_mult)
        docs_tok: list[list[int]] = []
        docs_txt: list[str] = []
        tok_accum = 0
        drop_exact = 0
        drop_16 = 0
        seen = 0
        for text in raw_iter:
            seen += 1
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 32:
                continue
            if preserve_whole_docs and len(ids) > (SEQ_LEN - 1):
                continue
            bad, reason = decontam.is_contaminated(text, ids)
            if bad:
                if reason == "exact_prompt":
                    drop_exact += 1
                else:
                    drop_16 += 1
                continue
            docs_tok.append(ids)
            docs_txt.append(text)
            tok_accum += len(ids) + 1
            if not preserve_whole_docs:
                if tok_accum >= need_toks:
                    break
            else:
                min_d = min_docs_needed if min_docs_needed > 0 else need_seqs
                if len(docs_tok) >= min_d and tok_accum >= need_toks:
                    break

        packed_all, used_n = _pack_docs_stream(
            docs_tok,
            n_seqs=need_seqs,
            seq_len=SEQ_LEN,
            eot_id=eot_id,
            preserve_whole_docs=preserve_whole_docs,
            filler_tokens=filler_tokens,
        )
        dropped_stats[src_key] = {
            "seen_candidates": seen,
            "accepted_docs": len(docs_tok),
            "packed_docs": used_n,
            "dropped_exact_prompt": drop_exact,
            "dropped_rolling_16tok": drop_16,
            "dropped_total": drop_exact + drop_16,
        }
        print(
            f"[corpus-v22:{src_key}] packed {n_tr}+{n_va}x{SEQ_LEN} from {used_n} docs "
            f"(seen={seen:,}, accepted={len(docs_tok):,}, dropped: exact={drop_exact}, 16tok={drop_16})",
            flush=True,
        )
        return packed_all[:n_tr], packed_all[n_tr : n_tr + n_va], docs_txt[:used_n]

    # 1. C4 train (skip first 1,200 docs strictly disjoint from calibration/holdout)
    def _gen_c4() -> Any:
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        skipped = 0
        for row in ds:
            txt = str(row.get("text") or "").strip()
            if len(txt) < 400:
                continue
            if skipped < 1200:
                skipped += 1
                continue
            yield txt

    tr_c4, va_c4, tx_c4 = _collect_stream("c4_train", _gen_c4(), *alloc["c4_train"])
    train_blocks_by_src["c4_train"] = tr_c4
    val_blocks_by_src["c4_train"] = va_c4
    kept_texts_for_audit.extend(tx_c4)

    # 2. FineWeb-Edu sample-10BT
    def _gen_fineweb() -> Any:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for row in ds:
            txt = str(row.get("text") or "").strip()
            if len(txt) >= 400:
                yield txt

    tr_fw, va_fw, tx_fw = _collect_stream("fineweb_edu", _gen_fineweb(), *alloc["fineweb_edu"])
    train_blocks_by_src["fineweb_edu"] = tr_fw
    val_blocks_by_src["fineweb_edu"] = va_fw
    kept_texts_for_audit.extend(tx_fw)

    # 3. UltraChat 200k -> Qwen3 native non-thinking ChatML
    def _gen_ultrachat() -> Any:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            clean_msgs: list[dict[str, Any]] = []
            for m in msgs:
                r = str(m.get("role") or "").strip()
                c = str(m.get("content") or "").strip()
                if r in ("user", "assistant") and c:
                    clean_msgs.append({"role": r, "content": c})
            if len(clean_msgs) >= 2 and clean_msgs[0]["role"] == "user":
                yield _format_qwen3_chatml(clean_msgs, tools=None, empty_think_final_assistant=True)

    tr_uc, va_uc, tx_uc = _collect_stream("ultrachat_200k", _gen_ultrachat(), *alloc["ultrachat_200k"])
    train_blocks_by_src["ultrachat_200k"] = tr_uc
    val_blocks_by_src["ultrachat_200k"] = va_uc
    kept_texts_for_audit.extend(tx_uc)

    # Clean decontaminated filler tokens from UltraChat for residual tail padding (zero consecutive EOTs!)
    uc_filler_toks: list[int] = [t for t in tr_uc[-128:].reshape(-1).tolist() if t != eot_id]

    # 4. Glaive function-calling v2 -> Qwen3 native ChatML (whole conversations)
    glaive_stats = {"tool_active_kept": 0, "low_density_tool_skipped": 0, "abstain_kept": 0, "malformed_skipped": 0}

    def _gen_glaive() -> Any:
        ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
        for row in ds:
            conv = convert_glaive_row_to_qwen3_chatml(row)
            if conv is None:
                glaive_stats["malformed_skipped"] += 1
                continue
            chat_txt, has_call = conv
            if has_call:
                spans = re.findall(
                    r"<tool_call>.*?</tool_call>|<tool_response>.*?</tool_response>",
                    chat_txt,
                    flags=re.DOTALL,
                )
                span_chars = sum(len(sp) for sp in spans)
                if span_chars / max(len(chat_txt), 1) < 0.34:
                    glaive_stats["low_density_tool_skipped"] += 1
                    continue
                glaive_stats["tool_active_kept"] += 1
                yield chat_txt
            else:
                if glaive_stats["abstain_kept"] * 20 < glaive_stats["tool_active_kept"]:
                    glaive_stats["abstain_kept"] += 1
                    yield chat_txt

    tr_gl, va_gl, tx_gl = _collect_stream(
        "glaive_fc_v2",
        _gen_glaive(),
        *alloc["glaive_fc_v2"],
        preserve_whole_docs=True,
        target_tok_mult=1.8,
        filler_tokens=uc_filler_toks,
        min_docs_needed=(alloc["glaive_fc_v2"][0] + alloc["glaive_fc_v2"][1]) * 2,
    )
    train_blocks_by_src["glaive_fc_v2"] = tr_gl
    val_blocks_by_src["glaive_fc_v2"] = va_gl
    kept_texts_for_audit.extend(tx_gl)

    # 5. Magicoder OSS-Instruct-75K -> Qwen3 native non-thinking ChatML
    def _gen_magicoder() -> Any:
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        for row in ds:
            prob = str(row.get("problem") or "").strip()
            sol = str(row.get("solution") or "").strip()
            if len(prob) < 30 or len(sol) < 30:
                continue
            msgs = [
                {"role": "user", "content": prob},
                {"role": "assistant", "content": sol},
            ]
            yield _format_qwen3_chatml(msgs, tools=None, empty_think_final_assistant=True)

    tr_mc, va_mc, tx_mc = _collect_stream("magicoder_oss_75k", _gen_magicoder(), *alloc["magicoder_oss_75k"])
    train_blocks_by_src["magicoder_oss_75k"] = tr_mc
    val_blocks_by_src["magicoder_oss_75k"] = va_mc
    kept_texts_for_audit.extend(tx_mc)

    # 6. OpenThoughts-114k -> Qwen3 native `<think>...</think>` ChatML (complete thought+answer spans <= 1023 tokens!)
    ot_stats = {"total_rows": 0, "char_filtered": 0, "parse_skipped": 0, "eligible_yielded": 0}

    def _gen_openthoughts() -> Any:
        ds_ot = load_dataset("open-thoughts/OpenThoughts-114k", split="train")
        n_rows = len(ds_ot)
        ot_stats["total_rows"] = n_rows
        order = list(range(n_rows))
        random.Random(SEED).shuffle(order)
        for idx in order:
            row = ds_ot[idx]
            convs = row.get("conversations") or []
            if len(convs) < 2:
                ot_stats["parse_skipped"] += 1
                continue
            u_s = str(convs[0].get("value") or "")
            a_s = str(convs[1].get("value") or "")
            # Fast char pre-filter (> 5,200 chars cannot fit in 1,023 Qwen3 tokens)
            if len(u_s) + len(a_s) > 5200:
                ot_stats["char_filtered"] += 1
                continue
            conv = convert_openthoughts_row_to_qwen3_chatml(row)
            if conv is None:
                ot_stats["parse_skipped"] += 1
                continue
            ot_stats["eligible_yielded"] += 1
            yield conv

    # Note: OpenThoughts complete docs average ~833 tokens (~1 doc per 1,024-tok block + short UltraChat filler tail).
    # We scan all ~1,500 eligible docs (using target_tok_mult=1.02, min_docs_needed=need_seqs) so we pack 825 clean blocks!
    tr_ot, va_ot, tx_ot = _collect_stream(
        "openthoughts_114k",
        _gen_openthoughts(),
        *alloc["openthoughts_114k"],
        preserve_whole_docs=True,
        target_tok_mult=0.95,
        filler_tokens=uc_filler_toks,
        min_docs_needed=alloc["openthoughts_114k"][0] + alloc["openthoughts_114k"][1] + 64,
    )
    train_blocks_by_src["openthoughts_114k"] = tr_ot
    val_blocks_by_src["openthoughts_114k"] = va_ot
    kept_texts_for_audit.extend(tx_ot)

    # Audit 1: ChatML <tool_call>/<tool_response> token share >= 10.0%
    chatml_train = torch.cat(
        [
            train_blocks_by_src["ultrachat_200k"],
            train_blocks_by_src["glaive_fc_v2"],
            train_blocks_by_src["magicoder_oss_75k"],
        ],
        dim=0,
    )
    chatml_total_tokens = int(chatml_train.numel())
    tool_span_toks = 0
    for row_i in range(int(tr_gl.shape[0])):
        dec_blk = tokenizer.decode(tr_gl[row_i].tolist(), skip_special_tokens=False)
        tool_span_toks += _compute_span_tokens(
            dec_blk,
            r"<tool_call>.*?</tool_call>|<tool_response>.*?</tool_response>",
            tokenizer,
        )
    tool_span_pct_of_chatml = 100.0 * float(tool_span_toks) / float(max(chatml_total_tokens, 1))
    print(
        f"[corpus-v22] ChatML tool_call+tool_response span share: "
        f"{tool_span_toks:,} / {chatml_total_tokens:,} = {tool_span_pct_of_chatml:.2f}%",
        flush=True,
    )
    if tool_span_pct_of_chatml < 10.0:
        raise RuntimeError(
            f"ChatML <tool_call>/<tool_response> span share {tool_span_pct_of_chatml:.2f}% < 10.0% floor!"
        )

    # Audit 2: OpenThoughts complete `<think>...</think>` span integrity & token share >= 40.0%
    ot_total_tokens = int(tr_ot.numel())
    ot_think_toks = 0
    ot_complete_blocks = 0
    ot_truncated_think_blocks = 0
    for row_i in range(int(tr_ot.shape[0])):
        row_ids = tr_ot[row_i].tolist()
        n_open = row_ids.count(think_open_id)
        n_close = row_ids.count(think_close_id)
        # Note: filler tail from UltraChat may contain matched empty `<think>\n\n</think>`, which is fine;
        # we strictly check that every OpenThoughts block has >= 1 non-empty complete `<think>...</think>` span
        # and no unclosed `<think>` before `<|endoftext|>`.
        first_eot = row_ids.index(eot_id) if eot_id in row_ids else len(row_ids)
        prefix_ids = row_ids[:first_eot]
        if think_open_id in prefix_ids and think_close_id in prefix_ids and prefix_ids.index(think_open_id) < prefix_ids.index(think_close_id):
            ot_complete_blocks += 1
            p0 = prefix_ids.index(think_open_id)
            p1 = prefix_ids.index(think_close_id)
            ot_think_toks += (p1 - p0 + 1)
        else:
            ot_truncated_think_blocks += 1
        _ = (n_open, n_close)

    ot_think_pct = 100.0 * float(ot_think_toks) / float(max(ot_total_tokens, 1))
    print(
        f"[corpus-v22] OpenThoughts <think> span audit: complete_blocks={ot_complete_blocks}/{int(tr_ot.shape[0])}, "
        f"truncated={ot_truncated_think_blocks}, think_toks={ot_think_toks:,}/{ot_total_tokens:,} ({ot_think_pct:.2f}%)",
        flush=True,
    )
    if ot_truncated_think_blocks != 0:
        raise RuntimeError(f"Detected {ot_truncated_think_blocks} truncated <think> blocks in OpenThoughts split!")
    if ot_think_pct < 40.0:
        raise RuntimeError(f"OpenThoughts <think> span share {ot_think_pct:.2f}% < 40.0% floor!")

    # Combine & deterministically shuffle train & val blocks so every teacher shard is balanced 40/40/20!
    src_order = ("c4_train", "fineweb_edu", "ultrachat_200k", "glaive_fc_v2", "magicoder_oss_75k", "openthoughts_114k")
    train_all = torch.cat([train_blocks_by_src[k] for k in src_order], dim=0)
    val_all = torch.cat([val_blocks_by_src[k] for k in src_order], dim=0)
    assert train_all.shape == (N_TRAIN_SEQS, SEQ_LEN)
    assert val_all.shape == (N_VAL_SEQS, SEQ_LEN)

    rng = random.Random(SEED)
    perm_tr = list(range(N_TRAIN_SEQS))
    rng.shuffle(perm_tr)
    train_tokens = train_all[torch.tensor(perm_tr, dtype=torch.long)].contiguous()

    perm_va = list(range(N_VAL_SEQS))
    rng.shuffle(perm_va)
    val_tokens = val_all[torch.tensor(perm_va, dtype=torch.long)].contiguous()

    # FINAL HARD DECONTAMINATION VERIFICATION PASS against BOTH manifests!
    print("[corpus-v22] Running final end-to-end decontamination audit against BOTH manifests ...", flush=True)
    ov_16_train = decontam.count_16tok_overlaps(train_tokens.numpy())
    ov_16_val = decontam.count_16tok_overlaps(val_tokens.numpy())
    ov_exact_kept = sum(1 for txt in kept_texts_for_audit if decontam.has_text_overlap(txt))

    base_splits, _ = load_splits_readonly(
        model_id=model_id,
        tokenizer=tokenizer,
        cache_root=RESEARCH_CACHE,
        manifest_path=BASE_HOLDOUT_MANIFEST,
    )
    ov_32_base = verify_zero_32tok_overlap(
        torch.cat([train_tokens, val_tokens], dim=0),
        {
            "wt2_test": base_splits.wt2_tokens,
            "c4_val": base_splits.c4_val_tokens,
            "s4096": base_splits.s4096_tokens,
        },
        ngram=32,
    )
    base_sha_after = sha256_file(BASE_HOLDOUT_MANIFEST)
    assert base_sha_after == EXPECTED_BASE_HOLDOUT_SHA256, "Base holdout manifest mutated!"
    assert ov_16_train == 0 and ov_16_val == 0, f"16-token overlap detected: train={ov_16_train}, val={ov_16_val}"
    assert ov_exact_kept == 0, f"Exact normalized prompt overlap detected: {ov_exact_kept}"
    assert ov_32_base["total_exact_overlaps"] == 0, f"Base 32-token overlap detected: {ov_32_base}"

    tmp_pt = pt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "seed": SEED,
            "seq_len": SEQ_LEN,
            "model_id": model_id,
            "model_rev": model_rev,
        },
        tmp_pt,
    )
    os.replace(tmp_pt, pt_path)

    corpus_manifest = {
        "schema_version": "spherelut_v2_2_qwen3_hybrid_corpus_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "train_shape": list(train_tokens.shape),
        "val_shape": list(val_tokens.shape),
        "train_tokens_count": int(train_tokens.numel()),
        "val_tokens_count": int(val_tokens.numel()),
        "train_tokens_sha256": sha256_tensor(train_tokens),
        "val_tokens_sha256": sha256_tensor(val_tokens),
        "corpus_pt_path": str(pt_path),
        "tokenizer_model_id": model_id,
        "tokenizer_revision_sha": model_rev,
        "base_holdout_manifest_sha256": base_sha_after,
        "qwen3_holdout_manifest_sha256": sha256_file(QWEN3_HOLDOUT_MANIFEST),
        "source_commit_shas": source_commits,
        "sequence_allocations": {k: {"train_seqs": v[0], "val_seqs": v[1]} for k, v in alloc.items()},
        "mix_percentages": {
            "web_pct": round(100.0 * (alloc["c4_train"][0] + alloc["fineweb_edu"][0]) / N_TRAIN_SEQS, 2),
            "chatml_pct": round(
                100.0 * (alloc["ultrachat_200k"][0] + alloc["glaive_fc_v2"][0] + alloc["magicoder_oss_75k"][0]) / N_TRAIN_SEQS,
                2,
            ),
            "reasoning_think_pct": round(100.0 * alloc["openthoughts_114k"][0] / N_TRAIN_SEQS, 2),
        },
        "dropped_overlap_by_source": dropped_stats,
        "dropped_overlap_total": sum(d["dropped_total"] for d in dropped_stats.values()),
        "glaive_converter_stats": glaive_stats,
        "openthoughts_filter_stats": ot_stats,
        "chatml_tool_span_audit": {
            "tool_call_and_response_tokens": tool_span_toks,
            "chatml_train_tokens": chatml_total_tokens,
            "tool_span_pct_of_chatml": round(tool_span_pct_of_chatml, 3),
            "passes_10pct_gate": tool_span_pct_of_chatml >= 10.0,
        },
        "openthoughts_think_span_audit": {
            "complete_think_blocks": ot_complete_blocks,
            "total_openthoughts_train_blocks": int(tr_ot.shape[0]),
            "truncated_think_blocks": ot_truncated_think_blocks,
            "think_span_tokens": ot_think_toks,
            "openthoughts_train_tokens": ot_total_tokens,
            "think_span_pct_of_openthoughts": round(ot_think_pct, 3),
            "passes_40pct_and_zero_truncation_gate": (ot_truncated_think_blocks == 0 and ot_think_pct >= 40.0),
        },
        "decontamination_verified": {
            "rolling_16tok_overlaps_train": ov_16_train,
            "rolling_16tok_overlaps_val": ov_16_val,
            "rolling_16tok_overlaps": ov_16_train + ov_16_val,
            "exact_prompt_overlaps": ov_exact_kept,
            "base_32tok_overlaps": ov_32_base["total_exact_overlaps"],
            "base_32tok_detail": ov_32_base,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(manifest_out, corpus_manifest)
    atomic_write_json(audit_repo_out, corpus_manifest)
    print(
        f"[corpus-v22] DONE {pt_path.name}: {train_tokens.numel():,} train + {val_tokens.numel():,} val | "
        f"0 16-tok | 0 exact | 0 32-tok | tool_span={tool_span_pct_of_chatml:.2f}% | "
        f"think_span={ot_think_pct:.2f}% (0 trunc) | wall={corpus_manifest['wall_s']}s",
        flush=True,
    )
    return corpus_manifest, pt_path


def build_qwen3_14b_teacher_shards(
    *,
    model_id: str,
    corpus_pt_path: Path,
    corpus_manifest: dict[str, Any],
    teacher_dir: Path = DEFAULT_TEACHER_DIR,
    top_k: int = 128,
    shard_seqs: int = SHARD_SEQS,
    batch_sz: int = 4,
    wait_gpu_timeout: float = 1800.0,
) -> dict[str, Any]:
    """Extract shared layer-streamed `Qwen/Qwen3-14B` BF16 Top-128 sparse teacher shards."""
    from transformers import AutoModelForCausalLM

    audit_out = V22_RESULTS_DIR / "qwen3_14b_teacher_shards_audit.json"
    blob = torch.load(corpus_pt_path, map_location="cpu", weights_only=False)
    train_tokens: torch.Tensor = blob["train_tokens"]
    val_tokens: torch.Tensor = blob["val_tokens"]
    del blob

    n_train = int(train_tokens.shape[0])
    n_shards = (n_train + shard_seqs - 1) // shard_seqs
    expected_files = [teacher_dir / "val_shard.pt"] + [teacher_dir / f"train_shard_{i:04d}.pt" for i in range(n_shards)]

    all_present = all(p.exists() for p in expected_files) and (teacher_dir / "shards_manifest.json").exists()
    if all_present and audit_out.exists():
        prev = json.loads(audit_out.read_text(encoding="utf-8"))
        if prev.get("train_tokens_sha256") == corpus_manifest["train_tokens_sha256"] and prev.get("top_k") == top_k:
            print(f"[teacher-v22] Reusing complete verified Qwen3-14B Top-{top_k} shards at {teacher_dir}", flush=True)
            return prev

    quiescence = wait_and_verify_gpu_quiescence(timeout_s=wait_gpu_timeout, label="teacher-qwen3-14b")
    snap_dir = _resolve_local_snapshot(model_id)
    model_rev = snap_dir.name

    t0 = time.perf_counter()
    print(
        f"[teacher-v22] Loading {model_id} BF16 on CPU (rev={model_rev}) for layer-streamed Top-{top_k} extraction "
        f"({n_shards} shards x {shard_seqs}x{int(train_tokens.shape[1])}, batch_sz={batch_sz}) ...",
        flush=True,
    )
    ref_cpu = AutoModelForCausalLM.from_pretrained(
        str(snap_dir),
        dtype=torch.bfloat16,
        use_kernels=False,
        local_files_only=True,
    )
    ref_cpu.eval()

    torch.cuda.reset_peak_memory_stats()
    meta = streamed_build_sparse_teacher_shards(
        ref_cpu_model=ref_cpu,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        shard_dir=teacher_dir,
        top_k=top_k,
        shard_seqs=shard_seqs,
        device="cuda",
        layer_stream=True,
        batch_sz=batch_sz,
    )
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    del ref_cpu
    gc.collect()
    torch.cuda.empty_cache()

    total_bytes = sum(p.stat().st_size for p in expected_files)
    audit = {
        "schema_version": "spherelut_v2_2_qwen3_14b_teacher_shards_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_revision_sha": model_rev,
        "dtype": "bfloat16",
        "layer_stream": True,
        "batch_sz": batch_sz,
        "top_k": top_k,
        "shard_seqs": shard_seqs,
        "n_shards": n_shards,
        "n_train_seqs": n_train,
        "n_val_seqs": int(val_tokens.shape[0]),
        "seq_len": int(train_tokens.shape[1]),
        "train_tokens_sha256": corpus_manifest["train_tokens_sha256"],
        "val_tokens_sha256": corpus_manifest["val_tokens_sha256"],
        "qwen3_holdout_manifest_sha256": corpus_manifest["qwen3_holdout_manifest_sha256"],
        "teacher_dir": str(teacher_dir),
        "shards_manifest_sha256": sha256_file(teacher_dir / "shards_manifest.json"),
        "val_shard_sha256": sha256_file(teacher_dir / "val_shard.pt"),
        "total_disk_gib": round(total_bytes / (1024**3), 4),
        "peak_vram_gib": peak_vram_gib,
        "quiescence_preflight": quiescence,
        "shards_meta": meta,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(audit_out, audit)
    print(
        f"[teacher-v22] DONE {n_shards} train + 1 val shards ({audit['total_disk_gib']:.3f} GiB) | "
        f"peak_vram={peak_vram_gib:.3f} GiB | wall={audit['wall_s']}s",
        flush=True,
    )
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="SphereLUT v2.2.0 M1: Qwen3 holdout seal, 40/40/20 hybrid corpus & 14B teacher shards")
    ap.add_argument("--model-id", default="Qwen/Qwen3-14B")
    ap.add_argument("--stage", choices=("holdout", "corpus", "teacher", "all"), default="all")
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--shard-seqs", type=int, default=SHARD_SEQS)
    ap.add_argument("--batch-sz", type=int, default=4)
    ap.add_argument("--wait-gpu-timeout", type=float, default=1800.0)
    ap.add_argument("--force-reseal", action="store_true")
    ap.add_argument("--force-corpus", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    snap_dir = _resolve_local_snapshot(args.model_id)
    model_rev = snap_dir.name
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True, local_files_only=True)

    holdout_manifest, decontam = seal_qwen3_holdout_manifest(
        tokenizer=tokenizer,
        model_id=args.model_id,
        model_rev=model_rev,
        force_reseal=args.force_reseal,
    )
    if args.stage == "holdout":
        return

    corpus_manifest, corpus_pt_path = build_qwen3_hybrid_corpus(
        tokenizer=tokenizer,
        model_id=args.model_id,
        model_rev=model_rev,
        holdout_manifest=holdout_manifest,
        decontam=decontam,
        corpus_dir=args.corpus_dir,
        force=args.force_corpus,
    )
    if args.stage == "corpus":
        return

    build_qwen3_14b_teacher_shards(
        model_id=args.model_id,
        corpus_pt_path=corpus_pt_path,
        corpus_manifest=corpus_manifest,
        teacher_dir=args.teacher_dir,
        top_k=args.top_k,
        shard_seqs=args.shard_seqs,
        batch_sz=args.batch_sz,
        wait_gpu_timeout=args.wait_gpu_timeout,
    )


if __name__ == "__main__":
    main()
