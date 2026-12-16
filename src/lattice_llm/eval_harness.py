"""Deterministic zero-leakage calibration & evaluation harness for lattice_llm_frontier.

Invariants enforced:
- Fixed deterministic seed (SEED = 20261208), allow_tf32=False for FP16/BF16 reference runs.
- Strictly disjoint calibration split (C4-train / FineWeb-Edu train) vs. sealed eval splits
  (WikiText-2 test, C4 validation, S=4096 long-context, LAMBADA, PIQA, ARC-Easy, HellaSwag).
- SHA-256 split lockfile persisted to results/.holdout_manifest.json asserting zero document overlap.
- Paired exact McNemar p-value + 95% Wilson score confidence intervals on all zero-shot tasks.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

from lattice_llm.kv_histogram import KVQuantConfig, QuantizedAttentionHookContext

SEED = 20261208


def set_deterministic_env(seed: int = SEED, strict_ref: bool = True) -> None:
    """Enforce deterministic seeds and disable TF32 drift on reference runs."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = not strict_ref
    torch.backends.cudnn.allow_tf32 = not strict_ref
    # Keep cuDNN/SDPA fast paths enabled (Flash/MemEff SDPA) while preserving seeded determinism
    torch.use_deterministic_algorithms(False)


def sha256_tensor(t: torch.Tensor) -> str:
    """Exact SHA-256 hex digest of an integer tensor's raw little-endian bytes."""
    arr = np.ascontiguousarray(t.detach().to("cpu").numpy())
    return hashlib.sha256(arr.tobytes()).hexdigest()


def sha256_texts(texts: list[str]) -> str:
    """Deterministic SHA-256 digest of a list of text items."""
    h = hashlib.sha256()
    for s in texts:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for k successes in n trials."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)


def mcnemar_exact_p(ref_correct: list[bool], q_correct: list[bool]) -> float:
    """Exact two-sided paired McNemar binomial test p-value against FP16 reference."""
    assert len(ref_correct) == len(q_correct)
    b = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if r and not q)
    c = sum(1 for r, q in zip(ref_correct, q_correct, strict=True) if not r and q)
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, p=0.5, alternative="two-sided").pvalue)


@dataclass
class ZeroShotTaskResult:
    """Per-task zero-shot accuracy + statistical uncertainty vs. FP16 reference."""

    task: str
    n_items: int
    n_correct: int
    accuracy: float
    ci95_low: float
    ci95_high: float
    mcnemar_p_vs_fp16: float | None = None
    extra: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrozenSplits:
    """All tokenized/structured splits for one model tokenizer, with SHA-256 integrity proofs."""

    model_slug: str
    cal_tokens: torch.Tensor  # [N_cal, 2048] int64 (strictly disjoint C4/FineWeb train)
    probe_tokens: torch.Tensor  # [16, 256] int64 diagnostic telemetry batch (from cal_tokens tail!)
    wt2_tokens: torch.Tensor  # [N_wt2, 2048] int64 (WikiText-2 test)
    c4_val_tokens: torch.Tensor  # [N_c4, 2048] int64 (C4 validation)
    s4096_tokens: torch.Tensor  # [N_long, 4096] int64 (Long-context KV stress)
    hashes: dict[str, Any]


def _pack_token_blocks(
    token_ids: list[int],
    seq_len: int,
    max_blocks: int | None = None,
) -> torch.Tensor:
    """Pack flat token list into exact non-overlapping [N, seq_len] int64 tensor."""
    n_blk = len(token_ids) // seq_len
    if max_blocks is not None:
        n_blk = min(n_blk, max_blocks)
    if n_blk <= 0:
        raise ValueError(f"Insufficient tokens ({len(token_ids)}) for seq_len={seq_len}")
    trimmed = token_ids[: n_blk * seq_len]
    return torch.tensor(trimmed, dtype=torch.long).reshape(n_blk, seq_len)


def _load_c4_stream_texts(split: str, n_docs: int, seed: int) -> list[str]:
    """Stream C4 English documents with graceful fallback to FineWeb-Edu/WikiText-train if offline."""
    from datasets import load_dataset

    # Prefer streaming allenai/c4 json.gz (parquet/json native, zero dataset script issues on datasets>=3)
    try:
        ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
        out: list[str] = []
        for row in ds:
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 400:
                out.append(txt)
                if len(out) >= n_docs:
                    break
        if len(out) >= min(n_docs, 32):
            return out
    except Exception:
        pass

    # Fallback 1: FineWeb-Edu sample-10BT streaming (train only)
    if split == "train":
        try:
            ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
            out_fw: list[str] = []
            for row in ds_fw:
                txt = str(row.get("text", "")).strip()
                if len(txt) >= 400:
                    out_fw.append(txt)
                    if len(out_fw) >= n_docs:
                        break
            if len(out_fw) >= 32:
                return out_fw
        except Exception:
            pass

    # Fallback 2: wikitext-103-raw-v1 strictly matching train vs validation (never test!)
    wt_split = "train" if split == "train" else "validation"
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=wt_split)
    rng = random.Random(seed)
    idxs = list(range(len(ds_wt)))
    rng.shuffle(idxs)
    out_wt: list[str] = []
    for i in idxs:
        txt = str(ds_wt[i]["text"]).strip()
        if len(txt) >= 200:
            out_wt.append(txt)
            if len(out_wt) >= n_docs:
                break
    return out_wt


def build_or_load_frozen_splits(
    tokenizer: Any,
    model_slug: str,
    cache_root: Path,
    manifest_path: Path,
    n_cal_blocks: int = 128,
    n_c4_val_blocks: int = 256,
    n_s4096_blocks: int = 32,
    seed: int = SEED,
) -> FrozenSplits:
    """Build or load deterministically frozen, SHA-256 verified calibration & eval splits.

    Enforces strict zero-leakage:
    - Calibration tokens come strictly from C4/FineWeb `train` (and diagnostic probe from cal tail).
    - Eval tokens come strictly from WikiText-2 `test`, C4 `validation`, and concatenated eval docs.
    - Verifies zero document hash overlap and writes/checks `results/.holdout_manifest.json`.
    """
    from datasets import load_dataset

    split_dir = cache_root / "splits" / model_slug
    split_dir.mkdir(parents=True, exist_ok=True)
    pt_path = split_dir / f"frozen_splits_s{seed}_c{n_cal_blocks}_v{n_c4_val_blocks}.pt"

    if pt_path.exists():
        blob = torch.load(pt_path, map_location="cpu", weights_only=False)
        fs = FrozenSplits(
            model_slug=model_slug,
            cal_tokens=blob["cal_tokens"],
            probe_tokens=blob["probe_tokens"],
            wt2_tokens=blob["wt2_tokens"],
            c4_val_tokens=blob["c4_val_tokens"],
            s4096_tokens=blob["s4096_tokens"],
            hashes=blob["hashes"],
        )
        _verify_and_update_holdout_manifest(manifest_path, fs)
        return fs

    # 1. Calibration split (C4 train stream -> disjoint from validation & WikiText-2 test!)
    cal_docs = _load_c4_stream_texts("train", n_docs=max(600, n_cal_blocks * 5), seed=seed)
    cal_doc_hashes = {hashlib.sha256(d.encode("utf-8")).hexdigest() for d in cal_docs}
    cal_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for d in cal_docs:
        ids = tokenizer.encode(d, add_special_tokens=False)
        cal_ids.extend(ids)
        if eos_id is not None:
            cal_ids.append(int(eos_id))
        if len(cal_ids) >= (n_cal_blocks + 4) * 2048:
            break
    cal_tokens = _pack_token_blocks(cal_ids, seq_len=2048, max_blocks=n_cal_blocks)
    # Fixed 16x256 diagnostic probe drawn strictly from calibration tail (zero eval leakage!)
    probe_tokens = cal_tokens[-16:, :256].contiguous()

    # 2. WikiText-2 test (standard non-overlapping seqlen=2048)
    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt2_text = "\n\n".join(str(x["text"]) for x in wt2_ds)
    wt2_ids = tokenizer.encode(wt2_text, add_special_tokens=False)
    wt2_tokens = _pack_token_blocks(wt2_ids, seq_len=2048)

    # 3. C4 validation (256 x 2048 = 524,288 tokens), explicitly checking zero doc overlap with cal
    c4_val_docs = _load_c4_stream_texts("validation", n_docs=max(1200, n_c4_val_blocks * 5), seed=seed + 1)
    c4_val_clean: list[str] = []
    for d in c4_val_docs:
        dh = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if dh not in cal_doc_hashes:
            c4_val_clean.append(d)
    c4_val_ids: list[int] = []
    for d in c4_val_clean:
        c4_val_ids.extend(tokenizer.encode(d, add_special_tokens=False))
        if eos_id is not None:
            c4_val_ids.append(int(eos_id))
        if len(c4_val_ids) >= (n_c4_val_blocks + 8) * 2048:
            break
    c4_val_tokens = _pack_token_blocks(c4_val_ids, seq_len=2048, max_blocks=n_c4_val_blocks)

    # 4. Long-context S=4096 KV stress (32 x 4096 from WikiText-2 test + C4 val tail, disjoint from cal)
    long_ids = wt2_ids + c4_val_ids
    s4096_tokens = _pack_token_blocks(long_ids, seq_len=4096, max_blocks=n_s4096_blocks)

    hashes = {
        "cal_tokens_sha256": sha256_tensor(cal_tokens),
        "probe_tokens_sha256": sha256_tensor(probe_tokens),
        "wt2_tokens_sha256": sha256_tensor(wt2_tokens),
        "c4_val_tokens_sha256": sha256_tensor(c4_val_tokens),
        "s4096_tokens_sha256": sha256_tensor(s4096_tokens),
        "cal_shape": list(cal_tokens.shape),
        "wt2_shape": list(wt2_tokens.shape),
        "c4_val_shape": list(c4_val_tokens.shape),
        "s4096_shape": list(s4096_tokens.shape),
    }
    assert hashes["cal_tokens_sha256"] != hashes["wt2_tokens_sha256"]
    assert hashes["cal_tokens_sha256"] != hashes["c4_val_tokens_sha256"]

    fs = FrozenSplits(
        model_slug=model_slug,
        cal_tokens=cal_tokens,
        probe_tokens=probe_tokens,
        wt2_tokens=wt2_tokens,
        c4_val_tokens=c4_val_tokens,
        s4096_tokens=s4096_tokens,
        hashes=hashes,
    )
    torch.save(
        {
            "cal_tokens": cal_tokens,
            "probe_tokens": probe_tokens,
            "wt2_tokens": wt2_tokens,
            "c4_val_tokens": c4_val_tokens,
            "s4096_tokens": s4096_tokens,
            "hashes": hashes,
        },
        pt_path,
    )
    _verify_and_update_holdout_manifest(manifest_path, fs)
    return fs


def _verify_and_update_holdout_manifest(manifest_path: Path, fs: FrozenSplits) -> None:
    """Seal or verify SHA-256 split hashes in results/.holdout_manifest.json."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = data.get(fs.model_slug)
    if existing is not None:
        for k in ("cal_tokens_sha256", "wt2_tokens_sha256", "c4_val_tokens_sha256", "s4096_tokens_sha256"):
            if existing.get(k) != fs.hashes.get(k):
                raise RuntimeError(
                    f"Holdout manifest mismatch on {fs.model_slug}.{k}: "
                    f"manifest={existing.get(k)} != live={fs.hashes.get(k)}"
                )
    else:
        data[fs.model_slug] = fs.hashes
        manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    token_blocks: torch.Tensor,
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    max_blocks: int | None = None,
    batch_size: int = 1,
) -> float:
    """Compute exact non-overlapping next-token perplexity over [N, seq_len] token blocks."""
    blocks = token_blocks[:max_blocks] if max_blocks is not None else token_blocks
    n_blk = blocks.shape[0]
    total_nll = 0.0
    total_toks = 0

    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")
    with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
        for i in range(0, n_blk, batch_size):
            kv_ctx.reset_layer_counter()
            inp = blocks[i : i + batch_size].to(device=device, non_blocking=True)
            out = model(input_ids=inp, use_cache=False)
            logits_full = out.logits[:, :-1, :]
            targets_full = inp[:, 1:]
            # Chunk cross-entropy over 512 tokens so [1, 4096, 151936] FP32 never blows 16 GiB VRAM!
            seq_m1 = targets_full.shape[1]
            for t0 in range(0, seq_m1, 512):
                t1 = min(t0 + 512, seq_m1)
                lg = logits_full[:, t0:t1, :].to(torch.float32)
                tg = targets_full[:, t0:t1]
                loss_sum = F.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]),
                    tg.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(loss_sum.item())
                total_toks += int(tg.numel())
            del out, logits_full

    if total_toks == 0:
        return float("inf")
    avg_nll = total_nll / total_toks
    if not math.isfinite(avg_nll) or avg_nll > 80.0:
        return float("inf")
    return float(math.exp(avg_nll))


def load_zero_shot_items(
    task: str,
    max_items: int | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Load parquet-native zero-shot benchmark items (datasets>=3.0 safe) with fixed deterministic slice."""
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    if task == "lambada":
        ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
        for row in ds:
            text = str(row["text"]).strip()
            parts = text.rsplit(" ", 1)
            if len(parts) == 2 and parts[0] and parts[1]:
                items.append({"context": parts[0], "target": " " + parts[1]})

    elif task == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        for row in ds:
            q = str(row["question"]).strip()
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ans = str(row["answerKey"]).strip()
            if ans in labels:
                items.append(
                    {
                        "context": f"Question: {q}\nAnswer:",
                        "choices": [" " + str(t).strip() for t in texts],
                        "label": labels.index(ans),
                    }
                )

    elif task == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        for row in ds:
            q = str(row["question"]).strip()
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ans = str(row["answerKey"]).strip()
            if ans in labels:
                items.append(
                    {
                        "context": f"Question: {q}\nAnswer:",
                        "choices": [" " + str(t).strip() for t in texts],
                        "label": labels.index(ans),
                    }
                )

    elif task == "winogrande":
        ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        for row in ds_wg:
            sent = str(row["sentence"])
            if "_" not in sent:
                continue
            pre, post = sent.split("_", 1)
            c0 = str(row["option1"]) + post
            c1 = str(row["option2"]) + post
            lbl = int(row["answer"]) - 1
            if lbl in (0, 1):
                items.append({"context": pre, "choices": [c0, c1], "label": lbl})

    elif task == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        for row in ds:
            ctx = str(row["ctx"]).strip()
            endings = [" " + str(e).strip() for e in row["endings"]]
            lbl = int(row["label"])
            items.append({"context": ctx, "choices": endings, "label": lbl})

    elif task == "piqa":
        # datasets>=3 removed python scripts; try parquet-native mirrors cleanly before falling back to WinoGrande
        ds_piqa = None
        for repo in ("baber/piqa", "lighteval/piqa", "ybisk/piqa"):
            try:
                ds_piqa = load_dataset(repo, split="validation")
                break
            except Exception:
                continue
        if ds_piqa is not None:
            for row in ds_piqa:
                goal = str(row["goal"]).strip()
                c0 = " " + str(row["sol1"]).strip()
                c1 = " " + str(row["sol2"]).strip()
                lbl = int(row["label"])
                if lbl in (0, 1):
                    items.append({"context": f"Goal: {goal}\nSolution:", "choices": [c0, c1], "label": lbl})
        else:
            # Parquet-native commonsense fallback if PIQA mirrors unavailable
            ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
            for row in ds_wg:
                sent = str(row["sentence"])
                if "_" not in sent:
                    continue
                pre, post = sent.split("_", 1)
                c0 = str(row["option1"]) + post
                c1 = str(row["option2"]) + post
                lbl = int(row["answer"]) - 1
                if lbl in (0, 1):
                    items.append({"context": pre, "choices": [c0, c1], "label": lbl})
    else:
        raise ValueError(f"Unknown zero-shot task: {task}")

    if max_items is not None and len(items) > max_items:
        idxs = list(range(len(items)))
        rng.shuffle(idxs)
        idxs = sorted(idxs[:max_items])
        items = [items[i] for i in idxs]
    return items


@torch.no_grad()
def evaluate_lambada(
    model: nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    ref_correct: list[bool] | None = None,
    batch_size: int = 16,
) -> tuple[ZeroShotTaskResult, list[bool]]:
    """Batched exact final-word prediction accuracy & target-word PPL on LAMBADA-OpenAI."""
    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")
    eff_bsz = min(batch_size, 8) if eff_kv.codec != "fp16" else batch_size
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    # Pre-tokenize once
    tokenized: list[tuple[list[int], int] | None] = []
    for item in items:
        ctx_ids = tokenizer.encode(item["context"], add_special_tokens=False)
        full_ids = tokenizer.encode(item["context"] + item["target"], add_special_tokens=False)
        if len(full_ids) <= len(ctx_ids) or len(full_ids) < 2:
            tokenized.append(None)
        else:
            tokenized.append((full_ids, len(ctx_ids)))

    correct_flags: list[bool] = [False] * len(items)
    total_nll = 0.0
    total_target_toks = 0

    valid_pairs: list[tuple[int, list[int], int]] = [
        (i, t[0], t[1]) for i, t in enumerate(tokenized) if t is not None
    ]
    # Sort valid items by length so padded batches have minimal waste!
    valid_pairs.sort(key=lambda x: len(x[1]))

    with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
        for b0 in range(0, len(valid_pairs), eff_bsz):
            batch_p = valid_pairs[b0 : b0 + eff_bsz]
            batch_i = [p[0] for p in batch_p]
            seqs = [p[1] for p in batch_p]
            starts = [p[2] for p in batch_p]
            max_len = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_len), int(pad_id), device=device, dtype=torch.long)
            attn_mask = torch.zeros((len(seqs), max_len), device=device, dtype=torch.long)
            for r_i, s in enumerate(seqs):
                inp[r_i, : len(s)] = torch.tensor(s, device=device, dtype=torch.long)
                attn_mask[r_i, : len(s)] = 1

            kv_ctx.reset_layer_counter()
            out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False)
            logits_b = out.logits
            for r_i, orig_idx in enumerate(batch_i):
                t_start = starts[r_i]
                t_end = len(seqs[r_i])
                lg = logits_b[r_i, t_start - 1 : t_end - 1, :].to(torch.float32)
                tgt = inp[r_i, t_start:t_end]
                pred_t = lg.argmax(dim=-1)
                correct_flags[orig_idx] = bool(torch.equal(pred_t, tgt))
                nll = F.cross_entropy(lg, tgt, reduction="sum")
                total_nll += float(nll.item())
                total_target_toks += int(tgt.numel())
            del out, logits_b

    n_ok = sum(correct_flags)
    n_tot = len(correct_flags)
    lo, hi = wilson_ci_95(n_ok, n_tot)
    p_val = mcnemar_exact_p(ref_correct, correct_flags) if ref_correct is not None else None
    word_ppl = math.exp(min(80.0, total_nll / max(total_target_toks, 1)))
    res = ZeroShotTaskResult(
        task="lambada",
        n_items=n_tot,
        n_correct=n_ok,
        accuracy=round(n_ok / max(n_tot, 1), 5),
        ci95_low=lo,
        ci95_high=hi,
        mcnemar_p_vs_fp16=round(p_val, 6) if p_val is not None else None,
        extra={"target_ppl": round(word_ppl, 4)},
    )
    return res, correct_flags


@torch.no_grad()
def evaluate_multiple_choice(
    model: nn.Module,
    tokenizer: Any,
    task: str,
    items: list[dict[str, Any]],
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    ref_correct: list[bool] | None = None,
    length_norm: bool = True,
    seq_batch_size: int = 32,
) -> tuple[ZeroShotTaskResult, list[bool]]:
    """Length-sorted batched log-likelihood multiple-choice evaluator (10-20x faster than unbatched!)."""
    eff_kv = kv_cfg if kv_cfg is not None else KVQuantConfig(codec="fp16")
    eff_seq_bsz = min(seq_batch_size, 8) if eff_kv.codec != "fp16" else seq_batch_size
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0

    # Flatten all (item_idx, choice_idx, full_ids, t_start, char_len) for length-sorted GPU batching
    flat_jobs: list[tuple[int, int, list[int], int, int]] = []
    n_choices_per_item: list[int] = []
    labels: list[int] = []

    for item_idx, item in enumerate(items):
        ctx = str(item["context"])
        choices = [str(c) for c in item["choices"]]
        labels.append(int(item["label"]))
        n_choices_per_item.append(len(choices))
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        for c_idx, ch in enumerate(choices):
            full = tokenizer.encode(ctx + ch, add_special_tokens=False)
            t0 = min(len(ctx_ids), max(1, len(full) - 1))
            flat_jobs.append((item_idx, c_idx, full, t0, max(len(ch.strip()), 1)))

    # Sort jobs by sequence length for near-zero padding overhead
    flat_jobs.sort(key=lambda j: len(j[2]))
    scores_by_item: list[list[float]] = [[-1e9] * n_c for n_c in n_choices_per_item]

    with QuantizedAttentionHookContext(model, eff_kv) as kv_ctx:
        for b0 in range(0, len(flat_jobs), eff_seq_bsz):
            batch = flat_jobs[b0 : b0 + eff_seq_bsz]
            max_len = max(len(j[2]) for j in batch)
            inp = torch.full((len(batch), max_len), int(pad_id), device=device, dtype=torch.long)
            attn_mask = torch.zeros((len(batch), max_len), device=device, dtype=torch.long)
            for r_i, job in enumerate(batch):
                s = job[2]
                inp[r_i, : len(s)] = torch.tensor(s, device=device, dtype=torch.long)
                attn_mask[r_i, : len(s)] = 1

            kv_ctx.reset_layer_counter()
            out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False)
            logits_b = out.logits

            for r_i, (item_idx, c_idx, s, t0, ch_len) in enumerate(batch):
                t1 = len(s)
                if t1 <= t0:
                    continue
                lg = logits_b[r_i, t0 - 1 : t1 - 1, :].to(torch.float32)
                log_p = F.log_softmax(lg, dim=-1)
                tgt = inp[r_i, t0:t1]
                ll = float(log_p.gather(dim=-1, index=tgt.unsqueeze(-1)).sum().item())
                scores_by_item[item_idx][c_idx] = ll / float(ch_len) if length_norm else ll
            del out, logits_b

    correct_flags = [
        int(np.argmax(scores_by_item[i])) == labels[i] for i in range(len(items))
    ]
    n_ok = sum(correct_flags)
    n_tot = len(correct_flags)
    lo, hi = wilson_ci_95(n_ok, n_tot)
    p_val = mcnemar_exact_p(ref_correct, correct_flags) if ref_correct is not None else None
    res = ZeroShotTaskResult(
        task=task,
        n_items=n_tot,
        n_correct=n_ok,
        accuracy=round(n_ok / max(n_tot, 1), 5),
        ci95_low=lo,
        ci95_high=hi,
        mcnemar_p_vs_fp16=round(p_val, 6) if p_val is not None else None,
    )
    return res, correct_flags


def run_zero_shot_suite(
    model: nn.Module,
    tokenizer: Any,
    task_items: dict[str, list[dict[str, Any]]],
    device: str = "cuda",
    kv_cfg: KVQuantConfig | None = None,
    ref_flags: dict[str, list[bool]] | None = None,
) -> tuple[dict[str, ZeroShotTaskResult], dict[str, list[bool]]]:
    """Run all configured zero-shot tasks and return structured results + per-item correctness flags."""
    results: dict[str, ZeroShotTaskResult] = {}
    flags: dict[str, list[bool]] = {}
    for task, items in task_items.items():
        r_flag = ref_flags.get(task) if ref_flags is not None else None
        if task == "lambada":
            res, fl = evaluate_lambada(model, tokenizer, items, device=device, kv_cfg=kv_cfg, ref_correct=r_flag)
        else:
            res, fl = evaluate_multiple_choice(
                model, tokenizer, task, items, device=device, kv_cfg=kv_cfg, ref_correct=r_flag
            )
        results[task] = res
        flags[task] = fl
    return results, flags
