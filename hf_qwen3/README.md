---
license: apache-2.0
pipeline_tag: text-generation
base_model: Qwen/Qwen3-14B
base_model_relation: quantized
tags:
  - quantization
  - vector-quantization
  - lattice-quantization
  - lookup-table
  - spherelut
  - kerdock
  - qwen3
  - qwen3-14b
  - qwen3-0.6b
  - qat
  - speculative-decoding
  - reasoning
  - tool-calling
  - json-schema
  - constrained-decoding
  - cuda
  - avx512
language:
  - en
library_name: spherelut
---

# SphereLUT-Qwen3 (`v2.2.0` `.slm` v1 Checkpoints)

Pre-quantized, SHA-256-verified `.slm` v1 checkpoints for **[SphereLUT v2.2.0 (`Qwen3 Dense`)](https://github.com/inSeas0n/SphereLUT)** — a zero-Python, zero-dependency C++20 dequantization-free lattice-native LLM runtime targeting NVIDIA `sm_89` CUDA (zero-multiply algebraic Kerdock $K(4)$ LUT decode, fused per-head `QK-RMSNorm` + RoPE, decoupled `q_dim != H`, tied embeddings, native `<think>`/`</think>` + OpenAI `reasoning_content` + CRANE Jump-Forward, OpenAI `tools`/`tool_choice`/`parallel_tool_calls`, opt-in zero-VRAM `--prefix-cache`) and Zen 5 AVX-512 (with portable C++20 scalar fallback).

- **Code, Runtime & 32 Audited Lean 4.36.0 Theorems (+ 7 Neg Controls):** [github.com/inSeas0n/SphereLUT](https://github.com/inSeas0n/SphereLUT) (`MIT OR Apache-2.0`)
- **Technical Preprint (PDF):** [jordanendres.com/papers/spherelut.pdf](https://jordanendres.com/papers/spherelut.pdf)
- **Zenodo Archival DOI (`v2.2.0`):** [`10.5281/zenodo.25451108`](https://doi.org/10.5281/zenodo.25451108) (Concept: [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960))
- **Qwen2.5 Checkpoints:** [jdendres93/SphereLUT-Qwen2.5-Instruct](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5-Instruct) · [jdendres93/SphereLUT-Qwen2.5](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5)
- **Interactive Explorer:** [jordanendres.com/spherelut](https://jordanendres.com/spherelut)
- **Derived Upstream Models:** `Qwen/Qwen3-14B` and `Qwen/Qwen3-0.6B` (`Apache-2.0`)
- **Author:** Jordan D. Endres ([ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X))

## Included Checkpoints (`7.65 GiB` Disk Total · Transparent Footprint)

Both `.slm` v1 binaries carry embedded SHA-256 verification headers, frozen algebraic $K(4)$ codebooks (`0.0` drift, `0.0` Layer-0 parity), `128/128` 3-way exact greedy parity vs FP32 PyTorch (`CUDA sm_89` + `CPU AVX-512`), and `OptLR32 1.0b` MIPS `lm_head` indices. Because `.slm` v1 keeps `embed_tokens` host-resident (`0 GiB` GPU VRAM) and `lm_head` GPU-resident BF16 (`1.45 GiB` on 14B), we report all four memory metrics transparently:

| File | Upstream Model | Format | Body `bpd` | GPU Weights | Active VRAM (4K KV) | Disk `.slm` | Key Quality Metric | Full-File SHA-256 (first 16) |
|---|---|---|---:|---:|---:|---:|---|---|
| `qwen3_14b_k4_5st_2.56b_qat.slm` | `Qwen/Qwen3-14B` | `5x K(4)` [0-mul] QAT | `2.5625` | `5.39 GiB` | `6.26 GiB` (`7.30 GiB` w/ draft) | `6.84 GiB` | `WT2 9.515` (`8.499` half) · `91.2%` GSM8K · `75.0%` MATH-500 (3072-JF) | `8c31588519d00914` |
| `qwen3_0p6b_k4_8st_4.06b.slm` | `Qwen/Qwen3-0.6B` | `8x K(4)` [0-mul] PTQ (`mips10`, `q_dim=2048`) | `4.0625` | `0.50 GiB` | `+1.04 GiB` (paired `k=2`) | `0.81 GiB` | `28/28` Cayley · `α=73.1%` KG0 (`100%` tools) · `128/128` parity | `3269c9663084cc5c` |

*Controlled Draft Ablation:* Because Alibaba already strong-to-weak on-policy distilled `Qwen3-0.6B` on ChatML/`<think>`/tool trajectories, pure `8x K(4)` PTQ (`qwen3_0p6b_k4_8st_4.06b.slm`) outperformed off-policy hybrid-corpus distillation across every suite against the locked `Qwen3-14B QAT` target (`KG0 resweep: 145.83 vs 142.81 tok/s, α=73.1% vs 69.4%`; `GSM8K-6: α=80.3% vs 78.1%`; `MATH-500-6: α=72.4% vs 72.2%`; `0` greedy mismatches, identical `7.30 GiB` combined VRAM).

## Canonical 5-Engine Scorecard & Quiescent `B = 1` Speedups (RTX 4070 Ti SUPER)

All 5 engines ran identical native Qwen3 ChatML prompts at `T = 0`, `FP16-KV` (`enable_thinking=false` on GSM8K/IFEval/Tools/JSON-50; `enable_thinking=true` on CRANE-64 & MATH-500 `max_tokens=4096` with strict visible-answer-only grading). `bf16_ref` (`ADAPTIVE_MATH100`) ran all full Thinking-OFF suites + CRANE-64 + deterministic level-stratified `N=100` (`20/level` L1..L5) MATH-500 (verified `3/3` exact prefix match vs PyTorch BF16):

| Engine | GSM8K (`1,319`, off) | IFEval (`541`, off) | Tools Sch / Exact (`64`) | JSON-50 (`50`) | CRANE-64 (`64`, on) | MATH-500 (`500`, on, 4096) | `B=1` Tools / JSON+CRANE / Chat |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 `Qwen3-14B` (Ref)** | `94.84%` | `84.84%` | `92.2%` / `92.2%` | `100.0%` | `23.4% → 43.8%` | `71/100` (`71.0%`) [non-trunc `96.0%`] | `2.9` / `2.3` / `2.9 tok/s` |
| **SphereLUT v2.2 (`5x K(4)` + `0.6B`)** | **`91.21%`** | **`81.89%`** | **`100.0%` / `93.75%`** | **`100.0%`** | **`1.6% → 78.1%`** | **`53.0%` [non-trunc `96.7%`] / 3072-JF `75.00%`** | **`231.6` / `149.9` / `123.5 tok/s`** |
| `llama.cpp IQ2_XS` (`4.37 GiB`) | `89.84%` | `79.85%` | `92.2%` / `90.6%` | `100.0%` | `3.1% → 76.6%` | `56.40%` [non-trunc `97.3%`] | `106.7` / `105.8` / `108.1 tok/s` |
| `llama.cpp Q2_K` (`5.36 GiB`) | `92.65%` | `83.55%` | `92.2%` / `92.2%` | `100.0%` | `9.4% → 39.1%` | `59.80%` [non-trunc `96.4%`] | `94.9` / `93.2` / `94.9 tok/s` |
| `llama.cpp Q4_K_M` (`8.38 GiB`) | `94.62%` | `84.47%` | `92.2%` / `92.2%` | `100.0%` | `21.9% → 34.4%` | `63.60%` [non-trunc `97.2%`] | `66.5` / `65.8` / `66.7 tok/s` |

*Quiescent 5-repeat `B = 1` speedups on RTX 4070 Ti SUPER (`0` greedy mismatches across all 96 prompts, every paired cluster bootstrap `p = 0.0002`): SphereLUT v2.2 (`--draft-k 2 --draft-head-mode mips10`) achieves `231.60 tok/s` Tools (`α = 100.0%`, `2.68×–4.30×` `llama.cpp`), `149.89 tok/s` JSON+CRANE (`α = 74.7%`, `1.58×–2.81×` `llama.cpp`), `123.48 tok/s` Free ChatML (`α = 54.6%`, `1.14×–1.85×` `llama.cpp`), and `28.95×` 4-turn `--prefix-cache` TTFT reduction (`10,789.4 ms → 372.7 ms`, `2,771` reused tokens). On MATH-500, SphereLUT deterministic `max_think_tokens=3072` CRANE Jump-Forward reaches `375/500 (75.00%)` (`5/5` bit-exact invariance on non-exceeding items), outperforming BF16 on the paired `N=100` subset by `+13.00 pp` (`p = 0.00235`) and `Q4_K_M` by `+11.40 pp` (`p < 1e-6`).*

## Quickstart

```bash
# 1. Download checkpoints (use Qwen/Qwen3-14B tokenizer.json or HF cache auto-discovery)
hf download jdendres93/SphereLUT-Qwen3 \
  qwen3_14b_k4_5st_2.56b_qat.slm qwen3_0p6b_k4_8st_4.06b.slm \
  --local-dir ./models

# 2. Start speculative Qwen3 OpenAI server (native reasoning_content, CRANE, tools, --prefix-cache)
./spherelut-cli --model ./models/qwen3_14b_k4_5st_2.56b_qat.slm \
  --draft-model ./models/qwen3_0p6b_k4_8st_4.06b.slm --draft-k 2 \
  --backend cuda --kv-mode fp16 --head-mode fp16 --draft-head-mode mips10 \
  --thinking auto --verify-sha256 --prefix-cache --serve --host 127.0.0.1 --port 8080
```

*Long-context KV note:* `--kv-mode fp16` is the shipping default (`6.26 GiB` at 4K, `10.65 GiB` at 32K). Opt-in experimental `--kv-mode kvhist20` reduces 32K VRAM by `4.32 GiB` (`10.65 → 6.33 GiB`) and speeds up 32K decode `+26.6%` (`41.0 → 51.9 tok/s`), at a measured 2.0-bit fidelity trade-off on 40-layer Qwen3-14B (`WT2 cos = 0.874`, `GSM8K-100: 94% → 50%`).

## Checksums (`SHA256SUMS.txt`)

Verify downloads against [`SHA256SUMS.txt`](./SHA256SUMS.txt) (in addition to the built-in `--verify-sha256` runtime header check).

## License & Attribution

These quantized checkpoints are derived from `Qwen/Qwen3-14B` and `Qwen/Qwen3-0.6B` (Qwen Team, `Apache-2.0`) and are redistributed under **`Apache-2.0`**. Please cite the SphereLUT repository (`10.5281/zenodo.25168960`) and the Qwen3 technical report (`arXiv:2505.09388`).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and documentation are developed with AI assistance (Gemini 4 Neon xHigh); all proofs, parity checks, and benchmarks are independently machine-verified and human-reviewed.

**Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio. Preprints are self-published independent technical reports; any references to Gemini or Google products denote third-party tools used or evaluated, and all trademarks belong to their respective owners.
