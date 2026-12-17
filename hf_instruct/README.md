---
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
base_model_relation: quantized
tags:
  - quantization
  - vector-quantization
  - lattice-quantization
  - lookup-table
  - spherelut
  - kerdock
  - qwen2.5
  - qwen2.5-7b-instruct
  - qwen2.5-0.5b-instruct
  - qat
  - speculative-decoding
  - tool-calling
  - json-schema
  - constrained-decoding
  - cuda
  - avx512
language:
  - en
library_name: spherelut
---

# SphereLUT-Qwen2.5-Instruct (`v2.1.0` `.slm` v1 Checkpoints)

Pre-quantized, SHA-256-verified `.slm` v1 Instruct checkpoints for **[SphereLUT v2.1.0 (`SpecGrammarLUT`)](https://github.com/inSeas0n/SphereLUT)** — a zero-Python, zero-dependency C++20 dequantization-free lattice-native LLM runtime targeting NVIDIA `sm_89` CUDA (zero-multiply algebraic Kerdock $K(4)$ LUT decode + fused WMMA prefill + exact speculative pairing + OpenAI `tools`/`tool_choice`/`parallel_tool_calls` + opt-in zero-VRAM `--prefix-cache` + Canonical-BPE Byte-DFA JSON-Schema & Natural-EOS CRANE) and Zen 5 AVX-512 (with portable C++20 scalar fallback).

- **Prebuilt Windows / Linux x64 Binaries (`v2.1.0`):** [GitHub Releases (`v2.1.0`)](https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0)
- **Technical Preprint (PDF):** [jordanendres.com/papers/spherelut.pdf](https://jordanendres.com/papers/spherelut.pdf)
- **Code, Runtime & 26 Lean 4.36.0 Proofs:** [github.com/inSeas0n/SphereLUT](https://github.com/inSeas0n/SphereLUT) (`MIT OR Apache-2.0`)
- **Zenodo Archival DOI (`v2.1.0`):** [`10.5281/zenodo.25315005`](https://doi.org/10.5281/zenodo.25315005) (Concept: [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960))
- **Base Qwen2.5 Checkpoints:** [jdendres93/SphereLUT-Qwen2.5](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5)
- **Interactive Benchmarks & Explorer:** [jordanendres.com/spherelut](https://jordanendres.com/spherelut)
- **Derived Upstream Models:** `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (`Apache-2.0`)
- **Author:** Jordan D. Endres ([ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X))

## Included Checkpoints (`4.75 GiB` Total)

Both `.slm` v1 binaries carry embedded SHA-256 verification headers, frozen algebraic $K(4)$ codebooks (`0.0` drift, `0.0` Layer-0 dense-vs-packed parity), and `OptLR32 1.0b` MIPS `lm_head` indices. Paired together (`--draft-k 2`, `<= 4.50 GiB` combined VRAM), they deliver **`384.71 tok/s`** on OpenAI tool-calling (`2.562x` plain 7B; `2.05x–3.13x` standalone `llama.cpp`), **`28.78x`** multi-turn TTFT reduction via `--prefix-cache` (`1,907.8 ms -> 66.3 ms` across `2,771` reused tokens), **`100.0%` tool schema compliance**, **`93.75%` exact tool accuracy** (beating exact BF16 `92.19%` and all `llama.cpp` quants), and **`0` greedy mismatches**.

| File | Upstream Model | Format | Body `bpd` | Size | WT2 Half (`c=2048`) | Key Quality Metric | Full-File SHA-256 (first 16) |
|---|---|---|---:|---:|---:|---|---|
| `qwen25_7b_instruct_k4_5st_2.56b_qat.slm` | `Qwen/Qwen2.5-7B-Instruct` | `5x K(4)` [0-mul] QAT | 2.5625 | 4.05 GiB | 7.6748 | 70.93% ZS Avg (BF16 73.14%), 83.93% GSM8K, 93.75% Exact Tools | `a809ce91a345771f` |
| `qwen25_0p5b_instruct_k4_8st_distill7b.slm` | `Qwen/Qwen2.5-0.5B-Instruct` | `8x K(4)` [0-mul] Distilled Draft | 4.0625 | 0.70 GiB | 15.1581 | 69.33% top-1 agreement w/ 7B-Instruct | `7dab7e149cdf2618` |

## Canonical 5-Engine Accuracy & Quiescent `B = 1` Speedups (RTX 4070 Ti SUPER)

| Engine | GSM8K (`1,319`) | IFEval Strict (`541`) | Tools Schema (`64`) | Tools Exact (`64`) | CRANE (`64`) | 50-Schema JSON (`50`) | Tool-Calling `B=1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 `Qwen2.5-7B-Instruct` (Ref)** | 91.13% | 72.64% | 96.88% | 92.19% | 6.2% -> 100.0% | 78.00% | — |
| **SphereLUT v2.1 (`5x K(4)` + `0.5B` draft)** | **83.93%** | **65.06%** | **100.00%** | **93.75%** | **0.0% -> 96.9%** | **100.00%** | **384.71 tok/s** (`2.562x` plain) |
| `llama.cpp i1-IQ2_XS` (2.30 GiB) | 76.57% | 63.96% | 92.19% | 81.25% | 3.1% -> 71.9% | 100.00% | 187.51 tok/s (standalone) |
| `llama.cpp i1-Q2_K` (2.81 GiB) | 86.50% | 70.24% | 92.19% | 90.62% | 1.6% -> 100.0% | 100.00% | 176.24 tok/s (standalone) |
| `llama.cpp i1-Q4_K_M` (4.36 GiB) | 90.75% | 73.20% | 90.62% | 84.38% | 14.1% -> 100.0% | 100.00% | 123.00 tok/s (standalone) |

*Quiescent 5-repeat `B = 1` speeds on RTX 4070 Ti SUPER (`0` greedy mismatches): `213.22 tok/s` Free ChatML (`1.484x` plain `143.65`), `248.98 tok/s` JSON+CRANE (`1.605x` plain `155.15`, `1.542x` over JF-only `161.49`), `384.71 tok/s` Tool-Calling (`2.562x` plain `150.12`, `1.177x` over JF-only `326.90`), and `28.78x` 4-turn `--prefix-cache` TTFT reduction (`1,907.8 ms -> 66.3 ms`). `llama.cpp b12987` rows report standalone single-model GGUFs without `--model-draft`.*

## Quickstart

```bash
# 1. Download prebuilt Windows/Linux x64 binary from GitHub Releases (v2.1.0), or build via CMake:
#    https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0

# 2. Download checkpoints (use Qwen2.5-7B-Instruct tokenizer.json or HF cache auto-discovery)
hf download jdendres93/SphereLUT-Qwen2.5-Instruct \
  qwen25_7b_instruct_k4_5st_2.56b_qat.slm qwen25_0p5b_instruct_k4_8st_distill7b.slm \
  --local-dir ./models

# 3. Start speculative OpenAI-compatible agentic HTTP server with zero-VRAM --prefix-cache
./spherelut-cli --model ./models/qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --draft-model ./models/qwen25_0p5b_instruct_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 --verify-sha256 \
  --prefix-cache --serve --host 127.0.0.1 --port 8080
```

## Checksums (`SHA256SUMS.txt`)

Verify downloads against [`SHA256SUMS.txt`](./SHA256SUMS.txt) (in addition to the built-in `--verify-sha256` runtime header check).

## License & Attribution

These quantized checkpoints are derived from `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (Qwen Team, `Apache-2.0`) and are redistributed under **`Apache-2.0`**. Please cite the SphereLUT repository (`10.5281/zenodo.25168960`) and the Qwen2.5 technical report (`arXiv:2412.15115`).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and documentation are developed with AI assistance (Gemini 4 Neon xHigh); all proofs, parity checks, and benchmarks are independently machine-verified and human-reviewed.

**Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio. Preprints are self-published independent technical reports; any references to Gemini or Google products denote third-party tools used or evaluated, and all trademarks belong to their respective owners.
