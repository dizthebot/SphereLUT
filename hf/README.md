---
license: apache-2.0
base_model: Qwen/Qwen2.5-7B
base_model_relation: quantized
tags:
  - quantization
  - vector-quantization
  - lattice-quantization
  - lookup-table
  - spherelut
  - kerdock
  - qwen2.5
  - qwen2.5-7b
  - qwen2.5-3b
  - qwen2.5-0.5b
  - qat
  - speculative-decoding
  - json-schema
  - constrained-decoding
  - cuda
  - avx512
language:
  - en
library_name: spherelut
---

# SphereLUT-Qwen2.5 (`v2.0.0` `.slm` v1 Checkpoints)

![SphereLUT v2.0.0 GPU & Structured JSON Pareto Frontier vs llama.cpp](./spherelut_pareto_launch.png)

Pre-quantized, SHA-256-verified `.slm` v1 checkpoints + `tokenizer.json` for **[SphereLUT v2.0.0 (`SpecGrammarLUT`)](https://github.com/inSeas0n/SphereLUT)** — a dequantization-free lattice-native LLM runtime targeting NVIDIA `sm_89` CUDA (LUT decode + fused WMMA prefill + Split-S `kvhist20` + exact speculative pairing + Canonical-BPE Byte-DFA JSON-Schema/CRANE constrained decoding) and Zen 5 AVX-512 (with portable C++20 scalar fallback, built-in Qwen2.5 BPE tokenizer, ChatML REPL, and loopback OpenAI HTTP server).

- **Prebuilt Windows / Linux x64 Binaries (`v2.0.0`):** [GitHub Releases (`v2.0.0`)](https://github.com/inSeas0n/SphereLUT/releases/tag/v2.0.0)
- **Technical Preprint (PDF):** [jordanendres.com/papers/spherelut.pdf](https://jordanendres.com/papers/spherelut.pdf) ([Citation Page](https://jordanendres.com/papers/spherelut))
- **Code, Runtime & 20 Lean 4.36.0 Proofs:** [github.com/inSeas0n/SphereLUT](https://github.com/inSeas0n/SphereLUT) (`MIT OR Apache-2.0`)
- **Zenodo Archival DOI (`v2.0.0`):** [`10.5281/zenodo.25228920`](https://doi.org/10.5281/zenodo.25228920) (Concept: [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960))
- **Interactive Benchmarks & Explorer:** [jordanendres.com/spherelut](https://jordanendres.com/spherelut)
- **Derived Base Models:** `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-3B`, and `Qwen/Qwen2.5-0.5B` (Apache-2.0; strictly base checkpoints, never `-Instruct`)
- **Author:** Jordan D. Endres ([ORCID 0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X))

## Included Checkpoints (`17.24 GiB` Total)

All 6 `.slm` v1 binaries include full-file embedded SHA-256 verification headers and `OptLR32 1.0b` MIPS `lm_head` indices (the five 7B/3B Stage 5.2 QAT checkpoints also include `kvhist20` codebook-histogram KV metadata). The five 7B/3B checkpoints were trained via LDLQ-Anchored Direct E2E Group STE QAT over 4.19M zero-leakage tokens (`0` 32-token holdout overlaps vs WikiText-2 test, C4 val, and `S=4096`) and verified `128/128 = 100.0%` exact greedy token identity vs live FP32 PyTorch (`cosine = 1.00000000` on CUDA `sm_89`). The new `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` draft was distilled from `Qwen2.5-7B` (`0.00e+00` layer parity, `1.000` `mips10` top-512 recall) and pairs with `qwen25_7b_k4_5st_2.56b_qat.slm` in `v2.0.0` (`236.82 tok/s` free-text, **`260.83 tok/s` structured JSON = `3.12x–3.64x` `llama.cpp --json-schema`**, `0` greedy mismatches, `3.85 GiB` combined peak VRAM).

| File | Base Model | Codebook | Body `bpd` | Size | WT2 Half (`c=2048`) | ZS Avg | GPU `sm_89` (`S=0` / `4K`) | CPU 8T (`S=0` / `4K`) | File SHA-256 (first 16) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen25_7b_k4_3st_1.56b_qat.slm` | Qwen2.5-7B | `3x K(4)` [0-mul] | 1.5625 | 3.29 GiB | 11.0937 | 60.91% | **304.87** / 232.61 tok/s | **39.72** / 29.50 tok/s | `6d75f7265103c49c` |
| `qwen25_7b_k4_4st_2.06b_qat.slm` | Qwen2.5-7B | `4x K(4)` [0-mul] | 2.0625 | 3.67 GiB | **8.2628** | **71.79%** | **249.24** / 201.16 tok/s | **31.35** / 24.83 tok/s | `c4c6bc031ed3b103` |
| `qwen25_7b_ms8d_2.06b_qat.slm` | Qwen2.5-7B | `8D-MS-128` | 2.0625 | 3.67 GiB | **8.1449** | **71.71%** | **238.77** / 193.32 tok/s | **32.25** / 25.35 tok/s | `14d96c08151fa8a8` |
| `qwen25_7b_k4_5st_2.56b_qat.slm` | Qwen2.5-7B | `5x K(4)` [0-mul] | 2.5625 | 4.05 GiB | **7.2325** | **74.54%** | **215.21** / 178.02 tok/s | **25.94** / 21.34 tok/s | `6b73d12807b210ec` |
| `qwen25_3b_ms8d_2.06b_qat.slm` | Qwen2.5-3B | `8D-MS-128` | 2.0625 | 1.87 GiB | **10.6559** | **63.43%** | **374.49** / 260.55 tok/s | **72.59** / 50.31 tok/s | `70c315789ee0973e` |
| `qwen25_0p5b_k4_8st_distill7b.slm` | Qwen2.5-0.5B | `8x K(4)` [0-mul, v2 draft] | 4.0625 | 0.70 GiB | 13.0232 | — | **260.83 tok/s** JSON pair (w/ 7B `5x K(4)`) | — | `ff49d5103e6353fb` |

*Single-model rows benchmarked quiescently on RTX 4070 Ti SUPER (`504 GB/s`) and Ryzen 7 9800X3D (8T AVX-512 `VPERMI2W`) using `--kv-mode fp16 --head-mode mips10`; v2.0.0 speculative pair uses `--head-mode fp16 --draft-head-mode mips10 --draft-k 2` (`236.82 tok/s` free-text, `256.20 tok/s` JSON+CRANE, `260.83 tok/s` JSON-only).*

## Quickstart

```bash
# 1. Download a prebuilt Windows/Linux x64 binary from GitHub Releases (v2.0.0):
#    https://github.com/inSeas0n/SphereLUT/releases/tag/v2.0.0
#    (or build from source via CMake: git clone https://github.com/inSeas0n/SphereLUT.git)

# 2. Download checkpoints + tokenizer.json (7B 5x K(4) target + 0.5B 8x K(4) draft for v2.0.0)
hf download jdendres93/SphereLUT-Qwen2.5 \
  qwen25_7b_k4_5st_2.56b_qat.slm qwen25_0p5b_k4_8st_distill7b.slm tokenizer.json \
  --local-dir ./models

# 3. Exact speculative JSON-Schema + CRANE decoding (v2.0.0 SpecGrammarLUT)
./spherelut-cli --model ./models/qwen25_7b_k4_5st_2.56b_qat.slm \
  --draft-model ./models/qwen25_0p5b_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 --verify-sha256 \
  --crane --max-think-tokens 256 \
  --json-schema '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' \
  --prompt "Compute 12 + 5, then multiply by 3." --n-predict 320

# Or start a local loopback OpenAI-compatible HTTP server (http://127.0.0.1:8080/v1/chat/completions):
./spherelut-cli --model ./models/qwen25_7b_k4_5st_2.56b_qat.slm \
  --draft-model ./models/qwen25_0p5b_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 --serve --port 8080
```

## Checksums (`SHA256SUMS.txt`)

Verify downloads against `SHA256SUMS.txt` (in addition to the built-in `--verify-sha256` runtime header check).

## License & Attribution

These quantized checkpoints are derived from `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-3B`, and `Qwen/Qwen2.5-0.5B` (Qwen Team, Apache-2.0) and are redistributed under **Apache-2.0**. Please also cite the SphereLUT repository and the original Qwen2.5 technical report (`arXiv:2412.15115`).

**Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
