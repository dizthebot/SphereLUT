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
  - qat
  - cuda
  - avx512
language:
  - en
library_name: spherelut
---

# SphereLUT-Qwen2.5 (Stage 5.2 QAT `.slm` v1 Checkpoints)

![SphereLUT v1.1.0 GPU & CPU Pareto Frontier vs llama.cpp](./spherelut_pareto_launch.png)

Pre-quantized, SHA-256-verified `.slm` v1 checkpoints + `tokenizer.json` for **[SphereLUT & Dual-Bent K(4)](https://github.com/inSeas0n/SphereLUT)** — a dequantization-free lattice-native LLM runtime targeting NVIDIA `sm_89` CUDA (LUT decode + fused WMMA prefill + Split-S `kvhist20`) and Zen 5 AVX-512 (with portable C++20 scalar fallback, built-in Qwen2.5 BPE tokenizer, ChatML REPL, and loopback OpenAI HTTP server).

- **Prebuilt Windows / Linux x64 Binaries (`v1.1.0`):** [GitHub Releases (`v1.1.0`)](https://github.com/inSeas0n/SphereLUT/releases/tag/v1.1.0)
- **8-Page Technical Preprint (PDF):** [jordanendres.com/papers/spherelut.pdf](https://jordanendres.com/papers/spherelut.pdf) ([Citation Page](https://jordanendres.com/papers/spherelut))
- **Code, Runtime & Lean 4.36.0 Proofs:** [github.com/inSeas0n/SphereLUT](https://github.com/inSeas0n/SphereLUT) (`MIT OR Apache-2.0`)
- **Zenodo Archival DOI (`v1.1.0`):** [`10.5281/zenodo.25181077`](https://doi.org/10.5281/zenodo.25181077) (Concept: [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960))
- **Interactive Benchmarks & Explorer:** [jordanendres.com/spherelut](https://jordanendres.com/spherelut)
- **Derived Base Models:** `Qwen/Qwen2.5-7B` and `Qwen/Qwen2.5-3B` (Apache-2.0; strictly base checkpoints, never `-Instruct`)
- **Author:** Jordan D. Endres ([ORCID 0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X))

## Included Checkpoints (`16.54 GiB` Total)

All 5 `.slm` binaries include full-file embedded SHA-256 verification headers, `OptLR32 1.0b` MIPS `lm_head` indices, and `kvhist20` codebook-histogram KV metadata. Each checkpoint was trained via LDLQ-Anchored Direct E2E Group STE QAT over 4.19M zero-leakage tokens (`0` 32-token holdout overlaps vs WikiText-2 test, C4 val, and `S=4096`) and verified `128/128 = 100.0%` exact greedy token identity vs live FP32 PyTorch (`cosine = 1.00000000` on CUDA `sm_89`).

| File | Base Model | Codebook | Body `bpd` | Size | WT2 Half (`c=2048`) | ZS Avg | GPU `sm_89` (`S=0` / `4K`) | CPU 8T (`S=0` / `4K`) | File SHA-256 (first 16) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `qwen25_7b_k4_3st_1.56b_qat.slm` | Qwen2.5-7B | `3x K(4)` [0-mul] | 1.5625 | 3.29 GiB | 11.0937 | 60.91% | **304.87** / 232.61 tok/s | **39.72** / 29.50 tok/s | `6d75f7265103c49c` |
| `qwen25_7b_k4_4st_2.06b_qat.slm` | Qwen2.5-7B | `4x K(4)` [0-mul] | 2.0625 | 3.67 GiB | **8.2628** | **71.79%** | **249.24** / 201.16 tok/s | **31.35** / 24.83 tok/s | `c4c6bc031ed3b103` |
| `qwen25_7b_ms8d_2.06b_qat.slm` | Qwen2.5-7B | `8D-MS-128` | 2.0625 | 3.67 GiB | **8.1449** | **71.71%** | **238.77** / 193.32 tok/s | **32.25** / 25.35 tok/s | `14d96c08151fa8a8` |
| `qwen25_7b_k4_5st_2.56b_qat.slm` | Qwen2.5-7B | `5x K(4)` [0-mul] | 2.5625 | 4.05 GiB | **7.2325** | **74.54%** | **215.21** / 178.02 tok/s | **25.94** / 21.34 tok/s | `6b73d12807b210ec` |
| `qwen25_3b_ms8d_2.06b_qat.slm` | Qwen2.5-3B | `8D-MS-128` | 2.0625 | 1.87 GiB | **10.6559** | **63.43%** | **374.49** / 260.55 tok/s | **72.59** / 50.31 tok/s | `70c315789ee0973e` |

*Benchmarked quiescently on RTX 4070 Ti SUPER (`504 GB/s`) and Ryzen 7 9800X3D (8T AVX-512 `VPERMI2W`) using `--kv-mode fp16 --head-mode mips10`.*

## Quickstart

```bash
# 1. Download a prebuilt Windows/Linux x64 binary from GitHub Releases (v1.1.0):
#    https://github.com/inSeas0n/SphereLUT/releases/tag/v1.1.0
#    (or build from source via CMake: git clone https://github.com/inSeas0n/SphereLUT.git)

# 2. Download a checkpoint + tokenizer.json from this repository (e.g. 7B 4x K(4) 2.0625 bpd)
hf download jdendres93/SphereLUT-Qwen2.5 qwen25_7b_k4_4st_2.06b_qat.slm tokenizer.json --local-dir ./models

# 3. Verify SHA-256 and stream text directly with the built-in zero-Python BPE CLI (v1.1.0+)
./spherelut-cli --model ./models/qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt "The Nordstrom-Robinson code K(4) is" --n-predict 128

# Or start a local loopback OpenAI-compatible HTTP server (http://127.0.0.1:8080/v1/chat/completions):
./spherelut-cli --model ./models/qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --head-mode mips10 --serve --port 8080
```

## Checksums (`SHA256SUMS.txt`)

Verify downloads against `SHA256SUMS.txt` (in addition to the built-in `--verify-sha256` runtime header check).

## License & Attribution

These quantized checkpoints are derived from `Qwen/Qwen2.5-7B` and `Qwen/Qwen2.5-3B` (Qwen Team, Apache-2.0) and are redistributed under **Apache-2.0**. Please also cite the SphereLUT repository and the original Qwen2.5 technical report (`arXiv:2412.15115`).

**Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
