<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img alt="SphereLUT &amp; Dual-Bent K(4): Dequantization-Free Lattice-Native LLM Runtime" src="assets/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/SphereLUT?style=flat-square&color=01AD57&label=Release" alt="Latest Published Release v2.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25228920"><img src="https://img.shields.io/badge/v2.1.0_DOI-10.5281%2Fzenodo.25228920-01AD57?style=flat-square" alt="Zenodo v2.1.0 DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.25168960"><img src="https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.25168960-5c6370?style=flat-square" alt="Zenodo Concept DOI"></a>
  <a href="https://github.com/inSeas0n/SphereLUT/actions/workflows/ci.yml"><img src="https://github.com/inSeas0n/SphereLUT/actions/workflows/ci.yml/badge.svg" alt="CI"></a><br>
  <a href="https://jordanendres.com/spherelut"><img src="https://img.shields.io/badge/Interactive-jordanendres.com%2Fspherelut-3085FF?style=flat-square" alt="Interactive Explorer"></a>
  <a href="https://jordanendres.com/papers/spherelut.pdf"><img src="https://img.shields.io/badge/Preprint_PDF-9_Pages-0F9D58?style=flat-square" alt="9-Page Preprint PDF"></a>
  <a href="https://huggingface.co/jdendres93/SphereLUT-Qwen2.5"><img src="https://img.shields.io/badge/HuggingFace-SphereLUT--Qwen2.5-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace Checkpoints"></a>
  <a href="https://github.com/inSeas0n/SphereLUT/discussions"><img src="https://img.shields.io/badge/GitHub-Discussions-7472FE?style=flat-square" alt="GitHub Discussions"></a><br>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/Code-MIT%20%7C%20Apache--2.0-01AD57?style=flat-square" alt="MIT or Apache-2.0"></a>
  <a href="LICENSE-DATA-CC0"><img src="https://img.shields.io/badge/Data-CC0--1.0-7472FE?style=flat-square" alt="CC0-1.0"></a>
  <a href="LICENSE-PAPER-CCBY4"><img src="https://img.shields.io/badge/Paper-CC--BY--4.0-E5A000?style=flat-square" alt="CC-BY-4.0"></a>
</p>

**SphereLUT & Dual-Bent K(4)** is a dequantization-free lattice-native LLM architecture, quantization-aware training (QAT) pipeline, Lean 4.36.0 formal verification suite, and standalone zero-Python C++20 runtime (`CUDA sm_89` + `Zen 5 AVX-512` + portable C++20 scalar fallback).

Rather than unpacking low-bit weights back to FP16/BF16 registers before matrix multiplication, SphereLUT precomputes exact block inner products into compact lookup tables once per token—using **zero floating-point weight multiplications** for algebraic Kerdock `K(4)` (`8x FWHT16`) and a Lean-certified **56-byte Dual-Bent algebra**—simultaneously outperforming `llama.cpp` (`b12987`, commit `ef708d40d`) in both decode speed and WikiText-2 perplexity on identical `Qwen/Qwen2.5-7B` and `Qwen/Qwen2.5-3B` base checkpoints.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-runtime-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pareto-runtime-light.svg">
  <img alt="SphereLUT Stage 5.3 GPU and CPU Pareto Frontier vs llama.cpp" src="assets/pareto-runtime-dark.svg" width="100%">
</picture>

---

## Key Highlights

- **Stage 2 PTQ Kill → Stage 5 QAT Breakthrough**: In Stages 0–2, we ran a strict falsification sweep across `Qwen2.5-1.5B`, `Qwen2.5-3B`, and `SmolLM2-1.7B` (`91` configs) and explicitly killed symmetric sub-2-bit W+A and naive RTN PTQ (`GO=0`, `PIVOT=9`, `KILL=82`). Guided by our Lean-proved double-quantized NSR excess, RMS-matched variance conservation, and asymmetric KKT rate-dominance theorems, pivoting to Paley-I Kronecker–Hadamard + Hessian-Cayley rotations, Group-FP8 Block-LDLQ, and LDLQ-Anchored Sparse-Logit Group STE QAT (`4.19M` zero-leakage tokens, `0` 32-token holdout overlaps) unlocked Pareto dominance at `1.56–2.56 bpd`.
- **16/16 Exact Autoregressive Parity (Zero-Python Standalone Runtime)**: Across all `16` real-checkpoint 128-token runs (`7` CUDA `sm_89` + `9` CPU AVX-512 `fp32` / `VPERMI2W i16` on `Qwen2.5-3B` & `7B`), `spherelut-cli` achieves **`128/128 = 100.0%` exact greedy token-for-token identity** vs live FP32 PyTorch (`cosine = 1.00000000` on all 7 CUDA runs; `>= 0.99999998` across all 9 CPU runs), `16/16` exact greedy match on `OptLR32 1.0b` MIPS `lm_head`, and **100% 1-byte SHA-256 tamper rejection** (`rc=1`).
- **RTX 4070 Ti SUPER (`sm_89`, `504 GB/s` DRAM) Decode vs `llama.cpp`**:
  - `Qwen2.5-7B 3x K(4)` (`1.5625 bpd`, 0-mul, `1.19 GiB` body): **`304.87 tok/s`** (`S=0`) / **`232.61 tok/s`** (`S=4096`) / **`139.16 tok/s`** (`S=16384`).
  - `Qwen2.5-7B 4x K(4)` (`2.0625 bpd`, 0-mul): **`249.24 tok/s`** (`S=0`) / **`201.16 tok/s`** (`S=4096`), `WT2 Half = 8.2628`, `ZS = 71.79%` (**+45.5% faster & better PPL than `IQ2_XS`**; **2.23× `Q4_K_M`**).
  - `Qwen2.5-7B 8D-MS-128` (`2.0625 bpd`): **`238.77 tok/s`** (`S=0`) / **`193.32 tok/s`** (`S=4096`), `WT2 Half = 8.1449`, reaching **`174.69 tok/s`** even with full BF16 `lm_head` (**96.6% end-to-end DRAM saturation**).
  - `Qwen2.5-7B 5x K(4)` (`2.5625 bpd`, 0-mul): **`215.21 tok/s`** (`S=0`) / **`178.02 tok/s`** (`S=4096`), `WT2 Half = 7.2325`, `ZS = 74.54%` (beats `Q2_K` by **+31.2% speed & `-0.0869` PPL with 19% fewer body bits**).
  - `Qwen2.5-3B 8D-MS-128` (`2.0625 bpd`): **`374.49 tok/s`** (`S=0`) / **`260.55 tok/s`** (`S=4096`) at `1.97 GiB` peak VRAM.
- **Ryzen 7 9800X3D (Zen 5 AVX-512 `VPERMI2W`, 8T) Decode vs `llama.cpp`**:
  - `Qwen2.5-7B`: **`39.72 tok/s`** (`3x K(4)`), **`32.25 tok/s`** (`8D-MS-128`), **`31.35 tok/s`** (`4x K(4)`), **`25.94 tok/s`** (`5x K(4)`) — **1.57×–2.94× faster** than `llama.cpp` (`13.50–20.56 tok/s`).
  - `Qwen2.5-3B 8D-MS-128`: **`72.59 tok/s`** (`S=0`) / **`50.31 tok/s`** (`S=4096`) — **1.59×–2.35× faster** than `llama.cpp` (`30.85–45.64 tok/s`), fitting in **`0.785 GiB`** active RAM with `kvhist20`.
- **SphereLUT v2.0 (`SpecGrammarLUT`) — Speculative, JSON-Schema & CRANE Decoding**: Following honest KG0 falsification of truncated-stage self-speculation (`SELF_SPEC_FALSIFIED`), pairing `Qwen2.5-7B 5x K(4)` (exact `fp16` `lm_head`) with a `0.6977 GiB` distilled `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft (`3.85 GiB` combined VRAM), Canonical-BPE Byte-DFA masking, deterministic `|M(s)| == 1` Jump-Forward Fused `F+D` verification, and CRANE `<think>...</think>` reasoning delivers **`1.503×`** free-text speedup (`236.82` vs `157.53 tok/s`), **`1.812×`** structured JSON+CRANE speedup (`256.20` vs `141.37 tok/s`), **`260.83 tok/s`** JSON-only (**`3.12×–3.64×`** faster than `llama.cpp --json-schema`), **`50/50` (`100%`)** valid JSON (`0` non-canonical BPE), **`+90.62 pp`** CRANE accuracy recovery (`6.25% -> 96.88%`, `N=64`), **`0`** greedy token mismatches, and **`4/4` `TRUSTED`** live GPU `MicroOre v2` Z3 `--serve` verification.
- **20 Pure `Init/Std`-Only Lean 4.36.0 Theorems + 4 Negative Controls**: Zero Mathlib, zero `sorry`, zero `native_decide`, zero custom axioms ([`lean/DualBentK4Proof.lean`](lean/DualBentK4Proof.lean), [`lean/RmsRescalingProof.lean`](lean/RmsRescalingProof.lean), [`lean/SpecGrammarProof.lean`](lean/SpecGrammarProof.lean), [`lean/neg/`](lean/neg/)).

---

## Quiescent Head-to-Head Benchmarks (`Qwen/Qwen2.5-7B` & `3B`)

All measurements are quiescent medians of 5 repeats (`--tg 128 --pp 512`) on RTX 4070 Ti SUPER (`504 GB/s`) and Ryzen 7 9800X3D (8T) against `llama.cpp` `b12987` (`ef708d40d`) on the **exact same base checkpoints** (never `-Instruct`). Full tables and raw JSON artifacts live in [`results/stage5/stage5_3_runtime_scorecard.md`](results/stage5/stage5_3_runtime_scorecard.md) and [`results/stage5/runtime/`](results/stage5/runtime/).

| Model | Runtime / Config | Body `bpd`/`bpw` | WT2 Half (`c=2048`) | ZS Avg | GPU `S=0` | GPU `S=4096` | CPU 8T `S=0` | CPU 8T `S=4096` | 16K VRAM / Active RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **7B** | **SphereLUT `3x K(4)` QAT** [0-mul] | **1.5625** | 11.0937 | 60.91% | **304.87** | **232.61** | **39.72** | **29.50** | 3.38 / 2.14 GiB |
| **7B** | **SphereLUT `4x K(4)` QAT** [0-mul] | **2.0625** | **8.2628** | **71.79%** | **249.24** | **201.16** | **31.35** | **24.83** | 3.71 / 2.52 GiB |
| **7B** | **SphereLUT `8D-MS-128` QAT** | **2.0625** | **8.1449** | **71.71%** | **238.77** | **193.32** | **32.25** | **25.35** | 3.72 / 2.52 GiB |
| **7B** | **SphereLUT `5x K(4)` QAT** [0-mul] | **2.5625** | **7.2325** | **74.54%** | **215.21** | **178.02** | **25.94** | **21.34** | 4.09 / 2.90 GiB |
| **7B** | SphereLUT `8D-MS-2.75b` (5.1 PTQ) | 2.8125 | 7.0277 | 73.97% | 185.09 | 156.39 | 22.62 | 19.02 | 4.48 / 3.28 GiB |
| 7B | `llama.cpp` `IQ2_XXS` (imatrix) | 2.39 | 10.0522 | — | 188.33 | 169.24 | 17.46 | 13.44 | — |
| 7B | `llama.cpp` `IQ2_XS` (imatrix) | 2.59 | 8.2807 | — | 171.27 | 155.24 | 16.21 | 12.76 | — |
| 7B | `llama.cpp` `Q2_K` (imatrix) | 3.17 | 7.3194 | — | 164.03 | 151.83 | 19.91 | 14.49 | — |
| 7B | `llama.cpp` `Q4_K_M` (imatrix) | 4.92 | 6.2270 | — | 111.65 | 108.54 | 13.50 | 11.26 | — |
| **3B** | **SphereLUT `8D-MS-128` QAT** | **2.0625** | **10.6559** | **63.43%** | **374.49** | **260.55** | **72.59** | **50.31** | 1.97 / 1.28 GiB |
| **3B** | SphereLUT `5x K(4)` (5.1 PTQ) [0-mul] | 2.5625 | 9.1741 | 67.30% | 349.83 | 248.16 | 57.73 | 42.79 | 2.14 / 1.44 GiB |
| 3B | `llama.cpp` `IQ2_XXS` (imatrix) | 2.46 | 15.7814 | — | 294.73 | 251.04 | 39.44 | 29.07 | — |
| 3B | `llama.cpp` `IQ2_XS` (imatrix) | 2.67 | 11.6999 | — | 256.95 | 243.81 | 40.12 | 28.02 | — |
| 3B | `llama.cpp` `Q2_K` / `Q4_K_M` | 3.30 / 5.00 | 9.10 / 7.34 | — | 258.5 / 227.3 | 246.4 / 207.3 | 45.6 / 30.9 | 29.8 / 24.0 | — |

---

## Quickstart

### 1. Download Prebuilt Binaries (Recommended) or Build from Source

Prebuilt **Windows x64** and **Linux x64** (`portable` and `avx512`, bundling `spherelut-cli`, `spherelut-bench`, and `spherelut_sm89_decode.cu` with SHA-256 digests) plus the compiled 9-page PDF preprint are attached directly to the [**`v2.1.0` GitHub Release**](https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0).

Or build from source (**Linux / macOS** CMake — portable C++20 scalar by default, or AVX-512 with `-DSPHERELUT_NATIVE=ON` / `-DSPHERELUT_AVX512=ON`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPHERELUT_NATIVE=ON
cmake --build build -j 4
./build/spherelut-cli --help
```

**Windows (MSVC 2022 BuildTools, AVX-512 + Zero-SDK Dynamic NVRTC `sm_89`):**

```powershell
pwsh -NoLogo -NoProfile -NonInteractive -File runtime\build_runtime.ps1
runtime\build\spherelut-cli.exe --compile-only
```

### 2. Run a Pre-Quantized `.slm` Checkpoint

Pre-quantized `.slm` binaries (five Stage 5.2 QAT `7B`/`3B` models + the `0.6977 GiB` distilled `0.5B 8x K(4)` draft) + `tokenizer.json` (`Apache-2.0`, derived from `Qwen/Qwen2.5-7B`, `3B`, & `0.5B`, SHA-256 checksummed in [`hf/SHA256SUMS.txt`](hf/SHA256SUMS.txt)) are published at [`jdendres93/SphereLUT-Qwen2.5`](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5).

```bash
# Zero-Python streaming text generation (built-in Qwen2.5 BPE tokenizer auto-discovers tokenizer.json):
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt "The Nordstrom-Robinson code K(4) decomposes into" --n-predict 128

# Interactive multi-turn ChatML REPL (persistent KV cache):
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --head-mode mips10 --chat

# Local loopback OpenAI-compatible HTTP server (GET /v1/models, POST /v1/chat/completions + SSE):
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --head-mode mips10 --serve --host 127.0.0.1 --port 8080

# Exact speculative + JSON-Schema / CRANE decoding (v2.0 SpecGrammarLUT):
./build/spherelut-cli --model qwen25_7b_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 \
  --crane --max-think-tokens 256 \
  --json-schema '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' \
  --prompt "Compute 12 + 5, then multiply by 3." --n-predict 320

# Compile and self-check a JSON-Schema Canonical-BPE Byte-DFA on CPU (zero GPU):
./build/spherelut-cli --tokenizer tokenizer.json --grammar-check \
  --json-schema '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'

# Exact token-ID JSON parity mode (backward compatible with v1.0.0):
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt-ids 151644,8948,198,2610 --n-predict 128

# Run the built-in benchmark suite (WMMA Tensor-Core prefill for BT >= 32 + Split-S kvhist20):
./build/spherelut-bench --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 \
  --contexts 128,1024,4096,16384 --tg 128 --pp 512 --repeats 5
```

> **CUDA GPU Architectures**: Dynamic NVRTC defaults to `sm_89` (Ada Lovelace) with zero CUDA Toolkit headers required (discovers `libcuda.so.1`/`nvcuda.dll` + Ollama/CUDA `libnvrtc.so`/`nvrtc64_130_0.dll`). Override the target architecture via `SPHERELUT_CUDA_ARCH=sm_86` (or `sm_90`, etc.) and NVRTC directory via `SPHERELUT_NVRTC_DIR`.

### 3. Verify Lean 4.36.0 Proofs & Unit/Parity Test Suite

```bash
# Kernel-check all 20 Lean 4.36.0 theorems + confirm all 4 negative controls fail:
cd lean && lake build
lake env lean -D warningAsError=true -D warn.sorry=true DualBentK4Proof.lean
lake env lean -D warningAsError=true -D warn.sorry=true RmsRescalingProof.lean
lake env lean -D warningAsError=true -D warn.sorry=true SpecGrammarProof.lean
! lake env lean neg/neg_false_kerdock_dim3.lean
! lake env lean neg/neg_false_mse_order.lean
! lake env lean neg/neg_false_ratio_mismatch_draft.lean
! lake env lean neg/neg_false_jump_across_branch.lean

# Run Python unit, QAT, streaming, grammar/spec, and standalone C++ runtime parity tests:
pytest -q
```

---

## What's New in v2.1.0 (`SpecGrammarLUT`) & v1.1.0

Full `v2.1.0` details and ablations live in [`docs/v2.1.0_release_notes.md`](docs/v2.1.0_release_notes.md) and [`results/v2/v200_quiescent_scorecard.md`](results/v2/v200_quiescent_scorecard.md).

### SphereLUT v2.1.0 Quiescent Triple-Gate Summary (`Qwen2.5-7B 5x K(4)`, Exact `fp16` `lm_head`, 5 Repeats)

| Benchmark / Gate | Baseline | SphereLUT v2 (`SpeculativePairEngine`, `K=2`) | Gain / Verdict |
| :--- | ---: | ---: | :--- |
| **Gate 1 — Free-Text (32p)** vs `v1.1` (`--no-sparse-lm-head`) | `157.53 tok/s` | **`236.82 tok/s`** | **`1.503×`** `[1.436, 1.572]`, `p=0.00020`, `0` mismatches |
| **Gate 1 — Structured JSON+CRANE Fused `F+D` (32p)** vs `v1.1` | `141.37 tok/s` | **`256.20 tok/s`** | **`1.812×`** `[1.769, 1.863]`, `p=0.00020`, `0` mismatches |
| **Gate 1 — Structured JSON-Only (16p)** vs `v1.1` | `135.89 tok/s` | **`260.83 tok/s`** | **`1.919×`** `[1.827, 2.036]`, `p=0.00020`, `0` mismatches |
| **Gate 2 — JSON-Schema vs `llama.cpp`** (`IQ2_XS` / `Q2_K` / `Q4_K_M`) | `83.48` / `75.52` / `71.63 tok/s` | **`260.83 tok/s`** (`3.85 GiB` VRAM) | **`3.12×` / `3.45×` / `3.64×`** (`100.0%` valid JSON) |
| **Gate 3 — 50-Schema Live Compliance & Canonical BPE** | — | **`50/50` (`100.0%`)** | **`0`** non-canonical BPE emissions |
| **Gate 4 — Locked CRANE (`N=64`, `max_think=256`)** | `4/64` (`6.25%`) strict JSON | **`62/64` (`96.88%`)** CRANE | **`+90.62 pp`** `[82.81, 96.88]`, `p=0.00020` |
| **Live GPU `MicroOre v2` Z3 `--serve` Harness** | — | **`4/4` `TRUSTED`** | `2/2` HTTP `400` fail-closed, `4/4` Z3 controls, `kv_isolation` |

- **Honest KG0 Falsification → `SpeculativePairEngine` (`v2.1.0`):** Zero-shot and post-Matryoshka-QAT (`d=3, L=21`) self-speculation peaked at `alpha_acc = 0.2400` / `0.720×` (`SELF_SPEC_FALSIFIED`; [`results/v2/kg0_prefix_acceptance.json`](results/v2/kg0_prefix_acceptance.json), [`results/v2/kg0_post_qat.json`](results/v2/kg0_post_qat.json)). Pivoting to a distilled `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft (`results/v2/draft_0p5b_k4_8st_report.json`) unlocked `alpha_acc = 0.7148`, `r_hat = 0.1611`, `b_hat = 1.2467`, and `0` greedy mismatches in `3.85 GiB` combined VRAM.
- **Canonical-BPE Byte-DFA + Jump-Forward + CRANE (`v2.1.0`):** `runtime/grammar_engine.hpp` + `runtime/spec_decoder.hpp` enforce exact Canonical-BPE masking, instant `out_degree >= 65` `wide_greedy_hint` string acceleration, deterministic `|M(s)| == 1` Jump-Forward Fused `F+D` verification, sparse active-row BF16 `lm_head`, and CRANE `<think>...</think>` phased reasoning across CLI and OpenAI `--serve`.
- **Fused `sm_89` Tensor-Core WMMA Prefill, Split-S `kvhist20`, Built-In BPE/HTTP & SHA-NI (`v1.1.0`):** `4.09×–5.74×` faster `pp512` (`2,127–2,315 tok/s` on 7B, `3,259 tok/s` on 3B, zero cuBLAS), 16-split online-softmax `kvhist20` FlashDecoding (`45.2–58.5 tok/s` at 16K with `7.51×` KV compression), zero-dep Qwen2.5 BPE (`203/203` exact match), ChatML REPL, loopback OpenAI HTTP/SSE server, and x86 SHA-NI (`2.0×–4.1×` faster verified `.slm` startup). Full 5-checkpoint table in [`docs/v1.1.0_release_notes.md`](docs/v1.1.0_release_notes.md) and [`results/stage5/runtime/v110_quiescent_summary.md`](results/stage5/runtime/v110_quiescent_summary.md).
- **Remaining Trade-Offs:**
  1. **Multi-Thousand-Token Prefill vs cuBLAS:** Zero-SDK NVRTC WMMA cuts `pp512` to `157–241 ms`, while double-buffered cuBLAS FP16 GEMM (`llama.cpp` `5.4–7.3k tok/s`) still leads on very long prompts.
  2. **`.slm` v1 Disk Footprint vs Active Memory:** `.slm` v1 retains BF16 `embed_tokens` + `lm_head` (`2.04 GiB` on 7B) alongside the `1.19–1.95 GiB` packed body (`3.29–4.05 GiB` on disk). With `--head-mode mips10`, CPU touches only the `70.4 MiB` index + top-512 rows (`2.14–2.90 GiB` active 7B RAM, `0.785 GiB` on 3B with `kvhist20`).
  3. **Base Checkpoints (Wave 2 `-Instruct` Planned):** All 6 HuggingFace `.slm` files (five `7B`/`3B` QAT + the `0.5B 8x K(4)` distilled draft) target base `Qwen2.5` models for apples-to-apples WT2 benchmarking; `-Instruct` QAT checkpoints remain queued for a future wave.

---

## Repository Layout

| Directory | Contents | License |
|---|---|---|
| [`runtime/`](runtime/) | Zero-Python C++20 engine (`slm_format.hpp` + SHA-NI, AVX-512 + scalar CPU, dynamic NVRTC `sm_89` CUDA + WMMA + Split-S `kvhist20` + batch-4/8-stage verify, `grammar_engine.hpp`, `spec_decoder.hpp`, `bpe_tokenizer.hpp`, `sampler.hpp`, `http_server.hpp`, CLI/bench) | `MIT OR Apache-2.0` |
| [`lean/`](lean/) | 20 `Init/Std`-only Lean 4.36.0 theorems (`DualBentK4Proof.lean`, `RmsRescalingProof.lean`, `SpecGrammarProof.lean`) + 4 negative controls in `lean/neg/` | `MIT OR Apache-2.0` |
| [`src/lattice_llm/`](src/lattice_llm/) | Codebooks (`K4` up to 8 stages), Paley/Cayley rotations, Block-LDLQ, Sparse-Logit Group STE QAT, `OptLR32` MIPS, `kvhist20` | `MIT OR Apache-2.0` |
| [`scripts/`](scripts/) | Stage 0–6 pipelines, `.slm` exporter, 0.5B draft distillation, KG0/Branch 1C/Triple-Gate sweeps, `MicroOre v2` Z3 `--serve` harness, 128-token parity harness, HF upload helper | `MIT OR Apache-2.0` |
| [`tests/`](tests/) | Unit, math, QAT, streaming, Canonical-BPE grammar/speculative/CRANE CPU+CUDA, BPE/HTTP server, and bare-env runtime parity tests (`pytest`) | `MIT OR Apache-2.0` |
| [`cpu/`](cpu/), [`cuda/`](cuda/) | Stage 4 bare-metal Zen 5 AVX-512 and Cold-L2 `sm_89` silicon microbenchmarks | `MIT OR Apache-2.0` |
| [`results/`](results/) | Trained spherical codebooks (`codebooks_trained/`, `codebooks_base/`), raw Stage 0–5 scorecards, and `results/v2/` KG0/Branch 1C/Triple-Gate/`MicroOre v2` JSON logs | `CC0-1.0` |
| [`paper/`](paper/) | arXiv-ready LaTeX preprint source (`paper/main.tex`) | `CC-BY-4.0` |
| [`hf/`](hf/) | Apache-2.0 HuggingFace model card and SHA-256 manifest for the 6 `.slm` binaries (5 Stage 5.2 QAT + 0.5B distilled `8x K(4)` draft) | `Apache-2.0` |

## Related Repositories

- [`inSeas0n/lattice-simd`](https://github.com/inSeas0n/lattice-simd) — Bare-metal exact-integer Nested Voronoi (`E8`, `BW16`, `Leech24`), GFNI/`lop3` superoptimization, and the companion Stage 4 microbenchmarks & Stage 2 PTQ falsification audit.
- [`inSeas0n/Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) — Spherical vector search & `SphereScan` Kerdock `K(4)` antipodal codebooks.
- Interactive Explorer & Benchmarks: [jordanendres.com/spherelut](https://jordanendres.com/spherelut)

## Licensing, Citation & AI Disclosure

- **Hybrid Licensing**: Code, runtime, tests, and Lean 4 proofs are dual-licensed under [`LICENSE-MIT`](LICENSE-MIT) or [`LICENSE-APACHE`](LICENSE-APACHE). Trained codebooks and benchmark datasets in `results/` are dedicated under [`LICENSE-DATA-CC0`](LICENSE-DATA-CC0) (`CC0-1.0`). The technical manuscript in `paper/` is licensed under [`LICENSE-PAPER-CCBY4`](LICENSE-PAPER-CCBY4) (`CC-BY-4.0`). Derived Qwen2.5 `.slm` checkpoints on HuggingFace carry `Apache-2.0`.
- **Citation**: Archived on Zenodo (`v2.1.0` DOI [`10.5281/zenodo.25228920`](https://doi.org/10.5281/zenodo.25228920); Concept DOI [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960); prior `v1.1.0` DOI [`10.5281/zenodo.25181077`](https://doi.org/10.5281/zenodo.25181077), `v1.0.0` DOI [`10.5281/zenodo.25168961`](https://doi.org/10.5281/zenodo.25168961)). See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json).
- **AI Assistance Disclosure**: Gemini 4 Neon xHigh assisted with implementation scaffolding, kernel engineering, Lean 4 proof structuring, and manuscript drafting. All mathematical derivations, Lean 4.36.0 kernel proofs, parity verifications, and empirical benchmarks remain human-verified by Jordan D. Endres.
- **Affiliation Disclaimer**: This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
