# SphereLUT & SpecGrammarLUT (`v2.0.0`) Benchmarks, Ablations & Trade-Offs

Companion benchmark reference to [`../README.md`](../README.md). Release-specific deep dives live in [`v2.0.0_release_notes.md`](v2.0.0_release_notes.md) and [`v1.1.0_release_notes.md`](v1.1.0_release_notes.md); raw JSON logs live in [`../results/stage5/runtime/`](../results/stage5/runtime/) and [`../results/v2/`](../results/v2/).

## Stage 5.3 Quiescent Head-to-Head Benchmarks (`Qwen/Qwen2.5-7B` & `3B`)

All measurements are quiescent medians of 5 repeats (`--tg 128 --pp 512`) on RTX 4070 Ti SUPER (`504 GB/s`) and Ryzen 7 9800X3D (8T) against `llama.cpp` `b12987` (`ef708d40d`) on the **exact same base checkpoints** (never `-Instruct`). Full tables live in [`../results/stage5/stage5_3_runtime_scorecard.md`](../results/stage5/stage5_3_runtime_scorecard.md).

| Model | Runtime / Config | Body `bpd`/`bpw` | WT2 Half (`c=2048`) | ZS Avg | GPU `S=0` | GPU `S=4096` | CPU 8T `S=0` | CPU 8T `S=4096` | 16K VRAM / Active RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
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

## SphereLUT v2.0.0 (`SpecGrammarLUT`) Quiescent Triple-Gate Summary

Measured on `Qwen2.5-7B 5x K(4)` (exact `fp16` `lm_head`, 5 repeats) paired with the distilled `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft (`3.85 GiB` combined VRAM); full report in [`../results/v2/v200_quiescent_scorecard.md`](../results/v2/v200_quiescent_scorecard.md).

| Benchmark / Gate | Baseline | SphereLUT v2 (`SpeculativePairEngine`, `K=2`) | Gain / Verdict |
| :--- | ---: | ---: | :--- |
| **Gate 1 — Free-Text (32p)** vs `v1.1` (`--no-sparse-lm-head`) | `157.53 tok/s` | **`236.82 tok/s`** | **`1.503×`** `[1.436, 1.572]`, `p=0.00020`, `0` mismatches |
| **Gate 1 — Structured JSON+CRANE Fused `F+D` (32p)** vs `v1.1` | `141.37 tok/s` | **`256.20 tok/s`** | **`1.812×`** `[1.769, 1.863]`, `p=0.00020`, `0` mismatches |
| **Gate 1 — Structured JSON-Only (16p)** vs `v1.1` | `135.89 tok/s` | **`260.83 tok/s`** | **`1.919×`** `[1.827, 2.036]`, `p=0.00020`, `0` mismatches |
| **Gate 2 — JSON-Schema vs `llama.cpp`** (`IQ2_XS` / `Q2_K` / `Q4_K_M`) | `83.48` / `75.52` / `71.63 tok/s` | **`260.83 tok/s`** (`3.85 GiB` VRAM) | **`3.12×` / `3.45×` / `3.64×`** (`100.0%` valid JSON) |
| **Gate 3 — 50-Schema Live Compliance & Canonical BPE** | — | **`50/50` (`100.0%`)** | **`0`** non-canonical BPE emissions |
| **Gate 4 — Locked CRANE (`N=64`, `max_think=256`)** | `4/64` (`6.25%`) strict JSON | **`62/64` (`96.88%`)** CRANE | **`+90.62 pp`** `[82.81, 96.88]`, `p=0.00020` |
| **Live GPU `MicroOre v2` Z3 `--serve` Harness** | — | **`4/4` `TRUSTED`** | `2/2` HTTP `400` fail-closed, `4/4` Z3 controls, `kv_isolation` |

## Detailed Engineering & Falsification Notes

- **Stage 2 PTQ Kill → Stage 5 QAT Breakthrough:** In Stages 0–2, a strict falsification sweep across `Qwen2.5-1.5B`, `Qwen2.5-3B`, and `SmolLM2-1.7B` (`91` configs) explicitly killed symmetric sub-2-bit W+A and naive RTN PTQ (`GO=0`, `PIVOT=9`, `KILL=82`). Guided by our Lean-proved double-quantized NSR excess, RMS-matched variance conservation, and asymmetric KKT rate-dominance theorems, pivoting to Paley-I Kronecker–Hadamard + Hessian-Cayley rotations, Group-FP8 Block-LDLQ, and LDLQ-Anchored Sparse-Logit Group STE QAT (`4.19M` zero-leakage tokens, `0` 32-token holdout overlaps) unlocked Pareto dominance at `1.56–2.56 bpd`.
- **16/16 Exact Autoregressive Parity:** Across all `16` real-checkpoint 128-token runs (`7` CUDA `sm_89` + `9` CPU AVX-512 `fp32` / `VPERMI2W i16` on `Qwen2.5-3B` & `7B`), `spherelut-cli` achieves **`128/128 = 100.0%` exact greedy token-for-token identity** vs live FP32 PyTorch (`cosine = 1.00000000` on all 7 CUDA runs; `>= 0.99999998` across all 9 CPU runs), `16/16` exact greedy match on `OptLR32 1.0b` MIPS `lm_head`, and **100% 1-byte SHA-256 tamper rejection** (`rc=1`).
- **RTX 4070 Ti SUPER (`504 GB/s`) & Zen 5 AVX-512 Decode Highlights:** `7B 3x K(4)` reaches `304.87 tok/s` (`S=0`) / `232.61 tok/s` (`S=4096`) / `139.16 tok/s` (`S=16384`); `7B 4x K(4)` beats `IQ2_XS` by `+45.5%` speed & better PPL (`2.23×` `Q4_K_M`); `7B 8D-MS-128` reaches `174.69 tok/s` even with full BF16 `lm_head` (`96.6%` end-to-end DRAM saturation); `7B 5x K(4)` beats `Q2_K` by `+31.2%` speed and `-0.0869` PPL with `19%` fewer body bits. On Ryzen 7 9800X3D (8T AVX-512 `VPERMI2W`), `7B` spans `25.94–39.72 tok/s` (`1.57×–2.94×` `llama.cpp`) and `3B 8D-MS-128` hits `72.59 tok/s` (`S=0`) / `50.31 tok/s` (`S=4096`) in `0.785 GiB` active RAM with `kvhist20`.
- **Honest KG0 Falsification → `SpeculativePairEngine` (`v2.0.0`):** Zero-shot and post-Matryoshka-QAT (`d=3, L=21`) self-speculation peaked at `alpha_acc = 0.2400` / `0.720×` (`SELF_SPEC_FALSIFIED`; [`../results/v2/kg0_prefix_acceptance.json`](../results/v2/kg0_prefix_acceptance.json), [`../results/v2/kg0_post_qat.json`](../results/v2/kg0_post_qat.json)). Pivoting to the distilled `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft ([`../results/v2/draft_0p5b_k4_8st_report.json`](../results/v2/draft_0p5b_k4_8st_report.json)) unlocked `alpha_acc = 0.7148`, `r_hat = 0.1611`, `b_hat = 1.2467`, and `0` greedy mismatches in `3.85 GiB` combined VRAM.
- **Canonical-BPE Byte-DFA + Jump-Forward + CRANE (`v2.0.0`):** `runtime/grammar_engine.hpp` + `runtime/spec_decoder.hpp` enforce exact Canonical-BPE masking, instant `out_degree >= 65` `wide_greedy_hint` string acceleration, deterministic `|M(s)| == 1` Jump-Forward Fused `F+D` verification, sparse active-row BF16 `lm_head`, and CRANE `<think>...</think>` phased reasoning across CLI and OpenAI `--serve`.
- **Fused `sm_89` Tensor-Core WMMA Prefill, Split-S `kvhist20`, Built-In BPE/HTTP & SHA-NI (`v1.1.0`):** `4.09×–5.74×` faster `pp512` (`2,127–2,315 tok/s` on 7B, `3,259 tok/s` on 3B, zero cuBLAS), 16-split online-softmax `kvhist20` FlashDecoding (`45.2–58.5 tok/s` at 16K with `7.51×` KV compression), zero-dep Qwen2.5 BPE (`203/203` exact match), ChatML REPL, loopback OpenAI HTTP/SSE server, and x86 SHA-NI (`2.0×–4.1×` faster verified `.slm` startup). Full 5-checkpoint table in [`v1.1.0_release_notes.md`](v1.1.0_release_notes.md) and [`../results/stage5/runtime/v110_quiescent_summary.md`](../results/stage5/runtime/v110_quiescent_summary.md).

## Remaining Trade-Offs

1. **Multi-Thousand-Token Prefill vs cuBLAS:** Zero-SDK NVRTC WMMA cuts `pp512` to `157–241 ms`, while double-buffered cuBLAS FP16 GEMM (`llama.cpp` `5.4–7.3k tok/s`) still leads on very long prompts.
2. **`.slm` v1 Disk Footprint vs Active Memory:** `.slm` v1 retains BF16 `embed_tokens` + `lm_head` (`2.04 GiB` on 7B) alongside the `1.19–1.95 GiB` packed body (`3.29–4.05 GiB` on disk). With `--head-mode mips10`, CPU touches only the `70.4 MiB` index + top-512 rows (`2.14–2.90 GiB` active 7B RAM, `0.785 GiB` on 3B with `kvhist20`).
3. **Base Checkpoints (Wave 2 `-Instruct` Planned):** All 6 HuggingFace `.slm` files (five `7B`/`3B` QAT + the `0.5B 8x K(4)` distilled draft) target base `Qwen2.5` models for apples-to-apples WT2 benchmarking; `-Instruct` QAT checkpoints remain queued for a future wave.
