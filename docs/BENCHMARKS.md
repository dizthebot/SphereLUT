# SphereLUT & SpecGrammarLUT (`v2.2.0`) Benchmarks, Ablations & Trade-Offs

Companion benchmark reference to [`../README.md`](../README.md). Release-specific deep dives live in [`v2.2.0_release_notes.md`](v2.2.0_release_notes.md), [`v2.1.0_release_notes.md`](v2.1.0_release_notes.md), [`v2.0.0_release_notes.md`](v2.0.0_release_notes.md), and [`v1.1.0_release_notes.md`](v1.1.0_release_notes.md); raw JSON logs live in [`../results/v2_2/`](../results/v2_2/), [`../results/v2_1/`](../results/v2_1/), [`../results/v2/`](../results/v2/), and [`../results/stage5/runtime/`](../results/stage5/runtime/).

## SphereLUT v2.2.0 (`Qwen/Qwen3-14B` `5x K(4)` + `0.6B` Draft) Canonical 5-Engine Scorecard

Full machine-readable telemetry lives in [`../results/v2_2/v220_qwen3_scorecard.json`](../results/v2_2/v220_qwen3_scorecard.json), [`../results/v2_2/v220_quiescent_sweep.json`](../results/v2_2/v220_quiescent_sweep.json), [`../results/v2_2/v220_kvhist20_32k_gate.json`](../results/v2_2/v220_kvhist20_32k_gate.json), and [`../results/v2_2/microore_v2_qwen3_report.json`](../results/v2_2/microore_v2_qwen3_report.json). All 5 engines ran identical native Qwen3 ChatML prompts at `T = 0`, `FP16-KV` (`enable_thinking=false` on GSM8K/IFEval/Tools/JSON-50; `enable_thinking=true` on CRANE-64 & MATH-500 `max_tokens=4096`, strict visible-answer-only grading). `bf16_ref` (`3/3` exact prefix match vs PyTorch BF16) ran all full Thinking-OFF suites + CRANE-64 + deterministic level-stratified `N=100` (`20/level` L1..L5) `MATH-500`.

### 1. Canonical 5-Engine, 6-Suite `Qwen3-14B` Accuracy

| Engine | GSM8K (`1,319`, off) | IFEval Prompt (`541`, off) | Tool-Calling Sch / Exact (`64`) | JSON-50 (`50`) | CRANE-64 (`64`, on) | MATH-500 (`500`, on, `4096`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 `Qwen3-14B` (Lossless Ref)** | `1251/1319` (`94.84%`) | `459/541` (`84.84%`) | `59/64` (`92.2%`) / `59/64` (`92.2%`) | `50/50` (`100%`) | `23.4% → 43.8%` (`+20.3 pp`) | `71/100` (`71.00%`) [non-trunc `95.95%`] |
| **SphereLUT v2.2 (`5x K(4)` + `0.6B`)** | **`1203/1319` (`91.21%`)** | **`443/541` (`81.89%`)** | **`64/64` (`100%`) / `60/64` (`93.75%`)** | **`50/50` (`100%`)** | **`1.6% → 78.1%` (`+76.6 pp`)** | **`53.00%` [non-trunc `96.72%`] / 3072-JF `75.00%`** |
| `llama.cpp IQ2_XS` (`4.37 GiB`) | `1185/1319` (`89.84%`) | `432/541` (`79.85%`) | `59/64` (`92.2%`) / `58/64` (`90.6%`) | `50/50` (`100%`) | `3.1% → 76.6%` (`+73.4 pp`) | `56.40%` [non-trunc `97.32%`] |
| `llama.cpp Q2_K` (`5.36 GiB`) | `1222/1319` (`92.65%`) | `452/541` (`83.55%`) | `59/64` (`92.2%`) / `59/64` (`92.2%`) | `50/50` (`100%`) | `9.4% → 39.1%` (`+29.7 pp`) | `59.80%` [non-trunc `96.42%`] |
| `llama.cpp Q4_K_M` (`8.38 GiB`) | `1248/1319` (`94.62%`) | `457/541` (`84.47%`) | `59/64` (`92.2%`) / `59/64` (`92.2%`) | `50/50` (`100%`) | `21.9% → 34.4%` (`+12.5 pp`) | `63.60%` [non-trunc `97.25%`] |

### 2. Quiescent `B = 1` 5-Repeat `Qwen3-14B` Speedups, `kvhist20` 32K Gate & Footprint

Measured in a fresh zero-PyTorch process (`free = 14,418 MiB`, `util = 3%`, `13.2 W`, `Ollama = 0`, 5 repeats, `n_boot = 5,000` paired cluster bootstrap CIs; `0` greedy mismatches across all 96 prompts):

| Workload (`Qwen3-14B`, `B = 1`) | Target-Only (`k=0`) | **SphereLUT v2.2 Pair (`k=2, mips10`)** | vs. Target | `llama.cpp` (`IQ2_XS` / `Q2_K` / `Q4_K_M` / `BF16`) | Speedup vs. `llama.cpp` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Free ChatML (`32p`)** | `77.01 tok/s` | **`123.48 tok/s`** (`α=54.6%`) | **`1.60×`** | `108.07` / `94.88` / `66.69` / `2.89 tok/s` | **`1.14×` / `1.30×` / `1.85×` / `42.8×`** (`p=0.0002`) |
| **JSON + CRANE (`32p`)** | `86.73 tok/s` | **`149.89 tok/s`** (`α=74.7%`) | **`1.73×`** | `105.84` / `93.23` / `65.83` / `2.31 tok/s` | **`1.58×` / `1.98×` / `2.81×` / `79.6×`** (`p=0.0002`) |
| **Tool-Calling (`32p`)** | `172.38 tok/s` | **`231.60 tok/s`** (**`α=100.0%`**) | **`1.34×`** | `106.65` / `94.86` / `66.54` / `2.90 tok/s` | **`2.68×` / `3.02×` / `4.30×` / `98.8×`** (`p=0.0002`) |
| **4-Turn `--prefix-cache` TTFT** | `10,789.4 ms` (OFF) | **`372.7 ms` (ON)** | **`28.95×`** | `2,771` reused tokens (`0 B` extra VRAM) | `28.95×` TTFT reduction |

- **Transparent Footprint:** `Qwen3-14B 5x K(4)` uses `2.5625 bpd` packed body (`3.94 GiB`) + GPU-resident BF16 `lm_head` (`1.45 GiB`) = **`5.39 GiB` GPU weights**, **`6.26 GiB` active VRAM** standalone / **`7.30 GiB`** with `0.6B` draft (`4K FP16-KV`), and **`6.84 GiB` disk** (`embed_tokens` stays host-only at `0 GiB` GPU VRAM).
- **Controlled `Qwen3-0.6B` Draft Ablation:** Pure `8x K(4)` PTQ (`qwen3_0p6b_k4_8st_4.06b.slm`) beat off-policy hybrid-corpus distillation (`qwen3_0p6b_k4_8st_4.06b_distill14b.slm`) on every benchmark suite against locked `Qwen3-14B QAT` (`KG0: 145.83 vs 142.81 tok/s, α=73.1% vs 69.4%`; `GSM8K-6: α=80.3% vs 78.1%`; `MATH-500-6: α=72.4% vs 72.2%`; `0` mismatches) because Alibaba already strong-to-weak on-policy distilled `Qwen3-0.6B` on ChatML/`<think>`/tool trajectories.
- **`kvhist20` 32K Long-Context Gate:** Cuts 32K active VRAM by **`4.320 GiB`** (`10.650 → 6.330 GiB`) and lifts 32K decode **`+26.6%`** (`41.0 → 51.9 tok/s`), with verified CUDA/CPU `kvhist20` parity (`cos = 0.9917`), while 2.0-bit KV across 40 layers degrades reasoning (`WT2 cos = 0.874`, `KL = 0.946`, `GSM8K-100: 94% → 50%`). `--kv-mode fp16` remains default.

## SphereLUT v2.1.0 (`Qwen2.5-7B-Instruct` + Agentic Runtime) Canonical 5-Engine Scorecard

Full machine-readable telemetry lives in [`../results/v2_1/v210_instruct_scorecard.json`](../results/v2_1/v210_instruct_scorecard.json), [`../results/v2_1/v210_quiescent_sweep.json`](../results/v2_1/v210_quiescent_sweep.json), and [`../results/v2_1/microore_v21_serve_report.json`](../results/v2_1/microore_v21_serve_report.json). All 5 engines evaluate identical `Qwen2.5-7B-Instruct` ChatML prompts at `T = 0` (`GSM8K` `max_tokens=512`, `IFEval` `1024`, `Tool-Calling` `256`, `CRANE` `320`, `50-Schema` `128`), with batched accuracy strictly separated from `B = 1` quiescent 5-repeat speed sweeps.

### 1. Canonical 5-Engine Instruct & Agent Accuracy

| Engine | GSM8K (`1,319`) | IFEval Prompt Strict (`541`) | Tool-Calling Schema (`64`) | Tool-Calling Exact (`64`) | CRANE Recovery (`64`) | 50-Schema JSON (`50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 `Qwen2.5-7B-Instruct` (Ref)** | `1202/1319` (`91.13%`) | `393/541` (`72.64%`) | `62/64` (`96.88%`) | `59/64` (`92.19%`) | `6.2% → 100.0%` (`+93.75 pp`) | `39/50` (`78.00%`) |
| **SphereLUT v2.1 (`5x K(4)`, 2.56 bpd, 0-mul)** | **`1107/1319` (`83.93%`)** | **`352/541` (`65.06%`)** | **`64/64` (`100.00%`)** | **`60/64` (`93.75%`)** | **`0.0% → 96.9%` (`+96.88 pp`)** | **`50/50` (`100.00%`)** |
| `llama.cpp i1-IQ2_XS` (`2.30 GiB`) | `1010/1319` (`76.57%`) | `346/541` (`63.96%`) | `59/64` (`92.19%`) | `52/64` (`81.25%`) | `3.1% → 71.9%` (`+68.75 pp`) | `50/50` (`100.00%`) |
| `llama.cpp i1-Q2_K` (`2.81 GiB`) | `1141/1319` (`86.50%`) | `380/541` (`70.24%`) | `59/64` (`92.19%`) | `58/64` (`90.62%`) | `1.6% → 100.0%` (`+98.44 pp`) | `50/50` (`100.00%`) |
| `llama.cpp i1-Q4_K_M` (`4.36 GiB`) | `1197/1319` (`90.75%`) | `396/541` (`73.20%`) | `58/64` (`90.62%`) | `54/64` (`84.38%`) | `14.1% → 100.0%` (`+85.94 pp`) | `50/50` (`100.00%`) |

- **Tool-Calling Exact Family Breakdown (`N = 64`):** SphereLUT v2.1 achieves **`64/64` (`100.00%`)** schema validity with **`0` non-canonical BPE emissions** and **`60/64` (`93.75%`)** exact argument/abstention accuracy — beating exact unquantized BF16 (`59/64 = 92.19%`) and every `llama.cpp` quant (`81.25%–90.62%`): `single_required` `15/16` (`93.75%`), `multi_auto` `14/16` (`87.50%`), `parallel_multiturn` `15/16` (`93.75%`), and `no_tool_abstention` **`16/16` (`100.00%`)** (vs. BF16 `14/16`, `IQ2_XS` `10/16`, `Q4_K_M` `9/16`, because the 7-phase `ToolForbidFree` grammar structurally eliminates `<tool_call>` leaks under `tool_choice: "none"`).
- **Instruct Perplexity & Zero-Shot (`results/v2_1/qwen25_7b_instruct_k4_5st_report.json`):** Stage 5.2 QAT on `Qwen/Qwen2.5-7B-Instruct` (`2.36M` zero-leakage hybrid tokens, `0` 32-token holdout overlaps, `0.0` codebook drift and Layer-0 parity) brings `5x K(4)` (`2.5625 bpd`, `4.05 GiB`) from PTQ `WT2 Half = 7.8948` / `ZS Avg = 69.94%` to **`WT2 Half = 7.6748` / `ZS Avg = 70.93%`** (BF16 ref `6.5831` / `73.14%`). The distilled `0.6977 GiB` `Qwen2.5-0.5B-Instruct 8x K(4)` draft achieves `WT2 Half = 15.1581`, `69.33%` top-1 teacher agreement, and `0.0` layer parity.
- **IFEval Instruction Strict (`834` instructions):** SphereLUT v2.1 `611/834` (`73.26%`) vs. `IQ2_XS` `607/834` (`72.78%`) and BF16 `663/834` (`79.50%`).

### 2. Quiescent `B = 1` 5-Repeat Speedups & `--prefix-cache` TTFT (RTX 4070 Ti SUPER)

Measured quiescently (`SM_eff = 0.134%`, `15,193 MiB` free VRAM, `Ollama size_vram = 0`, 5 repeats, `n_boot = 5,000` paired cluster bootstrap CIs). SphereLUT v2.1 pairs `7B-Instruct 5x K(4)` (exact `fp16` target `lm_head`) with the distilled `0.5B-Instruct 8x K(4)` draft (`--draft-k 2`, `<= 4.50 GiB` combined VRAM); `llama.cpp b12987` rows report standalone single-model GGUFs (`-ngl 99 -fa on -np 1 --no-cache-prompt --jinja`, without `--model-draft`).

| Workload | Plain 7B-Instruct (`--no-jf --no-sparse`) | JF-Only 7B (`--draft-k 0`) | **Spec v2.1 Pair (`K=2`)** | **Full Gain vs. Plain** | Marginal Spec vs. JF | `llama.cpp` (`IQ2_XS` / `Q2_K` / `Q4_K_M`) | 95% CI (Full) & Mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Free ChatML (`32p`)** | `143.65 tok/s` | `143.39 tok/s` | **`213.22 tok/s`** | **`1.484×`** | `1.487×` | `192.90` / `176.60` / `126.05` | `[1.437, 1.534]`, `p=0.0002`, **`0` mm** |
| **JSON + CRANE (`32p`)** | `155.15 tok/s` | `161.49 tok/s` | **`248.98 tok/s`** | **`1.605×`** | `1.542×` | `163.51` / `134.51` / `116.04` | `[1.581, 1.631]`, `p=0.0002`, **`0` mm** |
| **Tool-Calling (`32p`)** | `150.12 tok/s` | `326.90 tok/s` | **`384.71 tok/s`** | **`2.562×`** | `1.177×` | `187.51` / `176.24` / `123.00` | `[2.471, 2.695]`, `p=0.0002`, **`0` mm** |
| **4-Turn `--prefix-cache` TTFT** | `1,907.8 ms` (OFF) | — | **`66.3 ms` (ON)** | **`28.78×`** | — | `2,771` reused tok (`0 B` extra VRAM) | `[28.63, 28.93]`, `p=0.0002` |

- **JSON-Only vs. CRANE Wall-Time Breakdown:** Inside the 32-prompt `json_crane` workload, the 16 strict JSON-Schema prompts speed up **`1.726×`** (`1,233.0 ms → 714.6 ms`) while the 16 multi-step CRANE reasoning prompts speed up **`1.592×`** (`10,523.1 ms → 6,611.4 ms`) and account for **`89.5%`** of total wall time because `Qwen2.5-7B-Instruct` produces long unconstrained `<think>` chains (lifting CRANE accuracy to `96.9%`).
- **Live GPU `MicroOre v2` Z3 + v2.1 Agentic Harness (`results/v2_1/microore_v21_serve_report.json`):** **`4/4` live `TRUSTED`**, `2/2` HTTP `400` fail-closed schema rejections (`$ref` + DFA explosion), `4/4` Z3 anti-vacuity controls, `kv_isolation_bit_exact: true`, and **`9/9` v2.1 agentic gates** (HTTP `400` bad tool schema + `tools`+`response_format` conflict, live `required`/`auto`/`none` zero-leak, multi-turn `role:"tool"`, `stop` truncation, and partial-LCP `--prefix-cache` stale-tail bit-exactness across `190` reused tokens).
- **CUDA `sm_89` Statistical Parity (`tests/test_v21_agentic_cuda.py`):** `4/4` passed — combined VRAM ceiling (`<= 4.50 GiB`), `0` greedy mismatches across all agentic modes, partial-LCP stale-tail isolation, and `T = 0.7` stochastic rejection-sampling parity (`2,000`-draw enum + `400`-draw dynamic `auto` `<tool_call>`, `p > 0.05`, `TV < 0.03`, plus failing `--debug-ratio-mismatch` negative control `p < 1e-4`).

## Stage 5.3 Quiescent Head-to-Head Benchmarks (`Qwen/Qwen2.5-7B` & `3B` Base)

All measurements are quiescent medians of 5 repeats (`--tg 128 --pp 512`) on RTX 4070 Ti SUPER (`504 GB/s`) and Ryzen 7 9800X3D (8T) against `llama.cpp` `b12987` (`ef708d40d`) on the **exact same base checkpoints**. Full tables live in [`../results/stage5/stage5_3_runtime_scorecard.md`](../results/stage5/stage5_3_runtime_scorecard.md).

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

## SphereLUT v2.0.0 (`SpecGrammarLUT`) Base Quiescent Triple-Gate Summary

Measured on base `Qwen2.5-7B 5x K(4)` (exact `fp16` `lm_head`, 5 repeats) paired with the distilled `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft (`3.85 GiB` combined VRAM); full report in [`../results/v2/v200_quiescent_scorecard.md`](../results/v2/v200_quiescent_scorecard.md).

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
- **Honest KG0 Falsification → `SpeculativePairEngine` (`v2.0.0`):** Zero-shot and post-Matryoshka-QAT (`d=3, L=21`) self-speculation peaked at `alpha_acc = 0.2400` / `0.720×` (`SELF_SPEC_FALSIFIED`; [`../results/v2/kg0_prefix_acceptance.json`](../results/v2/kg0_prefix_acceptance.json), [`../results/v2/kg0_post_qat.json`](../results/v2/kg0_post_qat.json)). Pivoting to the distilled `0.6977 GiB` `Qwen2.5-0.5B 8x K(4)` `.slm` v1 draft ([`../results/v2/draft_0p5b_k4_8st_report.json`](../results/v2/draft_0p5b_k4_8st_report.json)) unlocked `alpha_acc = 0.7148`, `r_hat = 0.1611`, `b_hat = 1.2467`, and `0` greedy mismatches in `3.85 GiB` combined VRAM.
- **Fused `sm_89` Tensor-Core WMMA Prefill, Split-S `kvhist20`, Built-In BPE/HTTP & SHA-NI (`v1.1.0`):** `4.09×–5.74×` faster `pp512` (`2,127–2,315 tok/s` on 7B, `3,259 tok/s` on 3B, zero cuBLAS), 16-split online-softmax `kvhist20` FlashDecoding (`45.2–58.5 tok/s` at 16K with `7.51×` KV compression), zero-dep Qwen2.5 BPE (`203/203` exact match), ChatML REPL, loopback OpenAI HTTP/SSE server, and x86 SHA-NI (`2.0×–4.1×` faster verified `.slm` startup).

## Remaining Trade-Offs (v2.1.0)

1. **JSON+CRANE vs. Tool-Calling Speedup:** On dense OpenAI tool-calling schemas, Jump-Forward + speculation delivers `2.562×` (`384.71 tok/s`, `2.05×–3.13×` `llama.cpp`). On mixed JSON+CRANE, rich multi-step `<think>` chains dominate `89.5%` of wall time, so overall speedup lands at `1.605×` (`248.98 tok/s` — below our pre-committed `1.75×` stretch floor, though `1.726×` on strict JSON prompts and `1.52×–2.15×` faster than standalone `llama.cpp`).
2. **2.56 bpd Reasoning Headroom vs. Higher-Bit Formats:** SphereLUT `5x K(4)` (`2.56 bpd`, 0-mul) outperforms matched-bitrate `IQ2_XS` on every suite (`+7.36 pp` GSM8K, `+1.10 pp` IFEval, `+12.50 pp` exact tools, `+25.00 pp` CRANE) and beats exact BF16 on exact tool-calling (`93.75%` vs. `92.19%`), while trailing `Q2_K` (`3.17 bpw`, `+24%` bits) by `-2.57 pp` on GSM8K and `-5.18 pp` on IFEval, and trailing 16-bit BF16 by `-7.20 pp` GSM8K / `-7.58 pp` IFEval.
3. **Cold Multi-Thousand-Token Prefill vs. cuBLAS:** Zero-SDK NVRTC WMMA cuts `pp512` to `157–241 ms` and `--prefix-cache` cuts repeated multi-turn TTFT `28.78×` (`1,907.8 → 66.3 ms`), while double-buffered cuBLAS FP16 GEMM (`llama.cpp` `5.4–7.3k tok/s`) still leads on cold single-turn multi-thousand-token prompts.
4. **`.slm` v1 Disk Footprint vs. Active Memory:** `.slm` v1 retains BF16 `embed_tokens` + `lm_head` (`2.04 GiB` on 7B) alongside the `1.19–1.95 GiB` packed body (`3.29–4.05 GiB` on disk). With `--head-mode mips10`, CPU touches only the `70.4 MiB` index + top-512 rows (`2.14–2.90 GiB` active 7B RAM, `0.785 GiB` on 3B with `kvhist20`).
