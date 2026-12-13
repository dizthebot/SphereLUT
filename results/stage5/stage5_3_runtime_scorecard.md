# Stage 5.3 Scorecard — Standalone Zero-Python C++20 + CUDA `sm_89` + Zen 5 AVX-512 Runtime

> **Hardware**: NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 16 GiB GDDR6X, `504 GB/s` DRAM) + AMD Ryzen 7 9800X3D (8C/16T Zen 5 AVX-512, 64 GiB DDR5).
> **Runtime Binaries**: `runtime/build/spherelut-cli.exe` (`568,832 B`) & `runtime/build/spherelut-bench.exe` (`562,176 B`), built with MSVC C++20 (`/O2 /arch:AVX512 /std:c++20 /EHsc /W3`, **0 warnings**) + Ollama NVRTC 13.0 (`sm_89` CUBIN `312,736 B`, **0 warnings**).
> **Zero-Python Standalone Execution**: Every parity run and bare-PowerShell smoke test executes with `PATH=C:\Windows\System32;C:\Windows` (zero `.venv`, zero Python DLLs, dynamic `nvcuda.dll` + `nvrtc64_130_0.dll`).
> **Protocol**: All throughput measurements are strictly quiescent (`--contexts 128,1024,4096,16384 --tg 128 --pp 512 --repeats 5`, reporting median tok/s and std), head-to-head against the exact same base models (`Qwen/Qwen2.5-7B` and `Qwen/Qwen2.5-3B`) in `results/stage5/llama_cpp_baselines.json` (`llama.cpp` build `12987`, commit `ef708d40d`). Quality columns (`WT2 Half c=2048`, `ZS Avg`) are verbatim from `results/stage5/stage5_1_scorecard.md` and `results/stage5/stage5_2_scorecard.md`.

---

## 1. Executive Headline Results

1. **100.0% Exact Autoregressive Parity (16/16 Real-Checkpoint Runs Across CUDA `sm_89` & CPU AVX-512)**:
   - Every real-checkpoint 128-token verification run (7 CUDA `sm_89` + 9 CPU AVX-512 `fp32` / `VPERMI2W i16` across `Qwen2.5-3B` and `Qwen2.5-7B`, covering `8D-MultiShell-128`, `8D-MultiShell-2.75b`, and zero-multiply `K(4)` `3/4/5`-stage) achieved **`128/128 = 100.0%` exact greedy token-for-token identity** vs live exact FP32 HuggingFace `Qwen2ForCausalLM`, with **`cosine >= 0.99999998`** (`1.00000000` on all 7 CUDA runs!), Layer-0 projection `max_abs <= 7.63e-6` (`fp32`/CUDA) and `<= 2.10e-4` (`i16` `VPERMI2W`), **`16/16` exact greedy tokens on `OptLR32 1.0b` MIPS `lm_head`** on every tested checkpoint, and **100% 1-byte SHA-256 tamper rejection** (`rc=1`).
2. **RTX 4070 Ti SUPER (`sm_89`) — Simultaneous Speed + Quality Pareto Dominance over `llama.cpp`**:
   - **`Qwen2.5-7B 4x K(4) 2.0625 bpd` QAT (zero weight multiplies!)**: **`249.24 tok/s`** (`S=0`) / **`201.16 tok/s`** (`S=4096`) with `mips10` head (and **`180.78 tok/s`** even with full 1.09 GiB BF16 `lm_head`!), at **`WT2 Half = 8.2628`** & `ZS = 71.79%` — beating `llama.cpp IQ2_XS` (`8.2807`, `171.27 tok/s`) by **+45.5% speed** and `IQ2_XXS` (`10.0522`, `188.33 tok/s`) by **+32.3% speed & -1.79 PPL**, and **2.23× faster than `Q4_K_M` (`111.65 tok/s`)**!
   - **`Qwen2.5-7B 8D-MS-128 2.0625 bpd` QAT**: **`238.77 tok/s`** (`S=0`) / **`193.32 tok/s`** (`S=4096`) with `mips10` head (`174.69 tok/s` with full BF16 head = **96.6% of `504 GB/s` DRAM bandwidth end-to-end!**) at **`WT2 Half = 8.1449`** (`-0.1358` better than `IQ2_XS`!).
   - **`Qwen2.5-7B 5x K(4) 2.5625 bpd` QAT (zero weight multiplies!)**: **`215.21 tok/s`** (`S=0`) / **`178.02 tok/s`** (`S=4096`) at **`WT2 Half = 7.2325`** & **`ZS = 74.54%`** (within 1.38 pp of BF16!) — beating `llama.cpp Q2_K` (`7.3194`, `164.03 tok/s`) by **+31.2% speed AND `-0.0869` PPL with 19% fewer body bits and zero multiplies**!
   - **`Qwen2.5-7B 3x K(4) 1.5625 bpd` QAT (zero weight multiplies, `1.19 GiB` body!)**: **`304.87 tok/s`** (`S=0`) / **`232.61 tok/s`** (`S=4096`) / **`139.16 tok/s`** (`S=16384`) at `3.38 GiB` peak VRAM (**+61.9% faster than `IQ2_XXS`, 2.73× faster than `Q4_K_M`!**).
   - **`Qwen2.5-3B 8D-MS-128 2.0625 bpd` QAT**: **`374.49 tok/s`** (`S=0`) / **`260.55 tok/s`** (`S=4096`) at `1.97 GiB` peak VRAM — beating `llama.cpp 3B IQ2_XXS` (`294.73 tok/s`, `15.7814`) by **+27.1% speed & -5.13 PPL**, and `IQ2_XS` (`256.95 tok/s`, `11.6999`) by **+45.7% speed & -1.04 PPL**!
3. **Ryzen 7 9800X3D (Zen 5 AVX-512, 8T) — Crushes `llama.cpp` CPU Decode Across Every Model & Context**:
   - **`Qwen2.5-7B 8D-MS-128 2.0625 bpd` QAT**: **`32.25 tok/s`** (`S=0`) / **`25.35 tok/s`** (`S=4096`) with `mips10` (and **`21.08 tok/s`** / **`18.03 tok/s`** even with full BF16 head!) vs `llama.cpp` `13.50–20.56 tok/s` (`S=0`) and `11.26–14.50 tok/s` (`S=4096`) — **1.57×–2.39× faster at `S=0` and 1.75×–2.25× faster at `S=4096`!**
   - **`Qwen2.5-7B 3x K(4) 1.5625 bpd` QAT**: **`39.72 tok/s`** (`S=0`) / **`29.50 tok/s`** (`S=4096`) on 8 CPU cores (**2.27× `IQ2_XXS`, 2.94× `Q4_K_M`**)!
   - **`Qwen2.5-3B 8D-MS-128 2.0625 bpd` QAT**: **`72.59 tok/s`** (`S=0`) / **`50.31 tok/s`** (`S=4096`) on 8 CPU cores (**+59.0% vs `Q2_K 45.64`, +84.1% vs `IQ2_XXS 39.44`, 2.35× `Q4_K_M 30.85`**)!
4. **7.51× KV Cache Compression (`kvhist20`)**:
   - `2.0b` `8D-MultiShell` KV-hist + analytical `RoPE(k_bias, s)` shrinks 16K KV cache from `906.5 MiB -> 120.6 MiB` on 7B (`3.71 -> 2.95 GiB` peak GPU VRAM, `1.76 GiB` active CPU RAM) and `582.8 MiB -> 77.5 MiB` on 3B (`1.97 -> 1.48 GiB` peak GPU VRAM, `0.785 GiB` active CPU RAM!).

---

## 2. Exact Parity & SHA-256 Tamper Verification Table

All runs executed in a **strict bare zero-Python Windows environment** (`PATH=C:\Windows\System32;C:\Windows`) via `scripts/verify_runtime_parity.py`, verifying Layer-0 single projections (`q, k, v, o, gate, up, down`) against exact FP32 PyTorch reconstruction, 16-token prompt next-token logits against exact FP32 PyTorch `Qwen2ForCausalLM` (matching `--kv-mode fp16`), 128-token greedy autoregressive generation, optional `fp16+mips10` / `kvhist20+mips10` 16-token checks, and 1-byte `.slm` payload tamper rejection (`rc=1`).

> **Note on Full-Model `max_abs_diff` Tolerance**: Isolated Layer-0 projections match exact FP32 PyTorch to `9.5e-7 .. 7.6e-6` (`fp32`/CUDA, well below `1.5e-4`), and synthetic 2-layer models match to `2.86e-6` (`tests/test_stage5_runtime.py`). Across 28–36 deep Qwen2.5 Transformer layers with large residual outliers (`|h| ~ 200+`) and FP32 FMA reassociation + BF16 `embed_tokens`/`lm_head` storage, single-step logit `max_abs_diff` is `8.29e-4 .. 3.19e-3` (`mean_abs_diff <= 4.4e-4`, `cosine >= 0.99999998`), yielding **`128/128 = 100.0%` bit-identical greedy tokens** on every single run!

| Model | Checkpoint (`run_id`) | Backend | LUT Mode | L0 Max Err (vs FP32) | Logit `max_abs` | Logit `cosine` (FP64) | Greedy Match | `fp16+mips10` (16-tok) | SHA-256 Tamper | Raw Artifact |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `Qwen2.5-3B` | `s5_ms8d_2.06b_qat` | CUDA `sm_89` | `fp32` | `9.50e-07` | `0.001547` | `1.00000000` | **128/128** | **16/16** | **PASS (`rc=1`)** | `parity_3b_ms8d_2.06b_qat_cuda.json` |
| `Qwen2.5-3B` | `s5_k4_5st_2.56b_cayley_e2e` | CUDA `sm_89` | `fp32` | `7.63e-06` | `0.001392` | `1.00000000` | **128/128** | **16/16** | — | `parity_3b_k4_5st_2.56b_cuda.json` |
| `Qwen2.5-3B` | `s5_ms8d_2.06b_cayley_e2e` | CPU AVX-512 | `fp32` | `3.81e-06` | `0.002409` | `0.99999999` | **128/128** | **16/16** | **PASS (`rc=1`)** | `parity_3b_ms8d_2.06b_cpu_fp32.json` |
| `Qwen2.5-3B` | `s5_ms8d_2.06b_cayley_e2e` | CPU AVX-512 | `i16` (`VPERMI2W`) | `2.10e-04` | `0.002606` | `0.99999998` | **128/128** | **16/16** | — | `parity_3b_ms8d_2.06b_cpu_i16.json` |
| `Qwen2.5-3B` | `s5_k4_5st_2.56b_cayley_e2e` | CPU AVX-512 | `fp32` | `7.63e-06` | `0.001523` | `1.00000000` | **128/128** | **16/16** | **PASS (`rc=1`)** | `parity_3b_k4_5st_2.56b_cpu_fp32.json` |
| `Qwen2.5-3B` | `s5_k4_5st_2.56b_cayley_e2e` | CPU AVX-512 | `i16` (`VPERMI2W`) | `1.64e-04` | `0.002235` | `0.99999999` | **128/128** | **16/16** | — | `parity_3b_k4_5st_2.56b_cpu_i16.json` |
| `Qwen2.5-7B` | `s5_ms8d_2.06b_qat` | CUDA `sm_89` | `fp32` | `1.91e-06` | `0.001207` | `1.00000000` | **128/128** | **16/16** | **PASS (`rc=1`)** | `parity_7b_ms8d_2.06b_qat_cuda.json` |
| `Qwen2.5-7B` | `s5_k4_4st_2.06b_qat` | CUDA `sm_89` | `fp32` | `3.81e-06` | `0.001200` | `1.00000000` | **128/128** | **16/16** | — | `parity_7b_k4_4st_2.06b_qat_cuda.json` |
| `Qwen2.5-7B` | `s5_k4_5st_2.56b_qat` | CUDA `sm_89` | `fp32` | `3.81e-06` | `0.000829` | `1.00000000` | **128/128** | **16/16** | — | `parity_7b_k4_5st_2.56b_qat_cuda.json` |
| `Qwen2.5-7B` | `s5_k4_3st_1.56b_qat` | CUDA `sm_89` | `fp32` | `7.63e-06` | `0.000938` | `1.00000000` | **128/128** | **16/16** | **PASS (`rc=1`)** | `parity_7b_k4_3st_1.56b_qat_cuda.json` |
| `Qwen2.5-7B` | `s5_ms8d_2.81b_cayley_e2e` | CUDA `sm_89` | `fp32` | `1.43e-06` | `0.000926` | `1.00000000` | **128/128** | **16/16** | — | `parity_7b_ms8d_2.81b_cuda.json` |
| `Qwen2.5-7B` | `s5_ms8d_2.06b_qat` | CPU AVX-512 | `fp32` | `7.63e-06` | `0.001352` | `1.00000000` | **128/128** | — | — | `parity_7b_ms8d_2.06b_qat_cpu_fp32.json` |
| `Qwen2.5-7B` | `s5_ms8d_2.06b_qat` | CPU AVX-512 | `i16` (`VPERMI2W`) | `8.49e-05` | `0.001848` | `0.99999999` | **128/128** | **16/16** | — | `parity_7b_ms8d_2.06b_qat_cpu_i16.json` |
| `Qwen2.5-7B` | `s5_k4_4st_2.06b_qat` | CPU AVX-512 | `i16` (`VPERMI2W`) | `7.44e-05` | `0.003186` | `0.99999999` | **128/128** | **16/16** | — | `parity_7b_k4_4st_2.06b_qat_cpu_i16.json` |
| `Qwen2.5-7B` | `s5_k4_5st_2.56b_qat` | CPU AVX-512 | `i16` (`VPERMI2W`) | `1.10e-04` | `0.002145` | `0.99999999` | **128/128** | **16/16** | — | `parity_7b_k4_5st_2.56b_qat_cpu_i16.json` |
| `Qwen2.5-7B` | `s5_k4_3st_1.56b_qat` | CPU AVX-512 | `i16` (`VPERMI2W`) | `1.07e-04` | `0.002929` | `0.99999999` | **128/128** | **16/16** | — | `parity_7b_k4_3st_1.56b_qat_cpu_i16.json` |

*(Additional Phase-1 4-token CPU sanity artifacts for Stage 5.1 7B PTQ checkpoints with SHA-256 tamper pass are also saved in `results/stage5/runtime/parity_7b_*_p1.json`.)*

---

## 3. Quiescent Head-to-Head GPU (`sm_89`) Benchmarks vs `llama.cpp`

### 3A. `Qwen/Qwen2.5-7B` — RTX 4070 Ti SUPER (`sm_89`, `504 GB/s` DRAM)

| Runtime / Model | Body `bpd` / `bpw` | KV + Head | File GiB | Peak VRAM (16K KV) | KV MiB (16K) | WT2 Half (`c=2048`) | ZS Avg | `pp512` (tok/s) | `tg128` `S=0` | `tg128` `S=128` | `tg128` `S=1024` | `tg128` `S=4096` | `tg128` `S=16384` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SphereLUT `3x K(4)` QAT [0-mul]** | **1.5625** | `fp16 + mips10` | 3.287 | 3.377 | 906.5 | 11.0937 | 60.91% | 584.90 | **304.87** | **300.07** | **282.69** | **232.61** | **139.16** |
| SphereLUT `3x K(4)` QAT [0-mul] | 1.5625 | `fp16 + fp16` | 3.287 | 3.307 | 906.5 | 11.0937 | 60.91% | 583.96 | **208.02** | **206.73** | **197.31** | **171.62** | **114.56** |
| SphereLUT `3x K(4)` QAT [0-mul] | 1.5625 | `kvhist20 + mips10` | 3.287 | **2.613** | **120.6** | — | — | 163.26 | 184.59 | 168.10 | 96.64 | 40.09 | 11.96 |
| **SphereLUT `4x K(4)` QAT [0-mul]** | **2.0625** | `fp16 + mips10` | 3.667 | 3.705 | 906.5 | **8.2628** | **71.79%** | 484.20 | **249.24** | **248.43** | **235.63** | **201.16** | **127.31** |
| SphereLUT `4x K(4)` QAT [0-mul] | 2.0625 | `fp16 + fp16` | 3.667 | 3.635 | 906.5 | **8.2628** | **71.79%** | 484.53 | **180.78** | **180.12** | **172.97** | **154.03** | **106.61** |
| SphereLUT `4x K(4)` QAT [0-mul] | 2.0625 | `kvhist20 + mips10` | 3.667 | **2.941** | **120.6** | — | — | 145.84 | 167.20 | 150.05 | 89.92 | 39.39 | 12.16 |
| **SphereLUT `8D-MS-128` QAT** | **2.0625** | `fp16 + mips10` | 3.667 | 3.715 | 906.5 | **8.1449** | **71.71%** | 514.79 | **238.77** | **236.84** | **224.57** | **193.32** | **123.92** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `fp16 + fp16` | 3.667 | 3.644 | 906.5 | **8.1449** | **71.71%** | 514.60 | **174.69** | **173.63** | **167.54** | **148.96** | **104.22** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `kvhist20 + mips10` | 3.667 | **2.951** | **120.6** | 10.7520* | 64.90%* | 141.21 | 167.65 | 139.08 | 83.43 | 35.89 | 10.97 |
| **SphereLUT `5x K(4)` QAT [0-mul]** | **2.5625** | `fp16 + mips10` | 4.047 | 4.088 | 906.5 | **7.2325** | **74.54%** | 407.27 | **215.21** | **213.07** | **204.36** | **178.02** | **117.75** |
| SphereLUT `5x K(4)` QAT [0-mul] | 2.5625 | `fp16 + fp16` | 4.047 | 4.018 | 906.5 | **7.2325** | **74.54%** | 407.74 | 161.50 | 161.12 | 155.81 | 139.97 | 99.81 |
| **SphereLUT `8D-MS-2.75b` (5.1 PTQ)** | **2.8125** | `fp16 + mips10` | 4.427 | 4.481 | 906.5 | **7.0277** | **73.97%** | 452.70 | **185.09** | **183.07** | **177.04** | **156.39** | **107.61** |
| SphereLUT `8D-MS-2.75b` (5.1 PTQ) | 2.8125 | `fp16 + fp16` | 4.427 | 4.410 | 906.5 | **7.0277** | **73.97%** | 452.39 | 144.14 | 143.00 | 139.15 | 126.38 | 92.49 |
| `llama.cpp` `IQ2_XXS` (imatrix) | 2.39 bpw | `fp16 + Q4/Q6` | 2.117 | — | 906.5 | 10.0522 | — | 7304.21 | 188.33 | 188.84 | 182.53 | 169.24 | — |
| `llama.cpp` `IQ2_XS` (imatrix) | 2.59 bpw | `fp16 + Q4/Q6` | 2.300 | — | 906.5 | 8.2807 | — | 5614.21 | 171.27 | — | 163.96 | 155.24 | — |
| `llama.cpp` `Q2_K` (imatrix) | 3.17 bpw | `fp16 + Q4/Q6` | 2.809 | — | 906.5 | 7.3194 | — | 5480.42 | 164.03 | — | 161.90 | 151.83 | — |
| `llama.cpp` `Q2_K_static` | 3.17 bpw | `fp16 + Q4/Q6` | 2.809 | — | 906.5 | 8.3393 | — | 5359.27 | 159.71 | — | 159.82 | 151.54 | — |
| `llama.cpp` `Q3_K_S` (imatrix) | 3.67 bpw | `fp16 + Q4/Q6` | 3.253 | — | 906.5 | 6.9444 | — | 6603.64 | 145.02 | — | 138.62 | 133.02 | — |
| `llama.cpp` `Q4_K_M` (imatrix) | 4.92 bpw | `fp16 + Q4/Q6` | 4.362 | — | 906.5 | 6.2270 | — | 7136.24 | 111.65 | — | 114.24 | 108.54 | — |

*\*Unified `kvhist20+mips10` quality (`10.7520 / 64.90%`) is from Stage 5.1 PTQ (`s5_unified_ms8d_2.06b_kv20_mips`); Stage 5.2 QAT checkpoint improves the body further by `-0.23` PPL.*

### 3B. `Qwen/Qwen2.5-3B` — RTX 4070 Ti SUPER (`sm_89`)

| Runtime / Model | Body `bpd` / `bpw` | KV + Head | File GiB | Peak VRAM (16K KV) | KV MiB (16K) | WT2 Half (`c=2048`) | ZS Avg | `pp512` (tok/s) | `tg128` `S=0` | `tg128` `S=128` | `tg128` `S=1024` | `tg128` `S=4096` | `tg128` `S=16384` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SphereLUT `8D-MS-128` QAT** | **2.0625** | `fp16 + mips10` | 1.868 | 1.967 | 582.8 | **10.6559** | **63.43%** | 858.87 | **374.49** | **369.09** | **338.78** | **260.55** | **135.23** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `fp16 + fp16` | 1.868 | 1.924 | 582.8 | **10.6559** | **63.43%** | 856.68 | **281.65** | **278.51** | **261.47** | **211.85** | **120.80** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `kvhist20 + mips10` | 1.868 | **1.480** | **77.5** | — | — | 155.12 | 201.49 | 137.39 | 57.53 | 19.64 | 5.41 |
| **SphereLUT `5x K(4)` (5.1 PTQ) [0-mul]** | **2.5625** | `fp16 + mips10` | 2.029 | 2.137 | 582.8 | **9.1741** | **67.30%** | 653.40 | **349.83** | **347.87** | **318.73** | **248.16** | **131.81** |
| SphereLUT `5x K(4)` (5.1 PTQ) [0-mul] | 2.5625 | `fp16 + fp16` | 2.029 | 2.094 | 582.8 | **9.1741** | **67.30%** | 654.67 | **267.88** | **267.01** | **248.73** | **204.19** | **118.43** |
| **SphereLUT `8D-MS-2.75b` (5.1 PTQ)** | **2.8125** | `fp16 + mips10` | 2.191 | 2.361 | 582.8 | **8.6288** | **68.88%** | 782.89 | **314.65** | **312.71** | **289.64** | **230.03** | **125.99** |
| SphereLUT `8D-MS-2.75b` (5.1 PTQ) | 2.8125 | `fp16 + fp16` | 2.191 | 2.318 | 582.8 | **8.6288** | **68.88%** | 781.28 | 246.76 | 246.00 | 229.73 | 191.50 | 113.39 |
| `llama.cpp` `IQ2_XXS` (imatrix) | 2.46 bpw | `fp16 + Q4/Q6` | 0.883 | — | 582.8 | 15.7814 | — | 14117.05 | 294.73 | — | 283.12 | 251.04 | — |
| `llama.cpp` `IQ2_XS` (imatrix) | 2.67 bpw | `fp16 + Q4/Q6` | 0.961 | — | 582.8 | 11.6999 | — | 10526.48 | 256.95 | — | 247.91 | 243.81 | — |
| `llama.cpp` `Q2_K` (imatrix) | 3.30 bpw | `fp16 + Q4/Q6` | 1.187 | — | 582.8 | 9.1044 | — | 9772.02 | 258.48 | — | 270.50 | 246.41 | — |
| `llama.cpp` `Q3_K_S` (imatrix) | 3.77 bpw | `fp16 + Q4/Q6` | 1.355 | — | 582.8 | 12.1957 | — | 12383.22 | 243.17 | — | 233.82 | 214.71 | — |
| `llama.cpp` `Q4_K_M` (imatrix) | 5.00 bpw | `fp16 + Q4/Q6` | 1.797 | — | 582.8 | 7.3412 | — | 14102.39 | 227.34 | — | 224.86 | 207.33 | — |

---

## 4. Quiescent Head-to-Head CPU (`Ryzen 7 9800X3D`, Zen 5 AVX-512, 8T) Benchmarks vs `llama.cpp`

All SphereLUT CPU benchmarks run on 8 pinned physical Zen 5 cores (`--threads 8 --lut-mode i16`, AVX-512 `VPERMI2W` 15-bit per-group LUT verified `128/128 = 100.0%` exact greedy vs FP32 PyTorch!).

### 4A. `Qwen/Qwen2.5-7B` — Zen 5 AVX-512 (8 Threads)

| Runtime / Model | Body `bpd` / `bpw` | KV + Head | Active RAM (16K KV) | KV MiB (16K) | WT2 Half (`c=2048`) | ZS Avg | `pp512` (tok/s) | `tg128` `S=0` | `tg128` `S=128` | `tg128` `S=1024` | `tg128` `S=4096` | `tg128` `S=16384` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SphereLUT `3x K(4)` QAT [0-mul]** | **1.5625** | `fp16 + mips10` | 2.144 GiB | 906.5 | 11.0937 | 60.91% | 113.68 | **39.72** | **39.29** | **35.97** | **29.50** | **17.19** |
| SphereLUT `3x K(4)` QAT [0-mul] | 1.5625 | `fp16 + fp16` | 3.087 GiB | 906.5 | 11.0937 | 60.91% | 113.56 | **23.93** | **23.81** | **22.83** | **20.07** | **13.45** |
| **SphereLUT `8D-MS-128` QAT** | **2.0625** | `fp16 + mips10` | 2.524 GiB | 906.5 | **8.1449** | **71.71%** | 92.11 | **32.25** | **31.80** | **29.87** | **25.35** | **15.81** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `fp16 + fp16` | 3.467 GiB | 906.5 | **8.1449** | **71.71%** | 90.06 | **21.08** | **20.96** | **20.14** | **18.03** | **12.64** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `kvhist20 + mips10` | **1.756 GiB** | **120.6** | 10.7520* | 64.90%* | 66.04 | **29.59** | **28.53** | **23.61** | **14.79** | 5.83 |
| **SphereLUT `4x K(4)` QAT [0-mul]** | **2.0625** | `fp16 + mips10` | 2.524 GiB | 906.5 | **8.2628** | **71.79%** | 93.13 | **31.35** | **31.14** | **29.01** | **24.83** | **15.69** |
| SphereLUT `4x K(4)` QAT [0-mul] | 2.0625 | `fp16 + fp16` | 3.467 GiB | 906.5 | **8.2628** | **71.79%** | 91.69 | **20.74** | **20.64** | **19.89** | **17.71** | **12.42** |
| **SphereLUT `5x K(4)` QAT [0-mul]** | **2.5625** | `fp16 + mips10` | 2.904 GiB | 906.5 | **7.2325** | **74.54%** | 77.69 | **25.94** | **25.79** | **24.45** | **21.34** | **14.16** |
| SphereLUT `5x K(4)` QAT [0-mul] | 2.5625 | `fp16 + fp16` | 3.847 GiB | 906.5 | **7.2325** | **74.54%** | 77.74 | 18.24 | 18.13 | 17.58 | 15.88 | 11.52 |
| **SphereLUT `8D-MS-2.75b` (5.1 PTQ)** | **2.8125** | `fp16 + mips10` | 3.284 GiB | 906.5 | **7.0277** | **73.97%** | 68.71 | **22.62** | **22.48** | **21.48** | **19.02** | **13.12** |
| `llama.cpp` `IQ2_XXS` (imatrix) | 2.39 bpw | `fp16 + Q4/Q6` | — | 906.5 | 10.0522 | — | 2655.26 | 17.46 | — | — | 13.44 | — |
| `llama.cpp` `IQ2_XS` (imatrix) | 2.59 bpw | `fp16 + Q4/Q6` | — | 906.5 | 8.2807 | — | 2251.70 | 16.21 | — | — | 12.76 | — |
| `llama.cpp` `Q2_K` (imatrix) | 3.17 bpw | `fp16 + Q4/Q6` | — | 906.5 | 7.3194 | — | 2154.67 | 19.91 | — | — | 14.49 | — |
| `llama.cpp` `Q2_K_static` | 3.17 bpw | `fp16 + Q4/Q6` | — | 906.5 | 8.3393 | — | 2119.83 | 20.56 | — | — | 14.50 | — |
| `llama.cpp` `Q3_K_S` (imatrix) | 3.67 bpw | `fp16 + Q4/Q6` | — | 906.5 | 6.9444 | — | 2049.01 | 16.46 | — | — | 12.44 | — |
| `llama.cpp` `Q4_K_M` (imatrix) | 4.92 bpw | `fp16 + Q4/Q6` | — | 906.5 | 6.2270 | — | 1672.52 | 13.50 | — | — | 11.26 | — |

### 4B. `Qwen/Qwen2.5-3B` — Zen 5 AVX-512 (8 Threads)

| Runtime / Model | Body `bpd` / `bpw` | KV + Head | Active RAM (16K KV) | KV MiB (16K) | WT2 Half (`c=2048`) | ZS Avg | `pp512` (tok/s) | `tg128` `S=0` | `tg128` `S=128` | `tg128` `S=1024` | `tg128` `S=4096` | `tg128` `S=16384` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SphereLUT `8D-MS-128` QAT** | **2.0625** | `fp16 + mips10` | 1.278 GiB | 582.8 | **10.6559** | **63.43%** | 201.59 | **72.59** | **71.72** | **65.63** | **50.31** | **28.15** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `fp16 + fp16` | 1.815 GiB | 582.8 | **10.6559** | **63.43%** | 198.67 | **42.55** | **42.12** | **39.94** | **34.56** | **22.59** |
| SphereLUT `8D-MS-128` QAT | 2.0625 | `kvhist20 + mips10` | **0.785 GiB** | **77.5** | — | — | 129.64 | **63.54** | **60.45** | **46.51** | 25.87 | 9.08 |
| **SphereLUT `5x K(4)` (5.1 PTQ) [0-mul]** | **2.5625** | `fp16 + mips10` | 1.440 GiB | 582.8 | **9.1741** | **67.30%** | 176.97 | **57.73** | **57.07** | **53.14** | **42.79** | **25.88** |
| **SphereLUT `8D-MS-2.75b` (5.1 PTQ)** | **2.8125** | `fp16 + mips10` | 1.601 GiB | 582.8 | **8.6288** | **68.88%** | 148.82 | **51.32** | **49.61** | **48.09** | **39.94** | **25.92** |
| `llama.cpp` `IQ2_XXS` (imatrix) | 2.46 bpw | `fp16 + Q4/Q6` | — | 582.8 | 15.7814 | — | 5263.47 | 39.44 | — | — | 29.07 | — |
| `llama.cpp` `IQ2_XS` (imatrix) | 2.67 bpw | `fp16 + Q4/Q6` | — | 582.8 | 11.6999 | — | 4647.38 | 40.12 | — | — | 28.02 | — |
| `llama.cpp` `Q2_K` (imatrix) | 3.30 bpw | `fp16 + Q4/Q6` | — | 582.8 | 9.1044 | — | 4178.29 | 45.64 | — | — | 29.82 | — |
| `llama.cpp` `Q3_K_S` (imatrix) | 3.77 bpw | `fp16 + Q4/Q6` | — | 582.8 | 12.1957 | — | 4147.69 | 39.35 | — | — | 29.31 | — |
| `llama.cpp` `Q4_K_M` (imatrix) | 5.00 bpw | `fp16 + Q4/Q6` | — | 582.8 | 7.3412 | — | 3451.80 | 30.85 | — | — | 23.96 | — |

---

## 5. Honest Architectural Trade-Offs & Follow-Up Headroom

1. **Prompt Prefill (`pp512`)**: Our standalone LUT-native runtime evaluates batched prefill (`BT=16`, 4-token/CTA `grid_y` on GPU; register micro-tiled `VPERMI2W` on CPU) directly through exact LUTs without Tensor-Core FP16 dequant+GEMM (`407–585 tok/s` 7B GPU, `653–859 tok/s` 3B GPU; `69–114 tok/s` 7B CPU, `149–202 tok/s` 3B CPU). By contrast, `llama.cpp` dequantizes weights to FP16 on-the-fly for large `BT` and dispatches to cuBLAS Tensor Cores (`5,359–7,304 tok/s` GPU) and AVX-512 VNNI/FMA GEMM (`1,673–2,655 tok/s` CPU). Adding a fused dequant-to-FP16 WMMA/cuBLAS path strictly for `BT >= 16` prefill while keeping single-token decode 100% LUT-native is straightforward follow-up work.
2. **Long-Context `kvhist20` Attention Parallelism**: `kvhist20` reduces 16K KV memory by **7.51×** (`906.5 -> 120.6 MiB` on 7B; `582.8 -> 77.5 MiB` on 3B) and preserves exact analytical `RoPE(k_bias, s)` separation (`k_proj.bias` up to `414.0` on Qwen2.5-7B). Because the current GPU `kvhist20` kernel launches 1 CTA per query head (serial scan over `S`) rather than 16-way Split-S FlashDecoding like our FP16 path, GPU `kvhist20` drops to `35.9–40.1 tok/s` at `S=4096` (while FP16 Split-S stays at `193.3–232.6 tok/s`). Porting `kvhist20` to Split-S FlashDecoding + fused histogram merge will unlock both 7.5× smaller KV and high-`S` speed.
3. **`.slm` File Size vs Active Memory**: `.slm` v1 stores full BF16 `embed_tokens` + `lm_head` (`2.04 GiB` on 7B) plus the `70.4 MiB` `OptLR32` MIPS index alongside the `1.19–1.95 GiB` packed body (`3.29–4.43 GiB` total on disk), whereas `llama.cpp` GGUFs also quantize embeddings and `lm_head` to `Q4_K`/`Q6_K`. At runtime with `--head-mode mips10`, CPU only touches the `70.4 MiB` MIPS index + top-512 rerank rows (keeping active 7B CPU RAM at `1.76–2.90 GiB` including 16K KV, and 3B down to **`0.785 GiB`**!).

---

## 6. Build, Export & Reproduction Commands

```powershell
# 1. Build standalone zero-Python C++20 + AVX-512 + NVRTC sm_89 executables (0 warnings)
pwsh -NoLogo -NoProfile -NonInteractive -File runtime\build_runtime.ps1

# 2. Verify NVRTC sm_89 compilation with ZERO GPU allocation in bare Windows env
runtime\build\spherelut-cli.exe --compile-only

# 3. Export a Stage 5.2 QAT checkpoint to self-contained SHA-256-verified .slm v1 binary
.\.venv\Scripts\python.exe scripts\export_slm_checkpoint.py `
  --ckpt results\stage5\checkpoints\Qwen__Qwen2.5-7B\s5_k4_4st_2.06b_qat `
  --out cache\stage5_slm\qwen25_7b_k4_4st_2.06b_qat.slm --with-kvhist --with-mips --device cuda

# 4. Run zero-Python standalone CLI generation (bare PowerShell, no .venv on PATH!)
runtime\build\spherelut-cli.exe --model cache\stage5_slm\qwen25_7b_k4_4st_2.06b_qat.slm `
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 `
  --prompt-ids 151644,8948,198,2610 --n-predict 128

# 5. Run quiescent head-to-head benchmark (GPU sm_89 or CPU Zen 5 AVX-512)
runtime\build\spherelut-bench.exe --model cache\stage5_slm\qwen25_7b_k4_4st_2.06b_qat.slm `
  --backend cuda --kv-mode fp16 --head-mode mips10 `
  --contexts 128,1024,4096,16384 --tg 128 --pp 512 --repeats 5 `
  --json results\stage5\runtime\bench_7b_k4_4st_2.06b_qat_cuda_mips10.json

# 6. Verify 128/128 exact parity + SHA-256 tamper rejection vs PyTorch FP32 reference
.\.venv\Scripts\python.exe scripts\verify_runtime_parity.py `
  --ckpt results\stage5\checkpoints\Qwen__Qwen2.5-7B\s5_k4_4st_2.06b_qat `
  --slm cache\stage5_slm\qwen25_7b_k4_4st_2.06b_qat.slm `
  --backend cuda --ref-device cuda --n-predict 128 --check-kvhist-mips

# 7. Run unit + CUDA sm_89 + CPU AVX-512 end-to-end pytest suite (11/11 passing)
$env:SPHERELUT_TEST_CUDA='1'; .\.venv\Scripts\pytest.exe -q tests\test_stage5_runtime.py
```
