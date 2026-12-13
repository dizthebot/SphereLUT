# Stage 5.0 & 5.1 Scorecard: Qwen2.5-3B Verification Gate & Qwen2.5-7B Frontier

Generated UTC: `2026-12-12T12:22:43.755613+00:00` | GPU: RTX 4070 Ti SUPER (16 GiB `sm_89`) | CPU: Ryzen 7 9800X3D (AVX-512) | RAM: 64 GiB DDR5

> **Zero-Leakage & Apples-to-Apples Protocol**:
> - Calibration runs strictly on disjoint C4-train/FineWeb (`cal_tokens`), verified `0` 32-token n-gram overlaps against WikiText-2 test, C4 validation, and S=4096 (`results/.holdout_manifest.json` read-only, untouched).
> - Every `llama.cpp` GGUF baseline is verified strictly against the **exact same base model** (`Qwen/Qwen2.5-7B` or `Qwen/Qwen2.5-3B`, NEVER `-Instruct`).
> - Both standard non-overlapping `WT2 [1..2048)` (`eval_harness.py`) AND `WT2 [1024..2048)` (`WT2 half`, matching `llama-perplexity.exe -c 2048`) are reported side-by-side.

## Qwen/Qwen2.5-7B

### Lattice-Native PTQ / Cayley / Packed E2E Frontier (PyTorch, Full Split)

| Run | Body `bpd_eff` | Active Body+Head+KV4K (GiB) | Packed Resident (GiB) | WT2 Full | WT2 Half (`c=2048`) | C4 Val | S=4096 | LAMBADA | PIQA | ARC-E | HellaSwag | ZS Avg | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s5_fp16_ref` | 16.0625 | 13.436 | - | 6.85 | 6.1465 | 11.4693 | 6.1826 | 68.90% | 80.14% | 77.53% | 77.10% | **75.92%** | `-` |
| `s5_had_w4a16` | 4.0625 | 4.320 | - | 7.5609 | 6.7551 | 12.3951 | - | 68.10% | 79.33% | 74.62% | 73.90% | **73.99%** | `-` |
| `s5_had_w2a16_ldlq` | 2.0625 | 2.801 | - | 12.8637 | 11.4548 | 17.8504 | - | 55.00% | 72.42% | 63.43% | 59.20% | **62.51%** | `-` |
| `s5_ms8d_2.06b_cayley_e2e` | 2.0625 | 2.801 | 3.597 | 9.3733 | 8.3754 | 14.0408 | 8.4026 | 64.60% | 76.50% | 73.36% | 67.10% | **70.39%** | `s5_ms8d_2.06b_cayley_e2e` |
| `s5_k4_4st_2.06b_cayley_e2e` | 2.0625 | 2.801 | 3.597 | 9.4866 | 8.484 | 14.1605 | 8.4903 | 66.90% | 77.80% | 72.90% | 67.60% | **71.3%** | `s5_k4_4st_2.06b_cayley_e2e` |
| `s5_k4_5st_2.56b_cayley_e2e` | 2.5625 | 3.180 | 3.977 | 8.1643 | 7.3442 | 12.8872 | 7.3437 | 67.10% | 78.29% | 78.96% | 71.40% | **73.94%** | `s5_k4_5st_2.56b_cayley_e2e` |
| `s5_ms8d_2.81b_cayley_e2e` | 2.8125 | 3.370 | 4.357 | 7.815 | 7.0277 | 12.4824 | 7.0284 | 68.40% | 78.73% | 76.05% | 72.70% | **73.97%** | `s5_ms8d_2.81b_cayley_e2e` |
| `s5_unified_ms8d_2.06b_kv20_mips` | 2.0625 | 1.666 | - | 12.161 | 10.752 | 17.9066 | 10.8388 | 54.20% | 73.89% | 67.80% | 63.70% | **64.9%** | `-` |
| `s5_unified_ms8d_2.06b_kv15_mips` | 2.0625 | 1.659 | - | 16.7541 | 15.192 | 23.0937 | 15.1406 | 41.70% | 71.76% | 63.76% | 60.60% | **59.46%** | `-` |
| `s5_unified_ms8d_2.81b_kv20_mips` | 2.8125 | 2.236 | - | 9.7211 | 8.6609 | 15.4244 | 8.6689 | 61.10% | 76.17% | 70.83% | 70.40% | **69.63%** | `-` |

### `OptLR32` MIPS `lm_head` Exactness Benchmark (`152,064 × 3,584`, FP16 = `1039.5 MiB`)

| Codec | `top_k` | Active MiB/tok | Compression | Top-1 Exact | Top-5 Overlap | Max Top-1 Logit Err |
|---|---:|---:|---:|---:|---:|---:|
| `optlr32_0.5b_k4` | 64 | 38.68 | 26.88x | 92.97% | 85.31% | 2.69e+00 |
| `optlr32_0.5b_k4` | 128 | 39.12 | 26.57x | 96.09% | 91.56% | 2.57e+00 |
| `optlr32_0.5b_k4` | 256 | 39.99 | 25.99x | 97.66% | 96.25% | 2.56e+00 |
| `optlr32_1.0b_k4` | 64 | 71.16 | 14.61x | 99.22% | 97.34% | 6.41e-01 |
| `optlr32_1.0b_k4` | 128 | 71.60 | 14.52x | 99.22% | 99.06% | 6.41e-01 |
| `optlr32_1.0b_k4` | 256 | 72.48 | 14.34x | 100.00% | 99.38% | 3.80e-05 |
| `optlr32_1.0b_d8lloyd` | 64 | 71.16 | 14.61x | 99.22% | 97.81% | 5.97e-02 |
| `optlr32_1.0b_d8lloyd` | 128 | 71.60 | 14.52x | 99.22% | 99.22% | 5.97e-02 |
| `optlr32_1.0b_d8lloyd` | 256 | 72.48 | 14.34x | 100.00% | 99.84% | 3.80e-05 |
| `optlr16_1.5b_k4` | 64 | 101.22 | 10.27x | 99.22% | 98.91% | 5.39e-01 |
| `optlr16_1.5b_k4` | 128 | 101.66 | 10.23x | 100.00% | 100.00% | 3.80e-05 |
| `optlr16_1.5b_k4` | 256 | 102.53 | 10.14x | 100.00% | 100.00% | 3.80e-05 |

### Apples-to-Apples `llama.cpp` Base GGUF Baselines (Same Base Model)

| GGUF Quant | imatrix | File GiB | Total `bpw` | WT2 PPL (`c=2048`) | GPU `pp512` (tok/s) | GPU `tg128` | GPU `S=1024` | GPU `S=4096` | CPU `pp512` | CPU `tg128` | CPU `S=4096` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IQ2_XXS` | yes | 2.117 | 2.3878 | 10.0522 | 7304.21 | 188.33 | 182.53 | 169.24 | 2655.26 | 17.46 | 13.44 |
| `IQ2_XS` | yes | 2.2995 | 2.5936 | 8.2807 | 5614.21 | 171.27 | 163.96 | 155.24 | 2251.7 | 16.21 | 12.76 |
| `Q2_K` | yes | 2.8088 | 3.1682 | 7.3194 | 5480.42 | 164.03 | 161.9 | 151.83 | 2154.67 | 19.91 | 14.49 |
| `Q2_K_static` | no | 2.8088 | 3.1682 | 8.3393 | 5359.27 | 159.71 | 159.82 | 151.54 | 2119.83 | 20.56 | 14.5 |
| `Q3_K_S` | yes | 3.2525 | 3.6686 | 6.9444 | 6603.64 | 145.02 | 138.62 | 133.02 | 2049.01 | 16.46 | 12.44 |
| `Q4_K_M` | yes | 4.3615 | 4.9194 | 6.227 | 7136.24 | 111.65 | 114.24 | 108.54 | 1672.52 | 13.5 | 11.26 |

## Qwen/Qwen2.5-3B

### Lattice-Native PTQ / Cayley / Packed E2E Frontier (PyTorch, Full Split)

| Run | Body `bpd_eff` | Active Body+Head+KV4K (GiB) | Packed Resident (GiB) | WT2 Full | WT2 Half (`c=2048`) | C4 Val | S=4096 | LAMBADA | PIQA | ARC-E | HellaSwag | ZS Avg | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s5_fp16_ref` | 16.0625 | 5.908 | - | 8.0317 | 7.1978 | 12.8552 | 7.2009 | 66.50% | 79.11% | 72.64% | 70.60% | **72.21%** | `-` |
| `s5_ms8d_2.06b_cayley_e2e` | 2.0625 | 1.386 | 1.825 | 12.3653 | 11.0098 | 17.3001 | 10.9899 | 59.00% | 73.94% | 60.44% | 57.60% | **62.74%** | `s5_ms8d_2.06b_cayley_e2e` |
| `s5_k4_5st_2.56b_cayley_e2e` | 2.5625 | 1.548 | 1.987 | 10.2771 | 9.1741 | 15.2415 | 9.1961 | 61.90% | 75.95% | 67.84% | 63.50% | **67.3%** | `s5_k4_5st_2.56b_cayley_e2e` |
| `s5_ms8d_2.81b_cayley_e2e` | 2.8125 | 1.629 | 2.148 | 9.6779 | 8.6288 | 14.5672 | 8.6446 | 64.40% | 77.20% | 69.61% | 64.30% | **68.88%** | `s5_ms8d_2.81b_cayley_e2e` |

### Apples-to-Apples `llama.cpp` Base GGUF Baselines (Same Base Model)

| GGUF Quant | imatrix | File GiB | Total `bpw` | WT2 PPL (`c=2048`) | GPU `pp512` (tok/s) | GPU `tg128` | GPU `S=1024` | GPU `S=4096` | CPU `pp512` | CPU `tg128` | CPU `S=4096` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `IQ2_XXS` | yes | 0.8831 | 2.4582 | 15.7814 | 14117.05 | 294.73 | 283.12 | 251.04 | 5263.47 | 39.44 | 29.07 |
| `IQ2_XS` | yes | 0.9607 | 2.6742 | 11.6999 | 10526.48 | 256.95 | 247.91 | 243.81 | 4647.38 | 40.12 | 28.02 |
| `Q2_K` | yes | 1.1872 | 3.3047 | 9.1044 | 9772.02 | 258.48 | 270.5 | 246.41 | 4178.29 | 45.64 | 29.82 |
| `Q3_K_S` | yes | 1.3545 | 3.7703 | 12.1957 | 12383.22 | 243.17 | 233.82 | 214.71 | 4147.69 | 39.35 | 29.31 |
| `Q4_K_M` | yes | 1.7974 | 5.0031 | 7.3412 | 14102.39 | 227.34 | 224.86 | 207.33 | 3451.8 | 30.85 | 23.96 |

## Reusable Packed Checkpoints & FP16 Parity References (for Milestones 5.2 & 5.3)

Each directory contains `packed_weights.safetensors`, `codebook_trained.npz`, `fp16_parity_refs.safetensors`, `parity_meta.json`, and `manifest.json` (all SHA-256 verified).

| Model | Run | Codebook | `bpd_eff` | Packed Resident (GiB) | Dense-vs-Packed L0 Max Err | Relative Path |
|---|---|---|---:|---:|---:|---|
| `Qwen/Qwen2.5-3B` | `s5_k4_5st_2.56b_cayley_e2e` | `K4-5st` (5st) | 2.5625 | 1.987 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-3B/s5_k4_5st_2.56b_cayley_e2e` |
| `Qwen/Qwen2.5-3B` | `s5_ms8d_2.06b_cayley_e2e` | `8D-MultiShell-128` (2st) | 2.0625 | 1.8255 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-3B/s5_ms8d_2.06b_cayley_e2e` |
| `Qwen/Qwen2.5-3B` | `s5_ms8d_2.81b_cayley_e2e` | `8D-MultiShell-2.75b` (3st) | 2.8125 | 2.1485 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-3B/s5_ms8d_2.81b_cayley_e2e` |
| `Qwen/Qwen2.5-7B` | `s5_k4_4st_2.06b_cayley_e2e` | `K4` (4st) | 2.0625 | 3.5973 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_k4_4st_2.06b_cayley_e2e` |
| `Qwen/Qwen2.5-7B` | `s5_k4_5st_2.56b_cayley_e2e` | `K4-5st` (5st) | 2.5625 | 3.9771 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_k4_5st_2.56b_cayley_e2e` |
| `Qwen/Qwen2.5-7B` | `s5_ms8d_2.06b_cayley_e2e` | `8D-MultiShell-128` (2st) | 2.0625 | 3.5973 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_ms8d_2.06b_cayley_e2e` |
| `Qwen/Qwen2.5-7B` | `s5_ms8d_2.81b_cayley_e2e` | `8D-MultiShell-2.75b` (3st) | 2.8125 | 4.3569 | 0.0 | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_ms8d_2.81b_cayley_e2e` |

## Key Stage 5.0 & 5.1 Engineering Findings

- **3B Verification Gate Passed**: `Qwen/Qwen2.5-3B` `s5_ms8d_2.06b_cayley_e2e` achieves `WT2=12.3653 / C4=17.3001 / ZS=62.74%`, beating Stage 3 (`13.4724 / 18.4657 / 57.50%`) by **`-1.11` WT2, `-1.17` C4, `+5.24%` ZS**; `2.8125 bpd` (`WT2 half=8.6288`) beats `llama.cpp Q2_K` (`9.1044`) and `Q3_K_S` (`12.1957`).
- **7B Pareto Frontier vs `llama.cpp` Base GGUFs**: At `2.0625 bpd`, both `8D-MS-128` (`WT2 half=8.3754`, `ZS=70.39%`) and zero-multiply `4x K(4)` (`WT2 half=8.4840`, `ZS=71.30%`) beat `IQ2_XXS` (`10.0522`, `2.39 bpw`) by **`-1.57` to `-1.68` PPL** and crush `Had W2A16-LDLQ` (`11.4548`, `62.51%`) by **`+7.88%–+8.79%` ZS**. At `2.5625 bpd`, zero-multiply `5x K(4)` (`WT2 half=7.3442`, `ZS=73.94%`) ties `Q2_K` imatrix (`7.3194`, `3.17 bpw`) and matches `Had W4A16` (`73.99%`). At `2.8125 bpd`, single-`128 B`-LUT `8D-MS-2.75b` (`WT2 half=7.0277`, `ZS=73.97%`) beats `Q2_K` imatrix (`7.3194`) by **`-0.29` PPL**.
- **Unified Full-Stack 7B (`Body + KV-hist + MIPS lm_head`)**: `s5_unified_ms8d_2.81b_kv20_mips` packs the entire 7B active footprint into **`2.236 GiB`** (`2187.8 MiB` body + `71.6 MiB` `1.0b` `OptLR32` MIPS `lm_head` + `29.9 MiB` 4K `2.0b` KV-hist) at `WT2 half=8.6609` (still beating FP16-KV `IQ2_XXS=10.0522` by `-1.39` PPL) and `ZS=69.63%`. `s5_unified_ms8d_2.06b_kv20_mips` compresses to **`1.666 GiB`** active (`WT2 half=10.7520`, `ZS=64.90%`), outperforming `ms8d_2.06b_kv15_mips` (`15.1920`, `59.46%`) by `-4.44` PPL for only `+7.0 MiB` KV.
- **Analytical `RoPE(k_bias, s)` Critical on 7B**: On `Qwen/Qwen2.5-7B`, Layer-0 `k_proj.bias` reaches `171.0` AND Layer-27 reaches **`414.0`**; disabling analytical `RoPE(k_bias, s)` explodes 8-block WT2 from `10.44` to `15,224.24`.
- **Exact Tiled Q-LUT Attention**: `_tiled_qlut_kv_attention` in `src/lattice_llm/kv_histogram.py` eliminates `[B, H, S, S]` materialization (`15.6 GiB -> 7.3–8.7 GiB` peak VRAM on 7B `S=4096` & zero-shot, `7.9x` faster, `<5e-4` max FP32 diff vs reference).

