# SphereLUT `v2.2.0` Milestone `M2a` — Empirical QAT Smoke Gate & `bf16_ref` Throughput Probe

Generated UTC: `2026-12-19T03:12:27.377558+00:00`

## 1. Global FP8-STE `P_final` from Parked `4/40` Copy

- **Steps / Tokens:** `64` steps (`262,144` tokens), wall `2087.87 s`, peak VRAM **`12.012 GiB`** (`<= 12.5 GiB`)
- **Sparse `val_kl` trajectory:** `0.142355` (PTQ) → `0.093735` (parked `L0..L3`) → **`0.109784`** (`P_final` FP8-locked)
- **Invariants:** K(4) codebook drift = `0.0`, dense-vs-packed L0 max abs diff = `0.0`, original `4/40` resume SHA-256 preserved (`8fb0ead4433c8d3a...`)

## 2. Perplexity (`WT2` Full / Second-Half & `C4` 64 Blocks, Read-Only Base Splits)

| Model | WT2 Full | Δ vs BF16 | WT2 c2048 Half | C4 (64 blks) | Δ vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-14B` BF16 Reference | 8.6476 | — | 7.6576 | 13.2389 | — |
| `SphereLUT 5x K(4)` Hybrid PTQ-only | 10.4113 | +1.7637 | 9.2409 | 15.3303 | +2.0914 |
| `SphereLUT 5x K(4)` Parked `L0..L3` + `P_final` | 9.5150 | +0.8674 | 8.4991 | 14.3067 | +1.0678 |

## 3. 5-Way Empirical Smoke (`T = 0`, 50 GSM8K Thinking-OFF + 50 Level-Stratified MATH-500 Thinking-ON)

| Engine | GSM8K-50 | Avg Tok | MATH-500-50 (`4096`) | L1..L5 Breakdown | Avg Think / Total Tok | Truncated |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `spherelut_ptq` | **49/50 (98.0%)** | 224 | **33/50 (66.0%)** | `L1:9/10 L2:10/10 L3:8/10 L4:4/10 L5:2/10` | 2518 / 2789 | 18 |
| `spherelut_parked_pfinal` | **48/50 (96.0%)** | 223 | **32/50 (64.0%)** | `L1:9/10 L2:9/10 L3:8/10 L4:4/10 L5:2/10` | 2592 / 2853 | 18 |
| `↳ parked_pfinal (max_think=3072)` | — | — | **40/50 (80.0%)** | forced_cutoffs=19 | — | — |
| `llamacpp_iq2_xs` | **45/50 (90.0%)** | 216 | **33/50 (66.0%)** | `L1:9/10 L2:10/10 L3:7/10 L4:5/10 L5:2/10` | 0 / 2925 | 21 |
| `llamacpp_q2_k` | **49/50 (98.0%)** | 194 | **30/50 (60.0%)** | `L1:8/10 L2:9/10 L3:9/10 L4:2/10 L5:2/10` | 2362 / 2804 | 20 |
| `llamacpp_q4_k_m` | **48/50 (96.0%)** | 226 | **35/50 (70.0%)** | `L1:9/10 L2:10/10 L3:8/10 L4:4/10 L5:4/10` | 2417 / 2743 | 14 |

### Paired McNemar Tests (`spherelut_parked_pfinal` vs Baselines)

- `parked_pfinal_vs_spherelut_ptq`: GSM8K Δ=`-2.0 pp` (p=1.0), MATH-500 Δ=`-2.0 pp` (p=1.0)
- `parked_pfinal_vs_llamacpp_iq2_xs`: GSM8K Δ=`+6.0 pp` (p=0.375), MATH-500 Δ=`-2.0 pp` (p=1.0)
- `parked_pfinal_vs_llamacpp_q2_k`: GSM8K Δ=`-2.0 pp` (p=1.0), MATH-500 Δ=`+4.0 pp` (p=0.7539)
- `parked_pfinal_vs_llamacpp_q4_k_m`: GSM8K Δ=`+0.0 pp` (p=1.0), MATH-500 Δ=`-6.0 pp` (p=0.25)

## 4. `bf16_ref` (`Qwen_Qwen3-14B-bf16.gguf`) Batched Throughput Probe

- **Recommended M3 Policy (`<= 8.0h` gate):** **`ADAPTIVE_MATH100`**

| `-ngl` | `-np` | VRAM (MiB) | Aggregate tok/s | Per-Slot tok/s | Projected Full 6 Suites | Projected Adaptive (`N=100` MATH-500) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 4 | 12054 | **10.72** | 2.68 | **50.31 h** | 21.89 h |
| 12 | 8 | 11368 | **18.69** | 2.34 | **28.87 h** | 12.56 h |
| 10 | 12 | 10428 | **26.73** | 2.23 | **20.18 h** | 8.78 h |

