# Stage 5.2 Scorecard — Sparse-Logit Multi-Million-Token LDLQ-Anchored Direct E2E Group STE QAT

> **Protocol**: Exact Stage 5.1 frozen holdout splits (`WT2 Full`, `WT2 Half c=2048`, `C4 Val`, `S=4096`, `LAMBADA 1000`, `PIQA 1838`, `ARC-E 2376`, `HellaSwag 1000`). Streamed Top-128+tail pure sparse teacher KL (`ce_weight=0.0`, `< 0.25 GiB` active teacher RAM), LDLQ-Anchored Sub-Cell Direct E2E Group STE (Voronoi-safe FP16-anchored `u_lat`, smooth FP32 continuous scales + suffix `codebook`/`gammas` co-adaptation during sequential bottom-to-top `GroupSTE` with depth-tapered output group & strict monotone `val_kl` guard -> global OCP FP8 E4M3FN `P_final` polish + exact FP8 scale lock). Zero-multiply `K(4)` codebook strictly frozen (`0.0` drift); `8D-MultiShell-128` jointly refines centroids & gammas.

## Holdout Contamination & Corpus Audit
- **QAT Corpus**: `4,194,304` train tokens + `32,768` disjoint val tokens (50/50 C4-train `4147` docs + FineWeb-Edu `2016` docs, seed `20261208`).
- **32-Token Exact Holdout Overlaps** vs `WT2 test`, `C4 val`, `S=4096`: **`0`** (dropped `1` candidate sequences during pre-filtering; `results/.holdout_manifest.json` untouched).
- **Train Corpus SHA-256**: `760a2e44ecf38e85f1375c10ffade4d8f0daf0be7051b1a5038c22e4d6dc730a`

## Qwen/Qwen2.5-3B

| Method | bpd / bpw | WT2 Full | WT2 Half (c2048) | C4 Val | S=4096 | LAMBADA | PIQA | ARC-E | HellaSwag | ZS Avg | Δ WT2 Half vs 5.1 | Δ ZS vs 5.1 | Tokens | Flips % | Peak VRAM | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Reference | 16.00 | 8.0317 | 7.1978 | 12.8552 | 7.2009 | 66.50% | 79.11% | 72.64% | 70.60% | 72.21% | — | — | — | — | — | — |
| 8D-MS-128 (5.1 PTQ) | 2.0625 | 12.3653 | 11.0098 | 17.3001 | 10.9899 | 59.00% | 73.94% | 60.44% | 57.60% | 62.74% | — | — | — | — | — | — |
| **8D-MS-128 (5.2 QAT)** | **2.0625** | 11.8817 | 10.6559 | 16.8926 | 10.6407 | 55.00% | 75.03% | 63.80% | 59.90% | 63.43% | -0.3539 | +0.69 pp | 2.62M | 0.26% | 8.74 GiB | 50.1m |
| `llama.cpp` IQ2_XXS (base GGUF) | 2.46 | — | 15.7814 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` IQ2_XS (base GGUF) | 2.67 | — | 11.6999 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q2_K (base GGUF) | 3.30 | — | 9.1044 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q3_K_S (base GGUF) | 3.77 | — | 12.1957 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q4_K_M (base GGUF) | 5.00 | — | 7.3412 | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Exported Qwen/Qwen2.5-3B QAT Checkpoints & Parity

| Run ID | Checkpoint Path | Parity L0 (FP32) | Cayley R2 | K4 CB Drift | Body GiB | Manifest SHA-256 (12) |
|---|---|---:|---|---:|---:|---|
| `s5_ms8d_2.06b_qat` | `results/stage5/checkpoints/Qwen__Qwen2.5-3B/s5_ms8d_2.06b_qat` | `0.0` | `True` | `0.016978` | 0.666 | `870bc28cd2fb` |

## Qwen/Qwen2.5-7B

| Method | bpd / bpw | WT2 Full | WT2 Half (c2048) | C4 Val | S=4096 | LAMBADA | PIQA | ARC-E | HellaSwag | ZS Avg | Δ WT2 Half vs 5.1 | Δ ZS vs 5.1 | Tokens | Flips % | Peak VRAM | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Reference | 16.00 | 6.8500 | 6.1465 | 11.4693 | 6.1826 | 68.90% | 80.14% | 77.53% | 77.10% | 75.92% | — | — | — | — | — | — |
| Run A: 8D-MS-128 (5.1 PTQ) | 2.0625 | 9.3733 | 8.3754 | 14.0408 | 8.4026 | 64.60% | 76.50% | 73.36% | 67.10% | 70.39% | — | — | — | — | — | — |
| **Run A: 8D-MS-128 (5.2 QAT)** | **2.0625** | 9.1055 | 8.1449 | 13.7510 | 8.1703 | 63.10% | 77.15% | 76.60% | 70.00% | 71.71% | -0.2305 | +1.32 pp | 2.36M | 0.04% | 11.21 GiB | 110.8m |
| Run B: 4x K(4) [0-mul] (5.1 PTQ) | 2.0625 | 9.4866 | 8.4840 | 14.1605 | 8.4903 | 66.90% | 77.80% | 72.90% | 67.60% | 71.30% | — | — | — | — | — | — |
| **Run B: 4x K(4) [0-mul] (5.2 QAT)** | **2.0625** | 9.2247 | 8.2628 | 13.8518 | 8.2629 | 64.80% | 78.02% | 74.54% | 69.80% | 71.79% | -0.2212 | +0.49 pp | 2.36M | 0.02% | 11.21 GiB | 133.6m |
| Run C: 5x K(4) [0-mul] (5.1 PTQ) | 2.5625 | 8.1643 | 7.3442 | 12.8872 | 7.3437 | 67.10% | 78.29% | 78.96% | 71.40% | 73.94% | — | — | — | — | — | — |
| **Run C: 5x K(4) [0-mul] (5.2 QAT)** | **2.5625** | 8.0354 | 7.2325 | 12.6994 | 7.2356 | 65.80% | 78.40% | 81.14% | 72.80% | 74.54% | -0.1117 | +0.60 pp | 2.36M | 0.03% | 11.61 GiB | 205.6m |
| Run D: 3x K(4) [0-mul] (5.1 PTQ) | 1.5625 | 26.7734 | 23.5927 | 32.0875 | 22.9215 | 34.70% | 68.77% | 52.65% | 37.70% | 48.46% | — | — | — | — | — | — |
| **Run D: 3x K(4) [0-mul] (5.2 QAT)** | **1.5625** | 12.5543 | 11.0937 | 17.1998 | 11.1795 | 52.90% | 73.94% | 56.61% | 60.20% | 60.91% | -12.4990 | +12.45 pp | 2.62M | 0.02% | 10.79 GiB | 128.6m |
| `llama.cpp` IQ2_XXS (base GGUF) | 2.39 | — | 10.0522 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` IQ2_XS (base GGUF) | 2.59 | — | 8.2807 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q2_K (base GGUF) | 3.17 | — | 7.3194 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q2_K_static (base GGUF) | 3.17 | — | 8.3393 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q3_K_S (base GGUF) | 3.67 | — | 6.9444 | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `llama.cpp` Q4_K_M (base GGUF) | 4.92 | — | 6.2270 | — | — | — | — | — | — | — | — | — | — | — | — | — |

### Exported Qwen/Qwen2.5-7B QAT Checkpoints & Parity

| Run ID | Checkpoint Path | Parity L0 (FP32) | Cayley R2 | K4 CB Drift | Body GiB | Manifest SHA-256 (12) |
|---|---|---:|---|---:|---:|---|
| `s5_ms8d_2.06b_qat` | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_ms8d_2.06b_qat` | `0.0` | `True` | `0.020258` | 1.567 | `14f8dacf07cd` |
| `s5_k4_4st_2.06b_qat` | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_k4_4st_2.06b_qat` | `0.0` | `True` | `0.0` | 1.567 | `2902c14631e4` |
| `s5_k4_5st_2.56b_qat` | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_k4_5st_2.56b_qat` | `0.0` | `True` | `0.0` | 1.947 | `ab0a509bba45` |
| `s5_k4_3st_1.56b_qat` | `results/stage5/checkpoints/Qwen__Qwen2.5-7B/s5_k4_3st_1.56b_qat` | `0.0` | `True` | `0.0` | 1.187 | `f28db8c820ba` |

