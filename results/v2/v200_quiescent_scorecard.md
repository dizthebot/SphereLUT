# SphereLUT v2 (`SpecGrammarLUT`) Quiescent Triple-Gate Scorecard

- **Timestamp (UTC):** `2026-12-15T06:50:44.084682+00:00`
- **Model:** `C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm\qwen25_7b_k4_5st_2.56b_qat.slm`
- **Winning Spec Mode:** `{'mode': 'speculative_pair', 'draft_model': 'C:\\Antigravity\\SphereLUT\\results\\v2\\qwen25_0p5b_k4_8st_distill7b.slm', 'draft_stages': 0, 'draft_layers': 0, 'draft_kappa': 'rms', 'draft_k': 2, 'head_mode': 'fp16', 'draft_head_mode': 'mips10', 'kv_mode': 'fp16'}`
- **Repeats:** `5` | **Paired Cluster Bootstrap:** `n_boot = 5,000`

## 1. Quiescent Wall Speedup vs `SphereLUT v1.1`

| Suite | `v1.1` (tok/s) | `v2` Fused `F+D` (tok/s) | Speedup | 95% CI | p-value | Greedy Mismatches |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Free-Text (32 prompts) | 157.53 | 236.82 | **1.503x** | [1.436, 1.572] | 0.00020 | 0 |
| Structured JSON+CRANE (Fused `F+D`) | 141.37 | 256.20 | **1.812x** | [1.769, 1.863] | 0.00020 | 0 |
| Structured JSON+CRANE (Ablation: Immediate-Prefill `F`) | 141.37 | 251.62 | 1.780x | [1.733, 1.835] | 0.00020 | 0 |

## 2. Quiescent Head-to-Head vs `llama.cpp --json-schema` (`Qwen2.5-7B`)

| Engine / Quant | File (GiB) | Free-Text (tok/s) | Structured JSON (tok/s) | Valid JSON |
| :--- | ---: | ---: | ---: | ---: |
| **SphereLUT v2 (`5x K(4)`, 2.56 bpd, 0-mul)** | 4.05 | **236.82** | **260.83** | **100.0%** |
| `llama.cpp IQ2_XS` | 2.30 | 193.20 | 83.48 | 100.0% |
| `llama.cpp Q2_K` | 2.81 | 177.91 | 75.52 | 100.0% |
| `llama.cpp Q4_K_M` | 4.36 | 126.02 | 71.63 | 100.0% |

## 3. 50-Schema Live End-to-End Compliance & Canonical BPE

- **Valid JSON:** `50/50` (`100.0%`)
- **Non-Canonical BPE Emissions:** `0`

## 4. Locked CRANE Benchmark (`N = 64` Held-Out Multi-Step Tasks, `max_think_tokens = 256`)

- **Strict Answer-First JSON Accuracy:** `4/64` (`6.25%`)
- **CRANE Phased Reasoning Accuracy:** `62/64` (`96.88%`)
- **Accuracy Recovery:** **`+90.62 pp`** (95% CI `[82.81, 96.88]`, `p = 0.00020`)
