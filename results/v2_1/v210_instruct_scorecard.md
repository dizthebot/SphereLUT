# SphereLUT v2.1.0 (`Qwen2.5-7B-Instruct` + Agentic Runtime) Canonical 5-Engine Scorecard

- **Generated UTC:** `2026-12-16T22:02:10.453647+00:00`
- **Semantic Lineage SHA-256:** `9d003f392bc6d761662cc8d710147bf3eb08e34e6847f98afbcd7ec32e860791`
- **Protocol:** Identical Qwen2.5-Instruct ChatML prompts across all 5 engines (`T = 0`, GSM8K `max_tokens=512`, IFEval `1024`, Tool-Calling `256`, CRANE `320`, 50-Schema `128`). Batched accuracy strictly separated from `B = 1` quiescent 5-repeat speed sweeps.

## 1. Canonical 5-Engine Instruct & Agent Accuracy (`N = 1,319` GSM8K, `N = 541` IFEval, `N = 64` Tool-Calling, `N = 64` CRANE, `N = 50` JSON)

| Engine | GSM8K (`1,319`) | IFEval Prompt Strict (`541`) | Tool-Calling Schema (`64`) | Tool-Calling Exact (`64`) | CRANE Recovery (`64`) | 50-Schema JSON (`50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 `Qwen2.5-7B-Instruct` (Ref)** | 0/1319 (0.00%) | 62/541 (11.46%) | 20/64 (31.25%) | 7/64 (10.94%) | 0.0% -> 0.0% (`+0.00 pp`) | 0/50 (0.00%) |
| **SphereLUT v2.1 (`5x K(4)`, 2.56 bpd, 0-mul)** | 1107/1319 (83.93%) | 352/541 (65.06%) | 64/64 (100.00%) | 60/64 (93.75%) | 0.0% -> 67.2% (`+67.19 pp`) | 48/50 (96.00%) |
| `llama.cpp i1-IQ2_XS` (2.30 GiB) | 1010/1319 (76.57%) | 346/541 (63.96%) | 59/64 (92.19%) | 52/64 (81.25%) | 4.7% -> 96.9% (`+92.19 pp`) | 50/50 (100.00%) |
| `llama.cpp i1-Q2_K` (2.81 GiB) | 1141/1319 (86.50%) | 380/541 (70.24%) | 59/64 (92.19%) | 58/64 (90.62%) | 1.6% -> 100.0% (`+98.44 pp`) | 50/50 (100.00%) |
| `llama.cpp i1-Q4_K_M` (4.36 GiB) | 1197/1319 (90.75%) | 396/541 (73.20%) | 58/64 (90.62%) | 54/64 (84.38%) | 7.8% -> 100.0% (`+92.19 pp`) | 50/50 (100.00%) |

## 2. Quiescent `B = 1` 5-Repeat Speedups (`n_boot = 5,000` Paired Cluster Bootstrap)

| Workload | Unspeculated 7B-Instruct (tok/s) | Speculative v2.1 Pair (tok/s) | Speedup | 95% CI | `p`-value | Greedy Mismatches |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| free_chatml | 139.24 | **210.27** | **1.510x** | `[1.462, 1.559]` | `0.00020` | **0** |
| json_crane | 146.31 | **235.81** | **1.612x** | `[1.553, 1.669]` | `0.00020` | **0** |
| tool_calling | 316.18 | **391.95** | **1.240x** | `[1.133, 1.343]` | `0.00020` | **0** |
