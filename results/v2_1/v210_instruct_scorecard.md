# SphereLUT v2.1.0 (`Qwen2.5-7B-Instruct` + Agentic Runtime) Canonical 5-Engine Scorecard

- **Generated UTC:** `2026-12-17T03:52:59.472366+00:00`
- **Semantic Lineage SHA-256:** `9d003f392bc6d761662cc8d710147bf3eb08e34e6847f98afbcd7ec32e860791`
- **Protocol:** Identical Qwen2.5-Instruct ChatML prompts across all 5 engines (`T = 0`, GSM8K `max_tokens=512`, IFEval `1024`, Tool-Calling `256`, CRANE `320`, 50-Schema `128`). Batched accuracy strictly separated from `B = 1` quiescent 5-repeat speed sweeps.

## 1. Canonical 5-Engine Instruct & Agent Accuracy (`N = 1,319` GSM8K, `N = 541` IFEval, `N = 64` Tool-Calling, `N = 64` CRANE, `N = 50` JSON)

| Engine | GSM8K (`1,319`) | IFEval Prompt Strict (`541`) | Tool-Calling Schema (`64`) | Tool-Calling Exact (`64`) | CRANE Recovery (`64`) | 50-Schema JSON (`50`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 `Qwen2.5-7B-Instruct` (Ref)** | 1202/1319 (91.13%) | 393/541 (72.64%) | 62/64 (96.88%) | 59/64 (92.19%) | 6.2% -> 100.0% (`+93.75 pp`) | 39/50 (78.00%) |
| **SphereLUT v2.1 (`5x K(4)`, 2.56 bpd, 0-mul)** | 1107/1319 (83.93%) | 352/541 (65.06%) | 64/64 (100.00%) | 60/64 (93.75%) | 0.0% -> 96.9% (`+96.88 pp`) | 50/50 (100.00%) |
| `llama.cpp i1-IQ2_XS` (2.30 GiB) | 1010/1319 (76.57%) | 346/541 (63.96%) | 59/64 (92.19%) | 52/64 (81.25%) | 3.1% -> 71.9% (`+68.75 pp`) | 50/50 (100.00%) |
| `llama.cpp i1-Q2_K` (2.81 GiB) | 1141/1319 (86.50%) | 380/541 (70.24%) | 59/64 (92.19%) | 58/64 (90.62%) | 1.6% -> 100.0% (`+98.44 pp`) | 50/50 (100.00%) |
| `llama.cpp i1-Q4_K_M` (4.36 GiB) | 1197/1319 (90.75%) | 396/541 (73.20%) | 58/64 (90.62%) | 54/64 (84.38%) | 14.1% -> 100.0% (`+85.94 pp`) | 50/50 (100.00%) |

## 2. Quiescent `B = 1` 5-Repeat Speedups (`n_boot = 5,000` Paired Cluster Bootstrap)

| Workload | Plain 7B-Instruct (tok/s) | JF-Only 7B (tok/s) | Speculative v2.1 Pair (tok/s) | Full Speedup vs Plain | Marginal Spec Lift vs JF | 95% CI (Full) | `p`-value | Greedy Mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| free_chatml | 143.65 | 143.39 | **213.22** | **1.484x** | 1.487x | `[1.437, 1.534]` | `0.00020` | **0** |
| json_crane | 155.15 | 161.49 | **248.98** | **1.605x** | 1.542x | `[1.581, 1.631]` | `0.00020` | **0** |
| tool_calling | 150.12 | 326.90 | **384.71** | **2.562x** | 1.177x | `[2.471, 2.695]` | `0.00020` | **0** |
