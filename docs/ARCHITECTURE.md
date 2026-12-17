# SphereLUT (`v2.1.0`) Runtime CLI, Build Guide, Layout & Formal Proofs

Companion architectural and CLI reference to [`../README.md`](../README.md). Full benchmark tables, 5-engine Instruct/Agent scorecards, and ablations live in [`BENCHMARKS.md`](BENCHMARKS.md).

## Prebuilt Binaries & Building from Source

Prebuilt **Windows x64** and **Linux x64** (`portable` and `avx512`, bundling `spherelut-cli`, `spherelut-bench`, and `spherelut_sm89_decode.cu` with SHA-256 digests) plus the compiled PDF preprint are attached directly to the [**`v2.1.0` GitHub Release**](https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0).

**Linux / macOS (CMake — portable C++20 scalar by default, or AVX-512 via `-DSPHERELUT_NATIVE=ON` / `-DSPHERELUT_AVX512=ON`):**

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

> **CUDA GPU Architectures:** Dynamic NVRTC defaults to `sm_89` (Ada Lovelace) with zero CUDA Toolkit headers required (discovers `libcuda.so.1`/`nvcuda.dll` + Ollama/CUDA `libnvrtc.so`/`nvrtc64_130_0.dll`). Override the target architecture via `SPHERELUT_CUDA_ARCH=sm_86` (or `sm_90`, etc.) and NVRTC directory via `SPHERELUT_NVRTC_DIR`.

## CLI, HTTP Server, Speculative, Agentic Tool-Calling & Prefix-Cache Reference

Pre-quantized `.slm` binaries (`Apache-2.0`) are published across two HuggingFace repositories:
- **Base `Qwen2.5-7B`/`3B`/`0.5B` (6 checkpoints):** [`jdendres93/SphereLUT-Qwen2.5`](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5) ([`../hf/SHA256SUMS.txt`](../hf/SHA256SUMS.txt))
- **Instruct `Qwen2.5-7B-Instruct` `5x K(4)` + Distilled `0.5B-Instruct` `8x K(4)` Draft (`v2.1.0`):** [`jdendres93/SphereLUT-Qwen2.5-Instruct`](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5-Instruct) ([`../hf_instruct/SHA256SUMS.txt`](../hf_instruct/SHA256SUMS.txt))

```bash
# 1. Zero-Python streaming text generation (built-in Qwen2.5 BPE auto-discovers tokenizer.json)
./build/spherelut-cli --model qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt "The Nordstrom-Robinson code K(4) decomposes into" --n-predict 128

# 2. Interactive multi-turn ChatML REPL (persistent KV cache + optional --stop)
./build/spherelut-cli --model qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --backend cuda --head-mode mips10 --stop "</answer>" --chat

# 3. Local loopback OpenAI-compatible Agentic HTTP server (v2.1.0: tools, tool_choice,
#    parallel_tool_calls, role:"tool", stop, response_format, crane, opt-in --prefix-cache)
./build/spherelut-cli --model qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_instruct_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 \
  --prefix-cache --serve --host 127.0.0.1 --port 8080

# 4. Exact speculative + JSON-Schema / CRANE decoding (Natural-EOS CRANE cutoff + Jump-Forward F+D)
./build/spherelut-cli --model qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_instruct_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 \
  --crane --max-think-tokens 256 \
  --json-schema '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' \
  --prompt "Compute 12 + 5, then multiply by 3." --n-predict 320

# 5. Compile and self-check a JSON-Schema Canonical-BPE Byte-DFA on CPU (zero GPU)
./build/spherelut-cli --tokenizer tokenizer.json --grammar-check \
  --json-schema '{"type":"object","properties":{"ok":{"type":"boolean"},"count":{"type":"integer","minimum":1,"maximum":100000}},"required":["ok","count"],"additionalProperties":false}'

# 6. Exact token-ID JSON parity mode (backward compatible with v1.0.0)
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt-ids 151644,8948,198,2610 --n-predict 128

# 7. Built-in benchmark suite (WMMA Tensor-Core prefill for BT >= 32 + Split-S kvhist20)
./build/spherelut-bench --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 \
  --contexts 128,1024,4096,16384 --tg 128 --pp 512 --repeats 5
```

### Key `v2.1.0` Agentic Runtime Flags & OpenAI Endpoints

- **OpenAI `/v1/chat/completions` (`runtime/http_server.hpp`):** Supports `tools` (JSON-Schema function definitions), `tool_choice` (`"auto"`, `"required"`, `"none"`, or named `{"type":"function","function":{"name":"..."}}`), `parallel_tool_calls` (`true`/`false`), multi-turn `role: "tool"` messages, `stop` sequences (up to 4, UTF-8 safe SSE holdback), `response_format` (`json_schema`/`json_object`), and `crane` (`<think>...</think>` with Natural-EOS cutoff into constrained JSON/tool phase). Rejects malformed/unsupported `$ref` tool schemas, DFA state explosions (`> 4,096` states), and simultaneous `tools` + `response_format` fail-closed with HTTP `400`.
- **Opt-In Zero-VRAM LCP Prefix KV Cache (`--prefix-cache`):** Disabled by default (`kv_prefix_reused_tokens = 0`) for strict per-request isolation; when enabled, synchronizes longest-common-prefix KV reuse across both target and draft engines (`28.78×` TTFT reduction on 4-turn `2,771`-token prompts, with bit-exact partial-LCP stale-tail rollback verified by Lean `T5a`).
- **Exact `O(log10)` Integer Bounds & RFC 8259 Width Cap (`runtime/grammar_engine.hpp`):** Compiles arbitrary JSON-Schema integer `minimum`/`maximum` bounds into exact decimal digit-range DFAs and caps unbounded integer fields to 16 digits (IEEE-754 / RFC 8259 safe-integer width) to eliminate greedy digit-loop truncation.
- **Ablation Flags:** `--no-jump-forward` and `--no-sparse-lm-head` isolate Jump-Forward, sparse active-row BF16 `lm_head`, and speculative draft lift in both CLI and `--serve` modes.

## Repository Layout

| Directory | Contents | License |
| :--- | :--- | :--- |
| [`../runtime/`](../runtime/) | Zero-Python C++20 engine (`slm_format.hpp` + SHA-NI, AVX-512 + scalar CPU, dynamic NVRTC `sm_89` CUDA + WMMA + Split-S `kvhist20` + batch-4/8-stage verify, 7-phase agentic `grammar_engine.hpp`, `spec_decoder.hpp`, `bpe_tokenizer.hpp`, `sampler.hpp`, OpenAI `http_server.hpp`, CLI/bench) | `MIT OR Apache-2.0` |
| [`../lean/`](../lean/) | 26 `Init/Std`-only Lean 4.36.0 theorems (`DualBentK4Proof.lean`, `RmsRescalingProof.lean`, `SpecGrammarProof.lean` T1–T5b) + 5 failing negative controls in `lean/neg/` | `MIT OR Apache-2.0` |
| [`../src/lattice_llm/`](../src/lattice_llm/) | Codebooks (`K4` up to 8 stages), Paley/Cayley rotations, Block-LDLQ, Sparse-Logit Group STE QAT, `OptLR32` MIPS, `kvhist20`, `ifeval_checkers.py`, `anytime_guard.py` | `MIT OR Apache-2.0` |
| [`../scripts/`](../scripts/) | Stage 0–6 & v2.1 Instruct QAT/distillation pipelines, `.slm` exporter, zero-leakage holdout/corpus builder, 5-engine Instruct/Agent evaluator, quiescent sweeps, `MicroOre v2` Z3 `--serve` harness, 128-token parity harness | `MIT OR Apache-2.0` |
| [`../tests/`](../tests/) | Unit, math, QAT, streaming, Canonical-BPE grammar/speculative/CRANE/agentic tool-calling/prefix-cache CPU+CUDA, BPE/HTTP server, and bare-env runtime parity tests (`pytest`) | `MIT OR Apache-2.0` |
| [`../cpu/`](../cpu/), [`../cuda/`](../cuda/) | Stage 4 bare-metal Zen 5 AVX-512 and Cold-L2 `sm_89` silicon microbenchmarks | `MIT OR Apache-2.0` |
| [`../results/`](../results/) | Trained spherical codebooks (`codebooks_trained/`, `codebooks_base/`), raw Stage 0–5 scorecards, `results/v2/` Triple-Gate logs, and `results/v2_1/` 5-engine Instruct/Agent scorecards & quiescent sweep JSONs | `CC0-1.0` |
| [`../paper/`](../paper/) | Self-contained 2-column LaTeX preprint source (`paper/main.tex`, `paper/jdendres-report.sty`, `paper/assets/`) | `CC-BY-4.0` |
| [`../hf/`](../hf/), [`../hf_instruct/`](../hf_instruct/) | Apache-2.0 HuggingFace model cards and SHA-256 manifests for base (`SphereLUT-Qwen2.5`) and Instruct (`SphereLUT-Qwen2.5-Instruct`) `.slm` checkpoints | `Apache-2.0` |

## Lean 4.36.0 Verification Suite (26 Theorems + 5 Negative Controls)

Zero Mathlib, zero `sorry`, zero `native_decide`, zero custom axioms:

```bash
cd lean && lake build
lake env lean -D warningAsError=true -D warn.sorry=true DualBentK4Proof.lean
lake env lean -D warningAsError=true -D warn.sorry=true RmsRescalingProof.lean
lake env lean -D warningAsError=true -D warn.sorry=true SpecGrammarProof.lean
! lake env lean neg/neg_false_kerdock_dim3.lean
! lake env lean neg/neg_false_mse_order.lean
! lake env lean neg/neg_false_ratio_mismatch_draft.lean
! lake env lean neg/neg_false_jump_across_branch.lean
! lake env lean neg/neg_false_prefix_mismatch_reuse.lean
```
