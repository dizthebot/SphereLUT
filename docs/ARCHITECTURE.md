# SphereLUT (`v2.0.0`) Runtime CLI, Build Guide, Layout & Formal Proofs

Companion architectural and CLI reference to [`../README.md`](../README.md). Full benchmark tables and ablations live in [`BENCHMARKS.md`](BENCHMARKS.md).

## Prebuilt Binaries & Building from Source

Prebuilt **Windows x64** and **Linux x64** (`portable` and `avx512`, bundling `spherelut-cli`, `spherelut-bench`, and `spherelut_sm89_decode.cu` with SHA-256 digests) plus the compiled 9-page PDF preprint are attached directly to the [**`v2.0.0` GitHub Release**](https://github.com/inSeas0n/SphereLUT/releases/tag/v2.0.0).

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

## CLI, HTTP Server, Speculative & JSON-Schema/CRANE Reference

Pre-quantized `.slm` binaries (five Stage 5.2 QAT `7B`/`3B` models + the `0.6977 GiB` distilled `0.5B 8x K(4)` draft) + `tokenizer.json` (`Apache-2.0`, derived from `Qwen/Qwen2.5-7B`, `3B`, & `0.5B`, SHA-256 checksummed in [`../hf/SHA256SUMS.txt`](../hf/SHA256SUMS.txt)) are published at [`jdendres93/SphereLUT-Qwen2.5`](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5).

```bash
# 1. Zero-Python streaming text generation (built-in Qwen2.5 BPE auto-discovers tokenizer.json)
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt "The Nordstrom-Robinson code K(4) decomposes into" --n-predict 128

# 2. Interactive multi-turn ChatML REPL (persistent KV cache)
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --head-mode mips10 --chat

# 3. Local loopback OpenAI-compatible HTTP server (GET /v1/models, POST /v1/chat/completions + SSE)
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --head-mode mips10 --serve --host 127.0.0.1 --port 8080

# 4. Exact speculative + JSON-Schema / CRANE decoding (v2.0 SpecGrammarLUT)
./build/spherelut-cli --model qwen25_7b_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 \
  --crane --max-think-tokens 256 \
  --json-schema '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' \
  --prompt "Compute 12 + 5, then multiply by 3." --n-predict 320

# 5. Compile and self-check a JSON-Schema Canonical-BPE Byte-DFA on CPU (zero GPU)
./build/spherelut-cli --tokenizer tokenizer.json --grammar-check \
  --json-schema '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'

# 6. Exact token-ID JSON parity mode (backward compatible with v1.0.0)
./build/spherelut-cli --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 --verify-sha256 \
  --prompt-ids 151644,8948,198,2610 --n-predict 128

# 7. Built-in benchmark suite (WMMA Tensor-Core prefill for BT >= 32 + Split-S kvhist20)
./build/spherelut-bench --model qwen25_7b_k4_4st_2.06b_qat.slm \
  --backend cuda --kv-mode fp16 --head-mode mips10 \
  --contexts 128,1024,4096,16384 --tg 128 --pp 512 --repeats 5
```

## Repository Layout

| Directory | Contents | License |
| :--- | :--- | :--- |
| [`../runtime/`](../runtime/) | Zero-Python C++20 engine (`slm_format.hpp` + SHA-NI, AVX-512 + scalar CPU, dynamic NVRTC `sm_89` CUDA + WMMA + Split-S `kvhist20` + batch-4/8-stage verify, `grammar_engine.hpp`, `spec_decoder.hpp`, `bpe_tokenizer.hpp`, `sampler.hpp`, `http_server.hpp`, CLI/bench) | `MIT OR Apache-2.0` |
| [`../lean/`](../lean/) | 20 `Init/Std`-only Lean 4.36.0 theorems (`DualBentK4Proof.lean`, `RmsRescalingProof.lean`, `SpecGrammarProof.lean`) + 4 negative controls in `lean/neg/` | `MIT OR Apache-2.0` |
| [`../src/lattice_llm/`](../src/lattice_llm/) | Codebooks (`K4` up to 8 stages), Paley/Cayley rotations, Block-LDLQ, Sparse-Logit Group STE QAT, `OptLR32` MIPS, `kvhist20` | `MIT OR Apache-2.0` |
| [`../scripts/`](../scripts/) | Stage 0–6 pipelines, `.slm` exporter, 0.5B draft distillation, KG0/Branch 1C/Triple-Gate sweeps, `MicroOre v2` Z3 `--serve` harness, 128-token parity harness, HF upload helper | `MIT OR Apache-2.0` |
| [`../tests/`](../tests/) | Unit, math, QAT, streaming, Canonical-BPE grammar/speculative/CRANE CPU+CUDA, BPE/HTTP server, and bare-env runtime parity tests (`pytest`) | `MIT OR Apache-2.0` |
| [`../cpu/`](../cpu/), [`../cuda/`](../cuda/) | Stage 4 bare-metal Zen 5 AVX-512 and Cold-L2 `sm_89` silicon microbenchmarks | `MIT OR Apache-2.0` |
| [`../results/`](../results/) | Trained spherical codebooks (`codebooks_trained/`, `codebooks_base/`), raw Stage 0–5 scorecards, and `results/v2/` KG0/Branch 1C/Triple-Gate/`MicroOre v2` JSON logs | `CC0-1.0` |
| [`../paper/`](../paper/) | arXiv-ready LaTeX preprint source (`paper/main.tex`) | `CC-BY-4.0` |
| [`../hf/`](../hf/) | Apache-2.0 HuggingFace model card and SHA-256 manifest for the 6 `.slm` binaries (5 Stage 5.2 QAT + 0.5B distilled `8x K(4)` draft) | `Apache-2.0` |

## Lean 4.36.0 Verification Suite (20 Theorems + 4 Negative Controls)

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
```
