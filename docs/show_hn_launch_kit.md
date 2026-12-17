# Show HN Launch Kit - SphereLUT

Submission policy: Show HN only (GitHub repository URL). No version numbers in title; plain HN text in Maker Comment (zero bold/headers/tables/em-dashes).

## Submission Metadata

- **URL:** `https://github.com/inSeas0n/SphereLUT`
- **Title (76 chars):** `Show HN: SphereLUT - Zero-multiply K(4) LUT LLM runtime in zero-dep C++20`

## Maker Comment (Plain HN Text, ~205 words)

Hi HN,

Single-batch local LLM decoding is bottlenecked by DRAM bandwidth, and once you add JSON-Schema or OpenAI tool-calling constraints, conventional quantizers still unpack weights into floats for FMA while paying per-token grammar overhead on every step.

I built SphereLUT, a standalone zero-Python C++20 runtime (dynamic NVRTC CUDA sm_89 and Zen 5 AVX-512, zero external DLLs) that replaces weight dequantization with 16-D Kerdock K(4) spherical-code lookup tables. Each 16-D activation block runs eight 16-point Walsh-Hadamard transforms once per token, turning linear layers into pure table gathers and additions with zero floating-point weight multiplications. On top of that, I paired Qwen2.5-7B-Instruct (5x K(4), 2.56 bpd) with a 0.70 GiB distilled 0.5B draft, Canonical-BPE Byte-DFA masking, Jump-Forward verification, CRANE phased reasoning, and an opt-in zero-VRAM prefix KV cache. On an RTX 4070 Ti SUPER this hits 384.7 tok/s on OpenAI tool-calling (2.05x-3.13x standalone llama.cpp), 28.8x lower multi-turn TTFT, 100% schema compliance, and 93.8% exact tool accuracy (beating exact BF16 at 92.2% and all llama.cpp quants), backed by 26 Init/Std-only Lean 4 proofs.

Two things failed honestly along the way and shaped the design: symmetric sub-2-bit W+A PTQ blew up across 91 runs, and truncated-stage self-speculation topped out at 0.72x even after Matryoshka QAT. Long prompt prefill also still trails llama.cpp's cuBLAS GEMM.

Curious how others here handle Canonical-BPE boundary splits and multi-turn KV prefix reuse in local tool-calling runtimes.

---

*Independent research by Jordan D. Endres; not affiliated with or endorsed by Google LLC, Google DeepMind, or Springer Nature / Nature Portfolio.*
