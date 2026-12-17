# Show HN Launch Kit - SphereLUT

Submission policy: Show HN only (GitHub repository URL). No version numbers in title; plain HN text in Maker Comment (zero bold/headers/tables/em-dashes).

## Submission Metadata

- **URL:** `https://github.com/inSeas0n/SphereLUT`
- **Title (73 chars):** `Show HN: SphereLUT - Zero-multiply K(4) LUT LLM runtime in zero-dep C++20`

## Maker Comment (Plain HN Text, 106 words)

Hi HN,

I built SphereLUT, a zero-dependency C++20 LLM runtime (CUDA/AVX-512) with zero floating-point weight multiplies.

Instead of dequantizing weights, each token applies 16-point Walsh-Hadamard transforms to activations so linear layers become Kerdock K(4) lookup-table gathers and adds.

On an RTX 4070 Ti SUPER, Qwen2.5-7B-Instruct with speculative 0.5B drafting, DFA grammar masking, and prefix KV reuse hits 384.7 tok/s on tool-calling (2.05x-3.13x llama.cpp) and 28.8x lower multi-turn TTFT. Exact tool accuracy is 93.8% vs. 92.2% BF16, with 26 Lean 4 proofs.

Limits: sub-2-bit PTQ and self-speculation failed, and long-prompt prefill still trails cuBLAS.

How are others handling BPE boundary splits in local tool-calling?

---

*Independent research by Jordan D. Endres; not affiliated with or endorsed by Google LLC, Google DeepMind, or Springer Nature / Nature Portfolio.*
