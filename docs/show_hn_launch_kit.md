# Show HN Launch Kit - SphereLUT

Submission policy: Show HN only (GitHub repository URL). No version numbers in title; plain HN text in Maker Comment (zero bold/headers/tables/em-dashes).

## Submission Metadata

- **URL:** `https://github.com/inSeas0n/SphereLUT`
- **Title (73 chars):** `Show HN: SphereLUT - Zero-multiply K(4) LUT LLM runtime in zero-dep C++20`

## Maker Comment (Plain HN Text, 89 words)

Hi HN,

I built SphereLUT, a zero-dep C++20 LLM runtime (CUDA/AVX-512) that replaces weight dequantization and float multiplies with activation Walsh-Hadamard transforms and Kerdock K(4) lookup-table adds. On an RTX 4070 Ti SUPER, Qwen2.5-7B-Instruct with 0.5B speculative drafting, DFA masking, and prefix KV reuse hits 384.7 tok/s on tool-calling (2.05x-3.13x llama.cpp), 28.8x lower multi-turn TTFT, and 93.8% exact tool accuracy vs. 92.2% BF16, with 26 Lean 4 proofs.

Limits: sub-2-bit PTQ and self-speculation failed; long-prompt prefill still trails cuBLAS. How are others handling BPE boundary splits for local tool-calling?

---

*Independent research by Jordan D. Endres; not affiliated with or endorsed by Google LLC, Google DeepMind, or Springer Nature / Nature Portfolio.*
