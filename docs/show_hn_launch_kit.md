# Show HN Launch Kit: SphereLUT v2.1.0

## Title (<=80 chars)
Show HN: SphereLUT 2.1 - 250+ tok/s Dequantization-Free Lattice LLM Runtime

## Maker Comment
Hi HN, I'm Jordan.

A few weeks ago I released SphereLUT v1 to show that we can run LLMs without unpacking weights to floating point, using Kerdock code K(4) lookup tables. Since then, I've implemented speculative decoding (SpecGrammarLUT) and formal JSON-Schema grammar constraints.

With **v2.1.0**, I've finalized the QAT (Quantization-Aware Training) pipeline on the **Qwen2.5-7B-Instruct** and **0.5B-Instruct** checkpoints. We now have a mathematically verified, speculative-decoding-ready system that runs completely dequantization-free on an RTX 4070 Ti SUPER at ~250+ tokens/second. The 0.5B draft model is specifically distilled (8x K(4)) to match the 7B target (5x K(4)), giving a high acceptance rate >70%. 

I'd love for you to try it out on your own hardware! Pre-built Windows and Linux binaries are attached to the release, along with the Qwen2.5-Instruct .slm models on HuggingFace.

Everything from the Python QAT pipeline to the zero-dependency C++20/CUDA NVRTC runtime and Lean 4 formal proofs is open sourced (MIT/Apache 2).

Code & Binaries: https://github.com/inSeas0n/SphereLUT
Paper/Preprint: attached to the repo and Zenodo

Would love to hear your thoughts on replacing MATMULs with boolean LUTs!
