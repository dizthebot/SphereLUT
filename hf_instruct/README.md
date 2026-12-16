---
language:
- en
license: apache-2.0
base_model:
- Qwen/Qwen2.5-7B-Instruct
- Qwen/Qwen2.5-0.5B-Instruct
tags:
- spherelut
- qat
- speculative-decoding
- lattice-quantization
- qwen2.5
---

# SphereLUT Qwen2.5 Instruct Checkpoints (v2.1.0)

This repository contains the officially trained .slm (SphereLUT Model) checkpoints for SphereLUT v2.1.0. These checkpoints use Dequantization-Free Lattice-Native Quantization based on the Dual-Bent K(4) algebra.

## Included Models
- qwen25_7b_instruct_k4_5st_2.56b_qat.slm: Target model, Qwen2.5-7B-Instruct quantized to 5-stage K(4) (2.56 bpd).
- qwen25_0p5b_instruct_k4_8st_distill7b.slm: Draft model, Qwen2.5-0.5B-Instruct quantized to 8-stage K(4) (4.06 bpd), specifically distilled against the 7B target for high-acceptance speculative decoding.

## Verification
Please verify downloads against the provided SHA256SUMS.txt.

## Citation
If you use these models, please cite:
@misc{endres2026spherelut,
  author = {Endres, Jordan D.},
  title = {SphereLUT & Dual-Bent K(4): Dequantization-Free Lattice-Native LLM Runtime, Sparse-Logit Group STE QAT, and Lean 4.36.0 Formal Proofs},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25228920},
  url = {https://doi.org/10.5281/zenodo.25228920}
}
