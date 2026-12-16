<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="SphereLUT and Dual-Bent K(4): Dequantization-Free Lattice-Native LLM Runtime" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/SphereLUT/releases/tag/v2.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/SphereLUT?style=flat-square&color=01AD57&label=Release" alt="Release v2.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25228920"><img src="https://img.shields.io/badge/v2.0.0_DOI-10.5281%2Fzenodo.25228920-01AD57?style=flat-square" alt="v2.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/SphereLUT/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/SphereLUT/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT_OR_Apache--2.0-01AD57?style=flat-square" alt="License: MIT OR Apache-2.0"></a>
  <a href="https://jordanendres.com/spherelut"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-3085FF?style=flat-square" alt="Interactive Explorer"></a>
  <a href="https://huggingface.co/jdendres93/SphereLUT-Qwen2.5"><img src="https://img.shields.io/badge/HuggingFace-SphereLUT--Qwen2.5-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace Checkpoints"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# SphereLUT & SpecGrammarLUT (`v2.0.0`)

**SphereLUT** is a dequantization-free lattice-native LLM architecture, QAT pipeline, and standalone zero-Python C++20 runtime (`CUDA sm_89` dynamic NVRTC + `Zen 5 AVX-512` + portable scalar) that evaluates algebraic Kerdock `K(4)` weights via compact per-token lookup tables with zero floating-point weight multiplications ([9-page Preprint PDF](https://jordanendres.com/papers/spherelut.pdf)). In `v2.0.0` (`SpecGrammarLUT`), pairing `Qwen2.5-7B 5x K(4)` with a `0.70 GiB` distilled `0.5B 8x K(4)` draft, Canonical-BPE Byte-DFA masking, Jump-Forward `F+D`, and CRANE reasoning delivers `260.83 tok/s` structured JSON (`3.12×–3.64×` `llama.cpp`) with 20 Lean 4.36.0 proofs.

### Key Verified Results (`Qwen2.5-7B` & `3B`, RTX 4070 Ti SUPER & Ryzen 7 9800X3D)

| Benchmark / Gate | Baseline (`llama.cpp b12987` / `v1.1`) | **SphereLUT `v2.0.0`** | Measured Gain / Verdict |
| :--- | :--- | :--- | :--- |
| **`7B 3x K(4)` QAT** (`1.5625 bpd`, 0-mul) | `IQ2_XXS`: `188.3` GPU / `17.5` CPU | **`304.87` GPU / `39.72` CPU tok/s** (`1.19 GiB` body) | **`1.62×` GPU · `2.27×` CPU** |
| **`7B 4x K(4)` QAT** (`2.0625 bpd`, 0-mul) | `IQ2_XS`: `171.3` GPU · `8.2807` WT2 | **`249.24` GPU / `31.35` CPU · `8.2628` WT2** | **`+45.5%` speed & better PPL (`2.23×` `Q4_K_M`)** |
| **`7B 5x K(4)` QAT** (`2.5625 bpd`, 0-mul) | `Q2_K`: `164.0` GPU · `7.3194` WT2 | **`215.21` GPU / `25.94` CPU · `7.2325` WT2** | **`+31.2%` speed · `-0.0869` PPL (`-19%` bits)** |
| **`3B 8D-MS-128` QAT** (`2.0625 bpd`) | `IQ2_XS`: `257.0` GPU / `40.1` CPU | **`374.49` GPU / `72.59` CPU tok/s** (`0.785 GiB` RAM) | **`1.46×` GPU · `1.81×` CPU · `10.66` WT2** |
| **v2 Speculative Free-Text & JSON-Only** | `v1.1`: `157.5` / `llama.cpp`: `71.6–83.5` | **`236.82` free-text · `260.83` JSON tok/s** (`3.85 GiB`) | **`1.503×` free · `3.12×–3.64×` JSON (`50/50` valid)** |
| **v2 Locked CRANE (`N=64`) & Z3 `--serve`** | Strict JSON: `4/64` (`6.25%`) | **`62/64` (`96.88%`) CRANE · `4/4` `TRUSTED` Z3** | **`+90.62 pp` (`p=0.0002`) · `0` non-canonical BPE** |
| **Autoregressive Parity & Formal Proofs** | Live FP32 PyTorch | **`16/16` exact 128-tok · `20` Lean 4.36 + `4` neg** | **`100%` greedy parity · `0` `sorryAx` / axioms** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-runtime-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/pareto-runtime-light.svg">
    <img alt="SphereLUT Stage 5.3 GPU and CPU Pareto Frontier vs llama.cpp" src="assets/pareto-runtime-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Build standalone zero-Python C++20 runtime (or download prebuilt binaries from v2.0.0 Release)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPHERELUT_NATIVE=ON
cmake --build build -j 4

# 2. Run speculative JSON-Schema + CRANE decoding (checkpoints on HuggingFace: jdendres93/SphereLUT-Qwen2.5)
./build/spherelut-cli --model qwen25_7b_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_k4_8st_distill7b.slm --draft-k 2 --backend cuda --head-mode fp16 \
  --crane --json-schema '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' \
  --prompt "Compute 12 + 5, then multiply by 3." --n-predict 320

# 3. Verify all 20 Lean 4.36.0 theorems + 4 failing negative controls + pytest suite
cd lean && lean -D warningAsError=true -D warn.sorry=true DualBentK4Proof.lean && cd ..
pytest tests/ -q
```

## Deep-Dive Documentation

- **Full Benchmarks, Ablations & Trade-Offs:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — 14-row Stage 5.3 GPU/CPU table, 7-row `v2.0.0` Triple-Gate table, Stage 2 PTQ & KG0 honest falsifications, and remaining trade-offs.
- **CLI Reference, Build Guide & Layout:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Prebuilt releases, Windows MSVC build, NVRTC env vars, ChatML/OpenAI HTTP server examples, directory layout, and Lean commands.
- **Release Notes:** [`docs/v2.0.0_release_notes.md`](docs/v2.0.0_release_notes.md) · [`docs/v1.1.0_release_notes.md`](docs/v1.1.0_release_notes.md).
- **Preprint, Checkpoints & Agent Index:** [`paper/main.tex`](paper/main.tex) · [9-Page Preprint PDF](https://jordanendres.com/papers/spherelut.pdf) · [HuggingFace `SphereLUT-Qwen2.5`](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5) ([`hf/SHA256SUMS.txt`](hf/SHA256SUMS.txt)) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · Concept DOI [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960).

<details>
<summary>BibTeX Citation (SphereLUT v2.0.0)</summary>

```bibtex
@software{endres2026spherelut,
  author       = {Jordan D. Endres},
  title        = {SphereLUT and SpecGrammarLUT: Dequantization-Free K(4) Lattice-Native LLM Runtime, Speculative Pairing, Canonical-BPE Constrained Decoding, and Lean 4.36.0 Proofs},
  year         = {2026},
  month        = dec,
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25228920},
  url          = {https://doi.org/10.5281/zenodo.25228920}
}
```

</details>

## Licensing & Attribution

- **Code, Runtime, Tests & Lean 4 Proofs:** **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). **Codebooks & Benchmarks** (`results/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Paper** (`paper/`): **CC-BY-4.0** ([LICENSE-PAPER-CCBY4](LICENSE-PAPER-CCBY4)). **Derived Qwen2.5 `.slm` Checkpoints** (`hf/`): **Apache-2.0**.
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, and manuscript drafts are developed with AI assistance (Gemini 4 Neon xHigh); all mathematical statements, Lean 4 / Z3 proofs, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
