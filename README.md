<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="SphereLUT and Dual-Bent K(4): Dequantization-Free Lattice-Native LLM Runtime" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/SphereLUT/releases/tag/v2.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/SphereLUT?style=flat-square&color=01AD57&label=Release" alt="Release v2.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25168960"><img src="https://img.shields.io/badge/Concept_DOI-10.5281%2Fzenodo.25168960-01AD57?style=flat-square" alt="Concept DOI"></a>
  <a href="https://github.com/inSeas0n/SphereLUT/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/SphereLUT/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/License-MIT_OR_Apache--2.0-01AD57?style=flat-square" alt="License: MIT OR Apache-2.0"></a>
  <a href="https://jordanendres.com/spherelut"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-3085FF?style=flat-square" alt="Interactive Explorer"></a>
  <a href="https://huggingface.co/jdendres93/SphereLUT-Qwen2.5-Instruct"><img src="https://img.shields.io/badge/HuggingFace-Qwen2.5--Instruct-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace Instruct Checkpoints"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`relu-cone-packing`](https://github.com/inSeas0n/relu-cone-packing) · [Agent Index](llms.txt) · [All 16 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# SphereLUT & SpecGrammarLUT (`v2.1.0`)

**SphereLUT** is a zero-Python C++20 lattice-native LLM runtime (`CUDA sm_89` NVRTC + `Zen 5 AVX-512` + scalar) evaluating Kerdock `K(4)` weights via lookup tables with zero floating-point weight multiplications ([Preprint PDF](https://jordanendres.com/papers/spherelut.pdf)). In `v2.1.0`, pairing `Qwen2.5-7B-Instruct 5x K(4)` (`2.56 bpd`) with a `0.70 GiB` distilled `0.5B-Instruct 8x K(4)` draft, OpenAI `tools`/`tool_choice`, opt-in `--prefix-cache`, Canonical-BPE Byte-DFA + Jump-Forward `F+D`, and Natural-EOS CRANE reaches `384.7 tok/s` tool-calling (`2.05×–3.13×` `llama.cpp`), `28.78×` lower TTFT, and `93.75%` exact tool accuracy with 26 Lean 4.36.0 proofs.

### Key Verified Results (RTX 4070 Ti SUPER & Ryzen 7 9800X3D)

| Benchmark / Gate | Baseline (`llama.cpp b12987` / Plain 7B) | **SphereLUT `v2.1.0`** | Verdict |
| :--- | :--- | :--- | :--- |
| **`7B-Instruct` Tools (`64`)** | `BF16`: `96.9%` / `92.2%` · `llama.cpp`: `81–91%` | **`64/64` (`100%`) sch · `60/64` (`93.75%`) exact** | **Beats BF16 & `llama.cpp` · `0` bad BPE** |
| **`7B-Instruct` Speed (`B=1`)** | Plain: `150.1` / `llama.cpp`: `123.0–187.5` | **`384.7` tools · `249.0` JSON+CRANE · `213.2` chat** | **`2.56×` plain (`2.05–3.13×` `llama.cpp`)** |
| **4-Turn `--prefix-cache`** | Cache OFF: `1,907.8 ms` (`2,771` tok) | **`66.3 ms` prefill (`0 B` extra VRAM)** | **`28.78×` TTFT (`p=0.0002`) · Lean T5a** |
| **`7B-Instruct` Reasoning** | `IQ2_XS`: `76.6%` GSM8K · `64.0%` IFEval · `71.9%` CRANE | **`83.93%` GSM8K · `65.06%` IFEval · `96.88%` CRANE** | **`+7.36 pp` GSM8K · `+96.9 pp` · `50/50` JSON** |
| **Base `7B` `3x/4x/5x K(4)`** | `IQ2_XXS`/`XS`/`Q2_K`: `164–188` GPU / `16–20` CPU | **`304.9` / `249.2` / `215.2` GPU · `39.7–25.9` CPU** | **`1.31–1.62×` GPU · `260.8` base JSON (`3.64×`)** |
| **Base `3B 8D-MS-128`** | `IQ2_XS`: `257.0` GPU / `40.1` CPU | **`374.49` GPU / `72.59` CPU tok/s** (`0.785 GiB`) | **`1.46×` GPU · `1.81×` CPU · `10.66` WT2** |
| **Parity, Z3 & Proofs** | FP32 PyTorch & MicroOre v2 Z3 | **`16/16` 128-tok · `4/4` Z3 · `26` Lean + `5` neg** | **`100%` greedy parity · `0` `sorryAx`** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pareto-runtime-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/pareto-runtime-light.svg">
    <img alt="SphereLUT Stage 5.3 GPU and CPU Pareto Frontier vs llama.cpp" src="assets/pareto-runtime-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Build zero-Python C++20 runtime (or download v2.1.0 Release binaries)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPHERELUT_NATIVE=ON && cmake --build build -j 4

# 2. Speculative OpenAI agentic server (checkpoints: jdendres93/SphereLUT-Qwen2.5-Instruct)
./build/spherelut-cli --model qwen25_7b_instruct_k4_5st_2.56b_qat.slm \
  --draft-model qwen25_0p5b_instruct_k4_8st_distill7b.slm --draft-k 2 \
  --backend cuda --head-mode fp16 --draft-head-mode mips10 --prefix-cache --serve --port 8080

# 3. Verify 26 Lean 4.36.0 theorems + 5 neg controls + pytest
cd lean && lake env lean -D warningAsError=true -D warn.sorry=true SpecGrammarProof.lean && cd ..
pytest tests/ -q
```

## Deep-Dive Documentation

- **Benchmarks & 5-Engine Scorecard:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · **CLI & Architecture:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Releases:** [`v2.1.0`](docs/v2.1.0_release_notes.md) · [`v2.0.0`](docs/v2.0.0_release_notes.md) · [`v1.1.0`](docs/v1.1.0_release_notes.md) · **Paper:** [`paper/main.tex`](paper/main.tex) ([PDF](https://jordanendres.com/papers/spherelut.pdf))
- **Checkpoints & Index:** [HF Instruct](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5-Instruct) · [HF Base](https://huggingface.co/jdendres93/SphereLUT-Qwen2.5) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · Concept DOI [`10.5281/zenodo.25168960`](https://doi.org/10.5281/zenodo.25168960)

<details>
<summary>BibTeX Citation (SphereLUT v2.1.0)</summary>

```bibtex
@software{endres2026spherelut,
  author    = {Jordan D. Endres},
  title     = {SphereLUT and SpecGrammarLUT: Zero-Mul K(4) Instruct LLM Runtime, Speculative Tool-Calling, Prefix-Cache & Lean 4.36.0 Proofs},
  year      = {2026},
  month     = dec,
  version   = {2.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25315005},
  url       = {https://doi.org/10.5281/zenodo.25315005}
}
```

</details>

## Licensing & Attribution

- **Code & Lean 4:** `MIT OR Apache-2.0` ([MIT](LICENSE-MIT), [Apache-2.0](LICENSE-APACHE)) · **Data:** `CC0-1.0` ([CC0](LICENSE-DATA-CC0)) · **Paper:** `CC-BY-4.0` ([CC-BY](LICENSE-PAPER-CCBY4)) · **`.slm` Checkpoints:** `Apache-2.0`.
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance:* Developed with Gemini 4 Neon xHigh; all math, Lean 4 / Z3 proofs, and benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* Independent research by Jordan D. Endres; not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, Alphabet Inc., or Springer Nature / Nature Portfolio. Preprints are self-published independent technical reports; any references to Gemini or Google products denote third-party tools used or evaluated, and all trademarks belong to their respective owners.
