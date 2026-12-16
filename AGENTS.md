# SphereLUT — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && pytest tests/ -q` before committing changes.
- **Lean Kernel Gate (`leanprover/lean4:v4.36.0`):** Run `cd lean && lean -D warningAsError=true -D warn.sorry=true DualBentK4Proof.lean`; forbid `sorry`, `admit`, `native_decide`, and custom axioms.
- **Archival Checksums & Line Endings:** Keep tracked text files LF-only (`\n`) and regenerate `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --repo SphereLUT`.
- **Zenodo Archival Safety:** Commit README/docs/SVG polish to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and DOI metadata.
