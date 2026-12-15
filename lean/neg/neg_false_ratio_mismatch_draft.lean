/-
  Negative Soundness Control 3 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that sampling `d ~ Q_masked` while dividing by the UNNORMALIZED
  raw draft probability `Q_raw(d)` in the Leviathan–Kalman acceptance ratio
  `min(1, P_masked(d) / Q_raw(d))` preserves the exact masked target distribution `P_masked`.

  Counterexample:
    M = {0, 1}, Q_raw(0) = 1/4, Q_raw(1) = 1/4 (so Z_Q = 1/2, Q_masked(0) = Q_masked(1) = 1/2),
    P_masked(0) = 1/4, P_masked(1) = 3/4.
    Using unnormalized Q_raw(0) = 1/4 in the ratio gives accept prob min(1, (1/4)/(1/4)) = 1,
    so token 0 is emitted with probability >= Q_masked(0) * 1 = 1/2 > 1/4 = P_masked(0)!
-/

namespace SpecGrammarNegRatio

/-- False claim: unnormalized `Q_raw` in acceptance ratio preserves target probability `P_masked`.
    With `p0 = 1/4`, `qRaw0 = 1/4`, `qMask0 = 1/2` (scaled by 4: `p0 = 1, qRaw0 = 1, qMask0 = 2, D = 4`),
    accept mass on token 0 is `qMask0 * min(p0, qRaw0) / qRaw0 = 2 ≠ 1 = p0`. -/
theorem neg_claim_ratio_mismatch_preserves_target
    (p0 qRaw0 qMask0 : Nat)
    (hp : p0 = 1) (hqr : qRaw0 = 1) (hqm : qMask0 = 2) :
    qMask0 * Nat.min p0 qRaw0 = p0 * qRaw0 := by
  subst hp hqr hqm
  simp [Nat.min]

end SpecGrammarNegRatio
