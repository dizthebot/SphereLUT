/-
  Negative Soundness Control 1 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely asserts that there exist 3 invertible 4x4 skew-symmetric F_2 matrices
  whose entire non-zero F_2-linear span has Pfaffian = 1 (contradicting our
  kernel-checked Chevalley-Warning obstruction theorem `no_f2_linear_kerdock_dim3`).
-/

import DualBentK4Proof

namespace DualBentK4Neg

/-- False claim: `hasNoDim3LinearKerdock` is false (must be rejected by `decide`). -/
theorem neg_claim_dim3_linear_kerdock_exists :
    DualBentK4.hasNoDim3LinearKerdock = false := by
  decide

end DualBentK4Neg
