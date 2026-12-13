/-
  Negative Soundness Control 2 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely reverses the strict MSE ordering (claiming RMS-Matched <= MMSE for p > q > 0).
-/

import RmsRescalingProof

namespace RmsRescalingNeg

/-- False claim: reversed MSE inequality (contradicted by p=3, q=2). -/
theorem neg_claim_reversed_mse_order (p q : Int) (hq : 0 < q) (hpq : q < p) :
    2 * p * (p - q) ≤ p * p - q * q := by
  omega

end RmsRescalingNeg
