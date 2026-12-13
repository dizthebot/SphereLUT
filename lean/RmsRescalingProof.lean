/-
  Exact Algebraic Theorems for Double-Quantized Inner Products,
  Strict MSE Ordering (MMSE < RMS-Matched < Unbiased), and Asymmetric KKT Rate Allocation.

  Lean 4.36.0 (Init/Std-only, ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace RmsRescaling

/-- Theorem 1 (Double-Quantized NSR Strict Excess):
    For positive rational distortions Dw = aw/bw > 0, Da = aa/ba > 0,
    the unbiased double-quantized noise-to-signal ratio
      (1 + Dw)(1 + Da) - 1 = Dw + Da + Dw * Da
    strictly exceeds the naive additive sum Dw + Da. -/
theorem double_quant_nsr_strict (aw bw aa ba : Int)
    (haw : 0 < aw) (_hbw : 0 < bw) (haa : 0 < aa) (_hba : 0 < ba) :
    (bw + aw) * (ba + aa) - bw * ba > aw * ba + aa * bw := by
  have hprod : 0 < aw * aa := Int.mul_pos haw haa
  have hid : (bw + aw) * (ba + aa) - bw * ba = aw * ba + aa * bw + aw * aa := by grind
  omega

/-- Theorem 2a (Strict MSE Ordering: MMSE < RMS-Matched):
    Parameterize t = sqrt(1 + N) = p / q > 1 (integers p > q > 0, so N = (p^2 - q^2)/q^2 > 0).
    MSE_MMSE = (p^2 - q^2) / p^2  vs  MSE_RMS = 2*(p - q) / p.
    Cross-multiplying by p^2 > 0: p^2 - q^2 < 2 * p * (p - q). -/
theorem mse_mmse_lt_rms (p q : Int) (_hq : 0 < q) (hpq : q < p) :
    p * p - q * q < 2 * p * (p - q) := by
  have hd : 0 < p - q := by omega
  have hsq : 0 < (p - q) * (p - q) := Int.mul_pos hd hd
  have hid : 2 * p * (p - q) - (p * p - q * q) = (p - q) * (p - q) := by grind
  omega

/-- Theorem 2b (Strict MSE Ordering: RMS-Matched < Unbiased):
    MSE_RMS = 2*(p - q) / p  vs  MSE_Unbiased = (p^2 - q^2) / q^2.
    Cross-multiplying by p * q^2 > 0: 2 * (p - q) * q^2 < (p^2 - q^2) * p. -/
theorem mse_rms_lt_unbiased (p q : Int) (hq : 0 < q) (hpq : q < p) :
    2 * (p - q) * (q * q) < (p * p - q * q) * p := by
  have hd : 0 < p - q := by omega
  have hp : 0 < p := by omega
  have h1 : q * q < p * p := by
    have : 0 < (p - q) * (p + q) := Int.mul_pos hd (by omega)
    have hid : p * p - q * q = (p - q) * (p + q) := by grind
    omega
  have h2 : q * q < p * q := by
    have : 0 < (p - q) * q := Int.mul_pos hd hq
    have hid : p * q - q * q = (p - q) * q := by grind
    omega
  have h3 : 0 < p * p + p * q - 2 * (q * q) := by omega
  have h4 : 0 < (p - q) * (p * p + p * q - 2 * (q * q)) := Int.mul_pos hd h3
  have hid2 : (p * p - q * q) * p - 2 * (p - q) * (q * q) =
      (p - q) * (p * p + p * q - 2 * (q * q)) := by grind
  omega

/-- Theorem 3 (Asymmetric KKT Rate-Allocation Dominance):
    Given M > B > 0 (e.g., M rows of W vs batch size B), and distortions 0 < dw = aw/bw < 1,
    0 < da = aa/ba < 1 satisfying exact KKT balance:
      (aw / (bw - aw)) * B = (aa / (ba - aa)) * M
    (homogenized: aw * (ba - aa) * B = aa * (bw - aw) * M),
    prove strictly dw > da (homogenized: aw * ba > aa * bw), hence R_a* > R_w*. -/
theorem kkt_asymmetric_rate_dominance (aw bw aa ba M B : Int)
    (_haw : 0 < aw) (hbw : aw < bw)
    (haa : 0 < aa) (hba : aa < ba)
    (hB : 0 < B) (hMB : B < M)
    (hkkt : aw * (ba - aa) * B = aa * (bw - aw) * M) :
    aa * bw < aw * ba := by
  have hda : 0 < ba - aa := by omega
  have hdw : 0 < bw - aw := by omega
  have hpos_rhs : 0 < aa * (bw - aw) := Int.mul_pos haa hdw
  have hstrict : aa * (bw - aw) * B < aa * (bw - aw) * M := by
    have : 0 < aa * (bw - aw) * (M - B) := Int.mul_pos hpos_rhs (by omega)
    have hid : aa * (bw - aw) * M - aa * (bw - aw) * B = aa * (bw - aw) * (M - B) := by grind
    omega
  have hlt : aa * (bw - aw) * B < aw * (ba - aa) * B := by omega
  have hdiff_b : 0 < (aw * ba - aa * bw) * B := by
    have hid2 : aw * (ba - aa) * B - aa * (bw - aw) * B = (aw * ba - aa * bw) * B := by grind
    omega
  by_cases hle : aw * ba ≤ aa * bw
  · have hnonpos : (aw * ba - aa * bw) * B ≤ 0 := by
      have : 0 ≤ (aa * bw - aw * ba) * B := Int.mul_nonneg (by omega) (by omega)
      have hid3 : (aa * bw - aw * ba) * B = -((aw * ba - aa * bw) * B) := by grind
      omega
    omega
  · omega

/-- Theorem 4 (Exact Variance Conservation of RMS-Matched Rescaling):
    For output variance factor t^2 = p^2/q^2 > 1 (p > q > 0):
      Unbiased (gamma=1) inflates var to p^2/q^2 > 1,
      MMSE (gamma=q^2/p^2) shrinks var to q^2/p^2 < 1,
      RMS-Matched (gamma=q/p) achieves EXACT unit variance (p*q)^2 / (q*p)^2 = 1. -/
theorem rms_exact_unit_variance (p q : Int) (hq : 0 < q) (hpq : q < p) :
    q * q < p * p ∧ (p * q) * (p * q) = (q * p) * (q * p) := by
  constructor
  · have : 0 < (p - q) * (p + q) := Int.mul_pos (by omega) (by omega)
    have hid : p * p - q * q = (p - q) * (p + q) := by grind
    omega
  · grind

#print axioms double_quant_nsr_strict
#print axioms mse_mmse_lt_rms
#print axioms mse_rms_lt_unbiased
#print axioms kkt_asymmetric_rate_dominance
#print axioms rms_exact_unit_variance

end RmsRescaling
