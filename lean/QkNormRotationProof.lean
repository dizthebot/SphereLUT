/-
  Theorem Family T6a: Arbitrary-Dimension Residual (R_1) & Value (R_2) Orthogonal Rotation
  Invariance with Per-Head QK-RMSNorm, Decoupled q_dim != hidden_size, and Post-Projection
  Non-Commutativity Obstruction.

  Lean 4.36.0 (Pure Init-only, ZERO Mathlib, ZERO sorry, ZERO native_decide, ZERO custom axioms).
-/

namespace QkNormRotation

/-- Finite integer summation `∑_{i=0}^{n-1} f i` over arbitrary dimension `n : Nat`. -/
def sumRange (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumRange f n + f n

/-- Dot product of two vectors over arbitrary dimension `n`. -/
def dot (n : Nat) (u v : Nat → Int) : Int :=
  sumRange (fun i => u i * v i) n

/-- Squared L2 norm over arbitrary dimension `n`. -/
def sqNorm (n : Nat) (v : Nat → Int) : Int :=
  dot n v v

/-- Matrix-vector product `(A x)_i = ∑_{j < n} A i j * x j`. -/
def matVec (n : Nat) (A : Nat → Nat → Int) (x : Nat → Int) : Nat → Int :=
  fun i => sumRange (fun j => A i j * x j) n

/-- Matrix-matrix product `(A B)_{i,j} = ∑_{t < k} A i t * B t j`. -/
def matMul (k : Nat) (A B : Nat → Nat → Int) : Nat → Nat → Int :=
  fun i j => sumRange (fun t => A i t * B t j) k

/-- Matrix transpose `(A^T)_{i,j} = A_{j,i}`. -/
def matTranspose (A : Nat → Nat → Int) : Nat → Nat → Int :=
  fun i j => A j i

/-- Pointwise diagonal scaling `(diag(γ) x)_i = γ_i * x_i` (models per-head RMSNorm affine gain `γ`). -/
def diagScale (γ x : Nat → Int) : Nat → Int :=
  fun i => γ i * x i

/-- Slice head `h` of width `d` from a flat projection vector `v`. -/
def headSlice (h d : Nat) (v : Nat → Int) : Nat → Int :=
  fun j => v (h * d + j)

/-- Per-head squared L2 norm `∑_{j < d} (v_{h*d + j})^2` entering QK-RMSNorm. -/
def headSqNorm (h d : Nat) (v : Nat → Int) : Int :=
  sqNorm d (headSlice h d v)

/-- Scaled column-orthogonality `R^T R = s * I_n` over arbitrary dimension `n : Nat`
    (covers both unit-orthogonal `s = 1` and exact integer Hadamard / Paley-Hadamard `s = n`). -/
def IsScaledOrtho (n : Nat) (s : Int) (R : Nat → Nat → Int) : Prop :=
  ∀ i j, i < n → j < n → sumRange (fun k => R k i * R k j) n = if i = j then s else 0

/-- Multi-head attention value aggregation for head `h` over `T` context tokens with attention weights `α`:
    `attnOut(h, j) = ∑_{t < T} α(h, t) * V(h, t, j)`. -/
def headAttnOut (T : Nat) (α : Nat → Int) (V : Nat → Nat → Int) : Nat → Int :=
  fun j => sumRange (fun t => α t * V t j) T

/-- Multi-head output projection over `numHeads` heads of dimension `d` (explicitly decoupling
    `q_dim = numHeads * d` from `hidden_size`, matching Qwen3-0.6B `q_dim = 2048 != H = 1024`). -/
def multiHeadOutProj (numHeads d : Nat) (Wo : Nat → Nat → Nat → Int) (headOut : Nat → Nat → Int) : Nat → Int :=
  fun i => sumRange (fun h => sumRange (fun j => Wo h i j * headOut h j) d) numHeads

/-! ### Algebraic Summation Lemmas over Arbitrary Dimension -/

theorem sumRange_congr {f g : Nat → Int} (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumRange f n = sumRange g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumRange]
      rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumRange_zero (n : Nat) : sumRange (fun _ => (0 : Int)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]

theorem sumRange_add (f g : Nat → Int) (n : Nat) :
    sumRange (fun i => f i + g i) n = sumRange f n + sumRange g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumRange, ih]
      grind

theorem sumRange_mul_left (c : Int) (f : Nat → Int) (n : Nat) :
    sumRange (fun i => c * f i) n = c * sumRange f n := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
      simp only [sumRange, ih]
      grind

theorem sumRange_mul_right (f : Nat → Int) (c : Int) (n : Nat) :
    sumRange (fun i => f i * c) n = sumRange f n * c := by
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
      simp only [sumRange, ih]
      grind

theorem sumRange_swap (f : Nat → Nat → Int) (m n : Nat) :
    sumRange (fun i => sumRange (fun j => f i j) n) m =
    sumRange (fun j => sumRange (fun i => f i j) m) n := by
  induction m with
  | zero =>
      simp only [sumRange]
      symm
      exact sumRange_zero n
  | succ m ih =>
      simp only [sumRange, ih]
      rw [← sumRange_add]

theorem sumRange_single (k n : Nat) (val : Int) (hk : k < n) :
    sumRange (fun i => if i = k then val else 0) n = val := by
  induction n with
  | zero => omega
  | succ n ih =>
      simp only [sumRange]
      by_cases h : n = k
      · subst h
        have hlt : sumRange (fun i => if i = n then val else 0) n = 0 := by
          rw [sumRange_congr (g := fun _ => (0 : Int)) n (fun i hi => by
            have hne : i ≠ n := by omega
            simp [hne])]
          exact sumRange_zero n
        simp [hlt]
      · have hk' : k < n := by omega
        simp [h, ih hk']

/-- Core arbitrary-dimension orthogonal folding identity:
    if `R^T R = s * I_n`, then `(W R^T)(R x) = s * (W x)` pointwise for EVERY row `i`. -/
theorem folded_matVec_scaled_ortho (n : Nat) (s : Int)
    (W R : Nat → Nat → Int) (x : Nat → Int)
    (hortho : IsScaledOrtho n s R) (i : Nat) :
    matVec n (matMul n W (matTranspose R)) (matVec n R x) i = s * matVec n W x i := by
  unfold matVec matMul matTranspose
  have hStep1 :
      sumRange (fun k => (sumRange (fun a => W i a * R k a) n) * (sumRange (fun b => R k b * x b) n)) n =
      sumRange (fun k => sumRange (fun a => sumRange (fun b => (W i a * x b) * (R k a * R k b)) n) n) n := by
    apply sumRange_congr n
    intro k _
    rw [← sumRange_mul_right]
    apply sumRange_congr n
    intro a _
    rw [← sumRange_mul_left]
    apply sumRange_congr n
    intro b _
    grind
  rw [hStep1]
  rw [sumRange_swap (fun k a => sumRange (fun b => (W i a * x b) * (R k a * R k b)) n) n n]
  have hStep2 :
      sumRange (fun a => sumRange (fun k => sumRange (fun b => (W i a * x b) * (R k a * R k b)) n) n) n =
      sumRange (fun a => s * (W i a * x a)) n := by
    apply sumRange_congr n
    intro a ha
    rw [sumRange_swap (fun k b => (W i a * x b) * (R k a * R k b)) n n]
    have hInner :
        sumRange (fun b => sumRange (fun k => (W i a * x b) * (R k a * R k b)) n) n =
        sumRange (fun b => if b = a then s * (W i a * x a) else 0) n := by
      apply sumRange_congr n
      intro b hb
      rw [sumRange_mul_left]
      rw [hortho a b ha hb]
      by_cases hba : b = a
      · subst hba
        simp
        grind
      · have hab : a ≠ b := fun h => hba h.symm
        simp [hba, hab]
    rw [hInner]
    exact sumRange_single a n (s * (W i a * x a)) ha
  rw [hStep2, sumRange_mul_left]

/-! ### Theorem T6a-1: Residual Rotation `R_1` Exact QK-RMSNorm Invariance -/

/-- **Theorem T6a-1 (Residual-Stream `R_1` Exact QK-RMSNorm Invariance, Arbitrary Dimension):**
    For any hidden dimension `H`, head index `h`, head dimension `d`, projection matrix `W`
    (`W_q` or `W_k`), per-head affine RMSNorm gain `γ`, residual vector `x`, and scaled
    orthogonal rotation `R_1` (`R_1^T R_1 = s * I_H`):
      1. Folding `W' = W R_1^T` and rotating `x' = R_1 x` scales every pre-norm head coordinate
         uniformly by `s`: `headSlice h d (W' x') j = s * headSlice h d (W x) j`.
      2. The per-head squared norm scales uniformly by `s^2`:
         `headSqNorm h d (W' x') = (s * s) * headSqNorm h d (W x)`.
      3. The squared normalized QK-RMSNorm coordinate `(γ_j * u'_j)^2 / ‖u'‖^2` cancels `s^2`
         identically in exact cross-multiplied integer arithmetic (and is pointwise equal for `s = 1`). -/
theorem r1_qknorm_exact_invariance (H h d : Nat) (s : Int)
    (W R1 : Nat → Nat → Int) (γ x : Nat → Int)
    (hortho : IsScaledOrtho H s R1) :
    let u  := headSlice h d (matVec H W x)
    let u' := headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x))
    (∀ j, u' j = s * u j) ∧
    sqNorm d u' = (s * s) * sqNorm d u ∧
    (∀ j, (diagScale γ u' j * diagScale γ u' j) * sqNorm d u =
          (diagScale γ u j * diagScale γ u j) * sqNorm d u') := by
  have hCoord : ∀ j,
      headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x)) j =
      s * headSlice h d (matVec H W x) j := by
    intro j
    exact folded_matVec_scaled_ortho H s W R1 x hortho (h * d + j)
  have hNorm :
      sqNorm d (headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x))) =
      (s * s) * sqNorm d (headSlice h d (matVec H W x)) := by
    unfold sqNorm dot
    have hEq :
        sumRange (fun j =>
          headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x)) j *
          headSlice h d (matVec H (matMul H W (matTranspose R1)) (matVec H R1 x)) j) d =
        sumRange (fun j =>
          (s * s) * (headSlice h d (matVec H W x) j * headSlice h d (matVec H W x) j)) d := by
      apply sumRange_congr d
      intro j _
      rw [hCoord j]
      grind
    rw [hEq, sumRange_mul_left]
  refine ⟨hCoord, hNorm, ?_⟩
  intro j
  unfold diagScale
  rw [hCoord j, hNorm]
  grind

/-! ### Theorem T6a-2: Per-Head Value Rotation `R_2` Exact Multi-Head Invariance (Decoupled `q_dim != H`) -/

/-- **Theorem T6a-2 (Per-Head Value Rotation `R_2` Exact Attention-Output Invariance, Arbitrary `numHeads, d, T`):**
    Because `R_2` rotates ONLY `V` (`V'_t = R_2 V_t`) and `W_o` (`W'_o = W_o R_2^T`) per head `h`
    without touching `Q` or `K`, per-head QK-RMSNorm attention scores `α(h, t)` are untouched,
    attention-weighted value aggregation commutes linearly with `R_2`, and the multi-head output
    projection `o_proj` (with arbitrary `numHeads * d`, decoupled from residual width `H`) satisfies:
      `multiHeadOutProj numHeads d Wo' attnOut' i = s * multiHeadOutProj numHeads d Wo attnOut i`
    (exact pointwise equality when `s = 1`). -/
theorem r2_value_output_exact_invariance (numHeads d T : Nat) (s : Int)
    (R2 : Nat → Nat → Int)
    (α : Nat → Nat → Int)
    (V : Nat → Nat → Nat → Int)
    (Wo : Nat → Nat → Nat → Int)
    (hortho : IsScaledOrtho d s R2) (i : Nat) :
    let VRot : Nat → Nat → Nat → Int := fun h t => matVec d R2 (V h t)
    let WoRot : Nat → Nat → Nat → Int := fun h => matMul d (Wo h) (matTranspose R2)
    let attnOrig : Nat → Nat → Int := fun h => headAttnOut T (α h) (V h)
    let attnRot  : Nat → Nat → Int := fun h => headAttnOut T (α h) (VRot h)
    multiHeadOutProj numHeads d WoRot attnRot i =
      s * multiHeadOutProj numHeads d Wo attnOrig i := by
  have hHeadComm : ∀ h k,
      headAttnOut T (α h) (fun t => matVec d R2 (V h t)) k =
      matVec d R2 (headAttnOut T (α h) (V h)) k := by
    intro h k
    unfold headAttnOut matVec
    have hDist :
        sumRange (fun t => α h t * sumRange (fun j => R2 k j * V h t j) d) T =
        sumRange (fun t => sumRange (fun j => R2 k j * (α h t * V h t j)) d) T := by
      apply sumRange_congr T
      intro t _
      rw [← sumRange_mul_left]
      apply sumRange_congr d
      intro j _
      grind
    rw [hDist, sumRange_swap]
    apply sumRange_congr d
    intro j _
    rw [sumRange_mul_left]
  unfold multiHeadOutProj
  have hPerHead : ∀ h, h < numHeads →
      sumRange (fun j => matMul d (Wo h) (matTranspose R2) i j *
        headAttnOut T (α h) (fun t => matVec d R2 (V h t)) j) d =
      s * sumRange (fun j => Wo h i j * headAttnOut T (α h) (V h) j) d := by
    intro h _
    have hSub :
        sumRange (fun j => matMul d (Wo h) (matTranspose R2) i j *
          headAttnOut T (α h) (fun t => matVec d R2 (V h t)) j) d =
        matVec d (matMul d (Wo h) (matTranspose R2)) (matVec d R2 (headAttnOut T (α h) (V h))) i := by
      change sumRange (fun j => matMul d (Wo h) (matTranspose R2) i j *
        headAttnOut T (α h) (fun t => matVec d R2 (V h t)) j) d =
        sumRange (fun j => matMul d (Wo h) (matTranspose R2) i j *
          matVec d R2 (headAttnOut T (α h) (V h)) j) d
      apply sumRange_congr d
      intro j _
      rw [hHeadComm h j]
    rw [hSub]
    exact folded_matVec_scaled_ortho d s (Wo h) R2 (headAttnOut T (α h) (V h)) hortho i
  dsimp only []
  rw [sumRange_congr numHeads hPerHead, sumRange_mul_left]

/-! ### Theorem T6a-3: Positive Obstruction — Post-`q_proj` Rotation Does NOT Commute with Non-Uniform QK-RMSNorm -/

/-- Exact 2x2 unnormalized Hadamard matrix `H_2 = [[1, 1], [1, -1]]` (`H_2^T H_2 = 2 * I_2`). -/
def hadamard2 : Nat → Nat → Int
  | 0, 0 => 1
  | 0, 1 => 1
  | 1, 0 => 1
  | 1, 1 => -1
  | _, _ => 0

/-- Non-uniform per-head RMSNorm gain `γ = (1, 2)` and basis vector `u = (1, 0)`. -/
def nonUniformGain : Nat → Int
  | 0 => 1
  | 1 => 2
  | _ => 0

def basisVec0 : Nat → Int
  | 0 => 1
  | _ => 0

theorem hadamard2_is_scaled_ortho : IsScaledOrtho 2 2 hadamard2 := by
  intro i j hi hj
  have hi' : i = 0 ∨ i = 1 := by omega
  have hj' : j = 0 ∨ j = 1 := by omega
  rcases hi' with rfl | rfl <;> rcases hj' with rfl | rfl <;> decide

/-- **Theorem T6a-3 (Post-`q_proj` Rotation Non-Commutativity with Non-Uniform QK-RMSNorm):**
    Unlike residual-side `R_1` (which cancels before `q_norm`), an orthogonal rotation `R`
    applied *after* `W_q` (and before per-head `q_norm` with non-uniform diagonal gain `γ`)
    does NOT commute with `diag(γ)`, even up to ANY scalar rescaling `c : Int`!
    Concretely, for `R = H_2` (`H_2^T H_2 = 2 I_2`), `γ = (1, 2)`, and `u = (1, 0)`:
      `diag(γ)(H_2 u) = (1, 2)` while `H_2(diag(γ) u) = (1, 1)`,
    which are not collinear (`∀ c : Int, (1, 2) ≠ c * (1, 1)`). -/
theorem post_qproj_rotation_qknorm_noncomm :
    IsScaledOrtho 2 2 hadamard2 ∧
    ∀ c : Int, ¬ (∀ i, i < 2 →
      diagScale nonUniformGain (matVec 2 hadamard2 basisVec0) i =
      c * matVec 2 hadamard2 (diagScale nonUniformGain basisVec0) i) := by
  refine ⟨hadamard2_is_scaled_ortho, ?_⟩
  intro c hc
  have h0 := hc 0 (by omega)
  have h1 := hc 1 (by omega)
  simp [diagScale, matVec, sumRange, hadamard2, nonUniformGain, basisVec0] at h0 h1
  omega

#print axioms r1_qknorm_exact_invariance
#print axioms r2_value_output_exact_invariance
#print axioms post_qproj_rotation_qknorm_noncomm

end QkNormRotation
