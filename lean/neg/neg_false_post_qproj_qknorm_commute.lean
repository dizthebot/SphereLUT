/-
  Negative Soundness Control 6 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that a post-q_proj Hadamard rotation H_2 commutes with a non-uniform
  per-head QK-RMSNorm affine gain γ = (1, 2) on basis vector u = (1, 0):
    diag(γ)(H_2 u) = (1, 2) vs H_2(diag(γ) u) = (1, 1).
  Fails strictly on coordinate 1 (`2 = 1`).
-/

namespace QkNormNegPostQProjCommute

def sumRange (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumRange f n + f n

def matVec (n : Nat) (A : Nat → Nat → Int) (x : Nat → Int) : Nat → Int :=
  fun i => sumRange (fun j => A i j * x j) n

def diagScale (γ x : Nat → Int) : Nat → Int :=
  fun i => γ i * x i

def hadamard2 : Nat → Nat → Int
  | 0, 0 => 1
  | 0, 1 => 1
  | 1, 0 => 1
  | 1, 1 => -1
  | _, _ => 0

def nonUniformGain : Nat → Int
  | 0 => 1
  | 1 => 2
  | _ => 0

def basisVec0 : Nat → Int
  | 0 => 1
  | _ => 0

/-- False claim: `diag(γ)(H_2 u) = H_2(diag(γ) u)` for `γ = (1, 2)` and `u = (1, 0)`.
    Coordinate 1 reduces to `2 = 1`, which is unprovable! -/
theorem neg_claim_post_qproj_qknorm_commutes :
    ∀ i, i < 2 →
      diagScale nonUniformGain (matVec 2 hadamard2 basisVec0) i =
      matVec 2 hadamard2 (diagScale nonUniformGain basisVec0) i := by
  intro i hi
  have h1 : diagScale nonUniformGain (matVec 2 hadamard2 basisVec0) 1 =
            matVec 2 hadamard2 (diagScale nonUniformGain basisVec0) 1 := by
    -- Reduces directly to `2 = 1`, which is unprovable!
    rfl
  exact absurd hi (by omega)

end QkNormNegPostQProjCommute
