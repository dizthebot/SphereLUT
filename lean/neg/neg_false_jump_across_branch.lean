/-
  Negative Soundness Control 4 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that Jump-Forward uniqueness holds across a branching DFA state
  with `|M(s)| >= 2` (contradicted immediately by two distinct legal tokens `t1 ≠ t2`).
-/

namespace SpecGrammarNegJump

structure GrammarDFA (State Tok : Type) where
  step : State → Tok → State
  allowed : State → List Tok

/-- False claim: if a state allows two distinct tokens `t1` and `t2`, any legal choice `u`
    must equal `t1` (violated by `u = t2`). -/
theorem neg_claim_jump_across_branch
    (A : GrammarDFA Nat Nat) (s t1 t2 u : Nat)
    (hbranch : A.allowed s = [t1, t2])
    (hne : t1 ≠ t2)
    (hmem : u ∈ A.allowed s) :
    u = t1 := by
  rw [hbranch] at hmem
  simp at hmem
  rcases hmem with rfl | rfl
  · rfl
  · omega

end SpecGrammarNegJump
