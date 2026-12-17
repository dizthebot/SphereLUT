/-
  Negative Soundness Control 5 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that LCP prefix-KV reuse (`rollback_kv(common)` + suffix prefill)
  remains causally equivalent to fresh prefill when the prefix-agreement hypothesis
  is dropped (`tokensOld = [1, 2]`, `tokensNew = [9, 2]`, `common = 1`, injective
  causal `kvEntry = id`). Fails strictly on the impossible equality `[1] = [9]`.
-/

namespace SpecGrammarNegPrefixMismatch

structure KvCache (Val : Type) where
  slots : Nat → Val
  len : Nat

def kvWriteBatch {Val : Type} (kv : KvCache Val) (pos0 : Nat) (vals : List Val) : KvCache Val :=
  { slots := fun s =>
      if h : pos0 ≤ s ∧ s < pos0 + vals.length then
        vals[s - pos0]'(by omega)
      else
        kv.slots s
    len := pos0 + vals.length }

def kvRollback {Val : Type} (kv : KvCache Val) (newPos : Nat) : KvCache Val :=
  { slots := kv.slots, len := newPos }

def KvCausalEq {Val : Type} (a b : KvCache Val) : Prop :=
  a.len = b.len ∧ ∀ s, s < a.len → a.slots s = b.slots s

def kvEntriesFrom (tokens : List Nat) (start : Nat) : List (List Nat) :=
  (List.range (tokens.length - start)).map (fun i => tokens.take (start + i + 1))

/-- False claim (missing `PrefixAgree`): reusing slot `0` from `tokensOld = [1, 2]`
    when prefilling `tokensNew = [9, 2]` yields a cache causally equal to fresh prefill
    (contradicted at slot `0`: `[1] ≠ [9]`). -/
theorem neg_claim_prefix_mismatch_reuse_sound :
    let tokensOld : List Nat := [1, 2]
    let tokensNew : List Nat := [9, 2]
    let kvOld : KvCache (List Nat) :=
      kvWriteBatch ⟨fun _ => [], 0⟩ 0 (kvEntriesFrom tokensOld 0)
    let kvReused := kvWriteBatch (kvRollback kvOld 1) 1 (kvEntriesFrom tokensNew 1)
    let kvFresh  := kvWriteBatch ⟨fun _ => [], 0⟩ 0 (kvEntriesFrom tokensNew 0)
    KvCausalEq kvReused kvFresh := by
  constructor
  · rfl
  · intro s hs
    cases s with
    | zero =>
        -- Reduces directly to `[1] = [9]`, which is unprovable!
        rfl
    | succ k =>
        rfl

end SpecGrammarNegPrefixMismatch
