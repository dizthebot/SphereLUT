/-
  Negative Soundness Control 7 (MUST FAIL Lean 4.36.0 typechecking):
  Falsely claims that a lossy Qwen3 `<think>...</think>` stream splitter (which drops the
  first content token after `</think>`) still satisfies exact lossless round-trip
  reconstruction `openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c`.
  Fails strictly on `[151667, 10, 151668] = [151667, 10, 151668, 20]`.
-/

namespace SpecGrammarNegThinkSplitLossy

def splitBeforeFirstLossy (delim : Nat) : List Nat → List Nat × Option (List Nat)
  | [] => ([], none)
  | x :: xs =>
      if x = delim then
        -- Bug: drops the first post-delimiter content token (`xs.tail`)!
        ([], some xs.tail)
      else
        let res := splitBeforeFirstLossy delim xs
        (x :: res.1, res.2)

def splitThinkStreamLossy (openTok closeTok : Nat) (xs : List Nat) : List Nat × List Nat :=
  match splitBeforeFirstLossy closeTok xs with
  | (_, none) => ([], xs)
  | (pre, some post) =>
      match pre with
      | t :: rest => if t = openTok then (rest, post) else (pre, post)
      | [] => ([], post)

/-- False claim: the lossy splitter still reconstructs `[151667, 10, 151668, 20]`. -/
theorem neg_claim_lossy_think_split_bijective :
    let openTok : Nat := 151667
    let closeTok : Nat := 151668
    let r : List Nat := [10]
    let c : List Nat := [20]
    let p := splitThinkStreamLossy openTok closeTok (openTok :: r ++ closeTok :: c)
    openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c := by
  -- Reduces directly to `[151667, 10, 151668] = [151667, 10, 151668, 20]`, unprovable!
  rfl

end SpecGrammarNegThinkSplitLossy
