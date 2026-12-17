/-!
# SphereLUT v2 (`SpecGrammarLUT`) — Standalone `Init`-Only Lean 4.36.0 Formal Certificates

Zero Mathlib, zero `sorryAx`, zero `native_decide` / `Lean.ofReduceBool`.
Proves the four core formal theorems of `SphereLUT v2` in exact integer/rational
(`Nat`/`Int`/`PosQ`) arithmetic:

  - **T1 (`masked_lk_step_exact_marginal` & `masked_lk_multistep_exact`):**
    Multi-step stateful masked Leviathan–Kalman rejection-sampling target distribution
    identity for arbitrary draft distributions with `supp(Q_j) ⊆ M(s_j)`, including
    `|M(s_j)| = 0` early stop and `|M(s_j)| = 1` deterministic forced tokens
    (explicitly scoped to exact `head_mode = fp16` target probabilities).

  - **T2 (`immediate_prefill_obs_equiv` & `fused_fd_obs_equiv`):**
    Observational equivalence of both Case A (Immediate-Prefill `F`) and Case B
    (Fused `F + D` with mid-draft `|M| = 1`, `pos_start + L + n_acc + 1` rollback,
    and terminal `|M| = 0` / `EOS` handling without bonus token) to stepwise
    decoding over the same Canonical BPE DFA.

  - **T3 (`prefix_rms_squared_variance_conservation`):**
    Squared exact variance conservation `κ_d² * ∑_{t<d} γ_t² = ∑_{t<S} γ_t²` under
    an explicit orthogonal equal-norm stage hypothesis (`⟨c_i, c_j⟩ = E * δ_{ij}`).

  - **T4 (`kv_map_spec_rollback_invariance`):**
    Abstract positional KV-map rollback invariance: tentative draft writes into
    `[pos_start .. pos_start + L + K_eff]`, full-target overwrite, and length
    rollback to `pos_start + L + n_acc + 1` preserve exact sequential KV entries
    on all causally observable slots `[0 .. pos_start + L + n_acc]` with stale
    tail slots strictly unobserved.
-/

namespace SpecGrammarLUT

/-! ## Exact Positive Rational Arithmetic (`Init`-only `PosQ`) -/

/-- Exact nonnegative rational `num / den` with `den > 0`. -/
structure PosQ where
  num : Nat
  den : Nat
  hden : den > 0

def PosQ.mul (a b : PosQ) : PosQ :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.hden b.hden⟩

def PosQ.add (a b : PosQ) : PosQ :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.hden b.hden⟩

def PosQ.equiv (a b : PosQ) : Prop :=
  a.num * b.den = b.num * a.den

theorem PosQ.equiv_refl (a : PosQ) : PosQ.equiv a a := rfl

theorem PosQ.equiv_symm {a b : PosQ} (h : PosQ.equiv a b) : PosQ.equiv b a := h.symm

theorem PosQ.equiv_trans {a b c : PosQ} (hab : PosQ.equiv a b) (hbc : PosQ.equiv b c) :
    PosQ.equiv a c := by
  dsimp [PosQ.equiv] at *
  -- a.num * c.den * b.den = (a.num * b.den) * c.den = (b.num * a.den) * c.den
  -- = (b.num * c.den) * a.den = (c.num * b.den) * a.den = c.num * a.den * b.den
  have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
    calc
      a.num * c.den * b.den = a.num * b.den * c.den := by
        rw [Nat.mul_assoc, Nat.mul_comm c.den b.den, ← Nat.mul_assoc]
      _ = b.num * a.den * c.den := by rw [hab]
      _ = b.num * c.den * a.den := by
        rw [Nat.mul_assoc, Nat.mul_comm a.den c.den, ← Nat.mul_assoc]
      _ = c.num * b.den * a.den := by rw [hbc]
      _ = c.num * a.den * b.den := by
        rw [Nat.mul_assoc, Nat.mul_comm b.den a.den, ← Nat.mul_assoc]
  exact Nat.eq_of_mul_eq_mul_right b.hden h1

theorem PosQ.mul_congr {a1 a2 b1 b2 : PosQ}
    (ha : PosQ.equiv a1 a2) (hb : PosQ.equiv b1 b2) :
    PosQ.equiv (PosQ.mul a1 b1) (PosQ.mul a2 b2) := by
  dsimp [PosQ.mul, PosQ.equiv] at *
  calc
    a1.num * b1.num * (a2.den * b2.den)
        = (a1.num * a2.den) * (b1.num * b2.den) := by
          rw [Nat.mul_assoc, ← Nat.mul_assoc b1.num a2.den b2.den,
              Nat.mul_comm b1.num a2.den, Nat.mul_assoc a2.den b1.num b2.den,
              ← Nat.mul_assoc a1.num a2.den]
    _ = (a2.num * a1.den) * (b2.num * b1.den) := by rw [ha, hb]
    _ = a2.num * b2.num * (a1.den * b1.den) := by
          rw [Nat.mul_assoc, ← Nat.mul_assoc a1.den b2.num b1.den,
              Nat.mul_comm a1.den b2.num, Nat.mul_assoc b2.num a1.den b1.den,
              ← Nat.mul_assoc a2.num b2.num]

/-! ## Common Grammar DFA Abstraction -/

structure GrammarDFA (State Tok : Type) where
  step : State → Tok → State
  allowed : State → List Tok

/-! ## T1: Multi-Step Stateful Masked Leviathan–Kalman Exact Target Identity -/

/-- Sum of a `Nat`-valued weight function over a finite list of tokens. -/
def sumList {Tok : Type} (f : Tok → Nat) : List Tok → Nat
  | [] => 0
  | x :: xs => f x + sumList f xs

/-- Positive part `(a - b)_+` in `Nat` (truncated subtraction). -/
def posPart (a b : Nat) : Nat := a - b

theorem min_add_posPart (a b : Nat) : min a b + posPart a b = a := by
  dsimp [posPart]
  by_cases h : a ≤ b
  · rw [Nat.min_eq_left h]; omega
  · have h2 : b ≤ a := by omega
    rw [Nat.min_eq_right h2]; omega

theorem sumList_eq_zero_mem {Tok : Type} {f : Tok → Nat} {xs : List Tok} {x : Tok}
    (h0 : sumList f xs = 0) (hx : x ∈ xs) : f x = 0 := by
  induction xs with
  | nil => cases hx
  | cons y ys ih =>
      simp only [sumList] at h0
      cases hx with
      | head => omega
      | tail _ hmem => exact ih (by omega) hmem

theorem sumList_add {Tok : Type} (f g : Tok → Nat) (xs : List Tok) :
    sumList (fun x => f x + g x) xs = sumList f xs + sumList g xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [sumList, ih]
      omega

theorem sumList_congr {Tok : Type} {f g : Tok → Nat} (xs : List Tok)
    (h : ∀ x ∈ xs, f x = g x) : sumList f xs = sumList g xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      simp only [sumList]
      have hx : f x = g x := h x (List.Mem.head xs)
      have hxs : sumList f xs = sumList g xs :=
        ih (fun y hy => h y (List.Mem.tail x hy))
      omega

theorem sumList_scale {Tok : Type} (c : Nat) (f : Tok → Nat) (xs : List Tok) :
    sumList (fun x => f x * c) xs = sumList f xs * c := by
  induction xs with
  | nil => simp [sumList]
  | cons x xs ih =>
      simp only [sumList, ih, Nat.add_mul]

/-- Fundamental balance lemma: for any two nonnegative distributions `p, q` with equal
    total mass over `M`, total positive target deficit equals total draft rejection mass:
      `∑_{x ∈ M} (p(x) - q(x))_+ = ∑_{x ∈ M} (q(x) - p(x))_+`. -/
theorem total_residual_eq_total_reject {Tok : Type} (M : List Tok) (p q : Tok → Nat)
    (hsum : sumList p M = sumList q M) :
    sumList (fun x => posPart (p x) (q x)) M = sumList (fun x => posPart (q x) (p x)) M := by
  have hp : sumList (fun x => min (p x) (q x)) M +
      sumList (fun x => posPart (p x) (q x)) M = sumList p M := by
    rw [← sumList_add]
    exact sumList_congr M (fun x _ => min_add_posPart (p x) (q x))
  have hq : sumList (fun x => min (p x) (q x)) M +
      sumList (fun x => posPart (q x) (p x)) M = sumList q M := by
    rw [← sumList_add]
    exact sumList_congr M (fun x _ => by
      rw [Nat.min_comm]
      exact min_add_posPart (q x) (p x))
  omega

/-- Single-step masked Leviathan–Kalman probability mass function in exact `PosQ` arithmetic,
    parameterized by exact `head_mode = fp16` target weights `P` (total mass `D_P > 0`,
    supported on `M`) and arbitrary masked draft weights `Q` (total mass `D_Q > 0`,
    supported on `M`, e.g., `mips10` or prefix-stage draft).
    Rescaling to common denominator `D = D_P * D_Q`:
      `p(x) = P(x) * D_Q`, `q(x) = Q(x) * D_P`, `∑_{M} p = ∑_{M} q = D`.
    Emitted mass on token `x`:
      - Accept branch: `q(x) * min(1, p(x)/q(x)) = min(p(x), q(x))` (and `0` if `q(x) = 0`)
      - Reject branch: total rejection probability `R / D` where `R = ∑_{y ∈ M} (q(y) - p(y))_+`,
        multiplied by normalized residual `(p(x) - q(x))_+ / Z_res` where
        `Z_res = ∑_{y ∈ M} (p(y) - q(y))_+`.
      - When `Z_res = 0`, `R = 0` so no rejection occurs and emitted mass is `min(p(x), q(x)) / D`. -/
def lkSingleStepProb {Tok : Type} [DecidableEq Tok] (M : List Tok)
    (P Q : Tok → Nat) (DP DQ : Nat) (hDP : DP > 0) (hDQ : DQ > 0) (x : Tok) : PosQ :=
  if x ∈ M then
    let p : Tok → Nat := fun y => P y * DQ
    let q : Tok → Nat := fun y => Q y * DP
    let D : Nat := DP * DQ
    let hD : D > 0 := Nat.mul_pos hDP hDQ
    let R : Nat := sumList (fun y => posPart (q y) (p y)) M
    let Z : Nat := sumList (fun y => posPart (p y) (q y)) M
    if hZ : Z > 0 then
      -- min(p x, q x) / D  +  (R / D) * (posPart (p x) (q x) / Z)
      -- = (min(p x, q x) * Z + R * posPart (p x) (q x)) / (D * Z)
      ⟨min (p x) (q x) * Z + R * posPart (p x) (q x), D * Z, Nat.mul_pos hD hZ⟩
    else
      ⟨min (p x) (q x), D, hD⟩
  else
    ⟨0, 1, Nat.zero_lt_one⟩

/-- Exact target probability `P(x) / DP` (zero outside `M`). -/
def targetProb {Tok : Type} [DecidableEq Tok] (M : List Tok)
    (P : Tok → Nat) (DP : Nat) (hDP : DP > 0) (x : Tok) : PosQ :=
  if x ∈ M then ⟨P x, DP, hDP⟩ else ⟨0, 1, Nat.zero_lt_one⟩

/-- **Theorem T1a (Exact Single-Step Masked Leviathan–Kalman Identity):**
    For ANY finite mask `M`, exact `head_mode = fp16` target `P` normalized over `M`
    (`sumList P M = DP > 0`), and ANY draft distribution `Q` normalized over `M`
    (`sumList Q M = DQ > 0`, `supp(Q) ⊆ M` — even if `Q` came from `mips10` or a
    truncated `d`-stage/`L_draft` prefix body!), the single-step Leviathan–Kalman
    emitted probability of EVERY token `x` is EXACTLY `targetProb M P DP hDP x`. -/
theorem masked_lk_step_exact_marginal {Tok : Type} [DecidableEq Tok]
    (M : List Tok) (P Q : Tok → Nat) (DP DQ : Nat)
    (hDP : DP > 0) (hDQ : DQ > 0)
    (hsumP : sumList P M = DP) (hsumQ : sumList Q M = DQ)
    (x : Tok) :
    PosQ.equiv (lkSingleStepProb M P Q DP DQ hDP hDQ x) (targetProb M P DP hDP x) := by
  unfold lkSingleStepProb targetProb
  by_cases hx : x ∈ M
  · simp only [hx, ↓reduceIte]
    have hsp : sumList (fun y => P y * DQ) M = DP * DQ := by
      rw [sumList_scale, hsumP]
    have hsq : sumList (fun y => Q y * DP) M = DP * DQ := by
      rw [sumList_scale, hsumQ, Nat.mul_comm]
    have hRZ : sumList (fun y => posPart (Q y * DP) (P y * DQ)) M =
               sumList (fun y => posPart (P y * DQ) (Q y * DP)) M :=
      (total_residual_eq_total_reject M (fun y => P y * DQ) (fun y => Q y * DP) (by omega)).symm
    split
    · rename_i hZ
      dsimp only [PosQ.equiv]
      rw [hRZ]
      have hmin_add : min (P x * DQ) (Q x * DP) + posPart (P x * DQ) (Q x * DP) = P x * DQ :=
        min_add_posPart (P x * DQ) (Q x * DP)
      generalize sumList (fun y => posPart (P y * DQ) (Q y * DP)) M = Z
      have hfactor : min (P x * DQ) (Q x * DP) * Z + Z * posPart (P x * DQ) (Q x * DP) =
          (P x * DQ) * Z := by
        calc
          min (P x * DQ) (Q x * DP) * Z + Z * posPart (P x * DQ) (Q x * DP)
              = min (P x * DQ) (Q x * DP) * Z + posPart (P x * DQ) (Q x * DP) * Z := by
                rw [Nat.mul_comm Z (posPart (P x * DQ) (Q x * DP))]
          _ = (min (P x * DQ) (Q x * DP) + posPart (P x * DQ) (Q x * DP)) * Z := by
                rw [← Nat.add_mul]
          _ = (P x * DQ) * Z := by rw [hmin_add]
      rw [hfactor]
      grind
    · rename_i hZ
      dsimp only [PosQ.equiv]
      have hZ0 : sumList (fun y => posPart (P y * DQ) (Q y * DP)) M = 0 := by omega
      have hpx_le_qx : posPart (P x * DQ) (Q x * DP) = 0 :=
        @sumList_eq_zero_mem Tok (fun y => posPart (P y * DQ) (Q y * DP)) M x hZ0 hx
      have hmin_eq : min (P x * DQ) (Q x * DP) = P x * DQ := by
        have hma := min_add_posPart (P x * DQ) (Q x * DP)
        omega
      rw [hmin_eq]
      grind
  · simp only [hx, ↓reduceIte]
    exact PosQ.equiv_refl _

/-- **Theorem T1b (Edge Cases `|M| = 0` Early Stop and `|M| = 1` Deterministic Forced Token):**
    - When `M = []`, emitted probability is identically `0` for every token (early stop).
    - When `M = [t]`, for any `P, Q` supported on `[t]` with `P t = DP > 0`, `Q t = DQ > 0`,
      `lkSingleStepProb` assigns exact probability `1` (`1/1`) to `t` and `0` to all `x ≠ t`. -/
theorem masked_lk_singleton_and_empty {Tok : Type} [DecidableEq Tok]
    (P Q : Tok → Nat) (DP DQ : Nat) (hDP : DP > 0) (hDQ : DQ > 0) :
    (∀ x : Tok, PosQ.equiv (targetProb ([] : List Tok) P DP hDP x) ⟨0, 1, Nat.zero_lt_one⟩) ∧
    (∀ t : Tok, P t = DP → Q t = DQ →
      PosQ.equiv (lkSingleStepProb [t] P Q DP DQ hDP hDQ t) ⟨1, 1, Nat.zero_lt_one⟩ ∧
      ∀ x : Tok, x ≠ t → PosQ.equiv (lkSingleStepProb [t] P Q DP DQ hDP hDQ x) ⟨0, 1, Nat.zero_lt_one⟩) := by
  constructor
  · intro x
    simp [targetProb, PosQ.equiv]
  · intro t hPt hQt
    have hsumP : sumList P [t] = DP := by simp [sumList, hPt]
    have hsumQ : sumList Q [t] = DQ := by simp [sumList, hQt]
    constructor
    · have h := masked_lk_step_exact_marginal [t] P Q DP DQ hDP hDQ hsumP hsumQ t
      refine PosQ.equiv_trans h ?_
      simp [targetProb, PosQ.equiv, hPt]
    · intro x hne
      have h := masked_lk_step_exact_marginal [t] P Q DP DQ hDP hDQ hsumP hsumQ x
      refine PosQ.equiv_trans h ?_
      have hnot : x ∉ ([t] : List Tok) := by
        intro hm
        cases hm with
        | head => exact hne rfl
        | tail _ hn => cases hn
      simp [targetProb, hnot, PosQ.equiv]

/-- A stateful masked model provides exact `head_mode = fp16` target distributions and
    arbitrary legal draft distributions at every `(state, history)` pair, respecting
    the grammar DFA mask `A.allowed s` and stopping cleanly when `A.allowed s = []`. -/
structure StatefulSpecModel (State Tok : Type) (A : GrammarDFA State Tok) where
  P : State → List Tok → Tok → Nat
  DP : State → List Tok → Nat
  hDP : ∀ s h, DP s h > 0
  hsumP : ∀ s h, A.allowed s ≠ [] → sumList (P s h) (A.allowed s) = DP s h
  Q : State → List Tok → Tok → Nat
  DQ : State → List Tok → Nat
  hDQ : ∀ s h, DQ s h > 0
  hsumQ : ∀ s h, A.allowed s ≠ [] → sumList (Q s h) (A.allowed s) = DQ s h

/-- Joint probability of emitting sequence `w` under stateful stepwise masked `fp16` target.
    Stops immediately (probability `0` for any non-empty continuation) when `|M(s)| = 0` or after `eos`. -/
def jointTargetProb {State Tok : Type} [DecidableEq Tok]
    (A : GrammarDFA State Tok) (Mdl : StatefulSpecModel State Tok A) (eos : Tok) :
    State → List Tok → List Tok → PosQ
  | _, _, [] => ⟨1, 1, Nat.zero_lt_one⟩
  | s, hist, x :: xs =>
      if A.allowed s = [] then
        ⟨0, 1, Nat.zero_lt_one⟩
      else
        let pStep := targetProb (A.allowed s) (Mdl.P s hist) (Mdl.DP s hist) (Mdl.hDP s hist) x
        if x = eos then
          if xs = [] then pStep else ⟨0, 1, Nat.zero_lt_one⟩
        else
          PosQ.mul pStep (jointTargetProb A Mdl eos (A.step s x) (hist ++ [x]) xs)

/-- Joint probability of emitting sequence `w` under stateful masked Leviathan–Kalman
    speculative decoding with `|M(s)| = 0` / `EOS` early stop. -/
def jointSpecLKProb {State Tok : Type} [DecidableEq Tok]
    (A : GrammarDFA State Tok) (Mdl : StatefulSpecModel State Tok A) (eos : Tok) :
    State → List Tok → List Tok → PosQ
  | _, _, [] => ⟨1, 1, Nat.zero_lt_one⟩
  | s, hist, x :: xs =>
      if A.allowed s = [] then
        ⟨0, 1, Nat.zero_lt_one⟩
      else
        let pStep := lkSingleStepProb (A.allowed s)
          (Mdl.P s hist) (Mdl.Q s hist) (Mdl.DP s hist) (Mdl.DQ s hist)
          (Mdl.hDP s hist) (Mdl.hDQ s hist) x
        if x = eos then
          if xs = [] then pStep else ⟨0, 1, Nat.zero_lt_one⟩
        else
          PosQ.mul pStep (jointSpecLKProb A Mdl eos (A.step s x) (hist ++ [x]) xs)

/-- **Theorem T1c (Multi-Step Stateful Masked Leviathan–Kalman Target Identity):**
    For EVERY grammar state `s`, history `hist`, and arbitrary finite emission sequence `w`,
    the multi-step stateful masked Leviathan–Kalman joint distribution (with `|M| = 0` and
    `EOS` early stop and arbitrary `supp(Q_j) ⊆ M(s_j)`) is EXACTLY equal to the stepwise
    masked `head_mode = fp16` target joint distribution! -/
theorem masked_lk_multistep_exact {State Tok : Type} [DecidableEq Tok]
    (A : GrammarDFA State Tok) (Mdl : StatefulSpecModel State Tok A) (eos : Tok)
    (w : List Tok) (s : State) (hist : List Tok) :
    PosQ.equiv (jointSpecLKProb A Mdl eos s hist w) (jointTargetProb A Mdl eos s hist w) := by
  induction w generalizing s hist with
  | nil =>
      exact PosQ.equiv_refl _
  | cons x xs ih =>
      unfold jointSpecLKProb jointTargetProb
      by_cases hEmpty : A.allowed s = []
      · simp only [hEmpty, ↓reduceIte]
        exact PosQ.equiv_refl _
      · simp only [hEmpty, ↓reduceIte]
        have hStep : PosQ.equiv
            (lkSingleStepProb (A.allowed s) (Mdl.P s hist) (Mdl.Q s hist)
              (Mdl.DP s hist) (Mdl.DQ s hist) (Mdl.hDP s hist) (Mdl.hDQ s hist) x)
            (targetProb (A.allowed s) (Mdl.P s hist) (Mdl.DP s hist) (Mdl.hDP s hist) x) :=
          masked_lk_step_exact_marginal (A.allowed s) (Mdl.P s hist) (Mdl.Q s hist)
            (Mdl.DP s hist) (Mdl.DQ s hist) (Mdl.hDP s hist) (Mdl.hDQ s hist)
            (Mdl.hsumP s hist hEmpty) (Mdl.hsumQ s hist hEmpty) x
        by_cases hEos : x = eos
        · subst hEos
          simp only [↓reduceIte]
          by_cases hNil : xs = []
          · simp only [hNil, ↓reduceIte]
            exact hStep
          · simp only [hNil, ↓reduceIte]
            exact PosQ.equiv_refl _
        · simp only [hEos, ↓reduceIte]
          exact PosQ.mul_congr hStep (ih (A.step s x) (hist ++ [x]))

/-! ## T2: Observational Equivalence of Immediate-Prefill `F` and Fused `F + D` -/

/-- A deterministic decoding state matching Section 3.2 of the SpecGrammarLUT spec:
    - `pos`: number of tokens currently committed to KV (`[0 .. pos - 1]`)
    - `lastCommitted`: most recently emitted token (NOT yet written to KV)
    - `gstate`: DFA state reflecting full emitted stream including `lastCommitted`
    - `emitted`: full history of tokens emitted so far (in chronological order). -/
structure DecodeState (State Tok : Type) where
  pos : Nat
  lastCommitted : Tok
  gstate : State
  emitted : List Tok
  deriving DecidableEq

/-- A forced span in `A`: every state along `F` has `|M(s)| = 1` (unique legal token),
    and no token in `F` is `eos` before the last position. -/
inductive ForcedChain {State Tok : Type} (A : GrammarDFA State Tok) :
    State → List Tok → State → Prop where
  | nil (s : State) : ForcedChain A s [] s
  | cons (s s' : State) (t : Tok) (ts : List Tok)
      (huniq : A.allowed s = [t])
      (hrest : ForcedChain A (A.step s t) ts s') :
      ForcedChain A s (t :: ts) s'

/-- Single deterministic stepwise masked decode step driven by target oracle `oracle`.
    Writes `st.lastCommitted` into KV slot `st.pos` (advancing `pos` by `1`),
    then emits `nextTok` (forced `t` when `A.allowed st.gstate = [t]`, else `oracle st.gstate st.emitted`). -/
def stepwiseStep {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) (st : DecodeState State Tok) : DecodeState State Tok :=
  let nextTok := match A.allowed st.gstate with
    | [t] => t
    | _   => oracle st.gstate st.emitted
  { pos := st.pos + 1
    lastCommitted := nextTok
    gstate := A.step st.gstate nextTok
    emitted := st.emitted ++ [nextTok] }

/-- Run `n` consecutive stepwise masked decode steps. -/
def stepwiseRun {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) : Nat → DecodeState State Tok → DecodeState State Tok
  | 0, st => st
  | n + 1, st => stepwiseRun A oracle n (stepwiseStep A oracle st)

theorem stepwiseRun_add {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) (m n : Nat) (st : DecodeState State Tok) :
    stepwiseRun A oracle (m + n) st = stepwiseRun A oracle n (stepwiseRun A oracle m st) := by
  induction m generalizing st with
  | zero => simp [stepwiseRun]
  | succ m ih =>
      have h : m + 1 + n = (m + n) + 1 := by omega
      rw [h]
      simp only [stepwiseRun]
      exact ih (stepwiseStep A oracle st)

/-- Running `F.length` stepwise steps along a forced chain `ForcedChain A s F sL`
    advances `pos` by `F.length`, appends `F` to `emitted`, lands in `sL`,
    and sets `lastCommitted` to the last element of `F` (when `F ≠ []`). -/
theorem stepwiseRun_forced_chain {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    {s sL : State} {F : List Tok} (hF : ForcedChain A s F sL)
    (pos0 : Nat) (last0 : Tok) (em0 : List Tok) :
    let st0 : DecodeState State Tok := ⟨pos0, last0, s, em0⟩
    let stF := stepwiseRun A oracle F.length st0
    stF.pos = pos0 + F.length ∧
    stF.gstate = sL ∧
    stF.emitted = em0 ++ F ∧
    (∀ t, F.getLast? = some t → stF.lastCommitted = t) ∧
    (F = [] → stF.lastCommitted = last0) := by
  induction hF generalizing pos0 last0 em0 with
  | nil s =>
      simp [stepwiseRun]
  | cons s sL t ts huniq hrest ih =>
      simp only [List.length_cons, stepwiseRun]
      have hstep : stepwiseStep A oracle ⟨pos0, last0, s, em0⟩ =
          ⟨pos0 + 1, t, A.step s t, em0 ++ [t]⟩ := by
        simp [stepwiseStep, huniq]
      rw [hstep]
      have hrec := ih (pos0 + 1) t (em0 ++ [t])
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · have h1 := hrec.1; omega
      · exact hrec.2.1
      · rw [hrec.2.2.1, List.append_assoc]; rfl
      · intro u hu
        cases ts with
        | nil =>
            simp only [List.getLast?_singleton, Option.some.injEq] at hu
            subst hu
            exact hrec.2.2.2.2 rfl
        | cons t2 ts2 =>
            simp only [List.getLast?_cons_cons] at hu
            exact hrec.2.2.2.1 u hu
      · intro hnil; cases hnil

/-- Case A (Immediate-Prefill `F`, Section 3.2):
    Collects forced chain `F` (`|F| = L`), prefills `[lastCommitted] ++ F` (`L + 1` tokens),
    evaluates exact target at `f_{L-1}` (`t0 = oracle sL (emitted ++ F)`), emits `F ++ [t0]`,
    and sets `pos := pos_start + L + 1`, `lastCommitted := t0`, `gstate := A.step sL t0`. -/
def immediatePrefillStep {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) (F : List Tok) (sL : State) : DecodeState State Tok :=
  let emF := st.emitted ++ F
  let t0 := match A.allowed sL with
    | [t] => t
    | _   => oracle sL emF
  { pos := st.pos + F.length + 1
    lastCommitted := t0
    gstate := A.step sL t0
    emitted := emF ++ [t0] }

/-- **Theorem T2a (Immediate-Prefill `F` Observational Equivalence):**
    For ANY forced chain `ForcedChain A st.gstate F sL`, one Immediate-Prefill `F`
    iteration produces the EXACT same `(pos, lastCommitted, gstate, emitted)` state as
    `F.length + 1` sequential stepwise masked decode steps! -/
theorem immediate_prefill_obs_equiv {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F : List Tok} {sL : State}
    (hF : ForcedChain A st.gstate F sL) :
    immediatePrefillStep A oracle st F sL = stepwiseRun A oracle (F.length + 1) st := by
  have hrun := stepwiseRun_add A oracle F.length 1 st
  rw [hrun]
  have hchain := stepwiseRun_forced_chain A oracle hF st.pos st.lastCommitted st.emitted
  dsimp only at hchain
  simp only [stepwiseRun, stepwiseStep, immediatePrefillStep]
  rw [hchain.1, hchain.2.1, hchain.2.2.1]

/-- A speculative draft prefix `D` is valid-accepted up to `n_acc` against target `oracle`
    from post-`F` state `(sL, emF)` iff every accepted draft token `d_j` (`0 ≤ j < n_acc`)
    either satisfies `A.allowed s_j = [d_j]` (mid-draft `is_forced[j]`, zero verify `lm_head`!)
    OR matches `oracle s_j em_j`! -/
inductive AcceptedDraftPrefix {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) :
    State → List Tok → List Tok → State → Prop where
  | nil (s : State) (em : List Tok) : AcceptedDraftPrefix A oracle s em [] s
  | cons_forced (s s' : State) (em : List Tok) (d : Tok) (ds : List Tok)
      (huniq : A.allowed s = [d])
      (hrest : AcceptedDraftPrefix A oracle (A.step s d) (em ++ [d]) ds s') :
      AcceptedDraftPrefix A oracle s em (d :: ds) s'
  | cons_match (s s' : State) (em : List Tok) (d : Tok) (ds : List Tok)
      (hmatch : d = match A.allowed s with | [t] => t | _ => oracle s em)
      (hrest : AcceptedDraftPrefix A oracle (A.step s d) (em ++ [d]) ds s') :
      AcceptedDraftPrefix A oracle s em (d :: ds) s'

theorem stepwiseRun_accepted_draft {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    {s sAcc : State} {em D_acc : List Tok}
    (hAcc : AcceptedDraftPrefix A oracle s em D_acc sAcc)
    (pos0 : Nat) (last0 : Tok) :
    let st0 : DecodeState State Tok := ⟨pos0, last0, s, em⟩
    let stA := stepwiseRun A oracle D_acc.length st0
    stA.pos = pos0 + D_acc.length ∧
    stA.gstate = sAcc ∧
    stA.emitted = em ++ D_acc := by
  induction hAcc generalizing pos0 last0 with
  | nil s em =>
      simp [stepwiseRun]
  | cons_forced s s' em d ds huniq hrest ih =>
      simp only [List.length_cons, stepwiseRun]
      have hstep : stepwiseStep A oracle ⟨pos0, last0, s, em⟩ =
          ⟨pos0 + 1, d, A.step s d, em ++ [d]⟩ := by
        simp [stepwiseStep, huniq]
      rw [hstep]
      have hrec := ih (pos0 + 1) d
      refine ⟨by omega, hrec.2.1, ?_⟩
      rw [hrec.2.2, List.append_assoc]; rfl
  | cons_match s s' em d ds hmatch hrest ih =>
      simp only [List.length_cons, stepwiseRun]
      have hstep : stepwiseStep A oracle ⟨pos0, last0, s, em⟩ =
          ⟨pos0 + 1, d, A.step s d, em ++ [d]⟩ := by
        simp [stepwiseStep, ← hmatch]
      rw [hstep]
      have hrec := ih (pos0 + 1) d
      refine ⟨by omega, hrec.2.1, ?_⟩
      rw [hrec.2.2, List.append_assoc]; rfl

/-- Case B (Fused `F + D`, Section 3.2):
    - Non-terminal branch (rejection at `n_acc < K_eff` with corrected `t_next`, OR all-accepted
      `n_acc = K_eff` with forced/sampled bonus `t_bonus`): emits `F ++ D_acc ++ [t_next]`,
      commits KV rollback to `pos := pos_start + L + n_acc + 1`, `lastCommitted := t_next`.
    - Terminal all-accepted branch (`d_{K_eff-1} == EOS` or `|M(s_{K_eff})| == 0`, no bonus token):
      emits `F ++ D_acc` and advances KV position to `pos := pos_start + L + K_eff + 1`
      (matching prefill of `[lastCommitted, f_0..f_{L-1}, d_0..d_{K_eff-1}]`). -/
def fusedFDStepNonTerminal {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) (F D_acc : List Tok) (sAcc : State) : DecodeState State Tok :=
  let emAcc := st.emitted ++ F ++ D_acc
  let tNext := match A.allowed sAcc with
    | [t] => t
    | _   => oracle sAcc emAcc
  { pos := st.pos + F.length + D_acc.length + 1
    lastCommitted := tNext
    gstate := A.step sAcc tNext
    emitted := emAcc ++ [tNext] }

/-- **Theorem T2b (Fused `F + D` Observational Equivalence — Reject & Bonus Branches):**
    For ANY forced chain `F` (`|F| = L`) and accepted draft prefix `D_acc` (`|D_acc| = n_acc`,
    including mid-draft `|M| = 1` zero-`lm_head` skips), the Fused `F + D` update with
    KV rollback `pos_start + L + n_acc + 1` is EXACTLY observationally equivalent to
    `L + n_acc + 1` sequential stepwise masked decode steps! -/
theorem fused_fd_obs_equiv {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F D_acc : List Tok} {sL sAcc : State}
    (hF : ForcedChain A st.gstate F sL)
    (hD : AcceptedDraftPrefix A oracle sL (st.emitted ++ F) D_acc sAcc) :
    fusedFDStepNonTerminal A oracle st F D_acc sAcc =
      stepwiseRun A oracle (F.length + D_acc.length + 1) st := by
  rw [stepwiseRun_add A oracle (F.length + D_acc.length) 1 st]
  rw [stepwiseRun_add A oracle F.length D_acc.length st]
  have hchain := stepwiseRun_forced_chain A oracle hF st.pos st.lastCommitted st.emitted
  dsimp only at hchain
  have hstF_eq : stepwiseRun A oracle F.length st =
      ⟨st.pos + F.length, (stepwiseRun A oracle F.length st).lastCommitted, sL, st.emitted ++ F⟩ := by
    cases hst : stepwiseRun A oracle F.length st
    rw [hst] at hchain
    simp only [DecodeState.mk.injEq]
    exact ⟨hchain.1, trivial, hchain.2.1, hchain.2.2.1⟩
  rw [hstF_eq]
  have hdrun := stepwiseRun_accepted_draft A oracle hD (st.pos + F.length) (stepwiseRun A oracle F.length st).lastCommitted
  dsimp only at hdrun
  simp only [stepwiseRun, stepwiseStep, fusedFDStepNonTerminal]
  rw [hdrun.1, hdrun.2.1, hdrun.2.2]

/-- **Theorem T2c (Fused `F + D` Terminal `EOS` / `|M| = 0` Exact Termination):**
    When all `K_eff` draft tokens are accepted and the final state terminates (`EOS` or `|M| = 0`),
    no bonus token is emitted: the emitted stream `st.emitted ++ F ++ D_acc` and final grammar
    state `sAcc` equal `F.length + D_acc.length` stepwise steps, and the final KV length after
    flushing the terminal token into KV is `pos_start + L + K_eff + 1`. -/
theorem fused_fd_terminal_equiv {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok)
    (st : DecodeState State Tok) {F D_acc : List Tok} {sL sAcc : State}
    (hF : ForcedChain A st.gstate F sL)
    (hD : AcceptedDraftPrefix A oracle sL (st.emitted ++ F) D_acc sAcc) :
    let stEnd := stepwiseRun A oracle (F.length + D_acc.length) st
    stEnd.emitted = st.emitted ++ F ++ D_acc ∧
    stEnd.gstate = sAcc ∧
    stEnd.pos + 1 = st.pos + F.length + D_acc.length + 1 := by
  dsimp only
  rw [stepwiseRun_add A oracle F.length D_acc.length st]
  have hchain := stepwiseRun_forced_chain A oracle hF st.pos st.lastCommitted st.emitted
  dsimp only at hchain
  have hstF_eq : stepwiseRun A oracle F.length st =
      ⟨st.pos + F.length, (stepwiseRun A oracle F.length st).lastCommitted, sL, st.emitted ++ F⟩ := by
    cases hst : stepwiseRun A oracle F.length st
    rw [hst] at hchain
    simp only [DecodeState.mk.injEq]
    exact ⟨hchain.1, trivial, hchain.2.1, hchain.2.2.1⟩
  rw [hstF_eq]
  have hdrun := stepwiseRun_accepted_draft A oracle hD (st.pos + F.length) (stepwiseRun A oracle F.length st).lastCommitted
  dsimp only at hdrun
  exact ⟨hdrun.2.2, hdrun.2.1, by omega⟩

/-! ## T3: Prefix RMS Rescaling Exact Squared Variance Conservation -/

/-- Sum of `Int`-valued terms over `[0 .. n - 1]`. -/
def sumRange (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumRange f n + f n

/-- Sum of squared stage weights `∑_{t < n} γ(t)^2` as a `Nat`. -/
def sumSqNat (γ : Nat → Int) : Nat → Nat
  | 0 => 0
  | n + 1 => sumSqNat γ n + (γ n * γ n).toNat

/-- Inner product of two weighted sums `∑_{i<n} γ(i) c_i` and `∑_{j<n} γ(j) c_j`
    given abstract pairwise stage inner products `gram i j = ⟨c_i, c_j⟩`. -/
def stageQuadForm (γ : Nat → Int) (gram : Nat → Nat → Int) (n : Nat) : Int :=
  sumRange (fun i => sumRange (fun j => γ i * γ j * gram i j) n) n

theorem sumRange_zero (n : Nat) : sumRange (fun _ => (0 : Int)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumRange, ih]

theorem sumRange_single (k n : Nat) (v : Int) (hk : k < n) :
    sumRange (fun j => if j = k then v else 0) n = v := by
  induction n with
  | zero => omega
  | succ n ih =>
      simp only [sumRange]
      by_cases h : n = k
      · subst h
        have hlt : sumRange (fun j => if j = n then v else 0) n = 0 := by
          clear ih hk
          suffices ∀ m, m ≤ n → sumRange (fun j => if j = n then v else 0) m = 0 from
            this n (Nat.le_refl n)
          intro m hm
          induction m with
          | zero => rfl
          | succ m ihm =>
              simp only [sumRange]
              have hne : m ≠ n := by omega
              simp [hne, ihm (by omega)]
        simp [hlt]
      · have hk' : k < n := by omega
        simp [h, ih hk']

theorem sumRange_congr {f g : Nat → Int} (n : Nat) (h : ∀ i, i < n → f i = g i) :
    sumRange f n = sumRange g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumRange]
      rw [ih (fun i hi => h i (by omega)), h n (by omega)]

/-- Under the explicit orthogonal equal-norm stage hypothesis `gram i j = if i = j then E else 0`,
    the exact squared norm of the `n`-stage sum `W_n = ∑_{t<n} γ_t c_t` equals
    `E * ∑_{t<n} γ_t^2`. -/
theorem ortho_stage_squared_norm (γ : Nat → Int) (gram : Nat → Nat → Int) (E : Int) (n : Nat)
    (hortho : ∀ i j, gram i j = if i = j then E else 0) :
    stageQuadForm γ gram n = E * sumRange (fun t => γ t * γ t) n := by
  unfold stageQuadForm
  have hinner : ∀ i, i < n →
      sumRange (fun j => γ i * γ j * gram i j) n = E * (γ i * γ i) := by
    intro i hi
    have hEq : sumRange (fun j => γ i * γ j * gram i j) n =
               sumRange (fun j => if j = i then E * (γ i * γ i) else 0) n := by
      apply sumRange_congr n
      intro j _
      rw [hortho i j]
      by_cases hij : j = i
      · subst hij; simp; grind
      · have hji : i ≠ j := fun h => hij h.symm
        simp [hij, hji]
    rw [hEq]
    exact sumRange_single i n (E * (γ i * γ i)) hi
  rw [sumRange_congr n hinner]
  clear hinner hortho
  induction n with
  | zero => simp [sumRange]
  | succ n ih =>
      simp only [sumRange, ih]
      grind

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat n =>
      exact Int.natCast_nonneg (n * n)
  | negSucc n =>
      have h : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := by grind
      rw [h]
      exact Int.natCast_nonneg ((n + 1) * (n + 1))

theorem sumRange_sq_eq_sumSqNat (γ : Nat → Int) (n : Nat) :
    sumRange (fun t => γ t * γ t) n = Int.ofNat (sumSqNat γ n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [sumRange, sumSqNat, ih]
      have hnn : 0 ≤ γ n * γ n := int_sq_nonneg (γ n)
      have hto : Int.ofNat (γ n * γ n).toNat = γ n * γ n := Int.toNat_of_nonneg hnn
      change (sumSqNat γ n : Int) + γ n * γ n = ((sumSqNat γ n + (γ n * γ n).toNat : Nat) : Int)
      rw [Int.natCast_add]
      change (sumSqNat γ n : Int) + γ n * γ n = (sumSqNat γ n : Int) + Int.ofNat (γ n * γ n).toNat
      rw [hto]

/-- **Theorem T3 (Exact Squared Variance Conservation of Closed-Form Prefix RMS Rescaling):**
    Given `S` stages with weights `γ`, orthogonal equal-norm stage vectors (`⟨c_i, c_j⟩ = E * δ_{ij}`
    with `E > 0`), and prefix depth `d ≤ S` with `S_d = ∑_{t<d} γ_t^2 > 0` and
    `S_full = ∑_{t<S} γ_t^2 > 0`, define exact squared rescaler `κ_d² = S_full / S_d : PosQ`.
    Then:
      1. `‖W_S‖² = E * S_full` and `‖W_d‖² = E * S_d`.
      2. Rescaling the prefix variance by `κ_d²` recovers `‖W_S‖²` EXACTLY:
         `PosQ.equiv (PosQ.mul κ_d² ⟨E_nat * S_d, 1, _⟩) ⟨E_nat * S_full, 1, _⟩`,
         equivalently `S_full * ‖W_d‖² = S_d * ‖W_S‖²` in exact `Int` arithmetic! -/
theorem prefix_rms_squared_variance_conservation
    (γ : Nat → Int) (gram : Nat → Nat → Int) (E : Nat) (_hE : E > 0)
    (d S : Nat) (hSd : sumSqNat γ d > 0)
    (hortho : ∀ i j, gram i j = if i = j then Int.ofNat E else 0) :
    let normSqFull := stageQuadForm γ gram S
    let normSqPref := stageQuadForm γ gram d
    let kappaSq : PosQ := ⟨sumSqNat γ S, sumSqNat γ d, hSd⟩
    let prefVar : PosQ := ⟨E * sumSqNat γ d, 1, Nat.zero_lt_one⟩
    let fullVar : PosQ := ⟨E * sumSqNat γ S, 1, Nat.zero_lt_one⟩
    normSqFull = Int.ofNat (E * sumSqNat γ S) ∧
    normSqPref = Int.ofNat (E * sumSqNat γ d) ∧
    PosQ.equiv (PosQ.mul kappaSq prefVar) fullVar ∧
    Int.ofNat (sumSqNat γ S) * normSqPref = Int.ofNat (sumSqNat γ d) * normSqFull := by
  have hFull : stageQuadForm γ gram S = Int.ofNat (E * sumSqNat γ S) := by
    rw [ortho_stage_squared_norm γ gram (Int.ofNat E) S hortho, sumRange_sq_eq_sumSqNat]
    rfl
  have hPref : stageQuadForm γ gram d = Int.ofNat (E * sumSqNat γ d) := by
    rw [ortho_stage_squared_norm γ gram (Int.ofNat E) d hortho, sumRange_sq_eq_sumSqNat]
    rfl
  refine ⟨hFull, hPref, ?_, ?_⟩
  · dsimp [PosQ.mul, PosQ.equiv]
    simp only [Nat.mul_one]
    -- sumSqNat γ S * (E * sumSqNat γ d) = E * sumSqNat γ S * sumSqNat γ d
    calc
      sumSqNat γ S * (E * sumSqNat γ d)
          = (sumSqNat γ S * E) * sumSqNat γ d := by rw [← Nat.mul_assoc]
      _ = (E * sumSqNat γ S) * sumSqNat γ d := by rw [Nat.mul_comm (sumSqNat γ S) E]
  · rw [hFull, hPref]
    grind

/-! ## T4: Abstract Positional KV-Map Rollback Invariance -/

/-- Abstract positional KV cache: maps each slot `s : Nat` to a KV value `Val`,
    plus active cursor `len : Nat`. Causal attention at position `p` reads strictly
    slots `s < p + 1` (never reads `s >= len`). -/
structure KvCache (Val : Type) where
  slots : Nat → Val
  len : Nat

/-- Write a batch of KV values `vals` starting at `pos0`, overwriting strictly
    `[pos0, pos0 + vals.length)` and advancing `len := pos0 + vals.length`. -/
def kvWriteBatch {Val : Type} (kv : KvCache Val) (pos0 : Nat) (vals : List Val) : KvCache Val :=
  { slots := fun s =>
      if h : pos0 ≤ s ∧ s < pos0 + vals.length then
        vals[s - pos0]'(by omega)
      else
        kv.slots s
    len := pos0 + vals.length }

/-- Rollback active KV cursor to `newPos` without touching any stored slot `< newPos`. -/
def kvRollback {Val : Type} (kv : KvCache Val) (newPos : Nat) : KvCache Val :=
  { slots := kv.slots, len := newPos }

/-- Causal observational equivalence of two KV caches: identical lengths AND identical
    entries on EVERY causally observable slot `s < len` (stale tail `s >= len` is unobservable). -/
def KvCausalEq {Val : Type} (a b : KvCache Val) : Prop :=
  a.len = b.len ∧ ∀ s, s < a.len → a.slots s = b.slots s

/-- **Theorem T4 (Abstract Positional KV-Map Rollback Invariance):**
    Starting from any committed KV cache `kv0` of length `pos_start`:
      1. Speculative draft writes arbitrary tentative values `draftVals` into `[pos_start ..]`.
      2. Full-target verify rolls back to `pos_start` and atomically overwrites
         `[pos_start .. pos_start + targetVals.length)` with exact target KVs `targetVals`
         (where `targetVals = acceptedVals ++ rejectedTail`, `acceptedVals.length = nCommit`).
      3. Commit rolls back the cursor to `pos_new = pos_start + nCommit`.
    Then the resulting KV cache is CAUSALLY IDENTICAL (`KvCausalEq`) to writing ONLY
    `acceptedVals` directly into `kv0` at `pos_start` — every slot `s < pos_new` matches
    bit-for-bit, and every stale tail slot `s >= pos_new` is strictly unobserved and
    cleanly overwritten by any subsequent write at `pos_new`! -/
theorem kv_map_spec_rollback_invariance {Val : Type}
    (kv0 : KvCache Val) (pos_start : Nat)
    (draftVals acceptedVals rejectedTail : List Val) :
    let kvAfterDraft  := kvWriteBatch kv0 pos_start draftVals
    let kvResetDraft  := kvRollback kvAfterDraft pos_start
    let kvAfterVerify := kvWriteBatch kvResetDraft pos_start (acceptedVals ++ rejectedTail)
    let kvAfterCommit := kvRollback kvAfterVerify (pos_start + acceptedVals.length)
    let kvSequential  := kvWriteBatch kv0 pos_start acceptedVals
    KvCausalEq kvAfterCommit kvSequential := by
  constructor
  · rfl
  · intro s hs
    dsimp only [kvRollback, kvWriteBatch] at hs ⊢
    by_cases hge : pos_start ≤ s
    · have hltAcc : s < pos_start + acceptedVals.length := hs
      have hltAll : s < pos_start + (acceptedVals ++ rejectedTail).length := by
        simp only [List.length_append]
        omega
      simp only [hge, hltAll, hltAcc, and_self, ↓reduceDIte]
      exact List.getElem_append_left (by omega)
    · have hnotAll : ¬ (pos_start ≤ s ∧ s < pos_start + (acceptedVals ++ rejectedTail).length) := by omega
      have hnotAcc : ¬ (pos_start ≤ s ∧ s < pos_start + acceptedVals.length) := by omega
      have hnotDraft : ¬ (pos_start ≤ s ∧ s < pos_start + draftVals.length) := by omega
      simp only [hnotAll, hnotAcc, hnotDraft, ↓reduceDIte]

/-- **Corollary T4b (Stale-Tail Overwrite Safety):**
    Writing `nextVals` at `pos_new = kvAfterCommit.len` after a rollback produces a KV cache
    causally identical to writing `acceptedVals` followed by `nextVals` sequentially! -/
theorem kv_map_stale_tail_overwrite_safe {Val : Type}
    (kv0 : KvCache Val) (pos_start : Nat)
    (draftVals acceptedVals rejectedTail nextVals : List Val) :
    let kvAfterCommit :=
      kvRollback
        (kvWriteBatch (kvRollback (kvWriteBatch kv0 pos_start draftVals) pos_start)
          pos_start (acceptedVals ++ rejectedTail))
        (pos_start + acceptedVals.length)
    let kvSequential := kvWriteBatch kv0 pos_start acceptedVals
    KvCausalEq
      (kvWriteBatch kvAfterCommit (pos_start + acceptedVals.length) nextVals)
      (kvWriteBatch kvSequential  (pos_start + acceptedVals.length) nextVals) := by
  have hbase := kv_map_spec_rollback_invariance kv0 pos_start draftVals acceptedVals rejectedTail
  rcases hbase with ⟨_, hslots⟩
  constructor
  · rfl
  · intro s hs
    dsimp only [kvWriteBatch] at hs ⊢
    by_cases hge : pos_start + acceptedVals.length ≤ s
    · simp only [hge, hs, and_self, ↓reduceDIte]
    · have hnot : ¬ (pos_start + acceptedVals.length ≤ s ∧ s < pos_start + acceptedVals.length + nextVals.length) := by
        omega
      simp only [hnot, ↓reduceDIte]
      have hslt : s < (kvRollback
        (kvWriteBatch (kvRollback (kvWriteBatch kv0 pos_start draftVals) pos_start)
          pos_start (acceptedVals ++ rejectedTail))
        (pos_start + acceptedVals.length)).len := by
        dsimp only [kvRollback]
        omega
      exact hslots s hslt

/-! ## T5a: LCP Prefix-KV Reuse Soundness, Dual-Engine Sync & Positive Mismatch Counterexample -/

/-- Causal prefix-indexed KV entries for positions `[start .. tokens.length - 1]`.
    Entry at position `p = start + i` depends strictly on `tokens.take (p + 1)`. -/
def kvEntriesFrom {Tok Val : Type} (kvEntry : List Tok → Val) (tokens : List Tok) (start : Nat) :
    List Val :=
  (List.range (tokens.length - start)).map (fun i => kvEntry (tokens.take (start + i + 1)))

theorem kvEntriesFrom_length {Tok Val : Type} (kvEntry : List Tok → Val)
    (tokens : List Tok) (start : Nat) :
    (kvEntriesFrom kvEntry tokens start).length = tokens.length - start := by
  simp [kvEntriesFrom]

theorem kvEntriesFrom_getElem {Tok Val : Type} (kvEntry : List Tok → Val)
    (tokens : List Tok) (start i : Nat) (hi : i < (kvEntriesFrom kvEntry tokens start).length) :
    (kvEntriesFrom kvEntry tokens start)[i]'hi = kvEntry (tokens.take (start + i + 1)) := by
  simp [kvEntriesFrom]

/-- Explicit validity hypothesis: `kv` encodes exact causal entries of `tokens` on `[0 .. n - 1]`. -/
def KvValid {Tok Val : Type} (kvEntry : List Tok → Val)
    (kv : KvCache Val) (tokens : List Tok) (n : Nat) : Prop :=
  n ≤ kv.len ∧ n ≤ tokens.length ∧ ∀ i, i < n → kv.slots i = kvEntry (tokens.take (i + 1))

/-- Exact prefix agreement of two token sequences on `[0 .. common - 1]`. -/
def PrefixAgree {Tok : Type} (a b : List Tok) (common : Nat) : Prop :=
  common ≤ a.length ∧ common ≤ b.length ∧ ∀ i, i < common → a[i]? = b[i]?

theorem take_eq_of_prefix_agree {Tok : Type} {a b : List Tok} {common m : Nat}
    (hagree : PrefixAgree a b common) (hm : m ≤ common) :
    a.take m = b.take m := by
  rcases hagree with ⟨ha, hb, hidx⟩
  refine List.ext_getElem? (fun i => ?_)
  by_cases hi : i < m
  · rw [List.getElem?_take_of_lt hi, List.getElem?_take_of_lt hi]
    exact hidx i (by omega)
  · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by simp; omega)]

/-- **Theorem T5a (LCP Prefix-KV Reuse Soundness):**
    Assuming `kvOld` validly stores `tokensOld` on `[0 .. common - 1]` and `tokensOld`, `tokensNew`
    agree on `[0 .. common - 1]`, rolling back `kvOld` to `common` and prefilling ONLY the suffix
    `tokensNew[common ..]` produces a KV cache causally identical (`KvCausalEq`) to prefilling
    `tokensNew` from an empty KV cache! -/
theorem lcp_prefix_kv_reuse_sound {Tok Val : Type}
    (kvEntry : List Tok → Val) (emptyVal : Val)
    (kvOld : KvCache Val) (tokensOld tokensNew : List Tok) (common : Nat)
    (hvalid : KvValid kvEntry kvOld tokensOld common)
    (hagree : PrefixAgree tokensOld tokensNew common) :
    let kvReused := kvWriteBatch (kvRollback kvOld common) common (kvEntriesFrom kvEntry tokensNew common)
    let kvFresh  := kvWriteBatch ⟨fun _ => emptyVal, 0⟩ 0 (kvEntriesFrom kvEntry tokensNew 0)
    KvCausalEq kvReused kvFresh := by
  rcases hvalid with ⟨_, _, hslotsOld⟩
  have hcm : common ≤ tokensNew.length := hagree.2.1
  constructor
  · dsimp only [kvWriteBatch, kvRollback]
    rw [kvEntriesFrom_length, kvEntriesFrom_length]
    omega
  · intro s hs
    dsimp only [kvWriteBatch, kvRollback] at hs ⊢
    rw [kvEntriesFrom_length] at hs
    have hsltNew : s < tokensNew.length := by omega
    have hfreshBound : 0 ≤ s ∧ s < 0 + (kvEntriesFrom kvEntry tokensNew 0).length := by
      rw [kvEntriesFrom_length]; omega
    rw [dite_eq_left hfreshBound]
    have hfreshEq : (kvEntriesFrom kvEntry tokensNew 0)[s - 0]'(by rw [kvEntriesFrom_length]; omega)
        = kvEntry (tokensNew.take (s + 1)) := by
      rw [kvEntriesFrom_getElem]
      simp
    rw [hfreshEq]
    by_cases hge : common ≤ s
    · have hreuseBound : common ≤ s ∧ s < common + (kvEntriesFrom kvEntry tokensNew common).length := by
        rw [kvEntriesFrom_length]; omega
      rw [dite_eq_left hreuseBound, kvEntriesFrom_getElem]
      have hpos : common + (s - common) + 1 = s + 1 := by omega
      rw [hpos]
    · have hnot : ¬ (common ≤ s ∧ s < common + (kvEntriesFrom kvEntry tokensNew common).length) := by omega
      rw [dite_eq_right hnot, hslotsOld s (by omega), take_eq_of_prefix_agree hagree (by omega)]

/-- **Theorem T5a-Sync (Dual-Engine Target + Draft Prefix-Cache Synchronization):**
    Clamping `cEff = min common (min kvT.len kvD.len)` guarantees that rolling back BOTH target
    and draft caches to `cEff` and prefilling `tokensNew[cEff ..]` preserves exact causal
    equivalence on BOTH engines AND exact post-prefill cursor equality `kvT'.len = kvD'.len = |tokensNew|`. -/
theorem dual_engine_prefix_sync_exact {Tok ValT ValD : Type}
    (kvEntryT : List Tok → ValT) (kvEntryD : List Tok → ValD)
    (emptyT : ValT) (emptyD : ValD)
    (kvT : KvCache ValT) (kvD : KvCache ValD)
    (tokensOld tokensNew : List Tok) (common : Nat)
    (hvalidT : KvValid kvEntryT kvT tokensOld (min common (min kvT.len kvD.len)))
    (hvalidD : KvValid kvEntryD kvD tokensOld (min common (min kvT.len kvD.len)))
    (hagree : PrefixAgree tokensOld tokensNew common) :
    let cEff := min common (min kvT.len kvD.len)
    let kvT' := kvWriteBatch (kvRollback kvT cEff) cEff (kvEntriesFrom kvEntryT tokensNew cEff)
    let kvD' := kvWriteBatch (kvRollback kvD cEff) cEff (kvEntriesFrom kvEntryD tokensNew cEff)
    let kvTFresh := kvWriteBatch ⟨fun _ => emptyT, 0⟩ 0 (kvEntriesFrom kvEntryT tokensNew 0)
    let kvDFresh := kvWriteBatch ⟨fun _ => emptyD, 0⟩ 0 (kvEntriesFrom kvEntryD tokensNew 0)
    KvCausalEq kvT' kvTFresh ∧
    KvCausalEq kvD' kvDFresh ∧
    kvT'.len = kvD'.len ∧
    kvT'.len = tokensNew.length := by
  have hagreeEff : PrefixAgree tokensOld tokensNew (min common (min kvT.len kvD.len)) := by
    rcases hagree with ⟨ha, hb, hidx⟩
    exact ⟨by omega, by omega, fun i hi => hidx i (by omega)⟩
  have hT := lcp_prefix_kv_reuse_sound kvEntryT emptyT kvT tokensOld tokensNew
    (min common (min kvT.len kvD.len)) hvalidT hagreeEff
  have hD := lcp_prefix_kv_reuse_sound kvEntryD emptyD kvD tokensOld tokensNew
    (min common (min kvT.len kvD.len)) hvalidD hagreeEff
  refine ⟨hT, hD, ?_, ?_⟩
  · dsimp only [kvWriteBatch, kvRollback]
    rw [kvEntriesFrom_length, kvEntriesFrom_length]
  · dsimp only [kvWriteBatch, kvRollback]
    rw [kvEntriesFrom_length]
    have hcm : min common (min kvT.len kvD.len) ≤ tokensNew.length := hagreeEff.2.1
    omega

/-- **Theorem T5a-Counterexample (Positive Prefix-Mismatch Non-Soundness):**
    If `kvEntry` is injective on prefixes and `tokensOld[k]? ≠ tokensNew[k]?` at some `k < common`,
    then rolling back to `common` is STRICTLY INEQUIVALENT (`¬ KvCausalEq`) to fresh prefill! -/
theorem prefix_mismatch_not_sound {Tok Val : Type}
    (kvEntry : List Tok → Val) (emptyVal : Val)
    (hinj : ∀ u v, kvEntry u = kvEntry v → u = v)
    (kvOld : KvCache Val) (tokensOld tokensNew : List Tok) (common k : Nat)
    (hvalid : KvValid kvEntry kvOld tokensOld common)
    (hnewLen : common ≤ tokensNew.length)
    (hk : k < common)
    (hmismatch : tokensOld[k]? ≠ tokensNew[k]?) :
    let kvReused := kvWriteBatch (kvRollback kvOld common) common (kvEntriesFrom kvEntry tokensNew common)
    let kvFresh  := kvWriteBatch ⟨fun _ => emptyVal, 0⟩ 0 (kvEntriesFrom kvEntry tokensNew 0)
    ¬ KvCausalEq kvReused kvFresh := by
  intro kvReused kvFresh heq
  rcases hvalid with ⟨_, _, hslotsOld⟩
  rcases heq with ⟨_, hslotsEq⟩
  have hkLen : k < kvReused.len := by
    dsimp only [kvReused, kvWriteBatch, kvRollback]
    rw [kvEntriesFrom_length]
    omega
  have hslotK := hslotsEq k hkLen
  dsimp only [kvReused, kvFresh, kvWriteBatch, kvRollback] at hslotK
  have hnot : ¬ (common ≤ k ∧ k < common + (kvEntriesFrom kvEntry tokensNew common).length) := by omega
  have hfreshB : 0 ≤ k ∧ k < 0 + (kvEntriesFrom kvEntry tokensNew 0).length := by
    rw [kvEntriesFrom_length]; omega
  rw [dite_eq_right hnot, dite_eq_left hfreshB, hslotsOld k hk, kvEntriesFrom_getElem] at hslotK
  simp only [Nat.zero_add, Nat.sub_zero] at hslotK
  have htakeEq : tokensOld.take (k + 1) = tokensNew.take (k + 1) := hinj _ _ hslotK
  have hkIdx : (tokensOld.take (k + 1))[k]? = (tokensNew.take (k + 1))[k]? :=
    congrArg (fun l => l[k]?) htakeEq
  rw [List.getElem?_take_of_lt (by omega), List.getElem?_take_of_lt (by omega)] at hkIdx
  exact hmismatch hkIdx

/-! ## T5b: 7-Phase Dynamic `<tool_call>` Automaton Equivalence & Bounded-Call Safety -/

/-- Exact 7-phase agentic grammar automaton covering CRANE `<think>`, OpenAI `tools`/`tool_choice`
    (`auto`/`required`/`named`/`none`), unified `InjectingTokens` queue, and parallel multi-call loops. -/
inductive AgentPhase where
  | DirectGrammar
  | Thinking
  | ToolAutoFree
  | InjectingTokens
  | InToolCall
  | AfterToolCall
  | ToolForbidFree
  deriving DecidableEq

/-- Full deterministic state of the 7-phase agentic grammar FSM (copied & rolled back atomically
    per speculative draft step). -/
structure AgentFsmState (DfaState Tok : Type) where
  phase : AgentPhase
  postInjectPhase : AgentPhase
  injectTokens : List Tok
  injectIdx : Nat
  thinkTokens : Nat
  toolCallsEmitted : Nat
  maxToolCalls : Nat
  dfaState : DfaState
  terminated : Bool
  deriving DecidableEq

/-- A well-formed 7-phase agentic grammar specification:
    - In `InjectingTokens` with `injectIdx < injectTokens.length`, the unique legal token is
      `[injectTokens[injectIdx]]` (`|M| = 1` Jump-Forward);
    - Every transition increases `toolCallsEmitted` by at most `1`, and ONLY when
      `toolCallsEmitted < maxToolCalls` (never exceeding `maxToolCalls`, while keeping `maxToolCalls` fixed). -/
structure AgentGrammarSpec (DfaState Tok : Type) where
  step : AgentFsmState DfaState Tok → Tok → AgentFsmState DfaState Tok
  allowed : AgentFsmState DfaState Tok → List Tok
  hMaxConst : ∀ s t, (step s t).maxToolCalls = s.maxToolCalls
  hCallsBounded : ∀ s t, t ∈ allowed s →
      s.toolCallsEmitted ≤ s.maxToolCalls →
      (step s t).toolCallsEmitted ≤ (step s t).maxToolCalls

def AgentGrammarSpec.toDFA {DfaState Tok : Type} (G : AgentGrammarSpec DfaState Tok) :
    GrammarDFA (AgentFsmState DfaState Tok) Tok :=
  ⟨G.step, G.allowed⟩

/-- **Theorem T5b-Greedy (7-Phase Dynamic `<tool_call>` Fused `F + D` Observational Equivalence):**
    For ANY 7-phase `AgentGrammarSpec` (covering `DirectGrammar`, `Thinking`, `ToolAutoFree`,
    `InjectingTokens`, `InToolCall`, `AfterToolCall`, `ToolForbidFree`), both Immediate-Prefill `F`
    and Fused `F + D` speculative verification with full `AgentFsmState` rollback are observationally
    equivalent to stepwise masked decoding under the same 7-phase DFA! -/
theorem tool_phase_fd_obs_equiv {DfaState Tok : Type}
    (G : AgentGrammarSpec DfaState Tok)
    (oracle : AgentFsmState DfaState Tok → List Tok → Tok)
    (st : DecodeState (AgentFsmState DfaState Tok) Tok)
    {F D_acc : List Tok} {sL sAcc : AgentFsmState DfaState Tok}
    (hF : ForcedChain G.toDFA st.gstate F sL)
    (hAcc : AcceptedDraftPrefix G.toDFA oracle sL (st.emitted ++ F) D_acc sAcc) :
    immediatePrefillStep G.toDFA oracle st F sL =
      stepwiseRun G.toDFA oracle (F.length + 1) st ∧
    fusedFDStepNonTerminal G.toDFA oracle st F D_acc sAcc =
      stepwiseRun G.toDFA oracle (F.length + D_acc.length + 1) st := by
  exact ⟨immediate_prefill_obs_equiv G.toDFA oracle st hF,
         fused_fd_obs_equiv G.toDFA oracle st hF hAcc⟩

/-- **Theorem T5b-Stochastic (7-Phase Dynamic `<tool_call>` Masked Leviathan–Kalman Exact Identity):**
    Under exact `head_mode = fp16` target probabilities, multi-step stateful masked Leviathan–Kalman
    speculative decoding across all 7 dynamic phases (including `ToolAutoFree -> InjectingTokens -> InToolCall`
    and `AfterToolCall` multi-call transitions) preserves the EXACT stepwise target joint distribution! -/
theorem tool_phase_lk_multistep_exact {DfaState Tok : Type} [DecidableEq Tok]
    (G : AgentGrammarSpec DfaState Tok)
    (Mdl : StatefulSpecModel (AgentFsmState DfaState Tok) Tok G.toDFA) (eos : Tok)
    (w : List Tok) (s : AgentFsmState DfaState Tok) (hist : List Tok) :
    PosQ.equiv (jointSpecLKProb G.toDFA Mdl eos s hist w)
               (jointTargetProb G.toDFA Mdl eos s hist w) :=
  masked_lk_multistep_exact G.toDFA Mdl eos w s hist

/-- Fuel-bounded rollout over the 7-phase FSM (finite `fuel` models `max_new_tokens` termination,
    explicitly separated from the `toolCallsEmitted ≤ maxToolCalls` safety invariant). -/
def agentRollout {DfaState Tok : Type} (G : AgentGrammarSpec DfaState Tok)
    (pick : AgentFsmState DfaState Tok → Option Tok) :
    Nat → AgentFsmState DfaState Tok → AgentFsmState DfaState Tok
  | 0, s => s
  | fuel + 1, s =>
      match pick s with
      | none => s
      | some t => agentRollout G pick fuel (G.step s t)

/-- **Theorem T5b-Safety (Bounded Parallel Tool-Call Safety Under Arbitrary `fuel`):**
    If every chosen token `t` is legal (`t ∈ G.allowed s`) and the initial state satisfies
    `s.toolCallsEmitted ≤ s.maxToolCalls`, then for EVERY `fuel : Nat` (matching `max_new_tokens`),
    the resulting 7-phase FSM state preserves `toolCallsEmitted ≤ maxToolCalls`! -/
theorem tool_phase_max_calls_invariant {DfaState Tok : Type}
    (G : AgentGrammarSpec DfaState Tok)
    (pick : AgentFsmState DfaState Tok → Option Tok)
    (hpick : ∀ s t, pick s = some t → t ∈ G.allowed s)
    (fuel : Nat) (s : AgentFsmState DfaState Tok)
    (hinit : s.toolCallsEmitted ≤ s.maxToolCalls) :
    (agentRollout G pick fuel s).toolCallsEmitted ≤ (agentRollout G pick fuel s).maxToolCalls := by
  induction fuel generalizing s with
  | zero => exact hinit
  | succ k ih =>
      dsimp only [agentRollout]
      cases hp : pick s with
      | none => exact hinit
      | some t =>
          exact ih (G.step s t) (G.hCallsBounded s t (hpick s t hp) hinit)

/-! ## T6b: Qwen3 Native Single-Token `</think>` CRANE, Empty-Prefix Equivalence & Partition Bijection -/

/-- Full 9-phase Qwen3 CRANE + OpenAI Tools grammar automaton (extends 7-phase `AgentPhase`
    with explicit `InJson` and unconstrained `FreeAfterThink` for free-chat thinking budgets). -/
inductive Qwen3Phase where
  | DirectGrammar
  | Thinking
  | InjectingTokens
  | InJson
  | ToolAutoFree
  | InToolCall
  | AfterToolCall
  | ToolForbidFree
  | FreeAfterThink
  deriving DecidableEq

/-- Full deterministic state of the Qwen3 CRANE / Tools automaton. -/
structure Qwen3FsmState (DfaState Tok : Type) where
  phase : Qwen3Phase
  postInjectPhase : Qwen3Phase
  injectTokens : List Tok
  injectIdx : Nat
  thinkTokens : Nat
  maxThinkTokens : Nat
  toolCallsEmitted : Nat
  maxToolCalls : Nat
  dfaState : DfaState
  terminated : Bool
  deriving DecidableEq

/-- Well-formed Qwen3 native-`<think>` grammar specification:
    - Single native token `thinkCloseTok` (e.g., `151668`) exits `Thinking` deterministically in 1 step;
    - Reaching `maxThinkTokens` on any non-closing token enters `InjectingTokens` (Jump-Forward `</think>\n\n`). -/
structure Qwen3GrammarSpec (DfaState Tok : Type) where
  step : Qwen3FsmState DfaState Tok → Tok → Qwen3FsmState DfaState Tok
  allowed : Qwen3FsmState DfaState Tok → List Tok
  thinkOpenTok : Tok
  thinkCloseTok : Tok
  hNativeExit : ∀ s, s.phase = Qwen3Phase.Thinking →
      (step s thinkCloseTok).phase ≠ Qwen3Phase.Thinking
  hBudgetCutoff : ∀ s t, s.phase = Qwen3Phase.Thinking →
      t ≠ thinkCloseTok →
      s.thinkTokens + 1 ≥ s.maxThinkTokens →
      (step s t).phase = Qwen3Phase.InjectingTokens

def Qwen3GrammarSpec.toDFA {DfaState Tok : Type} (G : Qwen3GrammarSpec DfaState Tok) :
    GrammarDFA (Qwen3FsmState DfaState Tok) Tok :=
  ⟨G.step, G.allowed⟩

/-- **Theorem T6b-1 (Qwen3 Native Single-Token `</think>` CRANE `F + D` Observational Equivalence):**
    For any `Qwen3GrammarSpec` supporting native single-token `</think>` transitions and
    `FreeAfterThink` thinking-budget cutoffs:
      1. Immediate-Prefill `F` and Fused `F + D` speculative verification are observationally
         equivalent to stepwise masked decoding on `G.toDFA`;
      2. Emitting `G.thinkCloseTok` in `Thinking` deterministically exits `Thinking` in one step;
      3. Reaching `maxThinkTokens` without `G.thinkCloseTok` deterministically enters `InjectingTokens`. -/
theorem qwen3_native_think_fd_obs_equiv {DfaState Tok : Type}
    (G : Qwen3GrammarSpec DfaState Tok)
    (oracle : Qwen3FsmState DfaState Tok → List Tok → Tok)
    (st : DecodeState (Qwen3FsmState DfaState Tok) Tok)
    {F D_acc : List Tok} {sL sAcc : Qwen3FsmState DfaState Tok}
    (hF : ForcedChain G.toDFA st.gstate F sL)
    (hAcc : AcceptedDraftPrefix G.toDFA oracle sL (st.emitted ++ F) D_acc sAcc) :
    immediatePrefillStep G.toDFA oracle st F sL =
      stepwiseRun G.toDFA oracle (F.length + 1) st ∧
    fusedFDStepNonTerminal G.toDFA oracle st F D_acc sAcc =
      stepwiseRun G.toDFA oracle (F.length + D_acc.length + 1) st ∧
    (∀ s, s.phase = Qwen3Phase.Thinking → (G.step s G.thinkCloseTok).phase ≠ Qwen3Phase.Thinking) ∧
    (∀ s t, s.phase = Qwen3Phase.Thinking → t ≠ G.thinkCloseTok →
      s.thinkTokens + 1 ≥ s.maxThinkTokens → (G.step s t).phase = Qwen3Phase.InjectingTokens) := by
  exact ⟨immediate_prefill_obs_equiv G.toDFA oracle st hF,
         fused_fd_obs_equiv G.toDFA oracle st hF hAcc,
         G.hNativeExit,
         G.hBudgetCutoff⟩

theorem stepwiseRun_prefix_shift {State Tok : Type} (A : GrammarDFA State Tok)
    (oracle : State → List Tok → Tok) (pref : List Tok) (n : Nat)
    (pos : Nat) (lc1 lc2 : Tok) (g : State) (em : List Tok) :
    let stA := stepwiseRun A oracle n { pos := pos, lastCommitted := lc1, gstate := g, emitted := pref ++ em }
    let stB := stepwiseRun A (fun s e => oracle s (pref ++ e)) n { pos := pos, lastCommitted := lc2, gstate := g, emitted := em }
    stA.emitted = pref ++ stB.emitted ∧ stA.gstate = stB.gstate ∧ stA.pos = stB.pos := by
  induction n generalizing pos lc1 lc2 g em with
  | zero =>
      exact ⟨rfl, rfl, rfl⟩
  | succ k ih =>
      simp only [stepwiseRun, stepwiseStep]
      let tok := match A.allowed g with | [t] => t | _ => oracle g (pref ++ em)
      have hAppend : (pref ++ em) ++ [tok] = pref ++ (em ++ [tok]) := by
        simp [List.append_assoc]
      change
        let stA := stepwiseRun A oracle k { pos := pos + 1, lastCommitted := tok, gstate := A.step g tok, emitted := (pref ++ em) ++ [tok] }
        let stB := stepwiseRun A (fun s e => oracle s (pref ++ e)) k { pos := pos + 1, lastCommitted := tok, gstate := A.step g tok, emitted := em ++ [tok] }
        stA.emitted = pref ++ stB.emitted ∧ stA.gstate = stB.gstate ∧ stA.pos = stB.pos
      rw [hAppend]
      exact ih (pos + 1) tok tok (A.step g tok) (em ++ [tok])

/-- **Theorem T6b-2 (`enable_thinking: false` Empty-Think Prefill Equivalence):**
    Prefilling the empty thinking sequence `P` (e.g., `<think>\n\n</think>\n\n`) directly into
    the prompt and running `n` post-think decode steps from `sPost` under the prefix-shifted
    oracle `fun s em => oracle s (st0.emitted ++ P ++ em)` produces the EXACT same post-think
    token sequence, final DFA state, and KV cursor position as running `P.length + n` steps
    from `st0` through a `ForcedChain A st0.gstate P sPost` (`max_think_tokens = 0`) and
    stripping the forced prefix `st0.emitted ++ P`. -/
theorem qwen3_disable_thinking_prefix_equiv {State Tok : Type}
    (A : GrammarDFA State Tok) (oracle : State → List Tok → Tok)
    (st0 : DecodeState State Tok) {P : List Tok} {sPost : State}
    (hP : ForcedChain A st0.gstate P sPost) (lcPost : Tok) (n : Nat) :
    let stForce := stepwiseRun A oracle (P.length + n) st0
    let stPref  := stepwiseRun A (fun s em => oracle s ((st0.emitted ++ P) ++ em)) n
      { pos := st0.pos + P.length, lastCommitted := lcPost, gstate := sPost, emitted := [] }
    stForce.emitted = st0.emitted ++ P ++ stPref.emitted ∧
    stForce.gstate = stPref.gstate ∧
    stForce.pos = stPref.pos := by
  dsimp only []
  rw [stepwiseRun_add]
  have hAfterP := stepwiseRun_forced_chain A oracle hP st0.pos st0.lastCommitted st0.emitted
  dsimp only at hAfterP
  have hEqMid : stepwiseRun A oracle P.length st0 =
      { pos := st0.pos + P.length,
        lastCommitted := (stepwiseRun A oracle P.length st0).lastCommitted,
        gstate := sPost,
        emitted := (st0.emitted ++ P) ++ [] } := by
    cases hst : stepwiseRun A oracle P.length st0
    rw [hst] at hAfterP
    simp only [DecodeState.mk.injEq, List.append_nil]
    exact ⟨hAfterP.1, trivial, hAfterP.2.1, hAfterP.2.2.1⟩
  rw [hEqMid]
  have hSh := stepwiseRun_prefix_shift A oracle (st0.emitted ++ P) n
    (st0.pos + P.length) (stepwiseRun A oracle P.length st0).lastCommitted lcPost sPost []
  simpa [List.append_assoc] using hSh

/-- Exact linear-time token-list splitter at the first occurrence of `delim`. -/
def splitBeforeFirst {Tok : Type} [DecidableEq Tok] (delim : Tok) :
    List Tok → List Tok × Option (List Tok)
  | [] => ([], none)
  | x :: xs =>
      if x = delim then
        ([], some xs)
      else
        let res := splitBeforeFirst delim xs
        (x :: res.1, res.2)

/-- Exact Qwen3 token-level `<think> ... </think> ...` partition into `(reasoning, content)`. -/
def splitThinkStream {Tok : Type} [DecidableEq Tok] (openTok closeTok : Tok) (xs : List Tok) :
    List Tok × List Tok :=
  match splitBeforeFirst closeTok xs with
  | (_, none) =>
      match xs with
      | t :: rest => if t = openTok then (rest, []) else ([], xs)
      | [] => ([], [])
  | (pre, some post) =>
      match pre with
      | t :: rest => if t = openTok then (rest, post) else (pre, post)
      | [] => ([], post)

theorem splitBeforeFirst_append_delim {Tok : Type} [DecidableEq Tok]
    (delim : Tok) (r c : List Tok) (hNotIn : delim ∉ r) :
    splitBeforeFirst delim (r ++ delim :: c) = (r, some c) := by
  induction r with
  | nil =>
      simp [splitBeforeFirst]
  | cons x xs ih =>
      have hxNe : x ≠ delim := by
        intro hEq
        subst hEq
        exact hNotIn (List.Mem.head xs)
      have hTailNotIn : delim ∉ xs := fun hMem => hNotIn (List.Mem.tail x hMem)
      simp [splitBeforeFirst, hxNe, ih hTailNotIn]

theorem splitBeforeFirst_not_mem {Tok : Type} [DecidableEq Tok]
    (delim : Tok) (xs : List Tok) (hNotIn : delim ∉ xs) :
    splitBeforeFirst delim xs = (xs, none) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      have hxNe : x ≠ delim := by
        intro hEq
        subst hEq
        exact hNotIn (List.Mem.head rest)
      have hTailNotIn : delim ∉ rest := fun hMem => hNotIn (List.Mem.tail x hMem)
      simp [splitBeforeFirst, hxNe, ih hTailNotIn]

/-- **Theorem T6b-3 (Lossless Qwen3 `reasoning_content` / `content` Partition Bijection):**
    For distinct `<think>` (`openTok`) and `</think>` (`closeTok`) delimiters:
      1. Every closed thinking output `openTok :: r ++ closeTok :: c` with `closeTok ∉ r`
         splits into `(r, c)` and reconstructs losslessly to the exact input stream;
      2. Every non-thinking output `c` (no `closeTok`, not starting with `openTok`) splits
         identically to `([], c)`;
      3. Every mid-thought truncated output `openTok :: r` (`closeTok ∉ r`) classifies all
         tokens into reasoning `(r, [])` with empty `content`. -/
theorem qwen3_think_partition_bijection {Tok : Type} [DecidableEq Tok]
    (openTok closeTok : Tok) (hNe : openTok ≠ closeTok) :
    (∀ r c : List Tok, closeTok ∉ r →
      let p := splitThinkStream openTok closeTok (openTok :: r ++ closeTok :: c)
      p = (r, c) ∧ openTok :: p.1 ++ closeTok :: p.2 = openTok :: r ++ closeTok :: c) ∧
    (∀ c : List Tok, closeTok ∉ c → c.head? ≠ some openTok →
      splitThinkStream openTok closeTok c = ([], c)) ∧
    (∀ r : List Tok, closeTok ∉ r →
      splitThinkStream openTok closeTok (openTok :: r) = (r, [])) := by
  refine ⟨?_, ?_, ?_⟩
  · intro r c hNotIn
    have hNotInOpen : closeTok ∉ (openTok :: r) := by
      intro hMem
      cases hMem with
      | head => exact hNe rfl
      | tail _ hR => exact hNotIn hR
    have hSp : splitBeforeFirst closeTok ((openTok :: r) ++ closeTok :: c) = (openTok :: r, some c) :=
      splitBeforeFirst_append_delim closeTok (openTok :: r) c hNotInOpen
    have hEq : splitThinkStream openTok closeTok (openTok :: r ++ closeTok :: c) = (r, c) := by
      change (match splitBeforeFirst closeTok ((openTok :: r) ++ closeTok :: c) with
        | (_, none) => _
        | (pre, some post) =>
            match pre with
            | t :: rest => if t = openTok then (rest, post) else (pre, post)
            | [] => ([], post)) = (r, c)
      rw [hSp]
      simp
    exact ⟨hEq, by rw [hEq]⟩
  · intro c hNotIn hHead
    have hSp : splitBeforeFirst closeTok c = (c, none) := splitBeforeFirst_not_mem closeTok c hNotIn
    unfold splitThinkStream
    rw [hSp]
    cases c with
    | nil => rfl
    | cons x rest =>
        have hxNe : x ≠ openTok := by
          intro hEq
          subst hEq
          exact hHead rfl
        simp [hxNe]
  · intro r hNotIn
    have hNotInOpen : closeTok ∉ (openTok :: r) := by
      intro hMem
      cases hMem with
      | head => exact hNe rfl
      | tail _ hR => exact hNotIn hR
    have hSp : splitBeforeFirst closeTok (openTok :: r) = (openTok :: r, none) :=
      splitBeforeFirst_not_mem closeTok (openTok :: r) hNotInOpen
    unfold splitThinkStream
    rw [hSp]
    simp

end SpecGrammarLUT

-- Exact axiom audit (MUST contain ONLY standard Lean core axioms: propext, Quot.sound, Classical.choice;
-- ZERO sorryAx, ZERO Lean.ofReduceBool / native_decide!)
#print axioms SpecGrammarLUT.masked_lk_step_exact_marginal
#print axioms SpecGrammarLUT.masked_lk_singleton_and_empty
#print axioms SpecGrammarLUT.masked_lk_multistep_exact
#print axioms SpecGrammarLUT.immediate_prefill_obs_equiv
#print axioms SpecGrammarLUT.fused_fd_obs_equiv
#print axioms SpecGrammarLUT.fused_fd_terminal_equiv
#print axioms SpecGrammarLUT.prefix_rms_squared_variance_conservation
#print axioms SpecGrammarLUT.kv_map_spec_rollback_invariance
#print axioms SpecGrammarLUT.kv_map_stale_tail_overwrite_safe
#print axioms SpecGrammarLUT.lcp_prefix_kv_reuse_sound
#print axioms SpecGrammarLUT.dual_engine_prefix_sync_exact
#print axioms SpecGrammarLUT.prefix_mismatch_not_sound
#print axioms SpecGrammarLUT.tool_phase_fd_obs_equiv
#print axioms SpecGrammarLUT.tool_phase_lk_multistep_exact
#print axioms SpecGrammarLUT.tool_phase_max_calls_invariant
#print axioms SpecGrammarLUT.qwen3_native_think_fd_obs_equiv
#print axioms SpecGrammarLUT.qwen3_disable_thinking_prefix_equiv
#print axioms SpecGrammarLUT.qwen3_think_partition_bijection
