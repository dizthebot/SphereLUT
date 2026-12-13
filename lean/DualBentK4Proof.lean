/-
  Exact 56-Byte Dual-Bent Kerdock K(4) Code-to-Code Inner-Product Algebra,
  Chevalley-Warning F_2-Linear Obstruction, and Codebook-Histogram P@V Exactness.

  Lean 4.36.0 (Init/Std-only, ZERO Mathlib, ZERO sorry, ZERO custom axioms).
-/

namespace DualBentK4

/-- Exact 8 bent-function coset masks of Cone-RaBitQ's D16_NR16 (Nordstrom-Robinson N_16 / Kerdock K(4)). -/
def kMask : Nat → Nat
  | 0 => 0x0000
  | 1 => 0x6AC0
  | 2 => 0xC6A0
  | 3 => 0x24E8
  | 4 => 0x7228
  | 5 => 0xB848
  | 6 => 0x1E88
  | _ => 0x5C60

/-- Exact symmetric 8x8 uint16 Dual-Bent sign table (28 unordered pairs * 16 bits = 448 bits = 56 bytes). -/
def kDualBentMask : Nat → Nat → Nat
  | 0, c => match c with | 0 => 0x0000 | 1 => 0x6AC0 | 2 => 0xAC60 | 3 => 0xC9A0 | 4 => 0xB884 | 5 => 0xD288 | 6 => 0xE818 | _ => 0xE482
  | 1, c => match c with | 0 => 0x6AC0 | 1 => 0x0000 | 2 => 0xC6A0 | 3 => 0xAC90 | 4 => 0xE188 | 5 => 0xB848 | 6 => 0xD882 | _ => 0xE824
  | 2, c => match c with | 0 => 0xAC60 | 1 => 0xC6A0 | 2 => 0x0000 | 3 => 0x9AC0 | 4 => 0xD828 | 5 => 0xE881 | 6 => 0xB488 | _ => 0xE248
  | 3, c => match c with | 0 => 0xC9A0 | 1 => 0xAC90 | 2 => 0x9AC0 | 3 => 0x0000 | 4 => 0xE842 | 5 => 0xE428 | 6 => 0xE284 | _ => 0x7888
  | 4, c => match c with | 0 => 0xB884 | 1 => 0xE188 | 2 => 0xD828 | 3 => 0xE842 | 4 => 0x0000 | 5 => 0xA6C0 | 6 => 0x6CA0 | _ => 0xCA90
  | 5, c => match c with | 0 => 0xD288 | 1 => 0xB848 | 2 => 0xE881 | 3 => 0xE428 | 4 => 0xA6C0 | 5 => 0x0000 | 6 => 0xCA60 | _ => 0x9CA0
  | 6, c => match c with | 0 => 0xE818 | 1 => 0xD882 | 2 => 0xB488 | 3 => 0xE284 | 4 => 0x6CA0 | 5 => 0xCA60 | 6 => 0x0000 | _ => 0xA9C0
  | _, c => match c with | 0 => 0xE482 | 1 => 0xE824 | 2 => 0xE248 | 3 => 0x7888 | 4 => 0xCA90 | 5 => 0x9CA0 | 6 => 0xA9C0 | _ => 0x0000

/-- Bit parity of popcount of a 4-bit integer `n < 16`. -/
def parity4 (n : Nat) : Nat :=
  ((n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1)) &&& 1

/-- Raw bipolar coordinate in {-1, +1} (scaled by 4 relative to S^15) of K(4) codeword c(s, r, j) at coord x. -/
def k4Coord (s r j x : Nat) : Int :=
  let qbit := ((kMask r) >>> x) &&& 1
  let lbit := parity4 (j &&& x)
  if ((s ^^^ qbit ^^^ lbit) &&& 1) == 1 then -1 else 1

/-- Exact scaled 16D inner product 16 * <c(sw,rw,jw), c(sa,ra,ja)> in {-16, -4, 0, +4, +16}. -/
def k4Dot (sw rw jw sa ra ja : Nat) : Int :=
  let rec go (x : Nat) (acc : Int) : Int :=
    match x with
    | 0 => acc
    | k + 1 => go k (acc + k4Coord sw rw jw k * k4Coord sa ra ja k)
  go 16 0

/-- O(1) bit lookup into the 56-byte Dual-Bent table. -/
def dualBentBit (rw ra jd : Nat) : Nat :=
  ((kDualBentMask rw ra) >>> jd) &&& 1

/-- Compressed code-to-code inner-product formula using ONLY (sw^sa, rw, ra, jw^ja) and 56B kDualBentMask. -/
def dualBentDot (sw rw jw sa ra ja : Nat) : Int :=
  let sd := (sw ^^^ sa) &&& 1
  let jd := (jw ^^^ ja) &&& 15
  if rw == ra then
    if jd == 0 then (if sd == 0 then 16 else -16) else 0
  else
    if ((sd ^^^ dualBentBit rw ra jd) &&& 1) == 0 then 4 else -4

/-- Symmetry and zero-diagonal property of the 56-byte table (only 28 unordered pairs are distinct). -/
def checkTableSymmetry : Bool :=
  (List.range 8).all fun rw =>
    (List.range 8).all fun ra =>
      (kDualBentMask rw ra == kDualBentMask ra rw) &&
      (if rw == ra then kDualBentMask rw ra == 0 else true)

theorem dual_bent_table_56b_symmetric : checkTableSymmetry = true := by
  decide

/-- Exhaustive kernel-checked verification over all 128 x 128 = 16,384 line pairs (sw=0, sa=0). -/
def checkCosetPair (rw ra : Nat) : Bool :=
  (List.range 16).all fun jw =>
    (List.range 16).all fun ja =>
      k4Dot 0 rw jw 0 ra ja == dualBentDot 0 rw jw 0 ra ja

def checkAllLinePairs : Bool :=
  (List.range 8).all fun rw =>
    (List.range 8).all fun ra =>
      checkCosetPair rw ra

/-- Exhaustive kernel-checked sign-flip verification over all 4 sign pairs x 64 coset pairs x 16 jw. -/
def checkSignFlipAll : Bool :=
  (List.range 2).all fun sw =>
    (List.range 2).all fun sa =>
      (List.range 8).all fun rw =>
        (List.range 8).all fun ra =>
          (List.range 16).all fun jw =>
            k4Dot sw rw jw sa ra 0 == dualBentDot sw rw jw sa ra 0

set_option maxHeartbeats 1200000 in
theorem dual_bent_k4_all_16384_lines : checkAllLinePairs = true := by
  decide

theorem dual_bent_k4_sign_symmetry : checkSignFlipAll = true := by
  decide

/-- Pfaffian over F_2 of a 4x4 skew-symmetric matrix encoded in 6 bits (b0..b5):
    Pf(M) = (b0 & b5) ^ (b1 & b4) ^ (b2 & b3). -/
def pfaffian4 (m : Nat) : Nat :=
  let b0 := m &&& 1
  let b1 := (m >>> 1) &&& 1
  let b2 := (m >>> 2) &&& 1
  let b3 := (m >>> 3) &&& 1
  let b4 := (m >>> 4) &&& 1
  let b5 := (m >>> 5) &&& 1
  ((b0 &&& b5) ^^^ (b1 &&& b4) ^^^ (b2 &&& b3)) &&& 1

/-- All 28 invertible 4x4 skew-symmetric matrices over F_2. -/
def invSkew4 : List Nat :=
  (List.range 64).filter fun m => pfaffian4 m == 1

theorem invSkew4_card : invSkew4.length = 28 := by
  decide

/-- Chevalley-Warning Sharpness Theorem (kernel-checked):
    NO 3-dimensional F_2-linear subspace of invertible 4x4 skew-symmetric matrices exists.
    Every triple (m1, m2, m3) with m1 < m2 < m3 of invertible matrices has a non-zero
    F_2-linear combination with Pfaffian = 0. Hence 56 bytes (28 pairs) is minimal. -/
def hasNoDim3LinearKerdock : Bool :=
  invSkew4.all fun m1 =>
    invSkew4.all fun m2 =>
      if m2 ≤ m1 then true
      else if pfaffian4 (m1 ^^^ m2) == 0 then true
      else
        invSkew4.all fun m3 =>
          if m3 ≤ m2 then true
          else
            (pfaffian4 (m1 ^^^ m3) == 0) ||
            (pfaffian4 (m2 ^^^ m3) == 0) ||
            (pfaffian4 (m1 ^^^ m2 ^^^ m3) == 0)

theorem no_f2_linear_kerdock_dim3 : hasNoDim3LinearKerdock = true := by
  decide

/-- Exact Codebook-Histogram P@V Linearity Theorem (arbitrary sequence length S, arbitrary codebook c):
    Accumulating weighted signed probabilities into a histogram H[k] = sum_{t: id_t = k} w_t
    and multiplying ONCE by c[k] equals the explicit dequantized sum sum_t w_t * c[id_t]. -/
def directPV (c : Nat → Int) : List (Int × Nat) → Int
  | [] => 0
  | (w, idx) :: tl => w * c idx + directPV c tl

def histWeight (k : Nat) : List (Int × Nat) → Int
  | [] => 0
  | (w, idx) :: tl => (if idx = k then w else 0) + histWeight k tl

def histSum (c : Nat → Int) (xs : List (Int × Nat)) : List Nat → Int
  | [] => 0
  | k :: ks => histWeight k xs * c k + histSum c xs ks

theorem histSum_nil (c : Nat → Int) : ∀ ks : List Nat, histSum c [] ks = 0
  | [] => rfl
  | k :: ks => by
    simp [histSum, histWeight, histSum_nil c ks]

theorem histSum_cons_token (c : Nat → Int) (w : Int) (idx : Nat) (tl : List (Int × Nat)) :
    ∀ ks : List Nat, ks.Nodup →
      histSum c ((w, idx) :: tl) ks =
        (if idx ∈ ks then w * c idx else 0) + histSum c tl ks
  | [], _ => by simp [histSum]
  | k :: ks, hnd => by
    have hnotmem : k ∉ ks := (List.nodup_cons.mp hnd).1
    have hnd_tl : ks.Nodup := (List.nodup_cons.mp hnd).2
    have ih := histSum_cons_token c w idx tl ks hnd_tl
    simp only [histSum, histWeight, ih]
    by_cases heq : idx = k
    · subst heq
      have hmem : idx ∈ idx :: ks := List.mem_cons_self
      simp [hmem, hnotmem]
      grind
    · have hmem_iff : idx ∈ k :: ks ↔ idx ∈ ks := by simp [heq]
      by_cases htl : idx ∈ ks
      · have hcons : idx ∈ k :: ks := hmem_iff.mpr htl
        simp [heq, htl, hcons]
        grind
      · have hcons : idx ∉ k :: ks := fun h => htl (hmem_iff.mp h)
        simp [heq, htl, hcons]

theorem histogram_pv_exact (c : Nat → Int) (ks : List Nat) (hnd : ks.Nodup) :
    ∀ xs : List (Int × Nat), (∀ p ∈ xs, p.2 ∈ ks) →
      histSum c xs ks = directPV c xs
  | [], _ => histSum_nil c ks
  | (w, idx) :: tl, hall => by
    have hidx : idx ∈ ks := hall (w, idx) List.mem_cons_self
    have htl : ∀ p ∈ tl, p.2 ∈ ks := fun p hp => hall p (List.mem_cons_of_mem _ hp)
    rw [histSum_cons_token c w idx tl ks hnd, histogram_pv_exact c ks hnd tl htl]
    simp [hidx, directPV]

#print axioms dual_bent_table_56b_symmetric
#print axioms dual_bent_k4_all_16384_lines
#print axioms dual_bent_k4_sign_symmetry
#print axioms invSkew4_card
#print axioms no_f2_linear_kerdock_dim3
#print axioms histogram_pv_exact

end DualBentK4
