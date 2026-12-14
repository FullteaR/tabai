import Tabai.Limbs

namespace Tabai

def launchGrid (n : Nat) : Nat := (n + 255) / 256

theorem launchGrid_spec (n : Nat) : n ≤ launchGrid n * 256 ∧ launchGrid n * 256 < n + 256 ∧
    (1 ≤ n → 1 ≤ launchGrid n) := by
  unfold launchGrid; omega

def transformLength (nLimbs : Nat) : Option Nat :=
  let n := 2 ^ bitLength (2 * nLimbs - 2)
  if n ≥ 2 ^ 31 then none else some n

theorem transformLength_spec (nLimbs n : Nat) (hn : 1 ≤ nLimbs) (h : transformLength nLimbs = some n) :
    2 * nLimbs - 1 ≤ n ∧ n < 2 * (2 * nLimbs - 1) ∧ n.isPowerOfTwo ∧ n < 2 ^ 31 := by
  unfold transformLength at h
  dsimp only at h
  split at h
  · simp at h
  · simp only [Option.some.injEq] at h
    subst h
    have hlt := lt_two_pow_bitLength (2 * nLimbs - 2)
    refine ⟨by omega, ?_, ⟨_, rfl⟩, by omega⟩
    by_cases h0 : 2 * nLimbs - 2 = 0
    · rw [h0]; simp [bitLength]; omega
    · have := two_pow_bitLength_le (2 * nLimbs - 2) (by omega)
      omega

def isSchoolbook (la lb : Nat) : Bool := la * lb ≤ 1664 * 1664 || min la lb ≤ 1280

theorem isSchoolbook_short (la lb : Nat) (h : isSchoolbook la lb = true) : min la lb ≤ 1664 := by
  unfold isSchoolbook at h
  simp only [Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with h | h
  · by_cases hm : min la lb ≤ 1664
    · exact hm
    · have ha : 1664 < la := by omega
      have hb : 1664 < lb := by omega
      have := Nat.mul_lt_mul'' ha hb
      omega
  · omega

def convolverFor (minBits : Option Nat) (la lb : Nat) : Option Nat :=
  match minBits with
  | some m => if 32 * max la lb ≥ m then some m else none
  | none => none

theorem convolverFor_spec (minBits : Option Nat) (la lb m : Nat)
    (h : convolverFor minBits la lb = some m) : minBits = some m ∧ m ≤ 32 * max la lb := by
  unfold convolverFor at h
  split at h
  · split at h
    · simp_all
    · simp at h
  · simp at h

def cyclicWidth (minBits : Option Nat) (la lb minWidth minTransform : Nat) : Option Nat :=
  if isSchoolbook la lb || (convolverFor minBits la lb).isSome then none
  else match transformLength (la + lb) with
    | some n => if 2 * 2 ^ bitLength (minWidth - 1) < n ∧ minTransform ≤ n then some (2 ^ bitLength (minWidth - 1))
      else none
    | none => none

theorem cyclicWidth_spec (minBits : Option Nat) (la lb minWidth minTransform w : Nat) (hm : 1 ≤ minWidth)
    (h : cyclicWidth minBits la lb minWidth minTransform = some w) :
    minWidth ≤ w ∧ w.isPowerOfTwo ∧ isSchoolbook la lb = false ∧ convolverFor minBits la lb = none ∧
      ∃ n, transformLength (la + lb) = some n ∧ 2 * w < n := by
  unfold cyclicWidth at h
  split at h
  · simp at h
  · next hs =>
    simp only [Bool.or_eq_true, not_or, Bool.not_eq_true, Option.isSome_eq_false_iff] at hs
    split at h
    · next n hn =>
      split at h
      · next hlt =>
        simp only [Option.some.injEq] at h
        subst h
        have := lt_two_pow_bitLength (minWidth - 1)
        refine ⟨by omega, ⟨_, rfl⟩, by simpa using hs.1, ?_, n, hn, hlt.1⟩
        exact Option.isNone_iff_eq_none.mp (by simpa using hs.2)
      · simp at h
    · simp at h

structure Offset where
  addend : List Nat
  shift : Nat
  minusAt : Option Nat
  deriving Inhabited

def kernelArgs (o : Offset) (n : Nat) : List Nat × Nat × Nat × Nat :=
  (o.addend, o.addend.length, o.shift, o.minusAt.getD n)

def offsetArgs (o : Option Offset) (operand : List Nat) (n : Nat) : List Nat × Nat × Nat × Nat :=
  match o with
  | none => (operand, 0, 0, n)
  | some o => kernelArgs o n

def offsetValue (args : List Nat × Nat × Nat × Nat) (n : Nat) : Nat :=
  (val (args.1.take args.2.1) * B ^ args.2.2.1 + B ^ n - B ^ args.2.2.2) % B ^ n

theorem offsetArgs_none (operand : List Nat) (n : Nat) : offsetValue (offsetArgs none operand n) n = 0 := by
  simp [offsetValue, offsetArgs, val]

theorem offsetArgs_some (o : Offset) (operand : List Nat) (n : Nat) :
    offsetValue (offsetArgs (some o) operand n) n
      = (val o.addend * B ^ o.shift + B ^ n - B ^ (o.minusAt.getD n)) % B ^ n := by
  simp [offsetValue, offsetArgs, kernelArgs]

def chunkCount (sourceBytes : Option Nat) : Int :=
  match sourceBytes with
  | none => -1
  | some bytes => bytes / 2

def columnPasses (n : Nat) : List (Nat × Nat) :=
  let stages := bitLength n - 11
  let count := (stages + 6) / 7
  let rec go : Nat → Nat → Nat → List (Nat × Nat)
    | 0, _, _ => []
    | fuel + 1, i, logS =>
      let r := (stages + i) / count
      (logS, r) :: go fuel (i + 1) (logS + r)
  go count 0 10

def Covers : List (Nat × Nat) → Nat → Nat → Bool
  | [], lo, hi => lo == hi
  | (s, r) :: rest, lo, hi => s == lo && 1 ≤ r && r ≤ 7 && Covers rest (lo + r) hi

theorem columnPasses_cover : ∀ k < 32, Covers (columnPasses (2 ^ k)) 10 (max 10 k) = true := by
  decide +kernel

theorem val_append (l t : List Nat) : val (l ++ t) = val l + B ^ l.length * val t := by
  induction l with
  | nil => simp [val]
  | cons x l ih => simp [val, ih, Nat.pow_succ]; grind

theorem val_zeros (t : List Nat) (h : ∀ d ∈ t, d = 0) : val t = 0 := by
  induction t with
  | nil => rfl
  | cons x t ih => simp_all [val]

def cut (l : List Nat) (last : Int) : List Nat × Bool :=
  if last < 0 then ([0], true) else (l.take (last.toNat + 1), false)

theorem cut_spec (l : List Nat) (last : Int) (h : ∀ i, last < i → ∀ d, l[i.toNat]? = some d → d = 0) :
    val (cut l last).1 = val l ∧ ((cut l last).2 = true ↔ last < 0) := by
  unfold cut
  split
  · refine ⟨?_, by simp_all⟩
    rw [val_zeros l]
    · simp [val]
    · intro d hd
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
      exact h i (by omega) _ (by simp [hi])
  · refine ⟨?_, by simp_all⟩
    have hz : val (l.drop (last.toNat + 1)) = 0 := by
      apply val_zeros
      intro d hd
      obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
      have hidx : (↑(last.toNat + 1 + i) : Int).toNat = last.toNat + 1 + i := Int.toNat_natCast _
      exact h (↑(last.toNat + 1 + i)) (by omega) (l.drop (last.toNat + 1))[i]
        (by rw [hidx, List.getElem_drop]; exact List.getElem?_eq_getElem _)
    conv => rhs; rw [← List.take_append_drop (last.toNat + 1) l]
    rw [val_append, hz]
    simp

def OffsetFits (o : Option Offset) (n : Nat) : Prop :=
  ∀ o', o = some o' → IsLimbs o'.addend ∧ o'.minusAt.getD n ≤ n

def complementLimbs (l : List Nat) (w : Nat) : List Nat :=
  l.map (fun d => B - 1 - d) ++ List.replicate (w - l.length) (B - 1)

theorem val_complement_map (l : List Nat) (h : IsLimbs l) :
    val (l.map (fun d => B - 1 - d)) + val l + 1 = B ^ l.length := by
  induction l with
  | nil => simp [val]
  | cons d l ih =>
    have hd : d < B := h d (by simp)
    have ih' := ih (fun x hx => h x (by simp [hx]))
    simp only [List.map_cons, val, List.length_cons, Nat.pow_succ]
    have : (B - 1 - d) + d + 1 = B := by omega
    generalize val (l.map (fun d => B - 1 - d)) = u at ih' ⊢
    generalize val l = v at ih' ⊢
    rw [← ih', Nat.mul_comm (u + v + 1) B]
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_one]
    omega

theorem val_replicate_top (k : Nat) : val (List.replicate k (B - 1)) + 1 = B ^ k := by
  induction k with
  | zero => simp [val]
  | succ k ih =>
    have hB : 1 ≤ B := by unfold B; exact Nat.one_le_two_pow
    rw [List.replicate_succ, val, Nat.pow_succ, ← ih, Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    generalize val (List.replicate k (B - 1)) = v
    generalize v * B = x
    omega

theorem complementLimbs_spec (l : List Nat) (w : Nat) (h : IsLimbs l) (hw : l.length ≤ w) :
    (complementLimbs l w).length = w ∧ IsLimbs (complementLimbs l w) ∧
      val (complementLimbs l w) + val l + 1 = B ^ w := by
  have hB : 1 ≤ B := by unfold B; exact Nat.one_le_two_pow
  refine ⟨by simp [complementLimbs]; omega, ?_, ?_⟩
  · intro d hd
    simp only [complementLimbs, List.mem_append, List.mem_map, List.mem_replicate] at hd
    omega
  · have hm := val_complement_map l h
    have hr := val_replicate_top (w - l.length)
    unfold complementLimbs
    rw [val_append, List.length_map]
    have hsplit : B ^ w = B ^ l.length * B ^ (w - l.length) := by rw [← Nat.pow_add]; congr 1; omega
    rw [hsplit]
    generalize val (l.map (fun d => B - 1 - d)) = u at hm ⊢
    generalize val (List.replicate (w - l.length) (B - 1)) = r at hr ⊢
    generalize B ^ l.length = X at hm ⊢
    generalize B ^ (w - l.length) = Y at hr ⊢
    subst hm hr
    rw [Nat.mul_add, Nat.add_mul, Nat.mul_one]
    omega

def CyclicOffset (o : Option Offset) (w : Nat) : Prop :=
  ∀ o', o = some o' → IsLimbs o'.addend ∧ o'.addend.length ≤ 2 * w ∧ o'.shift < w ∧ o'.minusAt = none

def cyclicOffsetValue : Option Offset → Nat
  | none => 0
  | some o => val o.addend * B ^ o.shift

def colsValue : List Nat → Nat
  | [] => 0
  | x :: c => x + 2 ^ 16 * colsValue c

def sumLimbs (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => sumLimbs f k + f k * B ^ k

end Tabai
