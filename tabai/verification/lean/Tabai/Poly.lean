import Tabai.Host
import Tabai.Ntt

namespace Tabai.Poly

open Tabai.Ntt

def addPoly : List Nat → List Nat → List Nat
  | x :: xs, y :: ys => (x + y) :: addPoly xs ys
  | [], ys => ys
  | xs, [] => xs

def polyMul : List Nat → List Nat → List Nat
  | [], _ => []
  | x :: xs, y => addPoly (y.map (x * ·)) (0 :: polyMul xs y)

def window (ny : Nat) : Nat → Nat → Nat
  | _, 0 => 0
  | 0, _ + 1 => if 0 < ny then 1 else 0
  | i + 1, m + 1 => (if i + 1 < ny then 1 else 0) + window ny i m

theorem colsValue_addPoly (x y : List Nat) : colsValue (addPoly x y) = colsValue x + colsValue y := by
  induction x generalizing y with
  | nil => simp [addPoly, colsValue]
  | cons a xs ih =>
    cases y with
    | nil => simp [addPoly, colsValue]
    | cons b ys => simp only [addPoly, colsValue, ih]; rw [Nat.mul_add]; omega

theorem colsValue_map_mul (c : Nat) (y : List Nat) : colsValue (y.map (c * ·)) = c * colsValue y := by
  induction y with
  | nil => simp [colsValue]
  | cons b ys ih =>
    simp only [List.map_cons, colsValue, ih, Nat.mul_add]
    rw [Nat.mul_left_comm]

theorem colsValue_polyMul (x y : List Nat) : colsValue (polyMul x y) = colsValue x * colsValue y := by
  induction x with
  | nil => simp [polyMul, colsValue]
  | cons a xs ih =>
    simp only [polyMul, colsValue_addPoly, colsValue_map_mul, colsValue, ih, Nat.zero_add, Nat.add_mul,
      Nat.mul_assoc]

theorem colsValue_chunks16 (a : List Nat) : colsValue (chunks16 a) = val a := by
  induction a with
  | nil => simp [chunks16, colsValue, val]
  | cons d ds ih =>
    simp only [chunks16, List.flatMap_cons, List.cons_append, List.nil_append] at ih ⊢
    simp only [colsValue, ih, val, B]
    have := Nat.mod_add_div d (2 ^ 16)
    rw [show (2 : Nat) ^ 32 = 2 ^ 16 * 2 ^ 16 by decide, Nat.mul_add, ← Nat.mul_assoc]
    omega

theorem chunks16_length (a : List Nat) : (chunks16 a).length = 2 * a.length := by
  induction a with
  | nil => simp [chunks16]
  | cons d ds ih =>
    simp only [chunks16, List.flatMap_cons, List.cons_append, List.nil_append, List.length_cons] at ih ⊢
    omega

theorem chunks16_bound (a : List Nat) (ha : IsLimbs a) : ∀ c ∈ chunks16 a, c ≤ 65535 := by
  induction a with
  | nil => simp [chunks16]
  | cons d ds ih =>
    have hd : d < B := ha d (List.mem_cons_self ..)
    have ih' := ih (fun e he => ha e (List.mem_cons_of_mem _ he))
    simp only [chunks16, List.flatMap_cons, List.cons_append, List.nil_append, List.mem_cons] at ih' ⊢
    intro c hc
    simp only [B] at hd
    rcases hc with rfl | rfl | hc
    · have := Nat.mod_lt d (show 0 < 2 ^ 16 by decide); omega
    · exact Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul (by omega))
    · exact ih' c hc

theorem getD_addPoly (x y : List Nat) (i : Nat) : (addPoly x y).getD i 0 = x.getD i 0 + y.getD i 0 := by
  induction x generalizing y i with
  | nil => simp [addPoly]
  | cons a xs ih =>
    cases y with
    | nil => simp [addPoly]
    | cons b ys =>
      cases i with
      | zero => simp [addPoly]
      | succ n => simp only [addPoly, List.getD_cons_succ]; exact ih ys n

theorem getD_map_mul (c : Nat) (y : List Nat) (i : Nat) (My : Nat) (hy : ∀ v ∈ y, v ≤ My) :
    (y.map (c * ·)).getD i 0 ≤ c * My * (if i < y.length then 1 else 0) := by
  by_cases hi : i < y.length
  · simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some,
      Option.getD_some, hi, ↓reduceIte, Nat.mul_one]
    exact Nat.mul_le_mul_left c (hy _ (List.getElem_mem hi))
  · simp only [List.getD_eq_getElem?_getD, List.getElem?_map, hi, ↓reduceIte, Nat.mul_zero]
    simp [List.getElem?_eq_none (show y.length ≤ i by omega)]

theorem coeff_bound (x y : List Nat) (Mx My : Nat) (hx : ∀ v ∈ x, v ≤ Mx) (hy : ∀ v ∈ y, v ≤ My) (i : Nat) :
    (polyMul x y).getD i 0 ≤ Mx * My * window y.length i x.length := by
  induction x generalizing i with
  | nil => simp [polyMul]
  | cons a xs ih =>
    have ha : a ≤ Mx := hx a (List.mem_cons_self ..)
    have ih' := ih (fun v hv => hx v (List.mem_cons_of_mem _ hv))
    simp only [polyMul, getD_addPoly, List.length_cons]
    have hm := getD_map_mul a y i My hy
    have hm' : a * My * (if i < y.length then 1 else 0) ≤ Mx * My * (if i < y.length then 1 else 0) :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ ha)
    cases i with
    | zero =>
      simp only [List.getD_cons_zero, Nat.add_zero, window]
      have : (if 0 < y.length then 1 else 0) = (if (0 : Nat) < y.length then 1 else 0) := rfl
      omega
    | succ j =>
      simp only [List.getD_cons_succ, window]
      have := ih' j
      rw [Nat.mul_add]
      omega

theorem window_le (ny i m : Nat) : window ny i m ≤ m ∧ window ny i m ≤ ny ∧ window ny i m ≤ i + 1 := by
  induction m generalizing i with
  | zero => simp [window]
  | succ m ih =>
    cases i with
    | zero => simp only [window]; split <;> omega
    | succ i => have := ih i; simp only [window]; split <;> omega

theorem length_addPoly (x y : List Nat) : (addPoly x y).length = max x.length y.length := by
  induction x generalizing y with
  | nil => simp [addPoly]
  | cons a xs ih =>
    cases y with
    | nil => simp [addPoly]
    | cons b ys => simp only [addPoly, List.length_cons, ih]; omega

theorem polyMul_length (x y : List Nat) (hx : x ≠ []) (hy : y ≠ []) :
    (polyMul x y).length = x.length + y.length - 1 := by
  have hy1 : 1 ≤ y.length := List.length_pos_iff.mpr hy
  induction x with
  | nil => exact absurd rfl hx
  | cons a xs ih =>
    simp only [polyMul, length_addPoly, List.length_map, List.length_cons]
    by_cases hxs : xs = []
    · subst hxs; simp [polyMul]; omega
    · rw [ih hxs]; omega

theorem coeff_le (x y : List Nat) (Mx My : Nat) (hx : ∀ v ∈ x, v ≤ Mx) (hy : ∀ v ∈ y, v ≤ My) :
    ∀ v ∈ polyMul x y, v ≤ Mx * My * min x.length y.length := by
  intro v hv
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hv
  have h := coeff_bound x y Mx My hx hy i
  have hw := window_le y.length i x.length
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some] at h
  exact Nat.le_trans h (Nat.mul_le_mul_left _ (by omega))

theorem chunk_product (a b : List Nat) : colsValue (polyMul (chunks16 a) (chunks16 b)) = val a * val b := by
  rw [colsValue_polyMul, colsValue_chunks16, colsValue_chunks16]

theorem chunk_product_bound (a b : List Nat) (ha : IsLimbs a) (hb : IsLimbs b) :
    ∀ v ∈ polyMul (chunks16 a) (chunks16 b), v ≤ 65535 * 65535 * min (2 * a.length) (2 * b.length) := by
  have := coeff_le (chunks16 a) (chunks16 b) 65535 65535 (chunks16_bound a ha) (chunks16_bound b hb)
  rwa [chunks16_length, chunks16_length] at this

end Tabai.Poly
