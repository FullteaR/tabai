import Tabai.Basic

namespace Tabai

def B : Nat := 2 ^ 32

def val : List Nat → Nat
  | [] => 0
  | x :: xs => x + B * val xs

def bitLength (x : Nat) : Nat := if x = 0 then 0 else x.log2 + 1

theorem lt_two_pow_bitLength (x : Nat) : x < 2 ^ bitLength x := by
  unfold bitLength
  split
  · simp_all
  · exact Nat.lt_log2_self

theorem two_pow_bitLength_le (x : Nat) (h : 0 < x) : 2 ^ bitLength x ≤ 2 * x := by
  unfold bitLength
  have hx0 : x ≠ 0 := by omega
  simp only [hx0, ↓reduceIte, Nat.pow_succ]
  have := Nat.log2_self_le (n := x) (by omega)
  omega

def toLimbsAux : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, x => if x = 0 then [] else x % B :: toLimbsAux fuel (x / B)

def toLimbs (x : Nat) : List Nat := if x = 0 then [0] else toLimbsAux x x

theorem toLimbsAux_zero (fuel : Nat) : toLimbsAux fuel 0 = [] := by
  cases fuel <;> simp [toLimbsAux]

theorem div_B_le (x fuel : Nat) (hx : 0 < x) (h : x ≤ fuel + 1) : x / B ≤ fuel := by
  have := Nat.div_lt_self hx (show 1 < B by decide)
  omega

theorem val_toLimbsAux (fuel x : Nat) (h : x ≤ fuel) : val (toLimbsAux fuel x) = x := by
  induction fuel generalizing x with
  | zero => have : x = 0 := by omega
            subst this; simp [toLimbsAux, val]
  | succ fuel ih =>
    unfold toLimbsAux
    split
    · simp_all [val]
    · rw [val, ih (x / B) (div_B_le x fuel (by omega) h)]
      exact Nat.mod_add_div x B

theorem toLimbsAux_lt (fuel x : Nat) : ∀ d ∈ toLimbsAux fuel x, d < B := by
  induction fuel generalizing x with
  | zero => simp [toLimbsAux]
  | succ fuel ih =>
    unfold toLimbsAux
    split
    · simp
    · intro d hd
      simp only [List.mem_cons] at hd
      rcases hd with rfl | hd
      · exact Nat.mod_lt _ (by decide)
      · exact ih _ d hd

theorem toLimbsAux_last (fuel x : Nat) (hx : 0 < x) (h : x ≤ fuel) :
    ∃ l d, toLimbsAux fuel x = l ++ [d] ∧ d ≠ 0 := by
  induction fuel generalizing x with
  | zero => omega
  | succ fuel ih =>
    unfold toLimbsAux
    have hx0 : x ≠ 0 := by omega
    simp only [hx0, ↓reduceIte]
    by_cases hq : x / B = 0
    · refine ⟨[], x % B, by simp [hq, toLimbsAux_zero], ?_⟩
      have : x < B := by
        have := Nat.div_add_mod x B
        rw [hq] at this
        have := Nat.mod_lt x (show 0 < B by decide)
        omega
      rw [Nat.mod_eq_of_lt this]; omega
    · obtain ⟨l, d, hl, hd⟩ := ih (x / B) (Nat.pos_of_ne_zero hq) (div_B_le x fuel hx h)
      exact ⟨x % B :: l, d, by simp [hl], hd⟩

theorem val_toLimbs (x : Nat) : val (toLimbs x) = x := by
  unfold toLimbs
  split
  · simp_all [val]
  · exact val_toLimbsAux x x (Nat.le_refl x)

theorem toLimbs_lt (x : Nat) : ∀ d ∈ toLimbs x, d < B := by
  unfold toLimbs
  split
  · simp [B]
  · exact toLimbsAux_lt x x

theorem toLimbs_top (x : Nat) (hx : 0 < x) : ∃ l d, toLimbs x = l ++ [d] ∧ d ≠ 0 := by
  unfold toLimbs
  have hx0 : x ≠ 0 := by omega
  simp only [hx0, ↓reduceIte]
  exact toLimbsAux_last x x hx (Nat.le_refl x)

end Tabai

namespace Tabai

def IsLimbs (l : List Nat) : Prop := ∀ d ∈ l, d < B

def Fits (r : List Nat) (n v : Nat) : Prop := r.length = n ∧ IsLimbs r ∧ val r = v % B ^ n

def lastNonzero (l : List Nat) : Int :=
  if val l = 0 then -1 else ((toLimbs (val l)).length : Int) - 1

end Tabai
