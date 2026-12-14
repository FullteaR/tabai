import Tabai.Host

namespace Tabai.Cyclic

theorem B_eq : B = 4294967296 := by unfold B; rfl

theorem pow_w (w : Nat) (hw : 1 ≤ w) : B ^ w = B * B ^ (w - 1) := by
  rw [← Nat.pow_succ']; congr 1; omega

def flag (S w : Nat) : Nat :=
  if S / B ^ w = 1 ∨ S % B ^ w / B ^ (w - 1) = B - 1 then 1 else 0

theorem wrap_spec (S w : Nat) (hw : 1 ≤ w) (hS : S < B ^ w + 7 * B ^ (w - 1))
    (hr : S % (B ^ w - 1) < (B - 1) * B ^ (w - 1)) :
    (S % B ^ w + flag S w) % B ^ w = S % (B ^ w - 1) := by
  have hN := pow_w w hw
  have hM1 : 0 < B ^ (w - 1) := Nat.pow_pos (by rw [B_eq]; decide)
  unfold flag
  generalize B ^ (w - 1) = M at hN hS hr hM1 ⊢
  generalize B ^ w = N at hN hS hr ⊢
  rw [B_eq] at hN hr ⊢
  by_cases hbig : N ≤ S
  · have hq : S / N = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
    have hmod : S % N = S - N := by
      have := Nat.mod_add_div S N; rw [hq] at this; omega
    have hd : S / (N - 1) = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
    have hres : S % (N - 1) = S - N + 1 := by
      have := Nat.mod_add_div S (N - 1); rw [hd] at this; omega
    split
    · rw [hmod, hres, Nat.mod_eq_of_lt (by omega)]
    · next h => exact absurd (Or.inl hq) h
  · have hmod : S % N = S := Nat.mod_eq_of_lt (by omega)
    rw [hmod]
    by_cases hall : S = N - 1
    · have htop : (N - 1) / M = 4294967295 := Nat.div_eq_of_lt_le (by omega) (by omega)
      have hc : S / N = 1 ∨ S / M = 4294967296 - 1 := Or.inr (by rw [hall, htop])
      split
      · rw [hall, Nat.mod_self, show N - 1 + 1 = N by omega, Nat.mod_self]
      · next h => exact absurd hc h
    · have hres : S % (N - 1) = S := Nat.mod_eq_of_lt (by omega)
      rw [hres] at hr ⊢
      have htop : S / M < 4294967295 := (Nat.div_lt_iff_lt_mul hM1).mpr (by omega)
      have hq : S / N = 0 := Nat.div_eq_of_lt (by omega)
      split
      · next h => omega
      · rw [Nat.add_zero, Nat.mod_eq_of_lt (by omega)]

theorem sumLimbs_scaled (f : Nat → Nat) (k : Nat) (hf : ∀ j, j < k → f j ≤ B + 5) :
    (B - 1) * sumLimbs f k + B + 5 ≤ (B + 5) * B ^ k := by
  induction k with
  | zero => simp [sumLimbs]
  | succ k ih =>
    have hk := ih (fun j hj => hf j (by omega))
    have hfk : f k * B ^ k ≤ (B + 5) * B ^ k := Nat.mul_le_mul_right _ (hf k (by omega))
    have hmul : (B - 1) * (f k * B ^ k) ≤ (B - 1) * ((B + 5) * B ^ k) := Nat.mul_le_mul_left _ hfk
    have hexp : (B + 5) * B ^ (k + 1) = (B - 1) * ((B + 5) * B ^ k) + (B + 5) * B ^ k := by
      rw [Nat.pow_succ, ← Nat.mul_assoc]
      generalize (B + 5) * B ^ k = X
      rw [B_eq]; omega
    rw [sumLimbs, Nat.mul_add, hexp]
    generalize (B - 1) * sumLimbs f k = s at hk ⊢
    generalize (B - 1) * (f k * B ^ k) = t at hmul ⊢
    generalize (B - 1) * ((B + 5) * B ^ k) = u at hmul ⊢
    omega

theorem sum_bound (f : Nat → Nat) (w : Nat) (hw : 1 ≤ w) (hf : ∀ j, j < w → f j ≤ B + 5) :
    sumLimbs f w < B ^ w + 7 * B ^ (w - 1) := by
  have h := sumLimbs_scaled f w hf
  rw [pow_w w hw] at h ⊢
  generalize B ^ (w - 1) = M at h ⊢
  generalize sumLimbs f w = S at h ⊢
  rw [B_eq] at h ⊢
  omega

end Tabai.Cyclic
