import Tabai.Limbs

namespace Tabai

theorem pow_lt_of_root_le (x L e d : Nat) (hd : 0 < d) (h : x ^ d ≤ 2 ^ L) :
    x ^ e < 2 ^ (e * L / d + 1) := by
  apply Nat.lt_of_not_le
  intro hle
  have h1 : (2 ^ (e * L / d + 1)) ^ d ≤ (x ^ e) ^ d := Nat.pow_le_pow_left hle d
  have h2 : (x ^ e) ^ d ≤ 2 ^ (L * e) := by
    rw [← Nat.pow_mul, Nat.mul_comm e d, Nat.pow_mul, Nat.pow_mul]
    exact Nat.pow_le_pow_left h e
  have h3 : e * L < (e * L / d + 1) * d :=
    (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_self _)
  have h4 : 2 ^ (L * e) < (2 ^ (e * L / d + 1)) ^ d := by
    rw [← Nat.pow_mul, Nat.mul_comm L e]
    exact Nat.pow_lt_pow_right (by decide) h3
  omega

theorem two_pow_le_B_pow (m : Nat) : 2 ^ (m + 1) ≤ B ^ (m / 32 + 1) := by
  unfold B
  rw [← Nat.pow_mul]
  exact Nat.pow_le_pow_right (by decide) (by omega)

end Tabai
