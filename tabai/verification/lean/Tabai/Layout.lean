import Tabai.Limbs

namespace Tabai.Layout

def layout (la lb ranks : Nat) : Option (Nat × Nat × Nat × Nat × Nat) :=
  if la < 1 ∨ lb < 1 ∨ ranks < 1 ∨ ranks &&& (ranks - 1) ≠ 0 then none
  else
    let na := 2 * la
    let nb := 2 * lb
    if min na nb * 65535 ^ 2 ≥ 2 ^ 63 then none
    else
      let nconv := na + nb - 1
      let n := max ranks (2 ^ bitLength (nconv - 1))
      if n > 2 ^ 32 then none
      else if nconv + 1 ≥ 2 ^ 31 ∨ n / ranks ≥ 2 ^ 31 then none
      else some (na, nb, nconv, n, n / ranks)

theorem pow_dvd_pow_of_le' {i j : Nat} (h : 2 ^ i ≤ 2 ^ j) : 2 ^ i ∣ 2 ^ j :=
  Nat.pow_dvd_pow 2 ((Nat.pow_le_pow_iff_right (by decide)).mp h)

theorem layout_spec (la lb ranks na nb nconv n size : Nat)
    (h : layout la lb ranks = some (na, nb, nconv, n, size)) :
    na = 2 * la ∧ nb = 2 * lb ∧ nconv = na + nb - 1 ∧ nconv ≤ n ∧ n.isPowerOfTwo ∧
      size * ranks = n ∧ n ≤ 2 ^ 32 ∧ min na nb * 65535 ^ 2 < 2 ^ 63 ∧
      nconv + 1 < 2 ^ 31 ∧ size < 2 ^ 31 := by
  unfold layout at h
  split at h
  · simp at h
  rename_i h0
  dsimp only at h
  split at h
  · simp at h
  rename_i h63
  split at h
  · simp at h
  split at h
  · simp at h
  rename_i h31
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h
  have hr : ranks.isPowerOfTwo :=
    (Nat.and_sub_one_eq_zero_iff_isPowerOfTwo (by omega)).mp (by omega)
  obtain ⟨k, hk⟩ := hr
  have hlt := lt_two_pow_bitLength (2 * la + 2 * lb - 1 - 1)
  refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, ?_, by omega, by omega, by omega⟩
  · omega
  · rcases Nat.le_total ranks (2 ^ bitLength (2 * la + 2 * lb - 1 - 1)) with hle | hle
    · rw [Nat.max_eq_right hle]; exact ⟨_, rfl⟩
    · rw [Nat.max_eq_left hle]; exact ⟨k, hk⟩
  · rcases Nat.le_total ranks (2 ^ bitLength (2 * la + 2 * lb - 1 - 1)) with hle | hle
    · rw [Nat.max_eq_right hle, hk] at *
      exact Nat.div_mul_cancel (pow_dvd_pow_of_le' hle)
    · rw [Nat.max_eq_left hle, Nat.div_self (by omega), Nat.one_mul]
  · omega

end Tabai.Layout
