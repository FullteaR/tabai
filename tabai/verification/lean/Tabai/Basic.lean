namespace Tabai

-- Not `True` itself: the report finds placeholders by this name.
def Todo : Prop := True

-- Not well-founded recursion on `e`: the kernel would not unfold it, and `decide +kernel`
-- evaluates this on 64-bit exponents.
def powModAux : Nat → Nat → Nat → Nat → Nat
  | 0, _, _, m => 1 % m
  | fuel + 1, b, e, m =>
    if e = 0 then 1 % m
    else
      let r := powModAux fuel (b * b % m) (e / 2) m
      if e % 2 = 1 then r * b % m else r

def powMod (b e m : Nat) : Nat := powModAux (e + 1) b e m

theorem powModAux_spec (fuel b e m : Nat) (h : e < fuel) : powModAux fuel b e m = b ^ e % m := by
  induction fuel generalizing b e with
  | zero => omega
  | succ fuel ih =>
    unfold powModAux
    by_cases he : e = 0
    · simp [he]
    · have hlt : e / 2 < fuel := by omega
      have hr : powModAux fuel (b * b % m) (e / 2) m = (b * b) ^ (e / 2) % m := by
        rw [ih _ _ hlt, ← Nat.pow_mod]
      simp only [he, ite_false, hr]
      split
      · have hpow : b ^ e = (b * b) ^ (e / 2) * b := by
          conv => lhs; rw [show e = 2 * (e / 2) + 1 by omega, Nat.pow_succ, Nat.pow_mul, Nat.pow_two]
        rw [hpow, Nat.mod_mul_mod]
      · have hpow : b ^ e = (b * b) ^ (e / 2) := by
          conv => lhs; rw [show e = 2 * (e / 2) by omega, Nat.pow_mul, Nat.pow_two]
        rw [hpow]

theorem powMod_spec (b e m : Nat) : powMod b e m = b ^ e % m :=
  powModAux_spec _ _ _ _ (Nat.lt_succ_self e)

end Tabai
