import Tabai.Limbs

namespace Tabai.Signed

def divmod (x y : Int) : Option (Int × Int) := if y = 0 then none else some (x.fdiv y, x.fmod y)

def pow (x e : Int) : Option Int := if e < 0 then none else some (x ^ e.toNat)

def powMod (x e m : Int) : Option Int :=
  if e < 0 ∨ m = 0 then none else some ((x ^ e.toNat).fmod m)

def power (x e : Int) : Option Int → Option Int
  | none => pow x e
  | some m => powMod x e m

def hex (n : Nat) : String := String.ofList (Nat.toDigits 16 n)

def repr (x : Int) : String :=
  let limbs := toLimbs x.natAbs
  if limbs.length ≤ 64 then "TabaiInt(" ++ toString x ++ ")"
  else
    let head := val (limbs.drop (limbs.length - 2))
    let tail := hex (val (limbs.take 2))
    let bits := 32 * (limbs.length - 2) + bitLength head
    "TabaiInt(" ++ (if x < 0 then "-" else "") ++ "0x" ++ hex head ++ "..."
      ++ "".pushn '0' (16 - tail.length) ++ tail ++ ", " ++ toString bits ++ " bits)"

def fromTrimmed (m : Nat) (s : Int) : Int × Int := if m = 0 then (0, 1) else (s * m, s)

theorem divmod_spec (x y : Int) (hy : y ≠ 0) :
    ∃ q r, divmod x y = some (q, r) ∧ q * y + r = x ∧
      (0 < y → 0 ≤ r ∧ r < y) ∧ (y < 0 → y < r ∧ r ≤ 0) := by
  refine ⟨x.fdiv y, x.fmod y, by simp [divmod, hy], ?_, ?_, ?_⟩
  · exact Int.fdiv_mul_add_fmod x y
  · intro h; exact ⟨Int.fmod_nonneg_of_pos x h, Int.fmod_lt_of_pos x h⟩
  · intro h
    have hneg : x.fmod y = -((-x).fmod (-y)) := by
      have := Int.neg_fmod_neg (-x) (-y)
      simp only [Int.neg_neg] at this
      rw [this]
    have h1 := Int.fmod_nonneg_of_pos (-x) (show 0 < -y by omega)
    have h2 := Int.fmod_lt_of_pos (-x) (show 0 < -y by omega)
    omega

theorem powMod_range (x e m : Int) (he : 0 ≤ e) (hm : m ≠ 0) :
    ∃ r, powMod x e m = some r ∧ (0 < m → 0 ≤ r ∧ r < m) ∧ (m < 0 → m < r ∧ r ≤ 0) ∧
      (m ∣ x ^ e.toNat - r) := by
  have hdiv := Signed.divmod_spec (x ^ e.toNat) m hm
  obtain ⟨q, r, h, hqr, hpos, hneg⟩ := hdiv
  simp only [divmod, hm, if_false, Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  refine ⟨_, by simp [powMod, hm, show ¬ e < 0 by omega], hpos, hneg, ?_⟩
  exact ⟨(x ^ e.toNat).fdiv m, by rw [Int.mul_comm]; omega⟩

end Tabai.Signed
