import Tabai.Host

namespace Tabai.Impl.multiplication

opaque NTTMultiplier._transform_length : Nat → Option Nat

opaque Multiplier._is_schoolbook : Nat → Nat → Bool

opaque Multiplier._convolver_for : Option Nat → Nat → Nat → Option Nat

end Tabai.Impl.multiplication

axiom Tested.test_multiplication_model.test_transform_length_matches_model :
    ∀ n, 1 ≤ n → Tabai.Impl.multiplication.NTTMultiplier._transform_length n = Tabai.transformLength n

axiom Tested.test_multiplication_model.test_is_schoolbook_matches_model :
    ∀ la lb, Tabai.Impl.multiplication.Multiplier._is_schoolbook la lb = Tabai.isSchoolbook la lb

axiom Tested.test_multiplication_model.test_convolver_for_matches_model :
    ∀ minBits la lb,
      Tabai.Impl.multiplication.Multiplier._convolver_for minBits la lb = Tabai.convolverFor minBits la lb

namespace Tabai.Impl.multiplication

theorem NTTMultiplier._transform_length.spec (nLimbs n : Nat) (hn : 1 ≤ nLimbs)
    (h : NTTMultiplier._transform_length nLimbs = some n) :
    2 * nLimbs - 1 ≤ n ∧ n < 2 * (2 * nLimbs - 1) ∧ n.isPowerOfTwo ∧ n < 2 ^ 31 := by
  rw [Tested.test_multiplication_model.test_transform_length_matches_model nLimbs hn] at h
  exact transformLength_spec nLimbs n hn h

theorem Multiplier._is_schoolbook.spec (la lb : Nat) (h : Multiplier._is_schoolbook la lb = true) :
    min la lb ≤ 1664 := by
  rw [Tested.test_multiplication_model.test_is_schoolbook_matches_model] at h
  exact isSchoolbook_short la lb h

theorem Multiplier._convolver_for.spec (minBits : Option Nat) (la lb m : Nat)
    (h : Multiplier._convolver_for minBits la lb = some m) : minBits = some m ∧ m ≤ 32 * max la lb := by
  rw [Tested.test_multiplication_model.test_convolver_for_matches_model] at h
  exact convolverFor_spec minBits la lb m h

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

theorem SchoolbookMultiplier.«__init__».spec : Todo := trivial
theorem SchoolbookMultiplier.mul.spec : Todo := trivial
theorem NTTMultiplier.«__init__».spec : Todo := trivial
theorem NTTMultiplier.mul.spec : Todo := trivial
theorem NTTMultiplier.by_fixed.spec : Todo := trivial
theorem NTTMultiplier._transform.spec : Todo := trivial
theorem NTTMultiplier._mul_transformed.spec : Todo := trivial
theorem Multiplier.«__init__».spec : Todo := trivial
theorem Multiplier.mul.spec : Todo := trivial
theorem Multiplier.by_fixed.spec : Todo := trivial
theorem Multiplier.mul_sharded.spec : Todo := trivial
theorem schoolbook_mul.spec : Todo := trivial

end Tabai.Impl.multiplication
