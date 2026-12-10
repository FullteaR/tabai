import Tabai.Host
import Tabai.Impl.carry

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

theorem NTTMultiplier._transform.spec : Todo := trivial
theorem NTTMultiplier._mul_transformed.spec : Todo := trivial
theorem Multiplier.mul_sharded.spec : Todo := trivial

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

open Tabai.Impl.carry

opaque Multiplier.mul : List Nat → List Nat → Option Nat → Option Offset → List Nat
opaque Multiplier.by_fixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat
opaque SchoolbookMultiplier.mul : List Nat → List Nat → Nat → Option Offset → List Nat
opaque NTTMultiplier.mul : List Nat → List Nat → Nat → Option Offset → List Nat
opaque NTTMultiplier.by_fixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat

def Product (a b : List Nat) (n : Nat) (o : Option Offset) (r : List Nat) : Prop :=
  Fits r n (val a * val b + offsetValue (offsetArgs o a n) n) ∧ CarryChain.Latest r

def MulCorrect (mul : List Nat → List Nat → Nat → Option Offset → List Nat) : Prop :=
  ∀ a b n o, IsLimbs a → IsLimbs b → OffsetFits o n → Product a b n o (mul a b n o)

def MulFixedCorrect (byFixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat) : Prop :=
  ∀ b la n a o, IsLimbs a → IsLimbs b → OffsetFits o n → a.length ≤ la → Product a b n o (byFixed b la n a o)

def Multiplier.Multiplies : Prop :=
  MulCorrect (fun a b n o => Multiplier.mul a b (some n) o) ∧
    (∀ a b, IsLimbs a → IsLimbs b → Product a b (a.length + b.length) none (Multiplier.mul a b none none)) ∧
    MulFixedCorrect Multiplier.by_fixed

end Tabai.Impl.multiplication

open Tabai.Impl.multiplication in
axiom Tested.test_components.test_multiplier_matches_model : Multiplier.Multiplies
open Tabai.Impl.multiplication in
axiom Tested.test_components.test_schoolbook_matches_model : MulCorrect SchoolbookMultiplier.mul
open Tabai.Impl.multiplication in
axiom Tested.test_components.test_ntt_multiplier_matches_model :
    MulCorrect NTTMultiplier.mul ∧ MulFixedCorrect NTTMultiplier.by_fixed

namespace Tabai.Impl.multiplication

theorem Multiplier.«__init__».spec : Multiplier.Multiplies := Tested.test_components.test_multiplier_matches_model
theorem Multiplier.mul.spec : Multiplier.Multiplies := Tested.test_components.test_multiplier_matches_model
theorem Multiplier.by_fixed.spec : MulFixedCorrect Multiplier.by_fixed :=
  Tested.test_components.test_multiplier_matches_model.2.2
theorem SchoolbookMultiplier.mul.spec : MulCorrect SchoolbookMultiplier.mul :=
  Tested.test_components.test_schoolbook_matches_model
theorem NTTMultiplier.mul.spec : MulCorrect NTTMultiplier.mul :=
  Tested.test_components.test_ntt_multiplier_matches_model.1
theorem NTTMultiplier.by_fixed.spec : MulFixedCorrect NTTMultiplier.by_fixed :=
  Tested.test_components.test_ntt_multiplier_matches_model.2

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

theorem schoolbook_mul.spec : MulCorrect SchoolbookMultiplier.mul := Tested.test_components.test_schoolbook_matches_model
theorem SchoolbookMultiplier.«__init__».spec : MulCorrect SchoolbookMultiplier.mul :=
  Tested.test_components.test_schoolbook_matches_model
theorem NTTMultiplier.«__init__».spec : MulCorrect NTTMultiplier.mul ∧ MulFixedCorrect NTTMultiplier.by_fixed :=
  Tested.test_components.test_ntt_multiplier_matches_model

end Tabai.Impl.multiplication
