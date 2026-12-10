import Tabai.Limbs

namespace Tabai.Impl.core

opaque GPUBigInt.one : List Nat
opaque GPUBigInt.add : List Nat → List Nat → List Nat
opaque GPUBigInt.sub : List Nat → List Nat → List Nat
opaque GPUBigInt.mul : List Nat → List Nat → List Nat
opaque GPUBigInt.divmod : List Nat → List Nat → Option (List Nat × List Nat)
opaque GPUBigInt.add_trimmed : List Nat → List Nat → List Nat × Bool
opaque GPUBigInt.difference_trimmed : List Nat → List Nat → List Nat × Bool × Bool
opaque GPUBigInt.mul_trimmed : List Nat → List Nat → List Nat × Bool
opaque GPUBigInt.pow_trimmed : List Nat → Nat → List Nat × Bool
opaque GPUBigInt.pow_mod_trimmed : List Nat → Nat → List Nat → List Nat × Bool
opaque GPUBigInt.trim : List Nat → List Nat × Bool
opaque GPUBigInt.compare : List Nat → List Nat → Int

def One : Prop := GPUBigInt.one = toLimbs 1
def Add : Prop := ∀ x y, val (GPUBigInt.add (toLimbs x) (toLimbs y)) = x + y
def Sub : Prop := ∀ x y, y ≤ x → val (GPUBigInt.sub (toLimbs x) (toLimbs y)) = x - y
def Mul : Prop := ∀ x y, val (GPUBigInt.mul (toLimbs x) (toLimbs y)) = x * y
def Divmod : Prop := ∀ x y, GPUBigInt.divmod (toLimbs x) (toLimbs y)
  = if y = 0 then none else some (toLimbs (x / y), toLimbs (x % y))
def AddTrimmed : Prop := ∀ x y,
  GPUBigInt.add_trimmed (toLimbs x) (toLimbs y) = (toLimbs (x + y), decide (x + y = 0))
def DifferenceTrimmed : Prop := ∀ x y,
  GPUBigInt.difference_trimmed (toLimbs x) (toLimbs y) = (toLimbs (max x y - min x y), decide (x = y), decide (x < y))
def MulTrimmed : Prop := ∀ x y,
  GPUBigInt.mul_trimmed (toLimbs x) (toLimbs y) = (toLimbs (x * y), decide (x * y = 0))
def PowTrimmed : Prop := ∀ x e, 1 ≤ e →
  GPUBigInt.pow_trimmed (toLimbs x) e = (toLimbs (x ^ e), decide (x ^ e = 0))
def PowModTrimmed : Prop := ∀ r e m, r < m → 1 ≤ e →
  GPUBigInt.pow_mod_trimmed (toLimbs r) e (toLimbs m) = (toLimbs (r ^ e % m), decide (r ^ e % m = 0))
def Trim : Prop := ∀ l, IsLimbs l → GPUBigInt.trim l = (toLimbs (val l), decide (val l = 0))
def Compare : Prop := ∀ a b, IsLimbs a → IsLimbs b → a ≠ [] → b ≠ [] → GPUBigInt.compare a b = Int.sign ((val a : Int) - val b)

def EngineCorrect : Prop :=
  One ∧ AddTrimmed ∧ DifferenceTrimmed ∧ MulTrimmed ∧ Divmod ∧ PowTrimmed ∧ PowModTrimmed ∧
    Trim ∧ Compare

end Tabai.Impl.core

open Tabai.Impl.core in
axiom Tested.test_engine.test_one_matches_model : One
open Tabai.Impl.core in
axiom Tested.test_engine.test_add_matches_model : Add
open Tabai.Impl.core in
axiom Tested.test_engine.test_sub_matches_model : Sub
open Tabai.Impl.core in
axiom Tested.test_engine.test_mul_matches_model : Mul
open Tabai.Impl.core in
axiom Tested.test_engine.test_divmod_matches_model : Divmod
open Tabai.Impl.core in
axiom Tested.test_engine.test_add_trimmed_matches_model : AddTrimmed
open Tabai.Impl.core in
axiom Tested.test_engine.test_difference_trimmed_matches_model : DifferenceTrimmed
open Tabai.Impl.core in
axiom Tested.test_engine.test_mul_trimmed_matches_model : MulTrimmed
open Tabai.Impl.core in
axiom Tested.test_engine.test_pow_trimmed_matches_model : PowTrimmed
open Tabai.Impl.core in
axiom Tested.test_engine.test_pow_mod_trimmed_matches_model : PowModTrimmed
open Tabai.Impl.core in
axiom Tested.test_engine.test_trim_matches_model : Trim
open Tabai.Impl.core in
axiom Tested.test_engine.test_compare_matches_model : Compare

namespace Tabai.Impl.core

theorem GPUBigInt.«__init__».spec : One := Tested.test_engine.test_one_matches_model
theorem GPUBigInt.add.spec : Add := Tested.test_engine.test_add_matches_model
theorem GPUBigInt.sub.spec : Sub := Tested.test_engine.test_sub_matches_model
theorem GPUBigInt.mul.spec : Mul := Tested.test_engine.test_mul_matches_model
theorem GPUBigInt.divmod.spec : Divmod := Tested.test_engine.test_divmod_matches_model
theorem GPUBigInt.add_trimmed.spec : AddTrimmed := Tested.test_engine.test_add_trimmed_matches_model
theorem GPUBigInt.difference_trimmed.spec : DifferenceTrimmed :=
  Tested.test_engine.test_difference_trimmed_matches_model
theorem GPUBigInt.mul_trimmed.spec : MulTrimmed := Tested.test_engine.test_mul_trimmed_matches_model
theorem GPUBigInt.pow_trimmed.spec : PowTrimmed := Tested.test_engine.test_pow_trimmed_matches_model
theorem GPUBigInt.pow_mod_trimmed.spec : PowModTrimmed :=
  Tested.test_engine.test_pow_mod_trimmed_matches_model
theorem GPUBigInt.trim.spec : Trim := Tested.test_engine.test_trim_matches_model
theorem GPUBigInt.compare.spec : Compare := Tested.test_engine.test_compare_matches_model

end Tabai.Impl.core

open Tabai.Impl.core in
theorem Tabai.engine_correct : EngineCorrect :=
  ⟨GPUBigInt.«__init__».spec, GPUBigInt.add_trimmed.spec, GPUBigInt.difference_trimmed.spec,
    GPUBigInt.mul_trimmed.spec, GPUBigInt.divmod.spec, GPUBigInt.pow_trimmed.spec,
    GPUBigInt.pow_mod_trimmed.spec, GPUBigInt.trim.spec, GPUBigInt.compare.spec⟩
