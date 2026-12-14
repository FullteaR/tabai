import Tabai.Impl.division

namespace Tabai.Impl.modular


end Tabai.Impl.modular

namespace Tabai.Impl.modular

open Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication Tabai.Impl.division

opaque ModularExponentiator.pow_trimmed : List Nat → Nat → List Nat → List Nat × Bool
opaque BarrettResidues.pad : List Nat → List Nat → List Nat
opaque BarrettResidues.mul : List Nat → List Nat → List Nat → List Nat

def width (m : List Nat) : Nat := if m.getLastD 0 < B - 16 then m.length else m.length + 1

def Residue (m x : Nat) : Prop := x * 2 ^ 29 < (2 ^ 29 + 1) * m

def Modulus (m : List Nat) : Prop := m = toLimbs (val m) ∧ 160 < m.length

def BarrettResidues.Reduces : Prop := ∀ m x y, Modulus m → IsLimbs x → IsLimbs y →
  x.length = width m → y.length = width m → Residue (val m) (val x) → Residue (val m) (val y) →
    (BarrettResidues.mul m x y).length = width m ∧ IsLimbs (BarrettResidues.mul m x y) ∧
      Residue (val m) (val (BarrettResidues.mul m x y)) ∧
      val (BarrettResidues.mul m x y) % val m = val x * val y % val m

def BarrettResidues.Pads : Prop := ∀ m l, Modulus m → IsLimbs l → l.length ≤ width m →
  (BarrettResidues.pad m l).length = width m ∧ IsLimbs (BarrettResidues.pad m l) ∧
    val (BarrettResidues.pad m l) = val l

def ModularExponentiator.Powers : Prop := ∀ r e m, r < m → 1 ≤ e →
  ModularExponentiator.pow_trimmed (toLimbs r) e (toLimbs m) = (toLimbs (r ^ e % m), decide (r ^ e % m = 0))

end Tabai.Impl.modular

open Tabai.Impl.modular Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication Tabai.Impl.division

axiom Tested.test_modular_model.test_barrett_matches_model :
    Adder.Adds → Multiplier.Multiplication → NewtonReciprocal.Reciprocates →
      BarrettResidues.Reduces ∧ BarrettResidues.Pads
axiom Tested.test_modular_model.test_pow_trimmed_matches_model :
    Adder.Adds → Trimmer.Trims → Comparator.Compares → Multiplier.Multiplication → NewtonReciprocal.Reciprocates →
      ModularExponentiator.Powers

namespace Tabai.Impl.modular

open Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication Tabai.Impl.division

theorem BarrettResidues.mul.spec (ha : Adder.Adds) (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    BarrettResidues.Reduces :=
  (Tested.test_modular_model.test_barrett_matches_model ha (Multiplier.cyclic_width.multiplication hm hc)
    (NewtonReciprocal.compute.spec hm hc)).1
theorem BarrettResidues.«__init__».spec (ha : Adder.Adds) (hm : Multiplier.Multiplies)
    (hc : Multiplier.MultipliesCyclic) : BarrettResidues.Reduces :=
  BarrettResidues.mul.spec ha hm hc
theorem BarrettResidues.pad.spec (ha : Adder.Adds) (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    BarrettResidues.Pads :=
  (Tested.test_modular_model.test_barrett_matches_model ha (Multiplier.cyclic_width.multiplication hm hc)
    (NewtonReciprocal.compute.spec hm hc)).2
theorem ModularExponentiator.pow_trimmed.spec (ha : Adder.Adds) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    ModularExponentiator.Powers :=
  Tested.test_modular_model.test_pow_trimmed_matches_model ha ht hcmp (Multiplier.cyclic_width.multiplication hm hc)
    (NewtonReciprocal.compute.spec hm hc)
theorem ModularExponentiator.«__init__».spec (ha : Adder.Adds) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    ModularExponentiator.Powers :=
  ModularExponentiator.pow_trimmed.spec ha ht hcmp hm hc

end Tabai.Impl.modular
