import Tabai.Impl.carry

namespace Tabai.Impl.addition


end Tabai.Impl.addition

namespace Tabai.Impl.addition

open Tabai.Impl.carry

opaque Adder.add : List Nat → List Nat → List Nat
opaque Adder.sub : List Nat → List Nat → List Nat
opaque Adder.add_trimmed : List Nat → List Nat → List Nat × Bool
opaque Adder.sub_trimmed : List Nat → List Nat → List Nat × Bool
opaque Adder.difference_trimmed : List Nat → List Nat → List Nat × Bool × Bool

def wrapped (a b : List Nat) : Nat :=
  (val a + B ^ max a.length b.length - val b) % B ^ max a.length b.length

def Adder.Adds : Prop := ∀ a b, IsLimbs a → IsLimbs b →
  Fits (Adder.add a b) (max a.length b.length + 1) (val a + val b) ∧ CarryChain.Latest (Adder.add a b) ∧
    Fits (Adder.sub a b) (max a.length b.length) (val a + B ^ max a.length b.length - val b) ∧
    CarryChain.Latest (Adder.sub a b) ∧ CarryChain.borrowed (Adder.sub a b) = decide (val a < val b)

def Adder.TrimmedResults : Prop := ∀ a b, IsLimbs a → IsLimbs b →
  Adder.add_trimmed a b = (toLimbs (val a + val b), decide (val a + val b = 0)) ∧
    Adder.sub_trimmed a b = (toLimbs (wrapped a b), decide (wrapped a b = 0)) ∧
    (a = toLimbs (val a) → b = toLimbs (val b) →
      Adder.difference_trimmed a b =
        (toLimbs (max (val a) (val b) - min (val a) (val b)), decide (val a = val b), decide (val a < val b)))

end Tabai.Impl.addition

open Tabai.Impl.addition Tabai.Impl.carry in
axiom Tested.test_components.test_adder_matches_model : Adder.Adds
open Tabai.Impl.addition Tabai.Impl.carry in
axiom Tested.test_addition_model.test_trimmed_matches_model :
    Adder.Adds → CarryChain.Trims → Adder.TrimmedResults

namespace Tabai.Impl.addition

open Tabai.Impl.carry

theorem Adder.«__init__».spec (h : Adder.Adds) (h' : CarryChain.Trims) : Adder.TrimmedResults :=
  Tested.test_addition_model.test_trimmed_matches_model h h'
theorem Adder.add.spec : Adder.Adds := Tested.test_components.test_adder_matches_model
theorem Adder.sub.spec : Adder.Adds := Tested.test_components.test_adder_matches_model
theorem Adder._addsub.spec : Adder.Adds := Tested.test_components.test_adder_matches_model
theorem addsub.spec : Adder.Adds := Tested.test_components.test_adder_matches_model
theorem Adder.add_trimmed.spec (h : Adder.Adds) (h' : CarryChain.Trims) (a b : List Nat)
    (ha : IsLimbs a) (hb : IsLimbs b) :
    Adder.add_trimmed a b = (toLimbs (val a + val b), decide (val a + val b = 0)) :=
  (Tested.test_addition_model.test_trimmed_matches_model h h' a b ha hb).1
theorem Adder.sub_trimmed.spec (h : Adder.Adds) (h' : CarryChain.Trims) (a b : List Nat)
    (ha : IsLimbs a) (hb : IsLimbs b) (hle : val b ≤ val a) (hfit : val a < B ^ max a.length b.length) :
    Adder.sub_trimmed a b = (toLimbs (val a - val b), decide (val a = val b)) := by
  rw [(Tested.test_addition_model.test_trimmed_matches_model h h' a b ha hb).2.1]
  have : wrapped a b = val a - val b := by
    unfold wrapped
    rw [show val a + B ^ max a.length b.length - val b = (val a - val b) + B ^ max a.length b.length by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [this]; simp only [Prod.mk.injEq, true_and]; apply decide_eq_decide.mpr; omega
theorem Adder.difference_trimmed.spec (h : Adder.Adds) (h' : CarryChain.Trims) (x y : Nat) :
    Adder.difference_trimmed (toLimbs x) (toLimbs y) =
      (toLimbs (max x y - min x y), decide (x = y), decide (x < y)) := by
  have := (Tested.test_addition_model.test_trimmed_matches_model h h' (toLimbs x) (toLimbs y)
    (toLimbs_lt x) (toLimbs_lt y)).2.2
  simp only [val_toLimbs, true_implies] at this
  exact this

end Tabai.Impl.addition

namespace Tabai.Impl.carry

theorem CarryChain.borrowed.spec (h : Tabai.Impl.addition.Adder.Adds) (a b : List Nat) (ha : IsLimbs a)
    (hb : IsLimbs b) :
    CarryChain.borrowed (Tabai.Impl.addition.Adder.sub a b) = decide (val a < val b) :=
  (h a b ha hb).2.2.2.2

end Tabai.Impl.carry
