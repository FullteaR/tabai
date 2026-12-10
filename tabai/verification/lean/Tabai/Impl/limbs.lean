import Tabai.Host

opaque Tabai.Impl.limbs.Trimmer.cut : List Nat → Int → List Nat × Bool

axiom Tested.test_limbs_model.test_cut_matches_model :
    ∀ l last, (∀ d ∈ l, d < Tabai.B) → Tabai.Impl.limbs.Trimmer.cut l last = Tabai.cut l last

namespace Tabai.Impl.limbs

theorem Trimmer.cut.spec (l : List Nat) (last : Int) (hl : ∀ d ∈ l, d < B)
    (h : ∀ i, last < i → ∀ d, l[i.toNat]? = some d → d = 0) :
    val (Trimmer.cut l last).1 = val l ∧ ((Trimmer.cut l last).2 = true ↔ last < 0) := by
  rw [Tested.test_limbs_model.test_cut_matches_model l last hl]
  exact cut_spec l last h

end Tabai.Impl.limbs

namespace Tabai.Impl.limbs


end Tabai.Impl.limbs

namespace Tabai.Impl.limbs

opaque Trimmer.last_nonzero : List Nat → Int
opaque Trimmer.trim : List Nat → List Nat × Bool
opaque Trimmer.trim_with_bit_length : List Nat → List Nat × Nat
opaque Comparator.compare : List Nat → List Nat → Int

def Trimmer.Finds : Prop := ∀ l, IsLimbs l → l ≠ [] → Trimmer.last_nonzero l = lastNonzero l

def Trimmer.Trims : Prop := ∀ l, IsLimbs l →
  Trimmer.trim l = (toLimbs (val l), decide (val l = 0)) ∧
    (l ≠ [] → Trimmer.trim_with_bit_length l = (toLimbs (val l), bitLength (val l)))

def Comparator.Compares : Prop := ∀ a b, IsLimbs a → IsLimbs b → a ≠ [] → b ≠ [] →
  Comparator.compare a b = Int.sign ((val a : Int) - val b)

end Tabai.Impl.limbs

open Tabai.Impl.limbs in
axiom Tested.test_components.test_last_nonzero_matches_model : Trimmer.Finds
open Tabai.Impl.limbs in
axiom Tested.test_limbs_model.test_trim_matches_model : Trimmer.Finds → Trimmer.Trims
open Tabai.Impl.limbs in
axiom Tested.test_components.test_compare_matches_model : Comparator.Compares

namespace Tabai.Impl.limbs

theorem Trimmer.«__init__».spec (h : Trimmer.Finds) : Trimmer.Trims :=
  Tested.test_limbs_model.test_trim_matches_model h
theorem Trimmer.last_nonzero.spec : Trimmer.Finds := Tested.test_components.test_last_nonzero_matches_model
theorem Trimmer.trim.spec (h : Trimmer.Finds) (l : List Nat) (hl : IsLimbs l) :
    Trimmer.trim l = (toLimbs (val l), decide (val l = 0)) :=
  (Tested.test_limbs_model.test_trim_matches_model h l hl).1
theorem Trimmer.trim_with_bit_length.spec (h : Trimmer.Finds) (l : List Nat) (hl : IsLimbs l)
    (hne : l ≠ []) : Trimmer.trim_with_bit_length l = (toLimbs (val l), bitLength (val l)) :=
  (Tested.test_limbs_model.test_trim_matches_model h l hl).2 hne
theorem Comparator.«__init__».spec : Comparator.Compares := Tested.test_components.test_compare_matches_model
theorem Comparator.compare.spec : Comparator.Compares := Tested.test_components.test_compare_matches_model

end Tabai.Impl.limbs

namespace Tabai.Impl.limbs

theorem find_last_nonzero.spec : Trimmer.Finds := Tested.test_components.test_last_nonzero_matches_model
theorem compare_arrays.spec : Comparator.Compares := Tested.test_components.test_compare_matches_model

end Tabai.Impl.limbs
