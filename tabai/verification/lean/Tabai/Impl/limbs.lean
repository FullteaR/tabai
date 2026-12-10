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

theorem Trimmer.«__init__».spec : Todo := trivial
theorem Trimmer.last_nonzero.spec : Todo := trivial
theorem Trimmer.trim.spec : Todo := trivial
theorem Trimmer.trim_with_bit_length.spec : Todo := trivial
theorem Comparator.«__init__».spec : Todo := trivial
theorem Comparator.compare.spec : Todo := trivial
theorem find_last_nonzero.spec : Todo := trivial
theorem compare_arrays.spec : Todo := trivial

end Tabai.Impl.limbs
