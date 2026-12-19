import Tabai.Impl.tabai_int

namespace Tabai

-- The shorter GPU operand is normalized, so only a single limb can encode zero.
def gcdPair (x y : Nat) : Nat :=
  if (toLimbs y).length = 1 then
    if y = 1 then 1 else x.gcd y
  else if max 1280 (2 * (toLimbs y).length) < (toLimbs x).length then
    (x % y).gcd y
  else x.gcd y

theorem gcdPair_spec (x y : Nat) : gcdPair x y = x.gcd y := by
  unfold gcdPair
  split
  · split
    · subst y; simp
    · rfl
  · split
    · exact (Nat.gcd_rec y x).symm.trans (Nat.gcd_comm y x)
    · rfl

def gcdValue (x y : Int) (bothGPU : Bool) : Nat :=
  if bothGPU then
    if (toLimbs x.natAbs).length < (toLimbs y.natAbs).length then gcdPair y.natAbs x.natAbs
    else gcdPair x.natAbs y.natAbs
  else x.gcd y

theorem gcdValue_spec (x y : Int) (bothGPU : Bool) : gcdValue x y bothGPU = x.gcd y := by
  unfold gcdValue
  split
  · split
    · exact (gcdPair_spec _ _).trans (Nat.gcd_comm _ _)
    · exact gcdPair_spec _ _
  · rfl

namespace Impl.tabai_int

opaque _gcd_value : Int → Int → Bool → Nat
opaque gcd : Int → Int → Bool → Int
-- Values read from both operands after filling the result buffer with a limb.
opaque gcd.inputsAfterFill : Int → Int → Bool → Nat → Int × Int
opaque is_coprime : Int → Int → Bool → Bool
-- Number of TabaiInt._assign calls during the predicate, excluding its inputs.
opaque is_coprime.assignments : Int → Int → Bool → Nat

end Impl.tabai_int
end Tabai

open Tabai Tabai.Impl.tabai_int

axiom Tested.test_gcd_model.test_gcd_value_matches_model :
    Impl.core.Divmod → ∀ x y gpu, _gcd_value x y gpu = gcdValue x y gpu
axiom Tested.test_gcd_model.test_gcd_matches_model :
    ∀ x y gpu, gcd x y gpu = (_gcd_value x y gpu : Int) ∧
      ∀ d, d < B → gcd.inputsAfterFill x y gpu d = (x, y)
axiom Tested.test_gcd_model.test_is_coprime_matches_model :
    ∀ x y gpu, is_coprime x y gpu = decide (_gcd_value x y gpu = 1) ∧
      is_coprime.assignments x y gpu = 0

namespace Tabai.Impl.tabai_int

theorem _gcd_value.spec (x y : Int) (gpu : Bool) : _gcd_value x y gpu = x.gcd y := by
  rw [Tested.test_gcd_model.test_gcd_value_matches_model core.GPUBigInt.divmod.spec, gcdValue_spec]

theorem gcd.spec (x y : Int) (gpu : Bool) : gcd x y gpu = (x.gcd y : Int) := by
  rw [(Tested.test_gcd_model.test_gcd_matches_model x y gpu).1, _gcd_value.spec]

theorem gcd.independent (x y : Int) (gpu : Bool) (d : Nat) (hd : d < B) :
    gcd.inputsAfterFill x y gpu d = (x, y) :=
  (Tested.test_gcd_model.test_gcd_matches_model x y gpu).2 d hd

theorem is_coprime.no_result_buffer (x y : Int) (gpu : Bool) :
    is_coprime.assignments x y gpu = 0 :=
  (Tested.test_gcd_model.test_is_coprime_matches_model x y gpu).2

theorem is_coprime.spec (x y : Int) (gpu : Bool) :
    is_coprime x y gpu = true ↔ ∀ d : Nat, d ∣ x.natAbs → d ∣ y.natAbs → d = 1 := by
  rw [(Tested.test_gcd_model.test_is_coprime_matches_model x y gpu).1,
      _gcd_value.spec, decide_eq_true_eq]
  constructor
  · intro h d hx hy
    exact Nat.dvd_one.mp (h ▸ (show d ∣ x.gcd y from Nat.dvd_gcd hx hy))
  · exact fun h => h _ (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_right _ _)

end Tabai.Impl.tabai_int
