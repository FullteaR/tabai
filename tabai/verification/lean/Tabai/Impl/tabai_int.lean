import Tabai.Signed
import Tabai.Impl.core

namespace Tabai.Impl.tabai_int

inductive Operand where
  | int (v : Int)
  | tabai (v : Int)
  | other

opaque _get_engine : Nat × Nat → Nat
opaque _is_zero_magnitude : List Nat → Bool
opaque _compare_magnitudes : List Nat → List Nat → Int
opaque _with_tabai_operand : (Int → Int → Int) → Int → Operand → Option Int

opaque TabaiInt.ofInt : Int → Int
opaque TabaiInt.ofLimbs : List Nat → Int → Int
-- Value and truth value observed after filling the caller's original array.
opaque TabaiInt.afterSourceFill : List Nat → Int → Nat → Int × Bool
opaque TabaiInt._from_trimmed : List Nat → Option Bool → Int → Int × Int
opaque TabaiInt._assign : List Nat → Option Bool → Int → Int × Int
opaque TabaiInt._is_zero : Int → Bool
opaque TabaiInt.«__bool__» : Int → Bool
opaque TabaiInt.to_cpu : Int → Int
opaque TabaiInt.«__repr__» : Int → String
opaque TabaiInt.«__neg__» : Int → Int
opaque TabaiInt.«__abs__» : Int → Int
opaque TabaiInt.«__add__» : Int → Int → Int
opaque TabaiInt.«__sub__» : Int → Int → Int
opaque TabaiInt._add_with_sign : Int → Int → Int → Int
opaque TabaiInt.«__mul__» : Int → Int → Int
opaque TabaiInt.«__divmod__» : Int → Int → Option (Int × Int)
opaque TabaiInt.«__floordiv__» : Int → Int → Option Int
opaque TabaiInt.«__mod__» : Int → Int → Option Int
opaque TabaiInt.«__pow__» : Int → Int → Option Int → Option Int
opaque TabaiInt._pow_mod : Int → Nat → Int → Option Int
opaque TabaiInt.«__radd__» : Int → Int → Int
opaque TabaiInt.«__rmul__» : Int → Int → Int
opaque TabaiInt.«__rsub__» : Int → Int → Int
opaque TabaiInt.«__rfloordiv__» : Int → Int → Option Int
opaque TabaiInt.«__rmod__» : Int → Int → Option Int
opaque TabaiInt.«__rdivmod__» : Int → Int → Option (Int × Int)
opaque TabaiInt.«__rpow__» : Int → Int → Option Int → Option Int
opaque TabaiInt._compare : Int → Int → Int
opaque TabaiInt.«__eq__» : Int → Int → Bool
opaque TabaiInt.«__lt__» : Int → Int → Bool
opaque TabaiInt.«__le__» : Int → Int → Bool
opaque TabaiInt.«__gt__» : Int → Int → Bool
opaque TabaiInt.«__ge__» : Int → Int → Bool

def Sign (s : Int) : Prop := s = 1 ∨ s = -1

end Tabai.Impl.tabai_int

open Tabai Tabai.Impl.tabai_int Tabai.Impl.core

axiom Tested.test_tabai_int_model.test_get_engine_matches_model :
    ∀ k k', _get_engine k = _get_engine k' ↔ k = k'

axiom Tested.test_tabai_int_model.test_is_zero_magnitude_matches_model :
    ∀ x, _is_zero_magnitude (toLimbs x) = decide (x = 0)

axiom Tested.test_tabai_int_model.test_operand_coercion_matches_model :
    ∀ m x y, _with_tabai_operand m x (.int y) = some (m x y) ∧
      _with_tabai_operand m x (.tabai y) = some (m x y) ∧ _with_tabai_operand m x .other = none

axiom Tested.test_tabai_int_model.test_value_matches_model :
    ∀ x, TabaiInt.ofInt x = x ∧ TabaiInt.to_cpu x = x ∧ TabaiInt._is_zero x = decide (x = 0) ∧
      TabaiInt.«__bool__» x = decide (x ≠ 0) ∧ TabaiInt.«__neg__» x = -x ∧
      TabaiInt.«__abs__» x = x.natAbs ∧ TabaiInt.«__repr__» x = Signed.repr x

axiom Tested.test_tabai_int_model.test_from_trimmed_matches_model :
    ∀ m s zero, Sign s → (zero = none ∨ zero = some (decide (m = 0))) →
      TabaiInt._from_trimmed (toLimbs m) zero s = Signed.fromTrimmed m s ∧
        TabaiInt._assign (toLimbs m) zero s = Signed.fromTrimmed m s

axiom Tested.test_tabai_int_model.test_limbs_constructor_matches_model :
    EngineCorrect → ∀ l s, IsLimbs l → Sign s → TabaiInt.ofLimbs l s = s * val l

axiom Tested.test_array_input.test_constructor_snapshots_limbs :
    ∀ l s d, IsLimbs l → Sign s → d < B →
      TabaiInt.afterSourceFill l s d = (TabaiInt.ofLimbs l s, TabaiInt.«__bool__» (TabaiInt.ofLimbs l s))

axiom Tested.test_tabai_int_model.test_compare_magnitudes_matches_model :
    EngineCorrect → ∀ x y, _compare_magnitudes (toLimbs x) (toLimbs y) = Int.sign ((x : Int) - y)

axiom Tested.test_tabai_int_model.test_arithmetic_matches_model :
    EngineCorrect → ∀ x y,
      TabaiInt.«__add__» x y = x + y ∧ TabaiInt.«__sub__» x y = x - y ∧
      TabaiInt.«__mul__» x y = x * y ∧ TabaiInt.«__radd__» x y = y + x ∧
      TabaiInt.«__rmul__» x y = y * x ∧ TabaiInt.«__rsub__» x y = y - x ∧
      ∀ s, Sign s → TabaiInt._add_with_sign x y s = x + s * y.natAbs

axiom Tested.test_tabai_int_model.test_division_matches_model :
    EngineCorrect → ∀ x y,
      TabaiInt.«__divmod__» x y = Signed.divmod x y ∧
      TabaiInt.«__floordiv__» x y = (Signed.divmod x y).map Prod.fst ∧
      TabaiInt.«__mod__» x y = (Signed.divmod x y).map Prod.snd ∧
      TabaiInt.«__rdivmod__» x y = Signed.divmod y x ∧
      TabaiInt.«__rfloordiv__» x y = (Signed.divmod y x).map Prod.fst ∧
      TabaiInt.«__rmod__» x y = (Signed.divmod y x).map Prod.snd

axiom Tested.test_tabai_int_model.test_power_matches_model :
    EngineCorrect → ∀ x e (m : Option Int),
      TabaiInt.«__pow__» x e m = Signed.power x e m ∧ TabaiInt.«__rpow__» e x m = Signed.power x e m ∧
      ∀ m', TabaiInt._pow_mod x e.toNat m' = Signed.powMod x e.toNat m'

axiom Tested.test_tabai_int_model.test_comparison_matches_model :
    EngineCorrect → ∀ x y,
      TabaiInt._compare x y = Int.sign (x - y) ∧ TabaiInt.«__eq__» x y = decide (x = y) ∧
      TabaiInt.«__lt__» x y = decide (x < y) ∧ TabaiInt.«__le__» x y = decide (x ≤ y) ∧
      TabaiInt.«__gt__» x y = decide (x > y) ∧ TabaiInt.«__ge__» x y = decide (x ≥ y)

namespace Tabai.Impl.tabai_int

theorem _get_engine.spec (k k' : Nat × Nat) : _get_engine k = _get_engine k' ↔ k = k' :=
  Tested.test_tabai_int_model.test_get_engine_matches_model k k'

theorem _is_zero_magnitude.spec (x : Nat) : _is_zero_magnitude (toLimbs x) = decide (x = 0) :=
  Tested.test_tabai_int_model.test_is_zero_magnitude_matches_model x

theorem _compare_magnitudes.spec (he : EngineCorrect) (x y : Nat) :
    _compare_magnitudes (toLimbs x) (toLimbs y) = Int.sign ((x : Int) - y) :=
  Tested.test_tabai_int_model.test_compare_magnitudes_matches_model he x y

theorem _with_tabai_operand.spec (m : Int → Int → Int) (x y : Int) :
    _with_tabai_operand m x (.int y) = some (m x y) ∧
      _with_tabai_operand m x (.tabai y) = some (m x y) ∧ _with_tabai_operand m x .other = none :=
  Tested.test_tabai_int_model.test_operand_coercion_matches_model m x y

theorem _with_tabai_operand.wrapper.spec (m : Int → Int → Int) (x y : Int) :
    _with_tabai_operand m x (.int y) = some (m x y) ∧
      _with_tabai_operand m x (.tabai y) = some (m x y) ∧ _with_tabai_operand m x .other = none :=
  _with_tabai_operand.spec m x y

theorem TabaiInt.«__init__».spec (he : EngineCorrect) (x : Int) (l : List Nat) (s : Int) (hl : IsLimbs l) (hs : Sign s) :
    TabaiInt.ofInt x = x ∧ TabaiInt.ofLimbs l s = s * val l :=
  ⟨(Tested.test_tabai_int_model.test_value_matches_model x).1,
    Tested.test_tabai_int_model.test_limbs_constructor_matches_model he l s hl hs⟩

theorem TabaiInt._from_trimmed.spec (m : Nat) (s : Int) (hs : Sign s) :
    TabaiInt._from_trimmed (toLimbs m) none s = Signed.fromTrimmed m s ∧
      TabaiInt._from_trimmed (toLimbs m) (some (decide (m = 0))) s = Signed.fromTrimmed m s :=
  ⟨(Tested.test_tabai_int_model.test_from_trimmed_matches_model m s none hs (.inl rfl)).1,
    (Tested.test_tabai_int_model.test_from_trimmed_matches_model m s _ hs (.inr rfl)).1⟩

theorem TabaiInt._assign.spec (m : Nat) (s : Int) (hs : Sign s) :
    TabaiInt._assign (toLimbs m) none s = Signed.fromTrimmed m s ∧
      TabaiInt._assign (toLimbs m) (some (decide (m = 0))) s = Signed.fromTrimmed m s :=
  ⟨(Tested.test_tabai_int_model.test_from_trimmed_matches_model m s none hs (.inl rfl)).2,
    (Tested.test_tabai_int_model.test_from_trimmed_matches_model m s _ hs (.inr rfl)).2⟩

theorem TabaiInt._assign.zero_sign (s : Int) (hs : Sign s) :
    TabaiInt._assign (toLimbs 0) none s = (0, 1) := by
  rw [(TabaiInt._assign.spec 0 s hs).1]; simp [Signed.fromTrimmed]

theorem TabaiInt._is_zero.spec (x : Int) : TabaiInt._is_zero x = decide (x = 0) :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.2.1

theorem TabaiInt.«__bool__».spec (x : Int) : TabaiInt.«__bool__» x = decide (x ≠ 0) :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.2.2.1

theorem TabaiInt.«__init__».snapshot (he : EngineCorrect) (l : List Nat) (s : Int) (d : Nat)
    (hl : IsLimbs l) (hs : Sign s) (hd : d < B) :
    TabaiInt.afterSourceFill l s d = (s * val l, decide (s * (val l : Int) ≠ 0)) := by
  rw [Tested.test_array_input.test_constructor_snapshots_limbs l s d hl hs hd,
      Tested.test_tabai_int_model.test_limbs_constructor_matches_model he l s hl hs,
      TabaiInt.«__bool__».spec]

theorem TabaiInt.to_cpu.spec (x : Int) : TabaiInt.to_cpu x = x :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.1

theorem TabaiInt.«__repr__».spec (x : Int) : TabaiInt.«__repr__» x = Signed.repr x :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.2.2.2.2.2

theorem TabaiInt.«__neg__».spec (x : Int) : TabaiInt.«__neg__» x = -x :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.2.2.2.1

theorem TabaiInt.«__abs__».spec (x : Int) : TabaiInt.«__abs__» x = x.natAbs :=
  (Tested.test_tabai_int_model.test_value_matches_model x).2.2.2.2.2.1

theorem TabaiInt.«__add__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__add__» x y = x + y :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).1

theorem TabaiInt.«__sub__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__sub__» x y = x - y :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.1

theorem TabaiInt.«__mul__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__mul__» x y = x * y :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.2.1

theorem TabaiInt.«__radd__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__radd__» x y = y + x :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.2.2.1

theorem TabaiInt.«__rmul__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__rmul__» x y = y * x :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.2.2.2.1

theorem TabaiInt.«__rsub__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__rsub__» x y = y - x :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.2.2.2.2.1

theorem TabaiInt._add_with_sign.spec (he : EngineCorrect) (x y s : Int) (hs : Sign s) :
    TabaiInt._add_with_sign x y s = x + s * y.natAbs :=
  (Tested.test_tabai_int_model.test_arithmetic_matches_model he x y).2.2.2.2.2.2 s hs

theorem TabaiInt.«__divmod__».spec (he : EngineCorrect) (x y : Int) (hy : y ≠ 0) :
    ∃ q r, TabaiInt.«__divmod__» x y = some (q, r) ∧ q * y + r = x ∧
      (0 < y → 0 ≤ r ∧ r < y) ∧ (y < 0 → y < r ∧ r ≤ 0) := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x y).1]
  exact Signed.divmod_spec x y hy

theorem TabaiInt.«__divmod__».by_zero (he : EngineCorrect) (x : Int) : TabaiInt.«__divmod__» x 0 = none := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x 0).1]
  simp [Signed.divmod]

theorem TabaiInt.«__floordiv__».spec (he : EngineCorrect) (x y : Int) :
    TabaiInt.«__floordiv__» x y = if y = 0 then none else some (x.fdiv y) := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x y).2.1]
  unfold Signed.divmod; split <;> simp

theorem TabaiInt.«__mod__».spec (he : EngineCorrect) (x y : Int) :
    TabaiInt.«__mod__» x y = if y = 0 then none else some (x.fmod y) := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x y).2.2.1]
  unfold Signed.divmod; split <;> simp

theorem TabaiInt.«__rdivmod__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__rdivmod__» x y = Signed.divmod y x :=
  (Tested.test_tabai_int_model.test_division_matches_model he x y).2.2.2.1

theorem TabaiInt.«__rfloordiv__».spec (he : EngineCorrect) (x y : Int) :
    TabaiInt.«__rfloordiv__» x y = if x = 0 then none else some (y.fdiv x) := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x y).2.2.2.2.1]
  unfold Signed.divmod; split <;> simp

theorem TabaiInt.«__rmod__».spec (he : EngineCorrect) (x y : Int) :
    TabaiInt.«__rmod__» x y = if x = 0 then none else some (y.fmod x) := by
  rw [(Tested.test_tabai_int_model.test_division_matches_model he x y).2.2.2.2.2]
  unfold Signed.divmod; split <;> simp

theorem TabaiInt.«__pow__».spec (he : EngineCorrect) (x e : Int) (m : Option Int) :
    TabaiInt.«__pow__» x e m = Signed.power x e m :=
  (Tested.test_tabai_int_model.test_power_matches_model he x e m).1

theorem TabaiInt.«__pow__».pow (hc : EngineCorrect) (x e : Int) (he : 0 ≤ e) :
    TabaiInt.«__pow__» x e none = some (x ^ e.toNat) := by
  rw [TabaiInt.«__pow__».spec hc]; simp [Signed.power, Signed.pow, show ¬ e < 0 by omega]

theorem TabaiInt.«__pow__».pow_mod (hc : EngineCorrect) (x e m : Int) (he : 0 ≤ e) (hm : m ≠ 0) :
    ∃ r, TabaiInt.«__pow__» x e (some m) = some r ∧ (0 < m → 0 ≤ r ∧ r < m) ∧
      (m < 0 → m < r ∧ r ≤ 0) ∧ (m ∣ x ^ e.toNat - r) := by
  rw [TabaiInt.«__pow__».spec hc]; exact Signed.powMod_range x e m he hm

theorem TabaiInt._pow_mod.spec (he : EngineCorrect) (x : Int) (e : Nat) (m : Int) :
    TabaiInt._pow_mod x e m = Signed.powMod x e m := by
  have := (Tested.test_tabai_int_model.test_power_matches_model he x e none).2.2 m
  simpa using this

theorem TabaiInt._pow_mod.exponent_one (he : EngineCorrect) (x m : Int) :
    TabaiInt._pow_mod x 1 m = TabaiInt.«__mod__» x m := by
  rw [TabaiInt._pow_mod.spec he, TabaiInt.«__mod__».spec he]
  simp [Signed.powMod, Int.pow_succ]

theorem TabaiInt.«__rpow__».spec (he : EngineCorrect) (e x : Int) (m : Option Int) :
    TabaiInt.«__rpow__» e x m = Signed.power x e m :=
  (Tested.test_tabai_int_model.test_power_matches_model he x e m).2.1

theorem TabaiInt._compare.spec (he : EngineCorrect) (x y : Int) : TabaiInt._compare x y = Int.sign (x - y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).1

theorem TabaiInt.«__eq__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__eq__» x y = decide (x = y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).2.1

theorem TabaiInt.«__lt__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__lt__» x y = decide (x < y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).2.2.1

theorem TabaiInt.«__le__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__le__» x y = decide (x ≤ y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).2.2.2.1

theorem TabaiInt.«__gt__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__gt__» x y = decide (x > y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).2.2.2.2.1

theorem TabaiInt.«__ge__».spec (he : EngineCorrect) (x y : Int) : TabaiInt.«__ge__» x y = decide (x ≥ y) :=
  (Tested.test_tabai_int_model.test_comparison_matches_model he x y).2.2.2.2.2

end Tabai.Impl.tabai_int
