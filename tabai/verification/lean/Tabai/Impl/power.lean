import Tabai.Power

opaque Tabai.Impl.power.sliding_window : (Nat → Nat → Nat) → Nat → Nat → Option Nat

axiom Tested.test_power_model.test_sliding_window_matches_model :
    ∀ mul base exp, 1 ≤ exp → Tabai.Impl.power.sliding_window mul base exp = Tabai.Power.slidingWindow mul base exp

namespace Tabai.Impl.power

theorem sliding_window.spec {β : Type} (mul : Nat → Nat → Nat) (f : Nat → β) (op : β → β → β) (one : β)
    (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
    (one_right : ∀ x, op x one = x) (hf : ∀ x y, f (mul x y) = op (f x) (f y)) (base exp : Nat)
    (he : 1 ≤ exp) :
    ∃ r, sliding_window mul base exp = some r ∧ f r = Tabai.Power.npow op one (f base) exp := by
  rw [Tested.test_power_model.test_sliding_window_matches_model mul base exp he]
  exact Tabai.Power.slidingWindow_spec mul f op one assoc one_left one_right hf base exp he

end Tabai.Impl.power

namespace Tabai.Impl.power

theorem Exponentiator.«__init__».spec : Todo := trivial
theorem Exponentiator.pow_trimmed.spec : Todo := trivial
theorem Exponentiator.pow_trimmed.mul.spec : Todo := trivial
theorem Exponentiator._log2_upper_bound.spec : Todo := trivial

end Tabai.Impl.power
