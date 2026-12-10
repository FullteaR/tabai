import Tabai.Power

opaque Tabai.Impl.Power.slidingWindow : (Nat → Nat → Nat) → Nat → Nat → Option Nat

axiom Tested.test_models.test_sliding_window_matches_model :
    ∀ mul base exp, 1 ≤ exp → Tabai.Impl.Power.slidingWindow mul base exp = Tabai.Power.slidingWindow mul base exp

namespace Tabai.Impl.Power

theorem slidingWindow_spec {β} (mul : Nat → Nat → Nat) (f : Nat → β) (op : β → β → β) (one : β)
    (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
    (hf : ∀ x y, f (mul x y) = op (f x) (f y)) (base exp : Nat) (he : 1 ≤ exp) :
    ∃ r, slidingWindow mul base exp = some r ∧ f r = Tabai.Power.npow op one (f base) exp := by
  rw [Tested.test_models.test_sliding_window_matches_model mul base exp he]
  exact Tabai.Power.slidingWindow_spec mul f op one assoc one_left hf base exp he

end Tabai.Impl.Power
