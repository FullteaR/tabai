import Tabai.Power
import Tabai.Arith
import Tabai.Impl.multiplication

opaque Tabai.Impl.power.sliding_window : (Nat → Nat → Nat) → Nat → Nat → Option Nat

axiom Tested.test_power_model.test_sliding_window_matches_model :
    ∀ mul base exp, 1 ≤ exp → Tabai.Impl.power.sliding_window mul base exp = Tabai.Power.slidingWindow mul base exp

namespace Tabai.Impl.power

-- A cache prefix can be extended when a window first requests its next entry.
-- Computing later entries is unnecessary for the correctness of this entry.
theorem sliding_window.cache_step {α : Type} (mul : α → α → α) (base squared cached : α)
    (i : Nat) (hs : squared = mul base base) (hc : cached = Tabai.Power.oddPower mul base i) :
    mul cached squared = Tabai.Power.oddPower mul base (i + 1) := by
  simp [Tabai.Power.oddPower, hs, hc]

theorem sliding_window.spec {β : Type} (mul : Nat → Nat → Nat) (f : Nat → β) (op : β → β → β) (one : β)
    (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
    (one_right : ∀ x, op x one = x) (hf : ∀ x y, f (mul x y) = op (f x) (f y)) (base exp : Nat)
    (he : 1 ≤ exp) :
    ∃ r, sliding_window mul base exp = some r ∧ f r = Tabai.Power.npow op one (f base) exp := by
  rw [Tested.test_power_model.test_sliding_window_matches_model mul base exp he]
  exact Tabai.Power.slidingWindow_spec mul f op one assoc one_left one_right hf base exp he

end Tabai.Impl.power

namespace Tabai.Impl.power


end Tabai.Impl.power

namespace Tabai.Impl.power

open Tabai.Impl.carry Tabai.Impl.multiplication

def fractionBits : Nat := 40

opaque Exponentiator._log2_upper_bound : Nat → Nat → Nat
opaque Exponentiator.pow_trimmed : List Nat → Nat → List Nat × Bool

def topBound (n top : Nat) : Nat := if n ≤ 2 then top else top + 1

def Exponentiator.Log2Bound : Prop := ∀ n top, 1 ≤ n → 1 ≤ top →
  topBound n top ^ 2 ^ fractionBits * 2 ^ (32 * (n - 2) * 2 ^ fractionBits)
    ≤ 2 ^ Exponentiator._log2_upper_bound n top

def Exponentiator.Powers : Prop := ∀ x e, 1 ≤ e →
  Exponentiator.pow_trimmed (toLimbs x) e = (toLimbs (x ^ e), decide (x ^ e = 0))

end Tabai.Impl.power

open Tabai.Impl.power in
axiom Tested.test_power_model.test_log2_upper_bound_matches_model : Exponentiator.Log2Bound
open Tabai.Impl.power Tabai.Impl.carry Tabai.Impl.multiplication in
axiom Tested.test_power_model.test_pow_trimmed_matches_model :
    Multiplier.Multiplies → CarryChain.Trims → Exponentiator.Powers

namespace Tabai.Impl.power

open Tabai.Impl.carry Tabai.Impl.multiplication

theorem Exponentiator._log2_upper_bound.spec : Exponentiator.Log2Bound :=
  Tested.test_power_model.test_log2_upper_bound_matches_model

theorem Exponentiator.pow_trimmed.mul.spec (n top base e : Nat) (hn : 1 ≤ n) (htop : 1 ≤ top)
    (hbase : base ≤ topBound n top * 2 ^ (32 * (n - 2))) :
    base ^ e < B ^ (e * Exponentiator._log2_upper_bound n top / 2 ^ fractionBits / 32 + 1) := by
  have hroot : base ^ 2 ^ fractionBits ≤ 2 ^ Exponentiator._log2_upper_bound n top := by
    refine Nat.le_trans (Nat.pow_le_pow_left hbase _) ?_
    rw [Nat.mul_pow, ← Nat.pow_mul]
    exact Exponentiator._log2_upper_bound.spec n top hn htop
  exact Nat.lt_of_lt_of_le
    (pow_lt_of_root_le base _ e _ (Nat.two_pow_pos _) hroot) (two_pow_le_B_pow _)

theorem Exponentiator.pow_trimmed.spec (h : Multiplier.Multiplies) (h' : CarryChain.Trims) :
    Exponentiator.Powers :=
  Tested.test_power_model.test_pow_trimmed_matches_model h h'
theorem Exponentiator.«__init__».spec (h : Multiplier.Multiplies) (h' : CarryChain.Trims) :
    Exponentiator.Powers :=
  Tested.test_power_model.test_pow_trimmed_matches_model h h'

end Tabai.Impl.power
