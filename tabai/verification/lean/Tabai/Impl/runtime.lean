import Tabai.Host

namespace Tabai.Impl.runtime

opaque launch : Nat → Nat × Nat

opaque Scratch.get : List Nat → Nat → Nat

end Tabai.Impl.runtime

axiom Tested.test_runtime_model.test_launch_matches_model :
    ∀ n, Tabai.Impl.runtime.launch n = (Tabai.launchGrid n, 256)

axiom Tested.test_runtime_model.test_scratch_returns_requested_length :
    ∀ earlier n, Tabai.Impl.runtime.Scratch.get earlier n = n

namespace Tabai.Impl.runtime

theorem launch.spec (n : Nat) :
    (launch n).2 = 256 ∧ n ≤ (launch n).1 * 256 ∧ (launch n).1 * 256 < n + 256 ∧
      (1 ≤ n → 1 ≤ (launch n).1) := by
  rw [Tested.test_runtime_model.test_launch_matches_model]
  exact ⟨rfl, launchGrid_spec n⟩

theorem Scratch.«__init__».spec (n : Nat) : Scratch.get [] n = n :=
  Tested.test_runtime_model.test_scratch_returns_requested_length [] n

theorem Scratch.get.spec (earlier : List Nat) (n : Nat) : Scratch.get earlier n = n :=
  Tested.test_runtime_model.test_scratch_returns_requested_length earlier n

end Tabai.Impl.runtime
