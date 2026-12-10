import Tabai.Limbs

namespace Tabai.Impl.utils

opaque int_to_gpu : Int → List Nat

opaque gpu_to_int : List Nat → Nat

end Tabai.Impl.utils

axiom Tested.test_utils_model.test_int_to_gpu_matches_model :
    ∀ x, Tabai.Impl.utils.int_to_gpu x = Tabai.toLimbs x.natAbs

axiom Tested.test_utils_model.test_gpu_to_int_matches_model :
    ∀ l, (∀ d ∈ l, d < Tabai.B) → Tabai.Impl.utils.gpu_to_int l = Tabai.val l

namespace Tabai.Impl.utils

theorem int_to_gpu.spec (x : Int) :
    val (int_to_gpu x) = x.natAbs ∧ (∀ d ∈ int_to_gpu x, d < B) ∧
      (x ≠ 0 → ∃ l d, int_to_gpu x = l ++ [d] ∧ d ≠ 0) := by
  rw [Tested.test_utils_model.test_int_to_gpu_matches_model]
  exact ⟨val_toLimbs _, toLimbs_lt _, fun h => toLimbs_top _ (by omega)⟩

theorem gpu_to_int.spec (x : Int) : gpu_to_int (int_to_gpu x) = x.natAbs := by
  rw [Tested.test_utils_model.test_gpu_to_int_matches_model _ (int_to_gpu.spec x).2.1]
  exact (int_to_gpu.spec x).1

end Tabai.Impl.utils
