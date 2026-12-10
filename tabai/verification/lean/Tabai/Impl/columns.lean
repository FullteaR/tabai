import Tabai.Host

namespace Tabai.Impl.columns

opaque Offset.«__init__» : List Nat → Nat → Option Nat → Tabai.Offset

opaque Offset.kernel_args : Tabai.Offset → Nat → List Nat × Nat × Nat × Nat

opaque offset_args : Option Tabai.Offset → List Nat → Nat → List Nat × Nat × Nat × Nat

end Tabai.Impl.columns

axiom Tested.test_columns_model.test_offset_matches_model :
    ∀ addend shift minusAt n,
      Tabai.Impl.columns.Offset.kernel_args (Tabai.Impl.columns.Offset.«__init__» addend shift minusAt) n
        = Tabai.kernelArgs ⟨addend, shift, minusAt⟩ n

axiom Tested.test_columns_model.test_offset_args_matches_model :
    (∀ operand n, Tabai.Impl.columns.offset_args none operand n = Tabai.offsetArgs none operand n) ∧
    ∀ addend shift minusAt operand n,
      Tabai.Impl.columns.offset_args (some (Tabai.Impl.columns.Offset.«__init__» addend shift minusAt)) operand n
        = Tabai.offsetArgs (some ⟨addend, shift, minusAt⟩) operand n

namespace Tabai.Impl.columns

theorem Offset.«__init__».spec (addend : List Nat) (shift : Nat) (minusAt : Option Nat) (n : Nat) :
    offsetValue (Offset.kernel_args (Offset.«__init__» addend shift minusAt) n) n
      = (val addend * B ^ shift + B ^ n - B ^ (minusAt.getD n)) % B ^ n := by
  rw [Tested.test_columns_model.test_offset_matches_model]
  simp [offsetValue, kernelArgs]

theorem Offset.kernel_args.spec (addend : List Nat) (shift : Nat) (minusAt : Option Nat) (n : Nat) :
    Offset.kernel_args (Offset.«__init__» addend shift minusAt) n
      = (addend, addend.length, shift, minusAt.getD n) := by
  rw [Tested.test_columns_model.test_offset_matches_model]; rfl

theorem offset_args.spec (operand : List Nat) (n : Nat) (addend : List Nat) (shift : Nat)
    (minusAt : Option Nat) :
    offsetValue (offset_args none operand n) n = 0 ∧
      offsetValue (offset_args (some (Offset.«__init__» addend shift minusAt)) operand n) n
        = (val addend * B ^ shift + B ^ n - B ^ (minusAt.getD n)) % B ^ n := by
  obtain ⟨hnone, hsome⟩ := Tested.test_columns_model.test_offset_args_matches_model
  rw [hnone, hsome, offsetArgs_none, offsetArgs_some]
  exact ⟨rfl, rfl⟩

end Tabai.Impl.columns

namespace Tabai.Impl.columns

theorem ColumnReducer.«__init__».spec : Todo := trivial
theorem ColumnReducer.reduce.spec : Todo := trivial
theorem offset_limb.spec : Todo := trivial
theorem join_limb_sums.spec : Todo := trivial
theorem col.spec : Todo := trivial
theorem limb_sum.spec : Todo := trivial
theorem columns_to_limbs.spec : Todo := trivial

end Tabai.Impl.columns
