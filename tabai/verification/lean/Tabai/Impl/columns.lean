import Tabai.Host
import Tabai.Cyclic
import Tabai.Impl.carry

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


end Tabai.Impl.columns

namespace Tabai.Impl.columns

open Tabai.Impl.carry

def W : Nat := 2 ^ 64

opaque col : List Nat → Int → Int → Nat
opaque limb_sum : List Nat → Int → Int → Nat
opaque offset_limb : List Nat → Nat → Nat → Nat → Nat → Nat
opaque join_limb_sums : Nat → Nat → Nat
opaque ColumnReducer.reduce : List Nat → Nat → Nat → Option Offset → List Nat

def Columns (c : List Nat) (n : Nat) : Prop := n ≤ c.length ∧ ∀ x ∈ c, x < W

def DeviceSums : Prop :=
  (∀ c n i, Columns c n → col c n i = if 0 ≤ i ∧ i < n then c.getD i.toNat 0 else 0) ∧
    (∀ c n, Columns c n → (∀ j, limb_sum c n j < 5 * 2 ^ 32) ∧
      sumLimbs (fun j => limb_sum c n j) (n / 2 + 2) = colsValue (c.take n)) ∧
    (∀ addend len shift minusAt n, len ≤ addend.length → IsLimbs addend → minusAt ≤ n →
      (∀ j, offset_limb addend len shift minusAt j < 2 * 2 ^ 32) ∧
        sumLimbs (offset_limb addend len shift minusAt) n % B ^ n = offsetValue (addend, len, shift, minusAt) n) ∧
    (∀ u u', u < W → u' < W → join_limb_sums u u' = u % 2 ^ 32 + u' / 2 ^ 32)

def ColumnReducer.Reduces : Prop := ∀ c k n o, Columns c k → OffsetFits o n →
  Fits (ColumnReducer.reduce c k n o) n (colsValue (c.take k) + offsetValue (offsetArgs o c n) n) ∧
    CarryChain.Latest (ColumnReducer.reduce c k n o)

end Tabai.Impl.columns

axiom Tested.test_device_functions.test_limb_sums_match_model : Tabai.Impl.columns.DeviceSums
axiom Tested.test_components.test_column_reducer_matches_model : Tabai.Impl.columns.ColumnReducer.Reduces

namespace Tabai.Impl.columns

theorem col.spec : DeviceSums := Tested.test_device_functions.test_limb_sums_match_model
theorem limb_sum.spec : DeviceSums := Tested.test_device_functions.test_limb_sums_match_model
theorem offset_limb.spec : DeviceSums := Tested.test_device_functions.test_limb_sums_match_model
theorem join_limb_sums.spec : DeviceSums := Tested.test_device_functions.test_limb_sums_match_model

theorem limb_sum.bound (c : List Nat) (n : Nat) (j : Int) (addend : List Nat) (len shift minusAt j' : Nat)
    (hc : Columns c n) (hlen : len ≤ addend.length) (ha : IsLimbs addend) (hm : minusAt ≤ n) :
    limb_sum c n j + offset_limb addend len shift minusAt j' < 7 * 2 ^ 32 := by
  have h1 := (limb_sum.spec.2.1 c n hc).1 j
  have h2 := (limb_sum.spec.2.2.1 addend len shift minusAt n hlen ha hm).1 j'
  omega

theorem join_limb_sums.bound (u u' : Nat) (hu : u < 7 * 2 ^ 32) (hu' : u' < 7 * 2 ^ 32) :
    join_limb_sums u u' < 2 ^ 32 + 7 := by
  rw [join_limb_sums.spec.2.2.2 u u' (by unfold W; omega) (by unfold W; omega)]
  omega

theorem ColumnReducer.reduce.spec : ColumnReducer.Reduces := Tested.test_components.test_column_reducer_matches_model
theorem columns_to_limbs.spec : ColumnReducer.Reduces := Tested.test_components.test_column_reducer_matches_model

end Tabai.Impl.columns

namespace Tabai.Impl.columns

open Tabai.Impl.carry

opaque wrapped_limb_sum : List Nat → Nat → Nat → Nat
opaque wrapped_offset_limb : List Nat → Nat → Nat → Nat → Nat → Nat
opaque ColumnReducer.reduce_cyclic : List Nat → Nat → Option Offset → List Nat

def WrappedSums : Prop :=
  (∀ c w, 1 ≤ w → w.isPowerOfTwo → Columns c (2 * w) →
    (∀ j, j < w → wrapped_limb_sum c (2 * w) j < 5 * 2 ^ 32) ∧
      sumLimbs (wrapped_limb_sum c (2 * w)) w % (B ^ w - 1) = colsValue (c.take (2 * w)) % (B ^ w - 1)) ∧
    ∀ addend len shift w, w.isPowerOfTwo → len ≤ addend.length → len ≤ 2 * w → shift < w → IsLimbs addend →
      (∀ j, j < w → wrapped_offset_limb addend len shift w j < 2 * 2 ^ 32) ∧
        sumLimbs (wrapped_offset_limb addend len shift w) w % (B ^ w - 1)
          = val (addend.take len) * B ^ shift % (B ^ w - 1)

def cyclicValue (c : List Nat) (w : Nat) (o : Option Offset) : Nat :=
  (colsValue (c.take (2 * w)) + cyclicOffsetValue o) % (B ^ w - 1)

def ColumnReducer.ReducesCyclic : Prop := ∀ c w o, 1 ≤ w → w.isPowerOfTwo → Columns c (2 * w) →
  CyclicOffset o w → cyclicValue c w o < (B - 1) * B ^ (w - 1) →
    Fits (ColumnReducer.reduce_cyclic c (2 * w) o) w (cyclicValue c w o) ∧
      CarryChain.Latest (ColumnReducer.reduce_cyclic c (2 * w) o)

end Tabai.Impl.columns

axiom Tested.test_device_functions.test_wrapped_sums_match_model : Tabai.Impl.columns.WrappedSums
axiom Tested.test_components.test_cyclic_reducer_matches_model : Tabai.Impl.columns.ColumnReducer.ReducesCyclic

namespace Tabai.Impl.columns

theorem wrapped_limb_sum.spec : WrappedSums := Tested.test_device_functions.test_wrapped_sums_match_model
theorem wrapped_offset_limb.spec : WrappedSums := Tested.test_device_functions.test_wrapped_sums_match_model

theorem wrapped_limb_sum.bound (c : List Nat) (w j : Nat) (addend : List Nat) (len shift : Nat) (hw : 1 ≤ w)
    (hp : w.isPowerOfTwo) (hc : Columns c (2 * w)) (hlen : len ≤ addend.length) (h2 : len ≤ 2 * w)
    (hs : shift < w) (ha : IsLimbs addend) (hj : j < w) :
    wrapped_limb_sum c (2 * w) j + wrapped_offset_limb addend len shift w j < 7 * 2 ^ 32 := by
  have h1 := (wrapped_limb_sum.spec.1 c w hw hp hc).1 j hj
  have h2 := (wrapped_offset_limb.spec.2 addend len shift w hp hlen h2 hs ha).1 j hj
  omega

theorem cyclic_columns_to_limbs.wraps (s : Nat → Nat) (w : Nat) (hw : 1 ≤ w) (hs : ∀ j, j < w → s j ≤ B + 5)
    (hr : sumLimbs s w % (B ^ w - 1) < (B - 1) * B ^ (w - 1)) :
    (sumLimbs s w % B ^ w + Tabai.Cyclic.flag (sumLimbs s w) w) % B ^ w = sumLimbs s w % (B ^ w - 1) :=
  Tabai.Cyclic.wrap_spec _ _ hw (Tabai.Cyclic.sum_bound s w hw hs) hr

theorem cyclic_columns_to_limbs.limb_bound (u u' : Nat) (hu : u < 7 * 2 ^ 32) (hu' : u' < 7 * 2 ^ 32) :
    join_limb_sums u u' ≤ B + 5 := by
  rw [join_limb_sums.spec.2.2.2 u u' (by unfold W; omega) (by unfold W; omega), Tabai.Cyclic.B_eq]
  omega

theorem cyclic_columns_to_limbs.spec : ColumnReducer.ReducesCyclic :=
  Tested.test_components.test_cyclic_reducer_matches_model
theorem ColumnReducer.reduce_cyclic.spec : ColumnReducer.ReducesCyclic :=
  Tested.test_components.test_cyclic_reducer_matches_model
theorem ColumnReducer.«__init__».spec : ColumnReducer.Reduces ∧ ColumnReducer.ReducesCyclic :=
  ⟨Tested.test_components.test_column_reducer_matches_model, Tested.test_components.test_cyclic_reducer_matches_model⟩

end Tabai.Impl.columns
