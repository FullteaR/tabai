import Tabai.Host
import Tabai.Impl.carry
import Tabai.Impl.columns
import Tabai.Impl.ntt
import Tabai.Impl.multi_gpu

namespace Tabai.Impl.multiplication

opaque NTTMultiplier._transform_length : Nat → Option Nat

opaque Multiplier._is_schoolbook : Nat → Nat → Bool

opaque Multiplier._convolver_for : Option Nat → Nat → Nat → Option Nat

end Tabai.Impl.multiplication

axiom Tested.test_multiplication_model.test_transform_length_matches_model :
    ∀ n, 1 ≤ n → Tabai.Impl.multiplication.NTTMultiplier._transform_length n = Tabai.transformLength n

axiom Tested.test_multiplication_model.test_is_schoolbook_matches_model :
    ∀ la lb, Tabai.Impl.multiplication.Multiplier._is_schoolbook la lb = Tabai.isSchoolbook la lb

axiom Tested.test_multiplication_model.test_convolver_for_matches_model :
    ∀ minBits la lb,
      Tabai.Impl.multiplication.Multiplier._convolver_for minBits la lb = Tabai.convolverFor minBits la lb

namespace Tabai.Impl.multiplication

theorem NTTMultiplier._transform_length.spec (nLimbs n : Nat) (hn : 1 ≤ nLimbs)
    (h : NTTMultiplier._transform_length nLimbs = some n) :
    2 * nLimbs - 1 ≤ n ∧ n < 2 * (2 * nLimbs - 1) ∧ n.isPowerOfTwo ∧ n < 2 ^ 31 := by
  rw [Tested.test_multiplication_model.test_transform_length_matches_model nLimbs hn] at h
  exact transformLength_spec nLimbs n hn h

theorem Multiplier._is_schoolbook.spec (la lb : Nat) (h : Multiplier._is_schoolbook la lb = true) :
    min la lb ≤ 1664 := by
  rw [Tested.test_multiplication_model.test_is_schoolbook_matches_model] at h
  exact isSchoolbook_short la lb h

theorem Multiplier._convolver_for.spec (minBits : Option Nat) (la lb m : Nat)
    (h : Multiplier._convolver_for minBits la lb = some m) : minBits = some m ∧ m ≤ 32 * max la lb := by
  rw [Tested.test_multiplication_model.test_convolver_for_matches_model] at h
  exact convolverFor_spec minBits la lb m h

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication


end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

open Tabai.Impl.carry

opaque Multiplier.mul : List Nat → List Nat → Option Nat → Option Offset → List Nat
opaque Multiplier.by_fixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat
opaque SchoolbookMultiplier.mul : List Nat → List Nat → Nat → Option Offset → List Nat
opaque NTTMultiplier.mul : List Nat → List Nat → Nat → Option Offset → List Nat
opaque NTTMultiplier.by_fixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat

def Product (a b : List Nat) (n : Nat) (o : Option Offset) (r : List Nat) : Prop :=
  Fits r n (val a * val b + offsetValue (offsetArgs o a n) n) ∧ CarryChain.Latest r

def MulCorrect (mul : List Nat → List Nat → Nat → Option Offset → List Nat) : Prop :=
  ∀ a b n o, IsLimbs a → IsLimbs b → OffsetFits o n → Product a b n o (mul a b n o)

def MulFixedCorrect (byFixed : List Nat → Nat → Nat → List Nat → Option Offset → List Nat) : Prop :=
  ∀ b la n a o, IsLimbs a → IsLimbs b → OffsetFits o n → a.length ≤ la → Product a b n o (byFixed b la n a o)

def Multiplier.Multiplies : Prop :=
  MulCorrect (fun a b n o => Multiplier.mul a b (some n) o) ∧
    (∀ a b, IsLimbs a → IsLimbs b → Product a b (a.length + b.length) none (Multiplier.mul a b none none)) ∧
    MulFixedCorrect Multiplier.by_fixed

end Tabai.Impl.multiplication

open Tabai.Impl.multiplication in
axiom Tested.test_components.test_multiplier_matches_model : Multiplier.Multiplies
open Tabai.Impl.multiplication in
axiom Tested.test_components.test_schoolbook_matches_model : MulCorrect SchoolbookMultiplier.mul
open Tabai.Impl.multiplication in
axiom Tested.test_components.test_ntt_multiplier_matches_model :
    MulCorrect NTTMultiplier.mul ∧ MulFixedCorrect NTTMultiplier.by_fixed

namespace Tabai.Impl.multiplication

theorem Multiplier.«__init__».spec : Multiplier.Multiplies := Tested.test_components.test_multiplier_matches_model
theorem Multiplier.mul.spec : Multiplier.Multiplies := Tested.test_components.test_multiplier_matches_model
theorem Multiplier.by_fixed.spec : MulFixedCorrect Multiplier.by_fixed :=
  Tested.test_components.test_multiplier_matches_model.2.2
theorem SchoolbookMultiplier.mul.spec : MulCorrect SchoolbookMultiplier.mul :=
  Tested.test_components.test_schoolbook_matches_model
theorem NTTMultiplier.mul.spec : MulCorrect NTTMultiplier.mul :=
  Tested.test_components.test_ntt_multiplier_matches_model.1
theorem NTTMultiplier.by_fixed.spec : MulFixedCorrect NTTMultiplier.by_fixed :=
  Tested.test_components.test_ntt_multiplier_matches_model.2

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

theorem schoolbook_mul.spec : MulCorrect SchoolbookMultiplier.mul := Tested.test_components.test_schoolbook_matches_model
theorem SchoolbookMultiplier.«__init__».spec : MulCorrect SchoolbookMultiplier.mul :=
  Tested.test_components.test_schoolbook_matches_model
theorem NTTMultiplier.«__init__».spec : MulCorrect NTTMultiplier.mul ∧ MulFixedCorrect NTTMultiplier.by_fixed :=
  Tested.test_components.test_ntt_multiplier_matches_model

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

open Tabai.Impl.ntt Tabai.Impl.columns Tabai.Ntt Tabai.Goldilocks

opaque NTTMultiplier._transform : List Nat → Nat → List Nat
opaque NTTMultiplier._mul_transformed : List Nat → Option (List Nat) → Nat → Nat → Option Offset → List Nat

def NTTMultiplier.Transforms : Prop := ∀ b n, IsLimbs b → Size n → 2 * b.length ≤ n →
  NTTMultiplier._transform b n = Tabai.Ntt.forward n (rootOfUnity n) (loadAll [] (some b) n)

def NTTMultiplier.MulsTransformed : Prop := ∀ a b n k o, IsLimbs a → IsLimbs b → OffsetFits o k →
  (NTTMultiplier._transform_length (a.length + b.length) = some n →
    Product a b k o (NTTMultiplier._mul_transformed a
      (some (Tabai.Ntt.forward n (rootOfUnity n) (loadAll [] (some b) n))) n k o)) ∧
  (NTTMultiplier._transform_length (a.length + a.length) = some n →
    Product a a k o (NTTMultiplier._mul_transformed a none n k o))

def NTTMultiplier.Correct : Prop :=
  MulCorrect NTTMultiplier.mul ∧ MulFixedCorrect NTTMultiplier.by_fixed ∧ NTTMultiplier.Transforms ∧
    NTTMultiplier.MulsTransformed

end Tabai.Impl.multiplication

open Tabai.Impl.multiplication Tabai.Impl.ntt Tabai.Impl.columns in
axiom Tested.test_multiplication_model.test_ntt_multiplier_matches_model :
    ReferenceAgrees → NTT.Forwards → NTT.Multiplies → ColumnReducer.Reduces → NTTMultiplier.Correct

namespace Tabai.Impl.multiplication

open Tabai.Impl.ntt Tabai.Impl.columns

theorem NTTMultiplier._transform.spec (hf : NTT.Forwards) (hm : NTT.Multiplies) (hr : ColumnReducer.Reduces) :
    NTTMultiplier.Transforms :=
  (Tested.test_multiplication_model.test_ntt_multiplier_matches_model
    Tested.test_ntt_model.test_reference_matches_lean_model hf hm hr).2.2.1

theorem NTTMultiplier._mul_transformed.spec (hf : NTT.Forwards) (hm : NTT.Multiplies)
    (hr : ColumnReducer.Reduces) : NTTMultiplier.MulsTransformed :=
  (Tested.test_multiplication_model.test_ntt_multiplier_matches_model
    Tested.test_ntt_model.test_reference_matches_lean_model hf hm hr).2.2.2

theorem NTTMultiplier.mul.composed (hf : NTT.Forwards) (hm : NTT.Multiplies) (hr : ColumnReducer.Reduces) :
    MulCorrect NTTMultiplier.mul :=
  (Tested.test_multiplication_model.test_ntt_multiplier_matches_model
    Tested.test_ntt_model.test_reference_matches_lean_model hf hm hr).1

theorem NTTMultiplier.by_fixed.composed (hf : NTT.Forwards) (hm : NTT.Multiplies)
    (hr : ColumnReducer.Reduces) : MulFixedCorrect NTTMultiplier.by_fixed :=
  (Tested.test_multiplication_model.test_ntt_multiplier_matches_model
    Tested.test_ntt_model.test_reference_matches_lean_model hf hm hr).2.1

end Tabai.Impl.multiplication

namespace Tabai.Impl.multiplication

open Tabai.Impl.columns Tabai.Impl.multi_gpu Tabai.Poly Tabai.Ntt

opaque Multiplier.mul_sharded : Nat → List Nat → Option (List Nat) → Nat → Option Offset → List Nat

def Multiplier.ShardedComposes : Prop := ∀ ranks a b n o,
  Multiplier.mul_sharded ranks a b n o =
    ColumnReducer.reduce (_ShardedConvolver.convolve ranks a b) (_ShardedConvolver.convolve ranks a b).length n o

end Tabai.Impl.multiplication

axiom Tested.test_multiplication_model.test_mul_sharded_matches_model :
    Tabai.Impl.multiplication.Multiplier.ShardedComposes

namespace Tabai.Sharding

open Tabai.Poly Tabai.Ntt

theorem offsetValue_operand (o : Option Offset) (x y : List Nat) (n : Nat) :
    offsetValue (offsetArgs o x n) n = offsetValue (offsetArgs o y n) n := by
  cases o with
  | none => rw [offsetArgs_none, offsetArgs_none]
  | some o' => rfl

theorem product_of_chunks (ranks : Nat) (a b : List Nat) (ha : IsLimbs a) (hb : IsLimbs b) (n : Nat) (o : Option Offset)
    (ho : OffsetFits o n) (hr : Tabai.Impl.columns.ColumnReducer.Reduces)
    (hl : (Tabai.Layout.layout a.length b.length ranks).isSome) :
    Tabai.Impl.multiplication.Product a b n o (Tabai.Impl.columns.ColumnReducer.reduce (polyMul (chunks16 a) (chunks16 b))
      (polyMul (chunks16 a) (chunks16 b)).length n o) := by
  obtain ⟨⟨na, nb, nconv, n', size⟩, hlay⟩ := Option.isSome_iff_exists.mp hl
  obtain ⟨hna, hnb, -, -, -, -, -, hmin, -⟩ := Tabai.Layout.layout_spec _ _ _ _ _ _ _ _ hlay
  have hcols : Tabai.Impl.columns.Columns (polyMul (chunks16 a) (chunks16 b)) (polyMul (chunks16 a) (chunks16 b)).length := by
    refine ⟨Nat.le_refl _, fun x hx => ?_⟩
    have := chunk_product_bound a b ha hb x hx
    rw [← hna, ← hnb] at this
    have h2 : (65535 : Nat) * 65535 * min na nb = min na nb * 65535 ^ 2 := by rw [Nat.mul_comm, Nat.pow_two]
    unfold Tabai.Impl.columns.W
    omega
  obtain ⟨hfit, hlatest⟩ := hr _ _ n o hcols ho
  rw [List.take_length, chunk_product, offsetValue_operand o _ a] at hfit
  exact ⟨hfit, hlatest⟩

end Tabai.Sharding

namespace Tabai.Impl.multiplication

open Tabai.Impl.columns Tabai.Impl.multi_gpu Tabai.Poly Tabai.Ntt

theorem Multiplier.mul_sharded.spec (hc : _ShardedConvolver.Convolves) (hr : ColumnReducer.Reduces)
    (ranks : Nat) (a b : List Nat) (n : Nat) (o : Option Offset) (ha : IsLimbs a) (hb : IsLimbs b)
    (ho : OffsetFits o n) (hl : (Tabai.Layout.layout a.length b.length ranks).isSome) :
    Product a b n o (Multiplier.mul_sharded ranks a (some b) n o) := by
  rw [Tested.test_multiplication_model.test_mul_sharded_matches_model, (hc ranks a b ha hb).1 hl]
  exact Tabai.Sharding.product_of_chunks ranks a b ha hb n o ho hr hl

theorem Multiplier.mul_sharded.square (hc : _ShardedConvolver.Convolves) (hr : ColumnReducer.Reduces)
    (ranks : Nat) (a : List Nat) (n : Nat) (o : Option Offset) (ha : IsLimbs a) (ho : OffsetFits o n)
    (hl : (Tabai.Layout.layout a.length a.length ranks).isSome) :
    Product a a n o (Multiplier.mul_sharded ranks a none n o) := by
  rw [Tested.test_multiplication_model.test_mul_sharded_matches_model, (hc ranks a a ha ha).2 hl]
  exact Tabai.Sharding.product_of_chunks ranks a a ha ha n o ho hr hl

end Tabai.Impl.multiplication
