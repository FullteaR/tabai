import Tabai.Newton
import Tabai.Impl.addition
import Tabai.Impl.limbs
import Tabai.Impl.multiplication
import Tabai.Impl.utils

namespace Tabai.Impl.division


end Tabai.Impl.division

namespace Tabai.Impl.division

open Tabai.Newton Tabai.Impl.carry Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication

opaque NewtonReciprocal._exponents : Nat → Nat → List Nat
opaque NewtonReciprocal._seed : List Nat → Nat → Nat → List Nat
opaque NewtonReciprocal._step : List Nat → Nat → List Nat → Nat → Nat → List Nat
opaque NewtonReciprocal.compute : List Nat → Nat → Nat → List Nat
opaque Divider.divmod : List Nat → List Nat → Option (List Nat × List Nat)
opaque Divider._divmod_newton : List Nat → List Nat → Nat → Nat → List Nat × List Nat
opaque Divider._blocks : Nat → Nat → Nat
opaque FixedDivisor.divmod : List Nat → List Nat → Nat → List Nat → List Nat × List Nat
opaque NewtonReciprocal._difference : List Nat → Nat → List Nat → Nat → Nat → List Nat

def Divisor (b : List Nat) : Prop := b = toLimbs (val b) ∧ 0 < val b

def Approximation (b : List Nat) (p : Nat) (x : List Nat) : Prop :=
  IsLimbs x ∧ Approximates (val b) p (val x)

def NewtonReciprocal.Seeds : Prop := ∀ b e, Divisor b → SeedExponent (bitLength (val b)) e →
  Approximation b e (NewtonReciprocal._seed b (bitLength (val b)) e)

def NewtonReciprocal.Steps : Prop := ∀ b y e e', Divisor b → StepExponents (bitLength (val b)) e e' →
  Approximation b e y →
    Approximation b e' (NewtonReciprocal._step (utils.complement b (b.length + 1)) (bitLength (val b)) y e e')

def NewtonReciprocal.Iterates : Prop := ∀ b p, Divisor b → p % 32 = 0 → bitLength (val b) + 32 ≤ p →
  NewtonReciprocal.compute b (bitLength (val b)) p =
    newton (fun e => NewtonReciprocal._seed b (bitLength (val b)) e)
      (fun e e' y => NewtonReciprocal._step (utils.complement b (b.length + 1)) (bitLength (val b)) y e e')
      (bitLength (val b)) p

def NewtonReciprocal.Reciprocates : Prop := ∀ b p, Divisor b → p % 32 = 0 → bitLength (val b) + 32 ≤ p →
  Approximation b p (NewtonReciprocal.compute b (bitLength (val b)) p)

def Divider.Divides : Prop := ∀ x y, Divider.divmod (toLimbs x) (toLimbs y) =
  if y = 0 then none else some (toLimbs (x / y), toLimbs (x % y))

def Divider.NewtonDivides : Prop := ∀ x y k, 0 < y → bitLength y < bitLength x → 1280 < (toLimbs x).length →
  1 ≤ k → Divider._divmod_newton (toLimbs x) (toLimbs y) (bitLength y) k = (toLimbs (x / y), toLimbs (x % y))

def Divider.Blocks : Prop := ∀ na nb, nb ≤ na → 1 ≤ Divider._blocks na nb

def FixedDivisor.Divides : Prop := ∀ b x p c, Divisor b → Approximation b (32 * p) x → IsLimbs c →
  b.length ≤ c.length → c.length < p →
    FixedDivisor.divmod b x p c = (toLimbs (val c / val b), toLimbs (val c % val b))

def NewtonReciprocal.Differences : Prop := ∀ b bt y e w, IsLimbs b → IsLimbs y → val b < 2 ^ bt →
  b.length ≤ w → w ≤ b.length + 1 → bt + 3 ≤ 32 * w → 32 * w ≤ bt + 34 → 32 * w ≤ e → val b * val y < 2 ^ e →
    2 ^ e < val b * val y + 2 ^ (bt + 3) →
      Fits (NewtonReciprocal._difference (utils.complement b (b.length + 1)) bt y e w) w (2 ^ e - val b * val y)

def Divider.Parts : Prop := Adder.Adds ∧ Adder.TrimmedResults ∧ CarryChain.Trims ∧ Trimmer.Trims ∧
  Comparator.Compares ∧ Multiplier.Multiplication ∧ NewtonReciprocal.Reciprocates

end Tabai.Impl.division

open Tabai.Impl.division Tabai.Impl.multiplication Tabai.Impl.addition Tabai.Impl.carry Tabai.Impl.limbs

axiom Tested.test_division_model.test_exponents_matches_model :
    ∀ bBits p, NewtonReciprocal._exponents bBits p = Tabai.Newton.exponents bBits p
axiom Tested.test_division_model.test_seed_approximates : NewtonReciprocal.Seeds
axiom Tested.test_division_model.test_step_approximates : Multiplier.Multiplication → NewtonReciprocal.Steps
axiom Tested.test_division_model.test_difference_matches_model :
    Multiplier.Multiplication → NewtonReciprocal.Differences
axiom Tested.test_division_model.test_fixed_divisor_matches_model :
    Adder.Adds → Adder.TrimmedResults → CarryChain.Trims → Trimmer.Trims → Comparator.Compares →
      Multiplier.Multiplication → FixedDivisor.Divides
axiom Tested.test_division_model.test_blocks_in_range : Divider.Blocks
axiom Tested.test_division_model.test_compute_iterates : NewtonReciprocal.Iterates
axiom Tested.test_division_model.test_divmod_matches_model :
    Divider.Parts → Divider.Divides ∧ Divider.NewtonDivides

namespace Tabai.Impl.division

open Tabai.Newton Tabai.Impl.carry Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication

theorem NewtonReciprocal._exponents.spec (bBits p : Nat) :
    NewtonReciprocal._exponents bBits p = exponents bBits p ∧
      (NewtonReciprocal._exponents bBits p).getLast? = some p := by
  rw [Tested.test_division_model.test_exponents_matches_model]
  exact ⟨rfl, exponents_getLast bBits p⟩

theorem NewtonReciprocal._seed.spec : NewtonReciprocal.Seeds := Tested.test_division_model.test_seed_approximates

theorem NewtonReciprocal._step.spec (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    NewtonReciprocal.Steps :=
  Tested.test_division_model.test_step_approximates (Multiplier.cyclic_width.multiplication hm hc)

theorem NewtonReciprocal._difference.spec (hm : Multiplier.Multiplies) (hc : Multiplier.MultipliesCyclic) :
    NewtonReciprocal.Differences :=
  Tested.test_division_model.test_difference_matches_model (Multiplier.cyclic_width.multiplication hm hc)

theorem NewtonReciprocal.compute.spec (hm : Multiplier.Multiplies) (hmc : Multiplier.MultipliesCyclic) :
    NewtonReciprocal.Reciprocates := by
  intro b p hb h32 hlow
  rw [Tested.test_division_model.test_compute_iterates b p hb h32 hlow]
  exact newton_spec (fun e y => Approximation b e y) _ _ _
    (fun e he => NewtonReciprocal._seed.spec b e hb he)
    (fun e e' y he hy => NewtonReciprocal._step.spec hm hmc b y e e' hb he hy) p h32 hlow

theorem NewtonReciprocal.«__init__».spec (hm : Multiplier.Multiplies) (hmc : Multiplier.MultipliesCyclic) :
    NewtonReciprocal.Reciprocates :=
  NewtonReciprocal.compute.spec hm hmc

theorem FixedDivisor.divmod.spec (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) : FixedDivisor.Divides :=
  Tested.test_division_model.test_fixed_divisor_matches_model hadd ha hc ht hcmp
    (Multiplier.cyclic_width.multiplication hm hmc)

theorem FixedDivisor.«__init__».spec (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) : FixedDivisor.Divides :=
  FixedDivisor.divmod.spec hadd ha hc ht hcmp hm hmc

theorem Divider._blocks.spec : Divider.Blocks := Tested.test_division_model.test_blocks_in_range

theorem Divider.divmod.spec (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) :
    Divider.Divides :=
  (Tested.test_division_model.test_divmod_matches_model
    ⟨hadd, ha, hc, ht, hcmp, Multiplier.cyclic_width.multiplication hm hmc, NewtonReciprocal.compute.spec hm hmc⟩).1

theorem Divider.divmod.identity (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) (x y : Nat) (hy : 0 < y) :
    ∃ q r, Divider.divmod (toLimbs x) (toLimbs y) = some (q, r) ∧ val q * y + val r = x ∧ val r < y := by
  refine ⟨toLimbs (x / y), toLimbs (x % y), ?_, ?_, ?_⟩
  · rw [Divider.divmod.spec hadd ha hc ht hcmp hm hmc]; simp [Nat.pos_iff_ne_zero.mp hy]
  · rw [val_toLimbs, val_toLimbs, Nat.mul_comm]; exact Nat.div_add_mod x y
  · rw [val_toLimbs]; exact Nat.mod_lt x hy

theorem Divider._divmod_newton.spec (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) :
    Divider.NewtonDivides :=
  (Tested.test_division_model.test_divmod_matches_model
    ⟨hadd, ha, hc, ht, hcmp, Multiplier.cyclic_width.multiplication hm hmc, NewtonReciprocal.compute.spec hm hmc⟩).2

theorem Divider.«__init__».spec (hadd : Adder.Adds) (ha : Adder.TrimmedResults) (hc : CarryChain.Trims)
    (ht : Trimmer.Trims) (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies)
    (hmc : Multiplier.MultipliesCyclic) :
    Divider.Divides :=
  Divider.divmod.spec hadd ha hc ht hcmp hm hmc

end Tabai.Impl.division
