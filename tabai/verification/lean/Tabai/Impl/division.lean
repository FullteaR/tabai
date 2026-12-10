import Tabai.Newton
import Tabai.Impl.addition
import Tabai.Impl.limbs
import Tabai.Impl.multiplication

namespace Tabai.Impl.division


end Tabai.Impl.division

namespace Tabai.Impl.division

open Tabai.Newton Tabai.Impl.carry Tabai.Impl.addition Tabai.Impl.limbs Tabai.Impl.multiplication

opaque NewtonReciprocal._exponents : Nat → Nat → List Nat
opaque NewtonReciprocal._seed : List Nat → Nat → Nat → List Nat
opaque NewtonReciprocal._step : List Nat → Nat → List Nat → Nat → Nat → List Nat
opaque NewtonReciprocal.compute : List Nat → Nat → Nat → List Nat
opaque Divider.divmod : List Nat → List Nat → Option (List Nat × List Nat)
opaque Divider._divmod_newton : List Nat → List Nat → Nat → List Nat × List Nat

def complement (b : List Nat) : List Nat := b.map (fun d => B - 1 - d) ++ [B - 1]

def Divisor (b : List Nat) : Prop := b = toLimbs (val b) ∧ 0 < val b

def Approximation (b : List Nat) (p : Nat) (x : List Nat) : Prop :=
  IsLimbs x ∧ Approximates (val b) p (val x)

def NewtonReciprocal.Seeds : Prop := ∀ b e, Divisor b → SeedExponent (bitLength (val b)) e →
  Approximation b e (NewtonReciprocal._seed b (bitLength (val b)) e)

def NewtonReciprocal.Steps : Prop := ∀ b y e e', Divisor b → StepExponents (bitLength (val b)) e e' →
  Approximation b e y →
    Approximation b e' (NewtonReciprocal._step (complement b) (bitLength (val b)) y e e')

def NewtonReciprocal.Iterates : Prop := ∀ b p, Divisor b → p % 32 = 0 → bitLength (val b) + 32 ≤ p →
  NewtonReciprocal.compute b (bitLength (val b)) p =
    newton (fun e => NewtonReciprocal._seed b (bitLength (val b)) e)
      (fun e e' y => NewtonReciprocal._step (complement b) (bitLength (val b)) y e e') (bitLength (val b)) p

def NewtonReciprocal.Reciprocates : Prop := ∀ b p, Divisor b → p % 32 = 0 → bitLength (val b) + 32 ≤ p →
  Approximation b p (NewtonReciprocal.compute b (bitLength (val b)) p)

def Divider.Divides : Prop := ∀ x y, Divider.divmod (toLimbs x) (toLimbs y) =
  if y = 0 then none else some (toLimbs (x / y), toLimbs (x % y))

def Divider.NewtonDivides : Prop := ∀ x y, 0 < y → bitLength y < bitLength x → 1280 < (toLimbs x).length →
  Divider._divmod_newton (toLimbs x) (toLimbs y) (bitLength y) = (toLimbs (x / y), toLimbs (x % y))

def Divider.Parts : Prop := Adder.TrimmedResults ∧ CarryChain.Trims ∧ Trimmer.Trims ∧ Comparator.Compares ∧
  Multiplier.Multiplies ∧ NewtonReciprocal.Reciprocates

end Tabai.Impl.division

open Tabai.Impl.division Tabai.Impl.multiplication

axiom Tested.test_division_model.test_exponents_matches_model :
    ∀ bBits p, NewtonReciprocal._exponents bBits p = Tabai.Newton.exponents bBits p
axiom Tested.test_division_model.test_seed_approximates : NewtonReciprocal.Seeds
axiom Tested.test_division_model.test_step_approximates : Multiplier.Multiplies → NewtonReciprocal.Steps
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

theorem NewtonReciprocal._step.spec (h : Multiplier.Multiplies) : NewtonReciprocal.Steps :=
  Tested.test_division_model.test_step_approximates h

theorem NewtonReciprocal.compute.spec (h : Multiplier.Multiplies) : NewtonReciprocal.Reciprocates := by
  intro b p hb h32 hlow
  rw [Tested.test_division_model.test_compute_iterates b p hb h32 hlow]
  exact newton_spec (fun e y => Approximation b e y) _ _ _
    (fun e he => NewtonReciprocal._seed.spec b e hb he)
    (fun e e' y he hy => NewtonReciprocal._step.spec h b y e e' hb he hy) p h32 hlow

theorem NewtonReciprocal.«__init__».spec (h : Multiplier.Multiplies) : NewtonReciprocal.Reciprocates :=
  NewtonReciprocal.compute.spec h

theorem Divider.divmod.spec (ha : Adder.TrimmedResults) (hc : CarryChain.Trims) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) : Divider.Divides :=
  (Tested.test_division_model.test_divmod_matches_model
    ⟨ha, hc, ht, hcmp, hm, NewtonReciprocal.compute.spec hm⟩).1

theorem Divider.divmod.identity (ha : Adder.TrimmedResults) (hc : CarryChain.Trims) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) (x y : Nat) (hy : 0 < y) :
    ∃ q r, Divider.divmod (toLimbs x) (toLimbs y) = some (q, r) ∧ val q * y + val r = x ∧ val r < y := by
  refine ⟨toLimbs (x / y), toLimbs (x % y), ?_, ?_, ?_⟩
  · rw [Divider.divmod.spec ha hc ht hcmp hm]; simp [Nat.pos_iff_ne_zero.mp hy]
  · rw [val_toLimbs, val_toLimbs, Nat.mul_comm]; exact Nat.div_add_mod x y
  · rw [val_toLimbs]; exact Nat.mod_lt x hy

theorem Divider._divmod_newton.spec (ha : Adder.TrimmedResults) (hc : CarryChain.Trims) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) : Divider.NewtonDivides :=
  (Tested.test_division_model.test_divmod_matches_model
    ⟨ha, hc, ht, hcmp, hm, NewtonReciprocal.compute.spec hm⟩).2

theorem Divider.«__init__».spec (ha : Adder.TrimmedResults) (hc : CarryChain.Trims) (ht : Trimmer.Trims)
    (hcmp : Comparator.Compares) (hm : Multiplier.Multiplies) : Divider.Divides :=
  Divider.divmod.spec ha hc ht hcmp hm

end Tabai.Impl.division
