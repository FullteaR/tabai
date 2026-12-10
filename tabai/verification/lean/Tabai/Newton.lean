import Tabai.Limbs

namespace Tabai.Newton

def seedBits : Nat := 8192

def gen (bBits e : Nat) : Nat := (bBits + (e - bBits + 6) / 2 + 31) / 32 * 32

theorem gen_lt (bBits e : Nat) (h : seedBits < e - bBits) : gen bBits e < e := by
  unfold gen seedBits at *; omega

def exponents (bBits e : Nat) : List Nat :=
  if h : seedBits < e - bBits then exponents bBits (gen bBits e) ++ [e] else [e]
termination_by e
decreasing_by exact gen_lt bBits e h

def newton (seed : Nat → List Nat) (step : Nat → Nat → List Nat → List Nat) (bBits e : Nat) :
    List Nat :=
  if h : seedBits < e - bBits then step (gen bBits e) e (newton seed step bBits (gen bBits e))
  else seed e
termination_by e
decreasing_by exact gen_lt bBits e h

def Approximates (b p x : Nat) : Prop := 2 ^ p < x * b + 4 * b ∧ 2 * (x * b) + b ≤ 2 ^ (p + 1)

def SeedExponent (bBits e : Nat) : Prop := e % 32 = 0 ∧ bBits + 32 ≤ e ∧ e - bBits ≤ seedBits

def StepExponents (bBits e e' : Nat) : Prop := e' % 32 = 0 ∧ seedBits < e' - bBits ∧ e = gen bBits e'

theorem exponents_getLast (bBits e : Nat) : (exponents bBits e).getLast? = some e := by
  rw [exponents]; split <;> simp

theorem newton_spec (P : Nat → List Nat → Prop) (seed : Nat → List Nat)
    (step : Nat → Nat → List Nat → List Nat) (bBits : Nat)
    (hseed : ∀ e, SeedExponent bBits e → P e (seed e))
    (hstep : ∀ e e' y, StepExponents bBits e e' → P e y → P e' (step e e' y)) :
    ∀ e, e % 32 = 0 → bBits + 32 ≤ e → P e (newton seed step bBits e) := by
  intro e
  induction e using Nat.strongRecOn with
  | ind e ih =>
    intro h32 hlow
    rw [newton]
    split
    · next h =>
      have hg := gen_lt bBits e h
      apply hstep _ _ _ ⟨h32, h, rfl⟩
      apply ih _ hg
      · unfold gen; omega
      · unfold gen seedBits at *; omega
    · next h => exact hseed e ⟨h32, hlow, by omega⟩

end Tabai.Newton
