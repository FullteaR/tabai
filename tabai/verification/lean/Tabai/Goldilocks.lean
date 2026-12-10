import Tabai.Basic

namespace Tabai.Goldilocks

def P : Nat := 2 ^ 64 - 2 ^ 32 + 1

def primitiveRoot : Nat := 7

def rootOfUnity (n : Nat) : Nat := powMod primitiveRoot ((P - 1) / n) P

def rootOfUnityInv (n : Nat) : Nat := powMod (rootOfUnity n) (P - 2) P

theorem rootOfUnity_order :
    ∀ k < 32, let n := 2 ^ (k + 1)
      powMod (rootOfUnity n) n P = 1 ∧ powMod (rootOfUnity n) (n / 2) P = P - 1 ∧
      rootOfUnityInv n * rootOfUnity n % P = 1 := by
  decide +kernel

end Tabai.Goldilocks
