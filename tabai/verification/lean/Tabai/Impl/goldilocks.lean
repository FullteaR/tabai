import Tabai.GoldilocksOps

namespace Tabai.Impl.goldilocks

opaque P : Nat

opaque root_of_unity : Nat → Bool → Nat

end Tabai.Impl.goldilocks

open Tabai.Goldilocks in
axiom Tested.test_goldilocks_model.test_field_matches_model : Tabai.Impl.goldilocks.P = P

open Tabai.Goldilocks in
axiom Tested.test_goldilocks_model.test_root_of_unity_matches_model :
    ∀ k < 32, Tabai.Impl.goldilocks.root_of_unity (2 ^ (k + 1)) false = rootOfUnity (2 ^ (k + 1)) ∧
      Tabai.Impl.goldilocks.root_of_unity (2 ^ (k + 1)) true = rootOfUnityInv (2 ^ (k + 1))

namespace Tabai.Impl.goldilocks

theorem root_of_unity.order (k : Nat) (hk : k < 32) :
    let n := 2 ^ (k + 1)
    root_of_unity n false ^ n % P = 1 ∧ root_of_unity n false ^ (n / 2) % P = P - 1 ∧
      root_of_unity n true * root_of_unity n false % P = 1 := by
  obtain ⟨hw, hinv⟩ := Tested.test_goldilocks_model.test_root_of_unity_matches_model k hk
  obtain ⟨h1, h2, h3⟩ := Tabai.Goldilocks.rootOfUnity_order k hk
  simp only [hw, hinv, Tested.test_goldilocks_model.test_field_matches_model, ← powMod_spec]
  exact ⟨h1, h2, h3⟩

end Tabai.Impl.goldilocks

namespace Tabai.Impl.goldilocks


end Tabai.Impl.goldilocks

namespace Tabai.Impl.goldilocks

open Tabai.Goldilocks (W glReduce128 glMulmod glAddmod glSubmod)

opaque gl_reduce128 : Nat → Nat → Nat
opaque gl_mulmod : Nat → Nat → Nat
opaque gl_addmod : Nat → Nat → Nat
opaque gl_submod : Nat → Nat → Nat

def DeviceOps : Prop :=
  (∀ hi lo, hi < W → lo < W → gl_reduce128 hi lo = glReduce128 hi lo) ∧
    (∀ a b, a < W → b < W → gl_mulmod a b = glMulmod a b) ∧
    (∀ a b, a < Tabai.Goldilocks.P → b < Tabai.Goldilocks.P → gl_addmod a b = glAddmod a b) ∧
    (∀ a b, a < Tabai.Goldilocks.P → b < Tabai.Goldilocks.P → gl_submod a b = glSubmod a b)

end Tabai.Impl.goldilocks

axiom Tested.test_device_functions.test_goldilocks_matches_model : Tabai.Impl.goldilocks.DeviceOps

namespace Tabai.Impl.goldilocks

open Tabai.Goldilocks (W glReduce128_spec glMulmod_spec glAddmod_spec glSubmod_spec)

theorem gl_reduce128.spec (hi lo : Nat) (hhi : hi < W) (hlo : lo < W) :
    gl_reduce128 hi lo = (hi * W + lo) % Tabai.Goldilocks.P := by
  rw [Tested.test_device_functions.test_goldilocks_matches_model.1 hi lo hhi hlo]
  exact glReduce128_spec hi lo hhi hlo

theorem gl_mulmod.spec (a b : Nat) (ha : a < W) (hb : b < W) :
    gl_mulmod a b = a * b % Tabai.Goldilocks.P := by
  rw [Tested.test_device_functions.test_goldilocks_matches_model.2.1 a b ha hb]
  exact glMulmod_spec a b ha hb

theorem gl_addmod.spec (a b : Nat) (ha : a < Tabai.Goldilocks.P) (hb : b < Tabai.Goldilocks.P) :
    gl_addmod a b = (a + b) % Tabai.Goldilocks.P := by
  rw [Tested.test_device_functions.test_goldilocks_matches_model.2.2.1 a b ha hb]
  exact glAddmod_spec a b ha hb

theorem gl_submod.spec (a b : Nat) (ha : a < Tabai.Goldilocks.P) (hb : b < Tabai.Goldilocks.P) :
    gl_submod a b = (a + Tabai.Goldilocks.P - b) % Tabai.Goldilocks.P := by
  rw [Tested.test_device_functions.test_goldilocks_matches_model.2.2.2 a b ha hb]
  exact glSubmod_spec a b ha hb

end Tabai.Impl.goldilocks
