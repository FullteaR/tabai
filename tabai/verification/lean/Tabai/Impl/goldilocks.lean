import Tabai.Goldilocks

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

theorem gl_reduce128.spec : Todo := trivial
theorem gl_mulmod.spec : Todo := trivial
theorem gl_addmod.spec : Todo := trivial
theorem gl_submod.spec : Todo := trivial

end Tabai.Impl.goldilocks
