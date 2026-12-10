import Tabai.Goldilocks

namespace Tabai.Impl.Goldilocks
open Tabai.Goldilocks

opaque P : Nat

opaque rootOfUnity : Nat → Bool → Nat

opaque mulmod : Nat → Nat → Nat

end Tabai.Impl.Goldilocks

open Tabai.Goldilocks in
axiom Tested.test_models.test_field_matches_model : Tabai.Impl.Goldilocks.P = P

open Tabai.Goldilocks in
axiom Tested.test_models.test_root_of_unity_matches_model :
    ∀ k < 32, Tabai.Impl.Goldilocks.rootOfUnity (2 ^ (k + 1)) false = rootOfUnity (2 ^ (k + 1)) ∧
      Tabai.Impl.Goldilocks.rootOfUnity (2 ^ (k + 1)) true = rootOfUnityInv (2 ^ (k + 1))

open Tabai.Goldilocks in
axiom Tested.test_ntt.test_gl_mulmod_kernel :
    ∀ a b, a < P → b < P → Tabai.Impl.Goldilocks.mulmod a b = a * b % P

namespace Tabai.Impl.Goldilocks

theorem rootOfUnity_order (k : Nat) (hk : k < 32) :
    let n := 2 ^ (k + 1)
    rootOfUnity n false ^ n % P = 1 ∧ rootOfUnity n false ^ (n / 2) % P = P - 1 ∧
      rootOfUnity n true * rootOfUnity n false % P = 1 := by
  obtain ⟨hw, hinv⟩ := Tested.test_models.test_root_of_unity_matches_model k hk
  obtain ⟨h1, h2, h3⟩ := Tabai.Goldilocks.rootOfUnity_order k hk
  simp only [hw, hinv, Tested.test_models.test_field_matches_model, ← powMod_spec]
  exact ⟨h1, h2, h3⟩

theorem mulmod_comm (a b : Nat) (ha : a < P) (hb : b < P) : mulmod a b = mulmod b a := by
  rw [Tested.test_models.test_field_matches_model] at ha hb
  rw [Tested.test_ntt.test_gl_mulmod_kernel a b ha hb,
      Tested.test_ntt.test_gl_mulmod_kernel b a hb ha, Nat.mul_comm]

end Tabai.Impl.Goldilocks
