import Tabai.Basic
import Tabai.Limbs

opaque Tabai.Impl.carry.CarryChain.LaunchesFollowSpec : Prop

opaque Tabai.Impl.carry.LookBackCorrect : Prop

axiom Tested.test_carry_chain.test_carry_chain_launches_follow_spec :
    Tabai.Impl.carry.CarryChain.LaunchesFollowSpec

axiom Tested.test_carry_chain.test_carry_chain_spec_holds : Tabai.Impl.carry.LookBackCorrect

namespace Tabai.Impl.carry

theorem take_block.spec : Todo := trivial
theorem limb_index.spec : Todo := trivial
theorem carry_state.spec : Todo := trivial
theorem incoming_state.spec : Todo := trivial
theorem resolve_carries.spec : Todo := trivial

theorem CarryChain.«__init__».follows_spec : CarryChain.LaunchesFollowSpec :=
  Tested.test_carry_chain.test_carry_chain_launches_follow_spec
theorem CarryChain.launch.follows_spec : CarryChain.LaunchesFollowSpec :=
  Tested.test_carry_chain.test_carry_chain_launches_follow_spec
theorem take_block.look_back : LookBackCorrect :=
  Tested.test_carry_chain.test_carry_chain_spec_holds
theorem incoming_state.look_back : LookBackCorrect :=
  Tested.test_carry_chain.test_carry_chain_spec_holds
theorem resolve_carries.look_back : LookBackCorrect :=
  Tested.test_carry_chain.test_carry_chain_spec_holds

end Tabai.Impl.carry

namespace Tabai.Impl.carry

opaque CarryChain.Latest : List Nat → Prop
opaque CarryChain.trim : List Nat → List Nat × Bool
opaque CarryChain.last_nonzero : List Nat → Int
opaque CarryChain.borrowed : List Nat → Bool

def CarryChain.Trims : Prop := ∀ r, CarryChain.Latest r → IsLimbs r →
  CarryChain.trim r = (toLimbs (val r), decide (val r = 0)) ∧ CarryChain.last_nonzero r = lastNonzero r

end Tabai.Impl.carry

axiom Tested.test_components.test_chain_trim_matches_model : Tabai.Impl.carry.CarryChain.Trims

namespace Tabai.Impl.carry

theorem CarryChain.trim.spec : CarryChain.Trims := Tested.test_components.test_chain_trim_matches_model
theorem CarryChain.last_nonzero.spec : CarryChain.Trims :=
  Tested.test_components.test_chain_trim_matches_model
theorem CarryChain._latest_report.spec : CarryChain.Trims :=
  Tested.test_components.test_chain_trim_matches_model

end Tabai.Impl.carry
