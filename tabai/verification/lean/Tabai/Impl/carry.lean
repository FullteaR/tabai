import Tabai.Basic

opaque Tabai.Impl.carry.CarryChain.LaunchesFollowSpec : Prop

opaque Tabai.Impl.carry.LookBackCorrect : Prop

axiom Tested.test_carry_chain.test_carry_chain_launches_follow_spec :
    Tabai.Impl.carry.CarryChain.LaunchesFollowSpec

axiom Tested.test_carry_chain.test_carry_chain_spec_holds : Tabai.Impl.carry.LookBackCorrect

namespace Tabai.Impl.carry

theorem CarryChain.«__init__».spec : Todo := trivial
theorem CarryChain.launch.spec : Todo := trivial
theorem CarryChain._latest_report.spec : Todo := trivial
theorem CarryChain.borrowed.spec : Todo := trivial
theorem CarryChain.last_nonzero.spec : Todo := trivial
theorem CarryChain.trim.spec : Todo := trivial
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
