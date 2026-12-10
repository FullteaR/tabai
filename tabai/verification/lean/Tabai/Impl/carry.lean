import Tabai.Basic
import Tabai.Limbs
import Tabai.Carry

opaque Tabai.Impl.carry.CarryChain.LaunchesFollowSpec : Prop

opaque Tabai.Impl.carry.LookBackCorrect : Prop

axiom Tested.test_carry_chain.test_carry_chain_launches_follow_spec :
    Tabai.Impl.carry.CarryChain.LaunchesFollowSpec

axiom Tested.test_carry_chain.test_carry_chain_spec_holds : Tabai.Impl.carry.LookBackCorrect

namespace Tabai.Impl.carry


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

namespace Tabai.Impl.carry

open Tabai.Carry

opaque CarryReferenceAgrees : Prop

opaque carry_state : Nat → Nat
opaque limb_index : Nat → Nat → Nat → Int
opaque take_block : Nat → List Nat × Nat
opaque incoming_state : List Nat → List Nat × List Nat
opaque resolve_carries : Bool → Nat → List Nat → List Nat → List Nat × Bool

def States (l : List Nat) : Prop := ∀ s ∈ l, s ≤ 2

def StatesAndIndices : Prop :=
  (∀ s, s < 2 ^ 64 → carry_state s = carryState s) ∧
    ∀ b o t, o < Tabai.Carry.block → t < Tabai.Carry.block → limb_index b o t = limbIndex b o t

def TakesBlocks : Prop := ∀ g, 1 ≤ g → (take_block g).1.Perm (List.range g) ∧ (take_block g).2 = 0

def LooksBack : Prop := ∀ own, States own → own ≠ [] →
  incoming_state own = ((List.range own.length).map (incoming own), (List.range own.length).map (published own))

def Resolves : Prop := ∀ isSub overlap limbs states, overlap < Tabai.Carry.block → limbs.length = states.length →
  limbs ≠ [] → IsLimbs limbs → States states →
    resolve_carries isSub overlap limbs states = (chainResult isSub limbs states, carryOut states)

end Tabai.Impl.carry

open Tabai.Impl.carry

axiom Tested.test_carry_model.test_reference_matches_lean_model : CarryReferenceAgrees
axiom Tested.test_carry_kernels.test_carry_state_and_limb_index_match_model : CarryReferenceAgrees → StatesAndIndices
axiom Tested.test_carry_kernels.test_take_block_matches_model : TakesBlocks
axiom Tested.test_carry_kernels.test_look_back_matches_model : CarryReferenceAgrees → LooksBack
axiom Tested.test_carry_kernels.test_resolve_carries_matches_model : CarryReferenceAgrees → Resolves

namespace Tabai.Impl.carry

open Tabai.Carry

theorem carry_state.spec : StatesAndIndices :=
  Tested.test_carry_kernels.test_carry_state_and_limb_index_match_model
    Tested.test_carry_model.test_reference_matches_lean_model

theorem carry_state.bound (s : Nat) (hs : s < 2 ^ 64) : carry_state s ≤ 2 := by
  rw [carry_state.spec.1 s hs]; unfold carryState; split <;> (try split) <;> omega

theorem limb_index.spec : StatesAndIndices := carry_state.spec

theorem limb_index.owner (i overlap : Nat) (ho : overlap < Tabai.Carry.block) :
    limb_index (i / (Tabai.Carry.block - overlap)) overlap (i % (Tabai.Carry.block - overlap) + overlap) = i := by
  have : i % (Tabai.Carry.block - overlap) < Tabai.Carry.block - overlap := Nat.mod_lt _ (by omega)
  rw [limb_index.spec.2 _ _ _ ho (by omega)]
  exact limbIndex_owner i overlap

theorem limb_index.unique (b b' overlap t t' : Nat) (ho : overlap < Tabai.Carry.block) (ht : overlap ≤ t)
    (ht2 : t < Tabai.Carry.block) (ht' : overlap ≤ t') (ht2' : t' < Tabai.Carry.block)
    (h : limb_index b overlap t = limb_index b' overlap t') : b = b' ∧ t = t' := by
  rw [limb_index.spec.2 _ _ _ ho ht2, limb_index.spec.2 _ _ _ ho ht2'] at h
  exact limbIndex_injective b b' overlap t t' ho ht ht2 ht' ht2' h

theorem limb_index.covers (i n overlap : Nat) (ho : overlap < Tabai.Carry.block) (hi : i < n) :
    i / (Tabai.Carry.block - overlap) < (n + (Tabai.Carry.block - overlap) - 1) / (Tabai.Carry.block - overlap) :=
  limbIndex_covers i n overlap ho hi

theorem take_block.spec : TakesBlocks := Tested.test_carry_kernels.test_take_block_matches_model

theorem incoming_state.spec : LooksBack :=
  Tested.test_carry_kernels.test_look_back_matches_model Tested.test_carry_model.test_reference_matches_lean_model

theorem incoming_state.inclusive (own : List Nat) (h : States own) (hne : own ≠ []) (b : Nat) (hb : b < own.length) :
    (incoming_state own).2.getD b 0 = resolved (fold 1 (own.take (b + 1))) := by
  rw [incoming_state.spec own h hne]
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hb, Option.map_some,
    Option.getD_some]
  exact published_eq own b hb h

theorem resolve_carries.spec : Resolves :=
  Tested.test_carry_kernels.test_resolve_carries_matches_model Tested.test_carry_model.test_reference_matches_lean_model

theorem resolve_carries.adds (overlap : Nat) (s : List Nat) (ho : overlap < Tabai.Carry.block) (hne : s ≠ [])
    (hs : ∀ x ∈ s, x ≤ 2 * (B - 1)) :
    let r := resolve_carries false overlap (s.map (· % B)) (s.map carryState)
    val r.1 + (if r.2 then B ^ s.length else 0) = val s := by
  have hl : IsLimbs (s.map (· % B)) := by
    intro d hd; simp only [List.mem_map] at hd; obtain ⟨x, _, rfl⟩ := hd; exact Nat.mod_lt _ (by decide)
  have hst : States (s.map carryState) := by
    intro d hd; simp only [List.mem_map] at hd; obtain ⟨x, _, rfl⟩ := hd
    unfold carryState; split <;> (try split) <;> omega
  rw [resolve_carries.spec false overlap _ _ ho (by simp) (by simpa using hne) hl hst]
  exact chain_add s hs

theorem resolve_carries.subtracts (overlap : Nat) (a b : List Nat) (ho : overlap < Tabai.Carry.block)
    (hlen : a.length = b.length) (hne : a ≠ []) (ha : IsLimbs a) (hb : IsLimbs b) :
    let r := resolve_carries true overlap (List.zipWith (fun x y => (x + B - y) % B) a b) (List.zipWith subState a b)
    val r.1 + val b = val a + (if r.2 then B ^ a.length else 0) := by
  have hl : IsLimbs (List.zipWith (fun x y => (x + B - y) % B) a b) := by
    intro d hd; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    simp only [List.getElem_zipWith]; exact Nat.mod_lt _ (by decide)
  have hst : States (List.zipWith subState a b) := by
    intro d hd; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    simp only [List.getElem_zipWith]; unfold subState; split <;> (try split) <;> omega
  have hne' : List.zipWith (fun x y => (x + B - y) % B) a b ≠ [] := by
    cases a with
    | nil => exact absurd rfl hne
    | cons x xs => cases b with
      | nil => simp at hlen
      | cons y ys => simp
  rw [resolve_carries.spec true overlap _ _ ho (by simp [hlen]) hne' hl hst]
  exact chain_sub a b hlen ha hb

end Tabai.Impl.carry
