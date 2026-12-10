import Tabai.Basic

opaque Tabai.Impl.transfer.DeviceCopier.NoRace : Prop

namespace Tabai.Impl.transfer

inductive Route where
  | skip
  | «local»
  | peer
  | host
  deriving DecidableEq

structure DeviceArray where
  device : Nat
  dtype : String
  itemsize : Nat
  data : List Nat

structure Counts where
  peer : Nat
  host : Nat
  «local» : Nat
  deriving DecidableEq, Inhabited

def Counts.of : Route → Counts
  | .skip => ⟨0, 0, 0⟩
  | .local => ⟨0, 0, 1⟩
  | .peer => ⟨1, 0, 0⟩
  | .host => ⟨0, 1, 0⟩

def chunkBytes : Nat := 2 * 1024 * 1024

def nbytes (a : DeviceArray) : Nat := a.data.length * a.itemsize

def Compatible (dst src : DeviceArray) : Prop := dst.dtype = src.dtype ∧ nbytes dst = nbytes src

instance (dst src : DeviceArray) : Decidable (Compatible dst src) := inferInstanceAs (Decidable (_ ∧ _))

def route (forceHost peer : Bool) (dst src : DeviceArray) : Route :=
  if src.data = [] then .skip
  else if forceHost then .host
  else if src.device = dst.device then .local
  else if peer then .peer
  else .host

def downloads (src : DeviceArray) : Nat := if nbytes src > chunkBytes then (nbytes src + chunkBytes - 1) / chunkBytes else 1

opaque DeviceCopier.«__init__» : String → Bool × Counts
opaque DeviceCopier.copy : String → Bool → DeviceArray → DeviceArray → Option (List Nat × Counts)
opaque DeviceCopier._copy_direct : Bool → DeviceArray → DeviceArray → Option (List Nat × Counts)
opaque DeviceCopier._copy_staged : DeviceArray → DeviceArray → List Nat × Counts × Nat
opaque DeviceCopier._copy_chunks : DeviceArray → DeviceArray → List Nat × Nat
opaque DeviceCopier._staging_buffer : Option Nat → DeviceArray → Nat × Nat
opaque DeviceCopier.synchronize : List Nat → List Nat
opaque DeviceCopier.close : Nat × Nat × Nat → Nat × Nat × Nat

def DeviceCopier.Initializes : Prop := ∀ transfer, DeviceCopier.«__init__» transfer = (decide (transfer = "host"), ⟨0, 0, 0⟩)

def DeviceCopier.Copies : Prop := ∀ transfer peer dst src,
  DeviceCopier.copy transfer peer dst src =
    if Compatible dst src then some (src.data, Counts.of (route (decide (transfer = "host")) peer dst src)) else none

def DeviceCopier.CopiesDirect : Prop := ∀ peer dst src, Compatible dst src → src.data ≠ [] →
  DeviceCopier._copy_direct peer dst src =
    if route false peer dst src = .host then none else some (src.data, Counts.of (route false peer dst src))

def DeviceCopier.CopiesStaged : Prop := ∀ dst src, Compatible dst src → src.data ≠ [] →
  DeviceCopier._copy_staged dst src = (src.data, Counts.of .host, downloads src) ∧
    (nbytes src > chunkBytes → DeviceCopier._copy_chunks dst src = (src.data, downloads src))

def DeviceCopier.Stages : Prop := ∀ capacity src,
  DeviceCopier._staging_buffer capacity src =
    (match capacity with
      | some c => if c < nbytes src then nbytes src else c
      | none => nbytes src, src.data.length)

def DeviceCopier.SynchronizesAndCloses : Prop :=
  (∀ devices, DeviceCopier.synchronize devices = devices) ∧ ∀ state, DeviceCopier.close state = (0, 0, 0)

end Tabai.Impl.transfer

open Tabai.Impl.transfer

axiom Tested.test_transfer_model.test_init_matches_model : DeviceCopier.Initializes
axiom Tested.test_transfer_model.test_copy_matches_model : DeviceCopier.Copies
axiom Tested.test_transfer_model.test_copy_direct_matches_model : DeviceCopier.CopiesDirect
axiom Tested.test_transfer_model.test_copy_staged_matches_model : DeviceCopier.CopiesStaged
axiom Tested.test_transfer_model.test_staging_buffer_matches_model : DeviceCopier.Stages
axiom Tested.test_transfer_model.test_synchronize_and_close_match_model : DeviceCopier.SynchronizesAndCloses
axiom Tested.test_transfer.test_copy_matches_model : DeviceCopier.Copies

namespace Tabai.Impl.transfer

theorem DeviceCopier.«__init__».spec : DeviceCopier.Initializes := Tested.test_transfer_model.test_init_matches_model
theorem DeviceCopier.copy.spec : DeviceCopier.Copies := Tested.test_transfer_model.test_copy_matches_model
theorem DeviceCopier.copy.on_gpu : DeviceCopier.Copies := Tested.test_transfer.test_copy_matches_model
theorem DeviceCopier._copy_direct.spec : DeviceCopier.CopiesDirect :=
  Tested.test_transfer_model.test_copy_direct_matches_model
theorem DeviceCopier._copy_staged.spec : DeviceCopier.CopiesStaged :=
  Tested.test_transfer_model.test_copy_staged_matches_model
theorem DeviceCopier._copy_chunks.spec : DeviceCopier.CopiesStaged :=
  Tested.test_transfer_model.test_copy_staged_matches_model
theorem DeviceCopier._staging_buffer.spec : DeviceCopier.Stages :=
  Tested.test_transfer_model.test_staging_buffer_matches_model
theorem DeviceCopier.synchronize.spec : DeviceCopier.SynchronizesAndCloses :=
  Tested.test_transfer_model.test_synchronize_and_close_match_model
theorem DeviceCopier.close.spec : DeviceCopier.SynchronizesAndCloses :=
  Tested.test_transfer_model.test_synchronize_and_close_match_model

theorem DeviceCopier.copy.copies (transfer : String) (peer : Bool) (dst src : DeviceArray) (h : Compatible dst src) :
    (DeviceCopier.copy transfer peer dst src).map Prod.fst = some src.data := by
  simp [DeviceCopier.copy.spec transfer peer dst src, h]

theorem DeviceCopier.copy.rejects (transfer : String) (peer : Bool) (dst src : DeviceArray) (h : ¬Compatible dst src) :
    DeviceCopier.copy transfer peer dst src = none := by
  simp [DeviceCopier.copy.spec transfer peer dst src, h]

theorem DeviceCopier.copy.forced (peer : Bool) (dst src : DeviceArray) (h : Compatible dst src) (hs : src.data ≠ []) :
    DeviceCopier.copy "host" peer dst src = some (src.data, ⟨0, 1, 0⟩) := by
  simp [DeviceCopier.copy.spec "host" peer dst src, h, route, hs, Counts.of]

end Tabai.Impl.transfer
