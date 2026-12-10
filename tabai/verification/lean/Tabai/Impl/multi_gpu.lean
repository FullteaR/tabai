import Tabai.Layout
import Tabai.Impl.transfer
import Tabai.Impl.ntt
import Tabai.Poly

opaque Tabai.Impl.multi_gpu._layout : Nat → Nat → Nat → Option (Nat × Nat × Nat × Nat × Nat)

axiom Tested.test_multi_gpu_model.test_layout_matches_model :
    ∀ la lb ranks, Tabai.Impl.multi_gpu._layout la lb ranks = Tabai.Layout.layout la lb ranks

namespace Tabai.Impl.multi_gpu

theorem _layout.spec (la lb ranks na nb nconv n size : Nat)
    (h : _layout la lb ranks = some (na, nb, nconv, n, size)) :
    na = 2 * la ∧ nb = 2 * lb ∧ nconv = na + nb - 1 ∧ nconv ≤ n ∧ n.isPowerOfTwo ∧
      size * ranks = n ∧ n ≤ 2 ^ 32 ∧ min na nb * 65535 ^ 2 < 2 ^ 63 ∧
      nconv + 1 < 2 ^ 31 ∧ size < 2 ^ 31 := by
  rw [Tested.test_multi_gpu_model.test_layout_matches_model] at h
  exact Tabai.Layout.layout_spec la lb ranks na nb nconv n size h

end Tabai.Impl.multi_gpu

opaque Tabai.Impl.multi_gpu._ShardedConvolver.NoRace : Prop

axiom Tested.test_streams.test_sharded_convolver_has_no_race :
    Tabai.Impl.multi_gpu._ShardedConvolver.NoRace ∧ Tabai.Impl.transfer.DeviceCopier.NoRace

namespace Tabai.Impl.multi_gpu


theorem _ShardedConvolver.convolve.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._distribute.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._distribute_lower_half.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._scatter.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._load.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._forward_cross_stages.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._inverse_cross_stages.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._cross_stage.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._invert_two.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver._invert_any.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver.synchronize.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1
theorem _ShardedConvolver.close.no_race : _ShardedConvolver.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.1

end Tabai.Impl.multi_gpu

namespace Tabai.Impl.transfer

theorem DeviceCopier.copy.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier._copy_direct.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier._copy_staged.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier._staging_buffer.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier._copy_chunks.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier.synchronize.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2
theorem DeviceCopier.close.no_race : DeviceCopier.NoRace :=
  Tested.test_streams.test_sharded_convolver_has_no_race.2

end Tabai.Impl.transfer

namespace Tabai.Impl.multi_gpu

open Tabai.Ntt Tabai.Goldilocks Tabai.Poly Tabai.Impl.ntt

opaque shard_twiddles : Nat → Nat → Nat → List Nat
opaque shard_stage : Bool → Bool → List Nat → List Nat → List Nat → Nat → List Nat
opaque gather_inverse : List Nat → List Nat → List Nat → List Nat → Nat → Nat → List Nat

def TwiddlesKernel : Prop := ∀ base offset n, base < W → offset + n ≤ 2 ^ 64 →
  shard_twiddles base offset n = (List.range n).map (fun i => binPow 1 base (offset + i))

def StageKernel : Prop := ∀ inverse upper a partner w n, n ≤ a.length → Field (a.take n) → Spans partner n →
  Spans w n →
    Prefix (shard_stage inverse upper a partner w n) a n
      ((List.range n).map (fun i => shardStage inverse upper (a.getD i 0) (partner.getD i 0) (w.getD i 0)))

def gathered (lower upper w : List Nat) (half : Nat) : List Nat :=
  (List.range half).map (fun i => (gatherInverse (lower.getD i 0) (upper.getD i 0) (w.getD i 0)).1) ++
    (List.range half).map (fun i => (gatherInverse (lower.getD i 0) (upper.getD i 0) (w.getD i 0)).2)

def GatherKernel : Prop := ∀ lower upper w out half nConv, Spans lower half → Spans upper half → Spans w half →
  half < nConv → nConv ≤ 2 * half → nConv ≤ out.length →
    Prefix (gather_inverse lower upper w out half nConv) out nConv ((gathered lower upper w half).take nConv)

def ShardKernels : Prop := TwiddlesKernel ∧ StageKernel ∧ GatherKernel

def NttKernels : Prop := FillsPowers ∧ TileComputes ∧ ColumnsComputes ∧ PointwiseScales

opaque _Rank.«__init__» : Nat → Nat × Nat
opaque _Rank.active : Nat → Nat
opaque _Rank.ensure : Nat → Nat → Nat
opaque _Rank.twiddles : Nat → Nat → Nat → Bool → List Nat

def _Rank.Works : Prop :=
  (∀ d, _Rank.«__init__» d = (d, 0)) ∧ (∀ d, _Rank.active d = d) ∧ (∀ c s, _Rank.ensure c s = max c s) ∧
    ∀ size k offset inverse, k < 32 → offset + size ≤ 2 ^ 64 →
      _Rank.twiddles size (2 ^ k) offset inverse =
        (List.range size).map (fun i =>
          powMod (if inverse then rootOfUnityInv (2 ^ (k + 1)) else rootOfUnity (2 ^ (k + 1))) (offset + i) P)

opaque _ShardedConvolver._load : Nat → List Nat → List Nat
opaque _ShardedConvolver._scatter : Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver._distribute : Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver._distribute_lower_half : Nat → List Nat → List Nat
opaque _ShardedConvolver._forward_cross_stages : Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver._inverse_cross_stages : Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver._cross_stage : Nat → Nat → Nat → Bool → List Nat → List Nat
opaque _ShardedConvolver._invert_two : Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver._invert_any : Nat → Nat → Nat → List Nat → List Nat
opaque _ShardedConvolver.convolve : Nat → List Nat → Option (List Nat) → List Nat

def Chunks (c : List Nat) : Prop := ∀ v ∈ c, v < 2 ^ 16

def padded (chunks : List Nat) (n : Nat) : List Nat := (List.range n).map (chunks.getD · 0)

def Ranks (ranks n : Nat) : Prop := ∃ r k, ranks = 2 ^ r ∧ n = 2 ^ k ∧ r ≤ k ∧ k ≤ 31

def crossForward (ranks n : Nat) (x : List Nat) : List Nat :=
  columns n (rootOfUnity n) (n / ranks).log2 (n.log2 - (n / ranks).log2) false x

def crossInverse (ranks n : Nat) (x : List Nat) : List Nat :=
  columns n (rootOfUnityInv n) (n / ranks).log2 (n.log2 - (n / ranks).log2) true x

def _ShardedConvolver.Stages : Prop := ∀ ranks n, Ranks ranks n →
  (∀ x, x.length = n → Field x →
    _ShardedConvolver._forward_cross_stages ranks n x = crossForward ranks n x ∧
    _ShardedConvolver._inverse_cross_stages ranks n x = crossInverse ranks n x ∧
    (∀ d inverse, (n / ranks).log2 ≤ d → d < n.log2 →
      _ShardedConvolver._cross_stage ranks n (2 ^ d) inverse x =
        columns n (if inverse then rootOfUnityInv n else rootOfUnity n) d 1 inverse x) ∧
    ∀ nConv, n / 2 < nConv → nConv ≤ n →
      _ShardedConvolver._invert_any ranks n nConv x = (crossInverse ranks n x).take nConv ∧
      (ranks = 2 → _ShardedConvolver._invert_two n nConv x =
        (columns n (rootOfUnityInv n) (n.log2 - 1) 1 true x).take nConv)) ∧
  (∀ chunks, Chunks chunks → chunks ≠ [] → chunks.length ≤ n →
    _ShardedConvolver._scatter ranks n chunks = padded chunks n ∧
    _ShardedConvolver._distribute ranks n chunks = crossForward ranks n (padded chunks n) ∧
    (ranks = 2 → chunks.length ≤ n / 2 →
      _ShardedConvolver._distribute_lower_half n chunks =
        columns n (rootOfUnity n) (n.log2 - 1) 1 false (padded chunks n))) ∧
  ∀ chunks, Chunks chunks → chunks.length ≤ n / ranks →
    _ShardedConvolver._load (n / ranks) chunks = padded chunks (n / ranks)

def _ShardedConvolver.Convolves : Prop := ∀ ranks a b, IsLimbs a → IsLimbs b →
  ((Tabai.Layout.layout a.length b.length ranks).isSome →
    _ShardedConvolver.convolve ranks a (some b) = polyMul (chunks16 a) (chunks16 b)) ∧
  ((Tabai.Layout.layout a.length a.length ranks).isSome →
    _ShardedConvolver.convolve ranks a none = polyMul (chunks16 a) (chunks16 a))

opaque _ShardedConvolver.«__init__» : List Nat → Nat → String → List Nat × Nat × Bool × Nat
opaque _ShardedConvolver.copy_counts : Nat × Nat × Nat → Nat × Nat × Nat
opaque _ShardedConvolver.synchronize : List Nat → List Nat → List Nat
opaque _ShardedConvolver.close : List Nat → List Nat → List Nat × Nat

def _ShardedConvolver.Lifecycle : Prop :=
  (∀ devices minBits transfer,
    _ShardedConvolver.«__init__» devices minBits transfer = (devices, minBits, decide (transfer = "host"), 0)) ∧
  (∀ counts, _ShardedConvolver.copy_counts counts = counts) ∧
  (∀ downloads streams, _ShardedConvolver.synchronize downloads streams = downloads ++ streams) ∧
  ∀ downloads streams, _ShardedConvolver.close downloads streams = (downloads ++ streams, 0)

opaque multi_gpu : List Int → Int → String → Nat → Nat → Option (Bool × Bool × Bool)

def accepts (devices : List Int) (minBits : Int) (transfer : String) (count current : Nat) : Bool :=
  decide (devices ≠ [] ∧ devices.length &&& (devices.length - 1) = 0 ∧ devices.Nodup ∧
    (∀ d ∈ devices, 0 ≤ d ∧ d < count) ∧ devices.head? = some (current : Int) ∧ 0 ≤ minBits ∧
    (transfer = "auto" ∨ transfer = "host"))

def Scopes : Prop := ∀ devices minBits transfer count current,
  multi_gpu devices minBits transfer count current =
    if accepts devices minBits transfer count current then some (true, true, true) else none

end Tabai.Impl.multi_gpu

open Tabai.Impl.multi_gpu Tabai.Impl.ntt

axiom Tested.test_shard_kernels.test_shard_twiddles_matches_model : ReferenceAgrees → TwiddlesKernel
axiom Tested.test_shard_kernels.test_shard_stage_matches_model : ReferenceAgrees → StageKernel
axiom Tested.test_shard_kernels.test_gather_inverse_matches_model : ReferenceAgrees → GatherKernel
axiom Tested.test_shard_kernels.test_convolve_matches_model : ReferenceAgrees → _ShardedConvolver.Convolves
axiom Tested.test_multi_gpu_model.test_rank_matches_model : ReferenceAgrees → TwiddlesKernel → _Rank.Works
axiom Tested.test_multi_gpu_model.test_sharded_stages_match_model :
    ReferenceAgrees → ShardKernels → NttKernels → _ShardedConvolver.Stages
axiom Tested.test_multi_gpu_model.test_convolve_matches_model :
    ReferenceAgrees → ShardKernels → NttKernels → _ShardedConvolver.Convolves
axiom Tested.test_multi_gpu_model.test_lifecycle_matches_model : _ShardedConvolver.Lifecycle
axiom Tested.test_multi_gpu_model.test_multi_gpu_matches_model : Scopes

namespace Tabai.Impl.multi_gpu

open Tabai.Ntt Tabai.Goldilocks Tabai.Impl.ntt

theorem shard_twiddles.spec (base offset n : Nat) (hb : base < W) (ho : offset + n ≤ 2 ^ 64) :
    shard_twiddles base offset n = (List.range n).map (fun i => powMod base (offset + i) P) := by
  rw [Tested.test_shard_kernels.test_shard_twiddles_matches_model
    Tested.test_ntt_model.test_reference_matches_lean_model base offset n hb ho]
  exact List.map_congr_left (fun i _ => fill_spec base (offset + i) hb)

theorem shard_stage.spec : StageKernel :=
  Tested.test_shard_kernels.test_shard_stage_matches_model Tested.test_ntt_model.test_reference_matches_lean_model
theorem gather_inverse.spec : GatherKernel :=
  Tested.test_shard_kernels.test_gather_inverse_matches_model Tested.test_ntt_model.test_reference_matches_lean_model

theorem _Rank.«__init__».spec (ht : TwiddlesKernel) : _Rank.Works :=
  Tested.test_multi_gpu_model.test_rank_matches_model Tested.test_ntt_model.test_reference_matches_lean_model ht
theorem _Rank.active.spec (ht : TwiddlesKernel) : _Rank.Works := _Rank.«__init__».spec ht
theorem _Rank.ensure.spec (ht : TwiddlesKernel) : _Rank.Works := _Rank.«__init__».spec ht
theorem _Rank.twiddles.spec (ht : TwiddlesKernel) : _Rank.Works := _Rank.«__init__».spec ht

theorem _ShardedConvolver._load.spec (hs : ShardKernels) (hn : NttKernels) : _ShardedConvolver.Stages :=
  Tested.test_multi_gpu_model.test_sharded_stages_match_model Tested.test_ntt_model.test_reference_matches_lean_model
    hs hn
theorem _ShardedConvolver._scatter.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._distribute.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._distribute_lower_half.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._forward_cross_stages.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._inverse_cross_stages.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._cross_stage.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._invert_two.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn
theorem _ShardedConvolver._invert_any.spec (hs : ShardKernels) (hn : NttKernels) :
    _ShardedConvolver.Stages := _ShardedConvolver._load.spec hs hn

theorem _ShardedConvolver.convolve.spec (hs : ShardKernels) (hn : NttKernels) : _ShardedConvolver.Convolves :=
  Tested.test_multi_gpu_model.test_convolve_matches_model Tested.test_ntt_model.test_reference_matches_lean_model
    hs hn

theorem _ShardedConvolver.convolve.on_gpu : _ShardedConvolver.Convolves :=
  Tested.test_shard_kernels.test_convolve_matches_model Tested.test_ntt_model.test_reference_matches_lean_model

theorem _ShardedConvolver.«__init__».spec : _ShardedConvolver.Lifecycle :=
  Tested.test_multi_gpu_model.test_lifecycle_matches_model
theorem _ShardedConvolver.peer_copies.spec : _ShardedConvolver.Lifecycle := _ShardedConvolver.«__init__».spec
theorem _ShardedConvolver.host_copies.spec : _ShardedConvolver.Lifecycle := _ShardedConvolver.«__init__».spec
theorem _ShardedConvolver.local_copies.spec : _ShardedConvolver.Lifecycle := _ShardedConvolver.«__init__».spec
theorem _ShardedConvolver.synchronize.spec : _ShardedConvolver.Lifecycle := _ShardedConvolver.«__init__».spec
theorem _ShardedConvolver.close.spec : _ShardedConvolver.Lifecycle := _ShardedConvolver.«__init__».spec

theorem multi_gpu.spec : Scopes := Tested.test_multi_gpu_model.test_multi_gpu_matches_model

theorem multi_gpu.accepts_distinct (devices : List Int) (minBits : Int) (transfer : String) (count current : Nat)
    (h : multi_gpu devices minBits transfer count current ≠ none) : devices.Nodup ∧ devices ≠ [] := by
  rw [multi_gpu.spec] at h
  unfold accepts at h
  split at h
  · next hc => simp only [decide_eq_true_eq] at hc; exact ⟨hc.2.2.1, hc.1⟩
  · exact absurd rfl h

end Tabai.Impl.multi_gpu
