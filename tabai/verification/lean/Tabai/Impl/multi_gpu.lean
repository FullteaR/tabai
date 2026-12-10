import Tabai.Layout
import Tabai.Impl.transfer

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

theorem _Rank.«__init__».spec : Todo := trivial
theorem _Rank.active.spec : Todo := trivial
theorem _Rank.ensure.spec : Todo := trivial
theorem _Rank.twiddles.spec : Todo := trivial
theorem _ShardedConvolver.«__init__».spec : Todo := trivial
theorem _ShardedConvolver.peer_copies.spec : Todo := trivial
theorem _ShardedConvolver.host_copies.spec : Todo := trivial
theorem _ShardedConvolver.local_copies.spec : Todo := trivial
theorem _ShardedConvolver.synchronize.spec : Todo := trivial
theorem _ShardedConvolver.close.spec : Todo := trivial
theorem _ShardedConvolver.convolve.spec : Todo := trivial
theorem _ShardedConvolver._distribute.spec : Todo := trivial
theorem _ShardedConvolver._distribute_lower_half.spec : Todo := trivial
theorem _ShardedConvolver._scatter.spec : Todo := trivial
theorem _ShardedConvolver._load.spec : Todo := trivial
theorem _ShardedConvolver._forward_cross_stages.spec : Todo := trivial
theorem _ShardedConvolver._inverse_cross_stages.spec : Todo := trivial
theorem _ShardedConvolver._cross_stage.spec : Todo := trivial
theorem _ShardedConvolver._invert_two.spec : Todo := trivial
theorem _ShardedConvolver._invert_any.spec : Todo := trivial
theorem multi_gpu.spec : Todo := trivial
theorem shard_twiddles.spec : Todo := trivial
theorem shard_stage.spec : Todo := trivial
theorem gather_inverse.spec : Todo := trivial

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
