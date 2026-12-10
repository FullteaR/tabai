import Tabai.Host

namespace Tabai.Impl.ntt

opaque NTT._chunks : Option Nat → Int

opaque NTT._column_passes : Nat → List (Nat × Nat)

end Tabai.Impl.ntt

axiom Tested.test_ntt_model.test_chunks_matches_model :
    ∀ sourceBytes, Tabai.Impl.ntt.NTT._chunks sourceBytes = Tabai.chunkCount sourceBytes

axiom Tested.test_ntt_model.test_column_passes_matches_model :
    ∀ k < 32, Tabai.Impl.ntt.NTT._column_passes (2 ^ k) = Tabai.columnPasses (2 ^ k)

namespace Tabai.Impl.ntt

theorem NTT._chunks.spec (bytes : Nat) : NTT._chunks none = -1 ∧ NTT._chunks (some bytes) = bytes / 2 := by
  simp [Tested.test_ntt_model.test_chunks_matches_model, chunkCount]

theorem NTT._column_passes.spec (k : Nat) (hk : k < 32) :
    Covers (NTT._column_passes (2 ^ k)) 10 (max 10 k) = true := by
  rw [Tested.test_ntt_model.test_column_passes_matches_model k hk]
  exact columnPasses_cover k hk

end Tabai.Impl.ntt

namespace Tabai.Impl.ntt

theorem NTT.«__init__».spec : Todo := trivial
theorem NTT.forward.spec : Todo := trivial
theorem NTT.multiply.spec : Todo := trivial
theorem NTT._run.spec : Todo := trivial
theorem NTT.pointwise_scale.spec : Todo := trivial
theorem NTT._get_tables.spec : Todo := trivial
theorem NTT._build_table.spec : Todo := trivial
theorem NTT._run_columns.spec : Todo := trivial
theorem gl_fill_powers.spec : Todo := trivial
theorem load.spec : Todo := trivial
theorem ntt_tile.spec : Todo := trivial
theorem twist.spec : Todo := trivial
theorem ntt_columns.spec : Todo := trivial
theorem ntt_pointwise_scale.spec : Todo := trivial

end Tabai.Impl.ntt
