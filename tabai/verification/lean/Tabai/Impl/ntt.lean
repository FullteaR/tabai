import Tabai.Host
import Tabai.NttPlan
import Tabai.Butterfly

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


end Tabai.Impl.ntt

namespace Tabai.Impl.ntt

open Tabai.Ntt Tabai.Goldilocks

opaque gl_fill_powers : Nat → Nat → List Nat
opaque load : List Nat → Option (List Nat) → Nat → Nat
opaque twist : Nat → List Nat → Nat → Nat → Nat → Nat → Nat → Nat := fun _ _ _ _ _ _ _ => 0
opaque ntt_tile : List Nat → Option (List Nat) → List Nat → List Nat → Nat → Nat → Nat → List Nat → Nat → List Nat :=
  fun _ _ _ _ _ _ _ _ _ => []
opaque ntt_columns : List Nat → Option (List Nat) → List Nat → Nat → Nat → Nat → Nat → Bool → List Nat :=
  fun _ _ _ _ _ _ _ _ => []
opaque ntt_pointwise_scale : List Nat → List Nat → Nat → Nat → List Nat
opaque NTT._build_table : Nat → Nat → List Nat
opaque NTT._get_tables : Nat → List Nat × List Nat
opaque NTT._run_columns : List Nat → Option (List Nat) → Nat → List Nat → Nat → Nat → Bool → List Nat
opaque NTT._run : List Nat → Nat → Option (List Nat) → Nat → List Nat → Nat → List Nat
opaque NTT.forward : List Nat → Nat → Option (List Nat) → List Nat
opaque NTT.multiply : List Nat → Option (List Nat) → Nat → Nat → Option (List Nat) → List Nat
opaque NTT.pointwise_scale : List Nat → List Nat → Nat → Nat → List Nat

opaque ReferenceAgrees : Prop

def Field (x : List Nat) : Prop := ∀ v ∈ x, v < P

def Size (n : Nat) : Prop := ∃ k, k ≤ 31 ∧ n = 2 ^ k

def Input (a : List Nat) (source : Option (List Nat)) (n : Nat) : Prop :=
  n ≤ a.length ∧ (source = none → Field (a.take n)) ∧ ∀ s, source = some s → IsLimbs s ∧ (chunks16 s).length ≤ n

def Spans (b : List Nat) (n : Nat) : Prop := n ≤ b.length ∧ Field (b.take n)

def Factor (b : Option (List Nat)) (n : Nat) : Prop := ∀ b', b = some b' → Spans b' n

def Prefix (out a : List Nat) (n : Nat) (model : List Nat) : Prop := out.take n = model ∧ out.drop n = a.drop n

def FillsPowers : Prop := ∀ b m, b < W → gl_fill_powers b m = (List.range m).map (binPow 1 b)

def Loads : Prop := ∀ a s i, (i < a.length → load a none i = a.getD i 0) ∧ load a (some s) i = (chunks16 s).getD i 0

def Twists : Prop := ∀ n root v column row r shift, Size n → root < P → v < P → 1 ≤ r → r ≤ 10 →
  column * bitrev r row * 2 ^ shift < n →
    twist v (table n root) column row r shift ((n.log2 + 1) / 2) = Tabai.Ntt.twist root v column row r shift

def TileComputes : Prop := ∀ a s n root rootInv mode b scale, Size n → Input a s n → root < P → rootInv < P →
  mode ≤ 2 → (mode = 1 → Spans b n) → scale < P →
    Prefix (ntt_tile a s (table n root) (table n rootInv) n (min n tile) mode b scale) a n
      (tileTransform (min n tile) (powMod root (n / min n tile) P) (powMod rootInv (n / min n tile) P) mode b scale
        (loadAll a s n))

def ColumnsComputes : Prop := ∀ a s logN logS r root inverse, Size (2 ^ logN) → Input a s (2 ^ logN) →
  root < P → 10 ≤ logS → 1 ≤ r → r ≤ 10 → logS + r ≤ logN →
    Prefix (ntt_columns a s (table (2 ^ logN) root) logN logS r ((logN + 1) / 2) inverse) a (2 ^ logN)
      (columns (2 ^ logN) root logS r inverse (loadAll a s (2 ^ logN)))

def PointwiseScales : Prop := ∀ a b scale n, n ≤ a.length → Field (a.take n) → Spans b n → scale < P →
  Prefix (ntt_pointwise_scale a b scale n) a n (pointwise (a.take n) b scale)

def NTT.BuildsTables : Prop :=
  (∀ n root, Size n → root < P → NTT._build_table n root = table n root) ∧
    ∀ k, k ≤ 31 → NTT._get_tables (2 ^ k) =
      (table (2 ^ k) (rootOfUnity (2 ^ k)), table (2 ^ k) (rootOfUnityInv (2 ^ k)))

def NTT.RunsColumns : Prop := ∀ a s n root logS r inverse, Size n → Input a s n → root < P → 10 ≤ logS →
  1 ≤ r → r ≤ 10 → logS + r ≤ n.log2 →
    Prefix (NTT._run_columns a s n (table n root) logS r inverse) a n (columns n root logS r inverse (loadAll a s n))

def NTT.Forwards : Prop := ∀ a s n, Size n → Input a s n →
  Prefix (NTT.forward a n s) a n (Tabai.Ntt.forward n (rootOfUnity n) (loadAll a s n))

def NTT.Multiplies : Prop := ∀ a s b scale n, Size n → Input a s n → Factor b n → scale < P →
  Prefix (NTT.multiply a b scale n s) a n
    (Tabai.Ntt.multiply n (rootOfUnity n) (rootOfUnityInv n) b scale (loadAll a s n))

def NTT.Runs : Prop := ∀ a s n mode b scale, Size n → Input a s n → mode ≤ 2 →
  (mode = 1 → Spans b n) → scale < P →
    Prefix (NTT._run a n s mode b scale) a n
      (if mode = 0 then Tabai.Ntt.forward n (rootOfUnity n) (loadAll a s n)
      else Tabai.Ntt.multiply n (rootOfUnity n) (rootOfUnityInv n) (if mode = 1 then some b else none) scale
        (loadAll a s n))

def NTT.Scales : Prop := ∀ a b scale n, n ≤ a.length → Field (a.take n) → Spans b n → scale < P →
  Prefix (NTT.pointwise_scale a b scale n) a n (pointwise (a.take n) b scale)

def fwdStep (tw : List Nat) (logN : Nat) (st : List Nat × Option (List Nat)) (p : Nat × Nat) :
    List Nat × Option (List Nat) :=
  (ntt_columns st.1 st.2 tw logN p.1 p.2 ((logN + 1) / 2) false, none)

def invStep (tw : List Nat) (logN : Nat) (y : List Nat) (p : Nat × Nat) : List Nat :=
  ntt_columns y none tw logN p.1 p.2 ((logN + 1) / 2) true

def NTT.plan (a : List Nat) (s : Option (List Nat)) (n mode : Nat) (b : List Nat) (scale : Nat) : List Nat :=
  let tables := NTT._get_tables n
  let st := (columnPasses n).reverse.foldl (fwdStep tables.1 n.log2) (a, s)
  let y := ntt_tile st.1 st.2 tables.1 tables.2 n (min n tile) mode b scale
  if mode = 0 then y else (columnPasses n).foldl (invStep tables.2 n.log2) y

def NTT.Launches : Prop := ∀ a s k mode b scale, k ≤ 31 → mode ≤ 2 →
  NTT._run a (2 ^ k) s mode b scale = NTT.plan a s (2 ^ k) mode b scale

def NTT.Delegates : Prop :=
  (∀ a n s, NTT.forward a n s = NTT._run a n s 0 a 0) ∧
    ∀ a b scale n s, NTT.multiply a b scale n s = NTT._run a n s (if b.isNone then 2 else 1) (b.getD a) scale

def NTT.Wraps : Prop :=
  (∀ a s k tw logS r inverse, k ≤ 31 →
    NTT._run_columns a s (2 ^ k) tw logS r inverse = ntt_columns a s tw k logS r ((k + 1) / 2) inverse) ∧
    ∀ a b scale n, NTT.pointwise_scale a b scale n = ntt_pointwise_scale a b scale n

opaque ntt_tile.shared : Nat → Nat → Nat → Nat → Nat → List Nat
opaque ntt_tile.global : Nat → Nat → Nat → List Nat
opaque ntt_columns.shared : Nat → Nat → Nat → Bool → Nat → Nat → Nat → List Nat
opaque ntt_columns.global : Nat → Nat → Nat → Bool → Nat → List Nat

def Matches (actual model : List Nat) : Prop := ∀ e, e ∈ actual ↔ e ∈ model

def TileAccesses : Prop := ∀ k mode block phase t, k ≤ 31 → mode ≤ 2 → block < 2 ^ (k - min k 10) →
  t < tileThreads (2 ^ min k 10) →
    Matches (ntt_tile.shared k mode block phase t) ((tilePhases (min k 10) mode).getD phase (fun _ => []) t) ∧
    Matches (ntt_tile.global k mode block) ((List.range (2 ^ min k 10)).map (· + 2 ^ min k 10 * block))

def ColumnAccesses : Prop := ∀ logN logS r inverse block phase t, logN ≤ 31 → 10 ≤ logS → 1 ≤ r → r ≤ 10 →
  logS + r ≤ logN → block < 2 ^ (logN - 10) → t < 512 →
    Matches (ntt_columns.shared logN logS r inverse block phase t)
      ((columnPhases r inverse).getD phase (fun _ => []) t) ∧
    Matches (ntt_columns.global logN logS r inverse block) ((List.range 1024).map (columnIndex logS r block))

def Forwarded (a x0 : List Nat) (n root : Nat) (D : List Nat) (st : List Nat × Option (List Nat)) : Prop :=
  Input st.1 st.2 n ∧ st.1.drop n = a.drop n ∧ loadAll st.1 st.2 n = difStages n root D x0

def Inverted (a y0 : List Nat) (n root : Nat) (E : List Nat) (y : List Nat) : Prop :=
  n ≤ y.length ∧ y.drop n = a.drop n ∧ y.take n = ditStages n root E y0

end Tabai.Impl.ntt

open Tabai.Impl.ntt

axiom Tested.test_ntt_model.test_reference_matches_lean_model : ReferenceAgrees
axiom Tested.test_ntt_kernels.test_fill_powers_matches_model : FillsPowers
axiom Tested.test_ntt_kernels.test_load_and_twist_match_model : ReferenceAgrees → Loads ∧ Twists
axiom Tested.test_ntt_kernels.test_ntt_tile_matches_model : ReferenceAgrees → TileComputes
axiom Tested.test_ntt_kernels.test_ntt_columns_matches_model : ReferenceAgrees → ColumnsComputes
axiom Tested.test_ntt_kernels.test_pointwise_scale_matches_model : ReferenceAgrees → PointwiseScales
axiom Tested.test_ntt_kernels.test_ntt_matches_model : ReferenceAgrees → NTT.Forwards ∧ NTT.Multiplies
axiom Tested.test_ntt_model.test_build_table_matches_model : ReferenceAgrees → FillsPowers → NTT.BuildsTables
axiom Tested.test_ntt_kernels.test_tile_accesses_match_model : ReferenceAgrees → TileAccesses
axiom Tested.test_ntt_kernels.test_column_accesses_match_model : ReferenceAgrees → ColumnAccesses
axiom Tested.test_ntt_model.test_run_launches_match_plan : NTT.Launches
axiom Tested.test_ntt_model.test_methods_delegate_to_run : NTT.Delegates
axiom Tested.test_ntt_model.test_kernel_wrappers_launch_kernels : NTT.Wraps

namespace Tabai.Impl.ntt

open Tabai.Ntt Tabai.Goldilocks

theorem gl_fill_powers.spec (b m : Nat) (hb : b < W) : gl_fill_powers b m = powers b m := by
  rw [Tested.test_ntt_kernels.test_fill_powers_matches_model b m hb, powers]
  exact List.map_congr_left (fun k _ => fill_spec b k hb)

theorem load.spec : Loads := (Tested.test_ntt_kernels.test_load_and_twist_match_model
  Tested.test_ntt_model.test_reference_matches_lean_model).1
theorem twist.spec : Twists := (Tested.test_ntt_kernels.test_load_and_twist_match_model
  Tested.test_ntt_model.test_reference_matches_lean_model).2
theorem ntt_tile.spec : TileComputes :=
  Tested.test_ntt_kernels.test_ntt_tile_matches_model Tested.test_ntt_model.test_reference_matches_lean_model
theorem ntt_columns.spec : ColumnsComputes :=
  Tested.test_ntt_kernels.test_ntt_columns_matches_model Tested.test_ntt_model.test_reference_matches_lean_model
theorem ntt_pointwise_scale.spec : PointwiseScales :=
  Tested.test_ntt_kernels.test_pointwise_scale_matches_model Tested.test_ntt_model.test_reference_matches_lean_model

theorem ntt_tile.phase_exclusive (phases : List (Nat → List Nat)) (acc : Nat → Nat → List Nat)
    (threads size phase t t' : Nat) (hx : ∀ ph ∈ phases, Tabai.Ntt.Exclusive ph threads size)
    (hm : ∀ u < threads, Matches (acc phase u) ((phases.getD phase (fun _ => [])) u))
    (ht : t < threads) (ht' : t' < threads) (hne : t ≠ t') :
    ∀ e ∈ acc phase t, e < size ∧ e ∉ acc phase t' := by
  intro e he
  rw [hm t ht] at he
  rw [List.getD_eq_getElem?_getD] at he
  cases hp : phases[phase]? with
  | none => rw [hp] at he; exact absurd he List.not_mem_nil
  | some ph =>
    rw [hp, Option.getD_some] at he
    obtain ⟨hlt, hother⟩ := hx ph (List.mem_of_getElem? hp) t ht e he
    refine ⟨hlt, fun he' => hother t' ht' (Ne.symm hne) ?_⟩
    rw [hm t' ht', List.getD_eq_getElem?_getD, hp, Option.getD_some] at he'
    exact he'

theorem ntt_tile.no_race (k mode block phase t t' : Nat) (hk : k ≤ 31) (hm : mode ≤ 2)
    (hb : block < 2 ^ (k - min k 10)) (ht : t < tileThreads (2 ^ min k 10))
    (ht' : t' < tileThreads (2 ^ min k 10)) (hne : t ≠ t') :
    ∀ e ∈ ntt_tile.shared k mode block phase t, e < 2 ^ min k 10 ∧ e ∉ ntt_tile.shared k mode block phase t' :=
  ntt_tile.phase_exclusive _ (ntt_tile.shared k mode block) _ _ phase t t' (tilePhases_exclusive _ mode)
    (fun u hu => (Tested.test_ntt_kernels.test_tile_accesses_match_model
      Tested.test_ntt_model.test_reference_matches_lean_model k mode block phase u hk hm hb hu).1) ht ht' hne

theorem ntt_tile.blocks_disjoint (k mode block block' : Nat) (hk : k ≤ 31) (hm : mode ≤ 2)
    (hb : block < 2 ^ (k - min k 10)) (hb' : block' < 2 ^ (k - min k 10)) (hne : block ≠ block') :
    ∀ e ∈ ntt_tile.global k mode block, e < 2 ^ k ∧ e ∉ ntt_tile.global k mode block' := by
  have hacc := Tested.test_ntt_kernels.test_tile_accesses_match_model
    Tested.test_ntt_model.test_reference_matches_lean_model k mode
  have hS : 0 < tileThreads (2 ^ min k 10) := Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_left _ _)
  intro e he
  rw [(hacc block 0 0 hk hm hb hS).2] at he
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
  have hx := List.mem_range.mp hx
  refine ⟨?_, fun he' => hne ?_⟩
  · have := mix_lt x block _ _ hx hb
    rwa [← Nat.pow_add, show min k 10 + (k - min k 10) = k by omega] at this
  · rw [(hacc block' 0 0 hk hm hb' hS).2] at he'
    obtain ⟨x', hx', heq⟩ := List.mem_map.mp he'
    rw [← (mix_decode x block _ hx).2, ← heq, (mix_decode x' block' _ (List.mem_range.mp hx')).2]

theorem ntt_columns.no_race (logN logS r : Nat) (inverse : Bool) (block phase t t' : Nat) (hN : logN ≤ 31)
    (hS : 10 ≤ logS) (h1 : 1 ≤ r) (hr : r ≤ 10) (hsum : logS + r ≤ logN) (hb : block < 2 ^ (logN - 10))
    (ht : t < 512) (ht' : t' < 512) (hne : t ≠ t') :
    ∀ e ∈ ntt_columns.shared logN logS r inverse block phase t,
      e < 1024 ∧ e ∉ ntt_columns.shared logN logS r inverse block phase t' :=
  ntt_tile.phase_exclusive _ (ntt_columns.shared logN logS r inverse block) _ _ phase t t'
    (columnPhases_exclusive r inverse hr)
    (fun u hu => (Tested.test_ntt_kernels.test_column_accesses_match_model
      Tested.test_ntt_model.test_reference_matches_lean_model logN logS r inverse block phase u hN hS h1 hr hsum hb
      hu).1) ht ht' hne

theorem ntt_columns.blocks_disjoint (logN logS r : Nat) (inverse : Bool) (block block' : Nat) (hN : logN ≤ 31)
    (hS : 10 ≤ logS) (h1 : 1 ≤ r) (hr : r ≤ 10) (hsum : logS + r ≤ logN) (hb : block < 2 ^ (logN - 10))
    (hb' : block' < 2 ^ (logN - 10)) (hne : block ≠ block') :
    ∀ e ∈ ntt_columns.global logN logS r inverse block,
      e < 2 ^ logN ∧ e ∉ ntt_columns.global logN logS r inverse block' := by
  have hacc := Tested.test_ntt_kernels.test_column_accesses_match_model
    Tested.test_ntt_model.test_reference_matches_lean_model logN logS r inverse
  intro e he
  rw [(hacc block 0 0 hN hS h1 hr hsum hb (by decide)).2] at he
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
  have hx := List.mem_range.mp hx
  refine ⟨columnIndex_bound logN logS r block x hS hr hsum hb hx, fun he' => hne ?_⟩
  rw [(hacc block' 0 0 hN hS h1 hr hsum hb' (by decide)).2] at he'
  obtain ⟨x', hx', heq⟩ := List.mem_map.mp he'
  exact (columnIndex_injective logS r block' x' block x hr (List.mem_range.mp hx') hx heq).1.symm

theorem NTT._build_table.spec (hf : FillsPowers) : NTT.BuildsTables :=
  Tested.test_ntt_model.test_build_table_matches_model Tested.test_ntt_model.test_reference_matches_lean_model hf
theorem NTT._get_tables.spec (hf : FillsPowers) : NTT.BuildsTables := NTT._build_table.spec hf

theorem NTT._run_columns.spec (hc : ColumnsComputes) : NTT.RunsColumns := by
  intro a s n root logS r inverse ⟨k, hk, hn⟩ hin hr h10 h1 h7 hle
  subst hn
  rw [Nat.log2_two_pow] at hle
  rw [Tested.test_ntt_model.test_kernel_wrappers_launch_kernels.1 a s k _ logS r inverse hk]
  exact hc a s k logS r root inverse ⟨k, hk, rfl⟩ hin hr h10 h1 h7 hle

theorem NTT.pointwise_scale.spec (hp : PointwiseScales) : NTT.Scales := by
  intro a b scale n h1 h2 h3 h4
  rw [Tested.test_ntt_model.test_kernel_wrappers_launch_kernels.2]
  exact hp a b scale n h1 h2 h3 h4

theorem NTT._run.forward_passes (hc : ColumnsComputes) (k : Nat) (hk : k ≤ 31) (root : Nat) (hr : root < P)
    (a x0 : List Nat) (hx0 : x0.length = 2 ^ k) (hf0 : Field x0) :
    ∀ (l : List (Nat × Nat)) (st : List Nat × Option (List Nat)) (D : List Nat), (∀ p ∈ l, Valid k p = true) →
      Forwarded a x0 (2 ^ k) root D st →
        Forwarded a x0 (2 ^ k) root (D ++ l.flatMap forwardStages) (l.foldl (fwdStep (table (2 ^ k) root) k) st) := by
  intro l
  induction l with
  | nil => intro st D _ h; simpa using h
  | cons p rest ih =>
    intro st D hv ⟨hin, hd, hl⟩
    have hp := hv p (List.mem_cons_self ..)
    simp only [Valid, Bool.and_eq_true, decide_eq_true_eq] at hp
    obtain ⟨⟨⟨h10, h1⟩, h7⟩, hle⟩ := hp
    have hP := hc st.1 st.2 k p.1 p.2 root false ⟨k, hk, rfl⟩ hin hr h10 h1 h7 hle
    have hmodel : columns (2 ^ k) root p.1 p.2 false (loadAll st.1 st.2 (2 ^ k)) =
        difStages (2 ^ k) root (D ++ forwardStages p) x0 := by
      rw [hl, columns_false, difStages_append]
    rw [hmodel] at hP
    have hlen : (difStages (2 ^ k) root (D ++ forwardStages p) x0).length = 2 ^ k := by
      rw [difStages_length, hx0]
    have hout := congrArg List.length hP.1
    rw [List.length_take, hlen] at hout
    have step := ih (fwdStep (table (2 ^ k) root) k st p) (D ++ forwardStages p)
      (fun q hq => hv q (List.mem_cons_of_mem _ hq))
      ⟨⟨by simp only [fwdStep]; omega, fun _ => hP.1 ▸ difStages_lt _ _ _ _ hf0, fun _ h => by cases h⟩,
        hP.2.trans hd, hP.1⟩
    simpa [List.flatMap_cons, List.append_assoc] using step

theorem NTT._run.inverse_passes (hc : ColumnsComputes) (k : Nat) (hk : k ≤ 31) (root : Nat) (hr : root < P)
    (a y0 : List Nat) (hy0 : y0.length = 2 ^ k) (hf0 : Field y0) :
    ∀ (l : List (Nat × Nat)) (y E : List Nat), (∀ p ∈ l, Valid k p = true) → Inverted a y0 (2 ^ k) root E y →
      Inverted a y0 (2 ^ k) root (E ++ l.flatMap inverseStages) (l.foldl (invStep (table (2 ^ k) root) k) y) := by
  intro l
  induction l with
  | nil => intro y E _ h; simpa using h
  | cons p rest ih =>
    intro y E hv ⟨hlen, hd, ht⟩
    have hp := hv p (List.mem_cons_self ..)
    simp only [Valid, Bool.and_eq_true, decide_eq_true_eq] at hp
    obtain ⟨⟨⟨h10, h1⟩, h7⟩, hle⟩ := hp
    have hin : Input y none (2 ^ k) :=
      ⟨hlen, fun _ => ht ▸ ditStages_lt _ _ _ _ hf0, fun _ h => by cases h⟩
    have hP := hc y none k p.1 p.2 root true ⟨k, hk, rfl⟩ hin hr h10 h1 h7 hle
    have hmodel : columns (2 ^ k) root p.1 p.2 true (loadAll y none (2 ^ k)) =
        ditStages (2 ^ k) root (E ++ inverseStages p) y0 := by
      show columns (2 ^ k) root p.1 p.2 true (y.take (2 ^ k)) = _
      rw [ht, columns_true, ditStages_append]
    rw [hmodel] at hP
    have hl2 : (ditStages (2 ^ k) root (E ++ inverseStages p) y0).length = 2 ^ k := by
      rw [ditStages_length, hy0]
    have hout := congrArg List.length hP.1
    rw [List.length_take, hl2] at hout
    have step := ih (invStep (table (2 ^ k) root) k y p) (E ++ inverseStages p)
      (fun q hq => hv q (List.mem_cons_of_mem _ hq)) ⟨by simp only [invStep]; omega, hP.2.trans hd, hP.1⟩
    simpa [List.flatMap_cons, List.append_assoc] using step

theorem NTT._run.plan_spec (hb : NTT.BuildsTables) (ht : TileComputes) (hc : ColumnsComputes)
    (a : List Nat) (s : Option (List Nat)) (k mode : Nat) (b : List Nat) (scale : Nat) (hk : k ≤ 31)
    (hin : Input a s (2 ^ k)) (hm : mode ≤ 2) (hbm : mode = 1 → Spans b (2 ^ k)) (hs : scale < P) :
    Prefix (NTT.plan a s (2 ^ k) mode b scale) a (2 ^ k)
      (if mode = 0 then Tabai.Ntt.forward (2 ^ k) (rootOfUnity (2 ^ k)) (loadAll a s (2 ^ k))
      else Tabai.Ntt.multiply (2 ^ k) (rootOfUnity (2 ^ k)) (rootOfUnityInv (2 ^ k)) (if mode = 1 then some b else none)
        scale (loadAll a s (2 ^ k))) := by
  have hk32 : k < 32 := by omega
  have hx0len : (loadAll a s (2 ^ k)).length = 2 ^ k := loadAll_length a s _ (fun _ => hin.1)
  have hx0f : Field (loadAll a s (2 ^ k)) :=
    loadAll_lt a s _ (fun h => hin.2.1 h) (fun s' h => (hin.2.2 s' h).1)
  have hvalid : ∀ p ∈ columnPasses (2 ^ k), Valid k p = true :=
    fun p hp => List.all_eq_true.mp (passes_valid k hk32) p hp
  have hF := NTT._run.forward_passes hc k hk (rootOfUnity (2 ^ k)) (rootOfUnity_lt _) a _ hx0len hx0f
    (columnPasses (2 ^ k)).reverse (a, s) [] (fun p hp => hvalid p (List.mem_reverse.mp hp)) ⟨hin, rfl, (difStages_nil _ _ _).symm⟩
  simp only [NTT.plan, hb.2 k hk, Nat.log2_two_pow]
  generalize (columnPasses (2 ^ k)).reverse.foldl (fwdStep (table (2 ^ k) (rootOfUnity (2 ^ k))) k) (a, s) = st
    at hF ⊢
  obtain ⟨hin', hd', hl'⟩ := hF
  have hT := ht st.1 st.2 (2 ^ k) (rootOfUnity (2 ^ k)) (rootOfUnityInv (2 ^ k)) mode b scale ⟨k, hk, rfl⟩ hin'
    (rootOfUnity_lt _) (rootOfUnityInv_lt _) hm hbm hs
  rw [hl', tileTransform_eq, List.nil_append, forward_split k _ hk32] at hT
  generalize ntt_tile st.1 st.2 (table (2 ^ k) (rootOfUnity (2 ^ k))) (table (2 ^ k) (rootOfUnityInv (2 ^ k)))
    (2 ^ k) (min (2 ^ k) tile) mode b scale = y at hT ⊢
  by_cases h0 : mode = 0
  · simp only [h0, ↓reduceIte] at hT ⊢
    exact ⟨hT.1, hT.2.trans hd'⟩
  · simp only [h0, ↓reduceIte] at hT ⊢
    generalize hf : Tabai.Ntt.forward (2 ^ k) (rootOfUnity (2 ^ k)) (loadAll a s (2 ^ k)) = f at hT
    have hflen : f.length = 2 ^ k := by
      rw [← hf, Tabai.Ntt.forward, difStages_length, hx0len]
    have hy0len : (pointwise f (if mode = 1 then b else f) scale).length = 2 ^ k := by
      rw [pointwise_length, hflen]
    have hylen : 2 ^ k ≤ y.length := by
      have := congrArg List.length hT.1
      rw [List.length_take, ditStages_length, hy0len] at this
      omega
    have hI := NTT._run.inverse_passes hc k hk (rootOfUnityInv (2 ^ k)) (rootOfUnityInv_lt _) a _ hy0len
      (pointwise_lt _ _ _) (columnPasses (2 ^ k)) y (List.range (min k 10)) hvalid ⟨hylen, hT.2.trans hd', hT.1⟩
    obtain ⟨-, hdz, hz⟩ := hI
    refine ⟨?_, hdz⟩
    rw [hz, ditStages_append, inverse_split k _ hk32, Tabai.Ntt.multiply, Nat.log2_two_pow, hf]
    by_cases h1 : mode = 1 <;> simp [h1]

theorem NTT._run.spec (hf : FillsPowers) (ht : TileComputes) (hc : ColumnsComputes) : NTT.Runs := by
  intro a s n mode b scale ⟨k, hk, hn⟩ hin hm hbm hs
  subst hn
  rw [Tested.test_ntt_model.test_run_launches_match_plan a s k mode b scale hk hm]
  exact NTT._run.plan_spec (NTT._build_table.spec hf) ht hc a s k mode b scale hk hin hm hbm hs

theorem NTT.forward.spec (hf : FillsPowers) (ht : TileComputes) (hc : ColumnsComputes) : NTT.Forwards := by
  intro a s n hn hin
  rw [Tested.test_ntt_model.test_methods_delegate_to_run.1]
  simpa using NTT._run.spec hf ht hc a s n 0 a 0 hn hin (by decide) (fun h => absurd h (by decide)) P_pos

theorem NTT.multiply.spec (hf : FillsPowers) (ht : TileComputes) (hc : ColumnsComputes) : NTT.Multiplies := by
  intro a s b scale n hn hin hb hs
  rw [Tested.test_ntt_model.test_methods_delegate_to_run.2]
  cases b with
  | none => simpa using NTT._run.spec hf ht hc a s n 2 a scale hn hin (by decide) (fun h => absurd h (by decide)) hs
  | some b' => simpa using NTT._run.spec hf ht hc a s n 1 b' scale hn hin (by decide) (fun _ => hb b' rfl) hs

theorem NTT.«__init__».spec (hf : FillsPowers) (ht : TileComputes) (hc : ColumnsComputes) :
    NTT.Forwards ∧ NTT.Multiplies :=
  ⟨NTT.forward.spec hf ht hc, NTT.multiply.spec hf ht hc⟩

end Tabai.Impl.ntt

theorem Tabai.ntt_correct : Tabai.Impl.ntt.NTT.Forwards ∧ Tabai.Impl.ntt.NTT.Multiplies :=
  Tested.test_ntt_kernels.test_ntt_matches_model Tested.test_ntt_model.test_reference_matches_lean_model
