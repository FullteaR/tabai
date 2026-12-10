import Tabai.Poly

namespace Tabai.Ntt

open Tabai.Goldilocks

def forwardStages (p : Nat × Nat) : List Nat := (List.range p.2).reverse.map (p.1 + ·)

def inverseStages (p : Nat × Nat) : List Nat := (List.range p.2).map (p.1 + ·)

def Valid (k : Nat) (p : Nat × Nat) : Bool := 10 ≤ p.1 && 1 ≤ p.2 && p.2 ≤ 10 && p.1 + p.2 ≤ k

theorem passes_forward :
    ∀ k < 32, (columnPasses (2 ^ k)).reverse.flatMap forwardStages ++ (List.range (min k 10)).reverse =
      (List.range k).reverse := by
  decide +kernel

theorem passes_inverse :
    ∀ k < 32, List.range (min k 10) ++ (columnPasses (2 ^ k)).flatMap inverseStages = List.range k := by
  decide +kernel

theorem passes_valid : ∀ k < 32, (columnPasses (2 ^ k)).all (Valid k) = true := by
  decide +kernel

theorem difStages_nil (n w : Nat) (x : List Nat) : difStages n w [] x = x := rfl

theorem ditStages_nil (n w : Nat) (x : List Nat) : ditStages n w [] x = x := rfl

theorem columns_false (n root : Nat) (p : Nat × Nat) (x : List Nat) :
    columns n root p.1 p.2 false x = difStages n root (forwardStages p) x := rfl

theorem columns_true (n root : Nat) (p : Nat × Nat) (x : List Nat) :
    columns n root p.1 p.2 true x = ditStages n root (inverseStages p) x := rfl

theorem difStages_cons (n w d : Nat) (ds x : List Nat) :
    difStages n w (d :: ds) x = difStages n w ds (difStage n w d x) := rfl

theorem ditStages_cons (n w d : Nat) (ds x : List Nat) :
    ditStages n w (d :: ds) x = ditStages n w ds (ditStage n w d x) := rfl

theorem difStage_length (n w d : Nat) (x : List Nat) : (difStage n w d x).length = x.length := by
  simp [difStage]

theorem ditStage_length (n w d : Nat) (x : List Nat) : (ditStage n w d x).length = x.length := by
  simp [ditStage]

theorem difStages_length (n w : Nat) (ds x : List Nat) : (difStages n w ds x).length = x.length := by
  induction ds generalizing x with
  | nil => rfl
  | cons d ds ih => rw [difStages_cons]; exact (ih (difStage n w d x)).trans (difStage_length n w d x)

theorem ditStages_length (n w : Nat) (ds x : List Nat) : (ditStages n w ds x).length = x.length := by
  induction ds generalizing x with
  | nil => rfl
  | cons d ds ih => rw [ditStages_cons]; exact (ih (ditStage n w d x)).trans (ditStage_length n w d x)

theorem pointwise_length (f factor : List Nat) (scale : Nat) : (pointwise f factor scale).length = f.length := by
  simp [pointwise]

theorem difStage_lt (n w d : Nat) (x : List Nat) : ∀ v ∈ difStage n w d x, v < P := by
  intro v hv
  simp only [difStage, List.mem_map, List.mem_range] at hv
  obtain ⟨i, -, rfl⟩ := hv
  split <;> exact Nat.mod_lt _ P_pos

theorem ditStage_lt (n w d : Nat) (x : List Nat) : ∀ v ∈ ditStage n w d x, v < P := by
  intro v hv
  simp only [ditStage, List.mem_map, List.mem_range] at hv
  obtain ⟨i, -, rfl⟩ := hv
  split <;> exact Nat.mod_lt _ P_pos

theorem difStages_lt (n w : Nat) (ds x : List Nat) (h : ∀ v ∈ x, v < P) : ∀ v ∈ difStages n w ds x, v < P := by
  induction ds generalizing x with
  | nil => exact h
  | cons d ds ih => rw [difStages_cons]; exact ih (difStage n w d x) (difStage_lt n w d x)

theorem ditStages_lt (n w : Nat) (ds x : List Nat) (h : ∀ v ∈ x, v < P) : ∀ v ∈ ditStages n w ds x, v < P := by
  induction ds generalizing x with
  | nil => exact h
  | cons d ds ih => rw [ditStages_cons]; exact ih (ditStage n w d x) (ditStage_lt n w d x)

theorem pointwise_lt (f factor : List Nat) (scale : Nat) : ∀ v ∈ pointwise f factor scale, v < P := by
  intro v hv
  simp only [pointwise, List.mem_map, List.mem_range] at hv
  obtain ⟨i, -, rfl⟩ := hv
  exact Nat.mod_lt _ P_pos

theorem difStages_append (n w : Nat) (ds es x : List Nat) :
    difStages n w (ds ++ es) x = difStages n w es (difStages n w ds x) := by
  simp [difStages, List.foldl_append]

theorem ditStages_append (n w : Nat) (ds es x : List Nat) :
    ditStages n w (ds ++ es) x = ditStages n w es (ditStages n w ds x) := by
  simp [ditStages, List.foldl_append]

theorem two_pow_double (d : Nat) : 2 * 2 ^ d = 2 ^ (d + 1) := by rw [Nat.pow_succ, Nat.mul_comm]

/- A tile of 2^S points with root^(2^k / 2^S) uses, at stage d < S, the exponent
   e * 2^(S-d-1) of that root, which is e * 2^(k-S) * 2^(S-d-1) = e * 2^(k-d-1) of root:
   the twiddle a 2^k-point stage d uses. -/
theorem tile_twiddle (root e d S k : Nat) (hd : d < S) (hS : S ≤ k) :
    powMod (powMod root (2 ^ k / 2 ^ S) P) (e * (2 ^ S / (2 * 2 ^ d))) P =
      powMod root (e * (2 ^ k / (2 * 2 ^ d))) P := by
  rw [powMod_spec, powMod_spec, powMod_spec, ← Nat.pow_mod, ← Nat.pow_mul, two_pow_double,
    Nat.pow_div hS (by decide), Nat.pow_div (by omega) (by decide), Nat.pow_div (by omega) (by decide),
    Nat.mul_left_comm, ← Nat.pow_add, show k - S + (S - (d + 1)) = k - (d + 1) by omega]

theorem difStage_tile (root d S k : Nat) (x : List Nat) (hd : d < S) (hS : S ≤ k) :
    difStage (2 ^ S) (powMod root (2 ^ k / 2 ^ S) P) d x = difStage (2 ^ k) root d x := by
  simp only [difStage]
  refine List.map_congr_left (fun i _ => ?_)
  split
  · rfl
  · rw [tile_twiddle root _ d S k hd hS]

theorem ditStage_tile (root d S k : Nat) (x : List Nat) (hd : d < S) (hS : S ≤ k) :
    ditStage (2 ^ S) (powMod root (2 ^ k / 2 ^ S) P) d x = ditStage (2 ^ k) root d x := by
  simp only [ditStage]
  refine List.map_congr_left (fun i _ => ?_)
  rw [tile_twiddle root _ d S k hd hS]

theorem difStages_tile (root S k : Nat) (hS : S ≤ k) (ds x : List Nat) (hd : ∀ d ∈ ds, d < S) :
    difStages (2 ^ S) (powMod root (2 ^ k / 2 ^ S) P) ds x = difStages (2 ^ k) root ds x := by
  induction ds generalizing x with
  | nil => rw [difStages_nil, difStages_nil]
  | cons d ds ih =>
    rw [difStages_cons, difStages_cons, difStage_tile root d S k x (hd d (List.mem_cons_self ..)) hS]
    exact ih _ (fun d' h => hd d' (List.mem_cons_of_mem _ h))

theorem ditStages_tile (root S k : Nat) (hS : S ≤ k) (ds x : List Nat) (hd : ∀ d ∈ ds, d < S) :
    ditStages (2 ^ S) (powMod root (2 ^ k / 2 ^ S) P) ds x = ditStages (2 ^ k) root ds x := by
  induction ds generalizing x with
  | nil => rw [ditStages_nil, ditStages_nil]
  | cons d ds ih =>
    rw [ditStages_cons, ditStages_cons, ditStage_tile root d S k x (hd d (List.mem_cons_self ..)) hS]
    exact ih _ (fun d' h => hd d' (List.mem_cons_of_mem _ h))

theorem tile_size (k : Nat) : min (2 ^ k) tile = 2 ^ min k 10 := by
  rw [show tile = 2 ^ 10 by rfl]
  rcases Nat.le_total k 10 with h | h
  · rw [Nat.min_eq_left h, Nat.min_eq_left (Nat.pow_le_pow_right (by decide) h)]
  · rw [Nat.min_eq_right h, Nat.min_eq_right (Nat.pow_le_pow_right (by decide) h)]

theorem tileTransform_eq (k root rootInv mode : Nat) (b : List Nat) (scale : Nat) (x : List Nat) :
    tileTransform (min (2 ^ k) tile) (powMod root (2 ^ k / min (2 ^ k) tile) P)
        (powMod rootInv (2 ^ k / min (2 ^ k) tile) P) mode b scale x =
      let f := difStages (2 ^ k) root (List.range (min k 10)).reverse x
      if mode = 0 then f
      else ditStages (2 ^ k) rootInv (List.range (min k 10)) (pointwise f (if mode = 1 then b else f) scale) := by
  have hS : min k 10 ≤ k := Nat.min_le_left k 10
  rw [tile_size, tileTransform, Nat.log2_two_pow,
    difStages_tile root _ k hS _ _ (fun d h => by simpa using h),
    ditStages_tile rootInv _ k hS _ _ (fun d h => by simpa using h)]

theorem forward_split (k root : Nat) (hk : k < 32) (x : List Nat) :
    difStages (2 ^ k) root (List.range (min k 10)).reverse
        (difStages (2 ^ k) root ((columnPasses (2 ^ k)).reverse.flatMap forwardStages) x) =
      forward (2 ^ k) root x := by
  rw [← difStages_append, passes_forward k hk, forward, Nat.log2_two_pow]

theorem inverse_split (k root : Nat) (hk : k < 32) (x : List Nat) :
    ditStages (2 ^ k) root ((columnPasses (2 ^ k)).flatMap inverseStages)
        (ditStages (2 ^ k) root (List.range (min k 10)) x) =
      ditStages (2 ^ k) root (List.range k) x := by
  rw [← ditStages_append, passes_inverse k hk]

theorem rootOfUnity_lt (n : Nat) : rootOfUnity n < P := by
  rw [rootOfUnity, powMod_spec]; exact Nat.mod_lt _ P_pos

theorem rootOfUnityInv_lt (n : Nat) : rootOfUnityInv n < P := by
  rw [rootOfUnityInv, powMod_spec]; exact Nat.mod_lt _ P_pos

theorem loadAll_length (a : List Nat) (s : Option (List Nat)) (n : Nat) (h : s = none → n ≤ a.length) :
    (loadAll a s n).length = n := by
  cases s with
  | none => simp [loadAll, h rfl]
  | some s => simp [loadAll]

theorem loadAll_lt (a : List Nat) (s : Option (List Nat)) (n : Nat) (h : s = none → ∀ v ∈ a.take n, v < P)
    (hs : ∀ s', s = some s' → IsLimbs s') : ∀ v ∈ loadAll a s n, v < P := by
  cases s with
  | none => exact h rfl
  | some s =>
    intro v hv
    simp only [loadAll, List.mem_map, List.mem_range] at hv
    obtain ⟨i, -, rfl⟩ := hv
    rw [List.getD_eq_getElem?_getD]
    cases hi : (chunks16 s)[i]? with
    | none => exact P_pos
    | some c =>
      have := Tabai.Poly.chunks16_bound s (hs s rfl) c (List.mem_of_getElem? hi)
      rw [Option.getD_some, P_eq]; omega

end Tabai.Ntt
