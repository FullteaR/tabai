import Tabai.Ntt

namespace Tabai.Ntt

def lower (half t : Nat) : Nat := 2 * (t - t % half) + t % half

def butterfly (half t : Nat) : List Nat := [lower half t, lower half t + half]

def strided (size stride t : Nat) : List Nat := (List.range size).filter (fun x => x % stride == t)

def tileThreads (tile : Nat) : Nat := max 1 (tile / 2)

def tilePhases (s mode : Nat) : List (Nat → List Nat) :=
  let each := strided (2 ^ s) (tileThreads (2 ^ s))
  [each] ++ (List.range s).reverse.map (fun h => butterfly (2 ^ h)) ++
    (if mode = 0 then [] else [each] ++ (List.range s).map (fun h => butterfly (2 ^ h))) ++ [each]

def columnPhases (r : Nat) (inverse : Bool) : List (Nat → List Nat) :=
  let stages := if inverse then List.range r else (List.range r).reverse
  [strided 1024 512] ++ stages.map (fun m => butterfly (2 ^ (m + (10 - r)))) ++ [strided 1024 512]

def mixed (c g r H R F C : Nat) : Nat := C + 2 ^ c * (F + 2 ^ g * (R + 2 ^ r * H))

def columnIndex (logS r block x : Nat) : Nat :=
  mixed (10 - r) (logS - (10 - r)) r (block / 2 ^ (logS - (10 - r))) (x / 2 ^ (10 - r))
    (block % 2 ^ (logS - (10 - r))) (x % 2 ^ (10 - r))

def Exclusive (acc : Nat → List Nat) (threads size : Nat) : Prop :=
  ∀ t < threads, ∀ e ∈ acc t, e < size ∧ ∀ t' < threads, t' ≠ t → e ∉ acc t'

theorem lower_eq (half t : Nat) : lower half t = 2 * half * (t / half) + t % half := by
  have h := Nat.div_add_mod t half
  unfold lower
  rw [Nat.mul_assoc, show t - t % half = half * (t / half) by omega]

/- An index e = 2·half·q + ρ + δ·half of thread t = half·q + ρ (ρ < half, δ ≤ 1) gives back
   q = e / (2·half) and ρ = e % (2·half) % half, hence t. -/
theorem butterfly_decode (half t e : Nat) (hh : 0 < half) (he : e ∈ butterfly half t) :
    half * (e / (2 * half)) + e % (2 * half) % half = t := by
  have hρ : t % half < half := Nat.mod_lt t hh
  have hdecomp := Nat.div_add_mod t half
  have hrest : ∀ δ, δ ≤ 1 → e = 2 * half * (t / half) + (t % half + δ * half) →
      half * (e / (2 * half)) + e % (2 * half) % half = t := by
    intro δ hδ he'
    have hlt : t % half + δ * half < 2 * half := by
      rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hδ with h | h <;> subst h <;> omega
    rw [he', Nat.mul_add_div (by omega), Nat.div_eq_of_lt hlt, Nat.add_zero, Nat.mul_add_mod,
      Nat.mod_eq_of_lt hlt, Nat.add_mul_mod_self_right, Nat.mod_mod]
    exact hdecomp
  simp only [butterfly, List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · exact hrest 0 (by decide) (by rw [lower_eq]; omega)
  · exact hrest 1 (by decide) (by rw [lower_eq]; omega)

theorem butterfly_bound (half m t : Nat) (hh : 0 < half) (ht : t < half * m) :
    ∀ e ∈ butterfly half t, e < 2 * (half * m) := by
  have hq : t / half < m := (Nat.div_lt_iff_lt_mul hh).mpr (by rw [Nat.mul_comm]; exact ht)
  have hle : half * (t / half + 1) ≤ half * m := Nat.mul_le_mul_left half hq
  have hρ : t % half < half := Nat.mod_lt t hh
  intro e he
  simp only [butterfly, List.mem_cons, List.not_mem_nil, or_false] at he
  rw [Nat.mul_add, Nat.mul_one] at hle
  rcases he with rfl | rfl <;> rw [lower_eq, Nat.mul_assoc] <;> omega

theorem butterfly_exclusive (half m : Nat) (hh : 0 < half) :
    Exclusive (butterfly half) (half * m) (2 * (half * m)) := by
  intro t ht e he
  refine ⟨butterfly_bound half m t hh ht e he, fun t' _ hne he' => hne ?_⟩
  rw [← butterfly_decode half t' e hh he', butterfly_decode half t e hh he]

theorem strided_exclusive (size stride : Nat) : Exclusive (strided size stride) stride size := by
  intro t _ e he
  simp only [strided, List.mem_filter, List.mem_range, beq_iff_eq] at he
  refine ⟨he.1, fun t' _ hne he' => hne ?_⟩
  simp only [strided, List.mem_filter, List.mem_range, beq_iff_eq] at he'
  rw [← he'.2, he.2]

theorem pow_split (h s : Nat) (hs : h < s) : 2 ^ (s - 1) = 2 ^ h * 2 ^ (s - 1 - h) := by
  rw [← Nat.pow_add]; congr 1; omega

theorem tile_halves (s h : Nat) (hs : h < s) : Exclusive (butterfly (2 ^ h)) (tileThreads (2 ^ s)) (2 ^ s) := by
  have hhalf : 2 ^ s / 2 = 2 ^ (s - 1) :=
    Nat.div_eq_of_eq_mul_left (by decide) (by rw [← Nat.pow_succ]; congr 1; omega)
  have hthreads : tileThreads (2 ^ s) = 2 ^ h * 2 ^ (s - 1 - h) := by
    unfold tileThreads
    rw [hhalf, Nat.max_eq_right (Nat.two_pow_pos _), pow_split h s hs]
  have hsize : 2 ^ s = 2 * (2 ^ h * 2 ^ (s - 1 - h)) := by
    rw [← pow_split h s hs, ← Nat.pow_succ']; congr 1; omega
  rw [hthreads, hsize]
  exact butterfly_exclusive _ _ (Nat.two_pow_pos _)

theorem tilePhases_exclusive (s mode : Nat) :
    ∀ ph ∈ tilePhases s mode, Exclusive ph (tileThreads (2 ^ s)) (2 ^ s) := by
  have heach : Exclusive (strided (2 ^ s) (tileThreads (2 ^ s))) (tileThreads (2 ^ s)) (2 ^ s) :=
    strided_exclusive _ _
  intro ph hph
  simp only [tilePhases] at hph
  rcases List.mem_append.mp hph with h | h
  · rcases List.mem_append.mp h with h | h
    · rcases List.mem_append.mp h with h | h
      · rw [List.mem_singleton.mp h]; exact heach
      · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp h
        exact tile_halves s d (List.mem_range.mp (List.mem_reverse.mp hd))
    · split at h
      · exact absurd h List.not_mem_nil
      · rcases List.mem_append.mp h with h | h
        · rw [List.mem_singleton.mp h]; exact heach
        · obtain ⟨d, hd, rfl⟩ := List.mem_map.mp h
          exact tile_halves s d (List.mem_range.mp hd)
  · rw [List.mem_singleton.mp h]; exact heach

theorem column_halves (r m : Nat) (hr : r ≤ 10) (hm : m < r) :
    Exclusive (butterfly (2 ^ (m + (10 - r)))) 512 1024 := by
  have h512 : (512 : Nat) = 2 ^ (m + (10 - r)) * 2 ^ (9 - (m + (10 - r))) := by
    rw [← Nat.pow_add, show m + (10 - r) + (9 - (m + (10 - r))) = 9 by omega]
  have h1024 : (1024 : Nat) = 2 * 512 := rfl
  rw [h1024, h512]
  exact butterfly_exclusive _ _ (Nat.two_pow_pos _)

theorem columnPhases_exclusive (r : Nat) (inverse : Bool) (hr : r ≤ 10) :
    ∀ ph ∈ columnPhases r inverse, Exclusive ph 512 1024 := by
  intro ph hph
  simp only [columnPhases] at hph
  rcases List.mem_append.mp hph with h | h
  · rcases List.mem_append.mp h with h | h
    · rw [List.mem_singleton.mp h]; exact strided_exclusive _ _
    · obtain ⟨m, hm, rfl⟩ := List.mem_map.mp h
      split at hm
      · exact column_halves r m hr (List.mem_range.mp hm)
      · exact column_halves r m hr (List.mem_range.mp (List.mem_reverse.mp hm))
  · rw [List.mem_singleton.mp h]; exact strided_exclusive _ _

theorem mix_lt (a b m n : Nat) (ha : a < m) (hb : b < n) : a + m * b < m * n := by
  have : m * (b + 1) ≤ m * n := Nat.mul_le_mul_left m hb
  rw [Nat.mul_add, Nat.mul_one] at this
  omega

theorem mix_decode (a b m : Nat) (ha : a < m) : (a + m * b) % m = a ∧ (a + m * b) / m = b := by
  have hm : 0 < m := by omega
  refine ⟨?_, ?_⟩
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha]
  · rw [Nat.add_mul_div_left _ _ hm, Nat.div_eq_of_lt ha, Nat.zero_add]

/- mixed reads C, F, R, H as the digits of radices 2^c, 2^g, 2^r: each digit is a remainder
   and the rest a quotient, so equal values have equal digits. -/
theorem mixed_injective (c g r H R F C H' R' F' C' : Nat) (hC : C < 2 ^ c) (hF : F < 2 ^ g) (hR : R < 2 ^ r)
    (hC' : C' < 2 ^ c) (hF' : F' < 2 ^ g) (hR' : R' < 2 ^ r)
    (h : mixed c g r H R F C = mixed c g r H' R' F' C') : H = H' ∧ R = R' ∧ F = F' ∧ C = C' := by
  unfold mixed at h
  have d1 := mix_decode C (F + 2 ^ g * (R + 2 ^ r * H)) _ hC
  have d1' := mix_decode C' (F' + 2 ^ g * (R' + 2 ^ r * H')) _ hC'
  rw [h] at d1
  have hX : F + 2 ^ g * (R + 2 ^ r * H) = F' + 2 ^ g * (R' + 2 ^ r * H') := d1.2.symm.trans d1'.2
  have d2 := mix_decode F (R + 2 ^ r * H) _ hF
  have d2' := mix_decode F' (R' + 2 ^ r * H') _ hF'
  rw [hX] at d2
  have hY : R + 2 ^ r * H = R' + 2 ^ r * H' := d2.2.symm.trans d2'.2
  have d3 := mix_decode R H _ hR
  have d3' := mix_decode R' H' _ hR'
  rw [hY] at d3
  exact ⟨d3.2.symm.trans d3'.2, d3.1.symm.trans d3'.1, d2.1.symm.trans d2'.1, d1.1.symm.trans d1'.1⟩

theorem column_rows (r x : Nat) (hr : r ≤ 10) (hx : x < 1024) : x / 2 ^ (10 - r) < 2 ^ r := by
  apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr
  rw [← Nat.pow_add, show r + (10 - r) = 10 by omega]
  exact hx

theorem columnIndex_injective (logS r block x block' x' : Nat) (hr : r ≤ 10) (hx : x < 1024) (hx' : x' < 1024)
    (h : columnIndex logS r block x = columnIndex logS r block' x') : block = block' ∧ x = x' := by
  unfold columnIndex at h
  obtain ⟨hH, hR, hF, hC⟩ := mixed_injective _ _ _ _ _ _ _ _ _ _ _ (Nat.mod_lt _ (Nat.two_pow_pos _))
    (Nat.mod_lt _ (Nat.two_pow_pos _)) (column_rows r x hr hx) (Nat.mod_lt _ (Nat.two_pow_pos _))
    (Nat.mod_lt _ (Nat.two_pow_pos _)) (column_rows r x' hr hx') h
  refine ⟨?_, ?_⟩
  · rw [← Nat.div_add_mod block (2 ^ (logS - (10 - r))), ← Nat.div_add_mod block' (2 ^ (logS - (10 - r))), hH, hF]
  · rw [← Nat.div_add_mod x (2 ^ (10 - r)), ← Nat.div_add_mod x' (2 ^ (10 - r)), hR, hC]

theorem columnIndex_bound (logN logS r block x : Nat) (hS : 10 ≤ logS) (hr : r ≤ 10) (hN : logS + r ≤ logN)
    (hblock : block < 2 ^ (logN - 10)) (hx : x < 1024) : columnIndex logS r block x < 2 ^ logN := by
  have hH : block / 2 ^ (logS - (10 - r)) < 2 ^ (logN - logS - r) := by
    apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr
    rw [← Nat.pow_add, show logN - logS - r + (logS - (10 - r)) = logN - 10 by omega]
    exact hblock
  have hY := mix_lt _ _ _ _ (column_rows r x hr hx) hH
  have hX := mix_lt _ _ _ _ (Nat.mod_lt block (Nat.two_pow_pos (logS - (10 - r)))) hY
  have hE := mix_lt _ _ _ _ (Nat.mod_lt x (Nat.two_pow_pos (10 - r))) hX
  have hn : 2 ^ (10 - r) * (2 ^ (logS - (10 - r)) * (2 ^ r * 2 ^ (logN - logS - r))) = 2 ^ logN := by
    rw [← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add]; congr 1; omega
  unfold columnIndex mixed
  exact hn ▸ hE

end Tabai.Ntt
