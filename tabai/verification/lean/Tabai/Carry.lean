import Tabai.Limbs

namespace Tabai.Carry

def block : Nat := 256

def carryState (s : Nat) : Nat := if s > B - 1 then 2 else if s = B - 1 then 1 else 0

def subState (x y : Nat) : Nat := if x < y then 2 else if x = y then 1 else 0

def combine (x y : Nat) : Nat := if y = 1 then x else y

def fold (st : Nat) (l : List Nat) : Nat := l.foldl combine st

def resolved (s : Nat) : Nat := if s = 1 then 0 else s

def incoming (states : List Nat) (b : Nat) : Nat := resolved (fold 1 (states.take b))

def published (states : List Nat) (b : Nat) : Nat :=
  if states.getD b 0 = 1 then incoming states b else states.getD b 0

def carryOf (st : Nat) : Nat := if st = 2 then 1 else 0

def chainGo (isSub : Bool) : Nat → List Nat → List Nat → List Nat
  | st, l :: ls, s :: ss =>
    (if st = 2 then (l + if isSub then B - 1 else 1) % B else l) :: chainGo isSub (combine st s) ls ss
  | _, _, _ => []

def chainResult (isSub : Bool) (limbs states : List Nat) : List Nat := chainGo isSub 1 limbs states

def carryOut (states : List Nat) : Bool := fold 1 states = 2

def limbIndex (b overlap t : Nat) : Int := (b : Int) * (block - overlap : Nat) + t - overlap

theorem combine_assoc (x y z : Nat) : combine (combine x y) z = combine x (combine y z) := by
  unfold combine
  by_cases hz : z = 1 <;> by_cases hy : y = 1 <;> simp [hz, hy]

theorem fold_append (st : Nat) (l m : List Nat) : fold st (l ++ m) = fold (fold st l) m := by
  simp [fold, List.foldl_append]

theorem published_eq (states : List Nat) (b : Nat) (hb : b < states.length) (h : ∀ s ∈ states, s ≤ 2) :
    published states b = resolved (fold 1 (states.take (b + 1))) := by
  have hg : states.getD b 0 = states[b] := by simp [List.getD_eq_getElem?_getD, hb]
  have htake : states.take (b + 1) = states.take b ++ [states[b]] := by
    rw [List.take_add_one, List.getElem?_eq_getElem hb]; rfl
  have hle : states[b] ≤ 2 := h _ (List.getElem_mem hb)
  rw [htake, fold_append]
  unfold published incoming
  simp only [hg, fold, List.foldl_cons, List.foldl_nil]
  unfold combine resolved
  by_cases h1 : states[b] = 1 <;> simp [h1]

theorem fold_cons (st x : Nat) (xs : List Nat) : fold st (x :: xs) = fold (combine st x) xs := rfl

theorem step_add (st x : Nat) (hx : x ≤ 2 * (B - 1)) :
    (if st = 2 then (x % B + 1) % B else x % B) + B * carryOf (combine st (carryState x)) = x + carryOf st := by
  unfold carryOf combine carryState
  simp only [B, Nat.reducePow, Nat.reduceSub, Nat.reduceMul] at *
  by_cases h1 : 4294967295 < x <;> by_cases h2 : x = 4294967295 <;> by_cases hs : st = 2 <;>
    simp [h1, h2, hs] <;> omega

theorem chainGo_add (st : Nat) (s : List Nat) (hs : ∀ x ∈ s, x ≤ 2 * (B - 1)) :
    val (chainGo false st (s.map (· % B)) (s.map carryState)) +
        (if fold st (s.map carryState) = 2 then B ^ s.length else 0) = val s + carryOf st := by
  induction s generalizing st with
  | nil => simp [chainGo, fold, val, carryOf]
  | cons x xs ih =>
    have ih' := ih (combine st (carryState x)) (fun y hy => hs y (List.mem_cons_of_mem _ hy))
    have key := step_add st x (hs x (List.mem_cons_self ..))
    simp only [List.map_cons, chainGo, Bool.false_eq_true, ↓reduceIte, val, fold_cons, List.length_cons]
    have hif : (if fold (combine st (carryState x)) (List.map carryState xs) = 2 then B ^ (xs.length + 1) else 0) =
        B * (if fold (combine st (carryState x)) (List.map carryState xs) = 2 then B ^ xs.length else 0) := by
      split <;> simp [Nat.pow_succ, Nat.mul_comm]
    rw [hif]
    generalize (if fold (combine st (carryState x)) (List.map carryState xs) = 2 then B ^ xs.length else 0) = E
      at ih' ⊢
    generalize val (chainGo false (combine st (carryState x)) (List.map (· % B) xs) (List.map carryState xs)) = R
      at ih' ⊢
    generalize (if st = 2 then (x % B + 1) % B else x % B) = r at key ⊢
    generalize carryOf (combine st (carryState x)) = c' at key ih'
    simp only [B, Nat.reducePow] at key ⊢
    omega

theorem chain_add (s : List Nat) (hs : ∀ x ∈ s, x ≤ 2 * (B - 1)) :
    val (chainResult false (s.map (· % B)) (s.map carryState)) +
        (if carryOut (s.map carryState) then B ^ s.length else 0) = val s := by
  have := chainGo_add 1 s hs
  simp only [carryOf, show (1 : Nat) ≠ 2 by decide, ↓reduceIte, Nat.add_zero] at this
  simpa [chainResult, carryOut] using this

theorem step_sub (st x y : Nat) (hx : x < B) (hy : y < B) :
    (if st = 2 then ((x + B - y) % B + (B - 1)) % B else (x + B - y) % B) + y + carryOf st =
      x + B * carryOf (combine st (subState x y)) := by
  unfold carryOf combine subState
  simp only [B, Nat.reducePow, Nat.reduceSub] at *
  by_cases h1 : x < y <;> by_cases h2 : x = y <;> by_cases hs : st = 2 <;> simp [h1, h2, hs] <;> omega

theorem chainGo_sub (st : Nat) (a b : List Nat) (hlen : a.length = b.length) (ha : ∀ x ∈ a, x < B)
    (hb : ∀ x ∈ b, x < B) :
    val (chainGo true st (List.zipWith (fun x y => (x + B - y) % B) a b) (List.zipWith subState a b)) +
        val b + carryOf st =
      val a + (if fold st (List.zipWith subState a b) = 2 then B ^ a.length else 0) := by
  induction a generalizing b st with
  | nil =>
    cases b with
    | nil => simp [chainGo, fold, val, carryOf]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases b with
    | nil => simp at hlen
    | cons y ys =>
      have ih' := ih (combine st (subState x y)) ys (by simpa using hlen)
        (fun z hz => ha z (List.mem_cons_of_mem _ hz)) (fun z hz => hb z (List.mem_cons_of_mem _ hz))
      have key := step_sub st x y (ha x (List.mem_cons_self ..)) (hb y (List.mem_cons_self ..))
      simp only [List.zipWith_cons_cons, chainGo, ↓reduceIte, val, fold_cons, List.length_cons]
      generalize val (chainGo true (combine st (subState x y)) (List.zipWith (fun x y => (x + B - y) % B) xs ys)
        (List.zipWith subState xs ys)) = R at ih' ⊢
      generalize (if st = 2 then ((x + B - y) % B + (B - 1)) % B else (x + B - y) % B) = r at key ⊢
      generalize carryOf (combine st (subState x y)) = c' at key ih'
      generalize val ys = V at ih' ⊢
      generalize val xs = X at ih' ⊢
      by_cases h : fold (combine st (subState x y)) (List.zipWith subState xs ys) = 2
      · simp only [h, ↓reduceIte] at ih' ⊢
        rw [Nat.pow_succ]
        generalize B ^ xs.length = Q at ih' ⊢
        simp only [B, Nat.reducePow] at key ⊢
        omega
      · simp only [h, ↓reduceIte, Nat.add_zero] at ih' ⊢
        simp only [B, Nat.reducePow] at key ⊢
        omega

theorem chain_sub (a b : List Nat) (hlen : a.length = b.length) (ha : ∀ x ∈ a, x < B) (hb : ∀ x ∈ b, x < B) :
    val (chainResult true (List.zipWith (fun x y => (x + B - y) % B) a b) (List.zipWith subState a b)) + val b =
      val a + (if carryOut (List.zipWith subState a b) then B ^ a.length else 0) := by
  have := chainGo_sub 1 a b hlen ha hb
  simp only [carryOf, show (1 : Nat) ≠ 2 by decide, ↓reduceIte, Nat.add_zero] at this
  simpa [chainResult, carryOut] using this

theorem limbIndex_owner (i overlap : Nat) :
    limbIndex (i / (block - overlap)) overlap (i % (block - overlap) + overlap) = i := by
  unfold limbIndex
  have := Nat.div_add_mod i (block - overlap)
  have h : ((i / (block - overlap) * (block - overlap) + i % (block - overlap) : Nat) : Int) = i := by
    rw [Nat.mul_comm] at this; rw [this]
  push_cast at h ⊢
  omega

theorem limbIndex_injective (b b' overlap t t' : Nat) (ho : overlap < block) (ht : overlap ≤ t) (ht2 : t < block)
    (ht' : overlap ≤ t') (ht2' : t' < block) (h : limbIndex b overlap t = limbIndex b' overlap t') :
    b = b' ∧ t = t' := by
  unfold limbIndex at h
  have hw0 : 0 < block - overlap := by omega
  have hr : t - overlap < block - overlap ∧ t' - overlap < block - overlap := by omega
  generalize block - overlap = w at h hw0 hr
  have hbw : ((b * w : Nat) : Int) = (b : Int) * w := by norm_cast
  have hbw' : ((b' * w : Nat) : Int) = (b' : Int) * w := by norm_cast
  have e : b * w + (t - overlap) = b' * w + (t' - overlap) := by omega
  have hq : (b * w + (t - overlap)) / w = b := by
    rw [Nat.mul_comm, Nat.mul_add_div hw0, Nat.div_eq_of_lt hr.1, Nat.add_zero]
  have hq' : (b' * w + (t' - overlap)) / w = b' := by
    rw [Nat.mul_comm, Nat.mul_add_div hw0, Nat.div_eq_of_lt hr.2, Nat.add_zero]
  have hb : b = b' := by rw [← hq, ← hq', e]
  subst hb
  exact ⟨rfl, by omega⟩

theorem limbIndex_covers (i n overlap : Nat) (ho : overlap < block) (hi : i < n) :
    i / (block - overlap) < (n + (block - overlap) - 1) / (block - overlap) := by
  have hw : 0 < block - overlap := by omega
  generalize block - overlap = w at hw ⊢
  rw [Nat.div_lt_iff_lt_mul hw]
  have h1 := Nat.div_add_mod (n + w - 1) w
  have h2 := Nat.mod_lt (n + w - 1) hw
  rw [Nat.mul_comm] at h1
  omega

end Tabai.Carry
