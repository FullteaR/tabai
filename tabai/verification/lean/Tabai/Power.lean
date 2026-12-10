import Tabai.Basic

namespace Tabai.Power

def windowLimits : List Nat := [8, 24, 70, 196, 540, 1792, 4608]

def windowSize (len : Nat) : Nat := 1 + (windowLimits.filter (· < len)).length

theorem windowSize_le (len : Nat) : windowSize len ≤ 8 := by
  have := List.length_filter_le (· < len) windowLimits
  simp only [windowSize, windowLimits, List.length_cons, List.length_nil] at *
  omega

def bits (e : Nat) : List Bool :=
  if e < 2 then [decide (e = 1)] else bits (e / 2) ++ [decide (e % 2 = 1)]
termination_by e
decreasing_by omega

def stripZeros : List Bool → List Bool
  | [] => []
  | b :: bs => if b = false ∧ stripZeros bs = [] then [] else b :: stripZeros bs

def bitsValue : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 2 ^ bs.length else 0) + bitsValue bs

def oddPower {α} (mul : α → α → α) (base : α) : Nat → α
  | 0 => base
  | i + 1 => mul (oddPower mul base i) (mul base base)

def squareTimes {α} (mul : α → α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => squareTimes mul n (mul x x)

def loop {α} (mul : α → α → α) (pow : Nat → α) (k : Nat) :
    Nat → List Bool → Option α → Option α
  | 0, _, r => r
  | _, [], r => r
  | fuel + 1, false :: rest, r => loop mul pow k fuel rest (r.map fun x => mul x x)
  | fuel + 1, true :: rest, r =>
    let w := stripZeros ((true :: rest).take k)
    let p := pow (bitsValue w / 2)
    let r' := match r with
      | none => p
      | some x => mul (squareTimes mul w.length x) p
    loop mul pow k fuel ((true :: rest).drop w.length) (some r')

def slidingWindow {α} (mul : α → α → α) (base : α) (exp : Nat) : Option α :=
  let bs := bits exp
  loop mul (oddPower mul base) (windowSize bs.length) bs.length bs none

def npow {β} (op : β → β → β) (one : β) (x : β) : Nat → β
  | 0 => one
  | n + 1 => op (npow op one x n) x

theorem bitsValue_append (l t : List Bool) :
    bitsValue (l ++ t) = bitsValue l * 2 ^ t.length + bitsValue t := by
  induction l with
  | nil => simp [bitsValue]
  | cons b l ih =>
    cases b <;> simp [bitsValue, ih, Nat.pow_add] <;> grind

theorem bitsValue_bits (e : Nat) : bitsValue (bits e) = e := by
  induction e using Nat.strongRecOn with
  | ind e ih =>
    rw [bits]
    split
    · rcases (by omega : e = 0 ∨ e = 1) with h | h <;> simp [h, bitsValue]
    · rw [bitsValue_append, ih (e / 2) (by omega)]
      by_cases h : e % 2 = 1 <;> simp [h, bitsValue] <;> omega

theorem stripZeros_prefix (l : List Bool) : ∃ t, l = stripZeros l ++ t := by
  induction l with
  | nil => exact ⟨[], rfl⟩
  | cons b bs ih =>
    obtain ⟨t, ht⟩ := ih
    unfold stripZeros
    split
    · exact ⟨b :: bs, rfl⟩
    · exact ⟨t, by simp [← ht]⟩

theorem stripZeros_true (l : List Bool) : stripZeros (true :: l) = true :: stripZeros l := by
  simp [stripZeros]

theorem stripZeros_odd (l : List Bool) (h : stripZeros l ≠ []) :
    bitsValue (stripZeros l) % 2 = 1 := by
  induction l with
  | nil => simp [stripZeros] at h
  | cons b bs ih =>
    unfold stripZeros at h ⊢
    split at h
    · exact absurd rfl h
    · rename_i hc
      simp only [hc, ite_false, bitsValue]
      by_cases hs : stripZeros bs = []
      · have hb : b = true := by cases b <;> simp_all
        simp [hs, hb, bitsValue]
      · have := ih hs
        have hlen : 0 < (stripZeros bs).length := List.length_pos_iff.mpr hs
        have h2 : 2 ^ (stripZeros bs).length % 2 = 0 := by
          rw [show (stripZeros bs).length = (stripZeros bs).length - 1 + 1 by omega, Nat.pow_succ]
          simp
        cases b <;> simp <;> omega

section Monoid

variable {α β : Type} (mul : α → α → α) (f : α → β) (op : β → β → β) (one : β)
  (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
  (one_right : ∀ x, op x one = x) (hf : ∀ x y, f (mul x y) = op (f x) (f y))

include assoc one_right in
theorem npow_add (g : β) (m n : Nat) : npow op one g (m + n) = op (npow op one g m) (npow op one g n) := by
  induction n with
  | zero => simp [npow, one_right]
  | succ n ih =>
    show op (npow op one g (m + n)) g = op (npow op one g m) (op (npow op one g n) g)
    rw [ih, assoc]

include assoc one_right hf in
theorem squareTimes_spec (g : β) (n : Nat) : ∀ x E, f x = npow op one g E →
    f (squareTimes mul n x) = npow op one g (E * 2 ^ n) := by
  induction n with
  | zero => intro x E h; simpa [squareTimes] using h
  | succ n ih =>
    intro x E h
    rw [squareTimes, ih (mul x x) (E + E) (by rw [hf, h, npow_add op one assoc one_right])]
    congr 1
    grind

include assoc one_left one_right hf in
theorem oddPower_spec (base : α) (i : Nat) :
    f (oddPower mul base i) = npow op one (f base) (2 * i + 1) := by
  induction i with
  | zero => simp [oddPower, npow, one_left]
  | succ i ih =>
    rw [oddPower, hf, ih, hf, show 2 * (i + 1) + 1 = (2 * i + 1) + 2 by omega,
        npow_add op one assoc one_right]
    simp [npow, one_left, assoc]

def Rep (g : β) : Option α → Nat → Prop
  | none, E => E = 0
  | some x, E => f x = npow op one g E

include assoc one_right hf in
theorem loop_spec (g : β) (pow : Nat → α) (hpow : ∀ i, f (pow i) = npow op one g (2 * i + 1))
    (k : Nat) (hk : 1 ≤ k) (fuel : Nat) : ∀ bs r E, bs.length ≤ fuel → Rep f op one g r E →
      Rep f op one g (loop mul pow k fuel bs r) (E * 2 ^ bs.length + bitsValue bs) := by
  induction fuel with
  | zero =>
    intro bs r E hlen hr
    have : bs = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst this
    simpa [loop, bitsValue] using hr
  | succ fuel ih =>
    intro bs r E hlen hr
    match bs with
    | [] => simpa [loop, bitsValue] using hr
    | false :: rest =>
      simp only [loop]
      have hr' : Rep f op one g (r.map fun x => mul x x) (E + E) := by
        cases r with
        | none => simp only [Rep] at hr ⊢; simp [hr]
        | some x => simp only [Rep, Option.map] at hr ⊢; rw [hf, hr, npow_add op one assoc one_right]
      have := ih rest _ (E + E) (by simp at hlen; omega) hr'
      have heq : E * 2 ^ (false :: rest).length + bitsValue (false :: rest)
          = (E + E) * 2 ^ rest.length + bitsValue rest := by
        simp only [List.length_cons, bitsValue]; simp; grind
      rw [heq]; exact this
    | true :: rest =>
      simp only [loop]
      obtain ⟨t, ht⟩ := stripZeros_prefix ((true :: rest).take k)
      have htake : (true :: rest).take k = true :: rest.take (k - 1) := by
        rw [show k = (k - 1) + 1 by omega, List.take_succ_cons]; simp
      generalize hw : stripZeros ((true :: rest).take k) = w at ht
      have hw1 : w = true :: stripZeros (rest.take (k - 1)) := by rw [← hw, htake, stripZeros_true]
      have hodd : bitsValue w % 2 = 1 := by
        rw [← hw]; exact stripZeros_odd _ (by rw [htake, stripZeros_true]; simp)
      have hsplit : true :: rest = w ++ (t ++ (true :: rest).drop k) := by
        rw [← List.append_assoc, ← ht, List.take_append_drop]
      have hdrop : (true :: rest).drop w.length = t ++ (true :: rest).drop k := by
        conv => lhs; rw [hsplit]
        simp
      have hwlen : 1 ≤ w.length := by rw [hw1]; simp
      have hp : f (pow (bitsValue w / 2)) = npow op one g (bitsValue w) := by
        rw [hpow]; congr 1; omega
      have hr' : Rep f op one g (some (match (generalizing := false) r with
          | none => pow (bitsValue w / 2)
          | some x => mul (squareTimes mul w.length x) (pow (bitsValue w / 2))))
          (E * 2 ^ w.length + bitsValue w) := by
        cases r with
        | none => simp only [Rep] at hr ⊢; rw [hr]; simpa using hp
        | some x =>
          simp only [Rep] at hr ⊢
          rw [hf, squareTimes_spec mul f op one assoc one_right hf g _ x E hr, hp,
            ← npow_add op one assoc one_right]
      have hlen' : ((true :: rest).drop w.length).length ≤ fuel := by
        simp at hlen ⊢; omega
      have := ih _ _ _ hlen' hr'
      rw [hdrop] at this ⊢
      have hv : bitsValue (true :: rest) = bitsValue w * 2 ^ (t ++ (true :: rest).drop k).length
          + bitsValue (t ++ (true :: rest).drop k) := by
        rw [← bitsValue_append, ← hsplit]
      have hl : (true :: rest).length = w.length + (t ++ (true :: rest).drop k).length := by
        conv => lhs; rw [hsplit]
        simp
      have heq : E * 2 ^ (true :: rest).length + bitsValue (true :: rest)
          = (E * 2 ^ w.length + bitsValue w) * 2 ^ (t ++ (true :: rest).drop k).length
            + bitsValue (t ++ (true :: rest).drop k) := by
        rw [hv, hl, Nat.pow_add]; grind
      rw [heq]; exact this

end Monoid

theorem slidingWindow_spec {α β : Type} (mul : α → α → α) (f : α → β) (op : β → β → β) (one : β)
    (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
    (one_right : ∀ x, op x one = x) (hf : ∀ x y, f (mul x y) = op (f x) (f y))
    (base : α) (exp : Nat) (he : 1 ≤ exp) :
    ∃ r, slidingWindow mul base exp = some r ∧ f r = npow op one (f base) exp := by
  have hk : 1 ≤ windowSize (bits exp).length := by simp [windowSize]
  have := loop_spec mul f op one assoc one_right hf (f base) (oddPower mul base)
    (oddPower_spec mul f op one assoc one_left one_right hf base) _ hk (bits exp).length
    (bits exp) none 0 (Nat.le_refl _) rfl
  rw [Nat.zero_mul, Nat.zero_add, bitsValue_bits] at this
  unfold slidingWindow
  revert this
  cases loop mul (oddPower mul base) (windowSize (bits exp).length) (bits exp).length (bits exp) none with
  | none => intro h; simp [Rep] at h; omega
  | some r => intro h; exact ⟨r, rfl, h⟩

end Tabai.Power
