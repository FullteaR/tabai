import Tabai.Basic

namespace Tabai.Power

def windowLimits : List Nat := [8, 24, 70, 196, 540, 1792, 4608]

def windowSize (len : Nat) : Nat := 1 + (windowLimits.filter (· < len)).length

theorem windowSize_le (len : Nat) : windowSize len ≤ 8 := by
  have := List.length_filter_le (· < len) windowLimits
  simp only [windowSize, windowLimits, List.length_cons, List.length_nil] at *
  omega

def bits (e : Nat) : List Bool :=
  if e = 0 then [false] else (Nat.toDigits 2 e).map (· = '1')

def stripZeros (w : List Bool) : List Bool := (w.reverse.dropWhile (· = false)).reverse

def bitsValue (w : List Bool) : Nat := w.foldl (fun acc b => 2 * acc + if b then 1 else 0) 0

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

theorem slidingWindow_spec {α β} (mul : α → α → α) (f : α → β) (op : β → β → β) (one : β)
    (assoc : ∀ x y z, op (op x y) z = op x (op y z)) (one_left : ∀ x, op one x = x)
    (hf : ∀ x y, f (mul x y) = op (f x) (f y)) (base : α) (exp : Nat) (he : 1 ≤ exp) :
    ∃ r, slidingWindow mul base exp = some r ∧ f r = npow op one (f base) exp := sorry

end Tabai.Power
