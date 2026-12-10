import Tabai.Goldilocks

namespace Tabai.Goldilocks

def W : Nat := 18446744073709551616

def EPS : Nat := 4294967295

theorem P_eq : P = 18446744069414584321 := by decide

def glReduce128 (hi lo : Nat) : Nat :=
  let h0 := hi % 4294967296
  let h1 := hi / 4294967296
  let t0 := (lo + W - h1) % W
  let t := if lo < h1 then (t0 + W - EPS) % W else t0
  let u := h0 * EPS
  let r0 := (t + u) % W
  let r := if r0 < t then (r0 + EPS) % W else r0
  if r ≥ P then r - P else r

def glMulmod (a b : Nat) : Nat := glReduce128 (a * b / W) (a * b % W)

def glAddmod (a b : Nat) : Nat :=
  let s0 := (a + b) % W
  let s := if s0 < a then (s0 + EPS) % W else s0
  if s ≥ P then s - P else s

def glSubmod (a b : Nat) : Nat :=
  let s := (a + W - b) % W
  if a < b then (s + W - EPS) % W else s

theorem glReduce128_spec (hi lo : Nat) (hhi : hi < W) (hlo : lo < W) :
    glReduce128 hi lo = (hi * W + lo) % P := by
  have key : ∀ h0 h1 t0 t u r0 r, h0 = hi % 4294967296 → h1 = hi / 4294967296 →
      t0 = (lo + W - h1) % W → t = (if lo < h1 then (t0 + W - EPS) % W else t0) → u = h0 * EPS →
      r0 = (t + u) % W → r = (if r0 < t then (r0 + EPS) % W else r0) →
      (if r ≥ P then r - P else r) = (hi * W + lo) % P := by
    intro h0 h1 t0 t u r0 r e0 e1 e2 e3 e4 e5 e6
    rw [P_eq]; unfold W EPS at *
    have hsplit : hi = 4294967296 * h1 + h0 ∧ h0 < 4294967296 ∧ h1 < 4294967296 := by omega
    have hfold : hi * 18446744073709551616 + lo
        = 18446744069414584321 * (h1 * 4294967297 + h0) + (lo + h0 * 4294967295 + 18446744069414584321 - h1)
          - 18446744069414584321 := by
      rw [hsplit.1]; omega
    have ht : t + h1 = lo + (if lo < h1 then 18446744069414584321 else 0) ∧ t < 18446744073709551616 := by
      split at e3 <;> split <;> omega
    have hr : r = t + u ∨ r + 18446744069414584321 = t + u := by
      split at e6 <;> omega
    have hrw : r < 18446744073709551616 := by split at e6 <;> omega
    rw [hfold]
    split at ht <;> split <;> omega
  exact key _ _ _ _ _ _ _ rfl rfl rfl rfl rfl rfl rfl

theorem glMulmod_spec (a b : Nat) (ha : a < W) (hb : b < W) : glMulmod a b = a * b % P := by
  have hab : a * b < W * W := Nat.mul_lt_mul'' ha hb
  unfold glMulmod
  rw [glReduce128_spec _ _ ((Nat.div_lt_iff_lt_mul (by decide)).mpr hab) (Nat.mod_lt _ (by decide)),
    Nat.div_add_mod']

theorem glAddmod_spec (a b : Nat) (ha : a < P) (hb : b < P) : glAddmod a b = (a + b) % P := by
  have key : ∀ s0 s, s0 = (a + b) % W → s = (if s0 < a then (s0 + EPS) % W else s0) →
      (if s ≥ P then s - P else s) = (a + b) % P := by
    intro s0 s e0 e1
    rw [P_eq] at *; unfold W EPS at *
    have hs : s = a + b ∨ s + 18446744069414584321 = a + b := by split at e1 <;> omega
    have hsw : s < 18446744073709551616 := by split at e1 <;> omega
    split <;> omega
  exact key _ _ rfl rfl

theorem glSubmod_spec (a b : Nat) (ha : a < P) (hb : b < P) : glSubmod a b = (a + P - b) % P := by
  have key : ∀ s, s = (a + W - b) % W →
      (if a < b then (s + W - EPS) % W else s) = (a + P - b) % P := by
    intro s e0
    rw [P_eq] at *; unfold W EPS at *
    split <;> omega
  exact key _ rfl

end Tabai.Goldilocks
