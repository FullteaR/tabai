import Tabai.GoldilocksOps

namespace Tabai.Ntt

open Tabai.Goldilocks

def tile : Nat := 1024

def powers (b m : Nat) : List Nat := (List.range m).map (fun k => powMod b k P)

def table (n root : Nat) : List Nat :=
  let logN := n.log2
  let split := (logN + 1) / 2
  powers (powMod root (n / min n tile) P) (tile / 2) ++ powers root (2 ^ split) ++
    powers (powMod root (2 ^ split) P) (2 ^ (logN - split))

def bitrev (r row : Nat) : Nat := ((List.range r).map (fun i => (row / 2 ^ i) % 2 * 2 ^ (r - 1 - i))).sum

def chunks16 (limbs : List Nat) : List Nat := limbs.flatMap (fun d => [d % 2 ^ 16, d / 2 ^ 16])

def loadAll (a : List Nat) (source : Option (List Nat)) (n : Nat) : List Nat :=
  match source with
  | none => a.take n
  | some s => (List.range n).map (fun i => (chunks16 s).getD i 0)

def difStage (n w d : Nat) (x : List Nat) : List Nat :=
  let h := 2 ^ d
  (List.range x.length).map fun i =>
    let j := i % (2 * h)
    if j < h then (x.getD i 0 + x.getD (i + h) 0) % P
    else (x.getD (i - h) 0 + P - x.getD i 0) % P * powMod w ((j - h) * (n / (2 * h))) P % P

def ditStage (n w d : Nat) (x : List Nat) : List Nat :=
  let h := 2 ^ d
  (List.range x.length).map fun i =>
    let j := i % (2 * h)
    let t := powMod w ((j % h) * (n / (2 * h))) P
    if j < h then (x.getD i 0 + x.getD (i + h) 0 * t % P) % P
    else (x.getD (i - h) 0 + P - x.getD i 0 * t % P) % P

def difStages (n w : Nat) (ds : List Nat) (x : List Nat) : List Nat := ds.foldl (fun x d => difStage n w d x) x

def ditStages (n w : Nat) (ds : List Nat) (x : List Nat) : List Nat := ds.foldl (fun x d => ditStage n w d x) x

def pointwise (f factor : List Nat) (scale : Nat) : List Nat :=
  (List.range f.length).map fun i => f.getD i 0 * factor.getD i 0 % P * scale % P

def forward (n root : Nat) (x : List Nat) : List Nat := difStages n root (List.range n.log2).reverse x

def multiply (n root rootInv : Nat) (b : Option (List Nat)) (scale : Nat) (x : List Nat) : List Nat :=
  let f := forward n root x
  ditStages n rootInv (List.range n.log2) (pointwise f (b.getD f) scale)

def tileTransform (size root rootInv mode : Nat) (b : List Nat) (scale : Nat) (x : List Nat) : List Nat :=
  let f := difStages size root (List.range size.log2).reverse x
  if mode = 0 then f
  else ditStages size rootInv (List.range size.log2) (pointwise f (if mode = 1 then b else f) scale)

def columns (n root logS r : Nat) (inverse : Bool) (x : List Nat) : List Nat :=
  if inverse then ditStages n root ((List.range r).map (logS + ·)) x
  else difStages n root ((List.range r).reverse.map (logS + ·)) x

def twist (root v column row r shift : Nat) : Nat :=
  let e := column * bitrev r row * 2 ^ shift
  if e = 0 then v else v * powMod root e P % P

def binPow (r b e : Nat) : Nat :=
  if h : e = 0 then r
  else binPow (if e % 2 = 1 then glMulmod r b else r) (glMulmod b b) (e / 2)
termination_by e
decreasing_by omega

theorem P_lt_W : P < W := by rw [P_eq]; unfold W; omega

theorem P_pos : 0 < P := by rw [P_eq]; omega

theorem mul_pow_mod (x y k : Nat) : x * (y % P) ^ k % P = x * y ^ k % P := by
  rw [Nat.mul_mod, ← Nat.pow_mod, ← Nat.mul_mod]

theorem binPow_spec (e : Nat) : ∀ r b, r < P → b < W → binPow r b e = r * b ^ e % P := by
  induction e using Nat.strongRecOn with
  | ind e ih =>
    intro r b hr hb
    rw [binPow]
    split
    · next h => rw [h, Nat.pow_zero, Nat.mul_one, Nat.mod_eq_of_lt hr]
    · next h =>
      have hbb : glMulmod b b = b * b % P := glMulmod_spec b b hb hb
      have hb2 : glMulmod b b < W := by rw [hbb]; exact Nat.lt_trans (Nat.mod_lt _ P_pos) P_lt_W
      have hpow : b ^ e = b ^ (e % 2) * (b * b) ^ (e / 2) := by
        rw [← Nat.pow_two, ← Nat.pow_mul, ← Nat.pow_add]; congr 1; omega
      split
      · next hodd =>
        have hrb : glMulmod r b = r * b % P := glMulmod_spec r b (Nat.lt_trans hr P_lt_W) hb
        rw [ih (e / 2) (by omega) _ _ (by rw [hrb]; exact Nat.mod_lt _ P_pos) hb2, hrb, hbb, mul_pow_mod,
          Nat.mod_mul_mod, hpow, hodd, Nat.pow_one, Nat.mul_assoc]
      · next heven =>
        rw [ih (e / 2) (by omega) _ _ hr hb2, hbb, mul_pow_mod, hpow, show e % 2 = 0 by omega, Nat.pow_zero,
          Nat.one_mul]

theorem fill_spec (b k : Nat) (hb : b < W) : binPow 1 b k = powMod b k P := by
  rw [binPow_spec k 1 b (by rw [P_eq]; omega) hb, Nat.one_mul, powMod_spec]

end Tabai.Ntt

namespace Tabai.Ntt

open Tabai.Goldilocks

def shardStage (inverse upper : Bool) (a partner w : Nat) : Nat :=
  let u := if upper then partner else a
  let v := if upper then a else partner
  if inverse then
    let t := v * w % P
    if upper then (u + P - t) % P else (u + t) % P
  else if upper then (u + P - v) % P * w % P else (u + v) % P

def gatherInverse (lower upper w : Nat) : Nat × Nat :=
  let t := upper * w % P
  ((lower + t) % P, (lower + P - t) % P)

end Tabai.Ntt
