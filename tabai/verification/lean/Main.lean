import Tabai
open Tabai

def natList (s : String) : List Nat :=
  if s = "-" then [] else (s.splitOn ",").map String.toNat!

def showList (l : List Nat) : String :=
  if l.isEmpty then "-" else ",".intercalate (l.map toString)

def optNat (s : String) : Option Nat := if s = "none" then none else some s.toNat!

def optList (s : String) : Option (List Nat) := if s = "none" then none else some (natList s)

def showOpt {α} [ToString α] : Option α → String
  | none => "none"
  | some x => toString x

def showArgs (args : List Nat × Nat × Nat × Nat) : String :=
  s!"{showList args.1} {args.2.1} {args.2.2.1} {args.2.2.2}"

def showPhases (phases : List (Nat → List Nat)) (threads : Nat) : String :=
  ";".intercalate (phases.map fun ph => "|".intercalate ((List.range threads).map (showList ∘ ph)))

def answer : List String → String
  | ["P"] => toString Goldilocks.P
  | ["primitive_root"] => toString Goldilocks.primitiveRoot
  | ["root_of_unity", n, inverse] =>
    toString (if inverse = "1" then Goldilocks.rootOfUnityInv n.toNat! else Goldilocks.rootOfUnity n.toNat!)
  | ["window_limits"] => " ".intercalate (Power.windowLimits.map toString)
  | ["sliding_window", a, b, c, p, base, exp] =>
    let (a, b, c, p) := (a.toNat!, b.toNat!, c.toNat!, p.toNat!)
    showOpt (Power.slidingWindow (fun x y => (a * x + b * y + c) % p) base.toNat! exp.toNat!)
  | ["to_limbs", x] => showList (toLimbs x.toNat!)
  | ["val", l] => toString (val (natList l))
  | ["launch", n] => s!"{launchGrid n.toNat!} 256"
  | ["layout", la, lb, ranks] =>
    match Layout.layout la.toNat! lb.toNat! ranks.toNat! with
    | none => "none"
    | some (na, nb, nconv, n, size) => s!"{na} {nb} {nconv} {n} {size}"
  | ["transform_length", n] => showOpt (transformLength n.toNat!)
  | ["is_schoolbook", la, lb] => if isSchoolbook la.toNat! lb.toNat! then "1" else "0"
  | ["convolver_for", minBits, la, lb] => showOpt (convolverFor (optNat minBits) la.toNat! lb.toNat!)
  | ["cyclic_width", minBits, la, lb, minWidth, minTransform] =>
    showOpt (cyclicWidth (optNat minBits) la.toNat! lb.toNat! minWidth.toNat! minTransform.toNat!)
  | ["complement", l, w] => showList (complementLimbs (natList l) w.toNat!)
  | ["kernel_args", addend, shift, minusAt, n] =>
    showArgs (kernelArgs ⟨natList addend, shift.toNat!, optNat minusAt⟩ n.toNat!)
  | ["offset_args", operand, n] => showArgs (offsetArgs none (natList operand) n.toNat!)
  | ["offset_args", addend, shift, minusAt, operand, n] =>
    showArgs (offsetArgs (some ⟨natList addend, shift.toNat!, optNat minusAt⟩) (natList operand) n.toNat!)
  | ["chunks", bytes] => toString (chunkCount (optNat bytes))
  | ["column_passes", n] =>
    let ps := columnPasses n.toNat!
    if ps.isEmpty then "-" else ",".intercalate (ps.map fun (s, r) => s!"{s}:{r}")
  | ["cut", l, last] =>
    let (limbs, zero) := cut (natList l) last.toInt!
    s!"{showList limbs} {if zero then 1 else 0}"
  | ["int_add", x, y] => toString (x.toInt! + y.toInt!)
  | ["int_sub", x, y] => toString (x.toInt! - y.toInt!)
  | ["int_mul", x, y] => toString (x.toInt! * y.toInt!)
  | ["int_neg", x] => toString (-x.toInt!)
  | ["int_abs", x] => toString x.toInt!.natAbs
  | ["gcd_value", x, y, gpu] => toString (gcdValue x.toInt! y.toInt! (gpu = "1"))
  | ["int_sign", x] => toString x.toInt!.sign
  | ["int_divmod", x, y] =>
    match Signed.divmod x.toInt! y.toInt! with
    | none => "none"
    | some (q, r) => s!"{q} {r}"
  | ["int_pow", x, e] => showOpt (Signed.pow x.toInt! e.toInt!)
  | ["int_powmod", x, e, m] => showOpt (Signed.powMod x.toInt! e.toInt! m.toInt!)
  | ["repr", x] => Signed.repr x.toInt!
  | ["from_trimmed", m, s] =>
    let (v, sign) := Signed.fromTrimmed m.toNat! s.toInt!
    s!"{v} {sign}"
  | ["exponents", bBits, p] => showList (Newton.exponents bBits.toNat! p.toNat!)
  | ["ntt_table", n, root] => showList (Ntt.table n.toNat! root.toNat!)
  | ["ntt_bitrev", r, row] => toString (Ntt.bitrev r.toNat! row.toNat!)
  | ["ntt_load", a, s, n] => showList (Ntt.loadAll (natList a) (optList s) n.toNat!)
  | ["ntt_forward", n, root, x] => showList (Ntt.forward n.toNat! root.toNat! (natList x))
  | ["ntt_multiply", n, root, rootInv, b, scale, x] =>
    showList (Ntt.multiply n.toNat! root.toNat! rootInv.toNat! (optList b) scale.toNat! (natList x))
  | ["ntt_tile", size, root, rootInv, mode, b, scale, x] =>
    showList (Ntt.tileTransform size.toNat! root.toNat! rootInv.toNat! mode.toNat! (natList b) scale.toNat! (natList x))
  | ["ntt_columns", n, root, logS, r, inverse, x] =>
    showList (Ntt.columns n.toNat! root.toNat! logS.toNat! r.toNat! (inverse = "1") (natList x))
  | ["ntt_twist", root, v, column, row, r, shift] =>
    toString (Ntt.twist root.toNat! v.toNat! column.toNat! row.toNat! r.toNat! shift.toNat!)
  | ["carry_state", x] => toString (Carry.carryState x.toNat!)
  | ["carry_look_back", states] =>
    let l := natList states
    s!"{showList ((List.range l.length).map (Carry.incoming l))} {showList ((List.range l.length).map (Carry.published l))}"
  | ["carry_chain", isSub, limbs, states] =>
    s!"{showList (Carry.chainResult (isSub = "1") (natList limbs) (natList states))} {Carry.carryOut (natList states)}"
  | ["limb_index", b, overlap, t] => toString (Carry.limbIndex b.toNat! overlap.toNat! t.toNat!)
  | ["shard_stage", inverse, upper, a, partner, w] =>
    toString (Ntt.shardStage (inverse = "1") (upper = "1") a.toNat! partner.toNat! w.toNat!)
  | ["gather_inverse", lower, upper, w] =>
    let (x, y) := Ntt.gatherInverse lower.toNat! upper.toNat! w.toNat!
    s!"{x} {y}"
  | ["poly_mul", x, y] => showList (Poly.polyMul (natList x) (natList y))
  | ["tile_phases", s, mode] =>
    showPhases (Ntt.tilePhases s.toNat! mode.toNat!) (Ntt.tileThreads (2 ^ s.toNat!))
  | ["column_phases", r, inverse] => showPhases (Ntt.columnPhases r.toNat! (inverse = "1")) 512
  | ["column_index", logS, r, block, x] => toString (Ntt.columnIndex logS.toNat! r.toNat! block.toNat! x.toNat!)
  | request => s!"unknown request {request}"

partial def serve (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  stdout.putStrLn (answer ((line.trimAsciiEnd.toString.splitOn " ").filter (· ≠ "")))
  stdout.flush
  serve stdin stdout

def main : IO Unit := do
  serve (← IO.getStdin) (← IO.getStdout)
