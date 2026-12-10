import Tabai
open Tabai

def answer : List String → String
  | ["P"] => toString Goldilocks.P
  | ["primitive_root"] => toString Goldilocks.primitiveRoot
  | ["root_of_unity", n, inverse] =>
    toString (if inverse = "1" then Goldilocks.rootOfUnityInv n.toNat! else Goldilocks.rootOfUnity n.toNat!)
  | ["window_limits"] => " ".intercalate (Power.windowLimits.map toString)
  | ["sliding_window", a, b, c, p, base, exp] =>
    let (a, b, c, p) := (a.toNat!, b.toNat!, c.toNat!, p.toNat!)
    match Power.slidingWindow (fun x y => (a * x + b * y + c) % p) base.toNat! exp.toNat! with
    | some r => toString r
    | none => "none"
  | request => s!"unknown request {request}"

partial def serve (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  stdout.putStrLn (answer ((line.trimAsciiEnd.toString.splitOn " ").filter (· ≠ "")))
  stdout.flush
  serve stdin stdout

def main : IO Unit := do
  serve (← IO.getStdin) (← IO.getStdout)
