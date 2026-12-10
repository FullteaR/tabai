import Tabai
import Lean
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let theorems := env.constants.toList.filterMap fun (name, info) =>
    match info with
    | .thmInfo _ => if (`Tabai).isPrefixOf name then some name else none
    | _ => none
  for name in theorems.toArray.qsort (·.toString < ·.toString) do
    -- Not the equation lemmas Lean generates: only theorems written in the source.
    if (← findDeclarationRanges? name).isNone then continue
    let axioms ← collectAxioms name
    let names := axioms.map (·.toString) |>.qsort (· < ·)
    let path := name.components.filterMap fun | .str _ s => some s | _ => none
    let placeholder := (← getConstInfo name).type.isConstOf ``Tabai.Todo
    IO.println (Json.mkObj [("theorem", toJson name.toString), ("path", toJson path),
      ("axioms", toJson names), ("placeholder", toJson placeholder)]).compress
