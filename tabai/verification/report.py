import ast
import json
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

BUILTIN_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
LIBRARY = pathlib.Path(__file__).resolve().parents[1] / "src" / "tabai_gpu"
ESTABLISHED = {"proved", "proved given tests"}
UNIT_ORDER = ["missing", "placeholder", "unproved", "not established", "pending", "covered"]


class TestOutcomes:
    def __init__(self, junit_paths):
        self._cases = {}
        for path in junit_paths:
            for case in ET.parse(path).iter("testcase"):
                key = (case.get("classname").split(".")[-1], case.get("name").split("[")[0])
                self._cases.setdefault(key, []).append(self._outcome(case))

    @staticmethod
    def _outcome(case):
        if case.find("failure") is not None or case.find("error") is not None:
            return "failed"
        return "skipped" if case.find("skipped") is not None else "passed"

    def outcome(self, module, test):
        outcomes = self._cases.get((module, test), [])
        if "failed" in outcomes:
            return "failed"
        return "passed" if "passed" in outcomes else "not run"


class Theorem:
    def __init__(self, name, path, axioms, placeholder):
        self.name = name
        self.placeholder = placeholder
        self.unit = ".".join(path[2:-1]) if path[:2] == ["Tabai", "Impl"] else None
        self.unproved = "sorryAx" in axioms
        self.premises = sorted(a for a in axioms if a.startswith("Tested."))
        self.assumed = sorted(set(axioms) - BUILTIN_AXIOMS - {"sorryAx"} - set(self.premises))

    def status(self, outcomes):
        tests = {p: outcomes.outcome(*p.split(".")[1:3]) for p in self.premises}
        failed = [p for p, o in tests.items() if o == "failed"]
        missing = [p for p, o in tests.items() if o == "not run"]
        if self.placeholder:
            return "placeholder", []
        if self.unproved:
            return "unproved", ["sorry"] + self.premises
        if failed:
            return "not established", ["failed: " + p for p in failed]
        if missing:
            return "pending", ["not run: " + p for p in missing]
        return ("proved given tests" if self.premises else "proved"), self.premises + self.assumed


class LibraryUnits:
    _CUDA = re.compile(r"__(?:global|device)__[^(]*?\b(\w+)\s*\(")

    def __init__(self, root=LIBRARY):
        self.names = []
        for path in sorted(root.glob("*.py")):
            source = path.read_text()
            self._functions(ast.parse(source), path.stem + ".")
            self.names += [path.stem + "." + name for name in self._CUDA.findall(source)]

    def _functions(self, node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.names.append(prefix + child.name)
                self._functions(child, prefix + child.name + ".")
            elif isinstance(child, ast.ClassDef):
                self._functions(child, prefix + child.name + ".")


class Coverage:
    def __init__(self, units, statuses):
        self.units = units
        self._statuses = statuses

    def status(self, unit):
        found = {"covered" if s in ESTABLISHED else s for s in self._statuses.get(unit, {"missing"})}
        return min(found, key=UNIT_ORDER.index)

    def summary(self):
        counts = {}
        for unit in self.units:
            counts.setdefault(self.status(unit), []).append(unit)
        return counts


def main(axioms_path, *junit_paths):
    outcomes = TestOutcomes(junit_paths)
    with open(axioms_path) as lines:
        theorems = [Theorem(e["theorem"], e["path"], e["axioms"], e["placeholder"])
                    for e in map(json.loads, lines)]
    statuses = {}
    for theorem in theorems:
        status, notes = theorem.status(outcomes)
        statuses.setdefault(theorem.unit, set()).add(status)
        if status == "placeholder":
            continue
        print(f"{status:<20} {theorem.name}")
        for note in notes:
            print(f"{'':<22}{note}")
    units = LibraryUnits().names
    unknown = sorted(set(statuses) - set(units) - {None})
    counts = Coverage(units, statuses).summary()
    print("\ncoverage of " + str(len(units)) + " units: "
          + ", ".join(f"{len(counts.get(s, []))} {s}" for s in reversed(UNIT_ORDER)))
    for status in UNIT_ORDER[:-1]:
        for unit in counts.get(status, []):
            print(f"{status:<20} {unit}")
    for unit in unknown:
        print(f"{'no such unit':<20} {unit}")
    gaps = sum(len(counts.get(s, [])) for s in UNIT_ORDER[:-2]) + len(unknown)
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
