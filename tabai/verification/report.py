import json
import sys
import xml.etree.ElementTree as ET

BUILTIN_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}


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
    def __init__(self, name, axioms):
        self.name = name
        self.unproved = "sorryAx" in axioms
        self.premises = sorted(a for a in axioms if a.startswith("Tested."))
        self.assumed = sorted(set(axioms) - BUILTIN_AXIOMS - {"sorryAx"} - set(self.premises))

    def status(self, outcomes):
        tests = {p: outcomes.outcome(*p.split(".")[1:3]) for p in self.premises}
        failed = [p for p, o in tests.items() if o == "failed"]
        missing = [p for p, o in tests.items() if o == "not run"]
        if self.unproved:
            return "unproved", ["sorry"] + self.premises
        if failed:
            return "not established", ["failed: " + p for p in failed]
        if missing:
            return "pending", ["not run: " + p for p in missing]
        return ("proved given tests" if self.premises else "proved"), self.premises + self.assumed


def main(axioms_path, *junit_paths):
    outcomes = TestOutcomes(junit_paths)
    with open(axioms_path) as lines:
        theorems = [Theorem(entry["theorem"], entry["axioms"]) for entry in map(json.loads, lines)]
    for theorem in theorems:
        status, notes = theorem.status(outcomes)
        print(f"{status:<20} {theorem.name}")
        for note in notes:
            print(f"{'':<22}{note}")


if __name__ == "__main__":
    main(*sys.argv[1:])
