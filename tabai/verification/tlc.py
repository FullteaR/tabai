import os
import pathlib
import re
import shutil
import subprocess

TLA_DIR = pathlib.Path(__file__).resolve().parent / "tla"
JAR = os.environ.get("TLA2TOOLS_JAR", "/opt/tla2tools.jar")

_RESULTS = {0: "ok", 11: "deadlock", 12: "violation", 13: "violation"}


class TlcResult:
    def __init__(self, returncode, output):
        self.returncode = returncode
        self.output = output
        self.kind = _RESULTS.get(returncode, "error")

    def violated(self, name):
        return self.kind == "violation" and re.search(rf"Invariant {name} is violated", self.output)


def run_tlc(workdir, module, config, *modules, workers=2):
    workdir = pathlib.Path(workdir)
    for name in modules:
        shutil.copy(TLA_DIR / f"{name}.tla", workdir)
    process = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-cp", JAR, "tlc2.TLC", "-workers", str(workers),
         "-config", config, "-metadir", str(workdir / "states"), module],
        cwd=workdir, capture_output=True, text=True)
    return TlcResult(process.returncode, process.stdout + process.stderr)


def tla_value(value):
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return '"' + value.replace('"', '\\"') + '"'
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(tla_value(v) for v in value)) + "}"
    if isinstance(value, tuple):
        return "<<" + ", ".join(tla_value(v) for v in value) + ">>"
    if isinstance(value, list):
        return "<<" + ",\n    ".join(tla_value(v) for v in value) + ">>"
    if isinstance(value, dict):
        return "[" + ", ".join(f"{k} |-> {tla_value(v)}" for k, v in value.items()) + "]"
    raise TypeError(value)
