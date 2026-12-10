import pathlib
import subprocess

LEAN_DIR = pathlib.Path(__file__).resolve().parent / "lean"


class LeanModel:
    def __init__(self):
        subprocess.run(["lake", "build", "tabai-model"], cwd=LEAN_DIR, check=True,
                       capture_output=True)
        self._process = subprocess.Popen(
            [LEAN_DIR / ".lake" / "build" / "bin" / "tabai-model"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    @staticmethod
    def _encode(arg):
        if arg is None:
            return "none"
        if isinstance(arg, (list, tuple)):
            return ",".join(str(int(x)) for x in arg) or "-"
        return str(int(arg))

    def __call__(self, name, *args):
        self._process.stdin.write(" ".join([name, *map(self._encode, args)]) + "\n")
        self._process.stdin.flush()
        answer = self._process.stdout.readline().rstrip("\n")
        if answer.startswith("unknown request"):
            raise ValueError(answer)
        return answer

    def close(self):
        self._process.stdin.close()
        self._process.wait()


def parse_list(text):
    return [] if text == "-" else [int(x) for x in text.split(",")]
