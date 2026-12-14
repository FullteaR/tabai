import os
import pathlib
import sys

import pytest

sys.path.insert(0, os.environ.get("TABAI_SRC", str(pathlib.Path(__file__).resolve().parents[1] / "src")))

import fake_cupy  # noqa: E402

sys.modules["cupy"] = fake_cupy
sys.set_int_max_str_digits(0)


@pytest.fixture(scope="session")
def model():
    from lean_model import LeanModel
    lean = LeanModel()
    yield lean
    lean.close()


@pytest.fixture(autouse=True)
def _release_traced_buffers():
    # Not one trace for the whole session: the recorder keeps every traced buffer alive.
    yield
    fake_cupy.recorder.alive.clear()
    fake_cupy.recorder.events.clear()
    fake_cupy.recorder.launches.clear()
