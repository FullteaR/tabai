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
