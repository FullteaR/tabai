import random

import cupy as cp
import numpy as np

from tabai_gpu.columns import Offset, offset_args


def _array(values):
    return cp.asarray(np.array(values, dtype=np.uint32))


def _show(args):
    addend, length, shift, minus_at = args
    return f"{','.join(map(str, addend.get().tolist())) or '-'} {length} {shift} {minus_at}"


def _cases():
    rng = random.Random(0)
    for _ in range(200):
        addend = [rng.getrandbits(32) for _ in range(rng.randrange(0, 6))]
        minus_at = rng.choice((None, rng.randrange(0, 20)))
        yield addend, rng.randrange(0, 10), minus_at, rng.randrange(0, 20)


def test_offset_matches_model(model):
    for addend, shift, minus_at, n in _cases():
        args = Offset(_array(addend), shift, minus_at).kernel_args(n)
        assert _show(args) == model("kernel_args", addend, shift, minus_at, n)


def test_offset_args_matches_model(model):
    for addend, shift, minus_at, n in _cases():
        operand = addend[::-1]
        args = offset_args(None, _array(operand), n)
        assert _show(args) == model("offset_args", operand, n)
        args = offset_args(Offset(_array(addend), shift, minus_at), _array(operand), n)
        assert _show(args) == model("offset_args", addend, shift, minus_at, operand, n)
