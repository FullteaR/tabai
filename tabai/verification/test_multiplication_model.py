import random

import cupy as cp
import numpy as np

from ntt_parts import SpecNTT, reference
from spec_parts import SpecParts, offset_value, value
from tabai_gpu import goldilocks, multiplication
from tabai_gpu.columns import Offset
from tabai_gpu.multiplication import Multiplier, NTTMultiplier
from tabai_gpu.runtime import Scratch
from tabai_gpu.utils import int_to_gpu


def value_list(array):
    return [int(v) for v in array.get().tolist()]


def test_transform_length_matches_model(model):
    for n in list(range(1, 3000)) + [2**k + d for k in range(12, 31) for d in (-1, 0, 1)]:
        try:
            python = str(NTTMultiplier._transform_length(n))
        except ValueError:
            python = "none"
        assert python == model("transform_length", n), n


def test_is_schoolbook_matches_model(model):
    rng = random.Random(0)
    sizes = [1, 2, 1279, 1280, 1281, 1663, 1664, 1665, 2000, 1 << 20]
    pairs = [(la, lb) for la in sizes for lb in sizes]
    pairs += [(rng.randrange(1, 5000), rng.randrange(1, 5000)) for _ in range(2000)]
    for la, lb in pairs:
        assert int(Multiplier._is_schoolbook(la, lb)) == int(model("is_schoolbook", la, lb)), (la, lb)


class _Convolver:
    def __init__(self, min_bits):
        self.min_bits = min_bits


def test_convolver_for_matches_model(model):
    for min_bits in (None, 0, 1, 64, 1000, 64_000_000):
        token = multiplication._sharded_convolver.set(None if min_bits is None else _Convolver(min_bits))
        try:
            for la in (1, 2, 31, 32, 33, 2_000_000):
                for lb in (1, 5, 2_000_000):
                    found = Multiplier._convolver_for(la, lb)
                    python = "none" if found is None else str(found.min_bits)
                    assert python == model("convolver_for", min_bits, la, lb), (min_bits, la, lb)
        finally:
            multiplication._sharded_convolver.reset(token)


def _product_check(launches, result, a, b, n, offset):
    assert len(result) == n and result is launches.latest
    expected = (value(a) * value(b) + offset_value(offset, a, n)) % (1 << 32 * n)
    assert value(result) == expected, (len(a), len(b), n)


def test_ntt_multiplier_matches_model():
    rng = random.Random(3)
    parts = SpecParts()
    multiplier = NTTMultiplier(parts.reducer, SpecNTT())
    values_ = [1, 2**32 - 1] + [rng.getrandbits(32 * n) | 1 << (32 * n - 1) for n in (1, 2, 7, 100, 700)]
    values_ += [2**(32 * 300) - 1]
    for x in values_:
        for y in values_[::2]:
            a, b = int_to_gpu(x), int_to_gpu(y)
            for n in sorted({1, len(a) + len(b), len(a) + len(b) + 2, rng.randrange(1, len(a) + len(b) + 1)}):
                addend = cp.asarray(np.array([rng.getrandbits(32) for _ in range(5)], dtype=np.uint32))
                for offset in (None, Offset(addend, shift=rng.randrange(0, n)), Offset(addend, minus_at=rng.randrange(0, n + 1))):
                    _product_check(parts.launches, multiplier.mul(a, b, n, offset), a, b, n, offset)
                    _product_check(parts.launches, multiplier.mul(a, a, n, offset), a, a, n, offset)
                    fixed = multiplier.by_fixed(b, len(a) + rng.randrange(0, 3), n)
                    _product_check(parts.launches, fixed(a, offset), a, b, n, offset)
            transform_length = NTTMultiplier._transform_length(len(a) + len(b))
            transformed = multiplier._transform(Scratch(), b, transform_length)
            root = goldilocks.root_of_unity(transform_length)
            expected = reference.forward(reference.load([], value_list(b), transform_length), transform_length, root)
            assert [int(v) for v in transformed.get().tolist()] == expected
            _product_check(parts.launches, multiplier._mul_transformed(a, transformed, transform_length, len(a) + len(b), None),
                           a, b, len(a) + len(b), None)
            square_length = NTTMultiplier._transform_length(len(a) + len(a))
            _product_check(parts.launches, multiplier._mul_transformed(a, None, square_length, len(a) + len(a), None),
                           a, a, len(a) + len(a), None)


def test_mul_sharded_matches_model():
    rng = random.Random(4)
    calls = []

    class Convolver:
        def convolve(self, a, b, columns):
            calls.append(("convolve", a, b, columns))
            return produced

    class Reducer:
        def reduce(self, columns, n_cols, n_limbs, offset=None):
            calls.append(("reduce", columns, n_cols, n_limbs, offset))
            return reduced

    multiplier = Multiplier(None, None, Reducer())
    convolver = Convolver()
    for length in (1, 5, 300):
        produced = cp.asarray(np.array([rng.getrandbits(63) for _ in range(length)], dtype=np.uint64))
        reduced = object()
        a, b = int_to_gpu(rng.getrandbits(64)), int_to_gpu(rng.getrandbits(96))
        for x, y in ((a, b), (a, a)):
            for offset in (None, Offset(cp.asarray(np.array([1, 2], dtype=np.uint32)), shift=1)):
                calls.clear()
                assert multiplier.mul_sharded(convolver, x, y, 9, offset) is reduced
                assert calls == [("convolve", x, y, multiplier._sharded_columns),
                                 ("reduce", produced, length, 9, offset)]
