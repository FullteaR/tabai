import math
import random

import pytest

from tabai_gpu import TabaiInt, gcd, is_coprime, tabai_int
from tabai_gpu.core import GPUBigInt
from tabai_gpu.utils import gpu_to_int, int_to_gpu


def _pairs():
    values = [0, 1, -1, 2, -6, 15, 2**32 - 1, -(2**32), 2**64 + 1, -(3**90)]
    for x in values:
        for y in values:
            yield x, y
    rng = random.Random(157)
    for bits in (63, 257, 2048, 4096):
        x, y = rng.getrandbits(bits), rng.getrandbits(bits)
        yield x, -y
        yield -x * (2**65 + 7), y * (2**65 + 7)


def test_gcd_value_matches_model(model, monkeypatch):
    divisions = []

    def divide(self, a, b):
        divisions.append((len(a), len(b)))
        q, r = divmod(gpu_to_int(a), gpu_to_int(b))
        return int_to_gpu(q), int_to_gpu(r)

    monkeypatch.setattr(GPUBigInt, "divmod", divide)
    for x, y in _pairs():
        a, b = TabaiInt(x), TabaiInt(y)
        for left, right in ((a, b), (a, y), (x, b), (x, y)):
            both = left is a and right is b
            assert tabai_int._gcd_value(left, right) == int(model("gcd_value", x, y, both))

    # Exercise both sides of the division threshold and transfer-size cutoff.
    for n, m, reduce in [(1280, 2, False), (1281, 2, True), (1281, 640, True),
                         (1282, 641, False), (1281, 1, False)]:
        x, y = -(1 << (32 * n - 1)) + 3, (1 << (32 * m - 1)) + 1
        for left, right in ((x, y), (y, x)):
            divisions.clear()
            result = tabai_int._gcd_value(TabaiInt(left), TabaiInt(right))
            assert result == int(model("gcd_value", left, right, True))
            assert divisions == ([(n, m)] if reduce else [])


def test_gcd_matches_model():
    for x, y in _pairs():
        a, b = TabaiInt(x), TabaiInt(y)
        expected = math.gcd(x, y)
        for result in (gcd(a, b), gcd(a, y), gcd(x, b), gcd(x, y)):
            assert isinstance(result, TabaiInt)
            assert result.to_cpu() == expected and result._sign == 1
            assert len(result._gpu) == max(1, (expected.bit_length() + 31) // 32)
            for limb in (0, 42, 2**32 - 1):
                result._gpu.fill(limb)
                assert (a.to_cpu(), b.to_cpu()) == (x, y)


def test_is_coprime_matches_model(monkeypatch):
    def unexpected_allocation(*args):
        raise AssertionError("is_coprime constructed a TabaiInt")

    for x, y in _pairs():
        a, b = TabaiInt(x), TabaiInt(y)
        expected = math.gcd(x, y) == 1
        with monkeypatch.context() as patch:
            patch.setattr(TabaiInt, "_assign", unexpected_allocation)
            for left, right in ((a, b), (a, y), (x, b), (x, y)):
                assert is_coprime(left, right) is expected


@pytest.mark.parametrize("invalid", [None, 3.5, "1", object()])
def test_gcd_rejects_non_integers(invalid):
    a = TabaiInt(1)
    for function in (gcd, is_coprime):
        with pytest.raises(TypeError):
            function(invalid, a)
        with pytest.raises(TypeError):
            function(a, invalid)
