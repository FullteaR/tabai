import random
import threading

import cupy as cp
import numpy as np
import pytest

import fake_cupy
from tabai_gpu import tabai_int
from tabai_gpu.core import GPUBigInt
from tabai_gpu.tabai_int import TabaiInt, _compare_magnitudes, _is_zero_magnitude, _with_tabai_operand
from tabai_gpu.utils import gpu_to_int, int_to_gpu

_rng = random.Random(0)
VALUES = [0, 1, -1, 2, -2, 3, -7, 2**32 - 1, -(2**32), 2**32 + 1, 2**64, -(2**64 - 1), 3**60,
          -(5**50), _rng.getrandbits(2000), -_rng.getrandbits(1500)]
LARGE = [2**3000 + 5, -(2**5000 - 1), 2**2047, -(2**2048)]


class SpecEngine:
    def __init__(self):
        self.one = int_to_gpu(1)

    def add_trimmed(self, a, b):
        s = gpu_to_int(a) + gpu_to_int(b)
        return int_to_gpu(s), s == 0

    def difference_trimmed(self, a, b):
        d = gpu_to_int(a) - gpu_to_int(b)
        return int_to_gpu(abs(d)), d == 0, d < 0

    def mul_trimmed(self, a, b):
        p = gpu_to_int(a) * gpu_to_int(b)
        return int_to_gpu(p), p == 0

    def divmod(self, a, b):
        q, r = divmod(gpu_to_int(a), gpu_to_int(b))
        return int_to_gpu(q), int_to_gpu(r)

    def pow_trimmed(self, base, exp):
        p = gpu_to_int(base) ** exp
        return int_to_gpu(p), p == 0

    def pow_mod_trimmed(self, residue, exp, modulus):
        p = pow(gpu_to_int(residue), exp, gpu_to_int(modulus))
        return int_to_gpu(p), p == 0

    def trim(self, limbs):
        x = gpu_to_int(limbs)
        return int_to_gpu(x), x == 0

    def compare(self, a, b):
        x, y = gpu_to_int(a), gpu_to_int(b)
        return (x > y) - (x < y)


def _no_engine():
    raise AssertionError("the engine is not used here")


@pytest.fixture
def no_engine(monkeypatch):
    monkeypatch.setattr(tabai_int, "_get_engine", _no_engine)


@pytest.fixture
def spec_engine(monkeypatch):
    engine = SpecEngine()
    monkeypatch.setattr(tabai_int, "_get_engine", lambda: engine)


def _forms(x):
    return [TabaiInt(x), -TabaiInt(-x)]


def _operands():
    return [(x, t) for x in VALUES for t in _forms(x)]


def _number(text):
    return None if text == "none" else int(text)


def _outcome(call):
    try:
        result = call()
    except (ZeroDivisionError, ValueError):
        return None
    if isinstance(result, tuple):
        return tuple(r.to_cpu() for r in result)
    return result.to_cpu() if isinstance(result, TabaiInt) else result


def _divmod_model(model, x, y):
    text = model("int_divmod", x, y)
    return None if text == "none" else tuple(map(int, text.split()))


def test_get_engine_matches_model(monkeypatch):
    fake_cupy.reset(device_count=2)
    monkeypatch.setattr(tabai_int, "_local", threading.local())
    engines = {}
    for device in (0, 1):
        with fake_cupy.cuda.Device(device):
            streams = [None, fake_cupy.cuda.Stream(), fake_cupy.cuda.Stream()]
            for stream in streams:
                if stream is None:
                    engines[(device, "null")] = tabai_int._get_engine()
                    assert tabai_int._get_engine() is engines[(device, "null")]
                    continue
                with stream:
                    engines[(device, stream.ptr)] = tabai_int._get_engine()
                    assert tabai_int._get_engine() is engines[(device, stream.ptr)]
    assert all(isinstance(e, GPUBigInt) for e in engines.values())
    assert len({id(e) for e in engines.values()}) == len(engines)


def test_is_zero_magnitude_matches_model():
    for x in VALUES + LARGE:
        assert _is_zero_magnitude(int_to_gpu(x)) == (x == 0)


def test_operand_coercion_matches_model(no_engine):
    @_with_tabai_operand
    def affine(self, other):
        return 3 * self.to_cpu() + other.to_cpu()

    @_with_tabai_operand
    def product(self, other):
        return self.to_cpu() * other.to_cpu() - 1

    for method, model in ((affine, lambda x, y: 3 * x + y), (product, lambda x, y: x * y - 1)):
        for x in VALUES:
            for y in VALUES:
                assert method(TabaiInt(x), y) == model(x, y)
                assert method(TabaiInt(x), TabaiInt(y)) == model(x, y)
            for other in (1.5, "3", None, [1], 2j):
                assert method(TabaiInt(x), other) is NotImplemented


def test_value_matches_model(no_engine, model):
    for x in VALUES + LARGE:
        for t in _forms(x):
            assert t.to_cpu() == x
            assert t._is_zero() == (x == 0)
            assert bool(t) == (x != 0)
            assert (-t).to_cpu() == int(model("int_neg", x))
            assert abs(t).to_cpu() == int(model("int_abs", x))
            assert repr(t) == model("repr", x)


def test_from_trimmed_matches_model(no_engine, model):
    for m in [abs(x) for x in VALUES + LARGE]:
        for sign in (1, -1):
            expected = tuple(map(int, model("from_trimmed", m, sign).split()))
            for zero in (None, m == 0):
                t = TabaiInt._from_trimmed(int_to_gpu(m), zero, sign)
                assert (t.to_cpu(), t._sign) == expected
                t = TabaiInt.__new__(TabaiInt)
                t._assign(int_to_gpu(m), zero, sign)
                assert (t.to_cpu(), t._sign) == expected


def test_limbs_constructor_matches_model(spec_engine):
    for m in [abs(x) for x in VALUES]:
        for padding in range(3):
            limbs = cp.asarray(np.array(int_to_gpu(m).get().tolist() + [0] * padding, dtype=np.uint32))
            for sign in (1, -1):
                assert TabaiInt(limbs, sign).to_cpu() == sign * m


def test_compare_magnitudes_matches_model(spec_engine, model):
    for x in [abs(v) for v in VALUES]:
        for y in [abs(v) for v in VALUES]:
            expected = int(model("int_sign", x - y))
            assert _compare_magnitudes(int_to_gpu(x), int_to_gpu(y)) == expected


def test_arithmetic_matches_model(spec_engine, model):
    for x, t in _operands():
        for y, u in _operands():
            add, sub, mul = (int(model("int_" + op, x, y)) for op in ("add", "sub", "mul"))
            assert (t + u).to_cpu() == add and (t + y).to_cpu() == add
            assert (t - u).to_cpu() == sub and (t - y).to_cpu() == sub
            assert (t * u).to_cpu() == mul and (t * y).to_cpu() == mul
            assert (y + t).to_cpu() == int(model("int_add", y, x))
            assert (y * t).to_cpu() == int(model("int_mul", y, x))
            assert (y - t).to_cpu() == int(model("int_sub", y, x))
            for sign in (1, -1):
                expected = int(model("int_add", x, sign * abs(y)))
                assert t._add_with_sign(u, sign).to_cpu() == expected


def test_division_matches_model(spec_engine, model):
    for x, t in _operands():
        for y, u in _operands():
            expected = _divmod_model(model, x, y)
            assert _outcome(lambda: divmod(t, u)) == expected
            assert _outcome(lambda: divmod(t, y)) == expected
            assert _outcome(lambda: t // u) == (expected and expected[0])
            assert _outcome(lambda: t % u) == (expected and expected[1])
            reflected = _divmod_model(model, y, x)
            assert _outcome(lambda: divmod(y, t)) == reflected
            assert _outcome(lambda: y // t) == (reflected and reflected[0])
            assert _outcome(lambda: y % t) == (reflected and reflected[1])


def test_power_matches_model(spec_engine, model):
    exponents = list(range(-2, 12)) + [31, 64]
    moduli = [0, 1, -1, 2, -2, 7, -7, 2**32 + 15, -(2**61 - 1), 3**60]
    for x, t in _operands():
        for e in exponents:
            if abs(x) > 2**64 and e > 12:
                continue
            expected = _number(model("int_pow", x, e))
            assert _outcome(lambda: t ** e) == expected
            assert _outcome(lambda: t ** TabaiInt(e)) == expected
            assert _outcome(lambda: x ** TabaiInt(e)) == expected
            for m in moduli:
                expected = _number(model("int_powmod", x, e, m))
                assert _outcome(lambda: pow(t, e, m)) == expected
                assert _outcome(lambda: pow(t, TabaiInt(e), TabaiInt(m))) == expected
                assert _outcome(lambda: TabaiInt(e).__rpow__(x, m)) == expected
                assert _outcome(lambda: TabaiInt(e).__rpow__(x, TabaiInt(m))) == expected
                if e >= 0:
                    assert _outcome(lambda: t._pow_mod(e, TabaiInt(m))) == expected


def test_pow_mod_one_uses_only_remainder(spec_engine, monkeypatch):
    def unexpected_power(*args):
        raise AssertionError("exponent one must not prepare modular exponentiation")

    monkeypatch.setattr(SpecEngine, "pow_mod_trimmed", unexpected_power)
    for x in VALUES + LARGE:
        t = TabaiInt(x)
        for m in (1, -1, 7, -7, 2**8192 + 17, -(2**8192 + 17)):
            assert pow(t, 1, m).to_cpu() == x % m
            assert pow(t, TabaiInt(1), TabaiInt(m)).to_cpu() == x % m
        with pytest.raises(ValueError, match="cannot be 0"):
            pow(t, 1, 0)


def test_comparison_matches_model(spec_engine, model):
    for x, t in _operands():
        for y, u in _operands():
            sign = int(model("int_sign", x - y))
            assert t._compare(u) == sign
            for other in (u, y):
                assert (t == other) == (sign == 0)
                assert (t < other) == (sign < 0)
                assert (t <= other) == (sign <= 0)
                assert (t > other) == (sign > 0)
                assert (t >= other) == (sign >= 0)
