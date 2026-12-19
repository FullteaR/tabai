import random

import cupy as cp
import numpy as np
import pytest

from tabai_gpu.core import GPUBigInt
from tabai_gpu.utils import gpu_to_int, int_to_gpu


@pytest.fixture
def engine():
    return GPUBigInt()


def _limbs(array):
    return cp.asnumpy(array).tolist()


def _canonical(x):
    return _limbs(int_to_gpu(x))


def _values(rng):
    edges = [0, 1, 2, (1 << 32) - 1, 1 << 32, (1 << 64) - 1, 1 << 64, (1 << 8192) - 1]
    sizes = [rng.randrange(1, 64) for _ in range(6)] + [1281, 2000, 6000]
    return edges + [rng.getrandbits(32 * n) | 1 << (32 * n - 1) for n in sizes]


def _pairs(seed):
    rng = random.Random(seed)
    values = _values(rng)
    return [(x, y) for x in values for y in values]


def test_one_matches_model(engine):
    assert _limbs(engine.one) == _canonical(1)


def test_add_matches_model(engine):
    for x, y in _pairs(0):
        assert gpu_to_int(engine.add(int_to_gpu(x), int_to_gpu(y))) == x + y


def test_sub_matches_model(engine):
    for x, y in _pairs(1):
        if y <= x:
            assert gpu_to_int(engine.sub(int_to_gpu(x), int_to_gpu(y))) == x - y


def test_mul_matches_model(engine):
    for x, y in _pairs(2):
        assert gpu_to_int(engine.mul(int_to_gpu(x), int_to_gpu(y))) == x * y


def test_divmod_matches_model(engine):
    for x, y in _pairs(3):
        if y == 0:
            with pytest.raises(ZeroDivisionError):
                engine.divmod(int_to_gpu(x), int_to_gpu(y))
            continue
        q, r = engine.divmod(int_to_gpu(x), int_to_gpu(y))
        assert (_limbs(q), _limbs(r)) == (_canonical(x // y), _canonical(x % y))


def test_add_trimmed_matches_model(engine):
    for x, y in _pairs(4):
        limbs, zero = engine.add_trimmed(int_to_gpu(x), int_to_gpu(y))
        assert (_limbs(limbs), zero) == (_canonical(x + y), x + y == 0)


def test_difference_trimmed_matches_model(engine):
    for x, y in _pairs(5):
        limbs, zero, negative = engine.difference_trimmed(int_to_gpu(x), int_to_gpu(y))
        assert (_limbs(limbs), zero, negative) == (_canonical(abs(x - y)), x == y, x < y)


def test_mul_trimmed_matches_model(engine):
    for x, y in _pairs(6):
        limbs, zero = engine.mul_trimmed(int_to_gpu(x), int_to_gpu(y))
        assert (_limbs(limbs), zero) == (_canonical(x * y), x * y == 0)


def test_pow_trimmed_matches_model(engine):
    rng = random.Random(7)
    for x in [0, 1, 2, 3, (1 << 32) - 1, 1 << 32, rng.getrandbits(3000)]:
        for e in [1, 2, 3, 7, 8, 64, 255]:
            limbs, zero = engine.pow_trimmed(int_to_gpu(x), e)
            assert (_limbs(limbs), zero) == (_canonical(x**e), x**e == 0), (x, e)


def test_pow_mod_trimmed_matches_model(engine):
    rng = random.Random(8)
    moduli = [1, 2, 3, (1 << 32) + 15, rng.getrandbits(32 * 160) | 1, rng.getrandbits(32 * 161) | 1 << (32 * 161 - 1),
              rng.getrandbits(32 * 400) | 1 << (32 * 400 - 1)]
    for m in moduli:
        for r in [0, 1, m - 1, rng.randrange(m)]:
            for e in [1, 2, 3, 65537, rng.getrandbits(200)]:
                limbs, zero = engine.pow_mod_trimmed(int_to_gpu(r), e, int_to_gpu(m))
                power = pow(r, e, m)
                assert (_limbs(limbs), zero) == (_canonical(power), power == 0), (m.bit_length(), r, e)


def test_trim_matches_model(engine):
    rng = random.Random(9)
    cases = [[0], [0, 0, 0], [5, 0], [0] * 300, [1] + [0] * 1000]
    for _ in range(200):
        n = rng.randrange(1, 1200)
        cases.append([rng.getrandbits(32) for _ in range(rng.randrange(0, n))] + [0] * (n - rng.randrange(0, n)))
    cases.append([])
    for limbs in cases:
        x = gpu_to_int(cp.asarray(np.array(limbs, dtype=np.uint32)))
        trimmed, zero = engine.trim(cp.asarray(np.array(limbs, dtype=np.uint32)))
        assert (_limbs(trimmed), zero) == (_canonical(x), x == 0)


def test_compare_matches_model(engine):
    rng = random.Random(10)
    for x, y in _pairs(10):
        a = _canonical(x) + [0] * rng.randrange(0, 3)
        b = _canonical(y) + [0] * rng.randrange(0, 3)
        result = engine.compare(cp.asarray(np.array(a, dtype=np.uint32)),
                                cp.asarray(np.array(b, dtype=np.uint32)))
        assert result == (x > y) - (x < y)


def test_gcd_large_unequal_operands():
    from tabai_gpu import TabaiInt, gcd, is_coprime

    factor = (1 << 521) - 1
    for offset in (0, 1):
        x = -(factor * (1 << 41000) + offset)
        a, b = TabaiInt(x), TabaiInt(factor)
        result = gcd(a, b)
        assert result.to_cpu() == (factor if offset == 0 else 1)
        assert is_coprime(b, a) is (offset == 1)
        result._gpu.fill(0)
        assert (a.to_cpu(), b.to_cpu()) == (x, factor)
