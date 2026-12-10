import random

import numpy as np
import pytest

import cupy as cp
from lean_model import parse_list
from spec_parts import SpecParts, approximates, fits, reciprocal_range, reciprocals, value
from tabai_gpu import division
from tabai_gpu.division import Divider, NewtonReciprocal
from tabai_gpu.utils import int_to_gpu

_SEED_BITS = 8192


def _limbs(array):
    return array.get().tolist()


def _complement(b):
    limbs = [0xFFFFFFFF - d for d in _limbs(b)] + [0xFFFFFFFF]
    return cp.asarray(np.array(limbs, dtype=np.uint32))


def _gen(b_bits, e):
    return (b_bits + (e - b_bits + 6) // 2 + 31) // 32 * 32


def _divisors(rng):
    sizes = [1, 2, 3, 7, 40, 255, 256, 257, 1000, 2500]
    values = [1, 2, 3, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**64 - 1, 2**(32 * 300) - 1, 2**(32 * 300)]
    values += [rng.getrandbits(32 * n) | 1 << (32 * n - 1) for n in sizes]
    values += [(rng.getrandbits(32 * n) | 1 << (32 * n - 1)) >> rng.randrange(1, 32) for n in sizes]
    values += [top << (32 * n - 32) | rng.getrandbits(32 * n - 32) for n in sizes[1:] for top in (1, 2, 3)]
    values += [2**(32 * n) - k for n in sizes for k in (1, 2, 2**31)]
    return values


def _layouts(x, n):
    return [int_to_gpu(x), fits(x, n), fits(x, n + 2)]


def test_exponents_matches_model(model):
    rng = random.Random(0)
    cases = [(b_bits, p) for b_bits in (1, 31, 32, 33, 1000, 8192, 50_000)
             for p in (b_bits + 32, b_bits + _SEED_BITS, b_bits + _SEED_BITS + 1, b_bits + 3 * _SEED_BITS)]
    cases += [(rng.randrange(1, 100_000), rng.randrange(1, 400_000)) for _ in range(300)]
    for b_bits, p in cases:
        expected = parse_list(model("exponents", b_bits, p))
        assert NewtonReciprocal._exponents(b_bits, p) == expected, (b_bits, p)


def test_seed_approximates():
    rng = random.Random(1)
    for b in _divisors(rng):
        b_bits = b.bit_length()
        lowest = (b_bits + 32 + 31) // 32 * 32
        exponents = sorted({lowest, lowest + 32, (b_bits + _SEED_BITS) // 32 * 32,
                            rng.randrange(lowest, b_bits + _SEED_BITS + 1) // 32 * 32})
        for e in exponents:
            if e < b_bits + 32 or e - b_bits > _SEED_BITS:
                continue
            y = NewtonReciprocal._seed(int_to_gpu(b), b_bits, e)
            assert approximates(b, e, value(y)), (b_bits, e)


def test_step_approximates():
    rng = random.Random(2)
    for b in _divisors(rng):
        b_bits = b.bit_length()
        first = (b_bits + _SEED_BITS + 1 + 31) // 32 * 32
        offsets = {0, 32, 64} | {rng.randrange(0, 60_000) // 32 * 32 for _ in range(4)}
        for e_next in sorted(first + offset for offset in offsets):
            e = _gen(b_bits, e_next)
            low, high = reciprocal_range(b, e)
            for y in (low, high, rng.randint(low, high)):
                for layout in _layouts(y, (e - b_bits) // 32 + 1):
                    parts = SpecParts()
                    reciprocal = NewtonReciprocal(parts.multiplier)
                    z = reciprocal._step(_complement(int_to_gpu(b)), b_bits, layout, e, e_next)
                    assert approximates(b, e_next, value(z)), (b_bits, e, e_next)


def _newton(reciprocal, b, b_bits, e):
    if e - b_bits > _SEED_BITS:
        e_prev = _gen(b_bits, e)
        y = _newton(reciprocal, b, b_bits, e_prev)
        return reciprocal._step(_complement(b), b_bits, y, e_prev, e)
    return reciprocal._seed(b, b_bits, e)


def test_compute_iterates():
    rng = random.Random(3)
    for b in _divisors(rng):
        b_bits = b.bit_length()
        lowest = (b_bits + 32 + 31) // 32 * 32
        for p in (lowest, lowest + _SEED_BITS // 32 * 32, lowest + rng.randrange(0, 120_000) // 32 * 32):
            parts = SpecParts()
            reciprocal = NewtonReciprocal(parts.multiplier)
            x = reciprocal.compute(int_to_gpu(b), b_bits, p)
            assert _limbs(x) == _limbs(_newton(reciprocal, int_to_gpu(b), b_bits, p)), (b_bits, p)


def _pairs(rng):
    threshold = division._DIV_NEWTON_THRESHOLD_LIMBS
    pairs = [(0, 1), (5, 7), (7, 5), (2**64, 3), (rng.getrandbits(32 * threshold), rng.getrandbits(300) | 1)]
    for a_limbs in (threshold + 1, threshold + 2, 2000, 3000):
        a = rng.getrandbits(32 * a_limbs) | 1 << (32 * a_limbs - 1)
        top = 1 << (32 * a_limbs - 1)
        pairs += [(a, a), (a, a + 1), (a, a - 1), (a, top), (top, a), (2 * top - 1, top)]
        for b_limbs in (1, 2, 3, 100, a_limbs // 2, a_limbs - 2, a_limbs - 1, a_limbs):
            low = rng.getrandbits(32 * b_limbs - 32)
            for b in (rng.getrandbits(32 * b_limbs) | 1 << (32 * b_limbs - 1), 1 << (32 * b_limbs - 32) | low,
                      2**(32 * b_limbs) - 1, 2**(32 * b_limbs) - rng.randrange(1, 2**16)):
                q = a // b
                pairs += [(a, b), (q * b, b), (q * b - 1, b), (q * b + 1, b), (q * b + 2**32, b)]
                pairs += [(a, b >> rng.randrange(1, 32) or 1), (2**(32 * a_limbs) - 1, b)]
            pairs += [(a, 2**(32 * b_limbs - 1))]
            # Not random dividends only: the quotient estimate is lowest when the dropped
            # limbs of a are all ones and b barely exceeds a power of B.
            if b_limbs > 1:
                low_part = 1 << (32 * b_limbs - 32)
                for top in (1, 2, 3):
                    b = top * low_part + 1
                    for r in (0, 1):
                        q = rng.getrandbits(32 * (a_limbs - b_limbs))
                        q -= (q * b + r) % low_part - (low_part - 1)
                        pairs.append((q * b + r, b))
    return [(x, y) for x, y in pairs if x >= 0]


def _check_divmod(divider, x, y):
    expected = (_limbs(int_to_gpu(x // y)), _limbs(int_to_gpu(x % y)))
    q, r = divider.divmod(int_to_gpu(x), int_to_gpu(y))
    assert (_limbs(q), _limbs(r)) == expected, (x.bit_length(), y.bit_length())
    if len(int_to_gpu(x)) > division._DIV_NEWTON_THRESHOLD_LIMBS and y.bit_length() < x.bit_length():
        q, r = divider._divmod_newton(int_to_gpu(x), int_to_gpu(y), y.bit_length())
        assert (_limbs(q), _limbs(r)) == expected


def _divider(reciprocal):
    parts = SpecParts()
    return Divider(parts.adder, parts.multiplier, parts.chain, parts.trimmer, parts.comparator, reciprocal)


def test_divmod_matches_model():
    rng = random.Random(4)
    low_trimmed, low_padded, high_trimmed, high_padded, *middle = reciprocals(rng)
    # Not every variant for every pair: the low and the high extreme bound the estimate.
    for i, (x, y) in enumerate(_pairs(rng)):
        _check_divmod(_divider((low_trimmed, low_padded)[i % 2]), x, y)
        _check_divmod(_divider((high_padded, high_trimmed)[i % 2]), x, y)
        if i % 4 == 0:
            _check_divmod(_divider(middle[i // 4 % 2]), x, y)
    for x in (0, 1, 2**5000):
        with pytest.raises(ZeroDivisionError):
            _divider(low_trimmed).divmod(int_to_gpu(x), int_to_gpu(0))
