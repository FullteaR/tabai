import random

import pytest

from lean_model import parse_list
from spec_parts import CYCLIC_POLICIES, SpecParts, approximates, fits, reciprocal_range, reciprocals, value
from tabai_gpu import division
from tabai_gpu.division import Divider, FixedDivisor, NewtonReciprocal
from tabai_gpu.utils import complement, int_to_gpu

_SEED_BITS = 8192


def _limbs(array):
    return array.get().tolist()


policies = pytest.mark.parametrize("cyclic", list(CYCLIC_POLICIES.values()), ids=list(CYCLIC_POLICIES))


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


def _complement(b):
    limbs = int_to_gpu(b)
    return complement(limbs, len(limbs) + 1)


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


@policies
def test_step_approximates(cyclic):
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
                    parts = SpecParts(cyclic)
                    reciprocal = NewtonReciprocal(parts.multiplier)
                    z = reciprocal._step(_complement(b), b_bits, layout, e, e_next)
                    assert approximates(b, e_next, value(z)), (b_bits, e, e_next)


def _newton(reciprocal, b, b_bits, e):
    if e - b_bits > _SEED_BITS:
        e_prev = _gen(b_bits, e)
        y = _newton(reciprocal, b, b_bits, e_prev)
        return reciprocal._step(complement(b, len(b) + 1), b_bits, y, e_prev, e)
    return reciprocal._seed(b, b_bits, e)


@policies
def test_compute_iterates(cyclic):
    rng = random.Random(3)
    for b in _divisors(rng):
        b_bits = b.bit_length()
        lowest = (b_bits + 32 + 31) // 32 * 32
        for p in (lowest, lowest + _SEED_BITS // 32 * 32, lowest + rng.randrange(0, 120_000) // 32 * 32):
            parts = SpecParts(cyclic)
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


def _check_divmod(divider, x, y, blocks):
    expected = (_limbs(int_to_gpu(x // y)), _limbs(int_to_gpu(x % y)))
    q, r = divider.divmod(int_to_gpu(x), int_to_gpu(y))
    assert (_limbs(q), _limbs(r)) == expected, (x.bit_length(), y.bit_length())
    if len(int_to_gpu(x)) > division._DIV_NEWTON_THRESHOLD_LIMBS and y.bit_length() < x.bit_length():
        q, r = divider._divmod_newton(int_to_gpu(x), int_to_gpu(y), y.bit_length(), blocks)
        assert (_limbs(q), _limbs(r)) == expected, blocks


def _divider(reciprocal, cyclic=None):
    parts = SpecParts(cyclic)
    return Divider(parts.adder, parts.multiplier, parts.chain, parts.trimmer, parts.comparator, reciprocal)


@policies
def test_divmod_matches_model(cyclic):
    rng = random.Random(4)
    low_trimmed, low_padded, high_trimmed, high_padded, *middle = reciprocals(rng)
    # Not every variant for every pair: the low and the high extreme bound the estimate.
    # Not every block count for every pair: the traced buffers of a test stay alive.  Not
    # counts past 7: with b_limbs close to a_limbs, 7 already gives one-limb blocks.
    counts = (1, 2, 3, 7)
    for i, (x, y) in enumerate(_pairs(rng)):
        _check_divmod(_divider((low_trimmed, low_padded)[i % 2], cyclic), x, y, counts[i % 4])
        _check_divmod(_divider((high_padded, high_trimmed)[i % 2], cyclic), x, y, counts[(i + 1) % 4])
        if i % 4 == 0:
            _check_divmod(_divider(middle[i // 4 % 2], cyclic), x, y, counts[(i // 4 + 2) % 4])
    for x in (0, 1, 2**5000):
        with pytest.raises(ZeroDivisionError):
            _divider(low_trimmed, cyclic).divmod(int_to_gpu(x), int_to_gpu(0))


@policies
def test_difference_matches_model(cyclic):
    rng = random.Random(5)
    for b in _divisors(rng):
        bt_bits = b.bit_length()
        width = (bt_bits + 3 + 31) // 32
        for q in (34, 40, 100, 4099, rng.randrange(34, 70_000)):
            e = bt_bits + q
            for y in {(1 << e) // b - delta for delta in (0, 1, 2, 3)}:
                d = (1 << e) - b * y
                if not 0 < d < 1 << (bt_bits + 3) or y < 0:
                    continue
                for layout in _layouts(y, (q + 31) // 32 + 1):
                    reciprocal = NewtonReciprocal(SpecParts(cyclic).multiplier)
                    result = reciprocal._difference(_complement(b), bt_bits, layout, e, width)
                    assert _limbs(result) == _limbs(fits(d, width)), (bt_bits, q)


def _fixed_divisor(b, x, p_limbs, cyclic):
    parts = SpecParts(cyclic)
    return FixedDivisor(parts.adder, parts.multiplier, parts.chain, parts.trimmer, parts.comparator,
                        int_to_gpu(b), x, p_limbs)


def _dividends(rng, b, p_limbs):
    top = 1 << 32 * (p_limbs - 1)
    q_max = (top - 1) // b
    values = {0, 1, b - 1, b, top - 1, rng.randrange(top), q_max * b, q_max * b + min(b, top - q_max * b) - 1}
    q = rng.randrange(q_max + 1)
    values |= {q * b, q * b + b - 1}
    # Not random dividends only: the estimate is lowest when the dropped limbs of c are
    # all ones and b barely exceeds a power of B.
    low_part = 1 << 32 * max(0, len(int_to_gpu(b)) - 2)
    values.add(q * b + low_part - 1 - (q * b) % low_part)
    return sorted(c for c in values if c < top)


@policies
def test_fixed_divisor_matches_model(cyclic):
    rng = random.Random(6)
    low_trimmed, low_padded, high_trimmed, high_padded, *middle = reciprocals(rng)
    sizes = [2, 3, 40, 1000, 2500]
    divisors = _divisors(rng) + [top << (32 * n - 32) | 1 for n in sizes for top in (1, 2, 3)]
    for i, b in enumerate(divisors):
        n_b = len(int_to_gpu(b))
        for p_limbs in sorted({n_b + 1, n_b + 2, 2 * n_b + 3, n_b + rng.randrange(1, 3000)}):
            for reciprocal in ((low_trimmed, low_padded)[i % 2], (high_padded, high_trimmed)[i % 2], middle[i % 2]):
                x = reciprocal.compute(int_to_gpu(b), b.bit_length(), 32 * p_limbs)
                divisor = _fixed_divisor(b, x, p_limbs, cyclic)
                for c in _dividends(rng, b, p_limbs):
                    for n in {max(n_b, len(int_to_gpu(c))), p_limbs - 1}:
                        q, r = divisor.divmod(fits(c, n))
                        assert (_limbs(q), _limbs(r)) == (_limbs(int_to_gpu(c // b)), _limbs(int_to_gpu(c % b))), \
                            (b.bit_length(), p_limbs, n)


def test_blocks_in_range():
    rng = random.Random(7)
    sizes = [1, 2, 3, 100, 1280, 1281, 2000, 4096, 65536, 100_000, 1 << 20, 3_125_000, 1 << 24]
    for n_a in sizes + [rng.randrange(1, 1 << 25) for _ in range(100)]:
        for n_b in {1, 2, n_a // 3 or 1, n_a // 2 or 1, n_a - 1 or 1, n_a, rng.randrange(1, n_a + 1)}:
            assert 1 <= Divider._blocks(n_a, n_b) <= division._DIV_MAX_BLOCKS, (n_a, n_b)
