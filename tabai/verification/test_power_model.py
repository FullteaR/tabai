import decimal
import random

import pytest

from spec_parts import SpecParts
from tabai_gpu import power
from tabai_gpu.utils import int_to_gpu


def test_sliding_window_matches_model(model):
    # A noncommutative, nonassociative operation checks the dependencies of the
    # products actually used, even when unused table entries are never computed.
    rng = random.Random(0)
    p = (1 << 61) - 1
    limits = [int(n) for n in model("window_limits").split()]
    lengths = [n + d for n in limits for d in (0, 1)] + [rng.randrange(2, 6000) for _ in range(20)]
    exponents = list(range(1, 400)) + [rng.getrandbits(n - 1) | 1 << (n - 1) for n in lengths]
    for n in lengths:
        exponents.extend((1 << (n - 1), (1 << (n - 1)) + 1, (1 << n) - 1))
    # Larger odd powers first become necessary after the accumulator is live;
    # later windows then reuse smaller, already cached powers.
    exponents.extend(int("1" + "0" * 200 + tail, 2)
                     for tail in ("10100011111000101", "11111000101000111"))
    for exp in exponents:
        a, b, c, base = (rng.randrange(p) for _ in range(4))
        result = power.sliding_window(lambda x, y: (a * x + b * y + c) % p, base, exp)
        assert result == int(model("sliding_window", a, b, c, p, base, exp)), exp


@pytest.mark.parametrize("bits", [1, 2, 8, 9, 24, 25, 70, 71, 196, 197, 540, 541, 1792, 1793, 4608, 4609])
def test_sliding_window_sparse_product_count(bits):
    for exponent, expected in ((1 << (bits - 1), bits - 1),
                               ((1 << (bits - 1)) + 1, bits)):
        products = []

        def mul(x, y):
            products.append((x, y))
            return x * y % 65537

        assert power.sliding_window(mul, 7, exponent) == pow(7, exponent, 65537)
        assert len(products) == expected


@pytest.mark.parametrize("bits, expected", [(9, 13), (25, 34), (71, 92), (197, 247),
                                           (541, 657), (1793, 2106), (4609, 5305)])
def test_sliding_window_dense_product_count(bits, expected):
    products = []

    def mul(x, y):
        products.append((x, y))
        return x * y % 65537

    exponent = (1 << bits) - 1
    assert power.sliding_window(mul, 7, exponent) == pow(7, exponent, 65537)
    assert len(products) == expected


def _log2_slack(bound, low_limbs, result):
    if bound & (bound - 1) == 0:
        return result - ((bound.bit_length() - 1 + 32 * low_limbs) << power._LOG2_FRACTION_BITS)
    with decimal.localcontext() as context:
        context.prec = 80
        log2 = decimal.Decimal(bound).ln() / decimal.Decimal(2).ln()
        return result - (log2 + 32 * low_limbs) * (1 << power._LOG2_FRACTION_BITS)


def test_log2_upper_bound_matches_model():
    rng = random.Random(1)
    tops = {1: [1, 2, 3, 5, 7, 2**31, 2**31 + 1, 2**32 - 1] + [rng.randrange(1, 2**32) for _ in range(200)]}
    wide = [2**32, 2**32 + 1, 2**33 - 1, 2**63, 2**63 + 1, 2**64 - 1, 3 * 2**62]
    wide += [rng.randrange(2**32, 2**64) for _ in range(200)] + [2**k - 1 for k in range(33, 65)]
    for n in (2, 3, 4, 5, 17, 1000, 10**6, 10**8):
        tops[n] = wide
    for n, values in tops.items():
        for top in values:
            bound = top if n <= 2 else top + 1
            result = power.Exponentiator._log2_upper_bound(n, top)
            assert _log2_slack(bound, max(0, n - 2), result) > 0, (n, top)


def test_pow_trimmed_matches_model():
    rng = random.Random(2)
    bases = [0, 1, 2, 3, 7, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**64 - 1, 2**64, 3**40,
             rng.getrandbits(100), rng.getrandbits(1000), 2**(32 * 5) - 1, 2**(32 * 5)]
    exponents = list(range(1, 34)) + [63, 64, 65, 100, 255, 256, 1000, 65537]
    for base in bases:
        for exp in exponents:
            if base.bit_length() * exp > 400_000:
                continue
            parts = SpecParts()
            exponentiator = power.Exponentiator(parts.multiplier, parts.chain)
            limbs, zero = exponentiator.pow_trimmed(int_to_gpu(base), exp)
            assert (limbs.get().tolist(), zero) == (int_to_gpu(base**exp).get().tolist(), base**exp == 0), (base, exp)
