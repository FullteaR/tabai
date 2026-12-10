import decimal
import random

from spec_parts import SpecParts
from tabai_gpu import power
from tabai_gpu.utils import int_to_gpu


def test_sliding_window_matches_model(model):
    # Not a commutative mul: an affine map with random coefficients tells apart any two
    # different orders of products, so equal results mean the same products.
    rng = random.Random(0)
    p = (1 << 61) - 1
    limits = [int(n) for n in model("window_limits").split()]
    lengths = [n + d for n in limits for d in (0, 1)] + [rng.randrange(2, 6000) for _ in range(20)]
    exponents = list(range(1, 400)) + [rng.getrandbits(n - 1) | 1 << (n - 1) for n in lengths]
    for exp in exponents:
        a, b, c, base = (rng.randrange(p) for _ in range(4))
        result = power.sliding_window(lambda x, y: (a * x + b * y + c) % p, base, exp)
        assert result == int(model("sliding_window", a, b, c, p, base, exp)), exp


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
    exponents = list(range(1, 34)) + [63, 64, 65, 100, 255, 256, 1000]
    for base in bases:
        for exp in exponents:
            if base.bit_length() * exp > 400_000:
                continue
            parts = SpecParts()
            exponentiator = power.Exponentiator(parts.multiplier, parts.chain)
            limbs, zero = exponentiator.pow_trimmed(int_to_gpu(base), exp)
            assert (limbs.get().tolist(), zero) == (int_to_gpu(base**exp).get().tolist(), base**exp == 0), (base, exp)
