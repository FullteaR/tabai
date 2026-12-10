import random

from tabai_gpu import power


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
