import random

from tabai_gpu import multiplication
from tabai_gpu.multiplication import Multiplier, NTTMultiplier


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
