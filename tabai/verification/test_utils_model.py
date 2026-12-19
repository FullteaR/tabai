import random

import cupy as cp
import numpy as np

from lean_model import parse_list
from tabai_gpu.utils import complement, gpu_to_int, int_to_gpu


def test_int_to_gpu_matches_model(model):
    rng = random.Random(0)
    values = [0, 1, -1, 2**32 - 1, 2**32, -(2**32), 2**64 - 1, 2**64, 3**200, -(5**300)]
    values += [rng.getrandbits(rng.randrange(1, 3000)) * rng.choice((1, -1)) for _ in range(300)]
    for x in values:
        assert int_to_gpu(x).get().tolist() == parse_list(model("to_limbs", abs(x))), x


def test_gpu_to_int_matches_model(model):
    rng = random.Random(1)
    for _ in range(300):
        limbs = [rng.choice((0, 1, 2**32 - 1, rng.getrandbits(32))) for _ in range(rng.randrange(0, 40))]
        assert gpu_to_int(cp.asarray(np.array(limbs, dtype=np.uint32))) == int(model("val", limbs))


def test_complement_matches_model(model):
    rng = random.Random(2)
    for _ in range(300):
        limbs = [rng.choice((0, 1, 2**32 - 1, rng.getrandbits(32))) for _ in range(rng.randrange(0, 40))]
        width = len(limbs) + rng.choice((0, 0, 1, rng.randrange(0, 40)))
        result = complement(cp.asarray(np.array(limbs, dtype=np.uint32)), width)
        assert result.get().tolist() == parse_list(model("complement", limbs, width)), (limbs, width)
