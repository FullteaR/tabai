import random

import cupy as cp
import numpy as np

from tabai_gpu.limbs import Trimmer


def test_cut_matches_model(model):
    rng = random.Random(0)
    cases = [([0], -1), ([5], 0), ([1, 2, 0, 0], 1), ([1, 2, 3], 5), ([1, 2, 3], -3)]
    for _ in range(300):
        limbs = [rng.choice((0, rng.getrandbits(32))) for _ in range(rng.randrange(1, 50))]
        cases.append((limbs, rng.randrange(-2, len(limbs) + 2)))
    big = [rng.getrandbits(32) for _ in range(300_000)]
    cases += [(big, 10), (big, len(big) - 1)]
    for limbs, last in cases:
        out, is_zero = Trimmer.cut(cp.asarray(np.array(limbs, dtype=np.uint32)), last)
        python = f"{','.join(map(str, out.get().tolist()))} {int(is_zero)}"
        assert python == model("cut", limbs, last), (limbs[:8], last)
