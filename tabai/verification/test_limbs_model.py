import random

import cupy as cp
import numpy as np

from spec_parts import SpecTrimmer
from tabai_gpu.limbs import Trimmer
from tabai_gpu.utils import gpu_to_int, int_to_gpu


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


def test_trim_matches_model():
    rng = random.Random(1)
    cases = [[], [0], [0, 0], [7], [7, 0, 0], [0] * 300, [1] + [0] * 1000, [0] * 1000 + [1]]
    for _ in range(300):
        n = rng.choice((rng.randrange(1, 10), rng.randrange(250, 700)))
        nonzero = rng.randrange(0, n + 1)
        cases.append([rng.getrandbits(32) for _ in range(nonzero)] + [0] * (n - nonzero))
    for limbs in cases:
        trimmer = Trimmer()
        trimmer.last_nonzero = SpecTrimmer().last_nonzero
        array = cp.asarray(np.array(limbs, dtype=np.uint32))
        x = gpu_to_int(array)
        out, zero = trimmer.trim(array)
        assert (out.get().tolist(), zero) == (int_to_gpu(x).get().tolist(), x == 0), limbs[:8]
        if limbs:
            out, bits = trimmer.trim_with_bit_length(array)
            assert (out.get().tolist(), bits) == (int_to_gpu(x).get().tolist(), x.bit_length())
