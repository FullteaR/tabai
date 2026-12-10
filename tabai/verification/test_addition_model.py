import random

from spec_parts import SpecAdder, SpecParts, fits
from tabai_gpu.addition import Adder
from tabai_gpu.utils import int_to_gpu


def _limbs(array):
    return array.get().tolist()


def test_trimmed_matches_model():
    rng = random.Random(0)
    values = [0, 1, 2, 2**32 - 1, 2**32, 2**64 - 1, 2**64, rng.getrandbits(500), rng.getrandbits(3000)]
    for x in values:
        for y in values:
            for pad_x, pad_y in ((0, 0), (0, 2), (3, 0)):
                parts = SpecParts()
                adder = Adder(parts.chain)
                spec = SpecAdder(parts.launches)
                adder.add, adder.sub = spec.add, spec.sub
                a = fits(x, len(int_to_gpu(x)) + pad_x)
                b = fits(y, len(int_to_gpu(y)) + pad_y)
                n = max(len(a), len(b))
                limbs, zero = adder.add_trimmed(a, b)
                assert (_limbs(limbs), zero) == (_limbs(int_to_gpu(x + y)), x + y == 0)
                wrapped = (x - y) % (1 << 32 * n)
                limbs, zero = adder.sub_trimmed(a, b)
                assert (_limbs(limbs), zero) == (_limbs(int_to_gpu(wrapped)), wrapped == 0)
                if pad_x == pad_y == 0:
                    limbs, zero, negative = adder.difference_trimmed(a, b)
                    assert (_limbs(limbs), zero, negative) == (_limbs(int_to_gpu(abs(x - y))), x == y, x < y)
