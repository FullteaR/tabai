import random

import pytest

from spec_parts import CYCLIC_POLICIES, SpecParts, fits, reciprocals, value
from tabai_gpu import modular
from tabai_gpu.division import NewtonReciprocal
from tabai_gpu.modular import BarrettResidues, ModularExponentiator
from tabai_gpu.utils import int_to_gpu


def _limbs(array):
    return array.get().tolist()


policies = pytest.mark.parametrize("cyclic", list(CYCLIC_POLICIES.values()), ids=list(CYCLIC_POLICIES))


def _width(m):
    limbs = _limbs(int_to_gpu(m))
    return len(limbs) if limbs[-1] < 2**32 - 16 else len(limbs) + 1


def _is_residue(m, x):
    return x * 2**29 < (2**29 + 1) * m


def _moduli(rng):
    moduli = []
    for n in (161, 200, 256, 300):
        moduli += [rng.getrandbits(32 * n) | 1 << (32 * n - 1), 1 << (32 * n - 1), 2**(32 * n) - 1,
                   (2**32 - 17) << (32 * (n - 1)), (2**32 - 16) << (32 * (n - 1)), rng.getrandbits(32 * n) | 3 << (32 * n - 2),
                   1 << (32 * (n - 1)) | rng.getrandbits(32 * (n - 1)), 2 << (32 * (n - 1)) | 1,
                   1 << (32 * (n - 1)) | 2**(32 * (n - 1)) - 1]
    return moduli


def _reciprocal_variants(rng, parts):
    return reciprocals(rng) + [NewtonReciprocal(parts.multiplier)]


@policies
def test_barrett_matches_model(cyclic):
    rng = random.Random(0)
    for m in _moduli(rng):
        largest = ((2**29 + 1) * m - 1) // 2**29
        residues = [0, 1, m - 1, m, largest, rng.randrange(m), m + rng.randrange(largest - m + 1)]
        parts = SpecParts(cyclic)
        for reciprocal in _reciprocal_variants(rng, parts):
            residues_of_m = BarrettResidues(parts.adder, parts.multiplier, reciprocal, int_to_gpu(m), m.bit_length())
            width = _width(m)
            for limbs in ([0], _limbs(int_to_gpu(m)), _limbs(int_to_gpu(rng.randrange(m)))):
                padded = residues_of_m.pad(int_to_gpu(value(int_to_gpu(0)) if limbs == [0] else int(
                    sum(d << (32 * i) for i, d in enumerate(limbs)))))
                assert len(padded) == width and value(padded) == sum(d << (32 * i) for i, d in enumerate(limbs))
            for x in residues:
                for y in residues:
                    assert largest < 1 << (32 * width)
                    r = residues_of_m.mul(fits(x, width), fits(y, width))
                    assert len(r) == width, (m.bit_length(), x, y)
                    assert _is_residue(m, value(r)) and value(r) % m == x * y % m, (m.bit_length(), x == largest, y == largest)


@policies
def test_pow_trimmed_matches_model(cyclic):
    rng = random.Random(1)
    host = modular._MODPOW_HOST_MAX_LIMBS
    moduli = [1, 2, 3, 2**32 + 15, rng.getrandbits(32 * host) | 1, 2**(32 * host) - 1] + _moduli(rng)[::3]
    for m in moduli:
        parts = SpecParts(cyclic)
        for reciprocal in ([reciprocals(rng)[0]] if len(int_to_gpu(m)) <= host else _reciprocal_variants(rng, parts)):
            exponentiator = ModularExponentiator(parts.adder, parts.multiplier, parts.trimmer, parts.comparator,
                                                 reciprocal)
            for r in (0, 1, m - 1, rng.randrange(m)):
                for e in (1, 2, 3, 17, 65537, rng.getrandbits(64)):
                    limbs, zero = exponentiator.pow_trimmed(int_to_gpu(r), e, int_to_gpu(m))
                    power = pow(r, e, m)
                    assert (_limbs(limbs), zero) == (_limbs(int_to_gpu(power)), power == 0), (m.bit_length(), r, e)
