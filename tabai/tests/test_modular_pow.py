import random
import sys

import pytest

from tabai_gpu import TabaiInt, modular
from tabai_gpu.core import GPUBigInt
from tabai_gpu.modular import BarrettResidues
from tabai_gpu.utils import gpu_to_int, int_to_gpu

sys.set_int_max_str_digits(0)


@pytest.fixture(params=["schoolbook", "ntt"])
def on_gpu(request, monkeypatch):
    """Keep small moduli off the host path, with either multiplication algorithm."""
    monkeypatch.setattr("tabai_gpu.modular._MODPOW_HOST_MAX_LIMBS", 0)
    if request.param == "ntt":
        monkeypatch.setattr("tabai_gpu.multiplication._MUL_SCHOOLBOOK_MAX_WORK", 0)
        monkeypatch.setattr("tabai_gpu.multiplication._MUL_SCHOOLBOOK_MAX_SHORT", 0)


def moduli(bits, rng):
    top = 1 << (bits - 1)
    return sorted({top, top | 1, 2 * top - 1, top | rng.getrandbits(bits)})


@pytest.mark.parametrize("bits", [1, 2, 31, 32, 33, 64, 65, 1000, 1024, 4096, 4097])
def test_matches_python(on_gpu, bits):
    rng = random.Random(bits)
    for m in moduli(bits, rng):
        for base in (0, 1, 2, m - 1, rng.getrandbits(bits + 40)):
            for exponent in (1, 2, 3, rng.getrandbits(30) | 1 << 29):
                assert pow(TabaiInt(base), exponent, m).to_cpu() == pow(base, exponent, m)


@pytest.mark.parametrize("exponent_bits", [8, 9, 197, 541, 1793, 4609])
def test_every_window_size(on_gpu, exponent_bits):
    rng = random.Random(exponent_bits)
    m, base = rng.getrandbits(300) | 1 << 299, rng.getrandbits(299)
    for exponent in (1 << (exponent_bits - 1), (1 << exponent_bits) - 1,
                     rng.getrandbits(exponent_bits) | 1 << (exponent_bits - 1)):
        assert pow(TabaiInt(base), exponent, m).to_cpu() == pow(base, exponent, m)


def test_exponent_one_skips_power_engine(on_gpu, monkeypatch):
    def unexpected_power(*args):
        raise AssertionError("exponent one must not prepare modular exponentiation")

    monkeypatch.setattr(modular.ModularExponentiator, "pow_trimmed", unexpected_power)
    for m in (1, -1, 19, -19, 2**6000 - 1, -(2**6000 - 1)):
        for base in (0, 1, -1, m - 1, m, m + 1, 2**50000 + 7, -(2**50000 + 7)):
            assert pow(TabaiInt(base), 1, m).to_cpu() == pow(base, 1, m)


@pytest.mark.parametrize("n_limbs", [1, 2, 3, 16, 64, 2048, 3000])
@pytest.mark.parametrize("top_limb", [1, 2**31, 2**32 - 17, 2**32 - 16, 2**32 - 1])
def test_residue_bound(on_gpu, n_limbs, top_limb):
    """Products of residues below (1 + 2^-29) m stay below it, at the largest inputs."""
    calc = GPUBigInt()
    low_bits = 32 * (n_limbs - 1)
    rng = random.Random(n_limbs * top_limb)
    for low in {0, (1 << low_bits) - 1, rng.getrandbits(low_bits) if low_bits else 0}:
        m = top_limb << low_bits | low
        residues = BarrettResidues(calc.adder, calc.multiplier, calc.divider._reciprocal,
                                   int_to_gpu(m), m.bit_length())
        largest = m + (m - 1 >> 29)
        for x in {largest, m, m - 1, rng.randrange(m)}:
            for y in {largest, 1, rng.randrange(m)}:
                z = gpu_to_int(residues.mul(residues.pad(int_to_gpu(x)),
                                            residues.pad(int_to_gpu(y))))
                assert z % m == x * y % m
                assert z << 29 < m * (2**29 + 1)


# Not in test_residue_bound: checking all its products on the host takes minutes at the
# smallest width whose reduction is cyclic.
@pytest.mark.parametrize("top_limb", [1, 2**32 - 1])
def test_cyclic_residue_bound(on_gpu, top_limb):
    calc = GPUBigInt()
    n_limbs = 32768
    rng = random.Random(top_limb)
    m = top_limb << 32 * (n_limbs - 1) | rng.getrandbits(32 * (n_limbs - 1))
    residues = BarrettResidues(calc.adder, calc.multiplier, calc.divider._reciprocal,
                               int_to_gpu(m), m.bit_length())
    largest = m + (m - 1 >> 29)
    for x, y in ((largest, largest), (m - 1, rng.randrange(m)), (rng.randrange(m), largest)):
        z = gpu_to_int(residues.mul(residues.pad(int_to_gpu(x)), residues.pad(int_to_gpu(y))))
        assert z % m == x * y % m
        assert z << 29 < m * (2**29 + 1)


_HOST_BITS = 32 * modular._MODPOW_HOST_MAX_LIMBS


@pytest.mark.parametrize("bits", [_HOST_BITS, _HOST_BITS + 1, 32_768, 65_536, 1 << 18, 250_001])
def test_default_thresholds(bits):
    rng = random.Random(bits)
    for m in (rng.getrandbits(bits) | 1 << (bits - 1), (1 << bits) - 1):
        base = rng.getrandbits(bits)
        assert pow(TabaiInt(base), 1000, m).to_cpu() == pow(base, 1000, m)


def test_fermat(on_gpu):
    prime = 2**521 - 1
    assert pow(TabaiInt(3), prime - 1, prime) == 1
    assert pow(TabaiInt(3), prime + 1, prime + 2) != 1


@pytest.mark.parametrize("bits", [5, 20_000])
def test_signs_follow_python(bits):
    m = (1 << bits) - 5
    for base in (7, -7, m, -m, 0, m + 3, -m - 3):
        for exponent in (0, 1, 2, 3):
            for modulus in (m, -m):
                expected = pow(base, exponent, modulus)
                assert pow(TabaiInt(base), exponent, modulus).to_cpu() == expected


@pytest.mark.parametrize("modulus", [1, -1])
@pytest.mark.parametrize("exponent", [0, 1, 5])
def test_unit_modulus(modulus, exponent):
    assert pow(TabaiInt(10), exponent, modulus).to_cpu() == 0


def test_operand_types():
    assert pow(TabaiInt(3), TabaiInt(100), TabaiInt(7)).to_cpu() == pow(3, 100, 7)
    assert pow(TabaiInt(3), 100, None).to_cpu() == 3**100
    # Python calls __rpow__ for three arguments only from 3.14 on.
    assert TabaiInt(100).__rpow__(3, 7).to_cpu() == pow(3, 100, 7)
    with pytest.raises(TypeError):
        pow(TabaiInt(3), 2, 7.0)
    with pytest.raises(TypeError):
        pow(TabaiInt(3), 2.0, 7)


def test_rejected_values():
    with pytest.raises(ValueError):
        pow(TabaiInt(3), 2, 0)
    with pytest.raises(ValueError):
        pow(TabaiInt(3), -1, 7)


def test_operands_are_not_modified(on_gpu):
    base, m = TabaiInt(3**400), TabaiInt(5**300)
    pow(base, 12345, m)
    assert (base.to_cpu(), m.to_cpu()) == (3**400, 5**300)
