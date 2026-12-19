import cupy as cp

from .columns import Offset
from .power import sliding_window
from .utils import complement, gpu_to_int, int_to_gpu

# Small moduli do not use the GPU: launching the kernels of one step takes longer than
# the same step on the host.
_MODPOW_HOST_MAX_LIMBS = 160

# Not cyclic below this linear transform length: shorter transforms take about as long
# as ones of half the length, so the launch of the wrap would only add.
_MODPOW_CYCLIC_MIN_TRANSFORM = 1 << 17


class ModularExponentiator:
    def __init__(self, adder, multiplier, trimmer, comparator, reciprocal):
        self._adder = adder
        self._multiplier = multiplier
        self._trimmer = trimmer
        self._comparator = comparator
        self._reciprocal = reciprocal

    def pow_trimmed(self, base, exp, modulus):
        if len(modulus) <= _MODPOW_HOST_MAX_LIMBS:
            power = pow(gpu_to_int(base), exp, gpu_to_int(modulus))
            return int_to_gpu(power), power == 0
        modulus, bits = self._trimmer.trim_with_bit_length(modulus)
        residues = BarrettResidues(self._adder, self._multiplier, self._reciprocal,
                                   modulus, bits)
        power = sliding_window(residues.mul, residues.pad(base), exp)
        if self._comparator.compare(power, modulus) >= 0:
            power = self._adder.sub(power, modulus)
        return self._trimmer.trim(power)


class BarrettResidues:
    # Not Montgomery form: it takes as many products and excludes even moduli.
    #
    # Not reduced below m after every product: the comparison would cost a GPU->CPU
    # sync.  Residues stay below (1 + d) m with d = 2^-29.  Proof, for B = 2^32 and
    # B^(L-1) <= m < B^L.  Let a be the product of two residues, so
    # a < (1 + d)^2 m^2 < (1 + d)^2 m B^L.  The estimate of a/m is low by
    #   * less than 4 (1 + d)^2 / B, because x is less than 4 below B^(2L+1) / m;
    #   * less than 1 / B, because the dropped limbs of a are below B^(L-2) <= m / B.
    # Together that is below 8 / B = d.  The floor then gives a/m - 1 - d < q <= a/m, so
    # 0 <= a - q m < (1 + d) m.
    def __init__(self, adder, multiplier, reciprocal, m, m_bits):
        self._multiplier = multiplier
        n = len(m)
        # Not always n + 1 limbs: when n is a power of two, the spare limb would double
        # the transforms.  Below this top limb m < (1 - 2^-28) B^n, so residues and
        # quotients, all below (1 + d)^2 m, fit in n limbs.
        self._width = n if int(m[-1]) < 2**32 - 16 else n + 1
        self._drop = max(0, n - 2)
        p_limbs = 2 * n + 1
        self._q_start = p_limbs - self._drop
        x = reciprocal.compute(m, m_bits, 32 * p_limbs)
        self._mul_reciprocal = multiplier.by_fixed(
            x, 2 * self._width - self._drop, self._q_start + self._width)
        # Not m itself: a - q m would need a launch for the subtraction, but a + q (-m)
        # fits into the one that computes the product.
        # Not always mod B^width: mod B^w - 1, with w >= width, a - q m is
        # a + q (B^w - 1 - m), whose transform has half the length.  It is below (1 + d) m,
        # which is below (B - 1) B^(w - 1) both for width = n, where m < (1 - 2^-28) B^n,
        # and for width = n + 1, and a has 2 width <= 2w limbs.
        cyclic = multiplier.cyclic_width(self._width, self._width, self._width,
                                         _MODPOW_CYCLIC_MIN_TRANSFORM)
        if cyclic is None:
            minus_m = adder.sub(int_to_gpu(0), self.pad(m))
            mul_minus_m = multiplier.by_fixed(minus_m, self._width, self._width)
            self._reduce = lambda q, a: mul_minus_m(q, Offset(a[:self._width]))
        else:
            mul_minus_m = multiplier.by_fixed_cyclic(complement(m, cyclic), cyclic)
            self._reduce = lambda q, a: mul_minus_m(q, Offset(a))[:self._width]

    def pad(self, limbs):
        padded = cp.zeros(self._width, dtype=cp.uint32)
        padded[:len(limbs)] = limbs
        return padded

    def mul(self, x, y):
        a = self._multiplier.mul(x, y)
        q = self._mul_reciprocal(a[self._drop:])[self._q_start:]
        return self._reduce(q, a)
