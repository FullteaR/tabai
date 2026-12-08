import cupy as cp

from .utils import gpu_to_int, int_to_gpu

# Small dividends do not use the GPU: the Newton steps' launches take longer than a
# host division including both transfers.
_DIV_NEWTON_THRESHOLD_LIMBS = 2560

# Not a one-limb seed: host division at this size is cheaper than the Newton steps it
# replaces.
_DIV_SEED_BITS = 16384


class Divider:
    def __init__(self, adder, multiplier, trimmer, comparator):
        self._adder = adder
        self._multiplier = multiplier
        self._trimmer = trimmer
        self._comparator = comparator
        self._reciprocal = NewtonReciprocal(adder, multiplier)
        self._one = int_to_gpu(1)

    def divmod(self, a, b):
        b, b_bits = self._trimmer.trim_with_bit_length(b)
        if b_bits == 0:
            raise ZeroDivisionError("division by zero")
        a, a_bits = self._trimmer.trim_with_bit_length(a)
        if a_bits < b_bits:
            return int_to_gpu(0), a
        if len(a) <= _DIV_NEWTON_THRESHOLD_LIMBS:
            q, r = divmod(gpu_to_int(a), gpu_to_int(b))
            return int_to_gpu(q), int_to_gpu(r)
        if a_bits == b_bits:
            if self._comparator.compare(a, b) < 0:
                return int_to_gpu(0), a
            return int_to_gpu(1), self._trimmer.trim(self._adder.sub(a, b))[0]
        return self._divmod_newton(a, b, b_bits)

    def _divmod_newton(self, a, b, b_bits):
        mul, sub = self._multiplier.mul, self._adder.sub
        # Not a correction loop after this estimate.  x is low by less than 4 and
        # a < 2^(p-32); the dropped limbs of a are worth less than 2^-32.  So
        # a/b - 2^-29 - 1 < q <= a/b: q is exact or 1 too low.
        p_limbs = len(a) + 1
        x = self._reciprocal.compute(b, b_bits, 32 * p_limbs)
        drop = max(0, len(b) - 2)
        q, _ = self._trimmer.trim(mul(a[drop:], x)[p_limbs - drop:])

        # Not a full-width subtraction: 0 <= a - q*b < 2b.
        n_r = len(b) + 1
        r = sub(a[:n_r], mul(q, b)[:n_r])
        if self._comparator.compare(r, b) >= 0:
            r = sub(r, b)
            q, _ = self._trimmer.trim(self._adder.add(q, self._one))
        return q, self._trimmer.trim(r)[0]


class NewtonReciprocal:
    def __init__(self, adder, multiplier):
        self._adder = adder
        self._multiplier = multiplier
        self._zero = int_to_gpu(0)
        self._one = int_to_gpu(1)

    # Not the exact floor(2^p / b): that needs a verifying product and a GPU->CPU sync.
    # 0.5 <= 2^p/b - x < 4 is enough for the caller.  Proof, for a trimmed b of b_bits
    # bits, p % 32 == 0 and p >= b_bits + 32:
    #
    # Write r(e) = 2^e / b and q(e) = e - b_bits, so 2^q < r(e) <= 2^(q+1).  A step takes
    # y ~ r(e) to z ~ r(E) by z = 2^(E-e) * y * (1 + D/2^e) with D = 2^e - b*y.
    # Invariant: 0.5 <= r(e) - y < 4.  D is therefore positive and has a known width.
    # Per step, in units of the last place of z:
    #   * Newton's own error is below 0.5, because q(E) <= 2 q(e) - 5;
    #   * dropping low limbs of b raises z by at most 0.5;
    #   * dropping low limbs of D lowers z by less than 0.5;
    #   * the final floor and the explicit "- 1" lower it by less than 2.
    # The "- 1" outweighs the only upward error, which restores the invariant.
    def compute(self, b, b_bits, p):
        e, *targets = self._exponents(b_bits, p)
        y = self._seed(b, b_bits, e)
        for e_next in targets:
            y = self._step(b, b_bits, y, e, e_next)
            e = e_next
        return y

    # Not chosen upwards from the seed: rounding up to whole limbs would then outrun
    # the precision reached so far.
    @staticmethod
    def _exponents(b_bits, p):
        exponents = [p]
        while exponents[-1] - b_bits > _DIV_SEED_BITS:
            q_prev = (exponents[-1] - b_bits + 6) // 2
            exponents.append((b_bits + q_prev + 31) // 32 * 32)
        return exponents[::-1]

    @staticmethod
    def _seed(b, b_bits, e):
        k = max(0, len(b) - ((e - b_bits + 2 + 31) // 32 + 1))
        # Not rounded down when cut: the seed would exceed 2^e / b.
        b_top = gpu_to_int(b[k:]) + (1 if k else 0)
        return int_to_gpu((1 << (e - 32 * k)) // b_top - 1)

    def _step(self, b, b_bits, y, e, e_next):
        mul, add, sub = self._multiplier.mul, self._adder.add, self._adder.sub
        guard = 2
        q, q_next = e - b_bits, e_next - b_bits
        k = max(0, (b_bits - 1 - q_next - guard) // 32)
        bt_bits = b_bits - 32 * k
        width = (bt_bits + 3 + 31) // 32
        # Not 2^e - b*y at full width: the difference fits in the low limbs of -(b*y).
        d = sub(self._zero, mul(b[k:], y)[:width])
        j = max(0, (q + bt_bits - q_next - guard) // 32)
        correction = mul(y, d[j:])[(2 * e - e_next) // 32 - j - k:]
        lifted = cp.concatenate([cp.zeros((e_next - e) // 32, dtype=cp.uint32), y])
        z = add(lifted, correction)[:q_next // 32 + 1]
        # Not z itself: dropping limbs of b may have pushed it above 2^e_next / b.
        return sub(z, self._one)
