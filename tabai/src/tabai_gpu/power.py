from bisect import bisect_left
import math

from .utils import gpu_to_int

# Entry k-1 is the longest exponent, in bits, for which a k-bit window is used.
# Not one fixed window: k bits cost 2^(k-1) - 1 extra products up front, which short
# exponents never earn back.
_POW_WINDOW_LIMITS = (8, 24, 70, 196, 540)

_LOG2_FRACTION_BITS = 40


class Exponentiator:
    def __init__(self, multiplier, trimmer):
        self._multiplier = multiplier
        self._trimmer = trimmer

    def pow_trimmed(self, base, exp):
        top = gpu_to_int(base[-2:])
        if len(base) == 1 and top <= 1:
            return base, top == 0
        log2_base = self._log2_upper_bound(len(base), top)

        # Not the full len(x) + len(y) limbs: the unused top limbs double with every
        # squaring, so 3**n would need n limbs.  Not trimmed either: that would cost a
        # GPU->CPU sync per product.
        def mul(x, y, e):
            max_bits = e * log2_base >> _LOG2_FRACTION_BITS
            return self._multiplier.mul(x, y)[:max_bits // 32 + 1]

        return self._trimmer.trim(self._sliding_window(mul, base, exp))

    @staticmethod
    def _log2_upper_bound(n_limbs, top):
        low_limbs = max(0, n_limbs - 2)
        fraction = math.log2(top + 1 if low_limbs else top)
        # math.log2 alone is not an upper bound: it may round down, hence the + 1.
        return ((32 * low_limbs << _LOG2_FRACTION_BITS) + 1
                + math.ceil(fraction * (1 << _LOG2_FRACTION_BITS)))

    @staticmethod
    def _sliding_window(mul, base, exp):
        i = exp.bit_length()
        k = 1 + bisect_left(_POW_WINDOW_LIMITS, i)
        odd_powers = [base]
        if k > 1:
            base_squared = mul(base, base, 2)
            for e in range(3, 1 << k, 2):
                odd_powers.append(mul(odd_powers[-1], base_squared, e))

        # Not started from 1: the squarings of 1 would be wasted launches.
        result = None
        while i:
            if not (exp >> (i - 1)) & 1:
                i -= 1
                result = mul(result, result, exp >> i)
                continue
            j = max(0, i - k)
            while not (exp >> j) & 1:
                j += 1
            window = (exp >> j) & ((1 << (i - j)) - 1)
            if result is None:
                result = odd_powers[window >> 1]
            else:
                e = exp >> i
                for _ in range(i - j):
                    e *= 2
                    result = mul(result, result, e)
                result = mul(result, odd_powers[window >> 1], e + window)
            i = j
        return result
