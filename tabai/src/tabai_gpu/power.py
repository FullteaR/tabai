from bisect import bisect_left
import math

from .utils import gpu_to_int

# Entry k-1 is the longest exponent, in bits, for which a k-bit window is used.
# Not one fixed window: k bits cost 2^(k-1) - 1 extra products up front, which short
# exponents never earn back.
# Not more than 8 bits: each further bit doubles the table in GPU memory and saves at
# most 1% of the products.
_POW_WINDOW_LIMITS = (8, 24, 70, 196, 540, 1792, 4608)

_LOG2_FRACTION_BITS = 40


def sliding_window(mul, base, exp):
    # Not exp >> i for each bit: every shift copies the whole exponent, which is as long
    # as the modulus in a primality test.
    bits = f"{exp:b}"
    k = 1 + bisect_left(_POW_WINDOW_LIMITS, len(bits))
    odd_powers = [base]
    if k > 1:
        base_squared = mul(base, base)
        for _ in range(3, 1 << k, 2):
            odd_powers.append(mul(odd_powers[-1], base_squared))

    # Not started from 1: the squarings of 1 would be wasted launches.
    result = None
    i = 0
    while i < len(bits):
        if bits[i] == "0":
            result = mul(result, result)
            i += 1
            continue
        window = bits[i:i + k].rstrip("0")
        odd_power = odd_powers[int(window, 2) >> 1]
        if result is None:
            result = odd_power
        else:
            for _ in window:
                result = mul(result, result)
            result = mul(result, odd_power)
        i += len(window)
    return result


class Exponentiator:
    def __init__(self, multiplier, chain):
        self._multiplier = multiplier
        self._chain = chain

    def pow_trimmed(self, base, exp):
        top = gpu_to_int(base[-2:])
        if len(base) == 1 and top <= 1:
            return base, top == 0
        if exp == 1:
            return base, False
        log2_base = self._log2_upper_bound(len(base), top)

        # Not the full len(x) + len(y) limbs: the unused top limbs double with every
        # squaring, so 3**n would need n limbs.  Not trimmed either: that would cost a
        # GPU->CPU sync per product.
        def mul(x, y):
            (x_limbs, x_exp), (y_limbs, y_exp) = x, y
            e = x_exp + y_exp
            max_bits = e * log2_base >> _LOG2_FRACTION_BITS
            n_limbs = min(len(x_limbs) + len(y_limbs), max_bits // 32 + 1)
            return self._multiplier.mul(x_limbs, y_limbs, n_limbs), e

        power, _ = sliding_window(mul, (base, 1), exp)
        return self._chain.trim(power)

    @staticmethod
    def _log2_upper_bound(n_limbs, top):
        low_limbs = max(0, n_limbs - 2)
        fraction = math.log2(top + 1 if low_limbs else top)
        # math.log2 alone is not an upper bound: it may round down, hence the + 1.
        return ((32 * low_limbs << _LOG2_FRACTION_BITS) + 1
                + math.ceil(fraction * (1 << _LOG2_FRACTION_BITS)))
