import numpy as np

import cupy as cp
from tabai_gpu.columns import offset_args
from tabai_gpu.limbs import Trimmer
from tabai_gpu.utils import gpu_to_int, int_to_gpu


def value(limbs):
    return gpu_to_int(limbs)


def fits(x, n):
    return cp.asarray(np.frombuffer((x % (1 << 32 * n)).to_bytes(4 * n, "little"), dtype=np.uint32).copy())


def is_trimmed(limbs):
    return len(limbs) >= 1 and (len(limbs) == 1 or int(limbs[-1]) != 0)


def last_nonzero(x):
    return (x.bit_length() + 31) // 32 - 1


def offset_value(offset, operand, n):
    addend, length, shift, minus_at = offset_args(offset, operand, n)
    assert minus_at <= n
    return (value(addend[:length]) << 32 * shift) + (1 << 32 * n) - (1 << 32 * minus_at)


def approximates(b, p, x):
    return 1 << p < x * b + 4 * b and 2 * x * b + b <= 1 << (p + 1)


def reciprocal_range(b, p):
    return (1 << p) // b - 3, ((1 << (p + 1)) - b) // (2 * b)


class Launches:
    def __init__(self):
        self.latest = None
        self.borrow = False

    def record(self, result, borrow=False):
        self.latest, self.borrow = result, borrow
        return result


class SpecChain:
    def __init__(self, launches):
        self._launches = launches

    def _latest(self, result):
        assert result is self._launches.latest
        return value(result)

    def borrowed(self):
        return self._launches.borrow

    def last_nonzero(self, result):
        return last_nonzero(self._latest(result))

    def trim(self, result):
        x = self._latest(result)
        return int_to_gpu(x), x == 0


class SpecAdder:
    def __init__(self, launches):
        self._launches = launches

    def add(self, a, b):
        return self._launches.record(fits(value(a) + value(b), max(len(a), len(b)) + 1))

    def sub(self, a, b):
        return self._launches.record(fits(value(a) - value(b), max(len(a), len(b))), value(a) < value(b))

    def add_trimmed(self, a, b):
        x = value(self.add(a, b))
        return int_to_gpu(x), x == 0

    def sub_trimmed(self, a, b):
        x = value(self.sub(a, b))
        return int_to_gpu(x), x == 0

    def difference_trimmed(self, a, b):
        assert is_trimmed(a) and is_trimmed(b)
        x, y = value(a), value(b)
        self.sub(a, b)
        return int_to_gpu(abs(x - y)), x == y, x < y


def cyclic_residue(x, width):
    return x % ((1 << 32 * width) - 1)


def is_power_of_two(n):
    return n >= 1 and n & (n - 1) == 0


def cyclic_value(total, offset, operand, width):
    assert is_power_of_two(width)
    addend, length, shift, minus_at = offset_args(offset, operand, width)
    assert minus_at == width and shift < width and length <= 2 * width
    x = cyclic_residue(total + (value(addend[:length]) << 32 * shift), width)
    # Not any residue: the wrap of the reduction is only right below (B - 1) B^(width - 1).
    assert x < ((1 << 32) - 1) << 32 * (width - 1)
    return x


def _power_of_two_above(n):
    return 1 << (n - 1).bit_length()


# Not only the widths Multiplier.cyclic_width picks: callers may rely on no more than its
# theorem, a power of two at least min_width, or None.
CYCLIC_POLICIES = {
    "linear": None,
    "minimal": lambda la, lb, min_width: _power_of_two_above(min_width),
    "double": lambda la, lb, min_width: 2 * _power_of_two_above(min_width),
    "alternate": lambda la, lb, min_width: _power_of_two_above(min_width) if (la + lb + min_width) % 2 else None,
}


class SpecMultiplier:
    def __init__(self, launches, cyclic_widths=None):
        self._launches = launches
        self._cyclic_widths = cyclic_widths

    def mul(self, a, b, n_limbs=None, offset=None):
        if n_limbs is None:
            assert offset is None
            n_limbs = len(a) + len(b)
        x = value(a) * value(b) + offset_value(offset, a, n_limbs)
        return self._launches.record(fits(x, n_limbs))

    def by_fixed(self, b, len_a, n_limbs):
        def mul(a, offset=None):
            assert len(a) <= len_a
            return self.mul(a, b, n_limbs, offset)
        return mul

    def cyclic_width(self, la, lb, min_width, min_transform):
        assert min_width >= 1
        width = None if self._cyclic_widths is None else self._cyclic_widths(la, lb, min_width)
        assert width is None or (is_power_of_two(width) and min_width <= width and 2 * width < 2**31)
        return width

    def mul_cyclic(self, a, b, width, offset=None):
        assert len(a) <= width and len(b) <= width
        return self._launches.record(fits(cyclic_value(value(a) * value(b), offset, a, width), width))

    def by_fixed_cyclic(self, b, width):
        return lambda a, offset=None: self.mul_cyclic(a, b, width, offset)


class SpecTrimmer:
    cut = staticmethod(Trimmer.cut)

    def last_nonzero(self, limbs):
        assert len(limbs) > 0
        return last_nonzero(value(limbs))

    def trim(self, limbs):
        x = value(limbs)
        return int_to_gpu(x), x == 0

    def trim_with_bit_length(self, limbs):
        assert len(limbs) > 0
        x = value(limbs)
        return int_to_gpu(x), x.bit_length()


class SpecComparator:
    def compare(self, a, b):
        assert len(a) > 0 and len(b) > 0
        x, y = value(a), value(b)
        return (x > y) - (x < y)


class SpecReciprocal:
    def __init__(self, choose, padded):
        self._choose = choose
        self._padded = padded

    def compute(self, b, b_bits, p):
        assert is_trimmed(b) and value(b) > 0
        assert b_bits == value(b).bit_length() and p % 32 == 0 and b_bits + 32 <= p
        low, high = reciprocal_range(value(b), p)
        x = self._choose(low, high)
        return fits(x, (p - b_bits) // 32 + 1) if self._padded else int_to_gpu(x)


def reciprocals(rng):
    choices = [lambda low, high: low, lambda low, high: high, lambda low, high: rng.randint(low, high)]
    return [SpecReciprocal(choose, padded) for choose in choices for padded in (False, True)]


class SpecParts:
    def __init__(self, cyclic_widths=None):
        self.launches = Launches()
        self.chain = SpecChain(self.launches)
        self.adder = SpecAdder(self.launches)
        self.multiplier = SpecMultiplier(self.launches, cyclic_widths)
        self.trimmer = SpecTrimmer()
        self.comparator = SpecComparator()
        self.reducer = SpecReducer(self.launches)


class SpecReducer:
    def __init__(self, launches):
        self._launches = launches

    def reduce(self, columns, n_cols, n_limbs, offset=None):
        return self._launches.record(fits(columns_value(columns, n_cols) + offset_value(offset, columns, n_limbs), n_limbs))

    def reduce_cyclic(self, columns, n_cols, offset=None):
        width = n_cols // 2
        assert n_cols == 2 * width
        return self._launches.record(fits(cyclic_value(columns_value(columns, n_cols), offset, columns, width), width))


def columns_value(columns, n_cols):
    return sum(int(c) << (16 * i) for i, c in enumerate(columns.get().tolist()[:n_cols]))
