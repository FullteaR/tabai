from __future__ import annotations

import functools
import math
import threading

import cupy as cp

from .core import GPUBigInt
from .division import _DIV_NEWTON_THRESHOLD_LIMBS
from .utils import int_to_gpu, gpu_to_int

# 2048 bits are 617 digits.  Not more: Python can be set to reject integers of more than
# 640 digits, and repr must not raise.
_REPR_MAX_DECIMAL_LIMBS = 64

# Not one engine per device: threads share CuPy's default stream and would overwrite
# each other's scratch.  Not created on import: that would bind it to the GPU that
# happens to be current then.
_local = threading.local()


def _get_engine() -> GPUBigInt:
    engines = _local.__dict__.setdefault("engines", {})
    key = (cp.cuda.runtime.getDevice(), cp.cuda.get_current_stream().ptr)
    engine = engines.get(key)
    if engine is None:
        engine = engines[key] = GPUBigInt()
    return engine


def _is_zero_magnitude(trimmed: cp.ndarray) -> bool:
    return len(trimmed) == 1 and int(trimmed[0]) == 0


# The length shortcut is not in the engine's compare: that also gets untrimmed operands.
def _compare_magnitudes(a: cp.ndarray, b: cp.ndarray) -> int:
    if len(a) != len(b):
        return 1 if len(a) > len(b) else -1
    return _get_engine().compare(a, b)


def _with_tabai_operand(method):
    @functools.wraps(method)
    def wrapper(self, other):
        if not isinstance(other, TabaiInt):
            if not isinstance(other, int):
                return NotImplemented
            other = TabaiInt(other)
        return method(self, other)
    return wrapper


class TabaiInt:
    """An integer built from a Python int or a snapshot of low-to-high uint32 limbs."""

    def __init__(self, value: int | cp.ndarray, sign: int = 1):
        if isinstance(value, cp.ndarray):
            if value.dtype != cp.uint32:
                raise TypeError("TabaiInt limbs must have dtype uint32")
            if len(value.shape) != 1:
                raise ValueError("TabaiInt limbs must be one-dimensional")
            # Trim can return a view. Snapshot first so the kernel also sees
            # contiguous limbs when the caller passes a strided view.
            gpu, zero = _get_engine().trim(value.copy())
        else:
            sign = -1 if value < 0 else 1
            gpu, zero = int_to_gpu(value), value == 0
        self._assign(gpu, zero, sign)

    # Not through __init__: it would trim again, at the cost of a launch and a sync.
    @staticmethod
    def _from_trimmed(gpu: cp.ndarray, zero: bool | None, sign: int) -> TabaiInt:
        result = TabaiInt.__new__(TabaiInt)
        result._assign(gpu, zero, sign)
        return result

    def _assign(self, gpu: cp.ndarray, zero: bool | None, sign: int) -> None:
        self._gpu = gpu
        self._zero = zero
        self._sign = sign
        # Not checked for positive values: an unknown zero flag costs a GPU->CPU sync.
        if sign != 1 and self._is_zero():
            self._sign = 1

    def _is_zero(self) -> bool:
        if self._zero is None:
            self._zero = _is_zero_magnitude(self._gpu)
        return self._zero

    def __bool__(self) -> bool:
        return not self._is_zero()

    def to_cpu(self) -> int:
        val = gpu_to_int(self._gpu)
        return val if self._sign == 1 else -val

    def __repr__(self) -> str:
        if len(self._gpu) <= _REPR_MAX_DECIMAL_LIMBS:
            return f"TabaiInt({self.to_cpu()})"
        # Not the leading decimal digits: they need a division by a huge power of ten.
        head, tail = gpu_to_int(self._gpu[-2:]), gpu_to_int(self._gpu[:2])
        bits = 32 * (len(self._gpu) - 2) + head.bit_length()
        sign = "-" if self._sign < 0 else ""
        return f"TabaiInt({sign}0x{head:x}...{tail:016x}, {bits} bits)"

    # Only internally owned magnitudes are shared. Operations never write to them.
    def __neg__(self) -> TabaiInt:
        return self._from_trimmed(self._gpu, self._is_zero(), -self._sign)

    def __abs__(self) -> TabaiInt:
        return self._from_trimmed(self._gpu, self._zero, 1)

    @_with_tabai_operand
    def __add__(self, other: TabaiInt | int) -> TabaiInt:
        return self._add_with_sign(other, other._sign)

    # Not self + (-other): negating may need a GPU->CPU sync.
    @_with_tabai_operand
    def __sub__(self, other: TabaiInt | int) -> TabaiInt:
        return self._add_with_sign(other, -other._sign)

    def _add_with_sign(self, other: TabaiInt, other_sign: int) -> TabaiInt:
        engine = _get_engine()
        if self._sign == other_sign:
            return self._from_trimmed(*engine.add_trimmed(self._gpu, other._gpu), self._sign)
        limbs, zero, negative = engine.difference_trimmed(self._gpu, other._gpu)
        return self._from_trimmed(limbs, zero, other_sign if negative else self._sign)

    @_with_tabai_operand
    def __mul__(self, other: TabaiInt | int) -> TabaiInt:
        if self._is_zero() or other._is_zero():
            return TabaiInt(0)
        return self._from_trimmed(*_get_engine().mul_trimmed(self._gpu, other._gpu),
                                  self._sign * other._sign)

    @_with_tabai_operand
    def __divmod__(self, other: TabaiInt | int) -> tuple[TabaiInt, TabaiInt]:
        engine = _get_engine()
        q, r = engine.divmod(self._gpu, other._gpu)
        if _is_zero_magnitude(r):
            return (self._from_trimmed(q, _is_zero_magnitude(q), self._sign * other._sign),
                    TabaiInt(0))
        if self._sign == other._sign:
            return self._from_trimmed(q, None, 1), self._from_trimmed(r, False, self._sign)
        r, _, _ = engine.difference_trimmed(other._gpu, r)
        return (self._from_trimmed(*engine.add_trimmed(q, engine.one), -1),
                self._from_trimmed(r, False, other._sign))

    @_with_tabai_operand
    def __floordiv__(self, other: TabaiInt | int) -> TabaiInt:
        return divmod(self, other)[0]

    @_with_tabai_operand
    def __mod__(self, other: TabaiInt | int) -> TabaiInt:
        return divmod(self, other)[1]

    # The exponent is not coerced: it is scanned on the host, so an int stays there.
    def __pow__(self, other: TabaiInt | int,
                modulus: TabaiInt | int | None = None) -> TabaiInt:
        if isinstance(other, TabaiInt):
            exp = other.to_cpu()
        elif isinstance(other, int):
            exp = int(other)
        else:
            return NotImplemented
        if not isinstance(modulus, (TabaiInt, int, type(None))):
            return NotImplemented
        if exp < 0:
            raise ValueError("negative exponent is not supported")
        if modulus is not None:
            return self._pow_mod(
                exp, modulus if isinstance(modulus, TabaiInt) else TabaiInt(modulus))
        if exp == 0:
            return TabaiInt(1)
        if exp == 1:
            return self._from_trimmed(self._gpu, self._zero, self._sign)
        return self._from_trimmed(*_get_engine().pow_trimmed(self._gpu, exp),
                                  self._sign if exp & 1 else 1)

    def _pow_mod(self, exp: int, modulus: TabaiInt) -> TabaiInt:
        if not modulus:
            raise ValueError("pow() 3rd argument cannot be 0")
        if exp == 0:
            return TabaiInt(1) % modulus
        if exp == 1:
            return self % modulus
        magnitude = abs(modulus)
        residue = self % magnitude
        power = self._from_trimmed(
            *_get_engine().pow_mod_trimmed(residue._gpu, exp, magnitude._gpu), 1)
        return power + modulus if modulus._sign < 0 and power else power

    def __radd__(self, other: int) -> TabaiInt:
        return self.__add__(other)

    def __rmul__(self, other: int) -> TabaiInt:
        return self.__mul__(other)

    # Reflected methods do not use the operator itself: in a subclass that overrides one
    # and calls super(), Python would dispatch straight back to the override.
    @_with_tabai_operand
    def __rsub__(self, other: int) -> TabaiInt:
        return other.__sub__(self)

    @_with_tabai_operand
    def __rfloordiv__(self, other: int) -> TabaiInt:
        return other.__floordiv__(self)

    @_with_tabai_operand
    def __rmod__(self, other: int) -> TabaiInt:
        return other.__mod__(self)

    @_with_tabai_operand
    def __rdivmod__(self, other: int) -> tuple[TabaiInt, TabaiInt]:
        return other.__divmod__(self)

    def __rpow__(self, other: int, modulus: TabaiInt | int | None = None) -> TabaiInt:
        if not isinstance(other, int):
            return NotImplemented
        return TabaiInt(other).__pow__(self, modulus)

    def _compare(self, other: TabaiInt) -> int:
        if self._sign != other._sign:
            return self._sign
        return self._sign * _compare_magnitudes(self._gpu, other._gpu)

    @_with_tabai_operand
    def __eq__(self, other: object) -> bool:
        return self._compare(other) == 0

    @_with_tabai_operand
    def __lt__(self, other: TabaiInt | int) -> bool:
        return self._compare(other) < 0

    @_with_tabai_operand
    def __le__(self, other: TabaiInt | int) -> bool:
        return self._compare(other) <= 0

    @_with_tabai_operand
    def __gt__(self, other: TabaiInt | int) -> bool:
        return self._compare(other) > 0

    @_with_tabai_operand
    def __ge__(self, other: TabaiInt | int) -> bool:
        return self._compare(other) >= 0


def _gcd_value(a: TabaiInt | int, b: TabaiInt | int) -> int:
    if not isinstance(a, (TabaiInt, int)) or not isinstance(b, (TabaiInt, int)):
        raise TypeError("gcd operands must be TabaiInt or int")

    # One Euclidean step on the GPU reduces the transfer for very unequal
    # magnitudes. Finish on the host to avoid a sync per Euclidean step.
    if isinstance(a, TabaiInt) and isinstance(b, TabaiInt):
        x, y = a._gpu, b._gpu
        if len(x) < len(y):
            x, y = y, x
        if len(y) == 1:
            small = int(y[0])
            return 1 if small == 1 else math.gcd(gpu_to_int(x), small)
        if len(x) > max(_DIV_NEWTON_THRESHOLD_LIMBS, 2 * len(y)):
            x = _get_engine().divmod(x, y)[1]
        return math.gcd(gpu_to_int(x), gpu_to_int(y))
    return math.gcd(a.to_cpu() if isinstance(a, TabaiInt) else a,
                    b.to_cpu() if isinstance(b, TabaiInt) else b)


def gcd(a: TabaiInt | int, b: TabaiInt | int) -> TabaiInt:
    """Return the nonnegative GCD in a fresh GPU buffer, including gcd(0, 0) = 0."""
    return TabaiInt(_gcd_value(a, b))


def is_coprime(a: TabaiInt | int, b: TabaiInt | int) -> bool:
    """Test whether the GCD is one without allocating a GPU result."""
    return _gcd_value(a, b) == 1
