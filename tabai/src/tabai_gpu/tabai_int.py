from __future__ import annotations

import math
import threading

import cupy as cp

from .core import GPUBigInt
from .utils import int_to_gpu, gpu_to_int

# Scratch and scalar constants must belong to the active device and stream.
# Threads share CuPy's default stream, so engines are also per thread: otherwise
# two threads would overwrite each other's scratch and get wrong results.
# Lazy creation also avoids binding the whole module to the import-time GPU.
_local = threading.local()


def _get_engine() -> GPUBigInt:
    engines = _local.__dict__.setdefault("engines", {})
    key = (cp.cuda.runtime.getDevice(), cp.cuda.get_current_stream().ptr)
    engine = engines.get(key)
    if engine is None:
        engine = engines[key] = GPUBigInt()
    return engine


def _arr_is_zero(gpu: cp.ndarray) -> bool:
    # For a trimmed magnitude, len > 1 is always non-zero, so the (syncing)
    # single-element read only fires for a lone limb.
    return len(gpu) == 1 and int(gpu[0]) == 0


def _mag_cmp(a_gpu: cp.ndarray, b_gpu: cp.ndarray) -> int:
    """Compare two *trimmed* magnitudes.  Because a trimmed value's top limb is
    non-zero, a limb-count mismatch alone decides the comparison — skipping the
    compare-kernel launch/sync.  Equal lengths fall back to the engine compare.
    (Engine ``_compare`` also has untrimmed callers, so this shortcut lives only
    at the TabaiInt layer where the trimmed invariant always holds.)"""
    la, lb = len(a_gpu), len(b_gpu)
    if la != lb:
        return 1 if la > lb else -1
    return _get_engine()._compare(a_gpu, b_gpu)


class TabaiInt:
    def __init__(self, value: int | cp.ndarray, sign: int = 1, *,
                 _trimmed: bool = False, _zero: bool | None = None):
        if isinstance(value, cp.ndarray):
            if _trimmed:
                self._gpu = value
                self._zero = _zero            # None => compute lazily on demand
            else:
                # Trimming already yields zero-ness for free.
                self._gpu, self._zero = _get_engine()._trim_z(value)
            self._sign = sign
        else:
            self._sign = -1 if value < 0 else 1
            self._gpu = int_to_gpu(value)
            self._zero = (value == 0)
        # Zero's canonical sign is +1.  A +sign value is already canonical, so
        # only a negative sign can need flipping — letting positive results skip
        # the (possibly syncing) zero test entirely.
        if self._sign != 1 and self._is_zero():
            self._sign = 1

    def _is_zero(self) -> bool:
        z = self._zero
        if z is None:
            z = _arr_is_zero(self._gpu)
            self._zero = z
        return z

    def __bool__(self) -> bool:
        return not self._is_zero()

    @staticmethod
    def _coerce(other: TabaiInt | int) -> TabaiInt:
        if isinstance(other, TabaiInt):
            return other
        if isinstance(other, int):
            return TabaiInt(other)
        return NotImplemented

    def to_cpu(self) -> int:
        val = gpu_to_int(self._gpu)
        return val if self._sign == 1 else -val

    def __neg__(self) -> TabaiInt:
        # Magnitude arrays are immutable after construction (every kernel writes
        # a fresh output or engine-owned scratch, never an operand), so the
        # sign-flipped view can safely alias self._gpu without a copy.
        if self._is_zero():
            return TabaiInt(self._gpu, 1, _trimmed=True, _zero=True)
        return TabaiInt(self._gpu, -self._sign, _trimmed=True, _zero=False)

    def __abs__(self) -> TabaiInt:
        # Same immutability invariant as __neg__: share, don't copy.
        return TabaiInt(self._gpu, 1, _trimmed=True, _zero=self._zero)

    def __add__(self, other: TabaiInt | int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        if self._sign == other._sign:
            result, z = _get_engine().add_trimmed(self._gpu, other._gpu)
            return TabaiInt(result, self._sign, _trimmed=True, _zero=z)
        cmp = _mag_cmp(self._gpu, other._gpu)
        if cmp == 0:
            return TabaiInt(0)
        if cmp > 0:
            result, z = _get_engine().sub_trimmed(self._gpu, other._gpu)
            return TabaiInt(result, self._sign, _trimmed=True, _zero=z)
        result, z = _get_engine().sub_trimmed(other._gpu, self._gpu)
        return TabaiInt(result, other._sign, _trimmed=True, _zero=z)

    def __sub__(self, other: TabaiInt | int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        # Equivalent to self + (-other), but inlined so other._gpu is not copied.
        if self._sign != other._sign:
            result, z = _get_engine().add_trimmed(self._gpu, other._gpu)
            return TabaiInt(result, self._sign, _trimmed=True, _zero=z)
        cmp = _mag_cmp(self._gpu, other._gpu)
        if cmp == 0:
            return TabaiInt(0)
        if cmp > 0:
            result, z = _get_engine().sub_trimmed(self._gpu, other._gpu)
            return TabaiInt(result, self._sign, _trimmed=True, _zero=z)
        result, z = _get_engine().sub_trimmed(other._gpu, self._gpu)
        return TabaiInt(result, -other._sign, _trimmed=True, _zero=z)

    def __mul__(self, other: TabaiInt | int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        if self._is_zero() or other._is_zero():
            return TabaiInt(0)
        result, z = _get_engine().mul_trimmed(self._gpu, other._gpu)
        return TabaiInt(result, self._sign * other._sign, _trimmed=True, _zero=z)

    def __floordiv__(self, other: TabaiInt | int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        q, _ = divmod(self, other)
        return q

    def __mod__(self, other: TabaiInt | int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        _, r = divmod(self, other)
        return r

    def __divmod__(self, other: TabaiInt | int) -> tuple[TabaiInt, TabaiInt]:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        q_gpu, r_gpu = _get_engine().divmod(self._gpu, other._gpu)
        # q_gpu, r_gpu are trimmed magnitudes from the engine.
        if _arr_is_zero(r_gpu):
            q_zero = _arr_is_zero(q_gpu)
            sign = 1 if q_zero else self._sign * other._sign
            return TabaiInt(q_gpu, sign, _trimmed=True, _zero=q_zero), TabaiInt(0)
        if self._sign == other._sign:
            # r is non-zero here; q may still be zero (dividend < divisor), so
            # leave q's zero flag lazy rather than asserting it.
            return (TabaiInt(q_gpu, 1, _trimmed=True),
                    TabaiInt(r_gpu, self._sign, _trimmed=True, _zero=False))
        q_adj = _get_engine().add(q_gpu, _get_engine()._one)
        r_adj = _get_engine().sub(other._gpu, r_gpu)
        return TabaiInt(q_adj, -1), TabaiInt(r_adj, other._sign)

    def __radd__(self, other: int) -> TabaiInt:
        return self.__add__(other)

    def __rsub__(self, other: int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__sub__(self)

    def __rmul__(self, other: int) -> TabaiInt:
        return self.__mul__(other)

    def __rfloordiv__(self, other: int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__floordiv__(self)

    def __rmod__(self, other: int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__mod__(self)

    def __rdivmod__(self, other: int) -> tuple[TabaiInt, TabaiInt]:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__divmod__(self)

    def __pow__(self, other: TabaiInt | int) -> TabaiInt:
        if isinstance(other, TabaiInt):
            exp = other.to_cpu()
        elif isinstance(other, int):
            exp = int(other)
        else:
            return NotImplemented
        if exp < 0:
            raise ValueError("negative exponent is not supported")
        if exp == 0:
            return TabaiInt(1)
        if exp == 1:
            return TabaiInt(self._gpu, self._sign, _trimmed=True, _zero=self._zero)
        calc = _get_engine()
        base_gpu = self._gpu
        result_sign = self._sign if exp & 1 else 1
        # Upper bound on log2(|base|) from its top two limbs, in 2^-40 units.
        top = gpu_to_int(base_gpu[-2:])
        if len(base_gpu) == 1 and top <= 1:
            return TabaiInt(result_sign * top)
        low_limbs = max(0, len(base_gpu) - 2)
        log2_base = ((32 * low_limbs << 40) + 1
                     + math.ceil(math.log2(top + 1 if low_limbs else top) * (1 << 40)))

        def mul(x, y, e):
            """x * y == |base|**e, cut to the limbs that value can occupy.

            A raw product keeps len(x) + len(y) limbs.  Left alone, the unused
            top limbs double with every squaring (3**n would need n limbs).  The
            bound is computed on the host, so this costs no GPU sync.
            """
            return calc.mul(x, y)[:(e * log2_base >> 40) // 32 + 1]

        n_bits = exp.bit_length()

        # Sliding-window exponent size.  k=1 collapses to plain left-to-right
        # binary; larger k amortises more squarings per mul at the cost of
        # 2^(k-1)-1 precompute muls.  Thresholds chosen near the breakeven
        # 2^(k-1) ≈ n_bits/(k+1) - n_bits/(k+2).
        if n_bits <= 8:
            k = 1
        elif n_bits <= 24:
            k = 2
        elif n_bits <= 70:
            k = 3
        elif n_bits <= 196:
            k = 4
        elif n_bits <= 540:
            k = 5
        else:
            k = 6

        if k == 1:
            odd_powers = [base_gpu]
        else:
            base_sq = mul(base_gpu, base_gpu, 2)
            odd_powers = [base_gpu]
            for e in range(3, 1 << k, 2):
                odd_powers.append(mul(odd_powers[-1], base_sq, e))

        # Left-to-right scan with sliding window.  The MSB is always 1, so the
        # first iteration seeds result_gpu via odd_powers (skipping the wasteful
        # "result=1, then mul by base" of the right-to-left form).
        # exp >> (i + 1) is the exponent result_gpu currently stands for.
        i = n_bits - 1
        result_gpu = None
        while i >= 0:
            if not (exp >> i) & 1:
                result_gpu = mul(result_gpu, result_gpu, exp >> i)
                i -= 1
                continue
            lo = max(0, i - k + 1)
            j = lo
            while not (exp >> j) & 1:
                j += 1
            win_bits = i - j + 1
            v = (exp >> j) & ((1 << win_bits) - 1)
            if result_gpu is None:
                result_gpu = odd_powers[(v - 1) >> 1]
            else:
                e = exp >> (i + 1)
                for _ in range(win_bits):
                    e *= 2
                    result_gpu = mul(result_gpu, result_gpu, e)
                result_gpu = mul(result_gpu, odd_powers[(v - 1) >> 1], e + v)
            i = j - 1

        return TabaiInt(result_gpu, result_sign)

    def __rpow__(self, other: int) -> TabaiInt:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return other.__pow__(self)

    def _cmp(self, other: TabaiInt) -> int:
        if self._sign != other._sign:
            return 1 if self._sign > other._sign else -1
        cmp = _mag_cmp(self._gpu, other._gpu)
        if self._sign == -1:
            cmp = -cmp
        return cmp

    def __eq__(self, other: object) -> bool:
        coerced = self._coerce(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self._cmp(coerced) == 0

    def __ne__(self, other: object) -> bool:
        coerced = self._coerce(other)
        if coerced is NotImplemented:
            return NotImplemented
        return self._cmp(coerced) != 0

    def __lt__(self, other: TabaiInt | int) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self._cmp(other) < 0

    def __le__(self, other: TabaiInt | int) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self._cmp(other) <= 0

    def __gt__(self, other: TabaiInt | int) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self._cmp(other) > 0

    def __ge__(self, other: TabaiInt | int) -> bool:
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self._cmp(other) >= 0

    def __repr__(self) -> str:
        return f"TabaiInt({self.to_cpu()})"
