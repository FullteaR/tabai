from contextvars import ContextVar

import cupy as cp

from .goldilocks import P
from .runtime import Scratch, launch

# Not a module global: scopes in other threads or async tasks must not see it.
_sharded_convolver = ContextVar("tabai_sharded_convolver", default=None)

# Not one limit on la*lb: the NTT's cost follows la+lb, so a long operand makes it lose
# however short the other one is.
# Not measured at run time: a sweep takes far longer than the products it would speed up.
_MUL_SCHOOLBOOK_MAX_WORK = 6016 * 6016
_MUL_SCHOOLBOOK_MAX_SHORT = 1024

_schoolbook_mul_kernel = cp.RawKernel(r'''
extern "C" __global__
void schoolbook_mul(
    const unsigned int* __restrict__ a, int la,
    const unsigned int* __restrict__ b, int lb,
    unsigned long long* __restrict__ out, int n_cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_cols) return;
    int i_lo = max(0, col - (lb - 1));
    int i_hi = min(col, la - 1);
    unsigned long long lo = 0ULL;
    unsigned int hi = 0u;
    for (int i = i_lo; i <= i_hi; ++i) {
        unsigned long long p = (unsigned long long)a[i] * b[col - i];
        lo += p;
        hi += (lo < p);
    }
    out[col] = lo;
    out[(size_t)n_cols + col] = hi;
}
''', 'schoolbook_mul')


class SchoolbookMultiplier:
    def __init__(self, reducer, columns):
        self._reducer = reducer
        self._columns = columns

    def mul(self, a, b):
        n_limbs = len(a) + len(b)
        n_cols = n_limbs - 1
        columns = self._columns.get(2 * n_cols)
        launch(_schoolbook_mul_kernel, n_cols, a, len(a), b, len(b), columns, n_cols)
        return self._reducer.reduce32(columns, n_limbs)


class NTTMultiplier:
    def __init__(self, reducer, ntt):
        self._reducer = reducer
        self._ntt = ntt
        self._a = Scratch()
        self._b = Scratch()

    def mul(self, a, b):
        is_square = a is b
        n_limbs = len(a) + len(b)
        n = 1 << (2 * n_limbs - 2).bit_length()
        # Not the field's own limit of 2^32: the kernels take signed 32-bit lengths.
        # Column sums then stay below 2^30 * (2^16 - 1)^2 < P, so the product is exact.
        if n >= 1 << 31:
            raise ValueError("operand size exceeds the current CUDA kernel index range")
        fa = self._transform(self._a, a, n)
        fb = fa if is_square else self._transform(self._b, b, n)
        self._ntt.pointwise_scale(fa, fb, pow(n, -1, P), n)
        self._ntt.inverse(fa, n)
        return self._reducer.reduce16(fa, n_limbs)

    def _transform(self, scratch, limbs, n):
        chunks = cp.ascontiguousarray(limbs).view(cp.uint16)
        padded = scratch.get(n)
        padded[:len(chunks)] = chunks
        padded[len(chunks):] = 0
        self._ntt.forward(padded, n)
        return padded


class Multiplier:
    def __init__(self, schoolbook, ntt, reducer, columns):
        self.schoolbook = schoolbook
        self.ntt = ntt
        self._reducer = reducer
        self._columns = columns

    def mul(self, a, b):
        la, lb = len(a), len(b)
        if (la * lb <= _MUL_SCHOOLBOOK_MAX_WORK
                or min(la, lb) <= _MUL_SCHOOLBOOK_MAX_SHORT):
            return self.schoolbook.mul(a, b)
        convolver = _sharded_convolver.get()
        if convolver is not None and 32 * max(la, lb) >= convolver.min_bits:
            return self.mul_sharded(convolver, a, b)
        return self.ntt.mul(a, b)

    def mul_sharded(self, convolver, a, b):
        columns = convolver.convolve(a, b, self._columns)
        return self._reducer.reduce16(columns, len(a) + len(b))

    def mul_trimmed(self, a, b):
        return self._reducer.trim_reduced(self.mul(a, b))
