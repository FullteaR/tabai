from contextvars import ContextVar

import cupy as cp

from .carry import CHAIN, CHAIN_PARAMS
from .columns import LIMB_SUMS, OFFSET_PARAMS, offset_args
from .goldilocks import P
from .runtime import Scratch

# Not a module global: scopes in other threads or async tasks must not see it.
_sharded_convolver = ContextVar("tabai_sharded_convolver", default=None)

# Not one limit on la*lb: the NTT's cost follows la+lb, so a long operand makes it lose
# however short the other one is.
# Not measured at run time: a sweep takes far longer than the products it would speed up.
_MUL_SCHOOLBOOK_MAX_WORK = 1664 * 1664
_MUL_SCHOOLBOOK_MAX_SHORT = 1280

# A limb needs its own column and the three below it.  Not recomputed at each block
# boundary in a second round: that would double the time of every block.
_OVERLAP = 3

_schoolbook_mul_kernel = cp.RawKernel(CHAIN + LIMB_SUMS + f'#define OVERLAP {_OVERLAP}\n' + r'''
extern "C" __global__
void schoolbook_mul(
    const unsigned int* __restrict__ a, int la,
    const unsigned int* __restrict__ b, int lb,''' + OFFSET_PARAMS + CHAIN_PARAMS + r''')
{
    __shared__ unsigned long long lo[BLOCK];
    __shared__ unsigned int hi[BLOCK];
    int t = threadIdx.x;
    int block = take_block(ticket);
    int j = limb_index(block, OVERLAP);
    unsigned long long sum = 0ULL;
    unsigned int carries = 0u;
    if (j < n) {
        int i_hi = min(j, la - 1);
        for (int i = max(0, j - (lb - 1)); i <= i_hi; ++i) {
            unsigned long long p = (unsigned long long)a[i] * b[j - i];
            sum += p;
            carries += (sum < p);
        }
    }
    lo[t] = sum;
    hi[t] = carries;
    __syncthreads();

    unsigned long long s = 0ULL;
    if (t >= OVERLAP && j < n) {
        unsigned long long u = (lo[t] & 0xFFFFFFFFULL) + (lo[t - 1] >> 32) + hi[t - 2]
            + offset_limb(addend, len_addend, shift, minus_at, j);
        unsigned long long u_below = j == 0 ? 0ULL
            : (lo[t - 1] & 0xFFFFFFFFULL) + (lo[t - 2] >> 32) + hi[t - 3]
            + offset_limb(addend, len_addend, shift, minus_at, j - 1);
        s = join_limb_sums(u, u_below);
    }
    resolve_carries(block, OVERLAP, (unsigned int)s, carry_state(s), 0,
                    result, n, status, epoch, report);
}
''', 'schoolbook_mul')


# Every mul below returns (a * b + offset) mod 2^(32 n_limbs).
class SchoolbookMultiplier:
    def __init__(self, chain):
        self._chain = chain

    def mul(self, a, b, n_limbs, offset=None):
        return self._chain.launch(
            _schoolbook_mul_kernel, cp.empty(n_limbs, dtype=cp.uint32),
            a, len(a), b, len(b), *offset_args(offset, a, n_limbs), overlap=_OVERLAP)


class NTTMultiplier:
    def __init__(self, reducer, ntt):
        self._reducer = reducer
        self._ntt = ntt
        self._a = Scratch()
        self._b = Scratch()

    def mul(self, a, b, n_limbs, offset=None):
        n = self._transform_length(len(a) + len(b))
        fb = None if a is b else self._transform(self._b, b, n)
        return self._mul_transformed(a, fb, n, n_limbs, offset)

    def by_fixed(self, b, len_a, n_limbs):
        n = self._transform_length(len_a + len(b))
        # Not the shared self._b: products in between would overwrite it.
        fb = self._transform(Scratch(), b, n)
        return lambda a, offset=None: self._mul_transformed(a, fb, n, n_limbs, offset)

    # Not mod B^width: a transform of length 2 width wraps the columns at B^width = 1, so
    # the cyclic products return (a * b + offset) mod (B^width - 1).
    def mul_cyclic(self, a, b, width, offset=None):
        fb = None if a is b else self._transform(self._b, b, 2 * width)
        return self._reducer.reduce_cyclic(self._convolve(a, fb, 2 * width), 2 * width, offset)

    def by_fixed_cyclic(self, b, width):
        fb = self._transform(Scratch(), b, 2 * width)
        return lambda a, offset=None: self._reducer.reduce_cyclic(
            self._convolve(a, fb, 2 * width), 2 * width, offset)

    @staticmethod
    def _transform_length(n_limbs):
        n = 1 << (2 * n_limbs - 2).bit_length()
        # Not the field's own limit of 2^32: the kernels take signed 32-bit lengths.
        # Column sums then stay below 2^30 * (2^16 - 1)^2 < P, so the product is exact.
        if n >= 1 << 31:
            raise ValueError("operand size exceeds the current CUDA kernel index range")
        return n

    def _transform(self, scratch, limbs, n):
        transformed = scratch.get(n)
        self._ntt.forward(transformed, n, limbs)
        return transformed

    def _mul_transformed(self, a, fb, n, n_limbs, offset):
        return self._reducer.reduce(self._convolve(a, fb, n), n, n_limbs, offset)

    def _convolve(self, a, fb, n):
        columns = self._a.get(n)
        self._ntt.multiply(columns, fb, pow(n, -1, P), n, a)
        return columns


class Multiplier:
    def __init__(self, schoolbook, ntt, reducer):
        self.schoolbook = schoolbook
        self.ntt = ntt
        self._reducer = reducer
        self._sharded_columns = Scratch()

    def mul(self, a, b, n_limbs=None, offset=None):
        if n_limbs is None:
            n_limbs = len(a) + len(b)
        # Not the whole operands: their limbs from n_limbs up do not change the product
        # mod B^n_limbs, and a long one would set the transform length.
        square = a is b
        if len(a) > n_limbs:
            a = a[:n_limbs]
        if square:
            b = a
        elif len(b) > n_limbs:
            b = b[:n_limbs]
        if self._is_schoolbook(len(a), len(b)):
            return self.schoolbook.mul(a, b, n_limbs, offset)
        convolver = self._convolver_for(len(a), len(b))
        if convolver is not None:
            return self.mul_sharded(convolver, a, b, n_limbs, offset)
        return self.ntt.mul(a, b, n_limbs, offset)

    # Not mul(a, b) every time: it would transform the same b again for each product.
    def by_fixed(self, b, len_a, n_limbs):
        if (self._is_schoolbook(len_a, len(b))
                or self._convolver_for(len_a, len(b)) is not None):
            return lambda a, offset=None: self.mul(a, b, n_limbs, offset)
        return self.ntt.by_fixed(b, len_a, n_limbs)

    # Not cyclic where its transform would not be shorter than that of the la by lb
    # product, nor in place of the schoolbook kernel, whose cost follows the limbs it
    # computes, nor on several GPUs, whose convolution is not cyclic, nor below the
    # caller's min_transform.
    @classmethod
    def cyclic_width(cls, la, lb, min_width, min_transform):
        if cls._is_schoolbook(la, lb) or cls._convolver_for(la, lb) is not None:
            return None
        n = NTTMultiplier._transform_length(la + lb)
        width = 1 << (min_width - 1).bit_length()
        return width if 2 * width < n and n >= min_transform else None

    def mul_cyclic(self, a, b, width, offset=None):
        return self.ntt.mul_cyclic(a, b, width, offset)

    def by_fixed_cyclic(self, b, width):
        return self.ntt.by_fixed_cyclic(b, width)

    @staticmethod
    def _is_schoolbook(la, lb):
        return la * lb <= _MUL_SCHOOLBOOK_MAX_WORK or min(la, lb) <= _MUL_SCHOOLBOOK_MAX_SHORT

    @staticmethod
    def _convolver_for(la, lb):
        convolver = _sharded_convolver.get()
        if convolver is not None and 32 * max(la, lb) >= convolver.min_bits:
            return convolver
        return None

    def mul_sharded(self, convolver, a, b, n_limbs, offset=None):
        columns = convolver.convolve(a, b, self._sharded_columns)
        return self._reducer.reduce(columns, len(columns), n_limbs, offset)
