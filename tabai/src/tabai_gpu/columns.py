import cupy as cp

from .addition import _addsub_kernel
from .carry import CHAIN, CHAIN_PARAMS

# Not repeated carry passes over the overlapping columns.  Cut them into 32-bit pieces
# and let U_j be the sum of the pieces that land on limb j.  At most five do, and the
# offset adds two, so U_j < 7 * 2^32.  The result is then the sum of two limb arrays,
# lo32(U_j) and hi32(U_{j-1}), which one carry chain resolves.
#
# The offset is addend * B^shift - B^minus_at (mod B^n, B = 2^32).  Not left to add and
# sub: each would be another launch.
OFFSET_PARAMS = '''
    const unsigned int* addend, int len_addend, int shift, int minus_at,'''

LIMB_SUMS = r'''
__device__ __forceinline__ unsigned long long offset_limb(
    const unsigned int* addend, int len_addend, int shift, int minus_at, int j)
{
    int i = j - shift;
    return ((i >= 0 && i < len_addend) ? (unsigned long long)addend[i] : 0ULL)
         + (j >= minus_at ? 0xFFFFFFFFULL : 0ULL);
}
__device__ __forceinline__ unsigned long long join_limb_sums(
    unsigned long long u, unsigned long long u_below)
{
    return (u & 0xFFFFFFFFULL) + (u_below >> 32);
}
'''

_columns_to_limbs_kernel = cp.RawKernel(CHAIN + LIMB_SUMS + r'''
__device__ __forceinline__ unsigned long long col(
    const unsigned long long* c, int n_cols, int i)
{
    return (i >= 0 && i < n_cols) ? c[i] : 0ULL;
}
__device__ __forceinline__ unsigned long long limb_sum(
    const unsigned long long* c, int n_cols, int j)
{
    return (col(c, n_cols, 2 * j) & 0xFFFFFFFFULL)
         + (col(c, n_cols, 2 * j - 2) >> 32)
         + ((col(c, n_cols, 2 * j + 1) & 0xFFFFULL) << 16)
         + ((col(c, n_cols, 2 * j - 1) >> 16) & 0xFFFFFFFFULL)
         + (col(c, n_cols, 2 * j - 3) >> 48);
}
extern "C" __global__
void columns_to_limbs(const unsigned long long* c, int n_cols,''' + OFFSET_PARAMS + CHAIN_PARAMS + r''')
{
    int block = take_block(ticket);
    int j = limb_index(block, 0);
    unsigned long long s = 0ULL;
    if (j < n) {
        unsigned long long u = limb_sum(c, n_cols, j)
            + offset_limb(addend, len_addend, shift, minus_at, j);
        unsigned long long u_below = j == 0 ? 0ULL : limb_sum(c, n_cols, j - 1)
            + offset_limb(addend, len_addend, shift, minus_at, j - 1);
        s = join_limb_sums(u, u_below);
    }
    resolve_carries(block, 0, (unsigned int)s, carry_state(s), 0,
                    result, n, status, epoch, report);
}
''', 'columns_to_limbs')


# Not the same kernel with zero columns below 0: in a transform of length n_cols = 2 width
# column i + n_cols adds onto column i, as 2^(16 n_cols) = 1 (mod B^width - 1).  So limb j
# takes its pieces from the columns 2j - 3 .. 2j + 1 mod n_cols, the addend wraps the same
# way, and limb 0 takes the high half of the sum of limb width - 1.
#
# The chain then leaves T = S mod B^width and a carry c out of S = sum s_j B^j.  Not the
# carry alone: with c = 0, T = B^width - 1 also stands for 0.  The result is T + f with f =
# c or [top limb of T = 2^32 - 1], for a residue below (B - 1) B^(width - 1).  Proof: each
# s_j < 2^32 + 6, so S < B^width + 7 B^(width - 1) and with c = 1, T + 1 < 7 B^(width - 1) + 1
# is that residue.  With c = 0, T is the residue unless T = (residue) + B^width - 1, which
# needs the residue 0 and T = B^width - 1, whose top limb is 2^32 - 1; any other T with that
# top limb would be a residue too large.  T + f stays below B^width but in that last case,
# where it is B^width = 0 (mod B^width).
CYCLIC_SUMS = r'''
__device__ __forceinline__ unsigned long long wrapped_limb_sum(
    const unsigned long long* c, int n_cols, int j)
{
    int m = n_cols - 1;
    return (c[(2 * j) & m] & 0xFFFFFFFFULL)
         + (c[(2 * j - 2) & m] >> 32)
         + ((c[(2 * j + 1) & m] & 0xFFFFULL) << 16)
         + ((c[(2 * j - 1) & m] >> 16) & 0xFFFFFFFFULL)
         + (c[(2 * j - 3) & m] >> 48);
}
__device__ __forceinline__ unsigned long long wrapped_offset_limb(
    const unsigned int* addend, int len_addend, int shift, int width, int j)
{
    int i = j - shift;
    if (i < 0) i += width;
    return (i < len_addend ? (unsigned long long)addend[i] : 0ULL)
         + (i + width < len_addend ? (unsigned long long)addend[i + width] : 0ULL);
}
'''

_cyclic_columns_to_limbs_kernel = cp.RawKernel(CHAIN + LIMB_SUMS + CYCLIC_SUMS + r'''
extern "C" __global__
void cyclic_columns_to_limbs(const unsigned long long* c, int n_cols,
    const unsigned int* addend, int len_addend, int shift, unsigned int* wrap,''' + CHAIN_PARAMS + r''')
{
    int block = take_block(ticket);
    int j = limb_index(block, 0);
    unsigned long long s = 0ULL;
    if (j < n) {
        int below = (j == 0 ? n : j) - 1;
        s = join_limb_sums(
            wrapped_limb_sum(c, n_cols, j) + wrapped_offset_limb(addend, len_addend, shift, n, j),
            wrapped_limb_sum(c, n_cols, below) + wrapped_offset_limb(addend, len_addend, shift, n, below));
    }
    resolve_carries(block, 0, (unsigned int)s, carry_state(s), 0, result, n, status, epoch, report);
    if (j == n - 1) wrap[0] = report[2] | (result[j] == 0xFFFFFFFFu);
}
''', 'cyclic_columns_to_limbs')


class Offset:
    def __init__(self, addend, shift=0, minus_at=None):
        self._addend = addend
        self._shift = shift
        self._minus_at = minus_at

    def kernel_args(self, n):
        minus_at = n if self._minus_at is None else self._minus_at
        return self._addend, len(self._addend), self._shift, minus_at


def offset_args(offset, operand, n):
    # Not a null pointer without an offset: any valid array does, as its length is 0.
    return (operand, 0, 0, n) if offset is None else offset.kernel_args(n)


class ColumnReducer:
    def __init__(self, chain):
        self._chain = chain
        self._wrap = cp.empty(1, dtype=cp.uint32)

    def reduce(self, columns, n_cols, n_limbs, offset=None):
        return self._chain.launch(
            _columns_to_limbs_kernel, cp.empty(n_limbs, dtype=cp.uint32),
            columns, n_cols, *offset_args(offset, columns, n_limbs))

    # Not a host decision on the wrap: reading it back would cost a GPU->CPU sync.
    def reduce_cyclic(self, columns, n_cols, offset=None):
        width = n_cols // 2
        addend, len_addend, shift, _ = offset_args(offset, columns, width)
        folded = self._chain.launch(
            _cyclic_columns_to_limbs_kernel, cp.empty(width, dtype=cp.uint32),
            columns, n_cols, addend, len_addend, shift, self._wrap)
        return self._chain.launch(_addsub_kernel, cp.empty(width, dtype=cp.uint32),
                                  folded, width, self._wrap, 1, 0)
