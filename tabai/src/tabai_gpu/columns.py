import cupy as cp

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

    def reduce(self, columns, n_cols, n_limbs, offset=None):
        return self._chain.launch(
            _columns_to_limbs_kernel, cp.empty(n_limbs, dtype=cp.uint32),
            columns, n_cols, *offset_args(offset, columns, n_limbs))
