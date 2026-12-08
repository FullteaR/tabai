import cupy as cp

from .runtime import launch

# Not repeated carry passes over the overlapping columns.  Cut them into 32-bit pieces
# and let U_j be the sum of the pieces that land on limb j.  At most five do, so
# U_j < 5 * 2^32, and the product is the sum of two limb arrays, lo32(U_j) and
# hi32(U_{j-1}), which one prefix scan resolves.
_EMIT_LIMB = r'''
    unsigned long long s = (limb_sum(c, n_cols, j) & 0xFFFFFFFFULL)
                         + (j > 0 ? limb_sum(c, n_cols, j - 1) >> 32 : 0ULL);
    limbs[j] = (unsigned int)s;
    states[j] = (s > 0xFFFFFFFFULL) ? 2 : ((s == 0xFFFFFFFFULL) ? 1 : 0);
'''

_columns16_to_limbs_kernel = cp.RawKernel(r'''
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
void columns16_to_limbs(const unsigned long long* __restrict__ c, int n_cols,
                        unsigned int* __restrict__ limbs,
                        int* __restrict__ states, int n_limbs)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_limbs) return;
''' + _EMIT_LIMB + '}', 'columns16_to_limbs')

_columns32_to_limbs_kernel = cp.RawKernel(r'''
__device__ __forceinline__ unsigned long long limb_sum(
    const unsigned long long* c, int n_cols, int j)
{
    return (j < n_cols ? c[j] & 0xFFFFFFFFULL : 0ULL)
         + (j >= 1 ? c[j - 1] >> 32 : 0ULL)
         + (j >= 2 ? c[(size_t)n_cols + j - 2] : 0ULL);
}
extern "C" __global__
void columns32_to_limbs(const unsigned long long* __restrict__ c, int n_cols,
                        unsigned int* __restrict__ limbs,
                        int* __restrict__ states, int n_limbs)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_limbs) return;
''' + _EMIT_LIMB + '}', 'columns32_to_limbs')


class ColumnReducer:
    def __init__(self, carries):
        self._carries = carries

    def reduce16(self, columns, n_limbs):
        return self._reduce(_columns16_to_limbs_kernel, columns, 2 * n_limbs - 1, n_limbs)

    def reduce32(self, columns, n_limbs):
        return self._reduce(_columns32_to_limbs_kernel, columns, n_limbs - 1, n_limbs)

    def _reduce(self, kernel, columns, n_cols, n_limbs):
        # Not n_limbs long, although a product never carries out: the resolver
        # always writes a carry-out slot.
        result = cp.empty(n_limbs + 1, dtype=cp.uint32)
        states = self._carries.states(n_limbs)
        launch(kernel, n_limbs, columns, n_cols, result, states, n_limbs)
        self._carries.resolve(result, states, False)
        return result[:n_limbs]

    def trim_reduced(self, product):
        return self._carries.trim_resolved(product, len(product) + 1)
