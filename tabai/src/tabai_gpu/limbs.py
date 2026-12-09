import cupy as cp

from .runtime import BLOCK, launch
from .utils import int_to_gpu

# Not always a view: a small result would keep a huge buffer allocated.
# Not always a copy: most results fill their buffer.
_COMPACT_MIN_BYTES = 1 << 20

# Not one global atomic per limb: they would all contend for the same address.
_find_last_nonzero_kernel = cp.RawKernel(r'''
extern "C" __global__
void find_last_nonzero(const unsigned int* arr, int n, int* out)
{

    __shared__ int block_last;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0) block_last = -1;
    __syncthreads();
    if (idx < n && arr[idx] != 0) atomicMax(&block_last, idx);
    __syncthreads();
    if (threadIdx.x == 0 && block_last >= 0) atomicMax(out, block_last + 1);
}
''', 'find_last_nonzero')

_compare_kernel = cp.RawKernel(r'''
extern "C" __global__
void compare_arrays(
    const unsigned int* a, int len_a,
    const unsigned int* b, int len_b,
    unsigned long long* result, int n)
{
    __shared__ unsigned long long block_max;
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (tid == 0) block_max = 0ULL;
    __syncthreads();

    if (idx < n) {
        unsigned int av = (idx < len_a) ? a[idx] : 0u;
        unsigned int bv = (idx < len_b) ? b[idx] : 0u;
        if (av != bv) {
            unsigned long long enc = ((unsigned long long)(unsigned int)(idx + 1) << 1)
                                     | ((av > bv) ? 1ULL : 0ULL);
            atomicMax(&block_max, enc);
        }
    }
    __syncthreads();

    if (tid == 0 && block_max != 0ULL) {
        atomicMax(result, block_max);
    }
}
''', 'compare_arrays')


class Trimmer:
    def __init__(self):
        self._end = cp.empty(1, dtype=cp.int32)

    def last_nonzero(self, limbs):
        n = len(limbs)
        # Not -1 for "none": only a fill with 0 is a memset, others launch a kernel.
        self._end.fill(0)
        launch(_find_last_nonzero_kernel, n, limbs, n, self._end)
        return int(self._end[0]) - 1

    def trim(self, limbs) -> tuple[cp.ndarray, bool]:
        # is_zero is not left to the caller: reading it back is a second GPU->CPU sync.
        n = len(limbs)
        if n == 0:
            return self.cut(limbs, -1)
        # Not a full scan first: only massive cancellation clears the whole top block.
        top = max(0, n - BLOCK)
        last = self.last_nonzero(limbs[top:])
        if last >= 0:
            last += top
        elif top:
            last = self.last_nonzero(limbs[:top])
        return self.cut(limbs, last)

    @staticmethod
    def cut(limbs, last) -> tuple[cp.ndarray, bool]:
        if last < 0:
            return int_to_gpu(0), True
        out = limbs[:last + 1]
        owner = out.base
        if (owner is not None and owner.nbytes > _COMPACT_MIN_BYTES
                and 2 * out.nbytes <= owner.nbytes):
            out = out.copy()
        return out, False

    def trim_with_bit_length(self, limbs) -> tuple[cp.ndarray, int]:
        # Not an unconditional trim: operands usually are trimmed, and one read shows it.
        top = int(limbs[-1])
        if top == 0 and len(limbs) > 1:
            limbs, _ = self.trim(limbs)
            top = int(limbs[-1])
        return limbs, (len(limbs) - 1) * 32 + top.bit_length()


class Comparator:
    def __init__(self):
        self._highest_difference = cp.empty(1, dtype=cp.uint64)

    def compare(self, a, b) -> int:
        n = max(len(a), len(b))
        self._highest_difference.fill(0)
        launch(_compare_kernel, n, a, len(a), b, len(b), self._highest_difference, n)
        encoded = int(self._highest_difference[0])
        if encoded == 0:
            return 0
        return 1 if encoded & 1 else -1
