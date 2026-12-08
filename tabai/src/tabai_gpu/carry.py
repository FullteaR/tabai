import cupy as cp

from .runtime import BLOCK, blocks_for, launch

_block_scan_kernel = cp.RawKernel(r'''
extern "C" __global__
void block_scan(int* states, int* block_out, int n)
{
    extern __shared__ int sm[];
    int* buf0 = sm;
    int* buf1 = sm + blockDim.x;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    buf0[tid] = (idx < n) ? states[idx] : 0;
    __syncthreads();

    int* src = buf0;
    int* dst = buf1;

    for (int step = 1; step < (int)blockDim.x; step <<= 1) {
        if (tid >= step && src[tid] == 1) {
            dst[tid] = src[tid - step];
        } else {
            dst[tid] = src[tid];
        }
        __syncthreads();
        int* tmp = src; src = dst; dst = tmp;
    }

    if (idx < n) states[idx] = src[tid];

    if (block_out && tid == (int)blockDim.x - 1) {
        int last_local = min((int)blockDim.x - 1, n - 1 - blockIdx.x * (int)blockDim.x);
        block_out[blockIdx.x] = src[last_local];
    }
}
''', 'block_scan')

_propagate_kernel = cp.RawKernel(r'''
extern "C" __global__
void propagate(int* states, const int* block_sums, int n, int bs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int blk = idx / bs;
    if (blk == 0) return;
    if (states[idx] == 1) {
        states[idx] = block_sums[blk - 1];
    }
}
''', 'propagate')

# The result's end is not left to a separate find_last_nonzero launch, which small
# operands would notice.  Not the last block alone: it may hold little more than an
# unused carry-out slot.
_apply_carries_kernel = cp.RawKernel(r'''
extern "C" __global__
void apply_carries(unsigned int* result, const int* states, int n, int is_sub,
                   int* last_out)
{
    __shared__ int block_last;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = is_sub ? n : n + 1;
    if (idx < n) {
        if (idx > 0 && states[idx - 1] == 2) {
            if (is_sub == 0) result[idx] += 1u;
            else result[idx] -= 1u;
        }
    } else if (idx < total) {
        result[n] = (states[n - 1] == 2) ? 1u : 0u;
    }

    int from_end = (total - 1) / (int)blockDim.x - (int)blockIdx.x;
    if (from_end > 1) return;
    if (threadIdx.x == 0) block_last = -1;
    __syncthreads();
    if (idx < total && result[idx] != 0) atomicMax(&block_last, idx);
    __syncthreads();
    if (threadIdx.x == 0) last_out[from_end] = block_last;
}
''', 'apply_carries')


class CarryResolver:
    def __init__(self, trimmer, capacity):
        self._trimmer = trimmer
        self._no_block_states = cp.empty(1, dtype=cp.int32)
        self._last_in_top_blocks = cp.empty(2, dtype=cp.int32)
        self._states = cp.empty(0, dtype=cp.int32)
        self._block_states = []
        self.states(capacity)

    def states(self, n):
        if n > len(self._states):
            # Not stored one by one: an out-of-memory error halfway would leave
            # _states larger than its _block_states can serve.
            states = cp.empty(n, dtype=cp.int32)
            block_states = []
            size = n
            while size > BLOCK:
                size = blocks_for(size)
                block_states.append(cp.empty(size, dtype=cp.int32))
            self._states, self._block_states = states, block_states
        return self._states[:n]

    def _scan(self, states, n, level=0):
        shared_mem = 2 * BLOCK * 4
        if n <= BLOCK:
            launch(_block_scan_kernel, n, states, self._no_block_states, n,
                   shared_mem=shared_mem)
            return
        blocks = blocks_for(n)
        block_states = self._block_states[level][:blocks]
        launch(_block_scan_kernel, n, states, block_states, n, shared_mem=shared_mem)
        self._scan(block_states, blocks, level + 1)
        launch(_propagate_kernel, n, states, block_states, n, BLOCK)

    def resolve(self, result, states, is_sub):
        n = len(states)
        self._scan(states, n)
        launch(_apply_carries_kernel, n if is_sub else n + 1,
               result, states, n, int(is_sub), self._last_in_top_blocks)

    def trim_resolved(self, result, resolved_limbs):
        blocks = blocks_for(resolved_limbs)
        last, second = self._last_in_top_blocks.get().tolist()
        if last < 0 and blocks > 1:
            last = second
        if last < 0 and blocks > 2:
            last = self._trimmer.last_nonzero(result[:(blocks - 2) * BLOCK])
        return self._trimmer.cut(result, last)
