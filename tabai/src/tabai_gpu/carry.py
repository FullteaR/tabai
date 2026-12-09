import cupy as cp
import numpy as np

from .runtime import BLOCK, launch

# Not separate launches for the limbs, the carry scan and the carries: the launches cost
# more than the arithmetic up to about 1 Mbit.  Each block publishes its carry state in
# `status` and looks back over the blocks before it.
#
# A state is 0 (no carry), 2 (carry) or 1 (passes an incoming carry on).
CHAIN_PARAMS = '''
    unsigned int* result, int n, int* ticket, volatile unsigned long long* status,
    unsigned long long epoch, int* report'''

CHAIN = f'#define BLOCK {BLOCK}\n' + r'''
// Not blockIdx: CUDA does not promise to start earlier blocks first, and running blocks
// that all wait for one that cannot start would never finish.
__device__ __forceinline__ int take_block(int* ticket)
{
    __shared__ int block;
    if (threadIdx.x == 0) {
        block = atomicAdd(ticket, 1);
        if (block == (int)gridDim.x - 1) atomicExch(ticket, 0);
    }
    __syncthreads();
    return block;
}

// The first `overlap` threads own no limb: they only compute what their neighbours need.
__device__ __forceinline__ int limb_index(int block, int overlap)
{
    return block * (BLOCK - overlap) + (int)threadIdx.x - overlap;
}

__device__ __forceinline__ int carry_state(unsigned long long sum)
{
    return (sum > 0xFFFFFFFFULL) ? 2 : ((sum == 0xFFFFFFFFULL) ? 1 : 0);
}

__device__ __forceinline__ int incoming_state(
    int block, int own, volatile unsigned long long* status, unsigned long long epoch)
{
    // Not published only once the incoming state is known: the blocks would run one
    // after another.
    status[block] = epoch << 2 | own;
    int state = 1;
    for (int i = block - 1; i >= 0 && state == 1; --i) {
        unsigned long long s;
        do s = status[i]; while (s >> 2 != epoch);
        state = (int)(s & 3);
    }
    if (state == 1) state = 0;
    // Not left at 1: after a long run of 1s every later block would walk all of it.
    if (own == 1) status[block] = epoch << 2 | state;
    return state;
}

__device__ __forceinline__ void resolve_carries(
    int block, int overlap, unsigned int limb, int state, int is_sub,
    unsigned int* result, int n, volatile unsigned long long* status,
    unsigned long long epoch, int* report)
{
    __shared__ int buf0[BLOCK];
    __shared__ int buf1[BLOCK];
    __shared__ int incoming;
    __shared__ int last;
    int t = threadIdx.x;
    int idx = limb_index(block, overlap);
    int* src = buf0;
    int* dst = buf1;

    src[t] = t < overlap ? 1 : state;
    __syncthreads();
    for (int step = 1; step < BLOCK; step <<= 1) {
        dst[t] = (t >= step && src[t] == 1) ? src[t - step] : src[t];
        __syncthreads();
        int* tmp = src; src = dst; dst = tmp;
    }
    if (t == BLOCK - 1) incoming = incoming_state(block, src[t], status, epoch);
    __syncthreads();

    int carry = t ? src[t - 1] : 1;
    if (carry == 1) carry = incoming;
    if (carry == 2) limb += is_sub ? 0xFFFFFFFFu : 1u;
    bool owned = t >= overlap && idx < n;
    if (owned) result[idx] = limb;
    if (owned && idx == n - 1) report[2] = (src[t] == 1 ? incoming : src[t]) == 2;

    // Not left to a find_last_nonzero launch.  Not the last block alone: it may hold
    // little more than an unused carry-out limb.  Not every block: most results end in
    // these two, and the atomics would slow down all others.
    int from_end = (int)gridDim.x - 1 - block;
    if (from_end > 1) return;
    if (t == 0) last = -1;
    __syncthreads();
    if (owned && limb != 0) atomicMax(&last, idx);
    __syncthreads();
    if (t == 0) {
        report[from_end] = last;
        if (gridDim.x == 1) report[1] = -1;
    }
}
'''


class CarryChain:
    def __init__(self, trimmer, capacity):
        self._trimmer = trimmer
        self._ticket = cp.zeros(1, dtype=cp.int32)
        self._status = cp.zeros(capacity // BLOCK + 1, dtype=cp.uint64)
        self._report = cp.empty(3, dtype=cp.int32)
        # Not a cleared status buffer per launch: entries of older epochs do not count.
        self._epoch = 0
        self._read_epoch = 0
        self._read_report = None

    def launch(self, kernel, result, *args, overlap=0):
        n = len(result)
        blocks = -(-n // (BLOCK - overlap))
        if blocks > len(self._status):
            self._status = cp.zeros(blocks, dtype=cp.uint64)
        self._epoch += 1
        launch(kernel, blocks * BLOCK, *args, result, n,
               self._ticket, self._status, np.uint64(self._epoch), self._report)
        return result

    # The methods below describe the result of the latest launch.

    def _latest_report(self):
        if self._read_epoch != self._epoch:
            self._read_report = self._report.get().tolist()
            self._read_epoch = self._epoch
        return self._read_report

    def borrowed(self):
        return bool(self._latest_report()[2])

    def last_nonzero(self, result):
        last = max(self._latest_report()[:2])
        if last < 0 and len(result) > BLOCK:
            last = self._trimmer.last_nonzero(result)
        return last

    def trim(self, result):
        return self._trimmer.cut(result, self.last_nonzero(result))
