import cupy as cp

from .runtime import BLOCK, launch

_compute_states_kernel = cp.RawKernel(r'''
extern "C" __global__
void compute_states(
    const unsigned int* a, int len_a,
    const unsigned int* b, int len_b,
    unsigned int* result, int* states,
    int n, int is_sub)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long av = (idx < len_a) ? (unsigned long long)a[idx] : 0ULL;
    unsigned long long bv = (idx < len_b) ? (unsigned long long)b[idx] : 0ULL;

    if (is_sub == 0) {
        unsigned long long s = av + bv;
        result[idx] = (unsigned int)s;
        states[idx] = (s > 0xFFFFFFFFULL) ? 2 : ((s == 0xFFFFFFFFULL) ? 1 : 0);
    } else {
        long long d = (long long)av - (long long)bv;
        result[idx] = (unsigned int)d;
        states[idx] = (d < 0) ? 2 : ((d == 0) ? 1 : 0);
    }
}
''', 'compute_states')

# Single-block operands do not take the general path: its separate launches would
# cost more than the arithmetic.
_addsub_small_kernel = cp.RawKernel(r'''
extern "C" __global__
void addsub_small(
    const unsigned int* a, int len_a,
    const unsigned int* b, int len_b,
    unsigned int* result,
    int n, int extra, int is_sub,
    int* trim_out)
{
    extern __shared__ int sm[];
    int* buf0 = sm;
    int* buf1 = sm + blockDim.x;
    unsigned int* res = (unsigned int*)(sm + 2 * (int)blockDim.x);

    __shared__ int last_nz;

    int tid = threadIdx.x;

    if (tid < n) {
        unsigned long long av = (tid < len_a) ? (unsigned long long)a[tid] : 0ULL;
        unsigned long long bv = (tid < len_b) ? (unsigned long long)b[tid] : 0ULL;
        if (is_sub == 0) {
            unsigned long long s = av + bv;
            res[tid] = (unsigned int)s;
            buf0[tid] = (s > 0xFFFFFFFFULL) ? 2 : ((s == 0xFFFFFFFFULL) ? 1 : 0);
        } else {
            long long d = (long long)av - (long long)bv;
            res[tid] = (unsigned int)d;
            buf0[tid] = (d < 0) ? 2 : ((d == 0) ? 1 : 0);
        }
    } else {
        buf0[tid] = 0;
    }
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

    if (tid > 0 && tid < n && src[tid - 1] == 2) {
        if (is_sub == 0) res[tid] += 1u;
        else             res[tid] -= 1u;
    }
    __syncthreads();

    if (tid == 0) {
        if (extra > 0 && is_sub == 0 && n > 0 && src[n - 1] == 2) {
            result[n] = 1u;
            last_nz = n;
        } else {
            if (extra > 0) result[n] = 0u;
            last_nz = -1;
        }
    }
    __syncthreads();

    if (tid < n) {
        result[tid] = res[tid];
        if (res[tid] != 0) atomicMax(&last_nz, tid);
    }
    __syncthreads();

    if (tid == 0) trim_out[0] = last_nz;
}
''', 'addsub_small')


class Adder:
    def __init__(self, carries, trimmer):
        self._carries = carries
        self._trimmer = trimmer
        self._small_last = cp.empty(1, dtype=cp.int32)

    def add(self, a, b):
        return self._addsub(a, b, False)

    def sub(self, a, b):
        return self._addsub(a, b, True)

    # add and sub do not trim by themselves: that needs a GPU->CPU sync, and the
    # Newton iteration knows its widths in advance.
    def add_trimmed(self, a, b):
        return self._addsub_trimmed(a, b, False)

    def sub_trimmed(self, a, b):
        return self._addsub_trimmed(a, b, True)

    def _addsub(self, a, b, is_sub):
        n = max(len(a), len(b))
        carry_out = 0 if is_sub else 1
        result = cp.empty(n + carry_out, dtype=cp.uint32)
        if n <= BLOCK:
            _addsub_small_kernel(
                (1,), (BLOCK,),
                (a, len(a), b, len(b), result, n, carry_out, int(is_sub), self._small_last),
                shared_mem=3 * BLOCK * 4)
        else:
            states = self._carries.states(n)
            launch(_compute_states_kernel, n,
                   a, len(a), b, len(b), result, states, n, int(is_sub))
            self._carries.resolve(result, states, is_sub)
        return result

    def _addsub_trimmed(self, a, b, is_sub):
        result = self._addsub(a, b, is_sub)
        if max(len(a), len(b)) <= BLOCK:
            return self._trimmer.cut(result, int(self._small_last[0]))
        return self._carries.trim_resolved(result, len(result))
