import cupy as cp
import numpy as np

from .goldilocks import P, PREAMBLE, root_of_unity
from .runtime import launch

_TILE = 1024

# Not all 10 stages that fit in shared memory: a block reads 1024 >> stages adjacent
# coefficients, and single ones would waste most of every 32-byte memory sector.
_NTT_COLUMN_STAGES = 7

_fill_powers_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void gl_fill_powers(unsigned long long* w, unsigned long long base, int m)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    unsigned long long result = 1ULL;
    unsigned long long b = base;
    unsigned int e = (unsigned int)k;
    while (e) {
        if (e & 1u) result = gl_mulmod(result, b);
        b = gl_mulmod(b, b);
        e >>= 1;
    }
    w[k] = result;
}
''', 'gl_fill_powers')

# Not one self-sorting transform: DIF forward and DIT inverse cancel each other's
# bit-reversed order, so no reordering pass is needed.
_ntt_tile_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void ntt_tile(unsigned long long* a, const unsigned long long* tw,
              int tile, int inverse)
{
    extern __shared__ unsigned long long values[];
    int t = threadIdx.x;
    size_t base = (size_t)blockIdx.x * tile;
    values[t] = a[base + t];
    values[t + tile / 2] = a[base + t + tile / 2];
    __syncthreads();
    if (inverse) {
        for (int half = 1; half < tile; half <<= 1) {
            int j = t & (half - 1);
            int i = 2 * (t - j) + j;
            unsigned long long u = values[i];
            unsigned long long v = gl_mulmod(values[i + half], tw[j * (tile / (2 * half))]);
            values[i] = gl_addmod(u, v);
            values[i + half] = gl_submod(u, v);
            __syncthreads();
        }
    } else {
        for (int half = tile / 2; half; half >>= 1) {
            int j = t & (half - 1);
            int i = 2 * (t - j) + j;
            unsigned long long u = values[i], v = values[i + half];
            values[i] = gl_addmod(u, v);
            values[i + half] = gl_mulmod(gl_submod(u, v), tw[j * (tile / (2 * half))]);
            __syncthreads();
        }
    }
    a[base + t] = values[t];
    a[base + t + tile / 2] = values[t + tile / 2];
}
''', 'ntt_tile')

# The column twiddle is not applied in every butterfly.  In the stage of distance
# 2^(log_s + m), row bits l and column c have the twiddle
#     w_{2^(m+1)}^l * w_{2^(log_s+m+1)}^c.
# The second factor does not depend on the row bits still to be processed, so it moves
# out of the butterflies.  Over all r stages it collects into
# w_{2^(log_s+r)}^(c * bitreverse(row)): one multiplication per coefficient.
_ntt_columns_kernel = cp.RawKernel(PREAMBLE + r'''
__device__ __forceinline__ unsigned long long twist(
    unsigned long long v, const unsigned long long* tw, size_t column, int row,
    int r, int shift, int split)
{
    size_t e = (column * (size_t)(__brev((unsigned int)row) >> (32 - r))) << shift;
    if (e == 0) return v;
    const unsigned long long* lo = tw + 512;
    const unsigned long long* hi = lo + ((size_t)1 << split);
    return gl_mulmod(v, gl_mulmod(lo[e & (((size_t)1 << split) - 1)], hi[e >> split]));
}
extern "C" __global__
void ntt_columns(unsigned long long* a, const unsigned long long* tw,
                 int log_n, int log_s, int r, int split, int inverse)
{
    extern __shared__ unsigned long long values[];
    int t = threadIdx.x;
    int log_c = 10 - r;
    int group_bits = log_s - log_c;
    size_t first = (size_t)(blockIdx.x & ((1 << group_bits) - 1)) << log_c;
    size_t base = ((size_t)(blockIdx.x >> group_bits) << (log_s + r)) | first;
    int shift = log_n - log_s - r;

    for (int x = t; x < 1024; x += 512) {
        int row = x >> log_c, c = x & ((1 << log_c) - 1);
        unsigned long long v = a[base + ((size_t)row << log_s) + c];
        values[x] = inverse ? twist(v, tw, first + c, row, r, shift, split) : v;
    }
    __syncthreads();
    for (int stage = 0; stage < r; ++stage) {
        int m = inverse ? stage : r - 1 - stage;
        int half = 1 << (m + log_c);
        int low = t & (half - 1);
        int i = 2 * (t - low) + low;
        unsigned long long w = tw[(low >> log_c) << (9 - m)];
        unsigned long long u = values[i], v = values[i + half];
        if (inverse) {
            v = gl_mulmod(v, w);
            values[i] = gl_addmod(u, v);
            values[i + half] = gl_submod(u, v);
        } else {
            values[i] = gl_addmod(u, v);
            values[i + half] = gl_mulmod(gl_submod(u, v), w);
        }
        __syncthreads();
    }
    for (int x = t; x < 1024; x += 512) {
        int row = x >> log_c, c = x & ((1 << log_c) - 1);
        unsigned long long v = values[x];
        a[base + ((size_t)row << log_s) + c] =
            inverse ? v : twist(v, tw, first + c, row, r, shift, split);
    }
}
''', 'ntt_columns')

_pointwise_scale_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void ntt_pointwise_scale(unsigned long long* a, const unsigned long long* b,
                         unsigned long long scale, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a[idx] = gl_mulmod(gl_mulmod(a[idx], b[idx]), scale);
}
''', 'ntt_pointwise_scale')


class NTT:
    def __init__(self):
        self._tables = {}

    def forward(self, a, n):
        if n < 2:
            return
        table, _ = self._get_tables(n)
        for log_s, r in reversed(self._column_passes(n)):
            self._run_columns(a, n, table, log_s, r, 0)
        self._run_tile(a, n, table, 0)

    # 1/n is not applied here: pointwise_scale does it without another pass.
    def inverse(self, a, n):
        if n < 2:
            return
        _, table = self._get_tables(n)
        self._run_tile(a, n, table, 1)
        for log_s, r in self._column_passes(n):
            self._run_columns(a, n, table, log_s, r, 1)

    @staticmethod
    def pointwise_scale(a, b, scale, n):
        launch(_pointwise_scale_kernel, n, a, b, np.uint64(scale), n)

    def _get_tables(self, n):
        if n not in self._tables:
            self._tables[n] = (self._build_table(n, root_of_unity(n)),
                               self._build_table(n, root_of_unity(n, inverse=True)))
        return self._tables[n]

    # Not a full table of n/2 powers: reading it costs more memory traffic than the
    # data.  Any power is a product of one entry from each of the last two parts.
    @staticmethod
    def _build_table(n, root):
        log_n = n.bit_length() - 1
        split = (log_n + 1) // 2
        size_and_step = ((_TILE // 2, n // min(n, _TILE)),
                         (1 << split, 1),
                         (1 << (log_n - split), 1 << split))
        table = cp.empty(sum(size for size, _ in size_and_step), dtype=cp.uint64)
        start = 0
        for size, step in size_and_step:
            launch(_fill_powers_kernel, size,
                   table[start:start + size], np.uint64(pow(root, step, P)), size)
            start += size
        return table

    @staticmethod
    def _column_passes(n):
        stages = max(0, n.bit_length() - _TILE.bit_length())
        count = -(-stages // _NTT_COLUMN_STAGES)
        passes = []
        log_s = _TILE.bit_length() - 1
        for i in range(count):
            r = (stages + i) // count
            passes.append((log_s, r))
            log_s += r
        return passes

    @staticmethod
    def _run_columns(a, n, table, log_s, r, inverse):
        log_n = n.bit_length() - 1
        _ntt_columns_kernel(
            (n // _TILE,), (_TILE // 2,),
            (a, table, log_n, log_s, r, (log_n + 1) // 2, inverse),
            shared_mem=_TILE * 8)

    @staticmethod
    def _run_tile(a, n, table, inverse):
        tile = min(n, _TILE)
        _ntt_tile_kernel((n // tile,), (tile // 2,), (a, table, tile, inverse),
                         shared_mem=tile * 8)
