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

# Operands are not copied into the coefficient buffer first: the first pass reads their
# 16-bit chunks itself and fills up with zeros.
_LOAD = r'''
__device__ __forceinline__ unsigned long long load(
    const unsigned long long* a, const unsigned short* chunks, int n_chunks, size_t i)
{
    if (n_chunks < 0) return a[i];
    return i < (size_t)n_chunks ? chunks[i] : 0ULL;
}
'''

_FORWARD_ONLY, _TIMES_B, _SQUARED = range(3)

# Not one self-sorting transform: DIF forward and DIT inverse cancel each other's
# bit-reversed order, so no reordering pass is needed.
# Not three launches for the last forward stages, the products and the first inverse
# stages: all of them work on the same 1024 coefficients.
_ntt_tile_kernel = cp.RawKernel(PREAMBLE + _LOAD + r'''
extern "C" __global__
void ntt_tile(unsigned long long* a, const unsigned short* chunks, int n_chunks,
              const unsigned long long* tw, const unsigned long long* tw_inverse,
              int tile, int mode, const unsigned long long* b, unsigned long long scale)
{
    extern __shared__ unsigned long long values[];
    int t = threadIdx.x;
    int stride = blockDim.x;
    size_t base = (size_t)blockIdx.x * tile;
    for (int x = t; x < tile; x += stride) values[x] = load(a, chunks, n_chunks, base + x);
    __syncthreads();
    for (int half = tile / 2; half; half >>= 1) {
        int j = t & (half - 1);
        int i = 2 * (t - j) + j;
        unsigned long long u = values[i], v = values[i + half];
        values[i] = gl_addmod(u, v);
        values[i + half] = gl_mulmod(gl_submod(u, v), tw[j * (tile / (2 * half))]);
        __syncthreads();
    }
    if (mode) {
        for (int x = t; x < tile; x += stride) {
            unsigned long long factor = mode == 1 ? b[base + x] : values[x];
            values[x] = gl_mulmod(gl_mulmod(values[x], factor), scale);
        }
        __syncthreads();
        for (int half = 1; half < tile; half <<= 1) {
            int j = t & (half - 1);
            int i = 2 * (t - j) + j;
            unsigned long long u = values[i];
            unsigned long long v = gl_mulmod(values[i + half],
                                             tw_inverse[j * (tile / (2 * half))]);
            values[i] = gl_addmod(u, v);
            values[i + half] = gl_submod(u, v);
            __syncthreads();
        }
    }
    for (int x = t; x < tile; x += stride) a[base + x] = values[x];
}
''', 'ntt_tile')

# The column twiddle is not applied in every butterfly.  In the stage of distance
# 2^(log_s + m), row bits l and column c have the twiddle
#     w_{2^(m+1)}^l * w_{2^(log_s+m+1)}^c.
# The second factor does not depend on the row bits still to be processed, so it moves
# out of the butterflies.  Over all r stages it collects into
# w_{2^(log_s+r)}^(c * bitreverse(row)): one multiplication per coefficient.
_ntt_columns_kernel = cp.RawKernel(PREAMBLE + _LOAD + r'''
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
void ntt_columns(unsigned long long* a, const unsigned short* chunks, int n_chunks,
                 const unsigned long long* tw,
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
        unsigned long long v = load(a, chunks, n_chunks, base + ((size_t)row << log_s) + c);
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

    # Both methods transform `source` (limbs or 16-bit chunks, zero-padded) into `a`, or
    # `a` itself without a source.
    def forward(self, a, n, source=None):
        self._run(a, n, source, _FORWARD_ONLY, a, 0)

    # a becomes inverse(forward(a) * b * scale); b is already transformed, or None for a
    # square.  1/n is not applied otherwise: the caller's scale does it for free.
    def multiply(self, a, b, scale, n, source=None):
        if b is None:
            self._run(a, n, source, _SQUARED, a, scale)
        else:
            self._run(a, n, source, _TIMES_B, b, scale)

    def _run(self, a, n, source, mode, b, scale):
        table, inverse_table = self._get_tables(n)
        passes = self._column_passes(n)
        for log_s, r in reversed(passes):
            self._run_columns(a, source, n, table, log_s, r, 0)
            source = None
        tile = min(n, _TILE)
        _ntt_tile_kernel((n // tile,), (max(1, tile // 2),),
                         (a, *self._chunks(a, source), table, inverse_table,
                          tile, mode, b, np.uint64(scale)),
                         shared_mem=tile * 8)
        if mode != _FORWARD_ONLY:
            for log_s, r in passes:
                self._run_columns(a, None, n, inverse_table, log_s, r, 1)

    @staticmethod
    def pointwise_scale(a, b, scale, n):
        launch(_pointwise_scale_kernel, n, a, b, np.uint64(scale), n)

    @staticmethod
    def _chunks(a, source):
        # Not a null pointer without a source: any valid array does, as it is not read.
        return (a, -1) if source is None else (source, source.nbytes // 2)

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

    @classmethod
    def _run_columns(cls, a, source, n, table, log_s, r, inverse):
        log_n = n.bit_length() - 1
        _ntt_columns_kernel(
            (n // _TILE,), (_TILE // 2,),
            (a, *cls._chunks(a, source), table, log_n, log_s, r, (log_n + 1) // 2, inverse),
            shared_mem=_TILE * 8)
