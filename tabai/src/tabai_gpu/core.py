from contextvars import ContextVar

import cupy as cp
import numpy as np

_BLOCK = 256

# Scoped optional distributed multiplier; unset on the ordinary single-GPU path.
_distributed_multiplier = ContextVar("tabai_distributed_multiplier", default=None)

# Mul dispatch.  The schoolbook kernel does la*lb work, the NTT's cost depends only
# on la+lb.  Schoolbook wins when either
#   * la*lb is at most _MUL_SCHOOLBOOK_MAX_WORK (decides balanced operands), or
#   * the shorter operand has at most _MUL_SCHOOLBOOK_MAX_SHORT limbs: a long
#     operand makes the NTT expensive however short the other one is.
# Both depend on the GPU; re-tune them with a sweep when either kernel changes.
_MUL_SCHOOLBOOK_MAX_WORK = 6016 * 6016
_MUL_SCHOOLBOOK_MAX_SHORT = 1024

# Dividends up to this many limbs are divided by Python's int on the host; larger
# ones use the GPU Newton reciprocal.  Re-tune with a sweep when either side
# changes: the crossover depends on the GPU, the host CPU and the Python version.
_DIV_NEWTON_THRESHOLD_LIMBS = 2560

# The Newton iteration starts from a host-computed reciprocal of at most this many
# bits.  Host division at this size costs a few tenths of a millisecond, less than
# the GPU steps (two multiplications each) it replaces.
_DIV_SEED_BITS = 16384

# A trimmed value that uses at most half of a buffer larger than this is copied
# out, so a small result does not keep a huge allocation alive.
_COMPACT_MIN_BYTES = 1 << 20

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

# Also reports where the result ends, which saves callers that trim it a kernel
# launch: last_out[0] and last_out[1] receive the highest non-zero index within the
# last and second-to-last block, or -1.  Two blocks, because the last one may hold
# little more than an unused carry-out slot.
_apply_carries_kernel = cp.RawKernel(r'''
extern "C" __global__
void apply_carries(unsigned int* result, const int* states, int n, int is_sub,
                   int* last_out)
{
    __shared__ int block_last;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = is_sub ? n : n + 1;  // add has a carry-out slot, always written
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

_find_last_nonzero_kernel = cp.RawKernel(r'''
extern "C" __global__
void find_last_nonzero(const unsigned int* arr, int n, int* out)
{
    // Reduce within the block first: one global atomic per block, not per limb.
    __shared__ int block_last;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0) block_last = -1;
    __syncthreads();
    if (idx < n && arr[idx] != 0) atomicMax(&block_last, idx);
    __syncthreads();
    if (threadIdx.x == 0 && block_last >= 0) atomicMax(out, block_last);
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

_shift_right_one_kernel = cp.RawKernel(r'''
extern "C" __global__
void shift_right_one(const unsigned int* src, unsigned int* dst, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned int val = src[idx] >> 1;
    if (idx + 1 < n) {
        val |= (src[idx + 1] & 1u) << 31;
    }
    dst[idx] = val;
}
''', 'shift_right_one')

_shift_left_kernel = cp.RawKernel(r'''
extern "C" __global__
void shift_left(const unsigned int* src, int src_len,
                unsigned int* dst, int dst_len,
                int limb_shift, int bit_shift)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= src_len) return;
    unsigned long long val = (unsigned long long)src[idx] << bit_shift;
    int lo = idx + limb_shift;
    int hi = lo + 1;
    if (lo < dst_len)
        atomicAdd((unsigned int*)&dst[lo], (unsigned int)(val & 0xFFFFFFFF));
    if (bit_shift > 0 && hi < dst_len)
        atomicAdd((unsigned int*)&dst[hi], (unsigned int)(val >> 32));
}
''', 'shift_left')

# ---------------------------------------------------------------------------
# Column sums -> limbs, shared by every multiplication path.
#
# Column sums overlap: each is wider than the distance between columns.  Cut them
# into 32-bit pieces and let U_j be the sum of the pieces that land on limb j.
# At most five pieces do, so U_j < 5 * 2^32, and the product equals the sum of two
# ordinary limb arrays: lo32(U_j) and hi32(U_{j-1}).  One pass therefore replaces
# repeated carry-propagation passes: it writes that sum and the same generate /
# propagate / kill states as compute_states, and the add path's _scan and
# apply_carries finish the job.
# ---------------------------------------------------------------------------
_EMIT_LIMB = r'''
    unsigned long long s = (limb_sum(c, n_cols, j) & 0xFFFFFFFFULL)
                         + (j > 0 ? limb_sum(c, n_cols, j - 1) >> 32 : 0ULL);
    limbs[j] = (unsigned int)s;
    states[j] = (s > 0xFFFFFFFFULL) ? 2 : ((s == 0xFFFFFFFFULL) ? 1 : 0);
'''

# NTT output: c[i] is a 64-bit column sum of weight 2^(16 i).
_columns16_to_limbs_kernel = cp.RawKernel(r'''
__device__ __forceinline__ unsigned long long col(
    const unsigned long long* c, int n_cols, int i)
{
    return (i >= 0 && i < n_cols) ? c[i] : 0ULL;
}
__device__ __forceinline__ unsigned long long limb_sum(
    const unsigned long long* c, int n_cols, int j)
{
    // Even columns are limb-aligned; odd ones start 16 bits into a limb, so a
    // 64-bit odd column reaches two limbs up.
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

# Schoolbook output: column j has weight 2^(32 j) and is 96 bits wide, stored as
# c[j] (low 64 bits) and c[n_cols + j] (high bits).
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

# All-GPU schoolbook multiply.  One thread computes one output column,
# sum_{i+j=col} a[i]*b[j], in a 96-bit accumulator.
_schoolbook_mul_kernel = cp.RawKernel(r'''
extern "C" __global__
void schoolbook_mul(
    const unsigned int* __restrict__ a, int la,
    const unsigned int* __restrict__ b, int lb,
    unsigned long long* __restrict__ out, int n_cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_cols) return;
    int i_lo = max(0, col - (lb - 1));
    int i_hi = min(col, la - 1);
    unsigned long long lo = 0ULL;
    unsigned int hi = 0u;
    for (int i = i_lo; i <= i_hi; ++i) {
        unsigned long long p = (unsigned long long)a[i] * b[col - i];
        lo += p;
        hi += (lo < p);
    }
    out[col] = lo;
    out[(size_t)n_cols + col] = hi;
}
''', 'schoolbook_mul')

# Fused add/sub kernel for n <= _BLOCK (single block fits in shared memory).
# Replaces compute_states + block_scan + apply_carries + find_last_nonzero (4→1 launch).
# Also writes the trim index to trim_out[0] so _trim's separate kernel is not needed.
#
# Shared memory layout (dynamic, all 4-byte elements):
#   [0 .. BLOCK-1]         int32  buf0  (state ping buffer)
#   [BLOCK .. 2*BLOCK-1]   int32  buf1  (state pong buffer)
#   [2*BLOCK .. 3*BLOCK-1] uint32 res   (raw limb results, n ≤ BLOCK slots)
# Plus one static __shared__ int last_nz for the inline trim reduction.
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

    // Step 1: compute per-limb state and raw result into shared memory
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

    // Step 2: intra-block prefix scan (double-buffer)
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
    // src now holds the fully propagated states

    // Step 3: apply carry/borrow
    if (tid > 0 && tid < n && src[tid - 1] == 2) {
        if (is_sub == 0) res[tid] += 1u;
        else             res[tid] -= 1u;
    }
    __syncthreads();

    // Step 4: write result to global memory + carry-out + inline trim
    if (tid == 0) {
        if (extra > 0 && is_sub == 0 && n > 0 && src[n - 1] == 2) {
            result[n] = 1u;
            last_nz = n;   // carry-out is the highest non-zero slot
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


# ===========================================================================
# NTT-based multiplication over the Goldilocks prime p = 2^64 - 2^32 + 1.
#
# Every coefficient is computed mod p, so there is no rounding and the product
# is exact at any size — unlike a float convolution, which has to shrink the
# chunk width at scale to keep the inverse-transform coefficients inside
# float64's exact-integer range.
#
# p has 2-adicity 32 (p-1 = 2^32 * (2^32-1)), so any power-of-two transform
# length up to 2^32 has a primitive root; 7 is a primitive root of p.  128->64
# bit reduction uses 2^64 = 2^32-1 and 2^96 = -1 (mod p) — a couple of branches
# and one multiply, no Montgomery/Barrett.  Column sums land in one uint64 and
# feed the same carry-resolution pipeline as the schoolbook path.
# ---------------------------------------------------------------------------
_GL_P = (1 << 64) - (1 << 32) + 1        # 0xFFFFFFFF00000001, prime
_GL_PRIMITIVE_ROOT = 7

# Shared device functions prepended to every NTT kernel source.
_GL_PREAMBLE = r'''
#define GL_P   18446744069414584321ULL   /* 2^64 - 2^32 + 1 */
#define GL_EPS 0xFFFFFFFFULL             /* 2^32 - 1  ( = 2^64 mod p) */

/* Reduce a 128-bit value hi*2^64 + lo into [0, p).  Valid for ANY 128-bit
   input (the hi/lo halves need not be canonical).  Uses
       2^64 = 2^32 - 1  and  2^96 = -1  (mod p),
   so with hi = h1*2^32 + h0:  x = lo + (2^32-1)*h0 - h1  (mod p). */
__device__ __forceinline__ unsigned long long gl_reduce128(
        unsigned long long hi, unsigned long long lo)
{
    unsigned long long h0 = hi & GL_EPS;
    unsigned long long h1 = hi >> 32;
    unsigned long long t  = lo - h1;
    if (lo < h1) t -= GL_EPS;            /* borrow: wrapped by +2^64 = +EPS */
    unsigned long long u = h0 * GL_EPS;  /* < 2^64, exact */
    unsigned long long r = t + u;
    if (r < t) r += GL_EPS;              /* carry: wrapped by -2^64 = -EPS */
    if (r >= GL_P) r -= GL_P;
    return r;
}

__device__ __forceinline__ unsigned long long gl_mulmod(
        unsigned long long a, unsigned long long b)
{
    return gl_reduce128(__umul64hi(a, b), a * b);
}

/* add/sub assume canonical inputs (< p) and return canonical outputs. */
__device__ __forceinline__ unsigned long long gl_addmod(
        unsigned long long a, unsigned long long b)
{
    unsigned long long s = a + b;
    if (s < a) s += GL_EPS;              /* overflow past 2^64 = +EPS mod p */
    if (s >= GL_P) s -= GL_P;
    return s;
}

__device__ __forceinline__ unsigned long long gl_submod(
        unsigned long long a, unsigned long long b)
{
    unsigned long long s = a - b;
    if (a < b) s -= GL_EPS;              /* borrow: -2^64 = -EPS mod p */
    return s;
}
'''

# Fill w[k] = base^k mod p for k in [0, m).  One thread per k, square-and-
# multiply over the (<= 31-bit) exponent k.  Used to build twiddle tables.
_gl_fill_powers_kernel = cp.RawKernel(_GL_PREAMBLE + r'''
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

# The transform is radix-2 DIF forward (natural order in, bit-reversed out) and
# DIT inverse (the reverse), so no bit-reversal pass is needed.  Both kernels load
# 1024 coefficients into shared memory, run several stages there, and write them
# back: ntt_tile handles the 10 stages that stay within 1024 neighbours, and
# ntt_columns the wider ones, up to _NTT_COLUMN_STAGES per pass.
#
# Twiddles come from one small table per length n (see _get_ntt_tables) that stays
# in cache.  A full n/2-entry table would cost more memory traffic than the data.
_NTT_TILE = 1024
_NTT_COLUMN_STAGES = 7

_ntt_tile_kernel = cp.RawKernel(_GL_PREAMBLE + r'''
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

# r stages whose butterfly distances are 2^log_s ... 2^(log_s + r - 1).  They mix
# 2^r rows that lie 2^log_s apart; a block handles 1024 >> r adjacent columns.
#
# In the stage of distance 2^(log_s + m) the twiddle of row bits l and column c is
# w_{2^(m+1)}^l * w_{2^(log_s+m+1)}^c.  The second factor does not depend on the
# row bits still to be processed, so it moves out of the butterflies.  Collected
# over all r stages it is w_{2^(log_s+r)}^(c * bitreverse(row)): one
# multiplication per coefficient, after the forward or before the inverse stages.
_ntt_columns_kernel = cp.RawKernel(_GL_PREAMBLE + r'''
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

# Fused pointwise product + 1/n scaling: a[k] <- a[k]*b[k]*scale mod p.
# b may alias a (squaring): the kernel only reads b, so it is safe.
_ntt_pointwise_scale_kernel = cp.RawKernel(_GL_PREAMBLE + r'''
extern "C" __global__
void ntt_pointwise_scale(unsigned long long* a, const unsigned long long* b,
                         unsigned long long scale, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    a[idx] = gl_mulmod(gl_mulmod(a[idx], b[idx]), scale);
}
''', 'ntt_pointwise_scale')


class GPUBigInt:
    def __init__(self, max_bits=1_000_000):
        self.device_id = cp.cuda.runtime.getDevice()
        self._zero = cp.array([0], dtype=cp.uint32)
        self._one = cp.array([1], dtype=cp.uint32)
        self._scan_dummy = cp.empty(1, dtype=cp.int32)
        self._trim_idx_buf = cp.empty(2, dtype=cp.int32)
        self._compare_buf = cp.empty(1, dtype=cp.uint64)
        self._states_buf = cp.empty(0, dtype=cp.int32)  # grown lazily
        self._scan_bufs: list[cp.ndarray] = []
        # uint64 column sums (schoolbook and distributed NTT products).
        self._columns_buf = cp.empty(0, dtype=cp.uint64)
        # NTT workspace (uint64 mod-p coefficient pads) and twiddle-table cache
        # keyed by transform length n.  Grown lazily by _scratch().
        self._ntt_buf_a = cp.empty(0, dtype=cp.uint64)
        self._ntt_buf_b = cp.empty(0, dtype=cp.uint64)
        self._ntt_tables: dict[int, tuple] = {}
        self._ensure_capacity((max_bits + 31) // 32)

    def _ensure_capacity(self, n: int) -> None:
        """Grow pre-allocated working buffers so they can handle n limbs.

        Called at the start of any operation that uses the large-path buffers.
        Reallocation is amortised: we grow to the new size and never shrink.
        """
        if n <= len(self._states_buf):
            return
        self._states_buf = cp.empty(n, dtype=cp.int32)
        self._scan_bufs = []
        size = n
        while True:
            blocks = (size + _BLOCK - 1) // _BLOCK
            if blocks <= 1:
                break
            self._scan_bufs.append(cp.empty(blocks, dtype=cp.int32))
            size = blocks

    def _scratch(self, name: str, n: int) -> cp.ndarray:
        """First n elements of the uint64 scratch buffer ``name``, grown if needed.

        The old buffer is dropped before the new one is allocated, which lowers
        peak memory.  Each buffer tracks its own size, so an out-of-memory error
        leaves the engine usable for smaller operands.
        """
        if n > len(getattr(self, name)):
            setattr(self, name, cp.empty(0, dtype=cp.uint64))
            setattr(self, name, cp.empty(n, dtype=cp.uint64))
        return getattr(self, name)[:n]

    def _get_ntt_tables(self, n: int):
        """Return (fwd, inv, inv_n) for transform length n (a power of two).

        With w a primitive n-th root of unity mod p, fwd packs three tables:
          [0, 512)   powers of the primitive min(n, 1024)-th root w^(n/tile);
          next 2^s   w^k for k < 2^s, s = ceil(log2(n) / 2);
          the rest   w^(k * 2^s), so any power of w is a product of two entries.
        inv is the same for w^-1, and inv_n = n^-1 mod p (Python int)."""
        cached = self._ntt_tables.get(n)
        if cached is not None:
            return cached
        log_n = n.bit_length() - 1
        split = (log_n + 1) // 2
        sizes = (512, 1 << split, 1 << (log_n - split))

        def build(root):
            table = cp.empty(sum(sizes), dtype=cp.uint64)
            start = 0
            for size, step in zip(sizes, (n // min(n, _NTT_TILE), 1, 1 << split)):
                _gl_fill_powers_kernel(
                    ((size + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                    (table[start:start + size], np.uint64(pow(root, step, _GL_P)), size))
                start += size
            return table

        root = pow(_GL_PRIMITIVE_ROOT, (_GL_P - 1) // n, _GL_P)
        tables = (build(root), build(pow(root, _GL_P - 2, _GL_P)), pow(n, _GL_P - 2, _GL_P))
        self._ntt_tables[n] = tables
        return tables

    @staticmethod
    def _ntt_column_passes(n):
        """(log_s, r) of each ntt_columns pass, in inverse order (narrowest first)."""
        stages = max(0, n.bit_length() - _NTT_TILE.bit_length())
        count = -(-stages // _NTT_COLUMN_STAGES)
        passes = []
        log_s = _NTT_TILE.bit_length() - 1
        for i in range(count):
            r = (stages + i) // count  # sizes differ by at most one, sum to stages
            passes.append((log_s, r))
            log_s += r
        return passes

    def _ntt_columns(self, a, n, table, log_s, r, inverse):
        log_n = n.bit_length() - 1
        _ntt_columns_kernel(
            (n // _NTT_TILE,), (_NTT_TILE // 2,),
            (a, table, log_n, log_s, r, (log_n + 1) // 2, inverse),
            shared_mem=_NTT_TILE * 8)

    def _ntt_forward(self, a, n, w_fwd):
        """In-place DIF transform: wide column passes, then the local tile."""
        if n < 2:
            return
        for log_s, r in reversed(self._ntt_column_passes(n)):
            self._ntt_columns(a, n, w_fwd, log_s, r, 0)
        tile = min(n, _NTT_TILE)
        _ntt_tile_kernel((n // tile,), (tile // 2,), (a, w_fwd, tile, 0),
                         shared_mem=tile * 8)

    def _ntt_inverse(self, a, n, w_inv):
        """In-place DIT transform, the exact reverse; 1/n scaling is separate."""
        if n < 2:
            return
        tile = min(n, _NTT_TILE)
        _ntt_tile_kernel((n // tile,), (tile // 2,), (a, w_inv, tile, 1),
                         shared_mem=tile * 8)
        for log_s, r in self._ntt_column_passes(n):
            self._ntt_columns(a, n, w_inv, log_s, r, 1)

    def _mul_ntt(self, a_gpu, b_gpu, is_square=False):
        """Exact big-integer multiply via NTT over the Goldilocks prime.

        uint32 little-endian limb arrays in, a la+lb limb array out.  16-bit
        chunks are convolved mod p, then _finish_product resolves the column
        sums.  is_square (a_gpu is b_gpu) does one forward transform and squares
        it pointwise."""
        a_ch = cp.ascontiguousarray(a_gpu).view(cp.uint16)
        b_ch = a_ch if is_square else cp.ascontiguousarray(b_gpu).view(cp.uint16)
        n_a, n_b = len(a_ch), len(b_ch)
        n_conv = n_a + n_b - 1
        n = 1 << max(0, n_conv - 1).bit_length()   # next power of two >= n_conv
        # The kernels take signed 32-bit lengths.  This also bounds every column
        # sum by 2^30 * (2^16-1)^2 < p, so the mod-p convolution is exact.
        if n >= 1 << 31:
            raise ValueError("operand size exceeds the current CUDA kernel index range")

        w_fwd, w_inv, inv_n = self._get_ntt_tables(n)
        fa = self._scratch("_ntt_buf_a", n)
        fa[:n_a] = a_ch          # cast uint16 -> uint64 on assignment
        fa[n_a:] = 0             # clear pad tail (buffer is reused)
        self._ntt_forward(fa, n, w_fwd)
        if is_square:
            fb = fa
        else:
            fb = self._scratch("_ntt_buf_b", n)
            fb[:n_b] = b_ch
            fb[n_b:] = 0
            self._ntt_forward(fb, n, w_fwd)   # forward uses w_fwd for both

        blocks = (n + _BLOCK - 1) // _BLOCK
        _ntt_pointwise_scale_kernel(
            (blocks,), (_BLOCK,), (fa, fb, np.uint64(inv_n), n))
        self._ntt_inverse(fa, n, w_inv)
        # Only the linear convolution: coefficients beyond n_conv are zero padding.
        return self._finish_product(_columns16_to_limbs_kernel, fa, n_conv,
                                    len(a_gpu) + len(b_gpu))

    def _scan(self, states, n, _level=0):
        blocks = (n + _BLOCK - 1) // _BLOCK
        smem = 2 * _BLOCK * 4

        if blocks == 1:
            _block_scan_kernel((1,), (_BLOCK,), (states, self._scan_dummy, n), shared_mem=smem)
            return

        if _level < len(self._scan_bufs):
            block_sums = self._scan_bufs[_level][:blocks]
        else:
            block_sums = cp.empty(blocks, dtype=cp.int32)  # fallback for very large inputs

        _block_scan_kernel((blocks,), (_BLOCK,), (states, block_sums, n), shared_mem=smem)
        self._scan(block_sums, blocks, _level + 1)
        _propagate_kernel((blocks,), (_BLOCK,), (states, block_sums, n, _BLOCK))

    def _addsub(self, a_gpu, b_gpu, is_sub):
        n = max(len(a_gpu), len(b_gpu))
        extra = 0 if is_sub else 1
        # cp.empty avoids cudaMemset; all slots are written explicitly by the kernels
        result = cp.empty(n + extra, dtype=cp.uint32)

        if n <= _BLOCK:
            # Fast path: single fused kernel (compute + carry-propagate).
            smem = 3 * _BLOCK * 4  # 2 state buffers + 1 result buffer
            _addsub_small_kernel(
                (1,), (_BLOCK,),
                (a_gpu, len(a_gpu), b_gpu, len(b_gpu), result, n, extra, int(is_sub),
                 self._trim_idx_buf),
                shared_mem=smem)
        else:
            self._ensure_capacity(n)
            states = self._states_buf[:n]
            blocks = (n + _BLOCK - 1) // _BLOCK
            _compute_states_kernel(
                (blocks,), (_BLOCK,),
                (a_gpu, len(a_gpu), b_gpu, len(b_gpu), result, states, n, int(is_sub)))
            self._scan(states, n)
            blocks_ext = ((n + extra) + _BLOCK - 1) // _BLOCK
            _apply_carries_kernel(
                (blocks_ext,), (_BLOCK,),
                (result, states, n, int(is_sub), self._trim_idx_buf))
        return result

    def add(self, a_gpu, b_gpu):
        return self._addsub(a_gpu, b_gpu, False)

    def sub(self, a_gpu, b_gpu):
        return self._addsub(a_gpu, b_gpu, True)

    def _addsub_trimmed(self, a_gpu, b_gpu, is_sub):
        """add/sub returning (trimmed_result, is_zero) for the TabaiInt layer.

        The kernels already reported where the result ends, so this skips the
        find_last_nonzero launch.  The raw add/sub stay sync-free (Newton)."""
        result = self._addsub(a_gpu, b_gpu, is_sub)
        if max(len(a_gpu), len(b_gpu)) <= _BLOCK:
            return self._cut(result, int(self._trim_idx_buf[0]))  # from addsub_small
        return self._trim_carried(result, len(result))

    def _trim_carried(self, result, total):
        """Trim the result of the latest apply_carries launch, which covered
        total limbs.  One sync, plus a scan only after massive cancellation."""
        blocks = (total + _BLOCK - 1) // _BLOCK
        last, second = self._trim_idx_buf.get().tolist()
        if last < 0 and blocks > 1:
            last = second
        if last < 0 and blocks > 2:
            last = self._last_nonzero(result[:(blocks - 2) * _BLOCK])
        return self._cut(result, last)

    def add_trimmed(self, a_gpu, b_gpu):
        return self._addsub_trimmed(a_gpu, b_gpu, False)

    def sub_trimmed(self, a_gpu, b_gpu):
        return self._addsub_trimmed(a_gpu, b_gpu, True)

    def mul_trimmed(self, a_gpu, b_gpu):
        """mul returning (trimmed_result, is_zero) for the TabaiInt layer."""
        result = self.mul(a_gpu, b_gpu)
        # Every path ends in this engine's _finish_product: one carry-out slot.
        return self._trim_carried(result, len(result) + 1)

    def mul(self, a_gpu, b_gpu):
        la, lb = len(a_gpu), len(b_gpu)
        if (la * lb <= _MUL_SCHOOLBOOK_MAX_WORK
                or min(la, lb) <= _MUL_SCHOOLBOOK_MAX_SHORT):
            return self._mul_schoolbook(a_gpu, b_gpu)
        distributed = _distributed_multiplier.get()
        if distributed is not None and 32 * max(la, lb) >= distributed.min_bits:
            return distributed.mul(self, a_gpu, b_gpu)
        # Squaring (same array object for both operands, as produced by __pow__'s
        # repeated squarings) lets the transform skip the second operand fill and
        # its forward transform — one forward NTT instead of two.
        return self._mul_ntt(a_gpu, b_gpu, is_square=a_gpu is b_gpu)

    def _finish_product(self, kernel, columns, n_cols, n_limbs):
        """Turn column sums into n_limbs uint32 limbs.  No GPU->CPU sync.

        kernel is the *_to_limbs kernel matching the column layout.
        """
        # apply_carries always writes a carry-out slot; a product never uses it.
        result = cp.empty(n_limbs + 1, dtype=cp.uint32)
        self._ensure_capacity(n_limbs)
        states = self._states_buf[:n_limbs]
        kernel(((n_limbs + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
               (columns, n_cols, result, states, n_limbs))
        self._scan(states, n_limbs)
        _apply_carries_kernel(
            ((n_limbs + _BLOCK) // _BLOCK,), (_BLOCK,),
            (result, states, n_limbs, 0, self._trim_idx_buf))
        return result[:n_limbs]

    def _mul_schoolbook(self, a_gpu, b_gpu):
        la, lb = len(a_gpu), len(b_gpu)
        n_cols = la + lb - 1
        columns = self._scratch("_columns_buf", 2 * n_cols)
        _schoolbook_mul_kernel(
            ((n_cols + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
            (a_gpu, la, b_gpu, lb, columns, n_cols))
        return self._finish_product(_columns32_to_limbs_kernel, columns, n_cols, la + lb)

    def _last_nonzero(self, gpu_arr):
        """Index of the highest non-zero limb, or -1.  One GPU->CPU sync."""
        n = len(gpu_arr)
        self._trim_idx_buf.fill(-1)  # async, ordered on the current stream
        blocks = (n + _BLOCK - 1) // _BLOCK
        _find_last_nonzero_kernel((blocks,), (_BLOCK,), (gpu_arr, n, self._trim_idx_buf))
        return int(self._trim_idx_buf[0])

    def _trim_z(self, gpu_arr):
        """Trim leading zero limbs; also report whether the result is zero.

        The zero flag comes for free: it is exactly (last < 0) from the
        reduction the trim already performs.  Callers that need to know
        zero-ness (e.g. the TabaiInt layer's sign normalisation) thus avoid a
        second GPU→CPU sync.  Returns (trimmed_array, is_zero).
        """
        n = len(gpu_arr)
        if n == 0:
            return cp.array([0], dtype=cp.uint32), True
        # The top limb is almost always within the last block, so look there
        # first; only massive cancellation needs the full scan.
        top = max(0, n - _BLOCK)
        last = self._last_nonzero(gpu_arr[top:])
        if last >= 0:
            last += top
        elif top:
            last = self._last_nonzero(gpu_arr[:top])
        return self._cut(gpu_arr, last)

    @staticmethod
    def _cut(gpu_arr, last):
        """(gpu_arr[:last + 1], False), or (zero, True) if last < 0."""
        if last < 0:
            return cp.array([0], dtype=cp.uint32), True
        out = gpu_arr[:last + 1]
        owner = out.base
        if (owner is not None and owner.nbytes > _COMPACT_MIN_BYTES
                and 2 * out.nbytes <= owner.nbytes):
            out = out.copy()
        return out, False

    def _trim(self, gpu_arr):
        arr, _ = self._trim_z(gpu_arr)
        return arr

    def _compare(self, a_gpu, b_gpu):
        n = max(len(a_gpu), len(b_gpu))
        self._compare_buf.fill(0)
        blocks = (n + _BLOCK - 1) // _BLOCK
        _compare_kernel(
            (blocks,), (_BLOCK,),
            (a_gpu, len(a_gpu), b_gpu, len(b_gpu), self._compare_buf, n))
        val = int(self._compare_buf[0])
        if val == 0:
            return 0
        return 1 if (val & 1) else -1

    def _bit_length(self, a_gpu):
        a = self._trim(a_gpu)
        if len(a) == 1 and int(a[0]) == 0:
            return 0
        return (len(a) - 1) * 32 + int(a[-1]).bit_length()

    def _shift_left(self, a_gpu, bits):
        if bits == 0:
            return a_gpu.copy()
        limb_shift = bits // 32
        bit_shift = bits % 32
        n = len(a_gpu) + limb_shift + (1 if bit_shift > 0 else 0)
        result = cp.zeros(n, dtype=cp.uint32)
        blocks = (len(a_gpu) + _BLOCK - 1) // _BLOCK
        _shift_left_kernel(
            (blocks,), (_BLOCK,),
            (a_gpu, len(a_gpu), result, n, limb_shift, bit_shift))
        return result

    def _shift_right_one(self, a_gpu):
        n = len(a_gpu)
        result = cp.empty(n, dtype=cp.uint32)
        blocks = (n + _BLOCK - 1) // _BLOCK
        _shift_right_one_kernel((blocks,), (_BLOCK,), (a_gpu, result, n))
        return result

    def _to_int(self, gpu_arr):
        """Convert GPU uint32 little-endian limb array to Python int."""
        arr = cp.asnumpy(gpu_arr)
        return int.from_bytes(arr.tobytes(), 'little')

    def _from_int(self, n):
        """Convert non-negative Python int to GPU uint32 little-endian limb array."""
        if n == 0:
            return cp.array([0], dtype=cp.uint32)
        byte_len = (n.bit_length() + 7) // 8
        b = n.to_bytes(byte_len, 'little')
        pad = (-len(b)) % 4
        if pad:
            b += b'\x00' * pad
        arr_np = np.frombuffer(b, dtype=np.uint32)
        return cp.asarray(arr_np)

    def _normalize(self, gpu_arr):
        """Return (trimmed array, bit length).  One sync if already trimmed."""
        top = int(gpu_arr[-1])
        if top == 0 and len(gpu_arr) > 1:
            gpu_arr = self._trim(gpu_arr)
            top = int(gpu_arr[-1])
        return gpu_arr, (len(gpu_arr) - 1) * 32 + top.bit_length()

    def _reciprocal(self, b, n_b, p):
        """Approximate 2^p / b from below: 0 < 2^p/b - x < 4.

        b is trimmed with bit length n_b, p % 32 == 0 and p >= n_b + 32.

        Write r(e) = 2^e / b and q(e) = e - n_b, so 2^q < r(e) <= 2^(q+1).  Each
        step takes y ~ r(e) to z ~ r(E), roughly doubling q, by Newton's
        z = 2^(E-e) * y * (1 + D/2^e) with D = 2^e - b*y.  The exponents are
        multiples of 32, so every scaling is a limb slice, and no step needs a
        GPU->CPU sync.

        Invariant: 0.5 <= r(e) - y < 4.  D is therefore never negative and has
        a known width, so it is read off as the low limbs of -(b*y).  Per step,
        in units of the last place of z:
          * Newton's own error is below 0.5 (E is chosen so q(E) <= 2 q(e) - 5);
          * dropping low limbs of b raises z by at most 0.5;
          * dropping low limbs of D lowers z by less than 0.5;
          * the final floor and the explicit "- 1" lower it by less than 2.
        The "- 1" outweighs the only upward error, which restores the invariant.
        """
        # Choose the exponents top-down, so that rounding them up to a limb
        # boundary adds precision instead of outrunning it.
        exponents = [p]
        while exponents[-1] - n_b > _DIV_SEED_BITS:
            q_prev = (exponents[-1] - n_b + 6) // 2
            exponents.append((n_b + q_prev + 31) // 32 * 32)

        # Seed on the host from the top limbs of b, rounding b up if cut.
        e = exponents.pop()
        k = max(0, len(b) - ((e - n_b + 2 + 31) // 32 + 1))
        b_top = self._to_int(b[k:]) + (1 if k else 0)
        y = self._from_int((1 << (e - 32 * k)) // b_top - 1)

        guard = 2
        while exponents:
            e_next = exponents.pop()
            q, q_next = e - n_b, e_next - n_b
            # b without its low k limbs; D below is in units of 2^(32k).
            k = max(0, (n_b - 1 - q_next - guard) // 32)
            bt_bits = n_b - 32 * k
            width = (bt_bits + 3 + 31) // 32
            d = self.sub(self._zero, self.mul(b[k:], y)[:width])
            j = max(0, (q + bt_bits - q_next - guard) // 32)
            correction = self.mul(y, d[j:])[(2 * e - e_next) // 32 - j - k:]
            lifted = cp.concatenate(
                [cp.zeros((e_next - e) // 32, dtype=cp.uint32), y])
            z = self.add(lifted, correction)[:q_next // 32 + 1]
            y = self.sub(z, self._one)
            e = e_next
        return y

    def divmod(self, a_gpu, b_gpu):
        b, b_bits = self._normalize(b_gpu)
        if b_bits == 0:
            raise ZeroDivisionError("division by zero")
        a, a_bits = self._normalize(a_gpu)
        # Operands are never written to, so a can be returned without a copy.
        if a_bits < b_bits:
            return cp.array([0], dtype=cp.uint32), a
        if len(a) <= _DIV_NEWTON_THRESHOLD_LIMBS:
            q, r = divmod(self._to_int(a), self._to_int(b))
            return self._from_int(q), self._from_int(r)
        if a_bits == b_bits:  # the quotient is 0 or 1
            if self._compare(a, b) < 0:
                return cp.array([0], dtype=cp.uint32), a
            return cp.array([1], dtype=cp.uint32), self._trim(self.sub(a, b))

        # q0 = floor(a_top * x / 2^p) with one spare limb of precision.  x is low
        # by less than 4 and a < 2^(p-32); the dropped limbs of a are worth less
        # than 2^-32.  So a/b - 2^-29 - 1 < q0 <= a/b: q0 is exact or 1 too low.
        p_limbs = len(a) + 1
        x = self._reciprocal(b, b_bits, 32 * p_limbs)
        drop = max(0, len(b) - 2)
        q0 = self._trim(self.mul(a[drop:], x)[p_limbs - drop:])

        # 0 <= a - q0*b < 2b, so the low len(b)+1 limbs determine it.
        n_r = len(b) + 1
        r = self.sub(a[:n_r], self.mul(q0, b)[:n_r])
        if self._compare(r, b) >= 0:
            r = self.sub(r, b)
            q0 = self._trim(self.add(q0, self._one))
        return q0, self._trim(r)

    def floordiv(self, a_gpu, b_gpu):
        q, _ = self.divmod(a_gpu, b_gpu)
        return q

    def mod(self, a_gpu, b_gpu):
        _, r = self.divmod(a_gpu, b_gpu)
        return r
