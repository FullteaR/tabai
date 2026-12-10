import random
import re

import cupy as cp
import numpy as np

from tabai_gpu import goldilocks, ntt
from tabai_gpu.ntt import NTT
from tabai_gpu.runtime import launch

from . import ntt_reference as reference

P = reference.P

_load_harness = cp.RawKernel(ntt._LOAD + r'''
extern "C" __global__
void load_harness(const unsigned long long* a, const unsigned short* chunks, int n_chunks,
                  unsigned long long* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = load(a, chunks, n_chunks, i);
}
''', 'load_harness')

_twist_harness = cp.RawKernel(ntt._ntt_columns_kernel.code + r'''
extern "C" __global__
void twist_harness(const unsigned long long* v, const unsigned long long* tw,
                   const unsigned long long* column, const int* row, const int* r,
                   const int* shift, int split, unsigned long long* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = twist(v[i], tw, column[i], row[i], r[i], shift[i], split);
}
''', 'twist_harness')


def _u64(data):
    return cp.asarray(np.array(data, dtype=np.uint64))


def _u32(data):
    return cp.asarray(np.array(data, dtype=np.uint32))


def _i32(data):
    return cp.asarray(np.array(data, dtype=np.int32))


def _values(array):
    return [int(v) for v in array.get().tolist()]


def _field(rng, n):
    return [rng.choice((0, 1, P - 1, rng.randrange(P))) for _ in range(n)]


def _limbs(rng, n):
    return [rng.choice((0, 0xFFFF, 0x10000, 0xFFFFFFFF, rng.getrandbits(32))) for _ in range(n)]


def _sources(rng, n):
    return [None, [], _limbs(rng, max(0, n // 2)), _limbs(rng, rng.randrange(0, n // 2 + 1))]


def _chunks(a, source):
    return (a, -1) if source is None else (_u32(source if source else [0]), 2 * len(source))


def _roots(rng, n):
    return [(goldilocks.root_of_unity(n), goldilocks.root_of_unity(n, inverse=True)),
            (rng.randrange(P), rng.randrange(P))]


def test_fill_powers_matches_model():
    rng = random.Random(0)
    bases = [0, 1, 2, P - 1, P, P + 1, 2**64 - 1, goldilocks.root_of_unity(1 << 20)]
    bases += [rng.getrandbits(64) for _ in range(20)]
    for base in bases:
        for m in (1, 2, 255, 256, 257, 4096):
            w = cp.zeros(m + 1, dtype=cp.uint64)
            launch(ntt._fill_powers_kernel, m, w, np.uint64(base), m)
            assert _values(w) == [pow(base, k, P) for k in range(m)] + [0], (base, m)


def test_load_and_twist_match_model():
    rng = random.Random(1)
    for n in (1, 2, 7, 64, 1000):
        a = _field(rng, n)
        for source in _sources(rng, n):
            out = cp.zeros(n, dtype=cp.uint64)
            launch(_load_harness, n, _u64(a), *_chunks(_u64(a), source), out, n)
            expected = a if source is None else reference.load([], source, n)
            assert _values(out) == expected, (n, source)
    for log_n in range(11, 32):
        n = 1 << log_n
        split = (log_n + 1) // 2
        for root in (goldilocks.root_of_unity(n), rng.randrange(P)):
            cases = []
            for _ in range(2000):
                r = rng.randrange(1, 11)
                row = rng.choice((0, 1, (1 << r) - 1, rng.randrange(1 << r)))
                shift = rng.randrange(0, log_n - r + 1)
                rev = reference.bitrev(r, row)
                limit = (n - 1) // (rev << shift) if rev else (1 << 32)
                column = rng.choice((0, 1, limit, rng.randrange(limit + 1)))
                cases.append((rng.choice((0, 1, P - 1, rng.randrange(P))), column, row, r, shift))
            v, column, row, r, shift = zip(*cases)
            out = cp.zeros(len(cases), dtype=cp.uint64)
            launch(_twist_harness, len(cases), _u64(v), _u64(reference.table(n, root)), _u64(column),
                   _i32(row), _i32(r), _i32(shift), split, out, len(cases))
            expected = [reference.twist(case[0], root, *case[1:]) for case in cases]
            assert _values(out) == expected, (n, root)


def test_ntt_tile_matches_model():
    rng = random.Random(2)
    for n in [1 << k for k in range(0, 13)] + [1 << 14]:
        size = min(n, reference.TILE)
        step = n // size
        for root, root_inverse in _roots(rng, n):
            tables = _u64(reference.table(n, root)), _u64(reference.table(n, root_inverse))
            for source in _sources(rng, n):
                x, b, scale = _field(rng, n), _field(rng, n), rng.choice((0, 1, P - 1, rng.randrange(P)))
                tail = _field(rng, rng.choice((0, 3)))
                for mode in (0, 1, 2):
                    a = _u64(x + tail)
                    ntt._ntt_tile_kernel((n // size,), (max(1, size // 2),),
                                         (a, *_chunks(a, source), *tables, size, mode, _u64(b + tail),
                                          np.uint64(scale)), shared_mem=size * 8)
                    loaded = reference.load(x, source, n)
                    expected = reference.tile(loaded, size, pow(root, step, P), pow(root_inverse, step, P),
                                              mode, b if mode == 1 else None, scale)
                    assert _values(a) == expected + tail, (n, mode, source is None)


def _column_cases(rng):
    cases = [(log_n, log_s, r) for log_n in range(11, 15) for log_s in range(10, log_n)
             for r in range(1, min(10, log_n - log_s) + 1)]
    cases += [(log_n, log_s, r) for log_n in (15, 16, 17) for log_s, r in ((10, 1), (10, log_n - 10), (log_n - 1, 1))]
    return cases + [(16, 11, 4), (17, 10, 7), (20, 10, 10)]


def test_ntt_columns_matches_model():
    rng = random.Random(3)
    for log_n, log_s, r in _column_cases(rng):
        n = 1 << log_n
        root = rng.choice(_roots(rng, n))[rng.randrange(2)]
        table = _u64(reference.table(n, root))
        x = _field(rng, n)
        source = rng.choice(_sources(rng, n))
        tail = _field(rng, rng.choice((0, 5)))
        for inverse in (0, 1):
            a = _u64(x + tail)
            ntt._ntt_columns_kernel((n // 1024,), (512,),
                                    (a, *_chunks(a, source), table, log_n, log_s, r, (log_n + 1) // 2, inverse),
                                    shared_mem=1024 * 8)
            expected = reference.columns(reference.load(x, source, n), n, root, log_s, r, inverse)
            assert _values(a) == expected + tail, (log_n, log_s, r, inverse)


def test_pointwise_scale_matches_model():
    rng = random.Random(4)
    for n in list(range(1, 300, 37)) + [100_000]:
        x, y = _field(rng, n), _field(rng, n)
        tail = _field(rng, rng.choice((0, 7)))
        for scale in (0, 1, P - 1, rng.randrange(P)):
            a = _u64(x + tail)
            launch(ntt._pointwise_scale_kernel, n, a, _u64(y + tail), np.uint64(scale), n)
            assert _values(a) == reference.pointwise(x, y, scale) + tail, n


def test_ntt_matches_model():
    rng = random.Random(5)
    engine = NTT()
    for k in list(range(0, 19)) + [20]:
        n = 1 << k
        root, root_inverse = goldilocks.root_of_unity(n), goldilocks.root_of_unity(n, inverse=True)
        x, y = _field(rng, n), _field(rng, n)
        b = reference.forward(y, n, root)
        sources = _sources(rng, n) if k < 15 else [None, _limbs(rng, n // 2)]
        for source in sources:
            loaded = reference.load(x, source, n)
            tail = _field(rng, rng.choice((0, 2)))
            a = _u64(x + tail)
            engine.forward(a, n, None if source is None else _u32(source))
            assert _values(a) == reference.forward(loaded, n, root) + tail, (n, source is None)
            if k == 20:
                continue
            scale = rng.randrange(P)
            for factor in (b, None):
                a = _u64(x + tail)
                engine.multiply(a, None if factor is None else _u64(factor + tail), scale, n,
                                None if source is None else _u32(source))
                expected = reference.multiply(loaded, n, root, root_inverse, factor, scale)
                assert _values(a) == expected + tail, (n, factor is None, source is None)


_TRACE = r"""
struct Trace {
    unsigned long long* log;
    unsigned int* count;
    unsigned int capacity;
    const int* phase;
    __device__ void note(unsigned int space, unsigned long long index) const {
        unsigned int slot = atomicAdd(count, 1u);
        if (slot < capacity) {
            log[2 * slot] = ((unsigned long long)blockIdx.x << 32) | ((unsigned long long)*phase << 16)
                            | ((unsigned long long)threadIdx.x << 2) | space;
            log[2 * slot + 1] = index;
        }
    }
};
template <unsigned int Space> struct Traced {
    unsigned long long* p;
    const Trace* trace;
    unsigned long long index;
    __device__ operator unsigned long long() const { trace->note(Space, index); return *p; }
    __device__ Traced& operator=(unsigned long long v) { trace->note(Space, index); *p = v; return *this; }
};
template <unsigned int Space> struct TracedArray {
    unsigned long long* data;
    const Trace* trace;
    __device__ Traced<Space> operator[](size_t i) const { return Traced<Space>{data + i, trace, i}; }
};
"""

_TRACED_LOAD = r"""
__device__ __forceinline__ unsigned long long load(
    const TracedArray<1>& a, const unsigned short* chunks, int n_chunks, size_t i)
{
    a.trace->note(1, i);
    return load(a.data, chunks, n_chunks, i);
}
"""


# Not compute-sanitizer: it reports hazards of the launches it sees, while the model of the
# accesses, checked here, is what the Lean proof extends to every size.
def _traced(kernel, name):
    code = kernel.code
    assert code.count(ntt._LOAD) == 1
    code = code.replace(ntt._LOAD, ntt._LOAD + _TRACED_LOAD)
    for pattern, replacement in (
            (r"(void " + name + r"\([^)]*)\)",
             r"\1, unsigned long long* trace_log, unsigned int* trace_count, unsigned int trace_capacity)"),
            (r"extern __shared__ unsigned long long values\[\];",
             "extern __shared__ unsigned long long shared_values[]; int phase = 0; "
             "Trace trace{trace_log, trace_count, trace_capacity, &phase}; "
             "TracedArray<0> values{shared_values, &trace}; TracedArray<1> traced_a{a, &trace};"),
            (r"__syncthreads\(\);", "__syncthreads(); ++phase;"),
            (r"\bload\(a, ", "load(traced_a, "),
            (r"\ba\[base", "traced_a[base")):
        code, count = re.subn(pattern, replacement, code)
        assert count, pattern
    return cp.RawKernel(_TRACE + code, name)


def _trace(harness, grid, block, args, shared_mem, per_block):
    capacity = grid[0] * per_block
    log = cp.zeros(2 * capacity, dtype=cp.uint64)
    count = cp.zeros(1, dtype=cp.uint32)
    harness(grid, block, (*args, log, count, np.uint32(capacity)), shared_mem=shared_mem)
    used = int(count.get()[0])
    assert used <= capacity
    words = log[:2 * used].get().reshape(-1, 2)
    head, index = words[:, 0], words[:, 1]
    blocks, phases, threads, spaces = head >> 32, (head >> 16) & 0xFFFF, (head >> 2) & 0x3FFF, head & 3
    shared = np.unique(((blocks << 40) | (phases << 24) | (threads << 12) | index)[spaces == 0])
    global_ = np.unique(((blocks << 32) | index)[spaces == 1])
    return shared, global_


def _shared_model(phases, grid):
    one = np.array(sorted({(ph << 24) | (t << 12) | i for ph, phase in enumerate(phases)
                           for t, indices in enumerate(phase) for i in indices}), dtype=np.uint64)
    return np.concatenate([(np.uint64(b) << np.uint64(40)) | one for b in range(grid)])


def _global_model(blocks):
    return np.array([(b << 32) | i for b, indices in enumerate(blocks) for i in sorted(set(indices))], dtype=np.uint64)


def test_tile_accesses_match_model():
    harness = _traced(ntt._ntt_tile_kernel, "ntt_tile")
    rng = random.Random(6)
    for k in list(range(0, 13)) + [14]:
        n = 1 << k
        s = min(k, 10)
        size, threads = 1 << s, reference.tile_threads(1 << s)
        tables = _u64(reference.table(n, 3)), _u64(reference.table(n, 5))
        for source in _sources(rng, n):
            for mode in (0, 1, 2):
                a, b = _u64(_field(rng, n)), _u64(_field(rng, n))
                shared, global_ = _trace(harness, (n // size,), (threads,),
                                         (a, *_chunks(a, source), *tables, size, mode, b, np.uint64(7)),
                                         size * 8, 8 * size * (2 * s + 4))
                assert np.array_equal(shared, _shared_model(reference.tile_phases(s, mode), n // size)), (k, mode)
                expected = _global_model([reference.tile_block(s, block) for block in range(n // size)])
                assert np.array_equal(global_, expected), (k, mode)


def test_column_accesses_match_model():
    harness = _traced(ntt._ntt_columns_kernel, "ntt_columns")
    rng = random.Random(7)
    cases = [(log_n, log_s, r) for log_n in range(11, 14) for log_s in range(10, log_n)
             for r in range(1, min(10, log_n - log_s) + 1)]
    for log_n, log_s, r in cases + [(16, 11, 4), (17, 10, 7), (17, 16, 1)]:
        n = 1 << log_n
        table = _u64(reference.table(n, 3))
        grid = n // 1024
        for source in _sources(rng, n)[:2]:
            for inverse in (0, 1):
                a = _u64(_field(rng, n))
                shared, global_ = _trace(harness, (grid,), (512,),
                                         (a, *_chunks(a, source), table, log_n, log_s, r, (log_n + 1) // 2, inverse),
                                         1024 * 8, 8 * 1024 * (r + 3))
                assert np.array_equal(shared, _shared_model(reference.column_phases(r, inverse), grid)), \
                    (log_n, log_s, r, inverse)
                expected = _global_model([[reference.column_index(log_s, r, block, x) for x in range(1024)]
                                          for block in range(grid)])
                assert np.array_equal(global_, expected), (log_n, log_s, r, inverse)
