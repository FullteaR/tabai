import random

import cupy as cp
import numpy as np

from tabai_gpu import columns, goldilocks

P = goldilocks.P
EPS = 2**32 - 1

_goldilocks_harness = cp.RawKernel(goldilocks.PREAMBLE + r'''
extern "C" __global__
void goldilocks_harness(const unsigned long long* a, const unsigned long long* b,
                        unsigned long long* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[4 * i] = gl_reduce128(a[i], b[i]);
        out[4 * i + 1] = gl_mulmod(a[i], b[i]);
        out[4 * i + 2] = gl_addmod(a[i], b[i]);
        out[4 * i + 3] = gl_submod(a[i], b[i]);
    }
}
''', 'goldilocks_harness')

_limb_sums_harness = cp.RawKernel(columns._columns_to_limbs_kernel.code + r'''
extern "C" __global__
void limb_sums_harness(const unsigned long long* c, int n_cols,
                       const unsigned int* addend, int len_addend, int shift, int minus_at,
                       unsigned long long* sums, unsigned long long* offsets, int n_limbs,
                       unsigned long long* cols, int first_col, int n_probes,
                       const unsigned long long* u, const unsigned long long* u_below,
                       unsigned long long* joined, int n_joins)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_limbs) {
        sums[j] = limb_sum(c, n_cols, j);
        offsets[j] = offset_limb(addend, len_addend, shift, minus_at, j);
    }
    if (j < n_probes) cols[j] = col(c, n_cols, first_col + j);
    if (j < n_joins) joined[j] = join_limb_sums(u[j], u_below[j]);
}
''', 'limb_sums_harness')


def _u64(values):
    return cp.asarray(np.array(values, dtype=np.uint64))


def _launch(kernel, n, *args):
    threads = 256
    kernel(((n + threads - 1) // threads,), (threads,), args)


def _edges():
    return [0, 1, 2, EPS, 2**32, 2**32 + 1, 2**63, P - 2, P - 1, P, P + 1, 2**64 - 2**32, 2**64 - 2, 2**64 - 1,
            EPS << 32, (EPS << 32) - 1, EPS * EPS]


def test_goldilocks_matches_model():
    # Not a Python transcription of the device code: Lean proves that transcription
    # equals these residues, so matching them matches it.
    rng = random.Random(0)
    values = _edges() + [rng.getrandbits(64) for _ in range(2000)]
    pairs = [(a, b) for a in _edges() for b in _edges()] + [(rng.choice(values), rng.choice(values)) for _ in range(200_000)]
    a, b = _u64([x for x, _ in pairs]), _u64([y for _, y in pairs])
    out = cp.empty(4 * len(pairs), dtype=cp.uint64)
    _launch(_goldilocks_harness, len(pairs), a, b, out, np.int32(len(pairs)))
    results = out.get().tolist()
    for i, (x, y) in enumerate(pairs):
        reduced, product, total, difference = results[4 * i:4 * i + 4]
        assert reduced == ((x << 64) | y) % P, (x, y)
        assert product == x * y % P, (x, y)
        if x < P and y < P:
            assert total == (x + y) % P, (x, y)
            assert difference == (x - y) % P, (x, y)


def _check_limb_sums(c, n_cols, addend, len_addend, shift, minus_at, n_limbs, joins):
    first_col = -3
    n_probes = n_cols + 6
    sums = cp.empty(n_limbs, dtype=cp.uint64)
    offsets = cp.empty(n_limbs, dtype=cp.uint64)
    cols = cp.empty(n_probes, dtype=cp.uint64)
    joined = cp.empty(max(1, len(joins)), dtype=cp.uint64)
    u = _u64([x for x, _ in joins] or [0])
    u_below = _u64([y for _, y in joins] or [0])
    _launch(_limb_sums_harness, max(n_limbs, n_probes, len(joins)),
            _u64(c), np.int32(n_cols), cp.asarray(np.array(addend or [0], dtype=np.uint32)), np.int32(len_addend),
            np.int32(shift), np.int32(minus_at), sums, offsets, np.int32(n_limbs),
            cols, np.int32(first_col), np.int32(n_probes), u, u_below, joined, np.int32(len(joins)))
    for k, value in enumerate(cols.get().tolist()):
        i = first_col + k
        assert value == (c[i] if 0 <= i < n_cols else 0)
    sums = sums.get().tolist()
    assert all(s < 5 * 2**32 for s in sums)
    if n_limbs >= n_cols // 2 + 2:
        assert sum(s << (32 * j) for j, s in enumerate(sums)) == sum(x << (16 * i) for i, x in enumerate(c[:n_cols]))
    offsets = offsets.get().tolist()
    assert all(o < 2 * 2**32 for o in offsets)
    expected = ((sum(d << (32 * i) for i, d in enumerate(addend[:len_addend])) << (32 * shift))
                + (1 << (32 * n_limbs)) - (1 << (32 * minus_at))) % (1 << (32 * n_limbs))
    assert sum(o << (32 * j) for j, o in enumerate(offsets)) % (1 << (32 * n_limbs)) == expected
    for (x, y), value in zip(joins, joined.get().tolist()):
        assert value == (x & EPS) + (y >> 32)


def test_limb_sums_match_model():
    rng = random.Random(1)
    joins = [(x, y) for x in _edges() for y in _edges()] + [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(1000)]
    for n_cols in (1, 2, 3, 4, 5, 8, 33, 1000):
        for fill in ("max", "random", "sparse"):
            if fill == "max":
                c = [2**64 - 1] * (n_cols + 3)
            elif fill == "random":
                c = [rng.getrandbits(64) for _ in range(n_cols + 3)]
            else:
                c = [rng.choice((0, 0, 2**64 - 1, rng.getrandbits(64))) for _ in range(n_cols + 3)]
            n_limbs = n_cols // 2 + 2 + rng.randrange(0, 3)
            len_addend = rng.randrange(0, 6)
            addend = [rng.choice((2**32 - 1, rng.getrandbits(32))) for _ in range(len_addend + rng.randrange(0, 2))]
            shift = rng.randrange(0, n_limbs + 1)
            minus_at = rng.choice((n_limbs, 0, rng.randrange(0, n_limbs + 1)))
            _check_limb_sums(c, n_cols, addend, len_addend, shift, minus_at, n_limbs, joins)


_wrapped_sums_harness = cp.RawKernel(columns._cyclic_columns_to_limbs_kernel.code + r'''
extern "C" __global__
void wrapped_sums_harness(const unsigned long long* c, int n_cols,
                          const unsigned int* addend, int len_addend, int shift,
                          unsigned long long* sums, unsigned long long* offsets)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int width = n_cols / 2;
    if (j < width) {
        sums[j] = wrapped_limb_sum(c, n_cols, j);
        offsets[j] = wrapped_offset_limb(addend, len_addend, shift, width, j);
    }
}
''', 'wrapped_sums_harness')


def test_wrapped_sums_match_model():
    rng = random.Random(2)
    for width in (1, 2, 4, 8, 64, 1024):
        n_cols = 2 * width
        modulus = (1 << (32 * width)) - 1
        for fill in ("max", "random", "sparse"):
            if fill == "max":
                c = [2**64 - 1] * n_cols
            elif fill == "random":
                c = [rng.getrandbits(64) for _ in range(n_cols)]
            else:
                c = [rng.choice((0, 0, 2**64 - 1, rng.getrandbits(64))) for _ in range(n_cols)]
            for len_addend in sorted({0, 1, width, 2 * width, rng.randrange(0, 2 * width + 1)}):
                addend = [rng.choice((2**32 - 1, rng.getrandbits(32))) for _ in range(len_addend + rng.randrange(0, 2))]
                for shift in sorted({0, width - 1, rng.randrange(0, width)}):
                    sums = cp.empty(width, dtype=cp.uint64)
                    offsets = cp.empty(width, dtype=cp.uint64)
                    _launch(_wrapped_sums_harness, width, _u64(c), np.int32(n_cols),
                            cp.asarray(np.array(addend or [0], dtype=np.uint32)), np.int32(len_addend),
                            np.int32(shift), sums, offsets)
                    sums = sums.get().tolist()
                    assert all(s < 5 * 2**32 for s in sums)
                    assert (sum(s << (32 * j) for j, s in enumerate(sums)) % modulus
                            == sum(x << (16 * i) for i, x in enumerate(c)) % modulus), (width, fill)
                    offsets = offsets.get().tolist()
                    assert all(o < 2 * 2**32 for o in offsets)
                    expected = (sum(d << (32 * i) for i, d in enumerate(addend[:len_addend])) << (32 * shift)) % modulus
                    assert sum(o << (32 * j) for j, o in enumerate(offsets)) % modulus == expected, (width, shift)
