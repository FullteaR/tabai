import random

import cupy as cp
import numpy as np

from lean_model import parse_list
from ntt_parts import P, reference, use_kernel_specs, values
from tabai_gpu import goldilocks, ntt
from tabai_gpu.runtime import BLOCK
from tabai_gpu.ntt import NTT


def test_chunks_matches_model(model):
    a = cp.empty(8, dtype=cp.uint64)
    assert NTT._chunks(a, None)[0] is a
    assert NTT._chunks(a, None)[1] == int(model("chunks", None))
    for dtype in (cp.uint16, cp.uint32):
        for n in range(0, 50):
            source = cp.empty(n, dtype=dtype)
            chunks = NTT._chunks(a, source)
            assert chunks[0] is source
            assert chunks[1] == int(model("chunks", source.nbytes))


def test_column_passes_matches_model(model):
    for k in range(32):
        passes = ",".join(f"{s}:{r}" for s, r in NTT._column_passes(1 << k)) or "-"
        assert passes == model("column_passes", 1 << k), k


def _field(rng, n):
    return [rng.choice((0, 1, P - 1, rng.randrange(P))) for _ in range(n)]


def _limbs(rng, n):
    return [rng.choice((0, 0xFFFF, 0xFFFFFFFF, rng.getrandbits(32))) for _ in range(n)]


def _u64(data):
    return cp.asarray(np.array(data, dtype=np.uint64))


def _u32(data):
    return cp.asarray(np.array(data, dtype=np.uint32))


def _phases(phases):
    return ";".join("|".join(",".join(map(str, ix)) or "-" for ix in phase) for phase in phases)


def test_reference_matches_lean_model(model):
    rng = random.Random(0)
    for n in [1, 2, 4, 8, 64, 1024, 4096]:
        for root in (goldilocks.root_of_unity(n), rng.randrange(P)):
            assert reference.table(n, root) == parse_list(model("ntt_table", n, root))
    for r in range(0, 11):
        for row in {0, 1, (1 << r) - 1, rng.randrange(1 << r)}:
            assert reference.bitrev(r, row) == int(model("ntt_bitrev", r, row))
    for n in (1, 4, 16):
        a, source = _field(rng, n), _limbs(rng, rng.randrange(0, n // 2 + 1))
        assert reference.load(a, None, n) == parse_list(model("ntt_load", a, None, n))
        assert reference.load(a, source, n) == parse_list(model("ntt_load", a, source, n))
    for n in (1, 2, 4, 16, 128):
        root, inverse = goldilocks.root_of_unity(n), goldilocks.root_of_unity(n, inverse=True)
        x, b, scale = _field(rng, n), _field(rng, n), rng.randrange(P)
        assert reference.forward(x, n, root) == parse_list(model("ntt_forward", n, root, x))
        for factor in (b, None):
            expected = parse_list(model("ntt_multiply", n, root, inverse, factor, scale, x))
            assert reference.multiply(x, n, root, inverse, factor, scale) == expected
    for size, n in ((1, 4), (2, 8), (16, 64), (64, 128)):
        root, inverse = goldilocks.root_of_unity(size), goldilocks.root_of_unity(size, inverse=True)
        x, b, scale = _field(rng, n), _field(rng, n), rng.randrange(P)
        for mode in (0, 1, 2):
            expected = parse_list(model("ntt_tile", size, root, inverse, mode, b, scale, x))
            assert reference.tile(x, size, root, inverse, mode, b if mode == 1 else None, scale) == expected
    for n, log_s, r in ((16, 1, 2), (64, 2, 3), (64, 0, 6), (2048, 10, 1)):
        root, x = goldilocks.root_of_unity(n), _field(rng, n)
        for inverse in (0, 1):
            expected = parse_list(model("ntt_columns", n, root, log_s, r, inverse, x))
            assert reference.columns(x, n, root, log_s, r, inverse) == expected
    for _ in range(300):
        a, partner, w = (rng.choice((0, 1, P - 1, rng.randrange(P))) for _ in range(3))
        for inverse in (0, 1):
            for upper in (0, 1):
                expected = int(model("shard_stage", inverse, upper, a, partner, w))
                assert reference.shard_stage(inverse, upper, a, partner, w) == expected
        assert reference.gather_inverse(a, partner, w) == tuple(map(int, model("gather_inverse", a, partner, w).split()))
    for _ in range(60):
        x = [rng.choice((0, 65535, rng.randrange(1 << 16))) for _ in range(rng.randrange(1, 40))]
        y = [rng.choice((0, 65535, rng.randrange(1 << 16))) for _ in range(rng.randrange(1, 40))]
        assert reference.convolve(x, y) == parse_list(model("poly_mul", x, y))
    for s in range(11):
        for mode in (0, 1, 2):
            assert _phases(reference.tile_phases(s, mode)) == model("tile_phases", s, mode), (s, mode)
    for r in range(1, 11):
        for inverse in (0, 1):
            assert _phases(reference.column_phases(r, inverse)) == model("column_phases", r, inverse), (r, inverse)
    for _ in range(300):
        r = rng.randrange(1, 11)
        log_s = rng.randrange(10, 31 - r + 1)
        block, x = rng.randrange(1 << (31 - 10)), rng.randrange(1024)
        assert reference.column_index(log_s, r, block, x) == int(model("column_index", log_s, r, block, x))
    for _ in range(200):
        r = rng.randrange(1, 11)
        args = (rng.randrange(P), rng.randrange(P), rng.randrange(1 << 12), rng.randrange(1 << r), r, rng.randrange(0, 8))
        root, v, column, row, r, shift = args
        assert reference.twist(v, root, column, row, r, shift) == int(model("ntt_twist", *args))


def test_build_table_matches_model(monkeypatch, model):
    use_kernel_specs(monkeypatch)
    rng = random.Random(1)
    for k in list(range(0, 21)) + [31]:
        n = 1 << k
        root = rng.randrange(P)
        if k <= 20:
            assert values(NTT._build_table(n, root)) == reference.table(n, root)
        table, inverse = NTT()._get_tables(n)
        roots = int(model("root_of_unity", n, 0)), int(model("root_of_unity", n, 1))
        assert values(table) == reference.table(n, roots[0]) and values(inverse) == reference.table(n, roots[1])


class _Launches:
    def __init__(self, monkeypatch, *names):
        self.calls = []
        for name in names:
            monkeypatch.setattr(ntt, name, self._kernel(name))

    def _kernel(self, name):
        def call(grid, block, args, shared_mem=0):
            self.calls.append((name, grid, block, args, shared_mem))
        return call


def _same(actual, expected):
    assert len(actual) == len(expected)
    for (name, grid, block, args, shared), (name_, grid_, block_, args_, shared_) in zip(actual, expected):
        assert (name, grid, block, shared) == (name_, grid_, block_, shared_)
        assert len(args) == len(args_)
        for arg, arg_ in zip(args, args_):
            assert arg is arg_ if isinstance(arg_, cp.ndarray) else (not isinstance(arg, cp.ndarray) and arg == arg_)


def _passes(model, n):
    text = model("column_passes", n)
    return [] if text == "-" else [tuple(map(int, p.split(":"))) for p in text.split(",")]


def test_run_launches_match_plan(monkeypatch, model):
    a, b = cp.zeros(4, dtype=cp.uint64), cp.zeros(4, dtype=cp.uint64)
    for k in range(32):
        n = 1 << k
        passes = _passes(model, n)
        engine = NTT()
        table, inverse_table = engine._get_tables(n)
        size = min(n, 1024)
        for source in (None, cp.zeros(6, dtype=cp.uint32), cp.zeros(3, dtype=cp.uint16)):
            for mode in (0, 1, 2):
                launches = _Launches(monkeypatch, "_ntt_columns_kernel", "_ntt_tile_kernel")
                scale = 12345 + k
                engine._run(a, n, source, mode, b, scale)
                loaded = (a, -1) if source is None else (source, source.nbytes // 2)
                expected = []
                for i, (log_s, r) in enumerate(reversed(passes)):
                    expected.append(("_ntt_columns_kernel", (n // 1024,), (512,),
                                     (a, *(loaded if i == 0 else (a, -1)), table, k, log_s, r, (k + 1) // 2, 0),
                                     1024 * 8))
                expected.append(("_ntt_tile_kernel", (n // size,), (max(1, size // 2),),
                                 (a, *(loaded if not passes else (a, -1)), table, inverse_table, size, mode, b, scale),
                                 size * 8))
                if mode != 0:
                    for log_s, r in passes:
                        expected.append(("_ntt_columns_kernel", (n // 1024,), (512,),
                                         (a, a, -1, inverse_table, k, log_s, r, (k + 1) // 2, 1), 1024 * 8))
                _same(launches.calls, expected)


def test_methods_delegate_to_run(monkeypatch):
    calls = []
    monkeypatch.setattr(NTT, "_run", lambda self, *args: calls.append(args))
    a, b, source = cp.zeros(4, dtype=cp.uint64), cp.zeros(4, dtype=cp.uint64), cp.zeros(2, dtype=cp.uint32)
    engine = NTT()
    for s in (None, source):
        for n in (1, 1 << 20):
            calls.clear()
            engine.forward(a, n, s)
            engine.multiply(a, None, 7, n, s)
            engine.multiply(a, b, 9, n, s)
            expected = [(a, n, s, 0, a, 0), (a, n, s, 2, a, 7), (a, n, s, 1, b, 9)]
            assert len(calls) == 3
            for (a_, n_, s_, mode, b_, scale), (ea, en, es, emode, eb, escale) in zip(calls, expected):
                assert a_ is ea and n_ == en and s_ is es and mode == emode and b_ is eb and scale == escale


def test_kernel_wrappers_launch_kernels(monkeypatch):
    a, b, source = cp.zeros(4, dtype=cp.uint64), cp.zeros(4, dtype=cp.uint64), cp.zeros(6, dtype=cp.uint32)
    for k in (11, 20, 31):
        n = 1 << k
        for s in (None, source):
            for log_s, r, inverse in ((10, 1, 0), (10, 7, 1), (k - 1, 1, 0)):
                launches = _Launches(monkeypatch, "_ntt_columns_kernel")
                NTT._run_columns(a, s, n, b, log_s, r, inverse)
                chunks = (a, -1) if s is None else (s, s.nbytes // 2)
                _same(launches.calls, [("_ntt_columns_kernel", (n // 1024,), (512,),
                                        (a, *chunks, b, k, log_s, r, (k + 1) // 2, inverse), 1024 * 8)])
    for n in (1, 255, 256, 257, 1 << 31):
        launches = _Launches(monkeypatch, "_pointwise_scale_kernel")
        NTT.pointwise_scale(a, b, 5, n)
        _same(launches.calls, [("_pointwise_scale_kernel", (-(-n // BLOCK),), (BLOCK,), (a, b, 5, n), 0)])
