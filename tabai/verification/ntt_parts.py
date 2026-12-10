import importlib
import pathlib
import sys

import numpy as np

from tabai_gpu import ntt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
import ntt_reference as reference  # noqa: E402

P = reference.P


def values(array):
    return [int(v) for v in array.get().tolist()]


def _write(array, data):
    array._np[:len(data)] = np.array(data, dtype=np.uint64)


def _loaded(a, chunks, n_chunks, n):
    if n_chunks < 0:
        return values(a)[:n]
    halves = [int(v) for v in chunks._np.view(np.uint16)[:min(n_chunks, n)]]
    return halves + [0] * (n - len(halves))


def _root_of(table, n):
    root = int(table._np[1 if n <= 1024 else 513])
    assert values(table) == reference.table(n, root)
    return root


def fill_powers(grid, block, args, shared_mem=0):
    w, base, m = args
    assert grid[0] * block[0] >= m
    _write(w, reference.powers(int(base), int(m)))


def ntt_columns(grid, block, args, shared_mem=0):
    a, chunks, n_chunks, tw, log_n, log_s, r, split, inverse = args
    n = 1 << int(log_n)
    assert len(a) >= n and grid == (n // 1024,) and block == (512,) and shared_mem == 1024 * 8
    assert int(split) == (int(log_n) + 1) // 2 and 10 <= int(log_s) and 1 <= int(r) <= 10
    root = _root_of(tw, n)
    x = _loaded(a, chunks, int(n_chunks), n)
    _write(a, reference.columns(x, n, root, int(log_s), int(r), bool(int(inverse))))


def ntt_tile(grid, block, args, shared_mem=0):
    a, chunks, n_chunks, tw, tw_inverse, size, mode, b, scale = args
    size, mode = int(size), int(mode)
    n = grid[0] * size
    assert len(a) >= n and size == min(n, 1024) and block == (max(1, size // 2),)
    assert shared_mem == size * 8
    root, root_inverse = _root_of(tw, n), _root_of(tw_inverse, n)
    step = n // size
    x = _loaded(a, chunks, int(n_chunks), n)
    factor = values(b)[:n] if mode == 1 else None
    _write(a, reference.tile(x, size, pow(root, step, P), pow(root_inverse, step, P), mode, factor, int(scale)))


def pointwise_scale(grid, block, args, shared_mem=0):
    a, b, scale, n = args
    assert grid[0] * block[0] >= int(n)
    _write(a, reference.pointwise(values(a)[:int(n)], values(b)[:int(n)], int(scale)))


def shard_twiddles(grid, block, args, shared_mem=0):
    w, base, offset, n = args
    assert grid[0] * block[0] >= int(n)
    _write(w, reference.shard_twiddles(int(base), int(offset), int(n)))


def shard_stage(grid, block, args, shared_mem=0):
    a, partner, w, n, upper, inverse = args
    n = int(n)
    assert grid[0] * block[0] >= n
    triples = zip(values(a)[:n], values(partner)[:n], values(w)[:n])
    _write(a, [reference.shard_stage(bool(int(inverse)), bool(int(upper)), *t) for t in triples])


def gather_inverse(grid, block, args, shared_mem=0):
    lower, upper, w, coefficients, half, n_conv = args
    half, n_conv = int(half), int(n_conv)
    assert grid[0] * block[0] >= half and half < n_conv <= 2 * half
    out = values(coefficients)
    for i, triple in enumerate(zip(values(lower)[:half], values(upper)[:half], values(w)[:half])):
        out[i], high = reference.gather_inverse(*triple)
        if i + half < n_conv:
            out[i + half] = high
    _write(coefficients, out)


def use_shard_specs(monkeypatch):
    multi_gpu = importlib.import_module("tabai_gpu.multi_gpu")
    monkeypatch.setattr(multi_gpu, "_twiddles_kernel", shard_twiddles)
    monkeypatch.setattr(multi_gpu, "_cross_stage_kernel", shard_stage)
    monkeypatch.setattr(multi_gpu, "_gather_inverse_kernel", gather_inverse)


def use_kernel_specs(monkeypatch):
    monkeypatch.setattr(ntt, "_fill_powers_kernel", fill_powers)
    monkeypatch.setattr(ntt, "_ntt_columns_kernel", ntt_columns)
    monkeypatch.setattr(ntt, "_ntt_tile_kernel", ntt_tile)
    monkeypatch.setattr(ntt, "_pointwise_scale_kernel", pointwise_scale)


class SpecNTT:
    def forward(self, a, n, source=None):
        x = reference.load(values(a), None if source is None else values(source), n)
        _write(a, reference.forward(x, n, ntt.root_of_unity(n)))

    def multiply(self, a, b, scale, n, source=None):
        x = reference.load(values(a), None if source is None else values(source), n)
        factor = None if b is None else values(b)[:n]
        _write(a, reference.multiply(x, n, ntt.root_of_unity(n), ntt.root_of_unity(n, inverse=True), factor, scale))
