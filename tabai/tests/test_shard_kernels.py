import importlib
import random

import cupy as cp
import numpy as np

from tabai_gpu import goldilocks
from tabai_gpu.multi_gpu import _ShardedConvolver
from tabai_gpu.runtime import Scratch, launch
from tabai_gpu.utils import int_to_gpu

from . import ntt_reference as reference

P = reference.P
multi_gpu = importlib.import_module("tabai_gpu.multi_gpu")


def _u64(data):
    return cp.asarray(np.array(data, dtype=np.uint64))


def _values(array):
    return [int(v) for v in array.get().tolist()]


def _field(rng, n):
    return [rng.choice((0, 1, P - 1, rng.randrange(P))) for _ in range(n)]


def test_shard_twiddles_matches_model():
    rng = random.Random(0)
    bases = [0, 1, 2, P - 1, P, P + 1, 2**64 - 1, goldilocks.root_of_unity(1 << 20)]
    bases += [rng.getrandbits(64) for _ in range(10)]
    for base in bases:
        for offset in (0, 1, 255, 1 << 20, (1 << 40) + 3, 2**64 - 5000):
            for n in (1, 255, 256, 257, 4096):
                w = cp.zeros(n + 1, dtype=cp.uint64)
                launch(multi_gpu._twiddles_kernel, n, w, np.uint64(base), np.uint64(offset), n)
                assert _values(w) == reference.shard_twiddles(base, offset, n) + [0], (base, offset, n)


def test_shard_stage_matches_model():
    rng = random.Random(1)
    for n in (1, 2, 255, 256, 257, 10_000):
        a, partner, w = _field(rng, n), _field(rng, n), _field(rng, n)
        tail = _field(rng, 3)
        for upper in (0, 1):
            for inverse in (0, 1):
                out = _u64(a + tail)
                launch(multi_gpu._cross_stage_kernel, n, out, _u64(partner), _u64(w), n, upper, inverse)
                expected = [reference.shard_stage(inverse, upper, *t) for t in zip(a, partner, w)]
                assert _values(out) == expected + tail, (n, upper, inverse)


def test_gather_inverse_matches_model():
    rng = random.Random(2)
    for half in (1, 2, 255, 256, 257, 10_000):
        lower, upper, w = _field(rng, half), _field(rng, half), _field(rng, half)
        for n_conv in sorted({half + 1, 2 * half, rng.randrange(half + 1, 2 * half + 1)}):
            sentinel = rng.randrange(P)
            out = cp.full(2 * half + 2, sentinel, dtype=cp.uint64)
            launch(multi_gpu._gather_inverse_kernel, half, _u64(lower), _u64(upper), _u64(w), out, half, n_conv)
            pairs = [reference.gather_inverse(*t) for t in zip(lower, upper, w)]
            expected = [p[0] for p in pairs] + [p[1] for p in pairs][:n_conv - half]
            assert _values(out) == expected + [sentinel] * (2 * half + 2 - n_conv), (half, n_conv)


def _chunks(array):
    return [int(v) for v in array.get().view(np.uint16).tolist()]


def test_convolve_matches_model():
    rng = random.Random(3)
    for devices in ((0,), (0, 0), (0, 0, 0, 0)):
        for transfer in ("auto", "host"):
            with cp.cuda.Device(0):
                convolver = _ShardedConvolver(devices, min_bits=0, transfer=transfer)
                columns = Scratch()
                try:
                    for la, lb in ((1, 1), (1, 5), (5, 1), (3, 64), (100, 37), (257, 3), (128, 128), (600, 500)):
                        a = int_to_gpu(rng.getrandbits(32 * la) | 1 << (32 * la - 1))
                        b = int_to_gpu(rng.getrandbits(32 * lb) | 1 << (32 * lb - 1))
                        for x, y in ((a, b), (a, a)):
                            result = _values(convolver.convolve(x, y, columns))
                            assert result == reference.convolve(_chunks(x), _chunks(y)), (devices, transfer, la, lb)
                finally:
                    convolver.close()
