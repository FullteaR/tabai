import random

import cupy as cp
import numpy as np
import pytest

from tabai_gpu.columns import Offset, offset_args
from tabai_gpu.core import GPUBigInt
from tabai_gpu.runtime import BLOCK
from tabai_gpu.utils import gpu_to_int, int_to_gpu


@pytest.fixture
def engine():
    return GPUBigInt()


def _array(limbs):
    return cp.asarray(np.array(limbs, dtype=np.uint32))


def _padded(x, n):
    return _array(list(np.frombuffer(x.to_bytes(4 * n, "little"), dtype=np.uint32)))


def _canonical(x):
    return int_to_gpu(x).get().tolist()


def _last_nonzero(x):
    return (x.bit_length() + 31) // 32 - 1


def _offset_value(offset, operand, n):
    addend, length, shift, minus_at = offset_args(offset, operand, n)
    return (gpu_to_int(addend[:length]) << 32 * shift) + (1 << 32 * n) - (1 << 32 * minus_at)


def _assert_product(result, a, b, n, offset):
    assert len(result) == n
    expected = (gpu_to_int(a) * gpu_to_int(b) + _offset_value(offset, a, n)) % (1 << 32 * n)
    assert gpu_to_int(result) == expected, (len(a), len(b), n)


def _operands(rng, sizes):
    values = []
    for n in sizes:
        values += [rng.getrandbits(32 * n) | 1 << (32 * n - 1), 2**(32 * n) - 1]
    return values + [0, 1]


def _offsets(rng, n, la):
    addend = _array([rng.getrandbits(32) for _ in range(rng.randrange(1, 40))])
    return [None, Offset(addend), Offset(addend, shift=rng.randrange(0, n)),
            Offset(addend, shift=rng.randrange(0, n), minus_at=rng.randrange(0, n + 1)),
            Offset(_array([0xFFFFFFFF] * la), minus_at=rng.randrange(0, n + 1))]


def _widths(rng, la, lb):
    return sorted({1, la + lb, la + lb + 3, max(1, (la + lb) // 2), rng.randrange(1, la + lb + 2)})


def _check_multiplication(rng, mul, sizes):
    for x in _operands(rng, sizes):
        for y in _operands(rng, sizes[::2]):
            a, b = int_to_gpu(x), int_to_gpu(y)
            for n in _widths(rng, len(a), len(b)):
                for offset in _offsets(rng, n, len(a)):
                    _assert_product(mul(a, b, n, offset), a, b, n, offset)


def test_multiplier_matches_model(engine):
    rng = random.Random(0)
    multiplier = engine.multiplier
    _check_multiplication(rng, multiplier.mul, [1, 2, 7, 300, 1300, 2000])
    for x in _operands(rng, [1, 40, 2000]):
        for y in _operands(rng, [1, 2000]):
            a, b = int_to_gpu(x), int_to_gpu(y)
            assert gpu_to_int(multiplier.mul(a, b)) == x * y
            assert len(multiplier.mul(a, b)) == len(a) + len(b)
            for extra in (0, 5):
                for n in _widths(rng, len(a) + extra, len(b)):
                    fixed = multiplier.by_fixed(b, len(a) + extra, n)
                    for offset in _offsets(rng, n, len(a)):
                        _assert_product(fixed(a, offset), a, b, n, offset)


def _cyclic_bound(width):
    return ((1 << 32) - 1) << (32 * (width - 1))


def _cyclic_offsets(rng, width):
    addend = _array([rng.choice((0xFFFFFFFF, rng.getrandbits(32))) for _ in range(rng.randrange(1, 2 * width + 1))])
    return [None, Offset(addend), Offset(addend, shift=rng.randrange(0, width)), Offset(_array([0xFFFFFFFF] * width)),
            Offset(_array([0xFFFFFFFF] * (2 * width)), shift=width - 1)]


def _cyclic_operands(rng, width):
    values = [0, 1, 2**(32 * width) - 1, 2**(32 * width) - 2, rng.getrandbits(32 * width)]
    return values + [rng.getrandbits(32 * rng.randrange(1, width + 1))]


def _check_cyclic(rng, mul_cyclic, by_fixed_cyclic, widths):
    checked = 0
    for width in widths:
        modulus = (1 << (32 * width)) - 1
        for x in _cyclic_operands(rng, width):
            for y in _cyclic_operands(rng, width):
                a = _padded(x, width) if rng.randrange(2) else int_to_gpu(x)
                b = int_to_gpu(y)
                fixed = by_fixed_cyclic(b, width)
                for offset in _cyclic_offsets(rng, width):
                    addend, length, shift, _ = offset_args(offset, a, width)
                    expected = (x * y + (gpu_to_int(addend[:length]) << (32 * shift))) % modulus
                    if expected >= _cyclic_bound(width):
                        continue
                    for result in (mul_cyclic(a, b, width, offset), fixed(a, offset)):
                        assert len(result) == width and gpu_to_int(result) == expected, (width, x == y)
                    checked += 1
                    if x == y:
                        result = mul_cyclic(a, a, width, offset)
                        assert len(result) == width and gpu_to_int(result) == expected, width
    assert checked > 0


def test_multiplier_cyclic_matches_model(engine):
    multiplier = engine.multiplier
    _check_cyclic(random.Random(8), multiplier.mul_cyclic, multiplier.by_fixed_cyclic, [1, 2, 64, 2048, 4096])


def test_ntt_multiplier_cyclic_matches_model(engine):
    ntt = engine.multiplier.ntt
    _check_cyclic(random.Random(9), ntt.mul_cyclic, ntt.by_fixed_cyclic, [1, 2, 4, 16, 512, 2048, 8192])


def test_schoolbook_matches_model(engine):
    _check_multiplication(random.Random(1), engine.multiplier.schoolbook.mul, [1, 2, 7, 300, 1300])


def test_ntt_multiplier_matches_model(engine):
    rng = random.Random(2)
    ntt = engine.multiplier.ntt
    _check_multiplication(rng, ntt.mul, [1, 2, 7, 300, 2000])
    for x in _operands(rng, [1, 300, 2000]):
        for y in _operands(rng, [1, 2000]):
            a, b = int_to_gpu(x), int_to_gpu(y)
            for extra in (0, 7):
                for n in _widths(rng, len(a) + extra, len(b)):
                    fixed = ntt.by_fixed(b, len(a) + extra, n)
                    for offset in _offsets(rng, n, len(a)):
                        _assert_product(fixed(a, offset), a, b, n, offset)


def test_adder_matches_model(engine):
    rng = random.Random(3)
    values = _operands(rng, [1, 2, 255, 256, 257, 3000])
    for x in values:
        for y in values:
            for pad in (0, 2):
                a, b = _padded(x, len(int_to_gpu(x)) + pad), int_to_gpu(y)
                n = max(len(a), len(b))
                total = engine.adder.add(a, b)
                assert len(total) == n + 1 and gpu_to_int(total) == x + y
                difference = engine.adder.sub(a, b)
                assert len(difference) == n and gpu_to_int(difference) == (x - y) % (1 << 32 * n)
                assert engine.chain.borrowed() == (x < y)


def test_chain_trim_matches_model(engine):
    rng = random.Random(4)
    cases = []
    for n in (1, 2, BLOCK - 1, BLOCK, BLOCK + 1, 3 * BLOCK, 5000):
        x = rng.getrandbits(32 * n) | 1 << (32 * n - 1)
        for y in (x, x - 1, x - (1 << 32 * rng.randrange(0, n)), x >> 32, rng.getrandbits(16), 0):
            cases.append((x, y))
    for x, y in cases:
        for launch in ("sub", "add", "mul"):
            a, b = int_to_gpu(x), int_to_gpu(y)
            if launch == "sub":
                result = engine.adder.sub(a, b)
            elif launch == "add":
                result = engine.adder.add(a, b)
            else:
                result = engine.multiplier.mul(a, b, len(a) + len(b) + 2)
            z = gpu_to_int(result)
            assert engine.chain.last_nonzero(result) == _last_nonzero(z), (launch, len(a), len(b))
            limbs, zero = engine.chain.trim(result)
            assert (limbs.get().tolist(), zero) == (_canonical(z), z == 0)


def test_last_nonzero_matches_model(engine):
    rng = random.Random(5)
    cases = [[0], [1], [0, 0, 0], [0] * 1000, [0] * 999 + [1], [1] + [0] * 999]
    for _ in range(200):
        n = rng.choice((rng.randrange(1, 10), rng.randrange(200, 3000)))
        limbs = [0] * n
        for _ in range(rng.randrange(0, 4)):
            limbs[rng.randrange(n)] = rng.getrandbits(32) | 1
        cases.append(limbs)
    for limbs in cases:
        x = gpu_to_int(_array(limbs))
        assert engine.trimmer.last_nonzero(_array(limbs)) == _last_nonzero(x)


def test_compare_matches_model(engine):
    rng = random.Random(6)
    values = _operands(rng, [1, 2, 300, 3000])
    values += [values[2] ^ 1, values[2] ^ (1 << 32 * 150)]
    for x in values:
        for y in values:
            for pad_x, pad_y in ((0, 0), (3, 0), (0, 1)):
                a = _padded(x, len(int_to_gpu(x)) + pad_x)
                b = _padded(y, len(int_to_gpu(y)) + pad_y)
                assert engine.comparator.compare(a, b) == (x > y) - (x < y)


def test_column_reducer_matches_model(engine):
    rng = random.Random(7)
    for n_cols in (1, 2, 3, 64, 1000, 5000):
        for fill in ("max", "random", "sparse"):
            if fill == "max":
                c = [2**64 - 1] * (n_cols + 2)
            elif fill == "random":
                c = [rng.getrandbits(64) for _ in range(n_cols + 2)]
            else:
                c = [rng.choice((0, 0, 2**64 - 1, rng.getrandbits(64))) for _ in range(n_cols + 2)]
            columns = cp.asarray(np.array(c, dtype=np.uint64))
            total = sum(x << (16 * i) for i, x in enumerate(c[:n_cols]))
            for n in sorted({1, n_cols // 2 + 3, n_cols // 2 + 1, rng.randrange(1, n_cols // 2 + 6)}):
                for offset in _offsets(rng, n, 4):
                    result = engine.reducer.reduce(columns, n_cols, n, offset)
                    assert len(result) == n
                    expected = (total + _offset_value(offset, columns, n)) % (1 << 32 * n)
                    assert gpu_to_int(result) == expected, (n_cols, fill, n)
                    limbs, zero = engine.chain.trim(result)
                    assert gpu_to_int(limbs) == expected % (1 << 32 * n)


def test_cyclic_reducer_matches_model(engine):
    rng = random.Random(10)
    for width in (1, 2, 4, 32, 512, 4096):
        n_cols = 2 * width
        modulus = (1 << (32 * width)) - 1
        for fill in ("max", "random", "sparse", "ones", "zero"):
            if fill == "max":
                c = [2**64 - 1] * n_cols
            elif fill == "random":
                c = [rng.getrandbits(64) for _ in range(n_cols)]
            elif fill == "sparse":
                c = [rng.choice((0, 0, 2**64 - 1, rng.getrandbits(64))) for _ in range(n_cols)]
            elif fill == "ones":
                c = [0xFFFF] * n_cols
            else:
                c = [0] * n_cols
            columns = cp.asarray(np.array(c, dtype=np.uint64))
            total = sum(x << (16 * i) for i, x in enumerate(c))
            for offset in _cyclic_offsets(rng, width):
                addend, length, shift, _ = offset_args(offset, columns, width)
                expected = (total + (gpu_to_int(addend[:length]) << (32 * shift))) % modulus
                if expected >= _cyclic_bound(width):
                    continue
                result = engine.reducer.reduce_cyclic(columns, n_cols, offset)
                assert len(result) == width and gpu_to_int(result) == expected, (width, fill)
                limbs, zero = engine.chain.trim(result)
                assert gpu_to_int(limbs) == expected and zero == (expected == 0)
