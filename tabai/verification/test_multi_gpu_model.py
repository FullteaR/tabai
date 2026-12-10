import random
import types

import numpy as np
import pytest

import fake_cupy as cp
from ntt_parts import P, reference, use_kernel_specs, use_shard_specs, values
from tabai_gpu import goldilocks, multiplication, transfer
from tabai_gpu.multi_gpu import _layout, _Rank, _ShardedConvolver, multi_gpu
from tabai_gpu.runtime import Scratch
from tabai_gpu.utils import int_to_gpu


def _python(la, lb, ranks):
    try:
        return " ".join(map(str, _layout(la, lb, ranks)))
    except ValueError:
        return "none"


def test_layout_matches_model(model):
    bound = -(-(1 << 63) // (2 * 65535**2))
    sizes = [0, 1, 2, 3, 100, 1000, 12345, bound - 1, bound, bound + 1]
    sizes += [2**k + d for k in (20, 28, 29, 30, 31) for d in (-1, 0, 1)]
    for la in sizes:
        for lb in sizes:
            for ranks in (0, 1, 2, 3, 4, 6, 8, 16, 1 << 20, 1 << 33):
                assert _python(la, lb, ranks) == model("layout", la, lb, ranks), (la, lb, ranks)


@pytest.fixture
def shard_specs(monkeypatch):
    use_kernel_specs(monkeypatch)
    use_shard_specs(monkeypatch)
    yield
    cp.reset()


def _field(rng, n):
    return [rng.choice((0, 1, P - 1, rng.randrange(P))) for _ in range(n)]


def _array(device, data, dtype=np.uint64):
    with cp.cuda.Device(device):
        return cp.asarray(np.array(data, dtype=dtype))


def _put(convolver, name, data, size):
    for i, rank in enumerate(convolver.ranks):
        with rank.active():
            rank.ensure(size)
            getattr(rank, name)[:size] = cp.asarray(np.array(data[i * size:(i + 1) * size], dtype=np.uint64))


def _concat(convolver, name, size):
    return [v for rank in convolver.ranks for v in values(getattr(rank, name))[:size]]


def _padded(chunks, n):
    return chunks + [0] * (n - len(chunks))


def test_rank_matches_model(shard_specs):
    cp.reset(device_count=2)
    rank = _Rank(1)
    assert (rank.device_id, rank.stream.device, rank.capacity, rank.tables) == (1, 1, 0, {})
    with rank.active():
        assert cp.cuda.runtime.getDevice() == 1 and cp.cuda.get_current_stream() is rank.stream
    assert cp.cuda.runtime.getDevice() == 0 and cp.cuda.get_current_stream() is not rank.stream
    capacity, buffers = 0, None
    for size in (4, 2, 8, 8, 1, 16):
        with rank.active():
            rank.ensure(size)
        grown = size > capacity
        capacity = max(capacity, size)
        current = (rank.a, rank.b, rank.exchange)
        assert rank.capacity == capacity
        assert all(len(x) == capacity and x.device.id == 1 for x in current)
        assert grown or all(x is y for x, y in zip(current, buffers))
        buffers = current
    for size, half, offset, inverse in ((4, 4, 0, False), (8, 16, 8, True), (4, 4, 0, False), (1, 2, 1, True)):
        with rank.active():
            table = rank.twiddles(size, half, offset, inverse)
            assert rank.twiddles(size, half, offset, inverse) is table
        assert table.device.id == 1
        assert values(table) == reference.shard_twiddles(goldilocks.root_of_unity(2 * half, inverse), offset, size)


def test_sharded_stages_match_model(shard_specs):
    rng = random.Random(1)
    for count in (1, 2, 4):
        for peer in (False, True):
            cp.reset(device_count=count, peer_access=peer)
            convolver = _ShardedConvolver(tuple(range(count)), min_bits=0)
            columns = Scratch()
            caller = cp.cuda.get_current_stream()
            for log_n in range(count.bit_length() - 1, 9):
                n = 1 << log_n
                size = n // count
                log_size = log_n - (count.bit_length() - 1)
                root, inverse_root = goldilocks.root_of_unity(n), goldilocks.root_of_unity(n, inverse=True)
                x = _field(rng, n)
                _put(convolver, "a", x, size)
                convolver._forward_cross_stages("a", n, size)
                assert _concat(convolver, "a", size) == reference.columns(x, n, root, log_size, log_n - log_size, 0)
                _put(convolver, "a", x, size)
                convolver._inverse_cross_stages("a", n, size)
                expected = reference.columns(x, n, inverse_root, log_size, log_n - log_size, 1)
                assert _concat(convolver, "a", size) == expected
                for d in range(log_size, log_n):
                    for inverse, w in ((0, root), (1, inverse_root)):
                        _put(convolver, "b", x, size)
                        convolver._cross_stage("b", size, 1 << d, bool(inverse))
                        assert _concat(convolver, "b", size) == reference.columns(x, n, w, d, 1, inverse)
                chunks = [rng.randrange(1 << 16) for _ in range(rng.randrange(1, n + 1))]
                source = _array(0, chunks, np.uint16)
                convolver._scatter(source, "a", size)
                assert _concat(convolver, "a", size) == _padded(chunks, n)
                for rank in convolver.ranks:
                    with rank.active():
                        target = rank.b[:size]
                        part = chunks[:rng.randrange(0, size + 1)]
                        convolver._load(rank, target, _array(0, part, np.uint16))
                        assert values(target) == _padded(part, size)
                convolver._distribute(source, "b", n, size)
                expected = reference.columns(_padded(chunks, n), n, root, log_size, log_n - log_size, 0)
                assert _concat(convolver, "b", size) == expected
                if count == 2 and len(chunks) <= size:
                    convolver._distribute_lower_half(source, "a", size)
                    assert _concat(convolver, "a", size) == reference.columns(_padded(chunks, n), n, root, log_n - 1, 1, 0)
                n_conv = rng.randrange(n // 2 + 1, n + 1)
                _put(convolver, "a", x, size)
                result = convolver._invert_any(columns, n_conv, n, size, caller)
                expected = reference.columns(x, n, inverse_root, log_size, log_n - log_size, 1)[:n_conv]
                assert values(result) == expected
                if count == 2:
                    _put(convolver, "a", x, size)
                    result = convolver._invert_two(columns, n_conv, n, size, caller)
                    assert values(result) == reference.columns(x, n, inverse_root, log_n - 1, 1, 1)[:n_conv]
            convolver.close()


def _operand(rng, limbs):
    return int_to_gpu(rng.getrandbits(32 * limbs) | 1 << (32 * limbs - 1))


def _chunks(array):
    return [int(v) for v in array.get().view(np.uint16).tolist()]


def test_convolve_matches_model(shard_specs):
    rng = random.Random(2)
    for count in (1, 2, 4):
        for peer, transfer in ((False, "auto"), (True, "auto"), (True, "host")):
            cp.reset(device_count=count, peer_access=peer)
            convolver = _ShardedConvolver(tuple(range(count)), min_bits=0, transfer=transfer)
            columns = Scratch()
            done = 0
            for la, lb in ((1, 1), (1, 5), (5, 1), (3, 64), (100, 37), (257, 3), (128, 128)):
                a, b = _operand(rng, la), _operand(rng, lb)
                assert values(convolver.convolve(a, b, columns)) == reference.convolve(_chunks(a), _chunks(b))
                assert values(convolver.convolve(a, a, columns)) == reference.convolve(_chunks(a), _chunks(a))
                done += 2
            assert convolver.multiplications == done
            a = _operand(rng, 3)
            with pytest.raises(ValueError):
                convolver.convolve(a, a, types.SimpleNamespace(device_id=count - 1 if count > 1 else 1))
            if count > 1:
                with pytest.raises(ValueError):
                    convolver.convolve(_array(1, [1], np.uint32), a, columns)
                with pytest.raises(ValueError):
                    convolver.convolve(a, _array(1, [1], np.uint32), columns)
                with cp.cuda.Device(1), pytest.raises(ValueError):
                    convolver.convolve(a, a, columns)
            assert convolver.multiplications == done
            convolver.close()


def test_lifecycle_matches_model(shard_specs):
    cp.reset(device_count=4)
    convolver = _ShardedConvolver((0, 1, 2, 3), min_bits=123, transfer="host")
    assert (convolver.devices, convolver.min_bits, convolver.multiplications) == ((0, 1, 2, 3), 123, 0)
    assert [rank.device_id for rank in convolver.ranks] == [0, 1, 2, 3] and convolver.copier._force_host
    convolver.copier.peer_copies, convolver.copier.host_copies, convolver.copier.local_copies = 5, 6, 7
    assert (convolver.peer_copies, convolver.host_copies, convolver.local_copies) == (5, 6, 7)
    big = transfer._HOST_CHUNK_BYTES // 8 + 1
    for source in (1, 3):
        with cp.cuda.Device(0):
            target = cp.zeros(big, dtype=cp.uint64)
        convolver.copier.copy(target, _array(source, np.arange(big)), convolver.ranks[0].stream)
    downloads = [convolver.copier._download_streams[d].label for d in (1, 3)]
    streams = [rank.stream.label for rank in convolver.ranks]
    start = len(cp.recorder.events)
    convolver.synchronize()
    synced = [e["s"] for e in cp.recorder.events[start:] if e["k"] == "sync"]
    assert synced == downloads + streams
    copier = convolver.copier
    start = len(cp.recorder.events)
    convolver.close()
    assert [e["s"] for e in cp.recorder.events[start:] if e["k"] == "sync"] == downloads + streams
    assert convolver.ranks == [] and copier._host_buffers == {} and copier._download_streams == {}


def test_multi_gpu_matches_model(shard_specs):
    cp.reset(device_count=4)
    for devices in ((0,), (0, 1), (0, 1, 2, 3), (0, 3)):
        with multi_gpu(devices, min_bits=5, transfer="host") as executor:
            assert multiplication._sharded_convolver.get() is executor
            assert (executor.devices, executor.min_bits, executor.copier._force_host) == (devices, 5, True)
        assert multiplication._sharded_convolver.get() is None and executor.ranks == []
    rejected = [dict(devices=()), dict(devices=(0, 1, 2)), dict(devices=(0, 0)), dict(devices=(0, 4)),
                dict(devices=(0, -1)), dict(devices=(0, 1), min_bits=-1), dict(devices=(0, 1), transfer="peer")]
    for kwargs in rejected:
        with pytest.raises(ValueError):
            with multi_gpu(**kwargs):
                pass
        assert multiplication._sharded_convolver.get() is None
    with cp.cuda.Device(1), pytest.raises(ValueError):
        with multi_gpu((0, 1)):
            pass
    with pytest.raises(RuntimeError):
        with multi_gpu((0, 1)) as executor:
            raise RuntimeError
    assert multiplication._sharded_convolver.get() is None and executor.ranks == []
