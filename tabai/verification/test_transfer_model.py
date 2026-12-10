import random

import numpy as np
import pytest

import fake_cupy as cp
from tabai_gpu import transfer
from tabai_gpu.transfer import DeviceCopier

CHUNK = transfer._HOST_CHUNK_BYTES


def _array(device, data, dtype):
    with cp.cuda.Device(device):
        return cp.asarray(np.asarray(data, dtype=dtype))


def _same(array, data):
    return np.array_equal(array.get(), np.asarray(data))


def _counts(copier):
    return copier.peer_copies, copier.host_copies, copier.local_copies


def _route(force_host, peer, dst, src):
    if not src.nbytes:
        return None
    if force_host:
        return "host"
    if src.device.id == dst.device.id:
        return "local"
    return "peer" if peer else "host"


def _added(route):
    return tuple(int(route == name) for name in ("peer", "host", "local"))


def _gets():
    return sum(1 for e in cp.recorder.events if e.get("op") == "get")


def _cases(rng):
    sizes = [0, 1, 7, 1000, CHUNK // 8, CHUNK // 8 + 1, 3 * CHUNK // 8 + 5]
    for size in sizes:
        for dtype in (np.uint32, np.uint64):
            for src_device, dst_device in ((0, 0), (0, 1), (1, 0)):
                data = rng.integers(0, np.iinfo(dtype).max, size, dtype=dtype, endpoint=True)
                yield src_device, dst_device, data, dtype


def test_init_matches_model():
    for mode in ("auto", "host", "peer", "invalid"):
        copier = DeviceCopier(mode)
        assert copier._force_host == (mode == "host") and _counts(copier) == (0, 0, 0)
    assert DeviceCopier()._force_host is False


def test_copy_matches_model():
    rng = np.random.default_rng(0)
    for peer in (False, True):
        for mode in ("auto", "host"):
            cp.reset(device_count=2, peer_access=peer)
            copier = DeviceCopier(mode)
            for src_device, dst_device, data, dtype in _cases(rng):
                src = _array(src_device, data, dtype)
                dst = _array(dst_device, np.zeros(len(data)), dtype)
                before = _counts(copier)
                copier.copy(dst, src, cp.cuda.Stream(device=dst_device))
                assert _same(dst, data)
                route = _route(mode == "host", peer, dst, src)
                added = tuple(b - a for a, b in zip(before, _counts(copier)))
                assert added == _added(route), (route, len(data))
            for dst, src in ((_array(0, [0, 0], np.uint32), _array(0, [1], np.uint64)),
                             (_array(0, [0, 0], np.uint32), _array(1, [1, 2, 3], np.uint32)),
                             (_array(1, [0], np.uint64), _array(0, [1, 2], np.uint32))):
                before = dst.get().tolist(), _counts(copier)
                with pytest.raises(ValueError):
                    copier.copy(dst, src, cp.cuda.Stream(device=dst.device.id))
                assert (dst.get().tolist(), _counts(copier)) == before


def test_copy_direct_matches_model():
    rng = np.random.default_rng(1)
    for peer in (False, True):
        cp.reset(device_count=2, peer_access=peer)
        copier = DeviceCopier()
        for src_device, dst_device, data, dtype in _cases(rng):
            if not len(data):
                continue
            src = _array(src_device, data, dtype)
            dst = _array(dst_device, np.zeros(len(data)), dtype)
            before = _counts(copier)
            done = copier._copy_direct(dst, src, cp.cuda.Stream(device=dst_device))
            route = _route(False, peer, dst, src)
            assert done == (route != "host")
            assert _same(dst, data if done else np.zeros(len(data)))
            added = tuple(b - a for a, b in zip(before, _counts(copier)))
            assert added == (_added(route) if done else (0, 0, 0))


def test_copy_staged_matches_model():
    rng = np.random.default_rng(2)
    for peer in (False, True):
        cp.reset(device_count=2, peer_access=peer)
        copier = DeviceCopier()
        for src_device, dst_device, data, dtype in _cases(rng):
            if not len(data):
                continue
            src = _array(src_device, data, dtype)
            dst = _array(dst_device, np.zeros(len(data)), dtype)
            before, gets = _counts(copier), _gets()
            copier._copy_staged(dst, src, cp.cuda.Stream(device=dst_device))
            assert _same(dst, data)
            assert tuple(b - a for a, b in zip(before, _counts(copier))) == _added("host")
            chunks = -(-src.nbytes // CHUNK) if src.nbytes > CHUNK else 1
            assert _gets() - gets - 1 == chunks
            dst = _array(dst_device, np.zeros(len(data)), dtype)
            host = copier._staging_buffer((src_device, dst_device, src.dtype.str), src)
            gets = _gets()
            if src.nbytes > CHUNK:
                copier._copy_chunks(dst, src, host, cp.cuda.Stream(device=dst_device))
                assert _same(dst, data) and _gets() - gets - 1 == chunks


def test_staging_buffer_matches_model():
    rng = random.Random(3)
    cp.reset(device_count=2)
    copier = DeviceCopier("host")
    capacity = {}
    for _ in range(200):
        key_src, key_dst = rng.randrange(2), rng.randrange(2)
        dtype = rng.choice((np.uint32, np.uint64))
        size = rng.choice((1, 5, 100, 4096, rng.randrange(1, 10000)))
        src = _array(key_src, [0] * size, dtype)
        key = (key_src, key_dst, src.dtype.str)
        old = copier._host_buffers.get(key)
        host = copier._staging_buffer(key, src)
        assert host.shape == src.shape and host.dtype == src.dtype
        grown = key not in capacity or capacity[key] < src.nbytes
        capacity[key] = src.nbytes if grown else capacity[key]
        assert copier._host_buffers[key].nbytes == capacity[key]
        assert np.shares_memory(host, copier._host_buffers[key])
        assert grown or copier._host_buffers[key] is old


def test_synchronize_and_close_match_model():
    cp.reset(device_count=2)
    copier = DeviceCopier("host")
    for src_device in (1, 0, 1):
        src = _array(src_device, list(range(CHUNK // 8 + 1)), np.uint64)
        dst = _array(1 - src_device, [0] * (CHUNK // 8 + 1), np.uint64)
        copier.copy(dst, src, cp.cuda.Stream(device=1 - src_device))
    streams = [copier._download_streams[d].label for d in (1, 0)]
    copier.synchronize()
    assert [e["s"] for e in cp.recorder.events[-2:]] == streams
    assert all(e["k"] == "sync" for e in cp.recorder.events[-2:])
    copier.close()
    assert (copier._host_buffers, copier._host_uploads, copier._download_streams) == ({}, {}, {})
    events = len(cp.recorder.events)
    copier.synchronize()
    assert len(cp.recorder.events) == events
