import cupy as cp
import numpy as np
import pytest

from tabai_gpu import transfer
from tabai_gpu.transfer import DeviceCopier

CHUNK = transfer._HOST_CHUNK_BYTES


def _array(device, data, dtype):
    with cp.cuda.Device(device):
        array = cp.asarray(np.asarray(data, dtype=dtype))
        cp.cuda.get_current_stream().synchronize()
        return array


def _counts(copier):
    return copier.peer_copies, copier.host_copies, copier.local_copies


def _route(force_host, dst, src):
    if not src.nbytes:
        return None
    if force_host:
        return "host"
    if src.device.id == dst.device.id:
        return "local"
    return "peer" if cp.cuda.runtime.deviceCanAccessPeer(dst.device.id, src.device.id) else "host"


def _added(route):
    return tuple(int(route == name) for name in ("peer", "host", "local"))


def _pairs():
    count = cp.cuda.runtime.getDeviceCount()
    return [(0, 0)] + ([(0, 1), (1, 0)] if count > 1 else [])


def test_copy_matches_model():
    rng = np.random.default_rng(0)
    sizes = [0, 1, 7, 1000, CHUNK // 8, CHUNK // 8 + 1, 3 * CHUNK // 8 + 5]
    for mode in ("auto", "host"):
        copier = DeviceCopier(mode)
        try:
            for src_device, dst_device in _pairs():
                with cp.cuda.Device(dst_device):
                    stream = cp.cuda.Stream(non_blocking=True)
                for size in sizes:
                    for dtype in (np.uint32, np.uint64):
                        data = rng.integers(0, np.iinfo(dtype).max, size, dtype=dtype, endpoint=True)
                        src = _array(src_device, data, dtype)
                        dst = _array(dst_device, np.zeros(size), dtype)
                        before = _counts(copier)
                        with cp.cuda.Device(dst_device):
                            copier.copy(dst, src, stream)
                            stream.synchronize()
                        assert np.array_equal(dst.get(), data), (mode, src_device, dst_device, size)
                        added = tuple(b - a for a, b in zip(before, _counts(copier)))
                        assert added == _added(_route(mode == "host", dst, src)), (mode, size)
                for dst, src in ((_array(dst_device, [0, 0], np.uint32), _array(src_device, [1], np.uint64)),
                                 (_array(dst_device, [0, 0], np.uint32), _array(src_device, [1, 2, 3], np.uint32))):
                    before = _counts(copier)
                    with pytest.raises(ValueError):
                        copier.copy(dst, src, stream)
                    assert dst.get().tolist() == [0, 0] and _counts(copier) == before
            copier.synchronize()
        finally:
            copier.close()
