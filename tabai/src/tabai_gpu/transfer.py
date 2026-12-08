import cupy as cp
import numpy as np

# Not one transfer per copy: in chunks, the download from one card overlaps the upload
# to the other.
_HOST_CHUNK_BYTES = 2 * 1024 * 1024


class DeviceCopier:
    def __init__(self, transfer="auto"):
        self._force_host = transfer == "host"
        self.peer_copies = 0
        self.host_copies = 0
        self.local_copies = 0
        self._peer_access = {}
        self._host_buffers = {}
        self._host_uploads = {}
        self._download_streams = {}

    def synchronize(self):
        for device_id, stream in self._download_streams.items():
            with cp.cuda.Device(device_id):
                stream.synchronize()

    def close(self):
        self._host_buffers.clear()
        self._host_uploads.clear()
        self._download_streams.clear()

    # src is not synchronized here: callers already wait for all sources at once.
    def copy(self, dst, src, stream):
        if dst.nbytes != src.nbytes or dst.dtype != src.dtype:
            raise ValueError("transfer shape/dtype mismatch")
        if not dst.nbytes:
            return
        if self._force_host or not self._copy_direct(dst, src, stream):
            self._copy_staged(dst, src, stream)

    def _copy_direct(self, dst, src, stream):
        src_id, dst_id = src.device.id, dst.device.id
        with cp.cuda.Device(dst_id):
            if src_id == dst_id:
                dst.data.copy_from_device_async(src.data, src.nbytes, stream)
                self.local_copies += 1
                return True
            pair = (dst_id, src_id)
            if pair not in self._peer_access:
                self._peer_access[pair] = cp.cuda.runtime.deviceCanAccessPeer(*pair)
            if self._peer_access[pair]:
                dst.data.copy_from_device_async(src.data, src.nbytes, stream)
                self.peer_copies += 1
                return True
        return False

    def _copy_staged(self, dst, src, stream):
        src_id, dst_id = src.device.id, dst.device.id
        key = (src_id, dst_id, src.dtype.str)
        host = self._staging_buffer(key, src)
        if (src.nbytes > _HOST_CHUNK_BYTES and src.flags.c_contiguous
                and dst.flags.c_contiguous):
            self._copy_chunks(dst, src, host, stream)
        else:
            with cp.cuda.Device(src_id):
                src.get(out=host, blocking=True)
            with cp.cuda.Device(dst_id):
                dst.set(host, stream=stream)
        with cp.cuda.Device(dst_id):
            uploaded = cp.cuda.Event(disable_timing=True)
            uploaded.record(stream)
            self._host_uploads[key] = uploaded
        self.host_copies += 1

    def _staging_buffer(self, key, src):
        previous = self._host_uploads.get(key)
        if previous is not None:
            # Not the whole destination stream: its NTT kernels may overlap the
            # preparation of the next operand.
            with cp.cuda.Device(key[1]):
                previous.synchronize()
        host = self._host_buffers.get(key)
        if host is None or host.nbytes < src.nbytes:
            memory = cp.cuda.alloc_pinned_memory(src.nbytes)
            host = np.frombuffer(memory, dtype=src.dtype, count=src.size)
            self._host_buffers[key] = host
        return host[:src.size].reshape(src.shape)

    def _copy_chunks(self, dst, src, host, stream):
        src_id, dst_id = src.device.id, dst.device.id
        host = host.reshape(-1)
        step = _HOST_CHUNK_BYTES // src.dtype.itemsize
        pending = []
        with cp.cuda.Device(src_id):
            download = self._download_streams.get(src_id)
            if download is None:
                download = self._download_streams[src_id] = cp.cuda.Stream(non_blocking=True)
            source = src.reshape(-1)
            for start in range(0, src.size, step):
                chunk = slice(start, min(start + step, src.size))
                source[chunk].get(out=host[chunk], stream=download, blocking=False)
                ready = cp.cuda.Event(disable_timing=True)
                ready.record(download)
                pending.append((chunk, ready))
        with cp.cuda.Device(dst_id):
            target = dst.reshape(-1)
        for chunk, ready in pending:
            with cp.cuda.Device(src_id):
                ready.synchronize()
            with cp.cuda.Device(dst_id):
                target[chunk].set(host[chunk], stream=stream)
