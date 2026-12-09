import cupy as cp

BLOCK = 256


def launch(kernel, n, *args):
    kernel(((n + BLOCK - 1) // BLOCK,), (BLOCK,), args)


class Scratch:
    # Buffers do not share one capacity counter: an out-of-memory error between
    # two allocations would leave the counter larger than one of the buffers.
    def __init__(self):
        self.device_id = cp.cuda.runtime.getDevice()
        self._buf = cp.empty(0, dtype=cp.uint64)

    def get(self, n):
        if n > len(self._buf):
            # Not replaced in one step: that holds the old and the new buffer at once.
            self._buf = cp.empty(0, dtype=cp.uint64)
            self._buf = cp.empty(n, dtype=cp.uint64)
        return self._buf[:n]
