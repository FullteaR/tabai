import cupy as cp
import numpy as np


def int_to_gpu(n: int) -> cp.ndarray:
    if n == 0:
        return cp.array([0], dtype=cp.uint32)
    n = abs(n)
    n_limbs = (n.bit_length() + 31) // 32
    return cp.asarray(np.frombuffer(n.to_bytes(4 * n_limbs, 'little'), dtype=np.uint32))


def gpu_to_int(gpu_arr: cp.ndarray) -> int:
    return int.from_bytes(cp.asnumpy(gpu_arr).tobytes(), 'little')
