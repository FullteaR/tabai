from contextlib import contextmanager
from operator import index

import cupy as cp
import numpy as np

from .goldilocks import P, PREAMBLE, root_of_unity
from .multiplication import _sharded_convolver
from .ntt import NTT
from .runtime import launch
from .transfer import DeviceCopier

_twiddles_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void shard_twiddles(unsigned long long* w, unsigned long long base,
                    unsigned long long offset, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long e = offset + (unsigned long long)i;
    unsigned long long v = 1ULL;
    while (e) {
        if (e & 1ULL) v = gl_mulmod(v, base);
        base = gl_mulmod(base, base);
        e >>= 1;
    }
    w[i] = v;
}
''', 'shard_twiddles')

# Partner coefficients are not read through a peer pointer: that would need P2P, and
# the partner overwrites them in the same stage.
_cross_stage_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void shard_stage(unsigned long long* a, const unsigned long long* partner,
                 const unsigned long long* w, int n, int upper, int inverse)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long u = upper ? partner[i] : a[i];
    unsigned long long v = upper ? a[i] : partner[i];
    if (inverse) {
        unsigned long long t = gl_mulmod(v, w[i]);
        a[i] = upper ? gl_submod(u, t) : gl_addmod(u, t);
    } else {
        a[i] = upper ? gl_mulmod(gl_submod(u, v), w[i]) : gl_addmod(u, v);
    }
}
''', 'shard_stage')

# The last inverse stage of two ranks is not a cross stage: rank 1 would receive
# coefficients only to send them back for the gather.
_gather_inverse_kernel = cp.RawKernel(PREAMBLE + r'''
extern "C" __global__
void gather_inverse(const unsigned long long* lower,
                    const unsigned long long* upper,
                    const unsigned long long* w,
                    unsigned long long* coefficients, int half, int n_conv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long t = gl_mulmod(upper[i], w[i]);
    coefficients[i] = gl_addmod(lower[i], t);
    if (i + half < n_conv) coefficients[i + half] = gl_submod(lower[i], t);
}
''', 'gather_inverse')


def _layout(la, lb, ranks):
    if la < 1 or lb < 1 or ranks < 1 or ranks & (ranks - 1):
        raise ValueError("nonempty operands and a power-of-two rank count required")
    n_a, n_b = 2 * la, 2 * lb
    if min(n_a, n_b) * 65535**2 >= 1 << 63:
        raise ValueError("convolution coefficients exceed the 2**63 column-sum bound")
    n_conv = n_a + n_b - 1
    n = max(ranks, 1 << (n_conv - 1).bit_length())
    if n > 1 << 32:
        raise ValueError("NTT length exceeds the Goldilocks limit of 2**32")
    if n_conv + 1 >= 1 << 31 or n // ranks >= 1 << 31:
        raise ValueError("operand size exceeds the current CUDA kernel index range")
    return n_a, n_b, n_conv, n, n // ranks


class _Rank:
    def __init__(self, device_id):
        self.device_id = device_id
        with cp.cuda.Device(device_id):
            self.stream = cp.cuda.Stream(non_blocking=True)
        self.ntt = NTT()
        self.capacity = 0
        self.tables = {}

    @contextmanager
    def active(self):
        with cp.cuda.Device(self.device_id), self.stream:
            yield

    def ensure(self, size):
        if size > self.capacity:
            self.a = cp.empty(size, dtype=cp.uint64)
            self.b = cp.empty(size, dtype=cp.uint64)
            self.exchange = cp.empty(size, dtype=cp.uint64)
            self.capacity = size

    def twiddles(self, size, half, offset, inverse):
        key = (size, half, offset, inverse)
        if key not in self.tables:
            table = cp.empty(size, dtype=cp.uint64)
            launch(_twiddles_kernel, size,
                   table, np.uint64(root_of_unity(2 * half, inverse)), np.uint64(offset), size)
            self.tables[key] = table
        return self.tables[key]


class _ShardedConvolver:
    # Repeated devices are not rejected here: the rank tests run several ranks on one
    # card.  multi_gpu() rejects them.
    def __init__(self, devices, min_bits=64_000_000, transfer="auto"):
        self.devices = tuple(devices)
        self.min_bits = min_bits
        self.ranks = [_Rank(d) for d in devices]
        self.copier = DeviceCopier(transfer)
        self.multiplications = 0

    @property
    def peer_copies(self):
        return self.copier.peer_copies

    @property
    def host_copies(self):
        return self.copier.host_copies

    @property
    def local_copies(self):
        return self.copier.local_copies

    def synchronize(self):
        self.copier.synchronize()
        for rank in self.ranks:
            with cp.cuda.Device(rank.device_id):
                rank.stream.synchronize()

    def close(self):
        self.synchronize()
        self.ranks.clear()
        self.copier.close()

    def convolve(self, a, b, columns):
        primary = self.devices[0]
        if (cp.cuda.runtime.getDevice() != primary or columns.device_id != primary
                or a.device.id != primary or b.device.id != primary):
            raise ValueError("operands, engine and current device must use devices[0]")
        _, _, n_conv, n, size = _layout(len(a), len(b), len(self.ranks))
        is_square = a is b
        a_ch = cp.ascontiguousarray(a).view(cp.uint16)
        b_ch = a_ch if is_square else cp.ascontiguousarray(b).view(cp.uint16)
        caller_stream = cp.cuda.get_current_stream()
        caller_stream.synchronize()
        try:
            for rank in self.ranks:
                with rank.active():
                    rank.ensure(size)
            self._load_and_transform(a_ch, "a", n, size)
            if not is_square:
                self._load_and_transform(b_ch, "b", n, size)
            inv_n = pow(n, -1, P)
            for rank in self.ranks:
                with rank.active():
                    rank.ntt.pointwise_scale(
                        rank.a, rank.a if is_square else rank.b, inv_n, size)
            invert = self._invert_two if len(self.ranks) == 2 else self._invert_any
            result = invert(columns, n_conv, n, size, caller_stream)
            self.multiplications += 1
            return result
        except BaseException:
            # Not left to garbage collection: pending work still uses these buffers.
            self.synchronize()
            caller_stream.synchronize()
            raise

    def _load_and_transform(self, source, name, n, size):
        if len(self.ranks) == 2 and len(source) <= size:
            self._load_and_transform_lower_half(source, name, size)
        else:
            self._scatter(source, name, size)
            self._forward(name, n, size)

    # Not a scatter and a cross stage: the upper half of the input is zero, so the
    # exchange would move uint64 padding instead of the uint16 operand.
    def _load_and_transform_lower_half(self, source, name, size):
        for i, rank in enumerate(self.ranks):
            with rank.active():
                target = getattr(rank, name)[:size]
                self._load(rank, target, source)
                if i:
                    w = rank.twiddles(size, size, 0, inverse=False)
                    rank.ntt.pointwise_scale(target, w, 1, size)
                rank.ntt.forward(target, size)

    def _scatter(self, source, name, size):
        for i, rank in enumerate(self.ranks):
            with rank.active():
                self._load(rank, getattr(rank, name)[:size], source[i * size:(i + 1) * size])

    def _load(self, rank, target, chunks):
        count = len(chunks)
        if count:
            staging = rank.exchange.view(cp.uint16)[:count]
            self.copier.copy(staging, chunks, rank.stream)
            target[:count] = staging
        target[count:] = 0

    def _forward(self, name, n, size):
        half = n // 2
        while half >= size:
            self._cross_stage(name, size, half, inverse=False)
            half //= 2
        for rank in self.ranks:
            with rank.active():
                rank.ntt.forward(getattr(rank, name), size)

    def _inverse(self, name, n, size):
        self._inverse_local(name, size)
        half = size
        while half < n:
            self._cross_stage(name, size, half, inverse=True)
            half *= 2

    def _inverse_local(self, name, size):
        for rank in self.ranks:
            with rank.active():
                rank.ntt.inverse(getattr(rank, name), size)

    def _cross_stage(self, name, size, half, inverse):
        distance = half // size
        self.synchronize()
        # Not one loop: a rank would overwrite coefficients its partner still has to copy.
        for i, rank in enumerate(self.ranks):
            partner = self.ranks[i ^ distance]
            with rank.active():
                self.copier.copy(rank.exchange[:size], getattr(partner, name)[:size], rank.stream)
        self.synchronize()
        for i, rank in enumerate(self.ranks):
            upper = bool(i & distance)
            offset = ((i & ~distance) * size) % half
            with rank.active():
                # Not None for the ranks that ignore w: the kernel needs a valid pointer.
                w = rank.twiddles(size, half, offset, inverse) if upper or inverse else rank.exchange
                launch(_cross_stage_kernel, size,
                       getattr(rank, name), rank.exchange, w, size, int(upper), int(inverse))

    def _invert_two(self, columns, n_conv, n, size, caller_stream):
        self._inverse_local("a", size)
        self.synchronize()
        lower, upper = self.ranks
        with lower.active():
            self.copier.copy(lower.exchange[:size], upper.a[:size], lower.stream)
            w = lower.twiddles(size, size, 0, inverse=True)
        lower.stream.synchronize()
        result = columns.get(n_conv)
        launch(_gather_inverse_kernel, size,
               lower.a, lower.exchange, w, result, size, n_conv)
        # Not left pending: the next product overwrites the rank buffers.
        caller_stream.synchronize()
        return result

    def _invert_any(self, columns, n_conv, n, size, caller_stream):
        self._inverse("a", n, size)
        self.synchronize()
        result = columns.get(n_conv)
        for i, rank in enumerate(self.ranks):
            target = result[i * size:(i + 1) * size]
            self.copier.copy(target, rank.a[:len(target)], caller_stream)
        caller_stream.synchronize()
        return result


@contextmanager
def multi_gpu(devices=(0, 1), *, min_bits=64_000_000, transfer="auto"):
    """Distribute large NTT multiplications in this scope over 1/2/4/... GPUs.

    The 64 Mbit default avoids the small-input transfer overhead observed on
    two RTX 3090s using host staging; it is configurable for other topologies.
    Create and operate on TabaiInt values on devices[0], the current device.
    Schoolbook multiplication and NTT operands below min_bits stay on that GPU.
    Multiplications inside powers and Newton division use the same dispatch.
    transfer='auto' uses P2P when available, otherwise CPU staging; 'host' forces
    staging for validation. Device IDs are CUDA-visible ordinals.
    """
    devices = tuple(index(d) for d in devices)
    min_bits = index(min_bits)
    if not devices or len(devices) & (len(devices) - 1):
        raise ValueError("select a power-of-two number of devices (1, 2, 4, ...)")
    if len(set(devices)) != len(devices):
        raise ValueError("device IDs must be distinct physical GPUs")
    count = cp.cuda.runtime.getDeviceCount()
    if any(d < 0 or d >= count for d in devices):
        raise ValueError(f"device IDs must be in [0, {count})")
    if cp.cuda.runtime.getDevice() != devices[0]:
        raise ValueError("enter cp.cuda.Device(devices[0]) before multi_gpu")
    if min_bits < 0 or transfer not in ("auto", "host"):
        raise ValueError("min_bits must be nonnegative; transfer must be 'auto' or 'host'")
    executor = _ShardedConvolver(devices, min_bits, transfer)
    token = _sharded_convolver.set(executor)
    try:
        yield executor
    finally:
        _sharded_convolver.reset(token)
        executor.close()
