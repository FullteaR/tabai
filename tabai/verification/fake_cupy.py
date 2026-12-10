import itertools
import re
import types

import numpy as np

uint16, uint32, uint64, int32 = np.uint16, np.uint32, np.uint64, np.int32


class Recorder:
    def __init__(self):
        self.events = []
        self.launches = []
        # Not letting numpy free traced buffers: a reused address would merge two allocations' footprints.
        self.alive = []
        self._labels = itertools.count()

    def label(self, prefix):
        return f"{prefix}{next(self._labels)}"

    def enqueue(self, stream, op, reads=(), writes=()):
        self.events.append(dict(k="enq", s=stream.label, op=op,
                                r=sorted(set(reads)), w=sorted(set(writes))))

    def sync(self, stream):
        self.events.append(dict(k="sync", s=stream.label))

    def record(self, event, stream):
        self.events.append(dict(k="record", s=stream.label, e=event.label))

    def wait(self, event):
        self.events.append(dict(k="wait", e=event.label))


class Devices:
    def __init__(self, count, peer_access):
        self.count = count
        self.peer_access = peer_access
        self.current = 0
        self._null = {}
        self._current_stream = {}

    def null_stream(self, device):
        if device not in self._null:
            self._null[device] = Stream(device=device, label=f"null{device}")
        return self._null[device]

    def current_stream(self, device=None):
        device = self.current if device is None else device
        return self._current_stream.get(device) or self.null_stream(device)

    def push_stream(self, stream):
        previous = self._current_stream.get(stream.device)
        self._current_stream[stream.device] = stream
        return previous

    def pop_stream(self, stream, previous):
        self._current_stream[stream.device] = previous


recorder = Recorder()
devices = Devices(1, False)


def reset(device_count=1, peer_access=False):
    global recorder, devices
    recorder = Recorder()
    devices = Devices(device_count, peer_access)


def footprint(array):
    if isinstance(array, ndarray):
        space, view = f"dev{array.device.id}", array._np
    else:
        space, view = "host", np.asarray(array)
    recorder.alive.append(view)
    start = view.__array_interface__["data"][0]
    return space, start, start + view.nbytes


class Stream:
    def __init__(self, null=False, non_blocking=False, device=None, label=None):
        self.device = devices.current if device is None else device
        self.label = label or recorder.label(f"stream{self.device}.")
        self.ptr = id(self)
        self._previous = []

    def __enter__(self):
        self._previous.append(devices.push_stream(self))
        return self

    def __exit__(self, *exc):
        devices.pop_stream(self, self._previous.pop())

    def synchronize(self):
        recorder.sync(self)


class Event:
    def __init__(self, disable_timing=False):
        self.label = recorder.label("event")

    def record(self, stream=None):
        recorder.record(self, stream or devices.current_stream())

    def synchronize(self):
        recorder.wait(self)


class Device:
    def __init__(self, device_id=None):
        self.id = devices.current if device_id is None else device_id
        self._previous = []

    def __enter__(self):
        self._previous.append(devices.current)
        devices.current = self.id
        return self

    def __exit__(self, *exc):
        devices.current = self._previous.pop()


class _Runtime:
    @staticmethod
    def getDevice():
        return devices.current

    @staticmethod
    def getDeviceCount():
        return devices.count

    @staticmethod
    def deviceCanAccessPeer(device, peer):
        return int(devices.peer_access)


class _MemoryPointer:
    def __init__(self, array):
        self.array = array

    def copy_from_device_async(self, src, nbytes, stream):
        dst, source = self.array, src.array
        recorder.enqueue(stream, "copy_from_device_async", [footprint(source)], [footprint(dst)])
        dst._np.view(np.uint8)[:nbytes] = source._np.view(np.uint8)[:nbytes]


class _Flags:
    c_contiguous = True


class ndarray:
    def __init__(self, view, device, owner=None):
        self._np = view
        self.device = Device(device)
        self._owner = owner

    @property
    def base(self):
        return self._owner

    shape = property(lambda self: self._np.shape)
    size = property(lambda self: self._np.size)
    nbytes = property(lambda self: self._np.nbytes)
    dtype = property(lambda self: self._np.dtype)
    flags = _Flags()
    data = property(lambda self: _MemoryPointer(self))

    def _view(self, view):
        return ndarray(view, self.device.id, self._owner or self)

    def __len__(self):
        return len(self._np)

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self._view(self._np[key, ...])
        return self._view(self._np[key])

    def __setitem__(self, key, value):
        target = self[key]
        reads = [footprint(value)] if isinstance(value, ndarray) else []
        recorder.enqueue(devices.current_stream(), "setitem", reads, [footprint(target)])
        self._np[key] = value._np if isinstance(value, ndarray) else value

    def view(self, dtype):
        return self._view(self._np.view(dtype))

    def reshape(self, *shape):
        return self._view(self._np.reshape(*shape))

    def copy(self):
        out = _allocate(self._np.copy(), self.device.id)
        recorder.enqueue(devices.current_stream(), "copy", [footprint(self)], [footprint(out)])
        return out

    def fill(self, value):
        recorder.enqueue(devices.current_stream(), "fill", (), [footprint(self)])
        self._np.fill(value)

    def get(self, out=None, stream=None, blocking=True):
        stream = stream or devices.current_stream(self.device.id)
        out = np.empty_like(self._np) if out is None else out
        recorder.enqueue(stream, "get", [footprint(self)], [footprint(out)])
        out[...] = self._np
        if blocking:
            recorder.sync(stream)
        return out

    def set(self, host, stream=None):
        stream = stream or devices.current_stream(self.device.id)
        recorder.enqueue(stream, "set", [footprint(host)], [footprint(self)])
        self._np[...] = host

    def tolist(self):
        return self.get().tolist()

    def __int__(self):
        return int(self.get())


def _allocate(values, device=None):
    return ndarray(values, devices.current if device is None else device)


def empty(n, dtype=np.float64):
    return _allocate(np.zeros(n, dtype=dtype))


def zeros(n, dtype=np.float64):
    out = empty(n, dtype)
    recorder.enqueue(devices.current_stream(), "zeros", (), [footprint(out)])
    return out


def full(n, value, dtype=None):
    out = _allocate(np.full(n, value, dtype=dtype))
    recorder.enqueue(devices.current_stream(), "full", (), [footprint(out)])
    return out


def asarray(values, dtype=None):
    if isinstance(values, ndarray):
        return values
    host = np.asarray(values, dtype=dtype)
    out = _allocate(host.copy())
    stream = devices.current_stream()
    recorder.enqueue(stream, "asarray", [footprint(host)], [footprint(out)])
    recorder.sync(stream)
    return out


def array(values, dtype=None):
    return asarray(values, dtype)


def asnumpy(array):
    return array.get()


def ascontiguousarray(array):
    return array


def invert(array, out=None):
    out = empty(len(array), array.dtype) if out is None else out
    recorder.enqueue(devices.current_stream(), "invert", [footprint(array)], [footprint(out)])
    out._np[...] = np.invert(array._np)
    return out


class RawKernel:
    _SIGNATURE = r'extern\s+"C"\s+__global__\s+void\s+{name}\s*\(([^)]*)\)'

    def __init__(self, code, name):
        self.code, self.name = code, name
        params = re.search(self._SIGNATURE.format(name=re.escape(name)), code).group(1)
        self.params = [self._parse(p) for p in params.split(",")]

    @staticmethod
    def _parse(param):
        names = param.replace("*", " * ").split()
        return dict(name=names[-1], pointer="*" in names, const="const" in names)

    def __call__(self, grid, block, args, shared_mem=0):
        if len(args) != len(self.params):
            raise TypeError(f"{self.name} takes {len(self.params)} arguments, got {len(args)}")
        reads, writes, scalars = [], [], {}
        for param, arg in zip(self.params, args):
            if not param["pointer"]:
                scalars[param["name"]] = int(arg)
                continue
            reads.append(footprint(arg))
            if not param["const"]:
                writes.append(footprint(arg))
        stream = devices.current_stream()
        recorder.enqueue(stream, self.name, reads, writes)
        recorder.launches.append(dict(
            kernel=self.name, grid=tuple(grid), block=tuple(block), shared_mem=shared_mem,
            scalars=scalars, args=dict(zip((p["name"] for p in self.params), args)),
            event=len(recorder.events) - 1))


cuda = types.SimpleNamespace(
    Device=Device, Stream=Stream, Event=Event, runtime=_Runtime,
    get_current_stream=lambda: devices.current_stream(),
    alloc_pinned_memory=lambda nbytes: bytearray(nbytes),
)
