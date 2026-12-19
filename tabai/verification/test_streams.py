import importlib

import pytest

import fake_cupy
from stream_trace import CONFIG, program_module
from tlc import run_tlc

_LIMBS = 2048


def _pending(engine, limbs, low):
    from tabai_gpu.utils import int_to_gpu
    return engine.add(int_to_gpu((1 << (32 * limbs - 1)) + low), int_to_gpu(1))


def _product(engine, convolver, la, lb, seed):
    a = _pending(engine, la, seed)
    b = _pending(engine, lb, 7 * seed + 1)
    return engine.multiplier.mul_sharded(convolver, a, b, len(a) + len(b))


def _trace(ranks, transfer, chunk_bytes, lengths, second_stream, monkeypatch):
    fake_cupy.reset(device_count=ranks, peer_access=transfer == "peer")
    multi_gpu = importlib.import_module("tabai_gpu.multi_gpu")
    transfer_module = importlib.import_module("tabai_gpu.transfer")
    from tabai_gpu.core import GPUBigInt
    if chunk_bytes:
        monkeypatch.setattr(transfer_module, "_HOST_CHUNK_BYTES", chunk_bytes)
    convolver = multi_gpu._ShardedConvolver(
        tuple(range(ranks)), min_bits=0, transfer="host" if transfer == "host" else "auto")
    engine = GPUBigInt()
    _product(engine, convolver, *lengths, seed=1)
    if second_stream:
        with fake_cupy.cuda.Stream(non_blocking=True):
            _product(GPUBigInt(), convolver, *lengths, seed=2)
    else:
        _product(engine, convolver, *lengths, seed=2)
    convolver.close()
    return fake_cupy.recorder.events


SCENARIOS = [
    pytest.param(ranks, transfer, chunk, lengths, second,
                 id=f"{ranks}ranks-{transfer}{'-chunked' if chunk else ''}-{tag}-{'2streams' if second else '1stream'}")
    for ranks, lengths, tag in [(2, (_LIMBS, _LIMBS), "lower"), (2, (1, 3000), "scatter"),
                                (4, (_LIMBS, _LIMBS), "scatter")]
    for transfer, chunk in [("peer", None), ("host", None), ("host", 16 * 1024)]
    for second in (False, True)
]


@pytest.mark.parametrize("ranks, transfer, chunk_bytes, lengths, second_stream", SCENARIOS)
def test_sharded_convolver_has_no_race(ranks, transfer, chunk_bytes, lengths, second_stream,
                                       monkeypatch, tmp_path):
    events = _trace(ranks, transfer, chunk_bytes, lengths, second_stream, monkeypatch)
    (tmp_path / "MC.tla").write_text(program_module("MC", events))
    (tmp_path / "MC.cfg").write_text(CONFIG)
    result = run_tlc(tmp_path, "MC.tla", "MC.cfg", "GpuStreams")
    assert result.kind == "ok", result.output[-3000:]


def test_array_reuse_after_construction_has_no_race(monkeypatch, tmp_path):
    from tabai_gpu import TabaiInt
    from tabai_gpu.limbs import Trimmer

    fake_cupy.reset()
    # The recorder traces the kernel and sync but does not execute the kernel.
    # For this input the last limb is known to be nonzero.
    last_nonzero = Trimmer.last_nonzero

    def trace_last_nonzero(self, limbs):
        last_nonzero(self, limbs)
        return len(limbs) - 1

    monkeypatch.setattr(Trimmer, "last_nonzero", trace_last_nonzero)
    source = fake_cupy.array([7, 3], dtype=fake_cupy.uint32)
    value = TabaiInt(source, -1)
    with fake_cupy.cuda.Stream(non_blocking=True):
        source.fill(0)
    observed = abs(value).to_cpu()
    (tmp_path / "MC.tla").write_text(program_module("MC", fake_cupy.recorder.events))
    (tmp_path / "MC.cfg").write_text(CONFIG)
    result = run_tlc(tmp_path, "MC.tla", "MC.cfg", "GpuStreams")
    assert result.kind == "ok", result.output[-3000:]
    assert observed == 7 + (3 << 32)


def test_gcd_result_is_independent_across_streams(tmp_path):
    from tabai_gpu import TabaiInt, gcd, is_coprime

    fake_cupy.reset()
    a, b = TabaiInt(-15), TabaiInt(0)
    result = gcd(a, b)
    with fake_cupy.cuda.Stream(non_blocking=True):
        a._gpu.fill(1)
        assert is_coprime(a, b)
    assert result.to_cpu() == 15
    (tmp_path / "MC.tla").write_text(program_module("MC", fake_cupy.recorder.events))
    (tmp_path / "MC.cfg").write_text(CONFIG)
    checked = run_tlc(tmp_path, "MC.tla", "MC.cfg", "GpuStreams")
    assert checked.kind == "ok", checked.output[-3000:]
