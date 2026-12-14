import pytest

import fake_cupy
from carry_trace import launch_config, launch_module, launch_trace
from tlc import run_tlc

_SPEC = dict(G=3, R=2, L=2, UseTicket="TRUE", BumpEpoch="TRUE", FixOnlyPropagate="TRUE")


def _check_spec(tmp_path, **constants):
    values = {**_SPEC, **constants}
    (tmp_path / "MC.cfg").write_text(
        "CONSTANTS\n" + "".join(f" {k} = {v}\n" for k, v in values.items())
        + "SPECIFICATION Spec\nINVARIANTS TypeOK CarryCorrect TicketsDistinct TicketReturnsToZero\n"
        + "PROPERTIES Termination\n")
    return run_tlc(tmp_path, "CarryChain.tla", "MC.cfg", "CarryChain", workers=4)


@pytest.mark.parametrize("resident", [1, 2, 3])
def test_carry_chain_spec_holds(resident, tmp_path):
    result = _check_spec(tmp_path, R=resident)
    assert result.kind == "ok", result.output[-3000:]


@pytest.mark.parametrize("constants, expected", [
    (dict(R=1, UseTicket="FALSE"), "deadlock"),
    (dict(BumpEpoch="FALSE"), "CarryCorrect"),
    (dict(FixOnlyPropagate="FALSE"), "CarryCorrect"),
])
def test_carry_chain_spec_rejects_known_bugs(constants, expected, tmp_path):
    result = _check_spec(tmp_path, **constants)
    assert result.kind == expected or result.violated(expected), result.output[-3000:]


def _run_host_code():
    from tabai_gpu.core import GPUBigInt
    from tabai_gpu.utils import int_to_gpu
    fake_cupy.reset()
    engine = GPUBigInt(max_bits=32 * 600)
    for limbs in (10, 300, 2000, 40, 5000, 700):
        a = int_to_gpu((1 << (32 * limbs)) - 3)
        b = int_to_gpu((1 << (32 * limbs // 2)) + 5)
        engine.add(a, b)
        engine.sub(a, b)
        engine.mul(a, b)
    engine.mul(int_to_gpu((1 << (32 * 1700)) - 1), int_to_gpu((1 << (32 * 1800)) - 1))
    for width in (2048, 8192):
        a = int_to_gpu((1 << (32 * width)) - 3)
        engine.multiplier.mul_cyclic(a, a, width)
        engine.multiplier.by_fixed_cyclic(int_to_gpu(7), width)(a)


def test_carry_chain_launches_follow_spec(tmp_path):
    _run_host_code()
    trace = launch_trace()
    assert len(trace) > 10
    (tmp_path / "MC.tla").write_text(launch_module(trace))
    (tmp_path / "MC.cfg").write_text(launch_config(len(trace)))
    result = run_tlc(tmp_path, "MC.tla", "MC.cfg", "CarryChain", "CarryLaunches")
    assert result.violated("TraceUnfinished"), result.output[-3000:]
