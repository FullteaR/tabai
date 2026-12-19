import cupy as cp
import pytest

from tabai_gpu import TabaiInt


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("limbs", [[7], [7, 3, 0], [0, 0], []])
@pytest.mark.parametrize("fill", [0, 1, 0xFFFFFFFF])
def test_constructor_snapshots_limbs(limbs, sign, fill):
    source = cp.array(limbs, dtype=cp.uint32)
    value = TabaiInt(source, sign)
    magnitude = abs(value)
    negative = -value
    expected = sign * sum(d << (32 * i) for i, d in enumerate(limbs))
    source.fill(fill)
    assert (value.to_cpu(), bool(value)) == (expected, bool(expected))
    assert magnitude.to_cpu() == abs(expected)
    assert negative.to_cpu() == -expected


def test_constructor_snapshots_strided_view():
    source = cp.array([5, 99, 7, 99, 0, 99], dtype=cp.uint32)
    value = TabaiInt(source[::2])
    source.fill(0)
    assert value.to_cpu() == 5 + (7 << 32)
    assert (value + 1).to_cpu() == 6 + (7 << 32)


def test_constructor_rejects_invalid_limb_layout():
    with pytest.raises(TypeError, match="uint32"):
        TabaiInt(cp.array([1, 2], dtype=cp.uint16))
    with pytest.raises(ValueError, match="one-dimensional"):
        TabaiInt(cp.array([[1, 2]], dtype=cp.uint32))
