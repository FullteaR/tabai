import cupy as cp

from tabai_gpu.ntt import NTT


def test_chunks_matches_model(model):
    a = cp.empty(8, dtype=cp.uint64)
    assert NTT._chunks(a, None)[0] is a
    assert NTT._chunks(a, None)[1] == int(model("chunks", None))
    for dtype in (cp.uint16, cp.uint32):
        for n in range(0, 50):
            source = cp.empty(n, dtype=dtype)
            chunks = NTT._chunks(a, source)
            assert chunks[0] is source
            assert chunks[1] == int(model("chunks", source.nbytes))


def test_column_passes_matches_model(model):
    for k in range(32):
        passes = ",".join(f"{s}:{r}" for s, r in NTT._column_passes(1 << k)) or "-"
        assert passes == model("column_passes", 1 << k), k
