import random

import fake_cupy
from tabai_gpu.runtime import Scratch, launch


def test_launch_matches_model(model):
    kernel = fake_cupy.RawKernel('extern "C" __global__ void k(int n) {}', "k")
    for n in list(range(0, 2000)) + [2**20, 2**31 - 1]:
        fake_cupy.reset()
        launch(kernel, n, n)
        (record,) = fake_cupy.recorder.launches
        assert f"{record['grid'][0]} {record['block'][0]}" == model("launch", n)


def test_scratch_returns_requested_length():
    rng = random.Random(0)
    for _ in range(50):
        scratch = Scratch()
        for _ in range(20):
            n = rng.randrange(0, 5000)
            assert len(scratch.get(n)) == n
