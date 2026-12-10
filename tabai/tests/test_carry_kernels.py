import random

import cupy as cp
import numpy as np

from tabai_gpu.carry import CHAIN, CHAIN_PARAMS
from tabai_gpu.core import GPUBigInt
from tabai_gpu.runtime import BLOCK

from . import carry_reference as reference

_CODE = CHAIN + r'''
extern "C" __global__
void unit_harness(const unsigned long long* sums, int* states, int n, int* indices, int overlap)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) states[i] = carry_state(sums[i]);
    indices[i] = limb_index(blockIdx.x, overlap);
}

extern "C" __global__
void take_harness(int* ticket, int* taken)
{
    int b = take_block(ticket);
    if (threadIdx.x == 0) taken[blockIdx.x] = b;
}

extern "C" __global__
void look_back_harness(const int* own, int* incoming, int* ticket,
                       volatile unsigned long long* status, unsigned long long epoch)
{
    int b = take_block(ticket);
    if (threadIdx.x == 0) incoming[b] = incoming_state(b, own[b], status, epoch);
}

extern "C" __global__
void chain_harness(const unsigned int* limbs, const int* states, int overlap_, int is_sub,''' + CHAIN_PARAMS + r''')
{
    int block = take_block(ticket);
    int idx = limb_index(block, overlap_);
    bool owned = (int)threadIdx.x >= overlap_ && idx < n;
    resolve_carries(block, overlap_, owned ? limbs[idx] : 0u, owned ? states[idx] : 0, is_sub,
                    result, n, status, epoch, report);
}
'''

_unit, _take, _look_back, _chain = (cp.RawKernel(_CODE, name) for name in
                                    ("unit_harness", "take_harness", "look_back_harness", "chain_harness"))


def _states(rng, n):
    states, value = [], rng.randrange(3)
    for _ in range(n):
        if rng.random() < 0.2:
            value = rng.choice((0, 1, 1, 2))
        states.append(value)
    return states


def _int32(data):
    return cp.asarray(np.array(data, dtype=np.int32))


def test_carry_state_and_limb_index_match_model():
    rng = random.Random(0)
    B = reference.B
    sums = [0, 1, B - 2, B - 1, B, B + 1, 2 * B - 2, 2 * B - 1, 1 << 63, (1 << 64) - 1]
    sums += [rng.getrandbits(rng.choice((32, 33, 64))) for _ in range(2000)]
    for overlap in (0, 1, 3, 64, 255):
        grid = -(-len(sums) // BLOCK) + 2
        states = cp.zeros(len(sums), dtype=cp.int32)
        indices = cp.zeros(grid * BLOCK, dtype=cp.int32)
        _unit((grid,), (BLOCK,), (cp.asarray(np.array(sums, dtype=np.uint64)), states, len(sums), indices, overlap))
        assert states.get().tolist() == [reference.carry_state(s) for s in sums]
        expected = [reference.limb_index(b, overlap, t) for b in range(grid) for t in range(BLOCK)]
        assert indices.get().tolist() == expected, overlap


def test_take_block_matches_model():
    ticket = cp.zeros(1, dtype=cp.int32)
    for grid in (1, 2, 3, 100, 5000, 70000, 1, 17):
        for threads in (1, 32, BLOCK):
            taken = cp.full(grid, -1, dtype=cp.int32)
            _take((grid,), (threads,), (ticket, taken))
            assert sorted(taken.get().tolist()) == list(range(grid)), (grid, threads)
            assert int(ticket.get()[0]) == 0


def test_look_back_matches_model():
    rng = random.Random(1)
    status = cp.zeros(70000, dtype=cp.uint64)
    ticket = cp.zeros(1, dtype=cp.int32)
    epoch = 0
    for grid in (1, 2, 3, 100, 5000, 70000, 7, 70000):
        for own in (_states(rng, grid), [1] * grid, [rng.randrange(3) for _ in range(grid)]):
            epoch += 1
            incoming = cp.full(grid, -1, dtype=cp.int32)
            _look_back((grid,), (32,), (_int32(own), incoming, ticket, status, np.uint64(epoch)))
            expected_incoming, expected_published = reference.look_back(own)
            assert incoming.get().tolist() == expected_incoming, grid
            published = [int(s) for s in status[:grid].get().tolist()]
            assert [s >> 2 for s in published] == [epoch] * grid
            assert [s & 3 for s in published] == expected_published, grid


def _last_nonzero(limbs):
    return max((i for i, limb in enumerate(limbs) if limb), default=-1)


def test_resolve_carries_matches_model():
    rng = random.Random(2)
    chain = GPUBigInt(max_bits=32 * 1000).chain
    for n in (1, 2, 252, 253, 255, 256, 257, 511, 512, 513, 1000, 5000, 70000):
        for overlap in (0, 1, 3, 200):
            for is_sub in (0, 1):
                limbs = [rng.choice((0, 1, reference.B - 1, rng.getrandbits(32))) for _ in range(n)]
                states = _states(rng, n)
                if rng.random() < 0.3:
                    cut = rng.randrange(n)
                    limbs[cut:] = [0] * (n - cut)
                result = chain.launch(_chain, cp.empty(n, dtype=cp.uint32),
                                      cp.asarray(np.array(limbs, dtype=np.uint32)), _int32(states), overlap, is_sub,
                                      overlap=overlap)
                expected = reference.chain_result(is_sub, limbs, states)
                assert result.get().tolist() == expected, (n, overlap, is_sub)
                assert chain.borrowed() == reference.carry_out(states), (n, overlap, is_sub)
                assert chain.last_nonzero(result) == _last_nonzero(expected), (n, overlap, is_sub)
