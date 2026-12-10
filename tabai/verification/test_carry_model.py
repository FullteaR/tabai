import pathlib
import random
import sys

from lean_model import parse_list

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))
import carry_reference as reference  # noqa: E402


def _states(rng, n):
    return [rng.choice((0, 1, 1, 2)) for _ in range(n)]


def test_reference_matches_lean_model(model):
    rng = random.Random(0)
    B = reference.B
    for s in [0, 1, B - 2, B - 1, B, B + 1, 2 * B - 2, (1 << 64) - 1] + [rng.getrandbits(34) for _ in range(100)]:
        assert reference.carry_state(s) == int(model("carry_state", s)), s
    for n in [1, 2, 3, 10, 50] + [rng.randrange(1, 300) for _ in range(30)]:
        states = rng.choice((_states(rng, n), [1] * n, [rng.choice((1, 2)) for _ in range(n)]))
        incoming, published = model("carry_look_back", states).split()
        assert reference.look_back(states) == (parse_list(incoming), parse_list(published))
        limbs = [rng.choice((0, 1, B - 1, rng.getrandbits(32))) for _ in range(n)]
        for is_sub in (0, 1):
            result, out = model("carry_chain", is_sub, limbs, states).split()
            assert reference.chain_result(is_sub, limbs, states) == parse_list(result)
            assert reference.carry_out(states) == (out == "true")
    for _ in range(300):
        b, overlap, t = rng.randrange(1 << 20), rng.randrange(256), rng.randrange(256)
        assert reference.limb_index(b, overlap, t) == int(model("limb_index", b, overlap, t))
