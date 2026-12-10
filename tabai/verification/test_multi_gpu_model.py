from tabai_gpu.multi_gpu import _layout


def _python(la, lb, ranks):
    try:
        return " ".join(map(str, _layout(la, lb, ranks)))
    except ValueError:
        return "none"


def test_layout_matches_model(model):
    bound = -(-(1 << 63) // (2 * 65535**2))
    sizes = [0, 1, 2, 3, 100, 1000, 12345, bound - 1, bound, bound + 1]
    sizes += [2**k + d for k in (20, 28, 29, 30, 31) for d in (-1, 0, 1)]
    for la in sizes:
        for lb in sizes:
            for ranks in (0, 1, 2, 3, 4, 6, 8, 16, 1 << 20, 1 << 33):
                assert _python(la, lb, ranks) == model("layout", la, lb, ranks), (la, lb, ranks)
