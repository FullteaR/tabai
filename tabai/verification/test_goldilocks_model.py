from tabai_gpu import goldilocks


def test_field_matches_model(model):
    assert goldilocks.P == int(model("P"))
    assert goldilocks.PRIMITIVE_ROOT == int(model("primitive_root"))


def test_root_of_unity_matches_model(model):
    for k in range(1, 33):
        for inverse in (False, True):
            assert goldilocks.root_of_unity(1 << k, inverse) == int(
                model("root_of_unity", 1 << k, inverse))
