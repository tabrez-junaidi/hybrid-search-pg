import pytest

from hybrid.fusion import rrf
from hybrid.metrics import recall_at_k, reciprocal_rank


def test_doc_in_both_lists_wins():
    fused = rrf([["a", "b", "c"], ["c", "d", "a"]])
    assert fused[0][0] in {"a", "c"}
    assert {d for d, _ in fused} == {"a", "b", "c", "d"}


def test_weights_shift_order():
    text, vec = ["x", "y"], ["y", "x"]
    assert rrf([text, vec], weights=[2.0, 1.0])[0][0] == "x"
    assert rrf([text, vec], weights=[1.0, 2.0])[0][0] == "y"


def test_weight_count_checked():
    with pytest.raises(ValueError):
        rrf([["a"], ["b"]], weights=[1.0])


def test_metrics():
    got = ["d", "a", "b"]
    assert recall_at_k(got, {"a", "z"}, 2) == 0.5
    assert reciprocal_rank(got, {"b"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(got, {"q"}) == 0.0
