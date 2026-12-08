import pytest

from hybrid_rag_eval.fusion import reciprocal_rank_fusion


def test_rrf_scores_and_order():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 62)
    order = [item for item, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)]
    assert order[0] == "b"  # appears high in both lists


def test_rrf_agreement_beats_single_top_rank():
    order = [i for i, _ in reciprocal_rank_fusion([["x", "y"], ["z", "y"]], k=60)]
    assert order[0] == "y"


def test_rrf_weights_and_ties():
    fused = reciprocal_rank_fusion([["a"], ["b"]], k=0, weights=[1.0, 3.0])
    assert fused == [("b", 3.0), ("a", 1.0)]
    tie = reciprocal_rank_fusion([["a"], ["b"]], k=60)
    assert [i for i, _ in tie] == ["a", "b"]  # deterministic: first seen wins


def test_rrf_validation():
    assert reciprocal_rank_fusion([]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
