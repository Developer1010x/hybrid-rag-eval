import math

import pytest

from hybrid_rag_eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k():
    hits = [set(), {"g1"}, {"g2"}, set()]
    gold = {"g1", "g2"}
    assert recall_at_k(hits, gold, 1) == 0.0
    assert recall_at_k(hits, gold, 2) == 0.5
    assert recall_at_k(hits, gold, 3) == 1.0
    assert recall_at_k([], gold, 5) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(hits, set(), 3)


def test_reciprocal_rank():
    assert reciprocal_rank([False, False, True], k=10) == pytest.approx(1 / 3)
    assert reciprocal_rank([True], k=10) == 1.0
    assert reciprocal_rank([False, False, True], k=2) == 0.0


def test_ndcg():
    assert ndcg_at_k([True, True, False], n_relevant=2, k=3) == pytest.approx(1.0)
    # one relevant item at rank 2 out of one: (1/log2 3) / 1
    assert ndcg_at_k([False, True], n_relevant=1, k=10) == pytest.approx(1 / math.log2(3))
    # ideal is capped at k even when more relevant chunks exist
    assert ndcg_at_k([True, True], n_relevant=5, k=2) == pytest.approx(1.0)
    assert ndcg_at_k([False] * 5, n_relevant=1, k=5) == 0.0
