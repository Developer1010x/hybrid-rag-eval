import math

import pytest

from hybrid_rag_eval.bm25 import BM25
from hybrid_rag_eval.text import light_stem, tokenize

DOCS = [
    ["raft", "leader", "election", "timeout"],
    ["bloom", "filter", "hash", "bit", "bit"],
    ["leader", "lease", "clock"],
]


def test_idf_matches_formula():
    bm = BM25().fit(DOCS)
    # "leader" is in 2 of 3 docs.
    assert bm.idf["leader"] == pytest.approx(math.log((3 - 2 + 0.5) / (2 + 0.5) + 1))
    assert bm.idf["raft"] > bm.idf["leader"] > 0


def test_score_matches_hand_computation():
    k1, b = 1.2, 0.75
    bm = BM25(k1=k1, b=b).fit(DOCS)
    avgdl = (4 + 5 + 3) / 3
    tf, dl = 2, 5
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    assert bm.scores(["bit"])[1] == pytest.approx(expected)


def test_ranking_and_zero_score_exclusion():
    bm = BM25().fit(DOCS)
    top = bm.top_k(["leader", "election"], k=10)
    assert [i for i, _ in top] == [0, 2]  # doc 1 has no matching term -> excluded
    assert bm.top_k(["unknown"], k=5) == []


def test_length_normalisation():
    bm = BM25(b=1.0).fit([["x", "y"], ["x"] + ["pad"] * 20])
    s = bm.scores(["x"])
    assert s[0] > s[1]  # same tf, shorter doc wins
    flat = BM25(b=0.0).fit([["x", "y"], ["x"] + ["pad"] * 20]).scores(["x"])
    assert flat[0] == pytest.approx(flat[1])


def test_roundtrip_serialisation():
    bm = BM25().fit(DOCS)
    clone = BM25.from_dict(bm.to_dict())
    assert clone.scores(["leader", "bit"]).tolist() == pytest.approx(bm.scores(["leader", "bit"]).tolist())


def test_tokenize():
    assert tokenize("The Nodes' policies, TLS 1.3!") == ["node", "policy", "tls", "1", "3"]
    assert light_stem("class") == "class" and light_stem("status") == "status"
