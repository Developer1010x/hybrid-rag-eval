"""Ranking metrics with binary relevance.

Gold labels are document sections; a retrieved chunk "hits" every gold section it
overlaps (see ``evaluate.chunk_labels``). Metrics are therefore defined on:

* ``hits[i]``  — the set of gold labels covered by the chunk at rank i+1
* ``rels[i]``  — whether that chunk is relevant at all (``bool(hits[i] & gold)``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def recall_at_k(hits: Sequence[set[str]], gold: set[str], k: int) -> float:
    """Fraction of gold labels covered by at least one of the top-k chunks."""
    if not gold:
        raise ValueError("gold set is empty")
    covered = set().union(*hits[:k]) if hits[:k] else set()
    return len(covered & gold) / len(gold)


def reciprocal_rank(rels: Sequence[bool], k: int) -> float:
    """1 / rank of the first relevant result within the top k, else 0."""
    for rank, rel in enumerate(rels[:k], start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def dcg(rels: Sequence[bool], k: int) -> float:
    return sum(1.0 / math.log2(rank + 1) for rank, rel in enumerate(rels[:k], start=1) if rel)


def ndcg_at_k(rels: Sequence[bool], n_relevant: int, k: int) -> float:
    """DCG@k divided by the best achievable DCG@k given ``n_relevant`` relevant chunks."""
    if n_relevant <= 0:
        raise ValueError("n_relevant must be positive")
    ideal = dcg([True] * min(k, n_relevant), k)
    return dcg(rels, k) / ideal
