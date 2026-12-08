"""Okapi BM25 over an inverted index, implemented from scratch.

score(D, Q) = sum_{t in Q} IDF(t) * tf(t,D) * (k1 + 1) / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
IDF(t)      = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )

The ``+ 1`` inside the log (as used by Lucene) keeps IDF positive even for terms that
appear in more than half of the documents.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("expected k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_len: np.ndarray = np.zeros(0)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

    def fit(self, corpus_tokens: Sequence[Sequence[str]]) -> BM25:
        self.n_docs = len(corpus_tokens)
        self.doc_len = np.array([len(toks) for toks in corpus_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc_idx, toks in enumerate(corpus_tokens):
            for term, tf in Counter(toks).items():
                postings.setdefault(term, []).append((doc_idx, tf))
        self.postings = postings
        self.idf = {t: self._idf(len(p)) for t, p in postings.items()}
        return self

    def _idf(self, df: int) -> float:
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        """BM25 score of every document for the query (0 where no term matches)."""
        out = np.zeros(self.n_docs, dtype=np.float64)
        if self.n_docs == 0:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in query_tokens:  # repeated query terms count repeatedly, as in Okapi
            for doc_idx, tf in self.postings.get(term, ()):
                out[doc_idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[doc_idx])
        return out

    def top_k(self, query_tokens: Sequence[str], k: int) -> list[tuple[int, float]]:
        """Best ``k`` (doc_index, score) pairs; documents with score 0 are excluded."""
        s = self.scores(query_tokens)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]

    def to_dict(self) -> dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "doc_len": self.doc_len.tolist(),
            "postings": self.postings,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BM25:
        bm = cls(k1=data["k1"], b=data["b"])
        bm.doc_len = np.array(data["doc_len"], dtype=np.float64)
        bm.n_docs = len(bm.doc_len)
        bm.avgdl = float(bm.doc_len.mean()) if bm.n_docs else 0.0
        bm.postings = {t: [(int(d), int(tf)) for d, tf in p] for t, p in data["postings"].items()}
        bm.idf = {t: bm._idf(len(p)) for t, p in bm.postings.items()}
        return bm
