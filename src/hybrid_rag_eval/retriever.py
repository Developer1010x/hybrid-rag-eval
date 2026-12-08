"""Four retrieval modes over one IndexStore:

* ``bm25``          lexical only
* ``dense``         embedding cosine similarity only
* ``hybrid``        BM25 and dense candidate lists fused with RRF
* ``hybrid_rerank`` hybrid candidates re-scored by a cross-encoder
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .chunking import Chunk
from .fusion import reciprocal_rank_fusion
from .models import Embedder, Reranker
from .store import IndexStore
from .text import tokenize

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self,
        store: IndexStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
    ) -> None:
        if embedder.model_name != store.embed_model:
            raise ValueError(
                f"index was built with {store.embed_model!r}, query embedder is {embedder.model_name!r}"
            )
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def _bm25(self, query: str, n: int) -> list[tuple[int, float]]:
        return self.store.bm25.top_k(tokenize(query), n)

    def _dense(self, query: str, n: int) -> list[tuple[int, float]]:
        return self.store.vectors.search(self.embedder.embed([query])[0], n)

    def _hybrid(self, query: str, n: int) -> list[tuple[int, float]]:
        lexical = [i for i, _ in self._bm25(query, self.candidates)]
        semantic = [i for i, _ in self._dense(query, self.candidates)]
        return reciprocal_rank_fusion([lexical, semantic], k=self.rrf_k)[:n]

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
        if mode == "bm25":
            ranked = self._bm25(query, k)
        elif mode == "dense":
            ranked = self._dense(query, k)
        elif mode == "hybrid":
            ranked = self._hybrid(query, k)
        elif mode == "hybrid_rerank":
            if self.reranker is None:
                raise ValueError("hybrid_rerank needs a Reranker")
            pool = [i for i, _ in self._hybrid(query, self.candidates)]
            scores = self.reranker.score(query, [self.store.chunks[i].indexed_text for i in pool])
            ranked = sorted(zip(pool, map(float, scores), strict=True), key=lambda p: -p[1])[:k]
        else:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        return [Hit(self.store.chunks[i], s) for i, s in ranked]
