"""Thin wrappers around sentence-transformers so the rest of the code never imports
torch directly (and tests that don't need a model stay fast)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Embedder:
    """Bi-encoder: maps each text independently to a fixed-size vector."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )


class Reranker:
    """Cross-encoder: reads (query, passage) together and outputs a relevance score."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name, device=device)

    def score(self, query: str, passages: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        pairs = [(query, p) for p in passages]
        return self._model.predict(
            pairs, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True
        )
