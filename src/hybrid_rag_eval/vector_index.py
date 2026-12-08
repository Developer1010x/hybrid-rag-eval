"""A brute-force cosine-similarity index on a NumPy matrix, persisted with np.save.

Rows are L2-normalised once at build time, so cosine similarity is a single
matrix-vector product. Exact search is O(N * d) per query, which is fine up to a few
hundred thousand vectors on one machine; beyond that you would want an ANN index.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


class VectorIndex:
    def __init__(self, vectors: np.ndarray, ids: list[str]) -> None:
        if vectors.ndim != 2 or len(vectors) != len(ids):
            raise ValueError("vectors must be 2-D with one row per id")
        self.vectors = l2_normalize(vectors.astype(np.float32))
        self.ids = list(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.vectors @ l2_normalize(query.astype(np.float32).reshape(-1))
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "vector_ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, directory: str | Path) -> VectorIndex:
        d = Path(directory)
        vectors = np.load(d / "vectors.npy", allow_pickle=False)
        ids = json.loads((d / "vector_ids.json").read_text())
        return cls(vectors, ids)
