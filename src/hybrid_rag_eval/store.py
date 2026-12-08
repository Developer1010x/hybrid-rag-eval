"""Build, save and load everything retrieval needs: chunks, BM25 and the vector index.

On-disk layout of an index directory::

    meta.json         chunk config, embedding model, counts
    chunks.jsonl      one Chunk per line
    bm25.json         BM25 parameters, document lengths and postings
    vectors.npy       float32 matrix, one L2-normalised row per chunk
    vector_ids.json   chunk id for each row
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, ChunkConfig, chunk_corpus
from .corpus import Document
from .models import Embedder
from .text import tokenize
from .vector_index import VectorIndex

FORMAT_VERSION = 1


@dataclass
class IndexStore:
    chunks: list[Chunk]
    bm25: BM25
    vectors: VectorIndex
    config: ChunkConfig
    embed_model: str

    @classmethod
    def build(cls, docs: list[Document], config: ChunkConfig, embedder: Embedder) -> IndexStore:
        chunks = chunk_corpus(docs, config)
        if not chunks:
            raise ValueError("corpus produced no chunks")
        texts = [c.indexed_text for c in chunks]
        bm25 = BM25().fit([tokenize(t) for t in texts])
        vectors = VectorIndex(embedder.embed(texts), [c.chunk_id for c in chunks])
        return cls(chunks, bm25, vectors, config, embedder.model_name)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "format_version": FORMAT_VERSION,
            "chunk_config": asdict(self.config),
            "embed_model": self.embed_model,
            "n_chunks": len(self.chunks),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c)) + "\n")
        (d / "bm25.json").write_text(json.dumps(self.bm25.to_dict()))
        self.vectors.save(d)
        return d

    @classmethod
    def load(cls, directory: str | Path) -> IndexStore:
        d = Path(directory)
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"no index at {d}; run `ingest` first")
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported index format: {meta.get('format_version')}")
        with (d / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        bm25 = BM25.from_dict(json.loads((d / "bm25.json").read_text()))
        vectors = VectorIndex.load(d)
        if vectors.ids != [c.chunk_id for c in chunks]:
            raise ValueError("vector ids do not match chunks; rebuild the index")
        return cls(chunks, bm25, vectors, ChunkConfig(**meta["chunk_config"]), meta["embed_model"])
