"""Model-free tests for the vector index, eval labelling and question loading."""

import json

import numpy as np
import pytest

from hybrid_rag_eval.chunking import ChunkConfig, chunk_corpus
from hybrid_rag_eval.corpus import load_corpus
from hybrid_rag_eval.evaluate import chunk_labels, load_questions
from hybrid_rag_eval.generate import _with_citations, extractive_answer
from hybrid_rag_eval.retriever import Hit
from hybrid_rag_eval.vector_index import VectorIndex


def test_vector_index_cosine_and_persistence(tmp_path):
    vecs = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    idx = VectorIndex(vecs * np.array([[5], [1], [2]]), ["a", "b", "c"])  # scale must not matter
    res = idx.search(np.array([1.0, 0.1]), k=2)
    assert [i for i, _ in res] == [0, 2]
    assert res[0][1] == pytest.approx(1 / np.sqrt(1.01), rel=1e-5)
    idx.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.ids == ["a", "b", "c"]
    assert loaded.search(np.array([0.0, 1.0]), k=1)[0][0] == 1


def test_bundled_corpus_and_questions_are_consistent():
    docs = load_corpus("data/corpus")
    questions = load_questions("data/eval/questions.jsonl", docs)
    assert len(docs) == 10 and len(questions) >= 30
    for strategy in ("fixed", "structured"):
        chunks = chunk_corpus(docs, ChunkConfig(strategy, 120, 30))
        by_id = {d.doc_id: d for d in docs}
        covered = set().union(*(chunk_labels(c, by_id[c.doc_id]) for c in chunks))
        # Every gold label must be reachable by at least one chunk.
        assert set().union(*(q.gold for q in questions)) <= covered


def test_unknown_gold_label_is_rejected(tmp_path):
    docs = load_corpus("data/corpus")
    bad = tmp_path / "q.jsonl"
    bad.write_text(json.dumps({"id": "x", "question": "?", "gold": ["nope#none"]}) + "\n")
    with pytest.raises(ValueError, match="unknown gold"):
        load_questions(bad, docs)


def test_extractive_fallback_cites_retrieved_chunks():
    docs = load_corpus("data/corpus")
    chunks = chunk_corpus(docs, ChunkConfig("structured", 120))
    hit = next(c for c in chunks if "Pushgateway" in c.text)
    text = extractive_answer("What is the Pushgateway for?", [Hit(hit, 1.0)])
    ans = _with_citations(text, "extractive-fallback", [Hit(hit, 1.0)])
    assert ans.cited == [hit.chunk_id] and not ans.invalid_citations
    assert "Pushgateway" in text


def test_answer_falls_back_when_ollama_unreachable(monkeypatch):
    from hybrid_rag_eval.generate import answer

    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens here
    docs = load_corpus("data/corpus")
    hit = Hit(chunk_corpus(docs, ChunkConfig("structured", 120))[0], 1.0)
    result = answer("What is Bloom filter?", [hit], llm="auto")
    assert result.method.startswith("extractive-fallback") and "not reachable" in result.method
    with pytest.raises(RuntimeError, match="Ollama unavailable"):
        answer("What is Bloom filter?", [hit], llm="ollama")
