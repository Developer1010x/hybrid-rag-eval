# hybrid-rag-eval: requirements

This document describes what the project does.

## Purpose

To build a small retrieval-augmented generation pipeline from first principles and measure
whether each retrieval technique helps.

## Users

- Someone learning how hybrid retrieval and reranking work.
- Someone who wants a small harness for comparing retrieval changes.

## Functional requirements

| ID | The program must | Where |
|---|---|---|
| F1 | load Markdown documents and cut them into chunks, by fixed window or by structure | `corpus.py`, `chunking.py` |
| F2 | build, save and load a BM25 index and a vector index | `bm25.py`, `vector_index.py`, `store.py` |
| F3 | retrieve by BM25, by embeddings, by their fusion, or with reranking | `retriever.py`, `fusion.py` |
| F4 | answer from the retrieved chunks with citations, and check the cited ids | `generate.py` |
| F5 | fall back to quoting sentences when Ollama cannot be used, and say why | `generate.py` |
| F6 | report recall@k, MRR@10, nDCG@10 and latency for every mode | `evaluate.py`, `metrics.py` |

The commands are `hrag ingest`, `hrag query` and `hrag eval`.

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | No orchestration framework and no vector database | dependencies in `pyproject.toml` |
| N2 | The unit tests need no model download | `make test` |
| N3 | Relevance labels do not depend on the chunking | labels name document sections |
| N4 | An index built with one embedding model is not queried with another | `retriever.py` |

## Environment

Python 3.12 through `uv`. Models are downloaded from the Hugging Face Hub on first use. Ollama
is optional.

## Out of scope

- Scoring the quality of generated answers.
- Approximate search and incremental index updates.
- Languages other than English.
