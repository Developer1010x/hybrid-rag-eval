# hybrid-rag-eval

A small, dependency-light **retrieval-augmented generation (RAG)** pipeline built from
first principles, plus an **evaluation harness** that measures whether each retrieval
technique actually helps.

* **Chunking**: fixed-size sliding window with overlap, or structure-aware (section- and
  sentence-bounded, with a `Title > Heading` context prefix). Configurable from the CLI.
* **Lexical retrieval**: BM25 implemented from scratch on an inverted index (no
  `rank_bm25`).
* **Dense retrieval**: `sentence-transformers/all-MiniLM-L6-v2` embeddings in a
  brute-force cosine index on NumPy, persisted with `np.save` (no vector database).
* **Hybrid**: BM25 and dense rankings fused with **Reciprocal Rank Fusion**.
* **Reranking (optional)**: cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` over
  the top 30 fused candidates.
* **Generation**: a local **Ollama** chat model when one is available; otherwise a clearly
  labelled **extractive fallback**. Answers cite chunk ids, and cited ids are checked
  against the retrieved set.
* **Evaluation**: recall@k, MRR@10 and nDCG@10 for `bm25` vs `dense` vs `hybrid` vs
  `hybrid_rerank`, on a bundled corpus and a labelled question set.

No LangChain, no LlamaIndex, no vector DB. The whole package is about 1,050 lines of
Python, docstrings included, that you can read in one sitting. [EXPLAINED.md](EXPLAINED.md) is a teaching walkthrough
covering the maths, a tour of each file, the trade-offs, and interview questions.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is fetched automatically).

```bash
make setup        # uv sync: install dependencies into .venv
make test         # unit tests (no model download needed)
make eval         # download models (175 MB, cached in ./.cache) and print the results tables
make ingest       # chunk + embed data/corpus into ./.index
make query Q="Why does my KV cache grow with longer prompts?"
make lint         # ruff check + ruff format --check
```

The CLI directly:

```bash
uv run hrag ingest --corpus data/corpus --strategy structured --size 120
uv run hrag ingest --strategy fixed --size 120 --overlap 30
uv run hrag query "How do I keep ordinary pods off GPU nodes?" --mode hybrid_rerank -k 5
uv run hrag query "..." --llm ollama --ollama-model llama3.2:3b   # fail if no LLM
uv run hrag query "..." --llm none                                # extractive only
uv run hrag eval --strategies fixed structured --size 120 --overlap 30
```

`--mode` is one of `bm25`, `dense`, `hybrid` or `hybrid_rerank`. `--llm auto` (the
default) uses Ollama if the server at `OLLAMA_HOST` (default `http://localhost:11434`)
has the requested model and it responds; otherwise it falls back and prints the reason.

The Makefile sets `HF_HOME=./.cache/huggingface`, so model weights stay inside the repo
directory (gitignored). If you call `uv run hrag` directly without that variable, the
Hugging Face default cache (`~/.cache/huggingface`) is used.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[data/corpus/*.md] --> B[corpus.py<br/>sections + spans]
        B --> C[chunking.py<br/>fixed or structured]
        C --> D[text.py tokenize] --> E[bm25.py<br/>inverted index]
        C --> F[models.Embedder<br/>MiniLM-L6] --> G[vector_index.py<br/>NumPy cosine]
        E & G --> H[(.index/<br/>chunks.jsonl, bm25.json,<br/>vectors.npy, meta.json)]
    end
    subgraph Query
        Q[question] --> R1[BM25 top 30]
        Q --> R2[dense top 30]
        R1 & R2 --> F2[fusion.py<br/>RRF k=60]
        F2 --> RR[models.Reranker<br/>cross-encoder, optional]
        F2 --> K[top k chunks]
        RR --> K
        K --> GEN[generate.py<br/>Ollama or extractive fallback]
        GEN --> ANS[answer with chunk-id citations<br/>+ citation check]
    end
    H -.-> R1 & R2
```

Evaluation (`evaluate.py`) builds an in-memory index per chunking strategy, runs every
question through every mode, and scores the ranked chunks against gold **section**
labels (a chunk is relevant if it overlaps a gold section by at least 100 characters).
Because labels are sections rather than chunk ids, the same question file works for any
chunking configuration.

## Results

Produced by `make eval` (copied unedited from `results/results.md`). Corpus: 10 original
technical documents, about 3,200 words. Question set: 32 hand-written questions, 14
phrased with the document's own vocabulary (`lexical`) and 18 paraphrased to avoid it
(`paraphrase`). Chunk size 120 words. Run on an Apple M4 laptop; latency is the median
per query and includes query embedding and, for rerank, 30 cross-encoder pairs.

### Chunking: fixed (size=120, overlap=30)

32 questions, 40 chunks.

| mode | recall@1 | recall@3 | recall@5 | mrr@10 | ndcg@10 | p50 ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.906 | 0.938 | 1.000 | 0.929 | 0.904 | 0.0 |
| dense | 0.875 | 0.969 | 0.969 | 0.927 | 0.941 | 26.3 |
| hybrid | 0.906 | 1.000 | 1.000 | 0.948 | 0.929 | 22.7 |
| hybrid_rerank | 0.938 | 1.000 | 1.000 | 0.969 | 0.951 | 412.7 |

| mode | MRR@10 lexical | MRR@10 paraphrase |
|---|---|---|
| bm25 | 1.000 (n=14) | 0.874 (n=18) |
| dense | 0.964 (n=14) | 0.898 (n=18) |
| hybrid | 1.000 (n=14) | 0.907 (n=18) |
| hybrid_rerank | 1.000 (n=14) | 0.944 (n=18) |

### Chunking: structured (size=120)

32 questions, 43 chunks.

| mode | recall@1 | recall@3 | recall@5 | mrr@10 | ndcg@10 | p50 ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.906 | 0.969 | 0.969 | 0.938 | 0.946 | 0.0 |
| dense | 0.906 | 0.969 | 1.000 | 0.940 | 0.955 | 27.8 |
| hybrid | 0.938 | 0.969 | 0.969 | 0.957 | 0.967 | 28.1 |
| hybrid_rerank | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 189.9 |

| mode | MRR@10 lexical | MRR@10 paraphrase |
|---|---|---|
| bm25 | 1.000 (n=14) | 0.889 (n=18) |
| dense | 1.000 (n=14) | 0.894 (n=18) |
| hybrid | 1.000 (n=14) | 0.923 (n=18) |
| hybrid_rerank | 1.000 (n=14) | 1.000 (n=18) |

The retrieval metrics were identical across two consecutive `make eval` runs (the
pipeline is deterministic). The latency column was not: the first run measured 558.5
and 594.6 ms p50 for `hybrid_rerank`, so treat latency as an order-of-magnitude figure
only. A BM25 p50 of "0.0" means under 0.05 ms on this tiny index.

### What the numbers say, and what they don't

* **Every method is already near the ceiling.** With 40 chunks and 32 questions, one
  question equals about 3 points of recall@1. Most differences above are one or two
  questions, which is within noise. This benchmark is a **regression test and a
  teaching tool**, not evidence of how these methods rank on real data.
* **The pattern does match the theory.** On lexical questions BM25 is never beaten;
  on paraphrased questions BM25 has the lowest MRR with both chunking strategies, hybrid
  beats both single retrievers, and the cross-encoder lifts paraphrase MRR the most (0.923 to 1.000
  with structured chunks).
* **Rerank costs about 7–18x the latency** of hybrid retrieval in exchange for those
  gains (30 cross-encoder forward passes per query).
* **Structured chunking helps nDCG.** For all four modes, nDCG@10 is higher with
  structured chunks than with fixed windows (for example, BM25 0.946 vs 0.904).
  Fixed windows straddle section boundaries, so their top results more often mix in
  half-relevant text.
* **One hard question shows the failure mode.** `q06` ("Why can't you simply delete
  entries from the structure, and what variant allows it?") never names its subject.
  With structured chunks, BM25 and hybrid miss the gold section in the top 5, and dense
  only ranks it 4th (per-question detail is in `results/eval_structured.json`). Only
  the cross-encoder puts it first. Underspecified user questions are where reranking, or query rewriting,
  earns its cost.

## Project layout

```
src/hybrid_rag_eval/
  corpus.py        load documents, record ## section spans
  chunking.py      ChunkConfig, fixed and structured chunkers
  text.py          tokenizer (lowercase, stopwords, crude plural folding)
  bm25.py          Okapi BM25 over an inverted index, JSON (de)serialisation
  vector_index.py  NumPy cosine index, np.save/np.load
  models.py        sentence-transformers bi-encoder and cross-encoder wrappers
  store.py         build/save/load an index directory
  fusion.py        Reciprocal Rank Fusion
  retriever.py     bm25 / dense / hybrid / hybrid_rerank
  generate.py      Ollama chat via urllib, extractive fallback, citation check
  metrics.py       recall@k, reciprocal rank, nDCG
  evaluate.py      question loading/validation, chunk labelling, metric aggregation
  cli.py           `hrag ingest | query | eval`
data/corpus/       10 original Markdown documents (written for this project)
data/eval/         questions.jsonl: 32 questions with gold doc#section labels
results/           output of `make eval` (results.md + per-question JSON)
docs/              requirements and design
tests/             pytest: chunker, BM25, RRF, metrics, index, eval data, fallback
```

## Limitations (honest list)

* **LLM generation was not exercised end to end on the machine that produced these
  results.** The `llama3.2:3b` model listed by the local Ollama install was missing its
  weights file, so the server answered `HTTP 400 "does not support chat"`. The code
  handled that as designed: `--llm auto` fell back to extractive answers and printed the
  reason, and `--llm ollama` exited with an error. The request format (`POST /api/chat`,
  `stream: false`, response at `message.content`) and the model listing via
  `GET /api/tags` were checked against that running server, but no generated answer is
  shown here. Run `ollama pull llama3.2:3b` and `ollama serve`, then
  `uv run hrag query "..." --llm ollama`, to try it.
* **No generation-quality metrics.** The harness evaluates retrieval only.
  Faithfulness and answer-correctness scoring (for example, LLM-as-judge or claim-level
  entailment) is not implemented.
* **Tiny, self-authored benchmark.** The same author wrote the documents, the questions
  and the labels, so the set is easier and more consistent than real user traffic. 32
  questions give wide confidence intervals.
* **Coarse relevance labels.** Section overlap of 100 or more characters counts as
  relevant, even if the overlapping text does not contain the answer sentence.
* **Scale.** Exact brute-force vector search and a pure-Python BM25 are fine for
  thousands of chunks, not millions (see EXPLAINED.md §5). Ingest rebuilds the whole
  index; there are no incremental updates.
* **Tokeniser.** English-only, with a crude plural-folding rule instead of a real
  stemmer.
* **Ollama embeddings are not supported.** No Ollama embedding model was installed, so
  only sentence-transformers embedding models are wired up (`--embed-model` accepts any
  sentence-transformers model id).

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Dependencies

Runtime: `numpy`, `sentence-transformers` (which brings in `torch` and `transformers`).
Dev: `pytest`, `ruff`. Ollama is called over HTTP with the standard library, so it adds
no Python dependency.

Models (both Apache-2.0, downloaded from the Hugging Face Hub on first use):
`sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L6-v2`.

## Licence

MIT (see [LICENSE](LICENSE)). The bundled corpus and questions are original to this
repository and covered by the same licence.
