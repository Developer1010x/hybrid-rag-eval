# EXPLAINED — how this project works and why

A teaching walkthrough of every moving part in `hybrid-rag-eval`. Read it top to
bottom once, then use the source tour as a map while reading the code.

---

## 1. What RAG is, in one paragraph

A language model only knows what was in its training data, and it will confidently
invent details it does not know. **Retrieval-Augmented Generation (RAG)** fixes this by
splitting the job in two:

1. **Retrieve**: find the few passages in *your* documents most likely to contain
   the answer.
2. **Generate**: give those passages to the model and tell it to answer *only* from
   them, citing which passage each claim came from.

Many RAG failures come from step 1: if the right passage is not retrieved, the
generator cannot use it. That is why this project spends most of its code on retrieval
and on **measuring** retrieval. Generation is a thin layer at the end.

```
question ──► retrieve top-k chunks ──► prompt = instructions + chunks + question ──► LLM ──► answer [chunk-ids]
```

---

## 2. Why each component exists

### 2.1 Chunking: why not embed whole documents?

* Embedding models have an input limit (all-MiniLM-L6-v2 truncates at 256 word-pieces,
  roughly 190 English words). Text past the limit is silently ignored.
* One vector for a whole document averages many topics together, so it matches none of
  them well.
* The LLM's context window is limited and costs time; you want to pass *the paragraph
  that answers*, not ten pages.

So documents are cut into **chunks** of about 100–200 words. Two strategies are in
`chunking.py`:

| Strategy | How | Pros | Cons |
|---|---|---|---|
| `fixed` | sliding window of `size` words, step `size - overlap` | trivial, works on any text, predictable sizes | cuts sentences and mixes the end of one section with the start of the next |
| `structured` | never crosses a `##` heading; packs whole sentences up to `size` words; prefixes `Title > Heading` | chunks are about one topic; the heading adds context words | depends on the documents having structure; chunk sizes vary |

**Overlap** in the fixed strategy exists so that a sentence cut at a window edge
appears whole in at least one chunk. The cost is duplicated text: more chunks, more
storage, and near-duplicate results.

The **context prefix** ("Raft Consensus > Leader Election") matters more than it
looks: a chunk saying "it increments its term and asks for votes" never says "Raft".
With the prefix, a query that mentions Raft can match it.

### 2.2 BM25: lexical (keyword) retrieval

BM25 scores a chunk by how many query words it contains, weighted by how *rare* those
words are, with diminishing returns for repetition and a correction for long chunks.

It is excellent at exact terms: names, error codes, acronyms like `AIMD`,
`Pushgateway`, `CNAME`. It fails at **vocabulary mismatch**: "accelerator memory" does
not match "GPU memory", and "alias record" does not match "CNAME".

### 2.3 Dense embeddings: semantic retrieval

A **bi-encoder** (here `all-MiniLM-L6-v2`, 384 dimensions) maps any text to a vector
so that texts with similar meaning land close together. The query and every chunk
are embedded separately; retrieval is "find the chunk vectors with the highest cosine
similarity to the query vector".

It handles paraphrase and synonyms well. It is weaker on rare exact tokens (product
names, numbers, IDs), because the model may never have learned a useful meaning for
them, and because one vector must summarise the whole chunk.

### 2.4 Hybrid retrieval and Reciprocal Rank Fusion

BM25 and dense retrieval fail on *different* questions, so combining them usually
beats either one. The problem is combining their **scores**: BM25 scores are unbounded
(5.2? 17.9?), cosine similarities sit in [-1, 1], and both distributions change from
query to query. Adding them directly needs per-query normalisation and tuned weights.

**RRF ignores scores and uses only ranks**, which are always comparable. A chunk that
is near the top of both lists beats a chunk that is first in one list and absent from
the other. There is nothing to tune except `k` (default 60).

### 2.5 Cross-encoder reranking

A bi-encoder never sees the query and the chunk *together*: it compresses each
separately, then compares vectors. A **cross-encoder** (here
`ms-marco-MiniLM-L6-v2`) reads `[query] [SEP] [chunk]` as one input, so attention can
connect query words to chunk words directly. That is much more accurate, but there is
no vector to pre-compute: every (query, chunk) pair is a full model forward pass at
query time.

So it is used as a second stage: cheap retrieval narrows the corpus to ~30 candidates,
and the cross-encoder re-orders only those. Rerank can only re-order; **it cannot
recover a chunk that the first stage missed**.

### 2.6 Generation with citations

`generate.py` puts each retrieved chunk in the prompt with its id, e.g.
`[raft-consensus::001] ...`, and instructs the model to cite ids after each sentence.
After generation the code extracts every cited id and checks that it was actually in
the retrieved set; a citation to an id that was not provided is a hallucinated
citation and is reported as a warning.

If Ollama is not running, or the requested model is not installed, an **extractive
fallback** returns the retrieved sentences with the most query-word overlap, each with
its chunk id, and the output is labelled `extractive-fallback` so nobody mistakes it
for an LLM answer.

---

## 3. The maths

### 3.1 BM25

For query `Q` with terms `q1..qn` and chunk `D`:

```
score(D, Q) = Σ_i  IDF(q_i) · tf(q_i, D) · (k1 + 1)
                   ─────────────────────────────────────────────
                   tf(q_i, D) + k1 · (1 − b + b · |D| / avgdl)

IDF(q) = ln( (N − df(q) + 0.5) / (df(q) + 0.5) + 1 )
```

* `tf(q, D)`: how many times term `q` occurs in chunk `D`.
* `df(q)`: how many chunks contain `q`; `N`: number of chunks.
* `|D|`: chunk length in tokens; `avgdl`: average chunk length.
* **IDF** rewards rare terms. A term in every chunk tells you nothing. The `+ 1` inside
  the log (Lucene's variant) keeps IDF positive even for very common terms; the
  original Robertson formula can go negative.
* **k1** (here 1.5) controls **term-frequency saturation**. As `tf → ∞` the fraction
  tends to `k1 + 1`, so the 10th occurrence adds far less than the 1st. With `k1 = 0`,
  only presence or absence counts.
* **b** (here 0.75) controls **length normalisation**. With `b = 1`, a chunk twice the
  average length needs roughly twice the occurrences to score the same; with `b = 0`,
  length is ignored. `test_length_normalisation` checks both extremes.

Worked example (from `tests/test_bm25.py`): 3 chunks, term `bit` occurs twice in a
5-token chunk, `df = 1`, `avgdl = 4`, `k1 = 1.2`, `b = 0.75`:

```
IDF  = ln((3 − 1 + 0.5)/(1 + 0.5) + 1) = ln(2.667) ≈ 0.981
norm = 1.2 · (1 − 0.75 + 0.75 · 5/4)   = 1.425
score = 0.981 · 2 · 2.2 / (2 + 1.425)   ≈ 1.260
```

### 3.2 Cosine similarity

```
cos(u, v) = (u · v) / (‖u‖ · ‖v‖)
```

`vector_index.py` divides every row by its length once at build time, so at query time
cosine is just one matrix–vector product `V @ q` over all chunks.

### 3.3 Reciprocal Rank Fusion

```
RRF(d) = Σ_{r ∈ rankings}  1 / (k + rank_r(d))          rank starts at 1
```

With `k = 60`: rank 1 gives 1/61 ≈ 0.0164, rank 2 gives 0.0161, rank 10 gives 0.0143.
A chunk ranked 2nd by BM25 **and** 2nd by dense gets 0.0323, which beats a chunk ranked
1st by only one retriever (0.0164). Agreement wins. A large `k` flattens the curve so
that no single list dominates; `k = 0` makes the top rank count heavily (1, 1/2, 1/3...).
The value 60 comes from the original paper (Cormack, Clarke & Buettcher, SIGIR 2009),
where it worked well across collections.

### 3.4 Evaluation metrics

Gold labels are document **sections** (`dns-resolution#caching-and-ttl`). A chunk is
**relevant** if it overlaps a gold section by at least 100 characters (or covers the
whole section, if the section is shorter). Labelling by section rather than by chunk id
means one question file works for every chunking strategy.

* **Recall@k**: fraction of gold sections covered by the top k chunks.
  `|gold ∩ covered(top k)| / |gold|`. "Did the answer make it into the context window at
  all?" This is the metric that matters most for RAG, because the LLM sees exactly the
  top k.
* **MRR@k** (Mean Reciprocal Rank): for each question, `1 / rank` of the first relevant
  chunk (0 if none in the top k), averaged over questions. Rank 1 gives 1.0, rank 2
  gives 0.5, rank 3 gives 0.33. It rewards putting the best hit first.
* **nDCG@k** (normalised Discounted Cumulative Gain), with binary relevance:

  ```
  DCG@k  = Σ_{i=1..k}  rel_i / log2(i + 1)
  IDCG@k = DCG of the ideal ranking = Σ_{i=1..min(k, R)} 1 / log2(i + 1)
  nDCG@k = DCG@k / IDCG@k                       (R = relevant chunks in the index)
  ```

  Unlike MRR it credits *every* relevant chunk, discounted by position, and normalises
  so that 1.0 means "all relevant chunks in the best possible positions". When a
  section is split into several chunks, nDCG shows whether the retriever found all of
  them.

---

## 4. Guided tour of the source

All code is in `src/hybrid_rag_eval/`. Read it in this order.

| File | What it does | Things to notice |
|---|---|---|
| `corpus.py` | Loads `.md`/`.txt` files and records each `##` section as a character span. | Sections tile the document exactly; text before the first `##` is the `intro` section. |
| `chunking.py` | `ChunkConfig` plus the `fixed` and `structured` strategies. | Every `Chunk` keeps `start`/`end` offsets into the source, so `doc.text[start:end] == chunk.text` (a test enforces this). `indexed_text` = context prefix + text is what gets indexed. |
| `text.py` | Tokeniser: lowercase, alphanumeric runs, stopword removal, crude plural folding. | The same tokeniser must be used at index time and query time; if they differ, BM25 silently fails. |
| `bm25.py` | BM25 from scratch over an inverted index (`term → [(chunk, tf)]`). | Scoring walks only the postings for the query terms, not every chunk. Chunks with score 0 are dropped so they cannot sneak into RRF. |
| `vector_index.py` | Brute-force cosine index on a NumPy matrix; `np.save`/`np.load`. | `np.argpartition` finds the top k in O(N) before sorting only those k. `allow_pickle=False` on load, so a tampered index file cannot execute code. |
| `models.py` | Thin wrappers for the sentence-transformers bi-encoder and cross-encoder. | Imports are inside the constructors, so the tests that need no model never load PyTorch. |
| `store.py` | `IndexStore`: builds chunks, BM25 and vectors together; saves and loads an index directory. | `meta.json` records the embedding model. `Retriever` refuses to query an index with a different model, because vectors from two models are not comparable. |
| `fusion.py` | Reciprocal Rank Fusion, about 15 lines. | Ties break by first appearance, so results are deterministic. |
| `retriever.py` | The four modes: `bm25`, `dense`, `hybrid`, `hybrid_rerank`. | Hybrid fuses the top 30 from each retriever; rerank re-scores the top 30 fused candidates. |
| `generate.py` | Ollama chat call via the standard library (`urllib`), extractive fallback, citation check. | No HTTP library dependency. `OLLAMA_HOST` is honoured. `temperature: 0` for repeatable answers. |
| `metrics.py` | Recall@k, reciprocal rank, DCG and nDCG. | Pure functions on lists of booleans and sets, so they are easy to unit test. |
| `evaluate.py` | Loads and validates questions, labels chunks by section overlap, runs every mode, aggregates the metrics. | Gold labels that do not exist in the corpus raise an error instead of quietly scoring 0. A warm-up query keeps model loading out of the latency numbers. |
| `cli.py` | `hrag ingest | query | eval`. | `eval` builds indexes in memory for each chunking strategy and writes `results/results.md` plus a JSON file with per-question results. |

Tests (`tests/`) cover the chunker, BM25 (including a hand-computed score), RRF, the
metrics, the vector index round-trip, the consistency of the bundled corpus and
question set, and the citation check in the extractive fallback. None of them needs a
model download, so `make test` runs in about a second.

---

## 5. Design trade-offs (and what I would change at scale)

* **Brute-force NumPy instead of a vector database.** Exact search, zero
  infrastructure, and the whole index is three files. It is O(N·d) per query: about
  1M × 384 floats ≈ 1.5 GB of RAM and tens of milliseconds per query on a CPU. Past
  that, use an ANN index (HNSW via FAISS, hnswlib, pgvector or a managed vector DB) and
  accept approximate recall in exchange for speed.
* **BM25 in pure Python.** Fine for thousands of chunks. For millions, use a real
  inverted index (Lucene/OpenSearch/Tantivy) with compressed postings and block-max
  WAND for early termination.
* **Whole-index rebuild on ingest.** Simple and always consistent. Incremental updates
  would need stable chunk ids, tombstones for deletes, and a re-computation of BM25
  document frequencies.
* **RRF instead of a learned or weighted score combination.** No tuning and robust,
  but it throws away score magnitude: a BM25 "perfect match" and a "barely matched"
  result at the same rank count the same. Weighted RRF (`weights=` is supported) or a
  learned fusion is the next step once you have enough labelled data.
* **Small local models.** MiniLM-L6 is fast on a laptop CPU but much weaker than
  current larger embedding models. The `--embed-model` flag accepts any
  sentence-transformers model id; the index records which one was used.
* **Section-overlap relevance labels.** Cheap to write and independent of chunking, but
  coarse: a chunk that overlaps the right section by 100 characters may still miss the
  actual answer sentence. Answer-span labels would be stricter.
* **A tiny, self-written evaluation set.** 10 documents and 32 questions, written by the
  same person who wrote the documents. That makes it useful for comparing methods on
  the same data and for catching regressions, **not** for claiming absolute quality.
  The confidence intervals on 32 questions are wide; differences of a few points are
  noise.

---

## 6. Ten likely interview questions

**1. Why use hybrid retrieval instead of just embeddings?**
Dense and lexical retrieval fail on different queries. Embeddings handle paraphrase
("accelerator memory" vs "GPU memory") but can miss rare exact tokens like error codes,
product names, IDs or acronyms, which BM25 matches exactly. Fusing them is cheap and
usually raises recall, especially on enterprise data full of identifiers.

**2. Why RRF rather than adding normalised scores?**
BM25 and cosine scores live on different, query-dependent scales. Min-max
normalisation is sensitive to outliers and the weight needs tuning. RRF uses only
ranks, has one insensitive parameter (k = 60), and is a strong baseline that is hard to
beat without labelled training data.

**3. Bi-encoder vs cross-encoder?**
A bi-encoder embeds query and document separately, so document vectors are computed
once offline and search is a fast nearest-neighbour lookup. A cross-encoder reads the
pair together and is more accurate, but needs one forward pass per pair at query time,
so it can only re-rank a short candidate list. The standard pattern is to retrieve
with a bi-encoder (plus BM25), then rerank with a cross-encoder.

**4. How do you choose chunk size?**
Bound it from above by the embedding model's token limit and the LLM's context
budget (k × chunk size). Smaller chunks give more precise matches but lose context;
larger chunks keep context but dilute the embedding and waste prompt tokens. Respect
document structure where it exists, add a title/heading prefix, then **measure**
recall@k on a labelled set for a few sizes, which is exactly what `hrag eval` is for.

**5. How do you evaluate a RAG system?**
Separately for each stage. Retrieval: recall@k, MRR and nDCG against labelled
question → passage pairs. Generation: faithfulness (is every claim supported by the
cited context?), answer correctness against a reference, and citation validity. Then
end to end on real user questions. Start with retrieval: if recall@k is low, no prompt
engineering will fix the answers.

**6. What do recall@k, MRR and nDCG each tell you?**
Recall@k: did the answer reach the context window at all. MRR: how high the first good
hit is, which matters when you pass few chunks or show one result. nDCG: the quality of
the whole ranking, crediting every relevant chunk with a log-position discount and
normalised so 1.0 is perfect.

**7. What do BM25's k1 and b do?**
k1 sets term-frequency saturation (how fast repeated occurrences stop adding score);
b sets how strongly scores are normalised by document length (0 = ignore length, 1 =
fully normalise). The usual defaults are k1 ≈ 1.2–2.0 and b = 0.75.

**8. How would you scale this to 100 million chunks?**
Replace brute-force search with an ANN index (HNSW or IVF-PQ) sharded across nodes;
move BM25 to OpenSearch/Elasticsearch or a similar inverted-index engine; embed in
batches on GPUs with a queue for ingestion; serve the embedding and reranker models
behind a batched inference server; cache frequent query embeddings; and monitor
recall against a fixed golden set so that index or model changes cannot silently
degrade quality.

**9. How do you reduce hallucination in the generated answer?**
Retrieve well first (measured recall). Instruct the model to answer only from the
context and to say "I don't know" otherwise. Require citations and verify them
programmatically (this repo flags cited ids that were not retrieved). Use a low
temperature. For high-stakes use, add an automated faithfulness check that verifies
each claim against its cited passage.

**10. What happens when you change the embedding model?**
Every stored vector becomes invalid, because vectors from different models live in
different spaces. You must re-embed the whole corpus and swap the index atomically
(build the new one alongside, then switch), and re-run the evaluation before the
switch. This repo stores the model name in `meta.json` and refuses to query an index
with a mismatched embedder for exactly this reason.
