# hybrid-rag-eval: design

The theory and a file-by-file tour are in [EXPLAINED.md](../EXPLAINED.md). The architecture
diagram is in the [README](../README.md#architecture).

## Index directory

| File | Contents |
|---|---|
| `meta.json` | format version, chunk settings and embedding model |
| `chunks.jsonl` | one chunk per line, with its character span |
| `bm25.json` | parameters, document lengths and postings |
| `vectors.npy`, `vector_ids.json` | one normalised vector per chunk and its id |

Loading fails if the format version is unknown or the vector ids do not match the chunks.

## Query path

1. BM25 and cosine similarity each return their top 30 chunks.
2. Reciprocal Rank Fusion (`k = 60`) merges the two lists.
3. In `hybrid_rerank` mode, a cross-encoder re-scores the fused candidates.
4. With `--llm auto`, a local Ollama model writes the answer if it can; otherwise sentences with
   the most words in common with the question are quoted.
5. Cited chunk ids that were not retrieved are reported as a warning.

## Decisions and trade-offs

- Brute-force vector search: exact and simple, suitable for thousands of chunks.
- Fusion by rank, not by score: BM25 and cosine scores are on different scales.
- Evaluation rebuilds the index for each chunking strategy and keeps it in memory.
- An answer path that always says how it was produced, instead of failing silently.
