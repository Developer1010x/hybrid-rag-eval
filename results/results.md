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
