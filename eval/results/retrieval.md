## Retrieval results (k=5, 63 answerable questions, relevance filter off)

| Method | Hit@1 | Hit@5 | MRR | Recall@5 | Precision@5 | nDCG@5 | Median latency |
|---|---|---|---|---|---|---|---|
| hybrid | 0.905 | 1.000 | 0.952 | 1.000 | 0.222 | 0.963 | 11 ms |
| semantic | 0.921 | 1.000 | 0.958 | 1.000 | 0.222 | 0.965 | 8 ms |
| bm25 | 0.921 | 0.984 | 0.952 | 0.984 | 0.219 | 0.959 | 1 ms |
| tfidf | 0.921 | 0.984 | 0.952 | 0.984 | 0.219 | 0.957 | 1 ms |

### Hit@5 by question type

| Method | distractor | keyword | multi_doc | paraphrase |
|---|---|---|---|---|
| hybrid | 1.00 | 1.00 | 1.00 | 1.00 |
| semantic | 1.00 | 1.00 | 1.00 | 1.00 |
| bm25 | 1.00 | 1.00 | 1.00 | 0.97 |
| tfidf | 1.00 | 1.00 | 1.00 | 0.97 |

### Hybrid vs. other methods (paired bootstrap, 95% interval)

| Comparison | Mean difference | 95% interval |
|---|---|---|
| hybrid-semantic mrr | -0.005 | [-0.024, +0.008] |
| hybrid-semantic recall@k | +0.000 | [+0.000, +0.000] |
| hybrid-bm25 mrr | +0.000 | [-0.048, +0.048] |
| hybrid-bm25 recall@k | +0.016 | [+0.000, +0.048] |
| hybrid-tfidf mrr | +0.000 | [-0.048, +0.048] |
| hybrid-tfidf recall@k | +0.016 | [+0.000, +0.048] |

### Relevance filter as configured (min_relevance=0.25, min_keyword_coverage=0.6)

| Method | Answerable: relevant chunk kept | Unanswerable: rejected |
|---|---|---|
| hybrid | 63/63 | 3/13 |
| semantic | 59/63 | 3/13 |
| bm25 | 62/63 | 2/13 |
| tfidf | 62/63 | 2/13 |
