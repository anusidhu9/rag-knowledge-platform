## BEIR scifact: 300 test queries, 5183 documents (17339 chunks), document-level scores

| Method | nDCG@10 | Recall@10 | MRR@10 | Hit@1 | Time/query |
|---|---|---|---|---|---|
| hybrid | 0.705 | 0.845 | 0.667 | 0.567 | 23 ms |
| semantic | 0.689 | 0.830 | 0.648 | 0.557 | 19 ms |
| bm25 | 0.630 | 0.770 | 0.592 | 0.493 | 2 ms |
| tfidf | 0.573 | 0.727 | 0.528 | 0.410 | 5 ms |

| Comparison (paired bootstrap) | Mean difference | 95% interval |
|---|---|---|
| hybrid-semantic ndcg@10 | +0.016 | [-0.008, +0.039] |
| hybrid-bm25 ndcg@10 | +0.075 | [+0.049, +0.100] |
| hybrid-tfidf ndcg@10 | +0.132 | [+0.104, +0.160] |

Indexing time: 10.3 min (0 if already indexed).
