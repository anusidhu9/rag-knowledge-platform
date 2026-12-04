"""Hybrid retrieval: combine semantic and keyword rankings.

Why fuse rankings instead of scores?
  Cosine similarity (roughly 0-1) and BM25 (unbounded, depends on the corpus)
  are on incomparable scales, and their distributions shift from query to
  query. Reciprocal Rank Fusion (RRF) ignores raw scores and uses only each
  chunk's *position* in each list:

      rrf(chunk) = sum over lists of  weight / (k + rank)

  A chunk ranked highly by either method rises to the top; one ranked well by
  both rises furthest. k = 60 (from the original RRF paper, Cormack et al.,
  2009) damps the difference between, say, rank 1 and rank 2, so one list
  cannot dominate. RRF needs no training data, which suits a small project.

Relevance filtering
  RRF scores only say how chunks rank against each other, never whether any of
  them is actually relevant. Each candidate therefore gets two absolute
  signals, and is kept if EITHER passes its threshold:
    * semantic similarity >= ``min_relevance`` (cosine, from stored vectors)
    * keyword coverage    >= ``min_keyword_coverage`` (IDF-weighted share of
      the query's keywords present in the chunk)
  Both are needed: on the sample corpus, exact-term queries such as
  "Aldus Manutius" have a cosine similarity of only 0.15 to the passage that
  contains the name, while their keyword coverage is 1.0. Filtering lets the
  RAG pipeline say "not enough information" instead of answering from
  unrelated text. See docs/methodology.md for the calibration.
"""

from collections import defaultdict
from collections.abc import Sequence

from rag_platform.embeddings import EmbeddingModel
from rag_platform.retrieval.base import RetrievalResult
from rag_platform.retrieval.keyword import BM25Retriever
from rag_platform.vectorstore import ChromaVectorStore


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> dict[str, float]:
    """Fuse ranked ID lists (best first) into one score per ID.

    >>> scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    >>> sorted(scores, key=scores.get, reverse=True)
    ['b', 'a', 'c']
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            fused[item] += weight / (k + rank)
    return dict(fused)


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        store: ChromaVectorStore,
        embedder: EmbeddingModel,
        keyword: BM25Retriever | None = None,
        top_k: int = 5,
        min_relevance: float = 0.0,
        min_keyword_coverage: float = 0.6,
        candidate_pool: int = 20,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ):
        self.store = store
        self.embedder = embedder
        self.keyword = keyword or BM25Retriever(store)
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.min_keyword_coverage = min_keyword_coverage
        self.candidate_pool = candidate_pool
        self.rrf_k = rrf_k
        self.weights = (semantic_weight, keyword_weight)

    def retrieve(
        self, query: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievalResult]:
        top_k = top_k or self.top_k
        pool = max(self.candidate_pool, top_k)

        query_vector = self.embedder.embed_query(query)
        semantic_hits = self.store.query(query_vector, pool, doc_ids)
        keyword_hits = self.keyword.retrieve(query, pool, doc_ids)

        fused = reciprocal_rank_fusion(
            [[h.chunk.chunk_id for h in semantic_hits], [h.chunk.chunk_id for h in keyword_hits]],
            k=self.rrf_k,
            weights=self.weights,
        )

        chunks = {h.chunk.chunk_id: h.chunk for h in semantic_hits}
        chunks.update({h.chunk.chunk_id: h.chunk for h in keyword_hits})
        semantic_scores = {h.chunk.chunk_id: h.score for h in semantic_hits}
        keyword_scores = {h.chunk.chunk_id: h.score for h in keyword_hits}

        # Keyword-only candidates: compute cosine similarity from stored vectors.
        missing = [cid for cid in fused if cid not in semantic_scores]
        for cid, vector in self.store.get_embeddings(missing).items():
            semantic_scores[cid] = float(vector @ query_vector)

        coverage = self.keyword.coverage(query, list(fused))

        results = [
            RetrievalResult(
                chunk=chunks[cid],
                score=score,
                retriever=self.name,
                semantic_score=semantic_scores.get(cid),
                keyword_score=keyword_scores.get(cid),
                keyword_coverage=coverage.get(cid, 0.0),
            )
            for cid, score in fused.items()
            if semantic_scores.get(cid, -1.0) >= self.min_relevance
            or coverage.get(cid, 0.0) >= self.min_keyword_coverage
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
