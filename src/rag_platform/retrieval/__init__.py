"""Retrieval: find the chunks most relevant to a question.

Four interchangeable strategies share one interface (``Retriever``):
  semantic - embedding similarity (meaning)
  bm25     - keyword relevance (exact terms)
  tfidf    - classic keyword baseline (scikit-learn)
  hybrid   - semantic + BM25 fused with Reciprocal Rank Fusion (default)
"""

from rag_platform.config import Settings, get_settings
from rag_platform.embeddings import EmbeddingModel, get_embedder
from rag_platform.retrieval.base import RetrievalResult, Retriever, tokenize
from rag_platform.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_platform.retrieval.keyword import BM25Index, BM25Retriever, TfidfIndex, TfidfRetriever
from rag_platform.retrieval.semantic import SemanticRetriever
from rag_platform.vectorstore import ChromaVectorStore

RETRIEVAL_MODES = ("hybrid", "semantic", "bm25", "tfidf")


def build_retriever(
    mode: str | None = None,
    store: ChromaVectorStore | None = None,
    embedder: EmbeddingModel | None = None,
    settings: Settings | None = None,
    min_relevance: float | None = None,
    min_keyword_coverage: float | None = None,
) -> Retriever:
    """Create a retriever from settings. Threshold arguments override the settings."""
    settings = settings or get_settings()
    mode = mode or settings.retrieval_mode
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from {RETRIEVAL_MODES}.")
    if store is None:
        from rag_platform.indexing import build_vector_store

        store = build_vector_store(settings)
    threshold = settings.min_relevance if min_relevance is None else min_relevance
    coverage = (
        settings.min_keyword_coverage if min_keyword_coverage is None else min_keyword_coverage
    )

    if mode == "bm25":
        return BM25Retriever(store, top_k=settings.top_k)
    if mode == "tfidf":
        return TfidfRetriever(store, top_k=settings.top_k)

    embedder = embedder or get_embedder(settings)
    if mode == "semantic":
        return SemanticRetriever(store, embedder, settings.top_k, threshold)
    return HybridRetriever(
        store,
        embedder,
        top_k=settings.top_k,
        min_relevance=threshold,
        min_keyword_coverage=coverage,
        candidate_pool=settings.candidate_pool,
        rrf_k=settings.rrf_k,
        semantic_weight=settings.semantic_weight,
        keyword_weight=settings.keyword_weight,
    )


__all__ = [
    "RETRIEVAL_MODES",
    "BM25Index",
    "BM25Retriever",
    "HybridRetriever",
    "RetrievalResult",
    "Retriever",
    "SemanticRetriever",
    "TfidfIndex",
    "TfidfRetriever",
    "build_retriever",
    "reciprocal_rank_fusion",
    "tokenize",
]
