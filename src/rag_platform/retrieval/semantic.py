"""Semantic (dense) retrieval: nearest chunks in embedding space."""

from collections.abc import Sequence

from rag_platform.embeddings import EmbeddingModel
from rag_platform.retrieval.base import RetrievalResult
from rag_platform.vectorstore import ChromaVectorStore


class SemanticRetriever:
    """Embed the query and return the most similar chunks above a relevance threshold."""

    name = "semantic"

    def __init__(
        self,
        store: ChromaVectorStore,
        embedder: EmbeddingModel,
        top_k: int = 5,
        min_relevance: float = 0.0,
    ):
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.min_relevance = min_relevance

    def retrieve(
        self, query: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievalResult]:
        hits = self.store.query(self.embedder.embed_query(query), top_k or self.top_k, doc_ids)
        return [
            RetrievalResult(
                chunk=h.chunk, score=h.score, retriever=self.name, semantic_score=h.score
            )
            for h in hits
            if h.score >= self.min_relevance
        ]
