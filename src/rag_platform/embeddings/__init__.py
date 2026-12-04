"""Embeddings: turn text into normalized vectors that capture meaning."""

from rag_platform.embeddings.embedder import (
    EmbeddingModel,
    SentenceTransformerEmbedder,
    get_embedder,
)

__all__ = ["EmbeddingModel", "SentenceTransformerEmbedder", "get_embedder"]
