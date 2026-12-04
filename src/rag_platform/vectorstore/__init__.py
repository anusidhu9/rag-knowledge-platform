"""Vector store: persistent storage and similarity search over chunk embeddings."""

from rag_platform.vectorstore.chroma_store import (
    ChromaVectorStore,
    EmbeddingModelMismatchError,
    IndexedDocument,
    SearchHit,
)

__all__ = ["ChromaVectorStore", "EmbeddingModelMismatchError", "IndexedDocument", "SearchHit"]
