"""Persistent vector storage with ChromaDB.

ChromaDB stores, for every chunk: an ID, its embedding vector, its text, and a
flat metadata dict. It builds an HNSW index over the vectors so a nearest-
neighbour search stays fast without comparing the query to every chunk.

Document-level information (filename, page count, chunk settings...) is
stored on every chunk's metadata instead of in a separate table. That keeps
ChromaDB the single source of truth: there is no second file that can get
out of sync with the vectors.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from rag_platform.models import Chunk

EMBEDDING_MODEL_KEY = "embedding_model"


class EmbeddingModelMismatchError(RuntimeError):
    """The collection was built with a different embedding model.

    Vectors from different models live in different "spaces" and cannot be
    compared, so mixing them would silently return wrong results.
    """


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk with its similarity to the query."""

    chunk: Chunk
    score: float  # cosine similarity: 1.0 = same direction, 0 = unrelated


@dataclass(frozen=True)
class IndexedDocument:
    """Summary of a document stored in the vector store."""

    doc_id: str
    filename: str
    file_type: str
    content_hash: str
    page_count: int
    num_chunks: int
    chunk_size: int
    chunk_overlap: int
    indexed_at: str  # ISO-8601 UTC timestamp

    @classmethod
    def from_metadata(cls, meta: dict[str, Any]) -> "IndexedDocument":
        return cls(**{field: meta[field] for field in cls.__dataclass_fields__})


class ChromaVectorStore:
    """Store and search chunk embeddings in a persistent ChromaDB collection."""

    def __init__(self, path: str | Path, collection_name: str, embedding_model: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self._collection_name = collection_name
        self.embedding_model = embedding_model
        self._revision = 0  # bumped on every write; lets caches detect changes
        self._collection = self._open_collection()

    def _open_collection(self):
        collection = self._client.get_or_create_collection(
            self._collection_name,
            # Cosine distance suits normalized sentence embeddings.
            configuration={"hnsw": {"space": "cosine"}},
            metadata={EMBEDDING_MODEL_KEY: self.embedding_model},
            embedding_function=None,  # we always supply our own vectors
        )
        # get_or_create silently ignores metadata for an existing collection,
        # so check explicitly that it was built with the same model.
        stored_model = (collection.metadata or {}).get(EMBEDDING_MODEL_KEY)
        if stored_model != self.embedding_model:
            raise EmbeddingModelMismatchError(
                f"Collection '{self._collection_name}' was built with '{stored_model}', "
                f"but the configured model is '{self.embedding_model}'. "
                "Clear the index and re-index your documents, or use a different collection."
            )
        return collection

    # ------------------------------------------------------------------ writes

    def add_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        document_metadata: dict[str, str | int] | None = None,
    ) -> None:
        """Insert (or overwrite, by chunk ID) chunks and their vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings.")
        if not chunks:
            return
        document_metadata = document_metadata or {}

        # ChromaDB limits how many records one call may write.
        batch = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            self._collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=embeddings[start : start + batch],
                documents=[c.text for c in part],
                metadatas=[{**document_metadata, **c.metadata()} for c in part],
            )
        self._revision += 1

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks of a document. Returns how many were deleted."""
        ids = self._collection.get(where={"doc_id": doc_id}, include=[])["ids"]
        if ids:
            self._collection.delete(ids=ids)
            self._revision += 1
        return len(ids)

    def clear(self) -> None:
        """Delete every document (drops and recreates the collection)."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._open_collection()
        self._revision += 1

    # ------------------------------------------------------------------- reads

    def signature(self) -> tuple[int, int]:
        """Changes whenever the stored chunks change.

        Combines this instance's write counter with the chunk count, so in-memory
        caches (like the keyword index) know when to rebuild.
        """
        return (self._revision, self.count())

    def get_embeddings(self, chunk_ids: Sequence[str]) -> dict[str, np.ndarray]:
        """Stored vectors for the given chunk IDs (avoids re-embedding text)."""
        if not chunk_ids:
            return {}
        result = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        return {
            id_: np.asarray(vec, dtype=np.float32)
            for id_, vec in zip(result["ids"], result["embeddings"], strict=True)
        }

    def count(self) -> int:
        """Total number of chunks stored."""
        return self._collection.count()

    def get_document(self, doc_id: str) -> IndexedDocument | None:
        result = self._collection.get(where={"doc_id": doc_id}, limit=1, include=["metadatas"])
        if not result["ids"]:
            return None
        return IndexedDocument.from_metadata(result["metadatas"][0])

    def list_documents(self) -> list[IndexedDocument]:
        """All indexed documents, newest first."""
        metadatas = self._collection.get(include=["metadatas"])["metadatas"]
        documents: dict[str, IndexedDocument] = {}
        for meta in metadatas:
            if meta["doc_id"] not in documents:
                documents[meta["doc_id"]] = IndexedDocument.from_metadata(meta)
        return sorted(documents.values(), key=lambda d: d.indexed_at, reverse=True)

    def get_chunks(self, doc_id: str | None = None) -> list[Chunk]:
        """Chunks in document order, optionally for one document only.

        Used by keyword search (Phase 4), which needs the raw text of all chunks.
        """
        where = {"doc_id": doc_id} if doc_id else None
        result = self._collection.get(where=where, include=["documents", "metadatas"])
        chunks = [
            _to_chunk(id_, text, meta)
            for id_, text, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]
        return sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index))

    def query(
        self, embedding: np.ndarray, top_k: int = 5, doc_ids: Sequence[str] | None = None
    ) -> list[SearchHit]:
        """Return the ``top_k`` chunks most similar to ``embedding``, best first."""
        if self.count() == 0:
            return []
        where = None
        if doc_ids:
            where = {"doc_id": {"$in": list(doc_ids)}}
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            # Chroma returns cosine *distance* (1 - similarity); convert back.
            SearchHit(chunk=_to_chunk(id_, text, meta), score=1.0 - float(dist))
            for id_, text, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]


def _to_chunk(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=meta["doc_id"],
        text=text,
        page_number=int(meta["page_number"]),
        chunk_index=int(meta["chunk_index"]),
        filename=meta["filename"],
    )
