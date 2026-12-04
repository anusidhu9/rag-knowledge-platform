"""Indexing pipeline: Document -> chunks -> embeddings -> vector store.

Avoiding repeated work
  Embedding is the slowest step (seconds per document on a CPU), so a document
  is skipped when the store already holds it *with the same settings*:
    * same bytes        -> same ``doc_id`` (SHA-256 content hash, Phase 2)
    * same chunk_size and chunk_overlap (otherwise the chunks would differ)
  The embedding model is checked once for the whole collection by the store.
  ``force=True`` re-indexes anyway.

Safe re-indexing
  New embeddings are computed *before* the old chunks are deleted, so if
  embedding fails the previously indexed version is still searchable.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from rag_platform.config import Settings, get_settings
from rag_platform.embeddings import EmbeddingModel, get_embedder
from rag_platform.ingestion import load_document, load_file
from rag_platform.models import Document
from rag_platform.processing import chunk_document
from rag_platform.vectorstore import ChromaVectorStore

IndexStatus = Literal["indexed", "reindexed", "skipped"]


@dataclass(frozen=True)
class IndexResult:
    doc_id: str
    filename: str
    status: IndexStatus
    num_chunks: int
    seconds: float
    message: str


class DocumentIndexer:
    """Indexes documents into a vector store, skipping unchanged ones."""

    def __init__(
        self,
        store: ChromaVectorStore,
        embedder: EmbeddingModel,
        settings: Settings | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.settings = settings or get_settings()

    def index_document(self, document: Document, force: bool = False) -> IndexResult:
        start = time.perf_counter()
        existing = self.store.get_document(document.doc_id)

        if existing and not force and self._settings_match(existing):
            note = (
                f" (same content as '{existing.filename}')"
                if existing.filename != document.filename
                else ""
            )
            return IndexResult(
                doc_id=document.doc_id,
                filename=existing.filename,
                status="skipped",
                num_chunks=existing.num_chunks,
                seconds=time.perf_counter() - start,
                message=f"Already indexed, unchanged{note}.",
            )

        chunks = chunk_document(document, self.settings)
        if not chunks:
            raise ValueError(f"'{document.filename}' produced no text chunks to index.")

        embeddings = self.embedder.embed_documents([c.text for c in chunks])

        if existing:
            self.store.delete_document(document.doc_id)
        self.store.add_chunks(chunks, embeddings, self._document_metadata(document, len(chunks)))

        status: IndexStatus = "reindexed" if existing else "indexed"
        seconds = time.perf_counter() - start
        return IndexResult(
            doc_id=document.doc_id,
            filename=document.filename,
            status=status,
            num_chunks=len(chunks),
            seconds=seconds,
            message=f"{status.capitalize()} {len(chunks)} chunks in {seconds:.1f}s.",
        )

    def index_file(self, path: str | Path, force: bool = False) -> IndexResult:
        return self.index_document(load_file(path, self.settings), force=force)

    def index_bytes(self, filename: str, data: bytes, force: bool = False) -> IndexResult:
        """Index an uploaded file (used by the API and UI)."""
        return self.index_document(load_document(filename, data, self.settings), force=force)

    def _settings_match(self, existing) -> bool:
        return (
            existing.chunk_size == self.settings.chunk_size
            and existing.chunk_overlap == self.settings.chunk_overlap
        )

    def _document_metadata(self, document: Document, num_chunks: int) -> dict[str, str | int]:
        return {
            "file_type": document.file_type,
            "content_hash": document.content_hash,
            "page_count": document.page_count,
            "num_chunks": num_chunks,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def build_vector_store(settings: Settings | None = None) -> ChromaVectorStore:
    settings = settings or get_settings()
    return ChromaVectorStore(
        settings.chroma_dir, settings.collection_name, settings.embedding_model
    )


def build_indexer(settings: Settings | None = None) -> DocumentIndexer:
    """Wire up the real components from settings."""
    settings = settings or get_settings()
    return DocumentIndexer(build_vector_store(settings), get_embedder(settings), settings)
