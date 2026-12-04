"""Shared data models passed between pipeline stages.

These are plain dataclasses: lightweight, typed, and easy to inspect in tests.
The flow is:  raw file -> Document (pages of text) -> list[Chunk]
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Page:
    """Text of one page. TXT files are treated as a single page (page 1)."""

    number: int  # 1-based, as shown to users in citations
    text: str


@dataclass(frozen=True)
class Document:
    """A loaded document: its pages plus identifying metadata."""

    doc_id: str  # derived from the content hash, so identical files share an ID
    filename: str
    file_type: str  # "pdf" or "txt"
    content_hash: str  # SHA-256 of the raw bytes; lets Phase 3 skip unchanged files
    pages: list[Page]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage of a document, with everything needed to cite it."""

    chunk_id: str  # deterministic: f"{doc_id}-p{page}-c{index}"
    doc_id: str
    text: str
    page_number: int
    chunk_index: int  # position of the chunk within its document
    filename: str

    def metadata(self) -> dict[str, str | int]:
        """Flat metadata dict, the format vector stores such as ChromaDB expect."""
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }
