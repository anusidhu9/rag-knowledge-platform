"""Processing: clean extracted text and split it into chunks with metadata."""

from rag_platform.processing.chunking import chunk_document, split_text
from rag_platform.processing.cleaning import clean_text

__all__ = ["chunk_document", "clean_text", "split_text"]
