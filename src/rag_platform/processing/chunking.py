"""Split documents into overlapping chunks for retrieval.

Why chunk at all?
  * Embedding models have an input limit (all-MiniLM-L6-v2 reads ~256 tokens,
    roughly 1,000 characters) and represent short focused text best.
  * Retrieval should return the specific passage that answers a question,
    not a 40-page document.

Strategy: recursive splitting
  Split on the most meaningful boundary available first (paragraphs), and
  fall back to smaller boundaries (sentences, then words) only for pieces that
  are still too large. Pieces are then packed into chunks of at most
  ``chunk_size`` characters.

Overlap
  Each chunk repeats the last ~``chunk_overlap`` characters of the previous one,
  so a sentence near a boundary is fully present in at least one chunk.

Chunks never cross page boundaries, so every chunk has exactly one page
number to cite.
"""

import re

from rag_platform.config import Settings, get_settings
from rag_platform.models import Chunk, Document
from rag_platform.processing.cleaning import clean_text

# From most to least meaningful. "" means "cut at fixed character positions".
SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


def _split_keep_separator(text: str, separator: str) -> list[str]:
    """Split text after each separator, keeping it attached to the left piece.

    Joining the pieces with "" reproduces the original text exactly.
    """
    return [piece for piece in re.split(f"(?<={re.escape(separator)})", text) if piece]


def _merge_pieces(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack small pieces into chunks, carrying overlap between chunks."""
    chunks: list[str] = []
    window: list[str] = []
    window_len = 0

    for piece in pieces:
        if window and window_len + len(piece) > chunk_size:
            chunks.append("".join(window))
            # Drop pieces from the front until only the overlap remains
            # and the new piece fits.
            while window and (window_len > overlap or window_len + len(piece) > chunk_size):
                window_len -= len(window.pop(0))
        window.append(piece)
        window_len += len(piece)

    if window:
        chunks.append("".join(window))
    return chunks


def split_text(
    text: str, chunk_size: int, overlap: int, separators: tuple[str, ...] = SEPARATORS
) -> list[str]:
    """Recursively split ``text`` into chunks of at most ``chunk_size`` characters."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    # Use the first (most meaningful) separator that actually occurs in the text.
    for i, separator in enumerate(separators):
        if separator == "" or separator in text:
            remaining = separators[i + 1 :]
            break

    if separator == "":
        # No natural boundary left: cut at fixed positions, with overlap.
        step = max(chunk_size - overlap, 1)
        return [
            text[i : i + chunk_size]
            for i in range(0, len(text), step)
            if text[i : i + chunk_size].strip()
        ]

    small_pieces: list[str] = []
    chunks: list[str] = []
    for piece in _split_keep_separator(text, separator):
        if len(piece) <= chunk_size:
            small_pieces.append(piece)
            continue
        # This piece is too big on its own: flush what we have, then split it further.
        if small_pieces:
            chunks.extend(_merge_pieces(small_pieces, chunk_size, overlap))
            small_pieces = []
        chunks.extend(split_text(piece, chunk_size, overlap, remaining))
    if small_pieces:
        chunks.extend(_merge_pieces(small_pieces, chunk_size, overlap))

    return [c.strip() for c in chunks if c.strip()]


def chunk_document(document: Document, settings: Settings | None = None) -> list[Chunk]:
    """Clean each page of a document and split it into citation-ready chunks."""
    settings = settings or get_settings()
    chunks: list[Chunk] = []

    for page in document.pages:
        for text in split_text(clean_text(page.text), settings.chunk_size, settings.chunk_overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-p{page.number}-c{index}",
                    doc_id=document.doc_id,
                    text=text,
                    page_number=page.number,
                    chunk_index=index,
                    filename=document.filename,
                )
            )
    return chunks
