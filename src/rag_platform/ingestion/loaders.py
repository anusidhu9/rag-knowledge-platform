"""Text extraction from PDF and TXT files.

The output is a ``Document`` whose pages keep their original page numbers,
which is what later lets answers cite "report.pdf, page 4".
"""

import hashlib
from pathlib import Path

import pymupdf

from rag_platform.config import Settings
from rag_platform.ingestion.validation import safe_filename, validate_upload
from rag_platform.models import Document, Page

# Encodings tried in order for TXT files. utf-8-sig handles files saved by
# Notepad with a BOM; cp1252 is the common legacy Windows encoding;
# latin-1 accepts any byte sequence, so it is the last-resort fallback.
TXT_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


class DocumentParseError(ValueError):
    """The file passed validation but its text could not be extracted."""


def compute_hash(data: bytes) -> str:
    """SHA-256 of the raw bytes. Same bytes -> same hash -> same document ID."""
    return hashlib.sha256(data).hexdigest()


def _page_text(page: pymupdf.Page) -> str:
    """Extract a page's text with paragraph breaks preserved.

    Plain ``get_text("text")`` returns one line per visual line with no marker
    between paragraphs. ``"blocks"`` mode groups lines into layout blocks, which
    usually correspond to paragraphs; we join them with blank lines so the
    chunker can split on paragraph boundaries. ``sort=True`` orders blocks
    top-to-bottom, left-to-right (natural reading order).
    """
    blocks = page.get_text("blocks", sort=True)
    # Block tuple: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text, 1 = image.
    return "\n\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip())


def extract_pdf_pages(data: bytes) -> tuple[list[Page], dict[str, str]]:
    """Extract per-page text and basic metadata from PDF bytes."""
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise DocumentParseError("The PDF is corrupted or cannot be opened.") from exc

    with pdf:
        if pdf.needs_pass:
            raise DocumentParseError("The PDF is password-protected.")
        pages = [Page(number=i + 1, text=_page_text(page)) for i, page in enumerate(pdf)]
        metadata = {k: v for k, v in (pdf.metadata or {}).items() if v and k in ("title", "author")}

    if not any(p.text.strip() for p in pages):
        # Scanned PDFs are images of text; extracting them needs OCR (not supported yet).
        raise DocumentParseError(
            "No extractable text found. The PDF may be scanned images (OCR is not supported)."
        )
    return pages, metadata


def decode_text(data: bytes) -> str:
    """Decode TXT bytes, trying common encodings in order."""
    for encoding in TXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("Could not decode the text file.")  # unreachable with latin-1


def load_document(filename: str, data: bytes, settings: Settings | None = None) -> Document:
    """Validate and load an uploaded file into a ``Document``.

    This is the main entry point for ingestion (used by the API and UI later).
    """
    file_type = validate_upload(filename, data, settings)
    content_hash = compute_hash(data)

    if file_type == "pdf":
        pages, metadata = extract_pdf_pages(data)
    else:
        text = decode_text(data)
        if not text.strip():
            raise DocumentParseError("The text file contains only whitespace.")
        pages, metadata = [Page(number=1, text=text)], {}

    return Document(
        doc_id=content_hash[:16],  # 64 bits of the hash: short and collision-safe at this scale
        filename=safe_filename(filename),
        file_type=file_type,
        content_hash=content_hash,
        pages=pages,
        metadata=metadata,
    )


def load_file(path: str | Path, settings: Settings | None = None) -> Document:
    """Convenience wrapper: load a document from a path on disk."""
    path = Path(path)
    return load_document(path.name, path.read_bytes(), settings)
