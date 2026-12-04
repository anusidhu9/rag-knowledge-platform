"""The evaluation corpus: eval/corpus/*.txt plus eval/sources/*.txt rendered as PDFs.

Sources are kept as text in git and rendered to PDF in memory, so no generated
binary is committed and the PDF path (PyMuPDF extraction, page numbers) is
still exercised. Rendering is deterministic (fixed metadata, no random file
ID), so the content hash, and therefore the index, stays stable between runs.
"""

from collections.abc import Iterator
from pathlib import Path

import pymupdf

from rag_platform.evaluation.dataset import EVAL_DIR
from rag_platform.indexing import DocumentIndexer

PAGE_BREAK = "=== page break ==="
_PAGE = pymupdf.paper_rect("a4")
_MARGIN = 56


def text_to_pdf(text: str) -> bytes:
    """Render text to a PDF, starting a new page at each PAGE_BREAK line."""
    pdf = pymupdf.open()
    for page_text in text.split(PAGE_BREAK):
        page = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
        box = pymupdf.Rect(_MARGIN, _MARGIN, _PAGE.width - _MARGIN, _PAGE.height - _MARGIN)
        if page.insert_textbox(box, page_text.strip(), fontsize=11, fontname="helv") < 0:
            raise ValueError("Page text does not fit on one PDF page; add a page break.")
    pdf.set_metadata({"producer": "rag-knowledge-platform eval", "creationDate": "", "modDate": ""})
    return pdf.tobytes(garbage=3, deflate=True, no_new_id=True)


def eval_documents(eval_dir: Path = EVAL_DIR) -> Iterator[tuple[str, bytes]]:
    """(filename, bytes) for every evaluation document."""
    for path in sorted((eval_dir / "corpus").glob("*.txt")):
        yield path.name, path.read_bytes()
    for path in sorted((eval_dir / "sources").glob("*.txt")):
        yield path.with_suffix(".pdf").name, text_to_pdf(path.read_text(encoding="utf-8"))


def index_eval_corpus(indexer: DocumentIndexer, eval_dir: Path = EVAL_DIR) -> None:
    for filename, data in eval_documents(eval_dir):
        indexer.index_bytes(filename, data)
