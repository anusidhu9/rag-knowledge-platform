"""Shared pytest fixtures.

Test PDFs are generated in memory with PyMuPDF instead of being committed as
binary files: the tests document exactly what each PDF contains.
"""

import pymupdf
import pytest

from rag_platform.config import Settings


def build_pdf(page_texts: list[str], encrypt: bool = False) -> bytes:
    """Create a PDF with one page per string (empty string -> blank page)."""
    pdf = pymupdf.open()
    for text in page_texts:
        page = pdf.new_page()
        if text:
            # insert_textbox wraps long text inside the page margins.
            page.insert_textbox(pymupdf.Rect(72, 72, 540, 770), text, fontsize=11)
    kwargs = (
        {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "owner", "user_pw": "user"}
        if encrypt
        else {}
    )
    data = pdf.tobytes(**kwargs)
    pdf.close()
    return data


@pytest.fixture
def make_pdf():
    return build_pdf


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings isolated from any local .env file, with small chunks for fast tests."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        upload_dir=tmp_path / "raw",
        chroma_dir=tmp_path / "chroma",
        chunk_size=200,
        chunk_overlap=40,
        max_upload_mb=1,
    )
