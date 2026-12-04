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


class FakeEmbedder:
    """Fast, deterministic stand-in for a real embedding model.

    Each word is hashed into one of ``dimension`` buckets (a "hashing
    bag-of-words"), so texts sharing words get similar vectors. That is
    enough to test storage, ranking, and skipping logic without loading
    PyTorch. ``calls`` counts how many texts were embedded.
    """

    model_name = "fake-embedder"

    def __init__(self, dimension: int = 512):  # wide enough to make hash collisions rare
        self._dimension = dimension
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts):
        import zlib

        import numpy as np

        self.calls += len(texts)
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                word = word.strip(".,;:!?()\"'")
                if word:
                    vectors[row, zlib.crc32(word.encode()) % self._dimension] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(settings, fake_embedder):
    from rag_platform.vectorstore import ChromaVectorStore

    return ChromaVectorStore(settings.chroma_dir, "test_collection", fake_embedder.model_name)
