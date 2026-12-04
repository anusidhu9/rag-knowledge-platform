import pytest

from rag_platform.config import Settings
from rag_platform.models import Document, Page
from rag_platform.processing import chunk_document, split_text

SENTENCES = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(40))


def make_doc(*page_texts: str) -> Document:
    return Document(
        doc_id="abc123",
        filename="test.pdf",
        file_type="pdf",
        content_hash="abc123" * 10,
        pages=[Page(number=i + 1, text=t) for i, t in enumerate(page_texts)],
    )


def test_short_text_is_a_single_chunk():
    assert split_text("A short paragraph.", chunk_size=100, overlap=10) == ["A short paragraph."]


def test_empty_text_gives_no_chunks():
    assert split_text("   ", chunk_size=100, overlap=10) == []


@pytest.mark.parametrize(("size", "overlap"), [(50, 0), (120, 20), (300, 60)])
def test_chunks_respect_max_size(size, overlap):
    chunks = split_text(SENTENCES, chunk_size=size, overlap=overlap)
    assert len(chunks) > 1
    assert all(len(c) <= size for c in chunks)


def test_no_text_is_lost():
    """Every sentence must appear in at least one chunk."""
    chunks = split_text(SENTENCES, chunk_size=120, overlap=20)
    for i in range(40):
        assert any(f"Sentence number {i} " in c for c in chunks), f"sentence {i} lost"


def test_splits_on_sentence_boundaries_when_possible():
    chunks = split_text(SENTENCES, chunk_size=120, overlap=0)
    assert all(c.endswith(".") for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(SENTENCES, chunk_size=120, overlap=50)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        # The next chunk starts with text that ended the previous chunk.
        assert nxt[:20] in prev


def test_prefers_paragraph_boundaries():
    para_a = "Alpha paragraph text. " * 3
    para_b = "Beta paragraph text. " * 3
    chunks = split_text(f"{para_a.strip()}\n\n{para_b.strip()}", chunk_size=80, overlap=0)
    assert chunks == [para_a.strip(), para_b.strip()]


def test_text_without_spaces_is_hard_split():
    chunks = split_text("x" * 250, chunk_size=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(c[10:] if i else c for i, c in enumerate(chunks)).startswith("x" * 250)


def test_chunk_document_preserves_page_numbers_and_metadata():
    settings = Settings(_env_file=None, chunk_size=120, chunk_overlap=20)
    chunks = chunk_document(make_doc(SENTENCES, "", "Final page text."), settings)

    pages = {c.page_number for c in chunks}
    assert pages == {1, 3}  # blank page 2 produces no chunks
    assert chunks[-1].text == "Final page text."
    assert chunks[-1].page_number == 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # IDs are unique
    assert chunks[0].metadata() == {
        "doc_id": "abc123",
        "filename": "test.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }


def test_chunk_ids_are_deterministic():
    settings = Settings(_env_file=None, chunk_size=120, chunk_overlap=20)
    first = [c.chunk_id for c in chunk_document(make_doc(SENTENCES), settings)]
    second = [c.chunk_id for c in chunk_document(make_doc(SENTENCES), settings)]
    assert first == second


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="chunk_overlap"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_mixed_small_and_oversized_paragraphs_keep_order():
    """A small paragraph, then one too big for a chunk, then a small one again."""
    text = f"Opening paragraph.\n\n{SENTENCES}\n\nClosing paragraph."
    chunks = split_text(text, chunk_size=120, overlap=20)
    assert chunks[0].startswith("Opening paragraph.")
    assert chunks[-1].endswith("Closing paragraph.")
    assert all(len(c) <= 120 for c in chunks)
