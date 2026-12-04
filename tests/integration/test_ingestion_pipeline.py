"""End-to-end: raw PDF/TXT bytes -> validated Document -> cleaned, cited chunks."""

from rag_platform.ingestion import load_document
from rag_platform.processing import chunk_document

PAGE_1 = (
    "Retrieval-Augmented Generation combines search with text generation. "
    "A retriever finds relevant passages and a generator writes the answer. " * 4
)
PAGE_2 = "Evaluation uses precision, recall, and mean reciprocal rank. " * 5


def test_pdf_to_chunks(make_pdf, settings):
    doc = load_document("rag_intro.pdf", make_pdf([PAGE_1, PAGE_2]), settings)
    chunks = chunk_document(doc, settings)

    assert len(chunks) >= 2
    assert {c.page_number for c in chunks} == {1, 2}
    assert all(c.filename == "rag_intro.pdf" and c.doc_id == doc.doc_id for c in chunks)
    assert all(len(c.text) <= settings.chunk_size for c in chunks)
    # PDF layout line breaks were removed by cleaning.
    assert all("\n" not in c.text for c in chunks)
    page_2_text = " ".join(c.text for c in chunks if c.page_number == 2)
    assert "mean reciprocal rank" in page_2_text


def test_pdf_paragraph_breaks_are_preserved(make_pdf, settings):
    """Two short paragraphs on one wrapped PDF page must stay separate paragraphs."""
    para_a = "Embeddings map text to vectors so similar meanings are close together. " * 2
    para_b = "BM25 ranks passages by exact keyword overlap with the query terms. " * 2
    doc = load_document("paras.pdf", make_pdf([f"{para_a}\n\n{para_b}"]), settings)
    chunks = chunk_document(doc, settings.model_copy(update={"chunk_size": 400}))

    assert "\n\n" in doc.pages[0].text
    assert len(chunks) == 1
    assert chunks[0].text == f"{para_a.strip()}\n\n{para_b.strip()}"


def test_txt_to_chunks(settings):
    text = "First paragraph about embeddings.\n\nSecond paragraph about vector databases."
    doc = load_document("notes.txt", text.encode("utf-8"), settings)
    chunks = chunk_document(doc, settings)
    assert [c.page_number for c in chunks] == [1]
    assert "embeddings" in chunks[0].text and "vector databases" in chunks[0].text
