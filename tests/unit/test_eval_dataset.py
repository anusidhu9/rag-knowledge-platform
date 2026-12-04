import pytest

from rag_platform.config import Settings
from rag_platform.evaluation.corpus import PAGE_BREAK, eval_documents, text_to_pdf
from rag_platform.evaluation.dataset import QUERY_TYPES, load_queries
from rag_platform.ingestion.loaders import load_document
from rag_platform.models import Chunk


def chunk(filename, text, page=1):
    return Chunk("id", "doc", text, page, 0, filename)


def norm(text):
    return " ".join(text.lower().split())


@pytest.fixture(scope="module")
def corpus_pages():
    """filename -> {page number: normalized text}, extracted like the real pipeline."""
    settings = Settings(_env_file=None)
    return {
        name: {p.number: norm(p.text) for p in load_document(name, data, settings).pages}
        for name, data in eval_documents()
    }


def test_dataset_loads_and_is_consistent(corpus_pages):
    queries = load_queries()
    assert len(queries) >= 60
    assert len({q.id for q in queries}) == len(queries)  # unique IDs
    for q in queries:
        assert q.type in QUERY_TYPES
        assert q.answerable == (q.type != "unanswerable")
        assert bool(q.expected) == q.answerable, q.id  # answers need expected facts
        for ev in q.relevant:
            # every label must point at real text, or the evaluation is meaningless
            assert ev.doc in corpus_pages, ev.doc
            pages = corpus_pages[ev.doc]
            texts = [pages[ev.page]] if ev.page else list(pages.values())
            assert any(norm(ev.evidence) in t for t in texts), (q.id, ev.evidence)


def test_multi_doc_questions_need_two_documents():
    for q in load_queries():
        if q.type == "multi_doc":
            assert len({e.doc for e in q.relevant}) == 2, q.id


def test_relevance_requires_matching_document_and_evidence():
    q = next(q for q in load_queries() if q.id == "q02")
    assert q.is_relevant(
        chunk("it_security_handbook.txt", "If the client shows VPN  error\n809 ...")
    )
    assert not q.is_relevant(chunk("other.txt", "VPN error 809"))
    assert not q.is_relevant(chunk("it_security_handbook.txt", "unrelated text"))


def test_page_labels_are_enforced():
    q = next(q for q in load_queries() if q.id == "q53")  # CCTV, page 2 of the PDF
    text = "CCTV footage is overwritten after 72 hours unless needed."
    assert q.is_relevant(chunk("data_privacy_guidelines.pdf", text, page=2))
    assert not q.is_relevant(chunk("data_privacy_guidelines.pdf", text, page=3))


def test_evidence_found_reports_which_items_matched():
    q = next(q for q in load_queries() if q.id == "m01")  # espresso 1:2 + pour-over 1:16
    assert q.evidence_found(chunk("pour_over_guide.txt", "a ratio of 1:16")) == {1}
    assert q.evidence_found(chunk("espresso_guide.txt", "nothing")) == set()


def test_expected_facts_accept_alternatives():
    q = next(q for q in load_queries() if q.id == "q23")
    assert q.expected == (("three", "3"),)


def test_text_to_pdf_is_deterministic_and_paginated():
    text = f"Page one text.\n{PAGE_BREAK}\nPage two text."
    pdf = text_to_pdf(text)
    assert pdf == text_to_pdf(text)  # stable hash -> no re-indexing between runs
    pages = load_document("x.pdf", pdf, Settings(_env_file=None)).pages
    assert [(p.number, p.text.strip()) for p in pages] == [
        (1, "Page one text."),
        (2, "Page two text."),
    ]


def test_text_to_pdf_rejects_overflowing_page():
    with pytest.raises(ValueError, match="does not fit"):
        text_to_pdf("word " * 5000)
