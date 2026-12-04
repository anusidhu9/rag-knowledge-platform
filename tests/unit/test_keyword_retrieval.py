import numpy as np
import pytest
from tests.unit.test_chroma_store import add_doc

from rag_platform.retrieval import BM25Index, BM25Retriever, TfidfIndex, TfidfRetriever, tokenize


def test_tokenize_lowercases_and_drops_stop_words():
    assert tokenize("The VPN and the Router") == ["vpn", "router"]


def test_tokenize_keeps_codes_whole_and_split():
    assert tokenize("Fault F-27") == ["fault", "f-27", "f", "27"]
    assert "pyproject.toml" in tokenize("Edit pyproject.toml.")


def test_tokenize_empty():
    assert tokenize("") == [] and tokenize("the and of") == []


# ---------------------------------------------------------------- BM25Index

DOCS = [
    "vpn error 809 router blocking ipsec",
    "espresso grind finer when sour",
    "solar panel cleaning soft brush",
    "vpn client install guide",
]


def test_bm25_ranks_matching_document_first():
    scores = BM25Index(DOCS).scores("vpn error 809")
    assert np.argmax(scores) == 0
    assert scores[1] == scores[2] == 0  # no shared keywords


def test_bm25_rare_terms_weigh_more():
    scores = BM25Index(DOCS).scores("vpn 809")
    # Both docs 0 and 3 contain "vpn"; only doc 0 has the rare "809".
    assert scores[0] > scores[3] > 0


def test_bm25_common_terms_stay_positive():
    """Regression: rank_bm25's Okapi IDF gives 0 or negative scores here."""
    assert BM25Index(DOCS).scores("vpn")[3] > 0  # "vpn" is in 2 of 4 docs
    assert BM25Index(["a single document"]).scores("single")[0] > 0
    assert (BM25Index(["shared word x", "shared word y"]).scores("shared") > 0).all()


def test_bm25_prefers_shorter_document_for_same_match():
    scores = BM25Index(["solar panel", "solar panel " + "filler words here " * 20]).scores("solar")
    assert scores[0] > scores[1]


def test_bm25_handles_degenerate_input():
    assert BM25Index(["the and of"]).scores("anything").size == 0  # no vocabulary
    assert (BM25Index(DOCS).scores("the of") == 0).all()  # query only stop words


def test_coverage_is_one_when_all_keywords_present():
    cov = BM25Index(DOCS).coverage("vpn error 809")
    assert cov[0] == pytest.approx(1.0)
    assert 0 < cov[3] < 1  # only "vpn"
    assert cov[1] == 0


def test_coverage_penalizes_words_missing_from_corpus():
    index = BM25Index(DOCS)
    assert index.coverage("solar panel")[2] == pytest.approx(1.0)
    assert index.coverage("solar panel cost")[2] < 0.75  # "cost" appears nowhere


def test_tfidf_ranks_matching_document_first():
    scores = TfidfIndex(DOCS).scores("espresso sour")
    assert np.argmax(scores) == 1 and scores[1] <= 1.0 + 1e-9


# ------------------------------------------------------------ retrievers

TEXTS_A = ["VPN error 809 means IPsec is blocked.", "Policy SEC-204 requires long passwords."]
TEXTS_B = ["Grind finer if espresso tastes sour.", "Descale the machine every few months."]


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever])
def test_retriever_finds_exact_terms(cls, store, fake_embedder):
    add_doc(store, fake_embedder, "it", "it.txt", TEXTS_A)
    add_doc(store, fake_embedder, "coffee", "coffee.txt", TEXTS_B)
    results = cls(store).retrieve("SEC-204")
    assert results[0].chunk.text == TEXTS_A[1]
    assert results[0].retriever == cls.name
    assert all(r.score > 0 for r in results)


def test_bm25_filters_by_document(store, fake_embedder):
    add_doc(store, fake_embedder, "it", "it.txt", TEXTS_A)
    add_doc(store, fake_embedder, "it2", "it_copy.txt", TEXTS_A)
    results = BM25Retriever(store).retrieve("vpn", doc_ids=["it2"])
    assert [r.chunk.doc_id for r in results] == ["it2"]


def test_bm25_respects_top_k(store, fake_embedder):
    add_doc(store, fake_embedder, "d", "d.txt", [f"vpn note {i}" for i in range(6)])
    assert len(BM25Retriever(store).retrieve("vpn", top_k=2)) == 2


def test_keyword_index_refreshes_when_store_changes(store, fake_embedder):
    retriever = BM25Retriever(store)
    assert retriever.retrieve("espresso") == []  # empty store

    add_doc(store, fake_embedder, "coffee", "coffee.txt", TEXTS_B)
    assert retriever.retrieve("espresso")  # sees the new document

    store.delete_document("coffee")
    assert retriever.retrieve("espresso") == []  # and its removal


def test_bm25_coverage_for_chunk_ids(store, fake_embedder):
    chunks = add_doc(store, fake_embedder, "it", "it.txt", TEXTS_A)
    cov = BM25Retriever(store).coverage("vpn 809", [c.chunk_id for c in chunks])
    assert cov[chunks[0].chunk_id] == pytest.approx(1.0)
    assert cov[chunks[1].chunk_id] == 0
