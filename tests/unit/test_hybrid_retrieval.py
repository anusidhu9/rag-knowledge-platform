import pytest
from tests.unit.test_chroma_store import add_doc

from rag_platform.retrieval import (
    BM25Retriever,
    HybridRetriever,
    SemanticRetriever,
    TfidfRetriever,
    build_retriever,
    reciprocal_rank_fusion,
)

IT = ["VPN error 809 means the router blocks IPsec traffic.", "Policy SEC-204 sets password rules."]
COFFEE = ["Grind finer if the espresso tastes sour.", "Steam milk to 60 degrees for sweetness."]


@pytest.fixture
def filled_store(store, fake_embedder):
    add_doc(store, fake_embedder, "it", "it.txt", IT)
    add_doc(store, fake_embedder, "coffee", "coffee.txt", COFFEE)
    return store


# ------------------------------------------------------------------ RRF


def test_rrf_rewards_items_ranked_by_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]], k=60)
    assert fused["b"] > fused["a"] and fused["b"] > fused["d"]


def test_rrf_scores_follow_formula():
    fused = reciprocal_rank_fusion([["a"], ["b", "a"]], k=10)
    assert fused["a"] == pytest.approx(1 / 11 + 1 / 12)
    assert fused["b"] == pytest.approx(1 / 11)


def test_rrf_weights():
    fused = reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[2.0, 1.0])
    assert fused["a"] == pytest.approx(2 * fused["b"])


def test_rrf_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == {}


# --------------------------------------------------------------- semantic


def test_semantic_retriever_scores_and_threshold(filled_store, fake_embedder):
    unfiltered = SemanticRetriever(filled_store, fake_embedder, min_relevance=-1.0)
    results = unfiltered.retrieve("espresso tastes sour", top_k=4)
    assert results[0].chunk.text == COFFEE[0]
    assert results[0].semantic_score == results[0].score

    strict = SemanticRetriever(filled_store, fake_embedder, min_relevance=0.99)
    assert strict.retrieve("espresso tastes sour") == []


# ----------------------------------------------------------------- hybrid


def make_hybrid(store, embedder, **kwargs):
    return HybridRetriever(store, embedder, keyword=BM25Retriever(store), **kwargs)


def test_hybrid_returns_best_match_with_both_signals(filled_store, fake_embedder):
    results = make_hybrid(filled_store, fake_embedder).retrieve("VPN error 809")
    top = results[0]
    assert top.chunk.text == IT[0]
    assert top.retriever == "hybrid"
    assert top.semantic_score is not None and top.keyword_score is not None
    assert top.keyword_coverage == pytest.approx(1.0)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_hybrid_filters_irrelevant_results(filled_store, fake_embedder):
    hybrid = make_hybrid(filled_store, fake_embedder, min_relevance=0.3, min_keyword_coverage=0.6)
    assert hybrid.retrieve("capital city of australia") == []


def test_keyword_coverage_rescues_exact_matches(filled_store, fake_embedder):
    """A chunk containing every query keyword is kept even if semantic similarity is low."""
    impossible_semantic = 1.5  # no cosine similarity can reach this
    keep = make_hybrid(
        filled_store, fake_embedder, min_relevance=impossible_semantic, min_keyword_coverage=0.6
    ).retrieve("SEC-204")
    assert [r.chunk.text for r in keep] == [IT[1]]

    drop = make_hybrid(
        filled_store, fake_embedder, min_relevance=impossible_semantic, min_keyword_coverage=1.01
    ).retrieve("SEC-204")
    assert drop == []


def test_hybrid_scores_keyword_only_candidates_semantically(filled_store, fake_embedder):
    """Candidates found only by BM25 still get a semantic score from stored vectors."""
    hybrid = make_hybrid(filled_store, fake_embedder, min_relevance=-1.0, candidate_pool=1)
    results = hybrid.retrieve("VPN error 809 SEC-204", top_k=4)
    assert all(r.semantic_score is not None for r in results)


def test_hybrid_respects_document_filter(filled_store, fake_embedder):
    hybrid = make_hybrid(filled_store, fake_embedder, min_relevance=-1.0)
    results = hybrid.retrieve("sour espresso vpn", doc_ids=["coffee"], top_k=10)
    assert results and {r.chunk.doc_id for r in results} == {"coffee"}


def test_hybrid_on_empty_store(store, fake_embedder):
    assert make_hybrid(store, fake_embedder).retrieve("anything") == []


# ---------------------------------------------------------------- factory


@pytest.mark.parametrize(
    ("mode", "cls"),
    [
        ("hybrid", HybridRetriever),
        ("semantic", SemanticRetriever),
        ("bm25", BM25Retriever),
        ("tfidf", TfidfRetriever),
    ],
)
def test_build_retriever_modes(mode, cls, store, fake_embedder, settings):
    retriever = build_retriever(mode, store, fake_embedder, settings)
    assert isinstance(retriever, cls) and retriever.name == mode


def test_build_retriever_uses_settings_and_overrides(store, fake_embedder, settings):
    retriever = build_retriever("hybrid", store, fake_embedder, settings, min_relevance=0.9)
    assert retriever.min_relevance == 0.9
    assert retriever.min_keyword_coverage == settings.min_keyword_coverage
    assert retriever.top_k == settings.top_k


def test_build_retriever_rejects_unknown_mode(store, fake_embedder, settings):
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        build_retriever("magic", store, fake_embedder, settings)
