"""Retrieval behavior on the sample corpus with the real embedding model.

These lock in the Phase 4 calibration: if a change to chunking, tokenization,
or thresholds breaks these cases, the test suite shows it.
"""

import pytest

from rag_platform.config import Settings
from rag_platform.embeddings import get_embedder
from rag_platform.evaluation.dataset import EVAL_DIR, load_queries
from rag_platform.indexing import DocumentIndexer
from rag_platform.retrieval import build_retriever
from rag_platform.vectorstore import ChromaVectorStore

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def corpus_store(tmp_path_factory):
    settings = Settings(_env_file=None)
    embedder = get_embedder(settings)
    store = ChromaVectorStore(tmp_path_factory.mktemp("chroma"), "eval", embedder.model_name)
    indexer = DocumentIndexer(store, embedder, settings)
    for path in sorted((EVAL_DIR / "corpus").glob("*.txt")):
        indexer.index_file(path)
    return store, embedder, settings


def test_hybrid_keeps_a_relevant_chunk_for_every_answerable_query(corpus_store):
    store, embedder, settings = corpus_store
    hybrid = build_retriever("hybrid", store, embedder, settings)
    for q in load_queries():
        if q.answerable:
            results = hybrid.retrieve(q.question, top_k=5)
            assert any(q.is_relevant(r.chunk) for r in results), q.question


def test_exact_names_survive_filtering_via_keyword_coverage(corpus_store):
    """Semantic similarity alone (~0.15) would drop this; keyword coverage keeps it."""
    store, embedder, settings = corpus_store
    results = build_retriever("hybrid", store, embedder, settings).retrieve("Aldus Manutius")
    assert results and "Aldus Manutius" in results[0].chunk.text
    assert results[0].semantic_score < settings.min_relevance
    assert results[0].keyword_coverage == pytest.approx(1.0)


@pytest.mark.parametrize(
    "question",
    ["What is the capital of Australia?", "Who won the 2018 football World Cup?"],
)
def test_off_topic_questions_return_nothing(corpus_store, question):
    store, embedder, settings = corpus_store
    assert build_retriever("hybrid", store, embedder, settings).retrieve(question) == []
