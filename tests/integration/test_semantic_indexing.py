"""Integration tests with the real all-MiniLM-L6-v2 model.

These load PyTorch and the model (~90 MB, downloaded once to the Hugging Face
cache), so they take several seconds. Skip them with:  pytest -m "not integration"
"""

import numpy as np
import pytest

from rag_platform.embeddings import get_embedder
from rag_platform.indexing import DocumentIndexer
from rag_platform.vectorstore import ChromaVectorStore

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder():
    from rag_platform.config import Settings

    return get_embedder(Settings(_env_file=None))


def test_embeddings_have_expected_shape_and_are_normalized(embedder):
    vectors = embedder.embed_documents(["first text", "second text"])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert embedder.embed_documents([]).shape == (0, 384)


def test_similar_meaning_scores_higher_than_shared_words(embedder):
    """Paraphrases with no shared keywords should beat unrelated text."""
    query, paraphrase, unrelated = embedder.embed_documents(
        [
            "How do I reset my password?",
            "Steps to recover access to your account",
            "The weather forecast predicts heavy rain",
        ]
    )
    assert query @ paraphrase > query @ unrelated + 0.2


def test_semantic_search_finds_the_right_page(make_pdf, settings, embedder):
    pages = [
        "Photosynthesis lets plants convert sunlight, water and carbon dioxide into glucose.",
        "The French Revolution began in 1789 and transformed European politics.",
        "Neural networks learn by adjusting weights with gradient descent and backpropagation.",
    ]
    store = ChromaVectorStore(settings.chroma_dir, "semantic_test", embedder.model_name)
    indexer = DocumentIndexer(store, embedder, settings)
    result = indexer.index_bytes("mixed.pdf", make_pdf(pages))
    assert result.status == "indexed"

    expectations = {
        "How do plants make food from light?": 1,
        "When did the revolution in France start?": 2,
        "How are deep learning models trained?": 3,
    }
    for question, expected_page in expectations.items():
        best = store.query(embedder.embed_query(question), top_k=1)[0]
        assert best.chunk.page_number == expected_page, question
        assert best.chunk.filename == "mixed.pdf"
