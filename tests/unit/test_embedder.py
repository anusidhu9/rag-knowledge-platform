"""Unit tests for the embedder that do not load the real model."""

from rag_platform.config import Settings
from rag_platform.embeddings import EmbeddingModel, SentenceTransformerEmbedder, get_embedder


def test_model_is_not_loaded_until_needed():
    embedder = SentenceTransformerEmbedder("some/model")
    assert not embedder.is_loaded


def test_get_embedder_returns_shared_instance():
    s = Settings(_env_file=None)
    assert get_embedder(s) is get_embedder(s)


def test_real_and_fake_embedders_satisfy_protocol(fake_embedder):
    assert isinstance(SentenceTransformerEmbedder("some/model"), EmbeddingModel)
    assert isinstance(fake_embedder, EmbeddingModel)
