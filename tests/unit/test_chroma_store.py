import numpy as np
import pytest

from rag_platform.models import Chunk
from rag_platform.vectorstore import ChromaVectorStore, EmbeddingModelMismatchError

DOC_META = {
    "file_type": "pdf",
    "content_hash": "h" * 64,
    "page_count": 2,
    "num_chunks": 3,
    "chunk_size": 200,
    "chunk_overlap": 40,
    "indexed_at": "2026-12-03T10:00:00+00:00",
}

TEXTS = [
    "Cats are small domesticated carnivorous mammals.",
    "The stock market fell sharply on Monday.",
    "Kittens are young cats that love to play.",
]


def make_chunks(doc_id="doc1", filename="animals.pdf", texts=TEXTS):
    return [
        Chunk(
            chunk_id=f"{doc_id}-p{i // 2 + 1}-c{i}",
            doc_id=doc_id,
            text=t,
            page_number=i // 2 + 1,
            chunk_index=i,
            filename=filename,
        )
        for i, t in enumerate(texts)
    ]


def add_doc(store, embedder, doc_id="doc1", filename="animals.pdf", texts=TEXTS, **meta):
    chunks = make_chunks(doc_id, filename, texts)
    store.add_chunks(chunks, embedder.embed_documents(texts), {**DOC_META, **meta})
    return chunks


def test_empty_store(store, fake_embedder):
    assert store.count() == 0
    assert store.list_documents() == []
    assert store.query(fake_embedder.embed_query("cats"), top_k=3) == []


def test_query_returns_most_similar_first(store, fake_embedder):
    add_doc(store, fake_embedder)
    hits = store.query(fake_embedder.embed_query("young cats love to play"), top_k=3)

    assert [h.chunk.text for h in hits][0] == TEXTS[2]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= s <= 1.0001 for s in scores)


def test_hits_round_trip_chunk_fields(store, fake_embedder):
    original = add_doc(store, fake_embedder)
    hit = store.query(fake_embedder.embed_query(TEXTS[1]), top_k=1)[0]
    assert hit.chunk == original[1]
    assert hit.score == pytest.approx(1.0, abs=1e-5)


def test_top_k_larger_than_collection(store, fake_embedder):
    add_doc(store, fake_embedder)
    assert len(store.query(fake_embedder.embed_query("cats"), top_k=50)) == 3


def test_filter_by_document(store, fake_embedder):
    add_doc(store, fake_embedder, "doc1", "animals.pdf")
    add_doc(store, fake_embedder, "doc2", "copy.pdf")
    hits = store.query(fake_embedder.embed_query("cats"), top_k=10, doc_ids=["doc2"])
    assert len(hits) == 3
    assert {h.chunk.doc_id for h in hits} == {"doc2"}


def test_list_and_get_documents(store, fake_embedder):
    add_doc(store, fake_embedder, "doc1", "old.pdf", indexed_at="2026-01-01T00:00:00+00:00")
    add_doc(store, fake_embedder, "doc2", "new.pdf", indexed_at="2026-06-01T00:00:00+00:00")

    docs = store.list_documents()
    assert [d.filename for d in docs] == ["new.pdf", "old.pdf"]  # newest first
    info = store.get_document("doc1")
    assert info.num_chunks == 3 and info.page_count == 2 and info.chunk_size == 200
    assert store.get_document("missing") is None


def test_get_chunks_in_document_order(store, fake_embedder):
    add_doc(store, fake_embedder, "doc1")
    add_doc(store, fake_embedder, "doc2")
    chunks = store.get_chunks("doc1")
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert len(store.get_chunks()) == 6


def test_delete_document(store, fake_embedder):
    add_doc(store, fake_embedder, "doc1")
    add_doc(store, fake_embedder, "doc2")
    assert store.delete_document("doc1") == 3
    assert store.delete_document("doc1") == 0
    assert [d.doc_id for d in store.list_documents()] == ["doc2"]


def test_clear(store, fake_embedder):
    add_doc(store, fake_embedder)
    store.clear()
    assert store.count() == 0


def test_upsert_same_ids_does_not_duplicate(store, fake_embedder):
    add_doc(store, fake_embedder)
    add_doc(store, fake_embedder)
    assert store.count() == 3


def test_data_persists_after_reopening(settings, fake_embedder):
    first = ChromaVectorStore(settings.chroma_dir, "persist_test", fake_embedder.model_name)
    add_doc(first, fake_embedder)
    del first
    reopened = ChromaVectorStore(settings.chroma_dir, "persist_test", fake_embedder.model_name)
    assert reopened.count() == 3
    assert reopened.get_document("doc1").filename == "animals.pdf"


def test_rejects_different_embedding_model(settings, fake_embedder):
    ChromaVectorStore(settings.chroma_dir, "model_test", "model-a")
    with pytest.raises(EmbeddingModelMismatchError, match="model-a"):
        ChromaVectorStore(settings.chroma_dir, "model_test", "model-b")


def test_rejects_mismatched_lengths(store, fake_embedder):
    with pytest.raises(ValueError, match="3 chunks but 2 embeddings"):
        store.add_chunks(make_chunks(), np.zeros((2, 512), dtype=np.float32))


def test_signature_changes_on_every_write(store, fake_embedder):
    before = store.signature()
    add_doc(store, fake_embedder)
    after_add = store.signature()
    store.delete_document("doc1")
    after_delete = store.signature()
    assert len({before, after_add, after_delete}) == 3


def test_get_embeddings_returns_stored_vectors(store, fake_embedder):
    chunks = add_doc(store, fake_embedder)
    vectors = store.get_embeddings([chunks[0].chunk_id, "missing-id"])
    assert set(vectors) == {chunks[0].chunk_id}
    assert np.allclose(vectors[chunks[0].chunk_id], fake_embedder.embed_query(TEXTS[0]), atol=1e-6)
    assert store.get_embeddings([]) == {}
