import pytest

from rag_platform.indexing import DocumentIndexer
from rag_platform.ingestion import DocumentValidationError

TEXT = " ".join(f"Sentence {i} explains vector search topic {i}." for i in range(30))


@pytest.fixture
def indexer(store, fake_embedder, settings):
    return DocumentIndexer(store, fake_embedder, settings)


def test_index_new_document(indexer, store):
    result = indexer.index_bytes("notes.txt", TEXT.encode())
    assert result.status == "indexed"
    assert result.num_chunks > 1
    assert store.count() == result.num_chunks
    info = store.get_document(result.doc_id)
    assert info.filename == "notes.txt" and info.num_chunks == result.num_chunks


def test_unchanged_document_is_skipped_without_embedding(indexer, fake_embedder):
    indexer.index_bytes("notes.txt", TEXT.encode())
    calls_after_first = fake_embedder.calls

    result = indexer.index_bytes("notes.txt", TEXT.encode())
    assert result.status == "skipped"
    assert fake_embedder.calls == calls_after_first  # no new embedding work


def test_same_content_under_new_name_is_skipped(indexer):
    indexer.index_bytes("original.txt", TEXT.encode())
    result = indexer.index_bytes("renamed.txt", TEXT.encode())
    assert result.status == "skipped"
    assert "original.txt" in result.message


def test_changed_content_is_a_new_document(indexer, store):
    a = indexer.index_bytes("notes.txt", TEXT.encode())
    b = indexer.index_bytes("notes.txt", (TEXT + " Extra sentence.").encode())
    assert b.status == "indexed" and a.doc_id != b.doc_id
    assert len(store.list_documents()) == 2


def test_changed_chunk_settings_trigger_reindex_without_stale_chunks(
    store, fake_embedder, settings
):
    first = DocumentIndexer(store, fake_embedder, settings).index_bytes("n.txt", TEXT.encode())

    bigger = settings.model_copy(update={"chunk_size": 400, "chunk_overlap": 50})
    second = DocumentIndexer(store, fake_embedder, bigger).index_bytes("n.txt", TEXT.encode())

    assert second.status == "reindexed"
    assert second.num_chunks < first.num_chunks
    assert store.count() == second.num_chunks  # old chunks removed
    assert store.get_document(second.doc_id).chunk_size == 400


def test_force_reindexes(indexer, fake_embedder):
    indexer.index_bytes("notes.txt", TEXT.encode())
    calls = fake_embedder.calls
    assert indexer.index_bytes("notes.txt", TEXT.encode(), force=True).status == "reindexed"
    assert fake_embedder.calls > calls


def test_failed_embedding_keeps_previous_version(indexer, store, fake_embedder, monkeypatch):
    first = indexer.index_bytes("notes.txt", TEXT.encode())

    def broken(texts):
        raise RuntimeError("model crashed")

    monkeypatch.setattr(fake_embedder, "embed_documents", broken)
    with pytest.raises(RuntimeError):
        indexer.index_bytes("notes.txt", TEXT.encode(), force=True)
    assert store.count() == first.num_chunks


def test_invalid_upload_is_rejected_before_indexing(indexer, store):
    with pytest.raises(DocumentValidationError):
        indexer.index_bytes("image.png", b"\x89PNG")
    assert store.count() == 0


def test_index_file_from_disk(indexer, tmp_path):
    path = tmp_path / "disk.txt"
    path.write_text(TEXT, encoding="utf-8")
    assert indexer.index_file(path).status == "indexed"
