import json

import pytest

from rag_platform.evaluation import beir
from rag_platform.models import Chunk
from rag_platform.retrieval import RetrievalResult


@pytest.fixture
def dataset_dir(tmp_path):
    """A tiny dataset in BEIR's file format."""
    folder = tmp_path / "tiny"
    (folder / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "d1", "title": "Aspirin", "text": "Aspirin reduces fever."},
        {"_id": "d2", "title": "", "text": "Vitamin C and colds."},
        {"_id": "d3", "title": "Sleep", "text": "Sleep improves memory."},
    ]
    queries = [
        {"_id": "1", "text": "Does aspirin lower fever?"},
        {"_id": "2", "text": "Is sleep good for memory?"},
        {"_id": "3", "text": "A training query without test labels"},
    ]
    (folder / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus))
    (folder / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries))
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n1\td1\t1\n2\td3\t1\n2\td2\t0\n"
    )
    return folder


def test_load_keeps_only_labeled_test_queries(dataset_dir):
    data = beir.load(dataset_dir)
    assert data.corpus["d1"] == "Aspirin\n\nAspirin reduces fever."
    assert data.corpus["d2"] == "Vitamin C and colds."  # no title
    assert set(data.queries) == {"1", "2"}
    assert data.qrels == {"1": {"d1"}, "2": {"d3"}}  # score 0 is not relevant


def test_download_is_skipped_when_files_exist(dataset_dir, monkeypatch):
    monkeypatch.setattr(beir.httpx, "get", lambda *a, **k: pytest.fail("no network expected"))
    assert beir.download("tiny", dataset_dir.parent) == dataset_dir


class FixedRetriever:
    """Returns chunk filenames in a fixed order per query, like a real retriever."""

    def __init__(self, rankings):
        self.rankings = rankings

    def retrieve(self, query, top_k=None, doc_ids=None):
        names = self.rankings[query]
        return [
            RetrievalResult(Chunk(f"c{i}", "x", "t", 1, i, n), 1.0, "fixed")
            for i, n in enumerate(names)
        ]


def test_evaluate_scores_documents_not_chunks(dataset_dir):
    data = beir.load(dataset_dir)
    retriever = FixedRetriever(
        {
            # two chunks of d1 count once; d1 is relevant at rank 1
            "Does aspirin lower fever?": ["d1.txt", "d1.txt", "d2.txt"],
            # relevant d3 is the 2nd *document* (3rd chunk)
            "Is sleep good for memory?": ["d2.txt", "d2.txt", "d3.txt"],
        }
    )
    result = beir.evaluate(retriever, data, k=10)
    assert result["per_query"]["1"]["mrr@k"] == 1.0
    assert result["per_query"]["2"]["mrr@k"] == 0.5
    assert result["summary"]["hit@1"] == 0.5
    assert result["summary"]["recall@k"] == 1.0
