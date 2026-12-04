import pytest

from rag_platform.evaluation.dataset import EvalQuery, Evidence
from rag_platform.evaluation.retrieval_eval import (
    evaluate_filtering,
    evaluate_ranking,
    summarize_ranking,
)
from rag_platform.models import Chunk
from rag_platform.retrieval import RetrievalResult

ESPRESSO = Chunk("e", "d1", "A ratio of 1:2 for espresso.", 1, 0, "espresso.txt")
POUR = Chunk("p", "d2", "A ratio of 1:16 for pour-over.", 1, 0, "pour.txt")
NOISE = Chunk("n", "d3", "Solar panels need cleaning.", 1, 0, "solar.txt")

SINGLE = EvalQuery(
    "q1", "keyword", "pour-over ratio", (Evidence("pour.txt", "1:16"),), (("1:16",),)
)
MULTI = EvalQuery(
    "m1",
    "multi_doc",
    "espresso vs pour-over",
    (Evidence("espresso.txt", "1:2"), Evidence("pour.txt", "1:16")),
    (("1:2",), ("1:16",)),
)
UNANSWERABLE = EvalQuery("u1", "unanswerable", "cold brew?", ())


class FixedRetriever:
    def __init__(self, rankings):
        self.rankings = rankings

    def retrieve(self, query, top_k=None, doc_ids=None):
        chunks = self.rankings.get(query, [])[:top_k]
        return [RetrievalResult(c, 1.0, "fixed") for c in chunks]


def test_ranking_records_and_summary():
    retriever = FixedRetriever(
        {
            "pour-over ratio": [NOISE, POUR],  # relevant at rank 2
            "espresso vs pour-over": [ESPRESSO, NOISE, POUR],  # both documents found
        }
    )
    records = evaluate_ranking(retriever, [SINGLE, MULTI, UNANSWERABLE], [ESPRESSO, POUR, NOISE], 3)
    assert [r.query_id for r in records] == ["q1", "m1"]  # unanswerable skipped
    assert records[0].retrieved == ["solar.txt p.1", "pour.txt p.1"]
    assert records[1].n_relevant_chunks == 2

    s = summarize_ranking(records, k=3)
    assert s["hit@1"] == 0.5  # only m1 has a relevant first result
    assert s["mrr"] == pytest.approx((0.5 + 1.0) / 2)
    assert s["recall@k"] == 1.0
    assert s["hit@k_by_type"] == {"keyword": 1.0, "multi_doc": 1.0}
    assert s["n"] == 2


def test_recall_penalizes_missing_second_document():
    retriever = FixedRetriever({"espresso vs pour-over": [ESPRESSO, NOISE]})
    record = evaluate_ranking(retriever, [MULTI], [ESPRESSO, POUR, NOISE], 3)[0]
    assert record.metrics(3)["recall@k"] == 0.5
    assert record.metrics(3)["hit@k"] == 1.0


def test_filtering_counts_kept_and_rejected():
    retriever = FixedRetriever({"pour-over ratio": [POUR], "cold brew?": []})
    result = evaluate_filtering(retriever, [SINGLE, UNANSWERABLE], k=5)
    assert result["answerable_kept"] == 1 and result["unanswerable_rejected"] == 1
    assert result["unanswerable_passed"] == []

    leaky = FixedRetriever({"pour-over ratio": [NOISE], "cold brew?": [POUR]})
    result = evaluate_filtering(leaky, [SINGLE, UNANSWERABLE], k=5)
    assert result["answerable_kept"] == 0
    assert result["unanswerable_passed"] == [
        {"id": "u1", "question": "cold brew?", "top": "pour.txt"}
    ]
