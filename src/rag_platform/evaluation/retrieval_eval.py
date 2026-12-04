"""Evaluate retrievers on the labeled queries.

Two views:
  * **Ranking quality** (``evaluate_ranking``): relevance filtering disabled,
    so every method returns k results and is judged only on how it ranks them.
  * **Filtering** (``evaluate_filtering``): the configured threshold as used in
    the app: are relevant chunks kept for answerable questions, and is
    *nothing* returned for unanswerable ones?
"""

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from rag_platform.evaluation.dataset import EvalQuery
from rag_platform.evaluation.metrics import (
    hit_at_k,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_platform.models import Chunk
from rag_platform.retrieval import Retriever

RANKING_METRICS = ("hit@1", "hit@k", "mrr", "recall@k", "precision@k", "ndcg@k")


@dataclass(frozen=True)
class RankingRecord:
    query_id: str
    type: str
    retrieved: list[str]  # "file p.N" labels, in rank order
    relevance: list[bool]
    found: list[set[int]]
    n_evidence: int
    n_relevant_chunks: int
    seconds: float

    def metrics(self, k: int) -> dict[str, float]:
        return {
            "hit@1": hit_at_k(self.relevance, 1),
            "hit@k": hit_at_k(self.relevance, k),
            "mrr": reciprocal_rank(self.relevance),
            "recall@k": recall_at_k(self.found, self.n_evidence, k),
            "precision@k": precision_at_k(self.relevance, k),
            "ndcg@k": ndcg_at_k(self.relevance, k, self.n_relevant_chunks),
        }


def evaluate_ranking(
    retriever: Retriever, queries: Sequence[EvalQuery], all_chunks: Sequence[Chunk], k: int
) -> list[RankingRecord]:
    """Run each answerable query; ``all_chunks`` gives the ideal ranking for nDCG."""
    records = []
    for q in queries:
        if not q.answerable:
            continue
        start = time.perf_counter()
        results = retriever.retrieve(q.question, top_k=k)
        seconds = time.perf_counter() - start
        records.append(
            RankingRecord(
                query_id=q.id,
                type=q.type,
                retrieved=[f"{r.chunk.filename} p.{r.chunk.page_number}" for r in results],
                relevance=[q.is_relevant(r.chunk) for r in results],
                found=[q.evidence_found(r.chunk) for r in results],
                n_evidence=len(q.relevant),
                n_relevant_chunks=sum(q.is_relevant(c) for c in all_chunks),
                seconds=seconds,
            )
        )
    return records


def summarize_ranking(records: Sequence[RankingRecord], k: int) -> dict:
    per_query = [r.metrics(k) for r in records]
    overall = {m: mean([p[m] for p in per_query]) for m in RANKING_METRICS}
    by_type: dict[str, list[float]] = defaultdict(list)
    for record, metrics in zip(records, per_query, strict=True):
        by_type[record.type].append(metrics["hit@k"])
    times = sorted(r.seconds for r in records)
    return {
        **overall,
        "hit@k_by_type": {t: mean(v) for t, v in sorted(by_type.items())},
        "median_ms": 1000 * times[len(times) // 2],
        "n": len(records),
    }


def evaluate_filtering(retriever: Retriever, queries: Sequence[EvalQuery], k: int) -> dict:
    """Effect of the relevance threshold on answerable vs. unanswerable questions."""
    kept, rejected, leaked = 0, 0, []
    answerable = [q for q in queries if q.answerable]
    unanswerable = [q for q in queries if not q.answerable]
    for q in answerable:
        kept += any(q.is_relevant(r.chunk) for r in retriever.retrieve(q.question, top_k=k))
    for q in unanswerable:
        if results := retriever.retrieve(q.question, top_k=k):
            leaked.append({"id": q.id, "question": q.question, "top": results[0].chunk.filename})
        else:
            rejected += 1
    return {
        "answerable_kept": kept,
        "answerable_total": len(answerable),
        "unanswerable_rejected": rejected,
        "unanswerable_total": len(unanswerable),
        "unanswerable_passed": leaked,
    }
