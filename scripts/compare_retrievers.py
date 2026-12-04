"""Compare retrieval strategies on the labeled sample corpus and calibrate the threshold.

Usage:
    python scripts/compare_retrievers.py [--top-k 5] [--show-misses]

Indexes eval/corpus into a separate collection (data/eval/chroma), runs every
query in eval/retrieval_queries.json through each retriever with relevance
filtering DISABLED, and reports:
  * Hit@1 / Hit@k : share of answerable queries with a relevant chunk in the top 1 / k
  * MRR           : mean reciprocal rank of the first relevant chunk
  * similarity of the best relevant chunk (answerable) vs. the best chunk
    overall (unanswerable), used to choose ``min_relevance``.

The full evaluation (more metrics, answers, a public benchmark) is in
scripts/evaluate.py; this script remains for threshold calibration.
"""

import argparse
import statistics
import sys

from rag_platform.config import PROJECT_ROOT, get_settings
from rag_platform.embeddings import get_embedder
from rag_platform.evaluation.corpus import index_eval_corpus
from rag_platform.evaluation.dataset import load_queries
from rag_platform.indexing import DocumentIndexer
from rag_platform.retrieval import RETRIEVAL_MODES, build_retriever
from rag_platform.vectorstore import ChromaVectorStore


def first_relevant_rank(results, query) -> int | None:
    for rank, r in enumerate(results, 1):
        if query.is_relevant(r.chunk):
            return rank
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    embedder = get_embedder(settings)
    store = ChromaVectorStore(
        PROJECT_ROOT / "data" / "eval" / "chroma", "eval_corpus", settings.embedding_model
    )
    index_eval_corpus(DocumentIndexer(store, embedder, settings))
    queries = load_queries()
    answerable = [q for q in queries if q.answerable]
    print(f"Corpus: {len(store.list_documents())} documents, {store.count()} chunks")
    print(f"Queries: {len(answerable)} answerable, {len(queries) - len(answerable)} unanswerable\n")

    # ---- 1. Ranking quality per retriever (no threshold) ----
    k = args.top_k
    print(f"{'retriever':10} {'Hit@1':>6} {'Hit@' + str(k):>6} {'MRR':>6}   by type (Hit@{k})")
    for mode in RETRIEVAL_MODES:
        retriever = build_retriever(mode, store, embedder, settings, min_relevance=-1.0)
        ranks, by_type, misses = [], {}, []
        for q in answerable:
            rank = first_relevant_rank(retriever.retrieve(q.question, top_k=k), q)
            ranks.append(rank)
            by_type.setdefault(q.type, []).append(rank is not None)
            if rank != 1:
                misses.append((q.id, q.question, rank))
        hit1 = sum(r == 1 for r in ranks) / len(ranks)
        hitk = sum(r is not None for r in ranks) / len(ranks)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        types = "  ".join(f"{t} {sum(v) / len(v):.2f}" for t, v in sorted(by_type.items()))
        print(f"{mode:10} {hit1:6.2f} {hitk:6.2f} {mrr:6.3f}   {types}")
        if args.show_misses:
            for qid, question, rank in misses:
                print(f"{'':12}{qid} rank={rank}: {question}")

    # ---- 2. Similarity distributions for threshold calibration ----
    semantic = build_retriever("semantic", store, embedder, settings, min_relevance=-1.0)
    relevant_best, unanswerable_best, irrelevant_top = [], [], []
    for q in queries:
        results = semantic.retrieve(q.question, top_k=store.count())
        if q.answerable:
            rel = [r.semantic_score for r in results if q.is_relevant(r.chunk)]
            relevant_best.append(max(rel))
            irrelevant_top.append(
                max(r.semantic_score for r in results if not q.is_relevant(r.chunk))
            )
        else:
            unanswerable_best.append(results[0].semantic_score)

    def describe(name, values):
        print(
            f"  {name:38} min {min(values):.3f}  median {statistics.median(values):.3f}"
            f"  max {max(values):.3f}"
        )

    print("\nCosine similarity (semantic):")
    describe("best RELEVANT chunk, answerable queries", relevant_best)
    describe("best IRRELEVANT chunk, answerable queries", irrelevant_top)
    describe("best chunk, UNANSWERABLE queries", unanswerable_best)

    print("\nSemantic-only threshold sweep (answerable kept / unanswerable rejected):")
    for t in [x / 100 for x in range(15, 56, 5)]:
        kept = sum(s >= t for s in relevant_best) / len(relevant_best)
        rejected = sum(s < t for s in unanswerable_best) / len(unanswerable_best)
        print(f"  min_relevance={t:.2f}   kept {kept:5.0%}   rejected {rejected:5.0%}")

    # ---- 3. The configured hybrid filter (semantic OR keyword coverage) ----
    hybrid = build_retriever("hybrid", store, embedder, settings)
    kept = [first_relevant_rank(hybrid.retrieve(q.question, top_k=k), q) for q in answerable]
    unanswerable = [q for q in queries if not q.answerable]
    passed = [q for q in unanswerable if hybrid.retrieve(q.question, top_k=k)]
    print(
        f"\nConfigured hybrid filter (min_relevance={settings.min_relevance}, "
        f"min_keyword_coverage={settings.min_keyword_coverage}):"
    )
    n_kept = sum(r is not None for r in kept)
    print(f"  answerable with a relevant chunk kept: {n_kept}/{len(answerable)}")
    n_rejected = len(unanswerable) - len(passed)
    print(f"  unanswerable rejected (no results):    {n_rejected}/{len(unanswerable)}")
    for q in passed:
        print(f"    still returned results: {q.id} {q.question}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
