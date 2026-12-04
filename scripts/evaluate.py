"""Evaluate retrieval and answer quality on the labeled corpus in eval/.

Usage:
    python scripts/evaluate.py retrieval [--top-k 5]
    python scripts/evaluate.py answers [--mode hybrid] [--judge-model MODEL] [--limit N]
    python scripts/evaluate.py beir [--dataset scifact]

``retrieval`` compares TF-IDF (baseline), BM25, semantic and hybrid search
(no LLM needed). ``beir`` does the same on a public benchmark with thousands
of documents (downloaded once into data/, never committed). ``answers`` runs
the full RAG pipeline with the LLM from .env and scores the answers; an LLM
judge (a different model) rates faithfulness and relevance. Answer runs are
saved after every question, so an interrupted run resumes where it stopped
(use --fresh to start over).

Results: eval/results/*.json (raw, per question) and *.md (tables).
"""

import argparse
import json
import math
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rag_platform.config import PROJECT_ROOT, get_settings
from rag_platform.embeddings import get_embedder
from rag_platform.evaluation import beir
from rag_platform.evaluation.answer_eval import judge_records, run_answers, summarize_answers
from rag_platform.evaluation.corpus import index_eval_corpus
from rag_platform.evaluation.dataset import EVAL_DIR, load_queries
from rag_platform.evaluation.metrics import paired_difference_ci
from rag_platform.evaluation.retrieval_eval import (
    RANKING_METRICS,
    evaluate_filtering,
    evaluate_ranking,
    summarize_ranking,
)
from rag_platform.generation import build_llm
from rag_platform.indexing import DocumentIndexer
from rag_platform.rag import RAGPipeline
from rag_platform.retrieval import RETRIEVAL_MODES, build_retriever
from rag_platform.vectorstore import ChromaVectorStore

RESULTS = EVAL_DIR / "results"


def setup():
    settings = get_settings()
    embedder = get_embedder(settings)
    store = ChromaVectorStore(
        PROJECT_ROOT / "data" / "eval" / "chroma", "eval_corpus", settings.embedding_model
    )
    index_eval_corpus(DocumentIndexer(store, embedder, settings))
    return settings, embedder, store


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def pct(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{100 * x:.0f}%"


# ------------------------------------------------------------------ retrieval


def cmd_retrieval(args) -> int:
    settings, embedder, store = setup()
    queries = load_queries()
    chunks = store.get_chunks()
    k = args.top_k
    n_ans = sum(q.answerable for q in queries)
    print(
        f"Corpus: {len(store.list_documents())} documents, {len(chunks)} chunks; "
        f"{n_ans} answerable + {len(queries) - n_ans} unanswerable questions; k={k}\n"
    )

    summaries, per_query, filtering = {}, {}, {}
    for mode in RETRIEVAL_MODES:
        unfiltered = build_retriever(mode, store, embedder, settings, min_relevance=-1.0)
        records = evaluate_ranking(unfiltered, queries, chunks, k)
        summaries[mode] = summarize_ranking(records, k)
        per_query[mode] = records
        filtering[mode] = evaluate_filtering(
            build_retriever(mode, store, embedder, settings), queries, k
        )

    comparisons = {}
    for other in [m for m in RETRIEVAL_MODES if m != "hybrid"]:
        for metric in ("mrr", "recall@k"):
            a = [r.metrics(k)[metric] for r in per_query["hybrid"]]
            b = [r.metrics(k)[metric] for r in per_query[other]]
            comparisons[f"hybrid-{other} {metric}"] = paired_difference_ci(a, b)

    md = [
        f"## Retrieval results (k={k}, {n_ans} answerable questions, relevance filter off)\n",
        "| Method | Hit@1 | Hit@5 | MRR | Recall@5 | Precision@5 | nDCG@5 | Median latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, s in summaries.items():
        md.append(
            f"| {mode} | "
            + " | ".join(f"{s[m]:.3f}" for m in RANKING_METRICS)
            + f" | {s['median_ms']:.0f} ms |"
        )
    types = list(next(iter(summaries.values()))["hit@k_by_type"])
    md += [
        "\n### Hit@5 by question type\n",
        "| Method | " + " | ".join(types) + " |",
        "|---" * (len(types) + 1) + "|",
    ]
    for mode, s in summaries.items():
        md.append(f"| {mode} | " + " | ".join(f"{s['hit@k_by_type'][t]:.2f}" for t in types) + " |")
    md += [
        "\n### Hybrid vs. other methods (paired bootstrap, 95% interval)\n",
        "| Comparison | Mean difference | 95% interval |",
        "|---|---|---|",
    ]
    for name, (diff, low, high) in comparisons.items():
        md.append(f"| {name} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] |")
    md += [
        f"\n### Relevance filter as configured (min_relevance={settings.min_relevance}, "
        f"min_keyword_coverage={settings.min_keyword_coverage})\n",
        "| Method | Answerable: relevant chunk kept | Unanswerable: rejected |",
        "|---|---|---|",
    ]
    for mode, f in filtering.items():
        md.append(
            f"| {mode} | {f['answerable_kept']}/{f['answerable_total']} | "
            f"{f['unanswerable_rejected']}/{f['unanswerable_total']} |"
        )
    text = "\n".join(md)
    print(text)
    if args.show_misses:
        for mode, records in per_query.items():
            for r in records:
                if not r.relevance[:1] == [True]:
                    print(
                        f"  {mode:8} {r.query_id} first relevant rank="
                        f"{r.relevance.index(True) + 1 if True in r.relevance else None} "
                        f"top={r.retrieved[:2]}"
                    )

    save(
        RESULTS / "retrieval.json",
        {
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings_snapshot(settings) | {"top_k": k},
            "summary": summaries,
            "comparisons": {
                n: dict(zip(("mean", "low", "high"), v, strict=True))
                for n, v in comparisons.items()
            },
            "filtering": filtering,
            "per_query": {
                mode: [
                    {
                        "id": r.query_id,
                        "type": r.type,
                        "retrieved": r.retrieved,
                        "relevance": r.relevance,
                    }
                    for r in recs
                ]
                for mode, recs in per_query.items()
            },
        },
    )
    (RESULTS / "retrieval.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {RESULTS / 'retrieval.json'} and retrieval.md")
    return 0


# ----------------------------------------------------------------------- beir


def cmd_beir(args) -> int:
    settings = get_settings()
    embedder = get_embedder(settings)
    print(f"Loading BEIR {args.dataset} (downloads once into {beir.BEIR_DIR}) ...")
    dataset = beir.load(beir.download(args.dataset))
    store = ChromaVectorStore(
        beir.BEIR_DIR / f"chroma_{args.dataset}", args.dataset, settings.embedding_model
    )
    indexer = DocumentIndexer(store, embedder, settings)
    start, total = time.perf_counter(), len(dataset.corpus)
    if len(store.list_documents()) < total:
        for i, (doc_id, text) in enumerate(dataset.corpus.items(), 1):
            indexer.index_bytes(beir.filename_for(doc_id), text.encode("utf-8"))
            if i % 500 == 0 or i == total:
                print(f"  indexed {i}/{total} documents ({time.perf_counter() - start:.0f}s)")
    index_seconds = time.perf_counter() - start
    n_docs, n_chunks = len(store.list_documents()), store.count()
    print(f"Index: {n_docs} documents, {n_chunks} chunks; {len(dataset.queries)} test queries\n")

    results = {}
    for mode in RETRIEVAL_MODES:
        retriever = build_retriever(mode, store, embedder, settings, min_relevance=-1.0)
        retriever.retrieve("warm-up")  # build keyword index / load model outside the timing
        start = time.perf_counter()
        results[mode] = beir.evaluate(retriever, dataset, k=args.k)
        ms = 1000 * (time.perf_counter() - start) / len(dataset.queries)
        results[mode]["summary"]["mean_ms"] = ms
        print(f"  {mode:8} done ({ms:.0f} ms/query)")

    comparisons = {}
    for other in [m for m in RETRIEVAL_MODES if m != "hybrid"]:
        a = [v["ndcg@k"] for v in results["hybrid"]["per_query"].values()]
        b = [v["ndcg@k"] for v in results[other]["per_query"].values()]
        comparisons[f"hybrid-{other} ndcg@{args.k}"] = paired_difference_ci(a, b)

    k = args.k
    md = [
        f"## BEIR {args.dataset}: {len(dataset.queries)} test queries, {n_docs} documents "
        f"({n_chunks} chunks), document-level scores\n",
        f"| Method | nDCG@{k} | Recall@{k} | MRR@{k} | Hit@1 | Time/query |",
        "|---|---|---|---|---|---|",
    ]
    for mode, r in results.items():
        s = r["summary"]
        md.append(
            f"| {mode} | {s['ndcg@k']:.3f} | {s['recall@k']:.3f} | {s['mrr@k']:.3f} | "
            f"{s['hit@1']:.3f} | {s['mean_ms']:.0f} ms |"
        )
    md += ["\n| Comparison (paired bootstrap) | Mean difference | 95% interval |", "|---|---|---|"]
    for name, (diff, low, high) in comparisons.items():
        md.append(f"| {name} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] |")
    md.append(f"\nIndexing time: {index_seconds / 60:.1f} min (0 if already indexed).")
    text = "\n".join(md)
    print("\n" + text)
    out = RESULTS / f"beir_{args.dataset}"
    save(
        out.with_suffix(".json"),
        {
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "settings": settings_snapshot(settings) | {"k": k},
            "index": {"documents": n_docs, "chunks": n_chunks, "seconds": round(index_seconds)},
            "summary": {m: r["summary"] for m, r in results.items()},
            "comparisons": {
                n: dict(zip(("mean", "low", "high"), v, strict=True))
                for n, v in comparisons.items()
            },
        },
    )
    out.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {out}.json and .md")
    return 0


# -------------------------------------------------------------------- answers


def cmd_answers(args) -> int:
    settings, embedder, store = setup()
    llm = build_llm(settings)
    if llm is None:
        print("No LLM configured (RAG_LLM_PROVIDER=none); answer evaluation needs one.")
        return 1
    judge = None
    if args.judge_model:
        judge = build_llm(settings.model_copy(update={"llm_model": args.judge_model}))

    queries = load_queries()[: args.limit] if args.limit else load_queries()
    slug = re.sub(r"[^a-z0-9]+", "-", f"{llm.model}-{args.mode}".lower()).strip("-")
    path = RESULTS / f"answers_{slug}.json"
    state = {} if args.fresh or not path.exists() else json.loads(path.read_text("utf-8"))
    records, verdicts = state.get("records", {}), state.get("verdicts", {})
    config = settings_snapshot(settings) | {
        "mode": args.mode,
        "top_k": args.top_k or settings.top_k,
        "generator": f"{llm.name}/{llm.model}",
        "judge": args.judge_model,
    }

    def checkpoint(*_):
        save(path, {"config": config, "records": records, "verdicts": verdicts})

    def show(record):
        checkpoint()
        print(
            f"  {record['id']:4} {record['status']:22} {record['seconds']:5.1f}s  "
            f"{record['question'][:60]}"
        )

    retriever = build_retriever(args.mode, store, embedder, settings)
    pipeline = RAGPipeline(retriever, llm, settings)
    print(
        f"Answering {len(queries)} questions with {llm.name}/{llm.model} ({args.mode}); "
        f"{len(records)} already done."
    )
    run_answers(pipeline, queries, records, top_k=args.top_k, delay=args.delay, on_record=show)

    if judge:
        print(f"Judging answered questions with {judge.name}/{judge.model} ...")
        judge_records(
            judge,
            records,
            verdicts,
            delay=args.delay,
            on_verdict=lambda qid, v: (
                checkpoint(),
                print(f"  {qid:4} {v.get('faithfulness', 'ERROR'):11} {v.get('relevance', '')}"),
            ),
        )

    summary = summarize_answers(queries, records, verdicts)
    scores = summary.pop("scores")
    for qid, record in records.items():
        record["scores"] = scores.get(qid)
    save(path, {"config": config, "summary": summary, "records": records, "verdicts": verdicts})
    text = answers_markdown(config, summary)
    print("\n" + text)
    path.with_suffix(".md").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {path} and {path.with_suffix('.md').name}")
    return 0


def answers_markdown(config: dict, s: dict) -> str:
    md = [
        f"## Answer results: {config['generator']}, {config['mode']} retrieval, "
        f"top_k={config['top_k']} (judge: {config['judge'] or 'none'})\n",
        f"**Answerable questions ({s['n_answerable']})**\n",
        "| Metric | Value |",
        "|---|---|",
        f"| Correct (all expected facts stated) | {pct(s['correct'])} |",
        f"| Expected facts stated (mean recall) | {pct(s['fact_recall'])} |",
        f"| Answered (not refused) | {pct(s['answer_rate'])} |",
        f"| False refusals | {pct(s['false_refusal_rate'])} |",
        f"| Citation accuracy (cites a relevant excerpt) | {pct(s['citation_accuracy'])} |",
        f"| A relevant excerpt was retrieved | {pct(s['retrieved_relevant'])} |",
    ]
    if s["n_judged"]:
        md += [
            f"| Faithful, judge ({s['n_judged']} answers) | {pct(s['faithful'])} |",
            f"| Faithful or partly faithful, judge | {pct(s['faithful_or_partial'])} |",
            f"| Relevant to the question, judge | {pct(s['relevant'])} |",
        ]
    md += ["\n**Correct by question type**\n", "| Type | n | Correct |", "|---|---|---|"]
    md += [f"| {t} | {v['n']} | {pct(v['correct'])} |" for t, v in s["correct_by_type"].items()]
    md += [
        f"\n**Unanswerable questions ({s['n_unanswerable']})**\n",
        "| Metric | Value |",
        "|---|---|",
        f"| Correctly refused | {pct(s['refusal_rate'])} |",
        f"| ...by the retrieval filter (no LLM call) | {s['refused_by_retrieval']} |",
        f"| ...by the model | {s['refused_by_model']} |",
        f"| Answered anyway | {len(s['hallucinated'])} |",
        f"\nMedian time per question: {s['median_seconds']:.1f} s",
    ]
    md += [f"- answered anyway: {q}" for q in s["hallucinated"]]
    return "\n".join(md)


def settings_snapshot(settings) -> dict:
    return {
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "min_relevance": settings.min_relevance,
        "min_keyword_coverage": settings.min_keyword_coverage,
        "max_context_chars": settings.max_context_chars,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("retrieval", help="compare retrieval methods")
    r.add_argument("--top-k", type=int, default=5)
    r.add_argument("--show-misses", action="store_true")
    r.set_defaults(func=cmd_retrieval)
    b = sub.add_parser("beir", help="compare retrieval methods on a public BEIR benchmark")
    b.add_argument("--dataset", default="scifact")
    b.add_argument("--k", type=int, default=10)
    b.set_defaults(func=cmd_beir)
    a = sub.add_parser("answers", help="evaluate generated answers (needs an LLM)")
    a.add_argument("--mode", choices=RETRIEVAL_MODES, default="hybrid")
    a.add_argument("--top-k", type=int, default=None)
    a.add_argument(
        "--judge-model",
        default="openai/gpt-oss-120b",
        help="model for LLM-as-judge; empty string to skip judging",
    )
    a.add_argument("--limit", type=int, default=None, help="only the first N questions")
    a.add_argument("--delay", type=float, default=2.0, help="seconds between LLM requests")
    a.add_argument("--fresh", action="store_true", help="ignore saved progress")
    a.set_defaults(func=cmd_answers)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
