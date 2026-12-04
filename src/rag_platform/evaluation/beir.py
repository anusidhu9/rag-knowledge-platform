"""Ranking evaluation on a public BEIR benchmark (default: SciFact).

Our own labeled corpus is small (25 chunks), so every method finds the
answer in its top 5 and they cannot be told apart. BEIR datasets
(Thakur et al., 2021) are the standard benchmark for comparing retrieval
methods, with expert relevance labels and published baseline scores.

SciFact: 5,183 scientific abstracts, 300 test claims. The dataset is
downloaded into data/eval/beir (git-ignored) and never committed; its licence
(CC BY-NC 2.0) allows this non-commercial evaluation use.

Documents go through the real pipeline (cleaning, chunking, embedding,
ChromaDB). Retrieval returns chunks; as in BEIR, results are scored per
*document*, so chunks are mapped back to their abstract and deduplicated.
"""

import csv
import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

from rag_platform.config import PROJECT_ROOT
from rag_platform.evaluation.metrics import hit_at_k, mean, ndcg_at_k, reciprocal_rank
from rag_platform.retrieval import Retriever

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
BEIR_DIR = PROJECT_ROOT / "data" / "eval" / "beir"
_NEEDED = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")


@dataclass(frozen=True)
class BeirDataset:
    name: str
    corpus: dict[str, str]  # doc id -> "title\n\ntext"
    queries: dict[str, str]  # query id -> text (test queries only)
    qrels: dict[str, set[str]]  # query id -> relevant doc ids


def download(name: str = "scifact", dest: Path = BEIR_DIR) -> Path:
    """Download and extract a BEIR dataset once; returns its folder."""
    folder = dest / name
    if all((folder / f).exists() for f in _NEEDED):
        return folder
    response = httpx.get(BEIR_URL.format(name=name), follow_redirects=True, timeout=300)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member in _NEEDED:
            target = folder / member
            target.parent.mkdir(parents=True, exist_ok=True)
            # Extract by known name only (never trust paths inside an archive).
            target.write_bytes(archive.read(f"{name}/{member}"))
    return folder


def load(folder: Path) -> BeirDataset:
    qrels: dict[str, set[str]] = {}
    with open(folder / "qrels" / "test.tsv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    corpus, queries = {}, {}
    for line in (folder / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        corpus[doc["_id"]] = f"{doc.get('title', '')}\n\n{doc['text']}".strip()
    for line in (folder / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["_id"] in qrels:
            queries[q["_id"]] = q["text"]
    return BeirDataset(folder.name, corpus, queries, qrels)


def filename_for(doc_id: str) -> str:
    return f"{doc_id}.txt"


def doc_ranking(chunk_filenames: Sequence[str]) -> list[str]:
    """Chunk results -> document IDs in rank order, first occurrence wins.

    >>> doc_ranking(["7.txt", "3.txt", "7.txt", "9.txt"])
    ['7', '3', '9']
    """
    seen: dict[str, None] = {}
    for name in chunk_filenames:
        seen.setdefault(name.removesuffix(".txt"), None)
    return list(seen)


def evaluate(
    retriever: Retriever, dataset: BeirDataset, k: int = 10, chunk_depth: int = 40
) -> dict:
    """nDCG@k, Recall@k, MRR@k and Hit@1 at document level, averaged over queries."""
    per_query = {}
    for qid, text in dataset.queries.items():
        results = retriever.retrieve(text, top_k=chunk_depth)
        docs = doc_ranking([r.chunk.filename for r in results])[:k]
        relevant = dataset.qrels[qid]
        relevance = [d in relevant for d in docs]
        per_query[qid] = {
            "ndcg@k": ndcg_at_k(relevance, k, len(relevant)),
            "recall@k": len(relevant.intersection(docs)) / len(relevant),
            "mrr@k": reciprocal_rank(relevance),
            "hit@1": hit_at_k(relevance, 1),
        }
    metrics = ("ndcg@k", "recall@k", "mrr@k", "hit@1")
    return {
        "summary": {m: mean([p[m] for p in per_query.values()]) for m in metrics},
        "per_query": per_query,
    }
