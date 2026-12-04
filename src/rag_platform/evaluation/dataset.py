"""Labeled evaluation queries (see eval/retrieval_queries.json).

Relevance is judged by *evidence phrases*, not chunk IDs: a chunk is relevant
to a query if it comes from the labeled document and contains the phrase.
Chunk IDs change whenever chunking settings change; evidence phrases do not.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag_platform.config import PROJECT_ROOT
from rag_platform.models import Chunk

EVAL_DIR = PROJECT_ROOT / "eval"


@dataclass(frozen=True)
class Evidence:
    doc: str  # filename
    evidence: str  # phrase that a relevant chunk must contain


@dataclass(frozen=True)
class EvalQuery:
    id: str
    type: str  # "paraphrase" | "keyword" | "unanswerable"
    question: str
    relevant: tuple[Evidence, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)

    def is_relevant(self, chunk: Chunk) -> bool:
        # Collapse whitespace so evidence still matches after text cleaning.
        text = " ".join(chunk.text.lower().split())
        return any(
            chunk.filename == e.doc and " ".join(e.evidence.lower().split()) in text
            for e in self.relevant
        )


def load_queries(path: str | Path = EVAL_DIR / "retrieval_queries.json") -> list[EvalQuery]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalQuery(
            id=q["id"],
            type=q["type"],
            question=q["question"],
            relevant=tuple(Evidence(**r) for r in q["relevant"]),
        )
        for q in data["queries"]
    ]
