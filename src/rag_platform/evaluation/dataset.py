"""Labeled evaluation queries (see eval/retrieval_queries.json).

Relevance is judged by *evidence phrases*, not chunk IDs: a chunk is relevant
to a query if it comes from the labeled document (and page, when given) and
contains the phrase. Chunk IDs change whenever chunking settings change;
evidence phrases do not.

Each answerable query also lists ``expected`` facts that a correct answer must
state, used for the answer-level evaluation.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from rag_platform.config import PROJECT_ROOT
from rag_platform.models import Chunk

EVAL_DIR = PROJECT_ROOT / "eval"
QUERY_TYPES = ("paraphrase", "keyword", "distractor", "multi_doc", "unanswerable")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Evidence:
    doc: str  # filename
    evidence: str  # phrase that a relevant chunk must contain
    page: int | None = None  # 1-based page, for multi-page documents

    def matches(self, chunk: Chunk) -> bool:
        # Collapse whitespace so evidence still matches after text cleaning.
        return (
            chunk.filename == self.doc
            and (self.page is None or chunk.page_number == self.page)
            and _normalize(self.evidence) in _normalize(chunk.text)
        )


# A fact is one phrase, or a tuple of acceptable alternatives ("three" / "3").
Fact = tuple[str, ...]


@dataclass(frozen=True)
class EvalQuery:
    id: str
    type: str
    question: str
    relevant: tuple[Evidence, ...]
    expected: tuple[Fact, ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)

    def is_relevant(self, chunk: Chunk) -> bool:
        return any(e.matches(chunk) for e in self.relevant)

    def evidence_found(self, chunk: Chunk) -> set[int]:
        """Indexes of the evidence items this chunk satisfies (for recall)."""
        return {i for i, e in enumerate(self.relevant) if e.matches(chunk)}


def load_queries(path: str | Path = EVAL_DIR / "retrieval_queries.json") -> list[EvalQuery]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalQuery(
            id=q["id"],
            type=q["type"],
            question=q["question"],
            relevant=tuple(Evidence(**r) for r in q["relevant"]),
            expected=tuple((f,) if isinstance(f, str) else tuple(f) for f in q.get("expected", [])),
        )
        for q in data["queries"]
    ]
