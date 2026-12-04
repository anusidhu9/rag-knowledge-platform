"""Shared retrieval types and the text tokenizer used by keyword retrievers."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from rag_platform.models import Chunk


@dataclass(frozen=True)
class RetrievalResult:
    """One retrieved chunk plus the evidence for why it was retrieved."""

    chunk: Chunk
    score: float  # the score this retriever ranked by (higher = better)
    retriever: str  # "semantic" | "bm25" | "tfidf" | "hybrid"
    semantic_score: float | None = None  # cosine similarity to the query, if known
    keyword_score: float | None = None  # BM25 score, if the chunk matched any keyword
    keyword_coverage: float | None = None  # 0-1 share of the query's keywords in the chunk


class Retriever(Protocol):
    """Common interface: every retriever can be swapped for any other."""

    name: str

    def retrieve(
        self, query: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievalResult]: ...


# Words, numbers, and codes joined by - _ . (e.g. "sec-204", "f-27", "pyproject.toml").
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_PARTS = re.compile(r"[-_.]")


def tokenize(text: str) -> list[str]:
    """Lowercase keyword tokens with English stop words removed.

    Compound tokens are kept whole *and* split into parts, so "SEC-204" in a
    document matches queries for "SEC-204", "SEC 204", or just "204".

    >>> tokenize("What does policy SEC-204 require?")
    ['does', 'policy', 'sec-204', 'sec', '204', 'require']
    """
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in ENGLISH_STOP_WORDS:
            continue
        tokens.append(token)
        if _PARTS.search(token):
            tokens.extend(p for p in _PARTS.split(token) if p and p not in ENGLISH_STOP_WORDS)
    return tokens
