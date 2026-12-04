"""The RAG pipeline: question -> retrieve -> prompt -> LLM -> checked, cited answer.

Safety checks around the LLM:
  * No relevant passages retrieved -> answer "insufficient evidence" WITHOUT
    calling the LLM (saves free-tier quota and cannot hallucinate).
  * The model's fixed refusal sentence is detected -> "insufficient evidence".
  * Citations like [2] are parsed and mapped back to document + page. Citing
    an excerpt that doesn't exist, or citing nothing at all, adds a warning
    so the user knows to verify the answer.
  * No LLM configured -> the most relevant passages are returned with
    citations ("retrieval-only" mode), so the app works without any API key.
"""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from rag_platform.config import Settings, get_settings
from rag_platform.generation.llm import LLMProvider, build_llm
from rag_platform.generation.prompts import REFUSAL, build_messages, select_context
from rag_platform.retrieval import RetrievalResult, Retriever, build_retriever

AnswerStatus = Literal["answered", "insufficient_evidence", "retrieval_only"]

# "[1]" or "[1, 3]". Some models (e.g. gpt-oss) use CJK brackets "【1】" or
# full-width "［1］"; these are accepted too (found in live testing).
_CITATION = re.compile(r"[\[【［]\s*(\d+(?:\s*,\s*\d+)*)\s*[\]】］]")
_REFUSAL_PATTERNS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information in the provided",
    "documents do not contain",
    "excerpts do not contain",
)


@dataclass(frozen=True)
class Source:
    """An excerpt given to the LLM, numbered as it appeared in the prompt."""

    number: int
    result: RetrievalResult

    @property
    def label(self) -> str:
        return f"{self.result.chunk.filename}, page {self.result.chunk.page_number}"


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    status: AnswerStatus
    sources: list[Source]  # everything shown to the LLM
    cited_numbers: list[int]  # valid citation numbers used in the answer, in order
    warnings: list[str] = field(default_factory=list)
    provider: str = "none"
    model: str = ""
    seconds: float = 0.0

    @property
    def cited_sources(self) -> list[Source]:
        by_number = {s.number: s for s in self.sources}
        return [by_number[n] for n in self.cited_numbers]


def parse_citations(answer: str) -> list[int]:
    """All citation numbers in order of first appearance: "[2][1, 3]" -> [2, 1, 3].

    >>> parse_citations("Cheaper books【1】 and italic type [2].")
    [1, 2]
    """
    numbers: list[int] = []
    for group in _CITATION.findall(answer):
        for n in group.split(","):
            value = int(n)
            if value not in numbers:
                numbers.append(value)
    return numbers


def is_refusal(answer: str) -> bool:
    text = answer.lower().replace("’", "'")
    return REFUSAL.lower() in text or any(p in text for p in _REFUSAL_PATTERNS)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider | None,
        settings: Settings | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()

    def ask(
        self, question: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> RAGAnswer:
        start = time.perf_counter()
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")

        results = self.retriever.retrieve(question, top_k=top_k, doc_ids=doc_ids)
        context = select_context(results, self.settings.max_context_chars)
        sources = [Source(number=i, result=r) for i, r in enumerate(context, start=1)]
        provider, model = (self.llm.name, self.llm.model) if self.llm else ("none", "")

        def finish(answer, status, cited=(), warnings=()):
            return RAGAnswer(
                question=question,
                answer=answer,
                status=status,
                sources=sources,
                cited_numbers=list(cited),
                warnings=list(warnings),
                provider=provider,
                model=model,
                seconds=time.perf_counter() - start,
            )

        if not sources:
            return finish(REFUSAL, "insufficient_evidence")

        if self.llm is None:
            return finish(
                _retrieval_only_answer(sources), "retrieval_only", [s.number for s in sources]
            )

        answer = self.llm.chat(
            build_messages(question, context),
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        if not answer:
            return finish(
                REFUSAL, "insufficient_evidence", warnings=["The model returned an empty answer."]
            )
        if is_refusal(answer):
            return finish(answer, "insufficient_evidence")

        cited = parse_citations(answer)
        valid = [n for n in cited if 1 <= n <= len(sources)]
        warnings = []
        if invalid := [n for n in cited if n not in valid]:
            warnings.append(
                f"The answer cites {', '.join(f'[{n}]' for n in invalid)}, "
                "which do not match any provided excerpt."
            )
        if not valid:
            warnings.append(
                "The answer contains no citations to the documents; verify it against the sources."
            )
        return finish(answer, "answered", valid, warnings)


def _retrieval_only_answer(sources: list[Source]) -> str:
    lines = ["No language model is configured, so here are the most relevant passages:"]
    for s in sources:
        text = " ".join(s.result.chunk.text.split())
        snippet = text if len(text) <= 300 else text[:300].rsplit(" ", 1)[0] + " ..."
        lines.append(f"\n[{s.number}] {s.label}: {snippet}")
    return "\n".join(lines)


def build_pipeline(
    settings: Settings | None = None, retriever: Retriever | None = None
) -> RAGPipeline:
    """Wire up the configured retriever and LLM provider."""
    settings = settings or get_settings()
    return RAGPipeline(
        retriever or build_retriever(settings=settings), build_llm(settings), settings
    )
