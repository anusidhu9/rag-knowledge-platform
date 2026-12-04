"""Request and response models for the REST API.

Pydantic models validate incoming JSON and generate the OpenAPI schema shown
at /docs, so the API documentation can never drift from the code.
"""

from typing import Literal

from pydantic import BaseModel, Field

from rag_platform.indexing import IndexResult
from rag_platform.rag import RAGAnswer
from rag_platform.retrieval import RetrievalResult
from rag_platform.vectorstore import IndexedDocument


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    documents: int
    chunks: int
    retrieval_mode: str
    llm_provider: str
    llm_model: str


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int
    num_chunks: int
    indexed_at: str

    @classmethod
    def from_indexed(cls, d: IndexedDocument) -> "DocumentOut":
        return cls(**{f: getattr(d, f) for f in cls.model_fields})


class IndexResponse(BaseModel):
    doc_id: str
    filename: str
    status: Literal["indexed", "reindexed", "skipped"]
    num_chunks: int
    seconds: float
    message: str

    @classmethod
    def from_result(cls, r: IndexResult) -> "IndexResponse":
        return cls(**{f: getattr(r, f) for f in cls.model_fields})


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "semantic", "bm25", "tfidf"] | None = None
    doc_ids: list[str] | None = None


class Passage(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    score: float
    retriever: str
    semantic_score: float | None = None
    keyword_coverage: float | None = None

    @classmethod
    def from_result(cls, r: RetrievalResult) -> "Passage":
        c = r.chunk
        return cls(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            filename=c.filename,
            page_number=c.page_number,
            text=c.text,
            score=r.score,
            retriever=r.retriever,
            semantic_score=r.semantic_score,
            keyword_coverage=r.keyword_coverage,
        )


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[Passage]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None


class SourceOut(Passage):
    number: int
    cited: bool


class AskResponse(BaseModel):
    question: str
    answer: str
    status: Literal["answered", "insufficient_evidence", "retrieval_only"]
    sources: list[SourceOut]
    warnings: list[str]
    provider: str
    model: str
    seconds: float

    @classmethod
    def from_answer(cls, a: RAGAnswer) -> "AskResponse":
        cited = set(a.cited_numbers)
        sources = [
            SourceOut(
                **Passage.from_result(s.result).model_dump(),
                number=s.number,
                cited=s.number in cited,
            )
            for s in a.sources
        ]
        return cls(
            question=a.question,
            answer=a.answer,
            status=a.status,
            sources=sources,
            warnings=a.warnings,
            provider=a.provider,
            model=a.model,
            seconds=a.seconds,
        )


class ErrorResponse(BaseModel):
    detail: str
