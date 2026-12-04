"""REST API for the RAG Knowledge Platform.

Run locally:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive documentation.

The API is a thin layer: every endpoint delegates to the ``rag_platform``
library. Heavy components (embedding model, vector store, LLM client) are
created once, on first use, and shared between requests.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile, status

import rag_platform
from api.schemas import (
    AskRequest,
    AskResponse,
    DocumentOut,
    ErrorResponse,
    HealthResponse,
    IndexResponse,
    Passage,
    SearchRequest,
    SearchResponse,
)
from rag_platform.config import Settings, get_settings
from rag_platform.embeddings import get_embedder
from rag_platform.generation import LLMConfigError, LLMError, LLMRateLimitError, build_llm
from rag_platform.indexing import DocumentIndexer, build_vector_store
from rag_platform.ingestion import DocumentParseError, DocumentValidationError
from rag_platform.rag import RAGPipeline
from rag_platform.retrieval import build_retriever
from rag_platform.vectorstore import ChromaVectorStore


class Services:
    """The long-lived components, built once per process."""

    def __init__(self, settings: Settings, store: ChromaVectorStore, embedder, llm):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.indexer = DocumentIndexer(store, embedder, settings)
        self.llm = llm
        self.retrievers = {}  # mode -> retriever (keeps BM25 indexes warm)

    def retriever(self, mode: str | None = None):
        mode = mode or self.settings.retrieval_mode
        if mode not in self.retrievers:
            self.retrievers[mode] = build_retriever(mode, self.store, self.embedder, self.settings)
        return self.retrievers[mode]

    def pipeline(self) -> RAGPipeline:
        return RAGPipeline(self.retriever(), self.llm, self.settings)


@lru_cache
def get_services() -> Services:
    settings = get_settings()
    try:
        llm = build_llm(settings)
    except LLMConfigError:
        llm = None  # reported per request by /ask, so /health and search still work
    return Services(settings, build_vector_store(settings), get_embedder(settings), llm)


ServicesDep = Annotated[Services, Depends(get_services)]

app = FastAPI(
    title="RAG Knowledge Platform API",
    version=rag_platform.__version__,
    description=(
        "Upload PDF/TXT documents, search them with semantic, keyword, or hybrid retrieval, "
        "and ask questions answered only from the documents, with page citations."
    ),
)

ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    415: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(services: ServicesDep) -> HealthResponse:
    s = services.settings
    return HealthResponse(
        version=rag_platform.__version__,
        documents=len(services.store.list_documents()),
        chunks=services.store.count(),
        retrieval_mode=s.retrieval_mode,
        llm_provider=services.llm.name if services.llm else "none",
        llm_model=services.llm.model if services.llm else "",
    )


@app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
def list_documents(services: ServicesDep) -> list[DocumentOut]:
    return [DocumentOut.from_indexed(d) for d in services.store.list_documents()]


@app.post(
    "/documents",
    response_model=IndexResponse,
    status_code=status.HTTP_201_CREATED,
    responses={k: ERRORS[k] for k in (413, 415, 422)},
    tags=["documents"],
)
def upload_document(
    file: UploadFile,
    services: ServicesDep,
    force: Annotated[bool, Query(description="Re-index even if unchanged")] = False,
) -> IndexResponse:
    """Upload a PDF or TXT file; it is validated, chunked, embedded, and indexed.

    Unchanged files are skipped (status "skipped"), so re-uploading is cheap.
    """
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)  # never read more than one byte past the limit
    if len(data) > limit:
        raise HTTPException(413, f"File exceeds the {services.settings.max_upload_mb} MB limit.")
    try:
        result = services.indexer.index_bytes(file.filename or "upload", data, force=force)
    except DocumentValidationError as exc:
        raise HTTPException(415, str(exc)) from exc
    except DocumentParseError as exc:
        raise HTTPException(422, str(exc)) from exc
    return IndexResponse.from_result(result)


@app.delete(
    "/documents/{doc_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: ERRORS[404]},
    tags=["documents"],
)
def delete_document(doc_id: str, services: ServicesDep) -> None:
    if services.store.delete_document(doc_id) == 0:
        raise HTTPException(404, f"No document with ID '{doc_id}'.")


@app.post("/search", response_model=SearchResponse, tags=["query"])
def search(request: SearchRequest, services: ServicesDep) -> SearchResponse:
    """Retrieve relevant passages without generating an answer."""
    retriever = services.retriever(request.mode)
    results = retriever.retrieve(request.query, top_k=request.top_k, doc_ids=request.doc_ids)
    return SearchResponse(
        query=request.query,
        mode=retriever.name,
        results=[Passage.from_result(r) for r in results],
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={k: ERRORS[k] for k in (429, 502, 503)},
    tags=["query"],
)
def ask(request: AskRequest, services: ServicesDep) -> AskResponse:
    """Answer a question from the indexed documents, with cited sources.

    ``status`` is "answered", "insufficient_evidence" (the documents don't
    support an answer), or "retrieval_only" (no LLM configured: the relevant
    passages are returned instead).
    """
    if services.llm is None and services.settings.llm_provider != "none":
        try:
            build_llm(services.settings)  # re-raise the configuration problem
        except LLMConfigError as exc:
            raise HTTPException(503, f"LLM is not configured correctly: {exc}") from exc
    try:
        answer = services.pipeline().ask(request.question, request.top_k, request.doc_ids)
    except LLMRateLimitError as exc:
        headers = {"Retry-After": str(int(exc.retry_after))} if exc.retry_after else None
        raise HTTPException(429, str(exc), headers=headers) from exc
    except LLMConfigError as exc:
        raise HTTPException(503, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
    return AskResponse.from_answer(answer)
