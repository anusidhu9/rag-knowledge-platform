# Architecture

## Design principles

1. **Core library first.** All RAG logic lives in `src/rag_platform`. The FastAPI app (`api/`) and Streamlit app (`ui/`) only call into it. This keeps logic testable without a UI and lets both front ends share one implementation.
2. **One module per pipeline stage.** Each stage has one job and a small interface, so it can be tested and swapped independently.
3. **Configuration in one place.** `config.py` holds every tunable value; secrets come only from environment variables or `.env`.
4. **Pluggable LLM providers.** Generation goes through a provider interface, so changing the LLM (local or hosted) needs no changes elsewhere.
5. **Laptop-friendly.** CPU-only PyTorch, a small embedding model, an embedded vector DB, and batched processing to keep memory low.

## Data flow

### Indexing (on upload)

```
file ─► ingestion  ─► processing ─► embeddings ─► vectorstore
        validate,      clean,        encode         persist chunks,
        extract text   chunk with    chunks         vectors, metadata
        per page       metadata      (skip if file
                                     hash unchanged)
```

### Querying

```
question ─► retrieval ─────────────────► generation ─► answer + citations
            semantic (ChromaDB)            prompt with
            + keyword (BM25)               retrieved context;
            → hybrid fusion                refuse if evidence
            → relevance filter             is insufficient
```

## Modules

| Module | Responsibility | Phase |
|---|---|---|
| `config` | Typed settings from env / `.env` | 1 |
| `models` | Shared dataclasses: `Document`, `Page`, `Chunk` | 2 |
| `ingestion` | File type/size validation, PDF/TXT text extraction | 2 |
| `processing` | Text cleaning, chunking, metadata | 2 |
| `embeddings` | Sentence Transformers wrapper, caching by content hash | 3 |
| `vectorstore` | ChromaDB persistence, CRUD on documents | 3 |
| `retrieval` | Semantic, BM25, TF-IDF, hybrid (RRF), relevance filtering | 4 |
| `generation` | Prompt construction, LLM provider interface | 5 |
| `evaluation` | Labeled dataset loading (4); retrieval and answer-quality metrics (7) | 4, 7 |

## Data models

```
Document(doc_id, filename, file_type, content_hash, pages: [Page(number, text)], metadata)
   │  chunk_document()
   ▼
Chunk(chunk_id, doc_id, text, page_number, chunk_index, filename)
```

`Chunk.metadata()` returns a flat dict (`doc_id`, `filename`, `page_number`, `chunk_index`), the format ChromaDB stores alongside each vector.

## Ingestion API (Phase 2)

```python
from rag_platform.ingestion import load_document, load_file
from rag_platform.processing import chunk_document

doc = load_file("report.pdf")  # or load_document(filename, raw_bytes) for uploads
chunks = chunk_document(doc)  # list[Chunk], ready to embed
```

Errors are raised as `DocumentValidationError` (rejected upload) or `DocumentParseError` (file could not be read), both subclasses of `ValueError` with user-friendly messages.

## Indexing API (Phase 3)

```python
from rag_platform.indexing import build_indexer

indexer = build_indexer()  # real model + ChromaDB from settings
result = indexer.index_file("report.pdf")  # or index_bytes(filename, data) for uploads
print(result.status, result.num_chunks)  # "indexed" | "reindexed" | "skipped"

store = indexer.store
store.list_documents()  # [IndexedDocument(...), ...]
hits = store.query(indexer.embedder.embed_query("question"), top_k=5)
store.delete_document(result.doc_id)
```

```
DocumentIndexer ──uses──► EmbeddingModel (protocol)  ◄── SentenceTransformerEmbedder (real)
       │                                              ◄── FakeEmbedder (tests)
       └──uses──► ChromaVectorStore ──► data/chroma/ (persistent)
```

Each stored chunk record holds: `id` (chunk ID), `embedding` (384 floats), `document` (chunk text), and `metadata` (chunk fields + document fields: `filename`, `file_type`, `content_hash`, `page_count`, `num_chunks`, `chunk_size`, `chunk_overlap`, `indexed_at`).

## Retrieval API (Phase 4)

```python
from rag_platform.retrieval import build_retriever

retriever = build_retriever()  # mode from settings: hybrid | semantic | bm25 | tfidf
for r in retriever.retrieve("What does policy SEC-204 require?", top_k=5):
    print(r.chunk.filename, r.chunk.page_number, r.score, r.semantic_score, r.keyword_coverage)
```

```
               ┌─► store.query(query_vector, 20) ──► semantic ranking ─┐
query ─► embed ┤                                                       ├─► RRF ─► filter ─► top_k
               └─► BM25 (in-memory, auto-refresh) ─► keyword ranking ──┘    (similarity ≥ 0.25
                                                                             OR coverage ≥ 0.6)
```

`RetrievalResult` carries the evidence for each hit (`score`, `semantic_score`, `keyword_score`, `keyword_coverage`), which the UI will show to users.

## RAG pipeline (Phase 5)

```
question ─► retriever ─► relevant passages? ── no ──► "insufficient evidence" (no LLM call)
                               │ yes
                               ▼
                 select_context (≤ 6,000 chars) ─► numbered excerpts [1] [2] ...
                               │
          LLM configured? ── no ──► passages with citations ("retrieval_only")
                               │ yes
                               ▼
            system prompt (rules) + excerpts + question ─► LLMProvider.chat()
                               │
                               ▼
      refusal? ─► insufficient_evidence      else ─► parse [n] citations ─► RAGAnswer
                                                      (+ warnings if invalid/missing)
```

```python
from rag_platform.rag import build_pipeline

answer = build_pipeline().ask("What does policy SEC-204 require?")
answer.status  # "answered" | "insufficient_evidence" | "retrieval_only"
answer.answer  # text with [n] citations
answer.cited_sources  # [Source(number, result)] -> .label == "file.pdf, page 3"
answer.warnings
```

### LLM providers
`LLMProvider` is a protocol with one method, `chat(messages, temperature, max_tokens) -> str`. `OpenAICompatibleLLM` implements it for Groq, Gemini, OpenRouter, Ollama, and custom endpoints; tests use scripted fakes and `httpx.MockTransport`.

### API layer
`api/main.py` (FastAPI) holds one `Services` object per process (store, embedder, indexer, LLM, cached retrievers) and maps library exceptions to HTTP codes (415/413/422 for uploads; 429/502/503 for LLM problems). See [api.md](api.md).

## User interface (Phase 6)

```
streamlit run ui/app.py
   │  st.cache_resource ─► create_services()  (once per process; model warmed up)
   ▼
 Sidebar: metrics, LLM status, retrieval method, passages, document filter
 Tabs:   Chat ─► services.pipeline(mode).ask(question, top_k, doc_ids) ─► render_answer()
         Documents ─► services.indexer.index_bytes() / store.delete_document()
         Search ─► services.retriever(mode).retrieve() ─► render_passage()
```

Both front ends share `rag_platform.service.Services`:

```
  ui/app.py ──┐
              ├──► Services(store, embedder, indexer, llm, retrievers) ──► rag_platform library
 api/main.py ─┘
```

This document is updated as each phase is implemented.
