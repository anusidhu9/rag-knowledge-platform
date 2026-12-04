# API Reference

The REST API exposes ingestion, retrieval, and question answering over HTTP.

```powershell
uvicorn api.main:app --reload            # http://127.0.0.1:8000
```

Interactive documentation, generated from the code (always up to date):
- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

All errors return JSON `{"detail": "<human-readable message>"}`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, document/chunk counts, active retrieval mode and LLM |
| GET | `/documents` | List indexed documents (newest first) |
| POST | `/documents` | Upload and index a PDF/TXT file (multipart field `file`) |
| DELETE | `/documents/{doc_id}` | Remove a document and its chunks |
| POST | `/search` | Retrieve passages (no LLM) |
| POST | `/ask` | Answer a question with cited sources |

### POST /documents
Query parameter `force=true` re-indexes even if unchanged.

```powershell
curl -X POST http://127.0.0.1:8000/documents -F "file=@report.pdf"
```
```json
{"doc_id": "6e2e83eee631d5c7", "filename": "report.pdf", "status": "indexed",
 "num_chunks": 14, "seconds": 2.3, "message": "Indexed 14 chunks in 2.3s."}
```
`status` is `indexed`, `reindexed`, or `skipped` (identical content already indexed).

| Code | When |
|---|---|
| 201 | Indexed (or skipped) |
| 413 | Larger than `RAG_MAX_UPLOAD_MB` |
| 415 | Not a valid PDF/TXT (checked by content, not just extension) |
| 422 | Corrupted, password-protected, or scanned (no text) PDF |

### POST /search
```json
{"query": "inverter fault code F-27", "top_k": 5, "mode": "hybrid", "doc_ids": null}
```
`mode`: `hybrid` (default from settings), `semantic`, `bm25`, `tfidf`. `doc_ids` restricts the search to specific documents.

Response: `results[]` with `chunk_id`, `doc_id`, `filename`, `page_number`, `text`, `score`, `retriever`, `semantic_score`, `keyword_coverage`.

### POST /ask
```json
{"question": "What does policy SEC-204 require?", "top_k": 5, "doc_ids": null}
```
Illustrative response (answer wording depends on the configured model):
```json
{
  "question": "What does policy SEC-204 require?",
  "answer": "Passwords must have at least 14 characters and be changed every 180 days [1].",
  "status": "answered",
  "sources": [{"number": 1, "cited": true, "filename": "it_security_handbook.txt",
               "page_number": 1, "text": "...", "score": 0.033, "...": "..."}],
  "warnings": [],
  "provider": "groq",
  "model": "<model id>",
  "seconds": 1.4
}
```

`status`:
- `answered`: the model answered; `sources[].cited` marks the excerpts it cited.
- `insufficient_evidence`: nothing relevant was retrieved (the LLM is not called), or the model stated the documents don't contain the answer.
- `retrieval_only`: no LLM configured; `answer` lists the most relevant passages.

`warnings` flags answers that cite non-existent excerpts or cite nothing.

| Code | When |
|---|---|
| 200 | Any of the statuses above |
| 429 | LLM provider rate limit (free tier); `Retry-After` header when known |
| 502 | LLM provider error (network, server error) |
| 503 | LLM misconfigured (missing/invalid key, unknown model) |

## Design notes
- Endpoints are thin wrappers around the `rag_platform` library, which holds all logic.
- The embedding model, vector store, LLM client, and keyword indexes are created once per process and shared between requests.
- If the LLM configuration is invalid, `/health`, `/documents`, and `/search` keep working; only `/ask` reports the problem.
