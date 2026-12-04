# Development Progress

## Phase 1: Project initialization and GitHub setup ✅

**Completed:** 2026-12-03

- Created the project structure (`src/` layout with one package per pipeline stage).
- Set up a virtual environment with CPU-only PyTorch and the full dependency stack.
- Added `requirements.txt` (pinned), `pyproject.toml` (packaging, pytest, ruff config), `.gitignore`, and `.env.example`.
- Implemented `config.py`: typed settings with env-var overrides and secret masking.
- Added smoke tests for configuration.
- Wrote initial README and docs (architecture, methodology, requirements).
- Initialized Git and published to GitHub.

**Environment verified:** Windows 11, Python 3.14, Git 2.56, GitHub CLI 2.105.

## Phase 2: Document ingestion and preprocessing ✅

**Completed:** 2026-12-03

- `models.py`: shared `Document`, `Page`, `Chunk` dataclasses.
- `ingestion/validation.py`: extension, size, empty-file, and content-signature checks; filename sanitization.
- `ingestion/loaders.py`: per-page PDF extraction (PyMuPDF block mode), TXT decoding with encoding fallbacks, SHA-256 content-addressed document IDs; clear errors for corrupted, encrypted, and scanned PDFs.
- `processing/cleaning.py`: Unicode normalization, hyphenation repair, line re-joining, whitespace cleanup.
- `processing/chunking.py`: recursive paragraph/sentence/word splitter with overlap; page-preserving, deterministic chunk IDs.
- `scripts/inspect_document.py`: CLI to inspect extraction and chunking of any file.
- Tests: 58 passing (unit + integration + doctest), 99% line coverage of the package.

**Issues found and fixed during this phase**
- `Path.suffix` treats `.pdf` / `..pdf` as having no extension, so sanitization dropped the extension. Replaced with an explicit extension parser shared by validation and sanitization.
- Plain-text PDF extraction lost paragraph breaks, which merged paragraphs into the same chunk. Switched to block-mode extraction; added a regression test.

## Phase 3: Embedding generation and vector database ✅

**Completed:** 2026-12-03

- `embeddings/embedder.py`: lazy, thread-safe, offline-first Sentence Transformers wrapper producing normalized float32 vectors; `EmbeddingModel` protocol.
- `vectorstore/chroma_store.py`: persistent ChromaDB store (cosine HNSW) with add/upsert, query with document filter, list/get/delete documents, clear, and an embedding-model mismatch guard.
- `indexing.py`: `DocumentIndexer` skips unchanged documents (content hash + chunk settings), detects duplicates under new names, re-indexes safely when settings change.
- `scripts/index_documents.py`: `add` / `list` / `search` / `delete` / `clear` commands.
- Tests: 86 passing. Unit tests use a fake hashing embedder (fast, no PyTorch); integration tests use the real model and check normalization, paraphrase similarity, and that semantic search finds the correct page.

**Issues found and fixed during this phase**
- ChromaDB's `get_or_create_collection` silently ignores settings for an existing collection. Added an explicit embedding-model check.
- The model contacted huggingface.co on every load (slower, rate-limit warning, fails offline). It now loads from the local cache first.
- Measured a ~16 s library import time on Windows; mitigated by lazy, once-per-process loading (documented).
- Filtered a ChromaDB-internal `DeprecationWarning` on Python 3.14 (third-party code).

## Phase 4: Semantic and hybrid retrieval ✅

**Completed:** 2026-12-04

- `retrieval/keyword.py`: BM25 (Lucene IDF) and TF-IDF baseline on scikit-learn sparse matrices; IDF-weighted keyword coverage; in-memory index that refreshes when documents change.
- `retrieval/semantic.py`, `retrieval/hybrid.py`: semantic retriever; hybrid retriever using Reciprocal Rank Fusion with a two-signal relevance filter (similarity OR keyword coverage).
- `retrieval/__init__.py`: `build_retriever(mode)` factory; retrieval settings in `config.py`.
- `eval/`: original 5-document sample corpus and 28 labeled queries (paraphrase / keyword / unanswerable); `evaluation/dataset.py` loader with evidence-phrase relevance.
- `scripts/compare_retrievers.py`: retriever comparison and threshold calibration; `search --mode` in `index_documents.py`.
- Removed the `rank-bm25` dependency.
- Tests: 130 passing (incl. regression tests for BM25 IDF, keyword rescue, and calibrated behaviour on the sample corpus).

**Findings and fixes**
- `rank_bm25` Okapi IDF scored a matching chunk 0 (and negative in tiny corpora). Replaced with our own BM25 using an always-positive IDF.
- Similarity-only filtering discarded exact-name matches ("Aldus Manutius", similarity 0.145). Added keyword coverage as a second relevance signal.
- Near-topic unanswerable questions (similarity up to 0.485) pass any reasonable threshold. This is documented as a requirement for the Phase 5 prompt.
- The sample set is too small to rank retrievers (all near ceiling); a harder benchmark is planned for Phase 7.

## Phase 5: Complete RAG pipeline and REST API ✅

**Completed:** 2026-12-04

- Researched current free LLM tiers (Groq, Gemini, OpenRouter, Ollama); chose a provider-agnostic design.
- `generation/llm.py`: one OpenAI-compatible HTTP client for all providers; retries with `Retry-After`, fail-fast on long waits, clear configuration errors; `list_models()`.
- `generation/prompts.py`: grounded system prompt (excerpts only, `[n]` citations, fixed refusal sentence, injection guard), context budget.
- `rag.py`: `RAGPipeline` with no-LLM-call refusal, refusal detection, citation parsing and validation, warnings, retrieval-only mode.
- `api/`: FastAPI app with `/health`, `/documents` (list/upload/delete), `/search`, `/ask`; `docs/api.md`.
- `scripts/check_llm.py`, `scripts/ask.py`; LLM settings and `.env.example` guidance.
- Tests: 177 passing (mock-HTTP LLM tests, scripted-LLM pipeline tests, API tests via FastAPI TestClient). Real server verified with curl.

**Notes**
- Deciding 413 vs 415 by searching the error message was fragile; the API now checks the size directly.
- Not yet verified: real-model answer quality and refusal behaviour (needs an API key). Planned spot check + Phase 7 faithfulness evaluation.

## Phase 6: Streamlit user interface ✅

**Completed:** 2026-12-04

- `ui/app.py`: Chat (status badges, cited sources, highlighted passages, warnings, history), Documents (multi-file upload with progress, document table, delete with confirmation), Search (raw retrieval per method with scores), sidebar settings and LLM status.
- `ui/components.py`: HTML-safe keyword highlighting and score summaries.
- `rag_platform/service.py`: shared `Services` moved out of the API; API now reports LLM misconfiguration from it.
- `.streamlit/config.toml`: theme, 20 MB upload limit, telemetry off, developer toolbar hidden.
- Tests: AppTest smoke tests of the real script, component unit tests, API misconfiguration test.
- Screenshots in `docs/images/` from the real app driven in Edge.

**Issues found by the visual check and fixed**
- Chat input rendered between messages inside the tab; new messages are now drawn into a container placed before the input.
- Truncated retrieval-method dropdown; short names plus caption and tooltip now.
- Table numbers rendered as small badges; now plain text.
- Developer "Deploy" button visible; toolbar set to viewer mode.

### Follow-up: live LLM check (2026-12-04)
- Groq key configured locally (`.env`, git-ignored). Three free-tier chat models answered sample questions correctly with citations and refused both near-topic unanswerable questions.
- Fixed: citations in `【1】` style (gpt-oss-120b) were not recognized; `check_llm.py` gave reasoning models too few tokens.

## Phase 7: Evaluation ✅

**Completed:** 2026-12-04

- `rag_platform/evaluation/`: metrics (Hit@k, MRR, Precision@k, Recall@k, nDCG@k, bootstrap CIs, fact matching), retrieval evaluation, answer evaluation with LLM-as-judge, BEIR loader, evaluation corpus builder (text → PDF).
- `scripts/evaluate.py`: `beir`, `retrieval`, `answers` subcommands; resumable; results in `eval/results/`.
- Dataset v2: 6 new documents incl. a 3-page PDF; 76 questions in 5 types with page-aware evidence and expected answer facts.
- Results: SciFact nDCG@10 hybrid 0.705 vs. TF-IDF 0.573 (+23%); own set 100% correct, 100% faithful (judge), 100% refusals.
- Report: `docs/evaluation.md`, README results section.

**Issues found and fixed**
- Own corpus too small to separate retrieval methods (25 chunks) → added BEIR SciFact.
- Scorer false negatives on narrow no-break spaces and number ranges in gpt-oss output; over-correction caught by re-scoring.
- Found: Qwen sometimes cites non-existent excerpt numbers when only one excerpt is given (2/63); already flagged by the app's citation check.
