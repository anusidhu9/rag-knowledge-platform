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
