# RAG Knowledge Platform

A Retrieval-Augmented Generation (RAG) application that lets you upload documents, search them, and ask questions answered **only from your documents**, with source and page citations.

Built entirely with free and open-source tools and designed to run on an ordinary laptop (8 GB RAM, CPU only).

> **Status:** 🚧 In active development. See [Development progress](#development-progress).

---

## Problem statement

Large language models answer fluently but can't see your private documents, and they sometimes invent facts. Searching documents by keyword misses passages that use different words for the same idea.

RAG combines the two:

1. **Retrieve** the passages most relevant to a question from your own documents.
2. **Generate** an answer from those passages only, citing where each claim came from.
3. **Decline** to answer when the documents don't contain enough evidence.

## Planned features

| Area | Capability |
|---|---|
| Ingestion | Upload PDF/TXT, validate type & size, extract text with page numbers |
| Processing | Clean text, split into overlapping chunks, keep document/page metadata |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`), content hashing to skip unchanged files |
| Vector store | Persistent ChromaDB collection with chunk metadata |
| Retrieval | Semantic search, BM25 keyword search, hybrid fusion, relevance threshold |
| Generation | Pluggable LLM providers, grounded prompts, citations, "insufficient evidence" fallback |
| Interface | Streamlit app: upload, chat, source passages, document management |
| API | FastAPI REST endpoints |
| Evaluation | Precision@k, Recall@k, MRR, answer relevance, faithfulness; baseline vs. hybrid |
| Quality | Unit and integration tests with pytest |

## System architecture

```
          ┌────────────┐      ┌────────────┐
 User ───►│ Streamlit  │      │  FastAPI   │◄─── other clients
          └─────┬──────┘      └─────┬──────┘
                └────────┬──────────┘
                         ▼
              ┌──────────────────────┐
              │  rag_platform (core) │
              └──────────────────────┘
 Ingestion ─► Processing ─► Embeddings ─► Vector store (ChromaDB)
  (PyMuPDF)   (clean+chunk) (SentenceTF)          │
                                                  ▼
 Question ─────────────────────────────► Retrieval (semantic + BM25 → hybrid)
                                                  │ top-k chunks
                                                  ▼
                                   Generation (prompt + LLM provider)
                                                  │
                                                  ▼
                                    Answer + source/page citations
```

All logic lives in the `rag_platform` package. The UI and API are thin layers on top, so each piece can be tested on its own. See [docs/architecture.md](docs/architecture.md).

## Technology stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.11+ (developed on 3.14) | Standard for ML tooling |
| PDF parsing | PyMuPDF | Fast, accurate, per-page text extraction |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` | Small (~90 MB), runs well on CPU |
| Vector DB | ChromaDB | Embedded, persistent, no server needed |
| Keyword search / metrics | scikit-learn, rank-bm25 | Lightweight baseline retrieval and evaluation |
| API | FastAPI | Typed, automatic OpenAPI docs |
| UI | Streamlit | Interactive Python UI with no frontend code |
| Config | pydantic-settings + `.env` | Typed settings; secrets stay out of code |
| Testing | pytest | Python testing standard |
| ML runtime | PyTorch (CPU build) | Much smaller install than the CUDA build |

## Project structure

```
rag-knowledge-platform/
├── src/rag_platform/       # Core library
│   ├── config.py           # Central settings (env vars / .env)
│   ├── ingestion/          # File validation and text extraction
│   ├── processing/         # Cleaning and chunking
│   ├── embeddings/         # Embedding generation and caching
│   ├── vectorstore/        # ChromaDB integration
│   ├── retrieval/          # Semantic, keyword, and hybrid search
│   ├── generation/         # Prompting and pluggable LLM providers
│   └── evaluation/         # Retrieval and answer-quality metrics
├── api/                    # FastAPI application
├── ui/                     # Streamlit application
├── tests/                  # unit/ and integration/ tests
├── docs/                   # Architecture, methodology, API, evaluation
├── scripts/                # Helper scripts
├── data/                   # Uploads and vector DB (git-ignored)
├── requirements.txt
└── pyproject.toml
```

## Installation (Windows)

Requirements: Python 3.11 or newer, Git, about 2 GB free disk space.

```powershell
git clone https://github.com/anusidhu9/rag-knowledge-platform.git
cd rag-knowledge-platform

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# CPU-only PyTorch first: avoids downloading the multi-GB CUDA build
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

copy .env.example .env      # optional: adjust settings

pytest                      # verify the setup (~40 s; downloads the model once)
pytest -m "not integration"  # fast unit tests only (~5 s)
```

> If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## Configuration

All settings live in [`src/rag_platform/config.py`](src/rag_platform/config.py) and can be overridden with environment variables prefixed `RAG_` (for example `RAG_CHUNK_SIZE=600`) or in a local `.env` file. API keys are read only from the environment and are **never** committed.

## Development progress

| Phase | Description | Status |
|---|---|---|
| 1 | Project initialization and GitHub setup | ✅ Complete |
| 2 | Document ingestion and preprocessing | ✅ Complete |
| 3 | Embedding generation and vector database | ✅ Complete |
| 4 | Semantic and hybrid retrieval | ⏳ Next |
| 5 | Complete RAG pipeline (LLM generation) | ⬜ Planned |
| 6 | Streamlit user interface | ⬜ Planned |
| 7 | Evaluation and performance comparison | ⬜ Planned |
| 8 | Testing, optimization, and documentation | ⬜ Planned |
| 9 | Deployment and final presentation | ⬜ Planned |

Detailed log: [docs/progress.md](docs/progress.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Technical methodology](docs/methodology.md)
- [Requirements](docs/requirements.md)
- [Development progress](docs/progress.md)
- API reference, evaluation results, and deployment guide will be added in their phases.

## Usage examples

### Inspect how a document is ingested and chunked

```powershell
python scripts/inspect_document.py path\to\report.pdf --chunks 3
python scripts/inspect_document.py notes.txt --chunk-size 500 --chunk-overlap 80
```

```
File:        sample_rag.pdf (pdf)
Document ID: 6e2e83eee631d5c7
Pages:       2  |  characters: 887
Chunks:      3  (size 400, overlap 80)

--- 6e2e83eee631d5c7-p1-c0 (page 1, 334 chars) ---
Retrieval-Augmented Generation (RAG) improves the factual accuracy of language
models by grounding their answers in external documents. ...
```

### Build and query the vector index

```powershell
python scripts/index_documents.py add path\to\folder      # index all PDF/TXT files
python scripts/index_documents.py list                      # show indexed documents
python scripts/index_documents.py search "How does HNSW speed up search?"
python scripts/index_documents.py delete <DOC_ID>
```

```
  [indexed  ] copy_of_vdb.txt: Indexed 1 chunks in 7.6s.
  [indexed  ] sample_rag.pdf: Indexed 2 chunks in 0.0s.
  [skipped  ] vector_databases.txt: Already indexed, unchanged (same content as 'copy_of_vdb.txt').
```

Re-running `add` on the same folder skips unchanged files without loading the model.
The first run downloads the embedding model (~90 MB) to the Hugging Face cache; after that everything works offline.

### From Python

```python
from rag_platform.ingestion import load_file
from rag_platform.processing import chunk_document

doc = load_file("report.pdf")
for chunk in chunk_document(doc)[:3]:
    print(chunk.filename, chunk.page_number, chunk.text[:80])

from rag_platform.indexing import build_indexer

indexer = build_indexer()
indexer.index_file("report.pdf")
hits = indexer.store.query(indexer.embedder.embed_query("What is RAG?"), top_k=3)
```

## Screenshots and evaluation results

Coming in Phases 6–7.

## Limitations and future scope

Current limitations:
- **No OCR:** scanned PDFs (images of text) are rejected with a clear message.
- **Complex layouts:** multi-column pages, tables, and headers/footers are extracted in reading order but not structurally parsed.
- **Chunks don't cross pages:** a paragraph split by a page break becomes two chunks.
- **CPU only:** embedding large document sets will take minutes rather than seconds.
- **Slow first start:** importing the ML libraries takes ~15-20 s on Windows; the model is then kept in memory.
- **Changing the embedding model** requires clearing and re-building the index (the app detects this and refuses to mix models).

## License

MIT
