# RAG Knowledge Platform

A Retrieval-Augmented Generation (RAG) application that lets you upload documents, search them, and ask questions answered **only from your documents**, with source and page citations.

Built entirely with free and open-source tools and designed to run on an ordinary laptop (8 GB RAM, CPU only).

> **Status:** 🚧 In active development (Phase 7 of 9 complete). See [Development progress](#development-progress).

![Chat interface](docs/images/chat.png)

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
| Keyword search / metrics | scikit-learn | BM25 and TF-IDF built on sparse matrices; evaluation |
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
│   ├── service.py          # Shared components for API and UI
│   ├── ingestion/          # File validation and text extraction
│   ├── processing/         # Cleaning and chunking
│   ├── embeddings/         # Embedding generation and caching
│   ├── vectorstore/        # ChromaDB integration
│   ├── retrieval/          # Semantic, keyword, and hybrid search
│   ├── generation/         # Prompting and pluggable LLM providers
│   └── evaluation/         # Retrieval and answer-quality metrics
├── api/                    # FastAPI application
├── ui/                     # Streamlit application (app.py, components.py)
├── tests/                  # unit/ and integration/ tests
├── docs/                   # Architecture, methodology, API, evaluation
├── eval/                   # Sample corpus + labeled queries for evaluation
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

### Choosing an LLM (optional)

The app works **without any LLM**: questions return the most relevant passages with citations. To get written answers, pick a provider and put its settings in `.env` (git-ignored):

```ini
RAG_LLM_PROVIDER=groq            # groq | gemini | openrouter | ollama | custom
RAG_LLM_API_KEY=your-key-here    # not needed for ollama
RAG_LLM_MODEL=model-id           # see: python scripts/check_llm.py --list-models
```

```powershell
python scripts/check_llm.py --list-models   # models your key can use
python scripts/check_llm.py                 # send a test request
```

Free tiers are rate-limited and change often (details and Dec 2026 figures in [methodology](docs/methodology.md#phase-5-rag-pipeline-and-api)). All providers use the same OpenAI-compatible protocol, so switching is a configuration change.

### Other settings

All settings live in [`src/rag_platform/config.py`](src/rag_platform/config.py) and can be overridden with environment variables prefixed `RAG_` (for example `RAG_CHUNK_SIZE=600`) or in a local `.env` file. API keys are read only from the environment and are **never** committed.

## Development progress

| Phase | Description | Status |
|---|---|---|
| 1 | Project initialization and GitHub setup | ✅ Complete |
| 2 | Document ingestion and preprocessing | ✅ Complete |
| 3 | Embedding generation and vector database | ✅ Complete |
| 4 | Semantic and hybrid retrieval | ✅ Complete |
| 5 | Complete RAG pipeline (LLM generation) and REST API | ✅ Complete |
| 6 | Streamlit user interface | ✅ Complete |
| 7 | Evaluation and performance comparison | ✅ Complete |
| 8 | Testing, optimization, and documentation | ⬜ Planned |
| 9 | Deployment and final presentation | ⬜ Planned |

Detailed log: [docs/progress.md](docs/progress.md).

## Documentation

- [Architecture](docs/architecture.md)
- [Technical methodology](docs/methodology.md)
- [Requirements](docs/requirements.md)
- [API reference](docs/api.md)
- [Development progress](docs/progress.md)
- [Evaluation](docs/evaluation.md): methods, results, and how the evaluation itself was validated
- Deployment guide will be added in Phase 9.

## Usage examples

### Web interface

```powershell
streamlit run ui/app.py          # opens http://localhost:8501
```

Upload PDF/TXT files in **Documents**, ask questions in **Chat**, and compare retrieval methods in **Search**. The first start takes ~20 s while the embedding model loads.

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

### Search with different retrieval strategies

```powershell
python scripts/index_documents.py search "Aldus Manutius" --mode semantic
#  No relevant results (similarity only 0.145: filtered out)
python scripts/index_documents.py search "Aldus Manutius" --mode hybrid
#  #1  printing_press_history.txt, page 1  |  hybrid score 0.033, similarity 0.145, keyword coverage 1.00
```

Hybrid retrieval keeps exact-term matches that semantic search alone would discard. Compare all strategies and see the threshold calibration on the sample set:

```powershell
python scripts/compare_retrievers.py --show-misses
```

### Run the evaluation

```powershell
python scripts/evaluate.py beir        # retrieval methods on BEIR SciFact (downloads ~5 MB once)
python scripts/evaluate.py retrieval   # retrieval on the labeled sample set
python scripts/evaluate.py answers     # full RAG answers + LLM judge (needs an LLM in .env)
```

Results are written to `eval/results/`. Answer runs save after every question and resume if interrupted.
The first run downloads the embedding model (~90 MB) to the Hugging Face cache; after that everything works offline.

### Ask questions

```powershell
python scripts/ask.py "What should I do if VPN error 809 appears?"
python scripts/ask.py          # interactive mode
```

Illustrative output format with an LLM configured (wording depends on the model):

```
== Answer ==
The home router is usually blocking IPsec traffic; switch the VPN profile to "SSL fallback" and reconnect [1].

Sources:
  [1] it_security_handbook.txt, page 1
```

Questions the documents can't answer get *"I don't have enough information in the provided documents to answer this question."* instead of a guess.

### REST API

```powershell
uvicorn api.main:app --reload        # then open http://127.0.0.1:8000/docs
```

Endpoints: `GET /health`, `GET|POST /documents`, `DELETE /documents/{id}`, `POST /search`, `POST /ask`. See [docs/api.md](docs/api.md).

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

from rag_platform.rag import build_pipeline

answer = build_pipeline().ask("What is RAG?")
print(answer.status, answer.answer, [s.label for s in answer.cited_sources])
```

## Evaluation results

Full report with methodology and limitations: **[docs/evaluation.md](docs/evaluation.md)**.

**Retrieval on [BEIR SciFact](https://github.com/beir-cellar/beir)** (5,183 abstracts, 300 expert-labeled queries, CPU):

| Method | nDCG@10 | Recall@10 | MRR@10 | Time/query |
|---|---|---|---|---|
| **Hybrid (BM25 + semantic, RRF)** | **0.705** | **0.845** | **0.667** | 23 ms |
| Semantic (all-MiniLM-L6-v2) | 0.689 | 0.830 | 0.648 | 19 ms |
| BM25 | 0.630 | 0.770 | 0.592 | 2 ms |
| TF-IDF (baseline) | 0.573 | 0.727 | 0.528 | 5 ms |

Hybrid beats the TF-IDF baseline by **+23% nDCG@10** and BM25 by +12% (both significant, paired bootstrap 95% CI); its gain over semantic alone (+0.016) is not significant on this dataset.

**End-to-end answers** on a labeled set built to be tricky (63 answerable questions incl. distractors, multi-document and PDF-page questions, + 13 unanswerable), generator `qwen/qwen3.8-27b` via Groq:

| Metric | Result |
|---|---|
| Answers stating all expected facts | **100%** (63/63) |
| Faithful to the sources (LLM judge, gpt-oss-120b) | **100%** |
| Citation accuracy | 97% (2 invalid citation numbers, flagged by the app) |
| Unanswerable questions correctly refused | **100%** (13/13): 3 by the retrieval filter, 10 by the model |

The labeled set is small and developer-written, so it tests specific behaviours rather than general quality; see the report's limitations.

## Screenshots

Screenshots of the app in retrieval-only mode (no LLM configured), using the sample corpus in `eval/`.

| Chat: cited passages and a refused off-topic question | Search: hybrid keeps an exact-name match (similarity 0.15, keyword match 100%) |
|---|---|
| ![Chat](docs/images/chat.png) | ![Search](docs/images/search.png) |

**Documents:** upload multiple files, see pages/chunks, delete with confirmation.

![Documents](docs/images/documents.png)

## Limitations and future scope

Current limitations:
- **No OCR:** scanned PDFs (images of text) are rejected with a clear message.
- **Complex layouts:** multi-column pages, tables, and headers/footers are extracted in reading order but not structurally parsed.
- **Chunks don't cross pages:** a paragraph split by a page break becomes two chunks.
- **CPU only:** embedding large document sets will take minutes rather than seconds.
- **Keyword search has no stemming:** "install" does not match "installation" (semantic search partly compensates).
- **Relevance thresholds** are calibrated on a small sample set; near-topic questions can pass retrieval filtering.
- **Free LLM tiers are rate-limited** (requests per minute/day); the app reports this clearly but cannot work around it.
- **Single-turn questions:** each question is answered independently (no follow-up context yet).
- **Slow first start:** importing the ML libraries takes ~15-20 s on Windows; the model is then kept in memory.
- **Changing the embedding model** requires clearing and re-building the index (the app detects this and refuses to mix models).

## License

MIT
