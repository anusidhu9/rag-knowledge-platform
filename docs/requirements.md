# Requirements

## Functional requirements

| ID | Requirement | Phase |
|---|---|---|
| F1 | Upload PDF and TXT files, rejecting other types and files over the size limit (default 20 MB) | 2 ✅ |
| F2 | Extract text, preserving page numbers | 2 ✅ |
| F3 | Clean text and split it into overlapping chunks with document/page metadata | 2 ✅ |
| F4 | Generate embeddings; skip re-embedding unchanged documents (content hash) | 3 ✅ |
| F5 | Persist chunks, vectors, and metadata in ChromaDB | 3 ✅ |
| F6 | Semantic, keyword (BM25), and hybrid search with a relevance threshold | 4 ✅ |
| F7 | Generate answers grounded in retrieved chunks, with document/page citations | 5 ✅ |
| F8 | Say "not enough information" when evidence is insufficient | 5 ✅ |
| F9 | Streamlit UI: upload, chat, sources and passages, document management | 6 ✅ |
| F10 | REST API for ingestion, search, and Q&A | 5 ✅ |
| F11 | Evaluation: Precision@k, Recall@k, MRR, answer relevance, faithfulness | 7 ✅ |

## Non-functional requirements

| ID | Requirement |
|---|---|
| N1 | Runs on a Windows laptop with 8 GB RAM, CPU only |
| N2 | Free and open-source components only; no paid APIs |
| N3 | No secrets in the repository; keys only via environment variables / `.env` |
| N4 | Modular code, with each pipeline stage independently testable |
| N5 | Local development works without any deployment infrastructure |

## Software requirements

- Python 3.11+ (developed and tested on 3.14.10)
- Git 2.x
- About 2 GB disk space for the virtual environment, plus ~100 MB for the embedding model (downloaded on first use)

Pinned Python packages are listed in [`requirements.txt`](../requirements.txt). PyTorch is installed separately from the CPU index; see the README.
