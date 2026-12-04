# Technical Methodology

This document records *how* and *why* technical decisions were made. Each phase adds a section.

## Phase 1: Environment decisions

### CPU-only PyTorch
Sentence Transformers needs PyTorch. On Windows the default build already has no CUDA, but installing explicitly from the CPU index (`https://download.pytorch.org/whl/cpu`) guarantees no multi-GB GPU libraries are pulled in, which keeps disk and memory use low.

### Embedding model: `all-MiniLM-L6-v2`
- About 90 MB on disk, 384-dimensional vectors.
- Encodes hundreds of sentences per second on a laptop CPU.
- A widely used baseline, which makes results easy to compare.
- Larger models (e.g. `bge-base`, ~440 MB) can be tried later through configuration alone.

### ChromaDB as the vector store
Runs embedded in the Python process with on-disk persistence: no separate server, no Docker, no account. Suitable for up to tens of thousands of chunks on a laptop.

### Settings via pydantic-settings
Settings are typed and validated at startup (e.g. `chunk_size` must be positive). API keys are stored as `SecretStr`, so they are masked if settings are printed or logged.

### LLM generation (to be decided in Phase 5)
Candidates to evaluate, considering current free-tier limits at that time:
- **Local:** Ollama with a small model (1–3B parameters), fully free and offline, but slower and memory-bound on 8 GB RAM.
- **Hosted free tiers** (e.g. Groq, Google Gemini, Hugging Face Inference): fast, but rate-limited and require an API key.

Generation will sit behind a provider interface, and a "retrieval-only" mode will work with no LLM at all.

## Phase 2: Document ingestion and preprocessing

### Validation (`ingestion/validation.py`)
Checks run cheapest-first: extension → empty → size limit → content signature.
- **Content signature, not just extension:** PDFs must start with `%PDF-`; TXT files must not contain NUL bytes (a reliable sign of binary data). A renamed `.exe` or `.png` is rejected.
- **Filename sanitization:** directory parts (`../../`) and unusual characters are stripped before a name is ever used on disk, which prevents path-traversal attacks.

### Text extraction (`ingestion/loaders.py`)
- **Per-page extraction** keeps page numbers, which later become citations ("report.pdf, p. 4"). Blank pages are kept so numbering stays correct.
- **Block mode instead of plain text mode.** PyMuPDF's `get_text("text")` returns one line per visual line with no paragraph markers. `get_text("blocks", sort=True)` groups lines into layout blocks (≈ paragraphs) in reading order; joining blocks with blank lines lets the chunker split on real paragraph boundaries. On a test PDF this changed chunks from "paragraph 1 + first sentence of paragraph 2" to one clean paragraph per chunk.
- **Rejected with clear messages:** corrupted PDFs, password-protected PDFs, and PDFs with no text layer (scanned images; OCR is out of scope).
- **TXT encodings:** tried in order `utf-8-sig` (handles Notepad's BOM) → `cp1252` (legacy Windows) → `latin-1` (accepts any bytes, so decoding never fails).
- **Content-addressed IDs:** `doc_id` is the first 16 hex characters of the file's SHA-256 hash. Identical bytes always get the same ID, regardless of filename. Phase 3 uses this to skip re-embedding unchanged documents.

### Cleaning (`processing/cleaning.py`)
Conservative: fixes layout artifacts but never deletes words.
1. Unicode NFKC normalization: ligatures (`ﬁ` → `fi`), non-breaking spaces → spaces.
2. Remove control characters; normalize `\r\n`.
3. Re-join words hyphenated across lines (`informa-\ntion` → `information`) only when the next line starts lowercase, so real hyphens (`state-of-the-art`) survive.
4. Join wrapped lines inside a paragraph; keep blank-line paragraph breaks.
5. Collapse repeated spaces.

Known trade-off: a genuinely hyphenated compound split exactly at a line end (`well-\nknown`) becomes `wellknown`. This is rare and has little effect on retrieval.

### Chunking (`processing/chunking.py`)
**Recursive splitting.** Separators are tried from most to least meaningful: paragraph → line → sentence (`. ? !`) → clause (`; ,`) → word → fixed-width cut. Only pieces still larger than `chunk_size` are split further, so chunks align with the largest natural unit that fits.

**Packing with overlap.** Small pieces are packed greedily up to `chunk_size`; each new chunk starts with the trailing ≤ `chunk_overlap` characters of the previous one, so a fact near a boundary is fully contained in at least one chunk. Overlap applies between sentences inside long paragraphs; when a whole paragraph is larger than the overlap budget, the next chunk starts cleanly at the new paragraph.

**Defaults: 800 characters, 120 overlap (15%).** `all-MiniLM-L6-v2` reads at most 256 word-piece tokens (≈ 1,000 English characters), and was trained on short texts. 800 characters stays safely under the limit, so nothing is silently truncated, while still holding a complete idea. Settings validation rejects `overlap ≥ size`.

**Chunks never cross pages**, so every chunk has exactly one page number to cite. The cost is that a paragraph spanning a page break becomes two chunks.

**Deterministic IDs** (`{doc_id}-p{page}-c{index}`) mean re-processing the same file produces the same IDs, so vector-store writes in Phase 3 can be idempotent upserts.

**No LangChain.** The splitter is ~80 lines of tested code. That avoids a large dependency and keeps the algorithm visible.

## Phase 3: Embeddings and vector database

### Embeddings (`embeddings/embedder.py`)
- **Model:** `all-MiniLM-L6-v2`: 384 dimensions, 88 MB on disk, ~620 MB process memory once PyTorch is loaded. It embedded 256 passages in 0.9 s on the development laptop's CPU.
- **Normalized vectors:** every vector has length 1, so cosine similarity is a plain dot product and scores are comparable across queries.
- **Lazy, shared loading:** the model loads on the first `embed_*` call, once per process (thread-safe). Commands that embed nothing (e.g. re-running indexing on unchanged files) never load PyTorch at all.
- **Offline-first loading:** the model is loaded from the local Hugging Face cache with `local_files_only=True`. Only if it isn't cached yet is it downloaded. This avoids a network check on every start, works offline, and removes HF Hub rate-limit warnings.
- **Protocol interface:** the rest of the code depends only on `EmbeddingModel` (`model_name`, `dimension`, `embed_documents`, `embed_query`). Unit tests use a fake hashing embedder, so they run in seconds without PyTorch.

**Startup cost measured:** `import sentence_transformers` takes ~16 s on this Windows laptop (spread across `transformers`, `torch.distributed` and `sklearn.metrics` imports; Windows Defender scanning many small files makes it worse); loading the model itself takes ~2 s. Because loading is lazy and shared, this cost is paid once per process. The Streamlit app (Phase 6) will keep the model in memory.

### Vector store (`vectorstore/chroma_store.py`)
- **ChromaDB `PersistentClient`:** an embedded database in `data/chroma/`, with no server process. Telemetry is disabled.
- **Cosine space HNSW index:** an approximate nearest-neighbour graph, so queries don't compare against every vector. Chroma returns cosine *distance*; we convert it to similarity (`1 - distance`).
- **Model guard:** the embedding model's name is stored in the collection metadata. `get_or_create_collection` silently ignores settings for an existing collection, so the store checks explicitly and raises `EmbeddingModelMismatchError`. Vectors from two different models are not comparable, and mixing them would silently corrupt results.
- **No separate document table:** document-level fields (filename, page count, chunk settings, timestamp) are stored on each chunk's metadata, so ChromaDB is the single source of truth. Listing documents aggregates these metadata entries, which is fine at laptop scale (tens of thousands of chunks).
- **Batched upserts** respect Chroma's maximum batch size (5,461 records). Deterministic chunk IDs make writes idempotent.

### Avoiding repeated embedding (`indexing.py`)
A document is skipped when the store already holds the same `doc_id` (SHA-256 of its bytes) **and** it was chunked with the same `chunk_size`/`chunk_overlap`. Consequences:
- Re-running indexing on a folder only embeds new or changed files. Measured: second run over 3 files took 0.0 s and never loaded the model.
- The same file under a different name is recognized as a duplicate.
- Changing chunk settings triggers re-indexing, and old chunks are removed so no stale chunks remain.
- New embeddings are computed **before** old chunks are deleted, so a failure mid-way keeps the previous version searchable.

### Observation for Phase 4
With MiniLM, a clearly relevant passage scored 0.38 and an unrelated one 0.23 for the same query. Absolute similarity values are low and close together for this model, so the relevance threshold (`min_relevance`, currently 0.25) must be calibrated on real queries rather than guessed.
