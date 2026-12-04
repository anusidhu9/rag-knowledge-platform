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
