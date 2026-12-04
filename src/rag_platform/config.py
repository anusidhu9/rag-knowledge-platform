"""Central application settings.

All tunable values live here, not scattered through the code. Values come
from (highest priority first):
  1. Environment variables, e.g. ``RAG_CHUNK_SIZE=800``
  2. A local ``.env`` file (never committed; see ``.env.example``)
  3. The defaults below

Secrets such as LLM API keys are read the same way and are never hardcoded.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Storage paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "raw"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"

    # --- Upload validation ---
    max_upload_mb: int = Field(default=20, gt=0)
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    # --- Chunking ---
    chunk_size: int = Field(default=800, gt=0, description="Characters per chunk")
    chunk_overlap: int = Field(default=120, ge=0)

    # --- Embeddings ---
    # all-MiniLM-L6-v2: ~90 MB, 384-dim vectors, fast on CPU; a good fit for 8 GB RAM.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_device: str = "cpu"

    # --- Vector store ---
    collection_name: str = "documents"

    # --- Retrieval ---
    retrieval_mode: Literal["hybrid", "semantic", "bm25", "tfidf"] = "hybrid"
    top_k: int = Field(default=5, gt=0)
    # Relevance filter (hybrid): keep a chunk if EITHER signal passes.
    # Calibrated on eval/ in Phase 4; see docs/methodology.md.
    min_relevance: float = Field(default=0.25, ge=-1.0, le=1.0, description="Min cosine similarity")
    min_keyword_coverage: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Min IDF-weighted share of query keywords"
    )
    candidate_pool: int = Field(default=20, gt=0, description="Candidates per method before fusion")
    rrf_k: int = Field(default=60, gt=0)
    semantic_weight: float = Field(default=1.0, ge=0.0)
    keyword_weight: float = Field(default=1.0, ge=0.0)

    # --- LLM generation ---
    # "none" = retrieval-only mode (no LLM, no API key needed).
    llm_provider: Literal["none", "groq", "gemini", "openrouter", "ollama", "custom"] = "none"
    llm_model: str = ""
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None  # required for "custom"; overrides the preset otherwise
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=600, gt=0)
    llm_timeout: float = Field(default=60.0, gt=0)
    max_context_chars: int = Field(default=6000, gt=0, description="Excerpt budget per prompt")

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment once)."""
    return Settings()
