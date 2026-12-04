"""Text embeddings with Sentence Transformers.

An embedding maps text to a fixed-length vector (384 numbers for
all-MiniLM-L6-v2) so that texts with similar *meaning* have vectors pointing
in similar directions, even when they share no words. "How do I reset my
password?" and "steps to recover account access" end up close together.

Design choices:
  * Lazy loading: importing PyTorch and loading the model takes seconds and
    ~600 MB of RAM, so it only happens on the first ``embed_*`` call.
  * Normalized vectors: every vector is scaled to length 1, so cosine
    similarity equals a simple dot product and scores are comparable.
  * A small ``EmbeddingModel`` protocol: the rest of the code depends only on
    these methods, so tests can use a fast fake and a different model can be
    swapped in later.
"""

import os
import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

from rag_platform.config import Settings, get_settings

# On Windows without Developer Mode, the Hugging Face cache cannot create
# symlinks and prints a long (harmless) warning. It falls back to copying files.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@runtime_checkable
class EmbeddingModel(Protocol):
    """Anything that can turn text into normalized float32 vectors."""

    model_name: str

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return a single vector of shape (dimension,)."""
        ...


class SentenceTransformerEmbedder:
    """Embeddings from a local Sentence Transformers model (CPU by default)."""

    def __init__(self, model_name: str, batch_size: int = 32, device: str = "cpu"):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._lock = threading.Lock()  # Streamlit/FastAPI may call from several threads

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:  # re-check: another thread may have loaded it
                    self._model = self._load()
        return self._model

    def _load(self):
        # Imported here so that merely importing this module stays fast.
        from sentence_transformers import SentenceTransformer

        try:
            # Use the cached copy without contacting huggingface.co: faster
            # startup, no rate-limit warnings, and works offline.
            return SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
        except OSError:
            # Not cached yet: download once (~90 MB for the default model).
            return SentenceTransformer(self.model_name, device=self.device)

    @property
    def dimension(self) -> int:
        return int(self.model.get_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32, copy=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=2)
def _cached_embedder(model_name: str, batch_size: int, device: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name, batch_size, device)


def get_embedder(settings: Settings | None = None) -> SentenceTransformerEmbedder:
    """Shared embedder instance, so the model is loaded into memory only once."""
    settings = settings or get_settings()
    return _cached_embedder(
        settings.embedding_model, settings.embedding_batch_size, settings.embedding_device
    )
