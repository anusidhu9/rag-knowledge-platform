"""Long-lived application components, shared by the REST API and the Streamlit UI.

Loading the embedding model and opening the vector store are expensive, so a
front end creates ONE ``Services`` object per process and reuses it for
every request or user interaction.
"""

from rag_platform.config import Settings, get_settings
from rag_platform.embeddings import EmbeddingModel, get_embedder
from rag_platform.generation import LLMConfigError, LLMProvider, build_llm
from rag_platform.indexing import DocumentIndexer, build_vector_store
from rag_platform.rag import RAGPipeline
from rag_platform.retrieval import Retriever, build_retriever
from rag_platform.vectorstore import ChromaVectorStore


class Services:
    def __init__(
        self,
        settings: Settings,
        store: ChromaVectorStore,
        embedder: EmbeddingModel,
        llm: LLMProvider | None,
        llm_config_error: str | None = None,
    ):
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.indexer = DocumentIndexer(store, embedder, settings)
        self.llm = llm
        # Set when an LLM provider is configured but unusable (e.g. missing key),
        # so front ends can explain why answers fall back to retrieval-only.
        self.llm_config_error = llm_config_error
        self._retrievers: dict[str, Retriever] = {}  # one per mode keeps BM25 indexes warm

    def retriever(self, mode: str | None = None) -> Retriever:
        mode = mode or self.settings.retrieval_mode
        if mode not in self._retrievers:
            self._retrievers[mode] = build_retriever(mode, self.store, self.embedder, self.settings)
        return self._retrievers[mode]

    def pipeline(self, mode: str | None = None) -> RAGPipeline:
        return RAGPipeline(self.retriever(mode), self.llm, self.settings)


def create_services(settings: Settings | None = None) -> Services:
    """Build the real components from settings.

    An invalid LLM configuration does not prevent startup: uploading, browsing
    and searching still work, and the error is kept in ``llm_config_error``.
    """
    settings = settings or get_settings()
    try:
        llm, error = build_llm(settings), None
    except LLMConfigError as exc:
        llm, error = None, str(exc)
    return Services(settings, build_vector_store(settings), get_embedder(settings), llm, error)
