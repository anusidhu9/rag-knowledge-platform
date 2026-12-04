"""Keyword (sparse) retrieval: BM25 and a TF-IDF baseline.

Keyword retrieval matches the literal words of the query. It shines where
embeddings struggle: product codes ("F-27"), error numbers ("809"), names
("Aldus Manutius") and rare jargon, which a small embedding model may barely
distinguish from similar-looking strings.

BM25 in one paragraph
  A chunk's score is the sum, over query terms it contains, of
      idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
  * idf rewards rare terms ("incunabula" matters more than "book").
  * tf saturates: the 10th repetition of a word adds little (controlled by k1).
  * b normalizes for chunk length so long chunks don't win just by being long.

Why our own BM25 instead of ``rank_bm25``
  ``rank_bm25.BM25Okapi`` uses idf = log((N - n + 0.5) / (n + 0.5)), which is
  zero or *negative* when a term appears in half or more of the chunks. On a
  small knowledge base that gives a chunk containing the query word a score
  of 0. We use the Lucene/Elasticsearch formula
      idf = log(1 + (N - n + 0.5) / (n + 0.5))
  which is always positive. scikit-learn's CountVectorizer builds the sparse
  term matrix, so scoring is a fast sparse-matrix operation.
"""

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from rag_platform.models import Chunk
from rag_platform.retrieval.base import RetrievalResult, tokenize
from rag_platform.vectorstore import ChromaVectorStore


class BM25Index:
    """BM25 scores for a fixed list of texts."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        try:
            counts = self.vectorizer.fit_transform(texts).tocsr().astype(np.float64)
        except ValueError:  # no keywords at all (e.g. only stop words)
            self.weights = None
            return

        n_docs = counts.shape[0]
        doc_len = np.asarray(counts.sum(axis=1)).ravel()
        avg_len = doc_len.mean() or 1.0
        doc_freq = np.diff(counts.tocsc().indptr)  # chunks containing each term
        idf = np.log1p((n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        self.idf = idf
        # A query word that appears in no chunk is maximally informative.
        self.unseen_idf = float(np.log1p((n_docs + 0.5) / 0.5))

        # Pre-compute each (chunk, term) weight once; a query then just sums columns.
        rows = np.repeat(np.arange(n_docs), np.diff(counts.indptr))
        tf = counts.data
        length_norm = k1 * (1 - b + b * doc_len[rows] / avg_len)
        counts.data = idf[counts.indices] * tf * (k1 + 1) / (tf + length_norm)
        self.weights = counts.tocsc()

    def scores(self, query: str) -> np.ndarray:
        if self.weights is None:
            return np.zeros(0)
        terms = self.vectorizer.transform([query]).indices
        if len(terms) == 0:
            return np.zeros(self.weights.shape[0])
        return np.asarray(self.weights[:, terms].sum(axis=1)).ravel()

    def coverage(self, query: str) -> np.ndarray:
        """Share of the query's informative content (IDF-weighted) present in each chunk.

        1.0 means every distinct query keyword occurs in the chunk; query words
        found nowhere in the corpus lower every chunk's coverage. Unlike raw
        BM25 scores, coverage is on a fixed 0-1 scale, so it can be thresholded.
        """
        if self.weights is None:
            return np.zeros(0)
        vocab = self.vectorizer.vocabulary_
        terms = set(tokenize(query))
        if not terms:
            return np.zeros(self.weights.shape[0])
        known = [vocab[t] for t in terms if t in vocab]
        total = float(self.idf[known].sum()) + self.unseen_idf * (len(terms) - len(known))
        if not known:
            return np.zeros(self.weights.shape[0])
        present = (self.weights[:, known] > 0).astype(np.float64)
        return np.asarray(present @ self.idf[known]).ravel() / total


class TfidfIndex:
    """Classic TF-IDF cosine similarity (scikit-learn): the baseline to beat."""

    def __init__(self, texts: Sequence[str]):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        try:
            self.matrix = self.vectorizer.fit_transform(texts)  # rows are L2-normalized
        except ValueError:
            self.matrix = None

    def scores(self, query: str) -> np.ndarray:
        if self.matrix is None:
            return np.zeros(0)
        return np.asarray((self.matrix @ self.vectorizer.transform([query]).T).todense()).ravel()


class _SparseRetriever:
    """Keeps an in-memory keyword index in sync with the vector store's chunks."""

    name = "sparse"

    def __init__(self, store: ChromaVectorStore, top_k: int = 5):
        self.store = store
        self.top_k = top_k
        self._signature: tuple | None = None
        self._chunks: list[Chunk] = []
        self._index = None

    def _build_index(self, texts: list[str]):
        raise NotImplementedError

    def _ensure_index(self) -> None:
        signature = self.store.signature()
        if signature != self._signature:  # documents were added or removed
            self._chunks = self.store.get_chunks()
            self._index = (
                self._build_index([c.text for c in self._chunks]) if self._chunks else None
            )
            self._signature = signature

    def retrieve(
        self, query: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> list[RetrievalResult]:
        self._ensure_index()
        if self._index is None:
            return []
        scores = self._index.scores(query)
        allowed = set(doc_ids) if doc_ids else None

        results = []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0:  # sorted, so every remaining chunk shares no keyword
                break
            chunk = self._chunks[i]
            if allowed is not None and chunk.doc_id not in allowed:
                continue
            results.append(self._result(chunk, float(scores[i])))
            if len(results) == (top_k or self.top_k):
                break
        return results

    def _result(self, chunk: Chunk, score: float) -> RetrievalResult:
        return RetrievalResult(chunk=chunk, score=score, retriever=self.name)


class BM25Retriever(_SparseRetriever):
    name = "bm25"

    def _build_index(self, texts):
        return BM25Index(texts)

    def coverage(self, query: str, chunk_ids: Sequence[str]) -> dict[str, float]:
        """IDF-weighted keyword coverage of ``query`` for the given chunks."""
        self._ensure_index()
        if self._index is None or not chunk_ids:
            return {}
        wanted = set(chunk_ids)
        values = self._index.coverage(query)
        return {
            c.chunk_id: float(values[i]) for i, c in enumerate(self._chunks) if c.chunk_id in wanted
        }

    def _result(self, chunk, score):
        return RetrievalResult(chunk=chunk, score=score, retriever=self.name, keyword_score=score)


class TfidfRetriever(_SparseRetriever):
    name = "tfidf"

    def _build_index(self, texts):
        return TfidfIndex(texts)
