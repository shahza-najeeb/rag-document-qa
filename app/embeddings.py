"""Embeddings + vector search.

Default path needs no API key and no model download:
  TF-IDF vectors (scikit-learn) + in-memory cosine similarity.

Optional upgrades, switched by env vars:
  EMBEDDING_PROVIDER=sentence-transformers  -> semantic embeddings
  VECTOR_BACKEND=faiss                      -> FAISS index for large corpora

The interface is deliberately tiny: fit on chunk texts, then search.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfEmbedder:
    """Lexical embeddings. Fast, transparent, good baseline for keyword-heavy docs."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._matrix = None

    def fit(self, texts: list[str]) -> np.ndarray:
        self._matrix = self._vectorizer.fit_transform(texts)
        return self._matrix

    def embed_query(self, query: str):
        return self._vectorizer.transform([query])


class SentenceTransformerEmbedder:
    """Semantic embeddings. Requires `pip install sentence-transformers`."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model_name)
        self._matrix: np.ndarray | None = None

    def fit(self, texts: list[str]) -> np.ndarray:
        self._matrix = np.asarray(
            self._model.encode(texts, normalize_embeddings=True), dtype="float32"
        )
        return self._matrix

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(
            self._model.encode([query], normalize_embeddings=True), dtype="float32"
        )


def search(embedder, matrix, query: str, top_k: int, backend: str = "memory") -> list[tuple[int, float]]:
    """Return [(row_index, score), ...] sorted by descending similarity."""
    if matrix is None or (hasattr(matrix, "shape") and matrix.shape[0] == 0):
        return []
    query_vec = embedder.embed_query(query)

    if backend == "faiss":
        import faiss  # optional dependency

        dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        dense = np.asarray(dense, dtype="float32")
        faiss.normalize_L2(dense)
        q = query_vec.toarray() if hasattr(query_vec, "toarray") else np.asarray(query_vec)
        q = np.asarray(q, dtype="float32")
        faiss.normalize_L2(q)
        index = faiss.IndexFlatIP(dense.shape[1])
        index.add(dense)
        scores, indices = index.search(q, min(top_k, dense.shape[0]))
        return [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]

    scores = cosine_similarity(query_vec, matrix)[0]
    ranked = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in ranked]
