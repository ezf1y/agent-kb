"""Dense embedding retrieval over ingest chunks."""

from collections.abc import Callable
from typing import Any

import numpy as np


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


class SentenceTransformerEmbedder:
    """Lazy wrapper around sentence-transformers for local model inference."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        local_files_only: bool = False,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingIndex:
    """In-memory dense index using cosine similarity over normalized vectors."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: Callable[[list[str]], Any] | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.chunks = chunks
        self.model_name = model_name
        if chunks and embedder is None:
            embedder = SentenceTransformerEmbedder(
                model_name,
                local_files_only=local_files_only,
            ).embed
        self._embedder = embedder

        if chunks:
            if self._embedder is None:
                raise ValueError("embedder is required for non-empty chunks")
            embeddings = np.asarray(
                self._embedder([str(chunk["text"]) for chunk in chunks]),
                dtype=np.float32,
            )
            if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
                raise ValueError("embedder must return one vector per chunk")
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            self._embeddings = embeddings / np.maximum(norms, 1e-12)
        else:
            self._embeddings = np.empty((0, 0), dtype=np.float32)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top-k chunks ranked by cosine similarity to the query."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not query.strip() or not self.chunks:
            return []
        if self._embedder is None:
            raise RuntimeError("embedding index is not initialized")

        query_vector = np.asarray(self._embedder([query]), dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise ValueError("embedder must return one vector for the query")
        if query_vector.shape[1] != self._embeddings.shape[1]:
            raise ValueError("query embedding dimension does not match chunks")

        query_norm = np.linalg.norm(query_vector[0])
        query_vector = query_vector / np.maximum(query_norm, 1e-12)
        scores = self._embeddings @ query_vector[0]
        order = sorted(
            range(len(self.chunks)),
            key=lambda index: (-float(scores[index]), index),
        )[:top_k]

        results: list[dict[str, Any]] = []
        for index in order:
            record = dict(self.chunks[index])
            record["score"] = float(scores[index])
            results.append(record)
        return results
