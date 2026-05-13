"""Embedding providers for the RAG pipeline.

Usage:
    provider = SentenceTransformerEmbeddingProvider()   # lazy model load
    vecs = provider.embed_texts(["hello", "world"])     # np.ndarray (N, dim)
    qvec = provider.embed_query("hello")                # np.ndarray (dim,)

For tests use SimpleHashEmbeddingProvider — no model download required.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEmbeddingProvider(ABC):
    """Abstract interface for embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return embeddings for a list of texts, shape (N, dim)."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return embedding for a single query, shape (dim,)."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimension."""


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Wraps sentence-transformers for local embedding.

    The model is loaded lazily on the first call so that importing this module
    does not trigger a slow model download.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self._load()
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.array(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    @property
    def dim(self) -> int:
        self._load()
        return self._model.get_sentence_embedding_dimension()


class SimpleHashEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic hash-based embeddings for unit tests.

    No model download. Produces unit-normalised vectors of fixed dimension.
    """

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def _hash_vec(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        vec = rng.standard_normal(self._dim).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._hash_vec(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._hash_vec(query)

    @property
    def dim(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# Backward-compat shim: keep Encoder usable by existing code
# ---------------------------------------------------------------------------

class Encoder:
    """Legacy wrapper — prefer SentenceTransformerEmbeddingProvider for new code."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._provider = SentenceTransformerEmbeddingProvider(model_name)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self._provider.batch_size = batch_size
        return self._provider.embed_texts(texts)

    @property
    def dim(self) -> int:
        return self._provider.dim
