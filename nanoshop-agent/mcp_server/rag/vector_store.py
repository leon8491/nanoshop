"""Vector store abstraction, LocalVectorStore, and stubs.

Implementations:
  InMemoryVectorStore  — keyword overlap, zero deps, for tests / tiny datasets
  LocalVectorStore     — cosine similarity over numpy embeddings, save/load to disk
  MilvusVectorStore    — stub only, raises NotImplementedError
  BM25Store            — sparse_store.py
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from mcp_server.rag.normalizer import normalize
from mcp_server.rag.schemas import RAGChunk


class VectorStore(ABC):
    """Abstract interface for a chunk store with similarity search."""

    @abstractmethod
    def add(self, chunks: list[RAGChunk]) -> None:
        """Persist chunks into the store."""

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[tuple[RAGChunk, float]]:
        """Return top_k (chunk, score) pairs, sorted by score descending."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored chunks."""


class InMemoryVectorStore(VectorStore):
    """Keyword token-overlap scoring — for tests and tiny datasets only.

    Scoring: |query_tokens ∩ chunk_tokens| / |query_tokens|
    """

    def __init__(self) -> None:
        self._chunks: dict[str, RAGChunk] = {}

    def add(self, chunks: list[RAGChunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

    def search(self, query: str, top_k: int) -> list[tuple[RAGChunk, float]]:
        query_tokens = set(normalize(query).split())
        if not query_tokens:
            return []

        scored: list[tuple[RAGChunk, float]] = []
        for chunk in self._chunks.values():
            chunk_tokens = set(normalize(chunk.text).split())
            score = len(query_tokens & chunk_tokens) / len(query_tokens)
            if score > 0:
                scored.append((chunk, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def clear(self) -> None:
        self._chunks.clear()

    def __len__(self) -> int:
        return len(self._chunks)


# ---------------------------------------------------------------------------
# Metadata filter helpers
# ---------------------------------------------------------------------------

_FILTER_KEYS = {"doc_type", "brand", "merchant", "category"}


def _chunk_matches(chunk: RAGChunk, filters: dict[str, Any]) -> bool:
    """Return True if chunk satisfies all filter key=value pairs.

    Supported keys: doc_type (top-level field), brand / merchant / category
    (looked up in chunk.metadata).
    """
    for key, value in filters.items():
        if key == "doc_type":
            if chunk.doc_type != value:
                return False
        elif key in ("brand", "merchant"):
            meta_val = chunk.metadata.get("brand_name") or chunk.metadata.get("name") or ""
            if meta_val.lower() != str(value).lower():
                return False
        elif key == "category":
            if chunk.metadata.get("category") != value:
                return False
    return True


# ---------------------------------------------------------------------------
# LocalVectorStore
# ---------------------------------------------------------------------------

_INDEX_FILE = "index.json"
_EMBEDDINGS_FILE = "embeddings.npy"


class LocalVectorStore:
    """Dense cosine-similarity store backed by numpy arrays.

    Chunks and their embeddings are kept in memory; call save() to persist to
    disk and load() to restore.  Embeddings must be L2-normalised (cosine sim
    then equals dot product).
    """

    def __init__(self) -> None:
        self._chunks: list[RAGChunk] = []
        self._embeddings: np.ndarray | None = None  # shape (N, dim)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[RAGChunk], embeddings: np.ndarray) -> None:
        """Append chunks with their pre-computed embeddings.

        Args:
            chunks:     list of RAGChunk, length N
            embeddings: float32 array of shape (N, dim), L2-normalised
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch")

        if not (isinstance(embeddings, np.ndarray) and embeddings.dtype == np.float32):
            embeddings = np.array(embeddings, dtype=np.float32)

        if self._embeddings is None:
            self._embeddings = embeddings
        else:
            self._embeddings = np.concatenate([self._embeddings, embeddings], axis=0)

        self._chunks.extend(chunks)

    def clear(self) -> None:
        self._chunks = []
        self._embeddings = None

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[RAGChunk, float]]:
        """Return top_k (chunk, cosine_score) pairs.

        Args:
            query_embedding: 1-D float32 array, L2-normalised
            top_k:           max results to return
            filters:         optional dict with keys doc_type / brand / merchant / category
        """
        if self._embeddings is None or len(self._chunks) == 0:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        scores: np.ndarray = self._embeddings @ q  # cosine sim (embeddings are normalised)

        # Apply filters before ranking
        if filters:
            mask = np.array([_chunk_matches(c, filters) for c in self._chunks], dtype=bool)
            scores = np.where(mask, scores, -np.inf)

        # Partial sort for efficiency
        n = min(top_k, len(self._chunks))
        top_indices = np.argpartition(scores, -n)[-n:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            (self._chunks[i], float(scores[i]))
            for i in top_indices
            if scores[i] > -np.inf
        ]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, index_dir: Path | str) -> None:
        """Save chunks to index.json and embeddings to embeddings.npy."""
        import json as _json
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        # Stream-write JSON to avoid building a single giant string in memory.
        with (index_dir / _INDEX_FILE).open("w", encoding="utf-8") as f:
            f.write("[\n")
            for i, chunk in enumerate(self._chunks):
                suffix = ",\n" if i < len(self._chunks) - 1 else "\n"
                f.write(_json.dumps(chunk.model_dump(), ensure_ascii=False) + suffix)
            f.write("]\n")

        if self._embeddings is not None:
            np.save(str(index_dir / _EMBEDDINGS_FILE), self._embeddings)

    @classmethod
    def load(cls, index_dir: Path | str) -> "LocalVectorStore":
        """Load a previously saved LocalVectorStore from disk."""
        index_dir = Path(index_dir)
        store = cls()

        index_path = index_dir / _INDEX_FILE
        embeddings_path = index_dir / _EMBEDDINGS_FILE

        if not index_path.exists():
            raise FileNotFoundError(f"index.json not found in {index_dir}")

        raw_chunks = json.loads(index_path.read_text(encoding="utf-8"))
        store._chunks = [RAGChunk(**c) for c in raw_chunks]

        if embeddings_path.exists():
            store._embeddings = np.load(str(embeddings_path))

        return store


# ---------------------------------------------------------------------------
# MilvusVectorStore stub
# ---------------------------------------------------------------------------

class MilvusVectorStore:
    """Stub for future Milvus integration.

    To implement: install pymilvus, create a Collection with the target schema,
    use Collection.insert() for add_chunks and Collection.search() for
    similarity_search with IVF_FLAT or HNSW index.
    """

    def add_chunks(self, chunks: list[RAGChunk], embeddings: np.ndarray) -> None:
        raise NotImplementedError("MilvusVectorStore is not yet implemented")

    def similarity_search(self, query_embedding: np.ndarray, top_k: int = 5, filters: dict | None = None) -> list:
        raise NotImplementedError("MilvusVectorStore is not yet implemented")

    def save(self, index_dir: Path | str) -> None:
        raise NotImplementedError("MilvusVectorStore is not yet implemented")

    def clear(self) -> None:
        raise NotImplementedError("MilvusVectorStore is not yet implemented")


# ---------------------------------------------------------------------------
# FAISSVectorStore
# ---------------------------------------------------------------------------

_FAISS_INDEX_FILE = "faiss.index"
_FAISS_CHUNKS_FILE = "faiss_chunks.pkl"
_FAISS_META_FILE = "faiss_meta.json"


class FAISSVectorStore:
    """Dense similarity store backed by FAISS (IndexFlatIP or IndexIVFFlat).

    Embeddings are assumed L2-normalised, so inner product equals cosine similarity.
    Metadata filtering is handled via post-filter with oversampling.
    """

    def __init__(
        self,
        index_type: str = "faiss_flat",
        dim: int | None = None,
        nlist: int = 4096,
        nprobe: int = 16,
        train_size: int | None = 100_000,
        oversample: int = 5,
    ) -> None:
        try:
            import faiss  # noqa: F401
        except ImportError:
            raise ImportError(
                "faiss-cpu is required for FAISS vector store. "
                "Please install faiss-cpu."
            )

        self._dim = dim
        self._index_type = index_type
        self._nlist = nlist
        self._nprobe = nprobe
        self._train_size = train_size
        self._oversample = oversample
        self._trained = False
        self._chunks: list[RAGChunk] = []
        self._index = None

        if dim is not None:
            self._init_index(dim)

    def _init_index(self, dim: int) -> None:
        import faiss

        self._dim = dim
        if self._index_type == "faiss_flat":
            self._index = faiss.IndexFlatIP(dim)
        elif self._index_type == "faiss_ivf":
            quantizer = faiss.IndexFlatIP(dim)
            self._index = faiss.IndexIVFFlat(
                quantizer, dim, self._nlist, faiss.METRIC_INNER_PRODUCT
            )
        else:
            raise ValueError(f"Unknown FAISS index_type: {self._index_type!r}")

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[RAGChunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch"
            )

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self._index is None:
            self._init_index(vecs.shape[1])

        if self._index_type == "faiss_ivf" and not self._trained:
            n_train = min(self._train_size or len(vecs), len(vecs))
            self._index.train(vecs[:n_train])
            self._trained = True

        self._index.add(vecs)
        self._chunks.extend(chunks)

    def clear(self) -> None:
        if self._index is not None:
            self._index.reset()
        self._chunks = []
        self._trained = False

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[RAGChunk, float]]:
        if not self._chunks or self._index is None:
            return []

        q = np.ascontiguousarray(
            np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        )

        fetch_k = top_k * self._oversample if filters else top_k
        fetch_k = min(fetch_k, len(self._chunks))

        if self._index_type == "faiss_ivf":
            self._index.nprobe = self._nprobe

        scores, indices = self._index.search(q, fetch_k)

        results: list[tuple[RAGChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            if filters and not _chunk_matches(chunk, filters):
                continue
            results.append((chunk, float(score)))
            if len(results) == top_k:
                break
        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, index_dir: Path | str) -> None:
        import faiss as _faiss
        import pickle

        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        _faiss.write_index(self._index, str(index_dir / _FAISS_INDEX_FILE))

        with (index_dir / _FAISS_CHUNKS_FILE).open("wb") as f:
            pickle.dump(self._chunks, f)

        meta = {
            "dim": self._dim,
            "index_type": self._index_type,
            "nlist": self._nlist,
            "nprobe": self._nprobe,
            "metric": "inner_product",
            "chunk_count": len(self._chunks),
        }
        (index_dir / _FAISS_META_FILE).write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path | str) -> "FAISSVectorStore":
        import faiss as _faiss
        import pickle

        index_dir = Path(index_dir)
        meta_path = index_dir / _FAISS_META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"{_FAISS_META_FILE} not found in {index_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        store = cls(
            index_type=meta["index_type"],
            dim=meta["dim"],
            nlist=meta.get("nlist", 4096),
            nprobe=meta.get("nprobe", 16),
        )

        store._index = _faiss.read_index(str(index_dir / _FAISS_INDEX_FILE))
        if meta["index_type"] == "faiss_ivf":
            store._index.nprobe = meta.get("nprobe", 16)
            store._trained = True

        with (index_dir / _FAISS_CHUNKS_FILE).open("rb") as f:
            store._chunks = pickle.load(f)

        return store
