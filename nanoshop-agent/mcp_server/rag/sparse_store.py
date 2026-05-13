"""BM25-based sparse retrieval store using rank-bm25.

Implements the VectorStore ABC so it can be swapped with LocalVectorStore or
InMemoryVectorStore without changing the retriever.

Persistence layout (index_dir/):
  bm25_chunks.pkl   — serialised chunk list (no BM25 object; rebuilt on load)
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from mcp_server.rag.schemas import RAGChunk
from mcp_server.rag.vector_store import VectorStore

_CHUNKS_FILE = "bm25_chunks.pkl"


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


def _chunk_matches(chunk: RAGChunk, filters: dict[str, Any]) -> bool:
    """Return True if chunk satisfies all filter key=value pairs."""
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


class BM25Store(VectorStore):
    """BM25 sparse retrieval over RAGChunks.

    The BM25 index is built lazily and never serialised — it is always
    reconstructed from the chunk list on load, which keeps the pickle small
    and avoids version-skew issues with rank-bm25.
    """

    def __init__(self) -> None:
        self._chunks: list[RAGChunk] = []
        self._bm25 = None  # rank_bm25.BM25Okapi, built lazily

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, chunks: list[RAGChunk]) -> None:
        """Replace the current index with a fresh one built from chunks."""
        self._chunks = list(chunks)
        self._bm25 = None

    # ------------------------------------------------------------------
    # VectorStore interface
    # ------------------------------------------------------------------

    def add(self, chunks: list[RAGChunk]) -> None:
        self._chunks.extend(chunks)
        self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[RAGChunk, float]]:
        """Return top_k (chunk, normalised_score) pairs, score in [0, 1]."""
        if not self._chunks:
            return []
        self._ensure_index()
        tokens = _tokenize(query)
        if not tokens:
            return []

        raw_scores: list[float] = self._bm25.get_scores(tokens).tolist()

        # BM25Okapi can return negative scores for small corpora (IDF < 0).
        # Shift so the minimum is 0, then normalise by the shifted maximum.
        min_score = min(raw_scores)
        shifted = [s - min_score for s in raw_scores]
        max_shifted = max(shifted) if shifted else 0.0
        if max_shifted == 0.0:
            # All docs scored identically — no discriminative signal.
            return []

        candidates: list[tuple[RAGChunk, float]] = []
        for i, score in enumerate(shifted):
            chunk = self._chunks[i]
            if filters and not _chunk_matches(chunk, filters):
                continue
            candidates.append((chunk, score / max_shifted))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def clear(self) -> None:
        self._chunks.clear()
        self._bm25 = None

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, index_dir: Path | str) -> None:
        """Save chunk list to index_dir/bm25_chunks.pkl."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / _CHUNKS_FILE).open("wb") as f:
            pickle.dump(self._chunks, f)

    @classmethod
    def load(cls, index_dir: Path | str) -> "BM25Store":
        """Load from index_dir/bm25_chunks.pkl; BM25 index rebuilt on first search."""
        index_dir = Path(index_dir)
        path = index_dir / _CHUNKS_FILE
        if not path.exists():
            raise FileNotFoundError(f"bm25_chunks.pkl not found in {index_dir}")
        with path.open("rb") as f:
            chunks = pickle.load(f)
        store = cls()
        store._chunks = chunks
        return store

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_index(self) -> None:
        if self._bm25 is not None:
            return
        from rank_bm25 import BM25Plus
        tokenised = [_tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Plus(tokenised)
