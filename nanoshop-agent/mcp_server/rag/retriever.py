"""Retriever implementations for the RAG pipeline.

DenseRetriever   — cosine similarity over LocalVectorStore
SparseRetriever  — BM25Plus keyword search over BM25Store
FieldRetriever   — exact/prefix match on metadata fields (brand, merchant, category)
HybridRetriever  — runs all three and fuses results with RRF
"""
from __future__ import annotations

import re
import time
from typing import Any

from mcp_server.rag.config import RAGConfig
from mcp_server.rag.fusion import reciprocal_rank_fusion
from mcp_server.rag.schemas import RAGChunk, RAGSearchResult
from mcp_server.rag.sparse_store import BM25Store
from mcp_server.rag.vector_store import LocalVectorStore

import logging
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_results(hits: list[tuple[RAGChunk, float]]) -> list[RAGSearchResult]:
    return [RAGSearchResult(chunk=chunk, score=score) for chunk, score in hits]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


# ---------------------------------------------------------------------------
# DenseRetriever
# ---------------------------------------------------------------------------

class DenseRetriever:
    """Cosine-similarity retrieval over a LocalVectorStore."""

    def __init__(
        self,
        store: LocalVectorStore,
        provider,  # BaseEmbeddingProvider
        config: RAGConfig,
    ) -> None:
        self._store = store
        self._provider = provider
        self._config = config

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RAGSearchResult]:
        k = top_k if top_k is not None else self._config.top_k
        q_vec = self._provider.embed_query(query)
        hits = self._store.similarity_search(q_vec, top_k=k, filters=filters)
        return _to_results(hits)


# ---------------------------------------------------------------------------
# SparseRetriever
# ---------------------------------------------------------------------------

class SparseRetriever:
    """BM25 keyword retrieval over a BM25Store."""

    def __init__(self, store: BM25Store, config: RAGConfig) -> None:
        self._store = store
        self._config = config

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RAGSearchResult]:
        k = top_k if top_k is not None else self._config.top_k
        hits = self._store.search(query, top_k=k, filters=filters)
        return _to_results(hits)


# ---------------------------------------------------------------------------
# FieldRetriever
# ---------------------------------------------------------------------------

_FIELD_KEYS = ("brand_name", "name", "merchant", "category", "country_code")


class FieldRetriever:
    """Exact/prefix match on metadata fields.

    Scans all indexed chunks and boosts those whose metadata fields contain
    tokens from the query.  Useful for brand names, merchant names, and
    category terms that BM25/dense may miss due to vocabulary mismatch.
    """

    def __init__(self, chunks: list[RAGChunk], config: RAGConfig) -> None:
        self._chunks = chunks
        self._config = config

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RAGSearchResult]:
        k = top_k if top_k is not None else self._config.top_k
        q_norm = _normalize(query)
        q_tokens = set(q_norm.split())

        scored: list[RAGSearchResult] = []
        for chunk in self._chunks:
            if filters:
                from mcp_server.rag.vector_store import _chunk_matches
                if not _chunk_matches(chunk, filters):
                    continue

            score = self._score(chunk, q_norm, q_tokens)
            if score > 0:
                scored.append(RAGSearchResult(chunk=chunk, score=score))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def _score(self, chunk: RAGChunk, q_norm: str, q_tokens: set[str]) -> float:
        total = 0.0
        for key in _FIELD_KEYS:
            val = chunk.metadata.get(key)
            if not val:
                continue
            val_norm = _normalize(str(val))
            # Exact substring match scores higher than token overlap
            if val_norm and val_norm in q_norm:
                total += 1.0
            elif val_norm and q_norm in val_norm:
                total += 0.8
            else:
                val_tokens = set(val_norm.split())
                overlap = len(q_tokens & val_tokens)
                if overlap:
                    total += 0.4 * overlap / max(len(val_tokens), 1)
        return total


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Combines dense, sparse, and field retrieval via RRF.

    Each sub-retriever contributes a ranked list; RRF fuses them so chunks
    that appear in multiple lists rank higher than single-source hits.
    """

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        field: FieldRetriever,
        config: RAGConfig,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._field = field
        self._config = config

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RAGSearchResult]:
        k = top_k if top_k is not None else self._config.top_k
        candidate_k = k * 3

        t0 = time.perf_counter()
        dense_results = self._dense.search(query, top_k=candidate_k, filters=filters)
        t_dense = time.perf_counter() - t0

        t1 = time.perf_counter()
        sparse_results = self._sparse.search(query, top_k=candidate_k, filters=filters)
        t_sparse = time.perf_counter() - t1

        t2 = time.perf_counter()
        field_results = self._field.search(query, top_k=candidate_k, filters=filters)
        t_field = time.perf_counter() - t2

        t3 = time.perf_counter()
        result_lists = [r for r in [dense_results, sparse_results, field_results] if r]
        if not result_lists:
            return []
        fused = reciprocal_rank_fusion(result_lists, top_k=k)
        t_fusion = time.perf_counter() - t3

        logger.info(
            "[RAG:hybrid] dense=%.3fs(%d)  sparse=%.3fs(%d)  field=%.3fs(%d)  fusion=%.3fs  fused=%d",
            t_dense, len(dense_results),
            t_sparse, len(sparse_results),
            t_field, len(field_results),
            t_fusion, len(fused),
        )
        return fused
