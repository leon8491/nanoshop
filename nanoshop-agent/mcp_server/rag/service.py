"""RAGService — single entry point for the full RAG v2 pipeline.

Usage:
    svc = RAGService.build(index_dir, chunks, embeddings)   # build from data
    svc = RAGService.load(index_dir)                        # restore from disk
    resp = svc.search(RAGSearchRequest(query="ASOS discount UK", top_k=5))

The service wires together HybridRetriever → RuleBasedReranker → build_evidence.
"""
from __future__ import annotations

import logging
from pathlib import Path

from mcp_server.rag.config import RAGConfig
from mcp_server.rag.embeddings import BaseEmbeddingProvider, SentenceTransformerEmbeddingProvider
from mcp_server.rag.evidence import build_evidence
from mcp_server.rag.reranker import RuleBasedReranker
from mcp_server.rag.retriever import DenseRetriever, FieldRetriever, HybridRetriever, SparseRetriever
from mcp_server.rag.schemas import RAGChunk, RAGSearchRequest, RAGSearchResponse
from mcp_server.rag.sparse_store import BM25Store
from mcp_server.rag.vector_store import LocalVectorStore

import numpy as np

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates: retrieve → rerank → build evidence."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        reranker: RuleBasedReranker,
        config: RAGConfig,
    ) -> None:
        self._hybrid = hybrid
        self._reranker = reranker
        self._config = config

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        chunks: list[RAGChunk],
        embeddings: np.ndarray,
        config: RAGConfig | None = None,
        provider: BaseEmbeddingProvider | None = None,
    ) -> "RAGService":
        """Build a RAGService from pre-computed chunks and embeddings.

        Args:
            chunks:     All RAGChunks to index.
            embeddings: L2-normalised float32 array, shape (len(chunks), dim).
            config:     RAGConfig; defaults to RAGConfig().
            provider:   Embedding provider for query encoding; defaults to
                        SentenceTransformerEmbeddingProvider.
        """
        cfg = config or RAGConfig()
        enc = provider or SentenceTransformerEmbeddingProvider(cfg.embedding_model)

        dense_store = LocalVectorStore()
        dense_store.add_chunks(chunks, embeddings)

        sparse_store = BM25Store()
        sparse_store.build(chunks)

        dense = DenseRetriever(dense_store, enc, cfg)
        sparse = SparseRetriever(sparse_store, cfg)
        field = FieldRetriever(chunks, cfg)
        hybrid = HybridRetriever(dense, sparse, field, cfg)

        return cls(hybrid, RuleBasedReranker(), cfg)

    @classmethod
    def load(
        cls,
        index_dir: Path | str,
        config: RAGConfig | None = None,
        provider: BaseEmbeddingProvider | None = None,
    ) -> "RAGService":
        """Restore a RAGService from a previously saved index directory.

        Expects:
          index_dir/index.json        — LocalVectorStore chunk list
          index_dir/embeddings.npy    — LocalVectorStore embeddings
          index_dir/bm25_chunks.pkl   — BM25Store chunk list
        """
        index_dir = Path(index_dir)
        cfg = config or RAGConfig()
        enc = provider or SentenceTransformerEmbeddingProvider(cfg.embedding_model)

        dense_store = LocalVectorStore.load(index_dir)
        sparse_store = BM25Store.load(index_dir)
        chunks = dense_store._chunks

        dense = DenseRetriever(dense_store, enc, cfg)
        sparse = SparseRetriever(sparse_store, cfg)
        field = FieldRetriever(chunks, cfg)
        hybrid = HybridRetriever(dense, sparse, field, cfg)

        logger.info("RAGService loaded from %s (%d chunks)", index_dir, len(chunks))
        return cls(hybrid, RuleBasedReranker(), cfg)

    def save(self, index_dir: Path | str) -> None:
        """Persist dense and sparse indexes to disk."""
        index_dir = Path(index_dir)
        self._hybrid._dense._store.save(index_dir)
        self._hybrid._sparse._store.save(index_dir)
        logger.info("RAGService saved to %s", index_dir)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, request: RAGSearchRequest) -> RAGSearchResponse:
        """Run the full pipeline: retrieve → rerank → build evidence."""
        filters = dict(request.filters) if request.filters else {}
        if request.doc_type != "all":
            filters["doc_type"] = request.doc_type

        candidates = self._hybrid.search(
            request.query,
            top_k=request.top_k * 2,
            filters=filters or None,
        )
        results = self._reranker.rerank(request.query, candidates, top_k=request.top_k)
        evidence = build_evidence(results)

        return RAGSearchResponse(
            query=request.query,
            results=results,
            total=len(results),
            store_type="hybrid",
            evidence=evidence,
        )
