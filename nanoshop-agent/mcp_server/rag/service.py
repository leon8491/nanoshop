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
from mcp_server.rag.vector_store import FAISSVectorStore, LocalVectorStore

import numpy as np

logger = logging.getLogger(__name__)


def _build_dense_store(cfg: RAGConfig, chunks: list[RAGChunk], embeddings: np.ndarray):
    """Construct and populate the dense store selected by cfg.dense_backend."""
    if cfg.dense_backend == "numpy":
        store = LocalVectorStore()
        store.add_chunks(chunks, embeddings)
        return store
    elif cfg.dense_backend in ("faiss_flat", "faiss_ivf"):
        store = FAISSVectorStore(
            index_type=cfg.dense_backend,
            dim=embeddings.shape[1],
            nlist=cfg.faiss_nlist,
            nprobe=cfg.faiss_nprobe,
            train_size=cfg.faiss_train_size,
            oversample=cfg.faiss_oversample,
        )
        store.add_chunks(chunks, embeddings)
        return store
    raise ValueError(f"Unknown dense_backend: {cfg.dense_backend!r}")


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

        dense_store = _build_dense_store(cfg, chunks, embeddings)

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

        if (index_dir / "faiss_meta.json").exists():
            dense_store = FAISSVectorStore.load(index_dir)
        elif (index_dir / "index.json").exists():
            dense_store = LocalVectorStore.load(index_dir)
        else:
            raise FileNotFoundError(
                f"No dense index found in {index_dir}. "
                f"Expected faiss_meta.json or index.json"
            )

        # Reuse the chunk list already in memory — avoids loading bm25_chunks.pkl
        # as a second independent copy of 4M chunks.
        chunks = dense_store._chunks
        sparse_store = BM25Store()
        sparse_store.build(chunks)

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
        import time
        filters = dict(request.filters) if request.filters else {}
        if request.doc_type != "all":
            filters["doc_type"] = request.doc_type

        t0 = time.perf_counter()
        candidates = self._hybrid.search(
            request.query,
            top_k=request.top_k * 2,
            filters=filters or None,
        )
        t_retrieve = time.perf_counter() - t0

        t1 = time.perf_counter()
        results = self._reranker.rerank(request.query, candidates, top_k=request.top_k)
        t_rerank = time.perf_counter() - t1

        t2 = time.perf_counter()
        evidence = build_evidence(results)
        t_evidence = time.perf_counter() - t2

        t_total = time.perf_counter() - t0
        logger.info(
            "[RAG:pipeline] total=%.3fs  retrieve=%.3fs  rerank=%.3fs  evidence=%.3fs  candidates=%d  results=%d",
            t_total, t_retrieve, t_rerank, t_evidence, len(candidates), len(results),
        )

        return RAGSearchResponse(
            query=request.query,
            results=results,
            total=len(results),
            store_type="hybrid",
            evidence=evidence,
        )
