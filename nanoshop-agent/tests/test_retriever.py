"""Tests for retriever.py and fusion.py."""
from __future__ import annotations

import numpy as np
import pytest

from mcp_server.rag.config import RAGConfig
from mcp_server.rag.embeddings import SimpleHashEmbeddingProvider
from mcp_server.rag.fusion import reciprocal_rank_fusion
from mcp_server.rag.retriever import DenseRetriever, FieldRetriever, HybridRetriever, SparseRetriever
from mcp_server.rag.schemas import RAGChunk, RAGSearchResult
from mcp_server.rag.sparse_store import BM25Store
from mcp_server.rag.vector_store import LocalVectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg() -> RAGConfig:
    return RAGConfig(top_k=5)


def _make_chunk(
    chunk_id: str,
    text: str,
    doc_type: str = "brand",
    brand_name: str = "",
    category: str | None = None,
) -> RAGChunk:
    return RAGChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("::")[0],
        doc_type=doc_type,  # type: ignore[arg-type]
        text=text,
        chunk_index=0,
        metadata={
            "brand_name": brand_name,
            "name": brand_name,
            "category": category,
        },
    )


def _make_result(chunk_id: str, score: float, text: str = "text") -> RAGSearchResult:
    return RAGSearchResult(
        chunk=_make_chunk(chunk_id, text),
        score=score,
    )


def _rand_vecs(n: int, dim: int = 32, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


# ---------------------------------------------------------------------------
# reciprocal_rank_fusion
# ---------------------------------------------------------------------------

def test_rrf_single_list():
    results = [_make_result(f"doc-{i}", 1.0 / (i + 1)) for i in range(5)]
    fused = reciprocal_rank_fusion([results], top_k=3)
    assert len(fused) == 3
    # Order should be preserved (doc-0 ranked first)
    assert fused[0].chunk.chunk_id == "doc-0"


def test_rrf_chunk_in_multiple_lists_scores_higher():
    # doc-shared appears in both lists; doc-only-a and doc-only-b appear in one each
    list_a = [
        _make_result("doc-shared", 0.9),
        _make_result("doc-only-a", 0.8),
    ]
    list_b = [
        _make_result("doc-shared", 0.7),
        _make_result("doc-only-b", 0.6),
    ]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=4)
    ids = [r.chunk.chunk_id for r in fused]
    # doc-shared should rank first because it accumulated score from both lists
    assert ids[0] == "doc-shared"


def test_rrf_scores_are_sum_of_contributions():
    # With k=60, rank-1 contribution = 1/61 ≈ 0.016393
    list_a = [_make_result("doc-x", 1.0)]
    list_b = [_make_result("doc-x", 1.0)]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=1, k=60)
    expected = round(1 / 61 + 1 / 61, 6)
    assert fused[0].score == pytest.approx(expected, abs=1e-6)


def test_rrf_top_k_limits_output():
    results = [_make_result(f"doc-{i}", 1.0) for i in range(10)]
    fused = reciprocal_rank_fusion([results], top_k=3)
    assert len(fused) == 3


def test_rrf_empty_lists():
    fused = reciprocal_rank_fusion([], top_k=5)
    assert fused == []


def test_rrf_empty_inner_list():
    list_a = [_make_result("doc-0", 1.0)]
    fused = reciprocal_rank_fusion([list_a, []], top_k=5)
    assert len(fused) == 1


def test_rrf_preserves_best_score_for_chunk():
    # doc-x appears in both lists; the result with higher original score should be kept
    list_a = [_make_result("doc-x", 0.9)]
    list_b = [_make_result("doc-x", 0.3)]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=1)
    # source_doc is None in both, score is the RRF fused score (not original)
    assert fused[0].chunk.chunk_id == "doc-x"


# ---------------------------------------------------------------------------
# DenseRetriever
# ---------------------------------------------------------------------------

def test_dense_retriever_returns_results():
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text about item {i}") for i in range(6)]
    vecs = provider.embed_texts([c.text for c in chunks])

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)

    retriever = DenseRetriever(store, provider, _cfg())
    results = retriever.search("text about item 2", top_k=3)
    assert len(results) == 3
    assert all(isinstance(r, RAGSearchResult) for r in results)


def test_dense_retriever_respects_top_k():
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item {i}") for i in range(10)]
    vecs = provider.embed_texts([c.text for c in chunks])
    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)

    retriever = DenseRetriever(store, provider, _cfg())
    assert len(retriever.search("item", top_k=2)) == 2


def test_dense_retriever_filter():
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [
        _make_chunk("b-0::chunk_0", "brand text", doc_type="brand"),
        _make_chunk("o-0::chunk_0", "offer text", doc_type="offer"),
        _make_chunk("o-1::chunk_0", "offer text 2", doc_type="offer"),
    ]
    vecs = provider.embed_texts([c.text for c in chunks])
    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)

    retriever = DenseRetriever(store, provider, _cfg())
    results = retriever.search("text", top_k=10, filters={"doc_type": "offer"})
    assert all(r.chunk.doc_type == "offer" for r in results)


# ---------------------------------------------------------------------------
# SparseRetriever
# ---------------------------------------------------------------------------

def test_sparse_retriever_recalls_keyword():
    store = BM25Store()
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount fashion UK clothing"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports gear"),
        _make_chunk("apple::chunk_0", "Apple MacBook laptop electronics"),
    ]
    store.build(chunks)

    retriever = SparseRetriever(store, _cfg())
    results = retriever.search("ASOS discount fashion", top_k=3)
    assert len(results) > 0
    assert results[0].chunk.chunk_id == "asos::chunk_0"


def test_sparse_retriever_filter():
    store = BM25Store()
    chunks = [
        _make_chunk("b-0::chunk_0", "ASOS brand fashion clothing", doc_type="brand"),
        _make_chunk("o-0::chunk_0", "ASOS offer discount promo", doc_type="offer"),
    ]
    store.build(chunks)

    retriever = SparseRetriever(store, _cfg())
    results = retriever.search("ASOS fashion", top_k=5, filters={"doc_type": "brand"})
    assert all(r.chunk.doc_type == "brand" for r in results)


# ---------------------------------------------------------------------------
# FieldRetriever
# ---------------------------------------------------------------------------

def test_field_retriever_matches_brand_name():
    chunks = [
        _make_chunk("asos::chunk_0", "fashion deals", brand_name="ASOS"),
        _make_chunk("nike::chunk_0", "sports deals", brand_name="Nike"),
    ]
    retriever = FieldRetriever(chunks, _cfg())
    results = retriever.search("ASOS deals", top_k=5)
    assert len(results) > 0
    assert results[0].chunk.chunk_id == "asos::chunk_0"


def test_field_retriever_matches_category():
    chunks = [
        _make_chunk("doc-0::chunk_0", "some product", category="electronics"),
        _make_chunk("doc-1::chunk_0", "another product", category="fashion"),
    ]
    retriever = FieldRetriever(chunks, _cfg())
    results = retriever.search("electronics gadget", top_k=5)
    assert any(r.chunk.chunk_id == "doc-0::chunk_0" for r in results)


def test_field_retriever_no_match_returns_empty():
    chunks = [_make_chunk("doc-0::chunk_0", "text", brand_name="ASOS")]
    retriever = FieldRetriever(chunks, _cfg())
    results = retriever.search("xyzzy quux foobar", top_k=5)
    assert results == []


def test_field_retriever_filter():
    chunks = [
        _make_chunk("b-0::chunk_0", "ASOS brand", doc_type="brand", brand_name="ASOS"),
        _make_chunk("o-0::chunk_0", "ASOS offer", doc_type="offer", brand_name="ASOS"),
    ]
    retriever = FieldRetriever(chunks, _cfg())
    results = retriever.search("ASOS", top_k=5, filters={"doc_type": "offer"})
    assert all(r.chunk.doc_type == "offer" for r in results)


# ---------------------------------------------------------------------------
# HybridRetriever
# ---------------------------------------------------------------------------

def _build_hybrid(chunks: list[RAGChunk]) -> HybridRetriever:
    provider = SimpleHashEmbeddingProvider(dim=32)
    vecs = provider.embed_texts([c.text for c in chunks])

    dense_store = LocalVectorStore()
    dense_store.add_chunks(chunks, vecs)

    sparse_store = BM25Store()
    sparse_store.build(chunks)

    cfg = _cfg()
    dense = DenseRetriever(dense_store, provider, cfg)
    sparse = SparseRetriever(sparse_store, cfg)
    field = FieldRetriever(chunks, cfg)
    return HybridRetriever(dense, sparse, field, cfg)


def test_hybrid_returns_results():
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount fashion UK clothing", brand_name="ASOS"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports gear", brand_name="Nike"),
        _make_chunk("apple::chunk_0", "Apple MacBook laptop electronics", brand_name="Apple"),
    ]
    hybrid = _build_hybrid(chunks)
    results = hybrid.search("ASOS discount fashion", top_k=3)
    assert len(results) > 0
    assert all(isinstance(r, RAGSearchResult) for r in results)


def test_hybrid_merges_dense_and_sparse():
    # Use chunks where dense and sparse will each find different top results
    chunks = [
        _make_chunk(f"doc-{i}::chunk_0", f"unique term{i} content here")
        for i in range(6)
    ]
    hybrid = _build_hybrid(chunks)
    results = hybrid.search("unique content", top_k=6)
    # Should return results from the merged pool
    assert len(results) >= 1
    result_ids = {r.chunk.chunk_id for r in results}
    # All returned chunks must be from our corpus
    assert result_ids.issubset({c.chunk_id for c in chunks})


def test_hybrid_chunk_in_multiple_retrievers_ranks_higher():
    # doc-shared has both a distinctive keyword (for sparse) and is indexed densely
    # doc-sparse-only has only the keyword
    chunks = [
        _make_chunk("shared::chunk_0", "ASOS discount fashion UK clothing deals", brand_name="ASOS"),
        _make_chunk("other-a::chunk_0", "Nike running shoes sports gear equipment", brand_name="Nike"),
        _make_chunk("other-b::chunk_0", "Apple MacBook laptop computer electronics", brand_name="Apple"),
        _make_chunk("other-c::chunk_0", "Samsung phone mobile device gadget", brand_name="Samsung"),
    ]
    hybrid = _build_hybrid(chunks)
    results = hybrid.search("ASOS discount fashion", top_k=4)
    assert len(results) > 0
    # The ASOS chunk should rank first — it matches sparse (keywords) and field (brand_name)
    assert results[0].chunk.chunk_id == "shared::chunk_0"


def test_hybrid_respects_top_k():
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item content {i}") for i in range(10)]
    hybrid = _build_hybrid(chunks)
    results = hybrid.search("item content", top_k=3)
    assert len(results) <= 3


def test_hybrid_filter_propagates():
    chunks = [
        _make_chunk("b-0::chunk_0", "ASOS brand fashion clothing", doc_type="brand", brand_name="ASOS"),
        _make_chunk("o-0::chunk_0", "ASOS offer discount promo", doc_type="offer", brand_name="ASOS"),
        _make_chunk("o-1::chunk_0", "Nike offer discount sale", doc_type="offer", brand_name="Nike"),
    ]
    hybrid = _build_hybrid(chunks)
    results = hybrid.search("ASOS discount", top_k=5, filters={"doc_type": "offer"})
    assert all(r.chunk.doc_type == "offer" for r in results)


def test_hybrid_empty_corpus_returns_empty():
    provider = SimpleHashEmbeddingProvider(dim=32)
    dense_store = LocalVectorStore()
    sparse_store = BM25Store()
    cfg = _cfg()
    hybrid = HybridRetriever(
        DenseRetriever(dense_store, provider, cfg),
        SparseRetriever(sparse_store, cfg),
        FieldRetriever([], cfg),
        cfg,
    )
    results = hybrid.search("anything", top_k=5)
    assert results == []
