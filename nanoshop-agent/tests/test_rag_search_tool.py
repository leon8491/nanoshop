"""Tests for rag_search_impl in tools/retrieval.py."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import mcp_server.tools.retrieval as retrieval_mod


# ---------------------------------------------------------------------------
# Helpers — build a tiny in-memory RAGService without touching disk
# ---------------------------------------------------------------------------

def _make_mock_service(results=None, evidence=None):
    """Return a mock RAGService whose .search() returns a canned response."""
    from mcp_server.rag.schemas import RAGChunk, RAGEvidence, RAGSearchResponse, RAGSearchResult

    if results is None:
        chunk = RAGChunk(
            chunk_id="asos::chunk_0",
            doc_id="asos",
            doc_type="offer",
            text="Merchant: ASOS Offer: 20% off",
            chunk_index=0,
            metadata={"brand_name": "ASOS", "summary": "20% off", "redeem_url": "https://asos.com"},
        )
        results = [RAGSearchResult(chunk=chunk, score=0.9)]

    if evidence is None:
        evidence = [
            RAGEvidence(text="Merchant: ASOS Offer: 20% off", source="offer.asos", field="text", score=0.9),
            RAGEvidence(text="20% off", source="offer.asos.summary", field="summary", score=0.9),
        ]

    response = RAGSearchResponse(
        query="ASOS discount",
        results=results,
        total=len(results),
        store_type="hybrid",
        evidence=evidence,
    )
    svc = MagicMock()
    svc.search.return_value = response
    return svc


def _reset_singleton():
    retrieval_mod._rag_service = None
    retrieval_mod._rag_load_error = None


# ---------------------------------------------------------------------------
# rag_search_impl — missing index
# ---------------------------------------------------------------------------

def test_rag_search_missing_index(tmp_path):
    _reset_singleton()
    with patch.dict(os.environ, {"RAG_INDEX_DIR": str(tmp_path / "nonexistent")}):
        result = retrieval_mod.rag_search_impl("ASOS discount")
    assert "error" in result
    assert "RAG index not found" in result["error"]
    _reset_singleton()


# ---------------------------------------------------------------------------
# rag_search_impl — with mocked service
# ---------------------------------------------------------------------------

def test_rag_search_returns_results():
    _reset_singleton()
    retrieval_mod._rag_service = _make_mock_service()

    result = retrieval_mod.rag_search_impl("ASOS discount", top_k=5)
    assert "error" not in result
    assert result["query"] == "ASOS discount"
    assert result["total"] == 1
    assert len(result["results"]) == 1
    assert len(result["evidence"]) == 2
    _reset_singleton()


def test_rag_search_result_fields():
    _reset_singleton()
    retrieval_mod._rag_service = _make_mock_service()

    result = retrieval_mod.rag_search_impl("ASOS discount")
    r = result["results"][0]
    assert r["chunk_id"] == "asos::chunk_0"
    assert r["doc_id"] == "asos"
    assert r["doc_type"] == "offer"
    assert r["score"] == 0.9
    assert "text" in r
    assert "metadata" in r
    _reset_singleton()


def test_rag_search_evidence_fields():
    _reset_singleton()
    retrieval_mod._rag_service = _make_mock_service()

    result = retrieval_mod.rag_search_impl("ASOS discount")
    ev = result["evidence"][0]
    assert "text" in ev
    assert "source" in ev
    assert "field" in ev
    assert "score" in ev
    _reset_singleton()


def test_rag_search_invalid_doc_type():
    _reset_singleton()
    retrieval_mod._rag_service = _make_mock_service()

    result = retrieval_mod.rag_search_impl("query", doc_type="invalid")
    assert "error" in result
    assert "doc_type" in result["error"]
    _reset_singleton()


def test_rag_search_doc_type_none_defaults_to_all():
    _reset_singleton()
    svc = _make_mock_service()
    retrieval_mod._rag_service = svc

    retrieval_mod.rag_search_impl("query", doc_type=None)
    call_args = svc.search.call_args[0][0]
    assert call_args.doc_type == "all"
    _reset_singleton()


def test_rag_search_passes_filters():
    _reset_singleton()
    svc = _make_mock_service()
    retrieval_mod._rag_service = svc

    retrieval_mod.rag_search_impl("query", filters={"brand": "ASOS"})
    call_args = svc.search.call_args[0][0]
    assert call_args.filters == {"brand": "ASOS"}
    _reset_singleton()


def test_rag_search_passes_top_k():
    _reset_singleton()
    svc = _make_mock_service()
    retrieval_mod._rag_service = svc

    retrieval_mod.rag_search_impl("query", top_k=3)
    call_args = svc.search.call_args[0][0]
    assert call_args.top_k == 3
    _reset_singleton()


# ---------------------------------------------------------------------------
# server.py — tool registration
# ---------------------------------------------------------------------------

def test_server_has_rag_search_tool():
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from mcp_server.server import mcp
    tool_names = [t.name for t in mcp._tool_manager.list_tools()]
    assert "rag_search" in tool_names


def test_server_still_has_all_original_tools():
    from mcp_server.server import mcp
    tool_names = [t.name for t in mcp._tool_manager.list_tools()]
    for expected in [
        "parse_shopping_intent",
        "search_products",
        "get_product_detail",
        "rank_products",
        "verify_recommendation",
        "explain_recommendation",
        "rag_search",
    ]:
        assert expected in tool_names, f"missing tool: {expected}"
    assert len(tool_names) == 7
