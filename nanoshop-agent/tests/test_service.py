"""Tests for reranker.py, evidence.py, and service.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mcp_server.rag.config import RAGConfig
from mcp_server.rag.embeddings import SimpleHashEmbeddingProvider
from mcp_server.rag.evidence import build_evidence
from mcp_server.rag.reranker import CrossEncoderReranker, RuleBasedReranker
from mcp_server.rag.schemas import RAGChunk, RAGEvidence, RAGSearchRequest, RAGSearchResponse, RAGSearchResult
from mcp_server.rag.service import RAGService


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
    summary: str | None = None,
    redeem_url: str | None = None,
    domains: list[str] | None = None,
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
            "summary": summary,
            "redeem_url": redeem_url,
            "domains": domains or [],
            "category": category,
        },
    )


def _make_result(chunk: RAGChunk, score: float = 0.5) -> RAGSearchResult:
    return RAGSearchResult(chunk=chunk, score=score)


def _build_service(chunks: list[RAGChunk]) -> RAGService:
    provider = SimpleHashEmbeddingProvider(dim=32)
    vecs = provider.embed_texts([c.text for c in chunks])
    return RAGService.build(chunks, vecs, config=_cfg(), provider=provider)


# ---------------------------------------------------------------------------
# RuleBasedReranker
# ---------------------------------------------------------------------------

def test_reranker_offer_signal_boosts_offer_chunks():
    offer_chunk = _make_chunk("o-0::chunk_0", "ASOS sale items", doc_type="offer")
    brand_chunk = _make_chunk("b-0::chunk_0", "ASOS brand info", doc_type="brand")
    results = [_make_result(brand_chunk, 0.8), _make_result(offer_chunk, 0.7)]

    reranker = RuleBasedReranker()
    reranked = reranker.rerank("ASOS discount coupon", results, top_k=2)
    # offer chunk should move up due to "discount" and "coupon" signals
    assert reranked[0].chunk.doc_type == "offer"


def test_reranker_brand_signal_boosts_brand_chunks():
    offer_chunk = _make_chunk("o-0::chunk_0", "ASOS sale", doc_type="offer")
    brand_chunk = _make_chunk("b-0::chunk_0", "ASOS brand", doc_type="brand")
    results = [_make_result(offer_chunk, 0.8), _make_result(brand_chunk, 0.7)]

    reranker = RuleBasedReranker()
    reranked = reranker.rerank("ASOS brand merchant info", results, top_k=2)
    assert reranked[0].chunk.doc_type == "brand"


def test_reranker_field_match_boosts_chunk():
    asos_chunk = _make_chunk("b-0::chunk_0", "ASOS fashion", doc_type="brand", brand_name="ASOS")
    nike_chunk = _make_chunk("b-1::chunk_0", "Nike sports", doc_type="brand", brand_name="Nike")
    results = [_make_result(nike_chunk, 0.9), _make_result(asos_chunk, 0.8)]

    reranker = RuleBasedReranker()
    reranked = reranker.rerank("ASOS clothing deals", results, top_k=2)
    # ASOS chunk should be boosted because "ASOS" appears in query and metadata
    assert reranked[0].chunk.chunk_id == "b-0::chunk_0"


def test_reranker_no_signal_preserves_order():
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text {i}") for i in range(3)]
    results = [_make_result(c, 0.9 - i * 0.1) for i, c in enumerate(chunks)]

    reranker = RuleBasedReranker()
    reranked = reranker.rerank("generic query", results, top_k=3)
    # No signals → order unchanged
    assert [r.chunk.chunk_id for r in reranked] == [r.chunk.chunk_id for r in results]


def test_reranker_respects_top_k():
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text {i}") for i in range(5)]
    results = [_make_result(c, 0.5) for c in chunks]
    reranker = RuleBasedReranker()
    assert len(reranker.rerank("query", results, top_k=2)) == 2


def test_reranker_empty_results():
    reranker = RuleBasedReranker()
    assert reranker.rerank("query", [], top_k=5) == []


def test_cross_encoder_stub_raises():
    reranker = CrossEncoderReranker()
    chunk = _make_chunk("doc-0::chunk_0", "text")
    with pytest.raises(NotImplementedError):
        reranker.rerank("query", [_make_result(chunk)], top_k=1)


# ---------------------------------------------------------------------------
# build_evidence
# ---------------------------------------------------------------------------

def test_evidence_brand_has_text_and_name():
    chunk = _make_chunk(
        "b-001::chunk_0", "Brand: ASOS Websites: asos.com",
        doc_type="brand", brand_name="ASOS", domains=["asos.com", "m.asos.com"]
    )
    evidence = build_evidence([_make_result(chunk, 0.9)])
    fields = {e.field for e in evidence}
    assert "text" in fields
    assert "name" in fields
    assert "domains" in fields


def test_evidence_offer_has_summary_and_redeem_url():
    chunk = _make_chunk(
        "o-001::chunk_0", "Merchant: ASOS Offer: 20% off",
        doc_type="offer", brand_name="ASOS",
        summary="20% off everything", redeem_url="https://asos.com/deal"
    )
    evidence = build_evidence([_make_result(chunk, 0.8)])
    fields = {e.field for e in evidence}
    assert "text" in fields
    assert "summary" in fields
    assert "redeem_url" in fields
    assert "brand_name" in fields


def test_evidence_source_format():
    chunk = _make_chunk("b-001::chunk_0", "text", doc_type="brand", brand_name="ASOS")
    evidence = build_evidence([_make_result(chunk)])
    text_ev = next(e for e in evidence if e.field == "text")
    assert text_ev.source == "brand.b-001"


def test_evidence_score_matches_result():
    chunk = _make_chunk("doc-0::chunk_0", "text")
    evidence = build_evidence([_make_result(chunk, score=0.75)])
    assert all(e.score == 0.75 for e in evidence)


def test_evidence_empty_results():
    assert build_evidence([]) == []


def test_evidence_no_empty_fields():
    chunk = _make_chunk("o-001::chunk_0", "text", doc_type="offer")  # no summary/url
    evidence = build_evidence([_make_result(chunk)])
    # Only text evidence — no empty-string fields emitted
    assert all(e.text for e in evidence)


def test_evidence_multiple_results():
    chunks = [
        _make_chunk("b-001::chunk_0", "ASOS brand", doc_type="brand", brand_name="ASOS"),
        _make_chunk("o-001::chunk_0", "ASOS offer", doc_type="offer", summary="10% off"),
    ]
    evidence = build_evidence([_make_result(c) for c in chunks])
    sources = {e.source for e in evidence}
    assert any("brand.b-001" in s for s in sources)
    assert any("offer.o-001" in s for s in sources)


# ---------------------------------------------------------------------------
# RAGService
# ---------------------------------------------------------------------------

def test_service_search_returns_response():
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount fashion UK clothing", doc_type="offer",
                    brand_name="ASOS", summary="20% off everything"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports gear", doc_type="brand",
                    brand_name="Nike"),
        _make_chunk("apple::chunk_0", "Apple MacBook laptop electronics", doc_type="brand",
                    brand_name="Apple"),
    ]
    svc = _build_service(chunks)
    resp = svc.search(RAGSearchRequest(query="ASOS discount fashion", top_k=3))

    assert isinstance(resp, RAGSearchResponse)
    assert resp.query == "ASOS discount fashion"
    assert isinstance(resp.results, list)
    assert isinstance(resp.total, int)
    assert resp.store_type == "hybrid"


def test_service_search_evidence_populated():
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount fashion UK", doc_type="offer",
                    brand_name="ASOS", summary="20% off", redeem_url="https://asos.com"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports", doc_type="brand",
                    brand_name="Nike"),
    ]
    svc = _build_service(chunks)
    resp = svc.search(RAGSearchRequest(query="ASOS discount", top_k=2))

    assert isinstance(resp.evidence, list)
    assert len(resp.evidence) > 0
    for ev in resp.evidence:
        assert isinstance(ev, RAGEvidence)
        assert ev.text  # no empty text
        assert ev.source  # no empty source
        assert ev.field is not None


def test_service_search_doc_type_filter():
    chunks = [
        _make_chunk("b-0::chunk_0", "ASOS brand fashion", doc_type="brand", brand_name="ASOS"),
        _make_chunk("o-0::chunk_0", "ASOS offer discount", doc_type="offer", brand_name="ASOS"),
        _make_chunk("o-1::chunk_0", "Nike offer discount", doc_type="offer", brand_name="Nike"),
    ]
    svc = _build_service(chunks)
    resp = svc.search(RAGSearchRequest(query="ASOS discount", top_k=5, doc_type="offer"))
    assert all(r.chunk.doc_type == "offer" for r in resp.results)


def test_service_search_top_k_respected():
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item content {i}") for i in range(10)]
    svc = _build_service(chunks)
    resp = svc.search(RAGSearchRequest(query="item content", top_k=3))
    assert len(resp.results) <= 3


def test_service_save_and_load(tmp_path: Path):
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount fashion UK clothing", doc_type="offer",
                    brand_name="ASOS", summary="20% off"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports gear", doc_type="brand",
                    brand_name="Nike"),
    ]
    provider = SimpleHashEmbeddingProvider(dim=32)
    vecs = provider.embed_texts([c.text for c in chunks])

    svc = RAGService.build(chunks, vecs, config=_cfg(), provider=provider)
    svc.save(tmp_path / "idx")

    loaded = RAGService.load(tmp_path / "idx", config=_cfg(), provider=provider)
    resp = loaded.search(RAGSearchRequest(query="ASOS discount fashion", top_k=2))
    assert isinstance(resp, RAGSearchResponse)
    assert len(resp.results) > 0


def test_service_empty_corpus_returns_empty_results():
    provider = SimpleHashEmbeddingProvider(dim=32)
    vecs = np.zeros((0, 32), dtype=np.float32)
    svc = RAGService.build([], vecs, config=_cfg(), provider=provider)
    resp = svc.search(RAGSearchRequest(query="anything", top_k=5))
    assert resp.results == []
    assert resp.total == 0
