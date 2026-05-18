"""Tests for normalizer.py and chunking.py."""
from __future__ import annotations

import pytest

from mcp_server.rag.normalizer import brand_to_doc, offer_to_doc
from mcp_server.rag.chunking import chunk_document, chunk_documents
from mcp_server.rag.schemas import RAGDocument


# ---------------------------------------------------------------------------
# brand_to_doc
# ---------------------------------------------------------------------------

def test_brand_to_doc_basic():
    raw = {"brand_id": "b-001", "name": "ASOS", "logo": "https://example.com/asos.png", "domains": ["asos.com", "m.asos.com"]}
    doc = brand_to_doc(raw)
    assert doc.doc_id == "b-001"
    assert doc.doc_type == "brand"
    assert doc.title == "ASOS"
    assert "ASOS" in doc.text
    assert "asos.com" in doc.text
    assert "m.asos.com" in doc.text


def test_brand_to_doc_metadata_preserved():
    raw = {"brand_id": "b-002", "name": "Nike", "logo": None, "domains": ["nike.com"]}
    doc = brand_to_doc(raw)
    assert doc.metadata["brand_id"] == "b-002"
    assert doc.metadata["name"] == "Nike"
    assert doc.metadata["logo"] is None
    assert doc.metadata["domains"] == ["nike.com"]


def test_brand_to_doc_no_domains():
    raw = {"brand_id": "b-003", "name": "NoName", "logo": None, "domains": []}
    doc = brand_to_doc(raw)
    assert doc.doc_id == "b-003"
    assert doc.doc_type == "brand"
    assert isinstance(doc.text, str)
    assert len(doc.text) > 0


def test_brand_to_doc_string_domains():
    raw = {"brand_id": "b-004", "name": "Test", "logo": None, "domains": "test.com"}
    doc = brand_to_doc(raw)
    assert "test.com" in doc.text
    assert isinstance(doc.metadata["domains"], list)


def test_brand_to_doc_stable_doc_id():
    raw = {"brand_id": "b-001", "name": "ASOS", "domains": []}
    doc1 = brand_to_doc(raw)
    doc2 = brand_to_doc(raw)
    assert doc1.doc_id == doc2.doc_id


# ---------------------------------------------------------------------------
# offer_to_doc
# ---------------------------------------------------------------------------

def test_offer_to_doc_basic():
    row = {
        "id": "o-001", "brand_id": "b-001", "brand_name": "ASOS",
        "summary": "20% off everything", "redeem_url": "https://asos.com/deal",
        "sample_q": "Discount codes from ASOS in GB", "country_code": "GB",
    }
    doc = offer_to_doc(row)
    assert doc.doc_id == "o-001"
    assert doc.doc_type == "offer"
    assert doc.title == "20% off everything"
    assert "ASOS" in doc.text
    assert "GB" in doc.text


def test_offer_to_doc_metadata_preserved():
    row = {
        "id": "o-001", "brand_id": "b-001", "brand_name": "ASOS",
        "summary": "20% off everything", "redeem_url": "https://asos.com/deal",
        "sample_q": "Discount codes", "country_code": "GB",
    }
    doc = offer_to_doc(row)
    assert doc.metadata["id"] == "o-001"
    assert doc.metadata["brand_id"] == "b-001"
    assert doc.metadata["brand_name"] == "ASOS"
    assert doc.metadata["summary"] == "20% off everything"
    assert doc.metadata["redeem_url"] == "https://asos.com/deal"
    assert doc.metadata["country_code"] == "GB"


def test_offer_to_doc_missing_summary():
    row = {
        "id": "o-002", "brand_id": "b-002", "brand_name": "Nike",
        "summary": "", "redeem_url": "", "sample_q": "Nike deals in US", "country_code": "US",
    }
    doc = offer_to_doc(row)
    assert doc.doc_type == "offer"
    assert doc.metadata["summary"] is None
    assert doc.title == "Nike deals in US"


def test_offer_to_doc_stable_doc_id():
    row = {"id": "o-001", "brand_id": "b-001", "brand_name": "ASOS", "summary": "Deal", "redeem_url": "", "sample_q": "", "country_code": "GB"}
    doc1 = offer_to_doc(row)
    doc2 = offer_to_doc(row)
    assert doc1.doc_id == doc2.doc_id


# ---------------------------------------------------------------------------
# chunk_document — chunk_id format and metadata preservation
# ---------------------------------------------------------------------------

def _make_doc(doc_id: str = "b-001", text: str = "short text", doc_type: str = "brand") -> RAGDocument:
    return RAGDocument(
        doc_id=doc_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        title="Test",
        text=text,
        metadata={"brand_id": doc_id, "name": "Test", "domains": ["test.com"]},
    )


def test_chunk_id_format_single_chunk():
    doc = _make_doc(text="short")
    chunks = chunk_document(doc, max_chars=512)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "b-001::chunk_0"


def test_chunk_id_format_multiple_chunks():
    doc = RAGDocument.model_construct(
        doc_id="u-001", doc_type="article", title="T",
        text="a" * 100, metadata={},
    )
    chunks = chunk_document(doc, max_chars=30)
    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"u-001::chunk_{i}"


def test_chunk_metadata_not_lost():
    doc = _make_doc(text="some text about a brand")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].metadata["brand_id"] == "b-001"
    assert chunks[0].metadata["domains"] == ["test.com"]


def test_chunk_metadata_preserved_across_splits():
    meta = {"brand_id": "b-001", "name": "Test", "domains": ["test.com"]}
    doc = RAGDocument.model_construct(
        doc_id="b-001", doc_type="article", title="T",
        text="x" * 200, metadata=meta,
    )
    chunks = chunk_document(doc, max_chars=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata == meta
        assert chunk.doc_id == "b-001"
        assert chunk.doc_type == "article"


def test_chunk_documents_all_chunks_have_correct_ids():
    docs = [_make_doc(doc_id=f"doc-{i}", text="hello world") for i in range(3)]
    chunks = chunk_documents(docs)
    for chunk in chunks:
        assert "::chunk_" in chunk.chunk_id


def test_chunk_default_one_chunk_per_short_doc():
    doc = _make_doc(text="Brand: ASOS Websites: asos.com, m.asos.com")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0


# ---------------------------------------------------------------------------
# chunk_document — record-level chunking
# ---------------------------------------------------------------------------

def test_offer_long_text_produces_one_chunk():
    doc = _make_doc(doc_id="o-001", text="x" * 2000, doc_type="offer")
    chunks = chunk_document(doc, max_chars=100)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "o-001::chunk_0"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "x" * 2000


def test_brand_long_text_produces_one_chunk():
    doc = _make_doc(doc_id="b-999", text="y" * 2000, doc_type="brand")
    chunks = chunk_document(doc, max_chars=100)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "b-999::chunk_0"


def test_record_chunk_metadata_preserved():
    row = {
        "id": "o-001", "brand_id": "b-001", "brand_name": "ASOS",
        "summary": "20% off", "redeem_url": "https://asos.com/deal",
        "sample_q": "Discount codes from ASOS in GB", "country_code": "GB",
    }
    doc = offer_to_doc(row)
    chunks = chunk_document(doc, max_chars=10)
    assert len(chunks) == 1
    assert chunks[0].metadata["brand_name"] == "ASOS"
    assert chunks[0].metadata["country_code"] == "GB"
    assert chunks[0].metadata["redeem_url"] == "https://asos.com/deal"


# ---------------------------------------------------------------------------
# chunk_document — overlap-aware splitting (unstructured doc type)
# ---------------------------------------------------------------------------

def _make_unstructured(doc_id: str, text: str) -> RAGDocument:
    return RAGDocument.model_construct(
        doc_id=doc_id, doc_type="article", title="T",
        text=text, metadata={"key": "val"},
    )


def test_overlap_chunking_correct_count():
    # 100 chars, max_chars=40, overlap=10 → step=30
    # windows: [0:40], [30:70], [60:100], [90:100] → 4 chunks
    doc = _make_unstructured("u-001", "a" * 100)
    chunks = chunk_document(doc, max_chars=40, overlap=10)
    assert len(chunks) == 4
    assert chunks[0].text == "a" * 40
    assert chunks[1].text == "a" * 40
    assert chunks[2].text == "a" * 40
    assert chunks[3].text == "a" * 10


def test_overlap_metadata_preserved():
    doc = _make_unstructured("u-002", "b" * 100)
    chunks = chunk_document(doc, max_chars=40, overlap=10)
    for chunk in chunks:
        assert chunk.metadata == {"key": "val"}
        assert chunk.doc_id == "u-002"


def test_overlap_gte_max_chars_raises():
    doc = _make_unstructured("u-003", "c" * 100)
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(doc, max_chars=50, overlap=50)


def test_record_type_ignores_overlap_validation():
    # offer with overlap >= max_chars must NOT raise — record path bypasses the guard
    doc = _make_doc(doc_id="o-002", text="x" * 200, doc_type="offer")
    chunks = chunk_document(doc, max_chars=10, overlap=10)
    assert len(chunks) == 1
