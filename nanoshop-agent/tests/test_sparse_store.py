"""Tests for BM25Store sparse retrieval."""
from __future__ import annotations

from pathlib import Path

import pytest

from mcp_server.rag.sparse_store import BM25Store, _tokenize
from mcp_server.rag.schemas import RAGChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk(chunk_id: str, text: str, doc_type: str = "brand", **meta) -> RAGChunk:
    return RAGChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("::")[0],
        doc_type=doc_type,  # type: ignore[arg-type]
        text=text,
        chunk_index=0,
        metadata={"brand_name": meta.get("brand_name", ""), "category": meta.get("category"), **meta},
    )


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def test_tokenize_lowercases():
    assert _tokenize("Hello World") == ["hello", "world"]


def test_tokenize_strips_punctuation():
    tokens = _tokenize("20% off everything!")
    assert "20" in tokens
    assert "off" in tokens
    assert "everything" in tokens
    assert "%" not in tokens
    assert "!" not in tokens


def test_tokenize_empty():
    assert _tokenize("") == []


def test_tokenize_only_punctuation():
    assert _tokenize("!!! ???") == []


# ---------------------------------------------------------------------------
# BM25Store — build and search
# ---------------------------------------------------------------------------

def test_bm25_build_and_len():
    store = BM25Store()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text about topic {i}") for i in range(5)]
    store.build(chunks)
    assert len(store) == 5


def test_bm25_add_and_len():
    store = BM25Store()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item {i}") for i in range(3)]
    store.add(chunks)
    assert len(store) == 3


def test_bm25_recalls_keyword_chunk():
    store = BM25Store()
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount codes UK fashion"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports"),
        _make_chunk("apple::chunk_0", "Apple MacBook laptop electronics"),
    ]
    store.build(chunks)
    results = store.search("discount codes", top_k=3)
    assert len(results) > 0
    top_chunk, top_score = results[0]
    assert top_chunk.chunk_id == "asos::chunk_0"
    assert top_score > 0


def test_bm25_search_returns_top_k():
    store = BM25Store()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"keyword match item {i}") for i in range(10)]
    store.build(chunks)
    results = store.search("keyword match", top_k=3)
    assert len(results) <= 3


def test_bm25_scores_normalised():
    store = BM25Store()
    chunks = [
        _make_chunk("a::chunk_0", "ASOS discount UK"),
        _make_chunk("b::chunk_0", "Nike shoes US"),
    ]
    store.build(chunks)
    results = store.search("ASOS discount", top_k=5)
    for _, score in results:
        assert 0.0 <= score <= 1.0
    # Top result should score 1.0 (normalised maximum)
    assert results[0][1] == 1.0


def test_bm25_search_sorted_descending():
    store = BM25Store()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"offer deal discount {i}") for i in range(5)]
    store.build(chunks)
    results = store.search("offer deal", top_k=5)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_bm25_no_match_returns_empty():
    store = BM25Store()
    chunks = [_make_chunk("doc-0::chunk_0", "completely unrelated text")]
    store.build(chunks)
    results = store.search("xyzzy foobar quux", top_k=5)
    assert results == []


def test_bm25_empty_store_returns_empty():
    store = BM25Store()
    results = store.search("anything", top_k=5)
    assert results == []


def test_bm25_empty_query_returns_empty():
    store = BM25Store()
    store.build([_make_chunk("doc-0::chunk_0", "some text")])
    results = store.search("", top_k=5)
    assert results == []


def test_bm25_clear():
    store = BM25Store()
    store.build([_make_chunk("doc-0::chunk_0", "text")])
    store.clear()
    assert len(store) == 0
    assert store.search("text", top_k=5) == []


def test_bm25_build_replaces_existing():
    store = BM25Store()
    store.build([_make_chunk("old::chunk_0", "old content here")])
    # Rebuild with two docs so BM25 has discriminative signal
    store.build([
        _make_chunk("new::chunk_0", "new content unique"),
        _make_chunk("other::chunk_0", "other stuff entirely"),
    ])
    assert len(store) == 2
    results = store.search("new content unique", top_k=1)
    assert results[0][0].chunk_id == "new::chunk_0"


# ---------------------------------------------------------------------------
# BM25Store — filters
# ---------------------------------------------------------------------------

def test_bm25_filter_doc_type():
    store = BM25Store()
    chunks = [
        _make_chunk("b-0::chunk_0", "ASOS brand fashion", doc_type="brand"),
        _make_chunk("o-0::chunk_0", "ASOS offer discount", doc_type="offer"),
        _make_chunk("b-1::chunk_0", "Nike brand sports", doc_type="brand"),
    ]
    store.build(chunks)
    results = store.search("ASOS", top_k=10, filters={"doc_type": "brand"})
    assert all(c.doc_type == "brand" for c, _ in results)
    assert any(c.chunk_id == "b-0::chunk_0" for c, _ in results)


def test_bm25_filter_doc_type_offer():
    store = BM25Store()
    chunks = [
        _make_chunk("b-0::chunk_0", "brand fashion clothing", doc_type="brand"),
        _make_chunk("o-0::chunk_0", "offer deal discount promo", doc_type="offer"),
        _make_chunk("o-1::chunk_0", "offer deal discount sale", doc_type="offer"),
    ]
    store.build(chunks)
    results = store.search("offer deal discount", top_k=10, filters={"doc_type": "offer"})
    assert len(results) == 2
    assert all(c.doc_type == "offer" for c, _ in results)


def test_bm25_filter_brand_name():
    store = BM25Store()
    chunks = [
        _make_chunk("asos-0::chunk_0", "ASOS fashion clothing UK", doc_type="offer", brand_name="ASOS"),
        _make_chunk("nike-0::chunk_0", "Nike running shoes sports", doc_type="offer", brand_name="Nike"),
    ]
    store.build(chunks)
    # Query unique to ASOS chunk
    results = store.search("ASOS fashion clothing", top_k=10, filters={"brand": "ASOS"})
    assert len(results) == 1
    assert results[0][0].chunk_id == "asos-0::chunk_0"


def test_bm25_filter_no_match_returns_empty():
    store = BM25Store()
    chunks = [_make_chunk("b-0::chunk_0", "brand text", doc_type="brand")]
    store.build(chunks)
    results = store.search("brand text", top_k=5, filters={"doc_type": "offer"})
    assert results == []


# ---------------------------------------------------------------------------
# BM25Store — save and load
# ---------------------------------------------------------------------------

def test_bm25_save_creates_file(tmp_path: Path):
    store = BM25Store()
    store.build([_make_chunk("doc-0::chunk_0", "hello world")])
    store.save(tmp_path / "idx")
    assert (tmp_path / "idx" / "bm25_chunks.pkl").exists()


def test_bm25_save_and_load_roundtrip(tmp_path: Path):
    store = BM25Store()
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount UK fashion"),
        _make_chunk("nike::chunk_0", "Nike running shoes"),
    ]
    store.build(chunks)
    store.save(tmp_path / "idx")

    loaded = BM25Store.load(tmp_path / "idx")
    assert len(loaded) == 2


def test_bm25_load_search_works(tmp_path: Path):
    store = BM25Store()
    chunks = [
        _make_chunk("asos::chunk_0", "ASOS discount UK fashion clothing"),
        _make_chunk("nike::chunk_0", "Nike running shoes sports gear"),
    ]
    store.build(chunks)
    store.save(tmp_path / "idx")

    loaded = BM25Store.load(tmp_path / "idx")
    results = loaded.search("ASOS discount fashion", top_k=2)
    assert len(results) > 0
    assert results[0][0].chunk_id == "asos::chunk_0"


def test_bm25_load_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        BM25Store.load(tmp_path / "nonexistent")
