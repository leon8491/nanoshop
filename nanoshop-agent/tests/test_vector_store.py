"""Tests for LocalVectorStore and embedding providers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mcp_server.rag.embeddings import SimpleHashEmbeddingProvider, SentenceTransformerEmbeddingProvider, BaseEmbeddingProvider
from mcp_server.rag.vector_store import LocalVectorStore, MilvusVectorStore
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


def _rand_vecs(n: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((n, dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


# ---------------------------------------------------------------------------
# SimpleHashEmbeddingProvider
# ---------------------------------------------------------------------------

def test_simple_hash_embed_texts_shape():
    provider = SimpleHashEmbeddingProvider(dim=16)
    vecs = provider.embed_texts(["hello", "world", "foo"])
    assert vecs.shape == (3, 16)


def test_simple_hash_embed_query_shape():
    provider = SimpleHashEmbeddingProvider(dim=16)
    vec = provider.embed_query("hello")
    assert vec.shape == (16,)


def test_simple_hash_is_normalised():
    provider = SimpleHashEmbeddingProvider(dim=32)
    vecs = provider.embed_texts(["a", "b", "c"])
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_simple_hash_deterministic():
    provider = SimpleHashEmbeddingProvider(dim=32)
    v1 = provider.embed_query("same text")
    v2 = provider.embed_query("same text")
    np.testing.assert_array_equal(v1, v2)


def test_simple_hash_different_texts_differ():
    provider = SimpleHashEmbeddingProvider(dim=32)
    v1 = provider.embed_query("apple")
    v2 = provider.embed_query("banana")
    assert not np.allclose(v1, v2)


def test_simple_hash_dim_property():
    provider = SimpleHashEmbeddingProvider(dim=64)
    assert provider.dim == 64


def test_base_provider_interface():
    provider = SimpleHashEmbeddingProvider()
    assert isinstance(provider, BaseEmbeddingProvider)


# ---------------------------------------------------------------------------
# LocalVectorStore — add and search
# ---------------------------------------------------------------------------

def test_local_store_add_and_len():
    store = LocalVectorStore()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text {i}") for i in range(5)]
    vecs = _rand_vecs(5)
    store.add_chunks(chunks, vecs)
    assert len(store) == 5


def test_local_store_similarity_search_returns_top_k():
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text about topic {i}") for i in range(10)]
    vecs = provider.embed_texts([c.text for c in chunks])

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)

    q = provider.embed_query("text about topic 3")
    results = store.similarity_search(q, top_k=3)
    assert len(results) == 3
    # each result is (RAGChunk, float)
    for chunk, score in results:
        assert isinstance(chunk, RAGChunk)
        assert isinstance(score, float)


def test_local_store_similarity_search_sorted_descending():
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item {i}") for i in range(8)]
    vecs = provider.embed_texts([c.text for c in chunks])

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)

    q = provider.embed_query("item 2")
    results = store.similarity_search(q, top_k=5)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_local_store_similarity_search_empty_store():
    store = LocalVectorStore()
    q = np.zeros(32, dtype=np.float32)
    results = store.similarity_search(q, top_k=5)
    assert results == []


def test_local_store_add_chunks_length_mismatch_raises():
    store = LocalVectorStore()
    chunks = [_make_chunk("doc-0::chunk_0", "text")]
    vecs = _rand_vecs(3)
    with pytest.raises(ValueError):
        store.add_chunks(chunks, vecs)


# ---------------------------------------------------------------------------
# LocalVectorStore — filters
# ---------------------------------------------------------------------------

def test_filter_by_doc_type():
    store = LocalVectorStore()
    brand_chunks = [_make_chunk(f"b-{i}::chunk_0", f"brand {i}", doc_type="brand") for i in range(3)]
    offer_chunks = [_make_chunk(f"o-{i}::chunk_0", f"offer {i}", doc_type="offer") for i in range(3)]
    all_chunks = brand_chunks + offer_chunks
    vecs = _rand_vecs(6)
    store.add_chunks(all_chunks, vecs)

    q = _rand_vecs(1)[0]
    results = store.similarity_search(q, top_k=10, filters={"doc_type": "brand"})
    assert all(c.doc_type == "brand" for c, _ in results)
    assert len(results) == 3


def test_filter_by_doc_type_offer():
    store = LocalVectorStore()
    brand_chunks = [_make_chunk(f"b-{i}::chunk_0", f"brand {i}", doc_type="brand") for i in range(4)]
    offer_chunks = [_make_chunk(f"o-{i}::chunk_0", f"offer {i}", doc_type="offer") for i in range(2)]
    vecs = _rand_vecs(6)
    store.add_chunks(brand_chunks + offer_chunks, vecs)

    q = _rand_vecs(1)[0]
    results = store.similarity_search(q, top_k=10, filters={"doc_type": "offer"})
    assert len(results) == 2
    assert all(c.doc_type == "offer" for c, _ in results)


def test_filter_by_brand_name():
    store = LocalVectorStore()
    chunks = [
        _make_chunk("asos-0::chunk_0", "ASOS deal", doc_type="offer", brand_name="ASOS"),
        _make_chunk("nike-0::chunk_0", "Nike deal", doc_type="offer", brand_name="Nike"),
        _make_chunk("asos-1::chunk_0", "ASOS sale", doc_type="offer", brand_name="ASOS"),
    ]
    vecs = _rand_vecs(3)
    store.add_chunks(chunks, vecs)

    q = _rand_vecs(1)[0]
    results = store.similarity_search(q, top_k=10, filters={"brand": "ASOS"})
    assert len(results) == 2
    assert all(c.metadata["brand_name"] == "ASOS" for c, _ in results)


def test_filter_by_category():
    store = LocalVectorStore()
    chunks = [
        _make_chunk("doc-0::chunk_0", "electronics item", category="electronics"),
        _make_chunk("doc-1::chunk_0", "fashion item", category="fashion"),
        _make_chunk("doc-2::chunk_0", "more electronics", category="electronics"),
    ]
    vecs = _rand_vecs(3)
    store.add_chunks(chunks, vecs)

    q = _rand_vecs(1)[0]
    results = store.similarity_search(q, top_k=10, filters={"category": "electronics"})
    assert len(results) == 2


def test_filter_no_match_returns_empty():
    store = LocalVectorStore()
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text {i}", doc_type="brand") for i in range(3)]
    vecs = _rand_vecs(3)
    store.add_chunks(chunks, vecs)

    q = _rand_vecs(1)[0]
    results = store.similarity_search(q, top_k=5, filters={"doc_type": "offer"})
    assert results == []


# ---------------------------------------------------------------------------
# LocalVectorStore — save and load
# ---------------------------------------------------------------------------

def test_local_store_save_and_load(tmp_path: Path):
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"text {i}") for i in range(4)]
    vecs = provider.embed_texts([c.text for c in chunks])

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)
    store.save(tmp_path / "index")

    loaded = LocalVectorStore.load(tmp_path / "index")
    assert len(loaded) == 4
    assert loaded._embeddings is not None
    assert loaded._embeddings.shape == (4, 32)


def test_local_store_save_creates_files(tmp_path: Path):
    store = LocalVectorStore()
    chunks = [_make_chunk("doc-0::chunk_0", "hello")]
    vecs = _rand_vecs(1)
    store.add_chunks(chunks, vecs)
    store.save(tmp_path / "idx")

    assert (tmp_path / "idx" / "index.json").exists()
    assert (tmp_path / "idx" / "embeddings.npy").exists()


def test_local_store_load_preserves_chunks(tmp_path: Path):
    chunks = [
        _make_chunk("b-001::chunk_0", "ASOS brand", doc_type="brand", brand_name="ASOS"),
        _make_chunk("o-001::chunk_0", "ASOS offer", doc_type="offer", brand_name="ASOS"),
    ]
    vecs = _rand_vecs(2)

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)
    store.save(tmp_path / "idx")

    loaded = LocalVectorStore.load(tmp_path / "idx")
    ids = {c.chunk_id for c in loaded._chunks}
    assert "b-001::chunk_0" in ids
    assert "o-001::chunk_0" in ids


def test_local_store_load_search_works(tmp_path: Path):
    provider = SimpleHashEmbeddingProvider(dim=32)
    chunks = [_make_chunk(f"doc-{i}::chunk_0", f"item {i}") for i in range(5)]
    vecs = provider.embed_texts([c.text for c in chunks])

    store = LocalVectorStore()
    store.add_chunks(chunks, vecs)
    store.save(tmp_path / "idx")

    loaded = LocalVectorStore.load(tmp_path / "idx")
    q = provider.embed_query("item 2")
    results = loaded.similarity_search(q, top_k=3)
    assert len(results) == 3


def test_local_store_load_missing_index_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        LocalVectorStore.load(tmp_path / "nonexistent")


def test_local_store_clear():
    store = LocalVectorStore()
    chunks = [_make_chunk("doc-0::chunk_0", "text")]
    store.add_chunks(chunks, _rand_vecs(1))
    store.clear()
    assert len(store) == 0
    assert store._embeddings is None


# ---------------------------------------------------------------------------
# MilvusVectorStore stub
# ---------------------------------------------------------------------------

def test_milvus_stub_raises():
    store = MilvusVectorStore()
    with pytest.raises(NotImplementedError):
        store.add_chunks([], np.array([]))
    with pytest.raises(NotImplementedError):
        store.similarity_search(np.zeros(32))
