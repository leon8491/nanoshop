"""Pydantic models for the RAG pipeline."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RAGDocument(BaseModel):
    """A single source record loaded from brands or offers data."""

    doc_id: str
    doc_type: Literal["brand", "offer"]
    title: str
    text: str               # flattened searchable text
    metadata: dict[str, Any]


class RAGChunk(BaseModel):
    """A text chunk derived from a RAGDocument."""

    chunk_id: str           # f"{doc_id}_{chunk_index}"
    doc_id: str
    doc_type: Literal["brand", "offer"]
    text: str
    chunk_index: int
    metadata: dict[str, Any]


class RAGEvidence(BaseModel):
    """A single piece of evidence supporting a recommendation."""

    text: str
    source: str             # dot-path to the data field, e.g. "product.specs.usb_c"
    field: str | None = None
    score: float = 0.0


class RAGSearchRequest(BaseModel):
    """Input to the RAG search pipeline."""

    query: str
    top_k: int = Field(default=10, ge=1)
    doc_type: Literal["brand", "offer", "all"] = "all"
    filters: dict[str, Any] = Field(default_factory=dict)


class RAGSearchResponse(BaseModel):
    """Output from the RAG search pipeline."""

    query: str
    results: list[RAGSearchResult]
    total: int
    store_type: str = ""
    evidence: list[RAGEvidence] = Field(default_factory=list)


class RAGSearchResult(BaseModel):
    """A single retrieval result with relevance score."""

    chunk: RAGChunk
    score: float
    source_doc: RAGDocument | None = None


# Resolve forward reference
RAGSearchResponse.model_rebuild()
