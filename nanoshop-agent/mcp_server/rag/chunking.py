"""Split RAGDocuments into fixed-size text chunks."""
from __future__ import annotations

from mcp_server.rag.schemas import RAGChunk, RAGDocument

_DEFAULT_MAX_CHARS = 512
_DEFAULT_OVERLAP = 64

# These doc types always produce exactly one chunk — never split across boundaries.
_RECORD_TYPES: frozenset[str] = frozenset({"offer", "brand", "merchant"})


def chunk_document(
    doc: RAGDocument,
    max_chars: int = _DEFAULT_MAX_CHARS,
    overlap: int = 0,
) -> list[RAGChunk]:
    """Split a document into chunks.

    Structured record types (offer, brand, merchant) always produce exactly
    1 chunk regardless of text length. For other doc types, splits with
    step = max_chars - overlap; raises ValueError if overlap >= max_chars.
    """
    if doc.doc_type in _RECORD_TYPES:
        return [RAGChunk(
            chunk_id=f"{doc.doc_id}::chunk_0",
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            text=doc.text,
            chunk_index=0,
            metadata=doc.metadata,
        )]

    if overlap >= max_chars:
        raise ValueError(
            f"overlap ({overlap}) must be less than max_chars ({max_chars})"
        )

    text = doc.text
    step = max_chars - overlap
    chunks: list[RAGChunk] = []
    for i, start in enumerate(range(0, len(text), step)):
        chunks.append(RAGChunk.model_construct(
            chunk_id=f"{doc.doc_id}::chunk_{i}",
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            text=text[start:start + max_chars],
            chunk_index=i,
            metadata=doc.metadata,
        ))
    return chunks


def chunk_documents(
    docs: list[RAGDocument],
    chunk_size: int = _DEFAULT_MAX_CHARS,
    overlap: int = 0,
) -> list[RAGChunk]:
    """Chunk all documents."""
    result: list[RAGChunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, max_chars=chunk_size, overlap=overlap))
    return result
