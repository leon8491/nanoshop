"""Split RAGDocuments into fixed-size text chunks."""
from __future__ import annotations

from mcp_server.rag.schemas import RAGChunk, RAGDocument

_DEFAULT_MAX_CHARS = 512


def chunk_document(doc: RAGDocument, max_chars: int = _DEFAULT_MAX_CHARS) -> list[RAGChunk]:
    """Split a document into chunks. One chunk unless text exceeds max_chars."""
    text = doc.text
    if len(text) <= max_chars:
        return [RAGChunk(
            chunk_id=f"{doc.doc_id}::chunk_0",
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            text=text,
            chunk_index=0,
            metadata=doc.metadata,
        )]

    chunks: list[RAGChunk] = []
    for i, start in enumerate(range(0, len(text), max_chars)):
        chunks.append(RAGChunk(
            chunk_id=f"{doc.doc_id}::chunk_{i}",
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            text=text[start:start + max_chars],
            chunk_index=i,
            metadata=doc.metadata,
        ))
    return chunks


def chunk_documents(docs: list[RAGDocument], chunk_size: int = _DEFAULT_MAX_CHARS) -> list[RAGChunk]:
    """Chunk all documents."""
    result: list[RAGChunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, max_chars=chunk_size))
    return result
