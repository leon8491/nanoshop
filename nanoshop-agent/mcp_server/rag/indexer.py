"""Build and rebuild the vector store index from the Kindred dataset."""
from __future__ import annotations

from mcp_server.rag.chunking import chunk_documents
from mcp_server.rag.config import RAGConfig
from mcp_server.rag.loaders import load_dataset
from mcp_server.rag.vector_store import VectorStore


class Indexer:
    def __init__(self, store: VectorStore, config: RAGConfig) -> None:
        self._store = store
        self._config = config

    def build(self) -> int:
        """Load data, chunk it, and add to the store. Returns chunk count."""
        docs = load_dataset(
            self._config.dataset_path,
            limit_brands=self._config.max_docs,
            limit_offers=self._config.max_docs,
        )
        chunks = chunk_documents(docs, self._config.chunk_size, self._config.overlap)
        self._store.add(chunks)
        return len(chunks)

    def rebuild(self) -> int:
        """Clear the store and rebuild from scratch."""
        self._store.clear()
        return self.build()
