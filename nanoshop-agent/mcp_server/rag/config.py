"""RAG module configuration.

Environment variables:
  KINDRED_DATASET_PATH  — path to the Kindred ecommerce dataset
  RAG_INDEX_DIR         — directory for persisted FAISS / BM25 indexes
  RAG_EMBEDDING_MODEL   — sentence-transformers model name
  RAG_TOP_K             — default number of results to return
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_DEFAULT_DATASET_PATH = "/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset"
_DEFAULT_INDEX_DIR = str(Path.home() / ".nanoshop" / "rag_index")
_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@dataclass
class RAGConfig:
    # --- data source ---
    dataset_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("KINDRED_DATASET_PATH", _DEFAULT_DATASET_PATH)
        )
    )

    # --- index persistence ---
    index_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("RAG_INDEX_DIR", _DEFAULT_INDEX_DIR)
        )
    )

    # --- embedding ---
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "RAG_EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL
        )
    )

    # --- retrieval ---
    top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_TOP_K", "10"))
    )
    chunk_size: int = 512
    overlap: int = 0

    # --- store backend: "bm25" | "faiss" | "memory" | "milvus" ---
    store_type: Literal["bm25", "faiss", "memory", "milvus"] = "bm25"

    # --- loading limits (None = no limit) ---
    max_docs: int | None = None

    # --- convenience paths ---
    @property
    def brands_jsonl(self) -> Path:
        return self.dataset_path / "data" / "jsonl" / "brands.jsonl"

    @property
    def offers_csv(self) -> Path:
        return self.dataset_path / "data" / "csv" / "offers.csv"

    @property
    def bm25_index_path(self) -> Path:
        return self.index_dir / "bm25.pkl"

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "faiss.index"

    @property
    def faiss_chunks_path(self) -> Path:
        return self.index_dir / "faiss_chunks.pkl"
