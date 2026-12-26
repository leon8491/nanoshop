"""RAG module configuration.

Environment variables:
  KINDRED_DATASET_PATH   — path to the Kindred ecommerce dataset
  RAG_INDEX_DIR          — directory for persisted FAISS / BM25 indexes
  RAG_EMBEDDING_MODEL    — sentence-transformers model name
  RAG_TOP_K              — default number of results to return
  RAG_DENSE_BACKEND      — dense store backend: numpy | faiss_flat | faiss_ivf
  RAG_FAISS_NLIST        — IVF number of Voronoi cells (default 4096)
  RAG_FAISS_NPROBE       — IVF cells to probe at query time (default 16)
  RAG_FAISS_TRAIN_SIZE   — max vectors used for IVF training (default 100000)
  RAG_FAISS_OVERSAMPLE   — candidate multiplier when filters are active (default 5)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[4] / "kindred-ecommerce-merchant-deals-dataset"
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

    # --- dense vector store backend ---
    dense_backend: Literal["numpy", "faiss_flat", "faiss_ivf"] = field(
        default_factory=lambda: os.getenv("RAG_DENSE_BACKEND", "numpy")
    )

    # --- FAISS tuning ---
    faiss_nlist: int = field(
        default_factory=lambda: int(os.getenv("RAG_FAISS_NLIST", "4096"))
    )
    faiss_nprobe: int = field(
        default_factory=lambda: int(os.getenv("RAG_FAISS_NPROBE", "16"))
    )
    faiss_train_size: int | None = field(
        default_factory=lambda: (
            int(os.getenv("RAG_FAISS_TRAIN_SIZE"))
            if os.getenv("RAG_FAISS_TRAIN_SIZE")
            else 100_000
        )
    )
    faiss_oversample: int = field(
        default_factory=lambda: int(os.getenv("RAG_FAISS_OVERSAMPLE", "5"))
    )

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

    @property
    def faiss_meta_path(self) -> Path:
        return self.index_dir / "faiss_meta.json"
