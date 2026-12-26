#!/usr/bin/env python3
"""Build and persist the RAG index from the Kindred ecommerce dataset.

Usage:
    python scripts/build_rag_index.py [options]

    python scripts/build_rag_index.py \\
        --dataset-path /data/kindred \\
        --index-dir .rag_index \\
        --embedding-model all-MiniLM-L6-v2 \\
        --max-chars 512 \\
        --max-docs 5000
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Allow running from repo root or from nanoshop-agent/
_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_rag_index")

_DEFAULT_DATASET_PATH = os.getenv(
    "KINDRED_DATASET_PATH",
    str(_PKG_ROOT.parent.parent / "kindred-ecommerce-merchant-deals-dataset"),
)
_DEFAULT_INDEX_DIR = os.getenv("RAG_INDEX_DIR", str(_PKG_ROOT / ".rag_index"))
_DEFAULT_EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
_DEFAULT_MAX_CHARS = 512
_DEFAULT_OVERLAP = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build the nanoshop-agent RAG index from the Kindred dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset-path",
        default=_DEFAULT_DATASET_PATH,
        help="Root directory of the Kindred dataset (or set KINDRED_DATASET_PATH).",
    )
    p.add_argument(
        "--index-dir",
        default=_DEFAULT_INDEX_DIR,
        help="Directory where the index files will be written.",
    )
    p.add_argument(
        "--embedding-model",
        default=_DEFAULT_EMBEDDING_MODEL,
        help="sentence-transformers model name for dense embeddings.",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=_DEFAULT_MAX_CHARS,
        help="Maximum characters per chunk before splitting.",
    )
    p.add_argument(
        "--overlap",
        type=int,
        default=_DEFAULT_OVERLAP,
        help="Character overlap between consecutive chunks (reserved, not yet used).",
    )
    p.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Limit brands and offers loaded (useful for quick smoke tests).",
    )
    p.add_argument(
        "--load-embeddings",
        default=None,
        metavar="NPY_PATH",
        help="Skip embedding encoding and load pre-computed embeddings from this .npy file.",
    )
    p.add_argument(
        "--dense-backend",
        default=os.getenv("RAG_DENSE_BACKEND", "numpy"),
        choices=["numpy", "faiss_flat", "faiss_ivf"],
        help="Dense vector store backend (numpy, faiss_flat, faiss_ivf).",
    )
    return p.parse_args()


def _load_embedding_provider(model_name: str):
    """Load SentenceTransformerEmbeddingProvider, exit with a clear message on failure."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401 — verify importable
    except ImportError:
        logger.error(
            "sentence-transformers is not installed.\n"
            "  Install it with:  pip install sentence-transformers\n"
            "  Or activate the correct conda environment."
        )
        sys.exit(1)

    try:
        from mcp_server.rag.embeddings import SentenceTransformerEmbeddingProvider
        provider = SentenceTransformerEmbeddingProvider(model_name)
        # Trigger model load now so failures surface early with a clear message
        _ = provider.dim
        return provider
    except Exception as exc:
        logger.error(
            "Failed to load embedding model '%s': %s\n"
            "  Check that the model name is correct and you have internet access\n"
            "  (or the model is already cached locally).",
            model_name,
            exc,
        )
        sys.exit(1)


def _embed_with_progress(provider, chunks: list, batch_size: int = 512):
    """Encode chunks in batches with a tqdm progress bar."""
    import numpy as np
    from tqdm import tqdm

    texts = [c.text for c in chunks]
    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    results = []
    for batch in tqdm(batches, desc="Encoding", unit="batch",
                      bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} batches "
                                 "[{elapsed}<{remaining}, {rate_fmt}]"):
        results.append(provider.embed_texts(batch))
    return np.vstack(results)


def _load_chunks_from_pickle(index_dir: Path) -> list | None:
    """Try to load chunks from an existing pickle in index_dir.

    Tries faiss_chunks.pkl first (smaller), then bm25_chunks.pkl.
    Returns None if neither exists.
    """
    import pickle
    for fname in ("faiss_chunks.pkl", "bm25_chunks.pkl"):
        p = index_dir / fname
        if p.exists():
            logger.info("Loading chunks from existing %s …", fname)
            t0 = time.perf_counter()
            with p.open("rb") as f:
                chunks = pickle.load(f)
            logger.info("Loaded %d chunks from %s in %.1fs", len(chunks), fname, time.perf_counter() - t0)
            return chunks
    return None


def main() -> None:
    args = parse_args()

    index_dir = Path(args.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np

    # ------------------------------------------------------------------
    # Fast path: --load-embeddings + FAISS backend + existing pickle
    # Skip dataset loading, chunking, and BM25 rebuild entirely.
    # ------------------------------------------------------------------
    faiss_backend = args.dense_backend in ("faiss_flat", "faiss_ivf")
    chunks = None

    if args.load_embeddings and faiss_backend:
        chunks = _load_chunks_from_pickle(index_dir)

    if chunks is not None:
        # Fast path: chunks loaded from pickle, skip dataset + chunking
        n_brands = sum(1 for c in chunks if c.doc_type == "brand")
        n_offers = sum(1 for c in chunks if c.doc_type == "offer")
        skip_bm25 = (index_dir / "bm25_chunks.pkl").exists()
    else:
        # Full path: load dataset and chunk
        dataset_path = Path(args.dataset_path)
        if not dataset_path.exists():
            logger.error(
                "Dataset path does not exist: %s\n"
                "  Set --dataset-path or the KINDRED_DATASET_PATH environment variable.",
                dataset_path,
            )
            sys.exit(1)

        logger.info("Dataset path : %s", dataset_path)
        logger.info("Index dir    : %s", index_dir)
        logger.info("Embedding    : %s", args.embedding_model)
        logger.info("Max chars    : %d", args.max_chars)
        if args.max_docs:
            logger.info("Max docs     : %d (brands + offers each)", args.max_docs)

        from mcp_server.rag.loaders import load_dataset

        logger.info("Loading dataset …")
        t0 = time.perf_counter()
        docs = load_dataset(
            dataset_path,
            limit_brands=args.max_docs,
            limit_offers=args.max_docs,
        )
        n_brands = sum(1 for d in docs if d.doc_type == "brand")
        n_offers = sum(1 for d in docs if d.doc_type == "offer")
        logger.info(
            "Loaded %d documents  (%d brands, %d offers)  in %.1fs",
            len(docs), n_brands, n_offers, time.perf_counter() - t0,
        )

        if not docs:
            logger.error("No documents loaded — check dataset path and file layout.")
            sys.exit(1)

        from mcp_server.rag.chunking import chunk_documents

        logger.info("Chunking (max_chars=%d, overlap=%d) …", args.max_chars, args.overlap)
        t0 = time.perf_counter()
        chunks = chunk_documents(docs, chunk_size=args.max_chars, overlap=args.overlap)
        logger.info(
            "Created %d chunks from %d documents in %.1fs",
            len(chunks), len(docs), time.perf_counter() - t0,
        )
        skip_bm25 = False

    # --- build / load embeddings ---
    if args.load_embeddings:
        emb_path = Path(args.load_embeddings)
        if not emb_path.exists():
            logger.error("Embeddings file not found: %s", emb_path)
            sys.exit(1)
        logger.info("Loading pre-computed embeddings from %s …", emb_path)
        t0 = time.perf_counter()
        embeddings = np.load(str(emb_path))
        logger.info(
            "Loaded embeddings shape %s in %.1fs", embeddings.shape, time.perf_counter() - t0,
        )
        if len(embeddings) != len(chunks):
            logger.error(
                "Embeddings count (%d) != chunks count (%d). "
                "Make sure the dataset and chunking params match the original build.",
                len(embeddings), len(chunks),
            )
            sys.exit(1)
        emb_dim = embeddings.shape[1]
    else:
        logger.info("Loading embedding model '%s' …", args.embedding_model)
        provider = _load_embedding_provider(args.embedding_model)
        logger.info("Embedding model loaded (dim=%d)", provider.dim)

        logger.info("Encoding %d chunks …", len(chunks))
        t0 = time.perf_counter()
        embeddings = _embed_with_progress(provider, chunks)
        logger.info(
            "Encoded %d chunks → shape %s in %.1fs",
            len(chunks), embeddings.shape, time.perf_counter() - t0,
        )
        emb_dim = embeddings.shape[1]

        # Persist embeddings immediately so they survive OOM kills downstream
        emb_save_path = index_dir / "embeddings.npy"
        logger.info("Saving embeddings to %s …", emb_save_path)
        t0 = time.perf_counter()
        np.save(str(emb_save_path), embeddings)
        logger.info("Embeddings saved in %.1fs", time.perf_counter() - t0)

    # --- build and save dense store ---
    if args.dense_backend == "numpy":
        import json

        logger.info("Building LocalVectorStore …")
        t0 = time.perf_counter()
        index_data = [c.model_dump() for c in chunks]
        (index_dir / "index.json").write_text(
            json.dumps(index_data, ensure_ascii=False), encoding="utf-8"
        )
        # embeddings.npy already written above — skip redundant re-save
        logger.info("LocalVectorStore saved in %.1fs", time.perf_counter() - t0)
        del embeddings
    else:
        from mcp_server.rag.vector_store import FAISSVectorStore

        logger.info("Building FAISSVectorStore (backend=%s) …", args.dense_backend)
        t0 = time.perf_counter()
        # FAISS requires C-contiguous float32; np.load with mmap_mode may not satisfy this
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        del embeddings
        dense_store = FAISSVectorStore(
            index_type=args.dense_backend,
            dim=emb_dim,
            nlist=int(os.getenv("RAG_FAISS_NLIST", "4096")),
            nprobe=int(os.getenv("RAG_FAISS_NPROBE", "16")),
            train_size=int(os.getenv("RAG_FAISS_TRAIN_SIZE", "100000")),
            oversample=int(os.getenv("RAG_FAISS_OVERSAMPLE", "5")),
        )
        dense_store.add_chunks(chunks, vecs)
        del vecs
        logger.info("Saving FAISSVectorStore …")
        dense_store.save(index_dir)
        del dense_store
        logger.info("FAISSVectorStore saved in %.1fs", time.perf_counter() - t0)

    # --- build and save BM25Store ---
    if skip_bm25:
        logger.info("Skipping BM25Store build — bm25_chunks.pkl already exists.")
    else:
        from mcp_server.rag.sparse_store import BM25Store

        logger.info("Building BM25Store …")
        t0 = time.perf_counter()
        sparse_store = BM25Store()
        sparse_store.build(chunks)
        logger.info("Saving BM25Store …")
        sparse_store.save(index_dir)
        del sparse_store
        logger.info("BM25Store saved in %.1fs", time.perf_counter() - t0)

    # --- summary ---
    print()
    print("=" * 52)
    print("  RAG index build complete")
    print("=" * 52)
    print(f"  Brand chunks    : {n_brands:,}")
    print(f"  Offer chunks    : {n_offers:,}")
    print(f"  Total chunks    : {len(chunks):,}")
    print(f"  Embedding model : {args.embedding_model}")
    print(f"  Embedding dim   : {emb_dim}")
    print(f"  Dense backend   : {args.dense_backend}")
    print(f"  Index directory : {index_dir.resolve()}")
    print("=" * 52)


if __name__ == "__main__":
    main()
