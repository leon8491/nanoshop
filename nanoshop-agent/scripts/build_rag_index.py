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
    "/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset",
)
_DEFAULT_INDEX_DIR = str(_PKG_ROOT / ".rag_index")
_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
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


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset_path)
    index_dir = Path(args.index_dir)

    # --- validate dataset path ---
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

    # --- load data ---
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

    # --- chunk ---
    from mcp_server.rag.chunking import chunk_documents

    logger.info("Chunking (max_chars=%d, overlap=%d) …", args.max_chars, args.overlap)
    t0 = time.perf_counter()
    chunks = chunk_documents(docs, chunk_size=args.max_chars, overlap=args.overlap)
    logger.info(
        "Created %d chunks from %d documents in %.1fs",
        len(chunks), len(docs), time.perf_counter() - t0,
    )

    # --- build embeddings ---
    import numpy as np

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
    else:
        # --- load embedding model ---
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

    # --- persist embeddings first, then free the array before building stores ---
    index_dir.mkdir(parents=True, exist_ok=True)
    emb_save_path = index_dir / "embeddings.npy"
    logger.info("Saving embeddings to %s …", emb_save_path)
    t0 = time.perf_counter()
    np.save(str(emb_save_path), embeddings)
    logger.info("Embeddings saved in %.1fs", time.perf_counter() - t0)
    emb_dim = embeddings.shape[1]
    del embeddings

    # --- build and save LocalVectorStore ---
    from mcp_server.rag.vector_store import LocalVectorStore

    logger.info("Building LocalVectorStore …")
    t0 = time.perf_counter()
    dense_store = LocalVectorStore()
    dense_store.add_chunks(chunks, np.load(str(emb_save_path), mmap_mode="r"))
    logger.info("Saving LocalVectorStore …")
    dense_store.save(index_dir)
    del dense_store
    logger.info("LocalVectorStore saved in %.1fs", time.perf_counter() - t0)

    # --- build and save BM25Store ---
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
    print(f"  Brand documents : {n_brands:,}")
    print(f"  Offer documents : {n_offers:,}")
    print(f"  Total chunks    : {len(chunks):,}")
    print(f"  Embedding model : {args.embedding_model}")
    print(f"  Embedding dim   : {emb_dim}")
    print(f"  Index directory : {index_dir.resolve()}")
    print("=" * 52)


if __name__ == "__main__":
    main()
