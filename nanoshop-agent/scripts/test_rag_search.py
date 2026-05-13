#!/usr/bin/env python3
"""Interactive RAG search test script.

Usage:
    python scripts/test_rag_search.py --query "ASOS discount UK"
    python scripts/test_rag_search.py --query "Nike shoes" --doc-type offer --top-k 3
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

_DEFAULT_INDEX_DIR = str(_PKG_ROOT / ".rag_index")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a single RAG search query and display results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--query", required=True, help="Search query string.")
    p.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    p.add_argument(
        "--doc-type",
        default="all",
        choices=["all", "brand", "offer"],
        help="Filter results by document type.",
    )
    p.add_argument(
        "--index-dir",
        default=os.getenv("RAG_INDEX_DIR", _DEFAULT_INDEX_DIR),
        help="Path to the RAG index directory.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)

    if not index_dir.exists():
        print(f"ERROR: RAG index not found at {index_dir}")
        print("       Run scripts/build_rag_index.py first, or set RAG_INDEX_DIR.")
        sys.exit(1)

    from mcp_server.rag.config import RAGConfig
    from mcp_server.rag.service import RAGService
    from mcp_server.rag.schemas import RAGSearchRequest

    print(f"Loading index from {index_dir} …")
    cfg = RAGConfig(index_dir=index_dir)
    svc = RAGService.load(index_dir, config=cfg)

    request = RAGSearchRequest(
        query=args.query,
        top_k=args.top_k,
        doc_type=args.doc_type,  # type: ignore[arg-type]
    )
    response = svc.search(request)

    print()
    print(f"Query    : {response.query}")
    print(f"Doc type : {args.doc_type}")
    print(f"Results  : {response.total}")
    print("-" * 72)

    for rank, result in enumerate(response.results, 1):
        chunk = result.chunk
        meta = chunk.metadata
        title = (
            meta.get("name")
            or meta.get("brand_name")
            or meta.get("summary")
            or chunk.doc_id
        )
        preview = chunk.text[:80].replace("\n", " ")
        print(
            f"  #{rank:2d}  [{result.score:.4f}]  {chunk.doc_type:6s}  "
            f"{chunk.doc_id[:24]:<24}  {str(title)[:24]:<24}"
        )
        print(f"        {preview}")

    print("-" * 72)
    if response.evidence:
        print(f"Evidence items: {len(response.evidence)}")


if __name__ == "__main__":
    main()
