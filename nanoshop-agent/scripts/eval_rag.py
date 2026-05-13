#!/usr/bin/env python3
"""Lightweight RAG eval script.

Reads eval/rag_queries.jsonl, runs each query through RAGService, and reports:
  - top1_doc_type_match  : top-1 result has the expected doc_type
  - topk_doc_type_match  : at least one result in top-k has the expected doc_type

Usage:
    python scripts/eval_rag.py
    python scripts/eval_rag.py --index-dir /tmp/rag_smoke_test --top-k 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

_DEFAULT_INDEX_DIR = str(_PKG_ROOT / ".rag_index")
_DEFAULT_QUERIES = _PKG_ROOT / "eval" / "rag_queries.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate RAG retrieval quality against labelled queries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--index-dir",
        default=os.getenv("RAG_INDEX_DIR", _DEFAULT_INDEX_DIR),
        help="Path to the RAG index directory.",
    )
    p.add_argument(
        "--queries",
        default=str(_DEFAULT_QUERIES),
        help="Path to JSONL file with eval queries.",
    )
    p.add_argument("--top-k", type=int, default=5, help="Results per query.")
    p.add_argument("--verbose", action="store_true", help="Print per-query results.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)
    queries_path = Path(args.queries)

    if not index_dir.exists():
        print(f"ERROR: RAG index not found at {index_dir}")
        print("       Run scripts/build_rag_index.py first, or set RAG_INDEX_DIR.")
        sys.exit(1)

    if not queries_path.exists():
        print(f"ERROR: Queries file not found: {queries_path}")
        sys.exit(1)

    # Load queries
    queries = []
    with queries_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    print(f"Loaded {len(queries)} eval queries from {queries_path.name}")
    print(f"Index  : {index_dir}")
    print(f"Top-k  : {args.top_k}")
    print()

    # Load service
    from mcp_server.rag.config import RAGConfig
    from mcp_server.rag.service import RAGService
    from mcp_server.rag.schemas import RAGSearchRequest

    cfg = RAGConfig(index_dir=index_dir)
    svc = RAGService.load(index_dir, config=cfg)

    # Run eval
    top1_matches = 0
    topk_matches = 0
    rows = []

    for eq in queries:
        query = eq["query"]
        expected = eq.get("expected_doc_type", "all")

        request = RAGSearchRequest(query=query, top_k=args.top_k, doc_type="all")
        response = svc.search(request)

        result_types = [r.chunk.doc_type for r in response.results]
        top1_type = result_types[0] if result_types else None

        top1_match = (expected == "all") or (top1_type == expected)
        topk_match = (expected == "all") or any(t == expected for t in result_types)

        if top1_match:
            top1_matches += 1
        if topk_match:
            topk_matches += 1

        rows.append({
            "query": query,
            "expected": expected,
            "top1_type": top1_type,
            "top1_match": top1_match,
            "topk_match": topk_match,
            "results": response.results,
        })

        if args.verbose:
            status = "✓" if top1_match else "✗"
            print(f"  {status} [{expected:6s}→{top1_type or 'none':6s}]  {query[:60]}")
            for rank, r in enumerate(response.results[:3], 1):
                meta = r.chunk.metadata
                title = meta.get("name") or meta.get("brand_name") or meta.get("summary") or r.chunk.doc_id
                print(f"      #{rank} [{r.score:.3f}] {r.chunk.doc_type:6s} {str(title)[:40]}")
            print()

    n = len(queries)
    top1_rate = top1_matches / n if n else 0.0
    topk_rate = topk_matches / n if n else 0.0

    print("=" * 52)
    print("  RAG Eval Results")
    print("=" * 52)
    print(f"  Queries evaluated    : {n}")
    print(f"  top_k                : {args.top_k}")
    print(f"  top1_doc_type_match  : {top1_matches}/{n}  ({top1_rate:.1%})")
    print(f"  topk_doc_type_match  : {topk_matches}/{n}  ({topk_rate:.1%})")
    print("=" * 52)

    # Per-query summary table
    if not args.verbose:
        print()
        print(f"  {'#':>2}  {'exp':6}  {'top1':6}  {'t1':2}  {'tk':2}  query")
        print(f"  {'-'*2}  {'-'*6}  {'-'*6}  {'-'*2}  {'-'*2}  {'-'*40}")
        for i, row in enumerate(rows, 1):
            t1 = "✓" if row["top1_match"] else "✗"
            tk = "✓" if row["topk_match"] else "✗"
            print(
                f"  {i:2d}  {row['expected']:6}  {row['top1_type'] or 'none':6}  "
                f"{t1:2}  {tk:2}  {row['query'][:45]}"
            )


if __name__ == "__main__":
    main()
