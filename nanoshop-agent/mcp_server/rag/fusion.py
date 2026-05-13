"""Reciprocal Rank Fusion for merging results from multiple retrievers.

RRF formula: score(d) = Σ 1 / (k + rank(d))
where k=60 is the standard constant that dampens high-rank outliers.
"""
from __future__ import annotations

from mcp_server.rag.schemas import RAGSearchResult

_DEFAULT_K = 60


def reciprocal_rank_fusion(
    result_lists: list[list[RAGSearchResult]],
    top_k: int = 10,
    k: int = _DEFAULT_K,
) -> list[RAGSearchResult]:
    """Merge multiple ranked result lists into one via RRF.

    A chunk that appears in multiple lists accumulates score from each,
    so results retrieved by several methods rank higher than single-source hits.

    Args:
        result_lists: Each inner list is a ranked list from one retriever.
        top_k:        Number of results to return.
        k:            RRF smoothing constant (default 60).

    Returns:
        Merged list sorted by fused score descending.
    """
    scores: dict[str, float] = {}
    best: dict[str, RAGSearchResult] = {}

    for results in result_lists:
        for rank, result in enumerate(results, 1):
            cid = result.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best or result.score > best[cid].score:
                best[cid] = result

    merged = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        RAGSearchResult(
            chunk=best[cid].chunk,
            score=round(scores[cid], 6),
            source_doc=best[cid].source_doc,
        )
        for cid in merged
    ]
