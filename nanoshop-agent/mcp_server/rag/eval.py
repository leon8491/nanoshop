"""Minimal offline evaluation utilities for the RAG pipeline.

Not a full eval framework — just enough to measure retrieval quality
against a small set of labelled queries without external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalQuery:
    query: str
    relevant_doc_ids: list[str]   # ground-truth doc IDs that should appear


@dataclass
class EvalResult:
    query: str
    retrieved_ids: list[str]
    relevant_ids: list[str]

    @property
    def hits_at_k(self) -> int:
        return sum(1 for rid in self.retrieved_ids if rid in self.relevant_ids)

    @property
    def precision(self) -> float:
        if not self.retrieved_ids:
            return 0.0
        return self.hits_at_k / len(self.retrieved_ids)

    @property
    def recall(self) -> float:
        if not self.relevant_ids:
            return 0.0
        return self.hits_at_k / len(self.relevant_ids)


@dataclass
class EvalReport:
    results: list[EvalResult] = field(default_factory=list)

    @property
    def mean_precision(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.precision for r in self.results) / len(self.results)

    @property
    def mean_recall(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.recall for r in self.results) / len(self.results)

    def summary(self) -> dict:
        return {
            "num_queries": len(self.results),
            "mean_precision": round(self.mean_precision, 4),
            "mean_recall": round(self.mean_recall, 4),
        }


def evaluate(service, queries: list[EvalQuery], top_k: int = 10) -> EvalReport:
    """Run eval queries against a RAGService and return a report.

    Args:
        service: RAGService instance (already built).
        queries: List of EvalQuery with ground-truth doc IDs.
        top_k:   Number of results to retrieve per query.
    """
    report = EvalReport()
    for eq in queries:
        resp = service.search(eq.query, top_k=top_k)
        retrieved_ids = [r.chunk.doc_id for r in resp.results]
        report.results.append(EvalResult(
            query=eq.query,
            retrieved_ids=retrieved_ids,
            relevant_ids=eq.relevant_doc_ids,
        ))
    return report
