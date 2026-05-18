"""RAG evaluation package for the nanoshop-agent ecommerce RAG system."""
from __future__ import annotations

from mcp_server.rag_eval.schemas import (
    AggregateMetrics,
    EvalCase,
    EvalDataset,
    EvalEvidenceItem,
    EvalPrediction,
    EvalQuery,
    EvalRun,
    EvidenceItem,
    ExpectedFields,
    QueryMetrics,
    QueryResult,
    RetrievedChunk,
    RetrievedItem,
    load_jsonl,
    write_jsonl,
)

__all__ = [
    # original
    "EvalQuery",
    "EvalDataset",
    "RetrievedChunk",
    "EvidenceItem",
    "QueryResult",
    "EvalRun",
    "QueryMetrics",
    "AggregateMetrics",
    # new
    "ExpectedFields",
    "EvalCase",
    "RetrievedItem",
    "EvalEvidenceItem",
    "EvalPrediction",
    "load_jsonl",
    "write_jsonl",
]
