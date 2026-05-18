"""Data schemas for the RAG evaluation package.

All types are plain dataclasses — no Pydantic dependency.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Dataset (original — unchanged)
# ---------------------------------------------------------------------------

@dataclass
class EvalQuery:
    """A single labelled evaluation query."""

    query_id: str
    query: str
    expected_doc_type: str          # "brand" | "offer" | "all"
    relevant_doc_ids: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "expected_doc_type": self.expected_doc_type,
            "relevant_doc_ids": self.relevant_doc_ids,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalQuery":
        return cls(
            query_id=d["query_id"],
            query=d["query"],
            expected_doc_type=d["expected_doc_type"],
            relevant_doc_ids=d.get("relevant_doc_ids", []),
            note=d.get("note", ""),
        )


@dataclass
class EvalDataset:
    """A collection of labelled evaluation queries."""

    name: str
    queries: list[EvalQuery] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.queries)


# ---------------------------------------------------------------------------
# Run results (original — unchanged)
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """One chunk returned by the RAG system for a query."""

    chunk_id: str
    doc_id: str
    doc_type: str
    text: str
    score: float
    rank: int                       # 1-based
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceItem:
    """One evidence item returned by the RAG system."""

    text: str
    source: str
    field: str | None
    score: float


@dataclass
class QueryResult:
    """The RAG system's response to a single EvalQuery."""

    query_id: str
    query: str
    expected_doc_type: str
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def top_doc_type(self) -> str | None:
        """doc_type of the highest-ranked chunk, or None if empty."""
        return self.retrieved[0].doc_type if self.retrieved else None


@dataclass
class EvalRun:
    """All query results for one evaluation run."""

    run_id: str
    dataset_name: str
    results: list[QueryResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.results)


# ---------------------------------------------------------------------------
# Metrics (original — unchanged)
# ---------------------------------------------------------------------------

@dataclass
class QueryMetrics:
    """Per-query metric values."""

    query_id: str
    query: str
    expected_doc_type: str
    top1_correct: bool              # top-1 doc_type matches expected
    top3_correct: bool              # any of top-3 doc_types matches expected
    doc_type_precision_at_k: float  # fraction of top-k with correct doc_type
    reciprocal_rank: float          # 1/rank of first correct-type result (0 if none)
    avg_score: float                # mean retrieval score across top-k
    evidence_count: int             # number of evidence items returned
    latency_ms: float
    error: str | None = None


@dataclass
class AggregateMetrics:
    """Aggregate metrics across all queries in a run."""

    run_id: str
    dataset_name: str
    n_queries: int
    n_errors: int

    # doc_type accuracy
    top1_accuracy: float            # fraction where top-1 doc_type is correct
    top3_accuracy: float            # fraction where any top-3 doc_type is correct
    mean_doc_type_precision_at_k: float

    # ranking quality
    mean_reciprocal_rank: float     # MRR over correct-type results

    # score distribution
    mean_avg_score: float
    mean_evidence_count: float

    # latency
    mean_latency_ms: float
    p95_latency_ms: float

    # per-query breakdown
    per_query: list[QueryMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "dataset_name": self.dataset_name,
            "n_queries": self.n_queries,
            "n_errors": self.n_errors,
            "top1_accuracy": self.top1_accuracy,
            "top3_accuracy": self.top3_accuracy,
            "mean_doc_type_precision_at_k": self.mean_doc_type_precision_at_k,
            "mean_reciprocal_rank": self.mean_reciprocal_rank,
            "mean_avg_score": self.mean_avg_score,
            "mean_evidence_count": self.mean_evidence_count,
            "mean_latency_ms": self.mean_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
        }


# ---------------------------------------------------------------------------
# Eval case schemas (new)
# ---------------------------------------------------------------------------

@dataclass
class ExpectedFields:
    """Field-level ground truth for a single eval case."""

    brand_name: str | None = None
    country_code: str | None = None
    summary: str | None = None
    domain: str | None = None
    redeem_url: str | None = None
    logo: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "brand_name": self.brand_name,
            "country_code": self.country_code,
            "summary": self.summary,
            "domain": self.domain,
            "redeem_url": self.redeem_url,
            "logo": self.logo,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExpectedFields":
        return cls(
            brand_name=d.get("brand_name"),
            country_code=d.get("country_code"),
            summary=d.get("summary"),
            domain=d.get("domain"),
            redeem_url=d.get("redeem_url"),
            logo=d.get("logo"),
        )


@dataclass
class EvalCase:
    """A single labelled evaluation case with gold answers and field expectations."""

    eval_id: str
    query: str
    task_type: str                          # e.g. "offer_lookup", "brand_lookup"
    gold_offer_ids: list[str] = field(default_factory=list)
    gold_brand_ids: list[str] = field(default_factory=list)
    expected_doc_type: str | None = None    # "brand" | "offer" | None
    expected_fields: ExpectedFields = field(default_factory=ExpectedFields)
    filters: dict[str, str] = field(default_factory=dict)
    reference_answer: str | None = None
    source: str | None = None
    difficulty: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "query": self.query,
            "task_type": self.task_type,
            "gold_offer_ids": self.gold_offer_ids,
            "gold_brand_ids": self.gold_brand_ids,
            "expected_doc_type": self.expected_doc_type,
            "expected_fields": self.expected_fields.to_dict(),
            "filters": self.filters,
            "reference_answer": self.reference_answer,
            "source": self.source,
            "difficulty": self.difficulty,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalCase":
        raw_ef = d.get("expected_fields") or {}
        return cls(
            eval_id=d["eval_id"],
            query=d["query"],
            task_type=d["task_type"],
            gold_offer_ids=d.get("gold_offer_ids") or [],
            gold_brand_ids=d.get("gold_brand_ids") or [],
            expected_doc_type=d.get("expected_doc_type"),
            expected_fields=ExpectedFields.from_dict(raw_ef),
            filters=d.get("filters") or {},
            reference_answer=d.get("reference_answer"),
            source=d.get("source"),
            difficulty=d.get("difficulty"),
        )


# ---------------------------------------------------------------------------
# Prediction schemas (new)
# ---------------------------------------------------------------------------

@dataclass
class RetrievedItem:
    """One chunk returned by the RAG system, with all fields optional for partial results."""

    rank: int
    doc_id: str | None = None
    chunk_id: str | None = None
    doc_type: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "doc_type": self.doc_type,
            "score": self.score,
            "metadata": self.metadata,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RetrievedItem":
        return cls(
            rank=d["rank"],
            doc_id=d.get("doc_id"),
            chunk_id=d.get("chunk_id"),
            doc_type=d.get("doc_type"),
            score=d.get("score"),
            metadata=d.get("metadata") or {},
            text=d.get("text"),
        )


@dataclass
class EvalEvidenceItem:
    """Structured evidence extracted from a retrieved chunk, keyed by business fields."""

    source: str | None = None
    doc_type: str | None = None
    doc_id: str | None = None
    brand_id: str | None = None
    offer_id: str | None = None
    brand_name: str | None = None
    country_code: str | None = None
    summary: str | None = None
    redeem_url: str | None = None
    domains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "doc_type": self.doc_type,
            "doc_id": self.doc_id,
            "brand_id": self.brand_id,
            "offer_id": self.offer_id,
            "brand_name": self.brand_name,
            "country_code": self.country_code,
            "summary": self.summary,
            "redeem_url": self.redeem_url,
            "domains": self.domains,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalEvidenceItem":
        return cls(
            source=d.get("source"),
            doc_type=d.get("doc_type"),
            doc_id=d.get("doc_id"),
            brand_id=d.get("brand_id"),
            offer_id=d.get("offer_id"),
            brand_name=d.get("brand_name"),
            country_code=d.get("country_code"),
            summary=d.get("summary"),
            redeem_url=d.get("redeem_url"),
            domains=d.get("domains") or [],
        )


@dataclass
class EvalPrediction:
    """The RAG system's full response to a single EvalCase."""

    eval_id: str
    query: str
    task_type: str
    experiment_name: str
    top_k: int
    retrieved_items: list[RetrievedItem] = field(default_factory=list)
    evidence_items: list[EvalEvidenceItem] = field(default_factory=list)
    latency_ms: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "query": self.query,
            "task_type": self.task_type,
            "experiment_name": self.experiment_name,
            "top_k": self.top_k,
            "retrieved_items": [r.to_dict() for r in self.retrieved_items],
            "evidence_items": [e.to_dict() for e in self.evidence_items],
            "latency_ms": self.latency_ms,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalPrediction":
        return cls(
            eval_id=d["eval_id"],
            query=d["query"],
            task_type=d["task_type"],
            experiment_name=d["experiment_name"],
            top_k=d["top_k"],
            retrieved_items=[RetrievedItem.from_dict(r) for r in d.get("retrieved_items") or []],
            evidence_items=[EvalEvidenceItem.from_dict(e) for e in d.get("evidence_items") or []],
            latency_ms=d.get("latency_ms"),
            error=d.get("error"),
        )


# ---------------------------------------------------------------------------
# JSONL I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load a JSONL file and return a list of dicts (one per non-blank line)."""
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON — {exc}") from exc
    return records


def write_jsonl(path: Path | str, records: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a JSONL file, one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
