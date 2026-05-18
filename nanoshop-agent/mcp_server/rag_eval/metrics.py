"""Metric computation for RAG evaluation runs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp_server.rag_eval.schemas import (
    AggregateMetrics,
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    EvalRun,
    QueryMetrics,
    QueryResult,
    load_jsonl,
    write_jsonl,
)


def _reciprocal_rank(result: QueryResult) -> float:
    """1/rank of the first chunk whose doc_type matches expected, else 0."""
    for chunk in result.retrieved:
        if chunk.doc_type == result.expected_doc_type:
            return 1.0 / chunk.rank
    return 0.0


def _doc_type_precision_at_k(result: QueryResult) -> float:
    """Fraction of retrieved chunks with the expected doc_type."""
    if not result.retrieved:
        return 0.0
    correct = sum(1 for c in result.retrieved if c.doc_type == result.expected_doc_type)
    return correct / len(result.retrieved)


def _top1_correct(result: QueryResult) -> bool:
    if not result.retrieved:
        return False
    return result.retrieved[0].doc_type == result.expected_doc_type


def _top3_correct(result: QueryResult) -> bool:
    for chunk in result.retrieved[:3]:
        if chunk.doc_type == result.expected_doc_type:
            return True
    return False


def _avg_score(result: QueryResult) -> float:
    if not result.retrieved:
        return 0.0
    return sum(c.score for c in result.retrieved) / len(result.retrieved)


def compute_query_metrics(result: QueryResult) -> QueryMetrics:
    """Compute all per-query metrics for one QueryResult."""
    return QueryMetrics(
        query_id=result.query_id,
        query=result.query,
        expected_doc_type=result.expected_doc_type,
        top1_correct=_top1_correct(result),
        top3_correct=_top3_correct(result),
        doc_type_precision_at_k=_doc_type_precision_at_k(result),
        reciprocal_rank=_reciprocal_rank(result),
        avg_score=_avg_score(result),
        evidence_count=len(result.evidence),
        latency_ms=result.latency_ms,
        error=result.error,
    )


def _percentile(values: list[float], p: float) -> float:
    """p-th percentile of a sorted list (0 ≤ p ≤ 100)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = (p / 100) * (len(sorted_vals) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def compute_aggregate_metrics(run: EvalRun) -> AggregateMetrics:
    """Compute aggregate metrics across all queries in an EvalRun."""
    per_query = [compute_query_metrics(r) for r in run.results]

    # Separate errored queries — they contribute 0 to accuracy metrics
    valid = [m for m in per_query if m.error is None]
    n_errors = len(per_query) - len(valid)

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    top1_accuracy = _mean([float(m.top1_correct) for m in valid])
    top3_accuracy = _mean([float(m.top3_correct) for m in valid])
    mean_precision = _mean([m.doc_type_precision_at_k for m in valid])
    mrr = _mean([m.reciprocal_rank for m in valid])
    mean_score = _mean([m.avg_score for m in valid])
    mean_evidence = _mean([float(m.evidence_count) for m in valid])
    mean_latency = _mean([m.latency_ms for m in per_query])
    p95_latency = _percentile([m.latency_ms for m in per_query], 95)

    return AggregateMetrics(
        run_id=run.run_id,
        dataset_name=run.dataset_name,
        n_queries=len(per_query),
        n_errors=n_errors,
        top1_accuracy=round(top1_accuracy, 4),
        top3_accuracy=round(top3_accuracy, 4),
        mean_doc_type_precision_at_k=round(mean_precision, 4),
        mean_reciprocal_rank=round(mrr, 4),
        mean_avg_score=round(mean_score, 4),
        mean_evidence_count=round(mean_evidence, 2),
        mean_latency_ms=round(mean_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        per_query=per_query,
    )


# ===========================================================================
# New metrics layer — EvalCase + EvalPrediction
# ===========================================================================

_K_VALUES: tuple[int, ...] = (1, 3, 5, 10)


# ---------------------------------------------------------------------------
# ID normalisation and relevance matching
# ---------------------------------------------------------------------------

def _norm(s: str | None) -> str:
    return (s or "").lower().strip()


def _ids_from_item(item: "RetrievedItem | EvalEvidenceItem") -> set[str]:  # type: ignore[name-defined]
    """Extract all candidate IDs from a retrieved item or evidence item."""
    ids: set[str] = set()

    # Common fields present on both types
    for attr in ("doc_id", "chunk_id", "source", "brand_id", "offer_id"):
        raw = getattr(item, attr, None)
        if not raw:
            continue
        v = _norm(raw)
        ids.add(v)
        # "offer.o-001" → "o-001"
        if "." in v:
            ids.add(v.split(".", 1)[1])
        # "o-001::chunk_0" → "o-001"
        if "::" in v:
            ids.add(v.split("::", 1)[0])

    return ids


def _gold_ids(case: EvalCase) -> set[str]:
    return {_norm(i) for i in case.gold_offer_ids + case.gold_brand_ids if i}


def _is_relevant(item: Any, gold: set[str]) -> bool:
    return bool(_ids_from_item(item) & gold)


# ---------------------------------------------------------------------------
# Per-case retrieval metrics
# ---------------------------------------------------------------------------

def _hit_at_k(items: list[Any], gold: set[str], k: int) -> float:
    return 1.0 if any(_is_relevant(r, gold) for r in items[:k]) else 0.0


def _recall_at_k(items: list[Any], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    found = {_norm(i) for r in items[:k] for i in _ids_from_item(r)} & gold
    return len(found) / len(gold)


def _precision_at_k(items: list[Any], gold: set[str], k: int) -> float:
    top = items[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if _is_relevant(r, gold)) / len(top)


def _mrr_at_k(items: list[Any], gold: set[str], k: int) -> float:
    for rank, r in enumerate(items[:k], 1):
        if _is_relevant(r, gold):
            return 1.0 / rank
    return 0.0


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def _ndcg_at_k(items: list[Any], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    rels = [1.0 if _is_relevant(r, gold) else 0.0 for r in items[:k]]
    ideal = sorted(rels, reverse=True)
    idcg = _dcg(ideal)
    return _dcg(rels) / idcg if idcg > 0 else 0.0


def _doc_type_accuracy_at_k(
    items: list[Any], expected_doc_type: str | None, k: int
) -> float:
    if not expected_doc_type or expected_doc_type == "all":
        return 1.0
    top = items[:k]
    if not top:
        return 0.0
    return sum(
        1 for r in top if _norm(getattr(r, "doc_type", None)) == _norm(expected_doc_type)
    ) / len(top)


# ---------------------------------------------------------------------------
# Per-case evidence metrics
# ---------------------------------------------------------------------------

def _evidence_hit(evidence: list[EvalEvidenceItem], gold: set[str]) -> float:
    return 1.0 if any(_is_relevant(e, gold) for e in evidence) else 0.0


def _evidence_offer_id_match(evidence: list[EvalEvidenceItem], case: EvalCase) -> float:
    gold = {_norm(i) for i in case.gold_offer_ids if i}
    if not gold:
        return 0.0
    for e in evidence:
        if {_norm(e.offer_id), _norm(e.doc_id)} & gold:
            return 1.0
    return 0.0


def _evidence_brand_id_match(evidence: list[EvalEvidenceItem], case: EvalCase) -> float:
    gold = {_norm(i) for i in case.gold_brand_ids if i}
    if not gold:
        return 0.0
    for e in evidence:
        if {_norm(e.brand_id), _norm(e.doc_id)} & gold:
            return 1.0
    return 0.0


def _evidence_brand_name_match(evidence: list[EvalEvidenceItem], case: EvalCase) -> float:
    expected = _norm(case.expected_fields.brand_name)
    if not expected:
        return 0.0
    return 1.0 if any(_norm(e.brand_name) == expected for e in evidence) else 0.0


def _evidence_country_code_match(evidence: list[EvalEvidenceItem], case: EvalCase) -> float:
    expected = _norm(case.expected_fields.country_code)
    if not expected:
        return 0.0
    return 1.0 if any(_norm(e.country_code) == expected for e in evidence) else 0.0


def _evidence_domain_match(evidence: list[EvalEvidenceItem], case: EvalCase) -> float:
    expected = _norm(case.expected_fields.domain)
    if not expected:
        return 0.0
    for e in evidence:
        if any(_norm(d) == expected for d in e.domains):
            return 1.0
    return 0.0


def _evidence_has_summary(evidence: list[EvalEvidenceItem]) -> float:
    return 1.0 if any(e.summary for e in evidence) else 0.0


def _evidence_has_redeem_url(evidence: list[EvalEvidenceItem]) -> float:
    return 1.0 if any(e.redeem_url for e in evidence) else 0.0


# ---------------------------------------------------------------------------
# Per-case metrics dict
# ---------------------------------------------------------------------------

@dataclass
class CaseMetrics:
    eval_id: str
    query: str
    task_type: str
    error: str | None
    latency_ms: float | None
    # retrieval — one value per k
    hit: dict[int, float] = field(default_factory=dict)
    recall: dict[int, float] = field(default_factory=dict)
    precision: dict[int, float] = field(default_factory=dict)
    mrr: dict[int, float] = field(default_factory=dict)
    ndcg: dict[int, float] = field(default_factory=dict)
    doc_type_accuracy: dict[int, float] = field(default_factory=dict)
    # evidence
    evidence_hit: float = 0.0
    evidence_offer_id_match: float = 0.0
    evidence_brand_id_match: float = 0.0
    evidence_brand_name_match: float = 0.0
    evidence_country_code_match: float = 0.0
    evidence_domain_match: float = 0.0
    evidence_has_summary: float = 0.0
    evidence_has_redeem_url: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "eval_id": self.eval_id,
            "query": self.query,
            "task_type": self.task_type,
            "error": self.error,
            "latency_ms": self.latency_ms,
        }
        for k in _K_VALUES:
            d[f"hit@{k}"] = self.hit.get(k, 0.0)
            d[f"recall@{k}"] = self.recall.get(k, 0.0)
            d[f"precision@{k}"] = self.precision.get(k, 0.0)
            d[f"mrr@{k}"] = self.mrr.get(k, 0.0)
            d[f"ndcg@{k}"] = self.ndcg.get(k, 0.0)
            d[f"doc_type_accuracy@{k}"] = self.doc_type_accuracy.get(k, 0.0)
        d["evidence_hit"] = self.evidence_hit
        d["evidence_offer_id_match"] = self.evidence_offer_id_match
        d["evidence_brand_id_match"] = self.evidence_brand_id_match
        d["evidence_brand_name_match"] = self.evidence_brand_name_match
        d["evidence_country_code_match"] = self.evidence_country_code_match
        d["evidence_domain_match"] = self.evidence_domain_match
        d["evidence_has_summary"] = self.evidence_has_summary
        d["evidence_has_redeem_url"] = self.evidence_has_redeem_url
        return d


def compute_case_metrics(case: EvalCase, pred: EvalPrediction) -> CaseMetrics:
    """Compute all metrics for one (case, prediction) pair."""
    gold = _gold_ids(case)
    items = pred.retrieved_items
    evidence = pred.evidence_items

    cm = CaseMetrics(
        eval_id=case.eval_id,
        query=case.query,
        task_type=case.task_type,
        error=pred.error,
        latency_ms=pred.latency_ms,
    )

    if pred.error:
        return cm

    for k in _K_VALUES:
        cm.hit[k] = _hit_at_k(items, gold, k)
        cm.recall[k] = _recall_at_k(items, gold, k)
        cm.precision[k] = _precision_at_k(items, gold, k)
        cm.mrr[k] = _mrr_at_k(items, gold, k)
        cm.ndcg[k] = _ndcg_at_k(items, gold, k)
        cm.doc_type_accuracy[k] = _doc_type_accuracy_at_k(
            items, case.expected_doc_type, k
        )

    cm.evidence_hit = _evidence_hit(evidence, gold)
    cm.evidence_offer_id_match = _evidence_offer_id_match(evidence, case)
    cm.evidence_brand_id_match = _evidence_brand_id_match(evidence, case)
    cm.evidence_brand_name_match = _evidence_brand_name_match(evidence, case)
    cm.evidence_country_code_match = _evidence_country_code_match(evidence, case)
    cm.evidence_domain_match = _evidence_domain_match(evidence, case)
    cm.evidence_has_summary = _evidence_has_summary(evidence)
    cm.evidence_has_redeem_url = _evidence_has_redeem_url(evidence)

    return cm


# ---------------------------------------------------------------------------
# Aggregate summary
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _build_summary(
    case_metrics: list[CaseMetrics],
    group_label: str = "all",
) -> dict[str, Any]:
    """Aggregate CaseMetrics into a flat summary dict."""
    valid = [m for m in case_metrics if m.error is None]
    n_total = len(case_metrics)
    n_errors = n_total - len(valid)

    summary: dict[str, Any] = {
        "group": group_label,
        "n_cases": n_total,
        "n_errors": n_errors,
        "error_rate": round(n_errors / n_total, 4) if n_total else 0.0,
    }

    # Retrieval metrics per k
    for k in _K_VALUES:
        for metric, attr in (
            ("hit", "hit"),
            ("recall", "recall"),
            ("precision", "precision"),
            ("mrr", "mrr"),
            ("ndcg", "ndcg"),
            ("doc_type_accuracy", "doc_type_accuracy"),
        ):
            vals = [getattr(m, attr).get(k, 0.0) for m in valid]
            summary[f"{metric}@{k}"] = round(_mean(vals), 4)

    # Evidence metrics
    for attr in (
        "evidence_hit",
        "evidence_offer_id_match",
        "evidence_brand_id_match",
        "evidence_brand_name_match",
        "evidence_country_code_match",
        "evidence_domain_match",
        "evidence_has_summary",
        "evidence_has_redeem_url",
    ):
        summary[attr] = round(_mean([getattr(m, attr) for m in valid]), 4)

    # Latency (all cases including errors)
    latencies = [m.latency_ms for m in case_metrics if m.latency_ms is not None]
    summary["mean_latency_ms"] = round(_mean(latencies), 2)
    summary["p50_latency_ms"] = round(_percentile(latencies, 50), 2)
    summary["p95_latency_ms"] = round(_percentile(latencies, 95), 2)

    return summary


def compute_eval_metrics(
    cases: list[EvalCase],
    predictions: list[EvalPrediction],
) -> tuple[list[CaseMetrics], dict[str, Any]]:
    """Compute per-case and aggregate metrics.

    Returns:
        (case_metrics, summary) where summary contains overall + per-task_type breakdowns.
    """
    pred_by_id = {p.eval_id: p for p in predictions}

    case_metrics: list[CaseMetrics] = []
    for case in cases:
        pred = pred_by_id.get(case.eval_id)
        if pred is None:
            # Case has no prediction — treat as error
            pred = EvalPrediction(
                eval_id=case.eval_id,
                query=case.query,
                task_type=case.task_type,
                experiment_name="",
                top_k=0,
                error="no prediction",
            )
        case_metrics.append(compute_case_metrics(case, pred))

    overall = _build_summary(case_metrics, group_label="all")

    by_task: dict[str, list[CaseMetrics]] = {}
    for m in case_metrics:
        by_task.setdefault(m.task_type, []).append(m)

    by_task_summary = {
        task: _build_summary(ms, group_label=task)
        for task, ms in sorted(by_task.items())
    }

    summary = {"overall": overall, "by_task_type": by_task_summary}
    return case_metrics, summary


# ---------------------------------------------------------------------------
# File-based entry point
# ---------------------------------------------------------------------------

def compute_metrics_from_files(
    dataset_path: Path | str,
    predictions_path: Path | str,
    per_case_output: Path | str | None = None,
) -> tuple[list[CaseMetrics], dict[str, Any]]:
    """Load JSONL files, compute metrics, optionally write per-case JSONL.

    Returns (case_metrics, summary).
    """
    cases = [EvalCase.from_dict(r) for r in load_jsonl(Path(dataset_path))]
    predictions = [EvalPrediction.from_dict(r) for r in load_jsonl(Path(predictions_path))]

    case_metrics, summary = compute_eval_metrics(cases, predictions)

    if per_case_output is not None:
        write_jsonl(Path(per_case_output), [m.to_dict() for m in case_metrics])

    return case_metrics, summary
