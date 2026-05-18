"""Tests for metrics.py."""
from __future__ import annotations

import pytest

from mcp_server.rag_eval.metrics import (
    compute_aggregate_metrics,
    compute_query_metrics,
)
from mcp_server.rag_eval.schemas import (
    EvalRun,
    EvidenceItem,
    QueryResult,
    RetrievedChunk,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(rank: int, doc_type: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc-{rank}::chunk_0",
        doc_id=f"doc-{rank}",
        doc_type=doc_type,
        text="text",
        score=score,
        rank=rank,
    )


def _result(
    query_id: str = "q0001",
    query: str = "test query",
    expected: str = "offer",
    chunks: list[RetrievedChunk] | None = None,
    evidence_count: int = 0,
    latency_ms: float = 10.0,
    error: str | None = None,
) -> QueryResult:
    ev = [EvidenceItem(text="t", source="s", field=None, score=0.5)] * evidence_count
    return QueryResult(
        query_id=query_id,
        query=query,
        expected_doc_type=expected,
        retrieved=chunks or [],
        evidence=ev,
        latency_ms=latency_ms,
        error=error,
    )


def _run(results: list[QueryResult], run_id: str = "test-run") -> EvalRun:
    return EvalRun(run_id=run_id, dataset_name="test", results=results)


# ---------------------------------------------------------------------------
# compute_query_metrics — top1 / top3 correctness
# ---------------------------------------------------------------------------

def test_top1_correct_when_first_chunk_matches() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "offer"), _chunk(2, "brand")])
    m = compute_query_metrics(r)
    assert m.top1_correct is True
    assert m.top3_correct is True


def test_top1_wrong_but_top3_correct() -> None:
    r = _result(expected="offer", chunks=[
        _chunk(1, "brand"), _chunk(2, "brand"), _chunk(3, "offer"),
    ])
    m = compute_query_metrics(r)
    assert m.top1_correct is False
    assert m.top3_correct is True


def test_top3_wrong_when_no_correct_in_top3() -> None:
    r = _result(expected="offer", chunks=[
        _chunk(1, "brand"), _chunk(2, "brand"), _chunk(3, "brand"),
    ])
    m = compute_query_metrics(r)
    assert m.top1_correct is False
    assert m.top3_correct is False


def test_empty_retrieved_all_false() -> None:
    r = _result(expected="offer", chunks=[])
    m = compute_query_metrics(r)
    assert m.top1_correct is False
    assert m.top3_correct is False
    assert m.reciprocal_rank == 0.0
    assert m.doc_type_precision_at_k == 0.0
    assert m.avg_score == 0.0


# ---------------------------------------------------------------------------
# compute_query_metrics — reciprocal rank
# ---------------------------------------------------------------------------

def test_reciprocal_rank_first_position() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "offer")])
    m = compute_query_metrics(r)
    assert m.reciprocal_rank == pytest.approx(1.0)


def test_reciprocal_rank_second_position() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "brand"), _chunk(2, "offer")])
    m = compute_query_metrics(r)
    assert m.reciprocal_rank == pytest.approx(0.5)


def test_reciprocal_rank_third_position() -> None:
    r = _result(expected="offer", chunks=[
        _chunk(1, "brand"), _chunk(2, "brand"), _chunk(3, "offer"),
    ])
    m = compute_query_metrics(r)
    assert m.reciprocal_rank == pytest.approx(1 / 3)


def test_reciprocal_rank_zero_when_no_match() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "brand"), _chunk(2, "brand")])
    m = compute_query_metrics(r)
    assert m.reciprocal_rank == 0.0


# ---------------------------------------------------------------------------
# compute_query_metrics — precision@k
# ---------------------------------------------------------------------------

def test_precision_at_k_all_correct() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "offer"), _chunk(2, "offer")])
    m = compute_query_metrics(r)
    assert m.doc_type_precision_at_k == pytest.approx(1.0)


def test_precision_at_k_half_correct() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "offer"), _chunk(2, "brand")])
    m = compute_query_metrics(r)
    assert m.doc_type_precision_at_k == pytest.approx(0.5)


def test_precision_at_k_none_correct() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "brand"), _chunk(2, "brand")])
    m = compute_query_metrics(r)
    assert m.doc_type_precision_at_k == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_query_metrics — avg_score and evidence_count
# ---------------------------------------------------------------------------

def test_avg_score() -> None:
    r = _result(expected="offer", chunks=[
        _chunk(1, "offer", score=0.8),
        _chunk(2, "offer", score=0.4),
    ])
    m = compute_query_metrics(r)
    assert m.avg_score == pytest.approx(0.6)


def test_evidence_count() -> None:
    r = _result(expected="offer", chunks=[_chunk(1, "offer")], evidence_count=3)
    m = compute_query_metrics(r)
    assert m.evidence_count == 3


# ---------------------------------------------------------------------------
# compute_query_metrics — error passthrough
# ---------------------------------------------------------------------------

def test_error_result_has_zero_metrics() -> None:
    r = _result(expected="offer", error="timeout")
    m = compute_query_metrics(r)
    assert m.error == "timeout"
    assert m.top1_correct is False
    assert m.reciprocal_rank == 0.0


# ---------------------------------------------------------------------------
# compute_aggregate_metrics
# ---------------------------------------------------------------------------

def test_aggregate_top1_accuracy() -> None:
    results = [
        _result("q1", expected="offer", chunks=[_chunk(1, "offer")]),
        _result("q2", expected="offer", chunks=[_chunk(1, "brand")]),
    ]
    agg = compute_aggregate_metrics(_run(results))
    assert agg.top1_accuracy == pytest.approx(0.5)


def test_aggregate_mrr() -> None:
    results = [
        _result("q1", expected="offer", chunks=[_chunk(1, "offer")]),   # RR = 1.0
        _result("q2", expected="offer", chunks=[_chunk(1, "brand"), _chunk(2, "offer")]),  # RR = 0.5
    ]
    agg = compute_aggregate_metrics(_run(results))
    assert agg.mean_reciprocal_rank == pytest.approx(0.75)


def test_aggregate_errors_excluded_from_accuracy() -> None:
    results = [
        _result("q1", expected="offer", chunks=[_chunk(1, "offer")]),
        _result("q2", expected="offer", error="timeout"),
    ]
    agg = compute_aggregate_metrics(_run(results))
    assert agg.n_errors == 1
    assert agg.n_queries == 2
    # Only q1 is valid; top1_accuracy = 1/1 = 1.0
    assert agg.top1_accuracy == pytest.approx(1.0)


def test_aggregate_empty_run() -> None:
    agg = compute_aggregate_metrics(_run([]))
    assert agg.n_queries == 0
    assert agg.top1_accuracy == 0.0
    assert agg.mean_reciprocal_rank == 0.0


def test_aggregate_latency() -> None:
    results = [
        _result("q1", latency_ms=10.0),
        _result("q2", latency_ms=20.0),
        _result("q3", latency_ms=30.0),
    ]
    agg = compute_aggregate_metrics(_run(results))
    assert agg.mean_latency_ms == pytest.approx(20.0)
    assert agg.p95_latency_ms >= 20.0


def test_aggregate_per_query_list_length() -> None:
    results = [_result(f"q{i}") for i in range(5)]
    agg = compute_aggregate_metrics(_run(results))
    assert len(agg.per_query) == 5


def test_aggregate_to_dict_keys() -> None:
    agg = compute_aggregate_metrics(_run([_result("q1")]))
    d = agg.to_dict()
    expected_keys = {
        "run_id", "dataset_name", "n_queries", "n_errors",
        "top1_accuracy", "top3_accuracy", "mean_doc_type_precision_at_k",
        "mean_reciprocal_rank", "mean_avg_score", "mean_evidence_count",
        "mean_latency_ms", "p95_latency_ms",
    }
    assert expected_keys == set(d.keys())
