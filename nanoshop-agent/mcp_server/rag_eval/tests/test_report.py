"""Tests for report.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mcp_server.rag_eval.metrics import compute_aggregate_metrics
from mcp_server.rag_eval.report import write_csv, write_json, write_markdown
from mcp_server.rag_eval.schemas import EvalRun, EvidenceItem, QueryResult, RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(rank: int, doc_type: str = "offer", score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc-{rank}::chunk_0",
        doc_id=f"doc-{rank}",
        doc_type=doc_type,
        text="some text",
        score=score,
        rank=rank,
    )


def _result(
    query_id: str = "q0001",
    expected: str = "offer",
    correct: bool = True,
    latency_ms: float = 15.0,
) -> QueryResult:
    doc_type = expected if correct else ("brand" if expected == "offer" else "offer")
    return QueryResult(
        query_id=query_id,
        query=f"query for {query_id}",
        expected_doc_type=expected,
        retrieved=[_chunk(1, doc_type)],
        evidence=[EvidenceItem(text="ev", source="s", field=None, score=0.5)],
        latency_ms=latency_ms,
    )


def _make_metrics(n_correct: int = 2, n_wrong: int = 1):
    results = (
        [_result(f"q{i:04d}", correct=True) for i in range(n_correct)]
        + [_result(f"q{n_correct + i:04d}", correct=False) for i in range(n_wrong)]
    )
    run = EvalRun(run_id="test-run", dataset_name="test_ds", results=results)
    return compute_aggregate_metrics(run)


# ---------------------------------------------------------------------------
# write_json
# ---------------------------------------------------------------------------

def test_write_json_creates_file(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_json(metrics, tmp_path / "out.json")
    assert p.exists()


def test_write_json_valid_json(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_json(metrics, tmp_path / "out.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "run_id" in data
    assert "top1_accuracy" in data
    assert "per_query" in data


def test_write_json_per_query_count(tmp_path: Path) -> None:
    metrics = _make_metrics(n_correct=3, n_wrong=2)
    p = write_json(metrics, tmp_path / "out.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["per_query"]) == 5


def test_write_json_creates_parent_dirs(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_json(metrics, tmp_path / "nested" / "dir" / "out.json")
    assert p.exists()


# ---------------------------------------------------------------------------
# write_csv
# ---------------------------------------------------------------------------

def test_write_csv_creates_file(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_csv(metrics, tmp_path / "out.csv")
    assert p.exists()


def test_write_csv_row_count(tmp_path: Path) -> None:
    metrics = _make_metrics(n_correct=2, n_wrong=1)
    p = write_csv(metrics, tmp_path / "out.csv")
    with p.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3


def test_write_csv_has_expected_columns(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_csv(metrics, tmp_path / "out.csv")
    with p.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
    assert "query_id" in fieldnames
    assert "top1_correct" in fieldnames
    assert "reciprocal_rank" in fieldnames
    assert "latency_ms" in fieldnames


def test_write_csv_empty_metrics(tmp_path: Path) -> None:
    run = EvalRun(run_id="empty", dataset_name="ds", results=[])
    metrics = compute_aggregate_metrics(run)
    p = write_csv(metrics, tmp_path / "empty.csv")
    assert p.exists()
    assert p.read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------
# write_markdown
# ---------------------------------------------------------------------------

def test_write_markdown_creates_file(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_markdown(metrics, tmp_path / "out.md")
    assert p.exists()


def test_write_markdown_contains_run_id(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_markdown(metrics, tmp_path / "out.md")
    content = p.read_text(encoding="utf-8")
    assert "test-run" in content


def test_write_markdown_contains_aggregate_table(tmp_path: Path) -> None:
    metrics = _make_metrics()
    p = write_markdown(metrics, tmp_path / "out.md")
    content = p.read_text(encoding="utf-8")
    assert "Top 1 Accuracy" in content or "top1_accuracy" in content.lower() or "Top-1" in content


def test_write_markdown_contains_per_query_rows(tmp_path: Path) -> None:
    metrics = _make_metrics(n_correct=2, n_wrong=1)
    p = write_markdown(metrics, tmp_path / "out.md")
    content = p.read_text(encoding="utf-8")
    # Each query_id should appear in the table
    for m in metrics.per_query:
        assert m.query_id in content


def test_write_markdown_error_query_shown(tmp_path: Path) -> None:
    result = QueryResult(
        query_id="q_err",
        query="broken query",
        expected_doc_type="offer",
        retrieved=[],
        evidence=[],
        latency_ms=5.0,
        error="timeout",
    )
    run = EvalRun(run_id="err-run", dataset_name="ds", results=[result])
    metrics = compute_aggregate_metrics(run)
    p = write_markdown(metrics, tmp_path / "err.md")
    content = p.read_text(encoding="utf-8")
    assert "q_err" in content
    assert "timeout" in content


# ---------------------------------------------------------------------------
# write_charts — only test that it runs without error when matplotlib available
# ---------------------------------------------------------------------------

def test_write_charts_runs_or_skips(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from mcp_server.rag_eval.report import write_charts
    metrics = _make_metrics(n_correct=3, n_wrong=1)
    created = write_charts(metrics, tmp_path / "charts")
    assert len(created) >= 1
    for p in created:
        assert p.exists()
        assert p.suffix == ".png"


def test_write_charts_raises_without_matplotlib(tmp_path: Path, monkeypatch) -> None:
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "matplotlib":
            raise ImportError("no matplotlib")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    from mcp_server.rag_eval.report import write_charts
    metrics = _make_metrics()
    with pytest.raises(ImportError, match="matplotlib"):
        write_charts(metrics, tmp_path / "charts")
