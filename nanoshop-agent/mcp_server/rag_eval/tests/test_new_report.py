"""Tests for the new write_report layer in report.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mcp_server.rag_eval.metrics import CaseMetrics, compute_eval_metrics
from mcp_server.rag_eval.report import write_report
from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    ExpectedFields,
    RetrievedItem,
    load_jsonl,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_K_VALUES = (1, 3, 5, 10)


def _case(
    eval_id: str,
    task_type: str = "offer_exact_lookup",
    gold_offer_ids: list[str] | None = None,
    gold_brand_ids: list[str] | None = None,
    expected_doc_type: str = "offer",
    expected_fields: ExpectedFields | None = None,
) -> EvalCase:
    return EvalCase(
        eval_id=eval_id,
        query=f"query for {eval_id}",
        task_type=task_type,
        gold_offer_ids=["o-001"] if gold_offer_ids is None else gold_offer_ids,
        gold_brand_ids=["b-001"] if gold_brand_ids is None else gold_brand_ids,
        expected_doc_type=expected_doc_type,
        expected_fields=expected_fields or ExpectedFields(
            brand_name="ASOS", country_code="GB", domain="asos.com",
        ),
    )


def _pred(
    eval_id: str,
    hit: bool = True,
    latency_ms: float = 20.0,
    error: str | None = None,
    task_type: str = "offer_exact_lookup",
) -> EvalPrediction:
    retrieved = (
        [RetrievedItem(rank=1, doc_id="o-001", doc_type="offer",
                       chunk_id="o-001::chunk_0", score=0.9)]
        if hit else
        [RetrievedItem(rank=1, doc_id="x-999", doc_type="offer",
                       chunk_id="x-999::chunk_0", score=0.5)]
    )
    evidence = [
        EvalEvidenceItem(
            source="offer.o-001", doc_type="offer", doc_id="o-001",
            offer_id="o-001", brand_id="b-001",
            brand_name="ASOS", country_code="GB",
            domains=["asos.com"], summary="20% off",
            redeem_url="https://asos.com/deal",
        )
    ] if hit else []
    return EvalPrediction(
        eval_id=eval_id,
        query=f"query for {eval_id}",
        task_type=task_type,
        experiment_name="test",
        top_k=10,
        retrieved_items=[] if error else retrieved,
        evidence_items=[] if error else evidence,
        latency_ms=latency_ms,
        error=error,
    )


def _make_inputs(
    n_hit: int = 3,
    n_miss: int = 1,
    n_error: int = 1,
    include_brand_task: bool = True,
) -> tuple[list[EvalCase], list[EvalPrediction]]:
    cases: list[EvalCase] = []
    preds: list[EvalPrediction] = []

    for i in range(n_hit):
        eid = f"hit-{i:03d}"
        cases.append(_case(eid))
        preds.append(_pred(eid, hit=True, latency_ms=10.0 + i))

    for i in range(n_miss):
        eid = f"miss-{i:03d}"
        cases.append(_case(eid))
        preds.append(_pred(eid, hit=False, latency_ms=30.0 + i))

    for i in range(n_error):
        eid = f"err-{i:03d}"
        cases.append(_case(eid))
        preds.append(_pred(eid, error="timeout", latency_ms=5.0))

    if include_brand_task:
        eid = "brand-000"
        cases.append(_case(eid, task_type="brand_lookup",
                           gold_offer_ids=[], gold_brand_ids=["b-001"],
                           expected_doc_type="brand"))
        preds.append(_pred(eid, hit=True, latency_ms=15.0, task_type="brand_lookup"))

    return cases, preds


def _run_report(tmp_path: Path, **kwargs) -> tuple[dict, Path]:
    cases, preds = _make_inputs(**kwargs)
    case_metrics, summary = compute_eval_metrics(cases, preds)
    out = tmp_path / "report"
    created = write_report(summary, case_metrics, out)
    return created, out


# ---------------------------------------------------------------------------
# File creation
# ---------------------------------------------------------------------------

class TestWriteReportFiles:
    def test_summary_json_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "summary.json" in created
        assert created["summary.json"].exists()

    def test_summary_csv_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "summary.csv" in created
        assert created["summary.csv"].exists()

    def test_summary_md_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "summary.md" in created
        assert created["summary.md"].exists()

    def test_per_case_jsonl_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "per_case_metrics.jsonl" in created
        assert created["per_case_metrics.jsonl"].exists()

    def test_output_dir_created(self, tmp_path: Path) -> None:
        out = tmp_path / "nested" / "report"
        cases, preds = _make_inputs()
        case_metrics, summary = compute_eval_metrics(cases, preds)
        write_report(summary, case_metrics, out)
        assert out.exists()


# ---------------------------------------------------------------------------
# summary.json
# ---------------------------------------------------------------------------

class TestSummaryJson:
    def test_valid_json(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        data = json.loads(created["summary.json"].read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    def test_has_overall_key(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        data = json.loads(created["summary.json"].read_text(encoding="utf-8"))
        assert "overall" in data

    def test_has_by_task_type_key(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        data = json.loads(created["summary.json"].read_text(encoding="utf-8"))
        assert "by_task_type" in data

    def test_overall_has_hit_at_1(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        data = json.loads(created["summary.json"].read_text(encoding="utf-8"))
        assert "hit@1" in data["overall"]

    def test_by_task_type_has_expected_tasks(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        data = json.loads(created["summary.json"].read_text(encoding="utf-8"))
        assert "offer_exact_lookup" in data["by_task_type"]
        assert "brand_lookup" in data["by_task_type"]


# ---------------------------------------------------------------------------
# summary.csv
# ---------------------------------------------------------------------------

class TestSummaryCsv:
    def test_has_header_and_rows(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        with created["summary.csv"].open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        # overall + offer_exact_lookup + brand_lookup = 3 rows
        assert len(rows) >= 2

    def test_group_column_present(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        with created["summary.csv"].open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
        assert "group" in fieldnames

    def test_hit_at_1_column_present(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        with created["summary.csv"].open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
        assert "hit@1" in fieldnames

    def test_overall_row_present(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        with created["summary.csv"].open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        groups = [r["group"] for r in rows]
        assert "all" in groups


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------

class TestSummaryMd:
    def test_contains_overall_heading(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        content = created["summary.md"].read_text(encoding="utf-8")
        assert "Overall" in content

    def test_contains_task_type_heading(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        content = created["summary.md"].read_text(encoding="utf-8")
        assert "Task Type" in content or "task_type" in content.lower()

    def test_contains_metric_values(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        content = created["summary.md"].read_text(encoding="utf-8")
        assert "hit" in content.lower()

    def test_contains_task_names(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        content = created["summary.md"].read_text(encoding="utf-8")
        assert "offer_exact_lookup" in content
        assert "brand_lookup" in content


# ---------------------------------------------------------------------------
# per_case_metrics.jsonl
# ---------------------------------------------------------------------------

class TestPerCaseJsonl:
    def test_row_count_matches_cases(self, tmp_path: Path) -> None:
        cases, preds = _make_inputs(n_hit=2, n_miss=1, n_error=0, include_brand_task=False)
        case_metrics, summary = compute_eval_metrics(cases, preds)
        out = tmp_path / "report"
        created = write_report(summary, case_metrics, out)
        records = load_jsonl(created["per_case_metrics.jsonl"])
        assert len(records) == len(cases)

    def test_records_have_hit_at_1(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        records = load_jsonl(created["per_case_metrics.jsonl"])
        assert all("hit@1" in r for r in records)

    def test_records_have_eval_id(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        records = load_jsonl(created["per_case_metrics.jsonl"])
        assert all("eval_id" in r for r in records)

    def test_records_have_all_k_values(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        records = load_jsonl(created["per_case_metrics.jsonl"])
        for r in records:
            for k in _K_VALUES:
                assert f"hit@{k}" in r
                assert f"ndcg@{k}" in r

    def test_error_cases_have_error_field(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        records = load_jsonl(created["per_case_metrics.jsonl"])
        error_records = [r for r in records if r.get("error")]
        assert len(error_records) >= 1
        assert error_records[0]["error"] == "timeout"


# ---------------------------------------------------------------------------
# Charts (matplotlib required)
# ---------------------------------------------------------------------------

class TestCharts:
    @pytest.fixture(autouse=True)
    def require_matplotlib(self):
        pytest.importorskip("matplotlib")

    def test_metrics_bar_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "metrics_bar.png" in created
        assert created["metrics_bar.png"].exists()
        assert created["metrics_bar.png"].stat().st_size > 0

    def test_task_type_breakdown_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "task_type_breakdown.png" in created
        assert created["task_type_breakdown.png"].exists()

    def test_evidence_metrics_bar_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "evidence_metrics_bar.png" in created
        assert created["evidence_metrics_bar.png"].exists()

    def test_latency_hist_created(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        assert "latency_hist.png" in created
        assert created["latency_hist.png"].exists()

    def test_all_pngs_are_valid_files(self, tmp_path: Path) -> None:
        created, _ = _run_report(tmp_path)
        for name, path in created.items():
            if name.endswith(".png"):
                assert path.stat().st_size > 1000, f"{name} looks empty"

    def test_chart_skipped_gracefully_when_no_task_data(self, tmp_path: Path) -> None:
        # Single task type — task_type_breakdown still renders (1 bar)
        cases, preds = _make_inputs(n_hit=2, n_miss=0, n_error=0, include_brand_task=False)
        case_metrics, summary = compute_eval_metrics(cases, preds)
        out = tmp_path / "report"
        # Should not raise even with minimal data
        created = write_report(summary, case_metrics, out)
        assert "summary.json" in created

    def test_latency_hist_skipped_when_all_errors(self, tmp_path: Path) -> None:
        cases, preds = _make_inputs(n_hit=0, n_miss=0, n_error=2, include_brand_task=False)
        case_metrics, summary = compute_eval_metrics(cases, preds)
        out = tmp_path / "report"
        created = write_report(summary, case_metrics, out)
        # latency_hist should be absent (no successful cases)
        assert "latency_hist.png" not in created

    def test_chart_failure_does_not_crash_report(self, tmp_path: Path, monkeypatch) -> None:
        """A broken chart function must not prevent other files from being written."""
        from mcp_server.rag_eval import report as report_mod

        original = report_mod._chart_metrics_bar

        def broken(*args, **kwargs):
            raise RuntimeError("simulated chart failure")

        monkeypatch.setattr(report_mod, "_chart_metrics_bar", broken)

        cases, preds = _make_inputs()
        case_metrics, summary = compute_eval_metrics(cases, preds)
        out = tmp_path / "report"
        created = write_report(summary, case_metrics, out)

        # Text files must still be present
        assert "summary.json" in created
        assert "summary.csv" in created
        assert "summary.md" in created
        # The broken chart is absent, not an exception
        assert "metrics_bar.png" not in created
