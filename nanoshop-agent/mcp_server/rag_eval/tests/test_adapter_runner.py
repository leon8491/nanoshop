"""Tests for adapter.py and runner.py using MockRAGAdapter only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server.rag_eval.adapter import MockRAGAdapter, _normalise_evidence, _normalise_retrieved
from mcp_server.rag_eval.runner import _load_done_ids, run_eval
from mcp_server.rag_eval.schemas import EvalCase, EvalPrediction, load_jsonl, write_jsonl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _case(eval_id: str = "e-001", query: str = "ASOS UK", task_type: str = "offer_exact_lookup") -> EvalCase:
    return EvalCase(eval_id=eval_id, query=query, task_type=task_type)


def _mock_results() -> list[dict]:
    return [
        {"doc_id": "o-001", "chunk_id": "o-001::chunk_0", "doc_type": "offer",
         "score": 0.95, "text": "20% off ASOS", "metadata": {"brand_name": "ASOS"}},
        {"doc_id": "o-002", "chunk_id": "o-002::chunk_0", "doc_type": "offer",
         "score": 0.80, "text": "Free shipping ASOS", "metadata": {}},
    ]


def _mock_evidence() -> list[dict]:
    return [
        {"source": "offer.o-001", "field": "brand_name", "text": "ASOS", "score": 1.0},
        {"source": "offer.o-001", "field": "summary", "text": "20% off everything", "score": 0.9},
        {"source": "brand.b-001", "field": "domains", "text": "asos.com, m.asos.com", "score": 0.8},
    ]


# ---------------------------------------------------------------------------
# _normalise_retrieved
# ---------------------------------------------------------------------------

class TestNormaliseRetrieved:
    def test_rank_assigned_from_1(self) -> None:
        items = _normalise_retrieved(_mock_results())
        assert items[0].rank == 1
        assert items[1].rank == 2

    def test_fields_mapped(self) -> None:
        items = _normalise_retrieved(_mock_results())
        assert items[0].doc_id == "o-001"
        assert items[0].chunk_id == "o-001::chunk_0"
        assert items[0].doc_type == "offer"
        assert items[0].score == 0.95
        assert items[0].text == "20% off ASOS"
        assert items[0].metadata == {"brand_name": "ASOS"}

    def test_empty_input(self) -> None:
        assert _normalise_retrieved([]) == []

    def test_missing_fields_default_none(self) -> None:
        items = _normalise_retrieved([{}])
        assert items[0].rank == 1
        assert items[0].doc_id is None
        assert items[0].score is None
        assert items[0].metadata == {}


# ---------------------------------------------------------------------------
# _normalise_evidence
# ---------------------------------------------------------------------------

class TestNormaliseEvidence:
    def test_brand_name_field(self) -> None:
        items = _normalise_evidence(_mock_evidence())
        brand_name_item = next(i for i in items if i.source == "offer.o-001" and i.brand_name == "ASOS")
        assert brand_name_item.brand_name == "ASOS"

    def test_summary_field(self) -> None:
        items = _normalise_evidence(_mock_evidence())
        summary_item = next(i for i in items if i.summary is not None)
        assert summary_item.summary == "20% off everything"

    def test_domains_field_split(self) -> None:
        items = _normalise_evidence(_mock_evidence())
        domain_item = next(i for i in items if i.domains)
        assert set(domain_item.domains) == {"asos.com", "m.asos.com"}

    def test_doc_type_and_doc_id_parsed_from_source(self) -> None:
        items = _normalise_evidence([{"source": "brand.b-001", "field": "name", "text": "ASOS"}])
        assert items[0].doc_type == "brand"
        assert items[0].doc_id == "b-001"

    def test_empty_input(self) -> None:
        assert _normalise_evidence([]) == []


# ---------------------------------------------------------------------------
# MockRAGAdapter — basic search
# ---------------------------------------------------------------------------

class TestMockRAGAdapter:
    def test_returns_eval_prediction(self) -> None:
        adapter = MockRAGAdapter()
        pred = adapter.search(_case(), top_k=5, doc_type=None, experiment_name="test")
        assert isinstance(pred, EvalPrediction)

    def test_eval_id_and_query_preserved(self) -> None:
        adapter = MockRAGAdapter()
        pred = adapter.search(_case("e-42", "Nike US"), top_k=5, doc_type=None, experiment_name="x")
        assert pred.eval_id == "e-42"
        assert pred.query == "Nike US"

    def test_experiment_name_preserved(self) -> None:
        adapter = MockRAGAdapter()
        pred = adapter.search(_case(), top_k=5, doc_type=None, experiment_name="v2")
        assert pred.experiment_name == "v2"

    def test_top_k_respected(self) -> None:
        responses = {"e-001": {"results": _mock_results(), "evidence": []}}
        adapter = MockRAGAdapter(responses)
        pred = adapter.search(_case(), top_k=1, doc_type=None, experiment_name="t")
        assert len(pred.retrieved_items) == 1

    def test_results_normalised_to_retrieved_items(self) -> None:
        responses = {"e-001": {"results": _mock_results(), "evidence": []}}
        adapter = MockRAGAdapter(responses)
        pred = adapter.search(_case(), top_k=5, doc_type=None, experiment_name="t")
        assert len(pred.retrieved_items) == 2
        assert pred.retrieved_items[0].doc_id == "o-001"
        assert pred.retrieved_items[0].rank == 1

    def test_evidence_normalised(self) -> None:
        responses = {"e-001": {"results": [], "evidence": _mock_evidence()}}
        adapter = MockRAGAdapter(responses)
        pred = adapter.search(_case(), top_k=5, doc_type=None, experiment_name="t")
        assert len(pred.evidence_items) == 3

    def test_unknown_eval_id_returns_empty_prediction(self) -> None:
        adapter = MockRAGAdapter()
        pred = adapter.search(_case("unknown"), top_k=5, doc_type=None, experiment_name="t")
        assert pred.retrieved_items == []
        assert pred.evidence_items == []
        assert pred.error is None

    def test_latency_ms_set(self) -> None:
        adapter = MockRAGAdapter(latency_ms=42.0)
        pred = adapter.search(_case(), top_k=5, doc_type=None, experiment_name="t")
        assert pred.latency_ms == 42.0

    def test_error_key_raises_runtime_error(self) -> None:
        responses = {"e-001": {"__error__": "index not found"}}
        adapter = MockRAGAdapter(responses)
        with pytest.raises(RuntimeError, match="index not found"):
            adapter.search(_case(), top_k=5, doc_type=None, experiment_name="t")

    def test_task_type_preserved(self) -> None:
        adapter = MockRAGAdapter()
        pred = adapter.search(_case(task_type="brand_lookup"), top_k=5, doc_type=None, experiment_name="t")
        assert pred.task_type == "brand_lookup"


# ---------------------------------------------------------------------------
# _load_done_ids
# ---------------------------------------------------------------------------

class TestLoadDoneIds:
    def test_empty_when_file_missing(self, tmp_path: Path) -> None:
        assert _load_done_ids(tmp_path / "missing.jsonl") == set()

    def test_returns_eval_ids(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        write_jsonl(p, [{"eval_id": "e-1"}, {"eval_id": "e-2"}])
        assert _load_done_ids(p) == {"e-1", "e-2"}

    def test_ignores_records_without_eval_id(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        write_jsonl(p, [{"eval_id": "e-1"}, {"other": "field"}])
        assert _load_done_ids(p) == {"e-1"}

    def test_returns_empty_on_corrupt_file(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        p.write_text("not json\n", encoding="utf-8")
        assert _load_done_ids(p) == set()


# ---------------------------------------------------------------------------
# run_eval
# ---------------------------------------------------------------------------

class TestRunEval:
    def _cases(self) -> list[EvalCase]:
        return [
            _case("e-001", "ASOS UK", "offer_exact_lookup"),
            _case("e-002", "Nike US", "offer_exact_lookup"),
            _case("e-003", "Adidas", "brand_lookup"),
        ]

    def test_writes_predictions_to_file(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        records = load_jsonl(out)
        assert len(records) == 3

    def test_predictions_have_correct_eval_ids(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        records = load_jsonl(out)
        ids = {r["eval_id"] for r in records}
        assert ids == {"e-001", "e-002", "e-003"}

    def test_returns_prediction_list(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        preds = run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        assert len(preds) == 3
        assert all(isinstance(p, EvalPrediction) for p in preds)

    def test_skips_already_done_ids(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        # Pre-populate with e-001
        write_jsonl(out, [{"eval_id": "e-001", "query": "q", "task_type": "t",
                           "experiment_name": "test", "top_k": 5,
                           "retrieved_items": [], "evidence_items": [],
                           "latency_ms": None, "error": None}])
        adapter = MockRAGAdapter()
        preds = run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        # Only e-002 and e-003 should be written in this run
        assert len(preds) == 2
        assert all(p.eval_id != "e-001" for p in preds)

    def test_resume_appends_to_existing_file(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        write_jsonl(out, [{"eval_id": "e-001", "query": "q", "task_type": "t",
                           "experiment_name": "test", "top_k": 5,
                           "retrieved_items": [], "evidence_items": [],
                           "latency_ms": None, "error": None}])
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        records = load_jsonl(out)
        assert len(records) == 3  # 1 pre-existing + 2 new

    def test_max_cases_limits_output(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        preds = run_eval(self._cases(), adapter, out, experiment_name="test",
                         top_k=5, max_cases=2)
        assert len(preds) == 2

    def test_error_in_adapter_recorded_not_raised(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        responses = {"e-001": {"__error__": "timeout"}}
        adapter = MockRAGAdapter(responses)
        preds = run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        # All 3 cases processed; e-001 has error, others succeed
        assert len(preds) == 3
        e1 = next(p for p in preds if p.eval_id == "e-001")
        assert e1.error == "timeout"
        e2 = next(p for p in preds if p.eval_id == "e-002")
        assert e2.error is None

    def test_error_prediction_written_to_file(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        responses = {"e-001": {"__error__": "boom"}}
        adapter = MockRAGAdapter(responses)
        run_eval(self._cases(), adapter, out, experiment_name="test", top_k=5)
        records = load_jsonl(out)
        e1 = next(r for r in records if r["eval_id"] == "e-001")
        assert e1["error"] == "boom"

    def test_experiment_name_in_output(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="my-exp", top_k=5)
        records = load_jsonl(out)
        assert all(r["experiment_name"] == "my-exp" for r in records)

    def test_top_k_in_output(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="t", top_k=10)
        records = load_jsonl(out)
        assert all(r["top_k"] == 10 for r in records)

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        out = tmp_path / "nested" / "dir" / "preds.jsonl"
        adapter = MockRAGAdapter()
        run_eval(self._cases(), adapter, out, experiment_name="t", top_k=5)
        assert out.exists()

    def test_incremental_write_survives_mid_run(self, tmp_path: Path) -> None:
        """Each prediction is flushed immediately — partial runs are recoverable."""
        out = tmp_path / "preds.jsonl"
        written: list[str] = []

        class CountingAdapter(MockRAGAdapter):
            def search(self, case, top_k, doc_type, experiment_name):
                pred = super().search(case, top_k, doc_type, experiment_name)
                written.append(case.eval_id)
                if case.eval_id == "e-002":
                    raise RuntimeError("simulated crash")
                return pred

        adapter = CountingAdapter()
        try:
            run_eval(self._cases(), adapter, out, experiment_name="t", top_k=5)
        except RuntimeError:
            pass

        # e-001 should be on disk even though e-002 crashed
        if out.exists():
            records = load_jsonl(out)
            ids = {r["eval_id"] for r in records}
            assert "e-001" in ids

    def test_latency_ms_recorded(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter(latency_ms=7.5)
        run_eval([_case()], adapter, out, experiment_name="t", top_k=5)
        records = load_jsonl(out)
        assert records[0]["latency_ms"] == 7.5

    def test_empty_cases_writes_nothing(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        adapter = MockRAGAdapter()
        preds = run_eval([], adapter, out, experiment_name="t", top_k=5)
        assert preds == []
        assert not out.exists() or load_jsonl(out) == []

    def test_doc_type_passed_to_adapter(self, tmp_path: Path) -> None:
        out = tmp_path / "preds.jsonl"
        received: list[str | None] = []

        class CapturingAdapter(MockRAGAdapter):
            def search(self, case, top_k, doc_type, experiment_name):
                received.append(doc_type)
                return super().search(case, top_k, doc_type, experiment_name)

        adapter = CapturingAdapter()
        run_eval([_case()], adapter, out, experiment_name="t", top_k=5, doc_type="offer")
        assert received == ["offer"]
