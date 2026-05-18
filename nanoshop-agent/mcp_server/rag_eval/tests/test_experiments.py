"""Tests for experiments.py and the compare CLI command."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mcp_server.rag_eval.adapter import MockRAGAdapter
from mcp_server.rag_eval.experiments import (
    ComparisonConfig,
    ExperimentConfig,
    _build_row,
    _predictions_complete,
    _write_comparison_csv,
    _write_comparison_md,
    load_config,
    run_comparison,
)
from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    ExpectedFields,
    RetrievedItem,
    load_jsonl,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BRANDS = [
    {"brand_id": "b-001", "name": "ASOS", "logo": None, "domains": ["asos.com"]},
    {"brand_id": "b-002", "name": "Nike", "logo": None, "domains": ["nike.com"]},
]
OFFERS = [
    {"id": "o-001", "brand_id": "b-001", "brand_name": "ASOS",
     "summary": "20% off", "redeem_url": "https://asos.com/deal",
     "sample_q": "Discount codes from ASOS in GB", "country_code": "GB"},
    {"id": "o-002", "brand_id": "b-002", "brand_name": "Nike",
     "summary": "10% off", "redeem_url": None,
     "sample_q": "Discount codes from Nike in US", "country_code": "US"},
]


def _write_dataset(tmp_path: Path) -> Path:
    from mcp_server.rag_eval.dataset_builder import build_eval_cases
    brands_p = tmp_path / "brands.jsonl"
    offers_p = tmp_path / "offers.jsonl"
    write_jsonl(brands_p, BRANDS)
    write_jsonl(offers_p, OFFERS)
    cases = build_eval_cases(brands_path=brands_p, offers_path=offers_p)
    dataset_path = tmp_path / "cases.jsonl"
    write_jsonl(dataset_path, [c.to_dict() for c in cases])
    return dataset_path


def _mock_responses(cases: list[EvalCase], hit: bool = True) -> dict:
    """Build MockRAGAdapter responses dict for a list of cases."""
    responses = {}
    for case in cases:
        gold = case.gold_offer_ids[0] if case.gold_offer_ids else "x-999"
        if hit:
            responses[case.eval_id] = {
                "results": [
                    {"doc_id": gold, "chunk_id": f"{gold}::chunk_0",
                     "doc_type": case.expected_doc_type or "offer",
                     "score": 0.9, "text": "text", "metadata": {}}
                ],
                "evidence": [
                    {"source": f"offer.{gold}", "field": "brand_name",
                     "text": case.expected_fields.brand_name or "ASOS", "score": 1.0},
                    {"source": f"offer.{gold}", "field": "summary",
                     "text": "20% off", "score": 0.9},
                    {"source": f"offer.{gold}", "field": "redeem_url",
                     "text": "https://asos.com/deal", "score": 0.8},
                ],
            }
        else:
            responses[case.eval_id] = {"results": [], "evidence": []}
    return responses


def _make_config(
    tmp_path: Path,
    dataset_path: Path,
    experiments: list[dict] | None = None,
    max_cases: int | None = None,
) -> ComparisonConfig:
    if experiments is None:
        experiments = [
            {"name": "exp_a", "top_k": 5, "doc_type": None, "filters": {}},
            {"name": "exp_b", "top_k": 10, "doc_type": None, "filters": {}},
        ]
    return ComparisonConfig(
        dataset_path=dataset_path,
        output_dir=tmp_path / "experiments",
        experiments=[ExperimentConfig(**e) for e in experiments],
        k_values=[1, 3, 5, 10],
        max_cases=max_cases,
    )


def _adapter_factory(cases: list[EvalCase], hit: bool = True):
    responses = _mock_responses(cases, hit=hit)
    adapter = MockRAGAdapter(responses, latency_ms=15.0)

    def factory(_name: str):
        return adapter

    return factory


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_loads_all_fields(self, tmp_path: Path) -> None:
        cfg_data = {
            "dataset_path": "data/cases.jsonl",
            "output_dir": "outputs/exp",
            "index_dir": ".rag_index",
            "k_values": [1, 5, 10],
            "max_cases": 100,
            "experiments": [
                {"name": "exp_a", "top_k": 5, "doc_type": None, "filters": {}},
                {"name": "exp_b", "top_k": 10, "doc_type": "offer", "filters": {}},
            ],
        }
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg_data), encoding="utf-8")
        config = load_config(p)

        assert config.dataset_path == Path("data/cases.jsonl")
        assert config.output_dir == Path("outputs/exp")
        assert config.index_dir == Path(".rag_index")
        assert config.k_values == [1, 5, 10]
        assert config.max_cases == 100
        assert len(config.experiments) == 2

    def test_experiment_fields(self, tmp_path: Path) -> None:
        cfg_data = {
            "dataset_path": "d.jsonl",
            "output_dir": "out",
            "experiments": [
                {"name": "offer_only", "top_k": 10, "doc_type": "offer", "filters": {}}
            ],
        }
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg_data), encoding="utf-8")
        config = load_config(p)
        exp = config.experiments[0]
        assert exp.name == "offer_only"
        assert exp.top_k == 10
        assert exp.doc_type == "offer"

    def test_optional_fields_default(self, tmp_path: Path) -> None:
        cfg_data = {
            "dataset_path": "d.jsonl",
            "output_dir": "out",
            "experiments": [{"name": "x"}],
        }
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg_data), encoding="utf-8")
        config = load_config(p)
        assert config.k_values == [1, 3, 5, 10]
        assert config.max_cases is None
        assert config.index_dir is None

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# _predictions_complete
# ---------------------------------------------------------------------------

class TestPredictionsComplete:
    def _cases(self) -> list[EvalCase]:
        return [
            EvalCase(eval_id="e-001", query="q", task_type="t"),
            EvalCase(eval_id="e-002", query="q", task_type="t"),
        ]

    def test_false_when_file_missing(self, tmp_path: Path) -> None:
        assert not _predictions_complete(tmp_path / "missing.jsonl", self._cases())

    def test_true_when_all_ids_present(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        write_jsonl(p, [{"eval_id": "e-001"}, {"eval_id": "e-002"}])
        assert _predictions_complete(p, self._cases())

    def test_false_when_partial(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        write_jsonl(p, [{"eval_id": "e-001"}])
        assert not _predictions_complete(p, self._cases())

    def test_false_on_corrupt_file(self, tmp_path: Path) -> None:
        p = tmp_path / "preds.jsonl"
        p.write_text("not json\n", encoding="utf-8")
        assert not _predictions_complete(p, self._cases())


# ---------------------------------------------------------------------------
# _build_row
# ---------------------------------------------------------------------------

class TestBuildRow:
    def _summary(self) -> dict:
        return {
            "overall": {
                "hit@1": 0.8, "hit@5": 0.9, "hit@10": 0.95,
                "recall@10": 0.7, "mrr@10": 0.75, "ndcg@10": 0.8,
                "evidence_hit": 0.85, "evidence_has_redeem_url": 0.6,
                "mean_latency_ms": 20.0, "p95_latency_ms": 45.0,
                "error_rate": 0.0,
            }
        }

    def test_experiment_name_set(self) -> None:
        row = _build_row("my_exp", self._summary())
        assert row["experiment_name"] == "my_exp"

    def test_all_comparison_columns_present(self) -> None:
        from mcp_server.rag_eval.experiments import _COMPARISON_COLUMNS
        row = _build_row("x", self._summary())
        for col in _COMPARISON_COLUMNS:
            assert col in row

    def test_values_from_overall(self) -> None:
        row = _build_row("x", self._summary())
        assert row["hit@1"] == 0.8
        assert row["mrr@10"] == 0.75
        assert row["error_rate"] == 0.0

    def test_missing_key_becomes_empty_string(self) -> None:
        row = _build_row("x", {"overall": {}})
        assert row["hit@1"] == ""


# ---------------------------------------------------------------------------
# _write_comparison_csv / _write_comparison_md
# ---------------------------------------------------------------------------

class TestComparisonOutputs:
    def _rows(self) -> list[dict]:
        return [
            {"experiment_name": "exp_a", "hit@1": 0.8, "hit@5": 0.9, "hit@10": 0.95,
             "recall@10": 0.7, "mrr@10": 0.75, "ndcg@10": 0.8,
             "evidence_hit": 0.85, "evidence_has_redeem_url": 0.6,
             "mean_latency_ms": 20.0, "p95_latency_ms": 45.0, "error_rate": 0.0},
            {"experiment_name": "exp_b", "hit@1": 0.7, "hit@5": 0.85, "hit@10": 0.9,
             "recall@10": 0.65, "mrr@10": 0.7, "ndcg@10": 0.75,
             "evidence_hit": 0.8, "evidence_has_redeem_url": 0.55,
             "mean_latency_ms": 25.0, "p95_latency_ms": 50.0, "error_rate": 0.05},
        ]

    def test_csv_created(self, tmp_path: Path) -> None:
        p = _write_comparison_csv(self._rows(), tmp_path / "comparison.csv")
        assert p.exists()

    def test_csv_has_header_and_rows(self, tmp_path: Path) -> None:
        p = _write_comparison_csv(self._rows(), tmp_path / "comparison.csv")
        with p.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2
        assert rows[0]["experiment_name"] == "exp_a"

    def test_csv_has_all_columns(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.experiments import _COMPARISON_COLUMNS
        p = _write_comparison_csv(self._rows(), tmp_path / "comparison.csv")
        with p.open(encoding="utf-8") as fh:
            fieldnames = csv.DictReader(fh).fieldnames or []
        for col in _COMPARISON_COLUMNS:
            assert col in fieldnames

    def test_md_created(self, tmp_path: Path) -> None:
        p = _write_comparison_md(self._rows(), tmp_path / "comparison.md")
        assert p.exists()

    def test_md_contains_experiment_names(self, tmp_path: Path) -> None:
        p = _write_comparison_md(self._rows(), tmp_path / "comparison.md")
        content = p.read_text(encoding="utf-8")
        assert "exp_a" in content
        assert "exp_b" in content

    def test_md_contains_metric_columns(self, tmp_path: Path) -> None:
        p = _write_comparison_md(self._rows(), tmp_path / "comparison.md")
        content = p.read_text(encoding="utf-8")
        assert "hit@1" in content
        assert "mrr@10" in content

    def test_md_has_table_structure(self, tmp_path: Path) -> None:
        p = _write_comparison_md(self._rows(), tmp_path / "comparison.md")
        content = p.read_text(encoding="utf-8")
        assert "|" in content
        assert "---" in content


# ---------------------------------------------------------------------------
# run_comparison — end-to-end with MockRAGAdapter
# ---------------------------------------------------------------------------

class TestRunComparison:
    def test_returns_one_result_per_experiment(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert len(results) == 2

    def test_result_names_match_config(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert {r.name for r in results} == {"exp_a", "exp_b"}

    def test_predictions_jsonl_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        for r in results:
            assert r.predictions_path.exists()

    def test_report_dir_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        for r in results:
            assert r.report_dir.exists()
            assert (r.report_dir / "summary.json").exists()

    def test_comparison_csv_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert (config.output_dir / "comparison.csv").exists()

    def test_comparison_md_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert (config.output_dir / "comparison.md").exists()

    def test_comparison_csv_has_one_row_per_experiment(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        with (config.output_dir / "comparison.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2

    def test_max_cases_limits_predictions(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path, max_cases=2)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        for r in results:
            preds = load_jsonl(r.predictions_path)
            assert len(preds) <= 2

    def test_skip_existing_predictions(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path,
                              experiments=[{"name": "exp_a", "top_k": 5,
                                            "doc_type": None, "filters": {}}])

        # First run
        call_count = [0]
        original_factory = _adapter_factory(cases)

        def counting_factory(name: str):
            call_count[0] += 1
            return original_factory(name)

        run_comparison(config, adapter_factory=counting_factory, skip_existing=True)
        first_count = call_count[0]

        # Second run — predictions already complete, adapter should not be called
        run_comparison(config, adapter_factory=counting_factory, skip_existing=True)
        assert call_count[0] == first_count  # no new adapter calls

    def test_result_row_has_all_comparison_columns(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.experiments import _COMPARISON_COLUMNS
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        for r in results:
            for col in _COMPARISON_COLUMNS:
                assert col in r.row

    def test_summary_has_overall_key(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        for r in results:
            assert "overall" in r.summary

    def test_hit_higher_with_hits_than_misses(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config_hit = _make_config(tmp_path / "hit", dataset_path,
                                  experiments=[{"name": "hit", "top_k": 10,
                                                "doc_type": None, "filters": {}}])
        config_miss = _make_config(tmp_path / "miss", dataset_path,
                                   experiments=[{"name": "miss", "top_k": 10,
                                                 "doc_type": None, "filters": {}}])
        results_hit = run_comparison(config_hit, adapter_factory=_adapter_factory(cases, hit=True))
        results_miss = run_comparison(config_miss, adapter_factory=_adapter_factory(cases, hit=False))
        hit_val = results_hit[0].row.get("hit@10", 0)
        miss_val = results_miss[0].row.get("hit@10", 0)
        assert hit_val > miss_val


# ---------------------------------------------------------------------------
# Charts (matplotlib required)
# ---------------------------------------------------------------------------

class TestComparisonCharts:
    @pytest.fixture(autouse=True)
    def require_matplotlib(self):
        pytest.importorskip("matplotlib")

    def test_comparison_metrics_png_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert (config.output_dir / "comparison_metrics.png").exists()

    def test_comparison_latency_png_created(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert (config.output_dir / "comparison_latency.png").exists()

    def test_pngs_are_non_empty(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        run_comparison(config, adapter_factory=_adapter_factory(cases))
        for name in ("comparison_metrics.png", "comparison_latency.png"):
            p = config.output_dir / name
            assert p.stat().st_size > 1000, f"{name} looks empty"

    def test_chart_failure_does_not_crash(self, tmp_path: Path, monkeypatch) -> None:
        from mcp_server.rag_eval import experiments as exp_mod

        monkeypatch.setattr(exp_mod, "_chart_comparison_metrics",
                            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))

        dataset_path = _write_dataset(tmp_path)
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        config = _make_config(tmp_path, dataset_path)
        # Must not raise
        results = run_comparison(config, adapter_factory=_adapter_factory(cases))
        assert len(results) == 2
        assert (config.output_dir / "comparison.csv").exists()


# ---------------------------------------------------------------------------
# CLI compare command
# ---------------------------------------------------------------------------

class TestCliCompare:
    def _write_config(self, tmp_path: Path, dataset_path: Path) -> Path:
        cfg = {
            "dataset_path": str(dataset_path),
            "output_dir": str(tmp_path / "experiments"),
            "k_values": [1, 3, 5, 10],
            "experiments": [
                {"name": "exp_a", "top_k": 5, "doc_type": None, "filters": {}},
            ],
        }
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg), encoding="utf-8")
        return p

    def test_compare_subcommand_in_parser(self) -> None:
        from mcp_server.rag_eval.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["compare", "--config", "config.json"])
        assert args.command == "compare"
        assert args.config == "config.json"

    def test_missing_config_exits(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.cli import main
        with pytest.raises(SystemExit):
            main(["compare", "--config", str(tmp_path / "missing.json")])

    def test_config_without_index_dir_exits(self, tmp_path: Path) -> None:
        dataset_path = _write_dataset(tmp_path)
        config_path = self._write_config(tmp_path, dataset_path)
        from mcp_server.rag_eval.cli import main
        with pytest.raises(SystemExit):
            main(["compare", "--config", str(config_path)])
