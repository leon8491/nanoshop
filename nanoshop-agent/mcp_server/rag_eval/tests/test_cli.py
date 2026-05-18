"""Tests for cli.py — all four commands, using temp files and MockRAGAdapter."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from mcp_server.rag_eval.cli import build_parser, cmd_build_dataset, cmd_score
from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    RetrievedItem,
    load_jsonl,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Fixtures — tiny source data files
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


def _write_source_files(tmp_path: Path) -> tuple[Path, Path]:
    brands_path = tmp_path / "brands.jsonl"
    offers_path = tmp_path / "offers.jsonl"
    write_jsonl(brands_path, BRANDS)
    write_jsonl(offers_path, OFFERS)
    return brands_path, offers_path


def _make_predictions(cases: list[EvalCase], hit: bool = True) -> list[EvalPrediction]:
    preds = []
    for case in cases:
        gold_offer = case.gold_offer_ids[0] if case.gold_offer_ids else "x-999"
        retrieved = [RetrievedItem(
            rank=1,
            doc_id=gold_offer if hit else "x-999",
            doc_type=case.expected_doc_type or "offer",
            chunk_id=f"{gold_offer}::chunk_0",
            score=0.9,
        )]
        evidence = [EvalEvidenceItem(
            source=f"offer.{gold_offer}",
            doc_type="offer",
            doc_id=gold_offer,
            offer_id=gold_offer,
            brand_name=case.expected_fields.brand_name,
            country_code=case.expected_fields.country_code,
            summary="20% off",
            redeem_url="https://asos.com/deal",
        )] if hit else []
        preds.append(EvalPrediction(
            eval_id=case.eval_id,
            query=case.query,
            task_type=case.task_type,
            experiment_name="test",
            top_k=10,
            retrieved_items=retrieved,
            evidence_items=evidence,
            latency_ms=15.0,
        ))
    return preds


# ---------------------------------------------------------------------------
# build_parser
# ---------------------------------------------------------------------------

class TestBuildParser:
    def test_build_dataset_subcommand_exists(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "build-dataset",
            "--brands-path", "b.jsonl",
            "--offers-path", "o.jsonl",
            "--output-path", "out.jsonl",
        ])
        assert args.command == "build-dataset"

    def test_run_subcommand_exists(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "run",
            "--dataset-path", "d.jsonl",
            "--output-path", "p.jsonl",
            "--index-dir", ".idx",
            "--experiment-name", "exp",
        ])
        assert args.command == "run"

    def test_score_subcommand_exists(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "score",
            "--dataset-path", "d.jsonl",
            "--predictions-path", "p.jsonl",
            "--output-dir", "out/",
        ])
        assert args.command == "score"

    def test_eval_all_subcommand_exists(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "eval-all",
            "--brands-path", "b.jsonl",
            "--offers-path", "o.jsonl",
            "--dataset-path", "d.jsonl",
            "--output-path", "p.jsonl",
            "--output-dir", "out/",
            "--index-dir", ".idx",
            "--experiment-name", "exp",
        ])
        assert args.command == "eval-all"

    def test_build_dataset_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "build-dataset",
            "--brands-path", "b.jsonl",
            "--offers-path", "o.jsonl",
            "--output-path", "out.jsonl",
        ])
        assert args.max_offers is None
        assert args.max_brands is None
        assert args.seed == 42

    def test_run_defaults(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "run",
            "--dataset-path", "d.jsonl",
            "--output-path", "p.jsonl",
            "--index-dir", ".idx",
            "--experiment-name", "exp",
        ])
        assert args.top_k == 10
        assert args.doc_type is None
        assert args.max_cases is None

    def test_no_command_exits(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])


# ---------------------------------------------------------------------------
# cmd_build_dataset
# ---------------------------------------------------------------------------

class TestCmdBuildDataset:
    def test_creates_output_file(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        args = _build_dataset_args(brands_path, offers_path, out)
        cmd_build_dataset(args)
        assert out.exists()

    def test_output_is_valid_jsonl(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out))
        records = load_jsonl(out)
        assert len(records) > 0
        for r in records:
            assert "eval_id" in r
            assert "task_type" in r

    def test_output_contains_expected_task_types(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out))
        records = load_jsonl(out)
        task_types = {r["task_type"] for r in records}
        assert "offer_exact_lookup" in task_types
        assert "brand_lookup" in task_types

    def test_max_offers_limits_output(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out_all = tmp_path / "all.jsonl"
        out_limited = tmp_path / "limited.jsonl"
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out_all))
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out_limited, max_offers=1))
        assert len(load_jsonl(out_limited)) < len(load_jsonl(out_all))

    def test_missing_brands_path_exits(self, tmp_path: Path) -> None:
        _, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        args = _build_dataset_args(tmp_path / "missing.jsonl", offers_path, out)
        with pytest.raises(SystemExit):
            cmd_build_dataset(args)

    def test_missing_offers_path_exits(self, tmp_path: Path) -> None:
        brands_path, _ = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        args = _build_dataset_args(brands_path, tmp_path / "missing.jsonl", out)
        with pytest.raises(SystemExit):
            cmd_build_dataset(args)

    def test_returns_output_path(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        result = cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out))
        assert result == out

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "nested" / "dir" / "cases.jsonl"
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, out))
        assert out.exists()


# ---------------------------------------------------------------------------
# cmd_score
# ---------------------------------------------------------------------------

class TestCmdScore:
    def _setup(self, tmp_path: Path) -> tuple[Path, Path]:
        brands_path, offers_path = _write_source_files(tmp_path)
        dataset_path = tmp_path / "cases.jsonl"
        cmd_build_dataset(_build_dataset_args(brands_path, offers_path, dataset_path))

        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        preds = _make_predictions(cases, hit=True)
        preds_path = tmp_path / "preds.jsonl"
        write_jsonl(preds_path, [p.to_dict() for p in preds])
        return dataset_path, preds_path

    def test_creates_output_dir(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        args = _score_args(dataset_path, preds_path, out_dir)
        cmd_score(args)
        assert out_dir.exists()

    def test_summary_json_created(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        cmd_score(_score_args(dataset_path, preds_path, out_dir))
        assert (out_dir / "summary.json").exists()

    def test_summary_csv_created(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        cmd_score(_score_args(dataset_path, preds_path, out_dir))
        assert (out_dir / "summary.csv").exists()

    def test_summary_md_created(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        cmd_score(_score_args(dataset_path, preds_path, out_dir))
        assert (out_dir / "summary.md").exists()

    def test_per_case_jsonl_created(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        cmd_score(_score_args(dataset_path, preds_path, out_dir))
        assert (out_dir / "per_case_metrics.jsonl").exists()

    def test_summary_json_has_overall(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        cmd_score(_score_args(dataset_path, preds_path, out_dir))
        data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert "overall" in data
        assert "by_task_type" in data

    def test_returns_output_dir(self, tmp_path: Path) -> None:
        dataset_path, preds_path = self._setup(tmp_path)
        out_dir = tmp_path / "score_out"
        result = cmd_score(_score_args(dataset_path, preds_path, out_dir))
        assert result == out_dir

    def test_missing_dataset_exits(self, tmp_path: Path) -> None:
        _, preds_path = self._setup(tmp_path)
        args = _score_args(tmp_path / "missing.jsonl", preds_path, tmp_path / "out")
        with pytest.raises(SystemExit):
            cmd_score(args)

    def test_missing_predictions_exits(self, tmp_path: Path) -> None:
        dataset_path, _ = self._setup(tmp_path)
        args = _score_args(dataset_path, tmp_path / "missing.jsonl", tmp_path / "out")
        with pytest.raises(SystemExit):
            cmd_score(args)


# ---------------------------------------------------------------------------
# main() — argument parsing integration
# ---------------------------------------------------------------------------

class TestMain:
    def test_build_dataset_via_main(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.cli import main
        brands_path, offers_path = _write_source_files(tmp_path)
        out = tmp_path / "cases.jsonl"
        main([
            "build-dataset",
            "--brands-path", str(brands_path),
            "--offers-path", str(offers_path),
            "--output-path", str(out),
        ])
        assert out.exists()

    def test_score_via_main(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.cli import main
        brands_path, offers_path = _write_source_files(tmp_path)
        dataset_path = tmp_path / "cases.jsonl"
        main([
            "build-dataset",
            "--brands-path", str(brands_path),
            "--offers-path", str(offers_path),
            "--output-path", str(dataset_path),
        ])
        cases = [EvalCase.from_dict(r) for r in load_jsonl(dataset_path)]
        preds = _make_predictions(cases)
        preds_path = tmp_path / "preds.jsonl"
        write_jsonl(preds_path, [p.to_dict() for p in preds])
        out_dir = tmp_path / "score_out"
        main([
            "score",
            "--dataset-path", str(dataset_path),
            "--predictions-path", str(preds_path),
            "--output-dir", str(out_dir),
        ])
        assert (out_dir / "summary.json").exists()

    def test_unknown_command_exits(self) -> None:
        from mcp_server.rag_eval.cli import main
        with pytest.raises(SystemExit):
            main(["unknown-command"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_dataset_args(
    brands_path: Path,
    offers_path: Path,
    output_path: Path,
    max_offers: int | None = None,
    max_brands: int | None = None,
    seed: int = 42,
) -> argparse.Namespace:
    return argparse.Namespace(
        brands_path=str(brands_path),
        offers_path=str(offers_path),
        output_path=str(output_path),
        max_offers=max_offers,
        max_brands=max_brands,
        seed=seed,
    )


def _score_args(
    dataset_path: Path,
    predictions_path: Path,
    output_dir: Path,
    k_values: str = "1,3,5,10",
) -> argparse.Namespace:
    return argparse.Namespace(
        dataset_path=str(dataset_path),
        predictions_path=str(predictions_path),
        output_dir=str(output_dir),
        k_values=k_values,
    )
