"""Experiment comparison: run multiple RAG configurations and compare their metrics.

Usage:
    from mcp_server.rag_eval.experiments import run_comparison, load_config

    config = load_config("config.json")
    results = run_comparison(config, adapter_factory=ProductionRAGAdapter.from_index_dir)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from mcp_server.rag_eval.metrics import compute_eval_metrics
from mcp_server.rag_eval.report import write_report
from mcp_server.rag_eval.runner import run_eval
from mcp_server.rag_eval.schemas import EvalCase, EvalPrediction, load_jsonl, write_jsonl

# Columns written to comparison outputs, in order.
_COMPARISON_COLUMNS = [
    "experiment_name",
    "hit@1",
    "hit@5",
    "hit@10",
    "recall@10",
    "mrr@10",
    "ndcg@10",
    "evidence_hit",
    "evidence_has_redeem_url",
    "mean_latency_ms",
    "p95_latency_ms",
    "error_rate",
]


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    name: str
    top_k: int = 10
    doc_type: str | None = None
    filters: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparisonConfig:
    dataset_path: Path
    output_dir: Path
    experiments: list[ExperimentConfig]
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    max_cases: int | None = None
    index_dir: Path | None = None   # required when using ProductionRAGAdapter


def load_config(path: Path | str) -> ComparisonConfig:
    """Load a ComparisonConfig from a JSON file."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    experiments = [
        ExperimentConfig(
            name=e["name"],
            top_k=e.get("top_k", 10),
            doc_type=e.get("doc_type"),
            filters=e.get("filters") or {},
        )
        for e in raw["experiments"]
    ]

    return ComparisonConfig(
        dataset_path=Path(raw["dataset_path"]),
        output_dir=Path(raw["output_dir"]),
        experiments=experiments,
        k_values=raw.get("k_values", [1, 3, 5, 10]),
        max_cases=raw.get("max_cases"),
        index_dir=Path(raw["index_dir"]) if raw.get("index_dir") else None,
    )


# ---------------------------------------------------------------------------
# Per-experiment result
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    name: str
    predictions_path: Path
    report_dir: Path
    summary: dict[str, Any]
    row: dict[str, Any]   # flat comparison row


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_comparison(
    config: ComparisonConfig,
    adapter_factory: Callable[[str], Any],
    *,
    skip_existing: bool = True,
) -> list[ExperimentResult]:
    """Run all experiments and produce per-experiment reports + comparison outputs.

    Args:
        config:          Loaded ComparisonConfig.
        adapter_factory: Callable that takes an experiment name and returns a
                         BaseRAGAdapter. Typically ProductionRAGAdapter.from_index_dir
                         partially applied with the index dir, or a MockRAGAdapter
                         factory for tests.
        skip_existing:   If True, skip prediction files that already exist and
                         contain the expected number of cases (resume support).

    Returns:
        List of ExperimentResult, one per experiment.
    """
    cases = _load_cases(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[ExperimentResult] = []
    for exp in config.experiments:
        print(f"\n[experiment] {exp.name}")
        result = _run_one(config, exp, cases, adapter_factory, skip_existing)
        results.append(result)
        _print_row(result.row)

    _write_comparison_outputs(results, config.output_dir)
    return results


def _load_cases(config: ComparisonConfig) -> list[EvalCase]:
    raw = load_jsonl(config.dataset_path)
    cases = [EvalCase.from_dict(r) for r in raw]
    if config.max_cases is not None:
        cases = cases[: config.max_cases]
    print(f"Dataset: {len(cases)} cases from {config.dataset_path}")
    return cases


def _run_one(
    config: ComparisonConfig,
    exp: ExperimentConfig,
    cases: list[EvalCase],
    adapter_factory: Callable[[str], Any],
    skip_existing: bool,
) -> ExperimentResult:
    exp_dir = config.output_dir / exp.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = exp_dir / "predictions.jsonl"

    # --- predictions ---
    if skip_existing and _predictions_complete(predictions_path, cases):
        print(f"  predictions already complete, loading from {predictions_path}")
        preds = [EvalPrediction.from_dict(r) for r in load_jsonl(predictions_path)]
    else:
        adapter = adapter_factory(exp.name)
        preds = run_eval(
            cases=cases,
            adapter=adapter,
            output_path=predictions_path,
            experiment_name=exp.name,
            top_k=exp.top_k,
            doc_type=exp.doc_type,
        )
        errors = sum(1 for p in preds if p.error)
        print(f"  {len(preds)} predictions written ({errors} errors)")

    # --- metrics + report ---
    case_metrics, summary = compute_eval_metrics(cases, preds)
    report_dir = exp_dir / "report"
    write_report(summary, case_metrics, report_dir)
    print(f"  report → {report_dir}/")

    row = _build_row(exp.name, summary)
    return ExperimentResult(
        name=exp.name,
        predictions_path=predictions_path,
        report_dir=report_dir,
        summary=summary,
        row=row,
    )


def _predictions_complete(path: Path, cases: list[EvalCase]) -> bool:
    """True if the predictions file exists and covers all case eval_ids."""
    if not path.exists():
        return False
    try:
        records = load_jsonl(path)
        existing_ids = {r.get("eval_id") for r in records}
        return all(c.eval_id in existing_ids for c in cases)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Comparison outputs
# ---------------------------------------------------------------------------

def _build_row(name: str, summary: dict[str, Any]) -> dict[str, Any]:
    overall = summary.get("overall", {})
    row: dict[str, Any] = {"experiment_name": name}
    for col in _COMPARISON_COLUMNS[1:]:
        row[col] = overall.get(col, "")
    return row


def _write_comparison_outputs(
    results: list[ExperimentResult],
    output_dir: Path,
) -> dict[str, Path]:
    rows = [r.row for r in results]
    created: dict[str, Path] = {}

    created["comparison.csv"] = _write_comparison_csv(rows, output_dir / "comparison.csv")
    created["comparison.md"] = _write_comparison_md(rows, output_dir / "comparison.md")

    for filename, fn in (
        ("comparison_metrics.png", _chart_comparison_metrics),
        ("comparison_latency.png", _chart_comparison_latency),
    ):
        path = output_dir / filename
        try:
            result = fn(rows, path)
            if result is not None:
                created[filename] = result
        except Exception:
            pass

    print(f"\nComparison outputs written to {output_dir}/")
    for name, path in sorted(created.items()):
        print(f"  {path}")
    return created


def _write_comparison_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COMPARISON_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_comparison_md(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "| " + " | ".join(_COMPARISON_COLUMNS) + " |"
    sep = "|" + "---|" * len(_COMPARISON_COLUMNS)
    lines = ["# Experiment Comparison\n", header, sep]
    for row in rows:
        vals = []
        for col in _COMPARISON_COLUMNS:
            v = row.get(col, "")
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Comparison charts
# ---------------------------------------------------------------------------

_METRIC_COLS = ["hit@1", "hit@5", "hit@10", "recall@10", "mrr@10", "ndcg@10", "evidence_hit"]
_LATENCY_COLS = ["mean_latency_ms", "p95_latency_ms"]
_COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _chart_comparison_metrics(
    rows: list[dict[str, Any]], path: Path
) -> Path | None:
    if not rows:
        return None
    metric_cols = [c for c in _METRIC_COLS if any(c in r for r in rows)]
    if not metric_cols:
        return None

    plt = _get_plt()
    import numpy as np

    n_metrics = len(metric_cols)
    n_exp = len(rows)
    x = np.arange(n_metrics)
    width = 0.8 / n_exp

    fig, ax = plt.subplots(figsize=(max(8, n_metrics * 1.4), 5))
    for i, row in enumerate(rows):
        vals = [float(row.get(c, 0) or 0) for c in metric_cols]
        offset = (i - n_exp / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["experiment_name"],
                      color=_COLORS[i % len(_COLORS)])
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, rotation=20, ha="right")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval & Evidence Metrics by Experiment")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _chart_comparison_latency(
    rows: list[dict[str, Any]], path: Path
) -> Path | None:
    if not rows:
        return None
    lat_cols = [c for c in _LATENCY_COLS if any(c in r for r in rows)]
    if not lat_cols:
        return None

    plt = _get_plt()
    import numpy as np

    n_cols = len(lat_cols)
    n_exp = len(rows)
    x = np.arange(n_cols)
    width = 0.8 / n_exp

    fig, ax = plt.subplots(figsize=(max(5, n_cols * 2), 4))
    for i, row in enumerate(rows):
        vals = [float(row.get(c, 0) or 0) for c in lat_cols]
        offset = (i - n_exp / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["experiment_name"],
                      color=_COLORS[i % len(_COLORS)])
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.5,
                        f"{val:.0f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(lat_cols, rotation=0)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency by Experiment")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _print_row(row: dict[str, Any]) -> None:
    parts = []
    for col in _COMPARISON_COLUMNS[1:]:
        v = row.get(col, "")
        parts.append(f"{col}={v:.4f}" if isinstance(v, float) else f"{col}={v}")
    print("  " + "  ".join(parts))
