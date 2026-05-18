"""Generate JSON, CSV, Markdown, and PNG reports from AggregateMetrics."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_server.rag_eval.schemas import AggregateMetrics, QueryMetrics

if TYPE_CHECKING:
    from mcp_server.rag_eval.metrics import CaseMetrics


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def write_json(metrics: AggregateMetrics, path: Path | str) -> Path:
    """Write full metrics (aggregate + per-query) to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = metrics.to_dict()
    payload["per_query"] = [_query_metrics_to_dict(m) for m in metrics.per_query]

    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def write_csv(metrics: AggregateMetrics, path: Path | str) -> Path:
    """Write per-query metrics to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics.per_query:
        path.write_text("", encoding="utf-8")
        return path

    fieldnames = list(_query_metrics_to_dict(metrics.per_query[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics.per_query:
            writer.writerow(_query_metrics_to_dict(m))
    return path


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def write_markdown(metrics: AggregateMetrics, path: Path | str) -> Path:
    """Write a human-readable Markdown report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append(f"# RAG Evaluation Report — {metrics.run_id}\n")
    lines.append(f"**Dataset:** {metrics.dataset_name}  ")
    lines.append(f"**Queries:** {metrics.n_queries}  ")
    if metrics.n_errors:
        lines.append(f"**Errors:** {metrics.n_errors}  ")
    lines.append("")

    lines.append("## Aggregate Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    agg = metrics.to_dict()
    skip = {"run_id", "dataset_name", "n_queries", "n_errors"}
    for k, v in agg.items():
        if k in skip:
            continue
        label = k.replace("_", " ").title()
        lines.append(f"| {label} | {v} |")
    lines.append("")

    lines.append("## Per-Query Results\n")
    lines.append("| Query ID | Query | Expected | Top-1 ✓ | Top-3 ✓ | P@K | MRR | Latency ms |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in metrics.per_query:
        top1 = "✓" if m.top1_correct else "✗"
        top3 = "✓" if m.top3_correct else "✗"
        err = f" ⚠ {m.error}" if m.error else ""
        query_display = m.query[:50] + "…" if len(m.query) > 50 else m.query
        lines.append(
            f"| {m.query_id} | {query_display}{err} | {m.expected_doc_type} "
            f"| {top1} | {top3} | {m.doc_type_precision_at_k:.2f} "
            f"| {m.reciprocal_rank:.2f} | {m.latency_ms:.1f} |"
        )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# PNG charts (matplotlib)
# ---------------------------------------------------------------------------

def write_charts(metrics: AggregateMetrics, output_dir: Path | str) -> list[Path]:
    """Write PNG charts to output_dir. Returns list of created file paths.

    Requires matplotlib. If not installed, raises ImportError with a clear message.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")           # non-interactive backend, safe in scripts
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for chart generation.\n"
            "Install it with: pip install matplotlib"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # --- Chart 1: Aggregate metric bar chart ---
    agg_keys = [
        "top1_accuracy",
        "top3_accuracy",
        "mean_doc_type_precision_at_k",
        "mean_reciprocal_rank",
    ]
    agg_vals = [getattr(metrics, k) for k in agg_keys]
    labels = ["Top-1 Acc", "Top-3 Acc", "P@K", "MRR"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, agg_vals, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"Aggregate Metrics — {metrics.run_id}")
    for bar, val in zip(bars, agg_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9,
        )
    fig.tight_layout()
    p = output_dir / "aggregate_metrics.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    created.append(p)

    # --- Chart 2: Per-query top-1 correctness ---
    if metrics.per_query:
        qids = [m.query_id for m in metrics.per_query]
        correct = [1 if m.top1_correct else 0 for m in metrics.per_query]
        colors = ["#55A868" if c else "#C44E52" for c in correct]

        fig, ax = plt.subplots(figsize=(max(6, len(qids) * 0.7), 3.5))
        ax.bar(qids, correct, color=colors)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["✗", "✓"])
        ax.set_xlabel("Query ID")
        ax.set_title("Top-1 Doc-Type Correctness per Query")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        p = output_dir / "per_query_top1.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        created.append(p)

    # --- Chart 3: Latency distribution ---
    latencies = [m.latency_ms for m in metrics.per_query]
    if latencies:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(latencies, bins=min(10, len(latencies)), color="#4C72B0", edgecolor="white")
        ax.axvline(metrics.mean_latency_ms, color="#C44E52", linestyle="--", label=f"mean {metrics.mean_latency_ms:.1f} ms")
        ax.axvline(metrics.p95_latency_ms, color="#DD8452", linestyle=":", label=f"p95 {metrics.p95_latency_ms:.1f} ms")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Count")
        ax.set_title("Query Latency Distribution")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = output_dir / "latency_distribution.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        created.append(p)

    return created


# ---------------------------------------------------------------------------
# Convenience: write all formats at once
# ---------------------------------------------------------------------------

def write_all(
    metrics: AggregateMetrics,
    output_dir: Path | str,
    run_id: str | None = None,
    include_charts: bool = True,
) -> dict[str, Path | list[Path]]:
    """Write JSON, CSV, Markdown, and optionally PNG charts to output_dir.

    Returns a dict mapping format name → path(s).
    """
    output_dir = Path(output_dir)
    stem = run_id or metrics.run_id

    paths: dict[str, Path | list[Path]] = {
        "json": write_json(metrics, output_dir / f"{stem}.json"),
        "csv": write_csv(metrics, output_dir / f"{stem}.csv"),
        "markdown": write_markdown(metrics, output_dir / f"{stem}.md"),
    }
    if include_charts:
        paths["charts"] = write_charts(metrics, output_dir / "charts")
    return paths


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _query_metrics_to_dict(m: QueryMetrics) -> dict:
    return {
        "query_id": m.query_id,
        "query": m.query,
        "expected_doc_type": m.expected_doc_type,
        "top1_correct": m.top1_correct,
        "top3_correct": m.top3_correct,
        "doc_type_precision_at_k": m.doc_type_precision_at_k,
        "reciprocal_rank": m.reciprocal_rank,
        "avg_score": m.avg_score,
        "evidence_count": m.evidence_count,
        "latency_ms": m.latency_ms,
        "error": m.error,
    }


# ===========================================================================
# New report layer — summary dict + list[CaseMetrics]
# ===========================================================================

_RETRIEVAL_CHART_KEYS = [
    "hit@1", "hit@3", "hit@5", "hit@10",
    "recall@10", "mrr@10", "ndcg@10",
]

_EVIDENCE_CHART_KEYS = [
    "evidence_hit",
    "evidence_has_summary",
    "evidence_has_redeem_url",
    "evidence_brand_name_match",
    "evidence_country_code_match",
]

_EVIDENCE_CHART_LABELS = [
    "Evidence Hit",
    "Has Summary",
    "Has Redeem URL",
    "Brand Name Match",
    "Country Code Match",
]


def write_report(
    summary: dict[str, Any],
    case_metrics: list["CaseMetrics"],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write all report files to output_dir.

    Files created:
      summary.json, summary.csv, summary.md, per_case_metrics.jsonl,
      metrics_bar.png, task_type_breakdown.png,
      evidence_metrics_bar.png, latency_hist.png

    Returns a dict mapping filename → Path for every file successfully written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    created: dict[str, Path] = {}

    created["summary.json"] = _write_summary_json(summary, output_dir / "summary.json")
    created["summary.csv"] = _write_summary_csv(summary, output_dir / "summary.csv")
    created["summary.md"] = _write_summary_md(summary, output_dir / "summary.md")
    created["per_case_metrics.jsonl"] = _write_per_case_jsonl(
        case_metrics, output_dir / "per_case_metrics.jsonl"
    )

    for filename, fn in (
        ("metrics_bar.png", _chart_metrics_bar),
        ("task_type_breakdown.png", _chart_task_type_breakdown),
        ("evidence_metrics_bar.png", _chart_evidence_bar),
        ("latency_hist.png", _chart_latency_hist),
    ):
        path = output_dir / filename
        try:
            result = fn(summary, case_metrics, path)
            if result is not None:
                created[filename] = result
        except Exception:
            pass  # never crash report generation because of a chart failure

    return created


# ---------------------------------------------------------------------------
# Text outputs
# ---------------------------------------------------------------------------

def _write_summary_json(summary: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return path


def _write_summary_csv(summary: dict[str, Any], path: Path) -> Path:
    """Write overall + per-task-type rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = summary.get("overall", {})
    by_task = summary.get("by_task_type", {})

    rows: list[dict[str, Any]] = [{"group": "all", **overall}]
    for task, metrics in sorted(by_task.items()):
        rows.append({"group": task, **metrics})

    if not rows:
        path.write_text("", encoding="utf-8")
        return path

    fieldnames = list(rows[0].keys())
    # ensure all rows have the same keys
    for row in rows[1:]:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_summary_md(summary: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = summary.get("overall", {})
    by_task = summary.get("by_task_type", {})

    lines: list[str] = ["# RAG Evaluation Report\n"]

    # Overall table
    lines.append("## Overall Metrics\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for k, v in overall.items():
        if k == "group":
            continue
        label = k.replace("_", " ").replace("@", " @ ")
        lines.append(f"| {label} | {v} |")
    lines.append("")

    # Per-task-type table
    if by_task:
        lines.append("## Metrics by Task Type\n")
        task_keys = [k for k in next(iter(by_task.values())).keys()
                     if k not in ("group",)]
        header = "| Task Type | " + " | ".join(task_keys) + " |"
        sep = "|---|" + "---|" * len(task_keys)
        lines.append(header)
        lines.append(sep)
        for task, metrics in sorted(by_task.items()):
            vals = " | ".join(str(metrics.get(k, "")) for k in task_keys)
            lines.append(f"| {task} | {vals} |")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_per_case_jsonl(case_metrics: list["CaseMetrics"], path: Path) -> Path:
    from mcp_server.rag_eval.schemas import write_jsonl
    write_jsonl(path, [m.to_dict() for m in case_metrics])
    return path


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _get_plt():
    """Import matplotlib and return pyplot. Raises ImportError if unavailable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _chart_metrics_bar(
    summary: dict[str, Any],
    case_metrics: list["CaseMetrics"],
    path: Path,
) -> Path | None:
    overall = summary.get("overall", {})
    keys = [k for k in _RETRIEVAL_CHART_KEYS if k in overall]
    if not keys:
        return None

    plt = _get_plt()
    vals = [overall[k] for k in keys]
    labels = [k.replace("@", "@") for k in keys]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(labels, vals, color="#4C72B0")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Metrics (overall)")
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8,
        )
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _chart_task_type_breakdown(
    summary: dict[str, Any],
    case_metrics: list["CaseMetrics"],
    path: Path,
) -> Path | None:
    by_task = summary.get("by_task_type", {})
    if not by_task:
        return None

    tasks = sorted(by_task.keys())
    vals = [by_task[t].get("hit@10", 0.0) for t in tasks]

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(max(6, len(tasks) * 1.2), 4))
    bars = ax.bar(tasks, vals, color="#55A868")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("hit@10")
    ax.set_title("hit@10 by Task Type")
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8,
        )
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _chart_evidence_bar(
    summary: dict[str, Any],
    case_metrics: list["CaseMetrics"],
    path: Path,
) -> Path | None:
    overall = summary.get("overall", {})
    keys = [k for k in _EVIDENCE_CHART_KEYS if k in overall]
    if not keys:
        return None

    labels = [_EVIDENCE_CHART_LABELS[_EVIDENCE_CHART_KEYS.index(k)] for k in keys]
    vals = [overall[k] for k in keys]

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, vals, color="#C44E52")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Evidence Metrics (overall)")
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8,
        )
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _chart_latency_hist(
    summary: dict[str, Any],
    case_metrics: list["CaseMetrics"],
    path: Path,
) -> Path | None:
    latencies = [
        m.latency_ms for m in case_metrics
        if m.error is None and m.latency_ms is not None
    ]
    if not latencies:
        return None

    overall = summary.get("overall", {})
    mean_lat = overall.get("mean_latency_ms", 0.0)
    p95_lat = overall.get("p95_latency_ms", 0.0)

    plt = _get_plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(latencies, bins=min(20, len(latencies)), color="#4C72B0", edgecolor="white")
    if mean_lat:
        ax.axvline(mean_lat, color="#C44E52", linestyle="--",
                   label=f"mean {mean_lat:.1f} ms")
    if p95_lat:
        ax.axvline(p95_lat, color="#DD8452", linestyle=":",
                   label=f"p95 {p95_lat:.1f} ms")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Latency Distribution (successful cases)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
