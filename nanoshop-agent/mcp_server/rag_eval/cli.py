"""Command-line interface for the RAG evaluation package.

Commands:
  build-dataset   Build EvalCase JSONL from brands/offers source data.
  run             Run RAG search against a dataset and write predictions JSONL.
  score           Compute metrics from a dataset + predictions pair.
  eval-all        Run build-dataset → run → score in sequence.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parents[1]   # nanoshop-agent/
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))


# ---------------------------------------------------------------------------
# build-dataset
# ---------------------------------------------------------------------------

def cmd_build_dataset(args: argparse.Namespace) -> Path:
    from mcp_server.rag_eval.dataset_builder import build_eval_cases
    from mcp_server.rag_eval.schemas import write_jsonl

    brands_path = Path(args.brands_path)
    offers_path = Path(args.offers_path)
    output_path = Path(args.output_path)

    _check_exists(brands_path, "--brands-path")
    _check_exists(offers_path, "--offers-path")

    print(f"Building dataset from {brands_path} + {offers_path} …")
    cases = build_eval_cases(
        brands_path=brands_path,
        offers_path=offers_path,
        max_offers=args.max_offers,
        max_brands=args.max_brands,
        seed=args.seed,
    )

    by_type: dict[str, int] = {}
    for c in cases:
        by_type[c.task_type] = by_type.get(c.task_type, 0) + 1

    write_jsonl(output_path, [c.to_dict() for c in cases])

    print(f"  {len(cases)} cases written to {output_path}")
    for task, n in sorted(by_type.items()):
        print(f"    {task}: {n}")
    return output_path


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> Path:
    from mcp_server.rag_eval.adapter import ProductionRAGAdapter
    from mcp_server.rag_eval.runner import run_eval
    from mcp_server.rag_eval.schemas import EvalCase, load_jsonl

    dataset_path = Path(args.dataset_path)
    output_path = Path(args.output_path)
    index_dir = Path(args.index_dir)

    _check_exists(dataset_path, "--dataset-path")
    _check_exists(index_dir, "--index-dir")

    raw = load_jsonl(dataset_path)
    cases = [EvalCase.from_dict(r) for r in raw]
    print(f"Loaded {len(cases)} cases from {dataset_path}")

    # Report already-done count before loading the (slow) index
    if output_path.exists():
        from mcp_server.rag_eval.runner import _load_done_ids
        done = _load_done_ids(output_path)
        if done:
            print(f"  Skipping {len(done)} already-evaluated cases (resume).")

    print(f"Loading RAG index from {index_dir} …")
    adapter = ProductionRAGAdapter.from_index_dir(index_dir)

    print(f"Running evaluation (top_k={args.top_k}, experiment={args.experiment_name}) …")
    predictions = run_eval(
        cases=cases,
        adapter=adapter,
        output_path=output_path,
        experiment_name=args.experiment_name,
        top_k=args.top_k,
        doc_type=args.doc_type or None,
        max_cases=args.max_cases,
    )

    errors = sum(1 for p in predictions if p.error)
    print(f"  {len(predictions)} predictions written to {output_path}")
    if errors:
        print(f"  {errors} errors recorded (see 'error' field in predictions JSONL)")
    return output_path


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

def cmd_score(args: argparse.Namespace) -> Path:
    from mcp_server.rag_eval.metrics import compute_metrics_from_files
    from mcp_server.rag_eval.report import write_report

    dataset_path = Path(args.dataset_path)
    predictions_path = Path(args.predictions_path)
    output_dir = Path(args.output_dir)

    _check_exists(dataset_path, "--dataset-path")
    _check_exists(predictions_path, "--predictions-path")

    print(f"Scoring {predictions_path} against {dataset_path} …")
    per_case_path = output_dir / "per_case_metrics.jsonl"
    case_metrics, summary = compute_metrics_from_files(
        dataset_path=dataset_path,
        predictions_path=predictions_path,
        per_case_output=per_case_path,
    )

    overall = summary.get("overall", {})
    n = overall.get("n_cases", len(case_metrics))
    n_err = overall.get("n_errors", 0)
    print(f"  {n} cases scored ({n_err} errors)")

    created = write_report(summary, case_metrics, output_dir)
    print(f"  Reports written to {output_dir}/")
    for name, path in sorted(created.items()):
        print(f"    {path}")

    _print_summary_table(overall, summary.get("by_task_type", {}))
    return output_dir


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def cmd_compare(args: argparse.Namespace) -> None:
    from mcp_server.rag_eval.adapter import ProductionRAGAdapter
    from mcp_server.rag_eval.experiments import load_config, run_comparison

    config_path = Path(args.config)
    _check_exists(config_path, "--config")

    config = load_config(config_path)

    if config.index_dir is None:
        print("error: config must include 'index_dir' for production runs.", file=sys.stderr)
        sys.exit(1)

    index_dir = config.index_dir
    _check_exists(index_dir, "config.index_dir")
    _check_exists(config.dataset_path, "config.dataset_path")

    print(f"Config: {config_path}")
    print(f"Dataset: {config.dataset_path}")
    print(f"Output dir: {config.output_dir}")
    print(f"Experiments: {[e.name for e in config.experiments]}")

    def adapter_factory(_experiment_name: str):
        return ProductionRAGAdapter.from_index_dir(index_dir)

    run_comparison(config, adapter_factory=adapter_factory)


# ---------------------------------------------------------------------------
# eval-all
# ---------------------------------------------------------------------------

def cmd_eval_all(args: argparse.Namespace) -> None:
    # Step 1: build-dataset
    build_args = argparse.Namespace(
        brands_path=args.brands_path,
        offers_path=args.offers_path,
        output_path=args.dataset_path,
        max_offers=args.max_offers,
        max_brands=args.max_brands,
        seed=args.seed,
    )
    print("\n[1/3] build-dataset")
    cmd_build_dataset(build_args)

    # Step 2: run
    run_args = argparse.Namespace(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        index_dir=args.index_dir,
        experiment_name=args.experiment_name,
        top_k=args.top_k,
        doc_type=args.doc_type,
        max_cases=args.max_cases,
    )
    print("\n[2/3] run")
    cmd_run(run_args)

    # Step 3: score
    score_args = argparse.Namespace(
        dataset_path=args.dataset_path,
        predictions_path=args.output_path,
        output_dir=args.output_dir,
        k_values=args.k_values,
    )
    print("\n[3/3] score")
    cmd_score(score_args)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_exists(path: Path, flag: str) -> None:
    if not path.exists():
        print(f"error: {flag} path not found: {path}", file=sys.stderr)
        sys.exit(1)


def _print_summary_table(overall: dict, by_task: dict) -> None:
    k_vals = (1, 3, 5, 10)
    print()
    print("=" * 56)
    print("  Overall")
    print(f"    cases       : {overall.get('n_cases', '?')}  "
          f"(errors: {overall.get('n_errors', '?')})")
    for k in k_vals:
        hit = overall.get(f"hit@{k}", "")
        ndcg = overall.get(f"ndcg@{k}", "")
        mrr = overall.get(f"mrr@{k}", "")
        if hit != "":
            print(f"    hit@{k:<2}      : {hit:.4f}   "
                  f"ndcg@{k:<2}: {ndcg:.4f}   mrr@{k:<2}: {mrr:.4f}")
    ev_hit = overall.get("evidence_hit", "")
    if ev_hit != "":
        print(f"    evidence_hit: {ev_hit:.4f}")
    lat = overall.get("mean_latency_ms", "")
    p95 = overall.get("p95_latency_ms", "")
    if lat != "":
        print(f"    latency     : mean {lat:.1f} ms  p95 {p95:.1f} ms")
    if by_task:
        print()
        print("  By task type (hit@10)")
        for task, m in sorted(by_task.items()):
            print(f"    {task:<30} {m.get('hit@10', 0):.4f}  "
                  f"(n={m.get('n_cases', '?')})")
    print("=" * 56)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mcp_server.rag_eval.cli",
        description="RAG evaluation toolkit for the nanoshop-agent ecommerce RAG system.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- build-dataset ----
    p_build = sub.add_parser(
        "build-dataset",
        help="Build EvalCase JSONL from brands/offers source data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_build.add_argument("--brands-path", required=True,
                         help="Path to brands JSONL or CSV.")
    p_build.add_argument("--offers-path", required=True,
                         help="Path to offers JSONL or CSV.")
    p_build.add_argument("--output-path", required=True,
                         help="Destination JSONL file for EvalCase records.")
    p_build.add_argument("--max-offers", type=int, default=None,
                         help="Limit number of offers sampled.")
    p_build.add_argument("--max-brands", type=int, default=None,
                         help="Limit number of brands sampled.")
    p_build.add_argument("--seed", type=int, default=42,
                         help="Random seed for sampling.")

    # ---- run ----
    p_run = sub.add_parser(
        "run",
        help="Run RAG search against a dataset and write predictions JSONL.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_run.add_argument("--dataset-path", required=True,
                       help="Path to EvalCase JSONL.")
    p_run.add_argument("--output-path", required=True,
                       help="Destination JSONL file for EvalPrediction records.")
    p_run.add_argument("--index-dir", required=True,
                       help="Path to the persisted RAG index directory.")
    p_run.add_argument("--experiment-name", required=True,
                       help="Label for this experiment (stored in every prediction).")
    p_run.add_argument("--top-k", type=int, default=10,
                       help="Number of results to retrieve per query.")
    p_run.add_argument("--doc-type", default=None,
                       choices=["brand", "offer", "all"],
                       help="Override doc_type for all queries.")
    p_run.add_argument("--max-cases", type=int, default=None,
                       help="Limit number of cases evaluated (after skipping done ones).")

    # ---- score ----
    p_score = sub.add_parser(
        "score",
        help="Compute metrics from a dataset + predictions pair and write reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_score.add_argument("--dataset-path", required=True,
                         help="Path to EvalCase JSONL.")
    p_score.add_argument("--predictions-path", required=True,
                         help="Path to EvalPrediction JSONL.")
    p_score.add_argument("--output-dir", required=True,
                         help="Directory to write report files.")
    p_score.add_argument("--k-values", default="1,3,5,10",
                         help="Comma-separated k values (informational; metrics always use 1,3,5,10).")

    # ---- eval-all ----
    p_all = sub.add_parser(
        "eval-all",
        help="Run build-dataset → run → score in sequence.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_all.add_argument("--brands-path", required=True,
                       help="Path to brands JSONL or CSV.")
    p_all.add_argument("--offers-path", required=True,
                       help="Path to offers JSONL or CSV.")
    p_all.add_argument("--dataset-path", required=True,
                       help="Intermediate EvalCase JSONL path.")
    p_all.add_argument("--output-path", required=True,
                       help="Intermediate EvalPrediction JSONL path.")
    p_all.add_argument("--output-dir", required=True,
                       help="Directory to write final report files.")
    p_all.add_argument("--index-dir", required=True,
                       help="Path to the persisted RAG index directory.")
    p_all.add_argument("--experiment-name", required=True,
                       help="Label for this experiment.")
    p_all.add_argument("--top-k", type=int, default=10,
                       help="Number of results to retrieve per query.")
    p_all.add_argument("--doc-type", default=None,
                       choices=["brand", "offer", "all"],
                       help="Override doc_type for all queries.")
    p_all.add_argument("--max-cases", type=int, default=None,
                       help="Limit number of cases evaluated.")
    p_all.add_argument("--max-offers", type=int, default=None,
                       help="Limit number of offers sampled.")
    p_all.add_argument("--max-brands", type=int, default=None,
                       help="Limit number of brands sampled.")
    p_all.add_argument("--seed", type=int, default=42,
                       help="Random seed for sampling.")
    p_all.add_argument("--k-values", default="1,3,5,10",
                       help="Comma-separated k values (informational).")

    # ---- compare ----
    p_compare = sub.add_parser(
        "compare",
        help="Run multiple experiments from a JSON config and produce comparison outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_compare.add_argument("--config", required=True,
                           help="Path to experiment config JSON file.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "build-dataset": cmd_build_dataset,
        "run": cmd_run,
        "score": cmd_score,
        "eval-all": cmd_eval_all,
        "compare": cmd_compare,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
