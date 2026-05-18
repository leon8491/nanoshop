"""Run an evaluation: load EvalCase JSONL, call RAG search, write EvalPrediction JSONL.

Supports incremental writing and resume (skips eval_ids already in output file).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from mcp_server.rag_eval.adapter import BaseRAGAdapter
from mcp_server.rag_eval.schemas import EvalCase, EvalPrediction, load_jsonl, write_jsonl


def _load_done_ids(output_path: Path) -> set[str]:
    """Return the set of eval_ids already written to output_path."""
    if not output_path.exists():
        return set()
    try:
        records = load_jsonl(output_path)
        return {r["eval_id"] for r in records if "eval_id" in r}
    except Exception:
        return set()


def run_eval(
    cases: list[EvalCase],
    adapter: BaseRAGAdapter,
    output_path: Path,
    experiment_name: str,
    top_k: int = 5,
    doc_type: str | None = None,
    max_cases: int | None = None,
) -> list[EvalPrediction]:
    """Run evaluation and write predictions incrementally to output_path.

    Skips eval_ids already present in output_path (resume support).
    Continues on per-case errors — errors are recorded in EvalPrediction.error.

    Returns the list of EvalPrediction objects written in this run.
    """
    done_ids = _load_done_ids(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pending = [c for c in cases if c.eval_id not in done_ids]
    if max_cases is not None:
        pending = pending[:max_cases]

    predictions: list[EvalPrediction] = []

    with output_path.open("a", encoding="utf-8") as fh:
        import json
        for case in pending:
            try:
                pred = adapter.search(
                    case=case,
                    top_k=top_k,
                    doc_type=doc_type,
                    experiment_name=experiment_name,
                )
            except Exception as exc:
                pred = EvalPrediction(
                    eval_id=case.eval_id,
                    query=case.query,
                    task_type=case.task_type,
                    experiment_name=experiment_name,
                    top_k=top_k,
                    error=str(exc),
                )
            fh.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            predictions.append(pred)

    return predictions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run RAG evaluation against a persisted index.",
    )
    parser.add_argument("--dataset-path", required=True,
                        help="Path to EvalCase JSONL file.")
    parser.add_argument("--output-path", required=True,
                        help="Path to write EvalPrediction JSONL (appended, resume-safe).")
    parser.add_argument("--index-dir", required=True,
                        help="Path to the persisted RAG index directory.")
    parser.add_argument("--experiment-name", required=True,
                        help="Label for this experiment run.")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of results to retrieve per query.")
    parser.add_argument("--doc-type", default=None,
                        help="Override doc_type for all queries (e.g. 'offer', 'brand', 'all').")
    parser.add_argument("--max-cases", type=int, default=None,
                        help="Limit number of cases to evaluate (after skipping done ones).")
    args = parser.parse_args(argv)

    from mcp_server.rag_eval.adapter import ProductionRAGAdapter

    dataset_path = Path(args.dataset_path)
    output_path = Path(args.output_path)

    raw = load_jsonl(dataset_path)
    cases = [EvalCase.from_dict(r) for r in raw]
    print(f"Loaded {len(cases)} cases from {dataset_path}", file=sys.stderr)

    done_ids = _load_done_ids(output_path)
    if done_ids:
        print(f"Skipping {len(done_ids)} already-evaluated cases.", file=sys.stderr)

    adapter = ProductionRAGAdapter.from_index_dir(args.index_dir)

    predictions = run_eval(
        cases=cases,
        adapter=adapter,
        output_path=output_path,
        experiment_name=args.experiment_name,
        top_k=args.top_k,
        doc_type=args.doc_type,
        max_cases=args.max_cases,
    )

    errors = sum(1 for p in predictions if p.error)
    print(
        f"Done. Wrote {len(predictions)} predictions "
        f"({errors} errors) to {output_path}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
