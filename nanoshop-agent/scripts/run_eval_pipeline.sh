#!/usr/bin/env bash
# From nanoshop-agent/ in an activated Python environment.
# Set EVAL_DATASET_PATH to use an existing snapshot, SKIP_BUILD_INDEX=1 to reuse an index.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${KINDRED_DATASET_PATH:-${KINDRED_DATASET_DIR:-$ROOT/../../kindred-ecommerce-merchant-deals-dataset}}"
INDEX_DIR="${RAG_INDEX_DIR:-$ROOT/.rag_index}"
OUTPUTS="$ROOT/mcp_server/rag_eval/outputs"
MAX_CASES="${MAX_CASES:-200}"
[[ "$MAX_CASES" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_CASES must be a positive integer" >&2; exit 1; }
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Never append predictions from a different run or overwrite the shared snapshot.
mkdir -p "$OUTPUTS"
RUN="$(mktemp -d "$OUTPUTS/run.XXXXXXXX")"
echo "Run directory: $RUN"
if [[ "${SKIP_BUILD_INDEX:-0}" != 1 ]]; then
    build_args=()
    if [[ -n "${MAX_DOCS:-}" ]]; then
        build_args+=(--max-docs "$MAX_DOCS")
    fi
    python "$ROOT/scripts/build_rag_index.py" --dataset-path "$DATASET" \
        --index-dir "$INDEX_DIR" ${build_args[@]+"${build_args[@]}"}
fi

if [[ -n "${EVAL_DATASET_PATH:-}" ]]; then
    cases="$EVAL_DATASET_PATH"
else
    cases="$RUN/generated.jsonl"
    brand_args=()
    if [[ -n "${MAX_BRANDS:-}" ]]; then
        brand_args+=(--max-brands "$MAX_BRANDS")
    fi
    python -m mcp_server.rag_eval.cli build-dataset \
        --brands-path "$DATASET/data/jsonl/brands.jsonl" \
        --offers-path "$DATASET/data/jsonl/offers.jsonl" \
        --output-path "$cases" --seed "${SEED:-42}" --max-offers "${MAX_OFFERS:-500}" \
        ${brand_args[@]+"${brand_args[@]}"}
fi

# Run and score exactly the same set. Missing predictions count as errors.
head -n "$MAX_CASES" "$cases" > "$RUN/cases.jsonl"
[[ -s "$RUN/cases.jsonl" ]] || { echo "Empty evaluation set" >&2; exit 1; }
python -m mcp_server.rag_eval.cli run \
    --dataset-path "$RUN/cases.jsonl" --output-path "$RUN/predictions.jsonl" \
    --index-dir "$INDEX_DIR" --experiment-name "${EXPERIMENT_NAME:-current_hybrid_rrf_rule}" \
    --top-k "${TOP_K:-10}"
python -m mcp_server.rag_eval.cli score \
    --dataset-path "$RUN/cases.jsonl" --predictions-path "$RUN/predictions.jsonl" \
    --output-dir "$RUN/score"
echo "Report: $RUN/score/summary.md"
