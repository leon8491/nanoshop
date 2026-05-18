#!/usr/bin/env bash
# RAG Evaluation Pipeline
#
# Usage:
#   cd nanoshop-agent
#   bash scripts/run_eval_pipeline.sh
#
# Override defaults with environment variables:
#   MAX_OFFERS=2000 TOP_K=10 bash scripts/run_eval_pipeline.sh
#   SKIP_BUILD_INDEX=1 bash scripts/run_eval_pipeline.sh

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
KINDRED_DATASET_DIR="/Users/zhangyiyan/githubproject/kindred-ecommerce-merchant-deals-dataset"
DATA_DIR="${KINDRED_DATASET_DIR}/data"
BRANDS_PATH="${DATA_DIR}/jsonl/brands.jsonl"
OFFERS_PATH="${DATA_DIR}/jsonl/offers.jsonl"

EVAL_DIR="mcp_server/rag_eval"
DATASET_PATH="${EVAL_DIR}/datasets/eval_offers.jsonl"
PREDICTIONS_PATH="${EVAL_DIR}/outputs/predictions_current.jsonl"
SCORE_DIR="${EVAL_DIR}/outputs/current_score"
INDEX_DIR=".rag_index"

# ---------------------------------------------------------------------------
# Tunable parameters (override via env)
# ---------------------------------------------------------------------------
MAX_OFFERS="${MAX_OFFERS:-500}"
MAX_BRANDS="${MAX_BRANDS:-}"
SEED="${SEED:-42}"
TOP_K="${TOP_K:-10}"
MAX_CASES="${MAX_CASES:-200}"
MAX_DOCS="${MAX_DOCS:-}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-current_hybrid_rrf_rule}"
SKIP_BUILD_INDEX="${SKIP_BUILD_INDEX:-0}"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
hr()  { echo ""; echo "============================================================"; echo ""; }

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------
log "Checking source data ..."
[[ -f "$BRANDS_PATH" ]] || die "brands.jsonl not found: $BRANDS_PATH"
[[ -f "$OFFERS_PATH" ]] || die "offers.jsonl not found: $OFFERS_PATH"
log "  brands : $BRANDS_PATH"
log "  offers : $OFFERS_PATH"

# ---------------------------------------------------------------------------
# Step 0 (optional): build RAG index
# ---------------------------------------------------------------------------
if [[ "$SKIP_BUILD_INDEX" == "1" ]]; then
    log "Skipping index build (SKIP_BUILD_INDEX=1)"
    [[ -d "$INDEX_DIR" ]] || die "Index not found at $INDEX_DIR"
else
    hr
    log "[0/3] Building RAG index ..."

    MAX_DOCS_ARG=""
    [[ -n "$MAX_DOCS" ]] && MAX_DOCS_ARG="--max-docs $MAX_DOCS"

    # build_rag_index.py takes --dataset-path (repo root) and --index-dir
    conda run -n nanobot311 python scripts/build_rag_index.py \
        --dataset-path "$KINDRED_DATASET_DIR" \
        --index-dir    "$INDEX_DIR" \
        $MAX_DOCS_ARG

    log "Index written to $INDEX_DIR"
fi

# ---------------------------------------------------------------------------
# Step 1: build-dataset
# ---------------------------------------------------------------------------
hr
log "[1/3] Building eval dataset ..."

MAX_OFFERS_ARG=""
[[ -n "$MAX_OFFERS" ]] && MAX_OFFERS_ARG="--max-offers $MAX_OFFERS"

MAX_BRANDS_ARG=""
[[ -n "$MAX_BRANDS" ]] && MAX_BRANDS_ARG="--max-brands $MAX_BRANDS"

conda run -n nanobot311 python -m mcp_server.rag_eval.cli build-dataset \
    --brands-path "$BRANDS_PATH" \
    --offers-path "$OFFERS_PATH" \
    --output-path "$DATASET_PATH" \
    --seed        "$SEED" \
    $MAX_OFFERS_ARG \
    $MAX_BRANDS_ARG

log "Dataset written to $DATASET_PATH"

# ---------------------------------------------------------------------------
# Step 2: run predictions
# ---------------------------------------------------------------------------
hr
log "[2/3] Running RAG evaluation (top_k=$TOP_K) ..."

MAX_CASES_ARG=""
[[ -n "$MAX_CASES" ]] && MAX_CASES_ARG="--max-cases $MAX_CASES"

conda run -n nanobot311 python -m mcp_server.rag_eval.cli run \
    --dataset-path    "$DATASET_PATH" \
    --output-path     "$PREDICTIONS_PATH" \
    --index-dir       "$INDEX_DIR" \
    --experiment-name "$EXPERIMENT_NAME" \
    --top-k           "$TOP_K" \
    $MAX_CASES_ARG

log "Predictions written to $PREDICTIONS_PATH"

# ---------------------------------------------------------------------------
# Step 3: score
# ---------------------------------------------------------------------------
hr
log "[3/3] Scoring predictions ..."

conda run -n nanobot311 python -m mcp_server.rag_eval.cli score \
    --dataset-path     "$DATASET_PATH" \
    --predictions-path "$PREDICTIONS_PATH" \
    --output-dir       "$SCORE_DIR"

hr
log "Done. Reports in $SCORE_DIR/"
log ""
log "Key files:"
log "  $SCORE_DIR/summary.json"
log "  $SCORE_DIR/summary.md"
log "  $SCORE_DIR/metrics_bar.png"
log "  $SCORE_DIR/task_type_breakdown.png"
log "  $SCORE_DIR/evidence_metrics_bar.png"
log "  $SCORE_DIR/latency_hist.png"
