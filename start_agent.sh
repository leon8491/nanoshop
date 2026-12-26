#!/usr/bin/env bash
# Run in an activated environment with nanobot installed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export KINDRED_DATASET_PATH="${KINDRED_DATASET_PATH:-$ROOT/../kindred-ecommerce-merchant-deals-dataset}"
export RAG_INDEX_DIR="${RAG_INDEX_DIR:-$ROOT/nanoshop-agent/.rag_index}"
export RAG_TOP_K="${RAG_TOP_K:-10}"
export RAG_FAISS_NPROBE="${RAG_FAISS_NPROBE:-16}"
exec nanobot agent "$@"
