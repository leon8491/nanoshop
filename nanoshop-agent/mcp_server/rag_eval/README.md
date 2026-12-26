# mcp_server/rag_eval

Evaluation package for the nanoshop-agent ecommerce RAG system.

Measures retrieval quality (hit@k, recall@k, MRR, NDCG) and evidence quality without requiring an LLM judge.

## Package layout

```
mcp_server/rag_eval/
├── __init__.py          # public re-exports
├── schemas.py           # dataclasses: EvalCase, EvalPrediction, EvalEvidenceItem, …
├── dataset_builder.py   # build EvalCase JSONL from brands/offers source data
├── adapter.py           # ProductionRAGAdapter, MockRAGAdapter
├── runner.py            # execute cases against a RAGService, write predictions JSONL
├── metrics.py           # compute per-case and aggregate metrics
├── report.py            # write JSON / CSV / Markdown / PNG reports
├── cli.py               # command-line entry point (4 commands)
├── datasets/            # local JSONL datasets (ignored by Git)
├── outputs/             # default report output directory
└── tests/
    ├── test_schemas.py
    ├── test_dataset_builder_cases.py
    ├── test_adapter_runner.py
    ├── test_eval_metrics.py
    ├── test_new_report.py
    └── test_cli.py
```

## Quick start

Run from `nanoshop-agent/` with the dev sample and environment variables from [TEAM.md](../../TEAM.md). Use fresh output paths for a new experiment.

### 1. Build the eval dataset

```bash
python -m mcp_server.rag_eval.cli build-dataset \
  --brands-path "$KINDRED_DATASET_PATH/data/jsonl/brands.jsonl" \
  --offers-path "$KINDRED_DATASET_PATH/data/jsonl/offers.jsonl" \
  --output-path mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --max-offers 1000 \
  --seed 42
```

### 2. Build the RAG index (if not already done)

```bash
python scripts/build_rag_index.py --max-docs 2000
```

### 3. Run evaluation

```bash
python -m mcp_server.rag_eval.cli run \
  --dataset-path mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --output-path mcp_server/rag_eval/outputs/predictions_current.jsonl \
  --experiment-name current_hybrid_rrf_rule \
  --index-dir "$RAG_INDEX_DIR" \
  --top-k 10
```

Predictions are written incrementally. Re-running the same command resumes from where it left off (already-evaluated `eval_id`s are skipped).

### 4. Score predictions

```bash
python -m mcp_server.rag_eval.cli score \
  --dataset-path mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --predictions-path mcp_server/rag_eval/outputs/predictions_current.jsonl \
  --output-dir mcp_server/rag_eval/outputs/current_score \
  --k-values 1,3,5,10
```

Output files:

| File | Contents |
|---|---|
| `summary.json` | Overall + per-task-type metrics dict |
| `summary.csv` | One row per group (overall + each task type) |
| `summary.md` | Human-readable Markdown tables |
| `per_case_metrics.jsonl` | Per-case metric values |
| `metrics_bar.png` | hit@k, recall@10, mrr@10, ndcg@10 bar chart |
| `task_type_breakdown.png` | hit@10 by task type |
| `evidence_metrics_bar.png` | Evidence field match rates |
| `latency_hist.png` | Latency histogram (successful cases) |

### 5. Run everything in one command

```bash
python -m mcp_server.rag_eval.cli eval-all \
  --brands-path "$KINDRED_DATASET_PATH/data/jsonl/brands.jsonl" \
  --offers-path "$KINDRED_DATASET_PATH/data/jsonl/offers.jsonl" \
  --dataset-path mcp_server/rag_eval/datasets/eval_offers.jsonl \
  --output-path mcp_server/rag_eval/outputs/predictions_current.jsonl \
  --output-dir mcp_server/rag_eval/outputs/current_score \
  --index-dir "$RAG_INDEX_DIR" \
  --experiment-name current_hybrid_rrf_rule \
  --top-k 10
```

## Metrics

### Retrieval metrics (computed at k = 1, 3, 5, 10)

| Metric | Description |
|---|---|
| `hit@k` | 1 if any top-k result matches a gold ID, else 0 |
| `recall@k` | Fraction of gold IDs found in top-k results |
| `precision@k` | Fraction of top-k results that are relevant |
| `mrr@k` | Reciprocal rank of the first relevant result within top-k |
| `ndcg@k` | Normalised Discounted Cumulative Gain at k |
| `doc_type_accuracy@k` | Fraction of top-k results with the expected `doc_type` |

### Evidence metrics

| Metric | Description |
|---|---|
| `evidence_hit` | Any evidence item matches a gold ID |
| `evidence_offer_id_match` | Evidence contains the expected offer ID |
| `evidence_brand_id_match` | Evidence contains the expected brand ID |
| `evidence_brand_name_match` | Evidence `brand_name` matches `expected_fields.brand_name` |
| `evidence_country_code_match` | Evidence `country_code` matches `expected_fields.country_code` |
| `evidence_domain_match` | Evidence `domains` contains `expected_fields.domain` |
| `evidence_has_summary` | Any evidence item has a non-empty `summary` |
| `evidence_has_redeem_url` | Any evidence item has a non-empty `redeem_url` |

### Runtime metrics

| Metric | Description |
|---|---|
| `mean_latency_ms` | Mean wall-clock time per query |
| `p50_latency_ms` | Median latency |
| `p95_latency_ms` | 95th-percentile latency |
| `error_rate` | Fraction of cases that returned an error |

## Dataset format

Each line in a dataset JSONL file is an `EvalCase`:

```json
{
  "eval_id": "a3f1b2c4d5e6f7a8",
  "query": "Discount codes from ASOS in GB",
  "task_type": "offer_exact_lookup",
  "gold_offer_ids": ["o-001"],
  "gold_brand_ids": ["b-001"],
  "expected_doc_type": "offer",
  "expected_fields": {
    "brand_name": "ASOS",
    "country_code": "GB",
    "summary": "20% off everything",
    "domain": "asos.com",
    "redeem_url": "https://asos.com/deal",
    "logo": null
  },
  "filters": {},
  "reference_answer": null,
  "source": null,
  "difficulty": null
}
```

### Task types

| Task type | Description |
|---|---|
| `offer_exact_lookup` | Find a specific offer by brand + country |
| `offer_brand_lookup` | Find all offers for a brand |
| `offer_domain_lookup` | Find offers via domain name |
| `brand_lookup` | Find a brand by name |
| `domain_to_brand` | Identify a brand from its domain |

## Extending

- **New metrics**: add functions to `metrics.py`; they are picked up automatically by `compute_case_metrics`.
- **New task types**: add a generator function to `dataset_builder.py` and call it from `build_eval_cases`.
- **LLM judge**: add a `judge.py` module; call it from `runner.py` after `adapter.search()`.
- **New report formats**: add a writer function to `report.py` and register it in `write_report`.
