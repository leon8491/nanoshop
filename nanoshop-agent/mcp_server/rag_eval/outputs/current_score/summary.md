# RAG Evaluation Report

## Overall Metrics

| Metric | Value |
|---|---|
| n cases | 317888 |
| n errors | 317868 |
| error rate | 0.9999 |
| hit @ 1 | 0.0 |
| recall @ 1 | 0.0 |
| precision @ 1 | 0.0 |
| mrr @ 1 | 0.0 |
| ndcg @ 1 | 0.0 |
| doc type accuracy @ 1 | 1.0 |
| hit @ 3 | 0.0 |
| recall @ 3 | 0.0 |
| precision @ 3 | 0.0 |
| mrr @ 3 | 0.0 |
| ndcg @ 3 | 0.0 |
| doc type accuracy @ 3 | 1.0 |
| hit @ 5 | 0.0 |
| recall @ 5 | 0.0 |
| precision @ 5 | 0.0 |
| mrr @ 5 | 0.0 |
| ndcg @ 5 | 0.0 |
| doc type accuracy @ 5 | 1.0 |
| hit @ 10 | 0.0 |
| recall @ 10 | 0.0 |
| precision @ 10 | 0.0 |
| mrr @ 10 | 0.0 |
| ndcg @ 10 | 0.0 |
| doc type accuracy @ 10 | 1.0 |
| evidence hit | 0.1 |
| evidence offer id match | 0.0 |
| evidence brand id match | 0.1 |
| evidence brand name match | 0.1 |
| evidence country code match | 0.5 |
| evidence domain match | 0.0 |
| evidence has summary | 1.0 |
| evidence has redeem url | 1.0 |
| mean latency ms | 625.63 |
| p50 latency ms | 31.33 |
| p95 latency ms | 970.11 |

## Metrics by Task Type

| Task Type | n_cases | n_errors | error_rate | hit@1 | recall@1 | precision@1 | mrr@1 | ndcg@1 | doc_type_accuracy@1 | hit@3 | recall@3 | precision@3 | mrr@3 | ndcg@3 | doc_type_accuracy@3 | hit@5 | recall@5 | precision@5 | mrr@5 | ndcg@5 | doc_type_accuracy@5 | hit@10 | recall@10 | precision@10 | mrr@10 | ndcg@10 | doc_type_accuracy@10 | evidence_hit | evidence_offer_id_match | evidence_brand_id_match | evidence_brand_name_match | evidence_country_code_match | evidence_domain_match | evidence_has_summary | evidence_has_redeem_url | mean_latency_ms | p50_latency_ms | p95_latency_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| brand_lookup | 169274 | 169274 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| domain_to_brand | 147766 | 147766 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offer_brand_lookup | 78 | 78 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offer_domain_lookup | 670 | 670 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| offer_exact_lookup | 100 | 80 | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.1 | 0.0 | 0.1 | 0.1 | 0.5 | 0.0 | 1.0 | 1.0 | 625.63 | 31.33 | 970.11 |
