"""Tests for the new EvalCase/EvalPrediction metrics layer in metrics.py."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from mcp_server.rag_eval.metrics import (
    CaseMetrics,
    _dcg,
    _evidence_brand_id_match,
    _evidence_brand_name_match,
    _evidence_country_code_match,
    _evidence_domain_match,
    _evidence_has_redeem_url,
    _evidence_has_summary,
    _evidence_hit,
    _evidence_offer_id_match,
    _hit_at_k,
    _ids_from_item,
    _is_relevant,
    _mrr_at_k,
    _ndcg_at_k,
    _norm,
    _precision_at_k,
    _recall_at_k,
    compute_case_metrics,
    compute_eval_metrics,
    compute_metrics_from_files,
)
from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    ExpectedFields,
    RetrievedItem,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _case(
    eval_id: str = "e-001",
    gold_offer_ids: list[str] | None = None,
    gold_brand_ids: list[str] | None = None,
    expected_doc_type: str | None = "offer",
    task_type: str = "offer_exact_lookup",
    expected_fields: ExpectedFields | None = None,
) -> EvalCase:
    return EvalCase(
        eval_id=eval_id,
        query="test query",
        task_type=task_type,
        gold_offer_ids=["o-001"] if gold_offer_ids is None else gold_offer_ids,
        gold_brand_ids=["b-001"] if gold_brand_ids is None else gold_brand_ids,
        expected_doc_type=expected_doc_type,
        expected_fields=expected_fields or ExpectedFields(),
    )


def _pred(
    eval_id: str = "e-001",
    retrieved: list[RetrievedItem] | None = None,
    evidence: list[EvalEvidenceItem] | None = None,
    latency_ms: float = 10.0,
    error: str | None = None,
) -> EvalPrediction:
    return EvalPrediction(
        eval_id=eval_id,
        query="test query",
        task_type="offer_exact_lookup",
        experiment_name="test",
        top_k=10,
        retrieved_items=retrieved or [],
        evidence_items=evidence or [],
        latency_ms=latency_ms,
        error=error,
    )


def _item(
    rank: int,
    doc_id: str = "o-001",
    doc_type: str = "offer",
    chunk_id: str | None = None,
) -> RetrievedItem:
    return RetrievedItem(
        rank=rank,
        doc_id=doc_id,
        chunk_id=chunk_id or f"{doc_id}::chunk_0",
        doc_type=doc_type,
        score=1.0 - rank * 0.05,
    )


def _ev(
    doc_id: str = "o-001",
    doc_type: str = "offer",
    offer_id: str | None = None,
    brand_id: str | None = None,
    brand_name: str | None = None,
    country_code: str | None = None,
    domains: list[str] | None = None,
    summary: str | None = None,
    redeem_url: str | None = None,
) -> EvalEvidenceItem:
    return EvalEvidenceItem(
        source=f"{doc_type}.{doc_id}",
        doc_type=doc_type,
        doc_id=doc_id,
        offer_id=offer_id,
        brand_id=brand_id,
        brand_name=brand_name,
        country_code=country_code,
        domains=domains or [],
        summary=summary,
        redeem_url=redeem_url,
    )


# ---------------------------------------------------------------------------
# _norm
# ---------------------------------------------------------------------------

def test_norm_lowercases_and_strips() -> None:
    assert _norm("  O-001  ") == "o-001"
    assert _norm(None) == ""


# ---------------------------------------------------------------------------
# _ids_from_item — ID parsing
# ---------------------------------------------------------------------------

class TestIdsFromItem:
    def test_doc_id_included(self) -> None:
        item = _item(1, doc_id="o-001")
        assert "o-001" in _ids_from_item(item)

    def test_chunk_id_base_extracted(self) -> None:
        item = _item(1, doc_id="o-001", chunk_id="o-001::chunk_0")
        ids = _ids_from_item(item)
        assert "o-001" in ids

    def test_source_dot_format_parsed(self) -> None:
        ev = EvalEvidenceItem(source="offer.o-001", doc_id="o-001")
        ids = _ids_from_item(ev)
        assert "o-001" in ids
        assert "offer.o-001" in ids

    def test_brand_source_parsed(self) -> None:
        ev = EvalEvidenceItem(source="brand.b-001", doc_id="b-001")
        ids = _ids_from_item(ev)
        assert "b-001" in ids

    def test_offer_id_field_included(self) -> None:
        ev = EvalEvidenceItem(offer_id="o-999")
        assert "o-999" in _ids_from_item(ev)

    def test_brand_id_field_included(self) -> None:
        ev = EvalEvidenceItem(brand_id="b-999")
        assert "b-999" in _ids_from_item(ev)

    def test_none_fields_ignored(self) -> None:
        ev = EvalEvidenceItem()
        assert _ids_from_item(ev) == set()

    def test_case_insensitive(self) -> None:
        item = _item(1, doc_id="O-001")
        assert "o-001" in _ids_from_item(item)


# ---------------------------------------------------------------------------
# hit@k
# ---------------------------------------------------------------------------

class TestHitAtK:
    def test_hit_when_relevant_in_top_k(self) -> None:
        items = [_item(1, "o-001"), _item(2, "x-999")]
        gold = {"o-001"}
        assert _hit_at_k(items, gold, k=1) == 1.0
        assert _hit_at_k(items, gold, k=5) == 1.0

    def test_no_hit_when_relevant_beyond_k(self) -> None:
        items = [_item(1, "x-999"), _item(2, "o-001")]
        gold = {"o-001"}
        assert _hit_at_k(items, gold, k=1) == 0.0
        assert _hit_at_k(items, gold, k=2) == 1.0

    def test_empty_items(self) -> None:
        assert _hit_at_k([], {"o-001"}, k=5) == 0.0

    def test_empty_gold(self) -> None:
        items = [_item(1, "o-001")]
        assert _hit_at_k(items, set(), k=5) == 0.0


# ---------------------------------------------------------------------------
# recall@k
# ---------------------------------------------------------------------------

class TestRecallAtK:
    def test_full_recall_when_all_gold_retrieved(self) -> None:
        items = [_item(1, "o-001"), _item(2, "o-002")]
        gold = {"o-001", "o-002"}
        assert _recall_at_k(items, gold, k=2) == pytest.approx(1.0)

    def test_partial_recall(self) -> None:
        items = [_item(1, "o-001"), _item(2, "x-999")]
        gold = {"o-001", "o-002"}
        assert _recall_at_k(items, gold, k=2) == pytest.approx(0.5)

    def test_zero_recall_when_no_match(self) -> None:
        items = [_item(1, "x-999")]
        gold = {"o-001"}
        assert _recall_at_k(items, gold, k=5) == 0.0

    def test_empty_gold_returns_zero(self) -> None:
        items = [_item(1, "o-001")]
        assert _recall_at_k(items, set(), k=5) == 0.0

    def test_recall_capped_at_k(self) -> None:
        # o-002 is at rank 3, k=2 → only o-001 found
        items = [_item(1, "o-001"), _item(2, "x-999"), _item(3, "o-002")]
        gold = {"o-001", "o-002"}
        assert _recall_at_k(items, gold, k=2) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# mrr@k
# ---------------------------------------------------------------------------

class TestMrrAtK:
    def test_first_position(self) -> None:
        items = [_item(1, "o-001")]
        assert _mrr_at_k(items, {"o-001"}, k=5) == pytest.approx(1.0)

    def test_second_position(self) -> None:
        items = [_item(1, "x-999"), _item(2, "o-001")]
        assert _mrr_at_k(items, {"o-001"}, k=5) == pytest.approx(0.5)

    def test_third_position(self) -> None:
        items = [_item(1, "x"), _item(2, "y"), _item(3, "o-001")]
        assert _mrr_at_k(items, {"o-001"}, k=5) == pytest.approx(1 / 3)

    def test_beyond_k_returns_zero(self) -> None:
        items = [_item(1, "x"), _item(2, "y"), _item(3, "o-001")]
        assert _mrr_at_k(items, {"o-001"}, k=2) == 0.0

    def test_no_match_returns_zero(self) -> None:
        items = [_item(1, "x"), _item(2, "y")]
        assert _mrr_at_k(items, {"o-001"}, k=5) == 0.0


# ---------------------------------------------------------------------------
# ndcg@k
# ---------------------------------------------------------------------------

class TestNdcgAtK:
    def test_perfect_ranking(self) -> None:
        # Single relevant item at rank 1 → NDCG = 1.0
        items = [_item(1, "o-001"), _item(2, "x-999")]
        assert _ndcg_at_k(items, {"o-001"}, k=2) == pytest.approx(1.0)

    def test_relevant_at_rank_2(self) -> None:
        items = [_item(1, "x-999"), _item(2, "o-001")]
        gold = {"o-001"}
        # DCG = 1/log2(3); IDCG = 1/log2(2) = 1.0
        expected = (1 / math.log2(3)) / 1.0
        assert _ndcg_at_k(items, gold, k=2) == pytest.approx(expected)

    def test_no_relevant_returns_zero(self) -> None:
        items = [_item(1, "x"), _item(2, "y")]
        assert _ndcg_at_k(items, {"o-001"}, k=2) == 0.0

    def test_empty_gold_returns_zero(self) -> None:
        items = [_item(1, "o-001")]
        assert _ndcg_at_k(items, set(), k=5) == 0.0

    def test_multiple_relevant_perfect_order(self) -> None:
        items = [_item(1, "o-001"), _item(2, "o-002"), _item(3, "x")]
        gold = {"o-001", "o-002"}
        assert _ndcg_at_k(items, gold, k=3) == pytest.approx(1.0)

    def test_multiple_relevant_reversed_order(self) -> None:
        items = [_item(1, "x"), _item(2, "o-002"), _item(3, "o-001")]
        gold = {"o-001", "o-002"}
        # DCG = 1/log2(3) + 1/log2(4); IDCG = 1/log2(2) + 1/log2(3)
        dcg = 1 / math.log2(3) + 1 / math.log2(4)
        idcg = 1 / math.log2(2) + 1 / math.log2(3)
        assert _ndcg_at_k(items, gold, k=3) == pytest.approx(dcg / idcg)


# ---------------------------------------------------------------------------
# Evidence metrics
# ---------------------------------------------------------------------------

class TestEvidenceHit:
    def test_hit_when_doc_id_matches_gold(self) -> None:
        ev = [_ev("o-001", "offer")]
        assert _evidence_hit(ev, {"o-001"}) == 1.0

    def test_no_hit_when_no_match(self) -> None:
        ev = [_ev("x-999", "offer")]
        assert _evidence_hit(ev, {"o-001"}) == 0.0

    def test_empty_evidence(self) -> None:
        assert _evidence_hit([], {"o-001"}) == 0.0


class TestEvidenceOfferIdMatch:
    def test_match_via_offer_id_field(self) -> None:
        case = _case(gold_offer_ids=["o-001"])
        ev = [EvalEvidenceItem(offer_id="o-001")]
        assert _evidence_offer_id_match(ev, case) == 1.0

    def test_match_via_doc_id(self) -> None:
        case = _case(gold_offer_ids=["o-001"])
        ev = [EvalEvidenceItem(doc_id="o-001")]
        assert _evidence_offer_id_match(ev, case) == 1.0

    def test_no_match(self) -> None:
        case = _case(gold_offer_ids=["o-001"])
        ev = [EvalEvidenceItem(offer_id="o-999")]
        assert _evidence_offer_id_match(ev, case) == 0.0

    def test_empty_gold_returns_zero(self) -> None:
        case = _case(gold_offer_ids=[], gold_brand_ids=[])
        ev = [EvalEvidenceItem(offer_id="o-001")]
        assert _evidence_offer_id_match(ev, case) == 0.0


class TestEvidenceBrandIdMatch:
    def test_match_via_brand_id_field(self) -> None:
        case = _case(gold_brand_ids=["b-001"])
        ev = [EvalEvidenceItem(brand_id="b-001")]
        assert _evidence_brand_id_match(ev, case) == 1.0

    def test_no_match(self) -> None:
        case = _case(gold_brand_ids=["b-001"])
        ev = [EvalEvidenceItem(brand_id="b-999")]
        assert _evidence_brand_id_match(ev, case) == 0.0


class TestEvidenceBrandNameMatch:
    def test_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(brand_name="ASOS"))
        ev = [EvalEvidenceItem(brand_name="ASOS")]
        assert _evidence_brand_name_match(ev, case) == 1.0

    def test_case_insensitive(self) -> None:
        case = _case(expected_fields=ExpectedFields(brand_name="ASOS"))
        ev = [EvalEvidenceItem(brand_name="asos")]
        assert _evidence_brand_name_match(ev, case) == 1.0

    def test_no_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(brand_name="ASOS"))
        ev = [EvalEvidenceItem(brand_name="Nike")]
        assert _evidence_brand_name_match(ev, case) == 0.0

    def test_no_expected_returns_zero(self) -> None:
        case = _case(expected_fields=ExpectedFields(brand_name=None))
        ev = [EvalEvidenceItem(brand_name="ASOS")]
        assert _evidence_brand_name_match(ev, case) == 0.0


class TestEvidenceCountryCodeMatch:
    def test_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(country_code="GB"))
        ev = [EvalEvidenceItem(country_code="GB")]
        assert _evidence_country_code_match(ev, case) == 1.0

    def test_case_insensitive(self) -> None:
        case = _case(expected_fields=ExpectedFields(country_code="GB"))
        ev = [EvalEvidenceItem(country_code="gb")]
        assert _evidence_country_code_match(ev, case) == 1.0

    def test_no_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(country_code="GB"))
        ev = [EvalEvidenceItem(country_code="US")]
        assert _evidence_country_code_match(ev, case) == 0.0


class TestEvidenceDomainMatch:
    def test_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(domain="asos.com"))
        ev = [EvalEvidenceItem(domains=["asos.com", "m.asos.com"])]
        assert _evidence_domain_match(ev, case) == 1.0

    def test_no_match(self) -> None:
        case = _case(expected_fields=ExpectedFields(domain="asos.com"))
        ev = [EvalEvidenceItem(domains=["nike.com"])]
        assert _evidence_domain_match(ev, case) == 0.0

    def test_no_expected_returns_zero(self) -> None:
        case = _case(expected_fields=ExpectedFields(domain=None))
        ev = [EvalEvidenceItem(domains=["asos.com"])]
        assert _evidence_domain_match(ev, case) == 0.0


class TestEvidenceHasSummaryAndRedeemUrl:
    def test_has_summary(self) -> None:
        ev = [EvalEvidenceItem(summary="20% off")]
        assert _evidence_has_summary(ev) == 1.0

    def test_no_summary(self) -> None:
        ev = [EvalEvidenceItem(summary=None)]
        assert _evidence_has_summary(ev) == 0.0

    def test_has_redeem_url(self) -> None:
        ev = [EvalEvidenceItem(redeem_url="https://asos.com/deal")]
        assert _evidence_has_redeem_url(ev) == 1.0

    def test_no_redeem_url(self) -> None:
        ev = [EvalEvidenceItem(redeem_url=None)]
        assert _evidence_has_redeem_url(ev) == 0.0


# ---------------------------------------------------------------------------
# compute_case_metrics
# ---------------------------------------------------------------------------

class TestComputeCaseMetrics:
    def test_all_k_values_present(self) -> None:
        cm = compute_case_metrics(_case(), _pred())
        for k in (1, 3, 5, 10):
            assert k in cm.hit
            assert k in cm.recall
            assert k in cm.mrr
            assert k in cm.ndcg

    def test_error_pred_returns_zero_metrics(self) -> None:
        cm = compute_case_metrics(_case(), _pred(error="timeout"))
        assert cm.error == "timeout"
        assert all(v == 0.0 for v in cm.hit.values())
        assert cm.evidence_hit == 0.0

    def test_hit_at_1_correct(self) -> None:
        items = [_item(1, "o-001")]
        cm = compute_case_metrics(_case(), _pred(retrieved=items))
        assert cm.hit[1] == 1.0

    def test_hit_at_1_wrong(self) -> None:
        items = [_item(1, "x-999")]
        cm = compute_case_metrics(_case(), _pred(retrieved=items))
        assert cm.hit[1] == 0.0

    def test_to_dict_has_all_keys(self) -> None:
        cm = compute_case_metrics(_case(), _pred())
        d = cm.to_dict()
        for k in (1, 3, 5, 10):
            assert f"hit@{k}" in d
            assert f"recall@{k}" in d
            assert f"mrr@{k}" in d
            assert f"ndcg@{k}" in d
            assert f"doc_type_accuracy@{k}" in d
        assert "evidence_hit" in d
        assert "evidence_brand_name_match" in d

    def test_latency_preserved(self) -> None:
        cm = compute_case_metrics(_case(), _pred(latency_ms=42.5))
        assert cm.latency_ms == 42.5

    def test_doc_type_accuracy_at_k(self) -> None:
        # k=1: only rank-1 item (offer) → accuracy = 1.0
        # k=3: rank-1 offer + rank-2 brand → accuracy = 0.5
        items = [_item(1, "o-001", "offer"), _item(2, "b-001", "brand")]
        cm = compute_case_metrics(
            _case(expected_doc_type="offer"),
            _pred(retrieved=items),
        )
        assert cm.doc_type_accuracy[1] == pytest.approx(1.0)
        assert cm.doc_type_accuracy[3] == pytest.approx(0.5)

    def test_evidence_metrics_populated(self) -> None:
        ev = [_ev("o-001", "offer", offer_id="o-001", brand_name="ASOS",
                  country_code="GB", domains=["asos.com"],
                  summary="20% off", redeem_url="https://asos.com")]
        case = _case(
            gold_offer_ids=["o-001"],
            expected_fields=ExpectedFields(
                brand_name="ASOS", country_code="GB", domain="asos.com"
            ),
        )
        cm = compute_case_metrics(case, _pred(evidence=ev))
        assert cm.evidence_hit == 1.0
        assert cm.evidence_offer_id_match == 1.0
        assert cm.evidence_brand_name_match == 1.0
        assert cm.evidence_country_code_match == 1.0
        assert cm.evidence_domain_match == 1.0
        assert cm.evidence_has_summary == 1.0
        assert cm.evidence_has_redeem_url == 1.0


# ---------------------------------------------------------------------------
# compute_eval_metrics — aggregate and by_task_type
# ---------------------------------------------------------------------------

class TestComputeEvalMetrics:
    def _cases(self) -> list[EvalCase]:
        return [
            _case("e-001", task_type="offer_exact_lookup"),
            _case("e-002", task_type="offer_exact_lookup"),
            _case("e-003", task_type="brand_lookup",
                  gold_offer_ids=[], gold_brand_ids=["b-001"],
                  expected_doc_type="brand"),
        ]

    def _preds(self, hit_e001: bool = True) -> list[EvalPrediction]:
        return [
            _pred("e-001", retrieved=[_item(1, "o-001")] if hit_e001 else [_item(1, "x")]),
            _pred("e-002", retrieved=[_item(1, "x-999")]),
            _pred("e-003", retrieved=[_item(1, "b-001", "brand")]),
        ]

    def test_returns_case_metrics_and_summary(self) -> None:
        cms, summary = compute_eval_metrics(self._cases(), self._preds())
        assert len(cms) == 3
        assert "overall" in summary
        assert "by_task_type" in summary

    def test_overall_n_cases(self) -> None:
        _, summary = compute_eval_metrics(self._cases(), self._preds())
        assert summary["overall"]["n_cases"] == 3

    def test_overall_hit_at_1(self) -> None:
        # e-001 hits, e-002 misses, e-003 hits → 2/3
        _, summary = compute_eval_metrics(self._cases(), self._preds(hit_e001=True))
        assert summary["overall"]["hit@1"] == pytest.approx(2 / 3, abs=1e-4)

    def test_by_task_type_keys(self) -> None:
        _, summary = compute_eval_metrics(self._cases(), self._preds())
        assert "offer_exact_lookup" in summary["by_task_type"]
        assert "brand_lookup" in summary["by_task_type"]

    def test_by_task_type_n_cases(self) -> None:
        _, summary = compute_eval_metrics(self._cases(), self._preds())
        assert summary["by_task_type"]["offer_exact_lookup"]["n_cases"] == 2
        assert summary["by_task_type"]["brand_lookup"]["n_cases"] == 1

    def test_error_rate(self) -> None:
        preds = [
            _pred("e-001", error="timeout"),
            _pred("e-002"),
            _pred("e-003"),
        ]
        _, summary = compute_eval_metrics(self._cases(), preds)
        assert summary["overall"]["error_rate"] == pytest.approx(1 / 3, abs=1e-4)

    def test_missing_prediction_counted_as_error(self) -> None:
        # Only provide predictions for e-001 and e-002
        preds = [_pred("e-001"), _pred("e-002")]
        _, summary = compute_eval_metrics(self._cases(), preds)
        assert summary["overall"]["n_errors"] == 1

    def test_latency_metrics_present(self) -> None:
        _, summary = compute_eval_metrics(self._cases(), self._preds())
        assert "mean_latency_ms" in summary["overall"]
        assert "p50_latency_ms" in summary["overall"]
        assert "p95_latency_ms" in summary["overall"]

    def test_mrr_at_5_correct(self) -> None:
        # e-001: relevant at rank 1 → RR=1.0
        # e-002: no relevant → RR=0.0
        # e-003: relevant at rank 1 → RR=1.0
        # mean = 2/3
        _, summary = compute_eval_metrics(self._cases(), self._preds(hit_e001=True))
        assert summary["overall"]["mrr@5"] == pytest.approx(2 / 3, abs=1e-4)


# ---------------------------------------------------------------------------
# compute_metrics_from_files
# ---------------------------------------------------------------------------

class TestComputeMetricsFromFiles:
    def test_roundtrip(self, tmp_path: Path) -> None:
        cases = [_case("e-001"), _case("e-002")]
        preds = [_pred("e-001", retrieved=[_item(1, "o-001")]), _pred("e-002")]

        dataset_path = tmp_path / "cases.jsonl"
        preds_path = tmp_path / "preds.jsonl"
        per_case_path = tmp_path / "per_case.jsonl"

        write_jsonl(dataset_path, [c.to_dict() for c in cases])
        write_jsonl(preds_path, [p.to_dict() for p in preds])

        cms, summary = compute_metrics_from_files(dataset_path, preds_path, per_case_path)

        assert len(cms) == 2
        assert per_case_path.exists()
        assert "overall" in summary

    def test_per_case_jsonl_has_all_metric_keys(self, tmp_path: Path) -> None:
        from mcp_server.rag_eval.schemas import load_jsonl

        cases = [_case()]
        preds = [_pred()]
        dataset_path = tmp_path / "cases.jsonl"
        preds_path = tmp_path / "preds.jsonl"
        per_case_path = tmp_path / "per_case.jsonl"

        write_jsonl(dataset_path, [c.to_dict() for c in cases])
        write_jsonl(preds_path, [p.to_dict() for p in preds])
        compute_metrics_from_files(dataset_path, preds_path, per_case_path)

        records = load_jsonl(per_case_path)
        assert len(records) == 1
        r = records[0]
        assert "hit@1" in r
        assert "ndcg@5" in r
        assert "evidence_hit" in r
        assert "latency_ms" in r
