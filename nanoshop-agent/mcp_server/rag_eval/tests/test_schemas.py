"""Tests for the new schemas in schemas.py:
EvalCase, ExpectedFields, RetrievedItem, EvalEvidenceItem, EvalPrediction,
load_jsonl, write_jsonl.
"""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    ExpectedFields,
    RetrievedItem,
    load_jsonl,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_case() -> EvalCase:
    return EvalCase(eval_id="e-001", query="ASOS discount UK", task_type="offer_lookup")


def _full_case() -> EvalCase:
    return EvalCase(
        eval_id="e-002",
        query="Nike brand domains",
        task_type="brand_lookup",
        gold_offer_ids=["o-1", "o-2"],
        gold_brand_ids=["b-1"],
        expected_doc_type="brand",
        expected_fields=ExpectedFields(
            brand_name="Nike",
            country_code="US",
            summary=None,
            domain="nike.com",
            redeem_url=None,
            logo="https://example.com/nike.png",
        ),
        filters={"country_code": "US"},
        reference_answer="Nike is a sports brand.",
        source="manual",
        difficulty="easy",
    )


def _minimal_prediction() -> EvalPrediction:
    return EvalPrediction(
        eval_id="e-001",
        query="ASOS discount UK",
        task_type="offer_lookup",
        experiment_name="baseline",
        top_k=5,
    )


def _full_prediction() -> EvalPrediction:
    return EvalPrediction(
        eval_id="e-002",
        query="Nike brand domains",
        task_type="brand_lookup",
        experiment_name="v1",
        top_k=3,
        retrieved_items=[
            RetrievedItem(rank=1, doc_id="b-1", chunk_id="b-1::chunk_0",
                          doc_type="brand", score=0.92,
                          metadata={"brand_name": "Nike"}, text="Brand: Nike"),
            RetrievedItem(rank=2, doc_id="b-2", chunk_id="b-2::chunk_0",
                          doc_type="brand", score=0.75, metadata={}, text=None),
        ],
        evidence_items=[
            EvalEvidenceItem(
                source="brand.b-1",
                doc_type="brand",
                doc_id="b-1",
                brand_id="b-1",
                brand_name="Nike",
                country_code="US",
                domains=["nike.com", "nike.co.uk"],
            ),
        ],
        latency_ms=42.5,
    )


# ---------------------------------------------------------------------------
# ExpectedFields
# ---------------------------------------------------------------------------

class TestExpectedFields:
    def test_defaults_all_none(self) -> None:
        ef = ExpectedFields()
        assert ef.brand_name is None
        assert ef.country_code is None
        assert ef.summary is None
        assert ef.domain is None
        assert ef.redeem_url is None
        assert ef.logo is None

    def test_to_dict_keys(self) -> None:
        ef = ExpectedFields(brand_name="ASOS", country_code="GB")
        d = ef.to_dict()
        assert set(d.keys()) == {"brand_name", "country_code", "summary", "domain", "redeem_url", "logo"}
        assert d["brand_name"] == "ASOS"
        assert d["country_code"] == "GB"
        assert d["summary"] is None

    def test_roundtrip(self) -> None:
        ef = ExpectedFields(brand_name="Nike", domain="nike.com", logo="https://x.com/n.png")
        assert ExpectedFields.from_dict(ef.to_dict()) == ef

    def test_from_dict_missing_keys_default_none(self) -> None:
        ef = ExpectedFields.from_dict({})
        assert ef.brand_name is None
        assert ef.domains if hasattr(ef, "domains") else True  # no domains field


# ---------------------------------------------------------------------------
# EvalCase
# ---------------------------------------------------------------------------

class TestEvalCase:
    def test_minimal_defaults(self) -> None:
        c = _minimal_case()
        assert c.gold_offer_ids == []
        assert c.gold_brand_ids == []
        assert c.expected_doc_type is None
        assert c.filters == {}
        assert c.reference_answer is None
        assert c.source is None
        assert c.difficulty is None
        assert isinstance(c.expected_fields, ExpectedFields)

    def test_to_dict_required_keys(self) -> None:
        d = _minimal_case().to_dict()
        for key in ("eval_id", "query", "task_type", "gold_offer_ids",
                    "gold_brand_ids", "expected_doc_type", "expected_fields",
                    "filters", "reference_answer", "source", "difficulty"):
            assert key in d, f"missing key: {key}"

    def test_to_dict_expected_fields_is_dict(self) -> None:
        d = _full_case().to_dict()
        assert isinstance(d["expected_fields"], dict)
        assert d["expected_fields"]["brand_name"] == "Nike"

    def test_roundtrip_minimal(self) -> None:
        c = _minimal_case()
        assert EvalCase.from_dict(c.to_dict()) == c

    def test_roundtrip_full(self) -> None:
        c = _full_case()
        assert EvalCase.from_dict(c.to_dict()) == c

    def test_from_dict_missing_optional_fields(self) -> None:
        d = {"eval_id": "x", "query": "q", "task_type": "t"}
        c = EvalCase.from_dict(d)
        assert c.gold_offer_ids == []
        assert c.expected_doc_type is None
        assert c.filters == {}

    def test_from_dict_null_lists_become_empty(self) -> None:
        d = {"eval_id": "x", "query": "q", "task_type": "t",
             "gold_offer_ids": None, "gold_brand_ids": None}
        c = EvalCase.from_dict(d)
        assert c.gold_offer_ids == []
        assert c.gold_brand_ids == []


# ---------------------------------------------------------------------------
# RetrievedItem
# ---------------------------------------------------------------------------

class TestRetrievedItem:
    def test_minimal_defaults(self) -> None:
        r = RetrievedItem(rank=1)
        assert r.doc_id is None
        assert r.chunk_id is None
        assert r.doc_type is None
        assert r.score is None
        assert r.metadata == {}
        assert r.text is None

    def test_to_dict_keys(self) -> None:
        r = RetrievedItem(rank=1, doc_id="d-1", doc_type="offer", score=0.8)
        d = r.to_dict()
        assert set(d.keys()) == {"rank", "doc_id", "chunk_id", "doc_type", "score", "metadata", "text"}

    def test_roundtrip(self) -> None:
        r = RetrievedItem(rank=2, doc_id="b-1", chunk_id="b-1::chunk_0",
                          doc_type="brand", score=0.75,
                          metadata={"name": "Nike"}, text="Brand: Nike")
        assert RetrievedItem.from_dict(r.to_dict()) == r

    def test_from_dict_missing_optional_none(self) -> None:
        r = RetrievedItem.from_dict({"rank": 3})
        assert r.rank == 3
        assert r.doc_id is None
        assert r.score is None
        assert r.metadata == {}


# ---------------------------------------------------------------------------
# EvalEvidenceItem
# ---------------------------------------------------------------------------

class TestEvalEvidenceItem:
    def test_defaults_all_none_or_empty(self) -> None:
        e = EvalEvidenceItem()
        assert e.source is None
        assert e.doc_type is None
        assert e.domains == []

    def test_to_dict_keys(self) -> None:
        e = EvalEvidenceItem(brand_name="ASOS", country_code="GB", domains=["asos.com"])
        d = e.to_dict()
        assert set(d.keys()) == {
            "source", "doc_type", "doc_id", "brand_id", "offer_id",
            "brand_name", "country_code", "summary", "redeem_url", "domains",
        }
        assert d["brand_name"] == "ASOS"
        assert d["domains"] == ["asos.com"]

    def test_roundtrip(self) -> None:
        e = EvalEvidenceItem(
            source="brand.b-1", doc_type="brand", doc_id="b-1",
            brand_id="b-1", brand_name="Nike", country_code="US",
            domains=["nike.com"],
        )
        assert EvalEvidenceItem.from_dict(e.to_dict()) == e

    def test_from_dict_null_domains_becomes_empty(self) -> None:
        e = EvalEvidenceItem.from_dict({"domains": None})
        assert e.domains == []


# ---------------------------------------------------------------------------
# EvalPrediction
# ---------------------------------------------------------------------------

class TestEvalPrediction:
    def test_minimal_defaults(self) -> None:
        p = _minimal_prediction()
        assert p.retrieved_items == []
        assert p.evidence_items == []
        assert p.latency_ms is None
        assert p.error is None

    def test_to_dict_keys(self) -> None:
        d = _minimal_prediction().to_dict()
        for key in ("eval_id", "query", "task_type", "experiment_name", "top_k",
                    "retrieved_items", "evidence_items", "latency_ms", "error"):
            assert key in d

    def test_to_dict_nested_lists(self) -> None:
        d = _full_prediction().to_dict()
        assert isinstance(d["retrieved_items"], list)
        assert isinstance(d["evidence_items"], list)
        assert d["retrieved_items"][0]["rank"] == 1
        assert d["evidence_items"][0]["brand_name"] == "Nike"

    def test_roundtrip_minimal(self) -> None:
        p = _minimal_prediction()
        assert EvalPrediction.from_dict(p.to_dict()) == p

    def test_roundtrip_full(self) -> None:
        p = _full_prediction()
        assert EvalPrediction.from_dict(p.to_dict()) == p

    def test_from_dict_null_lists_become_empty(self) -> None:
        d = {"eval_id": "x", "query": "q", "task_type": "t",
             "experiment_name": "e", "top_k": 5,
             "retrieved_items": None, "evidence_items": None}
        p = EvalPrediction.from_dict(d)
        assert p.retrieved_items == []
        assert p.evidence_items == []

    def test_error_field_preserved(self) -> None:
        p = EvalPrediction(
            eval_id="x", query="q", task_type="t",
            experiment_name="e", top_k=5, error="timeout",
        )
        assert EvalPrediction.from_dict(p.to_dict()).error == "timeout"


# ---------------------------------------------------------------------------
# load_jsonl / write_jsonl
# ---------------------------------------------------------------------------

class TestJsonlIO:
    def test_write_and_load_roundtrip(self, tmp_path: Path) -> None:
        records = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        p = tmp_path / "out.jsonl"
        write_jsonl(p, records)
        loaded = load_jsonl(p)
        assert loaded == records

    def test_write_creates_parent_dirs(self, tmp_path: Path) -> None:
        p = tmp_path / "nested" / "dir" / "out.jsonl"
        write_jsonl(p, [{"k": "v"}])
        assert p.exists()

    def test_load_skips_blank_lines(self, tmp_path: Path) -> None:
        p = tmp_path / "data.jsonl"
        p.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
        records = load_jsonl(p)
        assert len(records) == 2

    def test_load_empty_file(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.jsonl"
        p.write_text("", encoding="utf-8")
        assert load_jsonl(p) == []

    def test_load_invalid_json_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.jsonl"
        p.write_text("not json\n", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid JSON"):
            load_jsonl(p)

    def test_load_invalid_json_reports_line_number(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.jsonl"
        p.write_text('{"ok": 1}\nnot json\n', encoding="utf-8")
        with pytest.raises(ValueError, match=":2:"):
            load_jsonl(p)

    def test_write_unicode(self, tmp_path: Path) -> None:
        p = tmp_path / "unicode.jsonl"
        write_jsonl(p, [{"name": "耐克"}])
        raw = p.read_text(encoding="utf-8")
        assert "耐克" in raw

    def test_eval_case_jsonl_roundtrip(self, tmp_path: Path) -> None:
        cases = [_minimal_case(), _full_case()]
        p = tmp_path / "cases.jsonl"
        write_jsonl(p, [c.to_dict() for c in cases])
        loaded = [EvalCase.from_dict(d) for d in load_jsonl(p)]
        assert loaded == cases

    def test_eval_prediction_jsonl_roundtrip(self, tmp_path: Path) -> None:
        preds = [_minimal_prediction(), _full_prediction()]
        p = tmp_path / "preds.jsonl"
        write_jsonl(p, [pr.to_dict() for pr in preds])
        loaded = [EvalPrediction.from_dict(d) for d in load_jsonl(p)]
        assert loaded == preds
