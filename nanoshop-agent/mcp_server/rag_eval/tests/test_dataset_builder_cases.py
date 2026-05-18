"""Tests for the EvalCase builder in dataset_builder.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server.rag_eval.dataset_builder import (
    _load_brands_csv,
    _load_brands_jsonl,
    _load_offers_csv,
    _load_offers_jsonl,
    build_eval_cases,
)
from mcp_server.rag_eval.schemas import EvalCase, load_jsonl, write_jsonl


# ---------------------------------------------------------------------------
# Fixtures — tiny temp data files
# ---------------------------------------------------------------------------

BRANDS = [
    {"brand_id": "b-001", "name": "ASOS", "logo": "https://x.com/asos.png",
     "domains": ["asos.com", "m.asos.com"]},
    {"brand_id": "b-002", "name": "Nike", "logo": None, "domains": ["nike.com"]},
    {"brand_id": "b-003", "name": "NoDomain", "logo": None, "domains": []},
]

OFFERS = [
    {"id": "o-001", "brand_id": "b-001", "brand_name": "ASOS",
     "summary": "20% off everything", "redeem_url": "https://asos.com/deal",
     "sample_q": "Discount codes from ASOS in GB", "country_code": "GB"},
    {"id": "o-002", "brand_id": "b-001", "brand_name": "ASOS",
     "summary": "Free shipping", "redeem_url": None,
     "sample_q": "Discount codes from ASOS in AU", "country_code": "AU"},
    {"id": "o-003", "brand_id": "b-002", "brand_name": "Nike",
     "summary": "10% off", "redeem_url": "https://nike.com/promo",
     "sample_q": "Discount codes from Nike in US", "country_code": "US"},
    # offer with missing brand_id — should be skipped
    {"id": "o-bad", "brand_id": "", "brand_name": "Ghost",
     "summary": "deal", "redeem_url": None, "sample_q": "", "country_code": "US"},
]


def _write_brands_jsonl(tmp_path: Path, brands: list[dict] = BRANDS) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "brands.jsonl"
    write_jsonl(p, brands)
    return p


def _write_offers_jsonl(tmp_path: Path, offers: list[dict] = OFFERS) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "offers.jsonl"
    write_jsonl(p, offers)
    return p


def _write_brands_csv(tmp_path: Path, brands: list[dict] = BRANDS) -> Path:
    import csv
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "brands.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["brand_id", "name", "logo", "domains"])
        for b in brands:
            domains = b.get("domains") or []
            if domains:
                for d in domains:
                    writer.writerow([b["brand_id"], b["name"], b.get("logo") or "", d])
            else:
                writer.writerow([b["brand_id"], b["name"], b.get("logo") or "", ""])
    return p


def _write_offers_csv(tmp_path: Path, offers: list[dict] = OFFERS) -> Path:
    import csv
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "offers.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "brand_id", "brand_name", "summary",
                        "redeem_url", "sample_q", "country_code"],
        )
        writer.writeheader()
        for o in offers:
            writer.writerow({
                "id": o.get("id", ""),
                "brand_id": o.get("brand_id", ""),
                "brand_name": o.get("brand_name", ""),
                "summary": o.get("summary", ""),
                "redeem_url": o.get("redeem_url") or "undefined",
                "sample_q": o.get("sample_q", ""),
                "country_code": o.get("country_code", ""),
            })
    return p


# ---------------------------------------------------------------------------
# Raw loader tests
# ---------------------------------------------------------------------------

class TestLoadBrandsJsonl:
    def test_loads_all_valid(self, tmp_path: Path) -> None:
        p = _write_brands_jsonl(tmp_path)
        brands = _load_brands_jsonl(p)
        assert len(brands) == 3

    def test_domains_normalised_to_list(self, tmp_path: Path) -> None:
        p = _write_brands_jsonl(tmp_path)
        brands = _load_brands_jsonl(p)
        asos = next(b for b in brands if b["brand_id"] == "b-001")
        assert isinstance(asos["domains"], list)
        assert "asos.com" in asos["domains"]

    def test_skips_missing_brand_id(self, tmp_path: Path) -> None:
        p = tmp_path / "brands.jsonl"
        write_jsonl(p, [{"name": "Ghost", "domains": []}])
        brands = _load_brands_jsonl(p)
        assert brands == []

    def test_skips_invalid_json_line(self, tmp_path: Path) -> None:
        p = tmp_path / "brands.jsonl"
        p.write_text('{"brand_id":"b-1","name":"X","domains":[]}\nnot json\n', encoding="utf-8")
        brands = _load_brands_jsonl(p)
        assert len(brands) == 1

    def test_string_domain_normalised(self, tmp_path: Path) -> None:
        p = tmp_path / "brands.jsonl"
        write_jsonl(p, [{"brand_id": "b-1", "name": "X", "domains": "x.com"}])
        brands = _load_brands_jsonl(p)
        assert brands[0]["domains"] == ["x.com"]


class TestLoadBrandsCsv:
    def test_loads_all_valid(self, tmp_path: Path) -> None:
        p = _write_brands_csv(tmp_path)
        brands = _load_brands_csv(p)
        assert len(brands) == 3

    def test_domains_grouped_per_brand(self, tmp_path: Path) -> None:
        p = _write_brands_csv(tmp_path)
        brands = _load_brands_csv(p)
        asos = next(b for b in brands if b["brand_id"] == "b-001")
        assert set(asos["domains"]) == {"asos.com", "m.asos.com"}

    def test_skips_missing_brand_id(self, tmp_path: Path) -> None:
        import csv as _csv
        p = tmp_path / "brands.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = _csv.writer(fh)
            w.writerow(["brand_id", "name", "logo", "domains"])
            w.writerow(["", "Ghost", "", "ghost.com"])
        brands = _load_brands_csv(p)
        assert brands == []


class TestLoadOffersJsonl:
    def test_loads_valid_offers(self, tmp_path: Path) -> None:
        p = _write_offers_jsonl(tmp_path)
        offers = _load_offers_jsonl(p)
        # o-bad has empty brand_id — skipped
        assert len(offers) == 3

    def test_skips_missing_id(self, tmp_path: Path) -> None:
        p = tmp_path / "offers.jsonl"
        write_jsonl(p, [{"brand_id": "b-1", "brand_name": "X"}])
        offers = _load_offers_jsonl(p)
        assert offers == []

    def test_skips_invalid_json(self, tmp_path: Path) -> None:
        p = tmp_path / "offers.jsonl"
        p.write_text(
            '{"id":"o-1","brand_id":"b-1","brand_name":"X","country_code":"GB"}\nnot json\n',
            encoding="utf-8",
        )
        offers = _load_offers_jsonl(p)
        assert len(offers) == 1


class TestLoadOffersCsv:
    def test_loads_valid_offers(self, tmp_path: Path) -> None:
        p = _write_offers_csv(tmp_path)
        offers = _load_offers_csv(p)
        assert len(offers) == 3  # o-bad skipped (empty brand_id)

    def test_undefined_redeem_url_becomes_none(self, tmp_path: Path) -> None:
        p = _write_offers_csv(tmp_path)
        offers = _load_offers_csv(p)
        o = next(o for o in offers if o["id"] == "o-001")
        # o-001 has a real redeem_url
        assert o["redeem_url"] is not None

    def test_undefined_string_becomes_none(self, tmp_path: Path) -> None:
        import csv as _csv
        p = tmp_path / "offers.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=["id", "brand_id", "brand_name",
                                                 "summary", "redeem_url", "sample_q", "country_code"])
            w.writeheader()
            w.writerow({"id": "o-x", "brand_id": "b-1", "brand_name": "X",
                        "summary": "deal", "redeem_url": "undefined",
                        "sample_q": "", "country_code": "US"})
        offers = _load_offers_csv(p)
        assert offers[0]["redeem_url"] is None


# ---------------------------------------------------------------------------
# build_eval_cases — task type coverage
# ---------------------------------------------------------------------------

class TestBuildEvalCases:
    def _build(self, tmp_path: Path, **kwargs) -> list[EvalCase]:
        bp = _write_brands_jsonl(tmp_path)
        op = _write_offers_jsonl(tmp_path)
        return build_eval_cases(brands_path=bp, offers_path=op, **kwargs)

    def test_returns_list_of_eval_cases(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        assert all(isinstance(c, EvalCase) for c in cases)

    def test_all_task_types_present(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        task_types = {c.task_type for c in cases}
        assert "offer_exact_lookup" in task_types
        assert "offer_brand_lookup" in task_types
        assert "offer_domain_lookup" in task_types
        assert "brand_lookup" in task_types
        assert "domain_to_brand" in task_types

    def test_offer_exact_lookup_has_gold_offer_and_brand(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        exact = [c for c in cases if c.task_type == "offer_exact_lookup"]
        assert exact
        for c in exact:
            assert len(c.gold_offer_ids) == 1
            assert len(c.gold_brand_ids) == 1
            assert c.expected_doc_type == "offer"

    def test_offer_exact_lookup_query_contains_brand_and_country(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        exact = [c for c in cases if c.task_type == "offer_exact_lookup"]
        # At least one query should mention ASOS and GB
        queries = [c.query for c in exact]
        assert any("ASOS" in q and "GB" in q for q in queries)

    def test_offer_brand_lookup_has_all_offer_ids(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        brand_offers = [c for c in cases
                        if c.task_type == "offer_brand_lookup"
                        and "b-001" in c.gold_brand_ids]
        assert brand_offers
        # ASOS has o-001 and o-002
        for c in brand_offers:
            assert set(c.gold_offer_ids) == {"o-001", "o-002"}

    def test_offer_domain_lookup_only_when_domains_exist(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        domain_cases = [c for c in cases if c.task_type == "offer_domain_lookup"]
        # NoDomain brand (b-003) has no domains — should produce no domain cases
        for c in domain_cases:
            assert "b-003" not in c.gold_brand_ids

    def test_brand_lookup_expected_doc_type(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        brand_cases = [c for c in cases if c.task_type == "brand_lookup"]
        assert brand_cases
        for c in brand_cases:
            assert c.expected_doc_type == "brand"
            assert len(c.gold_brand_ids) == 1

    def test_domain_to_brand_only_when_domains_exist(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        d2b = [c for c in cases if c.task_type == "domain_to_brand"]
        # NoDomain brand should not appear
        for c in d2b:
            assert "b-003" not in c.gold_brand_ids
        # ASOS has 2 domains → 2 domain_to_brand cases
        asos_d2b = [c for c in d2b if "b-001" in c.gold_brand_ids]
        assert len(asos_d2b) == 2

    def test_no_duplicates(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        from mcp_server.rag_eval.dataset_builder import _dedup_key
        keys = [_dedup_key(c) for c in cases]
        assert len(keys) == len(set(keys))

    def test_eval_ids_are_unique(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        ids = [c.eval_id for c in cases]
        assert len(ids) == len(set(ids))

    def test_expected_fields_preserved(self, tmp_path: Path) -> None:
        cases = self._build(tmp_path)
        exact = next(c for c in cases
                     if c.task_type == "offer_exact_lookup"
                     and c.gold_offer_ids == ["o-001"])
        assert exact.expected_fields.brand_name == "ASOS"
        assert exact.expected_fields.country_code == "GB"
        assert exact.expected_fields.summary == "20% off everything"

    def test_max_offers_limits_output(self, tmp_path: Path) -> None:
        cases_all = self._build(tmp_path)
        cases_limited = self._build(tmp_path, max_offers=1)
        assert len(cases_limited) < len(cases_all)

    def test_max_brands_limits_output(self, tmp_path: Path) -> None:
        cases_all = self._build(tmp_path)
        cases_limited = self._build(tmp_path, max_brands=1)
        assert len(cases_limited) < len(cases_all)

    def test_seed_is_deterministic(self, tmp_path: Path) -> None:
        cases_a = self._build(tmp_path, max_offers=2, seed=7)
        cases_b = self._build(tmp_path, max_offers=2, seed=7)
        assert [c.eval_id for c in cases_a] == [c.eval_id for c in cases_b]

    def test_invalid_offer_skipped(self, tmp_path: Path) -> None:
        # o-bad has empty brand_id — should not appear in any case
        cases = self._build(tmp_path)
        all_offer_ids = [oid for c in cases for oid in c.gold_offer_ids]
        assert "o-bad" not in all_offer_ids

    def test_brand_without_offers_still_gets_brand_cases(self, tmp_path: Path) -> None:
        # b-003 (NoDomain) has no offers but should still get brand_lookup cases
        cases = self._build(tmp_path)
        b3_brand = [c for c in cases
                    if c.task_type == "brand_lookup" and "b-003" in c.gold_brand_ids]
        assert b3_brand


# ---------------------------------------------------------------------------
# build_eval_cases — CSV fallback
# ---------------------------------------------------------------------------

class TestBuildEvalCasesCsvFallback:
    def test_csv_brands_and_offers(self, tmp_path: Path) -> None:
        bp = _write_brands_csv(tmp_path)
        op = _write_offers_csv(tmp_path)
        cases = build_eval_cases(brands_path=bp, offers_path=op)
        task_types = {c.task_type for c in cases}
        assert "offer_exact_lookup" in task_types
        assert "brand_lookup" in task_types

    def test_csv_produces_same_task_types_as_jsonl(self, tmp_path: Path) -> None:
        bp_j = _write_brands_jsonl(tmp_path / "j")
        op_j = _write_offers_jsonl(tmp_path / "j")
        bp_c = _write_brands_csv(tmp_path / "c")
        op_c = _write_offers_csv(tmp_path / "c")
        cases_j = build_eval_cases(brands_path=bp_j, offers_path=op_j)
        cases_c = build_eval_cases(brands_path=bp_c, offers_path=op_c)
        assert {c.task_type for c in cases_j} == {c.task_type for c in cases_c}


# ---------------------------------------------------------------------------
# JSONL round-trip
# ---------------------------------------------------------------------------

class TestJsonlRoundtrip:
    def test_write_and_reload(self, tmp_path: Path) -> None:
        bp = _write_brands_jsonl(tmp_path)
        op = _write_offers_jsonl(tmp_path)
        cases = build_eval_cases(brands_path=bp, offers_path=op)

        out = tmp_path / "eval_cases.jsonl"
        write_jsonl(out, [c.to_dict() for c in cases])
        reloaded = [EvalCase.from_dict(d) for d in load_jsonl(out)]

        assert len(reloaded) == len(cases)
        assert reloaded[0].eval_id == cases[0].eval_id
        assert reloaded[0].task_type == cases[0].task_type

    def test_all_required_fields_present_in_output(self, tmp_path: Path) -> None:
        bp = _write_brands_jsonl(tmp_path)
        op = _write_offers_jsonl(tmp_path)
        cases = build_eval_cases(brands_path=bp, offers_path=op)

        out = tmp_path / "eval_cases.jsonl"
        write_jsonl(out, [c.to_dict() for c in cases])
        records = load_jsonl(out)

        for r in records:
            assert "eval_id" in r
            assert "query" in r
            assert "task_type" in r
            assert "gold_offer_ids" in r
            assert "gold_brand_ids" in r
            assert "expected_fields" in r
