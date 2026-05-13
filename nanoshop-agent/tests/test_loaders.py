"""Unit tests for rag/loaders.py."""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import pytest

from mcp_server.rag.loaders import (
    load_brands_csv,
    load_brands_jsonl,
    load_offers_csv,
    load_dataset,
)
from mcp_server.rag.schemas import RAGDocument

# ---------------------------------------------------------------------------
# Fixtures: tiny in-memory files written to a temp dir
# ---------------------------------------------------------------------------

BRANDS_JSONL_ROWS = [
    {"brand_id": "b-001", "name": "ASOS", "logo": "https://example.com/asos.png", "domains": ["asos.com", "m.asos.com"]},
    {"brand_id": "b-002", "name": "Nike", "logo": None, "domains": ["nike.com"]},
    {"brand_id": "b-003", "name": "NoName", "logo": None, "domains": []},
]

BRANDS_CSV_ROWS = [
    {"brand_id": "b-001", "name": "ASOS",  "logo": "https://example.com/asos.png", "domains": "asos.com"},
    {"brand_id": "b-001", "name": "ASOS",  "logo": "https://example.com/asos.png", "domains": "m.asos.com"},
    {"brand_id": "b-002", "name": "Nike",  "logo": "",                              "domains": "nike.com"},
]

OFFERS_CSV_ROWS = [
    {"id": "o-001", "brand_id": "b-001", "brand_name": "ASOS", "summary": "20% off everything", "redeem_url": "https://asos.com/deal", "sample_q": "Discount codes from ASOS in GB", "country_code": "GB"},
    {"id": "o-002", "brand_id": "b-002", "brand_name": "Nike", "summary": "",                    "redeem_url": "https://nike.com/deal", "sample_q": "Nike deals in US",               "country_code": "US"},
    # row with missing summary — should not crash
    {"id": "o-003", "brand_id": "b-001", "brand_name": "ASOS", "summary": None,                  "redeem_url": "",                     "sample_q": "ASOS sale AU",                  "country_code": "AU"},
]


@pytest.fixture()
def tmp_dataset(tmp_path: Path) -> Path:
    """Write fixture data to a temp directory mirroring the real dataset layout."""
    (tmp_path / "data" / "jsonl").mkdir(parents=True)
    (tmp_path / "data" / "csv").mkdir(parents=True)

    # brands.jsonl
    with (tmp_path / "data" / "jsonl" / "brands.jsonl").open("w", encoding="utf-8") as f:
        for row in BRANDS_JSONL_ROWS:
            f.write(json.dumps(row) + "\n")

    # brands.csv
    with (tmp_path / "data" / "csv" / "brands.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["brand_id", "name", "logo", "domains"])
        writer.writeheader()
        writer.writerows(BRANDS_CSV_ROWS)

    # offers.csv  (None → empty string for csv)
    with (tmp_path / "data" / "csv" / "offers.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "brand_id", "brand_name", "summary", "redeem_url", "sample_q", "country_code"])
        writer.writeheader()
        for row in OFFERS_CSV_ROWS:
            writer.writerow({k: (v or "") for k, v in row.items()})

    return tmp_path


# ---------------------------------------------------------------------------
# load_brands_jsonl
# ---------------------------------------------------------------------------

def test_load_brands_jsonl_count(tmp_dataset):
    docs = load_brands_jsonl(tmp_dataset / "data" / "jsonl" / "brands.jsonl")
    assert len(docs) == 3


def test_load_brands_jsonl_fields(tmp_dataset):
    docs = load_brands_jsonl(tmp_dataset / "data" / "jsonl" / "brands.jsonl")
    asos = next(d for d in docs if d.doc_id == "b-001")
    assert asos.doc_type == "brand"
    assert asos.title == "ASOS"
    assert "asos.com" in asos.text
    assert "m.asos.com" in asos.text
    assert asos.metadata["brand_id"] == "b-001"
    assert isinstance(asos.metadata["domains"], list)


def test_load_brands_jsonl_limit(tmp_dataset):
    docs = load_brands_jsonl(tmp_dataset / "data" / "jsonl" / "brands.jsonl", limit=2)
    assert len(docs) == 2


def test_load_brands_jsonl_missing_file():
    docs = load_brands_jsonl(Path("/nonexistent/brands.jsonl"))
    assert docs == []


def test_load_brands_jsonl_skips_malformed(tmp_path):
    bad = tmp_path / "brands.jsonl"
    bad.write_text('{"brand_id":"ok","name":"Good","domains":["good.com"]}\n{bad json\n', encoding="utf-8")
    docs = load_brands_jsonl(bad)
    assert len(docs) == 1
    assert docs[0].doc_id == "ok"


# ---------------------------------------------------------------------------
# load_brands_csv
# ---------------------------------------------------------------------------

def test_load_brands_csv_count(tmp_dataset):
    docs = load_brands_csv(tmp_dataset / "data" / "csv" / "brands.csv")
    assert len(docs) == 2  # b-001 and b-002 grouped


def test_load_brands_csv_domains_merged(tmp_dataset):
    docs = load_brands_csv(tmp_dataset / "data" / "csv" / "brands.csv")
    asos = next(d for d in docs if d.doc_id == "b-001")
    assert "asos.com" in asos.metadata["domains"]
    assert "m.asos.com" in asos.metadata["domains"]


def test_load_brands_csv_missing_file():
    docs = load_brands_csv(Path("/nonexistent/brands.csv"))
    assert docs == []


# ---------------------------------------------------------------------------
# load_offers_csv
# ---------------------------------------------------------------------------

def test_load_offers_csv_count(tmp_dataset):
    docs = load_offers_csv(tmp_dataset / "data" / "csv" / "offers.csv")
    assert len(docs) == 3


def test_load_offers_csv_fields(tmp_dataset):
    docs = load_offers_csv(tmp_dataset / "data" / "csv" / "offers.csv")
    o1 = next(d for d in docs if d.doc_id == "o-001")
    assert o1.doc_type == "offer"
    assert o1.title == "20% off everything"
    assert "ASOS" in o1.text
    assert "GB" in o1.text
    assert o1.metadata["country_code"] == "GB"


def test_load_offers_csv_missing_summary_does_not_crash(tmp_dataset):
    docs = load_offers_csv(tmp_dataset / "data" / "csv" / "offers.csv")
    o3 = next(d for d in docs if d.doc_id == "o-003")
    assert o3.doc_type == "offer"
    assert o3.metadata["summary"] is None


def test_load_offers_csv_limit(tmp_dataset):
    docs = load_offers_csv(tmp_dataset / "data" / "csv" / "offers.csv", limit=1)
    assert len(docs) == 1


def test_load_offers_csv_missing_file():
    docs = load_offers_csv(Path("/nonexistent/offers.csv"))
    assert docs == []


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------

def test_load_dataset_combined(tmp_dataset):
    docs = load_dataset(tmp_dataset)
    brands = [d for d in docs if d.doc_type == "brand"]
    offers = [d for d in docs if d.doc_type == "offer"]
    assert len(brands) == 3
    assert len(offers) == 3


def test_load_dataset_limits(tmp_dataset):
    docs = load_dataset(tmp_dataset, limit_brands=1, limit_offers=2)
    assert sum(1 for d in docs if d.doc_type == "brand") == 1
    assert sum(1 for d in docs if d.doc_type == "offer") == 2


def test_load_dataset_all_are_rag_documents(tmp_dataset):
    docs = load_dataset(tmp_dataset)
    for doc in docs:
        assert isinstance(doc, RAGDocument)
        assert doc.doc_id
        assert doc.doc_type in ("brand", "offer")
        assert isinstance(doc.text, str)
        assert isinstance(doc.metadata, dict)
