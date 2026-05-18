"""Load brands and offers from the Kindred dataset into RAGDocuments.

Three source formats are supported:
  - data/csv/brands.csv   (brand_id, name, logo, domains — one row per domain)
  - data/csv/offers.csv   (id, brand_id, brand_name, summary, redeem_url, sample_q, country_code)
  - data/jsonl/brands.jsonl (brand_id, name, logo, domains[] — one JSON object per line)

All loaders skip malformed rows and log a warning rather than raising.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from mcp_server.rag.normalizer import brand_to_doc, offer_to_doc
from mcp_server.rag.schemas import RAGDocument

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_brands_csv(path: Path | str, limit: int | None = None) -> list[RAGDocument]:
    """Load data/csv/brands.csv.

    CSV has one row per brand-domain pair; rows are grouped by brand_id so
    each brand becomes a single RAGDocument with all its domains in the text.
    """
    path = Path(path)
    brands: dict[str, dict] = {}  # brand_id → accumulated data

    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    brand_id = row["brand_id"].strip()
                    if not brand_id:
                        continue
                    if brand_id not in brands:
                        brands[brand_id] = {
                            "brand_id": brand_id,
                            "name": row.get("name", "").strip(),
                            "logo": row.get("logo", "").strip() or None,
                            "domains": [],
                        }
                    domain = row.get("domains", "").strip()
                    if domain:
                        brands[brand_id]["domains"].append(domain)
                except Exception as e:
                    logger.warning("brands.csv: skipping row %s: %s", row, e)
    except FileNotFoundError:
        logger.error("brands.csv not found: %s", path)
        return []

    docs: list[RAGDocument] = []
    for raw in brands.values():
        if limit is not None and len(docs) >= limit:
            break
        try:
            docs.append(brand_to_doc(raw))
        except Exception as e:
            logger.warning("brands.csv: skipping brand %s: %s", raw.get("brand_id"), e)
    return docs


def load_brands_jsonl(path: Path | str, limit: int | None = None) -> list[RAGDocument]:
    """Load data/jsonl/brands.jsonl (one JSON object per line)."""
    path = Path(path)
    docs: list[RAGDocument] = []

    try:
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if limit is not None and len(docs) >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    docs.append(brand_to_doc(raw))
                except Exception as e:
                    logger.warning("brands.jsonl line %d: skipping: %s", lineno, e)
    except FileNotFoundError:
        logger.error("brands.jsonl not found: %s", path)

    return docs


def load_offers_csv(path: Path | str, limit: int | None = None) -> list[RAGDocument]:
    """Load data/csv/offers.csv."""
    path = Path(path)
    docs: list[RAGDocument] = []

    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for lineno, row in enumerate(reader, 1):
                if limit is not None and len(docs) >= limit:
                    break
                try:
                    offer_id = row.get("id", "").strip()
                    if not offer_id:
                        logger.warning("offers.csv line %d: missing id, skipping", lineno)
                        continue
                    docs.append(offer_to_doc(row))
                except Exception as e:
                    logger.warning("offers.csv line %d: skipping: %s", lineno, e)
    except FileNotFoundError:
        logger.error("offers.csv not found: %s", path)

    return docs


def load_dataset(
    dataset_path: Path | str,
    limit_brands: int | None = None,
    limit_offers: int | None = None,
) -> list[RAGDocument]:
    """Load brands (from JSONL) and offers (from CSV) and return combined list.

    Uses brands.jsonl as the primary brand source (richer domains array).
    Falls back to brands.csv if jsonl is missing.
    """
    dataset_path = Path(dataset_path)
    brands_jsonl = dataset_path / "data" / "jsonl" / "brands.jsonl"
    brands_csv   = dataset_path / "data" / "csv"  / "brands.csv"
    offers_csv   = dataset_path / "data" / "csv"  / "offers.csv"

    if brands_jsonl.exists():
        brands = load_brands_jsonl(brands_jsonl, limit=limit_brands)
    else:
        logger.warning("brands.jsonl not found, falling back to brands.csv")
        brands = load_brands_csv(brands_csv, limit=limit_brands)

    offers = load_offers_csv(offers_csv, limit=limit_offers)
    return brands + offers


# ---------------------------------------------------------------------------
# Kept for backward compatibility with indexer.py
# ---------------------------------------------------------------------------

def load_brands(config) -> list[RAGDocument]:  # type: ignore[type-arg]
    return load_brands_jsonl(config.brands_jsonl, limit=config.max_docs)


def load_offers(config) -> list[RAGDocument]:  # type: ignore[type-arg]
    return load_offers_csv(config.offers_csv, limit=config.max_docs)


def load_all(config) -> list[RAGDocument]:  # type: ignore[type-arg]
    return load_brands(config) + load_offers(config)


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------

def _brand_to_doc(raw: dict) -> RAGDocument:
    brand_id = raw["brand_id"].strip()
    name = (raw.get("name") or "").strip()
    domains: list[str] = raw.get("domains") or []
    if isinstance(domains, str):
        domains = [domains]

    title = name or brand_id
    text = " ".join(filter(None, [name] + domains))

    return RAGDocument(
        doc_id=brand_id,
        doc_type="brand",
        title=title,
        text=text,
        metadata={
            "brand_id": brand_id,
            "name": name,
            "logo": raw.get("logo") or None,
            "domains": domains,
        },
    )


def _offer_to_doc(row: dict) -> RAGDocument:
    offer_id   = row["id"].strip()
    brand_name = (row.get("brand_name") or "").strip()
    summary    = (row.get("summary") or "").strip()
    sample_q   = (row.get("sample_q") or "").strip()
    country    = (row.get("country_code") or "").strip()
    redeem_url = (row.get("redeem_url") or "").strip()

    title = summary or sample_q or brand_name or offer_id
    text  = " ".join(filter(None, [brand_name, summary, sample_q, country]))

    return RAGDocument(
        doc_id=offer_id,
        doc_type="offer",
        title=title,
        text=text,
        metadata={
            "id": offer_id,
            "brand_id": (row.get("brand_id") or "").strip(),
            "brand_name": brand_name,
            "summary": summary or None,
            "redeem_url": redeem_url or None,
            "sample_q": sample_q or None,
            "country_code": country or None,
        },
    )
