"""Build and persist EvalDataset objects.

Supports two sources:
  1. The existing eval/rag_queries.jsonl format (query + expected_doc_type + note)
  2. A richer format that also carries relevant_doc_ids

Also builds EvalCase JSONL from raw brand/offer data files.

Datasets are saved as JSONL under mcp_server/rag_eval/datasets/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalDataset,
    EvalQuery,
    ExpectedFields,
    write_jsonl,
)

logger = logging.getLogger(__name__)

# Default location for bundled datasets
_DATASETS_DIR = Path(__file__).parent / "datasets"


# ---------------------------------------------------------------------------
# Loading (original — unchanged)
# ---------------------------------------------------------------------------

def load_from_jsonl(path: Path | str, name: str | None = None) -> EvalDataset:
    """Load an EvalDataset from a JSONL file.

    Each line must be a JSON object with at least:
      - "query": str
      - "expected_doc_type": str

    Optional fields:
      - "query_id": str  (auto-generated if absent)
      - "relevant_doc_ids": list[str]
      - "note": str

    Compatible with the existing eval/rag_queries.jsonl format.
    """
    path = Path(path)
    dataset_name = name or path.stem
    queries: list[EvalQuery] = []

    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON — {exc}") from exc

            if "query" not in raw or "expected_doc_type" not in raw:
                raise ValueError(
                    f"{path}:{lineno}: missing required fields 'query' and/or 'expected_doc_type'"
                )

            query_id = raw.get("query_id") or f"q{lineno:04d}"
            queries.append(EvalQuery(
                query_id=query_id,
                query=raw["query"],
                expected_doc_type=raw["expected_doc_type"],
                relevant_doc_ids=raw.get("relevant_doc_ids", []),
                note=raw.get("note", ""),
            ))

    return EvalDataset(name=dataset_name, queries=queries)


def load_builtin(name: str = "rag_queries") -> EvalDataset:
    """Load a dataset bundled with the package from datasets/."""
    path = _DATASETS_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Built-in dataset '{name}' not found at {path}.\n"
            "Run `rag-eval build-dataset` to create it, or pass --dataset-path."
        )
    return load_from_jsonl(path, name=name)


# ---------------------------------------------------------------------------
# Building from the existing eval/ directory (original — unchanged)
# ---------------------------------------------------------------------------

def build_from_eval_dir(
    eval_dir: Path | str,
    output_path: Path | str | None = None,
) -> EvalDataset:
    """Convert eval/rag_queries.jsonl into an EvalDataset and optionally save it."""
    eval_dir = Path(eval_dir)
    source = eval_dir / "rag_queries.jsonl"
    if not source.exists():
        raise FileNotFoundError(f"rag_queries.jsonl not found in {eval_dir}")

    dataset = load_from_jsonl(source, name="rag_queries")

    dest = Path(output_path) if output_path else _DATASETS_DIR / "rag_queries.jsonl"
    save(dataset, dest)
    return dataset


# ---------------------------------------------------------------------------
# Creating datasets programmatically (original — unchanged)
# ---------------------------------------------------------------------------

def make_dataset(
    queries: list[dict],
    name: str | None = None,
) -> EvalDataset:
    """Create an EvalDataset from a list of dicts."""
    import uuid
    dataset_name = name or f"dataset_{uuid.uuid4().hex[:8]}"
    eval_queries: list[EvalQuery] = []
    for i, raw in enumerate(queries, 1):
        query_id = raw.get("query_id") or f"q{i:04d}"
        eval_queries.append(EvalQuery(
            query_id=query_id,
            query=raw["query"],
            expected_doc_type=raw["expected_doc_type"],
            relevant_doc_ids=raw.get("relevant_doc_ids", []),
            note=raw.get("note", ""),
        ))
    return EvalDataset(name=dataset_name, queries=eval_queries)


# ---------------------------------------------------------------------------
# Persistence (original — unchanged)
# ---------------------------------------------------------------------------

def save(dataset: EvalDataset, path: Path | str) -> None:
    """Write an EvalDataset to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for q in dataset.queries:
            fh.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Raw data loaders (independent of mcp_server.rag)
# ---------------------------------------------------------------------------

def _load_brands_jsonl(path: Path) -> list[dict[str, Any]]:
    brands: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("brands.jsonl line %d: invalid JSON, skipping", lineno)
                continue
            if not raw.get("brand_id") or not raw.get("name"):
                logger.debug("brands.jsonl line %d: missing brand_id or name, skipping", lineno)
                continue
            # normalise domains to list[str]
            domains = raw.get("domains") or []
            if isinstance(domains, str):
                domains = [domains] if domains else []
            raw["domains"] = [str(d).strip() for d in domains if str(d).strip()]
            brands.append(raw)
    return brands


def _load_brands_csv(path: Path) -> list[dict[str, Any]]:
    """CSV has one row per brand-domain pair; group by brand_id."""
    grouped: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            brand_id = (row.get("brand_id") or "").strip()
            name = (row.get("name") or "").strip()
            if not brand_id or not name:
                continue
            if brand_id not in grouped:
                grouped[brand_id] = {
                    "brand_id": brand_id,
                    "name": name,
                    "logo": (row.get("logo") or "").strip() or None,
                    "domains": [],
                }
            domain = (row.get("domains") or "").strip()
            if domain:
                grouped[brand_id]["domains"].append(domain)
    return list(grouped.values())


def _load_offers_jsonl(path: Path) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("offers.jsonl line %d: invalid JSON, skipping", lineno)
                continue
            if not raw.get("id") or not raw.get("brand_id"):
                logger.debug("offers.jsonl line %d: missing id or brand_id, skipping", lineno)
                continue
            offers.append(raw)
    return offers


def _load_offers_csv(path: Path) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for lineno, row in enumerate(reader, 1):
            offer_id = (row.get("id") or "").strip()
            brand_id = (row.get("brand_id") or "").strip()
            if not offer_id or not brand_id:
                logger.debug("offers.csv line %d: missing id or brand_id, skipping", lineno)
                continue
            # "undefined" redeem_url is treated as absent
            redeem_url = (row.get("redeem_url") or "").strip()
            if redeem_url.lower() == "undefined":
                redeem_url = ""
            offers.append({
                "id": offer_id,
                "brand_id": brand_id,
                "brand_name": (row.get("brand_name") or "").strip(),
                "summary": (row.get("summary") or "").strip() or None,
                "redeem_url": redeem_url or None,
                "sample_q": (row.get("sample_q") or "").strip() or None,
                "country_code": (row.get("country_code") or "").strip() or None,
            })
    return offers


def _resolve_paths(
    brands_path: Path | str | None,
    offers_path: Path | str | None,
) -> tuple[Path, Path]:
    """Return (brands_path, offers_path), trying JSONL then CSV fallbacks."""
    dataset_root = Path(__file__).parents[4] / "kindred-ecommerce-merchant-deals-dataset"

    if brands_path:
        bp = Path(brands_path)
    else:
        bp = dataset_root / "data" / "jsonl" / "brands.jsonl"
        if not bp.exists():
            bp = dataset_root / "data" / "csv" / "brands.csv"

    if offers_path:
        op = Path(offers_path)
    else:
        op = dataset_root / "data" / "jsonl" / "offers.jsonl"
        if not op.exists():
            op = dataset_root / "data" / "csv" / "offers.csv"

    return bp, op


def _load_brands(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return _load_brands_jsonl(path)
    return _load_brands_csv(path)


def _load_offers(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return _load_offers_jsonl(path)
    return _load_offers_csv(path)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _dedup_key(case: EvalCase) -> str:
    """Stable key for deduplication: query text + sorted gold ids."""
    gold = sorted(case.gold_offer_ids + case.gold_brand_ids)
    raw = f"{case.query.lower().strip()}|{'|'.join(gold)}"
    return hashlib.md5(raw.encode()).hexdigest()


def _eval_id(task_type: str, query: str, gold_ids: list[str]) -> str:
    """Deterministic eval_id from task_type + query + gold ids."""
    raw = f"{task_type}|{query.lower().strip()}|{'|'.join(sorted(gold_ids))}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Case generators (one per task type)
# ---------------------------------------------------------------------------

def _offer_exact_lookup_cases(
    offer: dict[str, Any],
    brand: dict[str, Any],
) -> list[EvalCase]:
    brand_name = (offer.get("brand_name") or brand.get("name") or "").strip()
    country_code = (offer.get("country_code") or "").strip()
    offer_id = offer["id"]
    brand_id = offer["brand_id"]

    if not brand_name or not country_code:
        return []

    queries = [
        f"Discount codes from {brand_name} in {country_code}",
        f"Any deals for {brand_name} in {country_code}?",
    ]
    cases: list[EvalCase] = []
    for q in queries:
        gold_ids = [offer_id, brand_id]
        cases.append(EvalCase(
            eval_id=_eval_id("offer_exact_lookup", q, gold_ids),
            query=q,
            task_type="offer_exact_lookup",
            gold_offer_ids=[offer_id],
            gold_brand_ids=[brand_id],
            expected_doc_type="offer",
            expected_fields=ExpectedFields(
                brand_name=brand_name,
                country_code=country_code,
                summary=offer.get("summary"),
                redeem_url=offer.get("redeem_url"),
            ),
            filters={"country_code": country_code},
            source="generated",
        ))
    return cases


def _offer_brand_lookup_cases(
    brand_id: str,
    brand_name: str,
    offer_ids: list[str],
) -> list[EvalCase]:
    if not brand_name or not offer_ids:
        return []

    queries = [
        f"Any deals for {brand_name}?",
        f"Offers from {brand_name}",
    ]
    cases: list[EvalCase] = []
    for q in queries:
        gold_ids = offer_ids + [brand_id]
        cases.append(EvalCase(
            eval_id=_eval_id("offer_brand_lookup", q, gold_ids),
            query=q,
            task_type="offer_brand_lookup",
            gold_offer_ids=offer_ids,
            gold_brand_ids=[brand_id],
            expected_doc_type="offer",
            expected_fields=ExpectedFields(brand_name=brand_name),
            source="generated",
        ))
    return cases


def _offer_domain_lookup_cases(
    brand_id: str,
    brand_name: str,
    domain: str,
    offer_ids: list[str],
    country_codes: list[str],
) -> list[EvalCase]:
    if not domain or not offer_ids:
        return []

    cases: list[EvalCase] = []

    q1 = f"Any discounts for {domain}?"
    gold_ids = offer_ids + [brand_id]
    cases.append(EvalCase(
        eval_id=_eval_id("offer_domain_lookup", q1, gold_ids),
        query=q1,
        task_type="offer_domain_lookup",
        gold_offer_ids=offer_ids,
        gold_brand_ids=[brand_id],
        expected_doc_type="offer",
        expected_fields=ExpectedFields(brand_name=brand_name, domain=domain),
        source="generated",
    ))

    for cc in country_codes[:1]:  # one country variant per domain to limit volume
        q2 = f"Promo codes for {domain} in {cc}"
        gold_ids2 = offer_ids + [brand_id]
        cases.append(EvalCase(
            eval_id=_eval_id("offer_domain_lookup", q2, gold_ids2),
            query=q2,
            task_type="offer_domain_lookup",
            gold_offer_ids=offer_ids,
            gold_brand_ids=[brand_id],
            expected_doc_type="offer",
            expected_fields=ExpectedFields(
                brand_name=brand_name, domain=domain, country_code=cc,
            ),
            filters={"country_code": cc},
            source="generated",
        ))

    return cases


def _brand_lookup_cases(brand: dict[str, Any]) -> list[EvalCase]:
    brand_id = brand.get("brand_id", "").strip()
    brand_name = brand.get("name", "").strip()
    if not brand_id or not brand_name:
        return []

    queries = [
        f"Find merchant {brand_name}",
        f"What domains belong to {brand_name}?",
    ]
    cases: list[EvalCase] = []
    for q in queries:
        cases.append(EvalCase(
            eval_id=_eval_id("brand_lookup", q, [brand_id]),
            query=q,
            task_type="brand_lookup",
            gold_brand_ids=[brand_id],
            expected_doc_type="brand",
            expected_fields=ExpectedFields(
                brand_name=brand_name,
                logo=brand.get("logo"),
            ),
            source="generated",
        ))
    return cases


def _domain_to_brand_cases(brand: dict[str, Any]) -> list[EvalCase]:
    brand_id = brand.get("brand_id", "").strip()
    brand_name = brand.get("name", "").strip()
    domains: list[str] = brand.get("domains") or []
    if not brand_id or not brand_name or not domains:
        return []

    cases: list[EvalCase] = []
    for domain in domains:
        q = f"Which brand owns {domain}?"
        cases.append(EvalCase(
            eval_id=_eval_id("domain_to_brand", q, [brand_id]),
            query=q,
            task_type="domain_to_brand",
            gold_brand_ids=[brand_id],
            expected_doc_type="brand",
            expected_fields=ExpectedFields(brand_name=brand_name, domain=domain),
            source="generated",
        ))
    return cases


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_eval_cases(
    brands_path: Path | str | None = None,
    offers_path: Path | str | None = None,
    max_brands: int | None = None,
    max_offers: int | None = None,
    seed: int = 42,
) -> list[EvalCase]:
    """Build EvalCase objects from brand and offer data files.

    Args:
        brands_path: Path to brands.jsonl or brands.csv. Auto-detected if None.
        offers_path: Path to offers.jsonl or offers.csv. Auto-detected if None.
        max_brands:  Cap on number of brands to process.
        max_offers:  Cap on number of offers to process.
        seed:        RNG seed for shuffling before applying limits.

    Returns:
        Deduplicated list of EvalCase objects.
    """
    bp, op = _resolve_paths(brands_path, offers_path)

    if not bp.exists():
        raise FileNotFoundError(f"Brands file not found: {bp}")
    if not op.exists():
        raise FileNotFoundError(f"Offers file not found: {op}")

    logger.info("Loading brands from %s", bp)
    brands_raw = _load_brands(bp)
    logger.info("Loading offers from %s", op)
    offers_raw = _load_offers(op)

    rng = random.Random(seed)
    if max_brands is not None:
        rng.shuffle(brands_raw)
        brands_raw = brands_raw[:max_brands]
    if max_offers is not None:
        rng.shuffle(offers_raw)
        offers_raw = offers_raw[:max_offers]

    # Index brands by brand_id for O(1) lookup
    brand_by_id: dict[str, dict[str, Any]] = {
        b["brand_id"]: b for b in brands_raw if b.get("brand_id")
    }

    # Index offer ids by brand_id
    offer_ids_by_brand: dict[str, list[str]] = defaultdict(list)
    country_codes_by_brand: dict[str, list[str]] = defaultdict(list)
    for offer in offers_raw:
        bid = offer.get("brand_id", "")
        oid = offer.get("id", "")
        cc = offer.get("country_code", "")
        if bid and oid:
            offer_ids_by_brand[bid].append(oid)
        if bid and cc and cc not in country_codes_by_brand[bid]:
            country_codes_by_brand[bid].append(cc)

    cases: list[EvalCase] = []
    seen: set[str] = set()

    def _add(new_cases: list[EvalCase]) -> None:
        for c in new_cases:
            key = _dedup_key(c)
            if key not in seen:
                seen.add(key)
                cases.append(c)

    # --- offer_exact_lookup and offer_domain_lookup (per offer) ---
    for offer in offers_raw:
        brand_id = offer.get("brand_id", "")
        brand = brand_by_id.get(brand_id, {})
        _add(_offer_exact_lookup_cases(offer, brand))

    # --- offer_brand_lookup and offer_domain_lookup (per brand) ---
    for brand in brands_raw:
        brand_id = brand.get("brand_id", "")
        brand_name = brand.get("name", "").strip()
        offer_ids = offer_ids_by_brand.get(brand_id, [])
        country_codes = country_codes_by_brand.get(brand_id, [])
        domains: list[str] = brand.get("domains") or []

        _add(_offer_brand_lookup_cases(brand_id, brand_name, offer_ids))

        for domain in domains:
            _add(_offer_domain_lookup_cases(
                brand_id, brand_name, domain, offer_ids, country_codes,
            ))

        _add(_brand_lookup_cases(brand))
        _add(_domain_to_brand_cases(brand))

    logger.info("Generated %d deduplicated eval cases", len(cases))
    return cases


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_counts(cases: list[EvalCase]) -> None:
    counts: dict[str, int] = defaultdict(int)
    for c in cases:
        counts[c.task_type] += 1
    total = sum(counts.values())
    print(f"\n{'Task type':<30}  {'Count':>6}")
    print("-" * 40)
    for task_type in sorted(counts):
        print(f"{task_type:<30}  {counts[task_type]:>6}")
    print("-" * 40)
    print(f"{'Total':<30}  {total:>6}\n")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Build EvalCase JSONL from brand and offer data files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--brands-path", default=None,
                        help="Path to brands.jsonl or brands.csv.")
    parser.add_argument("--offers-path", default=None,
                        help="Path to offers.jsonl or offers.csv.")
    parser.add_argument("--output-path", default=str(_DATASETS_DIR / "eval_cases.jsonl"),
                        help="Output JSONL path.")
    parser.add_argument("--max-brands", type=int, default=None,
                        help="Cap on brands to process.")
    parser.add_argument("--max-offers", type=int, default=None,
                        help="Cap on offers to process.")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for shuffling before limits.")
    args = parser.parse_args(argv)

    cases = build_eval_cases(
        brands_path=args.brands_path,
        offers_path=args.offers_path,
        max_brands=args.max_brands,
        max_offers=args.max_offers,
        seed=args.seed,
    )

    output_path = Path(args.output_path)
    write_jsonl(output_path, [c.to_dict() for c in cases])
    logger.info("Wrote %d cases to %s", len(cases), output_path)
    _print_counts(cases)


if __name__ == "__main__":
    main()
