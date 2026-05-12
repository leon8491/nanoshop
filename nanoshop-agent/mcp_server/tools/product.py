"""Batch product detail lookup from local JSONL catalog."""
from __future__ import annotations

import json
from pathlib import Path

_CATALOG_PATH = Path(__file__).parents[2] / "data" / "products.jsonl"

_catalog_index: dict[str, dict] | None = None


def _load_index(path: Path = _CATALOG_PATH) -> dict[str, dict]:
    global _catalog_index
    if _catalog_index is None:
        with path.open(encoding="utf-8") as f:
            _catalog_index = {
                p["id"]: p for line in f if line.strip() for p in [json.loads(line)]
            }
    return _catalog_index


def get_product_detail_impl(product_ids: list[str]) -> dict:
    """Fetch full detail for a batch of product IDs.

    Args:
        product_ids: List of product id strings (e.g. ["mon-001", "hp-002"]).

    Returns:
        {
            "products": {
                "<id>": { ...full fields... }   # found
                "<id>": { "id": "...", "found": False }  # not found
            },
            "found_count": int,
            "not_found_ids": [str, ...]
        }
    """
    index = _load_index()
    products: dict[str, dict] = {}
    not_found: list[str] = []

    for pid in product_ids:
        raw = index.get(pid)
        if raw is None:
            products[pid] = {"id": pid, "found": False}
            not_found.append(pid)
        else:
            products[pid] = {
                "id": raw["id"],
                "found": True,
                "title": raw.get("title"),
                "brand": raw.get("brand"),
                "model": raw.get("model"),
                "category": raw.get("category"),
                "price": raw.get("price"),
                "currency": raw.get("currency", "CNY"),
                "specs": raw.get("specs", {}),
                "reviews": raw.get("reviews", {}),
                "source_url": raw.get("source_url"),
                "updated_at": raw.get("updated_at"),
            }

    return {
        "products": products,
        "found_count": len(product_ids) - len(not_found),
        "not_found_ids": not_found,
    }


if __name__ == "__main__":
    import json as _json

    result = get_product_detail_impl(["mon-001", "hp-002", "kb-005", "FAKE-999"])
    print(f"found_count : {result['found_count']}")
    print(f"not_found   : {result['not_found_ids']}")
    for pid, detail in result["products"].items():
        if detail["found"]:
            print(f"\n[{pid}] {detail['title']} ¥{detail['price']}")
            print(f"  specs   : {detail['specs']}")
            print(f"  rating  : {detail['reviews'].get('rating')} ({detail['reviews'].get('count')} reviews)")
        else:
            print(f"\n[{pid}] NOT FOUND")
