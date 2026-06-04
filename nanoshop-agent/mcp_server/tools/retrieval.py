"""Rule-based product retrieval from local JSONL catalog.

Designed to be a drop-in replacement target: swap _score_product() with
BM25 or embedding similarity without changing the public interface.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution — works regardless of cwd
# ---------------------------------------------------------------------------

_CATALOG_PATH = Path(__file__).parents[2] / "data" / "products.jsonl"

# ---------------------------------------------------------------------------
# must_have normalisation: map user-facing labels → (field_path, matcher)
# ---------------------------------------------------------------------------

# Each rule is (pattern_in_must_have, checker(product) -> bool)
_MUST_HAVE_RULES: list[tuple[re.Pattern[str], Any]] = [
    # USB-C / Type-C
    (re.compile(r"USB-?C|Type-?C|一线连接", re.I),
     lambda p: bool(p.get("specs", {}).get("usb_c") or p.get("specs", {}).get("usb_c_ports", 0))),
    # Thunderbolt
    (re.compile(r"雷电|Thunderbolt", re.I),
     lambda p: bool(p.get("specs", {}).get("thunderbolt"))),
    # 4K
    (re.compile(r"4K"),
     lambda p: "3840" in str(p.get("specs", {}).get("resolution", ""))
               or "4K" in p.get("title", "")),
    # 2K
    (re.compile(r"2K"),
     lambda p: "2560" in str(p.get("specs", {}).get("resolution", ""))
               or "2K" in p.get("title", "")),
    # high refresh rate
    (re.compile(r"高刷新率|144Hz|165Hz|240Hz", re.I),
     lambda p: int(p.get("specs", {}).get("refresh_rate_hz", 0)) >= 144),
    # wireless
    (re.compile(r"无线|wireless", re.I),
     lambda p: bool(p.get("specs", {}).get("wireless"))),
    # bluetooth
    (re.compile(r"蓝牙|bluetooth", re.I),
     lambda p: bool(p.get("specs", {}).get("bluetooth"))),
    # ANC / noise cancelling
    (re.compile(r"主动降噪|ANC|降噪", re.I),
     lambda p: bool(p.get("specs", {}).get("anc"))),
    # mechanical keyboard
    (re.compile(r"机械键盘|机械", re.I),
     lambda p: bool(p.get("specs", {}).get("mechanical"))),
    # size in inches  e.g. "27寸"
    (re.compile(r"(\d{2}(?:\.\d)?)寸"),
     None),  # handled separately below — needs the captured number
]

# Category label (Chinese) → jsonl category field value
_CATEGORY_MAP: dict[str, str] = {
    "显示器": "显示器",
    "耳机": "耳机",
    "键盘": "键盘",
    "鼠标": "鼠标",
    "笔记本": "笔记本",
    "NAS": "NAS",
    "相机": "相机",
    # enum values from schemas.py also accepted
    "electronics": "electronics",
}

# ---------------------------------------------------------------------------
# Catalog loader (cached at module level)
# ---------------------------------------------------------------------------

_catalog: list[dict] | None = None


def _load_catalog(path: Path = _CATALOG_PATH) -> list[dict]:
    global _catalog
    if _catalog is None:
        with path.open(encoding="utf-8") as f:
            _catalog = [json.loads(line) for line in f if line.strip()]
    return _catalog


# ---------------------------------------------------------------------------
# Hard filters
# ---------------------------------------------------------------------------

def _passes_category(product: dict, intent: dict) -> bool:
    cat = intent.get("category")
    if not cat:
        return True
    # "electronics" is the generic fallback enum value — too broad to filter on;
    # keyword scoring will rank the right category higher naturally.
    if cat == "electronics":
        return True
    prod_cat = product.get("category", "")
    mapped = _CATEGORY_MAP.get(cat, cat)
    return prod_cat == mapped or prod_cat == cat


def _passes_budget(product: dict, intent: dict) -> bool:
    price = product.get("price", 0)
    budget_max = intent.get("budget_max")
    budget_min = intent.get("budget_min")
    if budget_max is not None and price > budget_max:
        return False
    if budget_min is not None and price < budget_min:
        return False
    return True


def _passes_must_have(product: dict, must_have: list[str]) -> tuple[bool, list[str]]:
    """Return (passed, list_of_failed_requirements)."""
    failed: list[str] = []
    for requirement in must_have:
        # skip brand requirements — handled in scoring, not hard filter
        if requirement.startswith("品牌:"):
            continue
        matched_rule = False
        # size rule needs special handling
        size_m = re.match(r"(\d{2}(?:\.\d)?)寸", requirement)
        if size_m:
            target = float(size_m.group(1))
            specs = product.get("specs", {})
            actual = specs.get("size_inch") or specs.get("screen_inch")
            if actual is not None and abs(float(actual) - target) < 0.5:
                matched_rule = True
            if not matched_rule:
                failed.append(requirement)
            continue
        for pattern, checker in _MUST_HAVE_RULES:
            if pattern.search(requirement):
                if checker is not None and checker(product):
                    matched_rule = True
                break
        if not matched_rule and checker is not None:
            # requirement matched a rule pattern but product failed the check
            for pattern, checker in _MUST_HAVE_RULES:
                if pattern.search(requirement) and checker is not None:
                    if not checker(product):
                        failed.append(requirement)
                    break
    return len(failed) == 0, failed


# ---------------------------------------------------------------------------
# Keyword scoring (replace this function with BM25/embedding later)
# ---------------------------------------------------------------------------

def _build_search_text(product: dict) -> str:
    """Flatten product fields into a single searchable string."""
    parts = [
        product.get("title", ""),
        product.get("brand", ""),
        product.get("model", ""),
        product.get("category", ""),
        " ".join(str(v) for v in product.get("specs", {}).values()),
        " ".join(product.get("reviews", {}).get("pros", [])),
        " ".join(product.get("reviews", {}).get("cons", [])),
    ]
    return " ".join(parts).lower()


def _score_product(product: dict, intent: dict) -> float:
    """Return a relevance score in [0, 1]. Higher is better."""
    query_tokens = re.findall(r"[\w一-鿿]+", intent.get("query", "").lower())
    text = _build_search_text(product)

    if not query_tokens:
        return 0.5  # no query → neutral score

    hits = sum(1 for tok in query_tokens if tok in text)
    token_score = hits / len(query_tokens)

    # bonus: brand preference from must_have
    brand_bonus = 0.0
    for req in intent.get("must_have", []):
        if req.startswith("品牌:"):
            brand = req[3:].lower()
            if brand in text:
                brand_bonus = 0.2
                break

    # bonus: soft preferences
    pref_bonus = 0.0
    for pref in intent.get("soft_preferences", []):
        pref_tokens = re.findall(r"[\w一-鿿]+", pref.lower())
        if any(tok in text for tok in pref_tokens):
            pref_bonus += 0.05

    # rating signal (normalised to 0-0.1 range)
    rating = product.get("reviews", {}).get("rating", 0) or 0
    rating_bonus = (rating / 5.0) * 0.1

    raw = token_score + brand_bonus + pref_bonus + rating_bonus
    return min(raw, 1.0)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def search_products_impl(intent: dict, top_k: int = 10) -> dict:
    """Search the local catalog and return top_k candidates.

    Args:
        intent: ShoppingIntent-compatible dict (output of parse_intent).
        top_k:  Maximum number of candidates to return.

    Returns:
        {
            "candidates": [...],   # list of candidate dicts
            "total_before_filter": int,
            "total_after_filter": int,
        }
    """
    catalog = _load_catalog()
    must_have: list[str] = intent.get("must_have", [])

    scored: list[tuple[float, dict, list[str]]] = []

    for product in catalog:
        # --- hard filters ---
        if not _passes_category(product, intent):
            continue
        if not _passes_budget(product, intent):
            continue
        passed, failed = _passes_must_have(product, must_have)
        if not passed:
            continue

        score = _score_product(product, intent)
        scored.append((score, product, failed))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]

    candidates = []
    for score, product, _ in top:
        candidates.append({
            "id": product["id"],
            "title": product["title"],
            "brand": product.get("brand"),
            "model": product.get("model"),
            "category": product.get("category"),
            "price": product["price"],
            "currency": product.get("currency", "CNY"),
            "source_url": product.get("source_url"),
            "rating": product.get("reviews", {}).get("rating"),
            "review_count": product.get("reviews", {}).get("count"),
            "specs": product.get("specs", {}),
            "reviews": product.get("reviews", {}),
            "_score": round(score, 4),
        })

    return {
        "candidates": candidates,
        "total_before_filter": len(catalog),
        "total_after_filter": len(scored),
    }


# ---------------------------------------------------------------------------
# RAG search — Kindred ecommerce dataset via RAGService
# ---------------------------------------------------------------------------

_DEFAULT_RAG_INDEX_DIR = Path(__file__).parents[2] / ".rag_index"

_rag_service = None
_rag_load_error: str | None = None


def _get_rag_service():
    global _rag_service, _rag_load_error
    if _rag_service is not None:
        return _rag_service
    if _rag_load_error is not None:
        return None

    import os
    index_dir = Path(os.getenv("RAG_INDEX_DIR", str(_DEFAULT_RAG_INDEX_DIR)))
    if not index_dir.exists():
        _rag_load_error = (
            "RAG index not found. Run scripts/build_rag_index.py first."
        )
        return None

    try:
        from mcp_server.rag.config import RAGConfig
        from mcp_server.rag.service import RAGService
        cfg = RAGConfig(index_dir=index_dir)
        _rag_service = RAGService.load(index_dir, config=cfg)
    except Exception as exc:
        _rag_load_error = f"Failed to load RAGService: {exc}"

    return _rag_service


def rag_search_impl(
    query: str,
    top_k: int = 5,
    doc_type: str | None = None,
    filters: dict | None = None,
) -> dict:
    """Search the Kindred ecommerce dataset using hybrid RAG.

    Args:
        query:    Natural language search query.
        top_k:    Maximum results to return (default 5).
        doc_type: "brand", "offer", or None / "all" for both.
        filters:  Optional metadata filters (e.g. {"brand": "ASOS"}).

    Returns a dict with keys: query, total, results, evidence.
    On error returns {"error": "<message>"}.
    """
    svc = _get_rag_service()
    if svc is None:
        logger.warning("[RAG] Service unavailable: %s", _rag_load_error)
        return {"error": _rag_load_error or "RAGService unavailable"}

    resolved_doc_type = doc_type or "all"
    if resolved_doc_type not in ("brand", "offer", "all"):
        return {"error": f"Invalid doc_type '{doc_type}'. Must be 'brand', 'offer', or 'all'."}

    logger.info("[RAG] query=%r  top_k=%d  doc_type=%s  filters=%s", query, top_k, resolved_doc_type, filters)
    t0 = time.perf_counter()

    try:
        from mcp_server.rag.schemas import RAGSearchRequest
        request = RAGSearchRequest(
            query=query,
            top_k=top_k,
            doc_type=resolved_doc_type,  # type: ignore[arg-type]
            filters=filters or {},
        )
        response = svc.search(request)
        elapsed = time.perf_counter() - t0

        results_out = [
            {
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "doc_type": r.chunk.doc_type,
                "text": r.chunk.text,
                "score": r.score,
                "metadata": r.chunk.metadata,
            }
            for r in response.results
        ]

        logger.info(
            "[RAG] done in %.3fs  total=%d  top results: %s",
            elapsed,
            response.total,
            [(r["doc_id"], round(r["score"], 4)) for r in results_out[:3]],
        )
        for i, r in enumerate(results_out):
            logger.debug("[RAG] result[%d] score=%.4f doc_id=%s text=%r", i, r["score"], r["doc_id"], r["text"][:120])

        return {
            "query": response.query,
            "total": response.total,
            "results": results_out,
            "evidence": [
                {
                    "text": e.text,
                    "source": e.source,
                    "field": e.field,
                    "score": e.score,
                }
                for e in response.evidence
            ],
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        logger.error("[RAG] failed after %.3fs: %s", elapsed, exc, exc_info=True)
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json as _json
    from pathlib import Path as _Path
    import sys
    sys.path.insert(0, str(_Path(__file__).parents[2]))
    from mcp_server.tools.intent import parse_intent

    cases = [
        "推荐一款27寸显示器，预算3000内，写代码舒服，不喜欢曲面屏，MacBook一线连接",
        "想买一个降噪耳机，预算1500左右，通勤用",
        "找一款机械键盘，不超过500元，蓝牙连接",
        "笔记本推荐，预算10000，雷电接口，轻薄",
    ]

    for q in cases:
        intent = parse_intent(q)
        result = search_products_impl(intent, top_k=3)
        print(f"\nQuery : {q}")
        print(f"Filter: {result['total_after_filter']}/{result['total_before_filter']} passed")
        for c in result["candidates"]:
            print(f"  [{c['_score']:.3f}] {c['id']} {c['title']} ¥{c['price']}")
