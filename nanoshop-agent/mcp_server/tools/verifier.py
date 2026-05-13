"""Structured verifier: checks each product against the shopping intent."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))

from mcp_server.tools.product import get_product_detail_impl
from mcp_server.tools.ranking import (
    _has_usb_c, _has_thunderbolt, _is_curved, _is_wireless,
    _has_bluetooth, _has_anc, _is_mechanical, _refresh_rate,
    _resolution, _size_from_specs,
)

# ---------------------------------------------------------------------------
# Category label normalisation
# ---------------------------------------------------------------------------

_CATEGORY_ALIASES: dict[str, list[str]] = {
    "显示器": ["显示器", "monitor"],
    "耳机":   ["耳机", "headphone", "headset"],
    "键盘":   ["键盘", "keyboard"],
    "鼠标":   ["鼠标", "mouse"],
    "笔记本": ["笔记本", "laptop", "notebook"],
    "NAS":    ["nas", "NAS", "网络存储"],
    "相机":   ["相机", "camera"],
}

# How many days before updated_at is considered stale (warning only, not a hard block)
_STALE_DAYS = 400

# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_category_match(product: dict, intent: dict) -> dict:
    """Pass if product category aligns with the query's implied category."""
    prod_cat = (product.get("category") or "").lower()
    query = (intent.get("query") or "").lower()
    # if no category signal in query, skip
    matched_cat = None
    for cat, aliases in _CATEGORY_ALIASES.items():
        if any(a.lower() in query for a in aliases):
            matched_cat = cat
            break
    if matched_cat is None:
        return {"name": "category_match", "passed": True,
                "detail": "no category signal in query — skipped"}
    aliases = [a.lower() for a in _CATEGORY_ALIASES[matched_cat]]
    passed = prod_cat in aliases or matched_cat.lower() == prod_cat
    return {
        "name": "category_match",
        "passed": passed,
        "detail": (
            f"product category '{product.get('category')}' matches query category '{matched_cat}'"
            if passed
            else f"product category '{product.get('category')}' does not match expected '{matched_cat}'"
        ),
    }


def _check_in_budget(product: dict, intent: dict) -> dict:
    price = product.get("price", 0)
    budget_max = intent.get("budget_max")
    budget_min = intent.get("budget_min")
    if budget_max is None and budget_min is None:
        return {"name": "in_budget", "passed": True, "detail": "no budget constraint"}
    if budget_max is not None and price > budget_max:
        return {"name": "in_budget", "passed": False,
                "detail": f"¥{price} exceeds budget_max ¥{budget_max}"}
    if budget_min is not None and price < budget_min:
        return {"name": "in_budget", "passed": False,
                "detail": f"¥{price} below budget_min ¥{budget_min}"}
    return {"name": "in_budget", "passed": True,
            "detail": f"¥{price} within budget"}


def _check_must_have(product: dict, intent: dict) -> dict:
    specs = product.get("specs", {})
    must_have: list[str] = intent.get("must_have", [])
    if not must_have:
        return {"name": "must_have_satisfied", "passed": True, "detail": "no requirements"}

    failed: list[str] = []
    for req in must_have:
        if req.startswith("品牌:"):
            brand = req[3:].lower()
            if brand not in (product.get("brand") or "").lower():
                failed.append(req)
            continue
        size_m = re.match(r"(\d{2}(?:\.\d)?)寸", req)
        if size_m:
            target = float(size_m.group(1))
            actual = _size_from_specs(specs)
            if actual is None or abs(actual - target) >= 0.5:
                failed.append(req)
            continue
        rule_map: list[tuple[re.Pattern[str], bool]] = [
            (re.compile(r"USB-?C|Type-?C|一线连接", re.I), _has_usb_c(specs)),
            (re.compile(r"雷电|Thunderbolt", re.I),         _has_thunderbolt(specs)),
            (re.compile(r"4K"),                              "3840" in _resolution(specs)),
            (re.compile(r"2K"),                              "2560" in _resolution(specs)),
            (re.compile(r"高刷新率|144Hz|165Hz|240Hz", re.I), _refresh_rate(specs) >= 144),
            (re.compile(r"无线|wireless", re.I),             _is_wireless(specs)),
            (re.compile(r"蓝牙|bluetooth", re.I),            _has_bluetooth(specs)),
            (re.compile(r"主动降噪|ANC|降噪", re.I),          _has_anc(specs)),
            (re.compile(r"机械键盘|机械", re.I),              _is_mechanical(specs)),
        ]
        for pattern, result in rule_map:
            if pattern.search(req):
                if not result:
                    failed.append(req)
                break

    passed = len(failed) == 0
    return {
        "name": "must_have_satisfied",
        "passed": passed,
        "detail": (
            f"all {len(must_have)} requirements met"
            if passed
            else f"unmet: {failed}"
        ),
    }


def _check_avoid_conflict(product: dict, intent: dict) -> dict:
    avoid: list[str] = intent.get("avoid", [])
    if not avoid:
        return {"name": "avoid_conflict", "passed": True, "detail": "no exclusions"}

    specs = product.get("specs", {})
    text = " ".join([
        product.get("title", ""),
        " ".join(str(v) for v in specs.values()),
        " ".join((product.get("reviews") or {}).get("pros", [])),
        " ".join((product.get("reviews") or {}).get("cons", [])),
    ]).lower()

    conflicts: list[str] = []
    for item in avoid:
        # explicit spec checks
        if re.search(r"曲面|弧面", item) and _is_curved(specs):
            conflicts.append(f"曲面屏 (specs.curved=True)")
            continue
        tokens = re.findall(r"[\w一-鿿]+", item.lower())
        if any(t in text for t in tokens):
            conflicts.append(item)

    passed = len(conflicts) == 0
    return {
        "name": "avoid_conflict",
        "passed": passed,
        "detail": (
            "no exclusion conflicts"
            if passed
            else f"conflicts: {conflicts}"
        ),
    }


def _check_has_evidence(product: dict) -> dict:
    """Pass if the product has at least a rating and one review highlight."""
    reviews = product.get("reviews") or {}
    has_rating = reviews.get("rating") is not None
    has_pros = len(reviews.get("pros") or []) > 0
    passed = has_rating and has_pros
    return {
        "name": "has_evidence",
        "passed": passed,
        "detail": (
            f"rating={reviews.get('rating')}, pros={len(reviews.get('pros') or [])}"
            if passed
            else "missing rating or review highlights"
        ),
    }


def _check_price_recent(product: dict) -> dict:
    """Pass if updated_at is within _STALE_DAYS days."""
    updated_at = product.get("updated_at")
    if not updated_at:
        return {"name": "price_recent", "passed": False, "detail": "no updated_at field"}
    try:
        updated = datetime.strptime(updated_at, "%Y-%m-%d").date()
        age_days = (date.today() - updated).days
        passed = age_days <= _STALE_DAYS
        return {
            "name": "price_recent",
            "passed": passed,
            "detail": f"updated {age_days} days ago ({'ok' if passed else f'stale >{_STALE_DAYS}d'})",
        }
    except ValueError:
        return {"name": "price_recent", "passed": False,
                "detail": f"unparseable updated_at: {updated_at!r}"}


def _check_not_contradictory(product: dict, intent: dict) -> dict:
    """Detect obvious contradictions between specs and review cons."""
    reviews = product.get("reviews") or {}
    cons: list[str] = reviews.get("cons") or []
    must_have: list[str] = intent.get("must_have", [])
    contradictions: list[str] = []

    for req in must_have:
        req_tokens = re.findall(r"[\w一-鿿]+", req.lower())
        for con in cons:
            con_lower = con.lower()
            # e.g. must_have "无线" but cons mention "无线不稳定"
            if any(t in con_lower for t in req_tokens):
                contradictions.append(f"must_have '{req}' contradicted by review con: '{con}'")

    passed = len(contradictions) == 0
    return {
        "name": "not_contradictory",
        "passed": passed,
        "detail": (
            "no contradictions found"
            if passed
            else "; ".join(contradictions)
        ),
    }

# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def verify_recommendation_impl(intent: dict, product_ids: list[str]) -> dict:
    """Run structured checks on each product against the shopping intent.

    Args:
        intent:      ShoppingIntent-compatible dict.
        product_ids: Products to verify (order preserved).

    Returns:
        {
            "verifications": [
                {
                    "product_id": str,
                    "allowed_to_recommend": bool,
                    "checks": [ {name, passed, detail}, ... ],
                    "reasons": [str, ...]   # why allowed or blocked
                },
                ...
            ],
            "allowed_count": int,
            "blocked_count": int,
        }
    """
    detail_result = get_product_detail_impl(product_ids)
    verifications: list[dict] = []

    for pid in product_ids:
        entry = detail_result["products"].get(pid, {})
        if not entry.get("found"):
            verifications.append({
                "product_id": pid,
                "allowed_to_recommend": False,
                "checks": [{"name": "product_found", "passed": False,
                            "detail": "product not found in catalog"}],
                "reasons": ["product not found"],
            })
            continue

        checks = [
            _check_category_match(entry, intent),
            _check_in_budget(entry, intent),
            _check_must_have(entry, intent),
            _check_avoid_conflict(entry, intent),
            _check_has_evidence(entry),
            _check_not_contradictory(entry, intent),
        ]
        # price_recent is advisory only — stale data is a caveat, not a blocker
        price_check = _check_price_recent(entry)
        price_check["warning_only"] = True

        allowed = all(c["passed"] for c in checks)
        reasons: list[str] = []
        for c in checks:
            if c["passed"]:
                reasons.append(f"[OK] {c['name']}: {c['detail']}")
            else:
                reasons.append(f"[FAIL] {c['name']}: {c['detail']}")
        if not price_check["passed"]:
            reasons.append(f"[WARN] {price_check['name']}: {price_check['detail']}")

        verifications.append({
            "product_id": pid,
            "allowed_to_recommend": allowed,
            "checks": checks + [price_check],
            "reasons": reasons,
        })

    allowed_count = sum(1 for v in verifications if v["allowed_to_recommend"])
    return {
        "verifications": verifications,
        "allowed_count": allowed_count,
        "blocked_count": len(verifications) - allowed_count,
    }


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    from mcp_server.tools.intent import parse_intent

    cases = [
        (
            "推荐一款27寸显示器，预算3000内，不喜欢曲面屏，MacBook一线连接",
            ["mon-001", "mon-003", "mon-004", "mon-008"],
        ),
        (
            "想买一个降噪耳机，预算1500左右",
            ["hp-001", "hp-002", "hp-006"],
        ),
    ]

    for query, ids in cases:
        intent = parse_intent(query)
        result = verify_recommendation_impl(intent, ids)
        print(f"\nQuery: {query}")
        print(f"allowed={result['allowed_count']} blocked={result['blocked_count']}")
        for v in result["verifications"]:
            status = "ALLOW" if v["allowed_to_recommend"] else "BLOCK"
            failed = [c["name"] for c in v["checks"] if not c["passed"]]
            print(f"  [{status}] {v['product_id']}  failed_checks={failed}")
