"""Rule-based product ranker.

Scores each product across 6 dimensions and combines them into a final_score.
Designed to be readable and debuggable — no ML, no external calls.
"""
from __future__ import annotations

import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))

from mcp_server.tools.product import get_product_detail_impl

# ---------------------------------------------------------------------------
# Scoring weights  (must sum to 1.0)
# ---------------------------------------------------------------------------

_WEIGHTS = {
    "relevance":        0.25,
    "spec_match":       0.25,
    "price_value":      0.20,
    "review_score":     0.15,
    "user_preference":  0.10,
    "risk_penalty":     0.05,   # subtracted
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_text(product: dict) -> str:
    specs = product.get("specs", {})
    reviews = product.get("reviews", {})
    parts = [
        product.get("title", ""),
        product.get("brand", ""),
        product.get("model", ""),
        product.get("category", ""),
        " ".join(str(v) for v in specs.values()),
        " ".join(reviews.get("pros", [])),
        " ".join(reviews.get("cons", [])),
    ]
    return " ".join(parts).lower()


def _size_from_specs(specs: dict) -> float | None:
    v = specs.get("size_inch") or specs.get("screen_inch")
    return float(v) if v is not None else None


def _has_usb_c(specs: dict) -> bool:
    return bool(specs.get("usb_c")) or int(specs.get("usb_c_ports", 0)) > 0


def _has_thunderbolt(specs: dict) -> bool:
    return bool(specs.get("thunderbolt"))


def _is_curved(specs: dict) -> bool:
    return bool(specs.get("curved"))


def _is_wireless(specs: dict) -> bool:
    return bool(specs.get("wireless"))


def _has_bluetooth(specs: dict) -> bool:
    return bool(specs.get("bluetooth"))


def _has_anc(specs: dict) -> bool:
    return bool(specs.get("anc"))


def _is_mechanical(specs: dict) -> bool:
    return bool(specs.get("mechanical"))


def _refresh_rate(specs: dict) -> int:
    return int(specs.get("refresh_rate_hz", 0))


def _resolution(specs: dict) -> str:
    return str(specs.get("resolution", ""))

# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------

def _score_relevance(product: dict, intent: dict) -> tuple[float, list[str]]:
    """Token overlap between query and product text."""
    query = intent.get("query", "")
    tokens = re.findall(r"[\w一-鿿]+", query.lower())
    if not tokens:
        return 0.5, ["no query tokens"]
    text = _flatten_text(product)
    hits = [t for t in tokens if t in text]
    score = len(hits) / len(tokens)
    evidence = [f"matched tokens: {hits}"] if hits else ["no token match"]
    return min(score, 1.0), evidence


def _score_spec_match(product: dict, intent: dict) -> tuple[float, list[str], list[str]]:
    """Hard spec requirements from must_have. Returns (score, pros, cons)."""
    specs = product.get("specs", {})
    must_have: list[str] = intent.get("must_have", [])
    pros: list[str] = []
    cons: list[str] = []
    total = 0
    matched = 0

    for req in must_have:
        if req.startswith("品牌:"):
            brand = req[3:].lower()
            total += 1
            if brand in (product.get("brand") or "").lower():
                matched += 1
                pros.append(f"品牌匹配: {product.get('brand')}")
            else:
                cons.append(f"品牌不符: 期望{req[3:]}, 实际{product.get('brand')}")
            continue

        size_m = re.match(r"(\d{2}(?:\.\d)?)寸", req)
        if size_m:
            target = float(size_m.group(1))
            actual = _size_from_specs(specs)
            total += 1
            if actual is not None and abs(actual - target) < 0.5:
                matched += 1
                pros.append(f"尺寸匹配: {actual}寸")
            else:
                cons.append(f"尺寸不符: 期望{target}寸, 实际{actual}寸")
            continue

        checks: list[tuple[re.Pattern[str], bool]] = [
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
        for pattern, result in checks:
            if pattern.search(req):
                total += 1
                if result:
                    matched += 1
                    pros.append(f"满足: {req}")
                else:
                    cons.append(f"不满足: {req}")
                break

    if total == 0:
        return 0.5, pros, cons
    return matched / total, pros, cons


def _score_price_value(product: dict, intent: dict) -> tuple[float, list[str], list[str]]:
    """How well the price fits the budget and represents value."""
    price = product.get("price", 0)
    budget_max = intent.get("budget_max")
    rating = (product.get("reviews") or {}).get("rating") or 0
    pros: list[str] = []
    cons: list[str] = []

    if budget_max:
        if price > budget_max:
            cons.append(f"超出预算: ¥{price} > ¥{budget_max}")
            return 0.0, pros, cons
        ratio = price / budget_max  # 0..1, lower = more budget headroom
        # sweet spot: 0.6–0.9 of budget → score ~0.9; very cheap or at limit → lower
        if ratio <= 0.5:
            base = 0.7
        elif ratio <= 0.9:
            base = 0.9
        else:
            base = 0.75
        pros.append(f"价格合理: ¥{price} (预算¥{budget_max})")
    else:
        base = 0.6  # no budget constraint — neutral

    # rating bonus: up to +0.1
    rating_bonus = (rating / 5.0) * 0.1
    score = min(base + rating_bonus, 1.0)
    return score, pros, cons


def _score_review(product: dict) -> tuple[float, list[str], list[str]]:
    reviews = product.get("reviews") or {}
    rating = reviews.get("rating") or 0
    count = reviews.get("count") or 0
    pros_raw: list[str] = reviews.get("pros") or []
    cons_raw: list[str] = reviews.get("cons") or []

    # normalise rating to 0-1
    rating_score = rating / 5.0

    # volume confidence: log scale, saturates at ~5000 reviews → 1.0
    import math
    volume_score = min(math.log10(max(count, 1)) / math.log10(5000), 1.0)

    score = rating_score * 0.7 + volume_score * 0.3
    pros = [f"用户好评: {p}" for p in pros_raw[:2]]
    cons = [f"用户差评: {c}" for c in cons_raw[:2]]
    return round(score, 4), pros, cons


def _score_user_preference(product: dict, intent: dict) -> tuple[float, list[str]]:
    """Soft preference matching."""
    soft: list[str] = intent.get("soft_preferences", [])
    if not soft:
        return 0.5, []
    text = _flatten_text(product)
    matched = []
    for pref in soft:
        tokens = re.findall(r"[\w一-鿿]+", pref.lower())
        if any(t in text for t in tokens):
            matched.append(pref)
    score = 0.5 + 0.5 * (len(matched) / len(soft))
    return round(score, 4), [f"偏好匹配: {p}" for p in matched]


def _score_risk(product: dict, intent: dict) -> tuple[float, list[str]]:
    """Penalty score: higher = more risk. Subtracted from final."""
    specs = product.get("specs", {})
    avoid: list[str] = intent.get("avoid", [])
    risks: list[str] = []
    penalty = 0.0

    # explicit avoid list
    text = _flatten_text(product)
    for item in avoid:
        tokens = re.findall(r"[\w一-鿿]+", item.lower())
        if any(t in text for t in tokens):
            penalty += 0.3
            risks.append(f"包含用户排除项: {item}")

    # MacBook compatibility: if usage mentions MacBook, check Thunderbolt/USB-C
    usage = (intent.get("usage") or "").lower()
    if "macbook" in usage or "mac" in usage:
        if not _has_usb_c(specs) and not _has_thunderbolt(specs):
            penalty += 0.2
            risks.append("无USB-C/雷电接口，MacBook连接受限")

    # curved screen risk when user avoids it
    if _is_curved(specs) and any("曲面" in a for a in avoid):
        penalty += 0.3
        risks.append("曲面屏，用户明确排除")

    return min(penalty, 1.0), risks

# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def rank_products_impl(intent: dict, product_ids: list[str]) -> dict:
    """Rank a list of products against a shopping intent.

    Args:
        intent:      ShoppingIntent-compatible dict (from parse_intent).
        product_ids: List of product IDs to rank.

    Returns:
        {
            "ranked": [ RankedProduct-compatible dicts, sorted by final_score desc ],
            "intent_summary": str,
        }
    """
    detail_result = get_product_detail_impl(product_ids)
    ranked: list[dict] = []

    for pid in product_ids:
        entry = detail_result["products"].get(pid, {})
        if not entry.get("found"):
            continue

        rel_score,  rel_ev   = _score_relevance(entry, intent)
        spec_score, spec_pros, spec_cons = _score_spec_match(entry, intent)
        pv_score,   pv_pros,  pv_cons   = _score_price_value(entry, intent)
        rev_score,  rev_pros, rev_cons  = _score_review(entry)
        pref_score, pref_ev  = _score_user_preference(entry, intent)
        risk_score, risks    = _score_risk(entry, intent)

        w = _WEIGHTS
        final = (
            rel_score   * w["relevance"]
            + spec_score  * w["spec_match"]
            + pv_score    * w["price_value"]
            + rev_score   * w["review_score"]
            + pref_score  * w["user_preference"]
            - risk_score  * w["risk_penalty"]
        )
        final = round(max(final, 0.0), 4)

        pros = spec_pros + pv_pros + rev_pros + pref_ev
        cons = spec_cons + pv_cons + rev_cons
        evidence = rel_ev

        ranked.append({
            "id": pid,
            "title": entry.get("title"),
            "brand": entry.get("brand"),
            "model": entry.get("model"),
            "category": entry.get("category"),
            "price": entry.get("price"),
            "currency": entry.get("currency", "CNY"),
            "source_url": entry.get("source_url"),
            "specs": entry.get("specs", {}),
            "score_breakdown": {
                "relevance":       round(rel_score, 4),
                "spec_match":      round(spec_score, 4),
                "price_value":     round(pv_score, 4),
                "review_score":    round(rev_score, 4),
                "user_preference": round(pref_score, 4),
                "risk_penalty":    round(risk_score, 4),
            },
            "final_score": final,
            "pros": pros,
            "cons": cons,
            "risks": risks,
            "evidence": evidence,
        })

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    for i, item in enumerate(ranked, 1):
        item["rank"] = i

    return {
        "ranked": ranked,
        "intent_summary": (
            f"query={intent.get('query')!r} "
            f"budget_max={intent.get('budget_max')} "
            f"must_have={intent.get('must_have')} "
            f"avoid={intent.get('avoid')}"
        ),
    }


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from mcp_server.tools.intent import parse_intent

    cases = [
        (
            "推荐一款27寸显示器，预算3000内，写代码舒服，不喜欢曲面屏，MacBook一线连接",
            ["mon-001", "mon-002", "mon-003", "mon-004", "mon-005", "mon-006", "mon-007", "mon-008"],
        ),
        (
            "想买一个降噪耳机，预算1500左右，通勤用",
            ["hp-001", "hp-002", "hp-003", "hp-004", "hp-005", "hp-006", "hp-007"],
        ),
        (
            "笔记本推荐，预算10000，雷电接口，轻薄",
            ["nb-001", "nb-002", "nb-003", "nb-004", "nb-005", "nb-006", "nb-007", "nb-008"],
        ),
    ]

    for query, ids in cases:
        intent = parse_intent(query)
        result = rank_products_impl(intent, ids)
        print(f"\nQuery: {query}")
        print(f"Intent summary: {result['intent_summary']}")
        for item in result["ranked"][:3]:
            print(
                f"  #{item['rank']} [{item['final_score']:.4f}] "
                f"{item['id']} {item['title']} ¥{item['price']}"
            )
            bd = item["score_breakdown"]
            print(
                f"       rel={bd['relevance']:.2f} spec={bd['spec_match']:.2f} "
                f"pv={bd['price_value']:.2f} rev={bd['review_score']:.2f} "
                f"pref={bd['user_preference']:.2f} risk={bd['risk_penalty']:.2f}"
            )
            if item["pros"]:
                print(f"       pros: {item['pros'][:2]}")
            if item["cons"]:
                print(f"       cons: {item['cons'][:2]}")
            if item["risks"]:
                print(f"       risks: {item['risks']}")
