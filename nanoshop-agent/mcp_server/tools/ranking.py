"""Rule-based product ranker — V2: evidence-grounded scoring.

Every pros/cons entry carries a source field so the LLM can cite it verbatim.
"""
from __future__ import annotations

import math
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
# Spec helpers (also imported by verifier.py)
# ---------------------------------------------------------------------------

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
# Evidence item builder
# ---------------------------------------------------------------------------

def _ev(text: str, source: str, field: str | None = None) -> dict:
    """Create a structured evidence item."""
    entry: dict = {"text": text, "source": source}
    if field:
        entry["field"] = field
    return entry

# ---------------------------------------------------------------------------
# Phrase-aware tokeniser
# ---------------------------------------------------------------------------

# Preserve these multi-char phrases before falling back to single-char split
_PHRASES = [
    "写代码", "打游戏", "设计修图", "一线连接", "主动降噪",
    "机械键盘", "曲面屏", "高刷新率", "性价比", "轻薄便携",
]

def _tokenise(text: str) -> list[str]:
    """Split text into tokens, keeping known phrases intact."""
    text = text.lower()
    tokens: list[str] = []
    i = 0
    while i < len(text):
        matched_phrase = None
        for phrase in _PHRASES:
            if text[i:].startswith(phrase):
                matched_phrase = phrase
                break
        if matched_phrase:
            tokens.append(matched_phrase)
            i += len(matched_phrase)
        else:
            # grab next word/char run
            m = re.match(r"[\w一-鿿]+", text[i:])
            if m:
                tokens.append(m.group())
                i += len(m.group())
            else:
                i += 1
    return [t for t in tokens if len(t) > 1]  # drop single chars

# ---------------------------------------------------------------------------
# Searchable text builder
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

# ---------------------------------------------------------------------------
# Dimension scorers — all return (score, evidence_list)
# ---------------------------------------------------------------------------

def _score_relevance(product: dict, intent: dict) -> tuple[float, list[dict]]:
    query = intent.get("query", "")
    tokens = _tokenise(query)
    if not tokens:
        return 0.5, [_ev("no query tokens", "intent.query")]
    text = _flatten_text(product)
    hits = [t for t in tokens if t in text]
    score = len(hits) / len(tokens)
    evidence = [
        _ev(f"query token '{t}' found in product text", "product.text", "title/specs/reviews")
        for t in hits
    ]
    if not hits:
        evidence = [_ev("no query tokens matched product text", "intent.query")]
    return min(score, 1.0), evidence


def _score_spec_match(product: dict, intent: dict) -> tuple[float, list[dict], list[dict]]:
    """Returns (score, pros_evidence, cons_evidence)."""
    specs = product.get("specs", {})
    must_have: list[str] = intent.get("must_have", [])
    pros: list[dict] = []
    cons: list[dict] = []
    total = 0
    matched = 0

    for req in must_have:
        if req.startswith("品牌:"):
            brand = req[3:].lower()
            total += 1
            actual_brand = product.get("brand") or ""
            if brand in actual_brand.lower():
                matched += 1
                pros.append(_ev(f"品牌匹配: {actual_brand}", "product.brand", "brand"))
            else:
                cons.append(_ev(f"品牌不符: 期望{req[3:]}, 实际{actual_brand}", "product.brand", "brand"))
            continue

        size_m = re.match(r"(\d{2}(?:\.\d)?)寸", req)
        if size_m:
            target = float(size_m.group(1))
            actual = _size_from_specs(specs)
            total += 1
            if actual is not None and abs(actual - target) < 0.5:
                matched += 1
                pros.append(_ev(f"尺寸匹配: {actual}寸", "product.specs.size_inch", "specs"))
            else:
                cons.append(_ev(f"尺寸不符: 期望{target}寸, 实际{actual}寸", "product.specs.size_inch", "specs"))
            continue

        spec_checks: list[tuple[re.Pattern[str], bool, str]] = [
            (re.compile(r"USB-?C|Type-?C|一线连接", re.I), _has_usb_c(specs),          "specs.usb_c"),
            (re.compile(r"雷电|Thunderbolt", re.I),         _has_thunderbolt(specs),    "specs.thunderbolt"),
            (re.compile(r"4K"),                              "3840" in _resolution(specs), "specs.resolution"),
            (re.compile(r"2K"),                              "2560" in _resolution(specs), "specs.resolution"),
            (re.compile(r"高刷新率|144Hz|165Hz|240Hz", re.I), _refresh_rate(specs) >= 144, "specs.refresh_rate_hz"),
            (re.compile(r"无线|wireless", re.I),             _is_wireless(specs),       "specs.wireless"),
            (re.compile(r"蓝牙|bluetooth", re.I),            _has_bluetooth(specs),     "specs.bluetooth"),
            (re.compile(r"主动降噪|ANC|降噪", re.I),          _has_anc(specs),           "specs.anc"),
            (re.compile(r"机械键盘|机械", re.I),              _is_mechanical(specs),     "specs.mechanical"),
        ]
        for pattern, result, field in spec_checks:
            if pattern.search(req):
                total += 1
                if result:
                    matched += 1
                    pros.append(_ev(f"满足: {req}", f"product.{field}", field))
                else:
                    cons.append(_ev(f"不满足: {req}", f"product.{field}", field))
                break

    if total == 0:
        return 0.5, pros, cons
    return matched / total, pros, cons


def _score_price_value(product: dict, intent: dict) -> tuple[float, list[dict], list[dict]]:
    price = product.get("price", 0)
    budget_max = intent.get("budget_max")
    rating = (product.get("reviews") or {}).get("rating") or 0
    pros: list[dict] = []
    cons: list[dict] = []

    if budget_max:
        if price > budget_max:
            cons.append(_ev(f"超出预算: ¥{price} > ¥{budget_max}", "product.price", "price"))
            return 0.0, pros, cons
        ratio = price / budget_max
        base = 0.7 if ratio <= 0.5 else (0.9 if ratio <= 0.9 else 0.75)
        pros.append(_ev(f"价格合理: ¥{price} (预算¥{budget_max}, 使用率{ratio:.0%})", "product.price", "price"))
    else:
        base = 0.6

    rating_bonus = (rating / 5.0) * 0.1
    score = min(base + rating_bonus, 1.0)
    return score, pros, cons


def _score_review(product: dict) -> tuple[float, list[dict], list[dict]]:
    reviews = product.get("reviews") or {}
    rating = reviews.get("rating") or 0
    count = reviews.get("count") or 0
    pros_raw: list[str] = reviews.get("pros") or []
    cons_raw: list[str] = reviews.get("cons") or []

    rating_score = rating / 5.0
    volume_score = min(math.log10(max(count, 1)) / math.log10(5000), 1.0)
    score = rating_score * 0.7 + volume_score * 0.3

    pros = [_ev(p, "product.reviews.pros", "reviews") for p in pros_raw[:2]]
    cons = [_ev(c, "product.reviews.cons", "reviews") for c in cons_raw[:2]]
    return round(score, 4), pros, cons


def _score_user_preference(product: dict, intent: dict) -> tuple[float, list[dict]]:
    soft: list[str] = intent.get("soft_preferences", [])
    if not soft:
        return 0.5, []
    text = _flatten_text(product)
    matched = []
    for pref in soft:
        tokens = _tokenise(pref)
        if any(t in text for t in tokens):
            matched.append(pref)
    score = 0.5 + 0.5 * (len(matched) / len(soft))
    return round(score, 4), [
        _ev(f"偏好匹配: {p}", "product.text", "title/specs/reviews") for p in matched
    ]


def _score_risk(product: dict, intent: dict) -> tuple[float, list[dict]]:
    specs = product.get("specs", {})
    avoid: list[str] = intent.get("avoid", [])
    risks: list[dict] = []
    penalty = 0.0

    text = _flatten_text(product)
    for item in avoid:
        tokens = _tokenise(item)
        if any(t in text for t in tokens):
            penalty += 0.3
            risks.append(_ev(f"包含用户排除项: {item}", "product.text", "title/specs"))

    usage = (intent.get("usage") or "").lower()
    if "macbook" in usage or "mac" in usage:
        if not _has_usb_c(specs) and not _has_thunderbolt(specs):
            penalty += 0.2
            risks.append(_ev("无USB-C/雷电接口，MacBook连接受限", "product.specs", "specs.usb_c/thunderbolt"))

    if _is_curved(specs) and any("曲面" in a for a in avoid):
        penalty += 0.3
        risks.append(_ev("曲面屏，用户明确排除", "product.specs.curved", "specs"))

    return min(penalty, 1.0), risks

# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def rank_products_impl(intent: dict, product_ids: list[str]) -> dict:
    """Rank products and return evidence-grounded score breakdowns.

    Each pros/cons/risks/evidence item is a dict with:
        text   — human-readable description
        source — dot-path to the data field that supports this claim
        field  — short field category (optional)
    """
    detail_result = get_product_detail_impl(product_ids)
    ranked: list[dict] = []

    for pid in product_ids:
        entry = detail_result["products"].get(pid, {})
        if not entry.get("found"):
            continue

        rel_score,  rel_ev              = _score_relevance(entry, intent)
        spec_score, spec_pros, spec_cons = _score_spec_match(entry, intent)
        pv_score,   pv_pros,  pv_cons   = _score_price_value(entry, intent)
        rev_score,  rev_pros, rev_cons  = _score_review(entry)
        pref_score, pref_ev             = _score_user_preference(entry, intent)
        risk_score, risks               = _score_risk(entry, intent)

        w = _WEIGHTS
        final = round(max(
            rel_score   * w["relevance"]
            + spec_score  * w["spec_match"]
            + pv_score    * w["price_value"]
            + rev_score   * w["review_score"]
            + pref_score  * w["user_preference"]
            - risk_score  * w["risk_penalty"],
            0.0,
        ), 4)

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
            "reviews": entry.get("reviews", {}),
            "score_breakdown": {
                "relevance":       round(rel_score, 4),
                "spec_match":      round(spec_score, 4),
                "price_value":     round(pv_score, 4),
                "review_score":    round(rev_score, 4),
                "user_preference": round(pref_score, 4),
                "risk_penalty":    round(risk_score, 4),
            },
            "final_score": final,
            "pros":     spec_pros + pv_pros + rev_pros + pref_ev,
            "cons":     spec_cons + pv_cons + rev_cons,
            "risks":    risks,
            "evidence": rel_ev,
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
    import json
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
    ]

    for query, ids in cases:
        intent = parse_intent(query)
        result = rank_products_impl(intent, ids)
        print(f"\nQuery: {query}")
        for item in result["ranked"][:3]:
            bd = item["score_breakdown"]
            print(f"  #{item['rank']} [{item['final_score']:.4f}] {item['id']} {item['title']} ¥{item['price']}")
            print(f"       rel={bd['relevance']:.2f} spec={bd['spec_match']:.2f} pv={bd['price_value']:.2f} rev={bd['review_score']:.2f}")
            for p in item["pros"][:2]:
                print(f"       + [{p['source']}] {p['text']}")
            for c in item["cons"][:1]:
                print(f"       - [{c['source']}] {c['text']}")
            for r in item["risks"]:
                print(f"       ! [{r['source']}] {r['text']}")
