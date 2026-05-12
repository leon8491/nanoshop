"""Rule-based Chinese shopping query parser → ShoppingIntent dict."""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Category keyword mapping
# ---------------------------------------------------------------------------

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "显示器": ["显示器", "显示屏", "屏幕", "monitor"],
    "耳机": ["耳机", "headphone", "headset", "耳麦"],
    "键盘": ["键盘", "keyboard"],
    "鼠标": ["鼠标", "mouse"],
    "笔记本": ["笔记本", "laptop", "notebook", "MacBook", "macbook"],
    "NAS": ["NAS", "nas", "网络存储", "私有云"],
    "相机": ["相机", "摄像机", "camera", "微单", "单反", "拍照"],
}

# Map our category names to the Category enum values in schemas
_CATEGORY_TO_ENUM: dict[str, str] = {
    "显示器": "electronics",
    "耳机": "electronics",
    "键盘": "electronics",
    "鼠标": "electronics",
    "笔记本": "electronics",
    "NAS": "electronics",
    "相机": "electronics",
}

# ---------------------------------------------------------------------------
# Avoid / negative patterns
# ---------------------------------------------------------------------------

_AVOID_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"不[要喜欢想]+(曲面|弧面)"), "曲面屏"),
    (re.compile(r"不[要喜欢想]+光轴"), "光轴键盘"),
    (re.compile(r"不[要喜欢想]+无线"), "无线"),
    (re.compile(r"不[要喜欢想]+有线"), "有线"),
    (re.compile(r"不[要喜欢想]+RGB"), "RGB"),
    (re.compile(r"不[要喜欢想]+噪音|不[要喜欢想]+吵"), "噪音大"),
]

# ---------------------------------------------------------------------------
# Must-have / hard requirement patterns
# ---------------------------------------------------------------------------

_MUST_HAVE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(Type-?C|USB-?C|雷电\d?|Thunderbolt)", re.I), "Type-C接口"),
    (re.compile(r"一线连[接通]|单线连[接通]"), "一线连接"),
    (re.compile(r"4K"), "4K分辨率"),
    (re.compile(r"2K|2560"), "2K分辨率"),
    (re.compile(r"144[Hh]z|165[Hh]z|240[Hh]z"), "高刷新率"),
    (re.compile(r"机械(键盘)?"), "机械键盘"),
    (re.compile(r"无线"), "无线"),
    (re.compile(r"蓝牙"), "蓝牙"),
    (re.compile(r"降噪|ANC"), "主动降噪"),
    (re.compile(r"防水|IPX\d"), "防水"),
]

# ---------------------------------------------------------------------------
# Usage / soft preference patterns
# ---------------------------------------------------------------------------

_USAGE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"写代码|编程|开发|程序员"), "写代码"),
    (re.compile(r"打游戏|游戏|gaming|FPS"), "打游戏"),
    (re.compile(r"设计|修图|Photoshop|PS|色准"), "设计修图"),
    (re.compile(r"办公|文档|Excel|PPT"), "办公"),
    (re.compile(r"看电影|追剧|影音"), "影音娱乐"),
    (re.compile(r"MacBook|mac|苹果"), "MacBook用户"),
    (re.compile(r"家用|家里"), "家用"),
]

_SOFT_PREF_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"偶尔打游戏"), "偶尔打游戏"),
    (re.compile(r"轻薄|便携"), "轻薄便携"),
    (re.compile(r"颜值|好看|外观"), "颜值好"),
    (re.compile(r"安静|静音"), "静音"),
    (re.compile(r"大品牌|知名品牌"), "大品牌"),
    (re.compile(r"性价比|划算|便宜"), "性价比高"),
]

# ---------------------------------------------------------------------------
# Budget extraction
# ---------------------------------------------------------------------------

_BUDGET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"预算[在]?(\d+)[元块]?[以内左右]?"),
    re.compile(r"(\d+)[元块]?以内"),
    re.compile(r"(\d+)[元块]?左右"),
    re.compile(r"不超过(\d+)[元块]?"),
    re.compile(r"最多(\d+)[元块]?"),
    re.compile(r"(\d+)[元块]?[以内]"),
    re.compile(r"[￥¥](\d+)"),
]

# ---------------------------------------------------------------------------
# Size extraction (inches)
# ---------------------------------------------------------------------------

_SIZE_PATTERN = re.compile(r'(\d{2}(?:\.\d)?)\s*[寸英寸inch\"″]')

# ---------------------------------------------------------------------------
# Brand extraction
# ---------------------------------------------------------------------------

_KNOWN_BRANDS: list[str] = [
    "戴尔", "Dell", "dell",
    "LG", "lg",
    "三星", "Samsung", "samsung",
    "华为", "Huawei",
    "小米", "Xiaomi",
    "苹果", "Apple", "apple",
    "索尼", "Sony", "sony",
    "飞利浦", "Philips",
    "明基", "BenQ", "benq",
    "AOC", "aoc",
    "华硕", "ASUS", "asus",
    "联想", "Lenovo", "lenovo",
    "惠普", "HP", "hp",
    "雷蛇", "Razer", "razer",
    "罗技", "Logitech", "logitech",
    "铁三角", "Audio-Technica",
    "森海塞尔", "Sennheiser",
    "西部数据", "WD",
    "群晖", "Synology",
]


# ---------------------------------------------------------------------------
# Core parser
# ---------------------------------------------------------------------------

def parse_intent(query: str) -> dict:
    """Parse a Chinese shopping query into a ShoppingIntent-compatible dict."""
    result: dict = {
        "query": query,
        "category": None,
        "budget_max": None,
        "budget_min": None,
        "usage": None,
        "must_have": [],
        "avoid": [],
        "soft_preferences": [],
        "quantity": 1,
    }

    # --- category ---
    detected_category: str | None = None
    for cat, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw.lower() in query.lower() for kw in keywords):
            detected_category = cat
            result["category"] = _CATEGORY_TO_ENUM[cat]
            break

    # --- budget ---
    for pat in _BUDGET_PATTERNS:
        m = pat.search(query)
        if m:
            result["budget_max"] = float(m.group(1))
            break

    # --- size → must_have spec ---
    size_m = _SIZE_PATTERN.search(query)
    if size_m:
        result["must_have"].append(f"{size_m.group(1)}寸")

    # --- must-have features ---
    for pat, label in _MUST_HAVE_PATTERNS:
        if pat.search(query):
            if label not in result["must_have"]:
                result["must_have"].append(label)

    # --- avoid ---
    for pat, label in _AVOID_PATTERNS:
        if pat.search(query):
            result["avoid"].append(label)

    # --- usage (pick first match) ---
    for pat, label in _USAGE_PATTERNS:
        if pat.search(query):
            result["usage"] = label
            break

    # --- soft preferences ---
    for pat, label in _SOFT_PREF_PATTERNS:
        if pat.search(query):
            result["soft_preferences"].append(label)

    # --- brand → must_have ---
    for brand in _KNOWN_BRANDS:
        if brand.lower() in query.lower():
            entry = f"品牌:{brand}"
            if entry not in result["must_have"]:
                result["must_have"].append(entry)
            break

    return result


# ---------------------------------------------------------------------------
# Quick smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    cases = [
        "推荐一款27寸显示器，预算3000内，写代码舒服，偶尔打游戏，不喜欢曲面屏，MacBook一线连接",
        "想买一个降噪耳机，预算1500左右，通勤用，索尼或者森海塞尔都行",
        "找一款机械键盘，不超过500元，安静，蓝牙连接",
        "NAS推荐，群晖，家用，预算4000以内",
        "4K相机，预算8000，偶尔拍视频，轻薄便携",
    ]

    for q in cases:
        print(f"Query : {q}")
        print(f"Result: {json.dumps(parse_intent(q), ensure_ascii=False, indent=2)}")
        print()
