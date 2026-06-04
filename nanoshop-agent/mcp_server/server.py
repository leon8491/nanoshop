"""NanoShop MCP server — exposes shopping tools via FastMCP."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)

from mcp.server.fastmcp import FastMCP

from mcp_server.tools.intent import parse_intent
from mcp_server.tools.retrieval import search_products_impl, rag_search_impl
from mcp_server.tools.product import get_product_detail_impl
from mcp_server.tools.ranking import rank_products_impl
from mcp_server.tools.verifier import verify_recommendation_impl

mcp = FastMCP("nanoshop")

# ---------------------------------------------------------------------------
# 1. parse_shopping_intent
# ---------------------------------------------------------------------------

@mcp.tool()
def parse_shopping_intent(query: str) -> dict:
    """Parse a Chinese shopping query into a structured ShoppingIntent dict."""
    try:
        return parse_intent(query)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 2. search_products
# ---------------------------------------------------------------------------

@mcp.tool()
def search_products(intent: dict, top_k: int = 10) -> dict:
    """Search the product catalog and return top_k candidates matching the intent."""
    try:
        return search_products_impl(intent, top_k=top_k)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 3. get_product_detail
# ---------------------------------------------------------------------------

@mcp.tool()
def get_product_detail(product_ids: list[str]) -> dict:
    """Fetch full product details for a list of product IDs."""
    try:
        return get_product_detail_impl(product_ids)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 4. rank_products
# ---------------------------------------------------------------------------

@mcp.tool()
def rank_products(intent: dict, product_ids: list[str]) -> dict:
    """Score and rank a list of products against a shopping intent."""
    try:
        return rank_products_impl(intent, product_ids)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 5. verify_recommendation
# ---------------------------------------------------------------------------

@mcp.tool()
def verify_recommendation(intent: dict, product_ids: list[str]) -> dict:
    """Run structured checks (category, budget, must_have, avoid, evidence, freshness) on each product."""
    try:
        return verify_recommendation_impl(intent, product_ids)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 6. explain_recommendation  (V2: evidence-grounded report)
# ---------------------------------------------------------------------------

@mcp.tool()
def explain_recommendation(intent: dict, product_ids: list[str]) -> dict:
    """Merge rank + verify results into a structured evidence report.

    For each product returns:
      - final_score and score_breakdown
      - allowed_to_recommend (from verifier)
      - pros / cons / risks — each item has {text, source, field}
      - warnings (non-blocking issues like stale price data)
      - failed_checks (blocking issues)
    """
    try:
        rank_result = rank_products_impl(intent, product_ids)
        verify_result = verify_recommendation_impl(intent, product_ids)

        rank_by_id = {r["id"]: r for r in rank_result["ranked"]}
        verify_by_id = {v["product_id"]: v for v in verify_result["verifications"]}

        reports = []
        for pid in product_ids:
            ranked = rank_by_id.get(pid)
            verified = verify_by_id.get(pid)
            if not ranked and not verified:
                reports.append({"product_id": pid, "error": "not found"})
                continue

            failed_checks = []
            warnings = []
            if verified:
                for c in verified.get("checks", []):
                    if not c["passed"]:
                        if c.get("warning_only"):
                            warnings.append({"check": c["name"], "detail": c["detail"]})
                        else:
                            failed_checks.append({"check": c["name"], "detail": c["detail"]})

            report: dict = {
                "product_id": pid,
                "title": ranked.get("title") if ranked else None,
                "price": ranked.get("price") if ranked else None,
                "source_url": ranked.get("source_url") if ranked else None,
                "allowed_to_recommend": verified.get("allowed_to_recommend", False) if verified else False,
                "final_score": ranked.get("final_score") if ranked else None,
                "score_breakdown": ranked.get("score_breakdown") if ranked else {},
                "pros":  ranked.get("pros", []) if ranked else [],
                "cons":  ranked.get("cons", []) if ranked else [],
                "risks": ranked.get("risks", []) if ranked else [],
                "failed_checks": failed_checks,
                "warnings": warnings,
            }
            reports.append(report)

        # sort: allowed first, then by final_score desc
        reports.sort(key=lambda r: (
            not r.get("allowed_to_recommend", False),
            -(r.get("final_score") or 0),
        ))

        return {
            "reports": reports,
            "allowed_count": sum(1 for r in reports if r.get("allowed_to_recommend")),
            "total_count": len(reports),
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# 7. rag_search  (RAG v2: hybrid retrieval over Kindred dataset)
# ---------------------------------------------------------------------------

@mcp.tool()
def rag_search(
    query: str,
    top_k: int = 5,
    doc_type: str = "all",
    filters: dict | None = None,
) -> dict:
    """Search the Kindred ecommerce dataset using hybrid RAG (dense + sparse + field).

    Args:
        query:    Natural language search query (brand name, offer description, etc.)
        top_k:    Maximum number of results to return (default 5).
        doc_type: Filter by document type — "brand", "offer", or "all" (default).
        filters:  Optional metadata filters, e.g. {"brand": "ASOS"}.

    Returns a dict with:
        - results: list of {chunk_id, doc_id, doc_type, text, score, metadata}
        - evidence: list of {text, source, field, score}
        - total: number of results returned
        - query: the original query
    """
    return rag_search_impl(query=query, top_k=top_k, doc_type=doc_type, filters=filters)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
