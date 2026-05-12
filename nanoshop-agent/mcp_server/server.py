"""NanoShop MCP server — exposes shopping tools via FastMCP."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp.server.fastmcp import FastMCP

from mcp_server.tools.intent import parse_intent
from mcp_server.tools.retrieval import search_products_impl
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
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
