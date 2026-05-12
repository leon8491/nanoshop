from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Category(str, Enum):
    electronics = "electronics"
    clothing = "clothing"
    home = "home"
    beauty = "beauty"
    sports = "sports"
    food = "food"
    books = "books"
    toys = "toys"
    other = "other"


class ShoppingIntent(BaseModel):
    """Parsed user intent for a shopping search."""

    query: str = Field(..., description="Original user query")
    category: Category | None = Field(None, description="Product category")
    budget_max: float | None = Field(None, ge=0, description="Maximum budget in CNY")
    budget_min: float | None = Field(None, ge=0, description="Minimum budget in CNY")
    usage: str | None = Field(None, description="Intended use case or scenario")
    must_have: list[str] = Field(default_factory=list, description="Required features or attributes")
    avoid: list[str] = Field(default_factory=list, description="Features or attributes to exclude")
    soft_preferences: list[str] = Field(default_factory=list, description="Nice-to-have preferences")
    quantity: int = Field(1, ge=1, description="Number of items needed")


class ProductCandidate(BaseModel):
    """A product returned from a search source before detailed enrichment."""

    product_id: str = Field(..., description="Platform-specific product identifier")
    title: str
    price: float = Field(..., ge=0)
    currency: str = Field("CNY")
    platform: str = Field(..., description="Source platform, e.g. jd, taobao, amazon")
    url: str
    image_url: str | None = None
    brand: str | None = None
    category: Category | None = None
    rating: float | None = Field(None, ge=0, le=5)
    review_count: int | None = Field(None, ge=0)
    raw_attributes: dict[str, Any] = Field(default_factory=dict)


class ReviewSummary(BaseModel):
    """Aggregated review insights for a product."""

    average_rating: float | None = Field(None, ge=0, le=5)
    total_count: int = Field(0, ge=0)
    positive_highlights: list[str] = Field(default_factory=list)
    negative_highlights: list[str] = Field(default_factory=list)
    common_use_cases: list[str] = Field(default_factory=list)


class ProductDetail(BaseModel):
    """Enriched product information after fetching the detail page."""

    product_id: str
    title: str
    price: float = Field(..., ge=0)
    currency: str = Field("CNY")
    platform: str
    url: str
    image_url: str | None = None
    brand: str | None = None
    category: Category | None = None
    specs: dict[str, str] = Field(default_factory=dict, description="Key-value spec sheet")
    description: str | None = None
    reviews: ReviewSummary = Field(default_factory=ReviewSummary)
    in_stock: bool = True
    shipping_days: int | None = Field(None, ge=0, description="Estimated delivery days")
    warranty_months: int | None = Field(None, ge=0)
    seller_name: str | None = None
    seller_rating: float | None = Field(None, ge=0, le=5)


class ScoreBreakdown(BaseModel):
    """Dimension-level scores used to rank a product."""

    relevance: float = Field(0.0, ge=0, le=1, description="Match to user intent")
    value_for_money: float = Field(0.0, ge=0, le=1)
    quality: float = Field(0.0, ge=0, le=1, description="Based on reviews and brand")
    availability: float = Field(0.0, ge=0, le=1, description="Stock and shipping speed")
    preference_match: float = Field(0.0, ge=0, le=1, description="Soft preference alignment")


class RankedProduct(BaseModel):
    """A product with a composite ranking score and explanation."""

    detail: ProductDetail
    total_score: float = Field(..., ge=0, le=1)
    score_breakdown: ScoreBreakdown
    rank: int = Field(..., ge=1)
    reasons: list[str] = Field(default_factory=list, description="Human-readable ranking rationale")
    missing_must_haves: list[str] = Field(default_factory=list)
    matched_preferences: list[str] = Field(default_factory=list)


class CheckItem(BaseModel):
    """A single verification check result."""

    name: str = Field(..., description="Check name, e.g. 'price_in_budget'")
    passed: bool
    detail: str | None = None


class VerificationResult(BaseModel):
    """Final verification of a recommended product against the original intent."""

    product_id: str
    intent: ShoppingIntent
    checks: list[CheckItem] = Field(default_factory=list)
    overall_passed: bool
    confidence: float = Field(..., ge=0, le=1, description="Overall recommendation confidence")
    reasons: list[str] = Field(default_factory=list, description="Summary of why this product is recommended")
    caveats: list[str] = Field(default_factory=list, description="Known trade-offs or concerns")
