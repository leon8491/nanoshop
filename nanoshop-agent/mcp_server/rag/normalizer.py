"""Text normalisation and document conversion for the RAG pipeline."""
from __future__ import annotations

import re
import unicodedata

from mcp_server.rag.schemas import RAGDocument


def normalize(text: str) -> str:
    """Lowercase, unicode-normalise, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_chunk_texts(texts: list[str]) -> list[str]:
    return [normalize(t) for t in texts]


def brand_to_doc(raw: dict) -> RAGDocument:
    """Convert a raw brand dict to a RAGDocument with embedding-friendly text."""
    brand_id = raw["brand_id"].strip()
    name = (raw.get("name") or "").strip()
    domains: list[str] = raw.get("domains") or []
    if isinstance(domains, str):
        domains = [domains]

    title = name or brand_id
    domain_str = ", ".join(domains) if domains else ""
    parts = [f"Brand: {name}"] if name else []
    if domain_str:
        parts.append(f"Websites: {domain_str}")
    text = " ".join(parts) if parts else brand_id

    return RAGDocument(
        doc_id=brand_id,
        doc_type="brand",
        title=title,
        text=text,
        metadata={
            "brand_id": brand_id,
            "name": name,
            "logo": raw.get("logo") or None,
            "domains": domains,
        },
    )


def offer_to_doc(row: dict) -> RAGDocument:
    """Convert a raw offer CSV row to a RAGDocument with embedding-friendly text."""
    offer_id   = row["id"].strip()
    brand_name = (row.get("brand_name") or "").strip()
    summary    = (row.get("summary") or "").strip()
    sample_q   = (row.get("sample_q") or "").strip()
    country    = (row.get("country_code") or "").strip()
    redeem_url = (row.get("redeem_url") or "").strip()

    title = summary or sample_q or brand_name or offer_id

    parts: list[str] = []
    if brand_name:
        parts.append(f"Merchant: {brand_name}")
    if summary:
        parts.append(f"Offer: {summary}")
    if sample_q:
        parts.append(f"Example: {sample_q}")
    if country:
        parts.append(f"Country: {country}")
    text = " ".join(parts) if parts else offer_id

    return RAGDocument(
        doc_id=offer_id,
        doc_type="offer",
        title=title,
        text=text,
        metadata={
            "id": offer_id,
            "brand_id": (row.get("brand_id") or "").strip(),
            "brand_name": brand_name,
            "summary": summary or None,
            "redeem_url": redeem_url or None,
            "sample_q": sample_q or None,
            "country_code": country or None,
        },
    )
