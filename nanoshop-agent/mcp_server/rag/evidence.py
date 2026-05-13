"""Build structured RAGEvidence from search results.

Evidence items bind a claim to its data source so the LLM can cite verbatim.
Each evidence item has a stable evidence_id derived from chunk_id + field.
"""
from __future__ import annotations

from mcp_server.rag.schemas import RAGEvidence, RAGSearchResult


def build_evidence(results: list[RAGSearchResult]) -> list[RAGEvidence]:
    """Convert search results into a flat list of RAGEvidence items.

    Each result produces:
      - One primary text evidence from chunk.text
      - Additional structured evidence from key metadata fields

    evidence_id is stable: "{chunk_id}::{field}"
    """
    evidence: list[RAGEvidence] = []

    for result in results:
        chunk = result.chunk
        meta = chunk.metadata

        # Primary text evidence
        evidence.append(RAGEvidence(
            text=chunk.text,
            source=f"{chunk.doc_type}.{chunk.doc_id}",
            field="text",
            score=result.score,
        ))

        # Structured metadata fields
        if chunk.doc_type == "brand":
            domains: list[str] = meta.get("domains") or []
            if domains:
                evidence.append(RAGEvidence(
                    text=", ".join(str(d) for d in domains),
                    source=f"brand.{chunk.doc_id}.domains",
                    field="domains",
                    score=result.score,
                ))
            name = meta.get("name") or ""
            if name:
                evidence.append(RAGEvidence(
                    text=name,
                    source=f"brand.{chunk.doc_id}.name",
                    field="name",
                    score=result.score,
                ))

        elif chunk.doc_type == "offer":
            summary = meta.get("summary") or ""
            if summary:
                evidence.append(RAGEvidence(
                    text=summary,
                    source=f"offer.{chunk.doc_id}.summary",
                    field="summary",
                    score=result.score,
                ))
            redeem_url = meta.get("redeem_url") or ""
            if redeem_url:
                evidence.append(RAGEvidence(
                    text=redeem_url,
                    source=f"offer.{chunk.doc_id}.redeem_url",
                    field="redeem_url",
                    score=result.score,
                ))
            brand_name = meta.get("brand_name") or ""
            if brand_name:
                evidence.append(RAGEvidence(
                    text=brand_name,
                    source=f"offer.{chunk.doc_id}.brand_name",
                    field="brand_name",
                    score=result.score,
                ))

    return evidence
