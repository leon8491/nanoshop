"""Adapters: translate RAG search responses into EvalPrediction schemas.

ProductionRAGAdapter  — wraps RAGService.search() (the highest-level stable API)
MockRAGAdapter        — deterministic stub for tests, no RAG dependency
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from mcp_server.rag_eval.schemas import (
    EvalCase,
    EvalEvidenceItem,
    EvalPrediction,
    RetrievedItem,
)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseRAGAdapter(ABC):
    """Common interface for all RAG adapters."""

    @abstractmethod
    def search(
        self,
        case: EvalCase,
        top_k: int,
        doc_type: str | None,
        experiment_name: str,
    ) -> EvalPrediction:
        """Run a search for the given EvalCase and return an EvalPrediction."""


# ---------------------------------------------------------------------------
# Normalisation helpers (shared by all adapters)
# ---------------------------------------------------------------------------

def _normalise_retrieved(results: list[dict[str, Any]]) -> list[RetrievedItem]:
    """Convert a list of result dicts into RetrievedItem objects.

    Accepts the dict format produced by rag_search_impl:
      {"chunk_id", "doc_id", "doc_type", "text", "score", "metadata"}
    """
    items: list[RetrievedItem] = []
    for rank, r in enumerate(results, 1):
        items.append(RetrievedItem(
            rank=rank,
            doc_id=r.get("doc_id"),
            chunk_id=r.get("chunk_id"),
            doc_type=r.get("doc_type"),
            score=r.get("score"),
            metadata=dict(r.get("metadata") or {}),
            text=r.get("text"),
        ))
    return items


def _normalise_evidence(raw_evidence: list[dict[str, Any]]) -> list[EvalEvidenceItem]:
    """Convert a list of evidence dicts into EvalEvidenceItem objects.

    Accepts the dict format produced by rag_search_impl:
      {"text", "source", "field", "score"}

    Business fields (brand_name, country_code, etc.) are extracted from the
    source path and the text value when the field name is known.
    """
    items: list[EvalEvidenceItem] = []
    for ev in raw_evidence:
        source: str = ev.get("source") or ""
        field: str | None = ev.get("field")
        text: str = ev.get("text") or ""

        # Parse doc_type and doc_id from source path: "{doc_type}.{doc_id}[.{field}]"
        parts = source.split(".", 2)
        doc_type = parts[0] if len(parts) >= 1 else None
        doc_id = parts[1] if len(parts) >= 2 else None

        item = EvalEvidenceItem(source=source, doc_type=doc_type, doc_id=doc_id)

        # Populate typed fields from field name + text
        if field == "brand_name" or field == "name":
            item.brand_name = text or None
        elif field == "summary":
            item.summary = text or None
        elif field == "redeem_url":
            item.redeem_url = text or None
        elif field == "domains":
            item.domains = [d.strip() for d in text.split(",") if d.strip()]
        elif field == "text":
            # Primary text evidence — try to infer doc-level ids
            if doc_type == "brand":
                item.brand_id = doc_id
            elif doc_type == "offer":
                item.offer_id = doc_id

        items.append(item)
    return items


def _normalise_retrieved_from_rag_results(
    rag_results: list[Any],
) -> list[RetrievedItem]:
    """Convert RAGSearchResult objects (from RAGService.search) into RetrievedItem."""
    items: list[RetrievedItem] = []
    for rank, result in enumerate(rag_results, 1):
        chunk = result.chunk
        items.append(RetrievedItem(
            rank=rank,
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            doc_type=chunk.doc_type,
            score=result.score,
            metadata=dict(chunk.metadata),
            text=chunk.text,
        ))
    return items


def _normalise_evidence_from_rag_evidence(
    rag_evidence: list[Any],
    retrieved: list[RetrievedItem],
) -> list[EvalEvidenceItem]:
    """Convert RAGEvidence objects (from RAGService.search) into EvalEvidenceItem.

    Uses the retrieved items to enrich evidence with metadata fields that are
    not directly present on RAGEvidence (brand_id, offer_id, country_code, etc.).
    """
    # Build a lookup from doc_id → metadata for fast enrichment
    meta_by_doc: dict[str, dict[str, Any]] = {}
    for item in retrieved:
        if item.doc_id and item.doc_id not in meta_by_doc:
            meta_by_doc[item.doc_id] = item.metadata

    items: list[EvalEvidenceItem] = []
    for ev in rag_evidence:
        source: str = ev.source or ""
        field: str | None = ev.field
        text: str = ev.text or ""

        parts = source.split(".", 2)
        doc_type = parts[0] if len(parts) >= 1 else None
        doc_id = parts[1] if len(parts) >= 2 else None

        meta = meta_by_doc.get(doc_id or "", {})

        item = EvalEvidenceItem(
            source=source,
            doc_type=doc_type,
            doc_id=doc_id,
            brand_id=meta.get("brand_id"),
            offer_id=meta.get("id"),
            brand_name=meta.get("brand_name") or meta.get("name"),
            country_code=meta.get("country_code"),
            summary=meta.get("summary"),
            redeem_url=meta.get("redeem_url"),
            domains=list(meta.get("domains") or []),
        )

        # Override with the specific field value when it's more precise
        if field == "brand_name" or field == "name":
            item.brand_name = text or item.brand_name
        elif field == "summary":
            item.summary = text or item.summary
        elif field == "redeem_url":
            item.redeem_url = text or item.redeem_url
        elif field == "domains":
            item.domains = [d.strip() for d in text.split(",") if d.strip()] or item.domains

        items.append(item)
    return items


# ---------------------------------------------------------------------------
# ProductionRAGAdapter
# ---------------------------------------------------------------------------

class ProductionRAGAdapter(BaseRAGAdapter):
    """Wraps a loaded RAGService instance.

    Uses RAGService.search() — the highest-level stable API — so it benefits
    from hybrid retrieval, reranking, and evidence building automatically.
    """

    def __init__(self, service: Any) -> None:
        """
        Args:
            service: A loaded RAGService instance (from RAGService.load()).
        """
        self._service = service

    @classmethod
    def from_index_dir(cls, index_dir: str | Any) -> "ProductionRAGAdapter":
        """Load a RAGService from a persisted index directory."""
        from pathlib import Path as _Path
        from mcp_server.rag.config import RAGConfig
        from mcp_server.rag.service import RAGService
        index_dir = _Path(index_dir)
        cfg = RAGConfig(index_dir=index_dir)
        service = RAGService.load(index_dir, config=cfg)
        return cls(service)

    def search(
        self,
        case: EvalCase,
        top_k: int,
        doc_type: str | None,
        experiment_name: str,
    ) -> EvalPrediction:
        from mcp_server.rag.schemas import RAGSearchRequest

        resolved_doc_type = doc_type or case.expected_doc_type or "all"
        request = RAGSearchRequest(
            query=case.query,
            top_k=top_k,
            doc_type=resolved_doc_type,  # type: ignore[arg-type]
            filters=dict(case.filters),
        )

        t0 = time.perf_counter()
        try:
            response = self._service.search(request)
            latency_ms = (time.perf_counter() - t0) * 1000

            retrieved = _normalise_retrieved_from_rag_results(response.results)
            evidence = _normalise_evidence_from_rag_evidence(response.evidence, retrieved)

            return EvalPrediction(
                eval_id=case.eval_id,
                query=case.query,
                task_type=case.task_type,
                experiment_name=experiment_name,
                top_k=top_k,
                retrieved_items=retrieved,
                evidence_items=evidence,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000
            return EvalPrediction(
                eval_id=case.eval_id,
                query=case.query,
                task_type=case.task_type,
                experiment_name=experiment_name,
                top_k=top_k,
                latency_ms=latency_ms,
                error=str(exc),
            )


# ---------------------------------------------------------------------------
# MockRAGAdapter
# ---------------------------------------------------------------------------

class MockRAGAdapter(BaseRAGAdapter):
    """Deterministic stub for tests — no RAG index or embedding model required.

    Behaviour is controlled by the ``responses`` dict passed at construction:
      {eval_id: {"results": [...], "evidence": [...]}}

    If an eval_id is not in the dict, returns an empty successful prediction.
    If the special key ``"__error__"`` is set for an eval_id, raises that string
    as a RuntimeError to exercise error-handling paths.
    """

    def __init__(
        self,
        responses: dict[str, dict[str, Any]] | None = None,
        latency_ms: float = 1.0,
    ) -> None:
        self._responses = responses or {}
        self._latency_ms = latency_ms

    def search(
        self,
        case: EvalCase,
        top_k: int,
        doc_type: str | None,
        experiment_name: str,
    ) -> EvalPrediction:
        payload = self._responses.get(case.eval_id, {})

        if "__error__" in payload:
            raise RuntimeError(payload["__error__"])

        raw_results: list[dict[str, Any]] = payload.get("results", [])[:top_k]
        raw_evidence: list[dict[str, Any]] = payload.get("evidence", [])

        retrieved = _normalise_retrieved(raw_results)
        evidence = _normalise_evidence(raw_evidence)

        return EvalPrediction(
            eval_id=case.eval_id,
            query=case.query,
            task_type=case.task_type,
            experiment_name=experiment_name,
            top_k=top_k,
            retrieved_items=retrieved,
            evidence_items=evidence,
            latency_ms=self._latency_ms,
        )
