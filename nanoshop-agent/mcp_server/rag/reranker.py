"""Rerankers for the RAG pipeline.

RuleBasedReranker  — lightweight score adjustment based on query signals, no model needed
CrossEncoderReranker — stub, raises NotImplementedError (reserved for future use)
"""
from __future__ import annotations

import re

from mcp_server.rag.schemas import RAGSearchResult

# Query signals → doc_type boost
_OFFER_SIGNALS = frozenset({"deal", "deals", "offer", "offers", "discount", "discounts", "coupon", "coupons", "promo", "sale"})
_BRAND_SIGNALS = frozenset({"brand", "brands", "company", "companies", "merchant", "merchants", "store", "retailer"})

_BOOST_OFFER = 0.15
_BOOST_BRAND = 0.15
_BOOST_FIELD_MATCH = 0.25


def _tokens(text: str) -> set[str]:
    return set(re.sub(r"[^\w\s]", " ", text.lower()).split())


class RuleBasedReranker:
    """Adjusts retrieval scores using lightweight query-signal rules.

    Rules applied in order (additive):
      1. If query contains offer/deal/discount/coupon → boost doc_type=offer chunks
      2. If query contains brand/company/merchant → boost doc_type=brand chunks
      3. If a metadata field value (brand_name, name, category) appears verbatim
         in the query → boost that chunk
    """

    def rerank(
        self,
        query: str,
        results: list[RAGSearchResult],
        top_k: int,
    ) -> list[RAGSearchResult]:
        if not results:
            return []

        q_tokens = _tokens(query)
        q_lower = query.lower()

        boost_offer = bool(q_tokens & _OFFER_SIGNALS)
        boost_brand = bool(q_tokens & _BRAND_SIGNALS)

        adjusted: list[RAGSearchResult] = []
        for result in results:
            delta = 0.0
            chunk = result.chunk

            if boost_offer and chunk.doc_type == "offer":
                delta += _BOOST_OFFER
            if boost_brand and chunk.doc_type == "brand":
                delta += _BOOST_BRAND

            # Field match: any metadata string value found verbatim in query
            for val in chunk.metadata.values():
                if val and isinstance(val, str) and len(val) >= 2:
                    if val.lower() in q_lower:
                        delta += _BOOST_FIELD_MATCH
                        break  # one boost per chunk

            new_score = round(result.score + delta, 6)
            adjusted.append(
                RAGSearchResult(chunk=chunk, score=new_score, source_doc=result.source_doc)
            )

        adjusted.sort(key=lambda r: r.score, reverse=True)
        return adjusted[:top_k]


class CrossEncoderReranker:
    """Stub — cross-encoder reranking reserved for future implementation.

    To implement: install sentence-transformers, load a CrossEncoder model
    (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2), call model.predict(pairs)
    where pairs = [[query, chunk.text], ...], then sort by predicted score.
    """

    def rerank(
        self,
        query: str,
        results: list[RAGSearchResult],
        top_k: int,
    ) -> list[RAGSearchResult]:
        raise NotImplementedError(
            "CrossEncoderReranker is not yet implemented. "
            "Use RuleBasedReranker or install sentence-transformers and implement."
        )
