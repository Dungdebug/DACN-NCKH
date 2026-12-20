"""
Local Vector Retrieval Channel (Zero-VRAM Local Embedding via LocalVectorStore).

100% local & offline — delegates to existing `LocalVectorStore` (`qdrant_local`,
`chromadb_local`, or `numpy_local`) without calling any external embedding API.
"""

from __future__ import annotations

from typing import List, Set

from webapp.hybrid_retrieval.models import ChannelHit, CorpusView


class VectorRetriever:
    """Local dense-vector cosine similarity retriever wrapping `LocalVectorStore`."""

    CHANNEL = "vector"

    def __init__(self, min_cosine: float = 0.12) -> None:
        self.min_cosine = float(min_cosine)

    def search(
        self,
        query: str,
        corpus: CorpusView,
        allowed_doc_ids: Set[str],
        *,
        top_k: int = 30,
    ) -> List[ChannelHit]:
        if not query or not allowed_doc_ids or corpus.vector_store is None:
            return []

        raw_hits = corpus.vector_store.search(
            query=query,
            top_k=max(1, int(top_k)),
            allowed_doc_ids=allowed_doc_ids,
        )
        out: List[ChannelHit] = []
        for h in raw_hits:
            cid = str(h.get("chunk_id") or "")
            v_score = float(h.get("vector_score") or 0.0)
            if v_score < self.min_cosine:
                continue
            ch = corpus.chunk_by_id.get(cid)
            if ch is None or ch.doc_id not in allowed_doc_ids:
                continue
            if getattr(ch, "is_boilerplate", False):
                v_score *= 0.35
            out.append(
                ChannelHit(
                    chunk_id=cid,
                    chunk=ch,
                    channel=self.CHANNEL,
                    raw_score=round(v_score, 4),
                    matched_signals=[f"cos:{v_score:.3f}"],
                )
            )

        out.sort(key=lambda x: x.raw_score, reverse=True)
        for r, hit in enumerate(out, 1):
            hit.rank = r
        return out
