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
        embed_backend = str(getattr(corpus.vector_store, "embed_backend", "hash") or "hash").lower()
        is_struct_hope = embed_backend == "struct_hope"
        min_cos = 0.22 if is_struct_hope else self.min_cosine

        out: List[ChannelHit] = []
        for h in raw_hits:
            cid = str(h.get("chunk_id") or "")
            v_score = float(h.get("vector_score") or 0.0)
            if v_score < min_cos:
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

        # Calibrated relative-margin pruning for homegrown Struct-HOPE + local_hash fused cosine
        # (empirically measured on held-out Val: in-doc mean ~0.453, off-doc median ~0.164).
        if is_struct_hope and out:
            top1_score = out[0].raw_score
            if top1_score < min_cos:
                return []
            cutoff = max(min_cos, top1_score - 0.16)
            pruned = [hit for hit in out if hit.raw_score >= cutoff]
            out = pruned if pruned else out[:1]

        for r, hit in enumerate(out, 1):
            hit.rank = r
        return out
