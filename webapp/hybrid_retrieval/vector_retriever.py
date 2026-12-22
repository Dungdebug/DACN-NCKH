"""
Local Vector Retrieval Channel (Zero-VRAM Local Embedding via LocalVectorStore).

100% local & offline — delegates to existing `LocalVectorStore` (`qdrant_local`,
`chromadb_local`, or `numpy_local`) without calling any external embedding API.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Set

from webapp.hybrid_retrieval.models import ChannelHit, CorpusView

_VI_DIACRITIC_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")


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
        if is_struct_hope:
            has_vi_diacritics = bool(_VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", query)))
            min_cos = 0.18 if has_vi_diacritics else 0.13
        else:
            min_cos = self.min_cosine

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

        # Calibrated relative-margin pruning for homegrown Struct-HOPE + Head 1 contrastive cosine
        # (EN gold ~0.26 vs wrong-doc ~0.06; VI margin ~0.373). Keep at least top-5 above min_cos.
        if is_struct_hope and out:
            top1_score = out[0].raw_score
            if top1_score < min_cos:
                return []
            cutoff = max(min_cos, top1_score - 0.22)
            pruned = [hit for hit in out if hit.raw_score >= cutoff]
            if len(pruned) < 5:
                above_min = [hit for hit in out if hit.raw_score >= min_cos]
                pruned = above_min[:5]
            out = pruned if pruned else out[:1]

        for r, hit in enumerate(out, 1):
            hit.rank = r
        return out
