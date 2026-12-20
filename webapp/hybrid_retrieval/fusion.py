"""
Weighted Reciprocal Rank Fusion (RRF) for Hybrid Retrieval.

Combines ranked hit lists from heterogeneous channels (Keyword, BM25, Vector, Metadata)
without scale distortion:
    RRF(d) = sum_{m in active_channels} [ w_m / (k_rrf + rank_m(d)) ]
with a mild multi-channel agreement bonus when a passage is confirmed independently
by >= 2 channels (e.g., both lexical BM25/Keyword and semantic Vector/Metadata).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from webapp.hybrid_retrieval.models import ChannelHit, FusedCandidate, HybridRetrievalConfig


class ReciprocalRankFusion:
    """Scale-invariant weighted Reciprocal Rank Fusion across active retrieval channels."""

    @staticmethod
    def fuse(
        channel_hits: Dict[str, Sequence[ChannelHit]],
        config: HybridRetrievalConfig,
    ) -> List[FusedCandidate]:
        weights: Dict[str, float] = {
            "keyword": config.weight_keyword if config.enable_keyword else 0.0,
            "bm25": config.weight_bm25 if config.enable_bm25 else 0.0,
            "vector": config.weight_vector if config.enable_vector else 0.0,
            "metadata": config.weight_metadata if config.enable_metadata else 0.0,
        }
        w_sum = sum(w for ch_name, w in weights.items() if channel_hits.get(ch_name))
        if w_sum <= 0.0:
            w_sum = 1.0

        k_rrf = max(1, int(config.rrf_k))
        by_cid: Dict[str, FusedCandidate] = {}

        for ch_name, hits in channel_hits.items():
            w = weights.get(ch_name, 0.0)
            if w <= 0.0 or not hits:
                continue
            norm_w = w / w_sum
            for idx, h in enumerate(hits, 1):
                rank = h.rank if h.rank > 0 else idx
                contrib = norm_w / float(k_rrf + rank)
                cand = by_cid.get(h.chunk_id)
                if cand is None:
                    cand = FusedCandidate(
                        chunk_id=h.chunk_id,
                        chunk=h.chunk,
                        rrf_score=contrib,
                        final_score=contrib,
                        channel_scores={ch_name: round(float(h.raw_score), 4)},
                        channel_ranks={ch_name: rank},
                        matched_signals=list(h.matched_signals),
                    )
                    by_cid[h.chunk_id] = cand
                else:
                    cand.rrf_score += contrib
                    cand.final_score = cand.rrf_score
                    cand.channel_scores[ch_name] = round(float(h.raw_score), 4)
                    cand.channel_ranks[ch_name] = rank
                    for sig in h.matched_signals:
                        if sig not in cand.matched_signals:
                            cand.matched_signals.append(sig)

        fused = list(by_cid.values())
        # Multi-channel consensus bonus: reward chunks confirmed by >= 2 independent channels
        # and demote vector-only hits that have weak cosine and zero lexical/metadata confirmation
        for cand in fused:
            n_ch = len(cand.channel_scores)
            if n_ch >= 3:
                cand.rrf_score *= 1.20
            elif n_ch == 2:
                cand.rrf_score *= 1.10
            elif n_ch == 1 and "vector" in cand.channel_scores:
                # Guard against hash-embedding collision noise when lexical channels found nothing
                if cand.channel_scores["vector"] < 0.34:
                    cand.rrf_score *= 0.45
            cand.final_score = cand.rrf_score

        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused
