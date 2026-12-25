"""
HybridRetrievalEngine — Independent Multi-Channel Retrieval Orchestrator.

Coordinates the 4 local retrieval channels:
  1. KeywordRetriever  (exact Vietnamese diacritics, phrases, bigrams, tech codes)
  2. BM25Retriever     (Okapi BM25 over indexed chunks)
  3. VectorRetriever   (local 384-d embeddings via LocalVectorStore)
  4. MetadataRetriever (headings, chapter/section numbers, pages, tables/figures, filenames)

Then applies:
  5. Weighted Reciprocal Rank Fusion (ReciprocalRankFusion)
  6. Optional SA-CMS Multi-Scale Alignment callback (L1 -> L2 -> L3 + Episodic EMA)
  7. HybridReranker (dedup, Subtree Expansion, multi-page continuation, 5-level Evidence Gate)

Can run BOTH completely standalone (no SA-CMS callback required) and seamlessly
coordinated with SA-CMS Core via `RetrievalRequest.sa_cms_alignment_fn`.
100% local & offline (zero external LLM, embedding API, or network calls).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from webapp.evidence_verifier import EvidenceVerifier, STANDARD_REFUSAL_MESSAGE
from webapp.hybrid_retrieval.bm25_retriever import BM25Retriever
from webapp.hybrid_retrieval.fusion import ReciprocalRankFusion
from webapp.hybrid_retrieval.keyword_retriever import KeywordRetriever
from webapp.hybrid_retrieval.metadata_retriever import MetadataRetriever
from webapp.hybrid_retrieval.models import (
    ChannelHit,
    CorpusView,
    FusedCandidate,
    HybridRetrievalConfig,
    HybridRetrievalResult,
    RetrievalRequest,
)
from webapp.hybrid_retrieval.reranker import HybridReranker
from webapp.hybrid_retrieval.vector_retriever import VectorRetriever


class HybridRetrievalEngine:
    """Decoupled, toggleable Hybrid Retrieval Engine communicating through typed models."""

    def __init__(
        self,
        default_config: Optional[HybridRetrievalConfig] = None,
        expand_tokens_fn: Optional[Callable[[str, bool], List[str]]] = None,
    ) -> None:
        self.default_config = default_config or HybridRetrievalConfig()
        self.expand_tokens_fn = expand_tokens_fn
        self.keyword_retriever = KeywordRetriever()
        self.bm25_retriever = BM25Retriever(k1=1.5, b=0.75)
        self.vector_retriever = VectorRetriever(min_cosine=0.12)
        self.metadata_retriever = MetadataRetriever()

    def update_config(self, updates: Dict[str, Any]) -> HybridRetrievalConfig:
        self.default_config = HybridRetrievalConfig.from_dict(updates, base=self.default_config)
        return self.default_config

    def get_config(self) -> Dict[str, Any]:
        return self.default_config.to_dict()

    @staticmethod
    def _format_evidence(
        rank: int,
        cand: FusedCandidate,
        max_score: float,
        corpus: CorpusView,
        *,
        matched_section_exact: bool,
        token_budget_fallback: bool,
        cms_weights: Dict[str, Any],
        evidence_label: str = "",
        evidence_score: Optional[float] = None,
        evidence_reason: str = "",
    ) -> Dict[str, Any]:
        ch = cand.chunk
        rel_pct = min(99, max(15, int(round(100.0 * cand.final_score / max(max_score, 1e-9)))))
        doc_rec = corpus.documents.get(ch.doc_id)
        doc_ver = int(getattr(doc_rec, "version", 1)) if doc_rec is not None else int(getattr(ch, "document_version", 1))
        vec_backend = getattr(corpus.vector_store, "backend", "none") if corpus.vector_store is not None else "none"
        item: Dict[str, Any] = {
            "index": rank,
            # 13 standardized traceability metadata fields
            "document_id": ch.doc_id,
            "document_version": doc_ver,
            "page_number": getattr(ch, "page_number", None),
            "section_id": getattr(ch, "section_id", ""),
            "parent_section_id": getattr(ch, "parent_section_id", None),
            "heading": ch.section,
            "heading_path": getattr(ch, "section_path", "") or ch.section,
            "segment_id": ch.chunk_id,
            "chunk_index": getattr(ch, "order_index", 0),
            "start_offset": getattr(ch, "start_position", 0),
            "end_offset": getattr(ch, "end_position", 0),
            "original_content": ch.text,
            "embedding_id": getattr(ch, "embedding_id", ch.chunk_id),
            # Legacy UI & SA-CMS compatibility keys
            "chunk_id": ch.chunk_id,
            "node_id": getattr(ch, "node_id", ch.chunk_id),
            "parent_id": getattr(ch, "parent_id", getattr(ch, "section_id", "")),
            "doc_id": ch.doc_id,
            "doc_name": ch.doc_name,
            "section": ch.section,
            "section_path": getattr(ch, "section_path", "") or ch.section,
            "level": getattr(ch, "level", 4),
            "order_index": getattr(ch, "order_index", 0),
            "start_position": getattr(ch, "start_position", 0),
            "end_position": getattr(ch, "end_position", 0),
            "source_type": "local",
            "retrieval_engine": "hybrid_retrieval_rrf",
            "is_section_exact": matched_section_exact,
            "token_budget_fallback": token_budget_fallback,
            "cms_weights": cms_weights,
            "score": round(float(cand.final_score), 5),
            "rrf_score": round(float(cand.rrf_score), 5),
            "bm25_score": round(float(cand.channel_scores.get("bm25", 0.0)), 4),
            "vector_score": round(float(cand.channel_scores.get("vector", 0.0)), 4),
            "keyword_score": round(float(cand.channel_scores.get("keyword", 0.0)), 4),
            "metadata_score": round(float(cand.channel_scores.get("metadata", 0.0)), 4),
            "channel_scores": dict(cand.channel_scores),
            "channel_ranks": dict(cand.channel_ranks),
            "matched_signals": list(cand.matched_signals[:10]),
            "vector_backend": vec_backend,
            "relevance_pct": rel_pct,
            "text": ch.text,
            "snippet": ch.text[:320].replace("\n", " ").strip() + ("..." if len(ch.text) > 320 else ""),
        }
        if evidence_label:
            item["evidence_label"] = evidence_label
        if evidence_score is not None:
            item["evidence_score"] = round(float(evidence_score), 4)
        if evidence_reason:
            item["evidence_reason"] = evidence_reason
        return item

    def search(self, req: RetrievalRequest, corpus: CorpusView) -> HybridRetrievalResult:
        t_total0 = time.perf_counter()
        cfg = req.config or self.default_config
        pool_k = max(req.top_k * 4, int(cfg.candidate_pool_size))
        timings: Dict[str, float] = {}
        channel_hits: Dict[str, List[ChannelHit]] = {}

        if not req.allowed_doc_ids or not corpus.chunks:
            return HybridRetrievalResult(
                should_answer=False,
                refusal_message=STANDARD_REFUSAL_MESSAGE,
                confidence=0.0,
                evidences=[],
                channel_counts={"keyword": 0, "bm25": 0, "vector": 0, "metadata": 0},
                timings_ms={"total_ms": round((time.perf_counter() - t_total0) * 1000.0, 2)},
                active_config=cfg.to_dict(),
            )

        # 1. Keyword Channel
        if cfg.enable_keyword:
            t0 = time.perf_counter()
            channel_hits["keyword"] = self.keyword_retriever.search(
                req.resolved_query,
                corpus,
                req.allowed_doc_ids,
                subject=req.subject,
                top_k=pool_k,
            )
            timings["keyword_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            channel_hits["keyword"] = []

        # 2. BM25 Channel
        if cfg.enable_bm25:
            t0 = time.perf_counter()
            channel_hits["bm25"] = self.bm25_retriever.search(
                req.resolved_query,
                corpus,
                req.allowed_doc_ids,
                expand_tokens_fn=self.expand_tokens_fn,
                top_k=pool_k,
            )
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            channel_hits["bm25"] = []

        # 3. Local Vector Channel
        if cfg.enable_vector:
            t0 = time.perf_counter()
            channel_hits["vector"] = self.vector_retriever.search(
                req.resolved_query,
                corpus,
                req.allowed_doc_ids,
                top_k=max(req.top_k * 3, 24),
            )
            timings["vector_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            channel_hits["vector"] = []

        # 4. Metadata & Structure Channel
        if cfg.enable_metadata:
            t0 = time.perf_counter()
            channel_hits["metadata"] = self.metadata_retriever.search(
                req.resolved_query,
                corpus,
                req.allowed_doc_ids,
                top_k=pool_k,
            )
            timings["metadata_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            channel_hits["metadata"] = []

        channel_counts = {k: len(v) for k, v in channel_hits.items()}

        # 5. Weighted Reciprocal Rank Fusion (RRF)
        t_f0 = time.perf_counter()
        fused = ReciprocalRankFusion.fuse(channel_hits, cfg)
        timings["fusion_ms"] = round((time.perf_counter() - t_f0) * 1000.0, 2)

        # 6. Optional SA-CMS Multi-Scale Alignment Callback (Đoạn L1 -> Mục L2 -> Tài liệu L3)
        cms_weights: Dict[str, Any] = {"w1": 0.70, "w2": 0.25, "w3": 0.05, "mode": "standalone"}
        if req.sa_cms_alignment_fn is not None and fused:
            t_sa0 = time.perf_counter()
            l1_pairs = [(c.rrf_score, c.chunk) for c in fused]
            sa_out = req.sa_cms_alignment_fn(req.resolved_query, l1_pairs, req.allowed_doc_ids)
            sec_boost: Dict[Tuple[str, str], float] = sa_out.get("section_boost") or {}
            doc_boost: Dict[str, float] = sa_out.get("document_boost") or {}
            cms_weights = sa_out.get("weights") or cms_weights
            w1 = float(cms_weights.get("w1", 0.70))
            w2 = float(cms_weights.get("w2", 0.25))
            w3 = float(cms_weights.get("w3", 0.05))
            for c in fused:
                sb = sec_boost.get((c.chunk.doc_id, getattr(c.chunk, "section_path", "") or c.chunk.section), 0.0)
                db = doc_boost.get(c.chunk.doc_id, 0.0)
                c.final_score = c.rrf_score * (0.4 + w1 + w2 * sb + w3 * db)
            fused.sort(key=lambda c: c.final_score, reverse=True)
            timings["sa_cms_align_ms"] = round((time.perf_counter() - t_sa0) * 1000.0, 2)

        # 7. Reranking, Deduplication & Structure-Aware Context Expansion
        t_rr0 = time.perf_counter()
        if cfg.enable_reranker:
            deduped = HybridReranker.deduplicate_and_prune(fused, is_compare=req.is_compare, pool_limit=60)
            selected, matched_section_exact, token_budget_fallback = HybridReranker.expand_and_select(
                req, deduped, corpus
            )
        else:
            selected = fused[: req.top_k]
            matched_section_exact = False
            token_budget_fallback = False
        timings["rerank_ms"] = round((time.perf_counter() - t_rr0) * 1000.0, 2)

        # 8. Evidence Grounding Gate (5-level verification + contradiction detection + refusal)
        if cfg.enable_evidence_gate:
            # Verify on formatted chunk objects so EvidenceVerifier reads clean metadata
            t_ev0 = time.perf_counter()
            verification = EvidenceVerifier.verify(
                query=req.resolved_query,
                hits=[(c.chunk, float(c.final_score)) for c in selected],
                allowed_doc_ids=req.allowed_doc_ids,
                subject=req.subject,
                intent=req.intent,
                section_scoped=matched_section_exact,
                overview_mode=bool(req.is_overview and not req.subject),
            )
            timings["verify_ms"] = round((time.perf_counter() - t_ev0) * 1000.0, 2)
            timings["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)

            if not verification.should_answer:
                return HybridRetrievalResult(
                    should_answer=False,
                    refusal_message=verification.refusal_message or STANDARD_REFUSAL_MESSAGE,
                    confidence=round(float(verification.confidence), 4),
                    evidences=[],
                    contradictions=list(verification.contradictions),
                    evidence_verification=verification.to_metadata(),
                    channel_counts=channel_counts,
                    timings_ms=timings,
                    matched_section_exact=matched_section_exact,
                    token_budget_fallback=token_budget_fallback,
                    cms_weights=cms_weights,
                    active_config=cfg.to_dict(),
                )

            sel_by_cid = {c.chunk_id: c for c in selected}
            ass_by_cid = {a.chunk_id: a for a in verification.assessments}
            verified_cands: List[FusedCandidate] = []
            for ch_obj, _ in verification.selected_hits:
                cid = getattr(ch_obj, "chunk_id", "")
                if cid in sel_by_cid:
                    verified_cands.append(sel_by_cid[cid])

            max_sc = max((c.final_score for c in verified_cands), default=1.0)
            evidences = []
            for rank, cand in enumerate(verified_cands, 1):
                ass = ass_by_cid.get(cand.chunk_id)
                evidences.append(
                    self._format_evidence(
                        rank,
                        cand,
                        max_sc,
                        corpus,
                        matched_section_exact=matched_section_exact,
                        token_budget_fallback=token_budget_fallback,
                        cms_weights=cms_weights,
                        evidence_label=ass.label if ass else "",
                        evidence_score=ass.evidence_score if ass else None,
                        evidence_reason=ass.reason if ass else "",
                    )
                )

            return HybridRetrievalResult(
                should_answer=True,
                refusal_message="",
                confidence=round(float(verification.confidence), 4),
                evidences=evidences,
                contradictions=list(verification.contradictions),
                evidence_verification=verification.to_metadata(),
                channel_counts=channel_counts,
                timings_ms=timings,
                matched_section_exact=matched_section_exact,
                token_budget_fallback=token_budget_fallback,
                cms_weights=cms_weights,
                active_config=cfg.to_dict(),
            )

        # Without Evidence Gate (optional A/B ablation)
        timings["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
        max_sc = max((c.final_score for c in selected), default=1.0)
        evidences = [
            self._format_evidence(
                rank,
                cand,
                max_sc,
                corpus,
                matched_section_exact=matched_section_exact,
                token_budget_fallback=token_budget_fallback,
                cms_weights=cms_weights,
            )
            for rank, cand in enumerate(selected, 1)
        ]
        return HybridRetrievalResult(
            should_answer=bool(evidences),
            refusal_message="" if evidences else STANDARD_REFUSAL_MESSAGE,
            confidence=0.65 if evidences else 0.0,
            evidences=evidences,
            channel_counts=channel_counts,
            timings_ms=timings,
            matched_section_exact=matched_section_exact,
            token_budget_fallback=token_budget_fallback,
            cms_weights=cms_weights,
            active_config=cfg.to_dict(),
        )
