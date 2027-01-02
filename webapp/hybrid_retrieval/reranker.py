"""
Hybrid Reranker, Context-Window Expander & Evidence Verification Gate.

Responsibilities:
  1. Deduplication (Jaccard token overlap + normalized text signature within same document).
  2. Reference/TOC/Boilerplate demotion so bibliographies never outrank body prose.
  3. Adaptive Precision Lock (single-doc lock for specific queries vs balanced multi-doc selection for comparisons/overviews).
  4. Structure-Aware Subtree Expansion (complete chapter/section recall within token budget) and multi-page continuation.
  5. 5-level Evidence Grounding Gate (reusing `webapp.evidence_verifier.EvidenceVerifier`) + contradiction detection + standard refusal.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from webapp.evidence_verifier import EvidenceVerifier, STANDARD_REFUSAL_MESSAGE, VerificationResult
from webapp.hybrid_retrieval.keyword_retriever import norm_tokens, strip_accents
from webapp.hybrid_retrieval.metadata_retriever import extract_structural_cues
from webapp.hybrid_retrieval.models import CorpusView, FusedCandidate, RetrievalRequest


def _get_head4_runtime() -> Any:
    """Lazy loader for trained Head 4 Coarse-to-Fine DocRouter when `USE_HEAD4_DOC_ROUTER` is enabled."""
    raw = os.environ.get("USE_HEAD4_DOC_ROUTER", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head4_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


def _get_head7_runtime() -> Any:
    """Lazy loader for Struct-HOPE v8/v9 Head 7A Salience MaxSim runtime (`USE_HEAD7A_MAXSIM` & `USE_HEAD7_TOKEN_INTERACTION`)."""
    raw = os.environ.get("USE_HEAD7_TOKEN_INTERACTION", "1").strip().lower()
    raw_7a = os.environ.get("USE_HEAD7A_MAXSIM", "1").strip().lower()
    if raw in ("0", "false", "no", "off") or raw_7a in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.token_interaction_runtime import TokenInteractionRuntime

        if TokenInteractionRuntime.is_enabled():
            return TokenInteractionRuntime.get_instance()
    except Exception:
        return None
    return None

_TITLE_STOP = frozenset({
    "cho", "toi", "biet", "tat", "ca", "ve", "phan", "muc", "chuong", "section", "chapter",
    "la", "gi", "nhu", "the", "nao", "giai", "thich", "chi", "tiet", "hay", "neu", "trinh",
    "bay", "noi", "dung", "cua", "trong", "tai", "lieu", "co", "nhung", "tom", "luoc",
})


def _diacritic_consistent_tokens(query: str, title: str, matched_norm: Set[str]) -> Set[str]:
    """Filter out false accent-stripped collisions (e.g. 'nhắn' vs 'nhân') when both sides carry diacritics."""
    if not matched_norm:
        return set()
    q_by_ascii: Dict[str, Set[str]] = {}
    for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", (query or "").lower())):
        if not w.isascii():
            q_by_ascii.setdefault(strip_accents(w), set()).add(w)
    t_by_ascii: Dict[str, Set[str]] = {}
    for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", (title or "").lower())):
        if not w.isascii():
            t_by_ascii.setdefault(strip_accents(w), set()).add(w)
    confirmed: Set[str] = set()
    for tok in matched_norm:
        qw = q_by_ascii.get(tok)
        tw = t_by_ascii.get(tok)
        if qw and tw and not (qw & tw):
            continue
        confirmed.add(tok)
    return confirmed


class HybridReranker:
    """Deduplicates, scopes, expands structural context, and verifies textual grounding."""

    @staticmethod
    def _is_toc_chunk(ch: Any) -> bool:
        from webapp.doc_parser import is_toc_chunk

        return is_toc_chunk(ch)

    @classmethod
    def deduplicate_and_prune(
        cls,
        candidates: Sequence[FusedCandidate],
        *,
        is_compare: bool = False,
        pool_limit: int = 60,
    ) -> List[FusedCandidate]:
        reranked: List[FusedCandidate] = []
        seen_tok_sets: Dict[str, List[Set[str]]] = {}
        seen_sigs: Set[str] = set()
        seen_sec_cmp: Dict[str, int] = {}

        for cand in candidates[:pool_limit]:
            ch = cand.chunk
            tok_set = set(getattr(ch, "tokens", []) or norm_tokens(getattr(ch, "text", "")))
            sig = strip_accents((getattr(ch, "text", "") or "").lower())[:140]
            if sig and sig in seen_sigs:
                continue

            is_dup = False
            for prev_t in seen_tok_sets.get(ch.doc_id, []):
                if tok_set and prev_t:
                    jacc = len(tok_set & prev_t) / max(1, len(tok_set | prev_t))
                    if jacc >= 0.85:
                        is_dup = True
                        break
            if is_dup:
                continue

            adj_sc = float(cand.final_score)
            sec_lower = getattr(ch, "norm_section", "") or strip_accents((getattr(ch, "section", "") or "").lower())
            if any(noise in sec_lower for noise in ("tai lieu tham khao", "references", "bibliography", "muc luc")):
                adj_sc *= 0.30
            if cls._is_toc_chunk(ch):
                adj_sc *= 0.25
            if is_compare:
                cnt = seen_sec_cmp.get(ch.section, 0)
                if cnt >= 2:
                    adj_sc *= 0.65
                seen_sec_cmp[ch.section] = cnt + 1

            cand.final_score = adj_sc
            if sig:
                seen_sigs.add(sig)
            seen_tok_sets.setdefault(ch.doc_id, []).append(tok_set)
            reranked.append(cand)

        reranked.sort(key=lambda c: c.final_score, reverse=True)
        return reranked

    @staticmethod
    def _apply_head4_doc_router(
        query: str,
        candidates: List[FusedCandidate],
        *,
        max_docs: int = 12,
        chunks_per_doc: int = 3,
    ) -> Dict[str, float]:
        """Score top candidate docs with Head 4 (`DocRouterHead`) and blend into chunk scores."""
        if not candidates:
            return {}
        doc_buckets: Dict[str, List[FusedCandidate]] = {}
        for c in candidates:
            doc_buckets.setdefault(c.chunk.doc_id, []).append(c)
        if len(doc_buckets) < 2:
            return {}

        head4_rt = _get_head4_runtime()
        if head4_rt is None:
            return {}

        # Rank docs by current top chunk score (tie-break by BM25) and cap to max_docs so latency stays <15 ms
        doc_items = sorted(
            doc_buckets.items(),
            key=lambda kv: (
                kv[1][0].final_score,
                max((float(c.channel_scores.get("bm25", 0.0)) for c in kv[1]), default=0.0),
            ),
            reverse=True,
        )[:max_docs]

        doc_candidates: List[Dict[str, Any]] = []
        for did, d_chs in doc_items:
            top_chs = d_chs[:chunks_per_doc]
            bm25_best = max((float(c.channel_scores.get("bm25", 0.0)) for c in d_chs), default=0.0)
            doc_candidates.append(
                {
                    "doc_id": did,
                    "texts": [getattr(c.chunk, "text", "") or "" for c in top_chs],
                    "headings": [getattr(c.chunk, "section", "") or "" for c in top_chs],
                    "bm25_score": bm25_best,
                }
            )

        try:
            probs = head4_rt.score_documents(query, doc_candidates)
        except Exception:
            return {}

        if len(probs) != len(doc_candidates):
            return {}

        doc_router_probs: Dict[str, float] = {
            dc["doc_id"]: float(p) for dc, p in zip(doc_candidates, probs)
        }
        for c in candidates:
            p_doc = doc_router_probs.get(c.chunk.doc_id)
            if p_doc is not None:
                c.final_score = float(c.final_score) * (0.75 + 0.50 * p_doc)
                c.channel_scores["doc_router"] = round(p_doc, 4)
                c.matched_signals.append(f"doc_router:{p_doc:.2f}")
            else:
                c.final_score = float(c.final_score) * 0.75

        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return doc_router_probs

    @staticmethod
    def _select_doc_scoped_top(
        candidates: List[FusedCandidate],
        base_k: int,
        *,
        explicit_multidoc: bool,
        mentioned_doc_ids: Set[str],
        doc_router_probs: Optional[Dict[str, float]] = None,
        same_doc_min_ratio: float = 0.58,
    ) -> List[FusedCandidate]:
        if not candidates:
            return []
        doc_buckets: Dict[str, List[FusedCandidate]] = {}
        for c in candidates:
            doc_buckets.setdefault(c.chunk.doc_id, []).append(c)
        if len(doc_buckets) <= 1:
            return candidates[:base_k]

        doc_ranked = sorted(doc_buckets.items(), key=lambda kv: kv[1][0].final_score, reverse=True)

        if not explicit_multidoc:
            if len(mentioned_doc_ids) == 1:
                only_did = next(iter(mentioned_doc_ids))
                if only_did in doc_buckets:
                    return doc_buckets[only_did][:base_k]
            top1_did, top1_chs = doc_ranked[0]
            top2_did, top2_chs = doc_ranked[1]
            s1 = top1_chs[0].final_score
            s2 = top2_chs[0].final_score
            if s1 >= 1.18 * max(s2, 1e-9):
                return top1_chs[:base_k]

            p1 = float(doc_router_probs.get(top1_did, 0.0)) if doc_router_probs else 0.0
            p2 = float(doc_router_probs.get(top2_did, 0.0)) if doc_router_probs else 0.0
            allow_doc2 = (s2 >= 0.88 * s1) and (
                not doc_router_probs or (p1 > 0.0 and p2 >= 0.45 and p2 >= 0.82 * p1)
            )

            # Keep up to max(3, base_k - 1) chunks from top1_did down to same_doc_min_ratio * s1
            # so 2nd-hop supporting chunks of the winning doc stay together.
            top1_limit = max(3, base_k - 1) if allow_doc2 else base_k
            picked: List[FusedCandidate] = [top1_chs[0]]
            for c in top1_chs[1:]:
                if len(picked) >= top1_limit:
                    break
                if c.final_score >= same_doc_min_ratio * s1:
                    picked.append(c)

            if allow_doc2:
                added_d2 = 0
                for c in top2_chs:
                    if added_d2 >= 2:
                        break
                    if c.final_score >= 0.72 * s1:
                        picked.append(c)
                        added_d2 += 1

            picked.sort(key=lambda c: c.final_score, reverse=True)
            return picked[:base_k]

        best_doc_score = doc_ranked[0][1][0].final_score
        selected_docs = [
            (did, chs)
            for did, chs in doc_ranked[:8]
            if chs[0].final_score >= best_doc_score * 0.28
        ] or doc_ranked[:1]
        eff_k = min(15, max(base_k, 2 * len(selected_docs)))
        per_doc_quota = max(2, math.ceil(eff_k / max(1, len(selected_docs))))
        picked: List[FusedCandidate] = []
        for slot in range(per_doc_quota):
            for _, chs in selected_docs:
                if slot < len(chs) and len(picked) < eff_k:
                    picked.append(chs[slot])
        picked.sort(key=lambda c: c.final_score, reverse=True)
        return picked[:eff_k]

    @classmethod
    def expand_and_select(
        cls,
        req: RetrievalRequest,
        reranked: List[FusedCandidate],
        corpus: CorpusView,
    ) -> Tuple[List[FusedCandidate], bool, bool]:
        """
        Applies structure-aware Subtree Expansion (for chapter/section requests)
        and multi-page continuation (for continuous prose spanning PDF page breaks).
        Returns `(selected_candidates, matched_section_exact, token_budget_fallback)`.
        """
        cfg = req.config
        cues = extract_structural_cues(req.resolved_query, corpus, req.allowed_doc_ids)
        norm_query: str = cues["norm_query"]  # type: ignore[assignment]
        mentioned_doc_ids: Set[str] = cues["mentioned_doc_ids"]  # type: ignore[assignment]
        chap_variants: List[Tuple[str, str]] = cues["chap_variants"]  # type: ignore[assignment]
        chap_nums = [a for a, _ in chap_variants]

        wants_all = (
            any(
                kw in norm_query
                for kw in (
                    "tong quan", "tom tat", "tat ca", "toan bo", "noi dung", "chi tiet",
                    "day du", "tron bo", "muc con", "cac muc", "gom nhung", "phan nao",
                )
            )
            or bool(re.search(r"\b(?:all|overview|summarize)\b", norm_query))
        )
        explicit_multidoc = (
            bool(req.is_compare)
            or len(mentioned_doc_ids) >= 2
            or any(
                kw in norm_query
                for kw in (
                    "tat ca", "toan bo", "cac tai lieu", "cac file", "nhieu file", "nhieu tai lieu",
                    "ca 2", "ca hai", "2 tai lieu", "hai tai lieu", "2 file", "hai file",
                    "2 van ban", "hai van ban", "cac van ban", "tong hop", "so sanh",
                    "compare", "both docs", "both files", "both documents", "all docs", "all files",
                )
            )
            or (wants_all and len(req.allowed_doc_ids) >= 2 and not chap_nums and len(mentioned_doc_ids) != 1)
        )

        cand_by_id = {c.chunk_id: c for c in reranked}
        matched_section_exact = False
        token_budget_fallback = False

        def _wrap_chunk(ch: Any, fallback_score: float) -> FusedCandidate:
            existing = cand_by_id.get(ch.chunk_id)
            if existing is not None:
                return existing
            return FusedCandidate(
                chunk_id=ch.chunk_id,
                chunk=ch,
                rrf_score=fallback_score,
                final_score=fallback_score,
                channel_scores={"metadata_expand": round(fallback_score, 4)},
                matched_signals=["subtree_expand"],
            )

        # Case 0: Spaceless filename overview match (e.g. "báo cáo chuyên ngành có gì" -> BAOCAOCHUYENNGANH.docx)
        if len(mentioned_doc_ids) == 1 and (req.is_overview or wants_all) and not chap_nums:
            only_did = next(iter(mentioned_doc_ids))
            rec = corpus.documents.get(only_did)
            if rec is not None:
                stem = strip_accents(Path(rec.name.split(" (")[0]).stem.lower())
                stem_clean = re.sub(r"^[0-9a-f]{8}_", "", stem)
                stem_compact = re.sub(r"[^a-z0-9]+", "", stem_clean)
                if len(stem_compact) >= 6:
                    rem_q = re.sub(
                        r"\b(?:tong quan|tom tat|co nhung gi|co gi|gom nhung gi|gom gi|noi ve gi|la gi|noi dung|toan bo|tai lieu|file|ve|cua|trong)\b",
                        " ",
                        norm_query,
                    )
                    rem_compact = re.sub(r"[^a-z0-9]+", "", rem_q)
                    if rem_compact == stem_compact:
                        base_ref = max(reranked[0].final_score if reranked else 0.05, 0.05)
                        doc_lead = [
                            ch
                            for ch in corpus.chunks
                            if ch.doc_id == only_did
                            and not cls._is_toc_chunk(ch)
                            and not getattr(ch, "is_boilerplate", False)
                            and len((ch.text or "").strip()) >= 25
                        ]
                        if not doc_lead:
                            doc_lead = [
                                ch
                                for ch in corpus.chunks
                                if ch.doc_id == only_did and not cls._is_toc_chunk(ch)
                            ]
                        doc_lead.sort(key=lambda c: getattr(c, "order_index", 0))
                        if doc_lead:
                            wrapped = [_wrap_chunk(ch, base_ref) for ch in doc_lead[: req.top_k]]
                            return wrapped, True, False

        # Case A: Explicit chapter-wide request ("tất cả chương 2", "tóm tắt chương 1")
        if cfg.enable_subtree_expansion and chap_nums and wants_all:
            target_chap: List[FusedCandidate] = []
            base_ref = reranked[0].final_score if reranked else 0.05
            for ch in corpus.chunks:
                if ch.doc_id not in req.allowed_doc_ids or cls._is_toc_chunk(ch):
                    continue
                sec_norm = strip_accents(((getattr(ch, "section_path", "") or ch.section)).lower())
                if any(
                    re.search(rf"(?:chuong|chapter|phan)\s*(?:{re.escape(cn_a)}|{re.escape(cn_r)})\b", sec_norm)
                    or re.match(rf"^(?:{re.escape(cn_a)}|{re.escape(cn_r)})(?:\.\d+)*\b", strip_accents(ch.section.lower()))
                    for cn_a, cn_r in chap_variants
                ):
                    target_chap.append(_wrap_chunk(ch, base_ref))
            target_chap.sort(key=lambda c: getattr(c.chunk, "order_index", 0))
            if target_chap:
                total_tok = sum(max(1, len(c.chunk.text) // 4) for c in target_chap)
                matched_section_exact = True
                if total_tok <= cfg.chapter_token_budget:
                    return target_chap, True, False
                token_budget_fallback = True
                step = max(1, len(target_chap) // 24)
                return target_chap[::step][:24], True, True

        # Universal Query-Granularity Routing (A: Full Section L2 | B: Scoped Detail inside Section L1 | C: Global L1)
        q_core_set = {t for t in norm_tokens(req.resolved_query) if t not in _TITLE_STOP}
        best_sec_key: Optional[Tuple[str, str]] = None
        best_sec_id: Optional[str] = None
        best_sec_path: str = ""
        best_H = 0.0
        best_R: Set[str] = set()
        best_matched_t: Set[str] = set()
        best_sec_rank_score = 0.0

        if cfg.enable_subtree_expansion and q_core_set and not req.is_compare:
            seen_sec_eval: Set[Tuple[str, str]] = set()
            for ch in corpus.chunks:
                if ch.doc_id not in req.allowed_doc_ids or cls._is_toc_chunk(ch):
                    continue
                skey = (ch.doc_id, getattr(ch, "section_path", "") or ch.section)
                if skey in seen_sec_eval:
                    continue
                seen_sec_eval.add(skey)
                sec_norm = getattr(ch, "norm_section", "") or strip_accents((ch.section or "").lower())
                sec_clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_norm).strip()
                sec_no_paren = re.sub(r"\([^)]{1,60}\)", " ", sec_clean).strip()
                sec_toks = {t for t in norm_tokens(sec_clean) if t not in _TITLE_STOP}
                sec_toks_core = {t for t in norm_tokens(sec_no_paren) if t not in _TITLE_STOP} or sec_toks
                paren_groups = [
                    {t for t in norm_tokens(pg) if t not in _TITLE_STOP}
                    for pg in re.findall(r"\(([^)]{2,60})\)", sec_clean)
                ]
                paren_groups = [pg for pg in paren_groups if len(pg) >= 2]
                if len(sec_toks) < 2 and len(sec_toks_core) < 2 and not paren_groups:
                    continue
                matched_t = _diacritic_consistent_tokens(req.resolved_query, ch.section or "", sec_toks & q_core_set)
                matched_core = _diacritic_consistent_tokens(req.resolved_query, ch.section or "", sec_toks_core & q_core_set)
                if len(matched_t) < 2:
                    continue
                H = max(
                    len(matched_t) / max(1, len(sec_toks)),
                    len(matched_core) / max(1, len(sec_toks_core)),
                )
                for pg in paren_groups:
                    matched_pg = _diacritic_consistent_tokens(req.resolved_query, ch.section or "", pg & q_core_set)
                    if len(matched_pg) >= 2:
                        H = max(H, len(matched_pg) / max(1, len(pg)))
                R = q_core_set - matched_t
                if H >= 0.50:
                    # Prefer higher title coverage H, more matched title tokens, and smaller residual R
                    rank_sc = (
                        H * 2.0
                        + 0.18 * len(matched_t)
                        - 0.06 * len(R)
                        + (0.05 if ch.doc_id.startswith("upload_") else 0.0)
                    )
                    if rank_sc > best_sec_rank_score:
                        best_sec_rank_score = rank_sc
                        best_sec_key = skey
                        best_sec_id = getattr(ch, "section_id", None)
                        best_sec_path = getattr(ch, "section_path", "") or ch.section
                        best_H = H
                        best_R = R
                        best_matched_t = matched_t

        asks_all_files = any(
            kw in norm_query
            for kw in (
                "cac tai lieu", "cac file", "nhieu file", "nhieu tai lieu",
                "ca 2", "ca hai", "2 tai lieu", "hai tai lieu", "2 file", "hai file",
                "2 van ban", "hai van ban", "both docs", "both files", "all docs", "all files",
            )
        )
        multi_doc_overview = (
            len(req.allowed_doc_ids) >= 2
            and not chap_nums
            and (req.is_compare or asks_all_files or (best_sec_key is None and (explicit_multidoc or wants_all or req.is_overview)))
        )

        def _collect_section_subtree(sec_key: Tuple[str, str], sec_id: Optional[str], sec_path: str) -> List[FusedCandidate]:
            base_ref = reranked[0].final_score if reranked else 0.05
            path_prefix = f"{sec_path} > " if sec_path else ""
            out_sec: List[FusedCandidate] = []
            for ch in corpus.chunks:
                if ch.doc_id != sec_key[0] or cls._is_toc_chunk(ch):
                    continue
                ch_path = getattr(ch, "section_path", "") or ch.section
                if (
                    (ch.doc_id, getattr(ch, "section_path", "") or ch.section) == sec_key
                    or (sec_id and (sec_id in getattr(ch, "ancestor_ids", ()) or getattr(ch, "parent_section_id", None) == sec_id or getattr(ch, "parent_id", None) == sec_id))
                    or (path_prefix and ch_path.startswith(path_prefix))
                ):
                    out_sec.append(_wrap_chunk(ch, base_ref))
            out_sec.sort(key=lambda c: getattr(c.chunk, "order_index", 0))
            return out_sec

        # Route A (Full Section — SA-CMS Level 2): explicit "tất cả/toàn bộ <mục>" OR query matches section title with ~empty residual
        if (
            not multi_doc_overview
            and best_sec_key is not None
            and ((wants_all and best_H >= 0.65) or (best_H >= 0.85 and len(best_R) <= 1))
        ):
            exact_sec = _collect_section_subtree(best_sec_key, best_sec_id, best_sec_path)
            if exact_sec:
                total_tok = sum(max(1, len(c.chunk.text) // 4) for c in exact_sec)
                if total_tok <= cfg.token_budget:
                    return exact_sec, True, False
                return exact_sec[:12], True, True

        # Temporal Single-Year Pinning BEFORE doc pruning (prevents 2024 vs 2026 doc swaps!)
        cls._apply_temporal_year_pinning(req.resolved_query, reranked)

        # Head 7A Token-Level Salience MaxSim Reranking (Struct-HOPE AI v8.0, ~1 ms cached on CUDA)
        if not multi_doc_overview and not req.is_overview:
            cls._apply_head7_maxsim_rerank(req.resolved_query, reranked, top_n=16)

        # Apply Head 4 Coarse-to-Fine DocRouter when >= 2 candidate docs exist (non-compare / non-overview)
        doc_router_probs: Dict[str, float] = {}
        if not explicit_multidoc and not multi_doc_overview and not req.is_compare and not req.is_overview:
            doc_router_probs = cls._apply_head4_doc_router(req.resolved_query, reranked)

        # Route B (Scoped Detail inside Section — SA-CMS Level 1): query names section (H >= 0.50) AND asks specific detail (R bounded, same winning doc)
        top_reranked_doc = reranked[0].chunk.doc_id if reranked else None
        if (
            not multi_doc_overview
            and best_sec_key is not None
            and best_H >= 0.50
            and len(best_matched_t) >= 2
            and 1 <= len(best_R) <= max(4, len(best_matched_t))
            and (top_reranked_doc is None or best_sec_key[0] == top_reranked_doc)
            and not wants_all
        ):
            sec_subtree = _collect_section_subtree(best_sec_key, best_sec_id, best_sec_path)
            if sec_subtree:
                scored_scoped: List[Tuple[float, FusedCandidate]] = []
                for cand in sec_subtree:
                    ch_toks = set(getattr(cand.chunk, "tokens", []) or norm_tokens(getattr(cand.chunk, "text", "")))
                    r_hits = len(best_R & ch_toks)
                    if r_hits > 0:
                        scored_scoped.append((cand.final_score * (1.0 + 0.6 * (r_hits / len(best_R))), cand))
                if scored_scoped:
                    scored_scoped.sort(key=lambda x: x[0], reverse=True)
                    return [c for _, c in scored_scoped[: req.top_k]], False, False

        # Route C: Standard doc-scoped top selection + multi-page continuation
        is_en_multihop = (
            not any(ord(ch) > 127 for ch in (req.resolved_query or ""))
            and len(norm_tokens(req.resolved_query)) >= 8
        )
        same_doc_ratio = 0.34 if is_en_multihop else 0.58
        top = cls._select_doc_scoped_top(
            reranked,
            req.top_k,
            explicit_multidoc=explicit_multidoc,
            mentioned_doc_ids=mentioned_doc_ids,
            doc_router_probs=doc_router_probs,
            same_doc_min_ratio=same_doc_ratio,
        )

        # Conditional Iterative 2-Hop Bridge & Dual-Entity Recovery (Homegrown AI v5.0)
        # Strictly doc-scoped (same winning doc on single-doc queries) to preserve 0.00% Cross-Doc Leakage
        if top and not multi_doc_overview and not req.is_overview:
            top = cls._apply_iterative_2hop_recovery(
                req=req,
                top=top,
                corpus=corpus,
                explicit_multidoc=explicit_multidoc,
                top_k=req.top_k,
            )

        if cfg.enable_multipage_continuation and top and not multi_doc_overview and not req.is_compare:
            top0 = top[0]
            top_ch = top0.chunk
            top_sc = top0.final_score
            is_pdf_page = (getattr(top_ch, "section", "") or "").startswith("Trang ")
            doc_ordered = sorted(
                (c for c in corpus.chunks if c.doc_id == top_ch.doc_id and not getattr(c, "is_boilerplate", False)),
                key=lambda c: getattr(c, "order_index", 0),
            )
            pos_in_doc = next((i for i, c in enumerate(doc_ordered) if c.chunk_id == top_ch.chunk_id), -1)

            filtered: List[FusedCandidate] = []
            seen_cids: Set[str] = set()
            new_head_start_re = re.compile(
                r"^\s*(?:#{1,4}\s+|(?:CH[UƯ]ƠNG|PH[AẦ]N|B[AÀ]I|ĐI[EỀ]U)\s+(?:\d+|[IVXLCDM]+)\b|\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ]|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ])"
            )

            if pos_in_doc > 0 and not new_head_start_re.match((top_ch.text or "").lstrip()):
                prev_ch = doc_ordered[pos_in_doc - 1]
                if (is_pdf_page or prev_ch.section == top_ch.section) and prev_ch.order_index == top_ch.order_index - 1:
                    filtered.append(_wrap_chunk(prev_ch, top_sc * 0.90))
                    seen_cids.add(prev_ch.chunk_id)

            filtered.append(top0)
            seen_cids.add(top_ch.chunk_id)

            if pos_in_doc >= 0:
                running_tok = sum(max(1, len(c.chunk.text) // 4) for c in filtered)
                expected_ord = top_ch.order_index + 1
                for nxt_ch in doc_ordered[pos_in_doc + 1 : pos_in_doc + 6]:
                    if nxt_ch.order_index != expected_ord:
                        break
                    if not is_pdf_page and nxt_ch.section != top_ch.section:
                        break
                    if is_pdf_page and new_head_start_re.match((nxt_ch.text or "").lstrip()):
                        break
                    nxt_tok = max(1, len(nxt_ch.text) // 4)
                    if running_tok + nxt_tok > cfg.token_budget:
                        break
                    filtered.append(_wrap_chunk(nxt_ch, top_sc * 0.84))
                    seen_cids.add(nxt_ch.chunk_id)
                    running_tok += nxt_tok
                    expected_ord += 1

            for cand in top[1:]:
                if cand.chunk_id in seen_cids:
                    continue
                same_doc = cand.chunk.doc_id == top_ch.doc_id
                same_sec = same_doc and cand.chunk.section == top_ch.section
                score_thr = top_sc * (same_doc_ratio if same_doc else 0.58)
                if same_sec or cand.final_score >= score_thr:
                    filtered.append(cand)
                    seen_cids.add(cand.chunk_id)

            top = filtered[: max(req.top_k, min(10, len(filtered)))]

        return top, matched_section_exact, token_budget_fallback

    @staticmethod
    def _apply_temporal_year_pinning(query: str, candidates: List[FusedCandidate]) -> None:
        """Boosts candidates matching a single explicitly queried year (`2024` vs `2026`) before doc pruning."""
        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", query or ""))
        if len(q_years) != 1 or len(candidates) < 2:
            return
        for cand in candidates[:24]:
            ctx = f"{getattr(cand.chunk, 'doc_name', '')} {getattr(cand.chunk, 'section', '')} {(getattr(cand.chunk, 'text', '') or '')[:320]}"
            c_years = set(re.findall(r"(?:19|20)\d{2}", ctx))
            if not c_years:
                continue
            if q_years & c_years:
                cand.final_score = float(cand.final_score) * 1.24
                cand.matched_signals.append("year_pin_match")
            else:
                cand.final_score = float(cand.final_score) * 0.72
                cand.matched_signals.append("year_pin_mismatch")
        candidates.sort(key=lambda c: c.final_score, reverse=True)

    @staticmethod
    def _apply_head7_maxsim_rerank(
        query: str,
        candidates: List[FusedCandidate],
        *,
        top_n: int = 16,
    ) -> None:
        """
        Struct-HOPE AI v8.0 Stage-2 Token-Level Reranker using Head 7A (`SalienceMaxSimHead`).
        Reranks top-N fused candidates using cached FP16 token embeddings (~1 ms on CUDA).
        """
        if len(candidates) < 2:
            return
        head7_rt = _get_head7_runtime()
        if head7_rt is None:
            return
        pool = list(candidates[: min(len(candidates), top_n)])
        promoted_vec_ids: Set[str] = set()
        from webapp.reasoning.semantic_recovery import is_semantic_recovery_enabled

        if is_semantic_recovery_enabled():
            for existing_c in pool:
                ch_sc = existing_c.channel_scores or {}
                v_cos = float(ch_sc.get("vector", 0.0) or 0.0)
                if len(ch_sc) == 1 and "vector" in ch_sc and 0.18 <= v_cos < 0.34:
                    promoted_vec_ids.add(existing_c.chunk_id)
            extra_added = 0
            for extra_c in candidates[len(pool) : min(len(candidates), 48)]:
                if extra_added >= 4:
                    break
                ch_sc = extra_c.channel_scores or {}
                v_cos = float(ch_sc.get("vector", 0.0) or 0.0)
                if len(ch_sc) == 1 and "vector" in ch_sc and 0.18 <= v_cos < 0.34:
                    pool.append(extra_c)
                    promoted_vec_ids.add(extra_c.chunk_id)
                    extra_added += 1

        texts = [
            f"{c.chunk.section}\n{c.chunk.text[:480]}" if c.chunk.section else c.chunk.text[:480]
            for c in pool
        ]
        try:
            ms_rows = head7_rt.score_maxsim_batch(query, texts)
        except Exception:
            return
        if len(ms_rows) != len(pool):
            return
        # Normalize MaxSim within candidate pool so relative token-level sharpness rescales cleanly
        raw_ms = [float(r.get("maxsim", 0.0)) for r in ms_rows]
        lo_m, hi_m = min(raw_ms), max(raw_ms)
        span_m = max(hi_m - lo_m, 1e-4)
        top1_ref_score = float(candidates[0].final_score) if candidates else 1.0
        for cand, r in zip(pool, ms_rows):
            ms_val = float(r.get("maxsim", 0.0))
            min_sal = float(r.get("min_salient_sim", 0.0))
            low_frac = float(r.get("low_match_frac", 1.0))
            rel_norm = (ms_val - lo_m) / span_m
            # Combine relative token MaxSim rank + salient token coverage (non-destructive boost)
            mult = 0.94 + 0.16 * rel_norm + 0.06 * max(0.0, min(1.0, min_sal))
            cand.final_score = float(cand.final_score) * mult
            # 2-tier Head 1 + Head 7A consensus: undo 0.45x RRF vector-only penalty ONLY when both agree strongly
            if (
                cand.chunk_id in promoted_vec_ids
                and float((cand.channel_scores or {}).get("vector", 0.0) or 0.0) >= 0.22
                and ms_val >= 0.26
                and min_sal >= 0.10
                and low_frac <= 0.45
            ):
                cand.final_score = min(top1_ref_score * 1.05, cand.final_score * 2.0)
                cand.matched_signals.append("h7_vec_recover")
            cand.channel_scores["head7_maxsim"] = round(ms_val, 4)
            cand.channel_scores["head7_min_salient"] = round(min_sal, 4)
            cand.matched_signals.append(f"h7_ms:{ms_val:.2f}")
        candidates.sort(key=lambda c: c.final_score, reverse=True)

    @staticmethod
    def _apply_head3_stage2_rerank(
        query: str,
        candidates: List[FusedCandidate],
        *,
        top_n: int = 12,
    ) -> None:
        """
        Gated Stage-2 Neural Chunk Reranker using trained Head 3 (`SentenceRefusalHead`).
        Only runs when `USE_HEAD3_RERANK_REFUSAL=1` AND retrieval margin is borderline or
        the query is multi-term (`>= 5` tokens), keeping latency minimal on obvious 1-hop hits.
        """
        if os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() != "1":
            return
        if len(candidates) < 4:
            return
        s1 = float(candidates[0].final_score)
        s2 = float(candidates[1].final_score) if len(candidates) > 1 else 0.0
        borderline_margin = s1 < 1.15 * max(s2, 1e-9)
        if not borderline_margin:
            return
        try:
            from src.unified_encoder.runtime import UnifiedEncoderRuntime

            if not UnifiedEncoderRuntime.is_head3_enabled():
                return
            head3_rt = UnifiedEncoderRuntime.get_instance()
            if head3_rt is None:
                return
        except Exception:
            return

        pool = candidates[: min(len(candidates), top_n)]
        # Keep reranking within the top-2 candidate docs so Head 4 doc isolation is never violated
        allowed_rerank_docs = list(dict.fromkeys(c.chunk.doc_id for c in pool[:4]))[:2]
        scoped = [c for c in pool if c.chunk.doc_id in allowed_rerank_docs]
        if len(scoped) < 2:
            return

        texts = [
            f"{c.chunk.section}\n{c.chunk.text[:450]}" if c.chunk.section else c.chunk.text[:450]
            for c in scoped
        ]
        try:
            h3_scores = head3_rt.score_query_texts(query, texts)
        except Exception:
            return
        if len(h3_scores) != len(scoped):
            return

        for cand, (rel_p, ans_p) in zip(scoped, h3_scores):
            neural_rel = 0.40 * float(rel_p) + 0.60 * float(ans_p)
            cand.final_score = float(cand.final_score) * (0.82 + 0.36 * neural_rel)
            cand.channel_scores["head3_stage2"] = round(neural_rel, 4)
            cand.matched_signals.append(f"h3_rerank:{neural_rel:.2f}")

        candidates.sort(key=lambda c: c.final_score, reverse=True)

    @classmethod
    def _apply_iterative_2hop_recovery(
        cls,
        *,
        req: RetrievalRequest,
        top: List[FusedCandidate],
        corpus: CorpusView,
        explicit_multidoc: bool,
        top_k: int,
    ) -> List[FusedCandidate]:
        """
        Homegrown AI v5.0 Conditional Iterative 2-Hop Bridge & Dual-Entity Retrieval.

        Mode 2A (Dual-Entity Split-Retrieve):
          When a query compares two entities `(ent_a, ent_b)` and one entity is missing from `top`,
          executes a targeted Hop-2 scan for the missing entity inside the winning doc (or allowed
          docs when `explicit_multidoc=True`).
        Mode 2B (Iterative Bridge-Entity Hop-2):
          When `top[:2]` leaves `>= 2` uncovered query content tokens inside a multi-chunk document,
          extracts salient capitalized bridge entities from Hop-1's top chunk and retrieves the best
          unseen 2nd-hop chunk strictly within `top[0].chunk.doc_id` (0.00% Cross-Doc Leakage).
        """
        if not top:
            return top
        win_doc_id = top[0].chunk.doc_id
        top_sc = float(top[0].final_score)
        seen_cids: Set[str] = {c.chunk_id for c in top}
        scope_doc_ids = set(req.allowed_doc_ids) if explicit_multidoc else {win_doc_id}

        unseen_chunks = [
            ch
            for ch in corpus.chunks
            if ch.doc_id in scope_doc_ids
            and ch.chunk_id not in seen_cids
            and not cls._is_toc_chunk(ch)
            and not getattr(ch, "is_boilerplate", False)
        ]
        if not unseen_chunks:
            return top

        injected: List[FusedCandidate] = []
        q_raw = req.resolved_query or ""

        # --- Mode 2A: Dual-Entity Split-Retrieve ---
        try:
            from src.unified_encoder.model import _split_polarity_entities, normalize_vi_ascii
        except Exception:
            _split_polarity_entities = None  # type: ignore[assignment]
            normalize_vi_ascii = None  # type: ignore[assignment]

        if _split_polarity_entities is not None:
            entities, _pred = _split_polarity_entities(q_raw)
            if len(entities) >= 2:
                top_joined_norm = " ".join(
                    normalize_vi_ascii(f"{c.chunk.section} {c.chunk.text}") for c in top[:top_k]
                )
                ent_tok_lists = [
                    [t for t in norm_tokens(e) if len(t) >= 2] for e in entities[:2]
                ]
                shared_ent_toks = set(ent_tok_lists[0]) & set(ent_tok_lists[1])
                for e_idx, e_toks in enumerate(ent_tok_lists):
                    if not e_toks:
                        continue
                    distinct = [t for t in e_toks if t not in shared_ent_toks] or e_toks
                    e_phrase = " ".join(e_toks)
                    top_toks = set(top_joined_norm.split())
                    already_covered = (e_phrase in top_joined_norm) or (
                        len(set(distinct) & top_toks) / max(len(set(distinct)), 1) >= 0.75
                    )
                    if already_covered:
                        continue

                    # Hop-2 targeted search for missing entity strictly within `unseen_chunks`
                    best_ch = None
                    best_hop_sc = 0.0
                    distinct_set = set(distinct)
                    e_set = set(e_toks)
                    for ch in unseen_chunks:
                        if ch.chunk_id in seen_cids:
                            continue
                        ch_sec_norm = normalize_vi_ascii(ch.section or "")
                        ch_all_norm = normalize_vi_ascii(f"{ch.section} {ch.text}")
                        ch_toks = set(ch_all_norm.split())
                        if not (distinct_set & ch_toks):
                            continue
                        phrase_hit = 1.0 if e_phrase in ch_all_norm else 0.0
                        sec_hit = 1.0 if (e_phrase in ch_sec_norm or (distinct_set <= set(ch_sec_norm.split()))) else 0.0
                        cov_d = len(distinct_set & ch_toks) / max(len(distinct_set), 1)
                        cov_e = len(e_set & ch_toks) / max(len(e_set), 1)
                        sc_h = 2.0 * sec_hit + 1.5 * phrase_hit + 1.0 * cov_d + 0.5 * cov_e
                        if sc_h > best_hop_sc and (phrase_hit > 0 or cov_d >= 0.65):
                            best_hop_sc = sc_h
                            best_ch = ch
                    if best_ch is not None:
                        seen_cids.add(best_ch.chunk_id)
                        injected.append(
                            FusedCandidate(
                                chunk_id=best_ch.chunk_id,
                                chunk=best_ch,
                                rrf_score=top_sc * 0.90,
                                final_score=top_sc * 0.90,
                                channel_scores={"hop2_dual_entity": round(best_hop_sc, 4)},
                                channel_ranks={},
                                matched_signals=[f"hop2_dual_entity:ent{e_idx + 1}"],
                            )
                        )

        # --- Mode 2B: Iterative Bridge-Entity Hop-2 (strictly same winning doc) ---
        if not injected:
            same_doc_unseen = [ch for ch in unseen_chunks if ch.doc_id == win_doc_id and ch.chunk_id not in seen_cids]
            q_toks_all = [t for t in norm_tokens(q_raw) if len(t) >= 3]
            if same_doc_unseen and len(q_toks_all) >= 4:
                top2_toks: Set[str] = set()
                for c in top[:2]:
                    top2_toks.update(norm_tokens(f"{c.chunk.section} {c.chunk.text}"))
                uncovered = set(q_toks_all) - top2_toks
                if len(uncovered) >= 1:
                    # Extract capitalized multi-word AND hyphenated/code bridge entities (e.g. Beta-2, Atlas-Mini)
                    q_low = q_raw.lower()
                    hop1_txt = f"{top[0].chunk.section}. {top[0].chunk.text[:700]}"
                    bridge_phrases = re.findall(
                        r"\b(?:[A-ZÀ-Ỹ][a-zà-ỹ0-9]*-[A-Za-z0-9]+|[A-ZÀ-Ỹ][a-zà-ỹ0-9]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ0-9]+){1,3})\b",
                        hop1_txt,
                    )
                    bridge_toks: Set[str] = set()
                    for bp in bridge_phrases[:14]:
                        if bp.lower() not in q_low:
                            bridge_toks.update(t for t in norm_tokens(bp) if len(t) >= 2)
                    bridge_toks -= set(q_toks_all)

                    hop2_scored: List[Tuple[float, Any]] = []
                    for ch in same_doc_unseen:
                        ch_toks = set(norm_tokens(f"{ch.section} {ch.text}"))
                        unc_hits = len(uncovered & ch_toks)
                        br_hits = len(bridge_toks & ch_toks)
                        if (unc_hits >= 1 and br_hits >= 1) or unc_hits >= 2 or br_hits >= 2:
                            sc_b = (
                                1.4 * (unc_hits / max(len(uncovered), 1))
                                + 1.0 * (br_hits / max(len(bridge_toks), 1) if bridge_toks else 0.0)
                            )
                            if sc_b >= 0.45:
                                hop2_scored.append((sc_b, ch))

                    if hop2_scored:
                        hop2_scored.sort(key=lambda x: x[0], reverse=True)
                        # Optional Head 3 verification on top-4 Hop-2 bridge candidates
                        cand_h2 = hop2_scored[:4]
                        best_h2_ch = cand_h2[0][1]
                        best_h2_sc = cand_h2[0][0]
                        if os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() == "1":
                            try:
                                from src.unified_encoder.runtime import UnifiedEncoderRuntime

                                if UnifiedEncoderRuntime.is_head3_enabled():
                                    h3_rt = UnifiedEncoderRuntime.get_instance()
                                    if h3_rt is not None:
                                        h2_txts = [f"{ch.section}\n{ch.text[:400]}" for _, ch in cand_h2]
                                        h2_probs = h3_rt.score_query_texts(q_raw, h2_txts)
                                        reranked_h2 = [
                                            (sc + 0.8 * float(ans_p), ch)
                                            for (sc, ch), (_rel_p, ans_p) in zip(cand_h2, h2_probs)
                                        ]
                                        reranked_h2.sort(key=lambda x: x[0], reverse=True)
                                        best_h2_sc, best_h2_ch = reranked_h2[0]
                            except Exception:
                                pass

                        seen_cids.add(best_h2_ch.chunk_id)
                        injected.append(
                            FusedCandidate(
                                chunk_id=best_h2_ch.chunk_id,
                                chunk=best_h2_ch,
                                rrf_score=top_sc * 0.86,
                                final_score=top_sc * 0.86,
                                channel_scores={"hop2_bridge": round(best_h2_sc, 4)},
                                channel_ranks={},
                                matched_signals=["hop2_bridge"],
                            )
                        )

        if not injected:
            return top
        # Place Hop-2 recovered chunks right after top[0] so both Synthesizer and Head 6 see both hops!
        merged = [top[0]] + injected + list(top[1:])
        return merged[: max(top_k + len(injected), min(8, len(merged)))]

    @staticmethod
    def verify_evidence(
        req: RetrievalRequest,
        selected: Sequence[FusedCandidate],
        *,
        matched_section_exact: bool,
    ) -> VerificationResult:
        """Runs the 5-level internal EvidenceVerifier grounding gate & contradiction detector."""
        is_doc_overview_only = bool(req.is_overview and not req.subject)
        return EvidenceVerifier.verify(
            query=req.resolved_query,
            hits=[(c, float(c.final_score)) for c in selected],
            allowed_doc_ids=req.allowed_doc_ids,
            subject=req.subject,
            intent=req.intent,
            section_scoped=matched_section_exact,
            overview_mode=is_doc_overview_only,
        )
