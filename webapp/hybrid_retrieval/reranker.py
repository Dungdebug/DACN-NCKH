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
        sec_l = strip_accents(((getattr(ch, "section_path", "") or getattr(ch, "section", ""))).lower())
        txt = getattr(ch, "text", "") or ""
        if "muc luc" in sec_l or txt.count("....") >= 2 or getattr(ch, "is_boilerplate", False):
            return True
        toc_line_hits = len(re.findall(r"(?:^|\s)\d+(?:\.\d+)+\.?[^\n]{4,80}\d{1,3}(?=\s|$)", txt))
        if toc_line_hits >= 3 and len(txt) < 1800:
            return True
        if re.search(r"[A-ZÀ-Ỹ]{3,}\d{1,3}$", (getattr(ch, "section", "") or "").strip()):
            return True
        return False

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
                for kw in ("tat ca", "toan bo", "cac tai lieu", "cac file", "nhieu file", "tong hop", "so sanh", "compare", "all docs", "all files")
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
            kw in norm_query for kw in ("cac tai lieu", "cac file", "nhieu file", "all docs", "all files")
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
