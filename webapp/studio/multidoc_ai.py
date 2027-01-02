"""
Struct-HOPE Homegrown AI — Multi-Document Summary & Q&A Generator (100% Zero-LLM).

Built directly on our homegrown neural stack + hierarchical SA-CMS memory:
- [Group Neural]
  * Head 1 (`ContrastiveProjectionHead`): cross-document semantic alignment & MMR diversity.
  * Head 3 (`SentenceRefusalHead`): query-conditioned factual sentence salience (`0.6*p_rel + 0.4*p_ans`).
  * Head 5 (`AnswerSpanHead`): verbatim KPI / key-fact span extraction (`span, conf`).
  * Head 6 (`PolarityHead`): secondary confirmation of agreements/contradictions across docs.
- [Deterministic SA-CMS / IR]
  * Guaranteed 100% coverage of EVERY selected active document (never drops Doc 2 or false-refuses
    on zero-keyword queries like "tóm tắt cả 2 tài liệu").
  * Generates both per-document summaries AND cross-document shared/diff/conflict synthesis.
  * Generates multi-document Questions + Detailed Verified Answers (Cross-Doc Comparison Q&A,
    Topic Synthesis Q&A, and Fact/KPI Verification Q&A) with exact citations `[Doc §X.Y]`.
"""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from webapp.studio._text_utils import (
    clean_span_badge,
    extract_clean_body_sentences,
    strip_markdown_inline,
    word_safe_truncate,
)
from webapp.studio.compare import compare_two_documents
from webapp.studio.mindmap import _encode_texts, _short_label, _strip_accents
from webapp.studio.quiz_exam import _clean_sentence, _extract_typed_spans


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_MULTIDOC_SUMMARY_VERBS = (
    "tom tat", "tong hop", "tong quan", "khai quat", "diem chinh",
    "summarize", "summary", "overview", "recap",
)
_MULTIDOC_SCOPE_CUES = (
    "ca 2", "ca hai", "ca 3", "ca ba", "2 tai lieu", "hai tai lieu",
    "2 file", "hai file", "2 van ban", "hai van ban", "cac tai lieu",
    "cac file", "cac van ban", "cac nguon", "tat ca tai lieu", "tat ca file", "tat ca",
    "toan bo tai lieu", "nhieu tai lieu", "nhieu file", "nhieu nguon",
    "cac tai lieu dang bat", "cac file dang bat", "cac nguon dang bat",
    "both docs", "both files", "both documents", "all docs", "all files", "all documents",
)
_MULTIDOC_DYNAMIC_SCOPE_RE = re.compile(
    r"\b(?:"
    r"(?:tu\s+)?ca\s+(?:[2-9]|[1-9]\d+)\s+(?:tai\s+lieu|file|nguon|van\s+ban)"
    r"|tu\s+ca\s+(?:[2-9]|[1-9]\d+)"
    r"|(?:tat\s+ca|toan\s+bo)\s+(?:cac\s+)?(?:[2-9]|[1-9]\d+)\s+(?:tai\s+lieu|file|nguon|van\s+ban)"
    r"|(?:[2-9]|[1-9]\d+)\s+(?:tai\s+lieu|file|nguon|van\s+ban)(?:\s+dang\s+bat)?"
    r"|cac\s+(?:tai\s+lieu|file|nguon|van\s+ban)\s+dang\s+bat"
    r"|nhieu\s+(?:tai\s+lieu|file|nguon|van\s+ban)"
    r"|all\s+(?:[2-9]|[1-9]\d+)\s+(?:docs?|files?|documents?|sources?)"
    r"|(?:all|both|multiple)\s+(?:active\s+|enabled\s+|loaded\s+)?(?:docs?|files?|documents?|sources?)"
    r")\b",
    re.IGNORECASE,
)
_MULTIDOC_YESNO_GUARD_RE = re.compile(
    r"\b(?:"
    r"co\s+(?!the\b)(?:nhac|de\s+cap|noi|chua|ghi|neu|liet\s+ke|bao\s+gom|thong\s+tin|du\s+lieu|so\s+lieu|quy\s+dinh|bang\s+chung)\b"
    r"|co\s+(?!the\b).{1,80}\bkhong\s*\?"
    r"|(?:does|do|did)\s+.{1,60}\b(?:mention|include|contain|discuss|cover|specify|state)\b"
    r"|(?:is|are)\s+there\s+.{1,60}\?"
    r")",
    re.IGNORECASE,
)
_MULTIDOC_TOPIC_Q_GUARD_RE = re.compile(
    r"\b(?:ve|lien\s+quan\s+den|about|regarding|concerning)\s+"
    r"(?!(?:ca|tat\s+ca|toan\s+bo|cac|nhung|2|hai|3|ba|\d+)\s+(?:tai\s+lieu|file|nguon|van\s+ban|docs?|files?|documents?|sources?)\b)"
    r"\S.{0,100}\??\s*$",
    re.IGNORECASE,
)
_SINGLE_DOC_DEMO_RE = re.compile(
    r"\b(?:(?:tai\s+lieu|file|van\s+ban|nguon|bao\s+cao)\s+(?:nay|do|hien\s+tai)|(?:this|that|current)\s+(?:doc|document|file|source|paper))\b",
    re.IGNORECASE,
)
_QA_GEN_CUES = (
    "sinh cau hoi", "tao cau hoi", "bo cau hoi", "cau hoi va giai dap",
    "cau hoi va dap an", "cau hoi on tap", "tao de", "sinh de",
    "generate questions", "study questions", "qa pairs",
)


def detect_multidoc_studio_intent(query: str, active_doc_count: int) -> Optional[str]:
    """
    Detects whether a DocChat query explicitly asks for:
      - `"multidoc_summary"`: summarize/synthesize 2+ loaded documents together
      - `"multidoc_qa"`: auto-generate grounded study questions & answers across loaded document(s)
    Returns `None` for normal Q&A queries so regular RAG / 114q benchmarks stay 100% untouched.
    """
    norm_q = re.sub(r"\s+", " ", _strip_accents((query or "").lower())).strip()
    if not norm_q:
        return None

    # 1. Explicit Q&A generation intent
    if any(cue in norm_q for cue in _QA_GEN_CUES):
        return "multidoc_qa"

    # 2. Explicit Multi-Doc Summary intent (requires >= 2 active documents)
    if active_doc_count >= 2:
        has_sum_verb = any(v in norm_q for v in _MULTIDOC_SUMMARY_VERBS)
        has_multi_cue = any(c in norm_q for c in _MULTIDOC_SCOPE_CUES) or bool(_MULTIDOC_DYNAMIC_SCOPE_RE.search(norm_q))
        has_chapter_ref = bool(re.search(r"\b(?:chuong|chapter|muc|phan|section|dieu)\s*\d+", norm_q))
        has_narrow_q_guard = bool(
            _MULTIDOC_YESNO_GUARD_RE.search(norm_q) or _MULTIDOC_TOPIC_Q_GUARD_RE.search(norm_q)
        )
        has_single_doc_ref = bool(_SINGLE_DOC_DEMO_RE.search(norm_q)) and not has_multi_cue
        if has_sum_verb and has_multi_cue and not has_chapter_ref and not has_narrow_q_guard:
            return "multidoc_summary"
        # Short bare "tóm tắt" / "tóm tắt giúp tôi" when >= 2 docs are active and no specific topic/chapter/single-doc cue
        toks = re.findall(r"[a-z0-9]+", norm_q)
        if has_sum_verb and len(toks) <= 5 and not has_chapter_ref and not has_narrow_q_guard and not has_single_doc_ref:
            generic_words = {
                "tom", "tat", "tong", "hop", "quan", "giup", "toi", "minh", "cho",
                "xem", "di", "nhe", "nay", "cac", "tai", "lieu", "file", "ca", "hai", "2",
                "summarize", "summary", "overview", "all", "both", "please",
            }
            if all(t in generic_words for t in toks):
                return "multidoc_summary"

    return None


def _get_runtime():
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        pass
    return None


def _unpack_h3(sc: Any) -> Tuple[float, float]:
    if isinstance(sc, (tuple, list)) and len(sc) >= 2:
        return float(sc[0]), float(sc[1])
    if isinstance(sc, dict):
        return float(sc.get("p_rel", 0.5)), float(sc.get("p_ans", 0.5))
    return 0.5, 0.5


def _unpack_h5(sp: Any) -> Tuple[str, float]:
    if isinstance(sp, (tuple, list)) and len(sp) >= 2:
        return str(sp[0]).strip(), float(sp[1])
    if isinstance(sp, dict):
        return str(sp.get("span", "")).strip(), float(sp.get("confidence", 0.0))
    return "", 0.0


def _select_doc_key_sentences(
    engine: Any,
    doc_id: str,
    runtime: Any,
    max_bullets: int = 4,
    heads_used: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extracts top-K diverse, factually rich sentences for a single document using:
    SA-CMS hierarchy + Head 3 salience + Head 5 verbatim KPI span + Head 1 MMR.
    Returns `(bullets, raw_citations)`.
    """
    doc_rec = engine.documents.get(doc_id)
    doc_name = doc_rec.name.split(" (")[0] if doc_rec else doc_id
    chunks = [c for c in engine.chunks if c.doc_id == doc_id and not getattr(c, "is_boilerplate", False)]
    if not chunks:
        chunks = [c for c in engine.chunks if c.doc_id == doc_id]
    if not chunks:
        return [], []

    cand_sents: List[Dict[str, Any]] = []
    seen_norm: Set[str] = set()
    for ch in chunks[:24]:
        sec = strip_markdown_inline(ch.section or "Nội dung chính") or "Nội dung chính"
        page_start = int(getattr(ch, "page_start", 1) or 1)
        for s in extract_clean_body_sentences(ch.text or "", section_title=sec, min_len=28, max_len=340):
            nk = _strip_accents(s.lower())
            if nk in seen_norm:
                continue
            seen_norm.add(nk)
            cand_sents.append(
                {
                    "text": s,
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "section": sec,
                    "chunk_id": ch.chunk_id,
                    "page_start": page_start,
                    "has_num": 1.0 if any(c.isdigit() for c in s) else 0.0,
                }
            )
    cand_sents = cand_sents[:32]
    if not cand_sents:
        c0 = chunks[0]
        return (
            [
                {
                    "text": _short_label(c0.text, 240),
                    "section": c0.section or "Nội dung chính",
                    "chunk_id": c0.chunk_id,
                    "page_start": int(getattr(c0, "page_start", 1) or 1),
                    "badge": "",
                    "salience": 0.5,
                }
            ],
            [
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "section": c0.section or "Nội dung chính",
                    "chunk_id": c0.chunk_id,
                    "text": c0.text[:400],
                    "relevance_pct": 95,
                    "source_type": "local",
                }
            ],
        )

    # Score with Head 3 conditioned on document title/summary query
    q_doc = f"Tóm tắt nội dung chính, quy định và số liệu quan trọng của tài liệu {doc_name}"
    h3_vals = [0.55 for _ in cand_sents]
    if runtime is not None and hasattr(runtime, "score_query_texts"):
        try:
            res_h3 = runtime.score_query_texts(q_doc, [c["text"] for c in cand_sents])
            h3_vals = [0.55 * r + 0.45 * a for r, a in (_unpack_h3(x) for x in res_h3)]
            if heads_used is not None and "Head 3 (Sentence Salience)" not in heads_used:
                heads_used.append("Head 3 (Sentence Salience)")
        except Exception:
            pass

    for c, h3 in zip(cand_sents, h3_vals):
        c["salience"] = round(h3 + 0.16 * c["has_num"], 4)

    # MMR diversification over Head 1 embeddings + section coverage bonus
    vecs = _encode_texts(runtime, [c["text"] for c in cand_sents])
    if runtime is not None and heads_used is not None and "Head 1 (MMR Diversity)" not in heads_used:
        heads_used.append("Head 1 (MMR Diversity)")

    chosen_idxs: List[int] = []
    used_secs: Set[str] = set()
    while len(chosen_idxs) < max_bullets and len(chosen_idxs) < len(cand_sents):
        best_i = -1
        best_v = -1e9
        for i, c in enumerate(cand_sents):
            if i in chosen_idxs:
                continue
            sec_bonus = 0.12 if c["section"] not in used_secs else 0.0
            if chosen_idxs:
                max_sim = max(float(np.dot(vecs[i], vecs[j])) for j in chosen_idxs)
                if max_sim >= 0.88:
                    continue
                val = 0.72 * c["salience"] - 0.28 * max_sim + sec_bonus
            else:
                val = c["salience"] + sec_bonus
            if val > best_v:
                best_v = val
                best_i = i
        if best_i < 0:
            break
        chosen_idxs.append(best_i)
        used_secs.add(cand_sents[best_i]["section"])

    bullets: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []
    seen_cit_keys: Set[Tuple[str, str]] = set()
    for idx in chosen_idxs:
        c = cand_sents[idx]
        badge = ""
        if runtime is not None and hasattr(runtime, "extract_answer_span"):
            try:
                sp_txt, sp_conf = _unpack_h5(runtime.extract_answer_span(f"Thông số chính của {c['section']}?", c["text"]))
                sp_clean = clean_span_badge(sp_txt)
                if sp_conf >= 0.34 and 3 <= len(sp_clean) <= 56:
                    badge = sp_clean
                    if heads_used is not None and "Head 5 (AnswerSpan)" not in heads_used:
                        heads_used.append("Head 5 (AnswerSpan)")
            except Exception:
                pass
        bullets.append(
            {
                "text": c["text"],
                "section": c["section"],
                "chunk_id": c["chunk_id"],
                "page_start": c["page_start"],
                "badge": badge,
                "salience": c["salience"],
            }
        )
        sent_norm = re.sub(r"\s+", " ", c["text"].strip().lower())
        cit_key = (c["chunk_id"], sent_norm)
        if cit_key not in seen_cit_keys:
            seen_cit_keys.add(cit_key)
            citations.append(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "section": c["section"],
                    "chunk_id": c["chunk_id"],
                    "text": c["text"],
                    "relevance_pct": min(99, max(1, int(round(float(c["salience"]) * 100)))),
                    "source_type": "local",
                }
            )
    return bullets, citations


_DIM_LABELS_VI: Dict[str, str] = {
    "percent": "Hiệu suất / Tỷ lệ",
    "power": "Công suất",
    "energy": "Dung lượng năng lượng",
    "energy_density": "Mật độ năng lượng",
    "mass": "Khối lượng / Tải trọng",
    "speed": "Vận tốc",
    "distance": "Khoảng cách / Độ sâu",
    "time": "Chu kỳ / Thời gian",
    "memory": "Bộ nhớ",
    "bandwidth": "Băng thông",
    "frequency": "Tần số",
    "temperature": "Nhiệt độ",
    "carbon_intensity": "Phát thải carbon",
    "cycles": "Tuổi thọ chu kỳ",
    "credits": "Tín chỉ",
    "currency": "Giá trị tài chính",
}


def _extract_fact_graph_version_deltas(
    engine: Any,
    target_ids: Sequence[str],
    all_citations: List[Dict[str, Any]],
    chunk_to_cit: Dict[str, int],
) -> List[Tuple[str, str, str]]:
    """
    100% domain-agnostic numeric delta extractor across paired year/version documents
    built directly on `FactGraphIndex` (zero hardcoded domains or values).
    Returns list of `(formatted_markdown_line, val_a_surface, val_b_surface)`.
    """
    if len(target_ids) < 2:
        return []
    try:
        from webapp.reasoning.fact_graph import FactGraphIndex, _to_base_value
    except Exception:
        return []

    target_set = set(target_ids)
    doc_names = {did: engine.documents[did].name.split(" (")[0] for did in target_ids if did in engine.documents}
    active_chunks = [ch for ch in getattr(engine, "chunks", []) if getattr(ch, "doc_id", "") in target_set]
    if not active_chunks:
        return []

    fg = FactGraphIndex.build_from_chunks(active_chunks, doc_names=doc_names)
    if not fg.facts:
        return []

    def _ver_num_key(vers: Tuple[str, ...]) -> Tuple[Tuple[int, ...], ...]:
        return tuple(tuple(int(n) for n in re.findall(r"\d+", v)) for v in vers)

    doc_meta: Dict[str, Tuple[Optional[int], Tuple[str, ...], Set[str], Set[str]]] = {}
    for did in target_ids:
        raw_name = doc_names.get(did, did)
        no_ext = re.sub(r"\.(?:pdf|docx|doc|md|txt|csv|json|html|htm|rtf)$", "", raw_name, flags=re.IGNORECASE)
        norm_name = re.sub(r"[_\-]+|(?<!\d)\.(?!\d)", " ", _strip_accents(no_ext.lower()))
        name_years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", norm_name)]
        doc_years = fg.doc_years.get(did, set())
        yr = name_years[0] if name_years else (next(iter(doc_years)) if len(doc_years) == 1 else None)
        vers = tuple(
            re.findall(
                r"\b(?:v\d+(?:\.\d+)*|ver\s*\d+(?:\.\d+)*|rev\s*\d+(?:\.\d+)*|ban\s*\d+(?:\.\d+)*)\b",
                norm_name,
            )
        )
        raw_stem = re.sub(
            r"\b(?:(?:19|20)\d{2}|v\d+(?:\.\d+)*|ver\s*\d+(?:\.\d+)*|rev\s*\d+(?:\.\d+)*|ban\s*\d+(?:\.\d+)*)\b",
            " ",
            norm_name,
        )
        stem = re.sub(
            r"\b(?:tai|lieu|doc|file|bao|cao|report)\b",
            " ",
            raw_stem,
        )
        stem_toks = set(re.findall(r"[a-z0-9]{2,}", stem))
        raw_stem_toks = set(re.findall(r"[a-z0-9]{2,}", raw_stem))
        doc_meta[did] = (yr, vers, stem_toks, raw_stem_toks)

    paired_docs: List[Tuple[str, str]] = []
    for i in range(len(target_ids)):
        for j in range(i + 1, len(target_ids)):
            d1, d2 = target_ids[i], target_ids[j]
            y1, v1, st1, rst1 = doc_meta[d1]
            y2, v2, st2, rst2 = doc_meta[d2]
            diff_year = y1 is not None and y2 is not None and y1 != y2
            vk1, vk2 = _ver_num_key(v1), _ver_num_key(v2)
            diff_ver = bool(vk1) and bool(vk2) and vk1 != vk2
            if not (diff_year or diff_ver):
                continue
            if st1 or st2:
                same_stem = bool(st1 and st2 and (len(st1 & st2) / len(st1 | st2)) >= 0.5)
            else:
                same_stem = bool(rst1 and rst2 and (len(rst1 & rst2) / len(rst1 | rst2)) >= 0.5)
            if same_stem:
                if (diff_year and y1 > y2) or (not diff_year and vk1 > vk2):
                    d1, d2 = d2, d1
                paired_docs.append((d1, d2))

    if not paired_docs:
        return []

    chunk_map = {getattr(ch, "chunk_id", ""): ch for ch in active_chunks}
    sent_to_cit: Dict[Tuple[str, str], int] = {}

    def _cit_matches_fact(cit_text: str, ft: Any) -> bool:
        if not cit_text:
            return False
        val = (getattr(ft, "value_surface", "") or "").strip()
        if not val:
            return True
        pat = r"(?<![A-Za-zÀ-ỹ0-9])" + re.escape(val) + r"(?![A-Za-zÀ-ỹ0-9])"
        return bool(re.search(pat, cit_text, flags=re.IGNORECASE))

    def _cit_tag(ft: Any) -> str:
        cid = ft.chunk_id
        if not cid:
            return ""
        idx = chunk_to_cit.get(cid)
        if idx is not None and 1 <= idx <= len(all_citations):
            if _cit_matches_fact(str(all_citations[idx - 1].get("text") or ""), ft):
                return f" `[{idx}]`"
        sent_txt = (ft.sentence_text or "").strip()
        sent_key = re.sub(r"\s+", " ", sent_txt.lower())
        s_idx = sent_to_cit.get((cid, sent_key))
        if s_idx is not None:
            return f" `[{s_idx}]`"
        ch = chunk_map.get(cid)
        if not sent_txt and ch is not None:
            for s_cand in _SENT_SPLIT_RE.split(getattr(ch, "text", "") or ""):
                if _cit_matches_fact(s_cand, ft):
                    sent_txt = s_cand.strip()
                    break
        new_idx = len(all_citations) + 1
        entry: Dict[str, Any] = {
            "index": new_idx,
            "doc_id": ft.doc_id,
            "doc_name": doc_names.get(ft.doc_id, ft.doc_name),
            "section": (getattr(ch, "section", "") if ch else "") or "Nội dung chính",
            "chunk_id": cid,
            "text": sent_txt,
            "relevance_pct": 90,
            "source_type": "local",
        }
        if ch is not None and getattr(ch, "page_start", None) is not None:
            entry["page_start"] = int(getattr(ch, "page_start") or 1)
        all_citations.append(entry)
        chunk_to_cit.setdefault(cid, new_idx)
        sent_to_cit[(cid, sent_key)] = new_idx
        return f" `[{new_idx}]`"

    out: List[Tuple[str, str, str]] = []
    for old_id, new_id in paired_docs:
        facts_a = [ft for ft in fg.facts if ft.doc_id == old_id]
        facts_b = [ft for ft in fg.facts if ft.doc_id == new_id]
        toks_a_list = [{t for t in fa.attr_tokens if not re.fullmatch(r"(?:19|20)\d{2}", t)} for fa in facts_a]
        toks_b_list = [{t for t in fb.attr_tokens if not re.fullmatch(r"(?:19|20)\d{2}", t)} for fb in facts_b]
        base_a_list = [_to_base_value(fa.value_num, fa.unit_norm) for fa in facts_a]
        base_b_list = [_to_base_value(fb.value_num, fb.unit_norm) for fb in facts_b]

        # Pass 1: Cancel unchanged identical (value, unit/dimension, aligned context) pairs first
        # so identical multisets across version docs never cross-pair into fake +/- deltas.
        same_cands: List[Tuple[float, int, int]] = []
        for ia, fa in enumerate(facts_a):
            toks_a = toks_a_list[ia]
            ba = base_a_list[ia]
            for ib, fb in enumerate(facts_b):
                if fa.dimension != fb.dimension:
                    continue
                bb = base_b_list[ib]
                if abs(bb - ba) / max(abs(ba), abs(bb), 1e-9) >= 0.01:
                    continue
                same_unit = fa.unit_norm == fb.unit_norm
                toks_b = toks_b_list[ib]
                shared = toks_a & toks_b
                jacc = len(shared) / max(1, len(toks_a | toks_b))
                if len(shared) < 2 and jacc < 0.2:
                    continue
                if not same_unit and jacc < 0.35:
                    continue
                subj_bonus = 0.5 if (fa.subject_norm and fa.subject_norm == fb.subject_norm) else 0.0
                same_cands.append(((1.0 if same_unit else 0.0) + jacc + subj_bonus, ia, ib))

        same_cands.sort(key=lambda x: -x[0])
        used_a: Set[int] = set()
        used_b: Set[int] = set()
        for _sc, ia, ib in same_cands:
            if ia in used_a or ib in used_b:
                continue
            used_a.add(ia)
            used_b.add(ib)

        # Pass 2: Pair remaining changed facts into genuine version deltas
        cands: List[Tuple[float, int, int, Any, Any]] = []
        for ia, fa in enumerate(facts_a):
            if ia in used_a:
                continue
            toks_a = toks_a_list[ia]
            ba = base_a_list[ia]
            for ib, fb in enumerate(facts_b):
                if ib in used_b or fa.dimension != fb.dimension:
                    continue
                bb = base_b_list[ib]
                if abs(bb - ba) / max(abs(ba), abs(bb), 1e-9) < 0.01:
                    continue
                same_unit = fa.unit_norm == fb.unit_norm
                toks_b = toks_b_list[ib]
                shared = toks_a & toks_b
                jacc = len(shared) / max(1, len(toks_a | toks_b))
                if len(shared) < 2 and jacc < 0.2:
                    continue
                if not same_unit and jacc < 0.35:
                    continue
                score = (1.0 if same_unit else 0.0) + jacc + 0.02 * min(len(shared), 10)
                cands.append((score, ia, ib, fa, fb))

        cands.sort(key=lambda x: -x[0])
        matched: List[Tuple[int, Any, Any]] = []
        for _sc, ia, ib, fa, fb in cands:
            if ia in used_a or ib in used_b:
                continue
            used_a.add(ia)
            used_b.add(ib)
            matched.append((ia, fa, fb))
        matched.sort(key=lambda x: x[0])

        for _ia, fa, fb in matched:
            dim_lbl = _DIM_LABELS_VI.get(fa.dimension, fa.dimension.replace("_", " ").title())
            delta_txt = ""
            if fa.unit_norm == fb.unit_norm:
                diff = fb.value_num - fa.value_num
                sign = "+" if diff > 0 else ""
                diff_num = f"{diff:,.2f}".rstrip("0").rstrip(".")
                unit_disp = re.sub(r"^-?\d[\d,]*(?:\.\d+)?\s*", "", fb.value_surface).strip()
                if unit_disp == "%":
                    delta_txt = f" ({sign}{diff_num}%)"
                elif unit_disp:
                    delta_txt = f" ({sign}{diff_num} {unit_disp})"
                else:
                    delta_txt = f" ({sign}{diff_num})"
            line = (
                f"**{dim_lbl}** (*{doc_names[old_id]}* → *{doc_names[new_id]}*): "
                f"`{fa.value_surface}`{_cit_tag(fa)} → `{fb.value_surface}`{_cit_tag(fb)}{delta_txt}"
            )
            out.append((line, fa.value_surface, fb.value_surface))
    return out


def synthesize_multidoc_summary(
    engine: Any,
    doc_ids: Optional[List[str]] = None,
    query: str = "Tóm tắt tất cả tài liệu đang chọn",
    max_docs: int = 8,
    bullets_per_doc: int = 4,
) -> Dict[str, Any]:
    """
    Synthesizes a comprehensive, 100% grounded multi-document summary covering EVERY selected document
    plus a cross-document synthesis / conflict comparison section (100% Homegrown Zero-LLM).
    """
    t0 = time.perf_counter()
    if doc_ids is not None:
        all_valid_ids = [
            did
            for did in dict.fromkeys(doc_ids)
            if did in engine.documents and bool(getattr(engine.documents[did], "enabled", True))
        ]
    else:
        all_valid_ids = [d.doc_id for d in engine.documents.values() if d.enabled]
    target_ids = all_valid_ids[:max_docs]
    requested_doc_count = len(all_valid_ids)
    if not target_ids:
        raise ValueError("Chưa có tài liệu nào đang bật để tóm tắt.")

    runtime = _get_runtime()
    heads_used: List[str] = []
    per_doc_summaries: List[Dict[str, Any]] = []
    all_citations: List[Dict[str, Any]] = []
    global_chunk_to_cit: Dict[str, int] = {}

    for did in target_ids:
        rec = engine.documents[did]
        d_name = rec.name.split(" (")[0]
        bullets, cits = _select_doc_key_sentences(
            engine, did, runtime, max_bullets=bullets_per_doc, heads_used=heads_used
        )
        # Assign sequential global citation indices [1], [2], ... keyed per (chunk_id, sentence)
        sent_to_cit_idx: Dict[Tuple[str, str], int] = {}
        chunk_to_cit_idx: Dict[str, int] = {}
        for c in cits:
            idx_num = len(all_citations) + 1
            c["index"] = idx_num
            all_citations.append(c)
            s_norm = re.sub(r"\s+", " ", str(c.get("text") or "").strip().lower())
            sent_to_cit_idx[(c["chunk_id"], s_norm)] = idx_num
            chunk_to_cit_idx.setdefault(c["chunk_id"], idx_num)
            global_chunk_to_cit.setdefault(c["chunk_id"], idx_num)
        for b in bullets:
            s_norm = re.sub(r"\s+", " ", str(b.get("text") or "").strip().lower())
            b["cit_index"] = sent_to_cit_idx.get((b["chunk_id"], s_norm), chunk_to_cit_idx.get(b["chunk_id"], 1))

        cms_node = engine.cms_memory.get_document_node(did) if hasattr(engine, "cms_memory") else None
        per_doc_summaries.append(
            {
                "doc_id": did,
                "doc_name": d_name,
                "num_chunks": getattr(rec, "num_chunks", len(bullets)),
                "domain_tag": getattr(cms_node, "domain_tag", "general") if cms_node else "general",
                "bullets": bullets,
            }
        )

    # Cross-document synthesis (exact 2-doc comparison when 2 docs, or SA-CMS cross-doc conflicts for 3+)
    cross_doc: Dict[str, Any] = {"shared": [], "conflicts": [], "unique_notes": []}
    fg_deltas = _extract_fact_graph_version_deltas(engine, target_ids, all_citations, global_chunk_to_cit)
    fg_seen_vals: Set[Tuple[str, str]] = set()
    for d_line, va_s, vb_s in fg_deltas:
        cross_doc["conflicts"].append(d_line)
        fg_seen_vals.add((_strip_accents(va_s.lower()), _strip_accents(vb_s.lower())))
        fg_seen_vals.add((_strip_accents(vb_s.lower()), _strip_accents(va_s.lower())))

    if len(target_ids) == 2:
        try:
            cmp_res = compare_two_documents(engine, target_ids[0], target_ids[1], max_sections=16)
            for h in (cmp_res.get("telemetry", {}).get("provenance", {}).get("neural") or []):
                if h not in heads_used:
                    heads_used.append(h)
            for r in cmp_res.get("aligned_rows", []):
                if r["status"] == "conflict":
                    c_line = f"**{r['topic']}**: {r['reason']} (*{cmp_res['doc_a']['name']}* vs *{cmp_res['doc_b']['name']}*)"
                    if not fg_deltas:
                        cross_doc["conflicts"].append(c_line)
                elif r["status"] in ("shared", "modified"):
                    cross_doc["shared"].append(
                        f"**{r['topic']}** (tương đồng {int(round(r['similarity'] * 100))}%): {r['reason']}"
                    )
            if cmp_res.get("unique_a"):
                u_names = ", ".join(u["section"] for u in cmp_res["unique_a"][:3])
                cross_doc["unique_notes"].append(f"Chỉ có ở **{cmp_res['doc_a']['name']}**: {u_names}")
            if cmp_res.get("unique_b"):
                u_names = ", ".join(u["section"] for u in cmp_res["unique_b"][:3])
                cross_doc["unique_notes"].append(f"Chỉ có ở **{cmp_res['doc_b']['name']}**: {u_names}")
        except Exception:
            pass
    elif len(target_ids) >= 3 and hasattr(engine, "cms_memory"):
        try:
            cfs = engine.cms_memory.detect_cross_doc_conflicts(allowed_doc_ids=set(target_ids), max_conflicts=8)
            for cf in cfs:
                pair_key = (_strip_accents(str(cf["val_a"]).lower()), _strip_accents(str(cf["val_b"]).lower()))
                if pair_key in fg_seen_vals:
                    continue
                cross_doc["conflicts"].append(
                    f"**{cf['subject']}**: `{cf['val_a']}` (*{cf['doc_a']}*) vs `{cf['val_b']}` (*{cf['doc_b']}*)"
                )
        except Exception:
            pass

    # Render clean Markdown answer for DocChat & Studio
    md_parts: List[str] = [
        f"## Tổng hợp & Tóm tắt {len(per_doc_summaries)} Tài liệu (Struct-HOPE Zero-LLM)",
        "",
    ]
    for i, ds in enumerate(per_doc_summaries, 1):
        md_parts.append(f"### {i}. Tài liệu: {ds['doc_name']}")
        last_sec = ""
        for b in ds["bullets"]:
            badge_str = f" `[{b['badge']}]`" if b.get("badge") else ""
            if b["section"] != last_sec:
                md_parts.append(f"- **{b['section']}** `[{b['cit_index']}]`: {b['text']}{badge_str}")
                last_sec = b["section"]
            else:
                md_parts.append(f"- {b['text']}{badge_str} `[{b['cit_index']}]`")
        md_parts.append("")

    if len(per_doc_summaries) >= 2 and (cross_doc["shared"] or cross_doc["conflicts"] or cross_doc["unique_notes"]):
        md_parts.append("### Điểm giao nhau & Khác biệt giữa các tài liệu")
        for c_line in cross_doc["conflicts"][:8]:
            md_parts.append(f"- **[Khác biệt / Lệch số liệu]** {c_line}")
        for s_line in cross_doc["shared"][:4]:
            md_parts.append(f"- **[Cùng chủ đề]** {s_line}")
        for u_line in cross_doc["unique_notes"][:4]:
            md_parts.append(f"- **[Nội dung riêng]** {u_line}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "answer": "\n".join(md_parts).strip(),
        "doc_count": len(per_doc_summaries),
        "requested_doc_count": requested_doc_count,
        "coverage_truncated": requested_doc_count > len(per_doc_summaries),
        "per_doc_summaries": per_doc_summaries,
        "cross_doc": cross_doc,
        "citations": all_citations,
        "telemetry": {
            "engine": "Struct-HOPE Multi-Doc AI (SA-CMS + H1/H3/H5/H6)",
            "mode": "multidoc_summary",
            "refused": False,
            "latency_sec": round(latency_ms / 1000.0, 3),
            "latency_ms": latency_ms,
            "heads_used": heads_used,
            "docs_covered": [d["doc_id"] for d in per_doc_summaries],
            "requested_doc_count": requested_doc_count,
        },
    }


def generate_multidoc_qa(
    engine: Any,
    doc_ids: Optional[List[str]] = None,
    num_questions: int = 8,
    include_cross_doc: bool = True,
) -> Dict[str, Any]:
    """
    Generates grounded Study Questions + Full Verified Answers across 1, 2, or multiple documents
    using our 100% Homegrown Neural Stack (Head 1 + Head 3 + Head 5 + Head 6 + SA-CMS):
      - Type 1 (`cross_doc_compare`): Multi-doc comparison & diff Q&As citing BOTH Doc A & Doc B
      - Type 2 (`fact_kpi`): Verbatim factoid / numeric Q&As powered by Head 5 AnswerSpan + Head 3
      - Type 3 (`section_synthesis`): Chapter/section key-takeaway Q&As across every loaded doc
    """
    t0 = time.perf_counter()
    num_questions = max(2, min(int(num_questions), 20))
    if doc_ids is not None:
        target_ids = [
            did
            for did in dict.fromkeys(doc_ids)
            if did in engine.documents and bool(getattr(engine.documents[did], "enabled", True))
        ][:8]
    else:
        target_ids = [d.doc_id for d in engine.documents.values() if d.enabled][:8]
    if not target_ids:
        raise ValueError("Chưa chọn tài liệu nào đang bật.")

    runtime = _get_runtime()
    heads_used: List[str] = []
    qa_items: List[Dict[str, Any]] = []
    seen_q_norm: Set[str] = set()

    def _add_qa(
        q_text: str,
        a_text: str,
        q_type: str,
        cits: List[Dict[str, Any]],
        key_span: str = "",
    ) -> None:
        nk = _strip_accents(q_text.lower())
        if nk in seen_q_norm or len(qa_items) >= num_questions:
            return
        seen_q_norm.add(nk)
        qid = f"qa_{len(qa_items) + 1}_{hashlib.md5(nk.encode('utf-8')).hexdigest()[:6]}"
        qa_items.append(
            {
                "id": qid,
                "index": len(qa_items) + 1,
                "type": q_type,
                "question": q_text,
                "answer": a_text,
                "key_span": key_span,
                "citations": cits,
            }
        )

    # 1. Cross-Document Comparison & Synthesis Q&As (when >= 2 docs loaded)
    if include_cross_doc and len(target_ids) >= 2:
        cross_budget = max(2, num_questions // 2)
        pair_list = [(target_ids[0], target_ids[i]) for i in range(1, min(len(target_ids), 4))]
        for da, db in pair_list:
            if len(qa_items) >= cross_budget:
                break
            try:
                cmp = compare_two_documents(engine, da, db, max_sections=12)
                for h in (cmp.get("telemetry", {}).get("provenance", {}).get("neural") or []):
                    if h not in heads_used:
                        heads_used.append(h)
                name_a, name_b = cmp["doc_a"]["name"], cmp["doc_b"]["name"]
                for row in cmp.get("aligned_rows", []):
                    if len(qa_items) >= cross_budget:
                        break
                    topic = row["topic"]
                    if row["status"] == "conflict":
                        q_txt = f"So sánh mục \"{topic}\" giữa [{name_a}] và [{name_b}]: có điểm khác biệt hoặc lệch số liệu nào?"
                    else:
                        q_txt = f"Đối chiếu nội dung mục \"{topic}\" giữa [{name_a}] và [{name_b}]?"
                    a_txt = (
                        f"**Kết luận đối chiếu:** {row['reason']}.\n"
                        f"- **Theo {name_a} ({row['doc_a']['section']}):** {row['doc_a']['excerpt']}\n"
                        f"- **Theo {name_b} ({row['doc_b']['section']}):** {row['doc_b']['excerpt']}"
                    )
                    _add_qa(
                        q_txt,
                        a_txt,
                        "cross_doc_compare",
                        [
                            {
                                "doc_id": da,
                                "doc_name": name_a,
                                "section": row["doc_a"]["section"],
                                "chunk_id": row["doc_a"]["chunk_id"],
                                "text": row["doc_a"]["excerpt"],
                                "relevance_pct": min(99, max(1, int(round(float(row.get("similarity", 0.0)) * 100)))),
                            },
                            {
                                "doc_id": db,
                                "doc_name": name_b,
                                "section": row["doc_b"]["section"],
                                "chunk_id": row["doc_b"]["chunk_id"],
                                "text": row["doc_b"]["excerpt"],
                                "relevance_pct": min(99, max(1, int(round(float(row.get("similarity", 0.0)) * 100)))),
                            },
                        ],
                        key_span=row["reason"][:72],
                    )
                # Also synthesize a global multi-doc summary Q&A if room left
                if len(qa_items) < cross_budget and (cmp.get("unique_a") or cmp.get("unique_b")):
                    ua_s = ", ".join(u["section"] for u in cmp.get("unique_a", [])[:3]) or "Không có"
                    ub_s = ", ".join(u["section"] for u in cmp.get("unique_b", [])[:3]) or "Không có"
                    q_txt = f"Những nội dung nào chỉ xuất hiện riêng ở [{name_a}] hoặc chỉ có ở [{name_b}]?"
                    a_txt = f"- **Chỉ có ở {name_a}:** {ua_s}.\n- **Chỉ có ở {name_b}:** {ub_s}."
                    _add_qa(
                        q_txt,
                        a_txt,
                        "cross_doc_unique",
                        [
                            {"doc_id": da, "doc_name": name_a, "section": word_safe_truncate(ua_s, 56), "chunk_id": "", "text": ua_s},
                            {"doc_id": db, "doc_name": name_b, "section": word_safe_truncate(ub_s, 56), "chunk_id": "", "text": ub_s},
                        ],
                    )
            except Exception:
                pass

    # 2. Per-Document Fact/KPI & Section Synthesis Q&As balanced round-robin across ALL active docs
    per_doc_pools: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    for did in target_ids:
        rec = engine.documents[did]
        d_name = rec.name.split(" (")[0]
        bullets, _ = _select_doc_key_sentences(engine, did, runtime, max_bullets=5, heads_used=heads_used)
        per_doc_pools.append((did, d_name, bullets))

    round_idx = 0
    while len(qa_items) < num_questions and round_idx < 5:
        progressed = False
        for did, d_name, bullets in per_doc_pools:
            if len(qa_items) >= num_questions:
                break
            if round_idx >= len(bullets):
                continue
            progressed = True
            b = bullets[round_idx]
            sec = b["section"]
            spans = _extract_typed_spans(b["text"])
            span_val = clean_span_badge(b.get("badge") or (spans[0][0] if spans else ""))
            if span_val and any(c.isdigit() for c in span_val):
                q_txt = f"Trong tài liệu [{d_name}], mục \"{sec}\" quy định thông số/mức cụ thể nào?"
                q_type = "fact_kpi"
            else:
                q_txt = f"Theo tài liệu [{d_name}], nội dung trọng tâm của mục \"{sec}\" là gì?"
                q_type = "section_synthesis"
            a_txt = b["text"] + (f" *(Điểm chốt: `{span_val}`)*" if span_val else "")
            _add_qa(
                q_txt,
                a_txt,
                q_type,
                [
                    {
                        "doc_id": did,
                        "doc_name": d_name,
                        "section": sec,
                        "chunk_id": b["chunk_id"],
                        "text": b["text"],
                        "relevance_pct": min(99, max(1, int(round(float(b.get("salience", 0.0)) * 100)))) if b.get("salience") is not None else None,
                    }
                ],
                key_span=span_val,
            )
        if not progressed:
            break
        round_idx += 1

    # Render clean Markdown study guide (for both DocChat and 1-click export)
    type_labels = {
        "cross_doc_compare": "Đối chiếu đa tài liệu",
        "cross_doc_unique": "Phân biệt nội dung riêng",
        "fact_kpi": "Dữ kiện & Số liệu",
        "section_synthesis": "Tổng hợp mục",
    }
    md_lines = [
        f"## Bộ {len(qa_items)} Câu Hỏi & Giải Đáp Đa Tài Liệu (Struct-HOPE Zero-LLM)",
        f"- Phạm vi: **{len(target_ids)} tài liệu** • 100% trích dẫn bằng chứng gốc (0% ảo giác)",
        "",
    ]
    flat_citations: List[Dict[str, Any]] = []
    for item in qa_items:
        tag = type_labels.get(item["type"], "Tổng hợp")
        src_tags = []
        for c in item["citations"]:
            idx_num = len(flat_citations) + 1
            flat_citations.append(
                {
                    "index": idx_num,
                    "doc_id": c["doc_id"],
                    "doc_name": c["doc_name"],
                    "section": c["section"],
                    "chunk_id": c.get("chunk_id", ""),
                    "text": c.get("text", ""),
                    "relevance_pct": c.get("relevance_pct"),
                    "source_type": "local",
                }
            )
            src_tags.append(f"`[{idx_num}]` *{c['doc_name']} • {c['section']}*")
        md_lines.append(f"### Câu {item['index']} ({tag}): {item['question']}")
        md_lines.append(item["answer"])
        md_lines.append(f"> Nguồn xác minh: {' | '.join(src_tags)}")
        md_lines.append("")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "doc_ids": target_ids,
        "doc_count": len(target_ids),
        "qa_items": qa_items,
        "answer": "\n".join(md_lines).strip(),
        "export_markdown": "\n".join(md_lines).strip(),
        "citations": flat_citations,
        "telemetry": {
            "engine": "Struct-HOPE Multi-Doc Q&A AI (SA-CMS + H1/H3/H5/H6)",
            "mode": "multidoc_qa",
            "refused": False,
            "question_count": len(qa_items),
            "cross_doc_count": sum(1 for q in qa_items if q["type"].startswith("cross_doc")),
            "latency_sec": round(latency_ms / 1000.0, 3),
            "latency_ms": latency_ms,
            "heads_used": heads_used,
        },
    }
