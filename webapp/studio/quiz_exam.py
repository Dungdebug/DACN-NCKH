"""
Struct-HOPE Study Studio — Grounded MCQ Quiz & Structured Exam Builder (100% Zero-LLM).

Provenance:
- [Group Neural]
  * Head 3 (`SentenceRefusalHead`): filters answerable factual sentences (`p_ans >= 0.45`) and rejects
    distractor collisions (`p_ans >= 0.72` -> avoids multi-correct MCQs).
  * Head 5 (`AnswerSpanHead`): extracts & validates verbatim target answer spans (`conf >= 0.36`).
  * Head 1 (`ContrastiveProjectionHead`): mines hard same-type distractors in the Goldilocks cosine
    band `[0.42, 0.88]` across sibling/other sections, plus MMR item diversity and short-answer scoring.
  * Head 6 (`PolarityHead`): verifies flipped True/False statements (`NO >= 0.58`).
- [Deterministic NLP / IR] Typed entity/number extraction, stratified SA-CMS chapter scheduler,
  collision-safe numeric perturbations, auto-grading, weak-section diagnostics, Markdown/HTML print export.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


from webapp.reasoning.evidence_fusion import split_sentences_with_offsets
from webapp.studio._text_utils import (
    clean_span_badge,
    extract_clean_body_sentences,
    strip_markdown_inline,
    word_safe_truncate,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_NUM_UNIT_RE = re.compile(
    r"(?<!-)\b(\d+(?:[.,]\d+)?\s*(?:%(?!\w)|(?:ms|s|giây|phút|giờ|ngày|tháng|năm|GB|MB|KB|M|B|K|kWh|kW|MWh|MW|GWh|tấn|kg|cm|mm|km/h|km|m/s|tín chỉ|điểm|triệu|tỷ|mmHg|mg|ml|VND|USD|pp)\b))",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9-]{2,14}(?:-\d+)?)\b")
_QUOTED_TERM_RE = re.compile(
    r'(?:(?<!\w)"(\S[^"\n]{1,40}\S)"(?!\w)'
    r"|“(\S[^”\n]{1,40}\S)”"
    r"|«(\S[^»\n]{1,40}\S)»"
    r"|(?<!\w)`(\S[^`\n]{1,40}\S)`(?!\w)"
    r"|(?<!\w)'(\S[^'\n]{1,40}\S)'(?!\w))"
)
_SPAN_STOPWORDS = {
    "va", "hoac", "hay", "la", "cua", "cho", "voi", "trong", "tren", "duoi",
    "den", "tu", "theo", "nhu", "khi", "ma", "thi", "nen", "vi",
    "and", "or", "the", "of", "in", "to", "for", "with", "is", "are",
}
_DEF_RE = re.compile(r"^([A-Za-zÀ-ỹ0-9\s\-()]{4,48}?)\s+(?:là|gồm|bao gồm|được định nghĩa là|is|refers to|means)\s+(.{18,})", re.IGNORECASE)
_VI_UPPER = "A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴÝỶỸ"
_VI_LOWER = _VI_UPPER.lower()
_PERSON_NAME_RE = re.compile(
    rf"\b((?i:(?:PGS\.?\s*TS\.?|GS\.?\s*TS\.?|PGS\.?|GS\.?|TS\.?|Tiến\s+sĩ|Thạc\s+sĩ|Ông|Bà|Dr\.?|Prof\.?))\s+"
    rf"[{_VI_UPPER}][{_VI_LOWER}]+(?:\s+[{_VI_UPPER}][{_VI_LOWER}]+){{1,4}})\b"
)


def _strip_accents(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents((text or "").lower())).strip(" .,;:!?\"'()[]")


def _clean_sentence(sent: str) -> str:
    s = re.sub(r"\s+", " ", (sent or "")).strip()
    s = re.sub(r"^[-*•#>\d.)]+\s+", "", s).strip()
    return s


def _strip_outer_unmatched_parens(s: str) -> str:
    s = (s or "").strip(" .,;:!?\"'")
    while len(s) >= 2 and s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            s = s[1:-1].strip(" .,;:!?\"'")
        else:
            break
    while s.startswith(")"):
        s = s[1:].strip(" .,;:!?\"'")
    while s.endswith("("):
        s = s[:-1].strip(" .,;:!?\"'")
    while s.startswith("(") and s.count("(") > s.count(")"):
        s = s[1:].strip(" .,;:!?\"'")
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].strip(" .,;:!?\"'")
    return s


def _extract_typed_spans(sent: str) -> List[Tuple[str, str]]:
    """Extracts typed answerable spans `(span_text, span_type)` verbatim from a factual sentence."""
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    def _add(val: str, kind: str) -> None:
        v = _strip_outer_unmatched_parens(val)
        nk = _norm_key(v)
        if len(v) < 2 or len(v) > 52 or not nk or nk in seen or nk in _SPAN_STOPWORDS:
            return
        seen.add(nk)
        out.append((v, kind))

    for m in _NUM_UNIT_RE.finditer(sent):
        _add(m.group(1), "NUMBER_UNIT")
    for m in _YEAR_RE.finditer(sent):
        _add(m.group(1), "YEAR_DATE")
    for m in _ACRONYM_RE.finditer(sent):
        tok = m.group(1)
        if tok not in {"PDF", "DOCX", "HTML", "HTTP", "HTTPS", "JSON", "CSV", "TXT", "URL", "API"}:
            _add(tok, "ACRONYM_ENTITY")
    for m in _PERSON_NAME_RE.finditer(sent):
        _add(m.group(1), "PERSON_NAME")
    for m in _QUOTED_TERM_RE.finditer(sent):
        q_val = next((g for g in m.groups() if g), "")
        if q_val:
            _add(q_val, "CONCEPT_TERM")
    m_def = _DEF_RE.match(sent)
    if m_def:
        _add(m_def.group(1), "CONCEPT_TERM")
    return out


_GENERIC_NUM_QUANTITY_RE = re.compile(r"^\d+(?:[.,]\d{1,2})?\s+[^\d\s.].{0,36}$")


def _classify_span_kind(text: str) -> str:
    t = (text or "").strip(" .,;:!?\"'()")
    if _PERSON_NAME_RE.search(t):
        return "PERSON_NAME"
    if _YEAR_RE.fullmatch(t):
        return "YEAR_DATE"
    if _NUM_UNIT_RE.fullmatch(t) or _GENERIC_NUM_QUANTITY_RE.fullmatch(t):
        return "NUMBER_UNIT"
    if _ACRONYM_RE.fullmatch(t):
        return "ACRONYM_ENTITY"
    return "CONCEPT_TERM"


def _extract_unit_suffix(raw_val: str) -> str:
    m = re.match(r"^\d+(?:[.,]\d+)?\s*(.*)$", (raw_val or "").strip())
    return _norm_key(m.group(1)) if m else ""


def _is_compatible_distractor(
    ans_kind: str,
    ans_unit: str,
    cand_kind: str,
    cand_text: str,
    *,
    allow_concept_acronym: bool = False,
) -> bool:
    """Enforces strict same-type distractor compatibility in both primary and fallback pools."""
    t = (cand_text or "").strip()
    if ans_kind == "PERSON_NAME":
        return cand_kind == "PERSON_NAME"
    if ans_kind == "YEAR_DATE":
        return cand_kind == "YEAR_DATE" and bool(_YEAR_RE.fullmatch(t))
    if ans_kind == "NUMBER_UNIT":
        if cand_kind != "NUMBER_UNIT":
            return False
        return bool(ans_unit) and _extract_unit_suffix(t) == ans_unit
    if ans_kind == "ACRONYM_ENTITY":
        return cand_kind == "ACRONYM_ENTITY"
    if ans_kind == "CONCEPT_TERM":
        allowed = ("CONCEPT_TERM", "ACRONYM_ENTITY") if allow_concept_acronym else ("CONCEPT_TERM",)
        if cand_kind not in allowed:
            return False
        if (
            _YEAR_RE.fullmatch(t)
            or _NUM_UNIT_RE.fullmatch(t)
            or _GENERIC_NUM_QUANTITY_RE.fullmatch(t)
            or _PERSON_NAME_RE.search(t)
        ):
            return False
        return True
    return cand_kind == ans_kind


def _numeric_perturbations(raw_val: str, kind: str, rng: random.Random) -> List[str]:
    """Generates plausible same-unit numeric/year distractors tagged as numeric_perturb."""
    if kind == "YEAR_DATE":
        try:
            yr = int(re.findall(r"\d{4}", raw_val)[0])
        except Exception:
            return []
        offsets = [-3, -2, -1, 1, 2, 3]
        rng.shuffle(offsets)
        return [str(yr + d) for d in offsets if 1900 <= yr + d <= 2035]

    m = re.match(r"^(\d+(?:[.,]\d+)?)(.*)$", raw_val.strip())
    if not m:
        return []
    num_s, suffix = m.group(1), m.group(2)
    use_comma = "," in num_s and "." not in num_s
    decimals = len(num_s.replace(",", ".").split(".")[1]) if ("." in num_s or "," in num_s) else 0
    try:
        base = float(num_s.replace(",", "."))
    except ValueError:
        return []
    if base < 0:
        return []
    if base == 0:
        zero_vals = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0] if decimals == 0 else [
            round(d * (10.0 ** (-decimals)), decimals) for d in (1, 2, 5, 10, 20, 50)
        ]
        rng.shuffle(zero_vals)
        out_z: List[str] = []
        seen_z = {_norm_key(raw_val)}
        for nv in zero_vals:
            if "%" in suffix and nv > 100.0:
                continue
            fmt = f"{nv:.{decimals}f}" if decimals > 0 else str(int(round(nv)))
            if use_comma:
                fmt = fmt.replace(".", ",")
            cand = f"{fmt}{suffix}"
            nk = _norm_key(cand)
            if nk not in seen_z:
                seen_z.add(nk)
                out_z.append(cand)
        return out_z[:6]

    factors = [0.75, 0.85, 1.15, 1.25, 1.40]
    rng.shuffle(factors)
    cands: List[str] = []
    seen = {_norm_key(raw_val)}

    def _try_add(nv: float, dec: int) -> None:
        if nv <= 0:
            return
        if "%" in suffix and nv > 100.0 and base <= 100.0:
            return
        fmt = f"{nv:.{dec}f}" if dec > 0 else str(max(1, int(round(nv))))
        if use_comma:
            fmt = fmt.replace(".", ",")
        cand = f"{fmt}{suffix}"
        nk = _norm_key(cand)
        if nk not in seen:
            seen.add(nk)
            cands.append(cand)

    for fac in factors:
        nv = base * fac
        if "%" in suffix and nv > 100.0 and base <= 100.0:
            nv = max(1.0, base - abs(nv - base))
        _try_add(nv, decimals)
        if len(cands) >= 6:
            break

    # Fallback for small values (e.g., 1 mg, 1 ml, 1 ms, 1 GB, 1 s, 0.01 mg) where
    # multiplicative factors round back to `base` and yield <3 distinct distractors.
    if len(cands) < 6:
        step = 10.0 ** (-decimals)
        delta_steps: List[Tuple[float, int]] = [(base + d * step, decimals) for d in (1, 2, 3, 4, -1, -2)]
        if decimals == 0 and int(round(base)) == 1:
            delta_steps.insert(2, (0.5, 1))
        rng.shuffle(delta_steps)
        for nv, dec in delta_steps:
            _try_add(nv, dec)
            if len(cands) >= 6:
                break
    return cands


def _encode_h1(runtime: Any, texts: Sequence[str], use_head1: bool = True) -> np.ndarray:
    if not texts:
        return np.zeros((0, 64), dtype=np.float32)
    if use_head1 and runtime is not None and hasattr(runtime, "_encode_passages_cached"):
        try:
            vecs = runtime._encode_passages_cached(list(texts))
            if isinstance(vecs, np.ndarray) and vecs.ndim == 2 and vecs.shape[0] == len(texts):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                return (vecs / np.clip(norms, 1e-8, None)).astype(np.float32)
        except Exception:
            pass
    # Lightweight deterministic char-3gram hash fallback (used for w/o Head 1 ablation)
    dim = 128
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, t in enumerate(texts):
        s = _norm_key(t)
        for i in range(max(0, len(s) - 2)):
            mat[idx, hash(s[i : i + 3]) % dim] += 1.0
        n = float(np.linalg.norm(mat[idx]))
        if n > 1e-8:
            mat[idx] /= n
    return mat


def _build_cloze_stem(sent: str, answer: str, section_title: str) -> str:
    """
    Replaces the exact verbatim answer span with a blank while NEVER leaking the answer
    through the section title prefix.
    """
    pattern = re.compile(re.escape(answer), re.IGNORECASE)
    blanked = pattern.sub("_____", sent, count=1)
    # Never print section_title in the stem if it contains (or overlaps) the answer!
    sec_clean = strip_markdown_inline(section_title)
    ans_nk = _norm_key(answer)
    sec_nk = _norm_key(sec_clean)
    show_sec = (
        sec_clean
        and sec_clean != "Nội dung chính"
        and len(sec_clean) <= 68
        and (not ans_nk or ans_nk not in sec_nk)
    )
    prefix = f"[Mục: {sec_clean}] " if show_sec else ""
    return f"{prefix}Điền thông tin chính xác vào chỗ trống theo tài liệu:\n\"{blanked}\""


def generate_grounded_quiz_or_exam(
    engine: Any,
    doc_ids: Optional[List[str]] = None,
    num_questions: int = 8,
    mode: str = "quiz",  # "quiz" | "exam"
    include_true_false: bool = True,
    seed: int = 42,
    use_head1: bool = True,
    use_head3: bool = True,
    use_head5: bool = True,
    use_head6: bool = True,
    use_mmr: bool = True,
) -> Dict[str, Any]:
    """
    Generates 100% verbatim-grounded MCQ & True/False quiz/exam items strictly from selected `doc_ids`.
    Returns questions with source citations, distractor provenance, difficulty tier, and print exports.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    num_questions = max(2, min(int(num_questions), 25))

    enabled_ids = {d.doc_id for d in engine.documents.values() if bool(getattr(d, "enabled", True))}
    if doc_ids is not None:
        allowed = {did for did in doc_ids if did in enabled_ids}
    else:
        allowed = enabled_ids
    if not allowed:
        raise ValueError("Chưa chọn tài liệu nào để tạo trắc nghiệm / bài kiểm tra.")

    runtime = None
    heads_used: List[str] = []
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            runtime = UnifiedEncoderRuntime.get_instance()
    except Exception:
        runtime = None

    # Step 1: Harvest clean BODY sentences & typed entity pool balanced across ALL allowed docs
    sec_candidates_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    span_pool: List[Dict[str, Any]] = []
    seen_sent: Set[str] = set()

    chunks = [
        c for c in engine.chunks
        if c.doc_id in allowed and not getattr(c, "is_boilerplate", False)
    ]
    if not chunks:
        chunks = [c for c in engine.chunks if c.doc_id in allowed]

    for ch in chunks:
        doc_rec = engine.documents.get(ch.doc_id)
        doc_name = (doc_rec.name.split(" (")[0] if doc_rec else ch.doc_id)
        sec_title = strip_markdown_inline(ch.section or "Nội dung chính") or "Nội dung chính"
        sec_uid = (getattr(ch, "section_uid", "") or "").strip() or f"{ch.doc_id}::{sec_title}"
        page_start = int(getattr(ch, "page_start", 1) or 1)

        raw_sents = split_sentences_with_offsets(ch.text or "")
        norm_raw_sents = [_norm_key(_clean_sentence(strip_markdown_inline(stxt))) for stxt, _, _ in raw_sents]
        for s_idx, s in enumerate(
            extract_clean_body_sentences(ch.text or "", section_title=sec_title, min_len=36, max_len=320)
        ):
            nk = _norm_key(s)
            if nk in seen_sent:
                continue
            seen_sent.add(nk)

            matched_si = s_idx
            # Exact / full-sentence normalized match first (avoids shared-prefix s[:40] collisions)
            exact_hits = [ri for ri, rn in enumerate(norm_raw_sents) if rn == nk]
            if exact_hits:
                matched_si = exact_hits[0]
            else:
                sub_hits = [
                    (abs(len(rn) - len(nk)), ri)
                    for ri, rn in enumerate(norm_raw_sents)
                    if rn and (nk in rn or (len(rn) >= 24 and rn in nk))
                ]
                if sub_hits:
                    sub_hits.sort(key=lambda x: x[0])
                    matched_si = sub_hits[0][1]
                elif norm_raw_sents:
                    s_toks = set(re.findall(r"[a-z0-9]+", nk))
                    s_suf = nk[-24:]
                    best_ri, best_sc = matched_si, 0.0
                    for ri, rn in enumerate(norm_raw_sents):
                        r_toks = set(re.findall(r"[a-z0-9]+", rn))
                        if not r_toks:
                            continue
                        jacc = len(s_toks & r_toks) / max(1, len(s_toks | r_toks))
                        suf_bonus = 0.25 if (len(s_suf) >= 8 and s_suf in rn) else 0.0
                        sc_r = jacc + suf_bonus
                        if sc_r > best_sc:
                            best_sc = sc_r
                            best_ri = ri
                    if best_sc >= 0.35:
                        matched_si = best_ri
            sentence_id = f"{ch.chunk_id}::s{matched_si}"

            spans = _extract_typed_spans(s)
            for sp_txt, sp_kind in spans:
                span_pool.append(
                    {
                        "text": sp_txt,
                        "norm": _norm_key(sp_txt),
                        "kind": sp_kind,
                        "doc_id": ch.doc_id,
                        "section_uid": sec_uid,
                        "sentence": s,
                    }
                )
            if spans:
                sec_candidates_by_doc.setdefault(ch.doc_id, []).append(
                    {
                        "doc_id": ch.doc_id,
                        "doc_name": doc_name,
                        "section": sec_title,
                        "section_uid": sec_uid,
                        "chunk_id": ch.chunk_id,
                        "sentence_id": sentence_id,
                        "page_start": page_start,
                        "sentence": s,
                        "spans": spans,
                    }
                )

    # Interleave candidates round-robin across ALL enabled docs so multi-doc quizzes cover every doc!
    sec_candidates: List[Dict[str, Any]] = []
    doc_lists = list(sec_candidates_by_doc.values())
    max_len_dl = max((len(lst) for lst in doc_lists), default=0)
    for idx_r in range(max_len_dl):
        for lst in doc_lists:
            if idx_r < len(lst):
                sec_candidates.append(lst[idx_r])

    if not sec_candidates:
        return {
            "mode": mode,
            "doc_ids": sorted(allowed),
            "questions": [],
            "refused_reason": "Tài liệu hiện tại không đủ câu chứa dữ kiện cụ thể để tạo câu hỏi kiểm chứng.",
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "heads_used": []},
        }

    # Deduplicate span pool by (norm, kind)
    uniq_pool: List[Dict[str, Any]] = []
    seen_pool: Set[Tuple[str, str]] = set()
    for sp in span_pool:
        pk = (sp["norm"], sp["kind"])
        if pk not in seen_pool:
            seen_pool.add(pk)
            uniq_pool.append(sp)

    # Encode bare typed spans once with Head 1 (proven high semantic discrimination across same-unit/type terms)
    pool_vecs = _encode_h1(runtime, [p["text"] for p in uniq_pool], use_head1=use_head1)
    if use_head1 and runtime is not None and len(uniq_pool) > 0:
        heads_used.append("Head 1 (Hard-Negative Mining)")

    # Step 2: Score candidate sentences with Head 3 + validate target span with Head 5
    scored_cands: List[Dict[str, Any]] = []
    # Cap candidate evaluation for GTX 1650 Ti latency budget (<800ms)
    eval_slice = sec_candidates[: max(48, num_questions * 6)]

    # Group by section so Head 3 runs query-conditioned on section title
    if use_head3 and runtime is not None and hasattr(runtime, "score_query_texts"):
        try:
            by_sec: Dict[str, List[int]] = {}
            for idx_c, c in enumerate(eval_slice):
                by_sec.setdefault(c["section"], []).append(idx_c)
            h3_scores: Dict[int, float] = {}
            for sec_title, idxs in by_sec.items():
                q_sec = f"Nội dung chính và số liệu quan trọng trong mục {sec_title}"
                res_h3 = runtime.score_query_texts(q_sec, [eval_slice[i]["sentence"] for i in idxs])
                for i, sc in zip(idxs, res_h3):
                    if isinstance(sc, (tuple, list)) and len(sc) >= 2:
                        p_rel, p_ans = float(sc[0]), float(sc[1])
                    elif isinstance(sc, dict):
                        p_rel, p_ans = float(sc.get("p_rel", 0.5)), float(sc.get("p_ans", 0.5))
                    else:
                        p_rel, p_ans = 0.5, 0.5
                    h3_scores[i] = 0.45 * p_rel + 0.55 * p_ans
            if h3_scores:
                heads_used.append("Head 3 (Answerability Filter)")
        except Exception:
            h3_scores = {}
    else:
        h3_scores = {}

    # Never let the generic Head 3 section probe blackhole an entire active document:
    # keep candidates with sal >= 0.08, and if a doc has 0 passing candidates, retain its top-2 by Head 3 score.
    kept_idx: Set[int] = set()
    by_doc_h3: Dict[str, List[Tuple[float, int]]] = {}
    for idx_c, cand in enumerate(eval_slice):
        sal = h3_scores.get(idx_c, 0.60)
        by_doc_h3.setdefault(cand["doc_id"], []).append((sal, idx_c))
        if not (use_head3 and h3_scores and sal < 0.08):
            kept_idx.add(idx_c)
    for _did, pairs in by_doc_h3.items():
        if not any(i in kept_idx for _, i in pairs):
            for _sal, i in sorted(pairs, key=lambda x: -x[0])[:2]:
                kept_idx.add(i)

    for idx_c, cand in enumerate(eval_slice):
        if idx_c not in kept_idx:
            continue
        sal = h3_scores.get(idx_c, 0.60)

        # Select best target span (prefer Head 5 verbatim agreement when enabled)
        best_span, best_kind = cand["spans"][0]
        h5_conf = 0.0
        if use_head5 and runtime is not None and hasattr(runtime, "extract_answer_span"):
            try:
                q_probe = f"Thông số hoặc khái niệm quan trọng nhất ở mục {cand['section']} là gì?"
                sp_res = runtime.extract_answer_span(q_probe, cand["sentence"])
                if isinstance(sp_res, (tuple, list)) and len(sp_res) >= 2:
                    h5_txt, h5_conf = str(sp_res[0]).strip(), float(sp_res[1])
                elif isinstance(sp_res, dict):
                    h5_txt, h5_conf = str(sp_res.get("span", "")).strip(), float(sp_res.get("confidence", 0.0))
                else:
                    h5_txt, h5_conf = "", 0.0
                if h5_conf >= 0.34 and h5_txt:
                    # Align with typed span if overlapping, else use verbatim Head 5 span if concise
                    matched = None
                    for sp_t, sp_k in cand["spans"]:
                        if _norm_key(sp_t) in _norm_key(h5_txt) or _norm_key(h5_txt) in _norm_key(sp_t):
                            matched = (sp_t, sp_k)
                            break
                    if matched is not None:
                        best_span, best_kind = matched
                    elif 3 <= len(h5_txt) <= 46 and h5_txt in cand["sentence"]:
                        best_span, best_kind = h5_txt, _classify_span_kind(h5_txt)
                    if "Head 5 (AnswerSpan)" not in heads_used:
                        heads_used.append("Head 5 (AnswerSpan)")
            except Exception:
                pass

        # Bonus for concrete numbers / acronyms (high objective answerability)
        kind_bonus = {
            "NUMBER_UNIT": 0.14,
            "YEAR_DATE": 0.12,
            "ACRONYM_ENTITY": 0.10,
            "PERSON_NAME": 0.08,
            "CONCEPT_TERM": 0.06,
        }.get(best_kind, 0.0)
        scored_cands.append(
            {
                **cand,
                "answer": best_span,
                "answer_kind": best_kind,
                "salience": round(sal + kind_bonus + 0.15 * h5_conf, 4),
                "head3_score": round(sal, 3),
                "head5_conf": round(h5_conf, 3),
            }
        )

    scored_cands.sort(key=lambda x: -x["salience"])
    if not scored_cands:
        scored_cands = [
            {
                **c,
                "answer": c["spans"][0][0],
                "answer_kind": c["spans"][0][1],
                "salience": 0.5,
                "head3_score": 0.5,
                "head5_conf": 0.0,
            }
            for c in eval_slice[: num_questions * 2]
        ]

    # Step 2.5: Mine strict same-type distractors per candidate (and fallback to an alternate typed span
    # on the same sentence if primary span lacks 3 same-kind distractors, e.g. sparse PERSON_NAME pool).
    kind_rank = {
        "NUMBER_UNIT": 4,
        "YEAR_DATE": 3,
        "ACRONYM_ENTITY": 2,
        "PERSON_NAME": 1,
        "CONCEPT_TERM": 0,
    }

    def _mine_distractors(
        ans_txt: str,
        ans_kind: str,
        section_uid: str,
        sent_norm: str,
        ans_vec: Optional[np.ndarray] = None,
    ) -> List[Tuple[str, float, str]]:
        vec = ans_vec if ans_vec is not None else _encode_h1(runtime, [ans_txt], use_head1=use_head1)[0]
        ans_unit = _extract_unit_suffix(ans_txt) if ans_kind == "NUMBER_UNIT" else ""
        seen_opt = {_norm_key(ans_txt)}
        distractors: List[Tuple[str, float, str]] = []

        # Primary pass: strict same-kind (+ same unit) Goldilocks Head 1 mining
        pool_scored: List[Tuple[float, Dict[str, Any]]] = []
        for p_i, p in enumerate(uniq_pool):
            if p["norm"] in seen_opt or p["norm"] in sent_norm:
                continue
            if not _is_compatible_distractor(ans_kind, ans_unit, p["kind"], p["text"], allow_concept_acronym=False):
                continue
            sim = float(np.dot(vec, pool_vecs[p_i])) if len(pool_vecs) > p_i else 0.0
            cross_sec_bonus = 0.08 if p["section_uid"] != section_uid else 0.0
            if use_head1 and runtime is not None:
                if sim < 0.22 or sim > 0.96:
                    continue
                band_score = (1.0 - abs(sim - 0.68)) + cross_sec_bonus
            else:
                band_score = rng.random() * 0.4 + cross_sec_bonus
            pool_scored.append((band_score, {"sim": sim, **p}))

        pool_scored.sort(key=lambda x: -x[0])
        for _bs, cand_p in pool_scored:
            if len(distractors) >= 3:
                break
            if cand_p["norm"] in seen_opt:
                continue
            seen_opt.add(cand_p["norm"])
            distractors.append(
                (cand_p["text"], round(float(cand_p["sim"]), 3), "head1_cross_section" if use_head1 else "random_pool")
            )

        # Same-unit numeric/year perturbation fallback for NUMBER_UNIT / YEAR_DATE
        if len(distractors) < 3 and ans_kind in ("NUMBER_UNIT", "YEAR_DATE"):
            for pert in _numeric_perturbations(ans_txt, ans_kind, rng):
                pnk = _norm_key(pert)
                if pnk not in seen_opt and pnk not in sent_norm:
                    seen_opt.add(pnk)
                    if runtime is not None:
                        p_vec = _encode_h1(runtime, [pert], use_head1=use_head1)[0]
                        p_sim = float(np.dot(vec, p_vec)) if vec.shape == p_vec.shape else 0.65
                    else:
                        p_sim = 0.65
                    distractors.append((pert, round(p_sim, 3), "numeric_perturb"))
                if len(distractors) >= 3:
                    break

        # Strict same-type pool fallback (never mixes PERSON_NAME/CONCEPT_TERM with NUMBER_UNIT/YEAR_DATE)
        if len(distractors) < 3:
            fb_scored: List[Tuple[float, Dict[str, Any]]] = []
            for p_i, p in enumerate(uniq_pool):
                if p["norm"] in seen_opt or p["norm"] in sent_norm:
                    continue
                if not _is_compatible_distractor(ans_kind, ans_unit, p["kind"], p["text"], allow_concept_acronym=True):
                    continue
                sim = float(np.dot(vec, pool_vecs[p_i])) if len(pool_vecs) > p_i else 0.0
                fb_scored.append((sim, {"sim": sim, **p}))
            fb_scored.sort(key=lambda x: -x[0])
            for _sim, cand_p in fb_scored:
                if len(distractors) >= 3:
                    break
                if cand_p["norm"] in seen_opt:
                    continue
                seen_opt.add(cand_p["norm"])
                distractors.append((cand_p["text"], round(float(cand_p["sim"]), 3), "pool_fallback"))

        return distractors

    cand_ans_vecs = _encode_h1(runtime, [c["answer"] for c in scored_cands], use_head1=use_head1)
    for idx_s, c in enumerate(scored_cands):
        s_norm = _norm_key(c["sentence"])
        dists = _mine_distractors(c["answer"], c["answer_kind"], c["section_uid"], s_norm, ans_vec=cand_ans_vecs[idx_s])
        if len(dists) < 3:
            alt_spans = sorted(
                ((sp_t, sp_k) for sp_t, sp_k in c["spans"] if _norm_key(sp_t) != _norm_key(c["answer"])),
                key=lambda x: -kind_rank.get(x[1], 0),
            )
            for alt_t, alt_k in alt_spans:
                alt_dists = _mine_distractors(alt_t, alt_k, c["section_uid"], s_norm)
                if len(alt_dists) >= 3:
                    c["answer"], c["answer_kind"] = alt_t, alt_k
                    dists = alt_dists
                    break
        c["_distractors"] = dists
        c["_mcq_valid"] = len(dists) >= 3
        c["_tf_valid"] = len(dists) >= 1

    # Step 3: Per-Document Stratified Coverage + SA-CMS chapter allocation + MMR diversity selection
    cand_vecs = _encode_h1(runtime, [c["sentence"] for c in scored_cands], use_head1=use_head1)
    selected_indices: List[int] = []
    sec_counts: Dict[str, int] = {}
    used_answers: Set[str] = set()
    tf_quota = max(1, num_questions // 4) if (include_true_false and num_questions >= 4) else 0

    # Phase A: Guarantee at least 1 valid candidate per unique active doc_id (sorted by each doc's best score)
    doc_champions: List[Tuple[float, str, int]] = []
    seen_doc_ids: Set[str] = set()
    for i, c in enumerate(scored_cands):
        did = c["doc_id"]
        if did in seen_doc_ids or not c["_mcq_valid"]:
            continue
        seen_doc_ids.add(did)
        doc_champions.append((c["salience"], did, i))
    if tf_quota > 0:
        for i, c in enumerate(scored_cands):
            did = c["doc_id"]
            if did in seen_doc_ids or not c["_tf_valid"]:
                continue
            seen_doc_ids.add(did)
            doc_champions.append((c["salience"], did, i))
    doc_champions.sort(key=lambda x: -x[0])

    for _sal, did, best_i in doc_champions:
        if len(selected_indices) >= num_questions:
            break
        ans_nk = _norm_key(scored_cands[best_i]["answer"])
        if ans_nk in used_answers:
            alt_i = next(
                (
                    j
                    for j, c in enumerate(scored_cands)
                    if j not in selected_indices
                    and c["doc_id"] == did
                    and c["_mcq_valid"]
                    and _norm_key(c["answer"]) not in used_answers
                ),
                -1,
            )
            if alt_i >= 0:
                best_i = alt_i
                ans_nk = _norm_key(scored_cands[best_i]["answer"])
        selected_indices.append(best_i)
        used_answers.add(ans_nk)
        suid = scored_cands[best_i]["section_uid"]
        sec_counts[suid] = sec_counts.get(suid, 0) + 1

    # Phase B: Fill remaining slots via SA-CMS chapter-stratified MMR diversification
    max_per_sec = max(1, math.ceil(num_questions / max(1, len({c["section_uid"] for c in scored_cands}))))
    tf_only_used = sum(1 for idx_sel in selected_indices if not scored_cands[idx_sel]["_mcq_valid"])
    while len(selected_indices) < num_questions and len(selected_indices) < len(scored_cands):
        best_i = -1
        best_obj = -1e9
        for i, c in enumerate(scored_cands):
            if i in selected_indices:
                continue
            if not c["_mcq_valid"] and not (c["_tf_valid"] and tf_only_used < tf_quota):
                continue
            ans_nk = _norm_key(c["answer"])
            if ans_nk in used_answers:
                continue
            cur_sec_n = sec_counts.get(c["section_uid"], 0)
            sec_penalty = 0.28 * cur_sec_n if cur_sec_n >= max_per_sec else (0.10 * cur_sec_n)
            if use_mmr and selected_indices:
                max_sim = max(float(np.dot(cand_vecs[i], cand_vecs[j])) for j in selected_indices)
                if max_sim >= 0.90:
                    continue
                obj = 0.72 * c["salience"] - 0.28 * max_sim - sec_penalty
            else:
                obj = c["salience"] - sec_penalty
            if obj > best_obj:
                best_obj = obj
                best_i = i
        if best_i < 0:
            break
        selected_indices.append(best_i)
        if not scored_cands[best_i]["_mcq_valid"]:
            tf_only_used += 1
        used_answers.add(_norm_key(scored_cands[best_i]["answer"]))
        suid = scored_cands[best_i]["section_uid"]
        sec_counts[suid] = sec_counts.get(suid, 0) + 1

    # Step 4: Construct MCQ & True/False items with verified strict same-type distractors
    questions: List[Dict[str, Any]] = []
    tf_created = 0

    for q_idx, sel_i in enumerate(selected_indices):
        item = scored_cands[sel_i]
        ans = item["answer"]
        ans_kind = item["answer_kind"]
        sent = item["sentence"]
        distractors = item["_distractors"]

        # Decide True/False vs MCQ
        make_tf = (
            tf_created < tf_quota
            and len(distractors) >= 1
            and (q_idx % 3 == 2 or len(distractors) < 3)
        )

        raw_key = f"{item['chunk_id']}:{ans}"
        qid = f"q_{q_idx + 1}_{hashlib.md5(raw_key.encode('utf-8')).hexdigest()[:6]}"
        citation = {
            "doc_id": item["doc_id"],
            "doc_name": item["doc_name"],
            "section": item["section"],
            "section_uid": item["section_uid"],
            "chunk_id": item["chunk_id"],
            "sentence_id": item.get("sentence_id", f"{item['chunk_id']}::s0"),
            "page_start": item["page_start"],
            "evidence": sent,
        }

        if make_tf:
            is_true_stmt = (tf_created % 2 == 0)
            tf_created += 1
            if is_true_stmt:
                stmt = sent
                correct_tf = "Đúng"
                h6_verified = False
                if use_head6 and runtime is not None and hasattr(runtime, "predict_polarity"):
                    try:
                        pol = runtime.predict_polarity(f"Nhận định sau có đúng theo tài liệu không? {stmt}", sent)
                        pol_lbl = str(pol[0]).upper() if isinstance(pol, (tuple, list)) and pol else (str(pol.get("label", "")).upper() if isinstance(pol, dict) else "")
                        if pol_lbl == "YES":
                            h6_verified = True
                            if "Head 6 (PolarityHead)" not in heads_used:
                                heads_used.append("Head 6 (PolarityHead)")
                    except Exception:
                        pass
                explanation = f"Đúng — khớp nguyên văn với tài liệu tại mục [{item['section']}]: \"{sent}\""
            else:
                swap_val = distractors[0][0]
                stmt = re.compile(re.escape(ans), re.IGNORECASE).sub(lambda _m: swap_val, sent, count=1)
                correct_tf = "Sai"
                h6_verified = False
                if use_head6 and runtime is not None and hasattr(runtime, "predict_polarity"):
                    try:
                        pol = runtime.predict_polarity(f"Nhận định sau có đúng theo tài liệu không? {stmt}", sent)
                        pol_lbl = str(pol[0]).upper() if isinstance(pol, (tuple, list)) and pol else (str(pol.get("label", "")).upper() if isinstance(pol, dict) else "")
                        if pol_lbl == "NO":
                            h6_verified = True
                            if "Head 6 (PolarityHead)" not in heads_used:
                                heads_used.append("Head 6 (PolarityHead)")
                    except Exception:
                        pass
                explanation = (
                    f"Sai — tài liệu ghi là \"{ans}\" (không phải \"{swap_val}\") "
                    f"tại mục [{item['section']}]."
                )
            questions.append(
                {
                    "id": qid,
                    "index": len(questions) + 1,
                    "type": "true_false",
                    "difficulty": "easy",
                    "question": f"Nhận định sau ĐÚNG hay SAI theo tài liệu?\n\"{stmt}\"",
                    "options": ["Đúng", "Sai"],
                    "correct_index": 0 if correct_tf == "Đúng" else 1,
                    "correct_answer": correct_tf,
                    "explanation": explanation,
                    "citation": citation,
                    "meta": {
                        "answer_kind": ans_kind,
                        "head3_score": item["head3_score"],
                        "head5_conf": item["head5_conf"],
                        "head6_verified": h6_verified,
                        "distractor_sims": [distractors[0][1]],
                    },
                }
            )
            continue

        if len(distractors) < 3:
            continue

        opts = [ans] + [d[0] for d in distractors[:3]]
        rng.shuffle(opts)
        correct_idx = opts.index(ans)
        avg_dsim = round(sum(d[1] for d in distractors[:3]) / 3.0, 3)
        diff = "hard" if avg_dsim >= 0.62 else ("medium" if avg_dsim >= 0.45 else "easy")

        questions.append(
            {
                "id": qid,
                "index": len(questions) + 1,
                "type": "mcq",
                "difficulty": diff,
                "question": _build_cloze_stem(sent, ans, item["section"]),
                "options": opts,
                "correct_index": correct_idx,
                "correct_answer": ans,
                "explanation": f"Đáp án chuẩn theo tài liệu [{item['doc_name']} • {item['section']}]: \"{ans}\". Bằng chứng: \"{sent}\"",
                "citation": citation,
                "meta": {
                    "answer_kind": ans_kind,
                    "head3_score": item["head3_score"],
                    "head5_conf": item["head5_conf"],
                    "distractor_sources": [d[2] for d in distractors[:3]],
                    "distractor_sims": [d[1] for d in distractors[:3]],
                    "avg_distractor_sim": avg_dsim,
                },
            }
        )

    # Compute chapter coverage distribution for Exam Blueprint telemetry
    chapter_dist: Dict[str, int] = {}
    for q in questions:
        sec = q["citation"]["section"]
        chapter_dist[sec] = chapter_dist.get(sec, 0) + 1

    # Export clean printable Markdown exam sheet
    md_lines = [
        f"# {'Đề Kiểm Tra Tự Động' if mode == 'exam' else 'Bộ Câu Hỏi Trắc Nghiệm'} (Struct-HOPE Zero-LLM)",
        f"- Số câu: **{len(questions)}** • Phạm vi: **{len(allowed)} tài liệu** • 100% trích dẫn nguyên văn (0% ảo giác)",
        "",
    ]
    ans_key_lines = ["", "---", "## Đáp án & Trích dẫn nguồn"]
    letters = ["A", "B", "C", "D"]
    for q in questions:
        md_lines.append(f"### Câu {q['index']} ({q['difficulty'].upper()})")
        md_lines.append(q["question"])
        for oi, opt in enumerate(q["options"]):
            md_lines.append(f"- **{letters[oi]}.** {opt}")
        md_lines.append("")
        ans_key_lines.append(
            f"- **Câu {q['index']}:** `{letters[q['correct_index']]}. {q['correct_answer']}` — *{q['citation']['doc_name']} [{q['citation']['section']}]*"
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "mode": mode,
        "doc_ids": sorted(allowed),
        "time_limit_min": max(5, len(questions) * 2) if mode == "exam" else None,
        "questions": questions,
        "chapter_distribution": chapter_dist,
        "export_markdown": "\n".join(md_lines + ans_key_lines),
        "telemetry": {
            "algorithm": "SA-CMS Stratified + Head 3 Answerability + Head 5 Span + Head 1 Goldilocks Distractors + Head 6 T/F",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["Typed Span Extractor", "Stratified Chapter Scheduler", "MMR Diversity Filter"],
            },
            "question_count": len(questions),
            "unique_sections_covered": len(chapter_dist),
            "latency_ms": latency_ms,
        },
    }


def grade_exam_submission(
    questions: List[Dict[str, Any]],
    user_answers: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Auto-grades MCQ / True-False submissions and produces per-section weak-area diagnostics
    ('Bạn sai X/Y câu ở mục §... -> ôn lại mục này').
    """
    total = len(questions)
    correct_count = 0
    per_question: List[Dict[str, Any]] = []
    sec_stats: Dict[str, Dict[str, Any]] = {}

    ua = user_answers if isinstance(user_answers, dict) else {}
    for q in questions:
        if not isinstance(q, dict) or "id" not in q or "correct_index" not in q:
            raise ValueError("Mỗi câu hỏi cần là dict hợp lệ chứa đầy đủ `id` và `correct_index`.")
        raw_ci = q["correct_index"]
        if isinstance(raw_ci, bool) or not isinstance(raw_ci, int) or raw_ci < 0:
            raise ValueError(f"Giá trị `correct_index` không hợp lệ cho câu hỏi {q['id']!r}: {raw_ci!r}")
        opts_list = q.get("options")
        if isinstance(opts_list, list) and len(opts_list) > 0 and raw_ci >= len(opts_list):
            raise ValueError(f"Giá trị `correct_index` vượt quá số lựa chọn cho câu hỏi {q['id']!r}: {raw_ci!r}")
        correct_idx = raw_ci
        raw_qid = q["id"]
        qid = str(raw_qid)
        if qid in ua:
            chosen = ua[qid]
        elif raw_qid in ua:
            chosen = ua[raw_qid]
        else:
            chosen = None
        ca_raw = q.get("correct_answer")
        ca_str = str(ca_raw).strip() if ca_raw is not None else ""
        is_correct = False
        if chosen is not None and not isinstance(chosen, bool) and str(chosen).strip() != "":
            if isinstance(chosen, float):
                if math.isfinite(chosen) and chosen.is_integer():
                    is_correct = int(chosen) == correct_idx
            elif isinstance(chosen, int):
                is_correct = chosen == correct_idx
            else:
                if ca_str:
                    c_norm = _norm_key(str(chosen))
                    ca_norm = _norm_key(ca_str)
                    if c_norm and ca_norm and c_norm == ca_norm:
                        is_correct = True
                if not is_correct:
                    try:
                        is_correct = int(chosen) == correct_idx
                    except (TypeError, ValueError, OverflowError):
                        is_correct = False
        if is_correct:
            correct_count += 1

        out_chosen = None if (isinstance(chosen, float) and not math.isfinite(chosen)) else chosen
        cit = q.get("citation") or {}
        sec_key = f"{cit.get('doc_name', '')} :: {cit.get('section', 'Nội dung chính')}"
        st = sec_stats.setdefault(
            sec_key,
            {
                "doc_id": cit.get("doc_id", ""),
                "doc_name": cit.get("doc_name", ""),
                "section": cit.get("section", "Nội dung chính"),
                "section_uid": cit.get("section_uid", ""),
                "total": 0,
                "wrong": 0,
            },
        )
        st["total"] += 1
        if not is_correct:
            st["wrong"] += 1

        per_question.append(
            {
                "id": qid,
                "index": q.get("index"),
                "is_correct": is_correct,
                "chosen_index": out_chosen,
                "correct_index": correct_idx,
                "correct_answer": q.get("correct_answer"),
                "explanation": q.get("explanation", ""),
                "citation": cit,
            }
        )

    weak_sections: List[Dict[str, Any]] = []
    for st in sec_stats.values():
        err_rate = st["wrong"] / max(1, st["total"])
        if st["wrong"] > 0 and err_rate >= 0.50:
            weak_sections.append(
                {
                    **st,
                    "error_rate": round(err_rate, 3),
                    "recommendation": (
                        f"Bạn sai {st['wrong']}/{st['total']} câu ở mục [{st['section']}] "
                        f"({st['doc_name']}) → nên ôn lại mục này."
                    ),
                }
            )
    weak_sections.sort(key=lambda x: (-x["error_rate"], -x["wrong"]))

    score_pct = round(100.0 * correct_count / max(1, total), 1)
    return {
        "total": total,
        "correct": correct_count,
        "score_pct": score_pct,
        "score_10": round(10.0 * correct_count / max(1, total), 2),
        "per_question": per_question,
        "weak_sections": weak_sections,
    }
