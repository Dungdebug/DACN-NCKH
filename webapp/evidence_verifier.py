"""
Internal 5-Level Evidence Verification Layer (Section 7 & Section 8).

100% local & deterministic — zero external LLM, API, or cloud AI calls.
Evaluates every retrieved passage before answer synthesis and classifies it into:
  1. `direct_answer` : directly answers the user's question with grounded textual proof
  2. `supporting`    : provides related context/background supporting a direct answer
  3. `weak`          : low relevance or partial keyword overlap only
  4. `irrelevant`    : off-topic, TOC/noise only, or outside allowed_doc_ids
  5. `contradictory` : conflicts in numbers/units or regulatory polarity with another evidence span

If no passage reaches `direct_answer`, synthesis is halted and the exact Section-8
refusal message is returned so the system never hallucinates or stitches unrelated chunks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


STANDARD_REFUSAL_MESSAGE = (
    "Không tìm thấy nội dung đủ căn cứ để trả lời câu hỏi này trong các tài liệu hiện đang hoạt động."
)

_STOPWORDS = frozenset({
    # Vietnamese question & function words
    "la", "gi", "nhu", "the", "nao", "cho", "toi", "minh", "em", "ban", "hoi", "biet", "hay",
    "xin", "vui", "long", "cua", "cac", "nhung", "mot", "nhieu", "trong", "ngoai", "tren", "duoi",
    "ve", "voi", "va", "hoac", "hay", "nhung", "ma", "thi", "de", "duoc", "bi", "co", "khong",
    "da", "dang", "se", "tu", "den", "tai", "theo", "vi", "do", "boi", "nen", "neu", "khi",
    "nay", "do", "kia", "day", "ay", "no", "chung", "ta", "ho", "nguoi", "cai", "viec", "su",
    "tat", "ca", "toan", "bo", "het", "chi", "tiet", "tom", "tat", "trinh", "bay", "neu", "giai",
    "thich", "phan", "tich", "liet", "ke", "gom", "bao", "nhieu", "sao", "dau", "luc", "may",
    "chuong", "muc", "phan", "trang", "tai", "lieu", "file", "bai", "doan", "noi", "dung",
    # English question & function words
    "what", "which", "who", "whom", "where", "when", "why", "how", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could", "will",
    "would", "shall", "should", "may", "might", "the", "and", "for", "with", "that", "this",
    "from", "into", "about", "of", "in", "on", "at", "to", "by", "as", "an", "or", "if",
    "explain", "describe", "list", "show", "give", "tell", "me", "all", "full", "section", "chapter",
})

_NUMERIC_QUERY_CUES = (
    "bao nhieu", "may ", "nam nao", "thoi gian nao", "khi nao", "ngay nao", "thang nao",
    "ty le", "phan tram", "so luong", "kich thuoc", "chi phi", "gia bao nhieu", "diem toi thieu",
    "how many", "how much", "what year", "when was", "when did", "percentage", "ratio", "number of",
)

_DEFINITION_QUERY_CUES = (
    "la gi", "khai niem", "dinh nghia", "duoc hieu", "co nghia la", "ban chat",
    "what is", "define", "definition", "meaning of",
)

_DEFINITION_TEXT_CUES = (
    "la ", "duoc hieu la", "duoc dinh nghia", "la he thong", "la khoa hoc", "la qua trinh",
    "la phuong phap", "la mot ", "la hinh thai", "la tong the", "nghien cuu", "bao gom",
    "is a ", "is the ", "defined as", "refers to", "means ",
)

_TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$")
_NUM_UNIT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|phần\s*trăm|năm|ngày|tháng|tuần|giờ|phút|tín\s*chỉ|điểm|triệu|tỷ|nghìn|"
    r"gb|mb|kb|ms|tokens?|layers?|params?|parameters?|m\b|b\b|k\b)",
    flags=re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-3]\d)\b")
_AFFIRM_RULE_RE = re.compile(r"\b(?:bắt\s+buộc|phải\s+|được\s+phép|cho\s+phép|must\s+|required|mandatory)\b", flags=re.IGNORECASE)
_NEGATE_RULE_RE = re.compile(r"\b(?:không\s+bắt\s+buộc|không\s+được|nghiêm\s+cấm|cấm\s+|miễn\s+|must\s+not|prohibited|forbidden|not\s+required)\b", flags=re.IGNORECASE)


def _strip_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s


def _norm_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", _strip_accents((text or "").lower())) if len(t) >= 2 or t.isdigit()]


def _diacritic_tokens(text: str) -> Set[str]:
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    return {t for t in re.findall(r"[^\W_]{2,}", nfc) if not t.isascii()}


def _content_tokens(text: str) -> List[str]:
    return [t for t in _norm_tokens(text) if t not in _STOPWORDS]


def _bigrams(tokens: Sequence[str]) -> Set[str]:
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _is_toc_or_noise(text: str) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return True
    toc_lines = sum(1 for ln in lines if _TOC_LINE_RE.search(ln))
    if toc_lines >= max(2, int(len(lines) * 0.55)):
        return True
    alpha_chars = sum(ch.isalpha() for ch in text)
    return alpha_chars < 18


@dataclass
class EvidenceAssessment:
    """Verification judgment for a single retrieved passage."""

    chunk_id: str
    doc_id: str
    doc_name: str
    section: str
    page_number: int
    label: str  # direct_answer | supporting | weak | irrelevant | contradictory
    evidence_score: float
    retrieval_score: float
    keyword_coverage: float
    subject_coverage: float
    bigram_coverage: float
    matched_terms: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "section": self.section,
            "page_number": self.page_number,
            "label": self.label,
            "evidence_score": round(float(self.evidence_score), 4),
            "retrieval_score": round(float(self.retrieval_score), 4),
            "keyword_coverage": round(float(self.keyword_coverage), 4),
            "subject_coverage": round(float(self.subject_coverage), 4),
            "bigram_coverage": round(float(self.bigram_coverage), 4),
            "matched_terms": list(self.matched_terms[:12]),
            "reason": self.reason,
        }


@dataclass
class VerificationResult:
    """Output of the internal 5-level Evidence Verification Layer."""

    should_answer: bool
    refusal_message: str
    confidence: float
    selected_hits: List[Tuple[Any, float]]
    assessments: List[EvidenceAssessment]
    contradictions: List[Dict[str, Any]]
    summary_counts: Dict[str, int]
    verify_ms: float

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "should_answer": self.should_answer,
            "confidence": round(float(self.confidence), 4),
            "counts": dict(self.summary_counts),
            "contradictions": list(self.contradictions),
            "verify_ms": round(float(self.verify_ms), 2),
            "top_assessments": [a.to_dict() for a in self.assessments[:8]],
        }


class EvidenceVerifier:
    """
    Internal deterministic 5-level evidence verifier.
    Distinguishes direct evidence from loosely related passages, enforces document scope,
    detects cross-passage contradictions, and gates synthesis with the standard refusal rule.
    """

    @staticmethod
    def _extract_chunk_fields(chunk: Any) -> Dict[str, Any]:
        if isinstance(chunk, dict):
            return {
                "chunk_id": str(chunk.get("chunk_id") or chunk.get("segment_id") or ""),
                "doc_id": str(chunk.get("doc_id") or chunk.get("document_id") or ""),
                "doc_name": str(chunk.get("doc_name") or ""),
                "section": str(chunk.get("section") or chunk.get("heading") or ""),
                "heading_path": str(chunk.get("heading_path") or chunk.get("section_path") or ""),
                "page_number": int(chunk.get("page_number") or 0),
                "text": str(chunk.get("text") or chunk.get("original_content") or ""),
            }
        return {
            "chunk_id": str(getattr(chunk, "chunk_id", "") or ""),
            "doc_id": str(getattr(chunk, "doc_id", "") or ""),
            "doc_name": str(getattr(chunk, "doc_name", "") or ""),
            "section": str(getattr(chunk, "section", "") or ""),
            "heading_path": str(getattr(chunk, "section_path", "") or getattr(chunk, "heading_path", "") or ""),
            "page_number": int(getattr(chunk, "page_number", 0) or 0),
            "text": str(getattr(chunk, "text", "") or ""),
        }

    @classmethod
    def _detect_contradictions(
        cls,
        verified_items: List[Tuple[EvidenceAssessment, Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Detects numeric/unit and regulatory-polarity contradictions across verified passages."""
        contradictions: List[Dict[str, Any]] = []
        pool = verified_items[:8]
        for i in range(len(pool)):
            a_ass, a_f = pool[i]
            if a_ass.label not in ("direct_answer", "supporting"):
                continue
            a_toks = set(_content_tokens(f"{a_f['section']} {a_f['text']}"))
            a_nums = _NUM_UNIT_RE.findall(a_f["text"])
            a_aff = bool(_AFFIRM_RULE_RE.search(a_f["text"]))
            a_neg = bool(_NEGATE_RULE_RE.search(a_f["text"]))

            for j in range(i + 1, len(pool)):
                b_ass, b_f = pool[j]
                if b_ass.label not in ("direct_answer", "supporting"):
                    continue
                if a_f["chunk_id"] == b_f["chunk_id"]:
                    continue
                b_toks = set(_content_tokens(f"{b_f['section']} {b_f['text']}"))
                shared = a_toks & b_toks
                if len(shared) < 3:
                    continue

                # 1. Numeric/unit mismatch on same unit for overlapping subject
                b_nums = _NUM_UNIT_RE.findall(b_f["text"])
                num_conflict = None
                if a_nums and b_nums:
                    a_by_unit: Dict[str, Set[str]] = {}
                    for val, unit in a_nums:
                        u = _strip_accents(unit.lower()).strip()
                        a_by_unit.setdefault(u, set()).add(val.replace(",", "."))
                    for val, unit in b_nums:
                        u = _strip_accents(unit.lower()).strip()
                        v = val.replace(",", ".")
                        if u in a_by_unit and v not in a_by_unit[u]:
                            # Require at least one shared term matching the query
                            if set(a_ass.matched_terms) & set(b_ass.matched_terms):
                                a_val = sorted(a_by_unit[u])[0]
                                num_conflict = f"Mâu thuẫn số liệu ({a_val} {unit} vs {v} {unit})"
                                break

                if num_conflict:
                    contradictions.append({
                        "type": "numeric_conflict",
                        "detail": num_conflict,
                        "source_a": f"{a_f['doc_name']} ({a_f['section']})",
                        "source_b": f"{b_f['doc_name']} ({b_f['section']})",
                        "chunk_a": a_f["chunk_id"],
                        "chunk_b": b_f["chunk_id"],
                    })
                    b_ass.label = "contradictory"
                    b_ass.reason = num_conflict
                    continue

                # 2. Affirmative vs negative regulatory conflict across different documents/sections
                b_aff = bool(_AFFIRM_RULE_RE.search(b_f["text"]))
                b_neg = bool(_NEGATE_RULE_RE.search(b_f["text"]))
                if (a_f["doc_id"] != b_f["doc_id"] or a_f["section"] != b_f["section"]) and (
                    (a_aff and not a_neg and b_neg and not b_aff)
                    or (a_neg and not a_aff and b_aff and not b_neg)
                ):
                    if len(set(a_ass.matched_terms) & set(b_ass.matched_terms)) >= 2:
                        detail = "Mâu thuẫn quy định khẳng định / phủ định giữa hai nguồn tài liệu"
                        contradictions.append({
                            "type": "polarity_conflict",
                            "detail": detail,
                            "source_a": f"{a_f['doc_name']} ({a_f['section']})",
                            "source_b": f"{b_f['doc_name']} ({b_f['section']})",
                            "chunk_a": a_f["chunk_id"],
                            "chunk_b": b_f["chunk_id"],
                        })
                        b_ass.label = "contradictory"
                        b_ass.reason = detail

                if len(contradictions) >= 3:
                    return contradictions
        return contradictions

    @classmethod
    def verify(
        cls,
        query: str,
        hits: Sequence[Tuple[Any, float]],
        *,
        allowed_doc_ids: Optional[Set[str]] = None,
        subject: str = "",
        intent: str = "lookup",
        section_scoped: bool = False,
        overview_mode: bool = False,
    ) -> VerificationResult:
        t0 = time.perf_counter()
        counts = {
            "direct_answer": 0,
            "supporting": 0,
            "weak": 0,
            "irrelevant": 0,
            "contradictory": 0,
        }

        if not hits:
            return VerificationResult(
                should_answer=False,
                refusal_message=STANDARD_REFUSAL_MESSAGE,
                confidence=0.0,
                selected_hits=[],
                assessments=[],
                contradictions=[],
                summary_counts=counts,
                verify_ms=(time.perf_counter() - t0) * 1000.0,
            )

        q_norm = _strip_accents((query or "").lower())
        q_content = _content_tokens(query)
        q_content_set = set(q_content)
        q_diac = _diacritic_tokens(query)
        q_bigrams = _bigrams(q_content)

        subj_tokens = _content_tokens(subject) if subject else []
        subj_set = set(subj_tokens) if subj_tokens else q_content_set
        subj_bigrams = _bigrams(subj_tokens) if len(subj_tokens) >= 2 else q_bigrams

        is_numeric_q = any(cue in q_norm for cue in _NUMERIC_QUERY_CUES)
        is_def_q = any(cue in q_norm for cue in _DEFINITION_QUERY_CUES)

        raw_pairs: List[Tuple[EvidenceAssessment, Dict[str, Any], Tuple[Any, float]]] = []
        max_ret_score = max((float(sc) for _, sc in hits), default=1.0) or 1.0

        for chunk, ret_score in hits:
            f = cls._extract_chunk_fields(chunk)
            text = f["text"]
            sec_combo = f"{f['section']} {f['heading_path']}".strip()
            full_combo = f"{sec_combo} {text}"

            # Scope enforcement (never leak inactive or other-user docs)
            if allowed_doc_ids is not None and f["doc_id"] and f["doc_id"] not in allowed_doc_ids:
                ass = EvidenceAssessment(
                    chunk_id=f["chunk_id"],
                    doc_id=f["doc_id"],
                    doc_name=f["doc_name"],
                    section=f["section"],
                    page_number=f["page_number"],
                    label="irrelevant",
                    evidence_score=0.0,
                    retrieval_score=float(ret_score),
                    keyword_coverage=0.0,
                    subject_coverage=0.0,
                    bigram_coverage=0.0,
                    reason="Ngoài phạm vi tài liệu đang hoạt động.",
                )
                raw_pairs.append((ass, f, (chunk, float(ret_score))))
                continue

            if _is_toc_or_noise(text):
                ass = EvidenceAssessment(
                    chunk_id=f["chunk_id"],
                    doc_id=f["doc_id"],
                    doc_name=f["doc_name"],
                    section=f["section"],
                    page_number=f["page_number"],
                    label="irrelevant",
                    evidence_score=0.05,
                    retrieval_score=float(ret_score),
                    keyword_coverage=0.0,
                    subject_coverage=0.0,
                    bigram_coverage=0.0,
                    reason="Chỉ là mục lục hoặc đoạn quá ngắn không mang nội dung.",
                )
                raw_pairs.append((ass, f, (chunk, float(ret_score))))
                continue

            c_tokens = _norm_tokens(full_combo)
            c_token_set = set(c_tokens)
            sec_token_set = set(_norm_tokens(sec_combo))
            c_diac = _diacritic_tokens(full_combo)
            c_bigrams = _bigrams(_content_tokens(full_combo))
            text_norm = _strip_accents(text.lower())

            matched_terms = sorted(q_content_set & c_token_set) if q_content_set else []
            kw_cov = len(matched_terms) / max(1, len(q_content_set)) if q_content_set else 0.0

            subj_matched = subj_set & c_token_set if subj_set else set()
            subj_cov = len(subj_matched) / max(1, len(subj_set)) if subj_set else kw_cov

            sec_subj_cov = len(subj_set & sec_token_set) / max(1, len(subj_set)) if subj_set else 0.0
            bg_cov = len(subj_bigrams & c_bigrams) / max(1, len(subj_bigrams)) if subj_bigrams else kw_cov

            # Diacritic fidelity check for accented Vietnamese queries
            diac_match_ratio = 1.0
            if q_diac:
                q_diac_content = {w for w in q_diac if _strip_accents(w) not in _STOPWORDS}
                if q_diac_content:
                    diac_match_ratio = len(q_diac_content & c_diac) / len(q_diac_content)

            # Intent alignment check
            intent_bonus = 0.0
            intent_penalty = 0.0
            if is_numeric_q:
                has_num = bool(_NUM_UNIT_RE.search(text) or _YEAR_RE.search(text) or re.search(r"\b\d+(?:[.,]\d+)?\b", text))
                if has_num:
                    intent_bonus += 0.14
                else:
                    intent_penalty += 0.22
            if is_def_q:
                if any(cue in text_norm for cue in _DEFINITION_TEXT_CUES) or sec_subj_cov >= 0.50:
                    intent_bonus += 0.10

            # Exact subject phrase presence bonus (also covers bare short-phrase queries when subject is empty)
            phrase_bonus = 0.0
            phrase_target = subject if (subject and len(subject) >= 4) else (query.strip() if 2 <= len(q_content) <= 5 else "")
            if phrase_target and len(phrase_target) >= 4:
                subj_norm = _strip_accents(phrase_target.lower())
                if subj_norm in text_norm or subj_norm in _strip_accents(sec_combo.lower()):
                    phrase_bonus += 0.18

            norm_ret = min(1.0, max(0.0, float(ret_score) / max_ret_score))
            ev_score = (
                0.34 * subj_cov
                + 0.22 * kw_cov
                + 0.18 * bg_cov
                + 0.12 * diac_match_ratio
                + 0.14 * norm_ret
                + intent_bonus
                + phrase_bonus
                - intent_penalty
            )
            ev_score = max(0.0, min(1.0, ev_score))

            # Classification into direct_answer / supporting / weak / irrelevant
            if section_scoped or overview_mode:
                # Section/chapter scoped expansion already locked onto user-requested section/document
                if len(text.strip()) >= 25:
                    label = "direct_answer"
                    ev_score = max(ev_score, 0.72)
                    reason = "Thuộc đúng phạm vi chương/mục hoặc tổng quan tài liệu người dùng yêu cầu."
                else:
                    label = "weak"
                    reason = "Đoạn nội dung quá ngắn."
            else:
                has_core_match = (
                    (subj_cov >= 0.50 and (kw_cov >= 0.45 or bg_cov >= 0.34 or phrase_bonus > 0))
                    or (sec_subj_cov >= 0.65 and kw_cov >= 0.35)
                    or (len(q_content_set) == 1 and kw_cov == 1.0 and diac_match_ratio >= 0.50)
                )
                # Guard: numeric questions without any numbers in text cannot be direct_answer alone
                if is_numeric_q and intent_penalty > 0:
                    has_core_match = False

                if has_core_match and ev_score >= 0.44:
                    label = "direct_answer"
                    reason = f"Khớp trực tiếp chủ đề ({int(subj_cov * 100)}%) và từ khóa câu hỏi ({int(kw_cov * 100)}%)."
                elif (subj_cov >= 0.34 or kw_cov >= 0.34) and ev_score >= 0.28:
                    label = "supporting"
                    reason = f"Có ngữ cảnh liên quan một phần (chủ đề {int(subj_cov * 100)}%, từ khóa {int(kw_cov * 100)}%)."
                elif kw_cov >= 0.15 or ev_score >= 0.18:
                    label = "weak"
                    reason = "Liên hệ yếu, không đủ căn cứ trả lời trực tiếp."
                else:
                    label = "irrelevant"
                    reason = "Không chứa từ khóa/chủ đề cốt lõi của câu hỏi."

            ass = EvidenceAssessment(
                chunk_id=f["chunk_id"],
                doc_id=f["doc_id"],
                doc_name=f["doc_name"],
                section=f["section"],
                page_number=f["page_number"],
                label=label,
                evidence_score=ev_score,
                retrieval_score=float(ret_score),
                keyword_coverage=kw_cov,
                subject_coverage=subj_cov,
                bigram_coverage=bg_cov,
                matched_terms=matched_terms,
                reason=reason,
            )
            raw_pairs.append((ass, f, (chunk, float(ret_score))))

        # Run cross-passage contradiction check on direct/supporting items
        contradictions = cls._detect_contradictions([(a, f) for a, f, _ in raw_pairs])

        assessments: List[EvidenceAssessment] = []
        direct_pairs: List[Tuple[EvidenceAssessment, Tuple[Any, float]]] = []
        supporting_pairs: List[Tuple[EvidenceAssessment, Tuple[Any, float]]] = []
        contradictory_pairs: List[Tuple[EvidenceAssessment, Tuple[Any, float]]] = []

        for ass, _, pair in raw_pairs:
            assessments.append(ass)
            counts[ass.label] = counts.get(ass.label, 0) + 1
            if ass.label == "direct_answer":
                direct_pairs.append((ass, pair))
            elif ass.label == "contradictory":
                contradictory_pairs.append((ass, pair))
            elif ass.label == "supporting":
                supporting_pairs.append((ass, pair))

        should_answer = len(direct_pairs) > 0

        if not should_answer:
            return VerificationResult(
                should_answer=False,
                refusal_message=STANDARD_REFUSAL_MESSAGE,
                confidence=max((a.evidence_score for a in assessments), default=0.0) * 0.45,
                selected_hits=[],
                assessments=assessments,
                contradictions=contradictions,
                summary_counts=counts,
                verify_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Keep direct answers first, plus contradictory counterparts (for transparent warning)
        # and at most 2 high-score supporting passages from matching doc/section.
        if not section_scoped and not overview_mode:
            direct_pairs.sort(key=lambda item: (item[0].evidence_score, item[0].retrieval_score), reverse=True)
            supporting_pairs.sort(key=lambda item: (item[0].evidence_score, item[0].retrieval_score), reverse=True)

        selected: List[Tuple[Any, float]] = [pair for _, pair in direct_pairs]
        seen_cids = {ass.chunk_id for ass, _ in direct_pairs}

        for ass, pair in contradictory_pairs:
            if ass.chunk_id not in seen_cids:
                selected.append(pair)
                seen_cids.add(ass.chunk_id)

        if not section_scoped:
            direct_docs = {ass.doc_id for ass, _ in direct_pairs}
            added_sup = 0
            for ass, pair in supporting_pairs:
                if added_sup >= 2:
                    break
                if ass.chunk_id not in seen_cids and (ass.doc_id in direct_docs or ass.evidence_score >= 0.40):
                    selected.append(pair)
                    seen_cids.add(ass.chunk_id)
                    added_sup += 1

        top_conf = max((ass.evidence_score for ass, _ in direct_pairs), default=0.5)
        if contradictions:
            top_conf = max(0.35, top_conf - 0.12)

        return VerificationResult(
            should_answer=True,
            refusal_message="",
            confidence=top_conf,
            selected_hits=selected,
            assessments=assessments,
            contradictions=contradictions,
            summary_counts=counts,
            verify_ms=(time.perf_counter() - t0) * 1000.0,
        )

