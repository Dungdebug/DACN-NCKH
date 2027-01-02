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
import logging
import os
import re
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_LOGGER = logging.getLogger(__name__)
_H3_TELEMETRY_LOCK = threading.Lock()
_H3_TELEMETRY: Dict[str, Any] = {
    "calls": 0,
    "scored_chunks": 0,
    "skipped_section_or_overview": 0,
    "fallback_errors": 0,
    "last_error": None,
}


def get_head3_telemetry() -> Dict[str, Any]:
    """Return thread-safe Head 3 invocation & fallback error telemetry (zero silent failures)."""
    with _H3_TELEMETRY_LOCK:
        snap = dict(_H3_TELEMETRY)
    calls = int(snap["calls"])
    errs = int(snap["fallback_errors"])
    snap["fallback_rate"] = round(errs / max(calls, 1), 6) if calls > 0 else 0.0
    return snap


def reset_head3_telemetry() -> None:
    with _H3_TELEMETRY_LOCK:
        _H3_TELEMETRY["calls"] = 0
        _H3_TELEMETRY["scored_chunks"] = 0
        _H3_TELEMETRY["skipped_section_or_overview"] = 0
        _H3_TELEMETRY["fallback_errors"] = 0
        _H3_TELEMETRY["last_error"] = None


def _get_head3_runtime() -> Any:
    """Lazy loader for trained Head 3 Sentence Relevance & Refusal Gate when `USE_HEAD3_RERANK_REFUSAL=1`."""
    if os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() != "1":
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head3_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception as exc:
        with _H3_TELEMETRY_LOCK:
            _H3_TELEMETRY["fallback_errors"] += 1
            _H3_TELEMETRY["last_error"] = f"runtime_init:{type(exc).__name__}: {exc}"
        _LOGGER.warning("Head 3 runtime initialization failed: %s", exc)
        return None
    return None


def _get_head7_runtime() -> Any:
    """Lazy loader for Struct-HOPE v8/v9 Head 7B + Head 3 v4 6-Signal Sufficiency Gate (`USE_HEAD3_V4` & `USE_HEAD7_TOKEN_INTERACTION`)."""
    raw = os.environ.get("USE_HEAD7_TOKEN_INTERACTION", "1").strip().lower()
    raw_3v4 = os.environ.get("USE_HEAD3_V4", "1").strip().lower()
    if raw in ("0", "false", "no", "off") or raw_3v4 in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.token_interaction_runtime import TokenInteractionRuntime

        if TokenInteractionRuntime.is_enabled():
            return TokenInteractionRuntime.get_instance()
    except Exception:
        return None
    return None


STANDARD_REFUSAL_MESSAGE = (
    "Không tìm thấy nội dung đủ căn cứ để trả lời câu hỏi này trong các tài liệu hiện đang hoạt động."
)

_STOPWORDS = frozenset({
    # Vietnamese question & function words
    # Note: deliberately exclude ambiguous accent-stripped content syllables
    # ("tai"->tài, "ca"->cá, "dung"->dụng, "co"->cơ, "tu"->tự, "do"->do) which are
    # filtered in accented form BEFORE accent-stripping in `_content_tokens`.
    "la", "gi", "nhu", "the", "nao", "cho", "toi", "minh", "em", "ban", "hoi", "biet", "hay",
    "xin", "vui", "long", "cua", "cac", "nhung", "mot", "nhieu", "trong", "ngoai", "tren", "duoi",
    "ve", "voi", "va", "hoac", "ma", "thi", "de", "duoc", "bi", "khong",
    "da", "dang", "se", "den", "theo", "vi", "boi", "nen", "neu", "khi",
    "nay", "kia", "day", "ay", "no", "chung", "ta", "ho", "nguoi", "cai", "viec", "su",
    "tat", "toan", "bo", "het", "chi", "tiet", "tom", "trinh", "bay", "giai",
    "thich", "phan", "tich", "liet", "ke", "gom", "bao", "sao", "dau", "luc", "may",
    "chuong", "muc", "trang", "lieu", "file", "bai", "doan", "noi",
    # English question & function words
    "what", "which", "who", "whom", "where", "when", "why", "how", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "does", "did", "can", "could", "will",
    "would", "shall", "should", "might", "the", "and", "for", "with", "that", "this",
    "from", "into", "about", "of", "in", "on", "at", "to", "by", "as", "an", "or", "if",
    "explain", "describe", "list", "show", "give", "tell", "me", "all", "full", "section", "chapter",
})

# Exact Vietnamese accented function words/phrases stripped BEFORE accent-stripping
# so "tài" (tài chính), "cá" (cá nhân), "dụng" (ứng dụng), "cơ" (cơ chế), "tự" (tự do), "do" are kept.
_VI_ACCENTED_STOP_RE = re.compile(
    r"\b(?:tất\s+cả|tài\s+liệu|nội\s+dung|tại|cả|có|từ|đó|dùng)\b",
    re.IGNORECASE,
)
_ASCII_STOP_PHRASE_RE = re.compile(r"\b(?:tat\s+ca|tai\s+lieu|noi\s+dung)\b", re.IGNORECASE)

_NUMERIC_QUERY_CUES = (
    "bao nhieu", "may ", "nam nao", "thoi gian nao", "khi nao", "ngay nao", "thang nao",
    "ty le", "phan tram", "so luong", "kich thuoc", "chi phi", "gia bao nhieu", "diem toi thieu",
    "how many", "how much", "what year", "when was", "when did", "percentage", "ratio", "number of",
)

# Domain-agnostic VI<->EN technical attribute bridge for cross-lingual multi-turn queries
# (e.g., asking in Vietnamese about an English benchmark entity from the previous turn).
_ACCENTLESS_VI_MARKERS: Tuple[str, ...] = (
    "bao nhieu", "phan tram", "chinh xac", "do tre", "cong suat", "hieu suat",
    "bo nho", "dung luong", "nhiet do", "van toc", "toc do", "tai trong",
    "khoi luong", "phat thai", "chu ky", "tuoi tho", "tac gia", "ho tro",
    "tinh nang", "thap hon", "cao hon", "lon hon", "nho hon", "nhanh hon",
    "cham hon", "la gi", "nhu the nao", "o dau", "khi nao", "tai sao",
    "co phai", "dung khong", "phai khong", "mau do", "cai nay", "cai do",
    "so sanh", "ty le", "ti le", "sai so", "thoi gian", "tin chi", "nam nao",
)
_ACCENTLESS_VI_TOKENS = frozenset({
    "khong", "nhieu", "cua", "nhung", "duoc", "trong", "giua", "thap",
    "chinh", "phan", "tram", "nguoi", "thiet", "phuong", "chuong", "nhanh",
})


def _looks_like_accentless_vi(q_norm: str) -> bool:
    if any(p in q_norm for p in _ACCENTLESS_VI_MARKERS):
        return True
    toks = set(re.findall(r"[a-z]+", q_norm))
    return len(toks & _ACCENTLESS_VI_TOKENS) >= 2


_BILINGUAL_ATTR_BRIDGE: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...]], ...] = (
    (("do chinh xac", "chinh xac", "phan tram", "ty le"), ("accuracy", "precision", "f1", "percent", "%")),
    (("do tre", "thoi gian suy luan", "phan hoi"), ("latency", "inference", "ms", "milliseconds")),
    (("bo nho", "dung luong ram", "vram"), ("memory", "ram", "vram", "footprint", "mb", "gb")),
    (("cong suat", "dien nang"), ("power", "watt", "kw", "mw")),
    (("hieu suat",), ("efficiency", "performance", "%")),
    (("dung luong", "nang luong"), ("capacity", "energy", "kwh", "wh")),
    (("van toc", "toc do"), ("speed", "velocity", "km/h", "m/s", "throughput")),
    (("nhiet do",), ("temperature", "thermal", "mk", "celsius", "°c", "°f", "degrees")),
    (("do sau", "do cao", "quy dao"), ("depth", "altitude", "orbit", "meters", "km")),
    (("tai trong", "suc nang", "khoi luong"), ("weight", "mass", "payload", "lifting", "kg")),
    (("phat thai", "khi thai", "cacbon"), ("carbon", "emission", "emissions", "gco2")),
    (("chu ky", "tuoi tho"), ("cycles", "lifespan", "lifetime")),
    (("tac gia", "nguoi phat trien", "truong nhom"), ("authored", "author", "directs", "developed")),
    (("ho tro", "tinh nang", "rang buoc"), ("supports", "support", "accelerates", "constraints")),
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


_VI_DIAC_CHAR_RE = re.compile(r"[đăâêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]")
_VI_UNIQUE_CHAR_RE = re.compile(r"[đăơưảãạằắẳẵặầấẩẫậẻẽẹềếểễệỉĩịỏõọồốổỗộờớởỡợủũụừứửữựỳýỷỹỵ]")


def _diacritic_tokens(text: str) -> Set[str]:
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    return {t for t in re.findall(r"[^\W_]{2,}", nfc) if not t.isascii()}


def _has_vi_diacritics_text(text: str) -> bool:
    """True only when text actually contains Vietnamese-specific diacritic words (never tripped by 1 EN loanword like `naïve` or `µs`)."""
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    vi_words = {t for t in re.findall(r"[^\W_]{2,}", nfc) if _VI_DIAC_CHAR_RE.search(t)}
    if len(vi_words) >= 3:
        return True
    return len(vi_words) >= 2 and any(_VI_UNIQUE_CHAR_RE.search(w) for w in vi_words)


def _content_tokens(text: str) -> List[str]:
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    cleaned = _VI_ACCENTED_STOP_RE.sub(" ", nfc)
    ascii_cleaned = _ASCII_STOP_PHRASE_RE.sub(" ", _strip_accents(cleaned))
    return [t for t in re.findall(r"[a-z0-9]+", ascii_cleaned) if (len(t) >= 2 or t.isdigit()) and t not in _STOPWORDS]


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
        direct_docs: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detects numeric/unit and regulatory-polarity contradictions across verified passages.
        Records contradictions strictly in metadata (never overwrites `direct_answer` label
        so valid multi-metric passages are never demoted or zeroed).
        """
        contradictions: List[Dict[str, Any]] = []
        pool = verified_items[:8]
        scoped_docs = direct_docs if direct_docs is not None else {
            a.doc_id for a, _ in pool if a.label == "direct_answer" and a.doc_id
        }
        if not scoped_docs:
            return contradictions

        for i in range(len(pool)):
            a_ass, a_f = pool[i]
            if a_ass.label not in ("direct_answer", "supporting"):
                continue
            if a_ass.doc_id not in scoped_docs:
                continue
            a_toks = set(_content_tokens(f"{a_f['section']} {a_f['text']}"))
            a_nums = _NUM_UNIT_RE.findall(a_f["text"])
            a_aff = bool(_AFFIRM_RULE_RE.search(a_f["text"]))
            a_neg = bool(_NEGATE_RULE_RE.search(a_f["text"]))

            for j in range(i + 1, len(pool)):
                b_ass, b_f = pool[j]
                if b_ass.label not in ("direct_answer", "supporting"):
                    continue
                if b_ass.doc_id not in scoped_docs:
                    continue
                if a_f["chunk_id"] == b_f["chunk_id"]:
                    continue
                b_toks = set(_content_tokens(f"{b_f['section']} {b_f['text']}"))
                shared = a_toks & b_toks
                if len(shared) < 5:
                    continue

                # 1. Numeric/unit mismatch only when comparing different documents or matching metric sentences
                b_nums = _NUM_UNIT_RE.findall(b_f["text"])
                shared_query_terms = set(a_ass.matched_terms) & set(b_ass.matched_terms)
                num_conflict = None
                if a_nums and b_nums and a_f["doc_id"] != b_f["doc_id"] and len(shared_query_terms) >= 2 and len(shared) >= 8:
                    a_by_unit: Dict[str, Set[str]] = {}
                    for val, unit in a_nums:
                        u = _strip_accents(unit.lower()).strip()
                        a_by_unit.setdefault(u, set()).add(val.replace(",", "."))
                    for val, unit in b_nums:
                        u = _strip_accents(unit.lower()).strip()
                        v = val.replace(",", ".")
                        if u in a_by_unit and v not in a_by_unit[u]:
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
                    continue

                # 2. Affirmative vs negative regulatory conflict across different documents/sections
                b_aff = bool(_AFFIRM_RULE_RE.search(b_f["text"]))
                b_neg = bool(_NEGATE_RULE_RE.search(b_f["text"]))
                if (a_f["doc_id"] != b_f["doc_id"] or a_f["section"] != b_f["section"]) and (
                    (a_aff and not a_neg and b_neg and not b_aff)
                    or (a_neg and not a_aff and b_aff and not b_neg)
                ):
                    if len(shared_query_terms) >= 2:
                        detail = "Mâu thuẫn quy định khẳng định / phủ định giữa hai nguồn tài liệu"
                        contradictions.append({
                            "type": "polarity_conflict",
                            "detail": detail,
                            "source_a": f"{a_f['doc_name']} ({a_f['section']})",
                            "source_b": f"{b_f['doc_name']} ({b_f['section']})",
                            "chunk_a": a_f["chunk_id"],
                            "chunk_b": b_f["chunk_id"],
                        })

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
        q_is_vi = bool(q_diac) or _looks_like_accentless_vi(q_norm)
        q_bigrams = _bigrams(q_content)

        # Reject empty, punctuation-only, or SQL-like single-digit noise queries (e.g. "???", "' OR '1'='1")
        has_structural_ref = bool(
            re.search(r"\b(?:chuong|muc|phan|bai|bang|hinh|trang|chapter|section|table|figure|page)\b", q_norm)
        )
        if not re.search(r"[a-z0-9]", q_norm) or (
            not section_scoped
            and not overview_mode
            and not has_structural_ref
            and (not q_content_set or all(t.isdigit() and len(t) <= 2 for t in q_content_set))
        ):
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

        subj_tokens = _content_tokens(subject) if subject else []
        subj_set = set(subj_tokens) if subj_tokens else q_content_set
        subj_bigrams = _bigrams(subj_tokens) if len(subj_tokens) >= 2 else q_bigrams

        is_entity_choice_en = (not q_diac) and bool(re.match(r"^\s*(?:which|who)\b", q_norm))
        is_numeric_q = any(
            cue in q_norm
            for cue in _NUMERIC_QUERY_CUES
            if not (is_entity_choice_en and cue == "ratio")
        )
        is_def_q = any(cue in q_norm for cue in _DEFINITION_QUERY_CUES)
        from webapp.reasoning.fact_graph import extract_rigid_codes, has_unit_measurement
        from webapp.reasoning.semantic_recovery import (
            check_neural_paraphrase_consensus,
            compute_concept_bridge_hits,
            is_semantic_recovery_enabled,
        )

        q_rigid_codes = extract_rigid_codes(query)
        sem_recovery_on = is_semantic_recovery_enabled()

        raw_pairs: List[Tuple[EvidenceAssessment, Dict[str, Any], Tuple[Any, float]]] = []
        pair_meta: List[Dict[str, Any]] = []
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
                pair_meta.append({"matched_set": set(), "heading_cov": 0.0, "phrase_bonus": 0.0, "diac_ratio": 0.0, "has_num": False})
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
                pair_meta.append({"matched_set": set(), "heading_cov": 0.0, "phrase_bonus": 0.0, "diac_ratio": 0.0, "has_num": False})
                continue

            c_tokens = _norm_tokens(full_combo)
            c_token_set = set(c_tokens)
            sec_token_set = set(_norm_tokens(sec_combo))
            sec_content_set = {t for t in _content_tokens(sec_combo) if not t.isdigit()} or sec_token_set
            c_diac = _diacritic_tokens(full_combo)
            c_is_vi_text = _has_vi_diacritics_text(full_combo)
            c_bigrams = _bigrams(_content_tokens(full_combo))
            text_norm = _strip_accents(text.lower())
            full_combo_norm = _strip_accents(full_combo.lower())
            text_low = full_combo.lower()

            # Rigid alphanumeric code guard: block sibling-code false match (e.g. query "Alpha-2" hitting "Alpha-1" via shared stem "alpha")
            # while never blocking legitimate 2-hop bridge chunks that don't mention any sibling code.
            rigid_code_mismatch = False
            if q_rigid_codes:
                has_exact_rc = any(
                    re.search(rf"(?<![a-z0-9-]){re.escape(_strip_accents(rc.lower()))}(?![a-z0-9-])", full_combo_norm)
                    for rc in q_rigid_codes
                )
                if not has_exact_rc:
                    c_rigid_codes = extract_rigid_codes(full_combo)
                    q_stems = {
                        re.split(r"[-_.\s]", _strip_accents(rc.lower()))[0]
                        for rc in q_rigid_codes
                        if len(re.split(r"[-_.\s]", _strip_accents(rc.lower()))[0]) >= 3
                    }
                    c_stems = {
                        re.split(r"[-_.\s]", _strip_accents(rc.lower()))[0]
                        for rc in c_rigid_codes
                        if len(re.split(r"[-_.\s]", _strip_accents(rc.lower()))[0]) >= 3
                    }
                    if q_stems & c_stems:
                        rigid_code_mismatch = True

            matched_terms = sorted(q_content_set & c_token_set) if q_content_set else []
            has_meaningful_seed = any((not t.isdigit()) or len(t) >= 2 for t in matched_terms)
            # Cross-lingual VI->EN technical attribute bridging (supports accented & accentless VI; requires >=1 shared entity/code token!)
            is_cross_lingual_vi_en = bool(q_is_vi and not c_is_vi_text and has_meaningful_seed and not rigid_code_mismatch)
            cross_attr_hits = 0
            if is_cross_lingual_vi_en:
                for vi_phrases, en_terms in _BILINGUAL_ATTR_BRIDGE:
                    if any(vp in q_norm for vp in vi_phrases):
                        if any(
                            (et in c_token_set) or (any(sym in et for sym in ("%", "/", "°")) and et in text_low)
                            for et in en_terms
                        ):
                            cross_attr_hits += 1
                            for vp in vi_phrases:
                                if vp in q_norm:
                                    for vt in vp.split():
                                        if vt in q_content_set and vt not in matched_terms:
                                            matched_terms.append(vt)
            # Bidirectional VI<->EN / VI<->VI / EN<->EN same-dimension concept bridge (requires anchor fidelity)
            sem_bridged_tokens: Set[str] = set()
            sem_bridged_concepts: List[str] = []
            # Route descriptions, headings and model codes can identify the right
            # subject without providing the requested measurement. Keep those
            # candidates as bridges but give them no extra numeric-answer credit.
            if (sem_recovery_on and not rigid_code_mismatch
                    and (not is_numeric_q or has_unit_measurement(text))):
                sem_bridged_tokens, sem_bridged_concepts = compute_concept_bridge_hits(
                    query, text, q_content_set, set(_norm_tokens(text))
                )
                for bt in sorted(sem_bridged_tokens):
                    if bt not in matched_terms:
                        matched_terms.append(bt)

            kw_cov = len(matched_terms) / max(1, len(q_content_set)) if q_content_set else 0.0

            subj_matched = (subj_set & (c_token_set | set(matched_terms))) if subj_set else set()
            subj_cov = len(subj_matched) / max(1, len(subj_set)) if subj_set else kw_cov

            sec_subj_cov = len(subj_set & sec_token_set) / max(1, len(subj_set)) if subj_set else 0.0
            heading_hits = subj_set & sec_content_set if subj_set else set()
            heading_cov = (
                len(heading_hits) / max(1, len(sec_content_set))
                if len(sec_content_set) >= 2
                else 0.0
            )
            bg_cov = len(subj_bigrams & c_bigrams) / max(1, len(subj_bigrams)) if subj_bigrams else kw_cov

            # Diacritic fidelity check for accented Vietnamese queries (skip penalty on verified VI->EN cross-lingual hits;
            # for verified concept bridges, credit ONLY the bridged synonym tokens while keeping unbridged entity diacritics strict)
            diac_match_ratio = 1.0
            if q_diac and not (is_cross_lingual_vi_en and cross_attr_hits >= 1):
                q_diac_content = {w for w in q_diac if _strip_accents(w) not in _STOPWORDS}
                if q_diac_content:
                    diac_hits = sum(
                        1 for w in q_diac_content
                        if (w in c_diac) or (sem_bridged_tokens and _strip_accents(w) in sem_bridged_tokens)
                    )
                    diac_match_ratio = diac_hits / len(q_diac_content)
            subj_diac_ratio = diac_match_ratio
            if subject and not (is_cross_lingual_vi_en and cross_attr_hits >= 1):
                s_diac = _diacritic_tokens(subject)
                s_diac_content = {w for w in s_diac if _strip_accents(w) not in _STOPWORDS}
                if s_diac_content:
                    s_diac_hits = sum(
                        1 for w in s_diac_content
                        if (w in c_diac) or (sem_bridged_tokens and _strip_accents(w) in sem_bridged_tokens)
                    )
                    subj_diac_ratio = s_diac_hits / len(s_diac_content)
                else:
                    subj_diac_ratio = 1.0

            # Intent alignment check
            intent_bonus = 0.0
            intent_penalty = 0.0
            has_num = False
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

            heading_match_ok = (
                len(subj_set) >= 3
                and heading_cov >= 0.85
                and len(heading_hits) >= 2
                and kw_cov >= 0.30
                and (not q_diac or diac_match_ratio >= 0.65)
            )
            heading_bonus = 0.08 if heading_match_ok else 0.0

            norm_ret = min(1.0, max(0.0, float(ret_score) / max_ret_score))
            ev_score = (
                0.34 * subj_cov
                + 0.22 * kw_cov
                + 0.18 * bg_cov
                + 0.12 * diac_match_ratio
                + 0.14 * norm_ret
                + intent_bonus
                + phrase_bonus
                + heading_bonus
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
                # Short 2-word Vietnamese compounds ("triết học", "học sâu") must match BOTH syllables
                # with phrase/bigram adjacency; 3-4 word queries without any bigram/phrase match require >= 75% coverage.
                if is_cross_lingual_vi_en and cross_attr_hits >= 1:
                    has_core_match = subj_cov >= 0.50 and kw_cov >= 0.50
                elif sem_bridged_concepts and not rigid_code_mismatch:
                    has_core_match = subj_cov >= 0.50 and kw_cov >= 0.50 and diac_match_ratio >= 0.50
                elif len(subj_set) == 2:
                    has_core_match = (
                        subj_cov >= 0.99
                        and (bg_cov > 0.0 or phrase_bonus > 0.0 or sec_subj_cov >= 0.99)
                        and subj_diac_ratio >= 0.50
                    )
                elif 3 <= len(subj_set) <= 4 and bg_cov == 0.0 and phrase_bonus == 0.0:
                    has_core_match = (
                        diac_match_ratio >= 0.65
                        and (
                            (subj_cov >= 0.99 and kw_cov >= 0.75)
                            or (sec_subj_cov >= 0.75 and kw_cov >= 0.50)
                            or heading_match_ok
                        )
                    )
                else:
                    has_core_match = (
                        (subj_cov >= 0.50 and (kw_cov >= 0.45 or bg_cov >= 0.34 or phrase_bonus > 0))
                        or (sec_subj_cov >= 0.65 and kw_cov >= 0.35)
                        or heading_match_ok
                        or (
                            len(q_content_set) == 1
                            and kw_cov == 1.0
                            and diac_match_ratio >= 0.50
                            and (has_structural_ref or any((not t.isdigit()) or len(t) >= 4 for t in matched_terms))
                        )
                    )
                structural_marker_mismatch = False
                if has_structural_ref and matched_terms and all(t.isdigit() and len(t) <= 2 for t in matched_terms):
                    chunk_has_structural_marker = bool(
                        re.search(
                            r"\b(?:chuong|muc|phan|bai|bang|hinh|trang|chapter|section|part|table|figure|page|heading)\s*(?:so\s*)?(?:\d+|[ivxlcdm]+)\b",
                            full_combo_norm,
                        )
                    ) or (bool(sec_combo.strip()) and any(t in sec_token_set for t in matched_terms))
                    if not chunk_has_structural_marker:
                        structural_marker_mismatch = True
                        has_core_match = False
                if rigid_code_mismatch:
                    has_core_match = False
                if (
                    q_diac
                    and c_is_vi_text
                    and not (is_cross_lingual_vi_en and cross_attr_hits >= 1)
                    and not sem_bridged_concepts
                    and diac_match_ratio == 0.0
                    and len([w for w in q_diac if _strip_accents(w) not in _STOPWORDS]) >= 2
                ):
                    has_core_match = False
                if not has_structural_ref and matched_terms and all(t.isdigit() and len(t) == 1 for t in matched_terms):
                    has_core_match = False
                # Guard: numeric questions without any numbers in text cannot be direct_answer alone
                if is_numeric_q and intent_penalty > 0:
                    has_core_match = False

                if has_core_match and ev_score >= 0.44:
                    label = "direct_answer"
                    reason = f"Khớp trực tiếp chủ đề ({int(subj_cov * 100)}%) và từ khóa câu hỏi ({int(kw_cov * 100)}%)."
                    if sem_bridged_concepts:
                        reason = f"{reason} [sem_recovery_concept={','.join(sem_bridged_concepts[:3])}]"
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
            pair_meta.append(
                {
                    "matched_set": set(matched_terms),
                    "heading_cov": heading_cov,
                    "phrase_bonus": phrase_bonus,
                    "diac_ratio": diac_match_ratio,
                    "has_num": has_num or (not is_numeric_q),
                    "rigid_code_mismatch": rigid_code_mismatch,
                    "structural_marker_mismatch": structural_marker_mismatch if not (section_scoped or overview_mode) else False,
                }
            )

        # Multi-hop same-doc 2-chunk complement (ONLY for long queries >= 6 content tokens when no single chunk reached direct_answer)
        if (
            not section_scoped
            and not overview_mode
            and len(q_content_set) >= 6
            and not any(a.label == "direct_answer" for a, _, _ in raw_pairs)
        ):
            by_doc_idx: Dict[str, List[int]] = {}
            for idx_p, (ass, _, _) in enumerate(raw_pairs):
                if ass.label == "irrelevant" and ass.evidence_score <= 0.05:
                    continue
                if ass.doc_id:
                    by_doc_idx.setdefault(ass.doc_id, []).append(idx_p)
            best_mh_pair: Optional[Tuple[int, int]] = None
            best_mh_score: Tuple[float, float] = (0.0, 0.0)
            for idxs in by_doc_idx.values():
                if len(idxs) < 2:
                    continue
                for a_pos in range(len(idxs)):
                    i = idxs[a_pos]
                    ass_i = raw_pairs[i][0]
                    m_i = pair_meta[i]
                    ok_i = (
                        (ass_i.bigram_coverage > 0.0 or m_i["phrase_bonus"] > 0.0 or m_i["heading_cov"] >= 0.85)
                        and (not q_diac or m_i["diac_ratio"] >= 0.65)
                    )
                    if not ok_i:
                        continue
                    for b_pos in range(a_pos + 1, len(idxs)):
                        j = idxs[b_pos]
                        ass_j = raw_pairs[j][0]
                        m_j = pair_meta[j]
                        ok_j = (
                            (ass_j.bigram_coverage > 0.0 or m_j["phrase_bonus"] > 0.0 or m_j["heading_cov"] >= 0.85)
                            and (not q_diac or m_j["diac_ratio"] >= 0.65)
                        )
                        if not ok_j:
                            continue
                        if is_numeric_q and not (m_i["has_num"] or m_j["has_num"]):
                            continue
                        t_i = m_i["matched_set"]
                        t_j = m_j["matched_set"]
                        if not (t_i - t_j) or not (t_j - t_i):
                            continue
                        union_cov = len(t_i | t_j) / len(q_content_set)
                        if union_cov >= 0.58:
                            cand_sc = (union_cov, ass_i.evidence_score + ass_j.evidence_score)
                            if cand_sc > best_mh_score:
                                best_mh_score = cand_sc
                                best_mh_pair = (i, j)
            if best_mh_pair is None:
                # 2nd-hop title-bridge pair inside same doc (bilingual EN + VI)
                for idxs in by_doc_idx.values():
                    if len(idxs) < 2:
                        continue
                    for i in idxs:
                        ass_i, f_i, _ = raw_pairs[i]
                        if ass_i.bigram_coverage <= 0.0 or ass_i.keyword_coverage < 0.20 or ass_i.evidence_score < 0.38:
                            continue
                        txt_i_norm = _strip_accents(f"{f_i['section']} {f_i['text']}".lower())
                        for j in idxs:
                            if j == i:
                                continue
                            ass_j, f_j, _ = raw_pairs[j]
                            if ass_j.evidence_score <= 0.05:
                                continue
                            sec_j = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", f_j["section"] or "").strip()
                            sec_j_norm = _strip_accents(sec_j.lower())
                            if len(sec_j_norm) >= 5 and sec_j_norm in txt_i_norm:
                                if is_numeric_q and not (pair_meta[i]["has_num"] or pair_meta[j]["has_num"]):
                                    continue
                                best_mh_pair = (i, j)
                                best_mh_score = (
                                    len(pair_meta[i]["matched_set"] | pair_meta[j]["matched_set"]) / len(q_content_set),
                                    ass_i.evidence_score + ass_j.evidence_score,
                                )
                                break
                        if best_mh_pair is not None:
                            break
                    if best_mh_pair is not None:
                        break
            if best_mh_pair is not None:
                for idx_p in best_mh_pair:
                    ass = raw_pairs[idx_p][0]
                    ass.label = "direct_answer"
                    ass.evidence_score = max(ass.evidence_score, 0.48)
                    ass.reason = f"{ass.reason} [Multi-hop 2-chunk complement union={best_mh_score[0]:.2f}]"

        # Optional trained Head 3 (Sentence Relevance & Calibrated Refusal Gate) integration
        h3_by_idx: Dict[int, Tuple[float, float]] = {}
        if section_scoped or overview_mode:
            if os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() == "1":
                with _H3_TELEMETRY_LOCK:
                    _H3_TELEMETRY["skipped_section_or_overview"] += 1
        else:
            head3_rt = _get_head3_runtime()
            if head3_rt is not None:
                cand_indices: List[int] = []
                cand_texts: List[str] = []
                for idx_p, (ass, f, _) in enumerate(raw_pairs):
                    if ass.label == "irrelevant" and ass.evidence_score <= 0.05:
                        continue  # Out of allowed_doc_ids or TOC/noise
                    txt_body = f["text"]
                    sec_hdr = f["section"]
                    scored_txt = (
                        f"{sec_hdr}\n{txt_body}"
                        if (sec_hdr and sec_hdr not in txt_body[:140])
                        else txt_body
                    )
                    cand_indices.append(idx_p)
                    cand_texts.append(scored_txt)

                if cand_texts:
                    with _H3_TELEMETRY_LOCK:
                        _H3_TELEMETRY["calls"] += 1
                    try:
                        h3_scores = head3_rt.score_query_texts(query, cand_texts)
                        with _H3_TELEMETRY_LOCK:
                            _H3_TELEMETRY["scored_chunks"] += len(h3_scores)
                    except Exception as exc:
                        with _H3_TELEMETRY_LOCK:
                            _H3_TELEMETRY["fallback_errors"] += 1
                            _H3_TELEMETRY["last_error"] = f"score_query_texts:{type(exc).__name__}: {exc}"
                        _LOGGER.warning("Head 3 scoring fallback triggered: %s", exc)
                        h3_scores = []

                    if len(h3_scores) != len(cand_indices) and h3_scores:
                        with _H3_TELEMETRY_LOCK:
                            _H3_TELEMETRY["fallback_errors"] += 1
                            _H3_TELEMETRY["last_error"] = f"length_mismatch:{len(h3_scores)}!={len(cand_indices)}"
                        _LOGGER.warning("Head 3 length mismatch: got %d expected %d", len(h3_scores), len(cand_indices))
                    if len(h3_scores) == len(cand_indices):
                        rel_thr = float(getattr(head3_rt, "relevance_threshold", 0.45))
                        ans_thr = float(getattr(head3_rt, "refusal_threshold", 0.50))
                        lex_ev_by_idx: Dict[int, float] = {}

                        for idx_p, (rel_p, ans_p) in zip(cand_indices, h3_scores):
                            h3_by_idx[idx_p] = (rel_p, ans_p)
                            ass, f, _ = raw_pairs[idx_p]
                            lex_ev = ass.evidence_score
                            lex_ev_by_idx[idx_p] = lex_ev
                            has_num_ok = (not is_numeric_q) or bool(
                                _NUM_UNIT_RE.search(f["text"])
                                or _YEAR_RE.search(f["text"])
                                or re.search(r"\b\d+(?:[.,]\d+)?\b", f["text"])
                            )

                            # 1) Rescue borderline true technical/bilingual/paraphrase answers
                            # Preserve short 2-4 word accented VI compound OOS guard (require bigram/phrase or high diac+subj)
                            m_p = pair_meta[idx_p]
                            vi_short_oos_block = (
                                bool(q_diac)
                                and 2 <= len(subj_set) <= 4
                                and ass.bigram_coverage == 0.0
                                and m_p["phrase_bonus"] == 0.0
                                and not (m_p["diac_ratio"] >= 0.65 and ass.subject_coverage >= 0.75)
                            )
                            if (
                                not vi_short_oos_block
                                and not m_p.get("rigid_code_mismatch")
                                and not m_p.get("structural_marker_mismatch")
                                and ass.label in ("supporting", "weak")
                                and ans_p >= ans_thr
                                and rel_p >= rel_thr
                                and has_num_ok
                                and (ass.keyword_coverage >= 0.22 or ass.subject_coverage >= 0.25 or ans_p >= 0.72)
                            ):
                                ass.label = "direct_answer"
                                ass.evidence_score = max(lex_ev, 0.50 * lex_ev + 0.50 * ans_p)
                                ass.reason = f"{ass.reason} [Head3 rescue rel={rel_p:.2f}, ans={ans_p:.2f}]"
                            else:
                                # Blend calibrated Head 3 confidence into ranking score
                                ass.evidence_score = max(
                                    0.0,
                                    min(1.0, 0.65 * lex_ev + 0.35 * (0.50 * rel_p + 0.50 * ans_p)),
                                )

                        # 2) Strict refusal guard when BOTH Head 3 AND lexical verification are weak/borderline
                        max_ans_p = max((a for _, a in h3_scores), default=0.0)
                        max_rel_p = max((r for r, _ in h3_scores), default=0.0)
                        lex_override_thr = 0.58 if q_diac else 0.48
                        if max_ans_p < ans_thr * 0.65 and max_rel_p < rel_thr * 0.65:
                            for idx_p in cand_indices:
                                ass = raw_pairs[idx_p][0]
                                if (
                                    ass.label == "direct_answer"
                                    and lex_ev_by_idx.get(idx_p, 0.0) < lex_override_thr
                                    and ass.bigram_coverage < 0.25
                                    and ass.keyword_coverage < 0.55
                                ):
                                    ass.label = "weak"
                                    ass.reason = f"Head3 refusal gate (ans={max_ans_p:.2f}, rel={max_rel_p:.2f})."

                        # 3) Prune off-doc / low-relevance chunks when a high-confidence winning doc exists (non-compare)
                        direct_cands = [
                            (idx_p, raw_pairs[idx_p][0], h3_by_idx[idx_p])
                            for idx_p in cand_indices
                            if raw_pairs[idx_p][0].label == "direct_answer"
                        ]
                        if direct_cands and intent != "compare":
                            direct_cands.sort(
                                key=lambda x: (x[1].evidence_score, x[2][1], x[2][0]),
                                reverse=True,
                            )
                            best_idx, best_ass, (best_rel, best_ans) = direct_cands[0]
                            best_doc = best_ass.doc_id
                            best_lex_ev = lex_ev_by_idx.get(best_idx, best_ass.evidence_score)
                            best_doc_direct_cnt = sum(1 for _, a, _ in direct_cands if a.doc_id == best_doc)
                            off_doc_margin = (
                                0.04
                                if (best_doc_direct_cnt >= 2 or best_ass.evidence_score >= 0.70)
                                else 0.08
                            )
                            if best_doc and (best_rel >= rel_thr or best_ass.evidence_score >= 0.55 or best_lex_ev >= 0.55):
                                rank1_idx = cand_indices[0]
                                for idx_p in cand_indices:
                                    if idx_p == best_idx:
                                        continue
                                    ass = raw_pairs[idx_p][0]
                                    rel_p, ans_p = h3_by_idx[idx_p]
                                    if ass.doc_id != best_doc:
                                        # Guard: never demote a Rank-1 strong lexical direct_answer for a lower-lexical distractor
                                        if (
                                            idx_p == rank1_idx
                                            and ass.label == "direct_answer"
                                            and lex_ev_by_idx.get(idx_p, 0.0) >= 0.55
                                            and ass.keyword_coverage >= 0.50
                                            and best_lex_ev < lex_ev_by_idx.get(idx_p, 0.0)
                                        ):
                                            continue
                                        if (
                                            rel_p < rel_thr * 0.85
                                            or ans_p < ans_thr * 0.75
                                            or rel_p < best_rel - 0.16
                                            or (best_ass.evidence_score - ass.evidence_score >= off_doc_margin)
                                        ):
                                            ass.label = "weak"
                                            ass.reason = f"Head3 cross-doc prune (rel={rel_p:.2f}, ans={ans_p:.2f})."
                                    elif ass.label == "direct_answer" and rel_p < rel_thr * 0.55 and ans_p < ans_thr * 0.50 and lex_ev_by_idx.get(idx_p, 0.0) < 0.62:
                                        ass.label = "supporting"

        # Struct-HOPE AI v8.0: Head 7B Cross-Attention + Head 3 v4 6-Signal Sufficiency Gate
        if not section_scoped and not overview_mode:
            head7_rt = _get_head7_runtime()
            if head7_rt is not None:
                v8_indices: List[int] = []
                v8_texts: List[str] = []
                for idx_p, (ass, f, _) in enumerate(raw_pairs):
                    if ass.label == "irrelevant" and ass.evidence_score <= 0.05:
                        continue
                    sec_hdr = f["section"]
                    txt_body = f["text"]
                    scored_txt = f"{sec_hdr}\n{txt_body}" if (sec_hdr and sec_hdr not in txt_body[:140]) else txt_body
                    v8_indices.append(idx_p)
                    v8_texts.append(scored_txt[:900])
                if v8_texts:
                    try:
                        v8_rows = head7_rt.verify_and_extract_batch(
                            query, v8_texts, run_span=False, run_nli=False
                        )
                    except Exception:
                        v8_rows = []
                    if len(v8_rows) == len(v8_indices):
                        max_v8_rel = 0.0
                        max_v8_ans = 0.0
                        max_v8_ent = 0.0
                        max_v8_attr = 0.0
                        for idx_p, row in zip(v8_indices, v8_rows):
                            suff = row.get("sufficiency") or {}
                            p_rel = float(suff.get("p_relevant", 0.0))
                            p_ent = float(suff.get("p_entity", 0.0))
                            p_attr = float(suff.get("p_attribute", 0.0))
                            p_compat = float(suff.get("p_compatible", 0.0))
                            p_ans = float(suff.get("p_answerable", 0.0))
                            min_sal = float(row.get("min_salient_sim", 0.0))
                            ms_val = float(row.get("maxsim", 0.0))
                            max_v8_rel = max(max_v8_rel, p_rel)
                            max_v8_ans = max(max_v8_ans, p_ans)
                            max_v8_ent = max(max_v8_ent, p_ent)
                            max_v8_attr = max(max_v8_attr, p_attr)

                            ass, f, _ = raw_pairs[idx_p]
                            has_num_ok = (not is_numeric_q) or bool(
                                _NUM_UNIT_RE.search(f["text"])
                                or _YEAR_RE.search(f["text"])
                                or re.search(r"\b\d+(?:[.,]\d+)?\b", f["text"])
                            )
                            # 1) Rescue true bilingual/paraphrase & no-accent answers using Head 7A MaxSim + Head 3 v4 6-signal grounding
                            h3v4_strong = (p_ans >= 0.48 and p_ent >= 0.55 and p_compat >= 0.65 and has_num_ok)
                            h3v4_para_rescue = (
                                p_rel >= 0.68
                                and p_ent >= 0.65
                                and p_compat >= 0.75
                                and ms_val >= 0.15
                                and has_num_ok
                            )
                            m_p_v8 = pair_meta[idx_p]
                            vi_short_oos_v8 = (
                                bool(q_diac)
                                and 2 <= len(subj_set) <= 4
                                and ass.bigram_coverage == 0.0
                                and m_p_v8["phrase_bonus"] == 0.0
                                and not (m_p_v8["diac_ratio"] >= 0.65 and ass.subject_coverage >= 0.75)
                            )
                            sem_ok_v8, sem_tag_v8 = check_neural_paraphrase_consensus(
                                suff,
                                ms_val,
                                min_sal,
                                has_num_ok=has_num_ok,
                                rigid_code_mismatch=bool(m_p_v8.get("rigid_code_mismatch")),
                                structural_marker_mismatch=bool(m_p_v8.get("structural_marker_mismatch")),
                                vi_short_oos_block=vi_short_oos_v8,
                            )
                            if (
                                not m_p_v8.get("rigid_code_mismatch")
                                and not m_p_v8.get("structural_marker_mismatch")
                                and ass.label in ("supporting", "weak")
                                and (ass.keyword_coverage > 0.0 or ass.subject_coverage > 0.0)
                                and (h3v4_strong or h3v4_para_rescue)
                            ):
                                ass.label = "direct_answer"
                                ass.evidence_score = max(
                                    ass.evidence_score,
                                    0.40 * ass.evidence_score + 0.30 * p_rel + 0.20 * p_ent + 0.10 * p_ans,
                                )
                                ass.reason = (
                                    f"{ass.reason} [H7+H3v4 rescue rel={p_rel:.2f}, ent={p_ent:.2f}, "
                                    f"ans={p_ans:.2f}, ms={ms_val:.2f}]"
                                )
                            elif (
                                sem_ok_v8
                                and ass.label in ("supporting", "weak", "irrelevant")
                                and ass.evidence_score > 0.05
                            ):
                                ass.label = "direct_answer"
                                ass.evidence_score = max(
                                    ass.evidence_score,
                                    0.30 * ass.evidence_score + 0.25 * p_rel + 0.20 * p_ent + 0.15 * p_attr + 0.10 * p_ans,
                                )
                                ass.reason = f"{ass.reason} {sem_tag_v8}"
                            else:
                                neural_v8 = 0.35 * p_rel + 0.30 * p_ent + 0.25 * p_ans + 0.10 * max(0.0, min(1.0, ms_val))
                                ass.evidence_score = max(0.0, min(1.0, 0.72 * ass.evidence_score + 0.28 * neural_v8))

                        # 2) Conservative Neural OOS Rejection Gate (fires only when ALL candidates fail both relevance & entity grounding)
                        if (
                            max_v8_rel < 0.28
                            and max_v8_ent < 0.30
                            and max_v8_ans < 0.10
                        ):
                            for idx_p in v8_indices:
                                ass = raw_pairs[idx_p][0]
                                if (
                                    ass.label == "direct_answer"
                                    and ass.keyword_coverage < 0.45
                                    and ass.bigram_coverage < 0.20
                                ):
                                    ass.label = "weak"
                                    ass.reason = (
                                        f"H7+H3v4 strict OOS gate (rel={max_v8_rel:.2f}, "
                                        f"ent={max_v8_ent:.2f}, ans={max_v8_ans:.2f})."
                                    )

        # 2nd-hop same-doc bridge recovery (bilingual EN + VI long multi-hop queries AFTER winning doc has >=1 direct_answer)
        if not section_scoped and not overview_mode and len(q_content_set) >= 6:
            direct_by_score = [
                (idx_p, ass, f)
                for idx_p, (ass, f, _) in enumerate(raw_pairs)
                if ass.label == "direct_answer" and ass.doc_id
            ]
            if direct_by_score:
                direct_by_score.sort(key=lambda x: (x[1].evidence_score, x[1].retrieval_score), reverse=True)
                win_doc = direct_by_score[0][1].doc_id
                win_max_ev = direct_by_score[0][1].evidence_score
                win_directs = [item for item in direct_by_score if item[1].doc_id == win_doc]
                direct_text_raw = "\n".join(f"{it[2]['section']} {it[2]['text']}" for it in win_directs)
                direct_text_norm = _strip_accents(direct_text_raw.lower())
                direct_body_toks = set(_content_tokens(direct_text_raw))
                _cap_skip = frozenset({
                    "the", "this", "that", "these", "those", "there", "here", "when", "where",
                    "while", "which", "who", "what", "after", "before", "during", "since",
                    "however", "although", "also", "both", "each", "some", "many", "most",
                    "first", "second", "third", "one", "two", "three", "from", "with", "into",
                    "about", "under", "over", "between", "among", "through", "until", "because",
                })
                bridge_phrases: Set[str] = set()
                bridge_proper_toks: Set[str] = set()
                for m_cap in re.finditer(r"\b[A-Z][A-Za-z0-9\-]{1,}(?:\s+[A-Z][A-Za-z0-9\-]{1,}){0,3}\b", direct_text_raw):
                    ph = m_cap.group(0).strip()
                    ph_l = ph.lower()
                    words = [w for w in re.findall(r"[a-z0-9]+", ph_l) if w not in _cap_skip and w not in _STOPWORDS]
                    if len(words) >= 2 and len(ph_l) >= 6:
                        bridge_phrases.add(ph_l)
                    for w in words:
                        if len(w) >= 4:
                            bridge_proper_toks.add(w)

                for idx_p, (ass, f, _) in enumerate(raw_pairs):
                    if ass.doc_id != win_doc or ass.label not in ("weak", "irrelevant") or ass.evidence_score <= 0.05:
                        continue
                    rel_p, ans_p = h3_by_idx.get(idx_p, (0.0, 0.0))
                    h3_bridge = rel_p >= 0.40 or ans_p >= 0.40
                    cand_sec = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", f["section"] or "").strip()
                    cand_sec_norm = _strip_accents(cand_sec.lower())
                    cand_sec_toks = {t for t in _content_tokens(cand_sec) if len(t) >= 3 and not t.isdigit()}
                    cand_combo_norm = _strip_accents(f"{cand_sec} {f['text']}".lower())
                    entity_bridge = (
                        (len(cand_sec_norm) >= 4 and cand_sec_norm in direct_text_norm)
                        or (
                            len(cand_sec_toks) >= 2
                            and len(cand_sec_toks & direct_body_toks) / len(cand_sec_toks) >= 0.65
                        )
                        or bool(cand_sec_toks & bridge_proper_toks)
                        or any(bp in cand_combo_norm for bp in bridge_phrases)
                    )
                    num_bridge = bool(
                        is_numeric_q
                        and pair_meta[idx_p]["has_num"]
                        and ass.keyword_coverage >= 0.20
                    )
                    kw_bridge = ass.keyword_coverage >= 0.25 and ass.evidence_score >= 0.28
                    if h3_bridge or entity_bridge or num_bridge or kw_bridge:
                        ass.label = "supporting"
                        cap_ev = max(0.28, win_max_ev - 0.03)
                        boosted = max(
                            ass.evidence_score,
                            0.42 if (entity_bridge or num_bridge) else 0.36,
                            0.50 * rel_p + 0.50 * ans_p if h3_bridge else 0.0,
                        )
                        ass.evidence_score = min(cap_ev, boosted)
                        ass.reason = f"{ass.reason} [2nd-hop same-doc bridge recovery]"

        # Run cross-passage contradiction check strictly within direct_docs (metadata-only, never demotes direct_answer)
        initial_direct_docs = {a.doc_id for a, _, _ in raw_pairs if a.label == "direct_answer" and a.doc_id}
        contradictions = cls._detect_contradictions(
            [(a, f) for a, f, _ in raw_pairs],
            direct_docs=initial_direct_docs,
        )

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

        # Keep direct answers first, plus at most 2 high-score supporting passages strictly within direct_docs
        if not section_scoped and not overview_mode:
            direct_pairs.sort(key=lambda item: (item[0].evidence_score, item[0].retrieval_score), reverse=True)
            supporting_pairs.sort(key=lambda item: (item[0].evidence_score, item[0].retrieval_score), reverse=True)

        selected: List[Tuple[Any, float]] = [pair for _, pair in direct_pairs]
        seen_cids = {ass.chunk_id for ass, _ in direct_pairs}
        direct_docs = {ass.doc_id for ass, _ in direct_pairs}

        for ass, pair in contradictory_pairs:
            if ass.chunk_id not in seen_cids and (overview_mode or ass.doc_id in direct_docs):
                selected.append(pair)
                seen_cids.add(ass.chunk_id)

        if not section_scoped:
            sup_limit = 3 if (not q_diac and len(q_content_set) >= 6) else 2
            added_sup = 0
            for ass, pair in supporting_pairs:
                if added_sup >= sup_limit:
                    break
                if ass.chunk_id not in seen_cids and (overview_mode or ass.doc_id in direct_docs):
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

