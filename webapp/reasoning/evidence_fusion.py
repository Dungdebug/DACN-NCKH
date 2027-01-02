"""
Multi-Hop Sentence Evidence Fusion & Query/Relation Planner (Struct-HOPE v7.0).

Extracts sentence-level evidence with exact Unicode code-point offsets inside source chunks,
scores candidates in batch via Head 3 (`SentenceRefusalHead`), and builds a minimal
entity-covering evidence chain (1–3 sentences) while flagging missing entities so downstream
verifiers abstain instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


_ABBREV_PROTECT_RE = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Jr|Sr|St|No|Eq|Fig|Tab|vs|etc|al|TS|ThS|PGS|GS|TP|KS|CN|BS|QĐ|ĐH)\.",
    re.IGNORECASE,
)
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\"'(])|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "not", "can", "will", "what", "which", "who", "when", "where", "why", "how", "into", "about",
    "both", "same", "than", "does", "did", "is", "in", "of", "on", "to", "at", "by", "or", "as",
    "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "co", "hay",
    "toi", "minh", "ban", "giup", "ve", "gi", "nhu", "nao", "nhieu", "sao", "de", "den", "khi",
    "tai", "lieu", "bai", "nay", "kia", "tu", "ca", "hai", "deu", "dung", "phai", "giua", "hon",
    "cung", "nam", "so", "theo", "bao",
})


def fold_vi(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.lower()).strip()


def content_tokens(text: str) -> Set[str]:
    return {
        w for w in _WORD_RE.findall(fold_vi(text))
        if (len(w) >= 2 or w.isdigit()) and w not in _STOPWORDS
    }


@dataclass(frozen=True)
class SentenceEvidence:
    doc_id: str
    doc_name: str
    document_version: int
    chunk_id: str
    section: str
    section_id: str
    sentence_id: str
    text: str
    start_offset: int
    end_offset: int
    page_number: Optional[int]
    citation_index: int
    h3_rel: float = 0.0
    h3_ans: float = 0.0
    score: float = 0.0


@dataclass
class QueryPlan:
    query: str
    folded: str
    is_vi: bool
    answer_type: str  # "binary" | "comparison" | "factoid" | "multihop" | "open"
    entities: List[str] = field(default_factory=list)
    predicate: str = ""
    comparison_op: str = ""  # "older" | "newer" | "higher" | "lower" | "same" | ""
    is_conjunction_both: bool = False
    is_binary_comparative: bool = False
    expected_span_type: str = "general"  # "year" | "percent" | "number" | "person" | "place" | "general"
    role_cues: List[str] = field(default_factory=list)


_EN_BINARY_START = re.compile(
    r"^\s*(?:are|were|is|was|do|does|did|have|has|had|can|could|will|would|should)\b",
    re.IGNORECASE,
)
_VI_BINARY_RE = re.compile(
    r"(?:^\s*(?:co\s+phai|lieu|ca\s+hai)\b|\b(?:dung\s+khong|phai\s+khong|co\s+dung\s+khong)\s*\??$|\bco\b.+\bkhong\s*\??$)",
    re.IGNORECASE,
)
_VI_WH_EXCLUSION = re.compile(
    r"\b(?:la\s+gi|bao\s+nhieu|nhu\s+the\s+nao|tai\s+sao|o\s+dau|khi\s+nao|gom\s+nhung|liet\s+ke|so\s+sanh|hay\s+la|nao\s+hon)\b",
    re.IGNORECASE,
)
_VI_ACCENTLESS_TOKENS = frozenset({
    "khong", "nhieu", "cua", "trong", "nam", "diem", "bao", "hoc",
    "nhung", "duoc", "giua", "thap", "nhanh", "chinh", "phan", "tram",
    "thoi", "gian", "cong", "suat", "hieu", "nhiet", "luong", "thiet",
    "phai", "lieu", "nao",
})
_VI_ACCENTLESS_PHRASES = (
    "bao nhieu", "la gi", "nhu the nao", "tai sao", "o dau", "khi nao",
    "so sanh", "cao hon", "thap hon", "lon hon", "nho hon", "nhanh hon",
    "cham hon", "it hon", "nhieu hon", "do tre", "do chinh xac", "phan tram",
    "ty le", "ti le", "bo nho", "mau do", "mau nay", "cai nay", "cai do",
    "thi sao", "cua no", "co phai", "dung khong", "phai khong", "nam nao",
)


def _extract_entities_bilingual(query: str) -> Tuple[List[str], str]:
    """Extracts 1–2 compared/paired entities cleanly for both EN and VI queries."""
    q = (query or "").strip().rstrip("?.! ")
    entities: List[str] = []
    predicate = ""

    # 1. Explicit Vietnamese "Giữa A và B, ..." BEFORE generic splitter so leading "Giữa" / trailing clause never leaks
    m_vi_between_first = re.search(
        r"(?:giữa|giua)\s+(.+?)\s+(?:và|va)\s+([^,?]+?)(?:,|\s+(?:nút|nut|năm|nam|bên|ben|bản|ban|cái|cai|mô hình|mo hinh|ai)\s+nào|\s+thì|$)",
        q,
        re.IGNORECASE,
    )
    if m_vi_between_first:
        a_raw = m_vi_between_first.group(1).strip(" ,")
        b_raw = m_vi_between_first.group(2).strip(" ,")
        # If B is a revision/year ("bản 2026" / "năm 2026") and A ends with "bản 2024", keep clean revision pair
        m_rev_a = re.search(r"((?:bản|ban|phiên\s+bản|phien\s+ban|năm|nam|khóa|khoa)\s+\d{4})$", a_raw, re.IGNORECASE)
        m_rev_b = re.fullmatch(r"(?:bản|ban|phiên\s+bản|phien\s+ban|năm|nam|khóa|khoa)\s+\d{4}", b_raw, re.IGNORECASE)
        if m_rev_a and m_rev_b:
            entities = [m_rev_a.group(1).strip(), b_raw]
        else:
            m_prefix = re.match(
                r"^([a-zà-ỹ]+\s+[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+([A-Z0-9][^\s,]*|\d{4}|(?:năm|khóa)\s+\d{4})$",
                a_raw,
                re.IGNORECASE,
            )
            if m_prefix and len(b_raw.split()) <= 3:
                prefix_noun = m_prefix.group(1).strip()
                a_clean = m_prefix.group(2).strip()
                if re.search(r"\b(?:19|20)\d{2}\b", a_clean) and re.search(r"\b(?:19|20)\d{2}\b", b_raw):
                    entities = [f"{prefix_noun} {a_clean}".strip(), f"{prefix_noun} {b_raw}".strip()]
                else:
                    entities = [a_clean, b_raw]
            else:
                entities = [a_raw, b_raw]
        predicate = q[m_vi_between_first.end() :].strip(" ,")

    # 1b. Explicit EN comparative: "Who is older, X or Y" / "Which X ... , A or B"
    if len(entities) < 2:
        m_or_first = re.search(r",\s*([^,?]+?)\s+\bor\b\s+([^,?]+)$", q, re.IGNORECASE)
        if m_or_first:
            entities = [m_or_first.group(1).strip(" \"'"), m_or_first.group(2).strip(" \"'")]
            predicate = q[: m_or_first.start()].strip()

    # 2. Try existing model helper for EN patterns ("Are X and Y both ...")
    if len(entities) < 2:
        try:
            from src.unified_encoder.model import _split_polarity_entities

            ents, pred = _split_polarity_entities(query)
            if len(ents) >= 2:
                entities = [e.strip(" ,:;\"'") for e in ents[:2] if e.strip(" ,:;\"'")]
                predicate = pred.strip()
        except Exception:
            pass

    if len(entities) < 2:
        m_than = re.search(
            r"^\s*(?:is|was|are|were)\s+(.+?)\s+(?:older|younger|earlier|newer|higher|larger|bigger|greater|deeper|longer|stronger|heavier|warmer|hotter|more|less|lower|smaller|faster|slower|shorter|lighter|cooler|colder)\s+than\s+([^,?]+)",
            q,
            re.IGNORECASE,
        )
        if m_than:
            entities = [m_than.group(1).strip(" \"'"), m_than.group(2).strip(" \"'")]
            predicate = q

    if len(entities) < 2:
        m_does_than = re.search(
            r"^\s*(?:does|did|do)\s+(.+?)\s+(?:have|offer|provide|deliver|reach|achieve|require|use|cost|weigh|run|dive|operate)\s+(?:a\s+)?(?:higher|lower|more|less|larger|bigger|smaller|greater|deeper|heavier|lighter|warmer|hotter|cooler|colder|faster|slower|longer|shorter|older|newer)\s+(?:.+?\s+)?than\s+([^,?]+)",
            q,
            re.IGNORECASE,
        )
        if m_does_than:
            entities = [m_does_than.group(1).strip(" \"'"), m_does_than.group(2).strip(" \"'")]
            predicate = q

    if len(entities) < 2:
        q_vi_cmp = re.sub(
            r"(?:\s+(?:có\s+|co\s+)?(?:đúng|dung|phải|phai)\s+(?:không|khong)|\s+(?:không|khong))+$",
            "",
            q,
            flags=re.IGNORECASE,
        ).strip()
        m_vi_cmp_bin = re.search(
            r"^(?:có\s+phải\s+|co\s+phai\s+|liệu\s+|lieu\s+)?(.+?)\s+(?:có|co|đạt|dat|lặn|lan|ra\s+đời|ra\s+doi|thành\s+lập|thanh\s+lap)\s+(?:.+?\s+)?(?:cao\s+hơn|cao\s+hon|thấp\s+hơn|thap\s+hon|lớn\s+hơn|lon\s+hon|nhỏ\s+hơn|nho\s+hon|nhanh\s+hơn|nhanh\s+hon|chậm\s+hơn|cham\s+hon|nhiều\s+hơn|nhieu\s+hon|ít\s+hơn|it\s+hon|sớm\s+hơn|som\s+hon|muộn\s+hơn|muon\s+hon|sâu\s+hơn|sau\s+hon|mới\s+hơn|moi\s+hon|trẻ\s+hơn|tre\s+hon|lớn\s+tuổi\s+hơn|lon\s+tuoi\s+hon|lâu\s+hơn|lau\s+hon|mạnh\s+hơn|manh\s+hon|nặng\s+hơn|nang\s+hon|nhẹ\s+hơn|nhe\s+hon|lạnh\s+hơn|lanh\s+hon|nóng\s+hơn|nong\s+hon)\s+(?:so\s+với\s+|so\s+voi\s+)?(.+)$",
            q_vi_cmp,
            re.IGNORECASE,
        )
        if m_vi_cmp_bin:
            a_v = m_vi_cmp_bin.group(1).strip(" ,\"'")
            b_v = m_vi_cmp_bin.group(2).strip(" ,\"'")
            if a_v and b_v and len(a_v) <= 60 and len(b_v) <= 60:
                # Strip leading generic classifiers when B is a short code ("Đoàn tàu Vận-Tải F2" vs "Sao-Việt S1")
                m_lead_cls = re.match(r"^(?:đoàn\s+tàu|doan\s+tau|mô\s+hình|mo\s+hinh|biến\s+tần|bien\s+tan|cẩu\s+giàn|cau\s+gian|dòng|mẫu|hệ\s+thống)\s+(.+)$", a_v, re.IGNORECASE)
                if m_lead_cls and len(b_v.split()) <= 3:
                    a_v = m_lead_cls.group(1).strip()
                entities = [a_v, b_v]
                predicate = q

    # 3. Vietnamese dual-entity patterns:
    # "Giữa nút biên Alpha-1 và Beta-2, ..." | "Giữa chương trình kỹ sư năm 2024 và năm 2026, ..."
    # "Cả hai chương trình cử nhân khóa 2024 và khóa 2026 đều ..."
    if len(entities) < 2:
        m_vi_between = re.search(
            r"(?:giữa|giua)\s+(.+?)\s+(?:và|va)\s+([^,?]+?)(?:,|\s+(?:nút|nut|năm|nam|bên|ben|bản|ban|cái|cai|mô hình|mo hinh|ai)\s+nào|\s+thì|$)",
            q,
            re.IGNORECASE,
        )
        if m_vi_between:
            a_raw = m_vi_between.group(1).strip(" ,")
            b_raw = m_vi_between.group(2).strip(" ,")
            # Generic leading classifier stripping when B is a short code/year ("mô hình A" & "B")
            m_prefix = re.match(
                r"^([a-zà-ỹ]+\s+[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+([A-Z0-9][^\s,]*|\d{4}|(?:năm|khóa)\s+\d{4})$",
                a_raw,
                re.IGNORECASE,
            )
            if m_prefix and len(b_raw.split()) <= 3:
                prefix_noun = m_prefix.group(1).strip()
                a_clean = m_prefix.group(2).strip()
                if re.search(r"\b(?:19|20)\d{2}\b", a_clean) and re.search(r"\b(?:19|20)\d{2}\b", b_raw):
                    entities = [f"{prefix_noun} {a_clean}".strip(), f"{prefix_noun} {b_raw}".strip()]
                else:
                    entities = [a_clean, b_raw]
            else:
                entities = [a_raw, b_raw]
            predicate = q[m_vi_between.end() :].strip(" ,")

    if len(entities) < 2:
        m_vi_both = re.search(
            r"(?:cả\s+hai|ca\s+hai|cả|ca)\s+(.+?)\s+(?:và|va)\s+(.+?)\s+(?:đều|deu|cùng|cung)\s+(.+)$",
            q,
            re.IGNORECASE,
        )
        if m_vi_both:
            a_raw = m_vi_both.group(1).strip(" ,")
            b_raw = m_vi_both.group(2).strip(" ,")
            pred_raw = m_vi_both.group(3).strip()
            m_shared = re.match(r"^([a-zà-ỹ]+(?:\s+[a-zà-ỹ]+){1,3})\s+((?:năm|khóa|bản|mẫu|phiên\s+bản)\s+\S+|\d{4})$", a_raw, re.IGNORECASE)
            if m_shared and len(b_raw.split()) <= 3:
                entities = [a_raw, f"{m_shared.group(1)} {b_raw}"]
            else:
                entities = [a_raw, b_raw]
            predicate = pred_raw

    # 4. General VI/EN comparison pairs: "So sánh X và Y" / "Compare X and Y" / "X vs Y"
    if len(entities) < 2:
        m_cmp = re.search(
            r"(?:so\s+sánh|so\s+sanh|đối\s+chiếu|doi\s+chieu|compare)\s+(.+?)\s+(?:và|va|với|voi|and|vs\.?|versus)\s+([^,?.;]+)",
            q,
            re.IGNORECASE,
        )
        if m_cmp:
            a_c = re.sub(r"^(?:giữa|giua|between)\s+", "", m_cmp.group(1).strip(" ,\"'"), flags=re.IGNORECASE)
            b_c = re.sub(r"\s+(?:về|ve|theo|trong|on|in|for|by|as\s+a\s+table).*$", "", m_cmp.group(2).strip(" ,\"'"), flags=re.IGNORECASE)
            if a_c and b_c and a_c.lower() != b_c.lower():
                entities = [a_c, b_c]
                predicate = q

    return entities[:2], predicate


def plan_query(query: str) -> QueryPlan:
    q = (query or "").strip()
    folded = fold_vi(q)
    is_vi = (
        any(ord(ch) > 127 for ch in q)
        or any(w in _VI_ACCENTLESS_TOKENS for w in _WORD_RE.findall(folded))
        or any(p in folded for p in _VI_ACCENTLESS_PHRASES)
    )
    entities, predicate = _extract_entities_bilingual(q)

    # Detect comparison operator (check accented "sâu hơn" BEFORE fold_vi collapses it to "sau hon"!)
    q_nfc_low = unicodedata.normalize("NFC", q.lower())
    has_vi_deeper = bool(re.search(r"\bsâu\s+hơn\b", q_nfc_low)) or (
        bool(re.search(r"\bsau\s+hon\b", folded))
        and bool(re.search(r"\b(lan|do\s+sau|depth|bien|met|meters)\b", folded))
    )
    comp_op = ""
    if has_vi_deeper:
        comp_op = "higher"
    elif re.search(r"\b(older|earlier|lon tuoi hon|ra doi truoc|thanh lap truoc|truoc hon|ra doi som hon|thanh lap som hon|som hon)\b", folded):
        comp_op = "older"
    elif re.search(r"\b(younger|newer|later|tre hon|moi hon|muon hon|ra doi sau|thanh lap sau|sau hon)\b", folded):
        comp_op = "newer"
    elif re.search(r"\b(higher|more|larger|bigger|greater|deeper|longer|stronger|heavier|warmer|hotter|cao hon|nhieu hon|lon hon|lau hon|manh hon|nang hon|nong hon|am hon)\b", folded):
        comp_op = "higher"
    elif re.search(r"\b(lower|less|smaller|fewer|faster|quicker|slower|stricter|shorter|lighter|cooler|colder|it hon|thap hon|nho hon|nhanh hon|cham hon|ngan hon|chat hon|nhe hon|lanh hon|mat hon)\b", folded):
        comp_op = "lower"
    elif re.search(r"\b(same|giong nhau|cung cap|cung loai|cung muc|cung tinh|cung bang)\b", folded):
        comp_op = "same"

    is_en_bin = bool(_EN_BINARY_START.match(q)) and not (
        re.search(r"\bor\b", q, re.IGNORECASE) and not re.search(r"\b(both|same|than)\b", q, re.IGNORECASE)
    )
    is_vi_bin = bool(_VI_BINARY_RE.search(folded)) and not bool(_VI_WH_EXCLUSION.search(folded))
    is_binary = is_en_bin or is_vi_bin
    is_conj_both = bool(re.search(r"\b(both|ca hai|deu)\b", folded)) and len(entities) >= 2
    is_bin_comp = is_binary and bool(comp_op) and len(entities) >= 2

    if is_binary:
        answer_type = "binary"
    elif comp_op and len(entities) >= 2:
        answer_type = "comparison"
    elif re.search(
        r"\b(what|who|when|where|which|how many|how much|bao nhieu|nam nao|khi nao|o dau|ai la|thuoc|dung|dat|bao nhieu ms)\b",
        folded,
    ):
        answer_type = "factoid"
    else:
        answer_type = "open"

    # Expected span type & role cues (critical for discriminating multi-number sentences like VCU 1838 vs 1854!)
    span_type = "general"
    role_cues: List[str] = []
    if re.search(r"\b(what year|which year|in what year|nam nao|vao nam)\b", folded):
        span_type = "year"
    elif re.search(r"\b(bao nhieu phan tram|phan tram|ty le|percent|percentage)\b", folded):
        span_type = "percent"
    elif re.search(
        r"\b(bao nhieu|how much|how many|how long|how deep|how cold|how far|muc nao|toi thieu|toi da|"
        r"thong luong|do tre|vram|tin chi|diem|trieu|ty dong|mmhg|ielts|altitude|depth|mass|weight|"
        r"distance|capacity|latency|frequency|bandwidth|power|voltage|temperature|stipend|tro cap|hoc bong)\b",
        folded,
    ):
        span_type = "number"
    elif re.search(r"\b(who|ai la|giang vien|ky su|giam doc|governor|author|ceo|truong ca|truong nhom|dieu phoi vien)\b", folded):
        span_type = "person"
    elif re.search(r"\b(where|o dau|toa nha|tinh nao|thanh pho|tru so|province|city|located|headquarters|stationed|based)\b", folded):
        span_type = "place"

    # Domain-agnostic grammatical role cues (temporal, financial, performance verbs)
    for cue in (
        "founded", "admitted", "first students", "merged", "born", "formed",
        "thuong mai", "ra mat", "thu nghiem", "doanh thu", "loi nhuan", "thong luong", "toi thieu", "toi da",
    ):
        if cue in folded:
            role_cues.append(cue)

    return QueryPlan(
        query=q,
        folded=folded,
        is_vi=is_vi,
        answer_type=answer_type,
        entities=entities,
        predicate=predicate,
        comparison_op=comp_op,
        is_conjunction_both=is_conj_both,
        is_binary_comparative=is_bin_comp,
        expected_span_type=span_type,
        role_cues=role_cues,
    )


def split_sentences_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """
    Splits chunk text into clean sentences while returning exact Unicode code-point offsets
    `(sent_text, start_offset, end_offset)` such that `text[start_offset:end_offset] == sent_text`.
    """
    if not text:
        return []
    # Mask abbreviation dots temporarily using a same-length placeholder so char indices stay 100% identical!
    masked = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0)[:-1] + "\u2024", text)
    # Also protect decimal numbers like 3.60, 16.5, 4.5
    masked = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", masked)

    spans: List[Tuple[str, int, int]] = []
    pos = 0
    for m in _SENT_BOUNDARY_RE.finditer(masked):
        seg = text[pos : m.start()]
        stripped = seg.strip()
        if stripped:
            ls = len(seg) - len(seg.lstrip())
            start = pos + ls
            end = start + len(stripped)
            spans.append((stripped, start, end))
        pos = m.end()
    if pos < len(text):
        seg = text[pos:]
        stripped = seg.strip()
        if stripped:
            ls = len(seg) - len(seg.lstrip())
            start = pos + ls
            end = start + len(stripped)
            spans.append((stripped, start, end))

    # Drop bare Markdown heading lines (# Title / ## Section) while keeping body sentences intact
    body_spans = [
        (s, a, b)
        for s, a, b in spans
        if not s.lstrip().startswith("#") and len(s) >= 12
    ]
    return body_spans if body_spans else spans


def build_sentence_evidence_pool(
    query: str,
    citations: Sequence[Dict[str, Any]],
    *,
    max_chunks: int = 5,
    max_sentences: int = 28,
    head3_rt: Any = None,
    head7_rt: Any = None,
    resolved_bridges: Sequence[str] = (),
) -> List[SentenceEvidence]:
    """
    Extracts candidate sentences with exact offsets from top citations and batch-scores them
    with Head 3 (`SentenceRefusalHead`) when available, applying v8 bridge variable binding.
    """
    from webapp.reasoning.semantic_recovery import compute_concept_bridge_hits, is_semantic_recovery_enabled

    sem_on = is_semantic_recovery_enabled()
    raw_items: List[SentenceEvidence] = []
    raw_lex_ovs: List[float] = []
    seen_norm: Set[Tuple[str, str]] = set()
    q_toks = content_tokens(query)
    q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    bridge_norms = [fold_vi(b) for b in (resolved_bridges or ()) if fold_vi(b)]

    def _concept_delta(txt: str, s_toks: Set[str]) -> float:
        if not sem_on or not q_toks:
            return 0.0
        bridged_q, concepts = compute_concept_bridge_hits(query, txt, q_toks, s_toks)
        if not concepts:
            return 0.0
        new_b = bridged_q - (q_toks & s_toks)
        return 0.12 * (len(new_b) / max(1, len(q_toks))) if new_b else 0.0

    def _bridge_delta(sec: str, txt: str) -> float:
        if not bridge_norms:
            return 0.0
        hay = fold_vi(f"{sec} {txt}")
        return 0.10 if any(bn in hay for bn in bridge_norms) else 0.0

    def _year_pin_delta(d_name: str, sec: str, txt: str) -> float:
        if len(q_years) != 1:
            return 0.0
        ctx_years = set(re.findall(r"\b(?:19|20)\d{2}\b", f"{d_name} {sec} {txt}"))
        if not ctx_years:
            return 0.0
        if q_years & ctx_years:
            return 0.18
        return -0.25

    for c_idx, cit in enumerate(list(citations or [])[:max_chunks]):
        chunk_text = str(cit.get("text") or "")
        if not chunk_text.strip():
            continue
        doc_id = str(cit.get("doc_id") or "")
        doc_name = str(cit.get("doc_name") or doc_id).split(" (")[0]
        doc_ver = int(cit.get("document_version") or cit.get("version") or 1)
        chunk_id = str(cit.get("chunk_id") or f"{doc_id}_{c_idx}")
        section = str(cit.get("section") or "")
        section_id = str(cit.get("section_id") or "")
        page_num = cit.get("page_number") or cit.get("page_start")
        cit_index = int(cit.get("index") or (c_idx + 1))

        for s_i, (s_txt, s_start, s_end) in enumerate(split_sentences_with_offsets(chunk_text)):
            key = (doc_id, fold_vi(s_txt)[:140])
            if not key[1] or key in seen_norm:
                continue
            seen_norm.add(key)
            s_toks = content_tokens(s_txt)
            lex_ov = len(q_toks & s_toks) / max(1, len(q_toks)) if q_toks else 0.0
            raw_lex_ovs.append(lex_ov)
            y_delta = _year_pin_delta(doc_name, section, s_txt)
            b_delta = _bridge_delta(section, s_txt)
            c_delta = _concept_delta(s_txt, s_toks)
            raw_items.append(
                SentenceEvidence(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    document_version=doc_ver,
                    chunk_id=chunk_id,
                    section=section,
                    section_id=section_id,
                    sentence_id=f"{chunk_id}::s{s_i}",
                    text=s_txt,
                    start_offset=s_start,
                    end_offset=s_end,
                    page_number=int(page_num) if page_num is not None else None,
                    citation_index=cit_index,
                    score=round(0.45 * lex_ov + 0.15 * max(0.0, 1.0 - 0.12 * c_idx) + y_delta + b_delta + c_delta, 4),
                )
            )
            if len(raw_items) >= max_sentences:
                break
        if len(raw_items) >= max_sentences:
            break

    if not raw_items:
        return []

    if head3_rt is not None and hasattr(head3_rt, "score_query_texts"):
        try:
            h3_res = head3_rt.score_query_texts(query, [it.text[:480] for it in raw_items])
            if len(h3_res) == len(raw_items):
                scored: List[SentenceEvidence] = []
                for it, pair in zip(raw_items, h3_res):
                    rel_p = float(pair[0]) if isinstance(pair, (tuple, list)) else float(pair.get("p_rel", 0.0))
                    ans_p = float(pair[1]) if isinstance(pair, (tuple, list)) else float(pair.get("p_ans", 0.0))
                    s_toks = content_tokens(it.text)
                    lex_ov = len(q_toks & s_toks) / max(1, len(q_toks)) if q_toks else 0.0
                    y_delta = _year_pin_delta(it.doc_name, it.section, it.text)
                    b_delta = _bridge_delta(it.section, it.text)
                    c_delta = _concept_delta(it.text, s_toks)
                    comb = 0.42 * ans_p + 0.28 * rel_p + 0.30 * lex_ov + y_delta + b_delta + c_delta
                    scored.append(
                        SentenceEvidence(
                            doc_id=it.doc_id,
                            doc_name=it.doc_name,
                            document_version=it.document_version,
                            chunk_id=it.chunk_id,
                            section=it.section,
                            section_id=it.section_id,
                            sentence_id=it.sentence_id,
                            text=it.text,
                            start_offset=it.start_offset,
                            end_offset=it.end_offset,
                            page_number=it.page_number,
                            citation_index=it.citation_index,
                            h3_rel=round(rel_p, 4),
                            h3_ans=round(ans_p, 4),
                            score=round(comb, 4),
                        )
                    )
                raw_items = scored
        except Exception:
            pass

    # Lightweight Head 7A token-level MaxSim rerank at sentence level ONLY when lexical overlap is low (paraphrase/VI<->EN)
    if (
        sem_on
        and head7_rt is not None
        and hasattr(head7_rt, "score_maxsim_batch")
        and raw_lex_ovs
        and max(raw_lex_ovs) < 0.35
    ):
        try:
            ms_rows = head7_rt.score_maxsim_batch(query, [it.text[:400] for it in raw_items])
            if len(ms_rows) == len(raw_items):
                rescored: List[SentenceEvidence] = []
                for it, row in zip(raw_items, ms_rows):
                    ms_val = max(0.0, min(1.0, float(row.get("maxsim", 0.0) or 0.0)))
                    rescored.append(
                        SentenceEvidence(
                            doc_id=it.doc_id,
                            doc_name=it.doc_name,
                            document_version=it.document_version,
                            chunk_id=it.chunk_id,
                            section=it.section,
                            section_id=it.section_id,
                            sentence_id=it.sentence_id,
                            text=it.text,
                            start_offset=it.start_offset,
                            end_offset=it.end_offset,
                            page_number=it.page_number,
                            citation_index=it.citation_index,
                            h3_rel=it.h3_rel,
                            h3_ans=it.h3_ans,
                            score=round(it.score + 0.18 * ms_val, 4),
                        )
                    )
                raw_items = rescored
        except Exception:
            pass

    raw_items.sort(key=lambda x: x.score, reverse=True)
    return raw_items


def entity_matches_sentence(entity: str, sent_text: str) -> float:
    """Returns a soft match score in [0, 1] for whether `entity` is anchored in `sent_text`."""
    e_raw = (entity or "").strip()
    e_fold = fold_vi(e_raw)
    s_fold = fold_vi(sent_text)
    if not e_fold or not s_fold:
        return 0.0
    # Preserve 1-char uppercase entity distinguishers (e.g. `Sensor A` vs `Sensor B`, or bare `A` vs `B`)
    if re.fullmatch(r"[A-Z]", e_raw):
        return 1.0 if re.search(rf"(?<![A-Za-zÀ-ỹ0-9-]){re.escape(e_raw)}(?![A-Za-zÀ-ỹ0-9-])", sent_text or "") else 0.0
    m_trail_id = re.match(r"^(.+?)[\s\-]+([A-Z])(?![A-Za-zÀ-ỹ0-9.-])\s*$", e_raw)
    if m_trail_id:
        prefix_f = fold_vi(m_trail_id.group(1))
        letter = m_trail_id.group(2)
        if prefix_f and len(prefix_f) >= 2:
            for ml in re.finditer(rf"[\s\-]+{re.escape(letter)}(?![A-Za-zÀ-ỹ0-9-])", sent_text or ""):
                before_f = fold_vi((sent_text or "")[: ml.start()])
                if before_f.endswith(prefix_f) and (
                    len(before_f) == len(prefix_f)
                    or not (before_f[-(len(prefix_f) + 1)].isalnum() or before_f[-(len(prefix_f) + 1)] == "-")
                ):
                    return 1.0
            return 0.0
    # Preserve middle initial distinction ("Gerald R. Ford" must NOT match "Gerald S. Ford")
    for first_n, mid_ch, last_n in re.findall(r"\b([A-Za-zÀ-ỹ]{2,})\s+([A-Z])\.?\s+([A-Za-zÀ-ỹ]{2,})\b", e_raw):
        if re.search(
            rf"\b{re.escape(first_n)}\s+(?!{re.escape(mid_ch)})[A-Za-zÀ-ỹ]+\.?\s+{re.escape(last_n)}\b",
            sent_text or "",
            re.IGNORECASE,
        ):
            return 0.0
        if not re.search(
            rf"\b{re.escape(first_n)}\s+{re.escape(mid_ch)}(?:\.|[a-zà-ỹ]+)\s+{re.escape(last_n)}\b",
            sent_text or "",
            re.IGNORECASE,
        ):
            other_inits = [
                ch for ch in re.findall(r"(?<![A-Za-zÀ-ỹ0-9])([A-Z])\.(?![A-Za-zÀ-ỹ0-9])", sent_text or "")
                if ch != mid_ch
            ]
            if other_inits:
                return 0.0
    if re.search(rf"(?<![a-z0-9-]){re.escape(e_fold)}(?![a-z0-9-])", s_fold):
        return 1.0
    # Every rigid code inside the entity ("Model X-2" -> "x-2", "Alpha-2" -> "alpha-2") must appear verbatim in the sentence
    for rc in re.findall(r"\b[a-z]+-[a-z0-9]+\b|\b[a-z]+\d+\b", e_fold):
        if not re.search(rf"(?<![a-z0-9-]){re.escape(rc)}(?![a-z0-9-])", s_fold):
            return 0.0
    # Strip leading articles/titles ("model ", "nút biên ", "chương trình ")
    e_toks = [w for w in _WORD_RE.findall(e_fold) if len(w) >= 2 and w not in _STOPWORDS]
    if not e_toks:
        return 0.0
    s_toks = set(_WORD_RE.findall(s_fold))
    hits = sum(1 for w in e_toks if w in s_toks)
    # Require strong coverage so generic words ("university", "airport", "khóa") alone never false-match!
    ratio = hits / len(e_toks)
    # Check rare/distinctive tokens (years or proper names)
    years = [w for w in e_toks if re.fullmatch(r"(?:19|20)\d{2}", w)]
    if years and not all(y in s_toks for y in years):
        return 0.0
    return ratio if ratio >= 0.70 else 0.0


def select_evidence_chain(
    plan: QueryPlan,
    pool: Sequence[SentenceEvidence],
    *,
    max_sentences: int = 3,
    resolved_bridges: Sequence[str] = (),
) -> Tuple[List[SentenceEvidence], List[str]]:
    """
    Selects a minimal, entity-covering multi-hop evidence chain `(selected_sentences, missing_entities)`.
    Guarantees that when a query compares Entity A and Entity B, each entity gets its best grounded sentence,
    and reports any entity that has zero supporting sentences in the pool!
    """
    if not pool:
        return [], list(plan.entities)

    selected: List[SentenceEvidence] = []
    used_ids: Set[str] = set()
    missing_entities: List[str] = []

    # 1. Entity-grounded coverage pass (for dual-entity comparisons & conjunctions)
    if len(plan.entities) >= 2:
        for ent in plan.entities[:2]:
            best_s: Optional[SentenceEvidence] = None
            best_sc = -1.0
            for s in pool:
                em = entity_matches_sentence(ent, f"{s.section} {s.text}")
                if em < 0.70:
                    continue
                # Prefer sentences that mention this entity cleanly and score well with H3
                sc = 1.6 * em + s.score
                if s.sentence_id in used_ids:
                    sc -= 0.05  # mild preference for separate sentence if both entities sit in separate sentences
                if sc > best_sc:
                    best_sc = sc
                    best_s = s
            if best_s is None:
                missing_entities.append(ent)
            elif best_s.sentence_id not in used_ids:
                selected.append(best_s)
                used_ids.add(best_s.sentence_id)

    # 1b. Bridge-entity binding pass: ONLY fills secondary slots (never dethrones the primary top-scoring sentence!)
    if resolved_bridges and not selected and pool:
        selected.append(pool[0])
        used_ids.add(pool[0].sentence_id)
    if resolved_bridges and len(selected) < max_sentences:
        for b_ent in resolved_bridges[:2]:
            bf = fold_vi(b_ent)
            if not bf:
                continue
            best_bs: Optional[SentenceEvidence] = None
            best_bsc = -1.0
            for s in pool:
                if s.sentence_id in used_ids:
                    continue
                if bf in fold_vi(f"{s.section} {s.text}"):
                    sc = s.score + 0.25
                    if sc > best_bsc:
                        best_bsc = sc
                        best_bs = s
            if best_bs is not None and len(selected) < max_sentences:
                selected.append(best_bs)
                used_ids.add(best_bs.sentence_id)

    # 2. Fill remaining slots by maximizing H3 relevance + query coverage + bridge overlap - redundancy
    q_toks = content_tokens(plan.query)
    covered_toks: Set[str] = set()
    for s in selected:
        covered_toks.update(content_tokens(s.text))

    while len(selected) < max_sentences and len(selected) < len(pool):
        best_cand: Optional[SentenceEvidence] = None
        best_gain = -1e9
        sel_toks_list = [content_tokens(x.text) for x in selected]
        for s in pool:
            if s.sentence_id in used_ids:
                continue
            s_toks = content_tokens(s.text)
            if not s_toks:
                continue
            new_q_cov = len((q_toks - covered_toks) & s_toks) / max(1, len(q_toks))
            # Bridge score: shares salient proper-noun/entity token with already-selected sentence(s)
            bridge = 0.0
            if selected:
                prev_bridge_toks = set()
                for x in selected:
                    for cap in re.findall(r"\b[A-ZÀ-Ỹ][a-zà-ỹ0-9-]{2,}\b", x.text):
                        prev_bridge_toks.update(content_tokens(cap))
                prev_bridge_toks -= q_toks
                if prev_bridge_toks:
                    bridge = min(1.0, len(prev_bridge_toks & s_toks) / max(1, min(3, len(prev_bridge_toks))))
            max_dup = (
                max(len(s_toks & xt) / max(1, len(s_toks | xt)) for xt in sel_toks_list)
                if sel_toks_list
                else 0.0
            )
            if max_dup >= 0.85:
                continue
            gain = s.score + 0.55 * new_q_cov + 0.35 * bridge - 0.35 * max_dup
            if gain > best_gain:
                best_gain = gain
                best_cand = s
        if best_cand is None:
            break
        selected.append(best_cand)
        used_ids.add(best_cand.sentence_id)
        covered_toks.update(content_tokens(best_cand.text))

    return selected, missing_entities
