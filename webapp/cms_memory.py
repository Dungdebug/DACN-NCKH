"""
Decoupled Multi-Timescale Continuum Memory System (SA-CMS) for Webapp.

Maintains SA-CMS as the core memory architecture, keeping Document Memory
and Conversation/User Context Memory linked yet strictly separated:
  - Level 1 (Segment Memory): chunk references + metadata + 384-d vector index
  - Level 2 (Section Memory): section_id, parent_section_id, summary, key_concepts, segment_ids
  - Level 3 (Document Memory): overview, main_topics, objectives_scope, conclusions, section_relations
  - Conversation & User Context Memory: entity tracking, pronoun resolution, ambiguity check
  - Context Fusion: structured fusion of Current Query + Conversation + User + Document Context
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from webapp.vector_store import embed_text_local


def _strip_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s


def _tokenize_simple(text: str) -> List[str]:
    norm = _strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2]


_STOP_ENTITIES = frozenset({
    "Chuong", "Phan", "Muc", "Bang", "Hinh", "Table", "Figure", "Section",
    "Chapter", "Tom", "Chi", "Noi", "Phuong", "Tai", "Lieu", "He", "Thong",
    "Trong", "Theo", "Giua", "Voi", "Cua", "Nhu", "The", "Nao", "La", "Gi",
})

_PRONOUN_CUES_VI_EN = (
    "phuong phap nay", "cach nay", "mo hinh nay", "thuat toan nay", "he thong nay",
    "khai niem nay", "van de nay", "doi tuong nay", "hoc thuyet nay", "quy luat nay",
    "thiet bi do", "thiet bi nay", "mau do", "mau nay", "ban do", "ban nay",
    "dong nay", "dong do", "mau nhanh hon do", "mau cao hon do", "mau nhe hon do",
    "nguoi do", "tac gia do", "nhom do",
    "phan nay", "phan do", "phan tren", "muc do", "muc nay", "cai do", "cai nay",
    "vua neu", "vua roi", "ke tren", "o tren", "nhu tren",
    " chung ", "uu diem cua no", "nhuoc diem cua no", "han che cua no", "cua no",
    "this method", "this model", "that section", "this concept", "that cell", "that model",
    "that device", "that runtime", "that version", "that revision",
    "above", " its ", " it ", " it?", " they ", " her ", " his ", " their ",
)

_CONTRAST_SHIFT_RE = re.compile(
    r"^\s*(?:(?:con|còn)\s+(.+?)\s+(?:thi\s*sao|thì\s*sao)|(?:what|how)\s+about\s+(?:the\s+)?(.+?))\s*\??$",
    re.IGNORECASE,
)

_PREV_ANSWER_CUES_VI_EN = (
    "cau tra loi tren", "y tren", "y vua roi", "phan vua tra loi",
    "chi tiet hon", "noi ro hon", "giai thich them", "giai thich ro hon",
    "phan tich sau hon", "cho vi du", "vi du cu the", "tom tat lai",
    "con uu diem", "con nhuoc diem", "con han che", "con mat thu hai",
    "explain more", "more detail", "elaborate", "give an example",
)

_DOC_SPAN_CUES_VI_EN = (
    "doan nay", "phan nay", "muc nay", "chuong nay", "trang nay",
    "doan dang chon", "doan boi den", "this section", "this paragraph", "highlighted",
)

_TOPIC_SHIFT_CUES_VI_EN = (
    "chuyen sang", "sang chu de", "bo qua phan tren", "mot cau hoi khac",
    "cau hoi khac", "hoi ve chu de khac", "switch to", "another question", "new topic",
)

_SUBJECT_PREFIX_RE = re.compile(
    r"^\s*(?:hãy\s+|hay\s+|vui\s+lòng\s+|xin\s+|cho\s+(?:tôi|mình|em|ta)\s+(?:hỏi|biết)\s+|"
    r"trình\s+bày\s+(?:về\s+)?|nêu\s+(?:rõ\s+)?|giải\s+thích\s+(?:về\s+)?|phân\s+tích\s+(?:về\s+)?|"
    r"tóm\s+tắt\s+(?:về\s+)?|cho\s+biết\s+(?:về\s+)?|hỏi\s+(?:về\s+)?)+",
    flags=re.IGNORECASE,
)

_SUBJECT_SUFFIX_RE = re.compile(
    r"\s*(?:là\s+gì|la\s+gi|là\s+như\s+thế\s+nào|như\s+thế\s+nào|nhu\s+the\s+nao|"
    r"gồm\s+những\s+(?:gì|mặt\s+nào|phần\s+nào|nội\s+dung\s+nào|yếu\s+tố\s+nào)|"
    r"bao\s+gồm\s+những\s+gì|có\s+(?:những\s+)?gì|co\s+(?:nhung\s+)?gi|"
    r"gồm\s+(?:những\s+)?gì|gom\s+(?:nhung\s+)?gi|nói\s+về\s+gì|noi\s+ve\s+gi|"
    r"có\s+(?:những\s+)?(?:đặc\s+điểm|ưu\s+điểm|nhược\s+điểm|vai\s+trò|tác\s+dụng|ý\s+nghĩa|chức\s+năng)\s+(?:gì|nào)|"
    r"được\s+(?:hiểu|định\s+nghĩa|chia|phân\s+loại)\s+như\s+thế\s+nào|có\s+nghĩa\s+là\s+gì|"
    r"ra\s+đời\s+(?:khi\s+nào|trong\s+điều\s+kiện\s+nào)|ở\s+đâu|khi\s+nào|tại\s+sao|vì\s+sao|"
    r"what\s+is|how\s+does|why\s+is)\b.*$",
    flags=re.IGNORECASE,
)

_FILLER_SUBJECT_WORDS = frozenset({
    "no", "chung", "cai", "nay", "do", "kia", "tren", "duoi", "day", "gi", "nao",
    "sao", "dau", "them", "nua", "tiep", "het", "tat", "ca", "it", "they", "this", "that",
    "uu", "diem", "nhuoc", "han", "che", "chi", "tiet", "hon", "ro", "vi", "du",
})


@dataclass
class SectionMemoryNode:
    """Level-2 memory node representing one document section (with parent-child hierarchy & Fact-Cards)."""

    doc_id: str
    doc_name: str
    section_id: str
    parent_section_id: Optional[str]
    section: str
    summary: str
    vector: np.ndarray
    key_concepts: List[str] = field(default_factory=list)
    segment_ids: List[str] = field(default_factory=list)
    fact_cards: List[Dict[str, str]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "finance": (
        "doanh thu", "loi nhuan", "tai chinh", "ebitda", "arr", "nrr", "churn", "ngan sach",
        "chi phi", "co tuc", "bao cao tai chinh", "bien loi nhuan", "revenue", "profit",
        "financial", "fiscal", "quarterly", "budget", "balance sheet", "cash flow", "margin",
    ),
    "legal": (
        "dieu khoan", "hop dong", "quy dinh", "phap ly", "nghi dinh", "thong tu", "bo luat",
        "vi pham", "che tai", "quyen va nghia vu", "luat", "contract", "clause", "regulation",
        "statute", "compliance", "liability", "legal", "gdpr", "policy",
    ),
    "medical": (
        "benh nhan", "chan doan", "dieu tri", "huyet ap", "tim mach", "lam sang", "lieu luong",
        "y te", "benh vien", "trieu chung", "duoc pham", "patient", "diagnosis", "clinical",
        "treatment", "hypertension", "dosage", "medical", "hospital", "therapy", "lvef",
    ),
    "tech_ai": (
        "hoc may", "hoc sau", "mang no ron", "kien truc", "thuat toan", "co so du lieu",
        "bao mat", "ma hoa", "giao thuc", "transformer", "embedding", "bm25", "rag",
        "neural", "algorithm", "software", "protocol", "latency", "api", "jwt", "docker",
    ),
    "academic": (
        "nghien cuu", "luan van", "khoa luan", "bao cao chuyen nganh", "tai lieu tham khao",
        "thuc nghiem", "phuong phap nghien cuu", "chuong 1", "abstract", "methodology",
        "experiment", "bibliography", "thesis", "dissertation", "university",
    ),
}

_VERSION_YEAR_RE = re.compile(r"\b(202\d|2030)\b")
_VERSION_QUARTER_RE = re.compile(r"\b(?:q|quy\s*)([1-4])\b", re.IGNORECASE)
_VERSION_NUM_RE = re.compile(r"\b(?:v|version\s*)([1-9](?:\.\d+)?)\b", re.IGNORECASE)


def _infer_doc_domain_and_versions(doc_name: str, text_sample: str) -> Tuple[str, List[str]]:
    """Lightweight deterministic classifier for SA-CMS Level-3 domain & version/period tags."""
    name_norm = _strip_accents((doc_name or "").lower())
    sample_norm = _strip_accents((text_sample or "")[:3000].lower())
    combined = f"{name_norm} {sample_norm}"

    best_domain = "general"
    best_score = 0
    for domain, cues in _DOMAIN_KEYWORDS.items():
        score = 0
        for cue in cues:
            if len(cue) <= 4:
                pat = r"\b" + re.escape(cue) + r"\b"
                in_name = bool(re.search(pat, name_norm))
                in_body = bool(re.search(pat, sample_norm))
            else:
                in_name = cue in name_norm
                in_body = cue in sample_norm
            if in_name:
                score += 2
            elif in_body:
                score += 1
        if score > best_score:
            best_score = score
            best_domain = domain
    if best_score < 2:
        best_domain = "general"

    versions: List[str] = []
    seen: set = set()
    for m in _VERSION_YEAR_RE.findall(combined):
        if m not in seen:
            seen.add(m)
            versions.append(m)
    for m in _VERSION_QUARTER_RE.findall(combined):
        tag = f"Q{m}"
        if tag not in seen:
            seen.add(tag)
            versions.append(tag)
    for m in _VERSION_NUM_RE.findall(combined):
        tag = f"v{m}"
        if tag not in seen:
            seen.add(tag)
            versions.append(tag)

    return best_domain, versions[:8]


@dataclass
class DocumentMemoryNode:
    """Level-3 memory node representing an entire document."""

    doc_id: str
    doc_name: str
    summary: str
    key_terms: List[str]
    num_sections: int
    main_topics: List[str] = field(default_factory=list)
    objectives_scope: str = ""
    conclusions: str = ""
    section_relations: List[str] = field(default_factory=list)
    section_ids: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    domain_tag: str = "general"
    version_tags: List[str] = field(default_factory=list)
    last_accessed: float = field(default_factory=time.time)


class QueryUnderstanding:
    """Lightweight NLP query analyzer: intent, Vietnamese subject, entities, keywords, context class."""

    @staticmethod
    def extract_vietnamese_subject(text: str) -> str:
        """Extracts a clean Vietnamese/English subject phrase even when lowercase."""
        q = re.sub(r"\s+", " ", (text or "").strip()).strip(" ?!.,;:")
        if not q:
            return ""
        cleaned = _SUBJECT_PREFIX_RE.sub("", q).strip(" ?!.,;:")
        cleaned = _SUBJECT_SUFFIX_RE.sub("", cleaned).strip(" ?!.,;:")
        if not cleaned or len(cleaned) < 2:
            return ""
        toks = _tokenize_simple(cleaned)
        meaningful = [t for t in toks if t not in _FILLER_SUBJECT_WORDS]
        if not meaningful or len(toks) > 12:
            return ""
        return cleaned

    @staticmethod
    def extract_entities(text: str) -> List[str]:
        if not text:
            return []
        entities: List[str] = []
        for m in re.finditer(r"\b(?:[A-Z][A-Za-z0-9\-]{1,24}|[A-Z]{2,}[0-9\-]*)\b", text):
            cand = m.group(0).strip(".,:;!?()")
            if len(cand) >= 2 and cand not in _STOP_ENTITIES and not cand.isdigit():
                if cand not in entities:
                    entities.append(cand)
        for m in re.finditer(r"[\"']([^\"']{2,40})[\"']", text):
            q_term = m.group(1).strip()
            if q_term and q_term not in entities:
                entities.append(q_term)
        subj = QueryUnderstanding.extract_vietnamese_subject(text)
        if subj:
            subj_norm = _strip_accents(subj.lower())
            if not any(_strip_accents(e.lower()) == subj_norm for e in entities):
                if entities and subj_norm.startswith(_strip_accents(entities[0].lower()) + " "):
                    entities[0] = subj
                else:
                    entities.append(subj)
        return entities[:10]

    @classmethod
    def analyze(cls, query: str) -> Dict[str, Any]:
        q = (query or "").strip()
        norm_q = _strip_accents(q.lower())
        padded_norm = f" {norm_q} "
        tokens = _tokenize_simple(q)
        subject = cls.extract_vietnamese_subject(q)
        entities = cls.extract_entities(q)

        norm_ws = re.sub(r"\s+", " ", norm_q)

        def _has_intent_phrase(phrases: Tuple[str, ...]) -> bool:
            for kw in phrases:
                raw_kw = kw.strip()
                if not raw_kw:
                    continue
                tail = r"(?=\s)" if kw.endswith(" ") else r"(?![a-z0-9])"
                if re.search(rf"(?<![a-z0-9]){re.escape(raw_kw)}{tail}", norm_ws):
                    return True
            return False

        is_compare = _has_intent_phrase(
            (
                "so sanh", "khac nhau", "khac biet", "thay doi the nao giua", "giong nhau",
                "compare", "vs", "versus", "hon gi",
            )
        ) or bool(re.search(r"\bgiua\b.+\bva\b", norm_ws))
        is_overview = _has_intent_phrase(
            (
                "tong quan", "tom tat", "tat ca", "toan bo", "noi dung",
                "co gi", "co nhung gi", "gom gi", "noi ve gi",
                "overview", "summarize", "summary",
            )
        )
        is_section_list = _has_intent_phrase(
            (
                "cac luong", "cac buoc", "cac chuc nang", "cac thanh phan", "gom nhung gi",
                "liet ke", "muc ", "phan ", "list all", "what are the",
            )
        )
        is_detail = _has_intent_phrase(
            ("bao nhieu", "chi tiet", "cong thuc", "bang", "hinh", "table", "figure", "eq", "trang")
        )

        if is_compare:
            intent = "compare"
            cms_weight_mode = "overview_compare"
        elif is_overview and _has_intent_phrase(("chuong", "chapter", "tai lieu", "toan bo", "tong quan")):
            intent = "overview"
            cms_weight_mode = "overview_compare"
        elif is_overview or is_section_list:
            intent = "section_list"
            cms_weight_mode = "section_list"
        elif is_detail:
            intent = "detail"
            cms_weight_mode = "detail"
        else:
            intent = "lookup"
            cms_weight_mode = "detail"

        q_low_raw = unicodedata.normalize("NFC", q.lower())
        is_vi_no_pronoun = bool(re.search(r"\bnó\b", q_low_raw)) or (
            (" no " in padded_norm or " no?" in padded_norm)
            and bool(re.search(r"\b(?:co|bao nhieu|la gi|hoat dong|nhu the nao|nao|tai sao|dung|dat|trong|cua)\b", norm_q))
        )
        has_pronoun_ref = (
            any(cue in padded_norm for cue in _PRONOUN_CUES_VI_EN)
            or is_vi_no_pronoun
            or bool(_CONTRAST_SHIFT_RE.match(q))
        )
        has_prev_answer_ref = any(cue in norm_q for cue in _PREV_ANSWER_CUES_VI_EN)
        has_doc_span_ref = any(cue in norm_q for cue in _DOC_SPAN_CUES_VI_EN)
        has_topic_shift_cue = any(cue in norm_q for cue in _TOPIC_SHIFT_CUES_VI_EN)
        has_explicit_section = bool(re.search(r"\b(?:chuong|muc|phan|chapter|section|trang|page)\s+[0-9ivx]+", norm_q))

        subj_meaningful = [t for t in _tokenize_simple(subject) if t not in _FILLER_SUBJECT_WORDS] if subject else []
        has_standalone_subject = bool(
            (len(subj_meaningful) >= 2 and not has_pronoun_ref)
            or (len(subj_meaningful) == 1 and len(subj_meaningful[0]) >= 4 and not has_pronoun_ref and not has_prev_answer_ref)
            or has_explicit_section
        )

        is_followup = bool(
            len(tokens) > 0
            and (has_pronoun_ref or has_prev_answer_ref or (not has_standalone_subject and len(tokens) <= 4))
            and not has_topic_shift_cue
        )

        return {
            "raw_query": q,
            "norm_query": norm_q,
            "intent": intent,
            "cms_weight_mode": cms_weight_mode,
            "tokens": tokens,
            "subject": subject,
            "entities": entities,
            "has_pronoun_ref": has_pronoun_ref,
            "has_prev_answer_ref": has_prev_answer_ref,
            "has_doc_span_ref": has_doc_span_ref,
            "has_topic_shift_cue": has_topic_shift_cue,
            "has_standalone_subject": has_standalone_subject,
            "is_followup": is_followup,
            "is_compare": is_compare,
            "is_overview": is_overview,
            "is_section_list": is_section_list,
        }


def compute_dynamic_weights(cms_weight_mode: str) -> Dict[str, float]:
    """
    Dynamic SA-CMS weighting across Level 1 (Segment), Level 2 (Section), Level 3 (Document):
      - detail:           L1=0.70, L2=0.25, L3=0.05
      - section_list:     L1=0.22, L2=0.70, L3=0.08
      - overview_compare: L1=0.10, L2=0.48, L3=0.42
    """
    if cms_weight_mode == "section_list":
        return {"w1": 0.22, "w2": 0.70, "w3": 0.08, "mode": "section_list"}
    if cms_weight_mode == "overview_compare":
        return {"w1": 0.10, "w2": 0.48, "w3": 0.42, "mode": "overview_compare"}
    return {"w1": 0.70, "w2": 0.25, "w3": 0.05, "mode": "detail"}


class ContextResolver:
    """
    Classifies conversation context into 5 explicit types and resolves pronouns/implicit references
    using ConversationMemory + UserContextMemory + UI Context:
      1. `doc_span_ref`     : refers to highlighted text / active section in UI
      2. `topic_shift`      : user switches to a new unrelated topic (strictly no old context bleed)
      3. `new_topic`        : standalone question with its own subject
      4. `prev_answer_ref`  : asks to elaborate/clarify the previous answer
      5. `pronoun_followup` : uses pronouns/demonstratives referring to a prior entity/subject
    """

    @staticmethod
    def _extract_compare_targets(prev_query: str) -> List[str]:
        norm = _strip_accents(prev_query.lower())
        if not any(kw in norm for kw in ("so sanh", "khac nhau", "giong nhau", " vs ", "versus", "compare")):
            return []
        m = re.search(
            r"(?:so\s+sánh|so\s+sanh|khác\s+nhau\s+giữa|giống\s+nhau\s+giữa|compare)\s+(.+?)\s+(?:và|với|vs\.?|versus|and)\s+(.+?)(?:[?!.,]|$)",
            prev_query,
            flags=re.IGNORECASE,
        )
        if m:
            a = _SUBJECT_SUFFIX_RE.sub("", m.group(1)).strip(" ?!.,;:")
            b = _SUBJECT_SUFFIX_RE.sub("", m.group(2)).strip(" ?!.,;:")
            if len(a) >= 2 and len(b) >= 2:
                return [a, b]
        ents = QueryUnderstanding.extract_entities(prev_query)
        return ents[:3] if len(ents) >= 2 else []

    @classmethod
    def resolve(
        cls,
        query: str,
        history: Optional[Sequence[Dict[str, Any]]] = None,
        conv_state: Optional[Dict[str, Any]] = None,
        user_ctx: Optional[Dict[str, Any]] = None,
        ui_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        qa = QueryUnderstanding.analyze(query)
        q = qa["raw_query"]

        ui_selected = str((ui_context or {}).get("selected_text") or "").strip()
        ui_section = str((ui_context or {}).get("active_section") or "").strip()
        if (qa["has_doc_span_ref"] or qa["has_pronoun_ref"]) and (ui_selected or ui_section):
            ui_anchor = ui_selected[:120] if ui_selected else ui_section
            return {
                "resolved_query": f"{q} ({ui_anchor})",
                "context_type": "doc_span_ref",
                "was_contextualized": True,
                "clarification_needed": False,
                "clarification_question": "",
                "resolved_entity": ui_section or ui_selected[:40],
                "subject": qa["subject"],
                "analysis": qa,
            }

        prev_topic = str((conv_state or {}).get("active_topic") or "").strip()
        prev_topic_toks = set(_tokenize_simple(prev_topic))
        curr_toks = set(qa["tokens"])

        if qa["has_topic_shift_cue"]:
            return {
                "resolved_query": q,
                "context_type": "topic_shift",
                "was_contextualized": False,
                "clarification_needed": False,
                "clarification_question": "",
                "resolved_entity": qa["subject"] or (qa["entities"][0] if qa["entities"] else ""),
                "subject": qa["subject"],
                "analysis": qa,
            }

        if not qa["is_followup"]:
            is_shift = bool(
                prev_topic_toks
                and curr_toks
                and len(prev_topic_toks & curr_toks) == 0
                and qa["has_standalone_subject"]
            )
            return {
                "resolved_query": q,
                "context_type": "topic_shift" if is_shift else "new_topic",
                "was_contextualized": False,
                "clarification_needed": False,
                "clarification_question": "",
                "resolved_entity": qa["subject"] or (qa["entities"][0] if qa["entities"] else ""),
                "subject": qa["subject"],
                "analysis": qa,
            }

        # --- v8.0 Typed Contrast-Shift Ellipsis Substitution ("Còn bản 2026 thì sao?", "What about the 2026 revision?") ---
        m_shift = _CONTRAST_SHIFT_RE.match(q)
        if m_shift and history:
            new_slot = (m_shift.group(1) or m_shift.group(2) or "").strip(" ?.,")
            prev_u = next(
                (str(m.get("content", "")).strip() for m in reversed(list(history)[-6:]) if m.get("role") == "user" and str(m.get("content", "")).strip() != q),
                "",
            )
            if new_slot and prev_u:
                new_yr = re.search(r"\b((?:19|20)\d{2})\b", new_slot)
                old_yr = re.search(r"\b((?:19|20)\d{2})\b", prev_u)
                if new_yr and old_yr:
                    rewritten = prev_u.replace(old_yr.group(1), new_yr.group(1))
                    # Strip old rigid version code (e.g. VoltCell-S1 / Helios-K1) when shifting to a new year revision
                    rewritten = re.sub(r"\b[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9]*-[A-Za-z0-9]{1,8}\b", "", rewritten)
                    rewritten = re.sub(r"\s+", " ", rewritten).strip()
                    return {
                        "resolved_query": rewritten,
                        "context_type": "contrast_shift_followup",
                        "was_contextualized": True,
                        "clarification_needed": False,
                        "clarification_question": "",
                        "resolved_entity": new_slot,
                        "subject": new_slot,
                        "analysis": qa,
                    }
                return {
                    "resolved_query": f"{prev_u} — {new_slot}",
                    "context_type": "contrast_shift_followup",
                    "was_contextualized": True,
                    "clarification_needed": False,
                    "clarification_question": "",
                    "resolved_entity": new_slot,
                    "subject": new_slot,
                    "analysis": qa,
                }

        candidates: List[str] = []
        # Priority 1: Comparison winner or concrete answer entity from the immediately preceding assistant turn!
        if conv_state and conv_state.get("comparison_winner"):
            w_ent = str(conv_state["comparison_winner"]).strip()
            if w_ent:
                candidates.append(w_ent)

        prev_user_queries: List[str] = []
        prev_assist_entities: List[str] = []
        prev_assist_bold: List[str] = []
        if history:
            from webapp.reasoning.fact_graph import extract_named_entities, extract_rigid_codes

            recent_hist = [m for m in list(history)[-6:] if str(m.get("content", "")).strip() and str(m.get("content", "")).strip() != q]
            # Extract concrete entities from the MOST RECENT assistant reply first (e.g. "Mariner-C7", "Zephyr-Q", "Dr. Clara Mendoza")
            for m in reversed(recent_hist):
                content = str(m.get("content", "")).strip()
                if m.get("role") == "assistant":
                    first_line = content.splitlines()[0] if content else ""
                    # Bold lead entity or rigid code inside the first line is the highest-confidence antecedent
                    _generic_bold_hdrs = frozenset({
                        "trong tam", "key answer", "co", "khong", "yes", "no",
                        "ket qua so sanh", "so sanh", "tom tat", "bang so sanh",
                        "tong quan", "ket luan", "comparison", "comparison result",
                        "summary", "conclusion",
                    })
                    for bm in re.findall(r"\*\*([^*]{2,50})\*\*", first_line):
                        bm_c = bm.strip(" .:,;-")
                        bm_norm = re.sub(r"\s+", " ", _strip_accents(bm_c.lower())).strip()
                        if (
                            bm_c
                            and bm_norm not in _generic_bold_hdrs
                            and not bm_norm.startswith(("ket qua so sanh", "so sanh ", "tom tat "))
                        ):
                            prev_assist_entities.append(bm_c)
                            prev_assist_bold.append(bm_c)
                    for code in extract_rigid_codes(first_line) + extract_rigid_codes(content[:300]):
                        if code not in prev_assist_entities:
                            prev_assist_entities.append(code)
                    for ne in extract_named_entities(first_line):
                        if ne not in prev_assist_entities:
                            prev_assist_entities.append(ne)
                    # Also capture pinned year if recent assistant turn shifted to a specific year (e.g. 2026)
                    for yr in re.findall(r"\b((?:19|20)\d{2})\b", first_line):
                        if yr not in prev_assist_entities:
                            prev_assist_entities.append(yr)
                    break

            for e in prev_assist_entities:
                if e not in candidates:
                    candidates.append(e)

            for m in reversed(recent_hist):
                content = str(m.get("content", "")).strip()
                if m.get("role") == "user":
                    prev_user_queries.append(content)
                    for code in extract_rigid_codes(content):
                        if code not in candidates:
                            candidates.append(code)
                    for ne in extract_named_entities(content):
                        if ne not in candidates:
                            candidates.append(ne)
                    subj = QueryUnderstanding.extract_vietnamese_subject(content)
                    if subj and subj not in candidates:
                        candidates.append(subj)

        if conv_state:
            for e in conv_state.get("entities") or []:
                es = str(e).strip()
                if es and es not in candidates:
                    candidates.append(es)

        # If query specifically refers to a person ("her", "his", "người đó") prefer a person-name candidate;
        # if query refers to a year/version ("bản đó", "that 2026 cell") prefer a year/code candidate!
        resolved_entity = ""
        if candidates:
            q_low = qa["norm_query"]
            if re.search(r"\b(her|his|nguoi do|tac gia do)\b", q_low):
                person_cand = next(
                    (c for c in candidates if len(c.split()) >= 2 and not any(ch.isdigit() for ch in c) and "-" not in c),
                    "",
                )
                resolved_entity = person_cand or candidates[0]
            elif re.search(r"\b(ban do|ban nay|that revision|that version)\b", q_low):
                yr_cand = next((c for c in candidates if re.search(r"\b(?:19|20)\d{2}\b", c)), "")
                resolved_entity = yr_cand or candidates[0]
            else:
                resolved_entity = candidates[0]

        is_vi_demo_ctx = any(ord(ch) > 127 for ch in q) or any(
            cue in f" {qa['norm_query']} "
            for cue in (
                " bao nhieu", " la gi", " co ", " cua no", " cong suat",
                " do tre", " hieu suat", " chinh xac", " nhu the nao", " khong",
            )
        )
        has_standalone_vi_no = bool(re.search(r"\bnó\b", q, re.IGNORECASE)) or (
            is_vi_demo_ctx and bool(re.search(r"\bno\b", qa["norm_query"]))
        )
        singular_demo = has_standalone_vi_no or any(
            cue in qa["norm_query"]
            for cue in (
                "phuong phap nay", "mo hinh nay", "thuat toan nay", "cach nay",
                "cai nay", "cai do", "khai niem nay", "doi tuong nay",
                "this method", "this model", "this concept",
            )
        )
        if singular_demo and not qa["has_standalone_subject"] and prev_user_queries and not (conv_state and conv_state.get("comparison_winner")):
            comp_targets = cls._extract_compare_targets(prev_user_queries[0])
            comp_norms = [re.sub(r"\s+", " ", _strip_accents(t.lower())).strip() for t in comp_targets if t.strip()]
            bold_norms = [re.sub(r"\s+", " ", _strip_accents(b.lower())).strip() for b in prev_assist_bold if b.strip()]
            matched_bold_targets = {
                cn for cn in comp_norms
                if any(cn == bn or cn in bn or bn in cn for bn in bold_norms)
            }
            assist_is_neutral = (not prev_assist_bold) or (len(matched_bold_targets) >= 2)
            if len(comp_targets) >= 2 and assist_is_neutral:
                opts = ", ".join(f"**{e}**" for e in comp_targets[:3])
                return {
                    "resolved_query": q,
                    "context_type": "pronoun_followup",
                    "was_contextualized": False,
                    "clarification_needed": True,
                    "clarification_question": (
                        f"Trong lượt trước bạn có nhắc đến {opts}. "
                        f"Bạn muốn hỏi về đối tượng nào trong số đó để hệ thống tra cứu chính xác?"
                    ),
                    "resolved_entity": "",
                    "subject": qa["subject"],
                    "analysis": qa,
                }

        if not resolved_entity and prev_topic:
            resolved_entity = prev_topic

        if not resolved_entity and prev_user_queries:
            q_tok_set = set(qa["tokens"])
            prev_toks = [t for t in _tokenize_simple(prev_user_queries[0]) if t not in q_tok_set]
            if prev_toks:
                resolved_entity = " ".join(prev_toks[:5])

        if not resolved_entity and user_ctx and user_ctx.get("working_terms"):
            resolved_entity = " ".join(user_ctx["working_terms"][:4])

        context_type = "prev_answer_ref" if qa["has_prev_answer_ref"] else "pronoun_followup"

        if not resolved_entity:
            return {
                "resolved_query": q,
                "context_type": "new_topic",
                "was_contextualized": False,
                "clarification_needed": False,
                "clarification_question": "",
                "resolved_entity": "",
                "subject": qa["subject"],
                "analysis": qa,
            }

        # Direct in-place pronoun/demonstrative substitution (clean natural retrieval query, zero token dilution!)
        rewritten_q = q
        padded_norm_q = f" {qa['norm_query']} "
        is_vi_pronoun_ctx = any(ord(ch) > 127 for ch in rewritten_q) or any(
            cue in padded_norm_q
            for cue in (
                " mau do", " mau nay", " cai nay", " cai do", " thiet bi ", " cua no",
                " bao nhieu", " chinh xac", " phan tram", " do tre", " cong suat",
                " hieu suat", " bo nho", " khong", " thi sao", " co do ", " co bao ",
                " la gi", " nhu the nao", " nguoi do", " ban do", " dong do",
            )
        )
        pronoun_sub_patterns = [
            r"\b(?:mẫu|mau)\s+(?:nhanh|cao|thấp|thap|nhẹ|nhe|lớn|lon)\s+(?:hơn|hon)\s+(?:đó|do)\b",
            r"\b(?:(?:còn|con)\s+)?(?:thiết\s+bị|thiet\s+bi|mẫu|mau|dòng|dong|bản|ban|người|nguoi|cái|cai)\s+(?:đó|do|này|nay)\b",
            r"\b(?:của\s+)?nó\b",
        ]
        if is_vi_pronoun_ctx:
            pronoun_sub_patterns.append(r"\b(?:cua\s+)?no\b")
        pronoun_sub_patterns.extend([
            r"\b(?:that\s+(?:20\d{2}\s+)?(?:cell|model|device|runtime|version|revision)|this\s+(?:model|method|device))\b",
            r"\b(?:its|her|his|it)\b",
        ])
        replaced = False
        for pat in pronoun_sub_patterns:
            m_sub = re.search(pat, rewritten_q, re.IGNORECASE)
            if m_sub:
                span_txt = m_sub.group(0)
                low_span = span_txt.lower()
                prefix_keep = "của " if low_span.startswith("của ") else ("cua " if low_span.startswith("cua ") else "")
                rewritten_q = rewritten_q[: m_sub.start()] + prefix_keep + resolved_entity + rewritten_q[m_sub.end() :]
                replaced = True
                break
        if not replaced and resolved_entity.lower() not in rewritten_q.lower():
            rewritten_q = f"{rewritten_q} ({resolved_entity})"

        return {
            "resolved_query": re.sub(r"\s+", " ", rewritten_q).strip(),
            "context_type": context_type,
            "was_contextualized": True,
            "clarification_needed": False,
            "clarification_question": "",
            "resolved_entity": resolved_entity,
            "subject": qa["subject"] or resolved_entity,
            "analysis": qa,
        }


class ContextFusion:
    """
    Combines Current Query + Conversation Context + User Context + Document Context
    with explicit source attribution and token-budget control.
    """

    @staticmethod
    def fuse(
        current_query: str,
        resolution: Dict[str, Any],
        conv_state: Optional[Dict[str, Any]],
        user_ctx: Optional[Dict[str, Any]],
        citations: Sequence[Dict[str, Any]],
        max_doc_chars: int = 4500,
    ) -> Dict[str, Any]:
        doc_items: List[Dict[str, Any]] = []
        used_chars = 0
        for c in citations:
            txt = str(c.get("text", ""))
            if used_chars + len(txt) > max_doc_chars and doc_items:
                break
            used_chars += len(txt)
            doc_items.append({
                "index": c.get("index"),
                "doc_id": c.get("doc_id"),
                "doc_name": c.get("doc_name"),
                "section_id": c.get("section_id", ""),
                "parent_section_id": c.get("parent_section_id", ""),
                "section": c.get("section"),
                "page_number": c.get("page_number"),
                "segment_id": c.get("chunk_id"),
                "score": c.get("score"),
            })

        return {
            "current_query": current_query,
            "resolved_query": resolution.get("resolved_query", current_query),
            "intent": resolution.get("analysis", {}).get("intent", "lookup"),
            "was_contextualized": bool(resolution.get("was_contextualized", False)),
            "resolved_entity": resolution.get("resolved_entity", ""),
            "conversation_context": {
                "active_topic": (conv_state or {}).get("active_topic", ""),
                "entities": (conv_state or {}).get("entities", [])[:6],
            },
            "user_context": {
                "active_goal": (user_ctx or {}).get("active_goal", ""),
                "working_terms": (user_ctx or {}).get("working_terms", [])[:8],
            },
            "document_context": doc_items,
            "token_budget_est": max(1, (used_chars + len(current_query)) // 4),
        }


class MultiTimescaleMemory:
    """
    Thread-safe hierarchical memory manager (Levels 0-3) with zero GPU overhead.
    """

    def __init__(self, max_cached_docs: int = 64) -> None:
        self._lock = threading.RLock()
        self.max_cached_docs = max(8, int(max_cached_docs))
        # Keyed by (doc_id, section) -> SectionMemoryNode
        self._sections: Dict[Tuple[str, str], SectionMemoryNode] = {}
        # Keyed by doc_id -> DocumentMemoryNode
        self._documents: Dict[str, DocumentMemoryNode] = {}
        # Keyed by doc_id -> latest version delta dict (Level-3 Version-Delta Memory)
        self._version_deltas: Dict[str, Dict[str, Any]] = {}

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    # Backward-compatible wrapper
    @staticmethod
    def contextualize_query(
        query: str,
        history: Optional[Sequence[Dict[str, Any]]] = None,
        max_turns: int = 3,
    ) -> Tuple[str, bool]:
        res = ContextResolver.resolve(query=query, history=history)
        return res["resolved_query"], bool(res["was_contextualized"])

    # ------------------------------------------------------------------
    # Level 2 & Level 3: Hierarchical Section & Document Indexing
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_numeric_unit(text: str) -> Tuple[Optional[float], str, str]:
        """Normalizes Vietnamese/English quantitative values & units for cross-document conflict auditing."""
        low = _strip_accents(text.lower())
        patterns = [
            (r"(\d+(?:[.,]\d+)?)\s*%", 1.0, "%"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:phan\s+tram)", 1.0, "%"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:ty\s*dong|ty\b)", 1e9, "VND"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:trieu\s*dong|trieu\b)", 1e6, "VND"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:nghin\s*dong|ngan\s*dong)", 1e3, "VND"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:nam\b)", 365.0, "ngay"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:thang\b)", 30.0, "ngay"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:ngay\b)", 1.0, "ngay"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:gio\b)", 1.0, "gio"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:mili\s*giay|ms\b)", 1.0, "ms"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:mmhg\b)", 1.0, "mmHg"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:ky\s*tu\b)", 1.0, "ky_tu"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:diem\b)", 1.0, "diem"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:met\b)", 1.0, "met"),
            (r"(\d+(?:[.,]\d+)?)\s*(?:tan\b)", 1.0, "tan"),
        ]
        for pat, mult, unit in patterns:
            m = re.search(pat, low)
            if m:
                raw_num = m.group(1).replace(",", ".")
                try:
                    return round(float(raw_num) * mult, 4), unit, m.group(0).strip()
                except ValueError:
                    continue
        return None, "", ""

    @staticmethod
    def _detect_polarity(text: str) -> str:
        low = _strip_accents(text.lower())
        if any(k in low for k in ("mien ", "khong ap dung", "khong bat buoc", "exempt", "optional")):
            return "exempt"
        if any(k in low for k in ("nghiem cam", "khong duoc", "cam ", "prohibited", "forbidden")):
            return "prohibited"
        if any(k in low for k in ("bat buoc", "phai ", "toi thieu", "must", "mandatory", "required")):
            return "mandatory"
        return "neutral"

    @classmethod
    def _extract_fact_cards(cls, section: str, texts: Sequence[str], max_cards: int = 10) -> List[Dict[str, Any]]:
        """Extracts structured Level-2 Fact-Cards (subject, value_std, unit, polarity) with zero external LLM."""
        cards: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        _unit_stop = {
            "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "co",
            "theo", "quy", "dinh", "muc", "dat", "tang", "giam", "hon", "duoi", "tren", "len", "thanh",
            "ty", "trieu", "nghin", "dong", "thang", "ngay", "nam", "gio", "phan", "tram", "diem", "met",
            "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has",
            "more", "less", "than", "into", "over", "under", "about", "such", "also", "been", "being",
            "an", "as", "at", "by", "in", "is", "it", "of", "on", "or", "to", "be", "we", "our", "its",
            "trang", "page", "section", "chapter", "chuong", "muc", "bang", "hinh", "table", "figure",
        }
        for t in texts:
            for raw_ln in t.splitlines():
                ln = re.sub(r"^[-*•]\s+", "", raw_ln.strip())
                if len(ln) < 18 or ln.startswith("#") or ln.startswith("```"):
                    continue
                if re.match(r"^\|[\s:\-|]+\|$", ln):
                    continue
                sig = _strip_accents(ln.lower())[:80]
                if sig in seen:
                    continue
                nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", ln)
                val_std, unit, raw_val_str = cls._parse_numeric_unit(ln)
                polarity = cls._detect_polarity(ln)
                low = _strip_accents(ln.lower())
                if ln.startswith("|") and "|" in ln[1:]:
                    kind = "table"
                elif val_std is not None or (nums and any(k in low for k in ("%", "ty", "trieu", "diem", "gio", "ngay", "ms", "mmhg", "met", "tan", "ppl", "f1", "em", "dat", "tang", "giam", "toi thieu", "toi da"))):
                    kind = "metric"
                elif re.search(r"\b(?:la\s+mot|duoc\s+dinh\s+nghia|khai\s+niem|is\s+a|refers\s+to|consists\s+of)\b", low) or re.match(r"^[^:\n]{3,60}:\s+\S", ln):
                    kind = "definition"
                elif polarity != "neutral" or any(k in low for k in ("khong qua", "quy dinh", "shall", "require", "duoc huong")):
                    kind = "rule"
                else:
                    continue
                seen.add(sig)
                subj_toks = [
                    w for w in _tokenize_simple(f"{section} {ln}")
                    if not w.isdigit() and len(w) >= 2 and w not in _unit_stop
                ]
                body_toks = [
                    w for w in _tokenize_simple(ln)
                    if not w.isdigit() and len(w) >= 2 and w not in _unit_stop
                ]
                cards.append({
                    "kind": kind,
                    "section": section,
                    "text": ln[:320],
                    "numbers": ", ".join(nums[:6]),
                    "value_std": val_std,
                    "unit": unit,
                    "raw_value": raw_val_str,
                    "polarity": polarity,
                    "subject_tokens": list(dict.fromkeys(subj_toks))[:14],
                    "body_tokens": list(dict.fromkeys(body_toks))[:14],
                })
                if len(cards) >= max_cards:
                    return cards
        return cards

    def detect_cross_doc_conflicts(
        self,
        allowed_doc_ids: Optional[Set[str]] = None,
        max_conflicts: int = 12,
    ) -> List[Dict[str, Any]]:
        """
        Level-3 Cross-Document Conflict Auditor (<80ms CPU, 0% external LLM):
        Scans Level-2 Fact-Cards across all active documents to uncover hidden numeric discrepancies
        (e.g. Contract A: 5% vs Addendum B: 12%) and opposing policy rules (mandatory vs exempt).
        """
        pool: List[Tuple[SectionMemoryNode, Dict[str, Any], Set[str]]] = []
        with self._lock:
            for (did, _sec), node in self._sections.items():
                if allowed_doc_ids is not None and did not in allowed_doc_ids:
                    continue
                for fc in node.fact_cards:
                    st = set(fc.get("subject_tokens") or [])
                    if len(st) >= 2:
                        pool.append((node, fc, st))

        # Fast inverted-index candidate pairing (<15ms even across 20 large documents)
        token_postings: Dict[str, List[int]] = {}
        for idx_p, (_node, _fc, st) in enumerate(pool):
            for tok in st:
                token_postings.setdefault(tok, []).append(idx_p)

        cand_counts: Dict[Tuple[int, int], int] = {}
        for idxs in token_postings.values():
            if len(idxs) < 2 or len(idxs) > 80:
                continue
            for a_pos in range(len(idxs)):
                ia = idxs[a_pos]
                doc_a_id = pool[ia][0].doc_id
                for b_pos in range(a_pos + 1, len(idxs)):
                    ib = idxs[b_pos]
                    if doc_a_id == pool[ib][0].doc_id:
                        continue
                    pair = (ia, ib) if ia < ib else (ib, ia)
                    cand_counts[pair] = cand_counts.get(pair, 0) + 1

        conflicts: List[Dict[str, Any]] = []
        seen_pairs: Set[Tuple[str, str, str]] = set()
        for (i, j), shared_n in sorted(cand_counts.items(), key=lambda x: -x[1]):
            if shared_n < 2:
                continue
            node_a, fc_a, st_a = pool[i]
            node_b, fc_b, st_b = pool[j]
            shared = st_a & st_b
            if len(shared) < 2:
                continue
            body_a = set(fc_a.get("body_tokens") or [])
            body_b = set(fc_b.get("body_tokens") or [])
            if body_a and body_b and len(body_a & body_b) < 2:
                # Two unrelated sentences that only happen to share a section heading
                continue
            jacc = len(shared) / max(1, len(st_a | st_b))
            sec_cos = max(0.0, float(np.dot(node_a.vector, node_b.vector)))
            if jacc < 0.25 and sec_cos < 0.30:
                continue

            va, ua = fc_a.get("value_std"), fc_a.get("unit", "")
            vb, ub = fc_b.get("value_std"), fc_b.get("unit", "")
            pa, pb = fc_a.get("polarity", "neutral"), fc_b.get("polarity", "neutral")

            conflict_kind = ""
            severity = "medium"
            if va is not None and vb is not None and ua and ua == ub:
                rel_diff = abs(float(va) - float(vb)) / max(abs(float(va)), abs(float(vb)), 1e-6)
                if rel_diff >= 0.05:
                    conflict_kind = "numeric_mismatch"
                    severity = "high" if rel_diff >= 0.20 else "medium"
            elif {pa, pb} in ({"mandatory", "exempt"}, {"mandatory", "prohibited"}):
                conflict_kind = "policy_polarity_conflict"
                severity = "high"

            if not conflict_kind:
                continue

            pair_key = (
                min(node_a.doc_id, node_b.doc_id),
                max(node_a.doc_id, node_b.doc_id),
                f"{conflict_kind}:{ua or pa}:{','.join(sorted(list(shared))[:3])}",
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            ordered_subj = [t for t in (fc_a.get("subject_tokens") or []) if t in shared][:6]
            conflicts.append({
                "kind": conflict_kind,
                "severity": severity,
                "subject": " ".join(ordered_subj) if ordered_subj else " ".join(sorted(list(shared))[:6]),
                "unit": ua,
                "similarity": round(max(jacc, sec_cos), 3),
                "doc_a": node_a.doc_name.split(" (")[0],
                "doc_a_id": node_a.doc_id,
                "section_a": node_a.section,
                "val_a": fc_a.get("raw_value") or fc_a.get("polarity", ""),
                "text_a": fc_a["text"],
                "doc_b": node_b.doc_name.split(" (")[0],
                "doc_b_id": node_b.doc_id,
                "section_b": node_b.section,
                "val_b": fc_b.get("raw_value") or fc_b.get("polarity", ""),
                "text_b": fc_b["text"],
            })
            if len(conflicts) >= max_conflicts:
                break

        conflicts.sort(key=lambda c: (0 if c["severity"] == "high" else 1, -c["similarity"]))
        return conflicts

    @staticmethod
    def diff_document_versions(
        doc_id: str,
        doc_name: str,
        from_version: int,
        to_version: int,
        old_sections: Dict[str, str],
        new_sections: Dict[str, str],
    ) -> Dict[str, Any]:
        """Computes structured Level-3 Version-Delta Memory between v1 and v2 sections & numeric metrics."""
        old_keys = set(old_sections.keys())
        new_keys = set(new_sections.keys())
        added = sorted(new_keys - old_keys)
        removed = sorted(old_keys - new_keys)
        modified: List[Dict[str, Any]] = []
        for sec in sorted(old_keys & new_keys):
            old_txt = (old_sections[sec] or "").strip()
            new_txt = (new_sections[sec] or "").strip()
            if old_txt == new_txt:
                continue
            ratio = difflib.SequenceMatcher(None, old_txt, new_txt).ratio()
            if ratio >= 0.995:
                continue
            old_nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", old_txt)
            new_nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", new_txt)
            modified.append({
                "section": sec,
                "similarity": round(ratio, 3),
                "old_excerpt": old_txt[:220],
                "new_excerpt": new_txt[:220],
                "old_numbers": old_nums[:8],
                "new_numbers": new_nums[:8],
            })
        return {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "from_version": int(from_version),
            "to_version": int(to_version),
            "added_sections": added[:12],
            "removed_sections": removed[:12],
            "modified_sections": modified[:12],
            "has_changes": bool(added or removed or modified),
            "updated_at": time.time(),
        }

    def record_version_delta(self, doc_id: str, delta: Dict[str, Any]) -> None:
        with self._lock:
            self._version_deltas[doc_id] = delta

    def get_version_deltas(self, allowed_doc_ids: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for did, d in self._version_deltas.items():
                if allowed_doc_ids is not None and did not in allowed_doc_ids:
                    continue
                out.append(d)
            out.sort(key=lambda x: float(x.get("updated_at", 0.0)), reverse=True)
            return out

    def get_section_text_map(self, doc_id: str) -> Dict[str, str]:
        with self._lock:
            return {sec: node.summary for (did, sec), node in self._sections.items() if did == doc_id}

    @staticmethod
    def _extract_section_summary(texts: Sequence[str], max_sents: int = 2) -> str:
        """Extracts representative sentences from a section using keyword centrality."""
        candidates: List[str] = []
        for t in texts:
            for ln in t.splitlines():
                s = ln.strip()
                if not s or s.startswith("#") or s.startswith("|") or s.startswith("```"):
                    continue
                s = re.sub(r"^[-*•]\s+", "", s)
                if len(s) > 25:
                    candidates.append(s)
        if not candidates:
            joined = " ".join(t.strip() for t in texts if t.strip())
            return joined[:280].replace("\n", " ")

        tf: Dict[str, int] = {}
        sent_tokens: List[List[str]] = []
        for c in candidates[:30]:
            toks = _tokenize_simple(c)
            sent_tokens.append(toks)
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1

        scored: List[Tuple[float, int, str]] = []
        for idx, (c, toks) in enumerate(zip(candidates[:30], sent_tokens)):
            if not toks:
                continue
            score = sum(tf.get(tok, 0) for tok in set(toks)) / (len(toks) ** 0.5)
            if idx == 0:
                score *= 1.15
            scored.append((score, idx, c))

        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(scored[:max_sents], key=lambda x: x[1])
        return " ".join(c[2] for c in chosen)[:360]

    def index_document(
        self,
        doc_id: str,
        doc_name: str,
        chunks: Sequence[Any],
        warnings: Optional[List[str]] = None,
    ) -> None:
        """Builds Level-2 (Section) and Level-3 (Document) memory nodes for one document."""
        with self._lock:
            self.remove_document(doc_id)
            if not chunks:
                return

            sec_groups: Dict[str, List[Any]] = {}
            parents = {}
            all_term_counts: Dict[str, int] = {}
            for ch in chunks:
                sec = getattr(ch, "section", "Tổng quan") or "Tổng quan"
                path = getattr(ch, "section_path", "") or sec
                sec_groups.setdefault(path, []).append(ch)
                titles = path.split(" > ")
                ancestors = getattr(ch, "ancestor_ids", ())
                for depth, uid in enumerate(ancestors):
                    key = " > ".join(titles[:depth + 1])
                    parents.setdefault(key, (uid, ancestors[depth - 1] if depth else None, []))[2].append(ch)
                for tok in _tokenize_simple(getattr(ch, "text", "")):
                    all_term_counts[tok] = all_term_counts.get(tok, 0) + 1

            sec_summaries: List[str] = []
            sec_ids: List[str] = []
            sec_relations: List[str] = []
            objectives_scope = ""
            conclusions = ""

            for sec_idx, (path, ch_list) in enumerate(sec_groups.items()):
                sec = getattr(ch_list[0], "section", "") or path
                summary = self._extract_section_summary([c.text for c in ch_list], max_sents=2)
                sec_summaries.append(f"{sec}: {summary}")
                sec_id = getattr(ch_list[0], "section_id", f"{doc_id}::sec_{sec_idx}")
                parent_sec_id = getattr(ch_list[0], "parent_section_id", None)
                sec_ids.append(sec_id)
                if parent_sec_id:
                    sec_relations.append(f"{parent_sec_id} -> {sec_id}")

                sec_terms: Dict[str, int] = {}
                for c in ch_list:
                    for tok in _tokenize_simple(getattr(c, "text", "")):
                        sec_terms[tok] = sec_terms.get(tok, 0) + 1
                key_concepts = [k for k, _ in sorted(sec_terms.items(), key=lambda x: -x[1])[:8]]

                norm_sec = _strip_accents(sec.lower())
                if not objectives_scope and any(k in norm_sec for k in ("muc tieu", "tong quan", "gioi thieu", "abstract", "introduction", "scope")):
                    objectives_scope = summary
                if any(k in norm_sec for k in ("ket luan", "conclusion", "discussion", "tong ket")):
                    conclusions = summary

                vec = embed_text_local(f"{sec}. {summary}", dim=384)
                fact_cards = self._extract_fact_cards(sec, [c.text for c in ch_list], max_cards=10)
                self._sections[(doc_id, path)] = SectionMemoryNode(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section_id=sec_id,
                    parent_section_id=parent_sec_id,
                    section=sec,
                    summary=summary,
                    vector=vec,
                    key_concepts=key_concepts,
                    segment_ids=[c.chunk_id for c in ch_list],
                    fact_cards=fact_cards,
                )

            # Keep structural parents even when their first paragraph belongs to a child.
            for path, (uid, parent_id, descendants) in parents.items():
                if path in sec_groups:
                    continue
                title = path.split(" > ")[-1]
                summary = self._extract_section_summary([c.text for c in descendants[:3]], max_sents=2)
                self._sections[(doc_id, path)] = SectionMemoryNode(
                    doc_id=doc_id, doc_name=doc_name, section_id=uid,
                    parent_section_id=parent_id, section=title, summary=summary,
                    vector=embed_text_local(f"{path}. {summary}", dim=384),
                    key_concepts=list(dict.fromkeys(_tokenize_simple(title)))[:8],
                    segment_ids=[c.chunk_id for c in descendants], fact_cards=[],
                )
                sec_ids.append(uid)
                if parent_id:
                    sec_relations.append(f"{parent_id} -> {uid}")

            top_terms = [
                k for k, _ in sorted(all_term_counts.items(), key=lambda x: -x[1])[:12]
            ]
            doc_summary = " | ".join(sec_summaries[:4])[:500]
            text_sample = " ".join(
                (getattr(ch, "section", "") + " " + getattr(ch, "text", ""))
                for ch in chunks[:6]
            )[:3200]
            domain_tag, version_tags = _infer_doc_domain_and_versions(doc_name, text_sample)
            self._documents[doc_id] = DocumentMemoryNode(
                doc_id=doc_id,
                doc_name=doc_name,
                summary=doc_summary,
                key_terms=top_terms,
                num_sections=len(sec_ids),
                main_topics=list(sec_groups.keys())[:8],
                objectives_scope=objectives_scope or (sec_summaries[0] if sec_summaries else ""),
                conclusions=conclusions or (sec_summaries[-1] if sec_summaries else ""),
                section_relations=sec_relations[:20],
                section_ids=sec_ids,
                warnings=list(warnings or []),
                domain_tag=domain_tag,
                version_tags=version_tags,
            )
            self._evict_if_needed()

    def get_document_node(self, doc_id: str) -> Optional[DocumentMemoryNode]:
        with self._lock:
            return self._documents.get(doc_id)

    def remove_document(self, doc_id: str) -> None:
        with self._lock:
            drop_keys = [k for k in self._sections if k[0] == doc_id]
            for k in drop_keys:
                self._sections.pop(k, None)
            self._documents.pop(doc_id, None)

    def clear(self) -> None:
        with self._lock:
            self._sections.clear()
            self._documents.clear()

    def _evict_if_needed(self) -> None:
        if len(self._documents) <= self.max_cached_docs:
            return
        by_age = sorted(self._documents.values(), key=lambda d: d.last_accessed)
        excess = len(self._documents) - self.max_cached_docs
        for d in by_age[:excess]:
            if not d.doc_id.startswith("builtin_"):
                self.remove_document(d.doc_id)

    # ------------------------------------------------------------------
    # Bottom-Up Multi-Timescale Routing: Đoạn (L1) -> Mục (L2) -> Tài liệu (L3)
    # ------------------------------------------------------------------
    def route_bottom_up(
        self,
        query: str,
        chunk_candidates: Sequence[Tuple[float, Any]],
        allowed_doc_ids: Set[str],
        weights: Optional[Dict[str, float]] = None,
        episodic_boosts: Optional[Dict[Tuple[str, str], float]] = None,
    ) -> Dict[str, Any]:
        """
        Bottom-up CMS routing matching the research report:
          1. Đoạn (L1): raw candidate scores from BM25 + Vector + Episodic Working Memory EMA
          2. Mục (L2): aggregate L1 chunk signals into SectionMemoryNodes + parent↔child tree propagation
          3. Tài liệu (L3): aggregate L2 section signals into DocumentMemoryNodes (key_terms + objectives/conclusions)
        """
        w = weights or {"w1": 0.70, "w2": 0.25, "w3": 0.05, "mode": "detail"}
        q_vec = embed_text_local(query, dim=384)
        q_toks = set(_tokenize_simple(query))
        ep_map = episodic_boosts or {}

        sec_l1_agg: Dict[Tuple[str, str], float] = {}
        for sc, ch in chunk_candidates:
            key = (ch.doc_id, getattr(ch, "section_path", "") or ch.section)
            prev = sec_l1_agg.get(key, 0.0)
            sec_l1_agg[key] = max(prev, sc) + 0.25 * min(prev, sc)

        sec_scores: Dict[Tuple[str, str], float] = {}
        sec_id_to_key: Dict[str, Tuple[str, str]] = {}
        with self._lock:
            for key, node in self._sections.items():
                if node.doc_id in allowed_doc_ids:
                    sec_id_to_key[node.section_id] = key

            for key, l1_sc in sec_l1_agg.items():
                node = self._sections.get(key)
                if node is None or node.doc_id not in allowed_doc_ids:
                    continue
                cos = max(0.0, float(np.dot(q_vec, node.vector)))
                sec_toks = set(_tokenize_simple(node.section))
                title_overlap = (len(q_toks & sec_toks) / max(1, len(q_toks))) if (q_toks and sec_toks) else 0.0
                concept_overlap = (
                    len(q_toks & set(node.key_concepts)) / max(1, len(q_toks))
                    if (q_toks and node.key_concepts)
                    else 0.0
                )
                ep_ema = float(ep_map.get((node.doc_id, node.section_id), 0.0))
                sec_scores[key] = round(
                    l1_sc * (1.0 + 0.45 * cos + 0.30 * title_overlap + 0.20 * concept_overlap + 0.15 * ep_ema),
                    4,
                )

            # Parent↔child hierarchy score propagation across L2 SectionMemoryNodes
            prop_updates: Dict[Tuple[str, str], float] = {}
            for key, s_sc in list(sec_scores.items()):
                node = self._sections.get(key)
                visited = {key}
                while node and node.parent_section_id in sec_id_to_key:
                    p_key = sec_id_to_key[node.parent_section_id]
                    if p_key in visited or p_key[0] != key[0]:
                        break
                    visited.add(p_key)
                    s_sc *= 0.25
                    prop_updates[p_key] = max(prop_updates.get(p_key, 0.0), s_sc)
                    node = self._sections.get(p_key)
            for p_key, bonus in prop_updates.items():
                sec_scores[p_key] = round(sec_scores.get(p_key, 0.0) + bonus, 4)

            doc_l2_agg: Dict[str, float] = {}
            for (did, _), s_sc in sec_scores.items():
                prev = doc_l2_agg.get(did, 0.0)
                doc_l2_agg[did] = max(prev, s_sc) + 0.20 * min(prev, s_sc)

            doc_scores: Dict[str, float] = {}
            for did, l2_sc in doc_l2_agg.items():
                d_node = self._documents.get(did)
                if d_node is None:
                    continue
                d_node.last_accessed = time.time()
                l3_vocab = set(d_node.key_terms) | set(_tokenize_simple(f"{d_node.objectives_scope} {d_node.conclusions}"))
                key_overlap = (
                    len(q_toks & l3_vocab) / max(1, len(q_toks))
                    if q_toks and l3_vocab
                    else 0.0
                )
                doc_scores[did] = round(l2_sc * (1.0 + 0.30 * key_overlap), 4)

        max_sec = max(sec_scores.values()) if sec_scores else 1.0
        max_doc = max(doc_scores.values()) if doc_scores else 1.0
        sec_norm = {k: round(v / max(max_sec, 1e-6), 4) for k, v in sec_scores.items()}
        doc_norm = {k: round(v / max(max_doc, 1e-6), 4) for k, v in doc_scores.items()}
        return {
            "routing_path": "Đoạn (L1+EMA) → Mục (L2+Tree) → Tài liệu (L3)",
            "weights": w,
            "section_boost": sec_norm,
            "document_boost": doc_norm,
        }

    def recall_l2_l3_memory(
        self,
        query: str,
        allowed_doc_ids: Set[str],
        max_items: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Pure Level-2 (Section Fact-Cards & Summaries) + Level-3 (Document Objectives/Conclusions) recall
        without touching Level-0 raw chunks.
        """
        q_vec = embed_text_local(query, dim=384)
        q_toks = set(_tokenize_simple(query))
        if not q_toks:
            return []
        candidates: List[Tuple[float, Dict[str, Any]]] = []
        with self._lock:
            for (did, sec), node in self._sections.items():
                if did not in allowed_doc_ids:
                    continue
                cos = max(0.0, float(np.dot(q_vec, node.vector)))
                # Check structured Fact-Cards first (highest fidelity)
                for fc in node.fact_cards:
                    ftoks = set(_tokenize_simple(f"{sec} {fc['text']}"))
                    ov = len(q_toks & ftoks) / max(1, len(q_toks))
                    sc = 0.65 * ov + 0.35 * cos
                    if ov >= 0.35 or sc >= 0.42:
                        candidates.append((
                            sc + 0.08,
                            {
                                "level": f"Mức 2 (Fact-Card • {fc['kind']})",
                                "source": f"{node.doc_name.split(' (')[0]} › {sec}",
                                "text": fc["text"],
                                "score": round(sc, 4),
                            },
                        ))
                # Section consolidated summary
                stoks = set(_tokenize_simple(f"{sec} {node.summary}"))
                ov_s = len(q_toks & stoks) / max(1, len(q_toks))
                sc_s = 0.60 * ov_s + 0.40 * cos
                if ov_s >= 0.35 or sc_s >= 0.42:
                    candidates.append((
                        sc_s,
                        {
                            "level": "Mức 2 (Mục)",
                            "source": f"{node.doc_name.split(' (')[0]} › {sec}",
                            "text": node.summary,
                            "score": round(sc_s, 4),
                        },
                    ))

            for did, d_node in self._documents.items():
                if did not in allowed_doc_ids:
                    continue
                l3_txt = " ".join(p for p in (d_node.objectives_scope, d_node.conclusions) if p).strip() or d_node.summary
                dtoks = set(_tokenize_simple(f"{d_node.doc_name} {l3_txt}"))
                ov_d = len(q_toks & dtoks) / max(1, len(q_toks))
                if ov_d >= 0.35:
                    candidates.append((
                        0.65 * ov_d + 0.10,
                        {
                            "level": "Mức 3 (Tài liệu)",
                            "source": d_node.doc_name.split(" (")[0],
                            "text": l3_txt[:360],
                            "score": round(ov_d, 4),
                        },
                    ))

        candidates.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = []
        seen_sig: Set[str] = set()
        for _, item in candidates:
            sig = _strip_accents(item["text"].lower())[:80]
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            out.append(item)
            if len(out) >= max_items:
                break
        return out

    def get_section_summaries(self, doc_id: str, section_prefix: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns Level-2 SectionMemoryNode summaries (used when Subtree Expansion exceeds Token Budget)."""
        out: List[Dict[str, Any]] = []
        with self._lock:
            for (did, sec), node in self._sections.items():
                if did != doc_id:
                    continue
                if section_prefix and section_prefix.lower() not in sec.lower():
                    continue
                out.append({
                    "doc_id": did,
                    "doc_name": node.doc_name,
                    "section_id": node.section_id,
                    "section_path": sec,
                    "parent_section_id": node.parent_section_id,
                    "section": node.section,
                    "summary": node.summary,
                    "key_concepts": list(node.key_concepts),
                    "segment_count": len(node.segment_ids),
                })
        return out

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "level2_sections": len(self._sections),
                "level2_fact_cards": sum(len(n.fact_cards) for n in self._sections.values()),
                "level3_documents": len(self._documents),
                "level3_deltas": len(self._version_deltas),
            }
