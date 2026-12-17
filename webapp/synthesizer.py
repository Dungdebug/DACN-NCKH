"""
Decoupled Answer Synthesizer ("Bộ Diễn Đạt") for Hybrid Multi-Timescale CMS.

Memory (`webapp/cms_memory.py` + `LocalVectorStore`) selects and verifies evidence;
Synthesizer focuses solely on phrasing, formatting, or optional neural/local-LLM
rewriting without altering or fabricating facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


def _strip_accents_lower(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s.lower()


_SYNTH_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "not",
    "can", "will", "what", "which", "who", "when", "where", "why", "how", "into", "about",
    "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "co", "hay",
    "toi", "minh", "ban", "giup", "ve", "gi", "nhu", "nao", "nhieu", "sao", "de", "den", "khi",
    "tai", "lieu", "bai", "nay", "kia", "tu",
})


def _tok_norm(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", _strip_accents_lower(text))
        if (len(w) >= 2 or w.isdigit()) and w not in _SYNTH_STOPWORDS
    }


_CONCEPT_INTENT_RE = re.compile(
    r"(?:\bkhai\s+niem\b|\bdinh\s+nghia\b|\bla\s+gi\b|\by\s+nghia\b|\bban\s+chat\b"
    r"|\bkhai\s+quat\b|\bhieu\s+nhu\s+the\s+nao\b|\bwhat\s+is\b|\bwhat\s+are\b"
    r"|\bdefine\b|\bdefinition\s+of\b|\bconcept\s+of\b|\bmeaning\s+of\b)",
    re.IGNORECASE,
)

_CONCEPT_EXCLUDE_RE = re.compile(
    r"(?:\b(?:chuong|chapter|table|bang|figure|fig|hinh)\s*\d+\b|\bso\s+sanh\b|\bcompare\b|\bdanh\s+sach\b|\bliet\s+ke\b"
    r"|\b(?:cac|nhung)\s+(?:luong|buoc|chuc\s+nang|thanh\s+phan|yeu\s+cau|tinh\s+nang|giai\s+doan)\b)",
    re.IGNORECASE,
)

_CONCEPT_FILLER_TOKENS = frozenset({
    "khai", "niem", "dinh", "nghia", "la", "gi", "y", "ban", "chat", "quat",
    "giai", "thich", "cho", "toi", "minh", "biet", "ve", "cua", "trong", "cai",
    "bai", "nay", "do", "file", "tep", "tai", "lieu", "cac", "nhung", "nhieu",
    "mot", "chinh", "co", "duoc", "hieu", "nhu", "the", "nao", "what", "is",
    "are", "define", "definition", "concept", "meaning", "of", "in", "this",
    "paper", "doc", "document", "files", "explain", "about", "tell", "me",
})

_DEF_SIGNAL_RE = re.compile(
    r"(?:\bla\s+(?:mot|qua\s+trinh|phuong\s+phap|he\s+thong|kien\s+truc|co\s+che|giao\s+thuc|mo\s+hinh|ky\s+thuat|cong\s+cu|nen\s+tang|ung\s+dung|cach|khai\s+niem|dang|loai|tap\s+hop|chuong\s+trinh|phan\s+mem|thuat\s+toan)\b"
    r"|\bduoc\s+dinh\s+nghia\b|\bduoc\s+hieu\s+la\b|\bkhai\s+niem\b|\bde\s+cap\s+den\b|\bco\s+nghia\s+la\b|\bdong\s+vai\s+tro\b|\bcho\s+phep\b|\bbao\s+gom\b"
    r"|\bis\s+(?:a|an|the)\b|\brefers?\s+to\b|\bdefined\s+as\b|\bdenotes?\b|\brepresents?\b|\bconsists?\s+of\b|\bintroduces?\b|\bproposes?\b|\bis\s+designed\s+to\b|\bparadigm\b|\bframework\b|\bmechanism\b)",
    re.IGNORECASE,
)


def detect_concept_query(query: str, doc_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Detects concept/definition queries and extracts the target concept term & tokens."""
    norm_q = _strip_accents_lower(query)
    if not norm_q or not _CONCEPT_INTENT_RE.search(norm_q) or _CONCEPT_EXCLUDE_RE.search(norm_q):
        return {
            "is_concept": False,
            "concept_term": "",
            "concept_tokens": set(),
            "is_whole_doc_concept": False,
        }

    # Collect filename tokens so "khai niem cua bai 2380600401 la gi" strips doc-id tokens cleanly
    doc_tok_set: set = set()
    for dn in (doc_names or []):
        base = _strip_accents_lower(dn.split(" (")[0])
        base = re.sub(r"\.[a-z0-9]{2,5}$", "", base)
        for tok in re.findall(r"[a-z0-9]+", base):
            if len(tok) >= 3:
                doc_tok_set.add(tok)

    raw_toks = re.findall(r"[a-z0-9]+", norm_q)
    concept_toks_list = [
        t for t in raw_toks
        if (len(t) >= 2 or t.isdigit())
        and t not in _CONCEPT_FILLER_TOKENS
        and t not in _SYNTH_STOPWORDS
        and not (t in doc_tok_set and (t.isdigit() or len(t) >= 6))
    ]

    # Build a readable concept label from the original query (strip trailing "là gì" first, then "trong file/bài...")
    cleaned_display = re.sub(
        r"(?i)^(?:hãy|cho\s+(?:tôi|mình)\s+biết|giải\s+thích|nêu|trình\s+bày)?\s*"
        r"(?:khái\s+niệm|định\s+nghĩa|ý\s+nghĩa|bản\s+chất|what\s+is|what\s+are|define|definition\s+of|concept\s+of)\s*(?:của|về)?\s*",
        "",
        (query or "").strip(),
    )
    cleaned_display = re.sub(r"(?i)\s*(?:là\s+gì|như\s+thế\s+nào)\s*\??$", "", cleaned_display).strip(" ?!.:,")
    cleaned_display = re.sub(
        r"(?i)\s*(?:trong|của|ở)\s+(?:bài|tài\s+liệu|file|tệp|các\s+tài\s+liệu|các\s+file)?\s*[A-Za-z0-9_.\-À-ỹ\s]*$",
        lambda m: "" if any(w in _strip_accents_lower(m.group(0)) for w in ("bai", "tai lieu", "file", "tep", ".pdf", ".docx", ".md", ".txt")) else m.group(0),
        cleaned_display,
    ).strip(" ?!.:,")

    concept_tokens = set(concept_toks_list)
    is_whole_doc = len(concept_tokens) == 0
    if is_whole_doc:
        cleaned_display = ""

    return {
        "is_concept": True,
        "concept_term": cleaned_display[:90],
        "concept_tokens": concept_tokens,
        "is_whole_doc_concept": is_whole_doc,
    }


@dataclass
class SynthesisResult:
    answer: str
    engine_name: str
    telemetry: Dict[str, Any] = field(default_factory=dict)


class BaseSynthesizer:
    """Interface for all answer synthesizers."""

    def synthesize(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        q_tokens: set,
        extra: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        raise NotImplementedError


class StructuredExtractiveSynthesizer(BaseSynthesizer):
    """
    Zero-VRAM, deterministic extractive synthesizer.
    Preserves exact Markdown tables, numbers, and source citations.
    """

    @staticmethod
    def _split_paragraphs(text: str) -> List[str]:
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text.strip()) if b.strip()]
        paras: List[str] = []
        for b in raw_blocks:
            lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
            if not lines:
                continue
            buf_lines: List[str] = []
            for ln in lines:
                is_struct = bool(
                    ln.startswith("#")
                    or re.match(r"^[-*•+]\s+", ln)
                    or re.match(r"^\d+[\.\)]\s+", ln)
                    or re.match(r"^[a-zA-Z]\)\s+", ln)
                    or re.match(r"^[A-ZÀ-Ỹ][^:\n]{3,75}:\s+\S", ln)
                    or re.match(r"^\d+(?:\.\d+)+\.?\s+[A-ZÀ-Ỹ]", ln)
                )
                if is_struct:
                    if buf_lines:
                        paras.append(" ".join(buf_lines))
                        buf_lines = []
                    paras.append(ln)
                else:
                    buf_lines.append(ln)
            if buf_lines:
                paras.append(" ".join(buf_lines))
        return paras

    @staticmethod
    def _is_list_or_continuation(p: str) -> bool:
        s = p.lstrip()
        return bool(
            re.match(r"^[-*•+]\s+", s)
            or re.match(r"^\d+[\.\)]\s+", s)
            or re.match(r"^[a-zA-Z]\)\s+", s)
        )

    @staticmethod
    def _is_new_block_boundary(p: str, started_on_heading: bool = False) -> bool:
        s = p.strip()
        if re.match(r"^#{1,4}\s+", s) or re.match(r"^\d+(?:\.\d+)+\.?\s+[A-ZÀ-Ỹ]", s):
            return True
        # When starting on a heading/slide title (no colon), following "Label: detail" lines are CHILD items, not a new section!
        if not started_on_heading and re.match(r"^[^:\n]{4,70}:\s+\S", s) and not StructuredExtractiveSynthesizer._is_list_or_continuation(s):
            return True
        return False

    @classmethod
    def find_exact_block(
        cls,
        query: str,
        text: str,
        q_tokens: set,
        next_text: Optional[str] = None,
    ) -> Optional[str]:
        """
        Matches a specific named sub-section, slide title, or 'Label: body' paragraph
        and returns the complete block including any child 'Label: detail' items and bullets.
        """
        paras = cls._split_paragraphs(text)
        if not paras or not q_tokens:
            return None

        norm_q = _strip_accents_lower(query)
        q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
        best_idx = -1
        best_score = 0.0

        for idx, p in enumerate(paras):
            if p.startswith("#") or p.startswith("|") or p.startswith("```"):
                continue
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", p, re.IGNORECASE) and len(p) < 180:
                continue

            label_score = 0.0
            label_match = re.match(r"^([^:\n]{4,90}):\s+", p)
            if label_match:
                label_norm = _strip_accents_lower(label_match.group(1))
                label_toks = {t for t in _tok_norm(label_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(label_norm)
                if label_toks and (label_norm in norm_q or len(label_toks & q_clean) / len(label_toks) >= 0.72):
                    label_score = 5.5
            elif len(p) <= 95 and not p.endswith((".", "!", "?")):
                head_norm = _strip_accents_lower(re.sub(r"^(?:#{1,4}\s+|\d+(?:\.\d+)*\.?\s+)", "", p))
                head_toks = {t for t in _tok_norm(head_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(head_norm)
                if head_toks and (head_norm in norm_q or len(head_toks & q_clean) / len(head_toks) >= 0.65):
                    label_score = 5.2

            p_toks = _tok_norm(p)
            coverage = len(p_toks & q_clean) / max(1, len(q_clean))
            score = label_score + coverage * 3.0
            if score > best_score and (label_score > 0 or coverage >= 0.70):
                best_score = score
                best_idx = idx

        if best_idx < 0:
            return None

        head_p = paras[best_idx]
        started_on_heading = not bool(re.match(r"^[^:\n]{4,90}:\s+\S", head_p)) and len(head_p) <= 100
        collected: List[str] = [f"**{head_p}**" if started_on_heading else head_p]
        total_chars = len(head_p)

        for j in range(best_idx + 1, len(paras)):
            nxt = paras[j]
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", nxt, re.IGNORECASE) and len(nxt) < 180:
                continue
            if cls._is_new_block_boundary(nxt, started_on_heading=started_on_heading):
                break
            if total_chars + len(nxt) > 2200:
                break
            # Format child "Label: detail" under a heading cleanly as bold bullet items
            if started_on_heading and re.match(r"^([^:\n]{3,75}):\s+(.+)$", nxt):
                m_c = re.match(r"^([^:\n]{3,75}):\s+(.+)$", nxt)
                collected.append(f"- **{m_c.group(1).strip()}:** {m_c.group(2).strip()}")
            elif started_on_heading and not cls._is_list_or_continuation(nxt):
                collected.append(f"- {nxt}")
            else:
                collected.append(nxt)
            total_chars += len(nxt)

        # Continue scanning into adjacent chunk until the next topic boundary
        if next_text and total_chars < 2200:
            next_paras = cls._split_paragraphs(next_text)
            for np_txt in next_paras:
                if cls._is_new_block_boundary(np_txt, started_on_heading=started_on_heading) or total_chars + len(np_txt) > 2200:
                    break
                if started_on_heading and re.match(r"^([^:\n]{3,75}):\s+(.+)$", np_txt):
                    m_c = re.match(r"^([^:\n]{3,75}):\s+(.+)$", np_txt)
                    collected.append(f"- **{m_c.group(1).strip()}:** {m_c.group(2).strip()}")
                else:
                    collected.append(np_txt)
                total_chars += len(np_txt)

        # Never return a useless 1-line title-only stub with zero content!
        if started_on_heading and len(collected) <= 1 and len(head_p) < 100:
            return None

        return "\n".join(collected) if started_on_heading else "\n\n".join(collected)

    @classmethod
    def _generate_followup_questions(
        cls,
        query: str,
        citations: List[Dict[str, Any]],
        exclude_text: str = "",
    ) -> List[str]:
        norm_q = _strip_accents_lower(query)
        norm_ex = _strip_accents_lower(exclude_text[:200])
        suggestions: List[str] = []
        seen: set = set()
        for c in citations[:6]:
            for p in cls._split_paragraphs(c.get("text", "")):
                m = re.match(r"^([^:\n]{5,65}):\s+\S", p)
                if not m:
                    continue
                lbl = m.group(1).strip().lstrip("#-*• ").strip()
                lbl_norm = _strip_accents_lower(lbl)
                if not lbl or lbl_norm in norm_q or (norm_ex and lbl_norm in norm_ex):
                    continue
                if re.match(r"^(?:hinh|figure|fig|bang|table)\s+\d+", lbl_norm):
                    continue
                if lbl_norm not in seen:
                    seen.add(lbl_norm)
                    suggestions.append(f"- {lbl} là gì?")
                if len(suggestions) >= 3:
                    return suggestions
            sec = str(c.get("section", "")).strip()
            sec_norm = _strip_accents_lower(sec)
            if sec and sec_norm not in norm_q and sec_norm not in seen and "tong quan" not in sec_norm:
                seen.add(sec_norm)
                suggestions.append(f"- Chi tiết nội dung mục **{sec}** là gì?")
                if len(suggestions) >= 3:
                    return suggestions
        return suggestions

    @classmethod
    def find_exact_paragraph(cls, query: str, text: str, q_tokens: set) -> Optional[str]:
        """Backward-compatible alias returning the matched exact block."""
        return cls.find_exact_block(query, text, q_tokens)

    @classmethod
    def extract_best_sentences(cls, text: str, q_tokens: set, max_items: int = 3) -> List[str]:
        paras = cls._split_paragraphs(text)
        if not paras:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        # Score paragraphs with stopword-filtered specificity weighting (rarer/longer terms & digits count more)
        def _spec_weight(toks: set) -> float:
            w = 0.0
            for t in toks:
                if t.isdigit() or len(t) >= 6:
                    w += 1.6
                elif len(t) >= 4:
                    w += 1.2
                else:
                    w += 0.8
            return w

        q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
        scored_paras: List[Tuple[float, int, str]] = []
        for idx, p in enumerate(paras):
            if p.startswith("#") or p.startswith("|") or p.startswith("```"):
                continue
            p_toks = _tok_norm(p)
            overlap = _spec_weight(p_toks & q_clean)
            label_m = re.match(r"^([^:\n]{4,90}):\s+", p)
            label_bonus = 0.0
            if label_m:
                lt = _tok_norm(label_m.group(1))
                if lt and len(lt & q_clean) / len(lt) >= 0.6:
                    label_bonus = 4.5
            scored_paras.append((overlap * 2.0 + label_bonus, idx, p))

        if not scored_paras:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        scored_paras.sort(key=lambda x: (-x[0], x[1]))
        top_sc, top_idx, top_p = scored_paras[0]
        # If top matched paragraph is a short slide/section title without body, collect its immediate child lines too!
        if len(top_p) <= 95 and not top_p.endswith((".", "!", "?")) and not re.match(r"^[^:\n]{4,80}:\s+\S", top_p):
            child_items: List[str] = [f"**{top_p}**"]
            for nxt_p in paras[top_idx + 1 : top_idx + 1 + max_items + 2]:
                if re.match(r"^#{1,4}\s+", nxt_p) or (re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+", nxt_p, re.IGNORECASE) and len(nxt_p) < 180):
                    continue
                if re.match(r"^([^:\n]{3,75}):\s+(.+)$", nxt_p):
                    mc = re.match(r"^([^:\n]{3,75}):\s+(.+)$", nxt_p)
                    child_items.append(f"- **{mc.group(1).strip()}:** {mc.group(2).strip()}")
                else:
                    child_items.append(f"- {nxt_p}")
                if len(child_items) >= max_items + 2:
                    break
            if len(child_items) > 1:
                return ["\n".join(child_items)]

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top_p) if len(s.strip()) > 15]
        if not sents:
            return [top_p]
        if len(sents) <= max_items:
            return sents

        scored_cands: List[Tuple[float, int, str]] = []
        for pos, cand in enumerate(sents):
            toks = _tok_norm(cand)
            overlap = _spec_weight(toks & q_clean)
            scored_cands.append((overlap * 2.0 + (0.2 if pos == 0 else 0.0), pos, cand))
        scored_cands.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(scored_cands[:max_items], key=lambda x: x[1])
        return [c[2] for c in chosen]

    @classmethod
    def _clean_concept_sentences(cls, text: str) -> List[str]:
        """Joins PDF soft line-wraps, filters cover/TOC/headings/tables/code, and returns complete prose sentences."""
        # Step 1: Join soft-wrapped PDF lines inside each paragraph so sentences never break mid-line
        merged_blocks: List[str] = []
        buf: List[str] = []
        in_code = False

        def _flush() -> None:
            if buf:
                joined = re.sub(r"-\s+", "", " ".join(buf))
                joined = re.sub(r"\s+", " ", joined).strip()
                if joined:
                    merged_blocks.append(joined)
                buf.clear()

        for raw_ln in (text or "").splitlines():
            ln = raw_ln.strip()
            if ln.startswith("```"):
                _flush()
                in_code = not in_code
                continue
            if in_code:
                continue
            if not ln:
                _flush()
                continue
            if ln.startswith("#") or ln.startswith("|") or ln.startswith(">"):
                _flush()
                continue
            if ln.count("....") >= 2 or re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", ln, re.IGNORECASE):
                _flush()
                continue
            # Start a fresh block on explicit bullets or numbered headings
            if re.match(r"^[-*•+]\s+", ln):
                _flush()
                buf.append(re.sub(r"^[-*•+]\s+", "", ln).strip())
                continue
            if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ]", ln) and len(ln) < 95 and not ln.endswith((".", "!", "?")):
                _flush()
                continue
            buf.append(ln)
        _flush()

        # Step 2: Split merged paragraphs into complete, clean sentences
        out: List[str] = []
        for blk in merged_blocks:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\[(\"'])", blk)
            for s in parts:
                s = re.sub(r"\s+", " ", s).strip()
                if len(s) < 32:
                    continue
                if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", s, re.IGNORECASE) and len(s) < 180:
                    continue
                if re.match(r"^\d+(?:\.\d+)*\.?\s+[^.!?]{0,95}$", s):
                    continue
                if s.count("http://") + s.count("https://") >= 2:
                    continue
                # Skip CLI shell commands and numeric benchmark table dumps
                if re.match(r"^(?:python3?|pip3?|git|cd|uvicorn|pytest|npm|npx|curl)\s+", s, re.IGNORECASE):
                    continue
                toks_raw = s.split()
                if len(toks_raw) >= 6:
                    num_toks = sum(1 for tk in toks_raw if re.match(r"^\d+(?:[.,]\d+)?%?$", tk))
                    if num_toks / len(toks_raw) >= 0.28:
                        continue
                # Skip cover-page / student-ID / ALL-CAPS TOC headers (e.g. "CHƯƠNG II: ... NGUYỄN TẤN KIỆT 2380601152")
                if re.search(r"\b2[0-9]{7,9}\b", s):
                    continue
                # Strip leading ALL-CAPS slide banner prefix like "TỔNG QUAN VỀ ĐỀ TÀI " or "ƯU ĐIỂM "
                s = re.sub(r"^(?:[A-ZÀ-ỸĐ0-9–\-]{2,}\s+){2,}(?=[A-ZÀ-Ỹ][a-zà-ỹ])", "", s).strip()
                if len(s) < 26:
                    continue
                letters = [ch for ch in s if ch.isalpha()]
                if not letters or (sum(1 for ch in letters if ch.isupper()) / len(letters)) >= 0.58:
                    continue
                # Accept complete sentences OR substantive slide bullets / "Term: explanation" lines (>= 35 chars)
                if not s.endswith((".", "!", "?", ")")) and len(s) < 38:
                    continue
                out.append(s)
        return out

    @classmethod
    def _synthesize_concept(
        cls,
        query: str,
        citations: List[Dict[str, Any]],
        concept_info: Dict[str, Any],
    ) -> Optional[SynthesisResult]:
        """
        Precision Concept / Definition Extractor (0% external LLM):
        Extracts ONLY crisp definition sentences and directly related core properties
        from 1 or multiple matching documents instead of dumping long raw paragraphs.
        """
        concept_term = concept_info.get("concept_term", "")
        concept_tokens: set = set(concept_info.get("concept_tokens") or set())
        is_whole_doc = bool(concept_info.get("is_whole_doc_concept"))
        norm_term = _strip_accents_lower(concept_term) if concept_term else ""

        def _norm_key(s: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", _strip_accents_lower(s))).strip()

        def _is_dup_sent(s: str, seen_list: List[Tuple[str, set]]) -> bool:
            k = _norm_key(s)
            if len(k) < 18:
                return True
            tset = set(k.split())
            for pk, pt in seen_list:
                if k == pk or (len(k) >= 30 and (k in pk or pk in k)):
                    return True
                if tset and pt and (len(tset & pt) / max(1, len(tset | pt))) >= 0.72:
                    return True
            return False

        # Group citations by normalized base document name (collapse duplicate copies of the same PDF)
        doc_groups: List[Tuple[str, List[Dict[str, Any]]]] = []
        group_map: Dict[str, int] = {}
        for c in citations:
            short_name = c["doc_name"].split(" (")[0].strip()
            canon_name = re.sub(r"\s*_\d+_(?=\.[a-z0-9]+$)", "", short_name, flags=re.IGNORECASE).lower()
            if canon_name not in group_map:
                group_map[canon_name] = len(doc_groups)
                doc_groups.append((short_name, [c]))
            else:
                doc_groups[group_map[canon_name]][1].append(c)

        per_doc_extractions: List[Dict[str, Any]] = []
        global_seen: List[Tuple[str, set]] = []

        for short_doc, d_cits in doc_groups[:4]:
            scored_sents: List[Tuple[float, bool, int, str, Dict[str, Any]]] = []
            has_overview_slide = any(c.get("is_concept_overview_slide") for c in d_cits)
            for c_idx, c in enumerate(d_cits[:6]):
                sec_norm = _strip_accents_lower(c.get("section", ""))
                txt_head_norm = _strip_accents_lower((c.get("text", "") or "")[:140])
                is_overview_chunk = bool(c.get("is_concept_overview_slide")) or any(
                    k in sec_norm or k in txt_head_norm
                    for k in ("khai niem", "dinh nghia", "tong quan", "gioi thieu", "abstract", "introduction", "overview", "co so ly thuyet", "definition", "nhiem vu", "thuc trang", "muc dich")
                )
                sec_def_bonus = 2.4 if is_overview_chunk else 0.0
                sents = cls._clean_concept_sentences(c.get("text", ""))
                for s_pos, sent in enumerate(sents):
                    s_norm = _strip_accents_lower(sent)
                    s_toks = _tok_norm(sent)
                    has_def_cue = bool(_DEF_SIGNAL_RE.search(s_norm)) or bool(re.match(r"^[^:\n]{3,65}:\s+\S", sent)) or any(
                        k in s_norm for k in ("xay dung ung dung", "ho tro ", "su dung mo hinh", "tap trung vao", "muc dich:")
                    )

                    if not is_whole_doc and concept_tokens:
                        matched_toks = s_toks & concept_tokens
                        cov = len(matched_toks) / max(1, len(concept_tokens))
                        exact_phrase = bool(norm_term and len(norm_term) >= 3 and norm_term in s_norm)
                        # If a doc's title matched the concept query and we pulled its Overview/Concept slide,
                        # allow overview sentences describing that system even when phrasing uses synonyms ("nhắn tin" vs "chat")
                        if not exact_phrase and cov == 0.0:
                            if not (has_overview_slide and is_overview_chunk and has_def_cue):
                                continue
                        if len(concept_tokens) >= 2 and not exact_phrase and len(matched_toks) < 2 and not has_def_cue and not is_overview_chunk:
                            continue
                        early_bonus = 1.8 if (exact_phrase and s_norm.find(norm_term) < 75) else (1.0 if is_overview_chunk and s_pos <= 2 else (0.7 if cov >= 0.6 and s_pos <= 1 else 0.0))
                        score = (
                            (6.0 if exact_phrase else 0.0)
                            + cov * 4.5
                            + (4.2 if has_def_cue else 0.0)
                            + early_bonus
                            + sec_def_bonus
                        )
                    else:
                        score = (
                            (4.5 if has_def_cue else 0.0)
                            + sec_def_bonus * 1.5
                            + (1.5 if c_idx == 0 and s_pos <= 2 else 0.0)
                        )
                        if score < 1.5:
                            continue

                    # Conciseness shaping: prefer crisp sentences (45-340 chars), penalize walls of text
                    slen = len(sent)
                    if 45 <= slen <= 340:
                        score += 1.0
                    elif slen > 480:
                        score -= 2.2
                    scored_sents.append((score, has_def_cue, c_idx * 100 + s_pos, sent, c))

            if not scored_sents:
                continue

            scored_sents.sort(key=lambda x: (-x[0], x[2]))
            # Pick 2-3 crisp core definition sentences + up to 3 concise related bullet sentences
            def_sents: List[Tuple[str, Dict[str, Any]]] = []
            rel_sents: List[Tuple[str, Dict[str, Any]]] = []
            def_chars = 0
            max_defs = 3 if len(doc_groups) == 1 else 2
            max_rels = 3 if len(doc_groups) == 1 else 2

            for sc, has_def, _ord, sent, c in scored_sents:
                if _is_dup_sent(sent, global_seen):
                    continue
                k = _norm_key(sent)
                if len(def_sents) < max_defs and (has_def or not def_sents) and def_chars + len(sent) <= 520:
                    def_sents.append((sent, c))
                    def_chars += len(sent)
                    global_seen.append((k, set(k.split())))
                elif len(rel_sents) < max_rels and len(sent) <= 360:
                    rel_sents.append((sent, c))
                    global_seen.append((k, set(k.split())))
                if len(def_sents) >= max_defs and len(rel_sents) >= max_rels:
                    break

            if def_sents:
                per_doc_extractions.append({
                    "doc_name": short_doc,
                    "primary_cit": def_sents[0][1],
                    "def_sents": def_sents,
                    "rel_sents": rel_sents,
                })

        if not per_doc_extractions:
            return None

        title_label = concept_term or (per_doc_extractions[0]["doc_name"] if len(per_doc_extractions) == 1 else "Tài liệu liên quan")
        parts: List[str] = []

        def _fmt_sec_pg(cit: Dict[str, Any]) -> str:
            sec = str(cit.get("section", "")).strip()
            pg = cit.get("page_number")
            if pg and f"trang {pg}" not in _strip_accents_lower(sec):
                return f"{sec} • Trang {pg}" if sec else f"Trang {pg}"
            return sec or (f"Trang {pg}" if pg else "")

        if len(per_doc_extractions) == 1:
            ex = per_doc_extractions[0]
            c0 = ex["primary_cit"]
            loc_tag = _fmt_sec_pg(c0)
            parts.append(f"### Khái niệm: {title_label} (*{ex['doc_name']}* • {loc_tag}) `[{c0['index']}]`" if loc_tag else f"### Khái niệm: {title_label} (*{ex['doc_name']}*) `[{c0['index']}]`")
            def_text = " ".join(s for s, _ in ex["def_sents"])
            parts.append(def_text)
            if ex["rel_sents"]:
                rel_lines = [f"- {s} `[{c['index']}]`" for s, c in ex["rel_sents"]]
                parts.append("**Ý liên quan trực tiếp trong tài liệu:**\n" + "\n".join(rel_lines))
            parts.append(
                f"> *Trích xuất đúng khái niệm trọng tâm từ **{ex['doc_name']}** (*{c0['section']}* • độ khớp **{c0['relevance_pct']}%**). Bấm thẻ nguồn bên dưới nếu muốn xem nguyên đoạn.*"
            )
        else:
            parts.append(f"### Khái niệm: {title_label} (tổng hợp gọn từ {len(per_doc_extractions)} tài liệu liên quan)")
            for idx_d, ex in enumerate(per_doc_extractions, start=1):
                c0 = ex["primary_cit"]
                loc_tag = _fmt_sec_pg(c0)
                block_lines = [f"#### {idx_d}. {ex['doc_name']} (*{loc_tag}*) `[{c0['index']}]`"]
                def_text = " ".join(s for s, _ in ex["def_sents"])
                block_lines.append(f"- **Khái niệm cốt lõi:** {def_text}")
                for s, c in ex["rel_sents"]:
                    block_lines.append(f"- **Liên quan:** {s} `[{c['index']}]`")
                parts.append("\n".join(block_lines))
            parts.append(
                f"> *Đã lọc đúng định nghĩa và ý liên quan trực tiếp từ **{len(per_doc_extractions)} tài liệu** (đã loại nội dung lan man và trùng lặp). Bấm thẻ nguồn bên dưới để xem nguyên văn.*"
            )

        return SynthesisResult(
            answer="\n\n".join(parts),
            engine_name="Structured Concept Extractor (SA-CMS)",
        )

    def synthesize(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        q_tokens: set,
        extra: Optional[Dict[str, Any]] = None,
    ) -> SynthesisResult:
        if not citations:
            return SynthesisResult(
                answer=(
                    "Không tìm thấy thông tin phù hợp trong các tài liệu đang bật.\n\n"
                    "**Gợi ý:**\n"
                    "- Kiểm tra xem bạn đã bật tài liệu liên quan ở cột **Kho Tài Liệu** bên trái chưa.\n"
                    "- Hoặc tải thêm tài liệu `.pdf`, `.docx`, `.md`, `.txt` mới bằng nút **📎** ngay khung nhập liệu."
                ),
                engine_name="Structured Extractive Synthesizer",
            )

        # Precision Concept/Definition Mode: return crisp definition + directly related bullets (1 or N files)
        concept_info = (extra or {}).get("concept_info")
        if concept_info is None:
            concept_info = detect_concept_query(query, doc_names=[c.get("doc_name", "") for c in citations])
        if concept_info.get("is_concept") and not (extra or {}).get("is_chapter_overview") and not (extra or {}).get("is_compare"):
            concept_res = self._synthesize_concept(query, citations, concept_info)
            if concept_res is not None:
                return concept_res

        primary = citations[0]
        parts: List[str] = []

        if "| :---" in primary["text"] or "| :-:" in primary["text"]:
            parts.append(
                f"Dựa trên tài liệu **{primary['doc_name']}** (*{primary['section']}*) `[1]`, "
                f"dưới đây là nội dung & số liệu chính xác:\n"
            )
            parts.append(primary["text"])
            if len(citations) > 1:
                parts.append("\n### Thông tin bổ sung từ các nguồn liên quan")
                for c in citations[1:3]:
                    key_lines = self.extract_best_sentences(c["text"], q_tokens, max_items=2)
                    if key_lines:
                        parts.append(f"- **{c['section']}** `[{c['index']}]`: " + " ".join(key_lines))
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        parts.append("Dựa trên phân tích các tài liệu đang hoạt động, dưới đây là câu trả lời tổng hợp cho câu hỏi của bạn:\n")
        seen_norms: List[str] = []
        seen_tok_sets: List[set] = []

        def _norm_s(s: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.strip().lower())).strip()

        def _is_duplicate(s: str) -> bool:
            k = _norm_s(s)
            if not k or len(k) < 12:
                return True
            toks = set(k.split())
            for prev_k, prev_toks in zip(seen_norms, seen_tok_sets):
                if k == prev_k:
                    return True
                if len(k) >= 25 and (k in prev_k or prev_k in k):
                    return True
                if toks and prev_toks:
                    jacc = len(toks & prev_toks) / max(1, len(toks | prev_toks))
                    if jacc >= 0.96:
                        return True
            return False

        def _filter_unique(sents: List[str]) -> List[str]:
            out: List[str] = []
            for s in sents:
                # Skip standalone figure/table captions like "Hình 2.18: Hình ảnh Activity Diagram..."
                if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", s.strip(), re.IGNORECASE) and len(s.strip()) < 180:
                    continue
                if not _is_duplicate(s):
                    k = _norm_s(s)
                    seen_norms.append(k)
                    seen_tok_sets.append(set(k.split()))
                    out.append(s)
            return out

        def _empty_section_result() -> SynthesisResult:
            sec_label = primary.get("section_path") or primary.get("section") or "mục/chương được yêu cầu"
            short_d = primary["doc_name"].split(" (")[0]
            return SynthesisResult(
                answer=(
                    f"Không có câu trả lời (nội dung trống): mục/chương **{sec_label}** "
                    f"trong tài liệu *{short_d}* không có nội dung chi tiết bên trong."
                ),
                engine_name="Structured Extractive Synthesizer",
            )

        is_chapter_overview = bool((extra or {}).get("is_chapter_overview")) or bool(primary.get("is_section_exact"))
        if is_chapter_overview:
            # Group chunks by (doc_name, section) so identical section headers are never repeated
            grouped: List[Tuple[str, str, List[Dict[str, Any]]]] = []
            group_idx: Dict[Tuple[str, str], int] = {}
            for c in citations:
                key = (c["doc_name"], c["section"])
                if key not in group_idx:
                    group_idx[key] = len(grouped)
                    grouped.append((c["doc_name"], c["section"], [c]))
                else:
                    grouped[group_idx[key]][2].append(c)

            for doc_name, sec_title, sec_cits in grouped:
                sec_bullets: List[str] = []
                for c in sec_cits:
                    # Extract ALL non-caption, non-heading paragraphs in original order for complete section coverage
                    paras = [p for p in self._split_paragraphs(c["text"]) if not p.startswith("#")]
                    unique_paras = _filter_unique(paras)
                    for up in unique_paras:
                        cleaned_p = re.sub(r"^[-*•]\s+", "", up).strip()
                        sec_bullets.append(f"- {cleaned_p} `[{c['index']}]`")
                if sec_bullets:
                    short_doc = doc_name.split(" (")[0]
                    sec_label = sec_cits[0].get("section_path") or sec_title
                    pg = sec_cits[0].get("page_number")
                    pg_tag = f" • Trang {pg}" if pg else ""
                    parts.append(f"### {sec_label} (*{short_doc}{pg_tag}*)")
                    parts.append("\n".join(sec_bullets))

            if len(parts) <= 1:
                return _empty_section_result()

            if primary.get("token_budget_fallback"):
                parts.append(
                    f"> *Ghi chú: Chương/mục vượt quá ngân sách token, hệ thống tự động tổng hợp từ **tóm tắt Mức 2 (Section Memory)** của **{len(citations)} mục**. Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
                )
            else:
                parts.append(
                    f"> *Ghi chú: Đã tổng hợp đầy đủ **{len(citations)} đoạn** thuộc đúng phạm vi chương/mục bạn yêu cầu (đã lọc trùng lặp). Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
                )
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        # Canonical distinct document list (collapse duplicate copies like foo.pdf and foo _2_.pdf)
        canon_docs = list(dict.fromkeys(
            re.sub(r"\s*_\d+_(?=\.[a-z0-9]+$)", "", c["doc_name"].split(" (")[0].strip(), flags=re.IGNORECASE).lower()
            for c in citations
        ))
        matched_docs = list(dict.fromkeys(c["doc_name"] for c in citations))
        is_compare = bool((extra or {}).get("is_compare"))

        # Check for exact named block(s) ONLY when answer stays within 1 canonical document
        # (So multi-file queries NEVER silently drop File 2, File 3, File 4!)
        exact_blocks: List[Tuple[Dict[str, Any], str]] = []
        if len(canon_docs) == 1 and not is_compare:
            same_doc_cits = sorted(citations[:4], key=lambda c: (c.get("page_number") or 0, c.get("order_index") or 0))
            for idx_c, cand_c in enumerate(same_doc_cits):
                nxt_txt = None
                if idx_c + 1 < len(same_doc_cits):
                    nxt_c = same_doc_cits[idx_c + 1]
                    if (
                        nxt_c["doc_name"] == cand_c["doc_name"]
                        and nxt_c["section"] == cand_c["section"]
                        and nxt_c.get("order_index", -1) == cand_c.get("order_index", -99) + 1
                    ):
                        nxt_txt = nxt_c["text"]
                found_blk = self.find_exact_block(query, cand_c["text"], q_tokens, next_text=nxt_txt)
                if found_blk and not _is_duplicate(found_blk):
                    seen_norms.append(_norm_s(found_blk))
                    seen_tok_sets.append(set(_norm_s(found_blk).split()))
                    exact_blocks.append((cand_c, found_blk))
        if exact_blocks:
            for exact_cit, exact_para in exact_blocks:
                pg = exact_cit.get("page_number")
                pg_tag = f" • Trang {pg}" if pg else ""
                parts.append(f"### {exact_cit['section']} (*{exact_cit['doc_name'].split(' (')[0]}{pg_tag}*) `[{exact_cit['index']}]`")
                parts.append(exact_para)
            all_exact_txt = "\n".join(b for _, b in exact_blocks)
            followups = self._generate_followup_questions(query, citations, exclude_text=all_exact_txt)
            if followups:
                parts.append("### Gợi ý câu hỏi tiếp theo\n" + "\n".join(followups))
            top_exact_cit = exact_blocks[0][0]
            parts.append(
                f"> *Ghi chú: Trích xuất chính xác và đầy đủ **{len(exact_blocks)} phần** phù hợp nhất từ tài liệu (độ khớp **{top_exact_cit['relevance_pct']}%**). Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
            )
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        lead_sents = _filter_unique(self.extract_best_sentences(primary["text"], q_tokens, max_items=3))
        if lead_sents:
            parts.append(f"### Tóm tắt chính `[{primary['index']}]`")
            parts.append(" ".join(lead_sents))

        max_cits = min(15, max(5, 2 * len(matched_docs)))
        detail_bullets: List[str] = []
        seen_sections: set = set()
        if is_compare and len(matched_docs) >= 2:
            # Structured Cross-Document Comparison Matrix (Level-3 Multi-Doc Synthesis)
            by_doc_cmp: Dict[str, List[Dict[str, Any]]] = {}
            for c in citations[:max_cits]:
                by_doc_cmp.setdefault(c["doc_name"], []).append(c)
            rows = [
                "| Tài liệu | Mục liên quan | Số liệu / Thông tin đối chiếu | Nguồn |",
                "| :--- | :--- | :--- | :---: |",
            ]
            for d_name, d_cits in by_doc_cmp.items():
                short_d = d_name.split(" (")[0].replace("|", "/")
                c0 = d_cits[0]
                sents = self.extract_best_sentences(c0["text"], q_tokens, max_items=2)
                summary_cell = (" ".join(sents) if sents else c0["text"][:200]).replace("\n", " ").replace("|", "/")[:240]
                sec_cell = str(c0["section"]).replace("|", "/")[:60]
                rows.append(f"| **{short_d}** | {sec_cell} | {summary_cell} | `[{c0['index']}]` |")
            parts.append("### Ma trận đối chiếu đa tài liệu (Mức 3 SA-CMS)\n\n" + "\n".join(rows))
        elif len(matched_docs) >= 2:
            # Group multi-document evidence cleanly by document so every matched file is represented
            by_doc: Dict[str, List[Dict[str, Any]]] = {}
            for c in citations[:max_cits]:
                by_doc.setdefault(c["doc_name"], []).append(c)
            for d_name, d_cits in by_doc.items():
                short_d = d_name.split(" (")[0]
                d_lines: List[str] = []
                for c in d_cits:
                    blk = self.find_exact_block(query, c["text"], q_tokens)
                    if blk and not _is_duplicate(blk):
                        seen_norms.append(_norm_s(blk))
                        seen_tok_sets.append(set(_norm_s(blk).split()))
                        pg = c.get("page_number")
                        pg_tag = f" • Trang {pg}" if (pg and f"trang {pg}" not in _strip_accents_lower(c["section"])) else ""
                        d_lines.append(f"- **{c['section']}**{pg_tag} `[{c['index']}]`:\n{blk}")
                        continue
                    sents = _filter_unique(self.extract_best_sentences(c["text"], q_tokens, max_items=3))
                    if not sents:
                        continue
                    pg = c.get("page_number")
                    pg_tag = f" • Trang {pg}" if (pg and f"trang {pg}" not in _strip_accents_lower(c["section"])) else ""
                    d_lines.append(f"- **{c['section']}**{pg_tag} `[{c['index']}]`: {' '.join(sents)}")
                if d_lines:
                    parts.append(f"### Tài liệu: {short_d}\n" + "\n".join(d_lines))
        else:
            for c in citations[1:max_cits]:
                same_sec = (c["doc_name"] == primary["doc_name"] and c["section"] == primary["section"])
                if not same_sec and c.get("relevance_pct", 0) < 55:
                    continue
                sents = _filter_unique(self.extract_best_sentences(c["text"], q_tokens, max_items=3 if same_sec else 2))
                if not sents:
                    continue
                excerpt = " ".join(sents)
                sec_key = (c["doc_name"], c["section"])
                if sec_key in seen_sections:
                    detail_bullets.append(f"- `[{c['index']}]`: {excerpt}")
                else:
                    seen_sections.add(sec_key)
                    pg = c.get("page_number")
                    pg_tag = f" • Trang {pg}" if pg else ""
                    detail_bullets.append(
                        f"- **{c['section']}** (*{c['doc_name'].split(' (')[0]}{pg_tag}*) `[{c['index']}]`: {excerpt}"
                    )

            if detail_bullets:
                parts.append("### Chi tiết trích xuất từ tài liệu")
                parts.append("\n".join(detail_bullets))

        if len(parts) <= 1:
            return _empty_section_result()

        followups = self._generate_followup_questions(query, citations, exclude_text=" ".join(lead_sents))
        if followups:
            parts.append("### Gợi ý câu hỏi tiếp theo\n" + "\n".join(followups))
        parts.append(
            f"> *Ghi chú: Câu trả lời được tổng hợp hoàn toàn từ **{len(citations)} đoạn trích** trong kho tài liệu "
            f"(độ khớp cao nhất: **{primary['relevance_pct']}%**). Bấm vào các thẻ nguồn bên dưới để xem nguyên văn.*"
        )
        return SynthesisResult(
            answer="\n\n".join(parts),
            engine_name="Structured Extractive Synthesizer",
        )
