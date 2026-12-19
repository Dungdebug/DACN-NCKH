"""
Decoupled Answer Synthesizer ("Bộ Diễn Đạt") for Hybrid Multi-Timescale CMS.

Memory (`webapp/cms_memory.py` + `LocalVectorStore`) selects and verifies evidence;
Synthesizer focuses solely on crisp phrasing, single/multi-document concept extraction,
semantic sentence tie-breaking, and faithful source citation (0% external LLM/API).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple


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
    "theo", "tat", "ca",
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
    Preserves exact Markdown tables, numbers, slide child items, and single/multi-doc concept definitions.
    """

    @staticmethod
    def _split_paragraphs(text: str) -> List[str]:
        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text.strip()) if b.strip()]
        paras: List[str] = []
        for b in raw_blocks:
            lines = [ln.rstrip() for ln in b.splitlines() if ln.strip()]
            if not lines:
                continue
            buf_lines: List[str] = []
            for ln in lines:
                s = ln.lstrip()
                is_struct = bool(
                    s.startswith("#")
                    or re.match(r"^[-*•+]\s+", s)
                    or re.match(r"^\d+[\.\)]\s+", s)
                    or re.match(r"^[a-zA-Z]\)\s+", s)
                    or re.match(r"^[A-ZÀ-Ỹ][^:\n]{3,75}:(?:\s+\S|\s*$)", s)
                    or re.match(r"^\d+(?:\.\d+)+\.?\s+[A-ZÀ-Ỹ]", s)
                )
                if is_struct:
                    if buf_lines:
                        paras.append(" ".join(buf_lines))
                        buf_lines = []
                    # Preserve leading indentation for nested list items
                    paras.append(ln if re.match(r"^\s+[-*•+]\s+", ln) else s)
                else:
                    buf_lines.append(s)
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
        # When starting on a heading/slide title (no colon), following "Label: detail" lines are CHILD items!
        if not started_on_heading and re.match(r"^[^:\n]{4,70}:(?:\s+\S|\s*$)", s) and not StructuredExtractiveSynthesizer._is_list_or_continuation(s):
            return True
        return False

    @classmethod
    def find_exact_block(
        cls,
        query: str,
        text: str,
        q_tokens: set,
        next_text: Optional[str] = None,
        require_label: bool = False,
    ) -> Optional[str]:
        """
        Matches a specific named sub-section, slide title, or 'Label: body' paragraph
        and returns the complete block including any following child items/bullets.
        """
        paras = cls._split_paragraphs(text)
        if not paras or not q_tokens:
            return None

        norm_q = _strip_accents_lower(query)
        q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
        best_idx = -1
        best_score = 0.0
        best_is_heading = False

        for idx, p in enumerate(paras):
            s = p.strip()
            if s.startswith("|") or s.startswith("```"):
                continue
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", s, re.IGNORECASE) and len(s) < 180:
                continue

            label_score = 0.0
            is_head = False
            label_match = re.match(r"^([^:\n]{4,90}):(?:\s+|\s*$)", s)
            if s.startswith("#") or re.match(r"^\d+(?:\.\d+)+\.?\s+", s):
                head_norm = _strip_accents_lower(re.sub(r"^(?:#{1,4}\s+|\d+(?:\.\d+)+\.?\s+)", "", s))
                head_toks = {t for t in _tok_norm(head_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(head_norm)
                if head_toks and (head_norm in norm_q or len(head_toks & q_clean) / len(head_toks) >= 0.72):
                    label_score = 5.0
                    is_head = True
                else:
                    continue
            elif label_match:
                label_norm = _strip_accents_lower(label_match.group(1))
                label_toks = {t for t in _tok_norm(label_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(label_norm)
                if label_toks and (label_norm in norm_q or len(label_toks & q_clean) / len(label_toks) >= 0.72):
                    label_score = 5.5
                    is_head = label_match.group(0).strip().endswith(":") and len(s) == len(label_match.group(0).strip())
            elif len(s) <= 85 and not s.endswith((".", "!", "?")) and not cls._is_list_or_continuation(s):
                # Short slide title / unnumbered subheading (e.g. "Các kỹ thuật xử lý chính P2")
                ht = _tok_norm(s)
                if ht and len(ht & q_clean) / len(ht) >= 0.70 and len(ht & q_clean) >= 2:
                    label_score = 4.6
                    is_head = True

            p_toks = _tok_norm(s)
            coverage = len(p_toks & q_clean) / max(1, len(q_clean))
            score = label_score + coverage * 3.0
            if score > best_score and (label_score > 0 or coverage >= 0.70):
                best_score = score
                best_idx = idx
                best_is_heading = is_head

        if best_idx < 0:
            return None
        if require_label and best_score < 4.5:
            return None
        # Do not short-circuit on a plain prose sentence if there is no explicit heading/label match and text has only 1 para
        if best_score < 4.5 and len(paras) == 1:
            return None

        collected = [paras[best_idx]]
        total_chars = len(paras[best_idx])
        for j in range(best_idx + 1, len(paras)):
            nxt = paras[j]
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", nxt.strip(), re.IGNORECASE) and len(nxt) < 180:
                continue
            if cls._is_new_block_boundary(nxt, started_on_heading=best_is_heading):
                break
            if total_chars + len(nxt) > 2200:
                break
            collected.append(nxt)
            total_chars += len(nxt)

        if next_text and total_chars < 2200:
            next_paras = cls._split_paragraphs(next_text)
            for np_p in next_paras:
                if cls._is_new_block_boundary(np_p, started_on_heading=best_is_heading) or total_chars + len(np_p) > 2200:
                    break
                collected.append(np_p)
                total_chars += len(np_p)

        return "\n\n".join(collected)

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
                m = re.match(r"^([^:\n]{5,65}):\s+\S", p.strip())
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
    def extract_best_sentences(
        cls,
        text: str,
        q_tokens: set,
        max_items: int = 3,
        sentence_scorer: Optional[Callable[[List[str]], List[float]]] = None,
    ) -> List[str]:
        paras = cls._split_paragraphs(text)
        if not paras:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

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
        usable_paras = [
            (idx, p)
            for idx, p in enumerate(paras)
            if not p.lstrip().startswith("#") and not p.lstrip().startswith("|") and not p.lstrip().startswith("```")
        ]
        if not usable_paras:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        scored_paras: List[Tuple[float, int, str]] = []
        max_lex = 0.0
        for idx, p in usable_paras:
            p_toks = _tok_norm(p)
            overlap = _spec_weight(p_toks & q_clean)
            label_m = re.match(r"^([^:\n]{4,90}):\s+", p.strip())
            label_bonus = 0.0
            if label_m:
                lt = _tok_norm(label_m.group(1))
                if lt and len(lt & q_clean) / len(lt) >= 0.6:
                    label_bonus = 4.5
            sc = overlap * 2.0 + label_bonus
            if sc > max_lex:
                max_lex = sc
            scored_paras.append((sc, idx, p))

        # Semantic Sentence Tie-Breaker when exact lexical overlap == 0 (pure semantic Path B hit!)
        if max_lex <= 0.0 and sentence_scorer is not None and len(usable_paras) >= 2:
            sem_scores = sentence_scorer([p for _, p in usable_paras])
            if sem_scores and len(sem_scores) == len(usable_paras):
                scored_paras = [(float(sem_scores[i]), idx, p) for i, (idx, p) in enumerate(usable_paras)]

        scored_paras.sort(key=lambda x: (-x[0], x[1]))
        top_p = scored_paras[0][2]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top_p) if len(s.strip()) > 15]
        if not sents:
            return [top_p]
        if len(sents) <= max_items:
            return sents

        scored_cands: List[Tuple[float, int, str]] = []
        max_sent_lex = 0.0
        for pos, cand in enumerate(sents):
            toks = _tok_norm(cand)
            overlap = _spec_weight(toks & q_clean)
            if overlap > max_sent_lex:
                max_sent_lex = overlap
            scored_cands.append((overlap * 2.0 + (0.2 if pos == 0 else 0.0), pos, cand))

        if max_sent_lex <= 0.0 and sentence_scorer is not None:
            sem_s = sentence_scorer(sents)
            if sem_s and len(sem_s) == len(sents):
                scored_cands = [(float(sem_s[i]) + (0.02 if i == 0 else 0.0), i, sents[i]) for i in range(len(sents))]

        scored_cands.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(scored_cands[:max_items], key=lambda x: x[1])
        return [c[2] for c in chosen]

    @classmethod
    def _synthesize_concept(
        cls,
        query: str,
        concept_info: Dict[str, Any],
        citations: List[Dict[str, Any]],
        q_tokens: set,
        sentence_scorer: Optional[Callable[[List[str]], List[float]]] = None,
    ) -> Optional[SynthesisResult]:
        """
        Precision concept/definition extractor supporting BOTH single-file and multi-file answers.
        Pulls crisp core definition sentences + direct related bullet points per matching document
        instead of dumping long raw paragraphs.
        """
        c_toks = set(concept_info.get("concept_tokens") or set()) or {
            t for t in q_tokens if t not in _CONCEPT_FILLER_TOKENS and t not in _SYNTH_STOPWORDS
        }
        is_whole_doc = bool(concept_info.get("is_whole_doc_concept"))
        c_label = concept_info.get("concept_term") or ""

        by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for c in citations[:10]:
            by_doc.setdefault(c["doc_name"], []).append(c)

        doc_blocks: List[str] = []
        for doc_name, d_cits in by_doc.items():
            short_d = doc_name.split(" (")[0]
            cand_sents: List[Tuple[float, int, Dict[str, Any], str]] = []
            seen_s: set = set()

            for c in d_cits[:4]:
                raw_paras = cls._split_paragraphs(c.get("text", ""))
                for p_idx, p in enumerate(raw_paras):
                    s_clean = p.strip()
                    if not s_clean or s_clean.startswith(("#", "|", "```")):
                        continue
                    if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", s_clean, re.IGNORECASE) and len(s_clean) < 180:
                        continue
                    pieces = [x.strip() for x in re.split(r"(?<=[.!?])\s+", s_clean) if len(x.strip()) >= 18] or [s_clean]
                    for piece in pieces:
                        piece_clean = re.sub(r"^[-*•+]\s+", "", piece).strip()
                        norm_p = _strip_accents_lower(piece_clean)
                        sig = re.sub(r"\W+", "", norm_p)[:70]
                        if len(sig) < 12 or sig in seen_s:
                            continue
                        seen_s.add(sig)
                        ptoks = _tok_norm(piece_clean)
                        ov = len(ptoks & c_toks) / max(1, len(c_toks)) if c_toks else 0.0
                        has_def = bool(_DEF_SIGNAL_RE.search(norm_p))
                        has_colon_def = bool(re.match(r"^[^:\n]{3,65}:\s+\S", piece_clean))
                        if not is_whole_doc and c_toks and ov == 0.0 and not has_def:
                            continue
                        score = (
                            ov * 4.2
                            + (2.2 if has_def else 0.0)
                            + (1.2 if has_colon_def else 0.0)
                            + (0.35 if p_idx == 0 else 0.0)
                        )
                        cand_sents.append((score, len(cand_sents), c, piece_clean))

            # Semantic sentence tie-breaker if lexical concept overlap was 0
            if not cand_sents and sentence_scorer is not None:
                fallback_sents: List[Tuple[Dict[str, Any], str]] = []
                for c in d_cits[:2]:
                    for p in cls._split_paragraphs(c.get("text", "")):
                        s_clean = re.sub(r"^[-*•+]\s+", "", p.strip()).strip()
                        if len(s_clean) >= 20 and not s_clean.startswith(("#", "|", "```")):
                            fallback_sents.append((c, s_clean))
                if fallback_sents:
                    sem_sc = sentence_scorer([x[1] for x in fallback_sents])
                    for i, (c, txt_s) in enumerate(fallback_sents):
                        sc_v = float(sem_sc[i]) if i < len(sem_sc) else 0.0
                        cand_sents.append((sc_v, i, c, txt_s))

            if not cand_sents:
                continue

            cand_sents.sort(key=lambda x: (-x[0], x[1]))
            lead_sc, _, lead_cit, lead_txt = cand_sents[0]
            related = [item for item in cand_sents[1:4] if item[0] >= max(0.25, lead_sc * 0.45)]

            pg = lead_cit.get("page_number")
            pg_tag = f" • Trang {pg}" if pg else ""
            heading_lbl = f"Khái niệm: {c_label}" if c_label else f"Khái niệm trọng tâm ({lead_cit['section']})"
            block_lines = [
                f"### {heading_lbl} (*{short_d}{pg_tag}*) `[{lead_cit['index']}]`",
                lead_txt,
            ]
            if related:
                rel_bullets = [f"- {txt} `[{cit['index']}]`" for _, _, cit, txt in related[:3]]
                block_lines.append("**Ý liên quan trực tiếp trong tài liệu:**\n" + "\n".join(rel_bullets))
            doc_blocks.append("\n\n".join(block_lines))

        if not doc_blocks:
            return None

        primary = citations[0]
        if len(doc_blocks) == 1:
            footer = (
                f"> *Trích xuất đúng khái niệm trọng tâm từ **{primary['doc_name'].split(' (')[0]}** "
                f"(độ khớp **{primary['relevance_pct']}%**). Bấm thẻ nguồn bên dưới để xem nguyên đoạn.*"
            )
        else:
            footer = (
                f"> *Đã bóc tách khái niệm trọng tâm độc lập từ **{len(doc_blocks)} tài liệu** liên quan. "
                f"Bấm thẻ nguồn bên dưới để đối chiếu nguyên văn.*"
            )
        doc_blocks.append(footer)
        return SynthesisResult(
            answer="\n\n".join(doc_blocks),
            engine_name="Structured Concept Synthesizer",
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

        sentence_scorer = (extra or {}).get("sentence_scorer")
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
                    key_lines = self.extract_best_sentences(c["text"], q_tokens, max_items=2, sentence_scorer=sentence_scorer)
                    if key_lines:
                        parts.append(f"- **{c['section']}** `[{c['index']}]`: " + " ".join(key_lines))
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        is_chapter_overview = bool((extra or {}).get("is_chapter_overview")) or bool(primary.get("is_section_exact"))
        matched_docs = list(dict.fromkeys(c["doc_name"] for c in citations))
        is_compare = bool((extra or {}).get("is_compare"))

        # Precision Single-File & Multi-File Concept Extraction (when not a chapter/section dump or compare)
        if not is_chapter_overview and not is_compare:
            concept_info = detect_concept_query(query, doc_names=matched_docs)
            if concept_info["is_concept"]:
                concept_res = self._synthesize_concept(
                    query, concept_info, citations, q_tokens, sentence_scorer=sentence_scorer
                )
                if concept_res is not None:
                    return concept_res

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

        if is_chapter_overview:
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
                    paras = [p for p in self._split_paragraphs(c["text"]) if not p.lstrip().startswith("#")]
                    unique_paras = _filter_unique(paras)
                    for up in unique_paras:
                        cleaned_p = re.sub(r"^[-*•]\s+", "", up.strip()).strip()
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

        exact_para = None
        exact_cit = primary
        if not (is_compare and len(matched_docs) >= 2) and len(matched_docs) == 1:
            cand_c = citations[0]
            nxt_txt = None
            if len(citations) > 1:
                nxt_c = citations[1]
                if (
                    nxt_c["doc_name"] == cand_c["doc_name"]
                    and nxt_c["section"] == cand_c["section"]
                    and nxt_c.get("order_index", -1) == cand_c.get("order_index", -99) + 1
                ):
                    nxt_txt = nxt_c["text"]
            has_tied_other_sec = bool(
                len(citations) > 1
                and citations[1]["section"] != cand_c["section"]
                and citations[1].get("relevance_pct", 0) >= 80
            )
            found_blk = self.find_exact_block(
                query,
                cand_c["text"],
                q_tokens,
                next_text=nxt_txt,
                require_label=has_tied_other_sec,
            )
            if found_blk:
                exact_para = found_blk
                exact_cit = cand_c
        if exact_para:
            seen_norms.append(_norm_s(exact_para))
            seen_tok_sets.append(set(_norm_s(exact_para).split()))
            pg = exact_cit.get("page_number")
            pg_tag = f" • Trang {pg}" if pg else ""
            parts.append(f"### {exact_cit['section']} (*{exact_cit['doc_name'].split(' (')[0]}{pg_tag}*) `[{exact_cit['index']}]`")
            parts.append(exact_para)
            followups = self._generate_followup_questions(query, citations, exclude_text=exact_para)
            if followups:
                parts.append("### Gợi ý câu hỏi tiếp theo\n" + "\n".join(followups))
            parts.append(
                f"> *Ghi chú: Trích xuất chính xác và đầy đủ nội dung phù hợp nhất từ tài liệu (độ khớp **{exact_cit['relevance_pct']}%**). Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
            )
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        lead_sents = _filter_unique(
            self.extract_best_sentences(primary["text"], q_tokens, max_items=3, sentence_scorer=sentence_scorer)
        )
        if lead_sents:
            parts.append(f"### Tóm tắt chính `[{primary['index']}]`")
            parts.append(" ".join(lead_sents))

        max_cits = min(15, max(5, 2 * len(matched_docs)))
        detail_bullets: List[str] = []
        seen_sections: set = set()
        if is_compare and len(matched_docs) >= 2:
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
                sents = self.extract_best_sentences(c0["text"], q_tokens, max_items=2, sentence_scorer=sentence_scorer)
                summary_cell = (" ".join(sents) if sents else c0["text"][:200]).replace("\n", " ").replace("|", "/")[:240]
                sec_cell = str(c0["section"]).replace("|", "/")[:60]
                rows.append(f"| **{short_d}** | {sec_cell} | {summary_cell} | `[{c0['index']}]` |")
            parts.append("### Ma trận đối chiếu đa tài liệu (Mức 3 SA-CMS)\n\n" + "\n".join(rows))
        elif len(matched_docs) >= 2:
            by_doc: Dict[str, List[Dict[str, Any]]] = {}
            for c in citations[:max_cits]:
                by_doc.setdefault(c["doc_name"], []).append(c)
            for d_name, d_cits in by_doc.items():
                short_d = d_name.split(" (")[0]
                d_lines: List[str] = []
                for c in d_cits:
                    sents = _filter_unique(
                        self.extract_best_sentences(c["text"], q_tokens, max_items=2, sentence_scorer=sentence_scorer)
                    )
                    if not sents:
                        continue
                    pg = c.get("page_number")
                    pg_tag = f" • Trang {pg}" if pg else ""
                    d_lines.append(f"- **{c['section']}**{pg_tag} `[{c['index']}]`: {' '.join(sents)}")
                if d_lines:
                    parts.append(f"### Tài liệu: {short_d}\n" + "\n".join(d_lines))
        else:
            for c in citations[1:max_cits]:
                same_sec = (c["doc_name"] == primary["doc_name"] and c["section"] == primary["section"])
                if not same_sec and c.get("relevance_pct", 0) < 55:
                    continue
                sents = _filter_unique(
                    self.extract_best_sentences(
                        c["text"], q_tokens, max_items=3 if same_sec else 2, sentence_scorer=sentence_scorer
                    )
                )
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
