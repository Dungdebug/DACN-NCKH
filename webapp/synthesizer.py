"""
Decoupled Answer Synthesizer ("Bộ Diễn Đạt") for Hybrid Multi-Timescale CMS.

Memory (`webapp/cms_memory.py` + `LocalVectorStore`) selects and verifies evidence;
Synthesizer focuses solely on phrasing, formatting, or optional neural/local-LLM
rewriting without altering or fabricating facts.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

_HEAD2_STRUCT_CACHE: "OrderedDict[Tuple[str, ...], Dict[int, Tuple[str, float]]]" = OrderedDict()
_HEAD2_CACHE_MAX = 4096


def _get_head2_runtime() -> Any:
    if os.environ.get("USE_HEAD2_STRUCTURE", "0").strip() != "1":
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head2_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


def _get_head3_runtime() -> Any:
    if os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() != "1":
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head3_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


def _get_head5_runtime() -> Any:
    raw = os.environ.get("USE_HEAD5_SPAN", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head5_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


def _get_head6_runtime() -> Any:
    raw = os.environ.get("USE_HEAD6_POLARITY", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head6_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


def _get_head7_runtime() -> Any:
    raw = os.environ.get("USE_HEAD7_TOKEN_INTERACTION", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    try:
        from src.unified_encoder.token_interaction_runtime import TokenInteractionRuntime

        if TokenInteractionRuntime.is_enabled():
            return TokenInteractionRuntime.get_instance()
    except Exception:
        return None
    return None


_EN_YESNO_START_RE = re.compile(
    r"^\s*(?:are|were|is|was|do|does|did|have|has|had|can|could|will|would|should)\b",
    re.IGNORECASE,
)
_EN_ALT_CHOICE_RE = re.compile(r"\bor\b", re.IGNORECASE)
_VI_YESNO_RE = re.compile(
    r"(?:^\s*(?:có\s+phải|liệu)\b|\b(?:đúng\s+không|phải\s+không|có\s+đúng\s+không)\s*\??$|\bcó\b.+\bkhông\s*\??$)",
    re.IGNORECASE,
)
_VI_WH_EXCLUSION_RE = re.compile(
    r"\b(?:là\s+gì|bao\s+nhiêu|như\s+thế\s+nào|tại\s+sao|ở\s+đâu|khi\s+nào|gồm\s+những|liệt\s+kê|so\s+sánh|hay\s+là)\b",
    re.IGNORECASE,
)


def _is_yesno_query(query: str) -> bool:
    """Detect genuine EN/VI binary Yes/No questions while excluding open WH or A-or-B choice queries."""
    q = (query or "").strip()
    if len(q) < 8:
        return False
    if _EN_YESNO_START_RE.match(q):
        # Exclude "Is X ... or ...?" choice questions unless phrased as "both ... and ..."
        if _EN_ALT_CHOICE_RE.search(q) and not re.search(r"\b(?:both|same)\b", q, re.IGNORECASE):
            return False
        return True
    if _VI_YESNO_RE.search(q) and not _VI_WH_EXCLUSION_RE.search(q):
        return True
    return False


def _maybe_predict_head6_polarity(
    query: str,
    citations: Sequence[Dict[str, Any]],
) -> Tuple[str, float, Dict[str, float]]:
    """Run trained Head 6 (`PolarityHead`) on top retrieved evidence for Yes/No queries."""
    empty: Dict[str, float] = {}
    if not citations or not _is_yesno_query(query):
        return "", 0.0, empty
    head6_rt = _get_head6_runtime()
    if head6_rt is None:
        return "", 0.0, empty

    ev_parts: List[str] = []
    for c in citations[:4]:
        sec = str(c.get("section") or "").strip()
        txt = str(c.get("text") or "").strip()[:360]
        if txt:
            ev_parts.append(f"{sec}: {txt}" if sec else txt)
    ev_joined = "\n".join(ev_parts).strip()
    if len(ev_joined) < 20:
        return "", 0.0, empty

    try:
        label, conf, probs = head6_rt.predict_polarity(query, ev_joined)
    except Exception:
        return "", 0.0, empty

    th = max(0.58, float(getattr(getattr(head6_rt, "heads", None), "polarity_threshold", 0.60) or 0.60))
    if label in ("YES", "NO") and float(conf) >= th:
        return label, float(conf), probs
    return "", float(conf), probs


def _prepend_head6_polarity(query: str, answer: str, pol_label: str) -> str:
    """Prepend a crisp Yes/No (Có/Không) verdict at the start of the answer when Head 6 is confident."""
    if pol_label not in ("YES", "NO") or not answer:
        return answer
    is_vi = any(ord(ch) > 127 for ch in (query or ""))
    if is_vi:
        prefix = "**Có.** " if pol_label == "YES" else "**Không.** "
    else:
        prefix = "**Yes.** " if pol_label == "YES" else "**No.** "
    return prefix + answer


_FACTOID_QUERY_RE = re.compile(
    r"\b(?:"
    r"bao\s+nhieu|nam\s+nao|khi\s+nao|o\s+dau|ai|giao\s+thuc|ty\s+le|dat|toc\s+do|la\s+gi|"
    r"what|who|when|where|which|how\s+many|how\s+much|in\s+what\s+year"
    r")\b",
    re.IGNORECASE,
)


def _maybe_extract_head5_span(
    query: str,
    primary_text: str,
    *,
    is_overview: bool,
    is_compare: bool,
) -> Tuple[str, float]:
    """Extracts a crisp verbatim factoid span using Head 5 (`AnswerSpanHead`) when confident."""
    if is_overview or is_compare or not (query or "").strip() or not (primary_text or "").strip():
        return "", 0.0
    if not _FACTOID_QUERY_RE.search(_strip_accents_lower(query)):
        return "", 0.0
    head5_rt = _get_head5_runtime()
    if head5_rt is None:
        return "", 0.0

    body_clean = re.sub(r"^(?:#{1,6}\s+[^\n]+\n+)+", "", primary_text.strip()).strip()
    if not body_clean:
        return "", 0.0
    snippet = body_clean[:500]
    try:
        span, conf = head5_rt.extract_answer_span(query, snippet, max_span_tokens=20)
    except Exception:
        return "", 0.0

    span = (span or "").strip()
    conf_f = float(conf or 0.0)
    if (
        conf_f >= 0.42
        and 2 <= len(span) <= 100
        and len(span) < 0.70 * len(body_clean)
        and "\n" not in span
        and "|" not in span
    ):
        return span, conf_f
    return "", 0.0


def _prepend_head5_badge(query: str, answer: str, span_text: str) -> str:
    """Prepends a compact direct-answer lead when the answer doesn't already start with it."""
    if not span_text or not answer:
        return answer
    first_line = next((ln.strip() for ln in answer.splitlines() if ln.strip()), "")
    if first_line.startswith(("**Trọng tâm:**", "**Key answer:**")):
        return answer
    if len(first_line) <= 100 and span_text.lower() in first_line.lower():
        return answer
    is_vi = any(ord(ch) > 127 for ch in (query or ""))
    badge = f"**Trọng tâm:** {span_text}\n\n" if is_vi else f"**Key answer:** {span_text}\n\n"
    return badge + answer


def _apply_v7_reasoning_and_finish(
    query: str,
    citations: List[Dict[str, Any]],
    parts: List[str],
    *,
    is_overview_any: bool,
    is_compare: bool,
    fallback_span_source: str,
    resolved_bridges: Optional[List[str]] = None,
    fact_graph: Any = None,
    force_table: bool = False,
) -> SynthesisResult:
    """
    Shared v7/v8 Grounded Reasoning & Lead Answer finalizer.
    Runs Evidence Fusion + Per-Entity Claim Verifier (Head 6 v6 + Typed Executor) +
    Upstream Batch Head 5 v2 Multi-Span Lead Answer + Grounded Comparison Table BEFORE formatting.
    """
    use_v7 = os.environ.get("USE_V7_EVIDENCE_FUSION", "1").strip().lower() not in ("0", "false", "no", "off")
    use_exec = os.environ.get("USE_V7_RELATION_EXECUTOR", "1").strip().lower() not in ("0", "false", "no", "off")

    if use_v7:
        try:
            from webapp.reasoning.lead_answer import build_grounded_lead_answer

            head7_rt = _get_head7_runtime()
            v7 = build_grounded_lead_answer(
                query,
                citations,
                head3_rt=_get_head3_runtime(),
                head5_rt=_get_head5_runtime(),
                head6_rt=_get_head6_runtime(),
                head7_rt=head7_rt,
                resolved_bridges=resolved_bridges or (),
                use_evidence_fusion=True,
                use_relation_executor=use_exec,
                is_overview=is_overview_any,
                is_compare_docs=is_compare,
            )
            if v7.abstain_missing_entity:
                miss_str = ", ".join(v7.missing_entities)
                is_vi = any(ord(ch) > 127 for ch in (query or ""))
                msg = (
                    f"Không tìm thấy thông tin đủ căn cứ về `{miss_str}` trong các tài liệu hiện đang hoạt động để đưa ra kết luận chính xác."
                    if is_vi
                    else f"Insufficient evidence: no grounded information found for `{miss_str}` in the active documents to answer reliably."
                )
                return SynthesisResult(
                    answer=msg,
                    engine_name="Struct-HOPE v8 Grounded Reasoner (Abstention)",
                    telemetry={
                        "v7_abstain_missing_entity": True,
                        "missing_entities": v7.missing_entities,
                        "v7_reasoning": v7.telemetry,
                        "evidence_chain": v7.evidence_chain,
                        "verdict": "UNKNOWN",
                        "derivation": v7.derivation,
                    },
                )

            # Grounded Attribute x Entity Comparison Table (NotebookLM structured synthesis)
            planned_ents = list((v7.telemetry or {}).get("planned_entities") or [])
            cmp_table = None
            if fact_graph is not None and len(planned_ents) >= 2 and (force_table or v7.answer_type == "comparison" or is_compare):
                is_vi_q = any(ord(ch) > 127 for ch in (query or ""))
                cmp_table = fact_graph.build_comparison_table(planned_ents, is_vi=is_vi_q)

            final_ans = "\n\n".join(parts)
            if cmp_table and cmp_table not in final_ans:
                final_ans = f"{cmp_table}\n\n{final_ans}"
            if v7.lead_answer:
                final_ans = f"{v7.lead_answer}\n\n{final_ans}"
            return SynthesisResult(
                answer=final_ans,
                engine_name="Struct-HOPE v8 Grounded Synthesizer" if head7_rt is not None else "Struct-HOPE v7 Grounded Synthesizer",
                telemetry={
                    "extracted_span": v7.lead_span,
                    "span_confidence": float(v7.telemetry.get("head5_confidence") or 0.0),
                    "polarity_label": v7.verdict if v7.verdict in ("YES", "NO") else "",
                    "polarity_confidence": max((v7.telemetry.get("head6_raw_probs") or {}).values(), default=0.0),
                    "polarity_probs": v7.telemetry.get("head6_raw_probs") or {},
                    "lead_answer": v7.lead_answer,
                    "answer_type": v7.answer_type,
                    "verdict": v7.verdict,
                    "comparison_winner": v7.comparison_winner,
                    "head7_used": bool(head7_rt is not None),
                    "evidence_chain": v7.evidence_chain,
                    "highlight_target": v7.highlight_target,
                    "claims": v7.claims,
                    "derivation": v7.derivation,
                    "v7_reasoning": v7.telemetry,
                },
            )
        except Exception:
            pass

    pol_label, pol_conf, pol_probs = _maybe_predict_head6_polarity(query, citations)
    span_text, span_conf = (
        ("", 0.0)
        if pol_label
        else _maybe_extract_head5_span(
            query,
            fallback_span_source,
            is_overview=is_overview_any,
            is_compare=is_compare,
        )
    )
    final_ans = "\n\n".join(parts)
    if pol_label:
        final_ans = _prepend_head6_polarity(query, final_ans, pol_label)
    else:
        final_ans = _prepend_head5_badge(query, final_ans, span_text)
    return SynthesisResult(
        answer=final_ans,
        engine_name="Structured Extractive Synthesizer",
        telemetry={
            "extracted_span": span_text,
            "span_confidence": round(float(span_conf), 4),
            "polarity_label": pol_label,
            "polarity_confidence": round(float(pol_conf), 4),
            "polarity_probs": pol_probs,
        },
    )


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
                if re.match(r"^\d{1,4}$", ln):
                    continue
                # Never split a mid-sentence quote like "Theo\nĂngghen: \"...\"" as a standalone Label heading
                prev_unfinished = bool(buf_lines and not re.search(r"[.!?:;…\"”)]$", buf_lines[-1]))
                is_quote_colon = bool(re.match(r"^[^:\n]{2,50}:\s*[\"“«]", ln))
                is_struct = bool(
                    StructuredExtractiveSynthesizer._is_universal_heading(ln)
                    or re.match(r"^[-*•+]\s+", ln)
                    or re.match(r"^\d+[\.\)]\s+", ln)
                    or re.match(r"^[a-zA-Z]\)\s+", ln)
                    or (not prev_unfinished and not is_quote_colon and re.match(r"^[A-ZÀ-Ỹ][^:\n]{3,75}:\s+\S", ln))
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
    def _is_universal_heading(s: str) -> bool:
        st = s.strip()
        if not st or len(st) > 130:
            return False
        if re.match(
            r"^(?:#{1,4}\s+.+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|B[AÀ]I|ĐI[EỀ]U|Chương|Phần|Mục|Bài|Điều|Chapter|Section)\s+(?:\d+|[IVXLCDM]+)\b[^\n]{0,90}|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ][^\n]{2,90}|\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ][^\n]{3,90}|[a-zA-Z]\)\s+[A-ZÀ-Ỹ][^\n]{3,90})$",
            st,
        ):
            return True
        # Standalone ALL-CAPS heading (at least 2 words, no ending period)
        if (
            6 <= len(st) <= 85
            and len(st.split()) >= 2
            and not st.endswith(".")
            and re.match(r"^[A-ZÀ-Ỹ0-9\s,\-–:()]+$", st)
            and any(ch.isalpha() for ch in st)
        ):
            return True
        return False

    @staticmethod
    def _is_list_or_continuation(p: str) -> bool:
        s = p.lstrip()
        return bool(
            re.match(r"^[-*•+]\s+", s)
            or re.match(r"^\d+[\.\)]\s+", s)
            or re.match(r"^[a-zA-Z]\)\s+", s)
        )

    @staticmethod
    def _is_new_block_boundary(p: str) -> bool:
        s = p.strip()
        if re.match(r"^_{3,}$", s) or re.match(r"^\d+\.\s+[A-ZÀ-Ỹ]\.", s):
            # Footnote separator or footnote citation line (e.g. "1. V.I.Lênin: Toàn tập...")
            return True
        if StructuredExtractiveSynthesizer._is_universal_heading(s):
            return True
        if re.match(r"^[^:\n]{4,70}:\s+[^\"“«\s]", s) and not StructuredExtractiveSynthesizer._is_list_or_continuation(s):
            return True
        return False

    @classmethod
    def find_exact_block(
        cls,
        query: str,
        text: str,
        q_tokens: set,
        next_text: Optional[str] = None,
        next_texts: Optional[List[str]] = None,
    ) -> Optional[str]:
        """
        Matches a specific named sub-section, heading, or 'Label: body' paragraph
        and returns the complete block including any following bullet/list items
        (and continuation into the adjacent chunk if applicable).
        """
        paras = cls._split_paragraphs(text)
        if not paras or not q_tokens:
            return None

        norm_q = _strip_accents_lower(query)
        q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
        best_idx = -1
        best_score = 0.0

        for idx, p in enumerate(paras):
            if p.startswith("|") or p.startswith("```"):
                continue
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", p, re.IGNORECASE) and len(p) < 180:
                continue

            label_score = 0.0
            label_match = re.match(r"^(?:[-•*+]\s+|\d+(?:\.\d+)*\.?\s+|[a-zA-Z]\)\s+)?([^:\n]{4,90}):\s+", p)
            if label_match and not re.match(r"^\d+\.\s+[A-ZÀ-Ỹ]\.", p):
                label_raw = re.sub(r"\([^)]{1,60}\)", " ", label_match.group(1)).strip()
                label_norm = _strip_accents_lower(label_raw or label_match.group(1))
                label_toks = {t for t in _tok_norm(label_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(label_norm)
                if label_toks and (label_norm in norm_q or len(label_toks & q_clean) / len(label_toks) >= 0.72):
                    label_score = 5.5
            elif cls._is_universal_heading(p):
                head_clean = re.sub(
                    r"^(?:#{1,4}\s+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|B[AÀ]I|ĐI[EỀ]U|Chương|Phần|Mục|Bài|Điều|Chapter|Section)\s+(?:\d+|[IVXLCDM]+)[:.\s]*|[IVXLCDM]+\.\s+|\d+(?:\.\d+)*\.?\s+|[a-zA-Z]\)\s+)",
                    "",
                    p,
                )
                head_clean = re.sub(r"\([^)]{1,60}\)", " ", head_clean).strip()
                head_norm = _strip_accents_lower(head_clean or p)
                head_toks = {t for t in _tok_norm(head_norm) if t not in _SYNTH_STOPWORDS} or _tok_norm(head_norm)
                if head_toks and (head_norm in norm_q or len(head_toks & q_clean) / len(head_toks) >= 0.70):
                    label_score = 6.0

            p_toks = _tok_norm(p)
            coverage = len(p_toks & q_clean) / max(1, len(q_clean))
            score = label_score + coverage * 3.0
            if score > best_score and (label_score > 0 or coverage >= 0.90):
                best_score = score
                best_idx = idx

        if best_idx < 0:
            return None

        BLOCK_MAX_CHARS = 8000
        collected = [paras[best_idx]]
        from webapp.doc_parser import classify_heading
        root = classify_heading(collected[0].splitlines()[0])

        def ends_block(para: str) -> bool:
            if root:
                heading = classify_heading(para.splitlines()[0])
                if heading:
                    return heading[0] <= root[0]
            return cls._is_new_block_boundary(para)

        total_chars = len(paras[best_idx])
        # Collect consecutive paragraphs & list items belonging to this topic until the next topic boundary
        for j in range(best_idx + 1, len(paras)):
            nxt = paras[j]
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", nxt, re.IGNORECASE) and len(nxt) < 180:
                continue
            if re.match(r"^_{3,}$", nxt.strip()) or re.match(r"^\d+\.\s+[A-ZÀ-Ỹ]\.", nxt.strip()):
                # Skip page-bottom footnotes without aborting cross-page continuation
                break
            if ends_block(nxt):
                if len(collected) == 1 and len(collected[0].strip()) < 90 and ":" not in collected[0]:
                    return None
                return "\n\n".join(collected)
            if total_chars + len(nxt) > BLOCK_MAX_CHARS:
                if len(collected) == 1 and len(collected[0].strip()) < 90 and ":" not in collected[0]:
                    return None
                return "\n\n".join(collected)
            collected.append(nxt)
            total_chars += len(nxt)

        # Continue scanning across all consecutive continuation chunks/pages until the next topic boundary
        cont_list = list(next_texts or [])
        if next_text and not cont_list:
            cont_list = [next_text]
        for nt in cont_list:
            if total_chars >= BLOCK_MAX_CHARS:
                break
            next_paras = cls._split_paragraphs(nt)
            hit_hard_boundary = False
            for np in next_paras:
                if re.match(r"^_{3,}$", np.strip()) or re.match(r"^\d+\.\s+[A-ZÀ-Ỹ]\.", np.strip()):
                    # Skip page-bottom footnotes on this page and continue to next page if any
                    break
                if ends_block(np) or total_chars + len(np) > BLOCK_MAX_CHARS:
                    hit_hard_boundary = True
                    break
                collected.append(np)
                total_chars += len(np)
            if hit_hard_boundary:
                break

        if len(collected) == 1 and len(collected[0].strip()) < 90 and ":" not in collected[0]:
            return None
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
                m = re.match(r"^([^:\n]{5,65}):\s+(.+)", p)
                if not m:
                    continue
                body_after = m.group(2).strip()
                if body_after.startswith(('"', "“", "«")):
                    continue
                lbl = m.group(1).strip().lstrip("#-*• ").strip()
                lbl_norm = _strip_accents_lower(lbl)
                if (
                    not lbl
                    or len(lbl.split()) < 2
                    or re.match(r"^\d+\.\s*[a-z]\.", lbl_norm)
                    or any(w in _strip_accents_lower(body_after) for w in ("toan tap", "nxb.", "tr."))
                    or any(
                        w in lbl_norm
                        for w in (
                            "cho thay", "co the hieu", "khai quat", "tom lai",
                            "noi cach khac", "nhu vay", "vi du", "tuy nhien",
                            "cu the", "nghia la", "tuc la", "dieu tren",
                        )
                    )
                ):
                    continue
                if lbl_norm in norm_q or (norm_ex and lbl_norm in norm_ex):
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
            if (
                sec
                and sec_norm not in norm_q
                and sec_norm not in seen
                and "tong quan" not in sec_norm
                and not re.match(r"^trang\s+\d+$", sec_norm)
            ):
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
    def _batch_score_citations_h3(
        cls,
        query: str,
        citations: List[Dict[str, Any]],
        *,
        include_en_multihop_sec: bool = False,
    ) -> Tuple[Dict[str, Tuple[float, float]], float, float]:
        """Batch-scores all candidate paragraphs & sentences across citations in ONE Head 3 pass."""
        if not query or not citations:
            return {}, 0.45, 0.50
        head3_rt = _get_head3_runtime()
        if head3_rt is None:
            return {}, 0.45, 0.50

        unique_texts: List[str] = []
        seen: set = set()

        def _add(t: str) -> None:
            if t and t not in seen:
                seen.add(t)
                unique_texts.append(t)

        for c_idx, c in enumerate(citations[:8]):
            txt = c.get("text") or ""
            paras = cls._split_paragraphs(txt)
            cand_paras = [
                p for p in paras
                if not (p.startswith("#") or p.startswith("|") or p.startswith("```") or cls._is_universal_heading(p))
            ]
            if len(cand_paras) >= 2:
                for p in cand_paras:
                    _add(p)
            for p in cand_paras[:4]:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 15]
                if len(sents) > 1:
                    for s in sents:
                        _add(s)
            if include_en_multihop_sec and c_idx >= 1:
                sec_hdr = str(c.get("section") or "").strip()
                c_sents = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", txt.replace("\n", " "))
                    if len(s.strip()) > 15
                ]
                if not c_sents and txt.strip():
                    c_sents = [txt.strip()[:360]]
                for s_txt in c_sents[:6]:
                    scored_s = f"{sec_hdr}: {s_txt}" if (sec_hdr and sec_hdr.lower() not in s_txt.lower()) else s_txt
                    _add(scored_s)

        if not unique_texts:
            return {}, float(getattr(head3_rt, "relevance_threshold", 0.45)), float(getattr(head3_rt, "refusal_threshold", 0.50))

        try:
            scores = head3_rt.score_query_texts(query, unique_texts)
            rel_thr = float(getattr(head3_rt, "relevance_threshold", 0.45))
            ans_thr = float(getattr(head3_rt, "refusal_threshold", 0.50))
            return {t: sc for t, sc in zip(unique_texts, scores)}, rel_thr, ans_thr
        except Exception:
            return {}, 0.45, 0.50

    @classmethod
    def extract_best_sentences(
        cls,
        text: str,
        q_tokens: set,
        max_items: int = 3,
        query: str = "",
        is_secondary: bool = False,
        h3_score_cache: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> List[str]:
        paras = cls._split_paragraphs(text)
        if not paras:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        # Identify uppercase acronyms & technical codes (NLP, ARR, NRR, E2EE, VAD, JWT, SIP, LVEF, CNN, etc.)
        acronym_set: set = set()
        for src_str in (query, text):
            if not src_str:
                continue
            for m in re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b", src_str):
                acronym_set.add(m.lower())
        for tok in q_tokens:
            if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
                acronym_set.add(tok.lower())

        # Score paragraphs with stopword-filtered specificity weighting (acronyms/tech codes >= 2.5)
        def _spec_weight(toks: set) -> float:
            w = 0.0
            for t in toks:
                if t in acronym_set:
                    w += 2.8
                elif t.isdigit() or len(t) >= 6:
                    w += 1.6
                elif len(t) >= 4:
                    w += 1.2
                else:
                    w += 0.8
            return w

        q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)

        cand_entries: List[Tuple[int, str, float, set, float]] = []
        for idx, p in enumerate(paras):
            if p.startswith("#") or p.startswith("|") or p.startswith("```") or cls._is_universal_heading(p):
                continue
            p_toks = _tok_norm(p)
            matched = p_toks & q_clean
            overlap = _spec_weight(matched)
            label_m = re.match(r"^(?:[-*•+]\s+)?(?:\*\*)?([^:\n]{2,90}?):(?:\*\*)?\s+", p)
            label_bonus = 0.0
            if label_m:
                raw_lbl = label_m.group(1)
                lt = _tok_norm(raw_lbl)
                lt_core = _tok_norm(re.sub(r"\([^)]{1,60}\)", " ", raw_lbl)) or lt
                if (lt and len(lt & q_clean) / len(lt) >= 0.50) or (lt_core and len(lt_core & q_clean) / len(lt_core) >= 0.50):
                    label_bonus = 4.5
                elif lt & acronym_set & q_clean:
                    label_bonus = 5.0
            cand_entries.append((idx, p, overlap * 2.0 + label_bonus, matched, label_bonus))

        if not cand_entries:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        # Optional Head 2 structure classification (only when >=2 non-heading candidates or colon-intro has followers)
        para_struct: Dict[int, Tuple[str, float]] = {}
        need_head2 = len(cand_entries) >= 2 or (
            cand_entries[0][1].rstrip().endswith(":") and cand_entries[0][0] + 1 < len(paras)
        )
        if need_head2:
            head2_rt = _get_head2_runtime()
            if head2_rt is not None:
                cache_key = tuple(paras)
                cached_struct = _HEAD2_STRUCT_CACHE.get(cache_key)
                if cached_struct is not None:
                    _HEAD2_STRUCT_CACHE.move_to_end(cache_key)
                    para_struct = cached_struct
                else:
                    try:
                        preds = head2_rt.classify_lines(paras)
                        para_struct = {i: preds[i] for i in range(len(preds))}
                        _HEAD2_STRUCT_CACHE[cache_key] = para_struct
                        _HEAD2_STRUCT_CACHE.move_to_end(cache_key)
                        while len(_HEAD2_STRUCT_CACHE) > _HEAD2_CACHE_MAX:
                            _HEAD2_STRUCT_CACHE.popitem(last=False)
                    except Exception:
                        para_struct = {}

        def _is_bullet_at(i: int) -> bool:
            if cls._is_list_or_continuation(paras[i]):
                return True
            lbl, conf = para_struct.get(i, ("", 0.0))
            return lbl == "BULLET_ITEM" and conf >= 0.55

        # Optional Head 3 neural paragraph/bullet ranking (uses batched cache when provided)
        h3_by_idx: Dict[int, Tuple[float, float]] = {}
        h3_rel_thr = 0.45
        h3_ans_thr = 0.50
        if query and len(cand_entries) >= 2:
            head3_rt = _get_head3_runtime()
            if head3_rt is not None:
                h3_rel_thr = float(getattr(head3_rt, "relevance_threshold", 0.45))
                h3_ans_thr = float(getattr(head3_rt, "refusal_threshold", 0.50))
                missing_cands: List[Tuple[int, str]] = []
                for idx, p, _, _, _ in cand_entries:
                    if h3_score_cache is not None and p in h3_score_cache:
                        h3_by_idx[idx] = h3_score_cache[p]
                    else:
                        missing_cands.append((idx, p))
                if missing_cands:
                    try:
                        h3_scores = head3_rt.score_query_texts(query, [p for _, p in missing_cands])
                        for (idx, p), sc in zip(missing_cands, h3_scores):
                            h3_by_idx[idx] = sc
                            if h3_score_cache is not None:
                                h3_score_cache[p] = sc
                    except Exception:
                        pass

        scored_paras: List[Tuple[float, int, str, set, float]] = []
        for idx, p, lex_sc, matched, lbl_b in cand_entries:
            h3_bonus = 0.0
            if idx in h3_by_idx:
                rel_p, ans_p = h3_by_idx[idx]
                h3_bonus = 3.5 * (0.55 * rel_p + 0.45 * ans_p)
            scored_paras.append((lex_sc + h3_bonus, idx, p, matched, lbl_b))

        scored_paras.sort(key=lambda x: (-x[0], x[1]))
        top_score, top_idx, top_p, top_matched, top_lbl_b = scored_paras[0]
        top_is_focused_bullet = _is_bullet_at(top_idx) and (top_lbl_b >= 4.5 or bool(top_matched & acronym_set))

        # Colon-intro + consecutive bullet/list preservation (e.g. "Học máy chia thành ba nhóm:" + 3 bullets)
        if top_p.rstrip().endswith(":") and top_idx + 1 < len(paras):
            attached_bullets: List[str] = []
            focused_bullets: List[str] = []
            bullet_cap = 2 if is_secondary else 6
            for j in range(top_idx + 1, min(len(paras), top_idx + 1 + bullet_cap)):
                if cls._is_universal_heading(paras[j]):
                    break
                if _is_bullet_at(j):
                    bp = paras[j]
                    attached_bullets.append(bp)
                    bl_m = re.match(r"^(?:[-*•+]\s+)?(?:\*\*)?([^:\n]{2,90}?):(?:\*\*)?\s+", bp)
                    raw_bl = bl_m.group(1) if bl_m else ""
                    bl_toks = _tok_norm(raw_bl) if raw_bl else set()
                    bl_core = (_tok_norm(re.sub(r"\([^)]{1,60}\)", " ", raw_bl)) or bl_toks) if raw_bl else set()
                    bp_toks = _tok_norm(bp)
                    if (
                        (bl_toks and len(bl_toks & q_clean) / len(bl_toks) >= 0.50)
                        or (bl_core and len(bl_core & q_clean) / len(bl_core) >= 0.50)
                        or bool(bp_toks & acronym_set & q_clean)
                    ):
                        focused_bullets.append(bp)
                elif attached_bullets:
                    # Stop cleanly at next BODY paragraph once bullets end
                    break
                else:
                    break
            if focused_bullets and len(focused_bullets) < len(attached_bullets):
                return focused_bullets
            if attached_bullets:
                return [top_p] + attached_bullets

        # Multi-bullet / multi-paragraph coverage when distinct query terms span multiple bullets (e.g. ARR+NRR+Churn)
        top_h3_ans = h3_by_idx.get(top_idx, (0.0, 0.0))[1]
        if is_secondary and top_h3_ans >= h3_ans_thr and not top_p.rstrip().endswith(":"):
            max_bullets = 1
        else:
            max_bullets = min(max_items, 2) if is_secondary else max(max_items, 5)
        chosen_paras: List[Tuple[int, str]] = [(top_idx, top_p)]
        covered_toks = set(top_matched)
        remaining_toks = q_clean - covered_toks

        if len(scored_paras) > 1:
            for sc, idx, p, matched, _ in scored_paras[1:]:
                if len(chosen_paras) >= max_bullets:
                    break
                new_toks = matched & remaining_toks
                new_w = _spec_weight(new_toks)
                rel_p, ans_p = h3_by_idx.get(idx, (0.0, 0.0))
                is_strong_h3 = idx in h3_by_idx and rel_p >= h3_rel_thr and ans_p >= h3_ans_thr * 0.85
                both_bullets = _is_bullet_at(top_idx) and _is_bullet_at(idx)

                if top_is_focused_bullet:
                    # Top hit already matched a specific bullet label/acronym: only add paragraphs covering substantial missing query terms
                    keep_extra = new_w >= 2.0 and not p.rstrip().endswith(":")
                else:
                    keep_extra = new_w >= 1.2 or (
                        both_bullets and (new_w > 0 or is_strong_h3 or (sc >= 0.45 * top_score and sc > 0))
                    )

                if keep_extra:
                    chosen_paras.append((idx, p))
                    covered_toks |= matched
                    remaining_toks = q_clean - covered_toks
                    # Also attach bullets if a newly chosen paragraph ends with ':' (never when top_p was already a focused bullet)
                    if not is_secondary and not top_is_focused_bullet and p.rstrip().endswith(":") and idx + 1 < len(paras):
                        for j in range(idx + 1, min(len(paras), idx + 5)):
                            if cls._is_universal_heading(paras[j]) or not _is_bullet_at(j):
                                break
                            if all(c_idx != j for c_idx, _ in chosen_paras):
                                chosen_paras.append((j, paras[j]))

        if len(chosen_paras) > 1:
            chosen_paras.sort(key=lambda x: x[0])
            return [p for _, p in chosen_paras]

        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top_p) if len(s.strip()) > 15]
        if not sents:
            return [top_p]
        head3_rt = _get_head3_runtime() if (query and len(sents) > 1) else None
        can_trim_secondary = bool(is_secondary and head3_rt is not None and len(sents) >= 2 and max_items >= 2)
        if not can_trim_secondary and (
            (not is_secondary and max_items >= 3 and len(top_p) <= 950) or len(sents) <= max_items
        ):
            return sents

        sent_h3: List[Tuple[float, float]] = []
        if head3_rt is not None and (len(sents) > max_items or can_trim_secondary):
            if h3_score_cache is not None and all(s in h3_score_cache for s in sents):
                sent_h3 = [h3_score_cache[s] for s in sents]
            else:
                try:
                    sent_h3 = head3_rt.score_query_texts(query, sents)
                    if h3_score_cache is not None:
                        for s, sc in zip(sents, sent_h3):
                            h3_score_cache[s] = sc
                except Exception:
                    sent_h3 = []

        scored_cands: List[Tuple[float, int, str, float]] = []
        for pos, cand in enumerate(sents):
            toks = _tok_norm(cand)
            overlap = _spec_weight(toks & q_clean)
            lex_sc = overlap * 2.0 + (0.2 if pos == 0 else 0.0)
            rel_p, ans_p = sent_h3[pos] if pos < len(sent_h3) else (0.0, 0.0)
            fused_sc = lex_sc + (4.0 * ans_p + 1.5 * rel_p if sent_h3 else 0.0)
            scored_cands.append((fused_sc, pos, cand, ans_p))
        scored_cands.sort(key=lambda x: (-x[0], x[1]))
        eff_max = max_items
        sec_trim_thr = float(getattr(head3_rt, "refusal_threshold", 0.55)) if head3_rt is not None else 0.70
        if is_secondary and sent_h3 and scored_cands and scored_cands[0][3] >= sec_trim_thr:
            eff_max = 1
        chosen = sorted(scored_cands[:eff_max], key=lambda x: x[1])
        return [c[2] for c in chosen]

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
                    key_lines = self.extract_best_sentences(c["text"], q_tokens, max_items=2, query=query)
                    if key_lines:
                        parts.append(f"- **{c['section']}** `[{c['index']}]`: " + " ".join(key_lines))
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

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
        detail_level = str((extra or {}).get("detail_level") or "detailed").strip().lower()
        depth_mode = str((extra or {}).get("depth_mode") or "").strip().lower()
        is_concise = (detail_level == "concise") or (depth_mode == "simple")
        force_table = bool((extra or {}).get("force_table"))
        resolved_bridges = list((extra or {}).get("resolved_bridges") or [])
        fact_graph = (extra or {}).get("fact_graph")
        contradictions = list((extra or {}).get("contradictions") or [])

        def _append_contradiction_block() -> None:
            if not contradictions:
                return
            warn_lines = []
            for item in contradictions[:3]:
                warn_lines.append(
                    f"- **{item.get('detail', 'Mâu thuẫn thông tin')}**: `{item.get('source_a', '')}` ↔ `{item.get('source_b', '')}`"
                )
            parts.append("### Cảnh báo mâu thuẫn giữa các nguồn tài liệu\n" + "\n".join(warn_lines))

        if is_chapter_overview:
            grouped: List[Tuple[str, str, List[Dict[str, Any]]]] = []
            group_idx: Dict[Tuple[str, str], int] = {}
            for c in citations:
                key = (c.get("doc_id") or c["doc_name"], c.get("section_uid") or c["section"])
                if key not in group_idx:
                    group_idx[key] = len(grouped)
                    grouped.append((c["doc_name"], c["section"], [c]))
                else:
                    grouped[group_idx[key]][2].append(c)

            def _compress_overview_para(text_p: str, *, is_dense_overview: bool) -> str:
                cleaned = re.sub(r"^[-*•]\s+", "", text_p).strip()
                max_len = 300 if is_dense_overview else 360
                if len(cleaned) <= max_len:
                    return cleaned
                # Preserve bullet lists / key-value enumerations with colons or multiple numbers
                sents_p = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
                if len(sents_p) <= 2:
                    return cleaned
                # Prioritize numeric/KPI & parenthetical sentences FIRST before generic overlap
                cap_s = 2 if is_dense_overview else 3
                picked_idx = [0]
                tail_scored = []
                for idx_s, sp in enumerate(sents_p[1:], 1):
                    sp_toks = _tok_norm(sp)
                    has_num = 1 if re.search(r"\d", sp) else 0
                    has_paren = 1 if "(" in sp else 0
                    q_ov = len(sp_toks & q_tokens) if q_tokens else 0
                    if has_num or has_paren or q_ov >= 2:
                        tail_scored.append((has_num * 3 + has_paren * 2 + min(q_ov, 3), -idx_s, idx_s))
                tail_scored.sort(reverse=True)
                for _, _, idx_s in tail_scored:
                    if len(picked_idx) >= cap_s:
                        break
                    picked_idx.append(idx_s)
                if len(picked_idx) == 1 and len(sents_p) > 1:
                    picked_idx.append(1)
                picked_idx.sort()
                return " ".join(sents_p[i] for i in picked_idx)

            is_dense_ov = len(citations) >= 4
            for grp_i, (doc_name, sec_title, sec_cits) in enumerate(grouped):
                sec_bullets: List[str] = []
                for c in sec_cits:
                    paras = [p for p in self._split_paragraphs(c["text"]) if not p.startswith("#")]
                    if c.get("is_section_exact"):
                        paras = [p for p in paras if p.strip() != sec_title.strip()]
                    unique_paras = _filter_unique(paras)
                    if c.get("overview_root"):
                        unique_paras = unique_paras[:1]
                    elif is_dense_ov:
                        # Keep bullet & numbered enumerations intact (up to 6 items), cap long prose paragraphs
                        if unique_paras and sum(1 for u in unique_paras[:5] if re.match(r"^(?:[-*•▪◦]|\d+[.)]\s)", u.strip())) >= 2:
                            unique_paras = unique_paras[:6]
                        else:
                            para_cap = 2 if (unique_paras and unique_paras[0].rstrip().endswith(":")) else 1
                            unique_paras = unique_paras[:para_cap]
                    elif is_concise:
                        unique_paras = unique_paras[:2]
                    for up in unique_paras:
                        cleaned_p = _compress_overview_para(up, is_dense_overview=is_dense_ov)
                        sec_bullets.append(f"- {cleaned_p} `[{c['index']}]`")
                if sec_bullets:
                    short_doc = doc_name.split(" (")[0]
                    sec_label = (
                        sec_cits[0].get("overview_root")
                        or (sec_title if grp_i > 0 else (sec_cits[0].get("section_path") or sec_title))
                    )
                    p_starts = [p for c in sec_cits for p in (c.get("page_start"), c.get("page_number")) if p]
                    p_ends = [p for c in sec_cits for p in (c.get("page_end"), c.get("page_number")) if p]
                    if p_starts and p_ends and min(p_starts) != max(p_ends):
                        pg_tag = f" • Trang {min(p_starts)}–{max(p_ends)}"
                    elif p_starts:
                        pg_tag = f" • Trang {min(p_starts)}"
                    else:
                        pg_tag = ""
                    if grp_i == 0 or sec_cits[0].get("overview_root"):
                        parts.append(f"### {sec_label} (*{short_doc}{pg_tag}*)")
                    else:
                        parts.append(f"**{sec_label}**")
                    parts.append("\n".join(sec_bullets))

            if not parts:
                return _empty_section_result()

            _append_contradiction_block()
            pol_label, pol_conf, pol_probs = _maybe_predict_head6_polarity(query, citations)
            ov_ans = "\n\n".join(parts)
            if pol_label:
                ov_ans = _prepend_head6_polarity(query, ov_ans, pol_label)
            return SynthesisResult(
                answer=ov_ans,
                engine_name="Structured Extractive Synthesizer",
                telemetry={
                    "polarity_label": pol_label,
                    "polarity_confidence": round(float(pol_conf), 4),
                    "polarity_probs": pol_probs,
                } if pol_label else {},
            )

        matched_docs = list(dict.fromkeys(c["doc_name"] for c in citations))
        is_compare = bool((extra or {}).get("is_compare"))
        is_overview_any = is_chapter_overview or bool((extra or {}).get("is_overview"))
        q_clean_pre = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
        is_en_multihop_pre = (not any(ord(ch) > 127 for ch in (query or ""))) and len(q_clean_pre) >= 6
        h3_cache, _, _ = self._batch_score_citations_h3(
            query,
            citations,
            include_en_multihop_sec=is_en_multihop_pre and len(matched_docs) == 1,
        )

        exact_para = None
        exact_cit = primary
        if not (is_compare and len(matched_docs) >= 2):
            for idx_c, cand_c in enumerate(citations[:3]):
                cont_texts: List[str] = []
                prev_ord = cand_c.get("order_index", -99)
                for nxt_c in citations[idx_c + 1:]:
                    if (
                        nxt_c["doc_name"] == cand_c["doc_name"]
                        and ((nxt_c.get("section_id") or nxt_c.get("section_path") or nxt_c["section"])
                             == (cand_c.get("section_id") or cand_c.get("section_path") or cand_c["section"])
                             or cand_c["section"].startswith("Trang "))
                        and nxt_c.get("order_index", -1) == prev_ord + 1
                    ):
                        cont_texts.append(nxt_c["text"])
                        prev_ord += 1
                    else:
                        break
                found_blk = self.find_exact_block(query, cand_c["text"], q_tokens, next_texts=cont_texts)
                if found_blk:
                    exact_para = found_blk
                    exact_cit = cand_c
                    break
        if exact_para and len(citations) > 1:
            # Do not short-circuit multi-section queries when another citation covers distinct missing query terms
            q_clean_all = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
            ep_toks = _tok_norm(exact_para)
            missing_q = q_clean_all - ep_toks
            if missing_q:
                other_covers_missing = any(
                    len((_tok_norm(c["text"]) & missing_q)) >= 2
                    for c in citations[:4]
                    if c is not exact_cit
                )
                if other_covers_missing:
                    exact_para = None

        if exact_para:
            seen_norms.append(_norm_s(exact_para))
            seen_tok_sets.append(set(_norm_s(exact_para).split()))
            pg = exact_cit.get("page_number")
            pg_tag = f" • Trang {pg}" if pg else ""
            parts.append(f"### {exact_cit['section']} (*{exact_cit['doc_name'].split(' (')[0]}{pg_tag}*) `[{exact_cit['index']}]`")
            short_topic = len(query.split()) <= 2 and query.rstrip().endswith("?") and not is_compare
            if short_topic:
                exact_para = "\n".join(self.extract_best_sentences(
                    exact_para, q_tokens, max_items=2, query=query, h3_score_cache=h3_cache
                )) or exact_para.split("\n")[0]
            parts.append(exact_para)

            # Include child subsections & same-doc direct_answer siblings so parent/short queries stay complete
            exact_path = str(exact_cit.get("section_path") or exact_cit.get("section") or "")
            child_prefix = f"{exact_path} > " if exact_path else ""
            q_clean_exact = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
            ep_toks_exact = _tok_norm(f"{exact_cit.get('section', '')} {exact_para}")
            uncovered_exact = q_clean_exact - ep_toks_exact
            max_sibs = 2 if len(q_clean_exact) >= 4 else 4
            exact_ev = float(exact_cit.get("evidence_score", 0.0) or 0.0)

            is_en_exact = not any(ord(ch) > 127 for ch in (query or ""))
            sib_cands: List[Tuple[bool, int, float, Dict[str, Any]]] = []
            for sib in (() if short_topic else citations):
                if sib is exact_cit or sib["doc_name"] != exact_cit["doc_name"]:
                    continue
                sib_path = str(sib.get("section_path") or sib.get("section") or "")
                is_child = bool(child_prefix and sib_path.startswith(child_prefix))
                is_direct_sib = sib.get("evidence_label") == "direct_answer"
                if not (is_child or is_direct_sib):
                    continue
                sib_ev = float(sib.get("evidence_score", 0.0) or 0.0)
                sib_novel = len(uncovered_exact & _tok_norm(f"{sib.get('section', '')} {sib.get('text', '')}"))
                if len(q_clean_exact) >= 4 and not is_child:
                    if sib_ev < exact_ev - 0.15 and (not is_en_exact or sib_novel == 0):
                        continue
                sib_cands.append((is_child, sib_novel, sib_ev, sib))

            sib_cands.sort(key=lambda item: (item[0], item[1] > 0, item[1], item[2]), reverse=True)
            sub_lines: List[str] = []
            for is_child, _, _, sib in sib_cands:
                sib_sents = _filter_unique(
                    self.extract_best_sentences(
                        sib["text"],
                        q_tokens,
                        max_items=3 if is_child else 2,
                        query=query,
                        is_secondary=not is_child,
                        h3_score_cache=h3_cache,
                    )
                )
                if not sib_sents:
                    continue
                sib_pg = sib.get("page_number")
                sib_pg_tag = f" • Trang {sib_pg}" if sib_pg else ""
                sub_lines.append(f"- **{sib['section']}**{sib_pg_tag} `[{sib['index']}]`: {' '.join(sib_sents)}")
                if len(sub_lines) >= max_sibs:
                    break
            if sub_lines:
                parts.append("\n".join(sub_lines))

            _append_contradiction_block()
            return _apply_v7_reasoning_and_finish(
                query,
                citations,
                parts,
                is_overview_any=is_overview_any,
                is_compare=is_compare,
                fallback_span_source=exact_para or exact_cit.get("text", ""),
                resolved_bridges=resolved_bridges,
                fact_graph=fact_graph,
                force_table=force_table,
            )

        lead_sents = _filter_unique(
            self.extract_best_sentences(
                primary["text"],
                q_tokens,
                max_items=2 if is_concise else 3,
                query=query,
                h3_score_cache=h3_cache,
            )
        )
        if lead_sents:
            parts.append(" ".join(lead_sents) + f" `[{primary['index']}]`")

        max_cits = 3 if is_concise else min(15, max(5, 2 * len(matched_docs)))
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
                sents = self.extract_best_sentences(
                    c0["text"], q_tokens, max_items=2, query=query, h3_score_cache=h3_cache
                )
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
                    sents = _filter_unique(
                        self.extract_best_sentences(
                            c["text"], q_tokens, max_items=2, query=query, h3_score_cache=h3_cache
                        )
                    )
                    if not sents:
                        continue
                    pg = c.get("page_number")
                    pg_tag = f" • Trang {pg}" if pg else ""
                    d_lines.append(f"- **{c['section']}**{pg_tag} `[{c['index']}]`: {' '.join(sents)}")
                if d_lines:
                    parts.append(f"### Tài liệu: {short_d}\n" + "\n".join(d_lines))
        else:
            q_clean = {t for t in q_tokens if t not in _SYNTH_STOPWORDS} or set(q_tokens)
            p0_ev = float(primary.get("evidence_score", 0.0) or 0.0)
            p0_toks = _tok_norm(
                f"{primary.get('section_path', '')} "
                f"{primary.get('section', '')} {primary.get('text', '')}"
            )
            uncovered = q_clean - p0_toks
            p0_cov = 1.0 - len(uncovered) / max(1, len(q_clean))
            p0_path = str(primary.get("section_path") or primary.get("section") or "")
            p0_child_prefix = f"{p0_path} > " if p0_path else ""
            has_ev_labels = bool(primary.get("evidence_label"))

            is_en_multihop = (not any(ord(ch) > 127 for ch in (query or ""))) and len(q_clean) >= 6
            sec_pool = list(citations[1:max_cits])
            sec_max_ans: Dict[int, float] = {}
            if is_en_multihop and sec_pool and query:
                head3_rt = _get_head3_runtime()
                if head3_rt is not None:
                    flat_sents: List[str] = []
                    flat_owners: List[int] = []
                    for s_idx, c in enumerate(sec_pool):
                        sec_hdr = str(c.get("section") or "").strip()
                        c_sents = [
                            s.strip()
                            for s in re.split(r"(?<=[.!?])\s+", (c.get("text") or "").replace("\n", " "))
                            if len(s.strip()) > 15
                        ]
                        if not c_sents and (c.get("text") or "").strip():
                            c_sents = [(c.get("text") or "").strip()[:360]]
                        for s_txt in c_sents[:6]:
                            scored_s = f"{sec_hdr}: {s_txt}" if (sec_hdr and sec_hdr.lower() not in s_txt.lower()) else s_txt
                            flat_sents.append(scored_s)
                            flat_owners.append(s_idx)
                    if flat_sents:
                        missing_flat = [s for s in flat_sents if s not in h3_cache]
                        if missing_flat:
                            try:
                                h3_new = head3_rt.score_query_texts(query, missing_flat)
                                for s_k, sc_v in zip(missing_flat, h3_new):
                                    h3_cache[s_k] = sc_v
                            except Exception:
                                pass
                        for owner_idx, s_k in zip(flat_owners, flat_sents):
                            sc_pair = h3_cache.get(s_k)
                            if sc_pair is not None and sc_pair[1] > sec_max_ans.get(owner_idx, 0.0):
                                sec_max_ans[owner_idx] = float(sc_pair[1])

            sec_meta: List[Tuple[int, Dict[str, Any], bool, bool, float, int, float, bool]] = []
            for s_idx, c in enumerate(sec_pool):
                is_direct = (c.get("evidence_label") == "direct_answer") if has_ev_labels else True
                c_path = str(c.get("section_path") or c.get("section") or "")
                is_child = bool(p0_child_prefix and c_path.startswith(p0_child_prefix))
                c_ev = float(c.get("evidence_score", 0.0) or 0.0)
                c_toks = _tok_norm(f"{c.get('section', '')} {c.get('text', '')}")
                novel_hits = len(uncovered & c_toks)
                c_ans_p = sec_max_ans.get(s_idx, 0.0)
                c_is_bridge = is_en_multihop and ("2nd-hop same-doc bridge" in str(c.get("evidence_reason") or ""))
                sec_meta.append((s_idx, c, is_direct, is_child, c_ev, novel_hits, c_ans_p, c_is_bridge))

            sec_meta.sort(
                key=lambda item: (
                    item[3],
                    item[5] > 0 or item[6] >= 0.55 or item[7],
                    item[5],
                    round(item[6], 3),
                    item[4],
                ),
                reverse=True,
            )

            kept_extra = 0
            for _, c, is_direct, is_child, c_ev, novel_hits, c_ans_p, c_is_bridge in sec_meta:
                if len(q_clean) >= 4:
                    extra_cap = 3 if (is_en_multihop and (novel_hits >= 1 or c_ans_p >= 0.55 or c_is_bridge)) else 2
                    if kept_extra >= extra_cap and not is_child:
                        continue
                    keep = (
                        is_child
                        or (novel_hits >= 1 and (p0_cov < 0.90 or c_ev >= p0_ev - 0.15))
                        or (p0_cov < 0.75 and is_direct and c_ev >= p0_ev - 0.12)
                        or (is_en_multihop and (c_ans_p >= 0.55 or c_is_bridge))
                    )
                    if not keep:
                        continue
                else:
                    if not (is_child or (is_direct and c_ev >= p0_ev - 0.10)):
                        continue
                sec_max_items = 1 if (not is_child and (p0_cov >= (0.75 if is_en_multihop else 0.65))) else 2
                sents = _filter_unique(
                    self.extract_best_sentences(
                        c["text"],
                        q_tokens,
                        max_items=sec_max_items,
                        query=query,
                        is_secondary=True,
                        h3_score_cache=h3_cache,
                    )
                )
                if not sents:
                    continue
                kept_extra += 1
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
                parts.append("\n".join(detail_bullets))

        if not parts:
            return _empty_section_result()

        _append_contradiction_block()
        lead_joined = " ".join(lead_sents)
        span_source = lead_joined if len(lead_joined) >= 40 else primary.get("text", "")
        return _apply_v7_reasoning_and_finish(
            query,
            citations,
            parts,
            is_overview_any=is_overview_any,
            is_compare=is_compare,
            fallback_span_source=span_source,
            resolved_bridges=resolved_bridges,
            fact_graph=fact_graph,
            force_table=force_table,
        )
