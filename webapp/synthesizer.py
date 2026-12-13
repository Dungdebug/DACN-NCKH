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
            lines = [ln.strip() for ln in b.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not lines:
                continue
            # If a single block contains multiple "Label: content" lines, split them cleanly
            if len(lines) > 1 and sum(1 for ln in lines if re.match(r"^[A-ZÀ-Ỹ][^:\n]{3,75}:\s+\S", ln)) >= 2:
                paras.extend(lines)
            else:
                joined = " ".join(lines)
                if joined:
                    paras.append(joined)
        return paras

    @classmethod
    def find_exact_paragraph(cls, query: str, text: str, q_tokens: set) -> Optional[str]:
        """
        Matches a specific named sub-section/paragraph (e.g. 'Luồng xử lý nhận diện hóa đơn bằng AI/OCR: ...')
        and returns that complete paragraph without bleeding sentences from preceding paragraphs.
        """
        paras = cls._split_paragraphs(text)
        if not paras or not q_tokens:
            return None

        norm_q = _strip_accents_lower(query)
        best_para: Optional[str] = None
        best_score = 0.0

        for p in paras:
            if p.startswith("|") or p.startswith("```"):
                continue
            if re.match(r"^(?:Hình|Figure|Fig\.?|Bảng|Table)\s+\d+(?:\.\d+)?\s*:", p, re.IGNORECASE) and len(p) < 180:
                continue

            # Check explicit "Label: body" prefix match
            label_match = re.match(r"^([^:\n]{4,90}):\s+", p)
            label_score = 0.0
            if label_match:
                label_norm = _strip_accents_lower(label_match.group(1))
                label_toks = _tok_norm(label_norm)
                if label_toks and (label_norm in norm_q or len(label_toks & q_tokens) / len(label_toks) >= 0.75):
                    label_score = 5.0

            p_toks = _tok_norm(p)
            coverage = len(p_toks & q_tokens) / max(1, len(q_tokens))
            score = label_score + coverage * 3.0
            if score > best_score and (label_score > 0 or coverage >= 0.65):
                best_score = score
                best_para = p

        return best_para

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
            if p.startswith("|") or p.startswith("```"):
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
        top_p = scored_paras[0][2]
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
                    # Extract ALL non-caption paragraphs in original order for complete section coverage
                    paras = self._split_paragraphs(c["text"])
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

            if primary.get("token_budget_fallback"):
                parts.append(
                    f"> *Ghi chú: Chương/mục vượt quá ngân sách token (3,500 tokens), hệ thống tự động tổng hợp từ **tóm tắt Mức 2 (Section Memory)** của **{len(citations)} mục**. Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
                )
            else:
                parts.append(
                    f"> *Ghi chú: Đã tổng hợp đầy đủ **{len(citations)} đoạn** thuộc đúng phạm vi chương/mục bạn yêu cầu (đã lọc trùng lặp). Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
                )
            return SynthesisResult(
                answer="\n\n".join(parts),
                engine_name="Structured Extractive Synthesizer",
            )

        matched_docs = list(dict.fromkeys(c["doc_name"] for c in citations))
        is_compare = bool((extra or {}).get("is_compare"))

        # Check if primary citation contains an exact named paragraph matching the query
        # (Skip single-doc early return when comparing across >= 2 documents!)
        exact_para = None if (is_compare and len(matched_docs) >= 2) else self.find_exact_paragraph(query, primary["text"], q_tokens)
        if exact_para:
            seen_norms.append(_norm_s(exact_para))
            seen_tok_sets.append(set(_norm_s(exact_para).split()))
            pg = primary.get("page_number")
            pg_tag = f" • Trang {pg}" if pg else ""
            parts.append(f"### {primary['section']} (*{primary['doc_name'].split(' (')[0]}{pg_tag}*) `[{primary['index']}]`")
            parts.append(exact_para)
            parts.append(
                f"> *Ghi chú: Trích xuất chính xác đoạn phù hợp nhất từ tài liệu (độ khớp **{primary['relevance_pct']}%**). Bấm vào thẻ nguồn bên dưới để xem nguyên văn.*"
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
                    sents = _filter_unique(self.extract_best_sentences(c["text"], q_tokens, max_items=2))
                    if not sents:
                        continue
                    pg = c.get("page_number")
                    pg_tag = f" • Trang {pg}" if pg else ""
                    d_lines.append(f"- **{c['section']}**{pg_tag} `[{c['index']}]`: {' '.join(sents)}")
                if d_lines:
                    parts.append(f"### Tài liệu: {short_d}\n" + "\n".join(d_lines))
        else:
            for c in citations[:max_cits]:
                sents = _filter_unique(self.extract_best_sentences(c["text"], q_tokens, max_items=2))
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

        parts.append(
            f"> *Ghi chú: Câu trả lời được tổng hợp hoàn toàn từ **{len(citations)} đoạn trích** trong kho tài liệu "
            f"(độ khớp cao nhất: **{primary['relevance_pct']}%**). Bấm vào các thẻ nguồn bên dưới để xem nguyên văn.*"
        )
        return SynthesisResult(
            answer="\n\n".join(parts),
            engine_name="Structured Extractive Synthesizer",
        )
