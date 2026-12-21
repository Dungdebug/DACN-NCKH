"""
Section-Aligned Ingestion, Word-Safe Chunking & Section Routing Adapter (Non-Frozen Wrapper).

Lives completely outside the FROZEN SA-CMS Core and Hybrid Retrieval Core.
Solves 4 production issues with toggleable feature flags (turning flags OFF reverts 100% to legacy behavior):
  1. PDF heading-aligned sectioning across page breaks (text before a mid-page heading stays in the previous section;
     the new section starts AT the heading and spans continuously across pages with `section_uid`, `title`, `page_start`, `page_end`).
  2. Word-safe & sentence-safe chunking (never cuts mid-word like "sáng tạo" -> "g tạo").
  3. Direct Section Routing + Small-to-Big expansion when user asks for a full section by title;
     detail queries and failed lookups fall back 100% unchanged to the FROZEN SA-CMS + Hybrid Retrieval core.
  4. Strict relevance threshold so unrelated queries are never hijacked and always reach the FROZEN refusal gate.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class SectionPipelineConfig:
    """Feature flags controlling the new section-aware chunker and section routing adapter."""

    enable_heading_chunking: bool = True
    enable_section_routing: bool = True
    enable_small_to_big: bool = True
    enable_out_of_scope_guard: bool = True
    token_budget: int = 6000
    chapter_token_budget: int = 20000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s


def _norm_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", _strip_accents((text or "").lower())) if len(t) >= 2 or t.isdigit()]


_ROUTE_STOPWORDS = frozenset({
    "cho", "toi", "hoi", "biet", "tat", "ca", "toan", "bo", "het", "noi", "dung", "cua",
    "ve", "phan", "muc", "chuong", "section", "chapter", "la", "gi", "nhu", "the", "nao",
    "giai", "thich", "chi", "tiet", "hay", "neu", "trinh", "bay", "trong", "tai", "lieu",
    "co", "nhung", "tom", "luoc", "day", "du", "tron", "file", "cac", "mot", "va", "voi",
    "the", "of", "in", "about", "all", "full", "what", "is", "are", "explain", "describe",
})

_WANTS_ALL_CUES = (
    "tat ca", "toan bo", "noi dung", "day du", "tron bo", "trinh bay",
    "tom tat", "tong quan", "gom nhung gi", "liet ke", "overview", "summarize", "all", "full",
)

# Heading patterns for PDF line-by-line scanning
_CHAP_RE = re.compile(
    r"^(?:CH[UƯ]ƠNG|PH[AẦ]N|CHAPTER)\s+(?:\d+|[IVXLCDM]+)\b[^\n]{0,90}$",
    re.IGNORECASE,
)
_ROMAN_HEAD_RE = re.compile(r"^[IVXLCDM]{1,6}\.\s+[A-ZÀ-Ỹ][^\n]{2,95}$")
_NUM_HEAD_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-ZÀ-Ỹ][^\n]{3,95})$")
_ALPHA_SUBHEAD_RE = re.compile(r"^([a-zđ])\)\s+([A-ZÀ-Ỹ][^\n]{3,95})$")

# Guards against false-positive headings (footnotes, captions, page numbers, TOC lines)
_FOOTNOTE_SEP_RE = re.compile(r"^_{3,}$")
_FOOTNOTE_CITE_RE = re.compile(r"^\d+\.\s+(?:[A-ZÀ-Ỹ]\.|(?:C\.|V\.I\.|Ph\.|F\.|K\.|Xem\b|Sđd\b|Sdd\b))")
_CAPTION_RE = re.compile(r"^(?:Hình|Hinh|Bảng|Bang|Figure|Fig\.?|Table)\s+\d+(?:\.\d+)?\s*[:.]", re.IGNORECASE)
_PAGE_NUM_ONLY_RE = re.compile(r"^\d{1,4}$")


def word_safe_split(
    text: str,
    max_chars: int = 1250,
    overlap_chars: int = 160,
) -> List[Tuple[int, int, str]]:
    """
    Splits `text` into chunks strictly on paragraph, newline, sentence, or whitespace boundaries.
    NEVER cuts in the middle of a word (both `end` and overlapped `start` snap to word boundaries).
    Returns list of `(start_offset, end_offset, piece_text)`.
    """
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= max_chars:
        return [(0, len(s), s)]

    n = len(s)
    results: List[Tuple[int, int, str]] = []
    start = 0

    while start < n:
        # Advance start past leading whitespace
        while start < n and s[start].isspace():
            start += 1
        if start >= n:
            break

        if n - start <= max_chars:
            piece = s[start:n].strip()
            if piece:
                results.append((start, n, piece))
            break

        target_end = min(n, start + max_chars)
        min_cut = start + max(120, max_chars // 2)
        end = -1

        # 1. Prefer paragraph break
        cut = s.rfind("\n\n", min_cut, target_end)
        if cut != -1:
            end = cut
        # 2. Sentence ending (". ", "? ", "! ", ".\n")
        if end == -1:
            for sep in (". ", ".\n", "? ", "! "):
                c2 = s.rfind(sep, min_cut, target_end)
                if c2 != -1 and c2 + 1 > end:
                    end = c2 + 1
        # 3. Line break
        if end == -1:
            c3 = s.rfind("\n", min_cut, target_end)
            if c3 != -1:
                end = c3
        # 4. Whitespace boundary (never split mid-word!)
        if end == -1:
            c4 = s.rfind(" ", min_cut, target_end)
            if c4 != -1:
                end = c4
        # 5. If a single unbroken token exceeds max_chars, advance to next whitespace
        if end <= start:
            nxt_ws = s.find(" ", target_end)
            end = nxt_ws if nxt_ws != -1 else n

        piece = s[start:end].strip()
        if piece:
            results.append((start, end, piece))

        if end >= n:
            break

        # Word-safe overlap: step back at most `overlap_chars`, then snap FORWARD to next word/sentence start
        if overlap_chars > 0:
            raw_next = max(start + max(200, max_chars // 3), end - overlap_chars)
            # Snap forward past any partial word so we NEVER land mid-word like "g tạo"
            if raw_next > 0 and raw_next < n and not s[raw_next - 1].isspace():
                ws_pos = raw_next
                while ws_pos < end and not s[ws_pos].isspace():
                    ws_pos += 1
                while ws_pos < n and s[ws_pos].isspace():
                    ws_pos += 1
                next_start = ws_pos if ws_pos < end else end
            else:
                next_start = raw_next
        else:
            next_start = end

        start = next_start if next_start > start else end

    return results


def _classify_pdf_heading(line: str, in_footnote_zone: bool) -> Optional[Tuple[int, str]]:
    """
    Detects genuine structural headings in PDF lines while rejecting footnotes, captions, and TOC entries.
    Returns `(level, clean_title)` or `None`.
    """
    ln = unicodedata.normalize("NFC", line or "").strip()
    if not ln or len(ln) < 4 or len(ln) > 110:
        return None
    if in_footnote_zone:
        return None
    if _PAGE_NUM_ONLY_RE.match(ln) or _CAPTION_RE.match(ln) or _FOOTNOTE_CITE_RE.match(ln):
        return None
    if ln.count("....") >= 1 or re.search(r"[A-Za-zÀ-ỹ]\d{1,3}$", ln):
        return None
    # Footnote citation heuristic: contains publisher/year markers like "Nxb." or "tr. 50"
    if re.search(r"\b(?:Nxb\.|tr\.\s*\d+|t\.\d+,|Sđd)\b", ln):
        return None
    # Reject normal sentences ending with period/comma/semicolon (unless Roman/Chapter title)
    if ln.endswith((".", ",", ";", "?", "!")):
        return None

    if _CHAP_RE.match(ln):
        return (1, ln[:95])
    if _ROMAN_HEAD_RE.match(ln):
        return (2, ln[:95])
    m_num = _NUM_HEAD_RE.match(ln)
    if m_num:
        num_part, title_part = m_num.group(1), m_num.group(2)
        # Guard: avoid numbered prose sentences (> 14 words) or bibliographic refs
        if len(title_part.split()) <= 14 and ":" not in title_part[:40]:
            depth = num_part.count(".")
            lvl = 2 if depth == 0 else (3 if depth == 1 else 4)
            return (lvl, ln[:95])
    m_alpha = _ALPHA_SUBHEAD_RE.match(ln)
    if m_alpha:
        title_part = m_alpha.group(2)
        if len(title_part.split()) <= 14:
            return (3, ln[:95])
    return None


@dataclass
class _SectionAccum:
    section_uid: str
    parent_uid: Optional[str]
    title: str
    section_path: str
    level: int
    page_start: int
    page_end: int
    lines: List[Tuple[int, str]]  # (page_num, line_text)


def chunk_pdf_by_headings(
    text: str,
    doc_id: str,
    doc_name: str,
    chunk_cls: Any,
    max_chars: int = 1300,
    overlap_chars: int = 150,
) -> List[Any]:
    """
    Heading-aligned PDF parser & word-safe chunker spanning across page breaks.
    Text BEFORE a mid-page heading remains in the preceding section;
    a new section starts EXACTLY at the heading line and spans continuously to `page_end`.
    """
    clean = unicodedata.normalize("NFC", re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text or ""))
    clean = re.sub(r"(\w)-\r?\n(\w)", r"\1\2", clean)
    pages = re.split(r"===\s*PAGE\s+(\d+)\s*===", clean)

    page_pairs: List[Tuple[int, str]] = []
    if len(pages) < 3:
        if clean.strip():
            page_pairs.append((1, clean.strip()))
    else:
        if pages[0].strip():
            page_pairs.append((1, pages[0].strip()))
        for i in range(1, len(pages) - 1, 2):
            body = pages[i + 1].strip()
            if body:
                p_num = int(pages[i]) if pages[i].isdigit() else (len(page_pairs) + 1)
                page_pairs.append((p_num, body))

    if not page_pairs:
        return []

    sections: List[_SectionAccum] = []
    sec_counter = 0
    parent_by_level: Dict[int, str] = {}
    title_by_level: Dict[int, str] = {}

    def _start_section(lvl: int, title: str, page_num: int) -> _SectionAccum:
        nonlocal sec_counter
        sec_counter += 1
        uid = f"{doc_id}::hsec_{sec_counter}"
        parent_uid: Optional[str] = None
        for pl in range(lvl - 1, 0, -1):
            if pl in parent_by_level:
                parent_uid = parent_by_level[pl]
                break
        parent_by_level[lvl] = uid
        title_by_level[lvl] = title
        for k in list(parent_by_level.keys()):
            if k > lvl:
                parent_by_level.pop(k, None)
                title_by_level.pop(k, None)
        sec_path = " > ".join(title_by_level[k] for k in sorted(title_by_level.keys()))
        acc = _SectionAccum(
            section_uid=uid,
            parent_uid=parent_uid or f"{doc_id}::root",
            title=title,
            section_path=sec_path or title,
            level=lvl,
            page_start=page_num,
            page_end=page_num,
            lines=[],
        )
        sections.append(acc)
        return acc

    current_sec = _start_section(1, "Mở đầu", page_pairs[0][0])

    for page_num, body in page_pairs:
        body_head_norm = _strip_accents(body[:300].lower())
        chap_hits_on_page = len(re.findall(r"(?im)^\s*(?:ch[uươ]ơng|chapter)\s+(?:\d+|[ivxlcdm]+)\b", body))
        is_toc_page = (
            ("muc luc" in body_head_norm and (body.count("....") >= 3 or chap_hits_on_page >= 4))
            or chap_hits_on_page >= 5
        )
        in_footnote = False
        raw_lines = body.splitlines()
        for ln_raw in raw_lines:
            ln = ln_raw.strip()
            if not ln:
                current_sec.lines.append((page_num, ""))
                continue
            if _PAGE_NUM_ONLY_RE.match(ln):
                continue
            if _FOOTNOTE_SEP_RE.match(ln):
                in_footnote = True
                continue
            if not is_toc_page:
                hd = _classify_pdf_heading(ln, in_footnote_zone=in_footnote)
                if hd is not None:
                    lvl, title = hd
                    # Merge consecutive chapter subtitle line if previous section was a bare "Chương X" with no body yet
                    current_sec = _start_section(lvl, title, page_num)
                    current_sec.lines.append((page_num, title))
                    continue
            if in_footnote:
                continue
            current_sec.page_end = max(current_sec.page_end, page_num)
            current_sec.lines.append((page_num, ln))

    # Build word-safe DocChunks strictly inside each section boundary
    chunks: List[Any] = []
    chunk_idx = 0
    global_cursor = 0

    for sec in sections:
        # Join lines into clean paragraphs while tracking approximate page number per offset
        para_parts: List[str] = []
        offset_pages: List[Tuple[int, int]] = []  # (char_offset, page_num)
        buf_lines: List[str] = []
        buf_page = sec.page_start
        cur_len = 0

        def _flush_para() -> None:
            nonlocal cur_len
            if not buf_lines:
                return
            para_txt = " ".join(buf_lines).strip()
            if para_txt:
                if para_parts:
                    cur_len += 2
                offset_pages.append((cur_len, buf_page))
                para_parts.append(para_txt)
                cur_len += len(para_txt)
            buf_lines.clear()

        for p_num, ln in sec.lines:
            if not ln:
                _flush_para()
                continue
            if not buf_lines:
                buf_page = p_num
            # Keep heading line as its own paragraph
            if len(para_parts) == 0 and not buf_lines and ln == sec.title:
                buf_lines.append(ln)
                _flush_para()
                continue
            # Start new paragraph on explicit list/bullet markers or after sentence end if line starts capitalized
            if buf_lines and (
                re.match(r"^[-*•+]\s+", ln)
                or re.match(r"^(?:Thứ\s+(?:nhất|hai|ba|tư|năm)|Tóm\s+lại|Một\s+là|Hai\s+là)", ln)
            ):
                _flush_para()
                buf_page = p_num
            buf_lines.append(ln)
        _flush_para()

        sec_text = "\n\n".join(para_parts).strip()
        if not sec_text or len(sec_text) < 25:
            continue

        def _page_at_offset(off: int) -> int:
            pg = sec.page_start
            for o, p in offset_pages:
                if o <= off:
                    pg = p
                else:
                    break
            return pg

        splits = word_safe_split(sec_text, max_chars=max_chars, overlap_chars=overlap_chars)
        for s_off, e_off, piece in splits:
            if len(piece) < 25:
                continue
            ch_p_start = _page_at_offset(s_off)
            ch_p_end = _page_at_offset(max(s_off, e_off - 1))
            chunks.append(
                chunk_cls(
                    chunk_id=f"{doc_id}_{chunk_idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section=sec.title,
                    text=piece,
                    section_id=sec.section_uid,
                    parent_section_id=sec.parent_uid,
                    node_id=f"{doc_id}_{chunk_idx}",
                    parent_id=sec.parent_uid or sec.section_uid,
                    section_path=sec.section_path,
                    level=sec.level,
                    order_index=chunk_idx,
                    page_number=ch_p_start,
                    start_position=global_cursor + s_off,
                    end_position=global_cursor + e_off,
                    section_uid=sec.section_uid,
                    title=sec.title,
                    page_start=sec.page_start,
                    page_end=max(sec.page_end, ch_p_end),
                )
            )
            chunk_idx += 1
        global_cursor += len(sec_text) + 2

    return chunks


class SectionRoutingAdapter:
    """
    Non-frozen adapter that routes explicit section-title queries directly to the matched
    section (and its child subsections) using `section_uid` / `section_path` / `page_start..page_end`.
    Returns `None` for detail questions or non-matching/unrelated queries so the FROZEN
    SA-CMS + Hybrid Retrieval core runs completely unchanged.
    """

    @staticmethod
    def _is_toc_chunk(ch: Any) -> bool:
        sec_l = _strip_accents(((getattr(ch, "section_path", "") or getattr(ch, "section", ""))).lower())
        txt = getattr(ch, "text", "") or ""
        if "muc luc" in sec_l or txt.count("....") >= 2 or getattr(ch, "is_boilerplate", False):
            return True
        toc_line_hits = len(re.findall(r"(?:^|\s)\d+(?:\.\d+)+\.?[^\n]{4,80}\d{1,3}(?=\s|$)", txt))
        if toc_line_hits >= 3 and len(txt) < 1800:
            return True
        return False

    @classmethod
    def try_route(
        cls,
        *,
        query: str,
        chunks: Sequence[Any],
        documents: Dict[str, Any],
        allowed_doc_ids: Set[str],
        config: SectionPipelineConfig,
        vector_backend: str = "qdrant_local",
    ) -> Optional[Dict[str, Any]]:
        if not config.enable_section_routing or not query or not allowed_doc_ids:
            return None

        t0 = time.perf_counter()
        norm_q = _strip_accents(query.lower())
        wants_all = any(kw in norm_q for kw in _WANTS_ALL_CUES)
        is_compare = any(kw in norm_q for kw in ("so sanh", "khac nhau", "giong nhau", "compare", " vs ", "versus"))
        if is_compare:
            return None

        q_core = {t for t in _norm_tokens(query) if t not in _ROUTE_STOPWORDS}
        if len(q_core) < 2:
            return None

        # Evaluate every unique non-TOC section in active documents
        best: Optional[Tuple[float, str, str, str, str, float, Set[str]]] = None
        seen_uids: Set[Tuple[str, str]] = set()

        for ch in chunks:
            if ch.doc_id not in allowed_doc_ids or cls._is_toc_chunk(ch):
                continue
            uid = getattr(ch, "section_uid", "") or getattr(ch, "section_id", "") or f"{ch.doc_id}::{ch.section}"
            key = (ch.doc_id, uid)
            if key in seen_uids:
                continue
            seen_uids.add(key)

            raw_title = getattr(ch, "title", "") or getattr(ch, "section", "") or ""
            sec_path = getattr(ch, "section_path", "") or raw_title
            # Strip leading numbering ("b) ", "2.2. ", "Chương 2: ") for clean semantic title matching
            title_clean = re.sub(
                r"^(?:(?:ch[uươ]ơng|ph[aầ]n|m[uụ]c|chapter|section)\s+(?:\d+|[ivxlcdm]+)\s*[:.\-–]?\s*|[ivxlcdm]+\.\s*|\d+(?:\.\d+)*\.?\s*|[a-zđ]\)\s*)",
                "",
                _strip_accents(raw_title.lower()),
            ).strip()
            # Also evaluate title without parenthetical English/alias glosses, e.g. "Học sâu (Deep Learning)" -> "hoc sau"
            title_no_paren = re.sub(r"\([^)]{1,60}\)", " ", title_clean).strip()
            t_toks = {t for t in _norm_tokens(title_clean) if t not in _ROUTE_STOPWORDS}
            t_toks_core = {t for t in _norm_tokens(title_no_paren) if t not in _ROUTE_STOPWORDS} or t_toks
            if len(t_toks) < 2 and len(t_toks_core) < 2:
                continue

            matched = t_toks & q_core
            if len(matched) < 2:
                continue
            H_full = len(matched) / max(1, len(t_toks))
            H_core = len(t_toks_core & q_core) / max(1, len(t_toks_core))
            H = max(H_full, H_core)
            R = q_core - t_toks

            # Contiguous query phrase inside section title (e.g. "trí tuệ nhân tạo" in "Cơ sở lý thuyết trí tuệ nhân tạo")
            q_phrase = " ".join(t for t in _norm_tokens(query) if t not in _ROUTE_STOPWORDS)
            title_phrase = " ".join(t for t in _norm_tokens(title_no_paren or title_clean) if t not in _ROUTE_STOPWORDS)
            phrase_in_title = bool(len(q_core) >= 2 and q_phrase and q_phrase in title_phrase)

            # Strict full-section routing criteria:
            # 1) Explicit "tất cả/toàn bộ <title>" with H >= 0.70 AND residual R small (<= 1),
            # 2) Direct title lookup with H >= 0.85 AND residual R == 0 (never hijack detail questions!),
            # 3) Exact contiguous phrase match inside a longer section title with R == 0 and H >= 0.45.
            qualifies = (
                (wants_all and H >= 0.70 and len(R) <= 1)
                or (H >= 0.85 and len(R) == 0)
                or (phrase_in_title and len(R) == 0 and H >= 0.45)
            )
            if not qualifies:
                continue

            rank_sc = (
                H * 2.5
                + 0.20 * len(matched)
                - 0.15 * len(R)
                + (0.12 if len(t_toks) == len(q_core) else 0.0)
                + (0.04 * min(4, getattr(ch, "level", 2)))
                + (0.05 if ch.doc_id.startswith("upload_") else 0.0)
            )
            if best is None or rank_sc > best[0]:
                best = (rank_sc, ch.doc_id, uid, raw_title, sec_path, H, R)

        if best is None:
            return None

        _, target_doc_id, target_uid, target_title, target_path, matched_H, _ = best
        path_prefix = f"{target_path} > " if target_path else ""

        # Collect ALL chunks of target_uid AND its direct/nested child subsections (small-to-big)
        sec_chunks: List[Any] = []
        for ch in chunks:
            if ch.doc_id != target_doc_id or cls._is_toc_chunk(ch):
                continue
            ch_uid = getattr(ch, "section_uid", "") or getattr(ch, "section_id", "") or f"{ch.doc_id}::{ch.section}"
            ch_path = getattr(ch, "section_path", "") or getattr(ch, "section", "")
            ch_parent = getattr(ch, "parent_section_id", None) or getattr(ch, "parent_id", None)
            in_target = ch_uid == target_uid
            in_child = config.enable_small_to_big and (
                ch_parent == target_uid or (path_prefix and ch_path.startswith(path_prefix))
            )
            if in_target or in_child:
                sec_chunks.append(ch)

        if not sec_chunks:
            return None

        sec_chunks.sort(key=lambda c: getattr(c, "order_index", 0))
        total_tok = sum(max(1, len(c.text) // 4) for c in sec_chunks)
        token_budget_fallback = False
        if total_tok > config.token_budget:
            token_budget_fallback = True
            sec_chunks = sec_chunks[:12]

        # Compute overall page span across collected chunks
        p_starts = [p for c in sec_chunks for p in (getattr(c, "page_start", None), getattr(c, "page_number", None)) if p]
        p_ends = [p for c in sec_chunks for p in (getattr(c, "page_end", None), getattr(c, "page_number", None)) if p]
        span_start = min(p_starts) if p_starts else None
        span_end = max(p_ends) if p_ends else span_start

        doc_rec = documents.get(target_doc_id)
        doc_ver = int(getattr(doc_rec, "version", 1)) if doc_rec is not None else 1

        citations: List[Dict[str, Any]] = []
        for rank, ch in enumerate(sec_chunks, 1):
            ch_uid = getattr(ch, "section_uid", "") or getattr(ch, "section_id", "")
            ch_title = getattr(ch, "title", "") or ch.section
            ch_p_start = getattr(ch, "page_start", None) or getattr(ch, "page_number", None)
            ch_p_end = getattr(ch, "page_end", None) or ch_p_start
            citations.append({
                "index": rank,
                "document_id": ch.doc_id,
                "document_version": doc_ver,
                "page_number": getattr(ch, "page_number", None),
                "page_start": ch_p_start,
                "page_end": ch_p_end,
                "section_uid": ch_uid,
                "title": ch_title,
                "section_id": ch_uid,
                "parent_section_id": getattr(ch, "parent_section_id", None),
                "heading": ch_title,
                "heading_path": getattr(ch, "section_path", "") or ch_title,
                "segment_id": ch.chunk_id,
                "chunk_index": getattr(ch, "order_index", 0),
                "start_offset": getattr(ch, "start_position", 0),
                "end_offset": getattr(ch, "end_position", 0),
                "original_content": ch.text,
                "embedding_id": getattr(ch, "embedding_id", ch.chunk_id),
                "chunk_id": ch.chunk_id,
                "node_id": getattr(ch, "node_id", ch.chunk_id),
                "parent_id": getattr(ch, "parent_id", ch_uid),
                "doc_id": ch.doc_id,
                "doc_name": ch.doc_name,
                "section": ch_title,
                "section_path": getattr(ch, "section_path", "") or ch_title,
                "level": getattr(ch, "level", 2),
                "order_index": getattr(ch, "order_index", 0),
                "start_position": getattr(ch, "start_position", 0),
                "end_position": getattr(ch, "end_position", 0),
                "source_type": "local",
                "retrieval_engine": "section_routing_adapter",
                "is_section_exact": True,
                "token_budget_fallback": token_budget_fallback,
                "cms_weights": {"w1": 0.22, "w2": 0.70, "w3": 0.08, "mode": "section_list"},
                "score": round(float(matched_H), 4),
                "bm25_score": 0.0,
                "vector_score": 0.0,
                "vector_backend": vector_backend,
                "relevance_pct": min(99, max(85, int(round(matched_H * 99)))),
                "evidence_label": "direct_answer",
                "evidence_score": round(float(matched_H), 4),
                "text": ch.text,
                "snippet": ch.text[:320].replace("\n", " ").strip() + ("..." if len(ch.text) > 320 else ""),
            })

        return {
            "citations": citations,
            "target_section_uid": target_uid,
            "target_title": target_title,
            "target_path": target_path,
            "page_start": span_start,
            "page_end": span_end,
            "matched_H": round(float(matched_H), 4),
            "route_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "token_budget_fallback": token_budget_fallback,
        }


class OutOfScopeGuard:
    """
    Non-frozen post-retrieval guard that rejects clearly unrelated queries
    whose core Vietnamese/English content words are absent from all retrieved passages.
    Never modifies FROZEN SA-CMS or Hybrid Retrieval scoring.
    """

    _GENERIC_WORDS = _ROUTE_STOPWORDS | frozenset({
        "cach", "lam", "ngon", "nhat", "tot", "nhanh", "nam", "ngay", "thang", "dung",
        "de", "khi", "sao", "tai", "bao", "nhieu", "may", "thu", "loai", "nhung",
    })

    @classmethod
    def should_refuse(cls, query: str, citations: Sequence[Dict[str, Any]]) -> bool:
        if not citations:
            return True
        if citations[0].get("is_section_exact"):
            return False

        # Extract core content tokens (excluding generic words) and accented Vietnamese words
        q_tokens = [t for t in _norm_tokens(query) if t not in cls._GENERIC_WORDS]
        if len(q_tokens) < 3:
            return False
        q_set = set(q_tokens)

        nfc_q = unicodedata.normalize("NFC", (query or "").lower())
        q_accent = {
            w for w in re.findall(r"[^\W_]{2,}", nfc_q)
            if not w.isascii() and _strip_accents(w) not in cls._GENERIC_WORDS
        }

        best_norm_cov = 0.0
        best_acc_cov = 0.0
        for c in citations[:3]:
            combo = f"{c.get('section', '')} {c.get('section_path', '')} {c.get('text', '')}"
            c_toks = set(_norm_tokens(combo))
            norm_cov = len(q_set & c_toks) / max(1, len(q_set))
            if norm_cov > best_norm_cov:
                best_norm_cov = norm_cov

            if q_accent:
                c_acc = {w for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", combo.lower())) if not w.isascii()}
                acc_cov = len(q_accent & c_acc) / len(q_accent)
                if acc_cov > best_acc_cov:
                    best_acc_cov = acc_cov

        # Refuse if fewer than 40% of core content tokens match AND fewer than 40% of accented Vietnamese keywords match
        if best_norm_cov < 0.40:
            return True
        if len(q_accent) >= 3 and best_acc_cov < 0.40:
            return True
        return False
