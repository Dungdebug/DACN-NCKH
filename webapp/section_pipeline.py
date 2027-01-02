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
from itertools import groupby
import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def _get_head2_runtime() -> Any:
    """Lazy loader for trained Head 2 Structure Classifier when `USE_HEAD2_STRUCTURE=1`."""
    if os.environ.get("USE_HEAD2_STRUCTURE", "0").strip() != "1":
        return None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.is_head2_enabled():
            return UnifiedEncoderRuntime.get_instance()
    except Exception:
        return None
    return None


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
    "cho", "toi", "hoi", "biet", "tat", "toan", "bo", "het", "noi", "dung", "cua",
    "ve", "phan", "muc", "chuong", "section", "chapter", "la", "gi", "nhu", "the", "nao",
    "giai", "thich", "chi", "tiet", "hay", "neu", "trinh", "bay", "trong", "lieu",
    "nhung", "tom", "luoc", "day", "du", "tron", "file", "cac", "mot", "va", "voi",
    "the", "of", "in", "about", "all", "full", "what", "is", "are", "explain", "describe",
    "which", "who", "whom", "where", "when", "why", "how", "was", "were",
    "be", "been", "being", "have", "has", "had", "does", "did", "do",
    "can", "could", "will", "would", "and", "for", "with", "that", "this",
    "from", "into", "on", "at", "to", "by", "as", "an", "or", "if",
    "both", "same", "many", "much", "their", "there", "they", "them", "its", "it",
})

# Exact Vietnamese accented function words/phrases stripped BEFORE accent-stripping
# so content syllables like "tài" (tài chính), "cá" (cá nhân), "cơ" (cơ sở/cơ chế), "tự" (tự do) are preserved.
_VI_STOP_PHRASES_RE = re.compile(
    r"\b(?:tất\s+cả|tài\s+liệu|nội\s+dung|tại|cả|có|từ|đó)\b",
    re.IGNORECASE,
)
_ASCII_STOP_PHRASES_RE = re.compile(r"\b(?:tat\s+ca|tai\s+lieu|noi\s+dung)\b", re.IGNORECASE)


def _route_clean_tokens(text: str, extra_stop: Optional[frozenset] = None) -> List[str]:
    nfc = unicodedata.normalize("NFC", (text or "").lower())
    cleaned = _VI_STOP_PHRASES_RE.sub(" ", nfc)
    ascii_cleaned = _ASCII_STOP_PHRASES_RE.sub(" ", _strip_accents(cleaned))
    stop = _ROUTE_STOPWORDS if extra_stop is None else (_ROUTE_STOPWORDS | extra_stop)
    return [t for t in re.findall(r"[a-z0-9]+", ascii_cleaned) if (len(t) >= 2 or t.isdigit()) and t not in stop]


def _diacritic_consistent_tokens(query: str, title: str, matched_norm: Set[str]) -> Set[str]:
    """Reject accent-stripped false collisions (e.g. 'nhắn' vs 'nhân') when both sides carry diacritics."""
    if not matched_norm:
        return set()
    q_by_ascii: Dict[str, Set[str]] = {}
    for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", (query or "").lower())):
        if not w.isascii():
            q_by_ascii.setdefault(_strip_accents(w), set()).add(w)
    t_by_ascii: Dict[str, Set[str]] = {}
    for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", (title or "").lower())):
        if not w.isascii():
            t_by_ascii.setdefault(_strip_accents(w), set()).add(w)
    confirmed: Set[str] = set()
    for tok in matched_norm:
        qw = q_by_ascii.get(tok)
        tw = t_by_ascii.get(tok)
        if qw and tw and not (qw & tw):
            continue
        confirmed.add(tok)
    return confirmed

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
            lvl = 3 + depth
            return (lvl, ln[:95])
    m_alpha = _ALPHA_SUBHEAD_RE.match(ln)
    if m_alpha:
        title_part = m_alpha.group(2)
        if len(title_part.split()) <= 14:
            return (7, ln[:95])
    return None


@dataclass
class _SectionAccum:
    section_uid: str
    parent_uid: Optional[str]
    ancestor_ids: Tuple[str, ...]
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
            ancestor_ids=tuple(parent_by_level[k] for k in sorted(parent_by_level) if k < lvl),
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
    # The synthetic introduction is not a chapter above numbered headings.
    parent_by_level.clear()
    title_by_level.clear()
    head2_rt = _get_head2_runtime()
    neural_bullet_lines: Set[Tuple[int, str]] = set()
    _H2_LEVEL_MAP = {"CHAPTER": 1, "SECTION": 2, "SUBSECTION": 3}

    for page_num, body in page_pairs:
        body_head_norm = _strip_accents(body[:300].lower())
        chap_hits_on_page = len(re.findall(r"(?im)^\s*(?:ch[uươ]ơng|chapter)\s+(?:\d+|[ivxlcdm]+)\b", body))
        is_toc_page = (
            ("muc luc" in body_head_norm and (body.count("....") >= 3 or chap_hits_on_page >= 4))
            or chap_hits_on_page >= 5
        )
        in_footnote = False
        raw_lines = body.splitlines()
        if is_toc_page and "muc luc" in body_head_norm:
            # A printed contents list and the first chapter may share a page.
            entries = [i for i, line in enumerate(raw_lines) if re.search(r"\.{3,}\s*\d+\s*$", line)]
            if entries:
                raw_lines = raw_lines[entries[-1] + 1:]
                is_toc_page = False

        # Optional trained Head 2 Structure Classifier tie-breaker for PDF lines
        h2_preds: Dict[int, Tuple[str, float]] = {}
        if head2_rt is not None and raw_lines:
            cand_idx: List[int] = []
            cand_lines: List[str] = []
            cand_meta: List[Dict[str, Any]] = []
            denom = max(1, len(raw_lines) - 1)
            for li, raw_l in enumerate(raw_lines):
                stripped_l = raw_l.strip()
                if stripped_l and not _PAGE_NUM_ONLY_RE.match(stripped_l):
                    cand_idx.append(li)
                    cand_lines.append(stripped_l)
                    cand_meta.append({"font_size_ratio": 1.0, "is_bold": False, "page_pos_ratio": li / denom})
            if cand_lines:
                try:
                    cls_out = head2_rt.classify_lines(cand_lines, layout_meta=cand_meta)
                    for li, pred in zip(cand_idx, cls_out):
                        h2_preds[li] = pred
                except Exception:
                    h2_preds = {}

        for li, ln_raw in enumerate(raw_lines):
            ln = ln_raw.strip()
            if not ln:
                current_sec.lines.append((page_num, ""))
                continue
            if _PAGE_NUM_ONLY_RE.match(ln):
                continue
            if _FOOTNOTE_SEP_RE.match(ln):
                in_footnote = True
                continue

            h2_lbl, h2_conf = h2_preds.get(li, ("", 0.0))
            if h2_lbl == "TOC_FOOTNOTE" and h2_conf >= 0.72 and not _CHAP_RE.match(ln):
                continue
            if h2_lbl == "BULLET_ITEM" and h2_conf >= 0.60:
                neural_bullet_lines.add((page_num, ln))

            if not is_toc_page:
                hd = _classify_pdf_heading(ln, in_footnote_zone=False)
                if hd and in_footnote:
                    in_footnote = False
                if (
                    hd is None
                    and not in_footnote
                    and h2_lbl in _H2_LEVEL_MAP
                    and h2_conf >= 0.72
                    and 4 <= len(ln) <= 110
                    and not ln.endswith((".", ",", ";", "?", "!"))
                    and not _CAPTION_RE.match(ln)
                    and not _FOOTNOTE_CITE_RE.match(ln)
                ):
                    hd = (_H2_LEVEL_MAP[h2_lbl], ln[:95])
                if hd is not None:
                    lvl, title = hd
                    if title == current_sec.title and page_num > current_sec.page_end and li == 0:
                        continue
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

    # Keep page citations exact while retaining one identity across continuations.
    page_groups = ((sec, page, lines) for sec in sections
                   for page, lines in groupby(sec.lines, key=lambda row: row[0]))
    for sec, page, lines in page_groups:
        paragraphs: List[str] = []
        buf: List[str] = []
        for _, ln in lines:
            if not ln or (page, ln) in neural_bullet_lines or re.match(
                r"^(?:[-*•+]\s+|Thứ\s+(?:nhất|hai|ba|tư|năm)|Tóm\s+lại|Một\s+là|Hai\s+là)", ln
            ):
                if buf:
                    paragraphs.append(" ".join(buf))
                    buf.clear()
            if ln == sec.title and not paragraphs and not buf:
                paragraphs.append(ln)
            elif ln:
                buf.append(ln)
        if buf:
            paragraphs.append(" ".join(buf))
        sec_text = "\n\n".join(paragraphs)
        if not sec_text or sec_text == sec.title:
            continue
        for s_off, e_off, piece in word_safe_split(sec_text, max_chars, overlap_chars):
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
                    page_number=page,
                    start_position=global_cursor + s_off,
                    end_position=global_cursor + e_off,
                    section_uid=sec.section_uid,
                    title=sec.title,
                    page_start=page,
                    page_end=page,
                    ancestor_ids=sec.ancestor_ids,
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
        from webapp.doc_parser import is_toc_chunk

        return is_toc_chunk(ch)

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
        history=None,
        original_query=None,
    ) -> Optional[Dict[str, Any]]:
        if not config.enable_section_routing or not query or not allowed_doc_ids:
            return None

        t0 = time.perf_counter()
        def named_document(target):
            target = re.sub(r"[^a-z0-9]+", "", _strip_accents(target.lower()))
            matches = []
            for did in allowed_doc_ids:
                name = getattr(documents.get(did), "name", "")
                stem = _strip_accents(os.path.splitext(os.path.basename(name))[0].lower())
                no_id = re.sub(r"^\d{6,}[\s_.-]+", "", stem)
                if target and target in {re.sub(r"[^a-z0-9]+", "", item) for item in (stem, no_id)}:
                    matches.append(did)
            return matches[0] if len(matches) == 1 else None

        norm = _strip_accents((original_query or query).lower()).strip(" ?.!")
        more = re.fullmatch(r"(?:vay )?(?:con )?(?:nhung |cac )?chuong (?:khac|con lai)(?: thi sao)?", norm)
        previous = ""
        if more:
            for message in reversed(history or []):
                if message.get("role") == "assistant" and not previous:
                    previous = _strip_accents(str(message.get("content") or "").lower())
                elif previous and message.get("role") == "user":
                    norm = _strip_accents(str(message.get("content") or "").lower()).strip(" ?.!")
                    break
        match = re.fullmatch(r"(?:(?:bai|file|tai lieu) )?(.+?) (?:co gi|noi ve gi|gom nhung gi)", norm)
        did = named_document(match[1]) if match else None
        if not did and more and len(allowed_doc_ids) == 1:
            did = next(iter(allowed_doc_ids))
        if did:
            roots = {}
            for ch in chunks:
                if ch.doc_id != did or cls._is_toc_chunk(ch):
                    continue
                title = (ch.section_path or ch.section).split(" > ")[0]
                key = _strip_accents(title.lower())
                if re.match(r"^(loi cam|tai lieu tham khao|danh muc|phu luc)", key):
                    continue
                number = re.match(r"^(?:chuong|chapter)\s+(\d+|[ivxlcdm]+)\b", key)
                if more and (not number or re.search(rf"(?:chuong|chapter)\s+{number[1]}\b", previous)):
                    continue
                roots.setdefault(key, ch)
            if roots:
                return cls._result(list(roots.values()), documents, vector_backend, t0, "", "", "", 1.0, False,
                                   overview=True)

        for match in reversed(list(re.finditer(r"\s+trong\s+", query, flags=re.IGNORECASE))):
            left = query[:match.start()].strip()
            did = named_document(query[match.end():])
            if left and did:
                allowed_doc_ids = {did}
                query = left
                break
        norm_q = _strip_accents(query.lower())
        wants_all = any(kw in norm_q for kw in _WANTS_ALL_CUES)
        is_compare = any(kw in norm_q for kw in ("so sanh", "khac nhau", "giong nhau", "compare", " vs ", "versus"))
        if is_compare:
            return None

        chapter = re.search(r"\b(?:chuong|chapter)\s+(\d+|[ivxlcdm]+)\b", norm_q)
        q_core_list = _route_clean_tokens(query)
        q_core = set(q_core_list)
        numbered = re.fullmatch(
            r"(?:(?:noi dung|trinh bay|tom tat) )?(chuong|chapter|muc|section) "
            r"(\d+(?:\.\d+)*|[ivxlcdm]+)(?: (?:trong |cua )?(?:chuong|chapter) (?:\d+|[ivxlcdm]+))?[.?!]*",
            norm_q.strip(),
        )
        if len(q_core) < 2 and not numbered:
            return None

        head2_rt = _get_head2_runtime()

        # When Head 2 is enabled, collect & verify unique ancestor heading segments from section_path
        ancestor_allowed: Set[str] = set()
        if head2_rt is not None:
            unique_ancs: List[str] = []
            seen_anc_txt: Set[str] = set()
            for ch in chunks:
                if ch.doc_id not in allowed_doc_ids or cls._is_toc_chunk(ch):
                    continue
                sp = getattr(ch, "section_path", "") or ""
                if " > " in sp:
                    for seg in sp.split(" > ")[:-1]:
                        seg_s = seg.strip()
                        if seg_s and seg_s not in seen_anc_txt:
                            seen_anc_txt.add(seg_s)
                            unique_ancs.append(seg_s)
            if unique_ancs:
                cache = getattr(cls, "_head2_anc_cache", None)
                if cache is None:
                    cache = {}
                    cls._head2_anc_cache = cache
                uncached = [s for s in unique_ancs if s not in cache]
                if uncached:
                    try:
                        anc_preds = head2_rt.classify_lines(
                            uncached,
                            layout_meta=[{"font_size_ratio": 1.35, "is_bold": True, "page_pos_ratio": 0.15} for _ in uncached],
                        )
                        if len(cache) > 2048:
                            cache.clear()
                        for seg_s, pred in zip(uncached, anc_preds):
                            cache[seg_s] = pred
                    except Exception:
                        for seg_s in uncached:
                            cache[seg_s] = ("SECTION", 0.5)
                for seg_s in unique_ancs:
                    lbl, conf = cache.get(seg_s, ("SECTION", 0.5))
                    if lbl in ("CHAPTER", "SECTION", "SUBSECTION") or (lbl != "TOC_FOOTNOTE" and conf < 0.85):
                        ancestor_allowed.add(seg_s)

        # Evaluate every unique non-TOC section (and ancestor headings when Head 2 structure routing is enabled)
        best: Optional[Tuple[float, str, str, str, str, float, Set[str]]] = None
        seen_uids: Set[Tuple[str, str]] = set()
        alternatives = []
        q_phrase = " ".join(q_core_list)

        for ch in chunks:
            if ch.doc_id not in allowed_doc_ids or cls._is_toc_chunk(ch):
                continue
            uid = getattr(ch, "section_uid", "") or getattr(ch, "section_id", "") or f"{ch.doc_id}::{ch.section}"
            raw_title = getattr(ch, "title", "") or getattr(ch, "section", "") or ""
            sec_path = getattr(ch, "section_path", "") or raw_title
            if chapter and not re.search(
                rf"\b(?:chuong|chapter)\s+{chapter[1]}\b", _strip_accents(sec_path.lower())
            ):
                continue

            cand_entries: List[Tuple[str, str, str, int]] = [
                (uid, raw_title, sec_path, int(getattr(ch, "level", 2))),
            ]
            ancestors = getattr(ch, "ancestor_ids", ())
            if (ancestors or head2_rt is not None) and " > " in sec_path:
                sp_parts = [p.strip() for p in sec_path.split(" > ") if p.strip()]
                for depth_i in range(len(sp_parts) - 1):
                    anc_title = sp_parts[depth_i]
                    if not ancestors and anc_title not in ancestor_allowed:
                        continue
                    anc_path = " > ".join(sp_parts[: depth_i + 1])
                    anc_uid = ancestors[depth_i] if depth_i < len(ancestors) else f"{ch.doc_id}::anc::{anc_path}"
                    cand_entries.append((anc_uid, anc_title, anc_path, depth_i + 1))

            for cand_uid, cand_title, cand_path, cand_level in cand_entries:
                key = (ch.doc_id, cand_uid)
                if key in seen_uids:
                    continue
                seen_uids.add(key)
                if numbered:
                    prefix = r"(?:chuong|chapter)\s+" if numbered[1] in ("chuong", "chapter") else r"(?:(?:muc|section)\s+)?"
                    if re.match(prefix + re.escape(numbered[2]) + r"(?!\.\d)(?:[.:\s]|$)", _strip_accents(cand_title.lower())):
                        alternatives.append((ch.doc_id, cand_path))
                        best = (1.0, ch.doc_id, cand_uid, cand_title, cand_path, 1.0, set())
                    continue

                # Strip leading numbering ("b) ", "2.2. ", "Chương 2: ") for clean semantic title matching
                title_clean = re.sub(
                    r"^(?:(?:ch[uươ]ơng|ph[aầ]n|m[uụ]c|chapter|section)\s+(?:\d+|[ivxlcdm]+)\s*[:.\-–]?\s*|[ivxlcdm]+\.\s*|\d+(?:\.\d+)*\.?\s*|[a-zđ]\)\s*)",
                    "",
                    cand_title,
                    flags=re.IGNORECASE,
                ).strip()
                # Also evaluate title without parenthetical English/alias glosses, e.g. "Học sâu (Deep Learning)" -> "hoc sau"
                title_no_paren = re.sub(r"\([^)]{1,60}\)", " ", title_clean).strip()
                t_toks_list = _route_clean_tokens(title_clean)
                t_toks_core_list = _route_clean_tokens(title_no_paren) or t_toks_list
                t_toks = set(t_toks_list)
                t_toks_core = set(t_toks_core_list)
                if len(t_toks) < 2 and len(t_toks_core) < 2:
                    continue

                matched = _diacritic_consistent_tokens(query, cand_title, t_toks & q_core)
                matched_core = _diacritic_consistent_tokens(query, cand_title, t_toks_core & q_core)
                if len(matched) < 2:
                    continue
                H_full = len(matched) / max(1, len(t_toks))
                H_core = len(matched_core) / max(1, len(t_toks_core))
                H = max(H_full, H_core)
                R = q_core - matched
                if chapter:
                    R.discard(chapter[1])
                # Section numbers in the query constrain the branch.
                numbers = {t for t in R if t.isdigit()}
                if numbers and numbers <= set(_route_clean_tokens(cand_path)):
                    R -= numbers

                # Contiguous query phrase inside section title (e.g. "trí tuệ nhân tạo" in "Cơ sở lý thuyết trí tuệ nhân tạo")
                title_phrase = " ".join(t_toks_core_list or t_toks_list)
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
                    + (0.12 if len(t_toks) == len(q_core) or len(t_toks_core) == len(q_core) else 0.0)
                    + (0.04 * min(4, cand_level))
                    + (0.05 if ch.doc_id.startswith("upload_") else 0.0)
                )
                if best is None or rank_sc > best[0]:
                    best = (rank_sc, ch.doc_id, cand_uid, cand_title, cand_path, H, R)
                    alternatives = [(ch.doc_id, cand_path)]
                elif rank_sc == best[0] and H == 1.0 and not R:
                    alternatives.append((ch.doc_id, cand_path))

        if best is None:
            return None
        if len(alternatives) > 1:
            choices = [f"- {getattr(documents.get(did), 'name', did)} · {path}"
                       for did, path in alternatives[:5]]
            return {"clarification_question": "Bạn muốn xem mục nào?\n" + "\n".join(choices),
                    "citations": []}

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
            ancestors = getattr(ch, "ancestor_ids", ())
            in_target = ch_uid == target_uid or (not ancestors and ch_path == target_path)
            in_child = config.enable_small_to_big and (
                ch_parent == target_uid or target_uid in ancestors
                or (not ancestors and path_prefix and ch_path.startswith(path_prefix))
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
            # Reserve space for distinct subsections before extra continuations.
            unique = {}
            for ch in sec_chunks:
                unique.setdefault(ch.section_id, ch)
            budget = config.token_budget
            selected = set()
            for ch in list(unique.values()) + sec_chunks:
                cost = max(1, len(ch.text) // 4)
                if ch.chunk_id not in selected and (cost <= budget or not selected):
                    selected.add(ch.chunk_id)
                    budget -= cost
            sec_chunks = [ch for ch in sec_chunks if ch.chunk_id in selected]

        return cls._result(sec_chunks, documents, vector_backend, t0, target_uid, target_title,
                           target_path, matched_H, token_budget_fallback)

    @staticmethod
    def _result(sec_chunks, documents, vector_backend, t0, target_uid, target_title,
                target_path, matched_H, token_budget_fallback, overview=False):
        target_doc_id = sec_chunks[0].doc_id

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
                "ancestor_ids": list(getattr(ch, "ancestor_ids", ())),
                "overview_root": (ch.section_path or ch_title).split(" > ")[0] if overview else "",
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
        "cach", "lam", "ngon", "nhat", "tot", "nhanh", "nam", "ngay", "thang",
        "de", "khi", "sao", "bao", "nhieu", "may", "thu", "loai", "nhung",
    })

    @classmethod
    def should_refuse(cls, query: str, citations: Sequence[Dict[str, Any]]) -> bool:
        if not citations:
            return True
        if citations[0].get("is_section_exact"):
            return False

        # Refuse empty, punctuation/zero-width-only, or SQL-like single-digit noise queries BEFORE short-query bypass
        q_norm_raw = _strip_accents((query or "").lower())
        if not re.search(r"[a-z0-9]", q_norm_raw):
            return True
        has_struct_ref = bool(
            re.search(r"\b(?:chuong|muc|phan|bai|bang|hinh|trang|chapter|section|table|figure|page)\b", q_norm_raw)
        )
        raw_alnum = [
            t for t in re.findall(r"[a-z0-9]+", q_norm_raw)
            if t not in cls._GENERIC_WORDS and t not in ("or", "and", "select", "union", "drop", "where")
        ]
        if not has_struct_ref and (not raw_alnum or all(t.isdigit() and len(t) <= 2 for t in raw_alnum)):
            return True

        # A shared generic prefix ("khái niệm ...") is not evidence for a
        # two-word subject. Require both words in one passage, accents intact.
        definition = re.match(
            r"^(?:khái niệm|định nghĩa)\s+([^\W_]+)\s+([^\W_]+)[?.!]*$",
            unicodedata.normalize("NFC", query.strip().lower()),
        )
        if definition:
            w1, w2 = definition.groups()
            phrase_pat = re.compile(rf"(?<!\w){re.escape(w1)}\s+{re.escape(w2)}(?!\w)")
            for citation in citations[:4]:
                body = " ".join(str(citation.get(k) or "") for k in ("section_path", "section", "text"))
                if phrase_pat.search(unicodedata.normalize("NFC", body.lower())):
                    return False
            return True

        # Extract core content tokens (excluding generic words) and accented Vietnamese words
        q_tokens = _route_clean_tokens(query, extra_stop=cls._GENERIC_WORDS)
        if len(q_tokens) < 3:
            return False
        q_set = set(q_tokens)

        nfc_q = _VI_STOP_PHRASES_RE.sub(" ", unicodedata.normalize("NFC", (query or "").lower()))
        q_accent = {
            w for w in re.findall(r"[^\W_]{2,}", nfc_q)
            if not w.isascii() and _strip_accents(w) not in cls._GENERIC_WORDS
        }

        best_norm_cov = 0.0
        best_acc_cov = 0.0
        union_toks: set = set()
        for idx_c, c in enumerate(citations[:4]):
            combo = f"{c.get('doc_name', '')} {c.get('section', '')} {c.get('section_path', '')} {c.get('text', '')}"
            c_toks = set(_norm_tokens(combo))
            union_toks |= c_toks
            if idx_c < 3:
                norm_cov = len(q_set & c_toks) / max(1, len(q_set))
                if norm_cov > best_norm_cov:
                    best_norm_cov = norm_cov

                if q_accent:
                    c_acc = {w for w in re.findall(r"[^\W_]{2,}", unicodedata.normalize("NFC", combo.lower())) if not w.isascii()}
                    acc_cov = len(q_accent & c_acc) / len(q_accent)
                    if acc_cov > best_acc_cov:
                        best_acc_cov = acc_cov

        # Bilingual (EN + VI) long multi-hop queries may distribute evidence across top citations
        if len(q_set) >= 6:
            union_cov = len(q_set & union_toks) / max(1, len(q_set))
            union_thr = 0.42 if q_accent else (0.35 if len(q_set) >= 10 else 0.40)
            if union_cov >= union_thr:
                return False
            if (
                not q_accent
                and len(citations) >= 2
                and citations[0].get("evidence_label") == "direct_answer"
                and citations[1].get("evidence_label") in ("direct_answer", "supporting")
                and float(citations[0].get("evidence_score", 0.0) or 0.0) >= 0.55
                and best_norm_cov >= 0.22
            ):
                return False

        # Cross-lingual VI->EN direct answer verified by EvidenceVerifier (requires shared entity + bridged attribute)
        from webapp.evidence_verifier import _BILINGUAL_ATTR_BRIDGE, _has_vi_diacritics_text, _looks_like_accentless_vi

        q_norm_xl = _strip_accents((query or "").lower())
        is_vi_xl = (
            bool(q_accent)
            or _looks_like_accentless_vi(q_norm_xl)
            or any(any(vp in q_norm_xl for vp in vi_p) for vi_p, _ in _BILINGUAL_ATTR_BRIDGE)
        )
        if is_vi_xl and citations[0].get("evidence_label") == "direct_answer" and float(citations[0].get("evidence_score", 0.0) or 0.0) >= 0.45:
            for c in citations[:3]:
                combo_xl = f"{c.get('doc_name', '')} {c.get('section', '')} {c.get('text', '')}"
                if _has_vi_diacritics_text(combo_xl):
                    continue
                c_toks_xl = set(_norm_tokens(combo_xl))
                if not (q_set & c_toks_xl):
                    continue
                combo_low_xl = combo_xl.lower()
                if any(
                    any(vp in q_norm_xl for vp in vi_p)
                    and any(
                        (et in c_toks_xl) or (any(sym in et for sym in ("%", "/", "°")) and et in combo_low_xl)
                        for et in en_t
                    )
                    for vi_p, en_t in _BILINGUAL_ATTR_BRIDGE
                ):
                    return False

        # Offline paraphrase/synonym recovery bypass (ONLY for verified direct_answer citations;
        # preserves all empty/noise/2-word-definition/rigid-code/dimension refusal guards)
        from webapp.reasoning.semantic_recovery import compute_concept_bridge_hits, is_semantic_recovery_enabled

        if (
            is_semantic_recovery_enabled()
            and citations[0].get("evidence_label") == "direct_answer"
            and float(citations[0].get("evidence_score", 0.0) or 0.0) >= 0.44
        ):
            top_reason = str(citations[0].get("evidence_reason") or "")
            if "[sem_recovery_h7_h3v4" in top_reason:
                return False
            if "[H7+H3v4 rescue" in top_reason and best_norm_cov >= 0.15:
                return False
            for c in citations[:3]:
                combo_sem = f"{c.get('doc_name', '')} {c.get('section', '')} {c.get('section_path', '')} {c.get('text', '')}"
                c_toks_sem = set(_norm_tokens(combo_sem))
                bridged_q, concepts_sem = compute_concept_bridge_hits(query, combo_sem, q_set, c_toks_sem)
                if concepts_sem:
                    eff_cov = len((q_set & c_toks_sem) | bridged_q) / max(1, len(q_set))
                    if eff_cov >= 0.50:
                        return False

        # Refuse when normalized content coverage is too low (<0.40), or borderline (<0.55) with weak/zero accented Vietnamese match
        if best_norm_cov < 0.40:
            return True
        if best_norm_cov < 0.55 and len(q_accent) >= 3 and best_acc_cov < 0.40:
            return True
        if best_norm_cov < 0.55 and len(q_accent) >= 2 and best_acc_cov == 0.0:
            return True
        return False
