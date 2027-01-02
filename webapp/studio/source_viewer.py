"""
NotebookLM Source Highlight Viewer Backend (Struct-HOPE v7.0 — Zero-LLM).

Given a citation (`doc_id`, `chunk_id`, optional `sentence_id` / char offsets / `requested_version`),
assembles the surrounding section context from the live indexed chunks and computes exact
Unicode code-point AND UTF-16 code-unit offsets for both:
  1. Evidence sentence highlight (amber background)
  2. Exact answer span highlight (brighter highlight inside sentence)
plus explicit version-mismatch alerts when a source document was updated after the citation was made.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from webapp.reasoning.evidence_fusion import split_sentences_with_offsets
from webapp.studio.mindmap import _clean_doc_name


def _find_span_nfc_bounds(text: str, needle: str) -> Optional[Tuple[int, int]]:
    """Finds `needle` inside `text` after NFC normalization, returning `[start, end)` in original `text`."""
    sp = (needle or "").strip()
    if not sp or not text:
        return None
    pos = text.find(sp)
    if pos >= 0:
        return pos, pos + len(sp)
    pos = text.lower().find(sp.lower())
    if pos >= 0:
        return pos, pos + len(sp)
    sp_nfc = unicodedata.normalize("NFC", sp)
    pos = text.find(sp_nfc)
    if pos >= 0:
        return pos, pos + len(sp_nfc)
    pos = text.lower().find(sp_nfc.lower())
    if pos >= 0:
        return pos, pos + len(sp_nfc)
    # Handle NFD `text` vs NFC `needle` via grapheme-cluster index map
    nfc_chars: List[str] = []
    char_bounds: List[Tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]):
            j += 1
        cluster = unicodedata.normalize("NFC", text[i:j])
        for ch in cluster:
            nfc_chars.append(ch)
            char_bounds.append((i, j))
        i = j
    nfc_str = "".join(nfc_chars)
    sp_nfc_low = sp_nfc.lower()
    idx = nfc_str.lower().find(sp_nfc_low)
    if idx < 0 or idx + len(sp_nfc_low) > len(char_bounds):
        return None
    return char_bounds[idx][0], char_bounds[idx + len(sp_nfc_low) - 1][1]


def _utf16_offset(text: str, py_idx: int) -> int:
    """Converts a Python Unicode code-point index into a JS UTF-16 code-unit index."""
    py_idx = max(0, min(len(text), int(py_idx)))
    return len(text[:py_idx].encode("utf-16-le")) // 2


def build_source_context(
    engine: Any,
    doc_id: str,
    *,
    chunk_id: str = "",
    sentence_id: str = "",
    highlight_start: Optional[int] = None,
    highlight_end: Optional[int] = None,
    span_start: Optional[int] = None,
    span_end: Optional[int] = None,
    span_text: str = "",
    requested_version: Optional[int] = None,
    neighbor_radius: int = 1,
) -> Dict[str, Any]:
    """
    Returns full surrounding section context and exact highlight coordinates for a citation.
    """
    doc_rec = engine.documents.get(doc_id)
    if doc_rec is None:
        raise KeyError(f"Không tìm thấy tài liệu `{doc_id}` trong kho hiện tại.")

    current_version = int(getattr(doc_rec, "version", 1) or 1)
    version_mismatch = requested_version is not None and int(requested_version) != current_version

    doc_chunks = sorted(
        (c for c in engine.chunks if c.doc_id == doc_id),
        key=lambda c: getattr(c, "order_index", 0),
    )
    if not doc_chunks:
        raise KeyError(f"Tài liệu `{doc_id}` chưa có đoạn văn bản nào được lập chỉ mục.")

    target_idx = 0
    chunk_missing = False
    if chunk_id:
        found_idx = -1
        for i, ch in enumerate(doc_chunks):
            if ch.chunk_id == chunk_id:
                found_idx = i
                break
        if found_idx >= 0:
            target_idx = found_idx
        else:
            chunk_missing = True
    target_ch = doc_chunks[target_idx]

    # Collect same-section chunks + +/- neighbor_radius chunks for rich NotebookLM reading pane context
    lo = max(0, target_idx - max(0, neighbor_radius))
    hi = min(len(doc_chunks) - 1, target_idx + max(0, neighbor_radius))
    while lo > 0 and doc_chunks[lo - 1].section == target_ch.section and (target_idx - lo) < 3:
        lo -= 1
    while hi + 1 < len(doc_chunks) and doc_chunks[hi + 1].section == target_ch.section and (hi - target_idx) < 3:
        hi += 1

    window_chunks = doc_chunks[lo : hi + 1]
    parts: List[str] = []
    chunk_offsets: Dict[str, Dict[str, Any]] = {}
    cursor = 0
    for idx_w, ch in enumerate(window_chunks):
        if idx_w > 0:
            parts.append("\n\n")
            cursor += 2
        c_txt = str(ch.text or "")
        start_c = cursor
        parts.append(c_txt)
        cursor += len(c_txt)
        chunk_offsets[ch.chunk_id] = {
            "chunk_id": ch.chunk_id,
            "section": ch.section,
            "page_number": getattr(ch, "page_start", None) or getattr(ch, "page_number", None),
            "start": start_c,
            "end": cursor,
            "is_target": ch.chunk_id == target_ch.chunk_id,
        }

    full_context = "".join(parts)
    t_info = chunk_offsets[target_ch.chunk_id]
    t_base = t_info["start"]
    t_text = str(target_ch.text or "")

    # Resolve exact sentence highlight bounds inside `target_ch.text`
    s_rel_start: Optional[int] = None
    s_rel_end: Optional[int] = None
    if not chunk_missing:
        if highlight_start is not None and highlight_end is not None and 0 <= highlight_start < highlight_end <= len(t_text):
            s_rel_start, s_rel_end = int(highlight_start), int(highlight_end)
        elif sentence_id and "::s" in sentence_id:
            try:
                s_idx = int(sentence_id.rsplit("::s", 1)[1])
                sents = split_sentences_with_offsets(t_text)
                if 0 <= s_idx < len(sents):
                    s_rel_start, s_rel_end = sents[s_idx][1], sents[s_idx][2]
            except Exception:
                pass
        elif span_start is not None and span_end is not None and 0 <= span_start < span_end <= len(t_text):
            sents = split_sentences_with_offsets(t_text)
            sp_a, sp_b = int(span_start), int(span_end)
            for _st_txt, st_a, st_b in sents:
                if st_a <= sp_a and sp_b <= st_b:
                    s_rel_start, s_rel_end = st_a, st_b
                    break
            if s_rel_start is None:
                for _st_txt, st_a, st_b in sents:
                    if st_a <= sp_a < st_b:
                        s_rel_start, s_rel_end = st_a, st_b
                        break

    if s_rel_start is None or s_rel_end is None:
        sents = split_sentences_with_offsets(t_text)
        sec_clean = str(target_ch.section or "").strip().lower()
        # 1. Prefer the exact sentence containing `span_text` when provided (only on live matched chunk)
        if not chunk_missing and span_text and span_text.strip() and sents:
            sp_nfc_low = unicodedata.normalize("NFC", span_text.strip()).lower()
            for st_txt, st_a, st_b in sents:
                if sp_nfc_low in unicodedata.normalize("NFC", st_txt).lower():
                    s_rel_start, s_rel_end = st_a, st_b
                    break
        # 2. Otherwise pick the first non-heading body sentence
        if (s_rel_start is None or s_rel_end is None) and sents:
            for st_txt, st_a, st_b in sents:
                if st_txt.strip().lower() != sec_clean and len(st_txt.strip()) >= 20:
                    s_rel_start, s_rel_end = st_a, st_b
                    break
        if s_rel_start is None or s_rel_end is None:
            if sents:
                s_rel_start, s_rel_end = sents[0][1], sents[0][2]
            else:
                s_rel_start, s_rel_end = 0, len(t_text)

    abs_sent_start = t_base + s_rel_start
    abs_sent_end = t_base + s_rel_end

    # Resolve exact answer-span highlight strictly inside matched sentence (never on fallback chunk[0])
    abs_span_start: Optional[int] = None
    abs_span_end: Optional[int] = None
    if not chunk_missing and span_start is not None and span_end is not None and 0 <= span_start < span_end <= len(t_text):
        abs_span_start = t_base + int(span_start)
        abs_span_end = t_base + int(span_end)
    elif not chunk_missing and span_text and span_text.strip():
        sent_seg = t_text[s_rel_start:s_rel_end]
        bounds = _find_span_nfc_bounds(sent_seg, span_text)
        if bounds is not None:
            abs_span_start = t_base + s_rel_start + bounds[0]
            abs_span_end = t_base + s_rel_start + bounds[1]

    return {
        "doc_id": doc_id,
        "doc_name": _clean_doc_name(str(getattr(doc_rec, "name", doc_id))) or doc_id,
        "document_version": current_version,
        "requested_version": requested_version,
        "version_mismatch": version_mismatch,
        "chunk_missing": chunk_missing,
        "version_warning": " ".join(
            w for w in [
                (
                    f"Tài liệu đã được cập nhật từ v{requested_version} lên v{current_version}; vị trí tô vàng đang ánh xạ trên bản v{current_version}."
                    if version_mismatch
                    else ""
                ),
                (
                    f"Đoạn trích gốc `{chunk_id}` không còn tồn tại trong bản hiện tại; đang hiển thị phần gần nhất."
                    if chunk_missing
                    else ""
                ),
            ]
            if w
        ),
        "target_chunk_id": target_ch.chunk_id,
        "section": str(target_ch.section or ""),
        "page_number": t_info["page_number"],
        "total_chunks_in_doc": len(doc_chunks),
        "window_range": [lo, hi],
        "context_text": full_context,
        "chunks": list(chunk_offsets.values()),
        "highlight": {
            "sentence_start": abs_sent_start,
            "sentence_end": abs_sent_end,
            "sentence_start_utf16": _utf16_offset(full_context, abs_sent_start),
            "sentence_end_utf16": _utf16_offset(full_context, abs_sent_end),
            "sentence_text": full_context[abs_sent_start:abs_sent_end],
            "span_start": abs_span_start,
            "span_end": abs_span_end,
            "span_start_utf16": _utf16_offset(full_context, abs_span_start) if abs_span_start is not None else None,
            "span_end_utf16": _utf16_offset(full_context, abs_span_end) if abs_span_end is not None else None,
            "span_text": full_context[abs_span_start:abs_span_end] if (abs_span_start is not None and abs_span_end is not None) else "",
        },
    }
