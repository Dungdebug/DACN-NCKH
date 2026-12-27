"""
Shared Zero-LLM Text Hygiene & Sentence Extraction Utilities for Struct-HOPE Study Studio.

Prevents:
- Markdown headings (`#`, `##`, `###`) from leaking as fake body sentences ("Heading: Heading", Cloze answer leaks)
- Mid-abbreviation sentence splits (`et al.`, `ThS.`, `Eq.`, `Fig.`, `3.20`)
- Raw Markdown / unclosed backtick / mid-word truncation artifacts in Studio cards & exports.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List


_ABBREV_DOT_RE = re.compile(
    r"\b(?:et\s+al|ThS|TS|PGS|GS|BS|KS|CN|Dr|Mr|Mrs|Ms|Prof|Eq|Fig|Tab|Sec|Vol|No|vs|e\.g|i\.e)\.",
    re.IGNORECASE,
)
_SENT_SPLIT_SAFE_RE = re.compile(r"(?<=[.!?])\s+")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-]+\|[\s:\-|]*$")
_INLINE_CIT_RE = re.compile(r"`?\[\d+\]`?")


def strip_accents(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents((text or "").lower())).strip(" .,;:!?\"'()[]`*_#")


def strip_markdown_inline(text: str) -> str:
    """Strips Markdown syntax cleanly for readable plain excerpts & factual sentences."""
    s = str(text or "")
    s = re.sub(r"^\s*>\s?", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*\n]+)\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = s.replace("`", "")
    s = _INLINE_CIT_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def word_safe_truncate(text: str, max_len: int = 240) -> str:
    """Truncates text cleanly at a word boundary without leaving unclosed parens/backticks."""
    clean = strip_markdown_inline(text)
    if len(clean) <= max_len:
        return clean
    cut = clean[: max_len - 1].rsplit(" ", 1)[0]
    if len(cut) < max_len // 2:
        cut = clean[: max_len - 1]
    cut = cut.rstrip(" ,;:-([{`")
    return cut + "…"


def clean_span_badge(span: str) -> str:
    """Cleans a Head-5 extracted badge, removing stray unmatched brackets or backticks."""
    s = strip_markdown_inline(span).strip(" .,;:!?\"'")
    if s.count("(") != s.count(")"):
        s = s.replace("(", "").replace(")", "").strip()
    if s.count("[") != s.count("]"):
        s = s.replace("[", "").replace("]", "").strip()
    return s


def extract_clean_body_sentences(
    chunk_text: str,
    section_title: str = "",
    min_len: int = 32,
    max_len: int = 340,
) -> List[str]:
    """
    Extracts genuine body sentences from a chunk while strictly excluding:
    - Markdown heading lines (`# ...`, `## ...`)
    - Lines duplicating `section_title` (prevents `Heading: Heading` and Cloze answer leaks!)
    - Markdown table borders/rows and boilerplate slide titles
    - Mid-abbreviation splits (`Poli et al.`, `ThS. Nguyễn`, `Eq. 71`)
    """
    if not chunk_text:
        return []
    sec_norm = norm_key(section_title)
    body_lines: List[str] = []

    for raw_ln in chunk_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        # Skip markdown headings, table lines, horizontal rules
        if _MD_HEADING_RE.match(ln) or _MD_TABLE_SEP_RE.match(ln) or ln.startswith("|") or re.match(r"^---+$", ln):
            continue
        plain_ln = strip_markdown_inline(re.sub(r"^[-*•]\s+", "", ln))
        if not plain_ln or len(plain_ln) < 18:
            continue
        ln_norm = norm_key(plain_ln)
        # Skip lines that merely echo the section heading
        if sec_norm and (
            ln_norm == sec_norm
            or (len(ln_norm) <= len(sec_norm) + 12 and (sec_norm in ln_norm or ln_norm in sec_norm))
        ):
            continue
        # Skip ALL-CAPS slide banner lines with no lowercase prose
        letters = [c for c in plain_ln if c.isalpha()]
        if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.85 and len(plain_ln) < 90:
            continue
        body_lines.append(plain_ln)

    if not body_lines:
        return []

    out: List[str] = []
    for ln in body_lines:
        # Protect abbreviations from sentence splitting
        protected = _ABBREV_DOT_RE.sub(lambda m: m.group(0).replace(".", "∯"), ln)
        for part in _SENT_SPLIT_SAFE_RE.split(protected):
            s = part.replace("∯", ".").strip(" -:;•")
            if len(s) < min_len or len(s) > max_len:
                continue
            if s.endswith("?"):
                continue
            # Require at least 6 words for a meaningful prose sentence
            if len(s.split()) < 6:
                continue
            # Double-check against section heading echo
            sn = norm_key(s)
            if sec_norm and (sn == sec_norm or (len(sn) <= len(sec_norm) + 10 and sn in sec_norm)):
                continue
            out.append(s)
    return out
