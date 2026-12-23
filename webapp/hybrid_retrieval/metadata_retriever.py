"""
Metadata & Document Structure Retrieval Channel.

Exploits document structure preserved during parsing:
  - Document filename / title mentions
  - Chapter / Section numbering (Arabic & Roman numerals: Chương 2, Chương II, 2.1, Mục 3.2)
  - Heading & hierarchical `section_path` / `heading_path` token coverage
  - Explicit page number references (`trang 5`, `page 12`)
  - Explicit Table / Figure / Equation references (`Bảng 2`, `Table 1`, `Hình 3`, `Eq. 74`)
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple

from webapp.hybrid_retrieval.keyword_retriever import norm_tokens, strip_accents
from webapp.hybrid_retrieval.models import ChannelHit, CorpusView

_META_STOPWORDS = frozenset({
    "cho", "toi", "hoi", "biet", "tat", "ca", "ve", "phan", "muc", "chuong", "section",
    "chapter", "la", "gi", "nhu", "the", "nao", "giai", "thich", "chi", "tiet", "hay",
    "neu", "trinh", "bay", "noi", "dung", "cua", "trong", "tai", "lieu", "co", "nhung",
    "tom", "luoc", "toan", "bo", "tong", "quan", "file", "trang", "page", "what", "is",
    "the", "of", "in", "about", "explain", "describe", "list", "all",
})

_VI_WORD_NUM = {
    "mot": "1", "nhat": "1", "hai": "2", "ba": "3", "bon": "4", "tu": "4",
    "nam": "5", "sau": "6", "bay": "7", "tam": "8", "chin": "9", "muoi": "10",
}


def int_to_roman(n: int) -> str:
    vals = [(50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, sym in vals:
        while n >= v:
            out += sym
            n -= v
    return out


def roman_to_int(s: str) -> Optional[int]:
    rmap = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    total, prev = 0, 0
    for ch_r in reversed(s.lower()):
        if ch_r not in rmap:
            return None
        val = rmap[ch_r]
        total = total - val if val < prev else total + val
        prev = val
    return total if total > 0 else None


def extract_structural_cues(query: str, corpus: CorpusView, allowed_doc_ids: Set[str]) -> Dict[str, object]:
    """Extracts chapter/section/page/table/figure/equation/filename cues from query."""
    norm_q = strip_accents((query or "").lower())

    # Mentioned document names / stems
    q_compact = re.sub(r"[^a-z0-9]+", "", norm_q)
    mentioned_doc_ids: Set[str] = set()
    for did in allowed_doc_ids:
        rec = corpus.documents.get(did)
        if rec is None:
            continue
        raw_name = strip_accents(rec.name.lower())
        base_disp = raw_name.split(" (")[0]
        stem = strip_accents(Path(rec.name.split(" (")[0]).stem.lower())
        stem_clean = re.sub(r"^[0-9a-f]{8}_", "", stem)
        stem_spaced = re.sub(r"[_\-]+", " ", stem_clean).strip()
        stem_compact = re.sub(r"[^a-z0-9]+", "", stem_clean)
        if (
            (len(stem_clean) >= 4 and stem_clean in norm_q)
            or (len(stem_spaced) >= 5 and stem_spaced in norm_q)
            or (len(base_disp) >= 5 and base_disp in norm_q)
            or (len(stem_compact) >= 6 and stem_compact in q_compact)
        ):
            mentioned_doc_ids.add(did)

    chap_raw = re.findall(
        r"(?:chuong|chapter|phan)\s*(\d+|[ivxlcdm]+|mot|nhat|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b",
        norm_q,
    )
    chap_variants: List[Tuple[str, str]] = []
    for cr in chap_raw:
        cr = _VI_WORD_NUM.get(cr, cr)
        if cr.isdigit():
            num = int(cr)
            rom = int_to_roman(num) if 1 <= num <= 50 else cr
            chap_variants.append((cr, rom))
        else:
            num_val = roman_to_int(cr)
            chap_variants.append((str(num_val) if num_val else cr, cr.lower()))

    sec_nums = re.findall(r"(?:muc|section|bai|dieu)?\s*(\d+\.\d+(?:\.\d+)?)\b", norm_q)
    page_nums = [int(p) for p in re.findall(r"(?:trang|page|p\.)\s*(\d{1,4})\b", norm_q)]
    table_nums = re.findall(r"(?:table|bang)\s*(\d+(?:\.\d+)?)", norm_q)
    fig_nums = re.findall(r"(?:figure|fig\.?|hinh)\s*(\d+(?:\.\d+)?)", norm_q)
    eq_nums = re.findall(r"(?:eq|equation|cong thuc|phuong trinh)\.?\s*\(?(\d+)\)?", norm_q)

    return {
        "norm_query": norm_q,
        "mentioned_doc_ids": mentioned_doc_ids,
        "chap_variants": chap_variants,
        "sec_nums": sec_nums,
        "page_nums": page_nums,
        "table_nums": table_nums,
        "fig_nums": fig_nums,
        "eq_nums": eq_nums,
    }


class MetadataRetriever:
    """Structure-aware metadata retriever operating over headings, paths, pages, and doc hierarchy."""

    CHANNEL = "metadata"

    @classmethod
    def search(
        cls,
        query: str,
        corpus: CorpusView,
        allowed_doc_ids: Set[str],
        *,
        top_k: int = 40,
    ) -> List[ChannelHit]:
        if not query or not allowed_doc_ids:
            return []

        cues = extract_structural_cues(query, corpus, allowed_doc_ids)
        mentioned_docs: Set[str] = cues["mentioned_doc_ids"]  # type: ignore[assignment]
        chap_variants: List[Tuple[str, str]] = cues["chap_variants"]  # type: ignore[assignment]
        sec_nums: List[str] = cues["sec_nums"]  # type: ignore[assignment]
        page_nums: List[int] = cues["page_nums"]  # type: ignore[assignment]
        table_nums: List[str] = cues["table_nums"]  # type: ignore[assignment]
        fig_nums: List[str] = cues["fig_nums"]  # type: ignore[assignment]
        eq_nums: List[str] = cues["eq_nums"]  # type: ignore[assignment]

        q_core = {t for t in norm_tokens(query) if t not in _META_STOPWORDS}
        sub_hd_re = re.compile(
            r"(?m)^(?:#{1,4}\s+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|B[AÀ]I|ĐI[EỀ]U|Chương|Phần|Mục|Bài|Điều)\s+(?:\d+|[IVXLCDM]+)\b[:.\s]*|[IVXLCDM]+\.\s+|\d+(?:\.\d+)*\.?\s+|[a-zA-Z]\)\s+)([^\n]{4,95})$"
        )

        scored: List[ChannelHit] = []
        for ch in corpus.chunks:
            if ch.doc_id not in allowed_doc_ids:
                continue

            sec_norm = getattr(ch, "norm_section", "") or strip_accents((ch.section or "").lower())
            path_norm = strip_accents((getattr(ch, "section_path", "") or ch.section or "").lower())
            txt_norm = getattr(ch, "norm_text", "") or strip_accents((ch.text or "").lower())
            is_toc = "muc luc" in path_norm or txt_norm.count("....") >= 2 or getattr(ch, "is_boilerplate", False)

            score = 0.0
            signals: List[str] = []

            # 1. Explicit file/document name match
            if ch.doc_id in mentioned_docs:
                score += 1.5
                signals.append("doc_mention")

            # 2. Explicit page number match
            if page_nums and ch.page_number is not None and int(ch.page_number) in page_nums:
                score += 4.5
                signals.append(f"page:{ch.page_number}")

            # 3. Explicit chapter number match (Arabic or Roman)
            if chap_variants:
                for cn_a, cn_r in chap_variants:
                    if (
                        re.search(rf"(?:chuong|chapter|phan)\s*(?:{re.escape(cn_a)}|{re.escape(cn_r)})\b", path_norm)
                        or re.match(rf"^(?:{re.escape(cn_a)}|{re.escape(cn_r)})(?:\.\d+)*\b", sec_norm)
                    ):
                        score += 4.0
                        signals.append(f"chapter:{cn_a}")
                        break

            # 4. Explicit dotted section number match (e.g., 2.1, 3.2.1)
            for sn in sec_nums:
                if re.search(rf"(?:^|\s){re.escape(sn)}\.?(?:\s|$)", path_norm):
                    score += 5.0
                    signals.append(f"sec_num:{sn}")
                    break

            # 5. Table / Figure / Equation match
            for tn in table_nums:
                if f"table {tn}" in path_norm or f"bang {tn}" in path_norm or f"table {tn}" in txt_norm or f"bang {tn}" in txt_norm:
                    score += 3.5
                    signals.append(f"table:{tn}")
            for fn in fig_nums:
                if f"figure {fn}" in path_norm or f"hinh {fn}" in path_norm or f"figure {fn}" in txt_norm or f"hinh {fn}" in txt_norm:
                    score += 3.5
                    signals.append(f"fig:{fn}")
            for en in eq_nums:
                if f"eq. {en}" in txt_norm or f"eq {en}" in txt_norm or f"equation {en}" in txt_norm or f"({en})" in txt_norm:
                    score += 3.0
                    signals.append(f"eq:{en}")

            # 6. Heading & hierarchical section_path lexical coverage
            if q_core:
                sec_clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_norm).strip()
                sec_toks = {t for t in norm_tokens(sec_clean) if t not in _META_STOPWORDS}
                path_toks = {t for t in norm_tokens(path_norm) if t not in _META_STOPWORDS}
                if sec_toks:
                    ov = len(sec_toks & q_core)
                    if ov > 0:
                        cov_sec = ov / len(sec_toks)
                        cov_q = ov / len(q_core)
                        score += 3.2 * cov_sec + 1.8 * cov_q
                        signals.append(f"heading_ov:{ov}/{len(sec_toks)}")
                elif path_toks:
                    ov_p = len(path_toks & q_core)
                    if ov_p > 0:
                        score += 2.0 * (ov_p / len(path_toks))
                        signals.append(f"path_ov:{ov_p}")

                # Inline sub-heading inside multi-section PDF page chunk (e.g., "b) Đối tượng của triết học")
                for hm in sub_hd_re.finditer(ch.text or ""):
                    if hm.start() > max(200, len(ch.text or "") - 160):
                        continue
                    htoks = {t for t in norm_tokens(hm.group(1)) if t not in _META_STOPWORDS}
                    if htoks and len(htoks & q_core) / len(htoks) >= 0.65:
                        score += 3.8
                        signals.append("inline_subheading")
                        break

            if score <= 0.25:
                continue

            if is_toc:
                score *= 0.15

            scored.append(
                ChannelHit(
                    chunk_id=ch.chunk_id,
                    chunk=ch,
                    channel=cls.CHANNEL,
                    raw_score=round(score, 4),
                    matched_signals=signals,
                )
            )

        scored.sort(key=lambda h: h.raw_score, reverse=True)
        top_hits = scored[:top_k]
        for r, hit in enumerate(top_hits, 1):
            hit.rank = r
        return top_hits
