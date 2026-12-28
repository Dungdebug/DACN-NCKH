"""
Doc-Disjoint Dataset Builder for Unified Zero-LLM Multi-Task Heads (Milestones 2 & 3).

Strict Zero-Leakage Guarantees:
  1. Reads ONLY canonical workspace documents inside `webapp/uploads/`,
     `webapp/uploads/offline_docs/`, and `docs/` (NEVER reads `tests/` or `tests/benchmarks/`).
  2. Deduplicates identical / same-family documents (e.g. `2512.24695v1` PDF + MD summaries
     all stay in the same split; only canonical `offline_docs/BAOCAOCHUYENNGANH.docx` is used).
  3. Splits strictly by `doc_id` into Train (~80%) and Val (~20%) with zero shared doc IDs,
     zero shared synthetic domains, and zero shared out-of-scope refusal queries.
  4. Normalizes all extracted strings to Unicode NFC (`unicodedata.normalize("NFC", ...)`).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import docx  # type: ignore[import-not-found]
except ImportError:
    docx = None  # type: ignore[assignment]

try:
    import fitz  # type: ignore[import-not-found]
except ImportError:
    fitz = None  # type: ignore[assignment]
import numpy as np

from src.unified_encoder.model import (
    STRUCTURE_LABEL_TO_ID,
    STRUCTURE_LABELS,
    _VI_EN_STOPWORDS,
    extract_layout_features,
    extract_pair_lexical_features,
    normalize_vi_ascii,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class StructureSample:
    text: str
    label: str
    label_id: int
    layout_features: List[float]
    doc_id: str
    split: str
    source_kind: str  # "pdf", "docx", "md", "synthetic"


@dataclass
class PairSample:
    query: str
    candidate: str
    rel_label: int  # 1 = topically relevant, 0 = irrelevant
    ans_label: int  # 1 = answerable by candidate, 0 = unanswerable / refuse
    lex_features: List[float]
    doc_id: str
    split: str
    pair_type: str  # "pos_*", "partial_no_ans", "neg_same_doc", "neg_adversarial", "neg_oos"
    lang: str = "vi"  # "vi" or "en"


@dataclass
class ContrastiveSample:
    query: str
    pos_text: str
    hard_neg_text: str
    lang: str  # "vi" or "en"
    doc_id: str
    split: str
    pair_type: str = "contrastive"


@dataclass
class DocRouterCandidate:
    doc_id: str
    texts: List[str]
    headings: List[str]
    bm25_score: float
    is_gold: int


@dataclass
class DocRouterEpisode:
    query: str
    lang: str  # "vi" or "en"
    split: str
    gold_doc_id: str
    candidates: List[DocRouterCandidate]


@dataclass
class SpanSample:
    query: str
    context: str
    answer_text: str
    char_start: int
    char_end: int
    doc_id: str
    split: str
    lang: str = "vi"  # "vi" or "en"


@dataclass
class PolaritySample:
    query: str
    evidence: str
    label: int  # 0=NO, 1=YES, 2=NEUTRAL
    doc_id: str
    split: str
    lang: str = "en"  # "vi" or "en"


def _nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = re.sub(r"[ \t\u00a0]+", " ", s)
    return s.strip()


def _clean_md_inline(text: str) -> str:
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return _nfc(s)


# ---------------------------------------------------------------------------
# Canonical real workspace document manifest (deduplicated, family-grouped)
# ---------------------------------------------------------------------------

REAL_DOC_MANIFEST: List[Dict[str, str]] = [
    # --- TRAIN split (~80%): real PDF + real DOCX + real MD ---
    {
        "doc_id": "real_nested_learning_pdf",
        "rel_path": "webapp/uploads/offline_docs/2512.24695v1.pdf",
        "split": "train",
        "kind": "pdf",
    },
    {
        "doc_id": "real_baocao_chitieu_docx",
        "rel_path": "webapp/uploads/offline_docs/BAOCAOCHUYENNGANH.docx",
        "split": "train",
        "kind": "docx",
    },
    {
        "doc_id": "real_paper_complete_md",
        "rel_path": "docs/PAPER_COMPLETE_REPORT.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_paper_eq_mapping_md",
        "rel_path": "docs/PAPER_EQUATION_MAPPING.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_01_chat_bao_mat_en",
        "rel_path": "webapp/uploads/776f6edb_01_chat_bao_mat_en.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_02_am_thanh_vad",
        "rel_path": "webapp/uploads/fcb17ff5_02_am_thanh_vad.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_03_bo_nho_lien_tuc_a",
        "rel_path": "webapp/uploads/18d71a67_03_bo_nho_lien_tuc_a.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_04_bo_nho_lien_tuc_b",
        "rel_path": "webapp/uploads/42516a4d_04_bo_nho_lien_tuc_b.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_05_tai_chinh_q4",
        "rel_path": "webapp/uploads/93259baf_05_tai_chinh_q4.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_06_van_hoc_alias",
        "rel_path": "webapp/uploads/440d7195_06_van_hoc_alias.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_07_giao_duc_2024",
        "rel_path": "webapp/uploads/6123fe16_07_giao_duc_2024.md",
        "split": "train",
        "kind": "md",
    },
    {
        "doc_id": "real_md_08_y_te_tim_mach",
        "rel_path": "webapp/uploads/0ca05305_08_y_te_tim_mach.md",
        "split": "train",
        "kind": "md",
    },
    # --- VAL split (~20%): 100% held-out real Vietnamese PDF + real MDs ---
    {
        "doc_id": "real_chat_truyentin_pdf",
        "rel_path": "webapp/uploads/2380600401_Trần Thái Dương.pdf",
        "split": "val",
        "kind": "pdf",
    },
    {
        "doc_id": "real_md_09_logistics_cang_bien",
        "rel_path": "webapp/uploads/2ced9ce7_09_logistics_cang_bien.md",
        "split": "val",
        "kind": "md",
    },
    {
        "doc_id": "real_md_10_hieu_nang_edge_gpu",
        "rel_path": "webapp/uploads/44518a61_10_hieu_nang_edge_gpu.md",
        "split": "val",
        "kind": "md",
    },
    {
        "doc_id": "real_md_e2e_hop_dong_a",
        "rel_path": "webapp/uploads/31fbe613_e2e_hop_dong_a.md",
        "split": "val",
        "kind": "md",
    },
]


# ---------------------------------------------------------------------------
# Head 2: Real PDF / DOCX / Markdown line extractors
# ---------------------------------------------------------------------------

_TOC_LEADER_RE = re.compile(r"(?:\.{3,}|…{2,}|_{4,})")
_STUCK_PAGE_RE = re.compile(r"[A-Za-zÀ-ỹ]\s*\t+\s*\d{1,3}$|[A-Za-zÀ-ỹ]\d{1,3}$")
_PURE_NUM_RE = re.compile(r"^(?:trang|page|p\.)?\s*\d{1,4}(?:\s*/\s*\d{1,4})?$", re.IGNORECASE)
_CAPTION_FN_RE = re.compile(
    r"^(?:\[\d+\]\s|hinh\s+\d|bang\s+\d|figure\s+\d|fig\.\s*\d|table\s+\d|nguon\s*:|source\s*:|ghi\s*chu\s*:|\*\s+)",
    re.IGNORECASE,
)
_CHAPTER_LINE_RE = re.compile(
    r"^(?:chuong|phan|chapter|part)\s+(?:\d+|[ivxlcdm]+)\b|^[ivxlcdm]+\.\s*[a-z]",
    re.IGNORECASE,
)
_SUBSEC_LINE_RE = re.compile(r"^(?:\d+\.\d+\.\d+\.?\s+\S|[a-z]\)\s+\S|\([a-z0-9]{1,2}\)\s+\S)", re.IGNORECASE)
_SEC_LINE_RE = re.compile(r"^(?:\d+\.\d+\.?\s+\S|\d+\.\s+[A-Za-zÀ-ỹ]|[A-Z]\.\d+\s+\S)")
_BULLET_LINE_RE = re.compile(r"^(?:[-*+•▪◦●‣–—]\s+|\d+\)\s+)")
_SLIDE_SECTION_KW_RE = re.compile(
    r"^(?:uu diem|han che|muc tieu|ket luan|kien truc|tong quan|quy trinh|giao thuc|trien khai|ket qua|demo|noi dung thuyet trinh|mo hinh|tinh nang)",
    re.IGNORECASE,
)


def _classify_pdf_line(
    txt: str,
    font_size_ratio: float,
    is_bold: bool,
    page_pos_ratio: float,
    is_slide_deck: bool = False,
) -> Optional[str]:
    norm = normalize_vi_ascii(txt)
    if len(norm) < 2:
        if _PURE_NUM_RE.match(norm):
            return "TOC_FOOTNOTE"
        return None
    if _PURE_NUM_RE.match(norm):
        return "TOC_FOOTNOTE"
    if _TOC_LEADER_RE.search(txt) or (len(txt) <= 130 and _STUCK_PAGE_RE.search(txt) and not txt.endswith(".")):
        return "TOC_FOOTNOTE"
    if _CAPTION_FN_RE.match(norm):
        return "TOC_FOOTNOTE"
    if (page_pos_ratio >= 0.90 or page_pos_ratio <= 0.05) and len(txt) <= 95 and font_size_ratio <= 0.95:
        return "TOC_FOOTNOTE"
    if font_size_ratio <= 0.82 and page_pos_ratio >= 0.72 and len(txt) >= 12:
        return "TOC_FOOTNOTE"

    if _CHAPTER_LINE_RE.match(norm) and len(txt) <= 130 and not txt.endswith("."):
        return "CHAPTER"
    if is_slide_deck and font_size_ratio >= 1.85 and len(txt) <= 90 and not txt.endswith("."):
        return "CHAPTER"

    if _SUBSEC_LINE_RE.match(norm) and len(txt) <= 130:
        return "SUBSECTION"

    if _SEC_LINE_RE.match(norm) and len(txt) <= 130 and (font_size_ratio >= 1.05 or is_bold) and not txt.endswith("."):
        return "SECTION"
    if not is_slide_deck and re.match(r"^(?:\d+|[A-Z])\s+[A-Z][A-Za-z\s\-:()]{3,85}$", txt) and (
        font_size_ratio >= 1.12 or is_bold
    ):
        return "SECTION"
    if is_slide_deck and (
        (1.20 <= font_size_ratio < 1.85 and len(txt) <= 80 and not txt.endswith("."))
        or (_SLIDE_SECTION_KW_RE.match(norm) and len(txt) <= 75 and not txt.endswith("."))
    ):
        return "SECTION"

    if _BULLET_LINE_RE.match(txt):
        return "BULLET_ITEM"

    if (
        not is_slide_deck
        and is_bold
        and 0.95 <= font_size_ratio <= 1.25
        and 6 <= len(txt) <= 95
        and not txt.endswith(",")
        and len(txt.split()) <= 14
        and (
            re.match(r"^(?:abstract|introduction|preliminaries|conclusion|references|acknowledg|appendix|theorem|definition|proposition|lemma|remark|notations?)\b", norm)
            or (not txt.endswith(".") and txt[0].isupper())
        )
    ):
        return "SUBSECTION" if font_size_ratio < 1.12 else "SECTION"

    # Slide short concise bullet lines (when slide deck uses visual bullet spacing without glyph)
    if is_slide_deck and 0.90 <= font_size_ratio <= 1.20 and 12 <= len(txt) <= 105:
        if txt.endswith(".") and len(txt.split()) <= 16:
            return "BULLET_ITEM"

    if len(txt) >= 18:
        return "BODY"
    return None


def extract_pdf_structure_samples(
    fpath: Path,
    doc_id: str,
    split: str,
    *,
    rng: random.Random,
    max_body: int = 380,
) -> Tuple[List[StructureSample], List[Tuple[str, str]]]:
    """
    Extract real PDF lines + layout features via PyMuPDF (`fitz`).
    Also returns clean `(section_title, paragraph_text)` blocks for Head 3.
    """
    samples: List[StructureSample] = []
    sections_blocks: List[Tuple[str, str]] = []
    if not fpath.exists():
        return samples, sections_blocks

    if fitz is None:
        return [], []
    doc = fitz.open(str(fpath))
    raw_lines: List[Tuple[str, float, bool, float, int]] = []
    all_sizes: List[float] = []

    for pno, page in enumerate(doc):
        page_h = max(float(page.rect.height), 1.0)
        pdict = page.get_text("dict")
        for blk in pdict.get("blocks", []):
            if blk.get("type", 0) != 0:
                continue
            for line in blk.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                txt = _nfc("".join(sp.get("text", "") for sp in spans))
                if not txt:
                    continue
                sz = float(max(sp.get("size", 10.0) for sp in spans))
                bold = any(bool(sp.get("flags", 0) & 16) or ("bold" in str(sp.get("font", "")).lower()) for sp in spans)
                bbox = line.get("bbox", [0.0, 0.0, 0.0, 0.0])
                y_pos = max(0.0, min(1.0, float(bbox[1]) / page_h))
                raw_lines.append((txt, sz, bold, y_pos, pno))
                all_sizes.append(sz)
    doc.close()

    if not raw_lines:
        return samples, sections_blocks

    sorted_sz = sorted(all_sizes)
    median_sz = max(sorted_sz[len(sorted_sz) // 2], 1.0)
    is_slide_deck = median_sz >= 22.0

    current_sec = fpath.stem
    para_buf: List[str] = []
    body_candidates: List[StructureSample] = []
    seen_texts: Set[str] = set()

    for txt, sz, bold, y_pos, _pno in raw_lines:
        fsr = sz / median_sz
        lbl = _classify_pdf_line(txt, fsr, bold, y_pos, is_slide_deck=is_slide_deck)
        if lbl is None:
            continue

        if lbl in ("CHAPTER", "SECTION", "SUBSECTION"):
            if para_buf:
                merged = _nfc(" ".join(para_buf))
                if len(merged) >= 35:
                    sections_blocks.append((current_sec, merged))
                para_buf = []
            current_sec = txt
        elif lbl in ("BODY", "BULLET_ITEM"):
            para_buf.append(txt)
            if len(" ".join(para_buf)) >= 320 or (lbl == "BULLET_ITEM" and len(txt) >= 30):
                merged = _nfc(" ".join(para_buf))
                if len(merged) >= 30:
                    sections_blocks.append((current_sec, merged))
                para_buf = []

        key = normalize_vi_ascii(txt)
        if key in seen_texts:
            continue
        seen_texts.add(key)

        feats = extract_layout_features(txt, font_size_ratio=fsr, is_bold=bold, page_pos_ratio=y_pos)
        item = StructureSample(
            text=txt,
            label=lbl,
            label_id=STRUCTURE_LABEL_TO_ID[lbl],
            layout_features=feats,
            doc_id=doc_id,
            split=split,
            source_kind="pdf",
        )
        if lbl == "BODY":
            body_candidates.append(item)
        else:
            samples.append(item)

    if para_buf:
        merged = _nfc(" ".join(para_buf))
        if len(merged) >= 35:
            sections_blocks.append((current_sec, merged))

    if len(body_candidates) > max_body:
        rng.shuffle(body_candidates)
        body_candidates = body_candidates[:max_body]
    samples.extend(body_candidates)
    return samples, sections_blocks


def extract_docx_structure_samples(
    fpath: Path,
    doc_id: str,
    split: str,
) -> Tuple[List[StructureSample], List[Tuple[str, str]]]:
    """Extract real DOCX paragraphs + style/bold/font layout features via `python-docx`."""
    samples: List[StructureSample] = []
    sections_blocks: List[Tuple[str, str]] = []
    if not fpath.exists():
        return samples, sections_blocks

    if docx is None:
        return [], []
    doc = docx.Document(str(fpath))
    total_paras = max(len(doc.paragraphs), 1)
    default_pt = 13.0
    current_sec = fpath.stem
    seen_texts: Set[str] = set()

    for idx, p in enumerate(doc.paragraphs):
        txt = _nfc(p.text)
        if not txt or len(txt) < 2:
            continue
        style_name = (p.style.name if p.style else "Normal") or "Normal"
        style_low = style_name.lower()

        non_empty_runs = [r for r in p.runs if (r.text or "").strip()]
        is_bold = bool(non_empty_runs) and all(bool(r.bold) for r in non_empty_runs)
        if "heading" in style_low or style_low == "title":
            is_bold = True

        run_sizes = [float(r.font.size.pt) for r in non_empty_runs if r.font and r.font.size]
        if run_sizes:
            pt = max(run_sizes)
        elif "heading 1" in style_low or style_low == "title":
            pt = 16.0
        elif "heading 2" in style_low:
            pt = 14.5
        elif "heading 3" in style_low:
            pt = 13.5
        elif "table of figures" in style_low or "toc" in style_low or style_low == "hình":
            pt = 11.5
        else:
            pt = default_pt
        fsr = pt / default_pt
        ppr = (idx % 35) / 35.0
        norm = normalize_vi_ascii(txt)

        # Assign structural label from Word style + reliable formatting cues
        lbl: Optional[str] = None
        if (
            "toc" in style_low
            or "table of figures" in style_low
            or style_low in ("hình", "hinh", "caption")
            or _TOC_LEADER_RE.search(txt)
            or (len(txt) <= 130 and _STUCK_PAGE_RE.search(txt) and not txt.endswith("."))
            or _CAPTION_FN_RE.match(norm)
        ):
            lbl = "TOC_FOOTNOTE"
        elif "heading 1" in style_low or style_low == "title" or (_CHAPTER_LINE_RE.match(norm) and len(txt) <= 130):
            lbl = "CHAPTER"
        elif "heading 2" in style_low or (_SEC_LINE_RE.match(norm) and len(txt) <= 125 and not txt.endswith(".")):
            lbl = "SECTION"
        elif "heading 3" in style_low or (_SUBSEC_LINE_RE.match(norm) and len(txt) <= 125):
            lbl = "SUBSECTION"
        elif (
            is_bold
            and 4 <= len(txt) <= 105
            and not txt.endswith((".", "!", "?", ";", ","))
            and not re.search(r":\s+\S", txt)
            and sum(ch.isalpha() for ch in txt) >= 3
        ):
            lbl = "SECTION" if fsr >= 1.05 else "SUBSECTION"
        elif "list" in style_low or _BULLET_LINE_RE.match(txt):
            lbl = "BULLET_ITEM"
        elif len(txt) >= 12:
            lbl = "BODY"

        if lbl is None:
            continue

        if lbl in ("CHAPTER", "SECTION", "SUBSECTION"):
            current_sec = txt
        elif lbl in ("BODY", "BULLET_ITEM") and len(txt) >= 24:
            sections_blocks.append((current_sec, txt))

        key = normalize_vi_ascii(txt)
        if key in seen_texts:
            continue
        seen_texts.add(key)

        feats = extract_layout_features(txt, font_size_ratio=fsr, is_bold=is_bold, page_pos_ratio=ppr)
        samples.append(
            StructureSample(
                text=txt,
                label=lbl,
                label_id=STRUCTURE_LABEL_TO_ID[lbl],
                layout_features=feats,
                doc_id=doc_id,
                split=split,
                source_kind="docx",
            )
        )

    # Also harvest table rows as knowledge blocks for Head 3
    for tbl in doc.tables:
        for row in tbl.rows:
            cells = [_nfc(c.text) for c in row.cells if _nfc(c.text)]
            if len(cells) >= 2:
                row_txt = " — ".join(cells)
                if len(row_txt) >= 20:
                    sections_blocks.append((current_sec, row_txt))

    return samples, sections_blocks


def extract_md_structure_samples(
    fpath: Path,
    doc_id: str,
    split: str,
) -> Tuple[List[StructureSample], List[Tuple[str, str]]]:
    """Extract Markdown headings, bullets, captions, and body lines."""
    samples: List[StructureSample] = []
    sections_blocks: List[Tuple[str, str]] = []
    if not fpath.exists():
        return samples, sections_blocks

    lines = fpath.read_text(encoding="utf-8-sig").splitlines()
    total = max(len(lines), 1)
    current_sec = fpath.stem
    seen_texts: Set[str] = set()

    for i, raw_line in enumerate(lines):
        s = _nfc(raw_line)
        if not s or s.startswith("---") or re.match(r"^\|[\s:\-|]+\|$", s):
            continue
        ppr = i / total

        if s.startswith("# "):
            clean = _clean_md_inline(s[2:])
            lbl, fsr, bold = "CHAPTER", 1.60, True
            current_sec = clean
        elif s.startswith("## "):
            clean = _clean_md_inline(s[3:])
            lbl, fsr, bold = "SECTION", 1.35, True
            current_sec = clean
        elif s.startswith("### ") or s.startswith("#### "):
            clean = _clean_md_inline(re.sub(r"^#{3,6}\s+", "", s))
            lbl, fsr, bold = "SUBSECTION", 1.18, True
            current_sec = clean
        elif re.match(r"^[-*+]\s+", s):
            clean = _clean_md_inline(s)
            lbl, fsr, bold = "BULLET_ITEM", 1.0, False
            if len(clean) >= 20:
                sections_blocks.append((current_sec, clean))
        elif s.startswith("> "):
            clean = _clean_md_inline(s[2:])
            lbl = "TOC_FOOTNOTE" if re.match(r"^(?:\*|nguon|tai lieu|bai bao|ghi chu)", normalize_vi_ascii(clean)) else "BODY"
            fsr, bold = (0.90 if lbl == "TOC_FOOTNOTE" else 1.0), False
            if len(clean) >= 25:
                sections_blocks.append((current_sec, clean))
        elif s.startswith("|") and s.endswith("|"):
            cells = [_clean_md_inline(c) for c in s.strip("|").split("|") if _clean_md_inline(c)]
            if len(cells) >= 2:
                row_txt = ": ".join(cells[:2]) + (" | " + ", ".join(cells[2:]) if len(cells) > 2 else "")
                if len(row_txt) >= 18:
                    sections_blocks.append((current_sec, row_txt))
            continue
        else:
            clean = _clean_md_inline(s)
            if len(clean) < 12:
                continue
            lbl, fsr, bold = "BODY", 1.0, False
            sections_blocks.append((current_sec, clean))

        key = normalize_vi_ascii(clean)
        if not key or key in seen_texts:
            continue
        seen_texts.add(key)

        feats = extract_layout_features(clean, font_size_ratio=fsr, is_bold=bold, page_pos_ratio=ppr)
        samples.append(
            StructureSample(
                text=clean,
                label=lbl,
                label_id=STRUCTURE_LABEL_TO_ID[lbl],
                layout_features=feats,
                doc_id=doc_id,
                split=split,
                source_kind="md",
            )
        )

    return samples, sections_blocks


# ---------------------------------------------------------------------------
# Programmatic Doc-Disjoint Vietnamese & Bilingual Synthetic Corpus
# (Strictly disjoint domains between Train and Val; zero overlap with benchmarks)
# ---------------------------------------------------------------------------

_SYNTHETIC_TRAIN_DOMAINS: List[Dict[str, Any]] = [
    {
        "doc_id": "syn_train_01_thu_vien_so",
        "title": "Hệ thống quản lý thư viện số đại học",
        "tech": "PostgreSQL và ElasticSearch",
        "en_term": "Digital Library Management",
        "metric_name": "thời gian tra cứu đầu sách",
        "metric_val": "42 mili-giây trên 150.000 biểu ghi MARC21",
        "feature_a": "Mượn trả tự động qua mã QR (QR Circulation)",
        "detail_a": "Cho phép sinh viên gia hạn tối đa 3 lần với thời hạn 14 ngày mỗi lượt mượn.",
        "feature_b": "Kiểm soát bản quyền số (DRM Access)",
        "detail_b": "Giới hạn đồng thời 25 phiên đọc trực tuyến cho mỗi giáo trình bản quyền.",
        "source_org": "Trung tâm Thông tin Thư viện 2024",
    },
    {
        "doc_id": "syn_train_02_oauth_gateway",
        "title": "Cổng xác thực API chuẩn OAuth2 và OIDC",
        "tech": "JSON Web Token ký bằng thuật toán RS256",
        "en_term": "API Identity Gateway",
        "metric_name": "thông lượng xác thực phiên",
        "metric_val": "4.800 yêu cầu mỗi giây với độ trễ p99 là 18 ms",
        "feature_a": "Xoay vòng khóa tự động (Key Rotation)",
        "detail_a": "Cặp khóa RSA-2048 được tự động thay mới mỗi 30 ngày qua điểm cuối JWKS.",
        "feature_b": "Giới hạn tần suất gọi API (Rate Limiting)",
        "detail_b": "Áp dụng cửa sổ trượt 120 yêu cầu/phút cho mỗi ứng dụng đối tác.",
        "source_org": "Tài liệu Kỹ thuật Bảo mật Hệ thống",
    },
    {
        "doc_id": "syn_train_03_iot_nong_nghiep",
        "title": "Mạng cảm biến IoT giám sát nhà kính thủy canh",
        "tech": "giao thức LoRaWAN băng tần 923 MHz",
        "en_term": "Smart Greenhouse Telemetry",
        "metric_name": "tuổi thọ pin nút cảm biến",
        "metric_val": "14 tháng hoạt động liên tục với chu kỳ gửi mẫu 5 phút",
        "feature_a": "Điều khiển tưới nhỏ giọt (Drip Irrigation)",
        "detail_a": "Tự động kích hoạt bơm dinh dưỡng khi độ dẫn điện EC giảm dưới 1.4 mS/cm.",
        "feature_b": "Cảnh báo quá nhiệt nhà kính (Thermal Alert)",
        "detail_b": "Mở hệ thống quạt thông gió khi nhiệt độ vượt ngưỡng 34 độ C trong 10 phút.",
        "source_org": "Viện Công nghệ Nông nghiệp Ứng dụng",
    },
    {
        "doc_id": "syn_train_04_chuoi_cung_ung_lanh",
        "title": "Nền tảng truy xuất chuỗi cung ứng lạnh dược phẩm",
        "tech": "cảm biến nhiệt độ Bluetooth Low Energy và sổ cái bất biến",
        "en_term": "Cold Chain Monitoring",
        "metric_name": "sai số đo nhiệt độ kho lạnh",
        "metric_val": "cộng trừ 0.2 độ C trong dải từ 2 đến 8 độ C",
        "feature_a": "Ghi nhật ký hành trình (Transit Logger)",
        "detail_a": "Lưu trữ cục bộ tối đa 32.000 điểm đo khi xe tải đi qua vùng mất sóng di động.",
        "feature_b": "Cảnh báo lệch ngưỡng bảo quản (Excursion Alert)",
        "detail_b": "Gửi tin nhắn khẩn cấp tới điều phối viên trong vòng 45 giây sau khi nhiệt độ vượt 8 độ C.",
        "source_org": "Hướng dẫn Thực hành Tốt Phân phối GSP",
    },
    {
        "doc_id": "syn_train_05_benh_an_dien_tu",
        "title": "Hệ thống chuẩn hóa hồ sơ bệnh án điện tử liên viện",
        "tech": "chuẩn trao đổi dữ liệu y tế HL7 FHIR R4",
        "en_term": "Interoperable EHR Platform",
        "metric_name": "tỷ lệ ánh xạ mã chẩn đoán ICD-10",
        "metric_val": "99.4% trên tập 85.000 hồ sơ nội trú",
        "feature_a": "Đồng bộ kết quả xét nghiệm (Lab Sync)",
        "detail_a": "Tự động chuẩn hóa đơn vị đo sinh hóa máu theo danh mục LOINC quốc tế.",
        "feature_b": "Phân quyền truy cập theo vai trò (Clinical RBAC)",
        "detail_b": "Chỉ bác sĩ điều trị trực tiếp mới được xem lịch sử kê đơn trong 90 ngày gần nhất.",
        "source_org": "Ban Tiêu chuẩn Y tế Số 2025",
    },
    {
        "doc_id": "syn_train_06_phu_tai_dien",
        "title": "Mô hình dự báo phụ tải điện lưới phân phối ngắn hạn",
        "tech": "mạng tích chập thời gian kết hợp biến thời tiết",
        "en_term": "Short-Term Load Forecasting",
        "metric_name": "sai số phần trăm tuyệt đối trung bình MAPE",
        "metric_val": "2.15% cho khung dự báo 24 giờ tới",
        "feature_a": "Phát hiện đỉnh phụ tải (Peak Detection)",
        "detail_a": "Cảnh báo nguy cơ quá tải trạm biến áp 110kV trước tối thiểu 6 giờ.",
        "feature_b": "Hiệu chỉnh theo ngày lễ (Calendar Adjustment)",
        "detail_b": "Tách riêng hồ sơ tiêu thụ điện ngày thường, cuối tuần và kỳ nghỉ lễ kéo dài.",
        "source_org": "Trung tâm Điều độ Hệ thống Điện Miền Nam",
    },
    {
        "doc_id": "syn_train_07_kho_duoc_pham",
        "title": "Ứng dụng kiểm kê kho dược phẩm theo nguyên tắc FEFO",
        "tech": "đầu đọc mã vạch GS1-128 và cơ sở dữ liệu quan hệ",
        "en_term": "FEFO Inventory Control",
        "metric_name": "tỷ lệ giảm hao hụt thuốc hết hạn",
        "metric_val": "giảm 68% giá trị hủy bỏ hàng quý",
        "feature_a": "Cảnh báo cận date tự động (Expiry Watch)",
        "detail_a": "Đánh dấu ưu tiên xuất kho đối với các lô thuốc còn hạn sử dụng dưới 180 ngày.",
        "feature_b": "Đối soát tồn kho tức thời (Cycle Count)",
        "detail_b": "Hoàn tất kiểm kê 2.400 mã sản phẩm trong 35 phút với hai nhân viên kho.",
        "source_org": "Sổ tay Vận hành Kho Dược Bệnh viện",
    },
    {
        "doc_id": "syn_train_08_ban_le_pos",
        "title": "Kiến trúc hệ thống bán lẻ đa kênh và đồng bộ tồn kho",
        "tech": "hàng đợi sự kiện Kafka và bộ nhớ đệm Redis",
        "en_term": "Omnichannel Retail Sync",
        "metric_name": "độ trễ đồng bộ tồn kho giữa 45 cửa hàng",
        "metric_val": "dưới 1.2 giây cho mỗi giao dịch thanh toán",
        "feature_a": "Bán hàng ngoại tuyến (Offline POS)",
        "detail_a": "Lưu tạm hóa đơn vào SQLite nội bộ và tự động đối chiếu khi khôi phục kết nối mạng.",
        "feature_b": "Định tuyến đơn giao hàng (Order Routing)",
        "detail_b": "Chọn cửa hàng gần khách nhất có đủ tồn kho nhằm giảm 22% phí vận chuyển nội thành.",
        "source_org": "Báo cáo Kiến trúc Hệ thống Bán lẻ",
    },
    {
        "doc_id": "syn_train_09_chat_luong_khong_khi",
        "title": "Trạm quan trắc chỉ số bụi mịn và chất lượng không khí đô thị",
        "tech": "cảm biến quang học laser PMS7003 hiệu chuẩn chéo",
        "en_term": "Urban Air Quality Monitoring",
        "metric_name": "hệ số tương quan R2 với trạm chuẩn",
        "metric_val": "đạt 0.94 đối với nồng độ bụi mịn PM2.5",
        "feature_a": "Bù độ ẩm tương đối (Humidity Compensation)",
        "detail_a": "Áp dụng mô hình hồi quy đa thức khi độ ẩm không khí vượt mức 75%.",
        "feature_b": "Bản đồ nhiệt ô nhiễm (AQI Heatmap)",
        "detail_b": "Nội suy không gian theo lưới 500 mét và cập nhật bản đồ mỗi 15 phút.",
        "source_org": "Báo cáo Quan trắc Môi trường Đô thị",
    },
    {
        "doc_id": "syn_train_10_kiem_thu_cicd",
        "title": "Quy trình kiểm thử tự động và triển khai liên tục CI/CD",
        "tech": "container Docker và đường ống kiểm thử song song",
        "en_term": "Continuous Integration Pipeline",
        "metric_name": "thời gian chạy toàn bộ bộ kiểm thử hồi quy",
        "metric_val": "rút ngắn từ 48 phút xuống còn 7.5 phút",
        "feature_a": "Quét lỗ hổng phụ thuộc (Dependency Scan)",
        "detail_a": "Tự động chặn bản dựng nếu phát hiện lỗ hổng mức nghiêm trọng CVSS từ 8.0 trở lên.",
        "feature_b": "Triển khai từng phần (Canary Rollout)",
        "detail_b": "Chuyển trước 5% lưu lượng thực tế trong 20 phút và tự hoàn tác nếu tỷ lệ lỗi vượt 0.5%.",
        "source_org": "Chuẩn Kỹ nghệ Phần mềm Nội bộ",
    },
    {
        "doc_id": "syn_train_11_toi_uu_sql",
        "title": "Hướng dẫn tối ưu hóa truy vấn và chỉ mục PostgreSQL",
        "tech": "chỉ mục B-Tree tổng hợp và phân vùng bảng theo thời gian",
        "en_term": "SQL Query Optimization",
        "metric_name": "mức cải thiện tốc độ truy vấn báo cáo tháng",
        "metric_val": "tăng tốc 19 lần từ 11.4 giây xuống 0.6 giây",
        "feature_a": "Phân vùng theo tháng (Range Partitioning)",
        "detail_a": "Tách bảng giao dịch 80 triệu dòng thành các phân vùng 30 ngày giúp tỉa quét hiệu quả.",
        "feature_b": "Chỉ mục phủ (Covering Index)",
        "detail_b": "Bổ sung mệnh đề INCLUDE cho phép thực thi Index-Only Scan không cần đọc heap.",
        "source_org": "Tài liệu Quản trị Cơ sở Dữ liệu",
    },
    {
        "doc_id": "syn_train_12_thanh_toan_qr",
        "title": "Hệ thống đối soát giao dịch thanh toán mã QR nội địa",
        "tech": "chuẩn VietQR EMVCo và máy trạng thái giao dịch",
        "en_term": "QR Payment Reconciliation",
        "metric_name": "tỷ lệ đối soát khớp tự động cuối ngày",
        "metric_val": "99.97% trên 1.2 triệu giao dịch mỗi ngày",
        "feature_a": "Chống ghi nhận trùng lặp (Idempotency Key)",
        "detail_a": "Mỗi mã giao dịch duy nhất được khóa trong 24 giờ nhằm ngăn trừ tiền hai lần.",
        "feature_b": "Hoàn tiền tự động (Auto Refund)",
        "detail_b": "Xử lý hoàn trả các giao dịch treo quá 180 giây trong khung đối soát T+1.",
        "source_org": "Quy chuẩn Kết nối Thanh toán Điện tử",
    },
    {
        "doc_id": "syn_train_13_phan_loai_rac",
        "title": "Hệ thống thị giác máy tính phân loại rác thải tái chế",
        "tech": "mô hình mạng nơ-ron nhẹ MobileNetV3 chạy trên biên",
        "en_term": "Edge Waste Classification",
        "metric_name": "độ chính xác phân loại 6 nhóm vật liệu",
        "metric_val": "93.8% ở tốc độ 32 khung hình mỗi giây",
        "feature_a": "Tách chai nhựa PET (PET Sorting)",
        "detail_a": "Điều khiển van khí nén thổi tách chai nhựa trong suốt với độ trễ phản hồi 28 ms.",
        "feature_b": "Thống kê khối lượng tái chế (Yield Analytics)",
        "detail_b": "Tổng hợp báo cáo tỷ lệ thu hồi nhựa, giấy carton và lon nhôm theo từng ca vận hành.",
        "source_org": "Phòng Thí nghiệm Thị giác Máy tính",
    },
    {
        "doc_id": "syn_train_14_hoc_tu_vung",
        "title": "Ứng dụng học từ vựng ngoại ngữ theo lặp lại ngắt quãng",
        "tech": "thuật toán lập lịch FSRS phiên bản 4.5",
        "en_term": "Spaced Repetition Learning",
        "metric_name": "tỷ lệ ghi nhớ từ vựng sau 60 ngày",
        "metric_val": "tăng từ 61% lên 87% so với ôn tập ngẫu nhiên",
        "feature_a": "Ước lượng độ ổn định trí nhớ (Memory Stability)",
        "detail_a": "Cập nhật khoảng cách ôn tập tiếp theo dựa trên 4 mức đánh giá độ khó của người học.",
        "feature_b": "Ôn tập ngoại tuyến (Offline Flashcards)",
        "detail_b": "Đồng bộ hai chiều lịch sử ôn tập theo cơ chế giải quyết xung đột theo dấu thời gian.",
        "source_org": "Nhóm Nghiên cứu Công nghệ Giáo dục",
    },
    {
        "doc_id": "syn_train_15_cham_cong_khuon_mat",
        "title": "Thiết bị chấm công nhận diện khuôn mặt chống giả mạo",
        "tech": "cảm biến hồng ngoại NIR và mô hình ArcFace lượng tử hóa INT8",
        "en_term": "Anti-Spoofing Face Attendance",
        "metric_name": "tỷ lệ chấp nhận sai FAR",
        "metric_val": "dưới 0.001% với thời gian nhận diện 190 mili-giây",
        "feature_a": "Phát hiện ảnh chụp giả mạo (Liveness Detection)",
        "detail_a": "Phân tích bản đồ độ sâu hồng ngoại nhằm từ chối 99.6% nỗ lực giả mạo bằng màn hình điện thoại.",
        "feature_b": "Lưu trữ đặc trưng ẩn danh (Privacy Template)",
        "detail_b": "Chỉ lưu vector đặc trưng 512 chiều đã mã hóa AES-128 thay vì ảnh chân dung thô.",
        "source_org": "Hồ sơ Thiết kế Thiết bị Nhúng",
    },
    {
        "doc_id": "syn_train_16_dat_ve_tau",
        "title": "Nền tảng đặt vé tàu hỏa trực tuyến chịu tải cao",
        "tech": "khóa phân tán Redis và cơ sở dữ liệu phân mảnh theo tuyến",
        "en_term": "High-Concurrency Ticket Booking",
        "metric_name": "số lượt giữ chỗ đồng thời giờ cao điểm",
        "metric_val": "12.500 người dùng đồng thời không xảy ra bán trùng ghế",
        "feature_a": "Giữ chỗ tạm thời (Seat Hold Timer)",
        "detail_a": "Khóa mềm mã ghế trong vòng 10 phút và tự động giải phóng nếu chưa thanh toán.",
        "feature_b": "Phát hành vé điện tử (E-Ticket Issuance)",
        "detail_b": "Sinh mã QR có chữ ký số Ed25519 hỗ trợ soát vé ngoại tuyến trên tàu.",
        "source_org": "Tài liệu Thiết kế Hệ thống Giao thông",
    },
    {
        "doc_id": "syn_train_17_nhan_dang_chu_viet",
        "title": "Bộ nhận dạng chữ viết tay tiếng Việt cho biểu mẫu hành chính",
        "tech": "kiến trúc CRNN kết hợp hàm mất mát CTC",
        "en_term": "Vietnamese Handwriting OCR",
        "metric_name": "tỷ lệ lỗi ký tự CER trên tập kiểm thử",
        "metric_val": "4.3% đối với trường họ tên và địa chỉ viết tay",
        "feature_a": "Khử nghiêng và làm sạch nền (Deskew Preprocessing)",
        "detail_a": "Hiệu chỉnh góc xoay ảnh quét tối đa 15 độ trước khi cắt dòng văn bản.",
        "feature_b": "Hậu xử lý từ điển hành chính (Lexicon Decoding)",
        "detail_b": "Kết hợp danh mục xã phường giúp giảm 1.8% tỷ lệ nhầm lẫn dấu thanh tiếng Việt.",
        "source_org": "Phòng Nghiên cứu Nhận dạng Tài liệu",
    },
    {
        "doc_id": "syn_train_18_microservices_mesh",
        "title": "Kiến trúc vi dịch vụ với lưới dịch vụ và truy vết phân tán",
        "tech": "Envoy Proxy chuẩn mTLS và OpenTelemetry",
        "en_term": "Service Mesh Observability",
        "metric_name": "chi phí độ trễ bổ sung của lớp proxy",
        "metric_val": "trung bình 2.4 mili-giây mỗi bước nhảy nội bộ",
        "feature_a": "Ngắt mạch tự động (Circuit Breaker)",
        "detail_a": "Tạm cô lập dịch vụ đích trong 30 giây nếu tỷ lệ phản hồi lỗi 5xx vượt quá 15%.",
        "feature_b": "Truy vết đầu cuối (Distributed Tracing)",
        "detail_b": "Gắn mã định danh trace-id xuyên suốt 14 vi dịch vụ để phát hiện điểm nghẽn cổ chai.",
        "source_org": "Cẩm nang Kiến trúc Hạ tầng Đám mây",
    },
    {
        "doc_id": "syn_train_19_ui_di_dong",
        "title": "Hệ thống thiết kế giao diện di động đa nền tảng chuẩn WCAG",
        "tech": "bộ biến thiết kế Design Tokens và Flutter Engine",
        "en_term": "Cross-Platform Design System",
        "metric_name": "tỷ lệ tương phản màu chữ tối thiểu",
        "metric_val": "đạt chuẩn WCAG AA từ 4.5:1 trên toàn bộ 64 thành phần giao diện",
        "feature_a": "Hỗ trợ cỡ chữ động (Dynamic Typography)",
        "detail_a": "Tự động co giãn bố cục không tràn khung khi người dùng tăng cỡ chữ hệ thống lên 200%.",
        "feature_b": "Chế độ nền tối thích ứng (Adaptive Dark Mode)",
        "detail_b": "Chuyển đổi bảng màu ngữ nghĩa tức thời mà không cần khởi động lại màn hình hiện tại.",
        "source_org": "Hướng dẫn Thiết kế Trải nghiệm Người dùng",
    },
    {
        "doc_id": "syn_train_20_phan_tich_gian_lan",
        "title": "Động cơ chấm điểm phát hiện gian lận thẻ thanh toán thời gian thực",
        "tech": "cây tăng cường độ dốc LightGBM và kho đặc trưng trực tuyến",
        "en_term": "Real-Time Fraud Scoring",
        "metric_name": "tỷ lệ phát hiện gian lận tại mức báo động giả 1%",
        "metric_val": "đạt Recall 89.2% với thời gian suy luận 11 mili-giây",
        "feature_a": "Đặc trưng vận tốc giao dịch (Velocity Features)",
        "detail_a": "Tính tổng giá trị và số lần quẹt thẻ trong các cửa sổ 5 phút, 1 giờ và 24 giờ.",
        "feature_b": "Quy tắc xác thực nâng cao (Step-Up Challenge)",
        "detail_b": "Yêu cầu xác thực sinh trắc học bổ sung khi điểm rủi ro nằm trong khoảng 0.65 đến 0.85.",
        "source_org": "Trung tâm Quản trị Rủi ro Thanh toán",
    },
]

_SYNTHETIC_VAL_DOMAINS: List[Dict[str, Any]] = [
    {
        "doc_id": "syn_val_01_giao_thong_do_thi",
        "title": "Hệ thống giám sát lưu lượng và điều khiển đèn giao thông thông minh",
        "tech": "camera biên nhận diện phương tiện và bộ điều khiển chu kỳ thích ứng",
        "en_term": "Adaptive Traffic Control",
        "metric_name": "thời gian chờ trung bình tại nút giao giờ cao điểm",
        "metric_val": "giảm 27.5% từ 84 giây xuống 61 giây mỗi lượt qua ngã tư",
        "feature_a": "Ước lượng độ dài hàng chờ (Queue Estimation)",
        "detail_a": "Đếm số lượng ô tô và xe máy theo từng làn đường với chu kỳ cập nhật 2 giây.",
        "feature_b": "Làn sóng xanh ưu tiên (Green Wave Priority)",
        "detail_b": "Tự động kéo dài pha đèn xanh thêm tối đa 25 giây khi phát hiện xe cứu thương tiếp cận.",
        "source_org": "Sở Giao thông Đô thị — Báo cáo Thí điểm",
    },
    {
        "doc_id": "syn_val_02_dang_ky_tin_chi",
        "title": "Cổng đăng ký học phần và xếp lịch tín chỉ đại học",
        "tech": "bộ giải ràng buộc thời khóa biểu và hàng đợi phân lượt theo khóa",
        "en_term": "Academic Credit Registration",
        "metric_name": "tỷ lệ sinh viên đăng ký thành công ngay đợt đầu",
        "metric_val": "96.4% trên quy mô 18.000 sinh viên chính quy",
        "feature_a": "Kiểm tra điều kiện tiên quyết (Prerequisite Check)",
        "detail_a": "Tự động đối chiếu bảng điểm tích lũy để chặn đăng ký môn chưa đạt học phần trước đó.",
        "feature_b": "Phát hiện trùng lịch thi (Schedule Conflict Guard)",
        "detail_b": "Cảnh báo tức thì khi hai lớp học phần có ca học hoặc ngày thi cuối kỳ chồng chéo.",
        "source_org": "Phòng Đào tạo Đại học — Quy chế Học vụ",
    },
    {
        "doc_id": "syn_val_03_luyen_tap_the_thao",
        "title": "Ứng dụng phân tích nhịp tim và tải luyện tập chạy bộ đường dài",
        "tech": "cảm biến quang học PPG và bộ lọc Kalman khử nhiễu chuyển động",
        "en_term": "Endurance Training Analytics",
        "metric_name": "độ chính xác đo nhịp tim khi chạy tốc độ cao",
        "metric_val": "sai số trung bình 2.8 nhịp mỗi phút so với dây đeo ngực ECG",
        "feature_a": "Phân vùng cường độ tim (Heart Rate Zones)",
        "detail_a": "Chia quá trình tập thành 5 vùng nhịp tim từ phục hồi nhẹ dưới 60% đến tối đa trên 90%.",
        "feature_b": "Khuyến nghị thời gian phục hồi (Recovery Estimator)",
        "detail_b": "Tính số giờ nghỉ khuyến nghị dựa trên biến thiên nhịp tim HRV và tổng quãng đường tuần.",
        "source_org": "Viện Khoa học Thể thao Ứng dụng",
    },
    {
        "doc_id": "syn_val_04_dau_gia_nong_san",
        "title": "Sàn giao dịch đấu giá trực tuyến nông sản đạt chuẩn VietGAP",
        "tech": "kênh WebSocket thời gian thực và ký quỹ bảo đảm điện tử",
        "en_term": "Agri-Product Online Auction",
        "metric_name": "thời gian chốt giá bình quân mỗi lô cà phê đặc sản",
        "metric_val": "14 phút với mức giá bán cao hơn 16.2% so với thương lái truyền thống",
        "feature_a": "Gia hạn chống đặt phút chót (Anti-Sniping Extension)",
        "detail_a": "Tự động cộng thêm 90 giây nếu có lượt trả giá hợp lệ trong 30 giây cuối cùng.",
        "feature_b": "Chứng thư kiểm định chất lượng (Quality Certificate)",
        "detail_b": "Đính kèm báo cáo độ ẩm hạt, tỷ lệ lỗi và mã vùng trồng trước khi mở phiên đấu giá.",
        "source_org": "Hiệp hội Nông sản Bền vững",
    },
    {
        "doc_id": "syn_val_05_canh_bao_chay_rung",
        "title": "Hệ thống cảnh báo sớm nguy cơ cháy rừng từ ảnh vệ tinh và cảm biến",
        "tech": "ảnh hồng ngoại nhiệt Sentinel-2 và mạng cảm biến khí CO",
        "en_term": "Wildfire Early Warning",
        "metric_name": "thời gian phát hiện điểm cháy kể từ khi bùng phát",
        "metric_val": "trung bình 9 phút trên diện tích giám sát 42.000 héc-ta",
        "feature_a": "Chỉ số khô hạn thực bì (Fuel Moisture Index)",
        "detail_a": "Tổng hợp độ ẩm đất, tốc độ gió và số ngày không mưa để phân 5 cấp nguy cơ cháy.",
        "feature_b": "Định vị tọa độ điểm nhiệt (Hotspot Triangulation)",
        "detail_b": "Xuất tọa độ GPS chính xác trong bán kính 80 mét gửi về đội kiểm lâm địa bàn.",
        "source_org": "Cục Kiểm lâm và Phòng cháy Rừng",
    },
    {
        "doc_id": "syn_val_06_bao_tri_nha_may",
        "title": "Nền tảng bảo trì dự đoán cho động cơ quay trong nhà máy sản xuất",
        "tech": "cảm biến gia tốc rung 3 trục tần số 10 kHz và phân tích phổ FFT",
        "en_term": "Predictive Maintenance Platform",
        "metric_name": "tỷ lệ giảm thời gian dừng máy ngoài kế hoạch",
        "metric_val": "giảm 44% số giờ ngừng dây chuyền trong 12 tháng vận hành",
        "feature_a": "Chẩn đoán hỏng vòng bi (Bearing Fault Diagnosis)",
        "detail_a": "Phát hiện sớm vết nứt vi mô qua biên độ tần số đặc trưng BPFO trước khi kẹt trục 3 tuần.",
        "feature_b": "Lập lệnh bảo dưỡng tự động (Work Order Dispatch)",
        "detail_b": "Tự động tạo phiếu thay thế linh kiện và kiểm tra tồn kho vật tư dự phòng.",
        "source_org": "Ban Kỹ thuật Vận hành Nhà máy Công nghiệp",
    },
]


def _build_synthetic_doc(
    spec: Dict[str, Any],
    split: str,
    rng: random.Random,
) -> Tuple[List[StructureSample], List[Tuple[str, str]], List[PairSample]]:
    """
    Generate realistic structured lines (Head 2) and multi-style QA/hard-neg pairs (Head 3)
    for one self-contained synthetic document.
    """
    doc_id = spec["doc_id"]
    title = spec["title"]
    tech = spec["tech"]
    en_term = spec["en_term"]
    metric_name = spec["metric_name"]
    metric_val = spec["metric_val"]
    feat_a = spec["feature_a"]
    det_a = spec["detail_a"]
    feat_b = spec["feature_b"]
    det_b = spec["detail_b"]
    src_org = spec["source_org"]

    # Extract Vietnamese & parenthetical English names from feature_a / feature_b
    m_a = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_a)
    fa_vi, fa_en = (m_a.group(1).strip(), m_a.group(2).strip()) if m_a else (feat_a, en_term)
    m_b = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_b)
    fb_vi, fb_en = (m_b.group(1).strip(), m_b.group(2).strip()) if m_b else (feat_b, en_term)

    # Occasionally drop layout cues (plain-text simulation) so Head 2 learns surface + semantic cues
    plain_mode = rng.random() < 0.25

    def _mk_struct(text: str, lbl: str, fsr: float, bold: bool, ppr: float) -> StructureSample:
        t = _nfc(text)
        eff_fsr = 1.0 if plain_mode else max(0.75, fsr + rng.uniform(-0.08, 0.08))
        eff_bold = False if plain_mode else bold
        feats = extract_layout_features(t, font_size_ratio=eff_fsr, is_bold=eff_bold, page_pos_ratio=ppr)
        return StructureSample(
            text=t,
            label=lbl,
            label_id=STRUCTURE_LABEL_TO_ID[lbl],
            layout_features=feats,
            doc_id=doc_id,
            split=split,
            source_kind="synthetic",
        )

    sec1 = f"1.1. Tổng quan về {title.lower()}"
    sec2 = f"2.1. Kiến trúc triển khai ({en_term})"
    sec3 = f"2.2. Các chức năng trọng tâm của {title.lower()}"
    sec4 = f"3.1. Kết quả đo đạc {metric_name}"
    # Unnumbered section headings (common in Vietnamese slides & technical reports)
    sec5 = f"ƯU ĐIỂM VÀ HẠN CHẾ ({en_term.upper()})"
    sec6 = f"QUY TRÌNH VẬN HÀNH {title.upper()}"
    sub1 = f"2.2.1. {feat_a}"
    sub2 = f"2.2.2. {feat_b}"
    sub3 = f"3.1.1. Đánh giá chi tiết {metric_name}"
    sub4 = f"a) Phân tích sai số và độ ổn định ({en_term})"

    body1 = f"{title} được thiết kế dựa trên {tech} nhằm nâng cao độ tin cậy vận hành thực tế."
    body2 = f"Kết quả kiểm thử ghi nhận {metric_name} của {title.lower()} đạt {metric_val}."
    body3 = f"Chức năng {feat_a}: {det_a}"
    body4 = f"Chức năng {feat_b}: {det_b}"
    # Hard-negative BODY lines starting with chapter/section-like Vietnamese words!
    body5 = f"Chương trình thử nghiệm {title.lower()} diễn ra liên tục trong 90 ngày tại môi trường thực tế."
    body6 = f"Phần mềm giám sát của {title.lower()} thu thập nhật ký hoạt động giúp kỹ sư đánh giá hiệu năng."
    body7 = f"100% dữ liệu trao đổi trong {title.lower()} đều được kiểm tra tính toàn vẹn trước khi lưu trữ."
    body8 = f"Mục tiêu dài hạn của nhóm phát triển {title.lower()} là mở rộng quy mô vận hành thực tế."

    bul1 = f"- {feat_a}: {det_a}"
    bul2 = f"• {feat_b}: {det_b}"
    bul3 = f"- Công nghệ lõi ({en_term}): Áp dụng {tech} cho toàn bộ luồng xử lý chính."
    bul4 = f"• Chỉ số nổi bật ({metric_name}): Đạt {metric_val}."
    bul5 = f"- Khả năng mở rộng của {title.lower()}: Hỗ trợ bổ sung nút xử lý mới không gián đoạn dịch vụ."

    toc1 = f"CHƯƠNG 1: GIỚI THIỆU {title.upper()} .......... 5"
    toc2 = f"2.1. Kiến trúc triển khai ({en_term})14"
    toc3 = f"2.2.1. {feat_a} ........... 21"
    fn1 = f"Hình 2.1: Sơ đồ kiến trúc tổng thể {title.lower()}"
    fn2 = f"Bảng 3.1: Thống kê {metric_name} qua các kịch bản thử nghiệm"
    fn3 = f"[1] Nguồn: {src_org}."
    fn4 = f"Trang {rng.randint(4, 48)} — {title}"

    struct_samples = [
        _mk_struct(f"CHƯƠNG 1: TỔNG QUAN VỀ {title.upper()}", "CHAPTER", 1.65, True, 0.08),
        _mk_struct(f"CHƯƠNG 2: KIẾN TRÚC VÀ CHỨC NĂNG ({en_term.upper()})", "CHAPTER", 1.60, True, 0.10),
        _mk_struct(f"CHƯƠNG 3: ĐÁNH GIÁ HIỆU NĂNG {title.upper()}", "CHAPTER", 1.58, True, 0.12),
        _mk_struct(sec1, "SECTION", 1.32, True, 0.18),
        _mk_struct(sec2, "SECTION", 1.30, True, 0.22),
        _mk_struct(sec3, "SECTION", 1.28, True, 0.30),
        _mk_struct(sec4, "SECTION", 1.30, True, 0.25),
        _mk_struct(sec5, "SECTION", 1.35, False, 0.20),
        _mk_struct(sec6, "SECTION", 1.40, True, 0.16),
        _mk_struct(sub1, "SUBSECTION", 1.15, True, 0.38),
        _mk_struct(sub2, "SUBSECTION", 1.15, True, 0.45),
        _mk_struct(sub3, "SUBSECTION", 1.12, True, 0.50),
        _mk_struct(sub4, "SUBSECTION", 1.08, True, 0.56),
        _mk_struct(bul1, "BULLET_ITEM", 1.0, False, 0.42),
        _mk_struct(bul2, "BULLET_ITEM", 1.0, False, 0.48),
        _mk_struct(bul3, "BULLET_ITEM", 1.0, False, 0.52),
        _mk_struct(bul4, "BULLET_ITEM", 1.0, False, 0.60),
        _mk_struct(bul5, "BULLET_ITEM", 1.0, False, 0.66),
        _mk_struct(body1, "BODY", 1.0, False, 0.35),
        _mk_struct(body2, "BODY", 1.0, False, 0.58),
        _mk_struct(body3, "BODY", 1.0, False, 0.44),
        _mk_struct(body4, "BODY", 1.0, False, 0.50),
        _mk_struct(body5, "BODY", 1.0, False, 0.64),
        _mk_struct(body6, "BODY", 1.0, False, 0.70),
        _mk_struct(body7, "BODY", 1.0, False, 0.74),
        _mk_struct(body8, "BODY", 1.0, False, 0.80),
        _mk_struct(toc1, "TOC_FOOTNOTE", 1.0, False, 0.20),
        _mk_struct(toc2, "TOC_FOOTNOTE", 1.0, False, 0.28),
        _mk_struct(toc3, "TOC_FOOTNOTE", 0.95, False, 0.34),
        _mk_struct(fn1, "TOC_FOOTNOTE", 0.92, False, 0.78),
        _mk_struct(fn2, "TOC_FOOTNOTE", 0.92, False, 0.82),
        _mk_struct(fn3, "TOC_FOOTNOTE", 0.82, False, 0.91),
        _mk_struct(fn4, "TOC_FOOTNOTE", 0.85, False, 0.96),
    ]

    blocks = [
        (sec1, body1),
        (sec2, bul3),
        (sub1, body3),
        (sub2, body4),
        (sub3, body2),
        (sec4, bul4),
        (sec1, body5),
        (sec3, bul1),
        (sec3, bul2),
    ]

    def _mk_pair(q: str, c: str, rel: int, ans: int, ptype: str) -> PairSample:
        qn, cn = _nfc(q), _nfc(c)
        return PairSample(
            query=qn,
            candidate=cn,
            rel_label=rel,
            ans_label=ans,
            lex_features=extract_pair_lexical_features(qn, cn),
            doc_id=doc_id,
            split=split,
            pair_type=ptype,
        )

    pairs: List[PairSample] = [
        # Positives: exact section, short concept, bilingual/parenthetical, bullet label, numeric fact
        _mk_pair(f"{title} sử dụng công nghệ gì?", body1, 1, 1, "pos_fact"),
        _mk_pair(en_term, f"{sec2}. {body1}", 1, 1, "pos_bilingual"),
        _mk_pair(f"{metric_name} của {title.lower()} đạt bao nhiêu?", body2, 1, 1, "pos_numeric"),
        _mk_pair(fa_vi, bul1, 1, 1, "pos_short_concept"),
        _mk_pair(fa_en, body3, 1, 1, "pos_parenthetical"),
        _mk_pair(f"Chức năng {fb_vi} hoạt động như thế nào?", bul2, 1, 1, "pos_bullet"),
        _mk_pair(fb_en, body4, 1, 1, "pos_parenthetical"),
        _mk_pair(f"2.2.1. {fa_vi}", f"{sub1}. {det_a}", 1, 1, "pos_section_title"),
        _mk_pair(f"Chỉ số {metric_name}", bul4, 1, 1, "pos_bullet_metric"),
        # Low-lexical-overlap bilingual semantic paraphrases (forces neural semantic alignment, not just lex_4!)
        _mk_pair(f"Nền tảng công nghệ lõi cho {en_term} gồm những thành phần nào?", body1, 1, 1, "pos_paraphrase"),
        _mk_pair(f"Kết quả đánh giá hiệu năng của {en_term} đạt mức nào?", body2, 1, 1, "pos_paraphrase"),
        # Partially relevant but NOT answerable (rel=1, ans=0): TOC line / vague intro
        _mk_pair(f"{metric_name} của {title.lower()} đạt bao nhiêu?", toc2, 1, 0, "partial_toc"),
        _mk_pair(f"Chức năng {fa_vi} có thông số giới hạn nào?", toc3, 1, 0, "partial_toc"),
        _mk_pair(f"Chức năng {fb_vi} hoạt động như thế nào?", body8, 1, 0, "partial_vague"),
        # Same-document hard negatives (rel=0, ans=0): cross-feature / cross-metric traps
        _mk_pair(f"Chức năng {fa_vi} hoạt động như thế nào?", body4, 0, 0, "neg_same_doc"),
        _mk_pair(f"Chức năng {fb_vi} hoạt động như thế nào?", body3, 0, 0, "neg_same_doc"),
        _mk_pair(f"{metric_name} của {title.lower()} đạt bao nhiêu?", body5, 0, 0, "neg_same_doc"),
        _mk_pair(fa_en, body2, 0, 0, "neg_same_doc"),
        # Adversarial near-domain unanswerable queries (rel=0, ans=0)
        _mk_pair(f"Tổng chi phí đầu tư ngân sách của {title.lower()} là bao nhiêu tỷ đồng?", body2, 0, 0, "neg_adversarial"),
        _mk_pair(f"Ai là giám đốc điều hành chịu trách nhiệm phê duyệt {title.lower()}?", body1, 0, 0, "neg_adversarial"),
        _mk_pair(f"{title} có hỗ trợ cài đặt trên hệ điều hành Windows XP hay không?", body6, 0, 0, "neg_adversarial"),
        _mk_pair(f"Chứng chỉ bảo mật ISO 27001 của {title.lower()} được cấp vào năm nào?", body7, 0, 0, "neg_adversarial"),
    ]

    return struct_samples, blocks, pairs


def _build_synthetic_sentence_pairs(
    spec: Dict[str, Any],
    split: str,
) -> List[PairSample]:
    """
    Build Vietnamese sentence-level answer-span pairs (`vi_sent_pos_ans` with rel=1,ans=1
    vs `vi_sent_neg_same_para` with rel=1,ans=0) for one doc-disjoint synthetic document.
    All negatives are same-paragraph background sentences mentioning the same system/topic
    without answering the targeted question predicate.
    """
    doc_id = spec["doc_id"]
    title = spec["title"]
    tech = spec["tech"]
    en_term = spec["en_term"]
    metric_name = spec["metric_name"]
    metric_val = spec["metric_val"]
    feat_a = spec["feature_a"]
    det_a = spec["detail_a"]
    feat_b = spec["feature_b"]
    det_b = spec["detail_b"]

    m_a = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_a)
    fa_vi = m_a.group(1).strip() if m_a else feat_a
    m_b = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_b)
    fb_vi = m_b.group(1).strip() if m_b else feat_b

    body1 = f"{title} được thiết kế dựa trên {tech} nhằm nâng cao độ tin cậy vận hành thực tế."
    body2 = f"Kết quả kiểm thử ghi nhận {metric_name} của {title.lower()} đạt {metric_val}."
    body3 = f"Chức năng {feat_a}: {det_a}"
    body4 = f"Chức năng {feat_b}: {det_b}"
    body5 = f"Chương trình thử nghiệm {title.lower()} diễn ra liên tục trong 90 ngày tại môi trường thực tế."
    body6 = f"Phần mềm giám sát của {title.lower()} thu thập nhật ký hoạt động giúp kỹ sư đánh giá hiệu năng."
    body7 = f"100% dữ liệu trao đổi trong {title.lower()} đều được kiểm tra tính toàn vẹn trước khi lưu trữ."
    body8 = f"Mục tiêu dài hạn của nhóm phát triển {title.lower()} là mở rộng quy mô vận hành thực tế."
    intro_a = f"Trong {title.lower()}, mô-đun {fa_vi.lower()} đóng vai trò quan trọng trong kiến trúc tổng thể."
    intro_b = f"Thành phần {fb_vi.lower()} được tích hợp trực tiếp vào quy trình vận hành của {title.lower()}."
    intro_en = f"Tài liệu này trình bày tổng quan phạm vi ứng dụng thực tế của {en_term}."
    tech_en_sent = f"Công nghệ lõi ({en_term}): Áp dụng {tech} cho toàn bộ luồng xử lý chính."

    def _mk(q: str, c: str, rel: int, ans: int, ptype: str) -> PairSample:
        qn, cn = _nfc(q), _nfc(c)
        return PairSample(
            query=qn,
            candidate=cn,
            rel_label=rel,
            ans_label=ans,
            lex_features=extract_pair_lexical_features(qn, cn),
            doc_id=doc_id,
            split=split,
            pair_type=ptype,
            lang="vi",
        )

    groups: List[Tuple[str, List[str], List[str]]] = [
        (
            f"Công nghệ lõi nào được sử dụng để thiết kế {title.lower()}?",
            [body1],
            [body5, body8],
        ),
        (
            f"Giá trị đo đạc của {metric_name} trong {title.lower()} đạt mức nào?",
            [body2],
            [body6, body5],
        ),
        (
            f"Cơ chế và thông số vận hành của tính năng {fa_vi} là gì?",
            [body3, det_a] if (split == "train" and len(det_a) >= 20) else [body3],
            [intro_a, body7],
        ),
        (
            f"Tính năng {fb_vi} trong {title.lower()} thực hiện xử lý cụ thể ra sao?",
            [body4, det_b] if (split == "train" and len(det_b) >= 20) else [body4],
            [intro_b, body8],
        ),
        (
            f"Giải pháp kỹ thuật chính của {en_term} là gì?",
            [tech_en_sent],
            [intro_en, body6],
        ),
        (
            f"Thời gian thử nghiệm thực tế của {title.lower()} kéo dài bao lâu?",
            [body5],
            [body1, body6],
        ),
    ]

    out: List[PairSample] = []
    for q, pos_list, neg_list in groups:
        for ps in pos_list:
            out.append(_mk(q, ps, 1, 1, "vi_sent_pos_ans"))
        for ns in neg_list:
            out.append(_mk(q, ns, 1, 0, "vi_sent_neg_same_para"))
    return out


def _window_around_span(
    text: str,
    char_start: int,
    char_end: int,
    max_chars: int = 480,
) -> Tuple[str, int, int]:
    """Slice a word-boundary window of at most `max_chars` around `[char_start, char_end)`."""
    if len(text) <= max_chars:
        return text, char_start, char_end
    span_len = char_end - char_start
    if span_len >= max_chars:
        return text[char_start:char_end], 0, span_len
    pad_total = max_chars - span_len
    left = max(0, char_start - pad_total // 2)
    right = min(len(text), left + max_chars)
    left = max(0, right - max_chars)
    # Snap left/right inward to whitespace boundaries without clipping the answer span
    if left > 0:
        sp_pos = text.find(" ", left, char_start)
        if sp_pos != -1 and sp_pos + 1 <= char_start:
            left = sp_pos + 1
    if right < len(text):
        sp_pos = text.rfind(" ", char_end, right)
        if sp_pos != -1 and sp_pos >= char_end:
            right = sp_pos
    sub = text[left:right]
    return sub, char_start - left, char_end - left


def _make_span_sample(
    query: str,
    context: str,
    answer: str,
    doc_id: str,
    split: str,
    lang: str,
    *,
    excl: Optional[Dict[str, Any]] = None,
    max_chars: int = 480,
) -> Optional[SpanSample]:
    """Build a validated verbatim `SpanSample` with exact `(char_start, char_end)` and zero benchmark overlap."""
    q = _nfc(query)
    ctx = _nfc(context)
    ans = _nfc(answer).strip()
    if len(q) < 6 or len(ctx) < 12 or len(ans) < 1 or len(ans) > 140:
        return None
    if excl is not None:
        if _norm_key(q) in excl["questions"]:
            return None
        pref, h = _passage_fingerprint(ctx)
        if pref and (pref in excl["passage_prefixes"] or h in excl["passage_hashes"]):
            return None

    m = re.search(re.escape(ans), ctx, flags=re.IGNORECASE)
    if not m:
        return None
    cs, ce = m.start(), m.end()
    ctx_w, cs_w, ce_w = _window_around_span(ctx, cs, ce, max_chars=max_chars)
    if excl is not None and ctx_w != ctx:
        pref_w, h_w = _passage_fingerprint(ctx_w)
        if pref_w and (pref_w in excl["passage_prefixes"] or h_w in excl["passage_hashes"]):
            return None
    verbatim = ctx_w[cs_w:ce_w]
    if not verbatim.strip() or len(ctx_w) > 500:
        return None
    return SpanSample(
        query=q,
        context=ctx_w,
        answer_text=verbatim,
        char_start=int(cs_w),
        char_end=int(ce_w),
        doc_id=doc_id,
        split=split,
        lang=lang,
    )


def _build_synthetic_span_samples(
    spec: Dict[str, Any],
    split: str,
    rng: random.Random,
    *,
    excl: Dict[str, Any],
) -> List[SpanSample]:
    """Build Vietnamese factual sub-span extraction samples from one doc-disjoint synthetic doc."""
    doc_id = spec["doc_id"]
    title = spec["title"]
    tech = spec["tech"]
    en_term = spec["en_term"]
    metric_name = spec["metric_name"]
    metric_val = spec["metric_val"]
    feat_a = spec["feature_a"]
    det_a = spec["detail_a"]
    feat_b = spec["feature_b"]
    det_b = spec["detail_b"]

    m_a = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_a)
    fa_vi = m_a.group(1).strip() if m_a else feat_a
    fa_en = m_a.group(2).strip() if m_a else ""
    m_b = re.match(r"^(.*?)\s*\(([^)]+)\)$", feat_b)
    fb_vi = m_b.group(1).strip() if m_b else feat_b
    fb_en = m_b.group(2).strip() if m_b else ""

    s1 = f"{title} được thiết kế dựa trên {tech} nhằm nâng cao độ tin cậy vận hành thực tế."
    s2 = f"Kết quả kiểm thử ghi nhận {metric_name} của {title.lower()} đạt {metric_val}."
    s3 = f"Chức năng {feat_a}: {det_a}"
    s4 = f"Chức năng {feat_b}: {det_b}"
    s5 = f"Chương trình thử nghiệm {title.lower()} diễn ra liên tục trong 90 ngày tại môi trường thực tế."
    s6 = f"100% dữ liệu trao đổi trong {title.lower()} đều được kiểm tra tính toàn vẹn trước khi lưu trữ."
    s7 = f"Thuật ngữ tiếng Anh tương ứng của {title.lower()} là {en_term}, sử dụng nền tảng {tech}."

    # Mix single-sentence and 2-sentence contexts so Head 5 generalizes to both lengths
    specs_qa: List[Tuple[str, str, str]] = [
        (
            f"{metric_name.capitalize()} của {title.lower()} đạt giá trị bao nhiêu?",
            s2 if rng.random() < 0.5 else f"{s1} {s2}",
            metric_val,
        ),
        (
            f"{title} được thiết kế dựa trên công nghệ lõi nào?",
            s1 if rng.random() < 0.5 else f"{s5} {s1}",
            tech,
        ),
        (
            f"Thuật ngữ tiếng Anh của {title.lower()} là gì?",
            s7 if rng.random() < 0.5 else f"{s2} {s7}",
            en_term,
        ),
        (
            f"Chương trình thử nghiệm thực tế của {title.lower()} diễn ra trong bao lâu?",
            s5 if rng.random() < 0.5 else f"{s1} {s5}",
            "90 ngày",
        ),
        (
            f"Tỷ lệ dữ liệu trao đổi trong {title.lower()} được kiểm tra tính toàn vẹn là bao nhiêu?",
            s6 if rng.random() < 0.5 else f"{s5} {s6}",
            "100%",
        ),
        (
            f"Chức năng {fa_vi} trong {title.lower()} thực hiện nhiệm vụ gì?",
            s3,
            det_a.rstrip("."),
        ),
        (
            f"Chức năng {fb_vi} của {title.lower()} hoạt động như thế nào?",
            s4,
            det_b.rstrip("."),
        ),
    ]
    if fa_en:
        specs_qa.append(
            (
                f"Tên tiếng Anh của tính năng {fa_vi} là gì?",
                s3,
                fa_en,
            )
        )
    if fb_en:
        specs_qa.append(
            (
                f"Tên tiếng Anh của tính năng {fb_vi} là gì?",
                s4,
                fb_en,
            )
        )

    out: List[SpanSample] = []
    for q, ctx, ans in specs_qa:
        item = _make_span_sample(q, ctx, ans, doc_id, split, "vi", excl=excl)
        if item is not None:
            out.append(item)
    return out


_VI_MEASUREMENT_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?\s*(?:%|Mbps|Gbps|Kbps|MB|GB|TB|ms|s|Hz|kHz|MHz|GHz|mmHg|mg|km|m|kg|triệu|tỷ|nghìn|ngàn|ngày|tháng|năm|giờ|phút|giây|chiều|lớp|tầng|mẫu|tài liệu|câu hỏi|token|tokens|params|M|K))\b",
    re.IGNORECASE,
)
_VI_YEAR_RE = re.compile(r"\b((?:năm|quý\s+[1-4]/|tháng\s+\d{1,2}/)?(?:19|20)\d{2})\b", re.IGNORECASE)


def _extract_vi_real_doc_span_samples(
    doc_id: str,
    split: str,
    blocks: List[Tuple[str, str]],
    *,
    excl: Dict[str, Any],
    rng: random.Random,
    max_samples: int = 45,
) -> List[SpanSample]:
    """Extract verbatim Vietnamese factual sub-span samples from real workspace documents."""
    if not blocks:
        return []

    out: List[SpanSample] = []
    seen_q: Set[str] = set()
    block_order = list(range(len(blocks)))
    rng.shuffle(block_order)

    for bidx in block_order:
        if len(out) >= max_samples:
            break
        sec, blk = blocks[bidx]
        sec_clean = re.sub(
            r"^(?:CHƯƠNG|PHẦN|CHAPTER|MỤC)?\s*[\d.IVX]+\s*[:.-]?\s*",
            "",
            _nfc(sec),
            flags=re.IGNORECASE,
        ).strip()
        blk_c = _nfc(blk)
        if len(blk_c) < 25:
            continue

        sents = [s.strip() for s in _SENT_SPLIT_RE.split(blk_c) if 20 <= len(s.strip()) <= 420]
        if not sents:
            continue

        for si, sent in enumerate(sents):
            if len(out) >= max_samples:
                break
            # Context: single sentence or 2-sentence window <= 480 chars
            ctx = sent
            if si + 1 < len(sents) and len(sent) + 1 + len(sents[si + 1]) <= 460 and rng.random() < 0.45:
                ctx = f"{sent} {sents[si + 1]}"
            elif si > 0 and len(sents[si - 1]) + 1 + len(sent) <= 460 and rng.random() < 0.45:
                ctx = f"{sents[si - 1]} {sent}"

            # 1. Numeric / unit / percentage measurement span
            mm = _VI_MEASUREMENT_RE.search(sent)
            if mm and 3 <= len(sec_clean) <= 65:
                ans = mm.group(1).strip()
                q = f"Giá trị định lượng cụ thể được ghi nhận trong {sec_clean} là bao nhiêu?"
                qk = _norm_key(q)
                if qk not in seen_q:
                    sp_item = _make_span_sample(q, ctx, ans, doc_id, split, "vi", excl=excl)
                    if sp_item is not None:
                        seen_q.add(qk)
                        out.append(sp_item)
                        continue

            # 2. Parenthetical bilingual term / acronym span
            pm = _PAREN_TERM_RE.search(sent)
            if pm:
                left_t, right_t = pm.group(1).strip(), pm.group(2).strip()
                if 2 <= len(right_t) <= 35 and not right_t.isdigit() and 1 <= len(left_t.split()) <= 6:
                    q = f"Ký hiệu hoặc thuật ngữ tiếng Anh của {left_t} là gì?"
                    qk = _norm_key(q)
                    if qk not in seen_q:
                        sp_item = _make_span_sample(q, ctx, right_t, doc_id, split, "vi", excl=excl)
                        if sp_item is not None:
                            seen_q.add(qk)
                            out.append(sp_item)
                            continue

            # 3. Colon-separated concise specification / short definition span
            bm = re.match(r"^(?:[-•*]\s*)?([^:]{4,50}):\s+(.{6,95})$", sent)
            if bm:
                label = bm.group(1).strip()
                val = bm.group(2).strip().rstrip(".;")
                if 1 <= len(label.split()) <= 7 and 3 <= len(val) <= 90 and not label.lower().startswith(
                    ("http", "hình", "bảng", "figure", "table")
                ):
                    q = f"Thông tin cụ thể của {label} là gì?"
                    qk = _norm_key(q)
                    if qk not in seen_q:
                        sp_item = _make_span_sample(q, ctx, val, doc_id, split, "vi", excl=excl)
                        if sp_item is not None:
                            seen_q.add(qk)
                            out.append(sp_item)
                            continue

            # 4. Year / date fact span
            ym = _VI_YEAR_RE.search(sent)
            if ym and 3 <= len(sec_clean) <= 65:
                ans = ym.group(1).strip()
                q = f"Mốc thời gian nào được đề cập trong phần {sec_clean}?"
                qk = _norm_key(q)
                if qk not in seen_q:
                    sp_item = _make_span_sample(q, ctx, ans, doc_id, split, "vi", excl=excl)
                    if sp_item is not None:
                        seen_q.add(qk)
                        out.append(sp_item)

    return out


# ---------------------------------------------------------------------------
# Head 3: Real-document extractive pair generator + strictly disjoint OOS pools
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PAREN_TERM_RE = re.compile(r"([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s\-]{2,45}?)\s*\(([A-Za-z0-9][A-Za-z0-9\s\-/]{1,35})\)")
_NUM_FACT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|giây|phút|giờ|ngày|tháng|năm|MB|GB|TB|mmHg|TEU|tỷ|triệu|kHz|MHz|độ|câu|tỉnh|token)\b", re.IGNORECASE)

# Strictly disjoint out-of-scope query pools (Train vs Val) covering diverse everyday topics
OOS_QUERIES_TRAIN: List[str] = [
    "Cách nấu phở bò Hà Nội chuẩn vị truyền thống gồm những gia vị nào?",
    "Đội tuyển bóng đá nào vô địch World Cup năm 2018 tại Nga?",
    "Nhiệt độ trung bình mùa đông ở thành phố Đà Lạt là bao nhiêu độ C?",
    "Giá vàng miếng SJC hôm nay tại thành phố Hồ Chí Minh tăng hay giảm?",
    "Đỉnh núi cao nhất châu Phi là ngọn núi nào và cao bao nhiêu mét?",
    "Công thức làm bánh chưng xanh ngày Tết cần bao nhiêu gạo nếp?",
    "Chuyến bay thẳng từ Hà Nội đi Tokyo mất khoảng mấy giờ bay?",
    "Bộ phim Titanic của đạo diễn James Cameron ra mắt vào năm nào?",
    "Vitamin C có nhiều nhất trong những loại trái cây họ cam quýt nào?",
    "Thủ đô của đất nước Thụy Sĩ là thành phố nào?",
    "Sông Nile chảy qua bao nhiêu quốc gia ở khu vực châu Phi?",
    "Cách chăm sóc cây hoa lan hồ điệp ra hoa đúng dịp Tết Nguyên Đán?",
    "Tỷ giá hối đoái đồng Yên Nhật so với Đô la Mỹ tuần này là bao nhiêu?",
    "Ai là tác giả của bản giao hưởng số 9 nổi tiếng thế giới?",
    "Quy trình xin cấp hộ chiếu phổ thông gắn chip mất bao nhiêu ngày?",
    "Khoảng cách từ Trái Đất đến Mặt Trăng trung bình là bao nhiêu km?",
    "Món bún bò Huế khác gì so với bún riêu cua miền Bắc?",
    "Lịch sử hình thành kim tự tháp Giza tại Ai Cập cổ đại?",
    "Hãng hàng không nào sở hữu đội bay thương mại lớn nhất thế giới?",
    "Cách trồng rau xà lách thủy canh tại ban công chung cư?",
    "Giải quần vợt Wimbledon được tổ chức trên mặt sân loại nào?",
    "Loài động vật có vú nào di chuyển nhanh nhất trên cạn?",
    "Nguyên nhân gây ra hiện tượng nhật thực toàn phần là gì?",
    "Các bước làm sạch giày thể thao vải trắng không bị ố vàng?",
    "Tháp Eiffel tại Paris được khánh thành vào năm nào?",
    "Hàm lượng caffeine trong một tách cà phê espresso là bao nhiêu mg?",
    "Quy định độ tuổi thi bằng lái xe mô tô hạng A1 tại Việt Nam?",
    "Vườn quốc gia Phong Nha Kẻ Bàng thuộc tỉnh nào của miền Trung?",
    "Cách phân biệt nấm hương rừng khô và nấm đông cô công nghiệp?",
    "Độ sâu lớn nhất của rãnh Mariana ở Thái Bình Dương là bao nhiêu?",
    "Tác phẩm hội họa Mona Lisa hiện đang được trưng bày ở bảo tàng nào?",
    "Cách pha nước mắm chua ngọt ăn kèm bánh xèo miền Tây?",
    "Nhiệt độ sôi của nước tinh khiết ở áp suất khí quyển tiêu chuẩn?",
    "Giải Nobel Vật lý đầu tiên được trao cho nhà khoa học nào?",
    "Chiều dài của Vạn Lý Trường Thành ở Trung Quốc là bao nhiêu?",
    "Cách tập thở đúng kỹ thuật khi bơi sải đường dài?",
    "Mùa hoa anh đào nở rộ ở Kyoto Nhật Bản thường rơi vào tháng mấy?",
    "Khối lượng nguyên tử của nguyên tố sắt Fe trong bảng tuần hoàn?",
    "Quốc gia nào sản xuất và xuất khẩu ca cao nhiều nhất thế giới?",
    "Cách bảo quản hạt tiêu đen giữ được mùi thơm lâu trong bếp?",
    "Động cơ xăng 4 kỳ hoạt động qua những chu trình cơ bản nào?",
    "Con sông dài nhất khu vực Đông Nam Á tên là gì?",
    "Giá vé tham quan vịnh Hạ Long tuyến trong ngày là bao nhiêu?",
    "Cách chọn quả bơ sáp chín ngon không bị sượng khi mua ở chợ?",
    "Tác dụng của trà hoa cúc đối với chất lượng giấc ngủ ban đêm?",
    "Núi Phú Sĩ tại Nhật Bản có độ cao chính xác bao nhiêu mét?",
    "Luật việt vị trong môn bóng đá 11 người được xác định thế nào?",
    "Thành phố Venice của nước Ý nổi tiếng với phương tiện di chuyển gì?",
    "Cách làm sữa chua dẻo tại nhà bằng nồi ủ nhiệt đơn giản?",
    "Lục địa nào có diện tích bề mặt nhỏ nhất trên Trái Đất?",
    "Hành tinh nào nằm gần Mặt Trời nhất trong Hệ Mặt Trời?",
    "Cách gấp áo sơ mi công sở không bị nhăn khi xếp vào vali?",
    "Món mì Ramen truyền thống Nhật Bản thường dùng loại nước dùng gì?",
    "Thời gian mang thai trung bình của loài voi châu Phi là bao lâu?",
    "Kinh thành Huế được UNESCO công nhận là di sản văn hóa năm nào?",
    "Loại gỗ nào thường được dùng để chế tạo thùng đàn guitar cổ điển?",
    "Cách tẩy vết mực bút bi dính trên áo trắng bằng cồn y tế?",
    "Số lượng múi giờ hiện hành trên lãnh thổ Liên bang Nga?",
    "Hội nghị biến đổi khí hậu COP28 được tổ chức tại thành phố nào?",
    "Cách chọn mật ong rừng nguyên chất không pha đường kính?",
    "What is the capital city of Australia and when was it founded?",
    "How do you bake a classic French croissant with laminated butter dough?",
    "Which planet in the Solar System has the largest number of moons?",
    "What is the official population of Iceland according to the last census?",
    "How many Olympic gold medals did Michael Phelps win in swimming?",
    "What are the main ingredients in a traditional Neapolitan pizza sauce?",
    "When did the Apollo 11 mission first land astronauts on the Moon?",
    "Which chemical element has the highest melting point in the periodic table?",
    "How long does it take for sunlight to travel from the Sun to Earth?",
    "What is the tallest skyscraper currently standing in Dubai?",
    "Who wrote the novel One Hundred Years of Solitude?",
    "What is the average lifespan of a giant Galapagos tortoise?",
    "How do honeybees communicate the direction of flowers to the hive?",
    "Which ocean is the smallest and shallowest of the five major oceans?",
    "What year was the Panama Canal officially opened for maritime shipping?",
    "How many strings does a standard concert violin have?",
    "What causes the northern lights aurora borealis in polar skies?",
    "Which country invented the game of modern badminton?",
    "What is the boiling point of liquid nitrogen at sea level pressure?",
    "How many bones are there in an adult human skeleton?",
    # Short 2-5 word VI compound OOS queries (unigrams like "học", "vật", "lý", "hệ" collide with CS/AI docs while bigrams=0)
    "thiên văn học là gì",
    "khảo cổ học là gì",
    "hóa học hữu cơ là gì",
    "địa chất học là gì",
    "tâm lý học là gì",
    "hải dương học là gì",
    "nông nghiệp hữu cơ là gì",
    "kiến trúc cổ đại là gì",
    "sinh học tiến hóa là gì",
    "di truyền học là gì",
    "âm nhạc cổ điển là gì",
    "kinh tế vĩ mô là gì",
    "luật hàng hải là gì",
    "điện ảnh nghệ thuật là gì",
    "thực vật học là gì",
    "động vật học là gì",
    "khí tượng học là gì",
    "nhân chủng học là gì",
    "mỹ thuật đương đại là gì",
    "ngôn ngữ học là gì",
    "xã hội học là gì",
    "sử học cận đại là gì",
    "tôn giáo học là gì",
    "đô thị học là gì",
    "quang học cổ điển là gì",
]

OOS_QUERIES_VAL: List[str] = [
    "Cách nấu canh chua cá lóc miền Tây cần chuẩn bị những loại rau nào?",
    "Đội bóng nào giành chức vô địch UEFA Champions League mùa giải 2023?",
    "Đỉnh Fansipan thuộc dãy núi Hoàng Liên Sơn có độ cao bao nhiêu mét?",
    "Thủ đô của vương quốc Na Uy là thành phố nào ở Bắc Âu?",
    "Công thức làm bánh flan caramel mềm mịn không bị rỗ mặt?",
    "Chuyến tàu cao tốc Shinkansen từ Tokyo đến Osaka chạy mất bao lâu?",
    "Bức tranh Đêm đầy sao Starry Night do danh họa nào sáng tác?",
    "Khoảng cách đường bộ từ Hà Nội vào thành phố Đà Nẵng là bao nhiêu km?",
    "Cách trồng cây sen đá trong phòng làm việc ít ánh sáng tự nhiên?",
    "Loài chim nào có tốc độ bay bổ nhào nhanh nhất thế giới tự nhiên?",
    "Vịnh Nha Trang nổi tiếng với những hòn đảo du lịch nào?",
    "Cách pha trà sữa ô long nướng trân châu đường đen tại nhà?",
    "Nhiệt độ nóng chảy của kim loại vàng nguyên chất là bao nhiêu độ C?",
    "Kênh đào Suez nối liền hai vùng biển lớn nào trên bản đồ thế giới?",
    "Quy tắc tính điểm trong một ván thi đấu cầu lông đơn nam quốc tế?",
    "Món bánh mì Hội An thường có những thành phần nhân đặc trưng gì?",
    "Thời gian quay một vòng quanh trục của Sao Hỏa kéo dài mấy giờ?",
    "Vườn quốc gia Cúc Phương nằm trên địa bàn những tỉnh nào?",
    "Cách vệ sinh bộ lọc điều hòa treo tường tại nhà đúng quy trình?",
    "Quốc gia nào có đường bờ biển dài nhất thế giới hiện nay?",
    "Which river flows through the center of Vienna in Austria?",
    "How many keys are on a standard full-size acoustic grand piano?",
    "What is the largest desert by area on the planet Earth?",
    "Who discovered penicillin in a London hospital laboratory in 1928?",
    "How do you brew authentic Vietnamese egg coffee with condensed milk?",
    "What is the speed of sound in dry air at twenty degrees Celsius?",
    "Which mountain range separates continental Europe from Asia?",
    "How many players are on a standard basketball team on the court?",
    # Strictly disjoint short 2-5 word VI compound OOS queries for Val
    "cơ học thiên thể là gì",
    "nhiệt động lực học là gì",
    "côn trùng học là gì",
    "khoáng vật học là gì",
    "thần kinh học là gì",
    "thủy văn học là gì",
    "lâm nghiệp bền vững là gì",
    "tiền tệ học là gì",
    "văn học trung đại là gì",
    "điêu khắc hiện đại là gì",
]


def _extract_real_doc_pairs(
    doc_id: str,
    split: str,
    blocks: List[Tuple[str, str]],
    rng: random.Random,
    max_positives: int = 85,
) -> List[PairSample]:
    """Generate diverse positive, partially-relevant, same-doc hard-neg, and adversarial pairs from real docs."""
    pairs: List[PairSample] = []
    if not blocks:
        return pairs

    # Clean & deduplicate candidate sentences/blocks
    units: List[Tuple[str, str]] = []
    seen_u: Set[str] = set()
    for sec, txt in blocks:
        sec_c = _nfc(sec)
        txt_c = _nfc(txt)
        if len(txt_c) < 25:
            continue
        k = normalize_vi_ascii(txt_c)[:140]
        if k in seen_u:
            continue
        seen_u.add(k)
        units.append((sec_c, txt_c))

    if not units:
        return pairs

    def _mk(q: str, c: str, rel: int, ans: int, ptype: str) -> PairSample:
        qn, cn = _nfc(q), _nfc(c)
        return PairSample(
            query=qn,
            candidate=cn,
            rel_label=rel,
            ans_label=ans,
            lex_features=extract_pair_lexical_features(qn, cn),
            doc_id=doc_id,
            split=split,
            pair_type=ptype,
        )

    pos_records: List[Tuple[str, str, str, int]] = []  # (query, candidate, ptype, unit_idx)
    seen_queries: Set[str] = set()

    def _add_pos(q: str, c: str, ptype: str, uidx: int) -> None:
        qn = _nfc(q)
        key = normalize_vi_ascii(qn)
        if len(key) < 4 or key in seen_queries:
            return
        seen_queries.add(key)
        pos_records.append((qn, c, ptype, uidx))

    indices = list(range(len(units)))
    rng.shuffle(indices)

    for uidx in indices:
        if len(pos_records) >= max_positives:
            break
        sec, txt = units[uidx]
        # 1. Parenthetical / bilingual term query
        pm = _PAREN_TERM_RE.search(txt)
        if pm:
            left_term, right_term = pm.group(1).strip(), pm.group(2).strip()
            if 2 <= len(right_term) <= 30 and not right_term.isdigit():
                _add_pos(right_term, txt, "pos_parenthetical", uidx)
                if len(left_term.split()) <= 6:
                    _add_pos(f"{left_term} ({right_term}) là gì?", txt, "pos_bilingual", uidx)

        # 2. Bullet label query (`- Label: detail` or `Label: detail`)
        bm = re.match(r"^(?:[-•*]\s*)?([^:]{4,55}):\s+(.{15,})", txt)
        if bm:
            label = bm.group(1).strip()
            if 1 <= len(label.split()) <= 7 and not label.lower().startswith(("http", "hình", "bảng")):
                _add_pos(label, txt, "pos_bullet_label", uidx)

        # 3. Numeric / metric fact query
        if _NUM_FACT_RE.search(txt) and len(txt) <= 450:
            # Build concise topic phrase from section or first clause
            sec_clean = re.sub(r"^(?:CHƯƠNG|PHẦN|CHAPTER)?\s*[\d.]+\s*[:.-]?\s*", "", sec, flags=re.IGNORECASE).strip()
            if 4 <= len(sec_clean) <= 65:
                _add_pos(f"Thông số hoặc số liệu về {sec_clean} là gì?", txt, "pos_numeric_fact", uidx)

        # 4. Section title / short concept query
        sec_clean = re.sub(r"^(?:CHƯƠNG|PHẦN|CHAPTER)?\s*[\d.IVX]+\s*[:.-]?\s*", "", sec, flags=re.IGNORECASE).strip()
        if 4 <= len(sec_clean) <= 75 and len(sec_clean.split()) <= 10:
            _add_pos(sec_clean, f"{sec}. {txt}" if sec_clean.lower() not in txt.lower() else txt, "pos_section_title", uidx)
            # Short 2-4 word subphrase query
            sec_words = [w for w in sec_clean.split() if len(w) >= 2]
            if len(sec_words) >= 3:
                short_q = " ".join(sec_words[: min(4, len(sec_words))])
                _add_pos(short_q, f"{sec}. {txt}" if short_q.lower() not in txt.lower() else txt, "pos_short_concept", uidx)

        # 5. Sentence-level salient phrase query
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(txt) if len(s.strip()) >= 30]
        if sents:
            lead = sents[0]
            words = re.findall(r"[A-Za-zÀ-ỹ0-9\-]+", lead)
            if len(words) >= 6:
                span = " ".join(words[:5])
                _add_pos(f"Nội dung liên quan đến {span}", lead, "pos_sentence_lead", uidx)

    # Emit positives + same-document lexically-overlapping hard negatives + partial no-ans
    unit_token_sets = [set(normalize_vi_ascii(u[1]).split()) for u in units]
    for q, cand, ptype, uidx in pos_records:
        pairs.append(_mk(q, cand, 1, 1, ptype))

        # Mine same-document hard negative with highest token overlap (excluding uidx and near-identical text)
        q_toks = set(normalize_vi_ascii(q).split())
        cand_norm = normalize_vi_ascii(cand)
        best_neg_idx = -1
        best_ov = -1.0
        for j, (osec, otxt) in enumerate(units):
            if j == uidx:
                continue
            onorm = normalize_vi_ascii(otxt)
            if cand_norm[:60] in onorm or onorm[:60] in cand_norm:
                continue
            # Ensure it does not accidentally contain exact query phrase
            q_norm = normalize_vi_ascii(q)
            if len(q_norm) >= 6 and q_norm in onorm:
                continue
            ov = len(q_toks & unit_token_sets[j]) / max(len(q_toks), 1)
            # Strict fix: NEVER label moderate/high overlap (ov >= 0.25) same-doc passages as (0, 0).
            # Mine same-doc hard negative ONLY when ov < 0.25.
            if ov >= 0.25:
                continue
            if ov > best_ov:
                best_ov = ov
                best_neg_idx = j
        if best_neg_idx >= 0:
            pairs.append(_mk(q, units[best_neg_idx][1], 0, 0, "neg_same_doc"))

        # Occasional partial TOC / heading-only non-answering example (rel=1, ans=0)
        if ptype in ("pos_numeric_fact", "pos_bullet_label") and rng.random() < 0.45:
            sec_title = units[uidx][0]
            toc_stub = f"{sec_title} .......... {rng.randint(3, 45)}"
            pairs.append(_mk(q, toc_stub, 1, 0, "partial_toc_stub"))

    # Adversarial unanswerable queries targeting this specific real document
    adv_templates = [
        "Ngân sách tài chính cụ thể năm 2029 của dự án này là bao nhiêu tỷ đồng?",
        "Số điện thoại đường dây nóng hỗ trợ kỹ thuật 24/7 được ghi trong tài liệu là số nào?",
        "Mức lương trung bình của đội ngũ kỹ sư phát triển hệ thống là bao nhiêu triệu mỗi tháng?",
        "Chứng nhận kiểm toán bảo mật SOC2 Type II được cấp vào ngày tháng nào?",
        "Tên công ty bảo hiểm đối tác ký hợp đồng bồi thường rủi ro là gì?",
        "Tài liệu quy định mức phạt hành chính 500 triệu đồng cho hành vi nào?",
        "Hệ thống có tích hợp ví tiền điện tử Bitcoin Lightning Network hay không?",
        "Địa chỉ trụ sở chi nhánh tại Singapore của tổ chức được nêu ở mục nào?",
    ]
    for aq in adv_templates[: min(len(adv_templates), max(2, len(units) // 4))]:
        cand_u = units[rng.randrange(len(units))][1]
        pairs.append(_mk(aq, cand_u, 0, 0, "neg_adversarial"))

    return pairs


def _extract_vi_sentence_pairs(
    doc_id: str,
    split: str,
    blocks: List[Tuple[str, str]],
    *,
    excl: Dict[str, Any],
    max_groups: int = 35,
) -> List[PairSample]:
    """
    Extract Vietnamese sentence-level answer-span pairs (`vi_sent_pos_ans` rel=1,ans=1
    vs `vi_sent_neg_same_para` rel=1,ans=0) by splitting multi-sentence positive passages
    and same-section sibling sentences from real workspace documents.
    Strictly skips any sentence colliding with benchmark passage fingerprints.
    """
    if not blocks:
        return []

    def _is_clean_sent(s: str) -> bool:
        if len(s) < 20 or len(s) > 450:
            return False
        pref, h = _passage_fingerprint(s)
        if pref and (pref in excl["passage_prefixes"] or h in excl["passage_hashes"]):
            return False
        return True

    def _mk(q: str, c: str, rel: int, ans: int, ptype: str) -> PairSample:
        qn, cn = _nfc(q), _nfc(c)
        return PairSample(
            query=qn,
            candidate=cn,
            rel_label=rel,
            ans_label=ans,
            lex_features=extract_pair_lexical_features(qn, cn),
            doc_id=doc_id,
            split=split,
            pair_type=ptype,
            lang="vi",
        )

    # Collect multi-sentence passages: (section_title, [s1, s2, ...])
    passages: List[Tuple[str, List[str]]] = []
    by_sec: Dict[str, List[str]] = defaultdict(list)
    seen_block: Set[str] = set()
    for sec, blk in blocks:
        sec_c = _nfc(sec)
        blk_c = _nfc(blk)
        if len(blk_c) < 25:
            continue
        bk = normalize_vi_ascii(blk_c)[:140]
        if bk in seen_block:
            continue
        seen_block.add(bk)
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(blk_c) if _is_clean_sent(s.strip())]
        if len(sents) >= 2:
            passages.append((sec_c, sents[:8]))
        elif len(sents) == 1:
            by_sec[sec_c].append(sents[0])

    for sec_c, s_list in by_sec.items():
        if len(s_list) >= 2:
            passages.append((sec_c, s_list[:8]))

    out: List[PairSample] = []
    seen_q: Set[str] = set()
    n_groups = 0

    for sec_c, sents in passages:
        if n_groups >= max_groups:
            break
        sec_clean = re.sub(
            r"^(?:CHƯƠNG|PHẦN|CHAPTER|MỤC)?\s*[\d.IVX]+\s*[:.-]?\s*",
            "",
            sec_c,
            flags=re.IGNORECASE,
        ).strip()
        sent_norms = [_norm_key(s) for s in sents]
        sent_toks = [_content_token_set(s) for s in sents]

        group_added = False
        for i, s_pos in enumerate(sents):
            if n_groups >= max_groups or group_added:
                break
            q_cand = ""
            key_terms: Set[str] = set()
            require_no_num = False

            # Cue 1: Parenthetical bilingual term localized in s_pos
            pm = _PAREN_TERM_RE.search(s_pos)
            if pm:
                left_t, right_t = pm.group(1).strip(), pm.group(2).strip()
                if 2 <= len(right_t) <= 30 and not right_t.isdigit():
                    q_cand = f"Thuật ngữ {left_t} ({right_t}) được mô tả như thế nào?"
                    key_terms = _content_token_set(right_t)
                    if not key_terms:
                        key_terms = _content_token_set(left_t)

            # Cue 2: Colon bullet/term label localized in s_pos
            if not q_cand:
                bm = re.match(r"^(?:[-•*]\s*)?([^:]{4,55}):\s+(.{15,})", s_pos)
                if bm:
                    label = bm.group(1).strip()
                    if 1 <= len(label.split()) <= 7 and not label.lower().startswith(("http", "hình", "bảng", "figure", "table")):
                        q_cand = f"Nội dung cụ thể của mục {label} là gì?"
                        key_terms = _content_token_set(label)

            # Cue 3: Numeric / metric fact localized in s_pos (sibling has no numeric fact)
            if not q_cand and _NUM_FACT_RE.search(s_pos):
                if 4 <= len(sec_clean) <= 65:
                    q_cand = f"Số liệu định lượng cụ thể về {sec_clean} là gì?"
                    require_no_num = True

            if not q_cand:
                continue
            qn = _norm_key(q_cand)
            if len(qn) < 6 or qn in seen_q or qn in excl["questions"]:
                continue

            # Select sibling non-answer sentences from the SAME passage
            negs: List[str] = []
            for j, s_neg in enumerate(sents):
                if j == i:
                    continue
                if sent_norms[j] == sent_norms[i]:
                    continue
                if require_no_num and _NUM_FACT_RE.search(s_neg):
                    continue
                if key_terms:
                    ov_k = len(key_terms & sent_toks[j]) / max(len(key_terms), 1)
                    if ov_k >= 0.5:
                        continue
                negs.append(s_neg)
                if len(negs) >= 2:
                    break

            if not negs:
                continue

            seen_q.add(qn)
            out.append(_mk(q_cand, s_pos, 1, 1, "vi_sent_pos_ans"))
            for ns in negs:
                out.append(_mk(q_cand, ns, 1, 0, "vi_sent_neg_same_para"))
            n_groups += 1
            group_added = True

    return out


# ---------------------------------------------------------------------------
# Unified public dataset builder API
# ---------------------------------------------------------------------------

def _load_external_vi_qa_pairs(
    vi_qa_dir: Path,
    split: str,
    *,
    max_pairs: int,
    rng: random.Random,
) -> List[PairSample]:
    """Loads prepared UIT-ViQuAD2.0 + ViMQA Head 3 pairs from `data/external_vi_qa/`."""
    fname = "vi_qa_head3_train.jsonl" if split == "train" else "vi_qa_head3_val.jsonl"
    fpath = Path(vi_qa_dir) / fname
    if not fpath.is_file():
        return []

    raw_rows: List[Dict[str, Any]] = []
    with fpath.open("r", encoding="utf-8") as fh:
        for line in fh:
            ln = line.strip()
            if not ln:
                continue
            try:
                raw_rows.append(json.loads(ln))
            except Exception:
                continue

    if max_pairs > 0 and len(raw_rows) > max_pairs:
        rng.shuffle(raw_rows)
        raw_rows = raw_rows[:max_pairs]

    out: List[PairSample] = []
    for r in raw_rows:
        q = _nfc(r.get("query") or "")
        cand = _nfc(r.get("candidate") or "")
        if not q or not cand:
            continue
        lex = r.get("lex_features")
        if not isinstance(lex, list) or len(lex) == 0:
            lex = extract_pair_lexical_features(q, cand)
        out.append(
            PairSample(
                query=q,
                candidate=cand,
                rel_label=int(r.get("rel_label", 0)),
                ans_label=int(r.get("ans_label", 0)),
                lex_features=[float(x) for x in lex],
                doc_id=str(r.get("doc_id") or f"vi_qa_{split}"),
                split=split,
                pair_type=str(r.get("pair_type") or "vi_qa_ext"),
                lang="vi",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Audit Index across ALL 4 Benchmark Sources
# ---------------------------------------------------------------------------

def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_vi_ascii(text or "")).strip()


def _passage_fingerprint(text: str) -> Tuple[str, str]:
    n = _norm_key(text)
    if len(n) < 40:
        return ("", "")
    prefix = n[:100]
    sha1 = hashlib.sha1(n.encode("utf-8")).hexdigest()[:16]
    return (prefix, sha1)


def load_benchmark_exclusion_index(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """
    Build strict exclusion sets from ALL 4 eval benchmarks:
      1. `tests/benchmarks/vi_rag_6bucket_gold.jsonl` + `tests/benchmarks/**/*.md`
      2. `data/vn_sacms_eval_benchmark.json`
      3. `data/struct_hope_bin/val_qa_benchmark.json`
      4. `data/external_vi_qa/vi_qa_dashboard_val_sample.jsonl`
    """
    questions: Set[str] = set()
    titles: Set[str] = set()
    doc_ids: Set[str] = set()
    passage_prefixes: Set[str] = set()
    passage_hashes: Set[str] = set()
    sources_scanned: List[str] = []

    def _add_passage(txt: str) -> None:
        pref, h = _passage_fingerprint(txt)
        if pref:
            passage_prefixes.add(pref)
            passage_hashes.add(h)

    def _add_title(t: str) -> None:
        nt = _norm_key(t)
        if len(nt) >= 3:
            titles.add(nt)

    # 1. tests/benchmarks/vi_rag_6bucket_gold.jsonl + tests/benchmarks/**/*.md
    p1 = repo_root / "tests" / "benchmarks" / "vi_rag_6bucket_gold.jsonl"
    if p1.is_file():
        sources_scanned.append(str(p1.relative_to(repo_root)).replace("\\", "/"))
        with p1.open("r", encoding="utf-8") as fh:
            for line in fh:
                ln = line.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                q = _norm_key(r.get("query") or "")
                if q:
                    questions.add(q)
                for did in r.get("gold_doc_ids") or []:
                    nd = _norm_key(str(did))
                    if nd:
                        doc_ids.add(nd)
                for dn in r.get("gold_doc_names") or []:
                    _add_title(str(dn))
                    _add_title(Path(str(dn)).stem)
    bench_dir = repo_root / "tests" / "benchmarks"
    if bench_dir.is_dir():
        for md_path in sorted(bench_dir.rglob("*.md")):
            sources_scanned.append(str(md_path.relative_to(repo_root)).replace("\\", "/"))
            _add_title(md_path.name)
            _add_title(md_path.stem)
            doc_ids.add(_norm_key(md_path.stem))
            txt = md_path.read_text(encoding="utf-8", errors="ignore")
            for raw_ln in txt.splitlines():
                s = raw_ln.strip()
                if s.startswith("#"):
                    _add_title(s.lstrip("#").strip())
            for para in re.split(r"\n\s*\n", txt):
                _add_passage(para)

    # 1b-1c. tests/benchmarks/grounded_v7_benchmark.json & grounded_v8_benchmark.json (strict Zero-Leakage)
    for bench_fname in ("grounded_v7_benchmark.json", "grounded_v8_benchmark.json"):
        p_gv = repo_root / "tests" / "benchmarks" / bench_fname
        if p_gv.is_file():
            sources_scanned.append(str(p_gv.relative_to(repo_root)).replace("\\", "/"))
            gv_obj = json.loads(p_gv.read_text(encoding="utf-8"))
            for qrow in gv_obj.get("items") or []:
                q = _norm_key(qrow.get("query") or "")
                if q:
                    questions.add(q)
                for did in qrow.get("gold_doc_ids") or []:
                    nd = _norm_key(str(did))
                    if nd:
                        doc_ids.add(nd)
            for doc in gv_obj.get("documents") or []:
                if doc.get("doc_id"):
                    doc_ids.add(_norm_key(str(doc["doc_id"])))
                if doc.get("name"):
                    _add_title(str(doc["name"]))
                    _add_title(Path(str(doc["name"])).stem)
                dtxt = str(doc.get("text") or "")
                for raw_ln in dtxt.splitlines():
                    s = raw_ln.strip()
                    if s.startswith("#"):
                        _add_title(s.lstrip("#").strip())
                for para in re.split(r"\n\s*\n", dtxt):
                    _add_passage(para)

    # 2. data/vn_sacms_eval_benchmark.json
    p2 = repo_root / "data" / "vn_sacms_eval_benchmark.json"
    if p2.is_file():
        sources_scanned.append(str(p2.relative_to(repo_root)).replace("\\", "/"))
        d1 = json.loads(p2.read_text(encoding="utf-8"))
        for qrow in d1.get("vietnamese_qa") or []:
            q = _norm_key(qrow.get("query") or "")
            if q:
                questions.add(q)
            if qrow.get("gold_doc_id"):
                doc_ids.add(_norm_key(str(qrow["gold_doc_id"])))
        for doc in (d1.get("vietnamese_docs") or []) + (d1.get("longhealth_20docs") or []):
            if doc.get("doc_id"):
                doc_ids.add(_norm_key(str(doc["doc_id"])))
            if doc.get("doc_name"):
                _add_title(str(doc["doc_name"]))
                _add_title(Path(str(doc["doc_name"])).stem)
            dtxt = str(doc.get("text") or "")
            for raw_ln in dtxt.splitlines():
                s = raw_ln.strip()
                if s.startswith("#"):
                    _add_title(s.lstrip("#").strip())
            for para in re.split(r"\n\s*\n", dtxt):
                _add_passage(para)

    # 3. data/struct_hope_bin/val_qa_benchmark.json
    p3 = repo_root / "data" / "struct_hope_bin" / "val_qa_benchmark.json"
    if p3.is_file():
        sources_scanned.append(str(p3.relative_to(repo_root)).replace("\\", "/"))
        d2 = json.loads(p3.read_text(encoding="utf-8"))
        for qrow in d2.get("questions") or []:
            q = _norm_key(qrow.get("question") or "")
            if q:
                questions.add(q)
            if qrow.get("document_id"):
                doc_ids.add(_norm_key(str(qrow["document_id"])))
        for doc in d2.get("documents") or []:
            if doc.get("document_id"):
                doc_ids.add(_norm_key(str(doc["document_id"])))
            if doc.get("title"):
                _add_title(str(doc["title"]))
            dtxt = str(doc.get("text") or "")
            for raw_ln in dtxt.splitlines():
                s = raw_ln.strip()
                if s.startswith("#"):
                    _add_title(s.lstrip("#").strip())
            for para in re.split(r"\n\s*\n", dtxt):
                _add_passage(para)

    # 4. data/external_vi_qa/vi_qa_dashboard_val_sample.jsonl
    p4 = repo_root / "data" / "external_vi_qa" / "vi_qa_dashboard_val_sample.jsonl"
    if p4.is_file():
        sources_scanned.append(str(p4.relative_to(repo_root)).replace("\\", "/"))
        with p4.open("r", encoding="utf-8") as fh:
            for line in fh:
                ln = line.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                q = _norm_key(r.get("query") or "")
                if q:
                    questions.add(q)
                if r.get("gold_answer"):
                    _add_passage(str(r["gold_answer"]))

    return {
        "questions": questions,
        "titles": titles,
        "doc_ids": doc_ids,
        "passage_prefixes": passage_prefixes,
        "passage_hashes": passage_hashes,
        "sources_scanned": sources_scanned,
        "counts": {
            "benchmark_questions": len(questions),
            "benchmark_titles": len(titles),
            "benchmark_doc_ids": len(doc_ids),
            "benchmark_passage_prefixes": len(passage_prefixes),
            "sources_scanned_count": len(sources_scanned),
        },
    }


def _row_overlaps_benchmark(
    *,
    question: str,
    titles: Sequence[str],
    doc_id: str,
    passages: Sequence[str],
    excl: Dict[str, Any],
) -> Optional[str]:
    qn = _norm_key(question)
    if qn and qn in excl["questions"]:
        return "question"
    dn = _norm_key(doc_id)
    if dn and dn in excl["doc_ids"]:
        return "doc_id"
    for t in titles:
        tn = _norm_key(t)
        if len(tn) >= 3 and tn in excl["titles"]:
            return "title"
    for p in passages:
        pref, h = _passage_fingerprint(p)
        if pref and (pref in excl["passage_prefixes"] or h in excl["passage_hashes"]):
            return "passage_prefix"
    return None


def audit_zero_leakage(
    *,
    excl: Dict[str, Any],
    pairs: Sequence[PairSample],
    contrastive: Sequence[ContrastiveSample],
    episodes: Sequence[DocRouterEpisode],
    oos_queries: Sequence[str],
    doc_ids: Sequence[str],
    titles: Sequence[str],
    spans: Sequence[SpanSample] = (),
    polarity: Sequence[PolaritySample] = (),
    sft_filter_stats: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Programmatically verify ZERO overlap against all 4 benchmark files and assert overlap == 0."""
    q_overlaps = 0
    d_overlaps = 0
    t_overlaps = 0
    p_overlaps = 0

    for q in oos_queries:
        if _norm_key(q) in excl["questions"]:
            q_overlaps += 1
    for did in doc_ids:
        if _norm_key(did) in excl["doc_ids"]:
            d_overlaps += 1
    for t in titles:
        tn = _norm_key(t)
        if len(tn) >= 3 and tn in excl["titles"]:
            t_overlaps += 1

    checked_q: Set[str] = set()
    checked_p: Set[str] = set()

    def _check_q(q: str) -> None:
        nonlocal q_overlaps
        qn = _norm_key(q)
        if qn and qn not in checked_q:
            checked_q.add(qn)
            if qn in excl["questions"]:
                q_overlaps += 1

    def _check_p(txt: str) -> None:
        nonlocal p_overlaps
        pref, h = _passage_fingerprint(txt)
        if pref and pref not in checked_p:
            checked_p.add(pref)
            if pref in excl["passage_prefixes"] or h in excl["passage_hashes"]:
                p_overlaps += 1

    for p in pairs:
        _check_q(p.query)
        _check_p(p.candidate)
    for c in contrastive:
        _check_q(c.query)
        _check_p(c.pos_text)
        _check_p(c.hard_neg_text)
    for ep in episodes:
        _check_q(ep.query)
        for cand in ep.candidates:
            for txt in cand.texts:
                _check_p(txt)
            for hd in cand.headings:
                hn = _norm_key(hd)
                if len(hn) >= 3 and hn in excl["titles"]:
                    t_overlaps += 1
    for sp_item in spans:
        _check_q(sp_item.query)
        _check_p(sp_item.context)
    for pol_item in polarity:
        _check_q(pol_item.query)
        _check_p(pol_item.evidence)

    total_overlap = q_overlaps + d_overlaps + t_overlaps + p_overlaps
    report = {
        "benchmark_index": excl["counts"],
        "sources_scanned": excl["sources_scanned"],
        "sft_filtered_out": sft_filter_stats or {},
        "checked_unique_queries": len(checked_q) + len(oos_queries),
        "checked_unique_passages": len(checked_p),
        "checked_doc_ids": len(doc_ids),
        "question_overlaps": q_overlaps,
        "doc_id_overlaps": d_overlaps,
        "title_overlaps": t_overlaps,
        "passage_prefix_overlaps": p_overlaps,
        "overlap_count": total_overlap,
        "zero_leakage_verified": total_overlap == 0,
    }
    assert total_overlap == 0, f"Leakage audit failed! Overlaps detected: {report}"
    return report


# ---------------------------------------------------------------------------
# Lightweight Okapi BM25 (inverted index) for DocRouter episode construction
# ---------------------------------------------------------------------------

class _MiniBM25:
    """Fast deterministic Okapi BM25 over a split's document pool (zero external deps)."""

    def __init__(self, doc_texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(doc_texts)
        self.doc_lens: List[int] = []
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        total_len = 0
        for idx, txt in enumerate(doc_texts):
            toks = [t for t in _WORD_RE.findall(normalize_vi_ascii(txt)) if t not in _VI_EN_STOPWORDS]
            if not toks:
                toks = _WORD_RE.findall(normalize_vi_ascii(txt))
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            tf = Counter(toks)
            for tok, cnt in tf.items():
                self.postings[tok].append((idx, cnt))
        self.avgdl = (total_len / max(self.n_docs, 1)) if self.n_docs > 0 else 1.0
        self.idf: Dict[str, float] = {}
        for tok, plist in self.postings.items():
            df = len(plist)
            self.idf[tok] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score_query(self, query: str) -> Dict[int, float]:
        q_toks = [t for t in _WORD_RE.findall(normalize_vi_ascii(query)) if t not in _VI_EN_STOPWORDS]
        if not q_toks:
            q_toks = _WORD_RE.findall(normalize_vi_ascii(query))
        scores: Dict[int, float] = defaultdict(float)
        for tok in set(q_toks):
            plist = self.postings.get(tok)
            if not plist:
                continue
            idf = self.idf[tok]
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-6)
        return scores


# ---------------------------------------------------------------------------
# Leak-Free EN SFT Corpus Parser (`data/struct_hope_bin/sft_train.jsonl`)
# ---------------------------------------------------------------------------

_SFT_H1_RE = re.compile(r"^\[H1\]\s*(.+)$", re.MULTILINE)
_SFT_SEC_RE = re.compile(r"\[H2\]\s*(.+?)\n\[PARA\]\s*(.+?)(?=\n\[H2\]|\n\[/DOC\]|\Z)", re.DOTALL)


def _parse_sft_doc_stream(doc_stream: str) -> Tuple[str, List[Tuple[str, str]]]:
    m_h1 = _SFT_H1_RE.search(doc_stream or "")
    h1 = _nfc(m_h1.group(1)) if m_h1 else ""
    sections: List[Tuple[str, str]] = []
    for m in _SFT_SEC_RE.finditer(doc_stream or ""):
        h2 = _nfc(m.group(1))
        para = _nfc(m.group(2))
        if len(para) >= 30:
            sections.append((h2, para))
    return h1, sections


def _content_token_set(text: str) -> Set[str]:
    toks = _WORD_RE.findall(normalize_vi_ascii(text))
    content = {t for t in toks if t not in _VI_EN_STOPWORDS and len(t) >= 2}
    return content if content else set(toks)


def _load_sft_en_corpus(
    repo_root: Path,
    excl: Dict[str, Any],
    rng: random.Random,
    *,
    max_qa_docs: int = 2200,
    max_refusal_docs: int = 550,
    val_ratio: float = 0.15,
) -> Dict[str, Any]:
    """
    Parse `data/struct_hope_bin/sft_train.jsonl` (QA + REFUSAL), strictly exclude any overlap
    with all 4 benchmark files, and split strictly by normalized `[H1]` title into Train (85%) / Val (15%).
    """
    sft_path = repo_root / "data" / "struct_hope_bin" / "sft_train.jsonl"
    filter_stats: Dict[str, int] = {
        "scanned_rows": 0,
        "dropped_overlap_question": 0,
        "dropped_overlap_title": 0,
        "dropped_overlap_doc_id": 0,
        "dropped_overlap_passage_prefix": 0,
        "dropped_truncated_qa_no_answer": 0,
        "dropped_cross_split_h2_leak": 0,
        "kept_qa_docs": 0,
        "kept_refusal_docs": 0,
    }
    empty_out = {
        "pairs_by_split": {"train": [], "val": []},
        "contrastive_by_split": {"train": [], "val": []},
        "spans_by_split": {"train": [], "val": []},
        "polarity_by_split": {"train": [], "val": []},
        "docs_by_split": {"train": [], "val": []},
        "doc_ids_by_split": {"train": set(), "val": set()},
        "titles_by_split": {"train": set(), "val": set()},
        "filter_stats": filter_stats,
    }
    if not sft_path.is_file():
        return empty_out

    qa_candidates: List[Dict[str, Any]] = []
    refusal_candidates: List[Dict[str, Any]] = []
    seen_q_qa: Set[str] = set()
    seen_q_ref: Set[str] = set()

    with sft_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            ln = line.strip()
            if not ln:
                continue
            row = json.loads(ln)
            task = row.get("task")
            if task not in ("QA", "REFUSAL"):
                continue
            filter_stats["scanned_rows"] += 1

            q = _nfc(row.get("question") or "")
            ans = _nfc(row.get("answer") or "")
            doc_stream = row.get("doc_stream") or ""
            if len(q) < 8 or not doc_stream:
                continue
            qn = _norm_key(q)
            if task == "QA" and qn in seen_q_qa:
                continue
            if task == "REFUSAL" and qn in seen_q_ref:
                continue

            h1, sections = _parse_sft_doc_stream(doc_stream)
            if not h1 or not sections:
                continue

            doc_id = f"sft_{task.lower()}_{idx:05d}"
            all_titles = [h1] + [s[0] for s in sections]
            all_paras = [s[1] for s in sections]
            hit = _row_overlaps_benchmark(
                question=q,
                titles=all_titles,
                doc_id=doc_id,
                passages=all_paras,
                excl=excl,
            )
            if hit is not None:
                filter_stats[f"dropped_overlap_{hit}"] = filter_stats.get(f"dropped_overlap_{hit}", 0) + 1
                continue

            q_toks = _content_token_set(q)
            if task == "QA":
                ans_norm = _norm_key(ans)
                is_yesno = ans_norm in ("yes", "no")
                ans_idxs: List[int] = []
                hop_idxs: List[int] = []
                neg_idxs: List[int] = []

                for si, (h2, para) in enumerate(sections):
                    sec_norm = _norm_key(f"{h2} {para}")
                    h2_norm = _norm_key(h2)
                    sec_toks = _content_token_set(f"{h2} {para}")
                    ov = len(q_toks & sec_toks) / max(len(q_toks), 1)
                    h2_in_q = len(h2_norm) >= 3 and h2_norm in qn

                    has_ans = (not is_yesno) and len(ans_norm) >= 2 and (ans_norm in sec_norm)
                    is_hop = h2_in_q or (ov >= 0.30 and len(q_toks & sec_toks) >= 2)

                    if has_ans:
                        ans_idxs.append(si)
                    elif is_hop:
                        hop_idxs.append(si)
                    elif ov < 0.25 and not h2_in_q:
                        neg_idxs.append(si)

                if is_yesno:
                    # Keep yes/no multi-hop QA only if >=2 supporting sections match the question
                    if len(hop_idxs) < 2:
                        filter_stats["dropped_truncated_qa_no_answer"] += 1
                        continue
                    ans_idxs = hop_idxs[:1]
                    hop_idxs = hop_idxs[1:]
                else:
                    if not ans_idxs:
                        filter_stats["dropped_truncated_qa_no_answer"] += 1
                        continue

                seen_q_qa.add(qn)
                qa_candidates.append(
                    {
                        "doc_id": doc_id,
                        "task": "QA",
                        "h1": h1,
                        "h1_norm": _norm_key(h1),
                        "question": q,
                        "answer": ans,
                        "sections": sections,
                        "ans_idxs": ans_idxs,
                        "hop_idxs": hop_idxs,
                        "neg_idxs": neg_idxs,
                    }
                )
            else:
                seen_q_ref.add(qn)
                refusal_candidates.append(
                    {
                        "doc_id": doc_id,
                        "task": "REFUSAL",
                        "h1": h1,
                        "h1_norm": _norm_key(h1),
                        "question": q,
                        "answer": ans,
                        "sections": sections,
                    }
                )

    rng.shuffle(qa_candidates)
    rng.shuffle(refusal_candidates)
    qa_selected = qa_candidates[:max_qa_docs]
    refusal_selected = refusal_candidates[:max_refusal_docs]
    # Preserve extra Yes/No QA docs solely for Head 6 polarity (without altering Head 1-5's qa_selected distribution)
    selected_ids = {c["doc_id"] for c in qa_selected}
    extra_yesno_qa = [
        c for c in qa_candidates
        if c["doc_id"] not in selected_ids and _norm_key(c["answer"]) in ("yes", "no")
    ]

    # Group strictly by normalized [H1] title so identical H1 docs stay in the exact same split
    h1_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in qa_selected + refusal_selected:
        h1_groups[item["h1_norm"]].append(item)

    h1_keys = sorted(h1_groups.keys())
    rng.shuffle(h1_keys)
    n_val_groups = max(1, int(round(len(h1_keys) * val_ratio)))
    val_h1_set = set(h1_keys[:n_val_groups])

    # Collect val H2 titles to eliminate any cross-split Wikipedia entity paragraph leakage
    val_h2_titles: Set[str] = set()
    for hk in val_h1_set:
        for item in h1_groups[hk]:
            val_h2_titles.add(item["h1_norm"])
            for h2, _ in item["sections"]:
                val_h2_titles.add(_norm_key(h2))

    docs_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    doc_ids_by_split: Dict[str, Set[str]] = {"train": set(), "val": set()}
    titles_by_split: Dict[str, Set[str]] = {"train": set(), "val": set()}

    for hk in h1_keys:
        sp = "val" if hk in val_h1_set else "train"
        for item in h1_groups[hk]:
            if sp == "train":
                # Drop train doc if any of its H2 entity titles appear in val
                item_h2s = {_norm_key(h2) for h2, _ in item["sections"]}
                if item_h2s & val_h2_titles:
                    filter_stats["dropped_cross_split_h2_leak"] += 1
                    continue
            docs_by_split[sp].append(item)
            doc_ids_by_split[sp].add(item["doc_id"])
            titles_by_split[sp].add(item["h1"])
            for h2, _ in item["sections"]:
                titles_by_split[sp].add(h2)
            if item["task"] == "QA":
                filter_stats["kept_qa_docs"] += 1
            else:
                filter_stats["kept_refusal_docs"] += 1

    pairs_by_split: Dict[str, List[PairSample]] = {"train": [], "val": []}
    contrastive_by_split: Dict[str, List[ContrastiveSample]] = {"train": [], "val": []}
    spans_by_split: Dict[str, List[SpanSample]] = {"train": [], "val": []}
    polarity_by_split: Dict[str, List[PolaritySample]] = {"train": [], "val": []}

    for sp in ("train", "val"):
        sp_docs = docs_by_split[sp]
        if not sp_docs:
            continue
        # Pool of formatted paragraphs for cross-doc distractors within SAME split
        all_sp_chunks: List[Tuple[str, str]] = []
        for d in sp_docs:
            for h2, para in d["sections"]:
                all_sp_chunks.append((d["doc_id"], f"{h2}\n{para}"))

        for d in sp_docs:
            q = d["question"]
            did = d["doc_id"]
            secs = d["sections"]
            if d["task"] == "QA":
                # Helper to pick cross-doc distractor chunk from same split
                def _pick_cross_doc_neg() -> str:
                    for _ in range(12):
                        cdid, ctxt = all_sp_chunks[rng.randrange(len(all_sp_chunks))]
                        if cdid != did:
                            return ctxt
                    return all_sp_chunks[0][1]

                same_negs = [
                    f"{secs[ni][0]}\n{secs[ni][1]}" if (ni % 2 == 0) else secs[ni][1]
                    for ni in d["neg_idxs"]
                ]
                # 1. Answer-bearing positive(s)
                for rank_i, pi in enumerate(d["ans_idxs"][:2]):
                    h2, para = secs[pi]
                    cand_txt = f"{h2}\n{para}" if (rank_i % 2 == 0) else para
                    pairs_by_split[sp].append(
                        PairSample(
                            query=q,
                            candidate=cand_txt,
                            rel_label=1,
                            ans_label=1,
                            lex_features=extract_pair_lexical_features(q, cand_txt),
                            doc_id=did,
                            split=sp,
                            pair_type="en_qa_pos_ans",
                            lang="en",
                        )
                    )
                    hard_neg = same_negs[0] if same_negs else _pick_cross_doc_neg()
                    contrastive_by_split[sp].append(
                        ContrastiveSample(
                            query=q,
                            pos_text=cand_txt,
                            hard_neg_text=hard_neg,
                            lang="en",
                            doc_id=did,
                            split=sp,
                            pair_type="en_qa_pos_ans",
                        )
                    )

                # 2. Supporting-hop positive(s) matching query entity/heading
                for rank_i, hi in enumerate(d["hop_idxs"][:1]):
                    h2, para = secs[hi]
                    cand_txt = para if (rank_i % 2 == 0) else f"{h2}\n{para}"
                    pairs_by_split[sp].append(
                        PairSample(
                            query=q,
                            candidate=cand_txt,
                            rel_label=1,
                            ans_label=1,
                            lex_features=extract_pair_lexical_features(q, cand_txt),
                            doc_id=did,
                            split=sp,
                            pair_type="en_qa_pos_hop",
                            lang="en",
                        )
                    )
                    hard_neg = same_negs[-1] if same_negs else _pick_cross_doc_neg()
                    contrastive_by_split[sp].append(
                        ContrastiveSample(
                            query=q,
                            pos_text=cand_txt,
                            hard_neg_text=hard_neg,
                            lang="en",
                            doc_id=did,
                            split=sp,
                            pair_type="en_qa_pos_hop",
                        )
                    )

                # 3. Same-doc HotpotQA distractor(s) (strictly ov < 0.25)
                for sn in same_negs[:1]:
                    pairs_by_split[sp].append(
                        PairSample(
                            query=q,
                            candidate=sn,
                            rel_label=0,
                            ans_label=0,
                            lex_features=extract_pair_lexical_features(q, sn),
                            doc_id=did,
                            split=sp,
                            pair_type="en_qa_neg_same_doc",
                            lang="en",
                        )
                    )

                # 4. Cross-doc distractor within SAME split
                cneg = _pick_cross_doc_neg()
                pairs_by_split[sp].append(
                    PairSample(
                        query=q,
                        candidate=cneg,
                        rel_label=0,
                        ans_label=0,
                        lex_features=extract_pair_lexical_features(q, cneg),
                        doc_id=did,
                        split=sp,
                        pair_type="en_qa_neg_cross_doc",
                        lang="en",
                    )
                )

                # 5. Sentence-level answer-span pairs (Head 3 v2.5):
                #    exact answer-bearing sentence (rel=1, ans=1) vs same-paragraph
                #    non-answer background sentences (rel=1, ans=0) + same-doc distractor sent (0, 0).
                ans_norm = _norm_key(d["answer"])
                if ans_norm not in ("yes", "no") and len(ans_norm) >= 2:
                    q_toks = _content_token_set(q)

                    def _sent_not_in_bench(txt: str) -> bool:
                        pref, h = _passage_fingerprint(txt)
                        return not (pref and (pref in excl["passage_prefixes"] or h in excl["passage_hashes"]))

                    best_cand_tuple = None
                    best_sort_key = (-1, -1, 0)
                    for pi in d["ans_idxs"][:2]:
                        h2_p, para_p = secs[pi]
                        sents_p = [
                            s.strip()
                            for s in _SENT_SPLIT_RE.split(para_p.strip())
                            if len(s.strip()) >= 20 and _sent_not_in_bench(s.strip())
                        ]
                        ans_sents = [s for s in sents_p if ans_norm in _norm_key(s)]
                        non_ans_sents = [s for s in sents_p if ans_norm not in _norm_key(s)]
                        if not ans_sents or not non_ans_sents:
                            continue
                        # Rank answer sentences by query content-token overlap (tie-broken by earliest position)
                        ranked_ans = sorted(
                            enumerate(ans_sents),
                            key=lambda item: (len(q_toks & _content_token_set(item[1])), -item[0]),
                            reverse=True,
                        )
                        top_ans_sent = ranked_ans[0][1]
                        ans_ov = len(q_toks & _content_token_set(top_ans_sent))
                        para_ov = len(q_toks & _content_token_set(f"{h2_p} {para_p}"))
                        if ans_ov == 0 and para_ov < 2:
                            continue
                        skey = (ans_ov, para_ov, -pi)
                        if skey > best_sort_key:
                            best_sort_key = skey
                            best_cand_tuple = (h2_p, top_ans_sent, non_ans_sents)

                    if best_cand_tuple is not None:
                        h2_p, ans_sent, non_ans_sents = best_cand_tuple
                        # Always emit bare ans_sent (matches synthesizer.py sentence scoring)
                        pairs_by_split[sp].append(
                            PairSample(
                                query=q,
                                candidate=ans_sent,
                                rel_label=1,
                                ans_label=1,
                                lex_features=extract_pair_lexical_features(q, ans_sent),
                                doc_id=did,
                                split=sp,
                                pair_type="en_sent_pos_ans",
                                lang="en",
                            )
                        )
                        # In Train, also emit heading-prefixed `f"{h2}: {ans_sent}"` for pronoun co-reference robustness;
                        # keep Val strictly bare-vs-bare so Val sent_ans_acc1/MRR has zero title-prefix shortcut.
                        if sp == "train" and h2_p:
                            titled_ans = _nfc(f"{h2_p}: {ans_sent}")
                            if titled_ans != ans_sent and _sent_not_in_bench(titled_ans):
                                pairs_by_split[sp].append(
                                    PairSample(
                                        query=q,
                                        candidate=titled_ans,
                                        rel_label=1,
                                        ans_label=1,
                                        lex_features=extract_pair_lexical_features(q, titled_ans),
                                        doc_id=did,
                                        split=sp,
                                        pair_type="en_sent_pos_ans",
                                        lang="en",
                                    )
                                )
                        # 1-2 same-paragraph non-answer hard negatives (rel=1, ans=0), prioritizing hardest overlap first
                        ranked_non_ans = sorted(
                            enumerate(non_ans_sents),
                            key=lambda item: (len(q_toks & _content_token_set(item[1])), -item[0]),
                            reverse=True,
                        )
                        for _idx_na, na_sent in ranked_non_ans[:2]:
                            pairs_by_split[sp].append(
                                PairSample(
                                    query=q,
                                    candidate=na_sent,
                                    rel_label=1,
                                    ans_label=0,
                                    lex_features=extract_pair_lexical_features(q, na_sent),
                                    doc_id=did,
                                    split=sp,
                                    pair_type="en_sent_neg_same_para",
                                    lang="en",
                                )
                            )
                        # 1 same-doc distractor-section sentence (rel=0, ans=0)
                        for ni in d["neg_idxs"][:2]:
                            dist_sents = [
                                s.strip()
                                for s in _SENT_SPLIT_RE.split(secs[ni][1].strip())
                                if len(s.strip()) >= 20 and _sent_not_in_bench(s.strip())
                            ]
                            if dist_sents:
                                dist_s = dist_sents[0]
                                pairs_by_split[sp].append(
                                    PairSample(
                                        query=q,
                                        candidate=dist_s,
                                        rel_label=0,
                                        ans_label=0,
                                        lex_features=extract_pair_lexical_features(q, dist_s),
                                        doc_id=did,
                                        split=sp,
                                        pair_type="en_sent_neg_same_doc",
                                        lang="en",
                                    )
                                )
                                break

                # 7. Head 6 (v4.0) Polarity (Yes/No & Entailment) Samples from real multi-hop Yes/No QA
                if ans_norm in ("yes", "no"):
                    sup_indices: List[int] = []
                    for si_u in list(d["ans_idxs"]) + list(d["hop_idxs"]):
                        if si_u not in sup_indices:
                            sup_indices.append(si_u)
                    ev_blocks: List[str] = []
                    for si_u in sup_indices[:3]:
                        h2_u, para_u = secs[si_u]
                        ev_blocks.append(f"{h2_u}: {para_u[:340]}")
                    ev_joined = "\n".join(ev_blocks).strip()
                    if len(ev_joined) >= 40 and _row_overlaps_benchmark(
                        question=q, titles=[], doc_id=did, passages=[ev_joined], excl=excl
                    ) is None:
                        pol_lbl = 1 if ans_norm == "yes" else 0
                        polarity_by_split[sp].append(
                            PolaritySample(
                                query=q,
                                evidence=ev_joined,
                                label=pol_lbl,
                                doc_id=did,
                                split=sp,
                                lang="en",
                            )
                        )
                        # Paired NEUTRAL (insufficient/wrong-doc) example for calibrated abstention
                        neu_ev = ""
                        if d["neg_idxs"]:
                            h2_n, para_n = secs[d["neg_idxs"][0]]
                            neu_ev = f"{h2_n}: {para_n[:360]}"
                        else:
                            neu_ev = _pick_cross_doc_neg()[:400]
                        if len(neu_ev) >= 40 and _row_overlaps_benchmark(
                            question=q, titles=[], doc_id=did, passages=[neu_ev], excl=excl
                        ) is None:
                            polarity_by_split[sp].append(
                                PolaritySample(
                                    query=q,
                                    evidence=neu_ev,
                                    label=2,
                                    doc_id=did,
                                    split=sp,
                                    lang="en",
                                )
                            )
                        # Partial-evidence NEUTRAL example: only 1 of the 2 comparison entities + distractor
                        # Teaches Head 6 NEVER to guess YES/NO when one entity is missing from retrieved chunks!
                        if len(sup_indices) >= 2 and d["neg_idxs"]:
                            h2_one, para_one = secs[sup_indices[0]]
                            h2_d, para_d = secs[d["neg_idxs"][0]]
                            partial_ev = f"{h2_one}: {para_one[:320]}\n{h2_d}: {para_d[:260]}"
                            if _row_overlaps_benchmark(
                                question=q, titles=[], doc_id=did, passages=[partial_ev], excl=excl
                            ) is None:
                                polarity_by_split[sp].append(
                                    PolaritySample(
                                        query=q,
                                        evidence=partial_ev,
                                        label=2,
                                        doc_id=did,
                                        split=sp,
                                        lang="en",
                                    )
                                )

                # 7b. Head 6 v5 Per-Claim EN Polarity Expansion (strictly from non-benchmark train/val sentences)
                en_pol_cap = 1500 if sp == "train" else 360
                if len(polarity_by_split[sp]) < en_pol_cap and ans_norm not in ("yes", "no") and d["ans_idxs"]:
                    h2_e, para_e = secs[d["ans_idxs"][0]]
                    en_sents = [s.strip() for s in _SENT_SPLIT_RE.split(para_e.strip()) if 35 <= len(s.strip()) <= 260]
                    for es in en_sents[:1]:
                        m_en_is = re.match(
                            r"^([A-Z][A-Za-z0-9\-'\s]{2,42}?)\s+(is|was|are|were)\s+(a|an|the)?\s*([^.,;]{8,90})[.,;]",
                            es,
                        )
                        if not m_en_is:
                            continue
                        e_subj, e_verb, e_art, e_pred = (
                            m_en_is.group(1).strip(),
                            m_en_is.group(2).strip(),
                            (m_en_is.group(3) or "").strip(),
                            m_en_is.group(4).strip(),
                        )
                        if any(nw in e_pred.lower().split() for nw in ("not", "never", "no")):
                            continue
                        art_sp = f"{e_art} " if e_art else ""
                        q_en_yes = f"{e_verb.capitalize()} {e_subj} {art_sp}{e_pred}?"
                        if _row_overlaps_benchmark(question=q_en_yes, titles=[], doc_id=did, passages=[es], excl=excl) is None:
                            polarity_by_split[sp].append(PolaritySample(q_en_yes, es, 1, did, sp, "en"))
                            # Hard NO via explicit negation in evidence or year/number perturbation
                            en_nums = re.findall(r"\b(?:18|19|20)\d{2}\b|\b\d+(?:\.\d+)?\b", e_pred)
                            if en_nums:
                                orig_en = en_nums[0]
                                fake_en = str(int(orig_en) + 17) if orig_en.isdigit() else f"{float(orig_en) + 11.5:.1f}"
                                q_en_no = f"{e_verb.capitalize()} {e_subj} {art_sp}{e_pred.replace(orig_en, fake_en, 1)}?"
                                polarity_by_split[sp].append(PolaritySample(q_en_no, es, 0, did, sp, "en"))
                            else:
                                neg_ev = f"{e_subj} {e_verb} not {art_sp}{e_pred}."
                                polarity_by_split[sp].append(PolaritySample(q_en_yes, neg_ev, 0, did, sp, "en"))
                            # Paired NEUTRAL from another section/doc
                            if d["neg_idxs"]:
                                _h2n, p_neg = secs[d["neg_idxs"][0]]
                                if len(p_neg) >= 40:
                                    polarity_by_split[sp].append(PolaritySample(q_en_yes, p_neg[:320], 2, did, sp, "en"))

                # 6. Head 5 (v3.0) Extractive Sub-Span Sample from exact verbatim answer substring
                ans_raw = d["answer"].strip()
                if ans_norm not in ("yes", "no") and 2 <= len(ans_raw) <= 120:
                    q_toks_sp = _content_token_set(q)
                    best_span_ctx: Optional[str] = None
                    best_span_key = (-1, -1)
                    ans_pat = re.compile(re.escape(ans_raw), flags=re.IGNORECASE)
                    for pi in d["ans_idxs"][:2]:
                        _h2_p, para_p = secs[pi]
                        sents_p = [
                            s.strip()
                            for s in _SENT_SPLIT_RE.split(para_p.strip())
                            if len(s.strip()) >= 12
                        ]
                        for s_idx, s_txt in enumerate(sents_p):
                            if not ans_pat.search(s_txt):
                                continue
                            s_ov = len(q_toks_sp & _content_token_set(s_txt))
                            # Mix single-sentence and 2-sentence context (<= 480 chars) around answer sentence
                            ctx_cand = s_txt
                            if rng.random() < 0.50:
                                if s_idx + 1 < len(sents_p) and len(s_txt) + 1 + len(sents_p[s_idx + 1]) <= 470:
                                    ctx_cand = f"{s_txt} {sents_p[s_idx + 1]}"
                                elif s_idx > 0 and len(sents_p[s_idx - 1]) + 1 + len(s_txt) <= 470:
                                    ctx_cand = f"{sents_p[s_idx - 1]} {s_txt}"
                            key_s = (s_ov, -pi)
                            if key_s > best_span_key:
                                best_span_key = key_s
                                best_span_ctx = ctx_cand
                        if best_span_ctx is None and ans_pat.search(para_p):
                            best_span_ctx = para_p
                    if best_span_ctx is not None:
                        sp_sample = _make_span_sample(
                            q,
                            best_span_ctx,
                            ans_raw,
                            did,
                            sp,
                            "en",
                            excl=excl,
                            max_chars=480,
                        )
                        if sp_sample is not None:
                            spans_by_split[sp].append(sp_sample)
            else:
                # EN REFUSAL sample: query vs unrelated document paragraph(s)
                for h2, para in secs[:2]:
                    cand_txt = f"{h2}\n{para}"
                    pairs_by_split[sp].append(
                        PairSample(
                            query=q,
                            candidate=cand_txt,
                            rel_label=0,
                            ans_label=0,
                            lex_features=extract_pair_lexical_features(q, cand_txt),
                            doc_id=did,
                            split=sp,
                            pair_type="en_sft_refusal",
                            lang="en",
                        )
                    )

    # Also harvest extra Yes/No QA docs strictly for Head 6 polarity with watertight bidirectional H1/H2 disjointness
    train_h1_titles: Set[str] = {x["h1_norm"] for x in docs_by_split["train"]}
    train_h2_titles: Set[str] = {
        _norm_key(h2) for x in docs_by_split["train"] for h2, _ in x["sections"]
    } | train_h1_titles
    extra_yes_pool = [c for c in extra_yesno_qa if _norm_key(c["answer"]) == "yes"]
    extra_no_pool = [c for c in extra_yesno_qa if _norm_key(c["answer"]) == "no"]
    for cls_pool in (extra_yes_pool, extra_no_pool):
        n_val_cls = max(1, int(round(len(cls_pool) * val_ratio))) if len(cls_pool) >= 6 else 0
        val_added_cls = 0
        for d in cls_pool:
            item_h2s = {_norm_key(h2) for h2, _ in d["sections"]} | {d["h1_norm"]}
            hits_val = bool(item_h2s & val_h2_titles)
            hits_train = bool(item_h2s & train_h2_titles)
            if hits_val and hits_train:
                filter_stats["dropped_cross_split_h2_leak"] += 1
                continue
            if hits_val:
                sp = "val"
                val_h1_set.add(d["h1_norm"])
                val_h2_titles.update(item_h2s)
            elif hits_train:
                sp = "train"
                train_h2_titles.update(item_h2s)
            elif val_added_cls < n_val_cls:
                sp = "val"
                val_added_cls += 1
                val_h1_set.add(d["h1_norm"])
                val_h2_titles.update(item_h2s)
            else:
                sp = "train"
                train_h2_titles.update(item_h2s)
            q = d["question"]
            did = d["doc_id"]
            secs = d["sections"]
            ans_norm = _norm_key(d["answer"])
            sup_indices: List[int] = []
            for si_u in list(d["ans_idxs"]) + list(d["hop_idxs"]):
                if si_u not in sup_indices:
                    sup_indices.append(si_u)
            ev_blocks = [f"{secs[si_u][0]}: {secs[si_u][1][:340]}" for si_u in sup_indices[:3]]
            ev_joined = "\n".join(ev_blocks).strip()
            if len(ev_joined) < 40:
                continue
            if _row_overlaps_benchmark(question=q, titles=[], doc_id=did, passages=[ev_joined], excl=excl) is not None:
                continue
            doc_ids_by_split[sp].add(did)
            titles_by_split[sp].add(d["h1"])
            polarity_by_split[sp].append(
                PolaritySample(q, ev_joined, 1 if ans_norm == "yes" else 0, did, sp, "en")
            )
            if d["neg_idxs"]:
                h2_n, para_n = secs[d["neg_idxs"][0]]
                neu_ev = f"{h2_n}: {para_n[:360]}"
                if len(neu_ev) >= 40 and _row_overlaps_benchmark(question=q, titles=[], doc_id=did, passages=[neu_ev], excl=excl) is None:
                    polarity_by_split[sp].append(PolaritySample(q, neu_ev, 2, did, sp, "en"))
                if len(sup_indices) >= 2:
                    h2_one, para_one = secs[sup_indices[0]]
                    partial_ev = f"{h2_one}: {para_one[:320]}\n{h2_n}: {para_n[:260]}"
                    if _row_overlaps_benchmark(question=q, titles=[], doc_id=did, passages=[partial_ev], excl=excl) is None:
                        polarity_by_split[sp].append(PolaritySample(q, partial_ev, 2, did, sp, "en"))

    return {
        "pairs_by_split": pairs_by_split,
        "contrastive_by_split": contrastive_by_split,
        "spans_by_split": spans_by_split,
        "polarity_by_split": polarity_by_split,
        "docs_by_split": docs_by_split,
        "doc_ids_by_split": doc_ids_by_split,
        "titles_by_split": titles_by_split,
        "filter_stats": filter_stats,
    }


_VI_FACT_CLAUSE_RE = re.compile(
    r"^([A-ZÀ-Ỹ0-9][^,.;:\n]{3,55}?)\s+(là|gồm|bao gồm|sử dụng|hỗ trợ|đạt|cho phép|quy định|tích hợp|chạy)\s+([^.;!\n]{8,110})",
)
_VI_NEG_CLAUSE_RE = re.compile(
    r"^([A-ZÀ-Ỹ0-9][^,.;:\n]{3,55}?)\s+(không|chưa|không được|không sử dụng|không hỗ trợ|không cần|cấm)\s+([^.;!\n]{8,100})",
)


def _build_vi_polarity_samples(
    passages_by_split: Dict[str, List[Tuple[str, str]]],
    excl: Dict[str, Any],
    rng: random.Random,
    *,
    max_per_split: Dict[str, int] = None,
) -> Dict[str, List[PolaritySample]]:
    """
    Construct grounded, zero-leakage Vietnamese Yes/No/Neutral polarity samples strictly from
    each split's own non-benchmark Vietnamese passages (`passages_by_split`).
    """
    if max_per_split is None:
        max_per_split = {"train": 1500, "val": 360}
    out: Dict[str, List[PolaritySample]] = {"train": [], "val": []}

    for sp in ("train", "val"):
        pool = list(passages_by_split.get(sp) or [])
        if not pool:
            continue
        rng.shuffle(pool)
        yes_items: List[PolaritySample] = []
        no_items: List[PolaritySample] = []
        neu_items: List[PolaritySample] = []
        seen_q: Set[str] = set()
        per_class_cap = max(12, max_per_split.get(sp, 60) // 3)

        # Collect factual clauses and explicit negation clauses from split's own passages
        pos_clauses: List[Tuple[str, str, str, str, str]] = []
        for did, para in pool:
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if 25 <= len(s.strip()) <= 280]
            for sent in sents:
                m_neg = _VI_NEG_CLAUSE_RE.match(sent)
                if m_neg and len(no_items) < per_class_cap:
                    subj, _neg_w, pred = m_neg.group(1).strip(), m_neg.group(2).strip(), m_neg.group(3).strip()
                    q_no = _nfc(f"{subj} có {pred} không?")
                    qn = _norm_key(q_no)
                    if qn not in seen_q and _row_overlaps_benchmark(
                        question=q_no, titles=[], doc_id=did, passages=[sent], excl=excl
                    ) is None:
                        seen_q.add(qn)
                        no_items.append(PolaritySample(q_no, sent, 0, did, sp, "vi"))
                    continue

                m_pos = _VI_FACT_CLAUSE_RE.match(sent)
                if m_pos:
                    subj, verb, pred = m_pos.group(1).strip(), m_pos.group(2).strip(), m_pos.group(3).strip()
                    if any(nw in pred.lower().split() for nw in ("không", "chưa", "cấm")):
                        continue
                    pos_clauses.append((did, sent, subj, verb, pred))

        rng.shuffle(pos_clauses)
        for idx_c, (did, sent, subj, verb, pred) in enumerate(pos_clauses):
            if len(yes_items) < per_class_cap:
                q_yes = _nfc(f"Có phải {subj} {verb} {pred} không?") if idx_c % 2 == 0 else _nfc(f"{subj} có {verb} {pred} không?")
                qn = _norm_key(q_yes)
                if qn not in seen_q and _row_overlaps_benchmark(
                    question=q_yes, titles=[], doc_id=did, passages=[sent], excl=excl
                ) is None:
                    seen_q.add(qn)
                    yes_items.append(PolaritySample(q_yes, sent, 1, did, sp, "vi"))

                    # Paired NEUTRAL example using a different doc in the SAME split
                    if len(neu_items) < per_class_cap:
                        other_docs = [p_txt for o_did, p_txt in pool if o_did != did and len(p_txt) >= 40]
                        if other_docs:
                            dist_txt = rng.choice(other_docs)[:360]
                            if _row_overlaps_benchmark(
                                question=q_yes, titles=[], doc_id=did, passages=[dist_txt], excl=excl
                            ) is None:
                                neu_items.append(PolaritySample(q_yes, dist_txt, 2, did, sp, "vi"))

            # Build contradiction NO sample via numeric/attribute swap or 2-entity mismatch
            if len(no_items) < per_class_cap:
                # 1) Numeric contradiction inside same sentence
                nums = re.findall(r"\b\d+(?:[.,]\d+)?\b", pred)
                if nums:
                    orig_n = nums[0]
                    try:
                        val_f = float(orig_n.replace(",", "."))
                        fake_n = str(int(val_f * 2 + 7)) if orig_n.isdigit() else f"{val_f + 13.5:.1f}"
                    except ValueError:
                        fake_n = "999"
                    wrong_pred = pred.replace(orig_n, fake_n, 1)
                    q_cno = _nfc(f"{subj} có {verb} {wrong_pred} không?")
                    qn = _norm_key(q_cno)
                    if qn not in seen_q and _row_overlaps_benchmark(
                        question=q_cno, titles=[], doc_id=did, passages=[sent], excl=excl
                    ) is None:
                        seen_q.add(qn)
                        no_items.append(PolaritySample(q_cno, sent, 0, did, sp, "vi"))
                        continue

                # 2) 2-entity compare contradiction ("A và B có cùng <pred_A> không?")
                if idx_c + 1 < len(pos_clauses):
                    did2, sent2, subj2, _v2, pred2 = pos_clauses[idx_c + 1]
                    if _norm_key(subj2) != _norm_key(subj) and _norm_key(pred2) != _norm_key(pred):
                        q_cmp = _nfc(f"{subj} và {subj2} có đều {verb} {pred} không?")
                        ev_cmp = f"{sent}\n{sent2}"
                        qn = _norm_key(q_cmp)
                        if qn not in seen_q and _row_overlaps_benchmark(
                            question=q_cmp, titles=[], doc_id=did, passages=[ev_cmp], excl=excl
                        ) is None:
                            seen_q.add(qn)
                            no_items.append(PolaritySample(q_cmp, ev_cmp, 0, did, sp, "vi"))

        combined = yes_items + no_items + neu_items
        rng.shuffle(combined)
        out[sp] = combined
    return out


def _build_doc_router_episodes_for_pool(
    *,
    queries: Sequence[Tuple[str, str]],  # (query, gold_doc_id)
    doc_catalog: Dict[str, Tuple[List[str], List[str]]],  # doc_id -> (texts, headings)
    lang: str,
    split: str,
    rng: random.Random,
    num_candidates: int = 10,
    max_chunks_per_doc: int = 6,
) -> List[DocRouterEpisode]:
    """Build multi-doc routing episodes (1 gold + hard lexical BM25 + random distractors)."""
    doc_ids = sorted(doc_catalog.keys())
    if len(doc_ids) < 2 or not queries:
        return []

    id_to_idx = {did: i for i, did in enumerate(doc_ids)}
    full_texts: List[str] = []
    trimmed_catalog: Dict[str, Tuple[List[str], List[str]]] = {}
    for did in doc_ids:
        txts, hds = doc_catalog[did]
        # Keep representative chunks (up to max_chunks_per_doc, evenly spread if long)
        if len(txts) > max_chunks_per_doc:
            step = len(txts) / max_chunks_per_doc
            picks = [min(len(txts) - 1, int(i * step)) for i in range(max_chunks_per_doc)]
            txts_s = [txts[p] for p in picks]
            hds_s = [hds[p] if p < len(hds) else "" for p in picks]
        else:
            txts_s = list(txts)
            hds_s = [hds[i] if i < len(hds) else "" for i in range(len(txts))]
        trimmed_catalog[did] = (txts_s, hds_s)
        full_texts.append(" ".join(hds_s) + " " + " ".join(txts_s))

    bm25 = _MiniBM25(full_texts)
    eff_k = min(num_candidates, len(doc_ids))
    episodes: List[DocRouterEpisode] = []

    for q, gold_did in queries:
        gold_idx = id_to_idx.get(gold_did)
        if gold_idx is None:
            continue
        bm25_scores = bm25.score_query(q)
        # Rank non-gold docs by BM25 score descending to get genuine lexical hard distractors
        ranked_others = sorted(
            ((bm25_scores.get(i, 0.0), i) for i in range(len(doc_ids)) if i != gold_idx),
            key=lambda x: x[0],
            reverse=True,
        )
        n_neg = eff_k - 1
        n_hard = min(max(1, n_neg // 2), len(ranked_others))
        hard_idxs = [idx for _sc, idx in ranked_others[:n_hard]]
        rem_pool = [idx for _sc, idx in ranked_others[n_hard:]]
        n_rand = min(n_neg - len(hard_idxs), len(rem_pool))
        rand_idxs = rng.sample(rem_pool, n_rand) if n_rand > 0 else []

        cand_idxs = [gold_idx] + hard_idxs + rand_idxs
        rng.shuffle(cand_idxs)

        cands: List[DocRouterCandidate] = []
        for ci in cand_idxs:
            did = doc_ids[ci]
            txts_s, hds_s = trimmed_catalog[did]
            cands.append(
                DocRouterCandidate(
                    doc_id=did,
                    texts=txts_s,
                    headings=hds_s,
                    bm25_score=float(bm25_scores.get(ci, 0.0)),
                    is_gold=1 if ci == gold_idx else 0,
                )
            )
        episodes.append(
            DocRouterEpisode(
                query=q,
                lang=lang,
                split=split,
                gold_doc_id=gold_did,
                candidates=cands,
            )
        )
    return episodes


def build_datasets(
    *,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
    include_vi_qa: bool = False,
    vi_qa_dir: Optional[Path] = None,
    vi_qa_max_train_pairs: int = 8000,
    vi_qa_max_val_pairs: int = 1600,
    include_sft_en: bool = True,
    sft_max_qa_docs: int = 2200,
    sft_max_refusal_docs: int = 550,
    doc_router_k: int = 20,
) -> Dict[str, Any]:
    """
    Build doc-disjoint Train & Val datasets for ALL 5 Homegrown AI v3.0 Heads:
      - Head 1 v3 (`contrastive_train`, `contrastive_val`)
      - Head 2    (`structure_train`, `structure_val`)
      - Head 3 v3 (`pairs_train`, `pairs_val`)
      - Head 4 v3 (`doc_router_train`, `doc_router_val` — K=20 harder episodes)
      - Head 5    (`spans_train`, `spans_val` — extractive sub-span pointer)
    with strict programmatic zero-leakage verification against all 4 benchmark files + 5 corpus MDs.
    """
    rng = random.Random(seed)
    excl = load_benchmark_exclusion_index(repo_root)

    struct_by_split: Dict[str, List[StructureSample]] = {"train": [], "val": []}
    pairs_by_split: Dict[str, List[PairSample]] = {"train": [], "val": []}
    vi_sent_pairs_by_split: Dict[str, List[PairSample]] = {"train": [], "val": []}
    spans_by_split: Dict[str, List[SpanSample]] = {"train": [], "val": []}
    passages_by_split: Dict[str, List[Tuple[str, str]]] = {"train": [], "val": []}
    doc_ids_by_split: Dict[str, Set[str]] = {"train": set(), "val": set()}
    vi_doc_catalog_by_split: Dict[str, Dict[str, Tuple[List[str], List[str]]]] = {"train": {}, "val": {}}
    all_titles_checked: Set[str] = set()

    # 1. Real workspace documents (strictly outside tests/)
    for entry in REAL_DOC_MANIFEST:
        fpath = repo_root / entry["rel_path"]
        doc_id = entry["doc_id"]
        split = entry["split"]
        kind = entry["kind"]
        if not fpath.exists():
            continue

        if kind == "pdf":
            s_items, blocks = extract_pdf_structure_samples(fpath, doc_id, split, rng=rng)
        elif kind == "docx":
            s_items, blocks = extract_docx_structure_samples(fpath, doc_id, split)
        elif kind == "md":
            s_items, blocks = extract_md_structure_samples(fpath, doc_id, split)
        else:
            continue

        doc_ids_by_split[split].add(doc_id)
        struct_by_split[split].extend(s_items)
        txts_doc: List[str] = []
        hds_doc: List[str] = []
        for sec, blk in blocks:
            blk_c = _nfc(blk)
            sec_c = _nfc(sec)
            passages_by_split[split].append((doc_id, blk_c))
            if len(blk_c) >= 25 and _norm_key(sec_c) not in excl["titles"]:
                txts_doc.append(blk_c)
                hds_doc.append(sec_c)
        if txts_doc:
            vi_doc_catalog_by_split[split][doc_id] = (txts_doc, hds_doc)

        doc_pairs = _extract_real_doc_pairs(
            doc_id,
            split,
            blocks,
            rng=rng,
            max_positives=90 if len(blocks) > 40 else 20,
        )
        pairs_by_split[split].extend(doc_pairs)
        vi_sent_pairs_by_split[split].extend(
            _extract_vi_sentence_pairs(
                doc_id,
                split,
                blocks,
                excl=excl,
                max_groups=35 if len(blocks) > 40 else 15,
            )
        )
        spans_by_split[split].extend(
            _extract_vi_real_doc_span_samples(
                doc_id,
                split,
                blocks,
                excl=excl,
                rng=rng,
                max_samples=45 if len(blocks) > 40 else 20,
            )
        )

    # 2. Doc-disjoint Vietnamese/bilingual synthetic structured documents
    for spec in _SYNTHETIC_TRAIN_DOMAINS:
        doc_ids_by_split["train"].add(spec["doc_id"])
        s_items, blocks, syn_pairs = _build_synthetic_doc(spec, "train", rng)
        struct_by_split["train"].extend(s_items)
        pairs_by_split["train"].extend(syn_pairs)
        vi_sent_pairs_by_split["train"].extend(_build_synthetic_sentence_pairs(spec, "train"))
        spans_by_split["train"].extend(_build_synthetic_span_samples(spec, "train", rng, excl=excl))
        txts_doc = []
        hds_doc = []
        for sec, blk in blocks:
            blk_c = _nfc(blk)
            passages_by_split["train"].append((spec["doc_id"], blk_c))
            if len(blk_c) >= 25:
                txts_doc.append(blk_c)
                hds_doc.append(_nfc(sec))
        if txts_doc:
            vi_doc_catalog_by_split["train"][spec["doc_id"]] = (txts_doc, hds_doc)

    for spec in _SYNTHETIC_VAL_DOMAINS:
        doc_ids_by_split["val"].add(spec["doc_id"])
        s_items, blocks, syn_pairs = _build_synthetic_doc(spec, "val", rng)
        struct_by_split["val"].extend(s_items)
        pairs_by_split["val"].extend(syn_pairs)
        vi_sent_pairs_by_split["val"].extend(_build_synthetic_sentence_pairs(spec, "val"))
        spans_by_split["val"].extend(_build_synthetic_span_samples(spec, "val", rng, excl=excl))
        txts_doc = []
        hds_doc = []
        for sec, blk in blocks:
            blk_c = _nfc(blk)
            passages_by_split["val"].append((spec["doc_id"], blk_c))
            if len(blk_c) >= 25:
                txts_doc.append(blk_c)
                hds_doc.append(_nfc(sec))
        if txts_doc:
            vi_doc_catalog_by_split["val"][spec["doc_id"]] = (txts_doc, hds_doc)

    # 3. Optional external Vietnamese QA datasets
    vi_qa_counts = {"train": 0, "val": 0}
    if include_vi_qa:
        ext_dir = Path(vi_qa_dir) if vi_qa_dir is not None else (repo_root / "data" / "external_vi_qa")
        ext_train = _load_external_vi_qa_pairs(ext_dir, "train", max_pairs=vi_qa_max_train_pairs, rng=rng)
        ext_val = _load_external_vi_qa_pairs(ext_dir, "val", max_pairs=vi_qa_max_val_pairs, rng=rng)
        pairs_by_split["train"].extend(ext_train)
        pairs_by_split["val"].extend(ext_val)
        for p in ext_train:
            doc_ids_by_split["train"].add(p.doc_id)
        for p in ext_val:
            doc_ids_by_split["val"].add(p.doc_id)
        vi_qa_counts = {"train": len(ext_train), "val": len(ext_val)}

    # Build VI Contrastive samples & VI DocRouter episodes before adding EN SFT corpus
    contrastive_by_split: Dict[str, List[ContrastiveSample]] = {"train": [], "val": []}
    doc_router_by_split: Dict[str, List[DocRouterEpisode]] = {"train": [], "val": []}

    for sp in ("train", "val"):
        # Map query -> same-doc negative if present
        neg_by_q: Dict[str, str] = {}
        for p in pairs_by_split[sp]:
            if p.pair_type == "neg_same_doc" and p.query not in neg_by_q:
                neg_by_q[p.query] = p.candidate
        sp_passages = passages_by_split[sp]
        vi_router_qs: List[Tuple[str, str]] = []
        seen_router_q: Set[str] = set()

        for p in pairs_by_split[sp]:
            if p.rel_label == 1 and p.ans_label == 1:
                hneg = neg_by_q.get(p.query)
                if not hneg and sp_passages:
                    for _ in range(12):
                        cdid, ctxt = sp_passages[rng.randrange(len(sp_passages))]
                        if cdid != p.doc_id and len(ctxt) >= 25:
                            hneg = ctxt
                            break
                if hneg:
                    contrastive_by_split[sp].append(
                        ContrastiveSample(
                            query=p.query,
                            pos_text=p.candidate,
                            hard_neg_text=hneg,
                            lang="vi",
                            doc_id=p.doc_id,
                            split=sp,
                            pair_type=p.pair_type,
                        )
                    )
                qn = _norm_key(p.query)
                if p.doc_id in vi_doc_catalog_by_split[sp] and qn not in seen_router_q:
                    seen_router_q.add(qn)
                    vi_router_qs.append((p.query, p.doc_id))

        vi_eps = _build_doc_router_episodes_for_pool(
            queries=vi_router_qs,
            doc_catalog=vi_doc_catalog_by_split[sp],
            lang="vi",
            split=sp,
            rng=rng,
            num_candidates=doc_router_k,
            max_chunks_per_doc=8,
        )
        doc_router_by_split[sp].extend(vi_eps)
        # Append VI sentence-level answer-span pairs AFTER Head 1 / Head 4 construction
        # so Head 1 & Head 4 datasets stay 100% untouched from v2.0.
        pairs_by_split[sp].extend(vi_sent_pairs_by_split[sp])

    # 4. Leak-free EN corpus parsed from `data/struct_hope_bin/sft_train.jsonl`
    polarity_by_split: Dict[str, List[PolaritySample]] = {"train": [], "val": []}
    vi_pol = _build_vi_polarity_samples(passages_by_split, excl, rng)
    for sp in ("train", "val"):
        polarity_by_split[sp].extend(vi_pol[sp])

    sft_filter_stats: Dict[str, int] = {}
    if include_sft_en:
        sft_en = _load_sft_en_corpus(
            repo_root,
            excl,
            rng,
            max_qa_docs=sft_max_qa_docs,
            max_refusal_docs=sft_max_refusal_docs,
            val_ratio=0.15,
        )
        sft_filter_stats = sft_en["filter_stats"]
        for sp in ("train", "val"):
            pairs_by_split[sp].extend(sft_en["pairs_by_split"][sp])
            contrastive_by_split[sp].extend(sft_en["contrastive_by_split"][sp])
            spans_by_split[sp].extend(sft_en["spans_by_split"][sp])
            polarity_by_split[sp].extend(sft_en["polarity_by_split"][sp])
            doc_ids_by_split[sp].update(sft_en["doc_ids_by_split"][sp])
            all_titles_checked.update(sft_en["titles_by_split"][sp])

            # Build EN DocRouter episodes strictly within this split's QA docs
            en_doc_catalog: Dict[str, Tuple[List[str], List[str]]] = {}
            en_router_qs: List[Tuple[str, str]] = []
            for d in sft_en["docs_by_split"][sp]:
                txts = [para for _h2, para in d["sections"]]
                hds = [h2 for h2, _para in d["sections"]]
                if txts:
                    en_doc_catalog[d["doc_id"]] = (txts, hds)
                    if d["task"] == "QA":
                        en_router_qs.append((d["question"], d["doc_id"]))
            en_eps = _build_doc_router_episodes_for_pool(
                queries=en_router_qs,
                doc_catalog=en_doc_catalog,
                lang="en",
                split=sp,
                rng=rng,
                num_candidates=doc_router_k,
                max_chunks_per_doc=6,
            )
            doc_router_by_split[sp].extend(en_eps)

    # Strict cross-split doc_id disjointness assertion
    overlap_docs = doc_ids_by_split["train"] & doc_ids_by_split["val"]
    if overlap_docs:
        raise RuntimeError(f"Doc-ID leakage detected between train and val: {sorted(overlap_docs)}")

    # Deduplicate within-split and cross-split normalized texts in Head 2
    def _dedup_struct(items: List[StructureSample], banned: Set[str]) -> List[StructureSample]:
        seen: Set[str] = set()
        out: List[StructureSample] = []
        for s in items:
            k = normalize_vi_ascii(s.text)
            if not k or k in banned or k in seen:
                continue
            seen.add(k)
            out.append(s)
        return out

    struct_by_split["val"] = _dedup_struct(struct_by_split["val"], set())
    val_struct_norm = {normalize_vi_ascii(s.text) for s in struct_by_split["val"]}
    struct_by_split["train"] = _dedup_struct(struct_by_split["train"], val_struct_norm)

    # Deduplicate cross-split exact normalized queries across Head 1, Head 3, Head 4, Head 5, Head 6
    val_q_norm = (
        {_norm_key(p.query) for p in pairs_by_split["val"]}
        | {_norm_key(c.query) for c in contrastive_by_split["val"]}
        | {_norm_key(ep.query) for ep in doc_router_by_split["val"]}
        | {_norm_key(sp_item.query) for sp_item in spans_by_split["val"]}
        | {_norm_key(pol_item.query) for pol_item in polarity_by_split["val"]}
    )
    pairs_by_split["train"] = [p for p in pairs_by_split["train"] if _norm_key(p.query) not in val_q_norm]
    contrastive_by_split["train"] = [c for c in contrastive_by_split["train"] if _norm_key(c.query) not in val_q_norm]
    doc_router_by_split["train"] = [ep for ep in doc_router_by_split["train"] if _norm_key(ep.query) not in val_q_norm]
    spans_by_split["train"] = [sp_item for sp_item in spans_by_split["train"] if _norm_key(sp_item.query) not in val_q_norm]
    polarity_by_split["train"] = [pol_item for pol_item in polarity_by_split["train"] if _norm_key(pol_item.query) not in val_q_norm]

    oos_by_split = {
        "train": [_nfc(q) for q in OOS_QUERIES_TRAIN],
        "val": [_nfc(q) for q in OOS_QUERIES_VAL],
    }

    # Strict programmatic Zero-Leakage Audit against ALL 4 benchmark files + 5 corpus MDs
    leakage_audit = audit_zero_leakage(
        excl=excl,
        pairs=pairs_by_split["train"] + pairs_by_split["val"],
        contrastive=contrastive_by_split["train"] + contrastive_by_split["val"],
        episodes=doc_router_by_split["train"] + doc_router_by_split["val"],
        spans=spans_by_split["train"] + spans_by_split["val"],
        polarity=polarity_by_split["train"] + polarity_by_split["val"],
        oos_queries=oos_by_split["train"] + oos_by_split["val"],
        doc_ids=sorted(doc_ids_by_split["train"] | doc_ids_by_split["val"]),
        titles=sorted(all_titles_checked),
        sft_filter_stats=sft_filter_stats,
    )

    return {
        "structure_train": struct_by_split["train"],
        "structure_val": struct_by_split["val"],
        "contrastive_train": contrastive_by_split["train"],
        "contrastive_val": contrastive_by_split["val"],
        "pairs_train": pairs_by_split["train"],
        "pairs_val": pairs_by_split["val"],
        "doc_router_train": doc_router_by_split["train"],
        "doc_router_val": doc_router_by_split["val"],
        "spans_train": spans_by_split["train"],
        "spans_val": spans_by_split["val"],
        "polarity_train": polarity_by_split["train"],
        "polarity_val": polarity_by_split["val"],
        "passages_by_split": passages_by_split,
        "oos_queries_by_split": oos_by_split,
        "doc_ids_by_split": {
            "train": sorted(doc_ids_by_split["train"]),
            "val": sorted(doc_ids_by_split["val"]),
        },
        "external_vi_qa_pairs": vi_qa_counts,
        "leakage_audit": leakage_audit,
    }


def mine_oos_hard_negatives(
    oos_queries: Sequence[str],
    passages: Sequence[Tuple[str, str]],
    query_vecs: np.ndarray,
    passage_vecs: np.ndarray,
    split: str,
    *,
    top_k: int = 3,
    include_unigram_collision: bool = True,
) -> List[PairSample]:
    """
    Pair each out-of-scope refusal query with the top-K highest cosine passages in the SAME split,
    plus (for short queries) up to 2 unigram-collision / zero-bigram passages so Head 3 learns
    not to accept short VI compound OOS queries when generic unigrams collide.
    """
    if len(oos_queries) == 0 or len(passages) == 0:
        return []
    sims = np.matmul(query_vecs, passage_vecs.T)  # [Q, P]
    k = min(int(top_k), len(passages))
    out: List[PairSample] = []

    passage_tok_sets: Optional[List[Set[str]]] = None
    if include_unigram_collision:
        passage_tok_sets = [set(_WORD_RE.findall(normalize_vi_ascii(p[1]))) for p in passages]

    for qi, q in enumerate(oos_queries):
        row = sims[qi]
        top_idx = np.argpartition(-row, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        picked: Set[int] = set()
        for pi in top_idx:
            pii = int(pi)
            picked.add(pii)
            doc_id, cand = passages[pii]
            out.append(
                PairSample(
                    query=_nfc(q),
                    candidate=_nfc(cand),
                    rel_label=0,
                    ans_label=0,
                    lex_features=extract_pair_lexical_features(q, cand),
                    doc_id=doc_id,
                    split=split,
                    pair_type="neg_oos_hard",
                    lang="vi",
                )
            )
        # For short queries (<= 6 words), also mine passages with unigram collision (token_cov > 0) & bigram_cov == 0
        if include_unigram_collision and passage_tok_sets is not None and len(q.split()) <= 6:
            q_toks = _content_token_set(q)
            if q_toks:
                coll_cands: List[Tuple[float, int]] = []
                for pi, pset in enumerate(passage_tok_sets):
                    if pi in picked:
                        continue
                    ov = len(q_toks & pset) / max(len(q_toks), 1)
                    if ov > 0.0:
                        coll_cands.append((ov + 0.5 * float(row[pi]), pi))
                coll_cands.sort(key=lambda x: x[0], reverse=True)
                added = 0
                for _sc, pi in coll_cands[:15]:
                    doc_id, cand = passages[pi]
                    lex = extract_pair_lexical_features(q, cand)
                    if lex[0] > 0.0 and lex[1] == 0.0 and lex[2] == 0.0:
                        out.append(
                            PairSample(
                                query=_nfc(q),
                                candidate=_nfc(cand),
                                rel_label=0,
                                ans_label=0,
                                lex_features=lex,
                                doc_id=doc_id,
                                split=split,
                                pair_type="neg_oos_hard",
                                lang="vi",
                            )
                        )
                        added += 1
                        if added >= 2:
                            break
    return out


def export_audit_jsonl(
    datasets: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Path]:
    """Export minimal NFC JSONL files for `lab_cli.py leakage` auditing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    def _dump(name: str, rows: List[Dict[str, Any]]) -> Path:
        p = out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[name] = p
        return p

    _dump(
        "head2_train",
        [{"text": s.text, "label": s.label, "doc_id": s.doc_id} for s in datasets["structure_train"]],
    )
    _dump(
        "head2_val",
        [{"text": s.text, "label": s.label, "doc_id": s.doc_id} for s in datasets["structure_val"]],
    )
    _dump(
        "head3_train",
        [
            {"query": p.query, "text": p.candidate, "doc_id": p.doc_id, "rel": p.rel_label, "ans": p.ans_label}
            for p in datasets["pairs_train"]
        ]
        + [{"query": q, "text": q, "doc_id": "oos_train"} for q in datasets["oos_queries_by_split"]["train"]],
    )
    _dump(
        "head3_val",
        [
            {"query": p.query, "text": p.candidate, "doc_id": p.doc_id, "rel": p.rel_label, "ans": p.ans_label}
            for p in datasets["pairs_val"]
        ]
        + [{"query": q, "text": q, "doc_id": "oos_val"} for q in datasets["oos_queries_by_split"]["val"]],
    )
    # Combined train+val queries for gold benchmark leakage audit
    all_queries = [
        {"query": p.query, "text": p.query, "doc_id": p.doc_id}
        for p in (datasets["pairs_train"] + datasets["pairs_val"])
    ] + [
        {"query": q, "text": q, "doc_id": f"oos_{sp}"}
        for sp, qs in datasets["oos_queries_by_split"].items()
        for q in qs
    ] + [
        {"query": s.text, "text": s.text, "doc_id": s.doc_id}
        for s in (datasets["structure_train"] + datasets["structure_val"])
    ]
    _dump("all_train_val_combined", all_queries)
    return paths


if __name__ == "__main__":
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser(description="Build and inspect doc-disjoint datasets.")
    ap.add_argument("--audit-dir", type=str, default=None, help="Optional directory to export JSONL for leakage audit.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-vi-qa", action="store_true", help="Include prepared UIT-ViQuAD2.0 + ViMQA Head 3 pairs.")
    ap.add_argument("--vi-qa-dir", type=str, default=str(REPO_ROOT / "data" / "external_vi_qa"))
    args = ap.parse_args()

    ds = build_datasets(seed=args.seed, include_vi_qa=args.include_vi_qa, vi_qa_dir=Path(args.vi_qa_dir))
    print(f"Doc IDs: train={len(ds['doc_ids_by_split']['train'])}, val={len(ds['doc_ids_by_split']['val'])}")
    print("Head 2 Train:", len(ds["structure_train"]), Counter(s.label for s in ds["structure_train"]))
    print("Head 2 Val:  ", len(ds["structure_val"]), Counter(s.label for s in ds["structure_val"]))
    print("Head 3 Train (pre-OOS):", len(ds["pairs_train"]), Counter((p.rel_label, p.ans_label) for p in ds["pairs_train"]))
    print("Head 3 Val   (pre-OOS):", len(ds["pairs_val"]), Counter((p.rel_label, p.ans_label) for p in ds["pairs_val"]))
    print("OOS queries: train=", len(ds["oos_queries_by_split"]["train"]), "val=", len(ds["oos_queries_by_split"]["val"]))

    if args.audit_dir:
        out_paths = export_audit_jsonl(ds, Path(args.audit_dir))
        print("Exported audit JSONLs:", {k: str(v) for k, v in out_paths.items()})
