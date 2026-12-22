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

import json
import random
import re
import unicodedata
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
    extract_layout_features,
    extract_pair_lexical_features,
    normalize_vi_ascii,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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
            # Prefer moderate overlap (0.05..0.55) so it's genuinely hard yet non-answering
            score = ov if ov <= 0.55 else (0.55 - (ov - 0.55))
            if score > best_ov:
                best_ov = score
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
            )
        )
    return out


def build_datasets(
    *,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
    include_vi_qa: bool = False,
    vi_qa_dir: Optional[Path] = None,
    vi_qa_max_train_pairs: int = 8000,
    vi_qa_max_val_pairs: int = 1600,
) -> Dict[str, Any]:
    """
    Build doc-disjoint Train & Val datasets for Head 2 (Structure) and Head 3 (Sentence/Refusal).

    Returns dict with keys:
      - `structure_train`: List[StructureSample]
      - `structure_val`:   List[StructureSample]
      - `pairs_train`:     List[PairSample]
      - `pairs_val`:       List[PairSample]
      - `passages_by_split`: {"train": List[(doc_id, text)], "val": List[(doc_id, text)]}
      - `oos_queries_by_split`: {"train": List[str], "val": List[str]}
      - `doc_ids_by_split`: {"train": List[str], "val": List[str]}
    """
    rng = random.Random(seed)
    struct_by_split: Dict[str, List[StructureSample]] = {"train": [], "val": []}
    pairs_by_split: Dict[str, List[PairSample]] = {"train": [], "val": []}
    passages_by_split: Dict[str, List[Tuple[str, str]]] = {"train": [], "val": []}
    doc_ids_by_split: Dict[str, Set[str]] = {"train": set(), "val": set()}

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
        for _sec, blk in blocks:
            passages_by_split[split].append((doc_id, _nfc(blk)))

        doc_pairs = _extract_real_doc_pairs(
            doc_id,
            split,
            blocks,
            rng=rng,
            max_positives=90 if len(blocks) > 40 else 20,
        )
        pairs_by_split[split].extend(doc_pairs)

    # 2. Doc-disjoint Vietnamese/bilingual synthetic structured documents
    for spec in _SYNTHETIC_TRAIN_DOMAINS:
        doc_ids_by_split["train"].add(spec["doc_id"])
        s_items, blocks, syn_pairs = _build_synthetic_doc(spec, "train", rng)
        struct_by_split["train"].extend(s_items)
        pairs_by_split["train"].extend(syn_pairs)
        for _sec, blk in blocks:
            passages_by_split["train"].append((spec["doc_id"], _nfc(blk)))

    for spec in _SYNTHETIC_VAL_DOMAINS:
        doc_ids_by_split["val"].add(spec["doc_id"])
        s_items, blocks, syn_pairs = _build_synthetic_doc(spec, "val", rng)
        struct_by_split["val"].extend(s_items)
        pairs_by_split["val"].extend(syn_pairs)
        for _sec, blk in blocks:
            passages_by_split["val"].append((spec["doc_id"], _nfc(blk)))

    # 3. Optional external Vietnamese QA datasets (UIT-ViQuAD2.0 + ViMQA prepared via scripts/prepare_vi_qa_datasets.py)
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

    # Deduplicate cross-split exact normalized queries in Head 3
    val_q_norm = {normalize_vi_ascii(p.query) for p in pairs_by_split["val"]}
    pairs_by_split["train"] = [
        p for p in pairs_by_split["train"] if normalize_vi_ascii(p.query) not in val_q_norm
    ]

    return {
        "structure_train": struct_by_split["train"],
        "structure_val": struct_by_split["val"],
        "pairs_train": pairs_by_split["train"],
        "pairs_val": pairs_by_split["val"],
        "passages_by_split": passages_by_split,
        "oos_queries_by_split": {
            "train": [_nfc(q) for q in OOS_QUERIES_TRAIN],
            "val": [_nfc(q) for q in OOS_QUERIES_VAL],
        },
        "doc_ids_by_split": {
            "train": sorted(doc_ids_by_split["train"]),
            "val": sorted(doc_ids_by_split["val"]),
        },
        "external_vi_qa_pairs": vi_qa_counts,
    }


def mine_oos_hard_negatives(
    oos_queries: Sequence[str],
    passages: Sequence[Tuple[str, str]],
    query_vecs: np.ndarray,
    passage_vecs: np.ndarray,
    split: str,
    *,
    top_k: int = 3,
) -> List[PairSample]:
    """
    Pair each out-of-scope refusal query with the top-K highest cosine passages in the SAME split.
    Calibrates Head 3 against the homegrown Struct-HOPE + local_hash cosine floor.
    """
    if len(oos_queries) == 0 or len(passages) == 0:
        return []
    # Cosine similarity matrix [Q, P] (vecs are already L2-normalized)
    sims = np.matmul(query_vecs, passage_vecs.T)  # [Q, P]
    k = min(int(top_k), len(passages))
    out: List[PairSample] = []
    for qi, q in enumerate(oos_queries):
        row = sims[qi]
        top_idx = np.argpartition(-row, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        for pi in top_idx:
            doc_id, cand = passages[int(pi)]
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
                )
            )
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
