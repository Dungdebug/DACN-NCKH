"""
Phase 1a — Hierarchical Document Structure Parser:
Document_ID -> Section_ID (by heading) -> Paragraph_ID (by paragraph breaks with ceiling split).

Supports PDF, DOCX, DOC, TXT, and Markdown files (reusing resilient extractors from webapp.doc_parser).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import re
import unicodedata

from webapp.doc_parser import (
    classify_knowledge_block,
    extract_file_text_with_warnings,
    is_boilerplate_paragraph,
    is_boilerplate_section,
)


_HEADING_MD_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_HEADING_VI_EN_RE = re.compile(
    r"^(?:(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|Chương|Phần|Mục|Chapter|Section|Part)\s+\d+[^\n]{0,90}"
    r"|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ][^\n]{2,90}"
    r"|\d+(?:\.\d+){0,2}\.?\s+[A-ZÀ-Ỹ][^\n]{2,90})$"
)
_PAGE_MARKER_RE = re.compile(r"^===\s*PAGE\s+(\d+)\s*===$")


def _slug_hash(text: str, length: int = 8) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


@dataclass
class ParagraphNode:
    paragraph_id: str
    section_id: str
    doc_id: str
    doc_name: str
    section_title: str
    order_in_section: int
    text: str
    block_type: str = "theory"  # "theory" | "example" | "exercise"
    related_ids: List[str] = field(default_factory=list)
    page_number: Optional[int] = None
    char_start: int = 0
    char_end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParagraphNode":
        data = dict(d)
        data.setdefault("block_type", "theory")
        data.setdefault("related_ids", [])
        return cls(**data)


@dataclass
class SectionNode:
    section_id: str
    doc_id: str
    title: str
    level: int
    order_in_doc: int
    paragraphs: List[ParagraphNode] = field(default_factory=list)

    def full_text(self) -> str:
        body = "\n\n".join(p.text for p in self.paragraphs)
        return f"{self.title}\n\n{body}".strip() if self.title else body

    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_id": self.section_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "level": self.level,
            "order_in_doc": self.order_in_doc,
            "paragraphs": [p.to_dict() for p in self.paragraphs],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SectionNode":
        return cls(
            section_id=d["section_id"],
            doc_id=d["doc_id"],
            title=d["title"],
            level=int(d.get("level", 1)),
            order_in_doc=int(d.get("order_in_doc", 0)),
            paragraphs=[ParagraphNode.from_dict(p) for p in d.get("paragraphs", [])],
        )


@dataclass
class DocumentNode:
    doc_id: str
    doc_name: str
    source_path: str
    version: int = 1
    sections: List[SectionNode] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    filtered_boilerplate_count: int = 0

    def all_paragraphs(self) -> List[ParagraphNode]:
        out: List[ParagraphNode] = []
        for sec in self.sections:
            out.extend(sec.paragraphs)
        return out

    def full_text(self) -> str:
        return "\n\n".join(sec.full_text() for sec in self.sections)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_name": self.doc_name,
            "source_path": self.source_path,
            "version": self.version,
            "warnings": list(self.warnings),
            "filtered_boilerplate_count": int(self.filtered_boilerplate_count),
            "sections": [s.to_dict() for s in self.sections],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DocumentNode":
        return cls(
            doc_id=d["doc_id"],
            doc_name=d["doc_name"],
            source_path=d.get("source_path", ""),
            version=int(d.get("version", 1)),
            warnings=list(d.get("warnings", [])),
            filtered_boilerplate_count=int(d.get("filtered_boilerplate_count", 0)),
            sections=[SectionNode.from_dict(s) for s in d.get("sections", [])],
        )


def _split_paragraph_with_ceiling(text: str, max_chars: int) -> List[str]:
    """Splits an overly long paragraph along sentence boundaries to respect `max_chars`."""
    s = re.sub(r"[ \t]+", " ", text).strip()
    if not s:
        return []
    if len(s) <= max_chars:
        return [s]

    parts: List[str] = []
    start = 0
    while start < len(s):
        end = min(len(s), start + max_chars)
        if end < len(s):
            cut = -1
            for sep in (". ", "? ", "! ", "; ", "\n"):
                pos = s.rfind(sep, start + max_chars // 2, end)
                if pos != -1:
                    cut = max(cut, pos + len(sep))
            if cut == -1:
                space = s.rfind(" ", start + max_chars // 2, end)
                if space != -1:
                    cut = space
            if cut != -1 and cut > start:
                end = cut
        piece = s[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(s):
            break
        start = end
    return parts


class HierarchicalDocumentParser:
    """
    Parses PDF/DOCX/DOC/TXT/MD into the 3-level tree:
    Document_ID -> Section_ID -> Paragraph_ID.
    """

    def __init__(self, max_paragraph_chars: int = 900, filter_boilerplate: bool = True) -> None:
        self.max_paragraph_chars = max(200, int(max_paragraph_chars))
        self.filter_boilerplate = bool(filter_boilerplate)

    @staticmethod
    def _detect_heading(line: str) -> Optional[Tuple[int, str]]:
        ln = line.strip()
        if not ln or len(ln) > 130:
            return None
        m_md = _HEADING_MD_RE.match(ln)
        if m_md:
            return len(m_md.group(1)), m_md.group(2).strip()
        if _HEADING_VI_EN_RE.match(ln) or is_boilerplate_section(ln):
            level = 2 if re.match(r"^\d+\.\d+", ln) else 1
            return level, ln
        return None

    def parse_text(
        self,
        raw_text: str,
        doc_name: str,
        source_path: str = "",
        doc_id: Optional[str] = None,
        version: int = 1,
        warnings: Optional[List[str]] = None,
    ) -> DocumentNode:
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw_text or "").strip()
        resolved_doc_id = doc_id or f"DOC_{_slug_hash(doc_name + ':' + source_path, 8)}"

        sections: List[SectionNode] = []
        current_sec: Optional[SectionNode] = None
        current_page: Optional[int] = None
        cursor = 0

        def _ensure_section(title: str = "Tổng quan", level: int = 1) -> SectionNode:
            nonlocal current_sec
            if current_sec is None:
                sec_idx = len(sections) + 1
                current_sec = SectionNode(
                    section_id=f"{resolved_doc_id}_S{sec_idx:02d}",
                    doc_id=resolved_doc_id,
                    title=title,
                    level=level,
                    order_in_doc=sec_idx,
                )
                sections.append(current_sec)
            return current_sec

        raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", clean) if b.strip()]
        for block in raw_blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines:
                continue

            # Check page marker at top of block (PDF extraction)
            m_page = _PAGE_MARKER_RE.match(lines[0])
            if m_page:
                current_page = int(m_page.group(1))
                lines = lines[1:]
                if not lines:
                    continue

            # Check if first line is a heading
            heading_info = self._detect_heading(lines[0])
            if heading_info is not None:
                lvl, title = heading_info
                sec_idx = len(sections) + 1
                current_sec = SectionNode(
                    section_id=f"{resolved_doc_id}_S{sec_idx:02d}",
                    doc_id=resolved_doc_id,
                    title=title,
                    level=lvl,
                    order_in_doc=sec_idx,
                )
                sections.append(current_sec)
                body_lines = lines[1:]
                if not body_lines:
                    continue
                para_text = "\n".join(body_lines)
            else:
                para_text = "\n".join(lines)

            sec = _ensure_section()
            for piece in _split_paragraph_with_ceiling(para_text, self.max_paragraph_chars):
                p_idx = len(sec.paragraphs) + 1
                para_id = f"{sec.section_id}_P{p_idx:03d}"
                char_start = cursor
                char_end = cursor + len(piece)
                cursor = char_end + 2
                btype = classify_knowledge_block(piece, section_title=sec.title)
                sec.paragraphs.append(
                    ParagraphNode(
                        paragraph_id=para_id,
                        section_id=sec.section_id,
                        doc_id=resolved_doc_id,
                        doc_name=doc_name,
                        section_title=sec.title,
                        order_in_section=p_idx,
                        text=piece,
                        block_type=btype,
                        related_ids=[],
                        page_number=current_page,
                        char_start=char_start,
                        char_end=char_end,
                    )
                )

        # Drop empty trailing heading-only sections unless it's the only section
        non_empty = [s for s in sections if s.paragraphs]
        if non_empty:
            sections = non_empty

        # Filter academic boilerplate sections & paragraphs (TOC, Acknowledgements, Abbreviations, References)
        filtered_count = 0
        if self.filter_boilerplate:
            cleaned_sections: List[SectionNode] = []
            for sec in sections:
                if is_boilerplate_section(sec.title):
                    filtered_count += len(sec.paragraphs)
                    continue
                kept_paras: List[ParagraphNode] = []
                for p in sec.paragraphs:
                    if is_boilerplate_paragraph(p.text, section_title=sec.title):
                        filtered_count += 1
                        continue
                    kept_paras.append(p)
                if kept_paras:
                    sec.paragraphs = kept_paras
                    cleaned_sections.append(sec)
            # Only replace if at least 1 substantive section remains (never empty out a pure-boilerplate file)
            if cleaned_sections:
                sections = cleaned_sections

        # Link each `example` / `exercise` paragraph to originating `theory` paragraph(s) in the same Section_ID
        for sec in sections:
            theory_ids = [p.paragraph_id for p in sec.paragraphs if p.block_type == "theory"]
            preceding_theory: List[str] = []
            for p in sec.paragraphs:
                if p.block_type == "theory":
                    preceding_theory.append(p.paragraph_id)
                elif p.block_type in ("example", "exercise"):
                    if preceding_theory:
                        # Attach up to 2 most recent preceding theory paragraphs in the same section
                        p.related_ids = list(preceding_theory[-2:])
                    elif theory_ids:
                        p.related_ids = list(theory_ids[:2])

        return DocumentNode(
            doc_id=resolved_doc_id,
            doc_name=doc_name,
            source_path=source_path,
            version=version,
            sections=sections,
            warnings=list(warnings or []),
            filtered_boilerplate_count=filtered_count,
        )

    def parse_file(
        self,
        file_path: Path,
        doc_id: Optional[str] = None,
        version: int = 1,
    ) -> DocumentNode:
        p = Path(file_path)
        text, warnings = extract_file_text_with_warnings(p)
        if not text.strip():
            raise ValueError(f"Không thể trích xuất văn bản từ tệp: {p.name}")
        return self.parse_text(
            raw_text=text,
            doc_name=p.name,
            source_path=str(p),
            doc_id=doc_id,
            version=version,
            warnings=warnings,
        )
