"""
Bilingual (Vietnamese + English) Document Q&A Engine with Hybrid BM25 + Local Vector Retrieval,
Multi-Timescale SA-CMS (M0–M3), and Neural-Symbolic Struct-HOPE 15.16M Bridge (100% Offline, 0% External LLM).

Features:
- Auto-indexes workspace reports + user-uploaded documents (.pdf, .docx, .doc, .txt, .md, .json, .csv).
- Vietnamese diacritic-aware + English bilingual tokenization with Precision-First Doc Locking.
- Multi-tier memory: M0 SQLite/Vector, M1 Episodic EMA, M2 Structured Fact-Cards, M3 Version-Delta & Conflict Auditor.
- Neural-Symbolic Bridge: runs the team's from-scratch Struct-HOPE 15.16M checkpoint for real ST-CMS gates, LSS & M_fast/M_slow telemetry.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import difflib
import hashlib
import json
import math
import re
import time
import unicodedata
import uuid

from webapp.cms_memory import ContextFusion, ContextResolver, MultiTimescaleMemory, QueryUnderstanding, compute_dynamic_weights
from webapp.doc_parser import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    extract_document_aliases,
    extract_file_text_with_warnings,
    is_boilerplate_paragraph,
)
from webapp.neural_bridge import StructHopeNeuralBridge
from webapp.synthesizer import StructuredExtractiveSynthesizer, detect_concept_query
from webapp.vector_store import LocalVectorStore, expand_bilingual_bridge_terms, extract_concept_tags


# Vietnamese-to-English domain bridge terms so Vietnamese questions match English paper sections seamlessly
VI_EN_SYNONYM_MAP: Dict[str, List[str]] = {
    "bo nho": ["memory", "cms", "continuum", "associative"],
    "lien tuc": ["continuum", "continual", "cms"],
    "toi uu": ["optimizer", "optimization", "dgd", "m3", "muon", "momentum"],
    "kien truc": ["architecture", "hope", "titans", "transformer", "backbone"],
    "cong thuc": ["equation", "eq", "formula"],
    "phuong trinh": ["equation", "eq", "formula"],
    "bang": ["table"],
    "hinh": ["figure", "fig"],
    "so lieu": ["table", "results", "benchmark", "perplexity", "accuracy"],
    "ket qua": ["results", "table", "benchmark", "accuracy", "perplexity"],
    "huan luyen": ["training", "train", "checkpoint", "steps", "gpu", "rtx"],
    "tien do": ["progress", "status", "handoff", "checkpoint", "done"],
    "danh gia": ["evaluation", "benchmark", "table", "perplexity"],
    "so sanh": ["compare", "comparison", "baseline", "transformer", "titans", "hope"],
    "ngu canh dai": ["long context", "niah", "babilong", "qasper", "longhealth", "16k", "10m"],
    "dich thuat": ["translation", "ctnl", "kalamang", "manchu", "chrf"],
    "ngon ngu hinh thuc": ["formal language", "parity", "shuffle", "table 5"],
    "cat bo": ["ablation", "table 6", "w/o"],
    "quen tham khoc": ["catastrophic forgetting", "continual learning", "ewc", "inca"],
    "truc giao": ["orthogonal", "newton", "schulz", "muon", "m3"],
    "tan so": ["frequency", "lowest", "chunk", "timescale", "levels"],
    "tu sua doi": ["self-referential", "self-modifying", "titans"],
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "and", "or",
    "in", "on", "for", "with", "that", "this", "these", "those", "it", "its", "as", "by", "at",
    "from", "we", "our", "they", "their", "can", "could", "should", "would", "how", "what",
    "which", "who", "when", "where", "why", "does", "do", "did", "have", "has", "had", "not",
    "but", "about", "into", "paper", "document", "section",
    "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "co", "hay",
    "toi", "minh", "ban", "giup", "ve", "gi", "nhu", "nao", "nhieu", "sao", "de", "den", "khi",
    "tai", "lieu", "bai", "nay", "kia", "tu",
}


def strip_accents(text: str) -> str:
    """Removes Vietnamese diacritics for accent-insensitive search matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize(text: str) -> List[str]:
    norm = strip_accents(text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", norm)
    out: List[str] = []
    for tok in raw_tokens:
        if (len(tok) >= 2 or tok.isdigit()) and tok not in STOPWORDS:
            out.append(tok)
            # Also split hyphenated identifiers like `s-niah-1` -> `s`, `niah`, `1`
            if "-" in tok or "_" in tok:
                for sub in re.split(r"[-_]", tok):
                    if (len(sub) >= 2 or sub.isdigit()) and sub not in STOPWORDS:
                        out.append(sub)
    return out


def tokenize_accent(text: str) -> Set[str]:
    """Extracts NFC-normalized diacritic-bearing Vietnamese tokens (filtered by STOPWORDS)."""
    low = unicodedata.normalize("NFC", (text or "").lower())
    return {
        w for w in re.findall(r"[^\W_]{2,}", low)
        if not w.isascii() and strip_accents(w) not in STOPWORDS
    }


def make_bigrams(tokens: List[str]) -> Set[str]:
    if len(tokens) < 2:
        return set()
    return {f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)}


def expand_query_tokens(query: str, include_ml_synonyms: bool = True) -> List[str]:
    base = tokenize(query)
    norm_q = strip_accents(query.lower())
    extra: List[str] = []
    if include_ml_synonyms:
        for vi_phrase, en_terms in VI_EN_SYNONYM_MAP.items():
            if vi_phrase in norm_q:
                for term in en_terms:
                    extra.extend(tokenize(term))
    # Detect explicit Table N / Figure N / Eq N references and boost strongly
    for m in re.finditer(r"(?:table|bang)\s*(\d+)", norm_q):
        extra.extend(["table", m.group(1), f"table{m.group(1)}"])
    for m in re.finditer(r"(?:figure|fig|hinh)\s*(\d+)", norm_q):
        extra.extend(["figure", m.group(1), f"figure{m.group(1)}"])
    for m in re.finditer(r"(?:eq|equation|cong thuc|phuong trinh)\.?\s*\(?(\d+)\)?", norm_q):
        extra.extend(["equation", "eq", m.group(1)])
    return base + extra


@dataclass
class DocChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    section: str
    text: str
    tokens: List[str] = field(default_factory=list)
    token_counts: Dict[str, int] = field(default_factory=dict)
    section_id: str = ""
    parent_section_id: Optional[str] = None
    node_id: str = ""
    parent_id: Optional[str] = None
    section_path: str = ""
    level: int = 4
    order_index: int = 0
    is_heading: bool = False
    page_number: Optional[int] = None
    start_position: int = 0
    end_position: int = 0
    embedding_id: str = ""
    norm_text: str = ""
    norm_section: str = ""
    section_tokens: Set[str] = field(default_factory=set)
    accent_tokens: Set[str] = field(default_factory=set)
    bigrams: Set[str] = field(default_factory=set)
    is_boilerplate: bool = False

    def __post_init__(self) -> None:
        if not self.embedding_id:
            self.embedding_id = self.chunk_id
        if not self.node_id:
            self.node_id = self.chunk_id
        if not self.section_id:
            self.section_id = f"{self.doc_id}::sec_{abs(hash(self.section)) % 100000}"
        if not self.parent_id:
            self.parent_id = self.parent_section_id or self.section_id
        if not self.section_path:
            self.section_path = self.section
        if not self.norm_section:
            self.norm_section = strip_accents(self.section.lower())
        if not self.norm_text:
            self.norm_text = strip_accents(self.text.lower())
        if not self.section_tokens:
            self.section_tokens = set(tokenize(self.section))
        if not self.accent_tokens:
            self.accent_tokens = tokenize_accent(f"{self.section} {self.text}")
        if not self.is_boilerplate:
            self.is_boilerplate = (
                "muc luc" in self.norm_section
                or self.norm_text.count("....") >= 2
                or is_boilerplate_paragraph(self.text, section_title=self.section)
            )


@dataclass
class DocumentRecord:
    doc_id: str
    name: str
    source_path: str
    category: str  # "builtin" | "uploaded"
    num_chunks: int
    char_count: int
    added_at: str
    enabled: bool = True
    warnings: List[str] = field(default_factory=list)
    version: int = 1
    updated_at: str = ""
    self_study_consolidated: bool = False
    self_study_qa_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DocumentRAGEngine:
    """
    Document-grounded Q&A engine indexing workspace reports + the Nested Learning paper
    plus any user-uploaded documents (.pdf, .txt, .md, .json, .csv).
    """

    def __init__(self, workspace_root: Path):
        self.root = workspace_root
        self.uploads_dir = self.root / "webapp" / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._hidden_builtins_path = self.uploads_dir / ".hidden_builtins.json"
        self._hidden_builtins: set = self._load_hidden_builtins()

        self.documents: Dict[str, DocumentRecord] = {}
        self.chunks: List[DocChunk] = []
        self._df: Dict[str, int] = {}
        self._avg_dl: float = 1.0
        self._total_tokens_len: int = 0
        self.vector_store = LocalVectorStore(self.root / "webapp" / "data", dim=384)
        self.cms_memory = MultiTimescaleMemory(max_cached_docs=64)
        self.synthesizer = StructuredExtractiveSynthesizer()
        self.neural_bridge = StructHopeNeuralBridge(self.root)

        self._self_study_cache: Dict[str, Dict[str, Any]] = {}

        self._load_builtin_documents()
        self._load_persisted_uploads()
        self._rebuild_index()

    def _load_hidden_builtins(self) -> set:
        if self._hidden_builtins_path.exists():
            try:
                data = json.loads(self._hidden_builtins_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return set(data)
            except Exception:
                pass
        return set()

    def _save_hidden_builtins(self) -> None:
        self._hidden_builtins_path.write_text(
            json.dumps(sorted(self._hidden_builtins), indent=2),
            encoding="utf-8",
        )

    # -------------------------------------------------------------------------
    # Chunking & Ingestion
    # -------------------------------------------------------------------------
    @staticmethod
    def _chunk_markdown(text: str, doc_id: str, doc_name: str, max_chars: int = 1600) -> List[DocChunk]:
        """Splits Markdown cleanly by headings while keeping full Markdown tables intact!"""
        sections = re.split(r"(?m)^(?=#{1,3}\s+)", text.strip())
        chunks: List[DocChunk] = []
        idx = 0
        cursor = 0
        parent_by_level: Dict[int, str] = {}
        title_by_level: Dict[int, str] = {}
        for sec_i, sec in enumerate(sections):
            sec = sec.strip()
            if not sec:
                continue
            lines = sec.splitlines()
            raw_first = lines[0]
            lvl_match = re.match(r"^(#{1,3})\s+", raw_first)
            lvl = len(lvl_match.group(1)) if lvl_match else 1
            heading = raw_first.lstrip("#").strip()[:90] or "Tổng quan"
            sec_id = f"{doc_id}::sec_{sec_i}"
            parent_id = parent_by_level.get(lvl - 1) if lvl > 1 else None
            parent_by_level[lvl] = sec_id
            title_by_level[lvl] = heading
            # Clear deeper levels when a higher-level heading appears
            for k in list(parent_by_level.keys()):
                if k > lvl:
                    parent_by_level.pop(k, None)
                    title_by_level.pop(k, None)

            sec_path = " > ".join(title_by_level[k] for k in sorted(title_by_level.keys()))
            sec_start = text.find(sec[:40], cursor)
            if sec_start == -1:
                sec_start = cursor
            sec_end = sec_start + len(sec)
            cursor = sec_end

            # Do NOT emit orphan heading-only chunks; parent heading stays in title_by_level for child segments
            body_only = "\n".join(lines[1:]).strip() if lvl_match else sec
            if not body_only:
                continue

            # Keep full table sections intact (e.g. Table 1 & Table 2 with two sub-tables)
            if len(sec) <= max_chars or ("| :---" in sec and len(sec) <= 10000):
                chunks.append(DocChunk(
                    chunk_id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section=heading,
                    text=sec,
                    section_id=sec_id,
                    parent_section_id=parent_id,
                    node_id=f"{doc_id}_{idx}",
                    parent_id=parent_id or sec_id,
                    section_path=sec_path,
                    level=lvl,
                    order_index=idx,
                    is_heading=False,
                    start_position=sec_start,
                    end_position=sec_end,
                ))
                idx += 1
            else:
                paras = sec.split("\n\n")
                # Split oversized Markdown tables by row groups while preserving table header on every piece
                expanded_paras: List[str] = []
                for p in paras:
                    if "| :---" in p and len(p) > max_chars:
                        t_lines = [ln for ln in p.splitlines() if ln.strip()]
                        hdr_idx = next((i for i, ln in enumerate(t_lines) if "| :---" in ln), -1)
                        if hdr_idx >= 1:
                            hdr_block = "\n".join(t_lines[: hdr_idx + 1])
                            row_buf: List[str] = [hdr_block]
                            cur_len = len(hdr_block)
                            for rln in t_lines[hdr_idx + 1 :]:
                                if len(row_buf) > 1 and cur_len + len(rln) + 1 > max_chars:
                                    expanded_paras.append("\n".join(row_buf))
                                    row_buf = [hdr_block, rln]
                                    cur_len = len(hdr_block) + len(rln) + 1
                                else:
                                    row_buf.append(rln)
                                    cur_len += len(rln) + 1
                            if len(row_buf) > 1:
                                expanded_paras.append("\n".join(row_buf))
                            continue
                    expanded_paras.append(p)
                buf = ""
                sub_start = sec_start
                for p in expanded_paras:
                    if buf and len(buf) + len(p) + 2 > max_chars:
                        chunks.append(DocChunk(
                            chunk_id=f"{doc_id}_{idx}",
                            doc_id=doc_id,
                            doc_name=doc_name,
                            section=heading,
                            text=buf.strip(),
                            section_id=sec_id,
                            parent_section_id=parent_id,
                            node_id=f"{doc_id}_{idx}",
                            parent_id=sec_id,
                            section_path=sec_path,
                            level=min(4, lvl + 1),
                            order_index=idx,
                            is_heading=False,
                            start_position=sub_start,
                            end_position=sub_start + len(buf),
                        ))
                        idx += 1
                        sub_start += len(buf) + 2
                        buf = p
                    else:
                        buf = (buf + "\n\n" + p).strip() if buf else p
                if buf.strip():
                    chunks.append(DocChunk(
                        chunk_id=f"{doc_id}_{idx}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        section=heading,
                        text=buf.strip(),
                        section_id=sec_id,
                        parent_section_id=parent_id,
                        node_id=f"{doc_id}_{idx}",
                        parent_id=sec_id,
                        section_path=sec_path,
                        level=min(4, lvl + 1),
                        order_index=idx,
                        is_heading=False,
                        start_position=sub_start,
                        end_position=sec_end,
                    ))
                    idx += 1
        return chunks

    @staticmethod
    def _chunk_paper_pages(text: str, doc_id: str, doc_name: str, max_chars: int = 1300) -> List[DocChunk]:
        """Splits extracted PDF text by page markers (`=== PAGE N ===`) with overlap."""
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        clean = re.sub(r"(\w)-\r?\n(\w)", r"\1\2", clean)
        pages = re.split(r"===\s*PAGE\s+(\d+)\s*===", clean)
        chunks: List[DocChunk] = []
        idx = 0

        if len(pages) < 3:
            return DocumentRAGEngine._chunk_plain_text(clean, doc_id, doc_name, max_chars=max_chars)

        page_pairs: List[Tuple[Optional[int], str, str]] = []
        if pages[0].strip():
            page_pairs.append((1, "Trang 1", pages[0].strip()))
        for i in range(1, len(pages) - 1, 2):
            if pages[i + 1].strip():
                p_num = int(pages[i]) if pages[i].isdigit() else None
                page_pairs.append((p_num, f"Trang {pages[i]}", pages[i + 1].strip()))

        cursor = 0
        active_heading = ""
        for p_idx, (page_num, page_lbl, body) in enumerate(page_pairs):
            if not body:
                continue
            sec_match = re.search(
                r"(?m)^((?:(?:Ch[uươ]ơng|Ph[aầ]n|M[uụ]c)\s+\d+[^\n]{0,60})|(?:\d+(?:\.\d+)?\s+[A-ZÀ-Ỹ][^\n]{3,70})|(?:Table\s+\d+:[^\n]{3,80})|(?:Figure\s+\d+:[^\n]{3,80})|(?:Appendix\s+[A-Z][^\n]{3,70}))",
                body,
            )
            if sec_match:
                active_heading = sec_match.group(1).strip()[:70]
                sec_title = f"{page_lbl} — {active_heading}"
            else:
                sec_title = f"{page_lbl} — {active_heading}" if active_heading else page_lbl
            sec_path = f"{active_heading} ({page_lbl})" if active_heading else page_lbl
            sec_id = f"{doc_id}::page_{page_num or (p_idx + 1)}"

            start = 0
            while start < len(body):
                end = min(len(body), start + max_chars)
                if end < len(body):
                    nl = body.rfind("\n", start + max_chars // 2, end)
                    if nl == -1:
                        nl = body.rfind(". ", start + max_chars // 2, end)
                        if nl != -1:
                            nl += 1
                    if nl != -1:
                        end = nl
                piece = body[start:end].strip()
                if len(piece) > 40:
                    chunks.append(DocChunk(
                        chunk_id=f"{doc_id}_{idx}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        section=sec_title,
                        text=piece,
                        section_id=sec_id,
                        parent_section_id=f"{doc_id}::root",
                        section_path=sec_path,
                        order_index=idx,
                        page_number=page_num,
                        start_position=cursor + start,
                        end_position=cursor + end,
                    ))
                    idx += 1
                if end >= len(body):
                    break
                start = max(end - 180, start + 200)
            cursor += len(body) + 2
        return chunks

    @staticmethod
    def _chunk_plain_text(text: str, doc_id: str, doc_name: str, max_chars: int = 1200) -> List[DocChunk]:
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()
        if not clean:
            return []
        # Detect structural headings in plain text so sections are preserved
        heading_re = re.compile(
            r"^(?:#{1,3}\s+.+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|Chương|Phần|Mục)\s+\d+[^\n]*|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ][^\n]{2,80}|\d+(?:\.\d+){0,2}\s+[A-ZÀ-Ỹ][^\n]{3,80})$"
        )
        chunks: List[DocChunk] = []
        idx = 0
        current_chap = ""
        current_sec = "Tổng quan"
        current_level = 1
        buf = ""

        def _make_sec_path(chap: str, sec: str) -> str:
            if chap and sec and chap != sec:
                return f"{chap} > {sec}"
            return sec or chap or "Tổng quan"

        def _flush(section_title: str, content: str, chap_title: str, lvl: int) -> None:
            nonlocal idx
            s = content.strip()
            if not s:
                return
            sec_path = _make_sec_path(chap_title, section_title)
            parent_sec_id = f"{doc_id}::sec_{abs(hash(chap_title)) % 100000}" if chap_title else ""
            if len(s) <= max_chars:
                chunks.append(DocChunk(
                    chunk_id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section=section_title,
                    text=s,
                    section_path=sec_path,
                    parent_section_id=parent_sec_id,
                    level=lvl,
                    order_index=idx,
                ))
                idx += 1
                return
            start = 0
            while start < len(s):
                end = min(len(s), start + max_chars)
                if end < len(s):
                    cut = s.rfind("\n", start + max_chars // 2, end)
                    if cut == -1:
                        cut = s.rfind(". ", start + max_chars // 2, end)
                        if cut != -1:
                            cut += 1
                    if cut != -1:
                        end = cut
                piece = s[start:end].strip()
                if piece:
                    chunks.append(DocChunk(
                        chunk_id=f"{doc_id}_{idx}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        section=section_title,
                        text=piece,
                        section_path=sec_path,
                        parent_section_id=parent_sec_id,
                        level=lvl,
                        order_index=idx,
                    ))
                    idx += 1
                if end >= len(s):
                    break
                start = max(end - 150, start + 200)

        chap_re = re.compile(r"^(?:#\s+.+|(?:CH[UƯ]ƠNG|PH[AẦ]N|CHAPTER)\s+\d+[^\n]*)$", re.IGNORECASE)
        for para in re.split(r"\n\s*\n", clean):
            p = para.strip()
            if not p:
                continue
            first_line = p.splitlines()[0].strip()
            if len(first_line) <= 100 and heading_re.match(first_line):
                _flush(current_sec, buf, current_chap, current_level)
                buf = ""
                cleaned_head = first_line.lstrip("#").strip()[:90]
                if chap_re.match(first_line):
                    current_chap = cleaned_head
                    current_sec = cleaned_head
                    current_level = 1
                else:
                    current_sec = cleaned_head
                    current_level = 2 if current_chap else 1
                rest = "\n".join(p.splitlines()[1:]).strip()
                if rest:
                    buf = rest
                continue
            if buf and len(buf) + len(p) + 2 > max_chars:
                _flush(current_sec, buf, current_chap, current_level)
                buf = p
            else:
                buf = (buf + "\n\n" + p).strip() if buf else p
        _flush(current_sec, buf, current_chap, current_level)
        return chunks

    def _add_document_from_text(
        self,
        doc_id: str,
        name: str,
        source_path: str,
        text: str,
        category: str,
        is_markdown: bool = False,
        is_paper_pages: bool = False,
        warnings: Optional[List[str]] = None,
    ) -> DocumentRecord:
        if is_paper_pages:
            new_chunks = self._chunk_paper_pages(text, doc_id, name)
        elif is_markdown:
            new_chunks = self._chunk_markdown(text, doc_id, name)
        else:
            new_chunks = self._chunk_plain_text(text, doc_id, name)

        if doc_id in self.documents:
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]

        for ch in new_chunks:
            ch.tokens = tokenize(ch.section + " " + ch.text)
            counts: Dict[str, int] = {}
            for t in ch.tokens:
                counts[t] = counts.get(t, 0) + 1
            ch.token_counts = counts
            ch.bigrams = make_bigrams(ch.tokens)

        self.chunks.extend(new_chunks)
        self.cms_memory.index_document(doc_id, name, new_chunks, warnings=warnings)
        # Harvest aliases & abbreviation tables from raw text BEFORE boilerplate filtering
        doc_aliases = extract_document_aliases(text)
        if doc_aliases:
            self.cms_memory.register_document_aliases(doc_id, doc_aliases)
        rec = DocumentRecord(
            doc_id=doc_id,
            name=name,
            source_path=source_path,
            category=category,
            num_chunks=len(new_chunks),
            char_count=len(text),
            added_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            enabled=True,
            warnings=list(warnings or []),
        )
        self.documents[doc_id] = rec
        return rec

    def _load_builtin_documents(self) -> None:
        builtins = [
            ("builtin_report", "PAPER_COMPLETE_REPORT.md (Bảng Table 1–6 & Fig. 4–12)", self.root / "docs" / "PAPER_COMPLETE_REPORT.md", True, False),
            ("builtin_mapping", "PAPER_EQUATION_MAPPING.md (Ánh xạ Eq. 29–121 ↔ Code)", self.root / "docs" / "PAPER_EQUATION_MAPPING.md", True, False),
            ("builtin_handoff", "AI_HANDOFF_REPORT.md (Tiến độ Train & Checkpoint GPU)", self.root / "AI_HANDOFF_REPORT.md", True, False),
            ("builtin_readme", "README.md (Hướng dẫn kiến trúc & chạy dự án)", self.root / "README.md", True, False),
            ("builtin_paper", "2512.24695v1.pdf (Toàn văn Bài báo Nested Learning - 52 trang)", self.root / "paper_text.txt", False, True),
        ]
        for doc_id, display_name, fpath, is_md, is_pages in builtins:
            if doc_id in self._hidden_builtins or doc_id in self.documents:
                continue
            if fpath.exists():
                raw = fpath.read_bytes().decode("utf-8", errors="replace")
                self._add_document_from_text(
                    doc_id=doc_id,
                    name=display_name,
                    source_path=str(fpath.relative_to(self.root)).replace("\\", "/"),
                    text=raw,
                    category="builtin",
                    is_markdown=is_md,
                    is_paper_pages=is_pages,
                )

    def _load_persisted_uploads(self) -> None:
        for fpath in sorted(self.uploads_dir.iterdir()):
            if fpath.is_file() and fpath.suffix.lower() in SUPPORTED_UPLOAD_EXTENSIONS:
                try:
                    text, warnings = self._extract_file_text_with_warnings(fpath)
                    if not text.strip():
                        continue
                    doc_id = f"upload_{fpath.stem}"
                    ext = fpath.suffix.lower()
                    is_md = ext == ".md" or (ext in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,3}\s+", text)))
                    self._add_document_from_text(
                        doc_id=doc_id,
                        name=fpath.name,
                        source_path=f"webapp/uploads/{fpath.name}",
                        text=text,
                        category="uploaded",
                        is_markdown=is_md,
                        is_paper_pages=(ext == ".pdf"),
                        warnings=warnings,
                    )
                except Exception:
                    continue

    @staticmethod
    def _extract_file_text_with_warnings(fpath: Path) -> Tuple[str, List[str]]:
        return extract_file_text_with_warnings(fpath)

    @classmethod
    def _extract_file_text(cls, fpath: Path) -> str:
        text, _ = cls._extract_file_text_with_warnings(fpath)
        return text

    def upload_documents_batch(
        self,
        items: List[Tuple[str, bytes]],
        isolate_builtins: bool = True,
    ) -> Dict[str, Any]:
        """
        Batch-ingests multiple files (e.g. a whole folder of 8-20+ Word/PDF docs):
        - Skips temporary Word lock files (`~$*`), dotfiles, and `Thumbs.db`
        - Parses files concurrently OUTSIDE `self.cms_memory.lock` (never freezes concurrent chat)
        - Preserves relative folder display path without basename overwrite collisions
        - Optionally disables built-in ML paper docs (`isolate_builtins=True`) so uploaded folders stay noise-free
        - Rebuilds/updates BM25 + Vector + SA-CMS index ONCE at the end of the batch
        """
        uploaded: List[Dict[str, Any]] = []
        skipped: List[Dict[str, str]] = []
        all_new_chunks: List[DocChunk] = []

        # Phase 1: Filter & write candidate files outside the lock
        jobs: List[Tuple[str, str, str, str, Path, str]] = []
        for raw_rel_name, content_bytes in items:
            rel_norm = (raw_rel_name or "").replace("\\", "/").strip("/")
            base_name = Path(rel_norm).name if rel_norm else ""
            if not base_name or base_name.startswith("~$") or base_name.startswith(".") or base_name.lower() == "thumbs.db":
                skipped.append({"file": raw_rel_name, "reason": "Tệp tạm/ẩn hệ thống"})
                continue
            ext = Path(base_name).suffix.lower()
            if ext not in (".pdf", ".docx", ".doc", ".txt", ".md", ".json", ".csv"):
                skipped.append({"file": raw_rel_name, "reason": f"Định dạng '{ext}' không hỗ trợ"})
                continue
            if len(content_bytes) > 25 * 1024 * 1024:
                skipped.append({"file": raw_rel_name, "reason": "Vượt quá 25 MB"})
                continue

            safe_base = re.sub(r"[^a-zA-Z0-9._\-\u00C0-\u024F\u1E00-\u1EFF ]+", "_", base_name).strip()
            if not safe_base:
                safe_base = f"document_{uuid.uuid4().hex[:6]}{ext or '.txt'}"
            h8 = hashlib.sha1(f"{rel_norm}:{len(content_bytes)}".encode("utf-8")).hexdigest()[:8]
            stored_name = f"{h8}_{safe_base}"
            dest = self.uploads_dir / stored_name
            dest.write_bytes(content_bytes)
            display_name = rel_norm if "/" in rel_norm else safe_base
            doc_id = f"upload_{h8}_{Path(safe_base).stem[:32]}"
            jobs.append((raw_rel_name, display_name, doc_id, stored_name, dest, ext))

        # Phase 2: Parallel text extraction OUTSIDE lock (max 4 workers)
        def _parse_job(job: Tuple[str, str, str, str, Path, str]):
            raw_rel_name, display_name, doc_id, stored_name, dest, ext = job
            try:
                text, warnings = self._extract_file_text_with_warnings(dest)
            except Exception as exc:
                dest.unlink(missing_ok=True)
                return ("skip", raw_rel_name, f"Lỗi đọc tệp: {exc}")
            if not text.strip():
                dest.unlink(missing_ok=True)
                return ("skip", raw_rel_name, "Không trích xuất được văn bản")
            return ("ok", raw_rel_name, display_name, doc_id, stored_name, ext, text, warnings)

        parsed_results = []
        if len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
                parsed_results = list(pool.map(_parse_job, jobs))
        else:
            parsed_results = [_parse_job(j) for j in jobs]

        # Phase 3: Brief critical section to register chunks + single incremental index update
        with self.cms_memory.lock:
            for res in parsed_results:
                if res[0] == "skip":
                    skipped.append({"file": res[1], "reason": res[2]})
                    continue
                _, _raw_rel, display_name, doc_id, stored_name, ext, text, warnings = res
                has_md_headings = ext == ".md" or (
                    ext in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,3}\s+", text))
                )
                before_count = len(self.chunks)
                rec = self._add_document_from_text(
                    doc_id=doc_id,
                    name=display_name,
                    source_path=f"webapp/uploads/{stored_name}",
                    text=text,
                    category="uploaded",
                    is_markdown=has_md_headings,
                    is_paper_pages=(ext == ".pdf"),
                    warnings=warnings,
                )
                all_new_chunks.extend(self.chunks[before_count:])
                uploaded.append(rec.to_dict())

            if isolate_builtins and uploaded:
                for d in self.documents.values():
                    if d.category == "builtin":
                        d.enabled = False

            if all_new_chunks:
                self._index_incremental_chunks(all_new_chunks)

        return {
            "uploaded": uploaded,
            "uploaded_count": len(uploaded),
            "skipped": skipped,
            "skipped_count": len(skipped),
            "builtins_disabled": bool(isolate_builtins and uploaded),
            "total_chunks": len(self.chunks),
        }

    def upload_document(self, filename: str, content_bytes: bytes) -> DocumentRecord:
        safe_name = re.sub(r"[^a-zA-Z0-9._\-\u00C0-\u024F\u1E00-\u1EFF ]+", "_", filename).strip()
        if not safe_name:
            safe_name = f"document_{uuid.uuid4().hex[:6]}.txt"
        dest = self.uploads_dir / safe_name
        dest.write_bytes(content_bytes)

        text, warnings = self._extract_file_text_with_warnings(dest)
        if not text.strip():
            dest.unlink(missing_ok=True)
            raise ValueError("Tệp không chứa văn bản có thể trích xuất được (nếu là PDF scan, cần cài OCR).")

        doc_id = f"upload_{dest.stem}_{uuid.uuid4().hex[:4]}"
        has_md_headings = dest.suffix.lower() == ".md" or (
            dest.suffix.lower() in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,3}\s+", text))
        )
        with self.cms_memory.lock:
            before_count = len(self.chunks)
            rec = self._add_document_from_text(
                doc_id=doc_id,
                name=safe_name,
                source_path=f"webapp/uploads/{safe_name}",
                text=text,
                category="uploaded",
                is_markdown=has_md_headings,
                is_paper_pages=(dest.suffix.lower() == ".pdf"),
                warnings=warnings,
            )
            new_chunks = self.chunks[before_count:]
            self._index_incremental_chunks(new_chunks)
        return rec

    def update_document_version(self, doc_id: str, filename: str, content_bytes: bytes) -> DocumentRecord:
        """Updates an existing document to a new version while preserving doc_id and re-indexing SA-CMS."""
        old_rec = self.documents.get(doc_id)
        if old_rec is None:
            raise KeyError(f"Không tìm thấy tài liệu '{doc_id}'.")

        safe_name = re.sub(r"[^a-zA-Z0-9._\-\u00C0-\u024F\u1E00-\u1EFF ]+", "_", filename).strip()
        if not safe_name:
            safe_name = old_rec.name or f"document_{uuid.uuid4().hex[:6]}.txt"
        dest = self.uploads_dir / safe_name
        dest.write_bytes(content_bytes)

        text, warnings = self._extract_file_text_with_warnings(dest)
        if not text.strip():
            dest.unlink(missing_ok=True)
            raise ValueError("Tệp phiên bản mới không chứa văn bản có thể trích xuất được.")

        has_md_headings = dest.suffix.lower() == ".md" or (
            dest.suffix.lower() in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,3}\s+", text))
        )
        next_version = int(old_rec.version) + 1
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        with self.cms_memory.lock:
            old_sec_map = self.cms_memory.get_section_text_map(doc_id)
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self.cms_memory.remove_document(doc_id)
            self.vector_store.delete_by_doc_id(doc_id)
            self._self_study_cache.pop(doc_id, None)

            before_count = len(self.chunks)
            rec = self._add_document_from_text(
                doc_id=doc_id,
                name=safe_name,
                source_path=f"webapp/uploads/{safe_name}",
                text=text,
                category="uploaded",
                is_markdown=has_md_headings,
                is_paper_pages=(dest.suffix.lower() == ".pdf"),
                warnings=warnings,
            )
            rec.version = next_version
            rec.added_at = old_rec.added_at
            rec.updated_at = now_str
            rec.enabled = old_rec.enabled
            rec.self_study_consolidated = False
            rec.self_study_qa_count = 0

            new_sec_map = self.cms_memory.get_section_text_map(doc_id)
            delta = self.cms_memory.diff_document_versions(
                doc_id=doc_id,
                doc_name=safe_name,
                from_version=int(old_rec.version),
                to_version=next_version,
                old_sections=old_sec_map,
                new_sections=new_sec_map,
            )
            self.cms_memory.record_version_delta(doc_id, delta)

            self._recompute_bm25_stats()
            new_chunks = self.chunks[before_count:]
            if new_chunks:
                self.vector_store.upsert_chunks([self._to_vector_payload(ch) for ch in new_chunks])
        return rec

    def consolidate_self_study_qa(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Generates Self-Study QA pairs for `doc_id` and consolidates high-quality pairs
        into SA-CMS (L2/L3 + BM25 + Vector index) to strengthen multi-scale memory recall.
        """
        rec = self.documents.get(doc_id)
        if rec is None:
            return None

        self._self_study_cache.pop(doc_id, None)
        ss_data = self.get_self_study_qa(doc_id)
        if ss_data is None:
            return None

        ss_chunks: List[DocChunk] = []
        idx = 0
        for sec in ss_data.get("sections", []):
            sec_title = str(sec.get("section_title", "Tổng quan"))
            for qa in sec.get("qa_pairs", []):
                if qa.get("quality_flag") != "ok":
                    continue
                lvl = 2 if qa.get("level") == "L2" else 3
                qa_text = (
                    f"[Tự học SA-CMS {qa.get('level', 'L2')}] "
                    f"Câu hỏi: {qa.get('question', '')}\n"
                    f"Trả lời củng cố: {qa.get('answer', '')}"
                )
                ch = DocChunk(
                    chunk_id=f"{doc_id}_ss_{idx}",
                    doc_id=doc_id,
                    doc_name=rec.name,
                    section=f"[Self-Study {qa.get('level', 'L2')}] {sec_title}",
                    text=qa_text,
                    level=lvl,
                    order_index=10000 + idx,
                    section_path=f"{sec_title} > Self-Study",
                )
                ch.tokens = tokenize(ch.section + " " + ch.text)
                counts: Dict[str, int] = {}
                for t in ch.tokens:
                    counts[t] = counts.get(t, 0) + 1
                ch.token_counts = counts
                ch.bigrams = make_bigrams(ch.tokens)
                ss_chunks.append(ch)
                idx += 1

        with self.cms_memory.lock:
            # Remove any previous self-study chunks for idempotency
            self.chunks = [c for c in self.chunks if not (c.doc_id == doc_id and "_ss_" in c.chunk_id)]
            self.chunks.extend(ss_chunks)
            doc_all_chunks = [c for c in self.chunks if c.doc_id == doc_id]
            self.cms_memory.index_document(doc_id, rec.name, doc_all_chunks, warnings=rec.warnings)
            rec.num_chunks = len(doc_all_chunks)
            rec.self_study_consolidated = True
            rec.self_study_qa_count = len(ss_chunks)
            rec.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
            self._recompute_bm25_stats()
            if ss_chunks:
                self.vector_store.upsert_chunks([self._to_vector_payload(ch) for ch in ss_chunks])

        return {
            "doc_id": doc_id,
            "doc_name": rec.name,
            "consolidated_qa_count": len(ss_chunks),
            "total_doc_chunks": rec.num_chunks,
            "total_chunks": len(self.chunks),
            "consolidated_at": rec.updated_at,
        }

    def export_memory_snapshot(self, snapshots_dir: Path, note: str = "") -> Dict[str, Any]:
        """Serializes the complete SA-CMS knowledge base and chunk index to a JSON backup file."""
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"sa_cms_snapshot_{stamp}_{uuid.uuid4().hex[:6]}.json"
        out_path = snapshots_dir / fname

        with self.cms_memory.lock:
            docs_payload = [rec.to_dict() for rec in self.documents.values()]
            chunks_payload = [
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_name": ch.doc_name,
                    "section": ch.section,
                    "text": ch.text,
                    "section_id": ch.section_id,
                    "parent_section_id": ch.parent_section_id,
                    "node_id": ch.node_id,
                    "parent_id": ch.parent_id,
                    "section_path": ch.section_path,
                    "level": ch.level,
                    "order_index": ch.order_index,
                    "is_heading": ch.is_heading,
                    "page_number": ch.page_number,
                    "start_position": ch.start_position,
                    "end_position": ch.end_position,
                    "embedding_id": ch.embedding_id,
                }
                for ch in self.chunks
            ]
            snapshot_obj = {
                "schema_version": 1,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "note": note,
                "hidden_builtins": sorted(self._hidden_builtins),
                "documents": docs_payload,
                "chunks": chunks_payload,
            }
            out_path.write_text(json.dumps(snapshot_obj, ensure_ascii=False), encoding="utf-8")
            total_chars = sum(int(d.get("char_count", 0)) for d in docs_payload)

        rel_path = str(out_path.relative_to(self.root)).replace("\\", "/") if out_path.is_relative_to(self.root) else str(out_path)
        return {
            "mem_path": rel_path,
            "doc_count": len(docs_payload),
            "chunk_count": len(chunks_payload),
            "tokens_est": max(1, total_chars // 4),
        }

    def restore_memory_snapshot(self, snapshot_path: Path) -> Dict[str, Any]:
        """Restores the complete SA-CMS knowledge base, L1/L2/L3 memory, BM25 & vector index from a backup file."""
        p = Path(snapshot_path)
        if not p.is_absolute():
            p = self.root / p
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp sao lưu bộ nhớ: {snapshot_path}")

        data = json.loads(p.read_text(encoding="utf-8"))
        docs_raw = data.get("documents", [])
        chunks_raw = data.get("chunks", [])

        with self.cms_memory.lock:
            for existing_id in list(self.documents.keys()):
                self.cms_memory.remove_document(existing_id)
                self.vector_store.delete_by_doc_id(existing_id)
            self.documents.clear()
            self.chunks.clear()
            self._self_study_cache.clear()

            self._hidden_builtins = set(data.get("hidden_builtins", []))
            self._save_hidden_builtins()

            for d in docs_raw:
                rec = DocumentRecord(
                    doc_id=str(d["doc_id"]),
                    name=str(d["name"]),
                    source_path=str(d.get("source_path", "")),
                    category=str(d.get("category", "uploaded")),
                    num_chunks=int(d.get("num_chunks", 0)),
                    char_count=int(d.get("char_count", 0)),
                    added_at=str(d.get("added_at", "")),
                    enabled=bool(d.get("enabled", True)),
                    warnings=list(d.get("warnings", [])),
                    version=int(d.get("version", 1)),
                    updated_at=str(d.get("updated_at", "")),
                    self_study_consolidated=bool(d.get("self_study_consolidated", False)),
                    self_study_qa_count=int(d.get("self_study_qa_count", 0)),
                )
                self.documents[rec.doc_id] = rec

            chunks_by_doc: Dict[str, List[DocChunk]] = {}
            for c in chunks_raw:
                ch = DocChunk(
                    chunk_id=str(c["chunk_id"]),
                    doc_id=str(c["doc_id"]),
                    doc_name=str(c["doc_name"]),
                    section=str(c.get("section", "Tổng quan")),
                    text=str(c.get("text", "")),
                    section_id=str(c.get("section_id", "")),
                    parent_section_id=c.get("parent_section_id"),
                    node_id=str(c.get("node_id", "")),
                    parent_id=c.get("parent_id"),
                    section_path=str(c.get("section_path", "")),
                    level=int(c.get("level", 4)),
                    order_index=int(c.get("order_index", 0)),
                    is_heading=bool(c.get("is_heading", False)),
                    page_number=c.get("page_number"),
                    start_position=int(c.get("start_position", 0)),
                    end_position=int(c.get("end_position", 0)),
                    embedding_id=str(c.get("embedding_id", "")),
                )
                ch.tokens = tokenize(ch.section + " " + ch.text)
                counts: Dict[str, int] = {}
                for t in ch.tokens:
                    counts[t] = counts.get(t, 0) + 1
                ch.token_counts = counts
                ch.bigrams = make_bigrams(ch.tokens)
                self.chunks.append(ch)
                chunks_by_doc.setdefault(ch.doc_id, []).append(ch)

            for did, rec in self.documents.items():
                doc_chs = chunks_by_doc.get(did, [])
                rec.num_chunks = len(doc_chs)
                self.cms_memory.index_document(did, rec.name, doc_chs, warnings=rec.warnings)
                restored_aliases = extract_document_aliases("\n".join(c.text for c in doc_chs))
                if restored_aliases:
                    self.cms_memory.register_document_aliases(did, restored_aliases)

            self._rebuild_index()

        return {
            "restored_documents": len(self.documents),
            "restored_chunks": len(self.chunks),
            "documents": self.list_documents(),
        }

    def delete_document(self, doc_id: str) -> bool:
        """
        Deletes ANY document from the active Knowledge Base:
        - Uploaded documents: removed from memory index AND deleted from `webapp/uploads/`.
        - Built-in project documents: removed from memory index & persisted as hidden
          (without deleting actual source files on disk; can be restored anytime).
        """
        with self.cms_memory.lock:
            rec = self.documents.get(doc_id)
            if not rec:
                return False
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            del self.documents[doc_id]
            if rec.category == "uploaded":
                fpath = self.root / rec.source_path
                if fpath.exists():
                    fpath.unlink(missing_ok=True)
            else:
                self._hidden_builtins.add(doc_id)
                self._save_hidden_builtins()
            self.cms_memory.remove_document(doc_id)
            self._recompute_bm25_stats()
            self.vector_store.delete_by_doc_id(doc_id)
            self._self_study_cache.clear()
        return True

    def clear_all_documents(self) -> int:
        """Deletes every document currently in the Knowledge Base in O(1) index rebuild."""
        with self.cms_memory.lock:
            count = len(self.documents)
            if count == 0:
                return 0
            builtins_changed = False
            for did, rec in list(self.documents.items()):
                if rec.category == "uploaded":
                    fpath = self.root / rec.source_path
                    if fpath.exists() and fpath.is_file():
                        try:
                            fpath.unlink()
                        except OSError:
                            pass
                elif rec.category == "builtin":
                    self._hidden_builtins.add(did)
                    builtins_changed = True
                self.cms_memory.remove_document(did)
            if builtins_changed:
                self._save_hidden_builtins()
            self.documents.clear()
            self.chunks.clear()
            self._df.clear()
            self._total_tokens_len = 0
            self._avg_dl = 1.0
            self._self_study_cache.clear()
            self.vector_store.clear()
        return count

    def set_documents_enabled(self, mode: str = "all", doc_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Batch-toggles active documents ('uploads_only', 'all', 'none', or explicit `doc_ids`)."""
        m = (mode or "all").strip().lower()
        target_set = set(doc_ids or [])
        with self.cms_memory.lock:
            for did, rec in self.documents.items():
                if m == "uploads_only":
                    rec.enabled = rec.category == "uploaded"
                elif m == "builtins_only":
                    rec.enabled = rec.category == "builtin"
                elif m == "none":
                    rec.enabled = False
                elif m == "ids":
                    rec.enabled = did in target_set
                else:
                    rec.enabled = True
        return {
            "mode": m,
            "enabled_count": sum(1 for d in self.documents.values() if d.enabled),
            "total_documents": len(self.documents),
            "documents": self.list_documents(),
        }

    def restore_builtin_documents(self) -> int:
        """Restores any previously deleted built-in project documents."""
        before = len(self.documents)
        self._hidden_builtins.clear()
        self._save_hidden_builtins()
        self._load_builtin_documents()
        self._rebuild_index()
        return len(self.documents) - before

    def has_hidden_builtins(self) -> bool:
        return len(self._hidden_builtins) > 0

    def toggle_document(self, doc_id: str, enabled: bool) -> Optional[DocumentRecord]:
        rec = self.documents.get(doc_id)
        if not rec:
            return None
        rec.enabled = enabled
        return rec

    def list_documents(self) -> List[Dict[str, Any]]:
        return [d.to_dict() for d in self.documents.values()]

    # -------------------------------------------------------------------------
    # BM25 + Phrase Boost Retrieval
    # -------------------------------------------------------------------------
    def _recompute_bm25_stats(self) -> None:
        df: Dict[str, int] = {}
        total_len = 0
        for ch in self.chunks:
            total_len += len(ch.tokens)
            for term in ch.token_counts.keys():
                df[term] = df.get(term, 0) + 1
        self._df = df
        self._total_tokens_len = total_len
        self._avg_dl = max(1.0, total_len / max(1, len(self.chunks)))

    @staticmethod
    def _to_vector_payload(ch: DocChunk) -> Dict[str, Any]:
        """Dual-text contextual payload: enriches embedding with doc/section header without polluting raw BM25 text."""
        short_doc = ch.doc_name.split(" (")[0]
        sec_path = ch.section_path or ch.section
        return {
            "chunk_id": ch.chunk_id,
            "doc_id": ch.doc_id,
            "doc_name": ch.doc_name,
            "section": sec_path,
            "text": ch.text,
            "embed_text": f"[Tài liệu: {short_doc} | Mục: {sec_path}]\n{ch.text}",
        }

    def _index_incremental_chunks(self, new_chunks: List[DocChunk]) -> None:
        """Incrementally updates BM25 stats and upserts only new chunks to VectorStore."""
        if not new_chunks:
            return
        for ch in new_chunks:
            self._total_tokens_len += len(ch.tokens)
            for term in ch.token_counts.keys():
                self._df[term] = self._df.get(term, 0) + 1
        self._avg_dl = max(1.0, self._total_tokens_len / max(1, len(self.chunks)))
        self._self_study_cache.clear()
        self.vector_store.upsert_chunks([self._to_vector_payload(ch) for ch in new_chunks])

    def _rebuild_index(self, force: bool = False) -> None:
        with self.cms_memory.lock:
            self._recompute_bm25_stats()
            self._self_study_cache.clear()
            if not force:
                stored_ids = self.vector_store.stored_chunk_ids()
                current_ids = {ch.chunk_id for ch in self.chunks}
                if stored_ids is not None and stored_ids == current_ids:
                    return
            self.vector_store.clear()
            if self.chunks:
                self.vector_store.upsert_chunks([self._to_vector_payload(ch) for ch in self.chunks])

    def _fuzzy_expand_tokens(self, tokens: List[str]) -> List[str]:
        """Strict typo-only fuzzy expansion (cutoff=0.82, len>=6, non-numeric, same initial char)."""
        if not self._df:
            return tokens
        vocab_cands = [t for t in self._df.keys() if len(t) >= 6 and not t.isdigit()]
        if not vocab_cands:
            return tokens
        out: List[str] = []
        for qt in tokens:
            out.append(qt)
            if len(qt) >= 6 and qt not in self._df and not qt.isdigit():
                digit_ratio = sum(ch.isdigit() for ch in qt) / len(qt)
                if digit_ratio >= 0.4:
                    continue
                same_head = [v for v in vocab_cands if v[0] == qt[0] and abs(len(v) - len(qt)) <= 2]
                if not same_head:
                    continue
                matches = difflib.get_close_matches(qt, same_head, n=1, cutoff=0.82)
                if matches:
                    out.append(matches[0])
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
        out_meta: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        norm_query = strip_accents(query.lower())
        with self.cms_memory.lock:
            allowed_ids = (
                set(active_doc_ids)
                if active_doc_ids is not None
                else {d.doc_id for d in self.documents.values() if d.enabled}
            )
            has_builtin_active = any(did.startswith("builtin_") for did in allowed_ids)
            has_upload_active = any(not did.startswith("builtin_") for did in allowed_ids)

            q_tokens = expand_query_tokens(query, include_ml_synonyms=has_builtin_active)
            # Scoped Zero-LLM Document Alias Graph + multi-word bilingual technical bridge
            alias_tokens, matched_aliases = self.cms_memory.expand_with_doc_aliases(query, allowed_ids)
            bilingual_tokens = expand_bilingual_bridge_terms(query)
            if alias_tokens:
                q_tokens = list(q_tokens) + list(alias_tokens)
            if bilingual_tokens:
                q_tokens = list(q_tokens) + list(bilingual_tokens)
            if not q_tokens:
                return []
            q_tokens = self._fuzzy_expand_tokens(q_tokens)
            q_base_tokens = tokenize(query)
            q_base_set = set(q_base_tokens)
            q_accent_tokens = tokenize_accent(query)
            q_bigrams = make_bigrams(q_base_tokens)
            ext_sem_terms = list(dict.fromkeys(list(alias_tokens) + list(bilingual_tokens)))
            alias_q_str = f"{query} {' '.join(ext_sem_terms)}".strip() if ext_sem_terms else None

            # Detect explicitly mentioned document filenames/stems/numeric IDs so queries targeting 1-2 specific files lock cleanly
            mentioned_doc_ids: Set[str] = set()
            for did in allowed_ids:
                rec = self.documents.get(did)
                if rec is None:
                    continue
                raw_name = strip_accents(rec.name.lower())
                stem = strip_accents(Path(rec.name.split(" (")[0]).stem.lower())
                stem_clean = re.sub(r"^[0-9a-f]{8}_", "", stem)
                stem_spaced = re.sub(r"[_\-]+", " ", stem_clean).strip()
                prefix_id_match = re.match(r"^([a-z0-9]{6,})", stem_clean)
                prefix_id = prefix_id_match.group(1) if prefix_id_match else ""
                if (
                    (len(stem_clean) >= 4 and stem_clean in norm_query)
                    or (len(stem_spaced) >= 5 and stem_spaced in norm_query)
                    or (len(raw_name.split(" (")[0]) >= 5 and raw_name.split(" (")[0] in norm_query)
                    or (len(prefix_id) >= 6 and re.search(rf"(?<![a-z0-9]){re.escape(prefix_id)}(?![a-z0-9])", norm_query))
                ):
                    mentioned_doc_ids.add(did)

            n_docs = max(1, len(self.chunks))
            k1, b = 1.5, 0.75

            # Detect explicit table / figure / chapter / section queries
            table_nums = re.findall(r"(?:table|bang)\s*(\d+)", norm_query)
            fig_nums = re.findall(r"(?:figure|fig|hinh)\s*(\d+)", norm_query)
            eq_nums = re.findall(r"(?:eq|equation|cong thuc|phuong trinh)\.?\s*\(?(\d+)\)?", norm_query)
            chap_nums = re.findall(r"(?:chuong|chapter|phan)\s*(\d+)", norm_query)
            wants_all = any(
                kw in norm_query
                for kw in (
                    "tong quan", "tom tat", "tat ca", "toan bo", "noi dung",
                    "chi tiet", "day du", "tron bo", "overview", "summarize", "all",
                )
            )
            asks_boilerplate = any(
                kw in norm_query
                for kw in ("muc luc", "loi cam on", "loi cam doan", "viet tat", "ky hieu", "tai lieu tham khao")
            )

            # Step 1 (Level 1 — Đoạn): score individual chunks via BM25 + exact diacritic/bigram/filename boosts
            scored: List[Tuple[float, DocChunk]] = []
            q_unique = list(dict.fromkeys(q_tokens))
            idf_cache = {
                term: math.log(1.0 + (n_docs - self._df.get(term, 1) + 0.5) / (self._df.get(term, 1) + 0.5))
                for term in q_unique
            }

            for ch in self.chunks:
                if ch.doc_id not in allowed_ids:
                    continue
                dl = max(1, len(ch.tokens))
                score = 0.0
                tc = ch.token_counts
                for term in q_unique:
                    tf = tc.get(term, 0)
                    if tf == 0:
                        continue
                    score += idf_cache[term] * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))

                if score <= 0.0:
                    continue

                sec_norm = ch.norm_section
                txt_norm = ch.norm_text

                # Exact Vietnamese diacritic & exact bigram phrase precision boost
                if q_accent_tokens and ch.accent_tokens:
                    ac_ov = len(q_accent_tokens & ch.accent_tokens) / len(q_accent_tokens)
                    if ac_ov > 0.0:
                        score *= 1.0 + 0.35 * ac_ov
                if q_bigrams and ch.bigrams:
                    bg_ov = len(q_bigrams & ch.bigrams) / len(q_bigrams)
                    if bg_ov > 0.0:
                        score *= 1.0 + 0.45 * bg_ov
                if q_base_set and ch.section_tokens:
                    sec_ov = len(q_base_set & ch.section_tokens) / len(q_base_set)
                    if sec_ov > 0.0:
                        score *= 1.0 + 0.45 * sec_ov
                if ch.doc_id in mentioned_doc_ids:
                    score *= 3.0

                # Strong heading/entity boost for Table N, Figure N, Equation N, Chapter N
                for cn in chap_nums:
                    is_target_chap = bool(
                        re.search(rf"(?:chuong|chapter|phan)\s*{cn}\b", sec_norm)
                        or re.match(rf"^{cn}(?:\.\d+)*\b", sec_norm)
                    )
                    if is_target_chap:
                        score *= 6.0
                    else:
                        score *= 0.2
                # Filter/strongly suppress administrative boilerplate, TOC & abbreviation lists
                if not asks_boilerplate and ch.is_boilerplate:
                    score *= 0.05

                for tn in table_nums:
                    if f"table {tn}" in sec_norm or f"bang {tn}" in sec_norm:
                        score *= 4.5
                    elif f"table {tn}" in txt_norm or f"bang {tn}" in txt_norm:
                        score *= 1.3
                for fn in fig_nums:
                    if f"figure {fn}" in sec_norm or f"fig. {fn}" in sec_norm or f"hinh {fn}" in sec_norm:
                        score *= 4.0
                    elif f"figure {fn}" in txt_norm or f"fig. {fn}" in txt_norm or f"hinh {fn}" in txt_norm:
                        score *= 1.3
                for en in eq_nums:
                    if f"({en})" in ch.text or f"eq. {en}" in txt_norm or f"equation {en}" in txt_norm:
                        score *= 2.2

                # Built-in paper boosts ONLY apply when no user uploads dominate or query explicitly targets paper artifacts
                if (table_nums or fig_nums) and ch.doc_id == "builtin_report" and not has_upload_active:
                    score *= 1.45
                if any(kw in norm_query for kw in ("checkpoint", "tien do", "rtx", "huan luyen")) and ch.doc_id == "builtin_handoff" and not has_upload_active:
                    score *= 1.65

                if ch.doc_id.startswith("upload_"):
                    score *= 1.25
                elif not has_upload_active and ch.doc_id in ("builtin_report", "builtin_mapping", "builtin_handoff"):
                    is_vi_query = any(ord(c) > 127 for c in query) or any(
                        w in norm_query for w in ("la gi", "so sanh", "ket qua", "bang", "huan luyen")
                    )
                    if is_vi_query:
                        score *= 1.15

                scored.append((score, ch))

            # Dual-Space Semantic Vector Search (Hash+Concept + Corpus LSA) with distribution stats
            vec_res = self.vector_store.search_with_stats(
                query=query,
                top_k=max(top_k * 4, 24),
                allowed_doc_ids=allowed_ids,
                alias_expanded_query=alias_q_str,
            )
            vec_hits = vec_res["hits"]
            vec_stats = vec_res["stats"]
            vec_score_map: Dict[str, float] = {h["chunk_id"]: float(h["vector_score"]) for h in vec_hits}
            raw_bm25_map: Dict[str, float] = {ch.chunk_id: sc for sc, ch in scored}

            # Backfill exact vector score for top-24 BM25 chunks so BM25 #1 never gets silent vector_score=0.0
            bm25_ranked = sorted(scored, key=lambda x: x[0], reverse=True)
            missing_vec_ids = [ch.chunk_id for _, ch in bm25_ranked[:24] if ch.chunk_id not in vec_score_map]
            if missing_vec_ids:
                vec_score_map.update(
                    self.vector_store.score_chunk_ids(query, missing_vec_ids, alias_expanded_query=alias_q_str)
                )

            if out_meta is not None:
                out_meta["vec_stats"] = vec_stats
                out_meta["matched_aliases"] = matched_aliases
                out_meta["alias_tokens"] = alias_tokens
                out_meta["bilingual_tokens"] = bilingual_tokens
                out_meta["mentioned_doc_ids"] = sorted(mentioned_doc_ids)

            # Adaptive Weighted RRF (k=30) + bounded channel magnitude tie-breaker
            RRF_K = 30.0
            is_exact_id = bool(
                table_nums or fig_nums or eq_nums or chap_nums or mentioned_doc_ids
                or re.search(r"\b\d{6,}\b", norm_query)
            )
            if is_exact_id:
                w_lex, w_vec = 0.68, 0.32
            elif matched_aliases or not bm25_ranked:
                w_lex, w_vec = 0.45, 0.55
            else:
                w_lex, w_vec = 0.56, 0.44

            rank_bm25: Dict[str, int] = {ch.chunk_id: r for r, (_, ch) in enumerate(bm25_ranked, 1)}
            qual_vec_hits = [h for h in vec_hits if float(h["vector_score"]) >= 0.14]
            rank_vec: Dict[str, int] = {h["chunk_id"]: r for r, h in enumerate(qual_vec_hits, 1)}
            max_raw_bm25 = bm25_ranked[0][0] if bm25_ranked else 1.0

            chunk_by_id = {ch.chunk_id: ch for ch in self.chunks if ch.doc_id in allowed_ids}
            cand_ids = list(dict.fromkeys([ch.chunk_id for _, ch in bm25_ranked[:60]] + [h["chunk_id"] for h in qual_vec_hits]))

            l1_candidates: List[Tuple[float, DocChunk]] = []
            bm25_map: Dict[str, Tuple[float, DocChunk]] = {}
            for cid in cand_ids:
                ch = chunk_by_id.get(cid)
                if ch is None:
                    continue
                rb = rank_bm25.get(cid)
                rv = rank_vec.get(cid)
                raw_b = raw_bm25_map.get(cid, 0.0)
                v_sc = vec_score_map.get(cid, 0.0)

                # For zero-BM25 vector-only candidates, require meaningful semantic similarity
                if rb is None and v_sc < 0.22:
                    continue

                # Downweight single-syllable stray BM25 hits on multi-word queries so strong semantic matches win cleanly
                lex_conf = 1.0
                if rb is not None and not is_exact_id and len(q_base_tokens) >= 4:
                    base_hit_cnt = sum(1 for t in q_base_tokens if t in ch.token_counts)
                    if base_hit_cnt <= 1 and not (q_bigrams and (q_bigrams & ch.bigrams)):
                        lex_conf = 0.45

                rrf_sc = (lex_conf * w_lex / (RRF_K + rb) if rb is not None else 0.0) + (w_vec / (RRF_K + rv) if rv is not None else 0.0)
                norm_b = min(1.0, raw_b / max(max_raw_bm25, 1.0)) if raw_b > 0.0 else 0.0
                norm_v = min(1.0, max(0.0, v_sc))
                # Pure cross-lingual / semantic multi-concept rescue when exact BM25 overlap is 0
                if rb is None and v_sc >= 0.36:
                    rrf_sc *= 1.35
                l1_sc = rrf_sc + 0.018 * (lex_conf * w_lex * norm_b) + 0.032 * (w_vec * norm_v)

                # Apply structural guard/boost consistently to vector-only candidates too
                if not asks_boilerplate and ch.is_boilerplate:
                    l1_sc *= 0.12
                if ch.doc_id in mentioned_doc_ids:
                    l1_sc *= 1.45
                if chap_nums and rb is None:
                    sec_n = ch.norm_section
                    in_chap = any(
                        re.search(rf"(?:chuong|chapter|phan)\s*{cn}\b", sec_n)
                        or re.match(rf"^{cn}(?:\.\d+)*\b", sec_n)
                        for cn in chap_nums
                    )
                    l1_sc *= 1.35 if in_chap else 0.25
                l1_candidates.append((l1_sc, ch))

            # Step 2 & 3 (Đoạn -> Mục -> Tài liệu): bottom-up consolidation with Additive-Bounded Dynamic Weights
            qa_info = QueryUnderstanding.analyze(query)
            dyn_weights = compute_dynamic_weights(qa_info["cms_weight_mode"])
            routing = self.cms_memory.route_bottom_up(query, l1_candidates, allowed_ids, weights=dyn_weights)
            sec_boost = routing["section_boost"]
            doc_boost = routing["document_boost"]
            w1, w2, w3 = dyn_weights["w1"], dyn_weights["w2"], dyn_weights["w3"]
            for l1_sc, ch in l1_candidates:
                sb = sec_boost.get((ch.doc_id, ch.section), 0.0)
                db = doc_boost.get(ch.doc_id, 0.0)
                final_sc = l1_sc * (1.0 + 0.35 * (w2 * sb + w3 * db))
                bm25_map[ch.chunk_id] = (final_sc, ch)

        fused = sorted(bm25_map.values(), key=lambda x: x[0], reverse=True)

        # Batched Sub-Window Max-Sim rerank on top-12 candidates (1 batched vector call, <3ms!)
        if len(fused) >= 2:
            sub_q = alias_q_str or query
            top_n_sub = min(12, len(fused))
            all_wins: List[str] = []
            win_slices: List[Tuple[int, int]] = []
            for _, ch in fused[:top_n_sub]:
                raw_wins = [p.strip() for p in re.split(r"\n\s*\n+", ch.text.strip()) if len(p.strip()) >= 20][:5]
                if len(raw_wins) >= 2:
                    s_i = len(all_wins)
                    all_wins.extend(raw_wins)
                    win_slices.append((s_i, len(all_wins)))
                else:
                    win_slices.append((0, 0))
            all_win_scores = self.vector_store.score_texts(sub_q, all_wins) if all_wins else []
            rescored_head: List[Tuple[float, DocChunk]] = []
            for idx_w, (sc, ch) in enumerate(fused[:top_n_sub]):
                s_i, e_i = win_slices[idx_w]
                if e_i > s_i and all_win_scores:
                    max_win = max(all_win_scores[s_i:e_i])
                    sc = sc * (1.0 + 0.22 * max_win)
                rescored_head.append((sc, ch))
            fused = sorted(rescored_head, key=lambda x: x[0], reverse=True) + fused[top_n_sub:]

        # Reranker: bounded O(1) Token Jaccard + Vector MMR dedup on top-60 candidates WITHIN the same document
        reranked: List[Tuple[float, DocChunk]] = []
        seen_tok_sets: Dict[str, List[set]] = {}
        seen_vecs_by_doc: Dict[str, List[Any]] = {}
        seen_sections_cmp: Dict[str, int] = {}
        chunk_vecs = self.vector_store.get_chunk_vectors([ch.chunk_id for _, ch in fused[:60]])
        for sc, ch in fused[:60]:
            tok_set = set(ch.tokens)
            ch_vec = chunk_vecs.get(ch.chunk_id)
            is_dup = False
            for prev_t in seen_tok_sets.get(ch.doc_id, []):
                if tok_set and prev_t:
                    jacc = len(tok_set & prev_t) / max(1, len(tok_set | prev_t))
                    if jacc >= 0.85:
                        is_dup = True
                        break
            if not is_dup and ch_vec is not None:
                for prev_v in seen_vecs_by_doc.get(ch.doc_id, []):
                    if float(ch_vec @ prev_v) >= 0.92:
                        is_dup = True
                        break
            if is_dup:
                continue
            adj_sc = sc
            sec_lower = ch.norm_section
            if any(noise in sec_lower for noise in ("tai lieu tham khao", "references", "bibliography", "muc luc")):
                adj_sc *= 0.35
            if qa_info["is_compare"]:
                cnt = seen_sections_cmp.get(ch.section, 0)
                if cnt >= 2:
                    adj_sc *= 0.65
                seen_sections_cmp[ch.section] = cnt + 1
            seen_tok_sets.setdefault(ch.doc_id, []).append(tok_set)
            if ch_vec is not None:
                seen_vecs_by_doc.setdefault(ch.doc_id, []).append(ch_vec)
            reranked.append((adj_sc, ch))

        # Adaptive Intent-Aware Routing:
        # - Multi-Doc Synthesis when comparing, summarizing multiple files, OR asking a shared concept across >=2 matching files
        # - Single-Doc Precision Lock by default (margin-based under RRF scale!)
        is_concept_q = detect_concept_query(query)["is_concept"]
        explicit_multidoc = (
            bool(qa_info["is_compare"])
            or len(mentioned_doc_ids) >= 2
            or any(
                kw in norm_query
                for kw in ("tat ca", "toan bo", "cac tai lieu", "cac file", "nhieu file", "tong hop", "so sanh", "compare", "all docs", "all files")
            )
            or (wants_all and len(allowed_ids) >= 2 and not chap_nums and len(mentioned_doc_ids) != 1)
        )

        def _select_multidoc_top(candidates: List[Tuple[float, DocChunk]], base_k: int) -> List[Tuple[float, DocChunk]]:
            if not candidates:
                return []
            doc_buckets: Dict[str, List[Tuple[float, DocChunk]]] = {}
            for sc, ch in candidates:
                doc_buckets.setdefault(ch.doc_id, []).append((sc, ch))
            if len(doc_buckets) <= 1:
                return candidates[:base_k]

            doc_ranked = sorted(
                doc_buckets.items(),
                key=lambda kv: kv[1][0][0],
                reverse=True,
            )

            # Single-Doc Precision Lock (default for specific fact/lookup queries)
            if not explicit_multidoc:
                if len(mentioned_doc_ids) == 1:
                    only_did = next(iter(mentioned_doc_ids))
                    if only_did in doc_buckets:
                        return doc_buckets[only_did][:base_k]
                top1_did, top1_chs = doc_ranked[0]
                s1 = top1_chs[0][0]
                s2 = doc_ranked[1][1][0][0]
                b1 = raw_bm25_map.get(top1_chs[0][1].chunk_id, 0.0)
                b2 = raw_bm25_map.get(doc_ranked[1][1][0][1].chunk_id, 0.0)
                margin = (s1 - s2) / max(s1, 1e-6)

                # General concept question without a named file: allow top 2-3 genuinely matching docs!
                if is_concept_q and len(mentioned_doc_ids) == 0 and s2 >= 0.78 * s1 and (b2 >= 1.5 or vec_score_map.get(doc_ranked[1][1][0][1].chunk_id, 0.0) >= 0.24):
                    multi_concept_docs = [
                        (did, chs)
                        for did, chs in doc_ranked[:4]
                        if chs[0][0] >= 0.76 * s1 and (raw_bm25_map.get(chs[0][1].chunk_id, 0.0) >= 1.2 or vec_score_map.get(chs[0][1].chunk_id, 0.0) >= 0.22)
                    ]
                    if len(multi_concept_docs) >= 2:
                        eff_k = min(10, max(base_k, 2 * len(multi_concept_docs)))
                        picked_c: List[Tuple[float, DocChunk]] = []
                        for slot in range(2):
                            for _, chs in multi_concept_docs:
                                if slot < len(chs) and len(picked_c) < eff_k:
                                    picked_c.append(chs[slot])
                        picked_c.sort(key=lambda x: x[0], reverse=True)
                        return picked_c[:eff_k]

                if margin >= 0.12 or (b1 >= 1.30 * max(b2, 1e-6) and not is_concept_q):
                    # Clear winning document -> hard-lock 100% to that file (0 cross-file noise)
                    return top1_chs[:base_k]
                # Genuine near-tie: keep ONLY top-2 docs with tight cutoff
                allowed_top2 = {top1_did, doc_ranked[1][0]}
                tight = [(sc, ch) for sc, ch in candidates if ch.doc_id in allowed_top2 and sc >= 0.80 * s1]
                return (tight or top1_chs)[:base_k]

            # Explicit Multi-Doc Synthesis / Comparison / Overview
            best_doc_score = doc_ranked[0][1][0][0]
            selected_docs = [
                (did, chs)
                for did, chs in doc_ranked[:8]
                if chs[0][0] >= best_doc_score * 0.45
            ] or doc_ranked[:1]
            eff_k = min(15, max(base_k, 2 * len(selected_docs)))
            per_doc_quota = max(2, math.ceil(eff_k / max(1, len(selected_docs))))
            picked: List[Tuple[float, DocChunk]] = []
            for slot in range(per_doc_quota):
                for _, chs in selected_docs:
                    if slot < len(chs) and len(picked) < eff_k:
                        picked.append(chs[slot])
            picked.sort(key=lambda x: x[0], reverse=True)
            return picked[:eff_k]

        reranked.sort(key=lambda x: x[0], reverse=True)

        matched_section_exact = False
        token_budget_fallback = False
        TOKEN_BUDGET = 3500
        CHAPTER_TOKEN_BUDGET = 12000

        def _is_toc_chunk(ch: DocChunk) -> bool:
            sec_l = strip_accents((ch.section_path or ch.section).lower())
            if "muc luc" in sec_l or ch.text.count("....") >= 2 or ch.is_boilerplate:
                return True
            # Detect Word TOC lines where page numbers stick to section titles (e.g. "1.1.Khảo sát hiện trường3")
            toc_line_hits = len(re.findall(r"(?:^|\s)\d+(?:\.\d+)+\.?[^\n]{4,80}\d{1,3}(?=\s|$)", ch.text))
            if toc_line_hits >= 3 and len(ch.text) < 1800:
                return True
            if re.search(r"[A-ZÀ-Ỹ]{3,}\d{1,3}$", ch.section.strip()):
                return True
            return False

        if chap_nums and wants_all:
            with self.cms_memory.lock:
                target_chap_chunks: List[Tuple[float, DocChunk]] = []
                for ch in self.chunks:
                    if ch.doc_id not in allowed_ids:
                        continue
                    if _is_toc_chunk(ch):
                        continue
                    sec_norm = strip_accents((ch.section_path or ch.section).lower())
                    if any(
                        re.search(rf"(?:chuong|chapter|phan)\s*{cn}\b", sec_norm)
                        or re.match(rf"^{cn}(?:\.\d+)*\b", strip_accents(ch.section.lower()))
                        for cn in chap_nums
                    ):
                        sc_val = bm25_map[ch.chunk_id][0] if ch.chunk_id in bm25_map else 1.0
                        target_chap_chunks.append((sc_val, ch))
            target_chap_chunks.sort(key=lambda x: x[1].order_index)
            total_tok = sum(max(1, len(c.text) // 4) for _, c in target_chap_chunks)
            if target_chap_chunks and total_tok <= CHAPTER_TOKEN_BUDGET:
                top = target_chap_chunks
                matched_section_exact = True
            elif target_chap_chunks:
                # Exceeded Chapter Token Budget: sample representative chunks across ALL sections in order
                token_budget_fallback = True
                matched_section_exact = True
                summary_chunks: List[Tuple[float, DocChunk]] = []
                step = max(1, len(target_chap_chunks) // 24)
                for idx_tc in range(0, len(target_chap_chunks), step):
                    sc_val, ch = target_chap_chunks[idx_tc]
                    sums = self.cms_memory.get_section_summaries(ch.doc_id, section_prefix=ch.section)
                    sum_txt = ch.text[:480] if len(target_chap_chunks) > 1 else (sums[0]["summary"] if sums else ch.text[:480])
                    summary_chunks.append((
                        sc_val,
                        DocChunk(
                            chunk_id=ch.chunk_id,
                            doc_id=ch.doc_id,
                            doc_name=ch.doc_name,
                            section=ch.section,
                            text=sum_txt,
                            section_id=ch.section_id,
                            parent_section_id=ch.parent_section_id,
                            node_id=ch.node_id,
                            parent_id=ch.parent_id,
                            section_path=ch.section_path,
                            level=2,
                            order_index=ch.order_index,
                            page_number=ch.page_number,
                        ),
                    ))
                top = summary_chunks[:24]
            else:
                top = reranked[:top_k]
        else:
            # Subtree Expansion: match section title strongly (even without explicit "tất cả"/"phần"/"mục")
            _title_stop = {
                "cho", "toi", "biet", "tat", "ca", "ve", "phan", "muc", "chuong",
                "section", "chapter", "la", "gi", "nhu", "the", "nao", "giai",
                "thich", "chi", "tiet", "hay", "neu", "trinh", "bay", "noi", "dung",
                "cua", "trong", "tai", "lieu", "co", "nhung", "gi", "tom", "luoc",
            }
            q_core_set = {t for t in set(q_tokens) if t not in _title_stop} or set(q_tokens)
            best_sec_key: Optional[Tuple[str, str]] = None
            best_sec_id: Optional[str] = None
            best_sec_score = 0.0
            with self.cms_memory.lock:
                for ch in self.chunks:
                    if ch.doc_id not in allowed_ids:
                        continue
                    sec_norm = ch.norm_section
                    if "muc luc" in sec_norm or ch.norm_text.count("....") >= 2:
                        continue
                    # Strip leading numbering (e.g. "2.2. ") so title tokens match cleanly
                    sec_clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sec_norm).strip()
                    sec_toks = set(tokenize(sec_clean)) if sec_clean else ch.section_tokens
                    if len(sec_toks) < 2:
                        continue
                    cov = len(sec_toks & q_core_set) / len(sec_toks)
                    if cov >= 0.72 and len(sec_toks & q_core_set) >= 2:
                        sc = cov + 0.1 * len(sec_toks & q_core_set) + (0.05 if ch.doc_id.startswith("upload_") else 0.0)
                        if sc > best_sec_score:
                            best_sec_score = sc
                            best_sec_key = (ch.doc_id, ch.section)
                            best_sec_id = ch.section_id
                # Do NOT lock onto 1 single doc via Subtree Expansion when comparing/summarizing OR asking a shared concept across >=2 active docs
                multi_doc_overview = len(allowed_ids) >= 2 and (
                    explicit_multidoc
                    or wants_all
                    or qa_info["is_overview"]
                    or (is_concept_q and len(mentioned_doc_ids) == 0)
                ) and not chap_nums
                if (
                    not multi_doc_overview
                    and best_sec_key is not None
                    and (best_sec_score >= 0.85 or qa_info["is_section_list"] or qa_info["is_overview"] or any(w in norm_query for w in ("phan ", "muc ", "chuong ", "section ", "la gi", "tat ca")))
                ):
                    exact_sec_chunks: List[Tuple[float, DocChunk]] = []
                    for ch in self.chunks:
                        if ch.doc_id != best_sec_key[0]:
                            continue
                        if (
                            (ch.doc_id, ch.section) == best_sec_key
                            or (best_sec_id and (ch.parent_section_id == best_sec_id or ch.parent_id == best_sec_id))
                        ):
                            sc_val = bm25_map[ch.chunk_id][0] if ch.chunk_id in bm25_map else 1.0
                            exact_sec_chunks.append((sc_val, ch))
                    exact_sec_chunks.sort(key=lambda x: x[1].order_index)
                    if exact_sec_chunks:
                        total_tok = sum(max(1, len(c.text) // 4) for _, c in exact_sec_chunks)
                        if total_tok <= TOKEN_BUDGET:
                            top = exact_sec_chunks
                        else:
                            token_budget_fallback = True
                            top = exact_sec_chunks[:12]
                        matched_section_exact = True
                    else:
                        top = _select_multidoc_top(reranked, top_k)
                else:
                    top = _select_multidoc_top(reranked, top_k)
                    # Adjacent-chunk continuation & cross-section noise pruning for single-topic QA
                    if top and not multi_doc_overview and not qa_info["is_compare"]:
                        top_sc, top_ch = top[0]
                        filtered_top: List[Tuple[float, DocChunk]] = [(top_sc, top_ch)]
                        seen_cids = {top_ch.chunk_id}
                        # Pull immediate next chunk in same section/doc (or overview slide after a short cover slide)
                        is_title_slide = bool(top_ch.page_number == 1 and len(top_ch.text.strip()) < 180)
                        for ch in self.chunks:
                            if (
                                ch.doc_id == top_ch.doc_id
                                and (ch.section == top_ch.section or is_title_slide)
                                and ch.order_index == top_ch.order_index + 1
                                and ch.chunk_id not in seen_cids
                            ):
                                adj_sc = max(top_sc * 0.88, bm25_map[ch.chunk_id][0] if ch.chunk_id in bm25_map else top_sc * 0.85)
                                filtered_top.append((adj_sc, ch))
                                seen_cids.add(ch.chunk_id)
                                break
                        # Keep remaining reranked chunks only if they are strongly relevant, in the same section, or multi-doc concept
                        for sc_val, ch in top[1:]:
                            if ch.chunk_id in seen_cids:
                                continue
                            same_sec = (ch.doc_id == top_ch.doc_id and ch.section == top_ch.section)
                            if same_sec or sc_val >= top_sc * 0.52 or (is_concept_q and ch.doc_id != top_ch.doc_id):
                                filtered_top.append((sc_val, ch))
                                seen_cids.add(ch.chunk_id)
                        top = filtered_top[:max(top_k, len(filtered_top) if len(filtered_top) <= top_k + 1 else top_k)]
        max_s = max((sc for sc, _ in top), default=1.0)

        results = []
        for rank, (sc, ch) in enumerate(top, 1):
            rel_pct = min(99, max(15, int(round(100.0 * sc / max(max_s, 1e-6)))))
            results.append({
                "index": rank,
                "chunk_id": ch.chunk_id,
                "node_id": ch.node_id,
                "parent_id": ch.parent_id,
                "doc_id": ch.doc_id,
                "doc_name": ch.doc_name,
                "section": ch.section,
                "section_path": ch.section_path,
                "level": ch.level,
                "order_index": ch.order_index,
                "section_id": ch.section_id,
                "parent_section_id": ch.parent_section_id,
                "page_number": ch.page_number,
                "start_position": ch.start_position,
                "end_position": ch.end_position,
                "embedding_id": ch.embedding_id,
                "source_type": "local",
                "is_section_exact": matched_section_exact,
                "token_budget_fallback": token_budget_fallback,
                "cms_weights": dyn_weights,
                "score": round(sc, 3),
                "bm25_score": round(raw_bm25_map.get(ch.chunk_id, 0.0), 3),
                "vector_score": round(vec_score_map.get(ch.chunk_id, 0.0), 4),
                "vector_backend": self.vector_store.backend,
                "relevance_pct": rel_pct,
                "text": ch.text,
                "snippet": ch.text[:320].replace("\n", " ").strip() + ("..." if len(ch.text) > 320 else ""),
            })
        return results

    # -------------------------------------------------------------------------
    # Answer Synthesis (100% Internal Structured SA-CMS Synthesizer)
    # -------------------------------------------------------------------------
    def _synthesize_cms_rag_answer(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        alias_tokens: Optional[Sequence[str]] = None,
    ) -> str:
        has_builtin = any(c["doc_id"].startswith("builtin_") for c in citations)
        q_tok_list = expand_query_tokens(query, include_ml_synonyms=has_builtin)
        if alias_tokens:
            q_tok_list = list(q_tok_list) + list(alias_tokens)
        q_tokens = set(self._fuzzy_expand_tokens(q_tok_list))
        norm_q = strip_accents(query.lower())
        qa_info = QueryUnderstanding.analyze(query)
        is_chap_overview = bool(re.findall(r"(?:chuong|chapter|phan)\s*\d+", norm_q)) and any(
            kw in norm_q
            for kw in ("tong quan", "tom tat", "tat ca", "toan bo", "noi dung", "overview", "summarize", "all")
        )
        alias_q_str = f"{query} {' '.join(alias_tokens)}".strip() if alias_tokens else query
        res = self.synthesizer.synthesize(
            query=query,
            citations=citations,
            q_tokens=q_tokens,
            extra={
                "is_chapter_overview": is_chap_overview,
                "is_compare": bool(qa_info["is_compare"]),
                "sentence_scorer": lambda sents: self.vector_store.score_texts(alias_q_str, sents),
            },
        )
        return res.answer

    @staticmethod
    def _extract_best_sentences(text: str, q_tokens: set, max_items: int = 3) -> List[str]:
        # Clean markdown heading lines and split into readable sentences/bullet lines
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        candidates: List[str] = []
        for ln in lines:
            if ln.startswith("|") or ln.startswith("```"):
                continue
            cleaned = re.sub(r"^[-*•]\s+", "", ln)
            # Split long prose paragraphs into sentences
            if len(cleaned) > 220:
                sents = re.split(r"(?<=[.!?])\s+", cleaned)
                candidates.extend([s.strip() for s in sents if len(s.strip()) > 25])
            elif len(cleaned) > 20:
                candidates.append(cleaned)

        if not candidates:
            fallback = text.strip()[:360].replace("\n", " ")
            return [fallback] if fallback else []

        scored_cands: List[Tuple[float, int, str]] = []
        for pos, cand in enumerate(candidates):
            toks = set(tokenize(cand))
            overlap = len(toks & q_tokens)
            # Slight preference for earlier sentences when scores tie
            score = overlap * 2.0 + (0.3 if pos < 3 else 0.0)
            scored_cands.append((score, pos, cand))

        scored_cands.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(scored_cands[:max_items], key=lambda x: x[1])
        return [c[2] for c in chosen]

    # -------------------------------------------------------------------------
    # SA-CMS Observability: Gate Activations (RQ2) & Self-Study QA Log (L2/L3)
    # -------------------------------------------------------------------------
    def _compute_gate_activations(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        mode: str,
        cms_model: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Computes gate activations (g1: Fast/Paragraph, g2: Mid/Section, g3: Low/Document) for RQ2.
        PRIMARY: runs the REAL trained Struct-HOPE 15.16M checkpoint via `self.neural_bridge`
        (`checkpoints/struct_hope_sft/best.pt`) and reads genuine ST-CMS tensor energy share,
        Local Surprisal Score (LSS), and Elastic Anchor M_fast/M_slow norms.
        FALLBACK: deterministic scope routing estimator only if `.pt` weights are unavailable on disk.
        """
        m0_active = mode != "pure_sa_cms" and len(citations) > 0
        m0_score = citations[0].get("relevance_pct", 0) if m0_active else 0

        neural = self.neural_bridge.analyze_query_and_context(query, citations, mode=mode)
        if neural is not None:
            g1 = round(100.0 * float(neural["g1"]), 1)
            g2 = round(100.0 * float(neural["g2"]), 1)
            g3 = round(max(0.0, 100.0 - g1 - g2), 1)
            return {
                "g1_paragraph_pct": g1,
                "g2_section_pct": g2,
                "g3_document_pct": g3,
                "m0_evidence_active": m0_active,
                "m0_top_relevance_pct": m0_score,
                "source": "struct_hope_sft_tensors",
                "checkpoint": neural["checkpoint"],
                "params": neural["params"],
                "device": neural["device"],
                "neural_ms": neural["neural_ms"],
                "lss_context": neural["lss_context"],
                "lss_query": neural["lss_query"],
                "alpha_fast": neural["alpha_fast"],
                "alpha_slow": neural["alpha_slow"],
                "m_fast_norm": neural["m_fast_norm"],
                "m_slow_norm": neural["m_slow_norm"],
                "trig_mid_layers": neural["trig_mid_layers"],
                "trig_low_layers": neural["trig_low_layers"],
            }

        norm_q = strip_accents(query.lower())
        global_kws = (
            "tong quan", "tom tat", "toan bo", "toan bai", "ket luan", "muc tieu",
            "overview", "summary", "summarize", "overall", "compare all", "so sanh", "chinh",
        )
        section_kws = (
            "muc", "phan", "bang", "hinh", "phuong phap", "kien truc", "ablation",
            "table", "figure", "section", "method", "architecture", "algorithm", "thuat toan",
        )
        local_kws = (
            "bao nhieu", "gia tri", "con so", "dong nao", "cong thuc", "eq", "vram",
            "epoch", "exact", "chi tiet", "cu the", "step", "parameter", "tham so",
        )
        l1, l2, l3 = 0.25, 0.35, 0.20
        if any(k in norm_q for k in global_kws):
            l3 += 0.95
            l2 += 0.25
        if any(k in norm_q for k in section_kws):
            l2 += 0.65
        if any(k in norm_q for k in local_kws):
            l1 += 0.85
        if citations:
            uniq_secs = len({c["section"] for c in citations})
            uniq_docs = len({c["doc_id"] for c in citations})
            top1_rel = citations[0].get("relevance_pct", 50)
            if uniq_docs >= 2 or uniq_secs >= 4:
                l3 += 0.45
            elif uniq_secs >= 2:
                l2 += 0.35
            if top1_rel >= 85 and uniq_secs <= 2:
                l1 += 0.45
        if mode == "pure_sa_cms":
            l2 += 0.30
            l3 += 0.55
            l1 = max(0.05, l1 * 0.45)
        raw = [math.exp(l1), math.exp(l2), math.exp(l3)]
        tot = sum(raw)
        g1 = round(100.0 * raw[0] / tot, 1)
        g2 = round(100.0 * raw[1] / tot, 1)
        g3 = round(max(0.0, 100.0 - g1 - g2), 1)
        return {
            "g1_paragraph_pct": g1,
            "g2_section_pct": g2,
            "g3_document_pct": g3,
            "m0_evidence_active": m0_active,
            "m0_top_relevance_pct": m0_score,
            "source": "heuristic_fallback_no_checkpoint",
        }

    def get_self_study_qa(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Generates & caches inspectable Level-2 (Section) and Level-3 (Document) Self-Study QA
        pairs for a document so the user can audit auto-generated memory consolidation questions.
        """
        rec = self.documents.get(doc_id)
        if rec is None:
            return None
        if doc_id in self._self_study_cache:
            return self._self_study_cache[doc_id]

        doc_chunks = [ch for ch in self.chunks if ch.doc_id == doc_id and "_ss_" not in ch.chunk_id]
        sections_map: Dict[str, List[DocChunk]] = {}
        for ch in doc_chunks:
            sections_map.setdefault(ch.section, []).append(ch)

        sections_out: List[Dict[str, Any]] = []
        all_section_titles = list(sections_map.keys())

        for sec_idx, (sec_title, ch_list) in enumerate(sections_map.items()):
            joined = "\n".join(c.text for c in ch_list)
            lines = [
                ln.strip()
                for ln in joined.splitlines()
                if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("```")
            ]
            prose = [re.sub(r"^[-*•]\s+", "", ln) for ln in lines if not ln.startswith("|") and len(ln) > 30]
            has_table = any("| :---" in c.text or "| :-:" in c.text for c in ch_list)

            qa_pairs: List[Dict[str, Any]] = []
            # Level 2 (Section-level) QA 1: Core concept / claim of this section
            ans_main = " ".join(prose[:2])[:320] if prose else joined[:260].replace("\n", " ")
            q_quality = min(98, max(35, int(45 + min(len(ans_main), 250) * 0.2)))
            qa_pairs.append({
                "level": "L2",
                "level_label": "Mức 2 (Mục)",
                "question": f"Nội dung chính và đóng góp cốt lõi của mục '{sec_title}' là gì?",
                "answer": ans_main or "(Đoạn văn ngắn — ít thông tin trích xuất)",
                "quality_pct": q_quality,
                "quality_flag": "ok" if q_quality >= 60 else "low_info",
            })

            # Level 2 (Section-level) QA 2: Quantitative / Table or Detail check
            num_sents = [s for s in prose if re.search(r"\d+(?:\.\d+)?%?", s)]
            if has_table or num_sents:
                ans_num = (num_sents[0] if num_sents else "Chứa bảng số liệu đối chiếu trực tiếp.")[:300]
                qa_pairs.append({
                    "level": "L2",
                    "level_label": "Mức 2 (Mục)",
                    "question": f"Các số liệu hoặc bảng định lượng quan trọng trong mục '{sec_title}' thể hiện điều gì?",
                    "answer": ans_num,
                    "quality_pct": 88 if num_sents else 72,
                    "quality_flag": "ok",
                })

            # Level 3 (Document-level) QA: Cross-section link
            next_sec = all_section_titles[(sec_idx + 1) % len(all_section_titles)] if len(all_section_titles) > 1 else sec_title
            qa_pairs.append({
                "level": "L3",
                "level_label": "Mức 3 (Tài liệu)",
                "question": f"Mục '{sec_title}' liên kết như thế nào với tổng thể tài liệu '{rec.name}' (đặc biệt mục '{next_sec}')?",
                "answer": (prose[-1][:280] if len(prose) >= 2 else ans_main[:240]) or "(Cần thêm ngữ cảnh liên mục)",
                "quality_pct": 82 if len(prose) >= 2 else 52,
                "quality_flag": "ok" if len(prose) >= 2 else "low_info",
            })

            sections_out.append({
                "section_index": sec_idx + 1,
                "section_title": sec_title,
                "chunk_count": len(ch_list),
                "char_count": len(joined),
                "qa_pairs": qa_pairs,
            })

        payload = {
            "doc_id": rec.doc_id,
            "doc_name": rec.name,
            "total_sections": len(sections_out),
            "sections": sections_out,
        }
        self._self_study_cache[doc_id] = payload
        return payload

    @staticmethod
    def _build_web_citation(web_res: Dict[str, Any]) -> Dict[str, Any]:
        title = str(web_res.get("title") or "Wikipedia")
        url = str(web_res.get("url") or "")
        ans = str(web_res.get("answer") or "")
        return {
            "index": 1,
            "chunk_id": "web_wiki_1",
            "doc_id": "web_wikipedia",
            "doc_name": "Tra cứu Web (Wikipedia)",
            "section": title,
            "section_path": f"Web > Wikipedia > {title}",
            "source_type": "web",
            "url": url,
            "relevance_pct": 85,
            "text": ans,
            "snippet": ans[:320].replace("\n", " ").strip(),
        }

    def answer_question(
        self,
        query: str,
        mode: str = "hybrid_sa_cms",
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
        allow_online: bool = False,
        history: Optional[List[Dict[str, Any]]] = None,
        conv_state: Optional[Dict[str, Any]] = None,
        user_ctx: Optional[Dict[str, Any]] = None,
        ui_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resolution = ContextResolver.resolve(
            query=query,
            history=history,
            conv_state=conv_state,
            user_ctx=user_ctx,
            ui_context=ui_context,
        )
        retrieval_query = resolution["resolved_query"]
        was_contextualized = bool(resolution["was_contextualized"])
        norm_mode = (mode or "hybrid_sa_cms").strip().lower()
        if norm_mode == "cms_rag":
            norm_mode = "hybrid_sa_cms"

        if resolution.get("clarification_needed"):
            gates = self._compute_gate_activations(query, [], mode=norm_mode)
            return {
                "answer": resolution["clarification_question"],
                "citations": [],
                "clarification_needed": True,
                "resolution": resolution,
                "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                "telemetry": {
                    "engine": "SA-CMS Context Resolver (Clarification)",
                    "mode": norm_mode,
                    "clarification_needed": True,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                },
                "gate_activations": gates,
            }

        allowed_ids = (
            set(active_doc_ids)
            if active_doc_ids is not None
            else {d.doc_id for d in self.documents.values() if d.enabled}
        )

        # --- RQ3 Mode 0: Full Context (explicit baseline mode preserved for RQ3 evaluation & tests) ---
        if norm_mode == "full_context":
            full_chunks = [ch for ch in self.chunks if ch.doc_id in allowed_ids]
            has_builtin_fc = any(did.startswith("builtin_") for did in allowed_ids)
            q_tokens = set(expand_query_tokens(retrieval_query, include_ml_synonyms=has_builtin_fc))
            min_hits = 2 if len(q_tokens) >= 2 else 1
            best_chunk_hits = max(
                (sum(1 for t in q_tokens if t in ch.token_counts) for ch in full_chunks),
                default=0,
            )
            has_content_match = bool(q_tokens) and best_chunk_hits >= min_hits
            citations = self.retrieve(query=retrieval_query, top_k=min(5, top_k), active_doc_ids=active_doc_ids) if has_content_match else []
            # Build 14k full-context window prioritizing matched chunks first so uploaded docs are never truncated behind built-ins
            if citations:
                matched_cids = {c["chunk_id"] for c in citations}
                ordered_chunks = [ch for ch in full_chunks if ch.chunk_id in matched_cids] + [
                    ch for ch in full_chunks if ch.chunk_id not in matched_cids
                ]
            else:
                ordered_chunks = full_chunks
            full_text = "\n\n".join(f"[{ch.section}]\n{ch.text}" for ch in ordered_chunks)[:14000]
            refused_fc = False
            if not full_chunks:
                answer = "Không có tài liệu nào đang bật để nạp vào Full Context."
                refused_fc = True
            elif not has_content_match:
                refused_fc = True
                answer = (
                    "### Từ chối trả lời (Không tìm thấy nội dung liên quan trong tài liệu)\n\n"
                    "Không có đoạn nào trong các tài liệu đang bật khớp đủ ngữ cảnh cho câu hỏi này."
                )
            else:
                extracted = self.synthesizer.extract_best_sentences(full_text, q_tokens, max_items=5)
                bullets = "\n".join(f"- {s}" for s in extracted) if extracted else full_text[:600]
                answer = (
                    f"### [Full Context] Đọc toàn văn trực tiếp ({len(full_text):,} ký tự / {len(full_chunks)} đoạn)\n\n"
                    f"{bullets}\n\n"
                    f"> *Chế độ Full Context (RQ3): nạp thẳng toàn bộ văn bản vào cửa sổ ngữ cảnh mà không lọc qua nhánh RAG chọn lọc.*"
                )
            gates = self._compute_gate_activations(query, citations, mode="full_context")
            telemetry = {
                "engine": "Full Context Window (RQ3 Baseline)",
                "mode": "full_context",
                "refused": refused_fc,
                "context_chars": len(full_text),
                "retrieved_chunks": len(full_chunks),
                "latency_sec": round(time.perf_counter() - t0, 3),
            }
            return {"answer": answer, "citations": citations, "telemetry": telemetry, "gate_activations": gates}

        # --- RQ3 Mode 1: Pure SA-CMS Memory (100% internal L2/L3 SA-CMS Memory, ZERO M0 RAG, ZERO external LLM) ---
        if norm_mode == "pure_sa_cms":
            # Primary recall directly from MultiTimescaleMemory L2 Fact-Cards & L3 Document summaries (no M0 raw chunks!)
            direct_l2_l3 = self.cms_memory.recall_l2_l3_memory(query, allowed_ids, max_items=4)
            recalled_lines: List[str] = []
            seen_ans: Set[str] = set()
            for item in direct_l2_l3:
                sig = strip_accents(item["text"].lower())[:90]
                if sig in seen_ans:
                    continue
                seen_ans.add(sig)
                recalled_lines.append(f"- **[{item['level']} — {item['source']}]**: {item['text']}")

            if len(recalled_lines) < 3:
                q_toks = set(tokenize(query))
                q_accent_toks = tokenize_accent(query)
                is_def_query = bool(re.search(r"\b(?:la\s+gi|khai\s+niem|dinh\s+nghia|what\s+is)\b", strip_accents(query.lower())))
                memory_candidates: List[Tuple[float, str, str, str]] = []
                for did in sorted(allowed_ids):
                    ss_payload = self.get_self_study_qa(did)
                    if not ss_payload:
                        continue
                    doc_title = ss_payload.get("doc_name", did)
                    for sec in ss_payload.get("sections", []):
                        sec_title = sec.get("section_title", "")
                        for qa in sec.get("qa_pairs", []):
                            ans_txt = (qa.get("answer") or "").strip()
                            if not ans_txt or is_boilerplate_paragraph(ans_txt, section_title=sec_title):
                                continue
                            hay = f"{sec_title} {ans_txt}"
                            h_toks = set(tokenize(hay))
                            h_accent_toks = tokenize_accent(hay)
                            if not q_toks or not h_toks:
                                continue
                            norm_ov = len(q_toks & h_toks) / max(1, len(q_toks))
                            accent_ov = (
                                len(q_accent_toks & h_accent_toks) / max(1, len(q_accent_toks))
                                if q_accent_toks else norm_ov
                            )
                            if norm_ov < 0.40 or accent_ov < 0.30:
                                continue
                            def_bonus = 0.12 if (is_def_query and re.search(r"(?:co\s+so\s+ly\s+thuyet|dinh\s+nghia|khai\s+niem|:)", strip_accents(hay.lower()))) else 0.0
                            score = 0.65 * accent_ov + 0.35 * norm_ov + def_bonus
                            memory_candidates.append((score, qa.get("level_label", "Mức 2 (Mục)"), f"{doc_title} › {sec_title}", ans_txt))

                memory_candidates.sort(key=lambda x: x[0], reverse=True)
                for sc, lvl, sec_lbl, ans_txt in memory_candidates:
                    if sc < 0.38:
                        continue
                    sig = strip_accents(ans_txt.lower())[:90]
                    if sig in seen_ans:
                        continue
                    seen_ans.add(sig)
                    recalled_lines.append(f"- **[{lvl} — {sec_lbl}]**: {ans_txt}")
                    if len(recalled_lines) >= 4:
                        break

            gates = self._compute_gate_activations(query, [], mode="pure_sa_cms", cms_model=None)

            if recalled_lines:
                recalled_body = "\n".join(recalled_lines)
                answer = (
                    f"### [Pure SA-CMS Memory] Hồi tưởng từ bộ nhớ củng cố Mức 2–3 (RAG Mức 0 = TẮT)\n\n"
                    f"{recalled_body}\n\n"
                    f"> *Chế độ Pure SA-CMS: đã tắt hoàn toàn truy hồi đoạn gốc Mức 0 (RAG = OFF, không trích dẫn đoạn thô), chỉ hồi tưởng từ Fact-Cards Mức 2 & Tóm tắt Mức 3 nội bộ.*"
                )
            else:
                answer = (
                    "### [Pure SA-CMS Memory] Không tìm thấy ký ức khớp trong bộ nhớ củng cố Mức 2–3\n\n"
                    "Tài liệu được cung cấp không có tri thức củng cố phù hợp trong bộ nhớ SA-CMS cho câu hỏi này "
                    "(chuyển sang chế độ **Hybrid SA-CMS + RAG** để tra cứu chứng cứ Mức 0)."
                )

            telemetry = {
                "engine": "Pure SA-CMS Memory (Internal L2 Fact-Cards + L3 Memory, No M0 RAG)",
                "mode": "pure_sa_cms",
                "device": gates.get("device", "CPU/RAM (100% Internal)"),
                "neural_source": gates.get("source", "heuristic_fallback_no_checkpoint"),
                "memory_stats": self.cms_memory.get_stats(),
                "latency_sec": round(time.perf_counter() - t0, 3),
            }
            return {"answer": answer, "citations": [], "telemetry": telemetry, "gate_activations": gates}

        # --- Level-3 Version-Delta Recall: if user asks what changed between v1 -> v2 ---
        norm_q_delta = strip_accents(query.lower())
        asks_version_delta = any(
            kw in norm_q_delta
            for kw in ("khac v1", "v2 khac", "thay doi gi", "cap nhat gi", "khac gi so voi ban cu", "ban moi khac", "version delta", "diff v1")
        )
        if asks_version_delta:
            deltas = self.cms_memory.get_version_deltas(allowed_doc_ids=allowed_ids)
            if deltas:
                d0 = deltas[0]
                d_lines = [
                    f"### [Mức 3 • Version-Delta Memory] So sánh thay đổi **{d0['doc_name']}** (`v{d0['from_version']} → v{d0['to_version']}`)\n"
                ]
                if d0.get("added_sections"):
                    d_lines.append("**Mục mới thêm:** " + ", ".join(f"`{s}`" for s in d0["added_sections"]))
                if d0.get("removed_sections"):
                    d_lines.append("**Mục bị gỡ bỏ:** " + ", ".join(f"`{s}`" for s in d0["removed_sections"]))
                if d0.get("modified_sections"):
                    rows = [
                        "| Mục thay đổi | Nội dung bản cũ (`v" + str(d0["from_version"]) + "`) | Nội dung bản mới (`v" + str(d0["to_version"]) + "`) | Số liệu cũ → mới |",
                        "| :--- | :--- | :--- | :--- |",
                    ]
                    for mod in d0["modified_sections"][:8]:
                        num_str = f"{', '.join(mod['old_numbers']) or '—'} → {', '.join(mod['new_numbers']) or '—'}"
                        rows.append(
                            f"| **{mod['section'].replace('|', '/')}** | {mod['old_excerpt'].replace('|', '/')} | {mod['new_excerpt'].replace('|', '/')} | `{num_str}` |"
                        )
                    d_lines.append("\n".join(rows))
                elif not d0.get("added_sections") and not d0.get("removed_sections"):
                    d_lines.append("Không phát hiện sai khác nội dung giữa hai phiên bản.")
                d_lines.append(
                    "\n> *Truy xuất trực tiếp từ **Bộ nhớ Delta Mức 3 (`cms_l3_deltas`)** — giữ trọn lịch sử `v1 → v2` không quên.*"
                )
                gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
                return {
                    "answer": "\n\n".join(d_lines),
                    "citations": [],
                    "telemetry": {
                        "engine": "SA-CMS Level-3 Version-Delta Memory",
                        "mode": norm_mode,
                        "version_delta": d0,
                        "memory_stats": self.cms_memory.get_stats(),
                        "latency_sec": round(time.perf_counter() - t0, 3),
                    },
                    "gate_activations": gates,
                }

        # --- RQ3 Mode 3: Hybrid SA-CMS + RAG (Struct-HOPE Neural-Symbolic, 0% external LLM) ---
        t_ret0 = time.perf_counter()
        retrieve_meta: Dict[str, Any] = {}
        citations = self.retrieve(
            query=retrieval_query,
            top_k=top_k,
            active_doc_ids=active_doc_ids,
            out_meta=retrieve_meta,
        )
        retrieve_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, citations)

        # Calibrated Dual-Path Refusal Guard (Path A: Hardened Lexical OR Path B: Calibrated Semantic + Alias/LSA)
        # Always evaluate against raw user `query` unless an explicit pronoun follow-up was resolved
        guard_query = retrieval_query if (was_contextualized and resolution.get("analysis", {}).get("has_pronoun_ref")) else query
        guard_norm = strip_accents(guard_query.lower())
        has_builtin_active = any(did.startswith("builtin_") for did in allowed_ids)
        alias_tokens = list(retrieve_meta.get("alias_tokens") or [])
        bilingual_tokens = list(retrieve_meta.get("bilingual_tokens") or [])
        vec_stats = dict(retrieve_meta.get("vec_stats") or {})

        base_q_list = tokenize(guard_query)
        base_q_toks = set(base_q_list)
        # Strictly exclude fuzzy-expanded tokens from Refusal Guard!
        q_tok_set = (
            set(expand_query_tokens(guard_query, include_ml_synonyms=has_builtin_active))
            | set(alias_tokens)
            | set(bilingual_tokens)
        )
        _generic_temporal = {"nam", "ngay", "thang", "tuan", "gio", "phut"}
        content_non_num = [t for t in base_q_list if not t.isdigit() and t not in _generic_temporal]
        asks_boilerplate_q = any(
            kw in guard_norm
            for kw in ("muc luc", "loi cam on", "loi cam doan", "viet tat", "ky hieu", "tai lieu tham khao")
        )

        min_tok_hits = 2 if len(q_tok_set) >= 2 else 1
        top_chunk_hits = 0
        base_chunk_hits = 0
        non_num_hits = 0
        bigram_hit = False
        alias_hit_in_top = False
        idf_cov = 0.0
        concept_overlap_top = False
        top_is_boilerplate = False
        top_ch = None

        n_docs_idf = max(1, len(self.chunks))
        idf_max = math.log(1.0 + (n_docs_idf + 0.5) / 0.5)

        if citations:
            top_cid = citations[0]["chunk_id"]
            top_ch = next((c for c in self.chunks if c.chunk_id == top_cid), None)
            if top_ch is not None:
                top_is_boilerplate = bool(top_ch.is_boilerplate)
                top_chunk_hits = sum(1 for t in q_tok_set if t in top_ch.token_counts)
                base_chunk_hits = sum(1 for t in base_q_toks if t in top_ch.token_counts)
                non_num_hits = sum(1 for t in content_non_num if t in top_ch.token_counts)
                alias_hit_in_top = any(t in top_ch.token_counts for t in alias_tokens) if alias_tokens else False
                bilingual_hit_in_top = sum(1 for t in bilingual_tokens if t in top_ch.token_counts) if bilingual_tokens else 0
                if base_q_toks:
                    num_idf = 0.0
                    den_idf = 0.0
                    for t in base_q_toks:
                        df_t = self._df.get(t, 0)
                        w_idf = math.log(1.0 + (n_docs_idf - df_t + 0.5) / (df_t + 0.5)) if df_t > 0 else idf_max
                        den_idf += w_idf
                        if t in top_ch.token_counts:
                            num_idf += w_idf
                    idf_cov = num_idf / max(den_idf, 1e-6)
                if len(base_q_list) >= 2:
                    ch_norm = top_ch.norm_text
                    for idx_b in range(len(base_q_list) - 1):
                        b0, b1 = base_q_list[idx_b], base_q_list[idx_b + 1]
                        if (b0 in _generic_temporal and b1.isdigit()) or (b0.isdigit() and b1 in _generic_temporal):
                            continue
                        if f"{b0} {b1}" in ch_norm:
                            bigram_hit = True
                            break
                q_ctags = set(extract_concept_tags(guard_query))
                if q_ctags:
                    ch_ctags = set(extract_concept_tags(f"{top_ch.section} {top_ch.text}"))
                    concept_overlap_top = bool(q_ctags & ch_ctags)

        top_score = citations[0]["score"] if citations else 0.0
        top_bm25 = citations[0].get("bm25_score", 0.0) if citations else 0.0
        top_vec = citations[0].get("vector_score", 0.0) if citations else 0.0

        bilingual_hit_in_top = locals().get("bilingual_hit_in_top", 0)
        # Path A: Hardened Lexical Gate (OOV-penalized IDF + Anti-Year/Numeric Hijack + VI Diacritic Guard)
        tau_bm25 = 1.5 if len(base_q_toks) <= 1 else 2.0
        anti_year_ok = (len(content_non_num) < 2) or (non_num_hits >= 1) or alias_hit_in_top or (bilingual_hit_in_top >= 2)
        # Hard Explicit Year check on BOTH Path A and Path B (blocks "giáo dục năm 2012" matching "giáo dục năm 2024")
        missing_explicit_year = False
        if top_ch is not None:
            q_years_all = re.findall(r"\b(?:19|20)\d{2}\b", guard_norm)
            if q_years_all:
                hay_y_norm = strip_accents(f"{top_ch.doc_name} {top_ch.section} {top_ch.text}".lower())
                if not any(y in hay_y_norm for y in q_years_all):
                    missing_explicit_year = True

        # Vietnamese diacritic content coverage guard:
        # Blocks accented VI OOD colliding on unaccented syllables (e.g. "giáo"->"giao", "bò"->"bộ", "gia"->"giá")
        vi_diacritic_mismatch = False
        _func_acc = {
            "nào", "gồm", "những", "được", "không", "trong", "giữa", "theo", "này", "của", "với", "từ",
            "năm", "ngày", "tháng", "tuần", "giờ", "phút", "như", "thế", "về", "đến", "tại", "khi", "một",
        }
        if top_ch is not None and not alias_hit_in_top and not bigram_hit:
            q_acc = tokenize_accent(guard_query) - _func_acc
            ch_acc = top_ch.accent_tokens - _func_acc
            if len(q_acc) >= 2 and len(ch_acc) >= 3:
                acc_cov = len(q_acc & ch_acc) / len(q_acc)
                if acc_cov < 0.30:
                    vi_diacritic_mismatch = True

        cov_ok = (
            idf_cov >= 0.35
            or bigram_hit
            or alias_hit_in_top
            or (bilingual_hit_in_top >= 2 and top_vec >= 0.22)
            or (len(base_q_toks) <= 2 and base_chunk_hits >= 1)
        )
        path_a = bool(
            citations
            and top_bm25 >= tau_bm25
            and top_chunk_hits >= min_tok_hits
            and anti_year_ok
            and cov_ok
            and not missing_explicit_year
            and not vi_diacritic_mismatch
            and (not top_is_boilerplate or asks_boilerplate_q)
        )

        # Path B: Calibrated Semantic + Alias/LSA Gate (enables zero-keyword-overlap matches safely)
        veto_reason = ""
        alnum_only = re.sub(r"[^a-z0-9]", "", guard_norm)
        if not base_q_toks or len(alnum_only) < 3:
            veto_reason = "empty_or_too_short"
        elif missing_explicit_year:
            veto_reason = "missing_explicit_year"
        elif vi_diacritic_mismatch:
            veto_reason = "vi_diacritic_collision"
        elif (
            len(base_q_toks) == 1
            and base_chunk_hits == 0
            and not alias_hit_in_top
            and len(alnum_only) >= 4
            and alnum_only.isalpha()
            and not any(v in alnum_only for v in "aeiouy")
        ):
            veto_reason = "gibberish_no_vowels"
        elif top_is_boilerplate and not asks_boilerplate_q:
            veto_reason = "boilerplate_top"
        elif top_ch is not None and base_chunk_hits == 0 and not alias_hit_in_top:
            hay_norm = strip_accents(f"{top_ch.doc_name} {top_ch.section} {top_ch.text}".lower())
            q_struct = re.findall(r"\b(?:table|bang|figure|fig|hinh|eq|equation|chuong|chapter)\s*(\d+)\b", guard_norm)
            if q_struct and not any(num in hay_norm for num in q_struct):
                veto_reason = f"missing_struct:{q_struct[0]}"

        vec_n = int(vec_stats.get("n_active", 0))
        vec_med = float(vec_stats.get("median", 0.0))
        vec_mad = float(vec_stats.get("mad", 0.0))
        vec_p75 = float(vec_stats.get("p75", 0.0))
        sigma_bg = max(1.4826 * vec_mad, 0.02)
        z_corpus = (top_vec - vec_med) / sigma_bg if top_vec > 0.0 else 0.0
        margin_p75 = top_vec - vec_p75

        path_b = False
        if citations and not veto_reason:
            if alias_hit_in_top and top_vec >= 0.16:
                path_b = True
            elif top_vec >= 0.26 and margin_p75 >= 0.06:
                # Never let a weak 1-token lexical coincidence (rejected by Path A) pass Path B without real semantic concept overlap
                weak_partial_lex = base_chunk_hits >= 1 and idf_cov < 0.25 and not concept_overlap_top
                if not weak_partial_lex:
                    if vec_n >= 8:
                        z_req = min(2.0, 0.75 * math.sqrt(max(1, vec_n - 1)))
                        if z_corpus >= z_req and concept_overlap_top:
                            path_b = True
                    else:
                        if top_vec >= 0.32 and concept_overlap_top:
                            path_b = True

        refusal_debug = {
            "path_a": path_a,
            "path_b": path_b,
            "bm25": round(top_bm25, 3),
            "vec": round(top_vec, 4),
            "idf_cov": round(idf_cov, 3),
            "non_num_hits": non_num_hits,
            "alias_hit": alias_hit_in_top,
            "concept_overlap": concept_overlap_top,
            "z_corpus": round(z_corpus, 3),
            "margin_p75": round(margin_p75, 4),
            "n_active": vec_n,
            "lsa_active": bool(vec_stats.get("lsa_active", False)),
            "veto_reason": veto_reason,
        }

        if norm_mode == "hybrid_sa_cms" and not (path_a or path_b):
            gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
            web_res = None
            if allow_online and len(q_tok_set) >= 2:
                from src.struct_hope.docx_inference import fetch_online_wikipedia_summary

                web_res = fetch_online_wikipedia_summary(query, max_sentences=5)
            if web_res is not None:
                return {
                    "answer": web_res["answer"],
                    "citations": [self._build_web_citation(web_res)],
                    "telemetry": {
                        "engine": "Hybrid SA-CMS + RAG (Online Web Fallback)",
                        "mode": "hybrid_sa_cms",
                        "source_type": "web",
                        "refused": False,
                        "refusal_debug": refusal_debug,
                        "latency_sec": round(time.perf_counter() - t0, 3),
                    },
                    "gate_activations": gates,
                }
            refusal = (
                "### Từ chối trả lời (Không đủ chứng cứ trong tài liệu)\n\n"
                "Không tìm thấy đoạn chứng cứ có độ tin cậy đủ cao trong các tài liệu đang bật để trả lời câu hỏi này "
                f"(điểm khớp cao nhất: BM25=`{top_bm25}`, Vector=`{top_vec}`).\n\n"
                "> *Cơ chế chống bịa đặt (Refusal Guard) của chế độ **Hybrid SA-CMS + RAG** đã kích hoạt.*"
            )
            return {
                "answer": refusal,
                "citations": [],
                "telemetry": {
                    "engine": "Hybrid SA-CMS + RAG (Refusal Guard)",
                    "mode": "hybrid_sa_cms",
                    "refused": True,
                    "refusal_debug": refusal_debug,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                },
                "gate_activations": gates,
            }

        answer = self._synthesize_cms_rag_answer(retrieval_query, citations, alias_tokens=list(dict.fromkeys(alias_tokens + bilingual_tokens)))
        ram_mb = 0.0
        try:
            import psutil  # type: ignore[import-not-found]
            ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
        gates = self._compute_gate_activations(query, citations, mode="hybrid_sa_cms")
        # 1-Pass Struct-HOPE Surprisal Salience Score when multiple citations compete (read-only eta_scale=0.0)
        surprisals = self.neural_bridge.score_passages_surprisal([c["text"][:240] for c in citations[:3]], max_len=48) if len(citations) >= 2 else []
        for idx_s, nll_val in enumerate(surprisals):
            citations[idx_s]["struct_hope_lss_nll"] = nll_val

        telemetry = {
            "engine": (
                f"Struct-HOPE Neural–Symbolic SA-CMS ({gates['checkpoint']})"
                if gates.get("source") == "struct_hope_sft_tensors"
                else f"Hybrid SA-CMS + RAG ({self.vector_store.backend})"
            ),
            "mode": "hybrid_sa_cms",
            "device": gates.get("device", "CPU/RAM + Vector L0"),
            "neural_source": gates.get("source", "heuristic_fallback_no_checkpoint"),
            "neural_ms": gates.get("neural_ms", 0.0),
            "retrieved_chunks": len(citations),
            "retrieve_ms": retrieve_ms,
            "contextualized": was_contextualized,
            "resolved_entity": resolution.get("resolved_entity", ""),
            "intent": resolution.get("analysis", {}).get("intent", "lookup"),
            "cms_weights": citations[0].get("cms_weights") if citations else compute_dynamic_weights("detail"),
            "subtree_expanded": bool(citations and citations[0].get("is_section_exact")),
            "token_budget_fallback": bool(citations and citations[0].get("token_budget_fallback")),
            "matched_aliases": retrieve_meta.get("matched_aliases", []),
            "refusal_debug": refusal_debug,
            "peak_ram_mb": ram_mb,
            "memory_stats": self.cms_memory.get_stats(),
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

        return {
            "answer": answer,
            "citations": citations,
            "resolution": resolution,
            "context_fusion": context_fusion,
            "telemetry": telemetry,
            "gate_activations": gates,
        }
