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
import os
import re
import time
import unicodedata
import uuid

from webapp.cms_memory import ContextFusion, ContextResolver, MultiTimescaleMemory, QueryUnderstanding, compute_dynamic_weights
from webapp.doc_parser import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    ExtractionReport,
    extract_file_report,
    extract_file_text_with_warnings,
    is_boilerplate_paragraph,
)
from webapp.evidence_verifier import EvidenceVerifier, STANDARD_REFUSAL_MESSAGE
from webapp.hybrid_retrieval import (
    CorpusView,
    HybridRetrievalConfig,
    HybridRetrievalEngine,
    HybridRetrievalResult,
    RetrievalRequest,
)
from webapp.neural_bridge import StructHopeNeuralBridge
from webapp.section_pipeline import (
    OutOfScopeGuard,
    SectionPipelineConfig,
    SectionRoutingAdapter,
    chunk_pdf_by_headings,
    word_safe_split,
)
from webapp.synthesizer import StructuredExtractiveSynthesizer, SynthesisResult
from webapp.vector_store import LocalVectorStore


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
    document_version: int = 1
    section_uid: str = ""
    ancestor_ids: Tuple[str, ...] = ()
    title: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None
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
        if not self.section_uid:
            self.section_uid = self.section_id
        if not self.title:
            self.title = self.section
        if self.page_start is None:
            self.page_start = self.page_number
        if self.page_end is None:
            self.page_end = self.page_start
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
    ingestion_status: str = "ready"
    total_pages: int = 1
    processed_pages: int = 1
    ocr_pages: List[int] = field(default_factory=list)
    failed_pages: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DocumentRAGEngine:
    """
    Document-grounded Q&A engine indexing workspace reports + the Nested Learning paper
    plus any user-uploaded documents (.pdf, .txt, .md, .json, .csv).
    """

    def __init__(
        self,
        workspace_root: Path,
        section_pipeline_config: Optional[SectionPipelineConfig] = None,
    ):
        self.root = workspace_root
        self.section_pipeline_config = section_pipeline_config or SectionPipelineConfig()
        self.uploads_dir = self.root / "webapp" / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._hidden_builtins_path = self.uploads_dir / ".hidden_builtins.json"
        self._hidden_builtins: set = self._load_hidden_builtins()

        self.documents: Dict[str, DocumentRecord] = {}
        self.chunks: List[DocChunk] = []
        self._chunk_by_id: Dict[str, DocChunk] = {}
        self._df: Dict[str, int] = {}
        self._avg_dl: float = 1.0
        self._total_tokens_len: int = 0
        self.vector_store = LocalVectorStore(self.root / "webapp" / "data", dim=384)
        self.cms_memory = MultiTimescaleMemory(max_cached_docs=64)
        self.hybrid_retriever = HybridRetrievalEngine(
            default_config=HybridRetrievalConfig(),
            expand_tokens_fn=lambda q, inc_ml: expand_query_tokens(q, include_ml_synonyms=inc_ml),
        )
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
        sections = re.split(r"(?m)^(?=#{1,9}\s+)", text.strip())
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
            lvl_match = re.match(r"^(#{1,9})\s+", raw_first)
            lvl = len(lvl_match.group(1)) if lvl_match else 1
            heading = raw_first.lstrip("#").strip()[:90] or "Tổng quan"
            sec_id = f"{doc_id}::sec_{sec_i}"
            ancestors = tuple(parent_by_level[k] for k in sorted(parent_by_level) if k < lvl)
            parent_id = ancestors[-1] if ancestors else None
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
                    ancestor_ids=ancestors,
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
                            ancestor_ids=ancestors,
                            node_id=f"{doc_id}_{idx}",
                            parent_id=sec_id,
                            section_path=sec_path,
                            level=lvl,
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
                        ancestor_ids=ancestors,
                        node_id=f"{doc_id}_{idx}",
                        parent_id=sec_id,
                        section_path=sec_path,
                        level=lvl,
                        order_index=idx,
                        is_heading=False,
                        start_position=sub_start,
                        end_position=sec_end,
                    ))
                    idx += 1
        return chunks

    @staticmethod
    def _chunk_paper_pages(text: str, doc_id: str, doc_name: str, max_chars: int = 1300) -> List[DocChunk]:
        return chunk_pdf_by_headings(text, doc_id, doc_name, DocChunk, max_chars=max_chars)

    @staticmethod
    def _chunk_flat_pages(text: str, doc_id: str, doc_name: str, max_chars: int = 1300) -> List[DocChunk]:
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
        current_chap = ""
        chap_line_re = re.compile(
            r"(?im)^\s*((?:Ch[uươ]ơng|Ph[aầ]n|Chapter)\s+(?:\d+|[IVXLCDM]+)\b[^\n]{0,70})"
        )
        for p_idx, (page_num, page_lbl, body) in enumerate(page_pairs):
            if not body:
                continue
            if "muc luc" not in strip_accents(body[:200].lower()) and body.count("....") < 3:
                cm = chap_line_re.search(body)
                if cm:
                    current_chap = cm.group(1).strip()[:80]
            sec_match = re.search(
                r"(?m)^((?:(?:Ch[uươ]ơng|Ph[aầ]n|M[uụ]c|B[aà]i|[Đđ]i[eề]u|Chapter|Section)\s+(?:\d+|[IVXLCDM]+)[^\n]{0,65})|(?:[IVXLCDM]+\.\s+[A-ZÀ-Ỹ][^\n]{2,75})|(?:\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ][^\n]{3,75})|(?:[a-z]\)\s+[A-ZÀ-Ỹ][^\n]{3,75})|(?:Table\s+\d+:[^\n]{3,80})|(?:Figure\s+\d+:[^\n]{3,80})|(?:Appendix\s+[A-Z][^\n]{3,70}))",
                body,
                re.IGNORECASE,
            )
            sec_title = f"{page_lbl} — {sec_match.group(1).strip()[:70]}" if sec_match else page_lbl
            sec_path = (
                f"{current_chap} > {sec_title}"
                if current_chap and current_chap.lower() not in sec_title.lower()
                else sec_title
            )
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
                        section_path=sec_path,
                        section_id=sec_id,
                        parent_section_id=f"{doc_id}::root",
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
    def _chunk_plain_text(
        text: str,
        doc_id: str,
        doc_name: str,
        max_chars: int = 1200,
        use_word_safe: bool = True,
    ) -> List[DocChunk]:
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()
        if not clean:
            return []
        if use_word_safe:
            if re.search(r"(?m)^#{1,9}[ \t]+", clean):
                return DocumentRAGEngine._chunk_markdown(clean, doc_id, doc_name, max_chars=max_chars)
            from webapp.doc_parser import classify_heading
            lines = clean.splitlines()
            headings = [classify_heading(line) for line in lines]
            if any(headings):
                structured = "\n".join(
                    "#" * heading[0] + " " + heading[1] if heading else line
                    for line, heading in zip(lines, headings)
                )
                return DocumentRAGEngine._chunk_markdown(structured, doc_id, doc_name, max_chars=max_chars)
        # Detect structural headings in plain text (Markdown, Chương/Phần/Mục/Bài/Điều, Roman, Numbered, ALL-CAPS)
        heading_re = re.compile(
            r"^(?:#{1,4}\s+.+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|B[AÀ]I|ĐI[EỀ]U|Chương|Phần|Mục|Bài|Điều|Chapter|Section)\s+(?:\d+|[IVXLCDM]+)[^\n]*|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ][^\n]{2,85}|\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ][^\n]{3,85}|[a-zA-Z]\)\s+[A-ZÀ-Ỹ][^\n]{3,85}|[A-ZÀ-Ỹ0-9][A-ZÀ-Ỹ0-9\s,\-–:]{5,80})$"
        )
        chunks: List[DocChunk] = []
        idx = 0
        current_chap = ""
        current_sec = "Tổng quan"
        current_level = 1
        buf = ""
        search_cursor = 0

        def _make_sec_path(chap: str, sec: str) -> str:
            if chap and sec and chap != sec:
                return f"{chap} > {sec}"
            return sec or chap or "Tổng quan"

        def _locate_span(piece_text: str) -> Tuple[int, int]:
            nonlocal search_cursor
            probe = piece_text[:48]
            pos = clean.find(probe, search_cursor)
            if pos == -1:
                pos = clean.find(probe)
            if pos == -1:
                pos = search_cursor
            end_pos = min(len(clean), pos + len(piece_text))
            search_cursor = max(search_cursor, end_pos)
            return pos, end_pos

        def _flush(section_title: str, content: str, chap_title: str, lvl: int) -> None:
            nonlocal idx
            s = content.strip()
            if not s:
                return
            sec_path = _make_sec_path(chap_title, section_title)
            parent_sec_id = f"{doc_id}::sec_{abs(hash(chap_title)) % 100000}" if chap_title else ""
            if len(s) <= max_chars:
                s_pos, e_pos = _locate_span(s)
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
                    start_position=s_pos,
                    end_position=e_pos,
                ))
                idx += 1
                return
            if use_word_safe:
                for s_off, e_off, piece in word_safe_split(s, max_chars=max_chars, overlap_chars=150):
                    s_pos, e_pos = _locate_span(piece)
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
                        start_position=s_pos,
                        end_position=e_pos,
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
                    s_pos, e_pos = _locate_span(piece)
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
                        start_position=s_pos,
                        end_position=e_pos,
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
        document_version: int = 1,
        extraction_report: Optional[ExtractionReport] = None,
    ) -> DocumentRecord:
        if is_paper_pages:
            if self.section_pipeline_config.enable_heading_chunking:
                new_chunks = self._chunk_paper_pages(text, doc_id, name)
            else:
                new_chunks = self._chunk_flat_pages(text, doc_id, name)
        elif is_markdown:
            new_chunks = self._chunk_markdown(text, doc_id, name)
        else:
            new_chunks = self._chunk_plain_text(
                text,
                doc_id,
                name,
                use_word_safe=self.section_pipeline_config.enable_heading_chunking,
            )

        if doc_id in self.documents:
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]

        for ch in new_chunks:
            ch.document_version = int(document_version)
            ch.tokens = tokenize(ch.section + " " + ch.text)
            counts: Dict[str, int] = {}
            for t in ch.tokens:
                counts[t] = counts.get(t, 0) + 1
            ch.token_counts = counts
            ch.bigrams = make_bigrams(ch.tokens)

        self.chunks.extend(new_chunks)
        self.cms_memory.index_document(doc_id, name, new_chunks, warnings=warnings)
        rep_status = extraction_report.status if extraction_report is not None else ("ready" if new_chunks else "failed")
        rep_total_pages = extraction_report.total_pages if extraction_report is not None else 1
        rep_proc_pages = extraction_report.processed_pages if extraction_report is not None else (1 if new_chunks else 0)
        rep_ocr = list(extraction_report.ocr_pages) if extraction_report is not None else []
        rep_failed = list(extraction_report.failed_pages) if extraction_report is not None else []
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
            version=int(document_version),
            ingestion_status=rep_status,
            total_pages=rep_total_pages,
            processed_pages=rep_proc_pages,
            ocr_pages=rep_ocr,
            failed_pages=rep_failed,
        )
        self.documents[doc_id] = rec
        return rec

    def _load_builtin_documents(self) -> None:
        handoff_path = (
            self.root / "results" / "AI_HANDOFF_REPORT.md"
            if (self.root / "results" / "AI_HANDOFF_REPORT.md").exists()
            else self.root / "AI_HANDOFF_REPORT.md"
        )
        paper_txt_path = (
            self.root / "docs" / "references" / "paper_text.txt"
            if (self.root / "docs" / "references" / "paper_text.txt").exists()
            else self.root / "paper_text.txt"
        )
        builtins = [
            ("builtin_report", "PAPER_COMPLETE_REPORT.md (Bảng Table 1–6 & Fig. 4–12)", self.root / "docs" / "PAPER_COMPLETE_REPORT.md", True, False),
            ("builtin_mapping", "PAPER_EQUATION_MAPPING.md (Ánh xạ Eq. 29–121 ↔ Code)", self.root / "docs" / "PAPER_EQUATION_MAPPING.md", True, False),
            ("builtin_handoff", "AI_HANDOFF_REPORT.md (Tiến độ Train & Checkpoint GPU)", handoff_path, True, False),
            ("builtin_readme", "README.md (Hướng dẫn kiến trúc & chạy dự án)", self.root / "README.md", True, False),
            ("builtin_paper", "2512.24695v1.pdf (Toàn văn Bài báo Nested Learning - 52 trang)", paper_txt_path, False, True),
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
            if fpath.is_file() and not fpath.name.startswith(".") and fpath.suffix.lower() in SUPPORTED_UPLOAD_EXTENSIONS:
                try:
                    rep = extract_file_report(fpath)
                    if not rep.text.strip():
                        continue
                    doc_id = f"upload_{fpath.stem}"
                    ext = fpath.suffix.lower()
                    is_md = ext == ".md" or (ext in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,9}\s+", rep.text)))
                    self._add_document_from_text(
                        doc_id=doc_id,
                        name=fpath.name,
                        source_path=f"webapp/uploads/{fpath.name}",
                        text=rep.text,
                        category="uploaded",
                        is_markdown=is_md,
                        is_paper_pages=(ext == ".pdf"),
                        warnings=rep.warnings,
                        extraction_report=rep,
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

    @staticmethod
    def _sanitize_upload_filename(raw_name: str, max_len: int = 120) -> str:
        base_name = Path((raw_name or "").replace("\\", "/")).name
        safe_name = re.sub(r"[^a-zA-Z0-9._\-\u00C0-\u024F\u1E00-\u1EFF ]+", "_", base_name).strip(" .")
        if not safe_name:
            return f"document_{uuid.uuid4().hex[:6]}.txt"
        ext = Path(safe_name).suffix
        if len(ext) > 16:
            ext = ext[:16]
        stem = safe_name[: len(safe_name) - len(ext)] if ext else safe_name
        max_stem = max(1, max_len - len(ext))
        if len(stem) > max_stem:
            stem = stem[:max_stem].rstrip(" ._-") or f"doc_{uuid.uuid4().hex[:6]}"
        return f"{stem}{ext}"

    def _unlink_upload_if_unreferenced(self, source_path: str, exclude_path: Optional[Path] = None) -> None:
        if not source_path:
            return
        if any(d.source_path == source_path for d in self.documents.values()):
            return
        fpath = self.root / source_path
        if exclude_path is not None:
            try:
                if fpath.resolve() == exclude_path.resolve():
                    return
            except OSError:
                pass
        if fpath.exists() and fpath.is_file():
            fpath.unlink(missing_ok=True)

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

            safe_base = self._sanitize_upload_filename(base_name, max_len=100)
            path_h8 = hashlib.sha256(rel_norm.encode("utf-8")).hexdigest()[:8]
            content_sha = hashlib.sha256(content_bytes).hexdigest()[:8]
            stored_name = f"{path_h8}_{content_sha[:6]}_{self._sanitize_upload_filename(safe_base, max_len=104)}"
            dest = self.uploads_dir / stored_name
            dest.write_bytes(content_bytes)
            display_name = rel_norm if "/" in rel_norm else safe_base
            doc_id = f"upload_{path_h8}_{Path(safe_base).stem[:32]}"
            jobs.append((raw_rel_name, display_name, doc_id, stored_name, dest, ext))

        # Phase 2: Parallel text extraction OUTSIDE lock (max 4 workers)
        def _parse_job(job: Tuple[str, str, str, str, Path, str]):
            raw_rel_name, display_name, doc_id, stored_name, dest, ext = job
            try:
                rep = extract_file_report(dest)
            except Exception as exc:
                dest.unlink(missing_ok=True)
                return ("skip", raw_rel_name, f"Lỗi đọc tệp: {exc}")
            if not rep.text.strip():
                dest.unlink(missing_ok=True)
                return ("skip", raw_rel_name, "Không trích xuất được văn bản")
            return ("ok", raw_rel_name, display_name, doc_id, stored_name, dest, ext, rep)

        parsed_results = []
        if len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
                parsed_results = list(pool.map(_parse_job, jobs))
        else:
            parsed_results = [_parse_job(j) for j in jobs]

        # Phase 3: Brief critical section to register chunks + single incremental index update
        replaced_any = False
        with self.cms_memory.lock:
            for res in parsed_results:
                if res[0] == "skip":
                    skipped.append({"file": res[1], "reason": res[2]})
                    continue
                _, _raw_rel, display_name, doc_id, stored_name, dest, ext, rep = res
                has_md_headings = ext == ".md" or (
                    ext in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,9}\s+", rep.text))
                )
                existing_rec = next(
                    (
                        d
                        for d in self.documents.values()
                        if d.category == "uploaded" and (d.doc_id == doc_id or d.name == display_name)
                    ),
                    None,
                )
                old_source_path = ""
                next_ver = 1
                if existing_rec is not None:
                    doc_id = existing_rec.doc_id
                    old_source_path = existing_rec.source_path
                    next_ver = int(existing_rec.version) + 1
                    self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
                    self.cms_memory.remove_document(doc_id)
                    self.vector_store.delete_by_doc_id(doc_id)
                    self._self_study_cache.pop(doc_id, None)
                    replaced_any = True

                before_count = len(self.chunks)
                rec = self._add_document_from_text(
                    doc_id=doc_id,
                    name=display_name,
                    source_path=f"webapp/uploads/{stored_name}",
                    text=rep.text,
                    category="uploaded",
                    is_markdown=has_md_headings,
                    is_paper_pages=(ext == ".pdf"),
                    warnings=rep.warnings,
                    document_version=next_ver,
                    extraction_report=rep,
                )
                if existing_rec is not None:
                    rec.added_at = existing_rec.added_at
                    rec.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
                    rec.enabled = existing_rec.enabled
                    self._unlink_upload_if_unreferenced(old_source_path, exclude_path=dest)
                all_new_chunks.extend(self.chunks[before_count:])
                uploaded.append(rec.to_dict())

            if isolate_builtins and uploaded:
                for d in self.documents.values():
                    if d.category == "builtin":
                        d.enabled = False

            if replaced_any:
                self._recompute_bm25_stats()
                self._self_study_cache.clear()
                if all_new_chunks:
                    self.vector_store.upsert_chunks([
                        {
                            "chunk_id": ch.chunk_id,
                            "doc_id": ch.doc_id,
                            "doc_name": ch.doc_name,
                            "section": ch.section_path or ch.section,
                            "text": ch.text,
                            "page_number": ch.page_number,
                            "heading_path": ch.section_path or ch.section,
                            "section_id": ch.section_id,
                            "parent_section_id": ch.parent_section_id,
                            "document_version": ch.document_version,
                        }
                        for ch in all_new_chunks
                    ])
                    self.prewarm_unified_cache(all_new_chunks)
            elif all_new_chunks:
                self._index_incremental_chunks(all_new_chunks)

        return {
            "uploaded": uploaded,
            "uploaded_count": len(uploaded),
            "skipped": skipped,
            "skipped_count": len(skipped),
            "builtins_disabled": bool(isolate_builtins and uploaded),
            "total_chunks": len(self.chunks),
        }

    def upload_document(
        self,
        filename: str,
        content_bytes: bytes,
        cancel_event: Any = None,
        progress_cb: Optional[Any] = None,
    ) -> DocumentRecord:
        safe_name = self._sanitize_upload_filename(filename, max_len=120)
        file_uid = uuid.uuid4().hex[:8]
        stored_name = f"{file_uid}_{self._sanitize_upload_filename(safe_name, max_len=111)}"
        dest = self.uploads_dir / stored_name
        dest.write_bytes(content_bytes)

        try:
            rep = extract_file_report(dest, cancel_event=cancel_event, progress_cb=progress_cb)
        except InterruptedError:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise ValueError(f"Tệp bị hỏng hoặc không thể đọc: {exc}") from exc
        if not rep.text.strip():
            dest.unlink(missing_ok=True)
            raise ValueError("Tệp không chứa văn bản có thể trích xuất được (nếu là PDF scan, cần cài OCR nội bộ).")

        if cancel_event is not None and cancel_event.is_set():
            dest.unlink(missing_ok=True)
            raise InterruptedError("Tác vụ nạp tài liệu đã bị hủy.")

        has_md_headings = dest.suffix.lower() == ".md" or (
            dest.suffix.lower() in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,9}\s+", rep.text))
        )
        with self.cms_memory.lock:
            existing_rec = next(
                (d for d in self.documents.values() if d.category == "uploaded" and d.name == safe_name),
                None,
            )
            if existing_rec is not None:
                doc_id = existing_rec.doc_id
                old_source_path = existing_rec.source_path
                next_ver = int(existing_rec.version) + 1
                self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
                self.cms_memory.remove_document(doc_id)
                self.vector_store.delete_by_doc_id(doc_id)
                self._self_study_cache.pop(doc_id, None)

                before_count = len(self.chunks)
                rec = self._add_document_from_text(
                    doc_id=doc_id,
                    name=safe_name,
                    source_path=f"webapp/uploads/{stored_name}",
                    text=rep.text,
                    category="uploaded",
                    is_markdown=has_md_headings,
                    is_paper_pages=(dest.suffix.lower() == ".pdf"),
                    warnings=rep.warnings,
                    document_version=next_ver,
                    extraction_report=rep,
                )
                rec.version = next_ver
                rec.added_at = existing_rec.added_at
                rec.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
                rec.enabled = existing_rec.enabled
                self._unlink_upload_if_unreferenced(old_source_path, exclude_path=dest)
                self._recompute_bm25_stats()
                new_chunks = self.chunks[before_count:]
                if new_chunks:
                    self.vector_store.upsert_chunks([
                        {
                            "chunk_id": ch.chunk_id,
                            "doc_id": ch.doc_id,
                            "doc_name": ch.doc_name,
                            "section": ch.section_path or ch.section,
                            "text": ch.text,
                            "page_number": ch.page_number,
                            "heading_path": ch.section_path or ch.section,
                            "section_id": ch.section_id,
                            "parent_section_id": ch.parent_section_id,
                            "document_version": ch.document_version,
                        }
                        for ch in new_chunks
                    ])
                    self.prewarm_unified_cache(new_chunks)
                return rec

            doc_id = f"upload_{Path(safe_name).stem[:40]}_{file_uid[:4]}"
            before_count = len(self.chunks)
            rec = self._add_document_from_text(
                doc_id=doc_id,
                name=safe_name,
                source_path=f"webapp/uploads/{stored_name}",
                text=rep.text,
                category="uploaded",
                is_markdown=has_md_headings,
                is_paper_pages=(dest.suffix.lower() == ".pdf"),
                warnings=rep.warnings,
                extraction_report=rep,
            )
            new_chunks = self.chunks[before_count:]
            self._index_incremental_chunks(new_chunks)
        return rec

    def update_document_version(self, doc_id: str, filename: str, content_bytes: bytes) -> DocumentRecord:
        """Updates an existing document to a new version while preserving doc_id and re-indexing SA-CMS."""
        old_rec = self.documents.get(doc_id)
        if old_rec is None:
            raise KeyError(f"Không tìm thấy tài liệu '{doc_id}'.")

        safe_name = self._sanitize_upload_filename(filename or old_rec.name, max_len=120)
        file_uid = uuid.uuid4().hex[:8]
        stored_name = f"{file_uid}_{self._sanitize_upload_filename(safe_name, max_len=111)}"
        dest = self.uploads_dir / stored_name
        dest.write_bytes(content_bytes)

        try:
            rep = extract_file_report(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise ValueError(f"Tệp phiên bản mới bị hỏng hoặc không thể đọc: {exc}") from exc
        if not rep.text.strip():
            dest.unlink(missing_ok=True)
            raise ValueError("Tệp phiên bản mới không chứa văn bản có thể trích xuất được.")

        has_md_headings = dest.suffix.lower() == ".md" or (
            dest.suffix.lower() in (".docx", ".doc") and bool(re.search(r"(?m)^#{1,9}\s+", rep.text))
        )
        next_version = int(old_rec.version) + 1
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

        with self.cms_memory.lock:
            old_sec_map = self.cms_memory.get_section_text_map(doc_id)
            old_source_path = old_rec.source_path
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self.cms_memory.remove_document(doc_id)
            self.vector_store.delete_by_doc_id(doc_id)
            self._self_study_cache.pop(doc_id, None)

            before_count = len(self.chunks)
            rec = self._add_document_from_text(
                doc_id=doc_id,
                name=safe_name,
                source_path=f"webapp/uploads/{stored_name}",
                text=rep.text,
                category="uploaded",
                is_markdown=has_md_headings,
                is_paper_pages=(dest.suffix.lower() == ".pdf"),
                warnings=rep.warnings,
                document_version=next_version,
                extraction_report=rep,
            )
            rec.version = next_version
            rec.added_at = old_rec.added_at
            rec.updated_at = now_str
            rec.enabled = old_rec.enabled
            rec.self_study_consolidated = False
            rec.self_study_qa_count = 0
            self._unlink_upload_if_unreferenced(old_source_path, exclude_path=dest)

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
                self.vector_store.upsert_chunks([
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "doc_name": ch.doc_name,
                        "section": ch.section,
                        "text": ch.text,
                    }
                    for ch in new_chunks
                ])
                self.prewarm_unified_cache(new_chunks)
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
                self.vector_store.upsert_chunks([
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "doc_name": ch.doc_name,
                        "section": ch.section,
                        "text": ch.text,
                    }
                    for ch in ss_chunks
                ])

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
                    "ancestor_ids": ch.ancestor_ids,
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

        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Snapshot JSON không hợp lệ: {exc}") from exc
        if (
            not isinstance(data, dict)
            or "documents" not in data
            or "chunks" not in data
            or not isinstance(data["documents"], (list, dict))
            or not isinstance(data["chunks"], list)
        ):
            raise ValueError("Snapshot JSON không hợp lệ.")
        docs_raw = list(data["documents"].values()) if isinstance(data["documents"], dict) else data["documents"]
        chunks_raw = data["chunks"]
        for d in docs_raw:
            if not isinstance(d, dict) or "doc_id" not in d or "name" not in d:
                raise ValueError("Snapshot JSON không hợp lệ.")
        for c in chunks_raw:
            if not isinstance(c, dict) or "chunk_id" not in c or "doc_id" not in c or "doc_name" not in c:
                raise ValueError("Snapshot JSON không hợp lệ.")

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
                    ancestor_ids=tuple(c.get("ancestor_ids") or ()),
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
                self.chunks.append(ch)
                chunks_by_doc.setdefault(ch.doc_id, []).append(ch)

            for did, rec in self.documents.items():
                doc_chs = chunks_by_doc.get(did, [])
                rec.num_chunks = len(doc_chs)
                self.cms_memory.index_document(did, rec.name, doc_chs, warnings=rec.warnings)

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
                self._unlink_upload_if_unreferenced(rec.source_path)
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
        # Invalidate cached sentences even if a replacement kept the same chunk count.
        self._fact_graph_cache = {}
        df: Dict[str, int] = {}
        total_len = 0
        for ch in self.chunks:
            total_len += len(ch.tokens)
            for term in ch.token_counts.keys():
                df[term] = df.get(term, 0) + 1
        self._df = df
        self._chunk_by_id = {ch.chunk_id: ch for ch in self.chunks}
        self._total_tokens_len = total_len
        self._avg_dl = max(1.0, total_len / max(1, len(self.chunks)))

    def _index_incremental_chunks(self, new_chunks: List[DocChunk]) -> None:
        """Incrementally updates BM25 stats and upserts only new chunks to VectorStore."""
        if not new_chunks:
            return
        self._fact_graph_cache = {}
        for ch in new_chunks:
            self._chunk_by_id[ch.chunk_id] = ch
            self._total_tokens_len += len(ch.tokens)
            for term in ch.token_counts.keys():
                self._df[term] = self._df.get(term, 0) + 1
        self._avg_dl = max(1.0, self._total_tokens_len / max(1, len(self.chunks)))
        self._self_study_cache.clear()
        self.vector_store.upsert_chunks([
            {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "doc_name": ch.doc_name,
                "section": ch.section_path or ch.section,
                "text": ch.text,
                "page_number": ch.page_number,
                "heading_path": ch.section_path or ch.section,
                "section_id": ch.section_id,
                "parent_section_id": ch.parent_section_id,
                "document_version": ch.document_version,
            }
            for ch in new_chunks
        ])
        self.prewarm_unified_cache(new_chunks)

    def prewarm_unified_cache(self, target_chunks: Optional[Sequence[DocChunk]] = None) -> int:
        """
        Pre-warms the UnifiedEncoderRuntime 16,384-entry LRU passage cache in ONE GPU pass
        when Head 3 or Head 4 is active so query-time scoring hits cache in <1 ms.
        """
        try:
            from src.unified_encoder.runtime import (
                UnifiedEncoderRuntime,
                is_head3_enabled,
                is_head4_enabled,
            )

            if not (is_head3_enabled() or is_head4_enabled()):
                return 0
            rt = UnifiedEncoderRuntime.get_instance()
            if rt is None:
                return 0
        except Exception:
            return 0

        chunks_seq = list(target_chunks) if target_chunks is not None else [
            ch for ch in self.chunks
            if (self.documents.get(ch.doc_id) is None or self.documents[ch.doc_id].enabled)
        ]
        if not chunks_seq:
            return 0

        to_warm: List[str] = []
        seen: set = set()
        cap = 4000

        def _add(s: str) -> None:
            k = (s or "").strip()[:2000]
            if k and k not in seen and len(to_warm) < cap:
                seen.add(k)
                to_warm.append(k)

        # Pass 1: chunk texts (Head 4 DocRouter) & section-prefixed texts (Head 3 EvidenceVerifier)
        for ch in chunks_seq:
            txt = ch.text or ""
            _add(txt)
            sec = ch.section or ""
            if sec and sec not in txt[:140]:
                _add(f"{sec}\n{txt}")

        # Pass 2: paragraphs & short lead sentences (Synthesizer Head 3) if corpus is compact and <= 4,000 strings
        if len(chunks_seq) <= 300 and len(to_warm) < cap:
            for ch in chunks_seq:
                if len(to_warm) >= cap:
                    break
                txt = (ch.text or "").strip()
                if not txt:
                    continue
                sec = (ch.section or "").strip()
                paras = StructuredExtractiveSynthesizer._split_paragraphs(txt)
                cand_paras = [
                    p for p in paras
                    if not (
                        p.startswith("#")
                        or p.startswith("|")
                        or p.startswith("```")
                        or StructuredExtractiveSynthesizer._is_universal_heading(p)
                    )
                ]
                for p in cand_paras[:6]:
                    _add(p)
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if len(s.strip()) > 15]
                    for s_txt in sents[:6]:
                        _add(s_txt)
                        if len(to_warm) >= cap:
                            break
                    if len(to_warm) >= cap:
                        break
                if len(to_warm) < cap:
                    flat_sents = [
                        s.strip()
                        for s in re.split(r"(?<=[.!?])\s+", txt.replace("\n", " "))
                        if len(s.strip()) > 15
                    ]
                    if not flat_sents and txt:
                        flat_sents = [txt[:360]]
                    for s_txt in flat_sents[:6]:
                        scored_s = f"{sec}: {s_txt}" if (sec and sec.lower() not in s_txt.lower()) else s_txt
                        _add(scored_s)
                        if len(to_warm) >= cap:
                            break

        if not to_warm:
            return 0
        try:
            return int(rt.prewarm_passages(to_warm))
        except Exception:
            return 0

    def _rebuild_index(self, force: bool = False) -> None:
        with self.cms_memory.lock:
            self._recompute_bm25_stats()
            self._self_study_cache.clear()
            if not force:
                stored_ids = self.vector_store.stored_chunk_ids()
                current_ids = {ch.chunk_id for ch in self.chunks}
                if stored_ids is not None and stored_ids == current_ids:
                    self.prewarm_unified_cache()
                    return
            self.vector_store.clear()
            if self.chunks:
                self.vector_store.upsert_chunks([
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "doc_name": ch.doc_name,
                        "section": ch.section_path or ch.section,
                        "text": ch.text,
                        "page_number": ch.page_number,
                        "heading_path": ch.section_path or ch.section,
                        "section_id": ch.section_id,
                        "parent_section_id": ch.parent_section_id,
                        "document_version": ch.document_version,
                    }
                    for ch in self.chunks
                ])
                self.prewarm_unified_cache()

    def _fuzzy_expand_tokens(self, tokens: List[str]) -> List[str]:
        if not self._df:
            return tokens
        vocab_cands = [t for t in self._df.keys() if len(t) >= 5]
        if not vocab_cands:
            return tokens
        out: List[str] = []
        for qt in tokens:
            out.append(qt)
            if len(qt) >= 5 and qt not in self._df:
                matches = difflib.get_close_matches(qt, vocab_cands, n=1, cutoff=0.62)
                if matches:
                    out.append(matches[0])
        return out

    def _make_corpus_view(self) -> CorpusView:
        return CorpusView(
            chunks=self.chunks,
            chunk_by_id=self._chunk_by_id,
            documents=self.documents,
            df=self._df,
            avg_dl=self._avg_dl,
            vector_store=self.vector_store,
            section_summary_fn=self.cms_memory.get_section_summaries,
        )

    def retrieve_hybrid(
        self,
        *,
        raw_query: str,
        resolved_query: str,
        resolution: Dict[str, Any],
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
        episodic_boosts: Optional[Dict[Any, float]] = None,
        config: Optional[HybridRetrievalConfig] = None,
    ) -> HybridRetrievalResult:
        """
        Executes the independent Hybrid Retrieval Module (Keyword + BM25 + Vector + Metadata + RRF)
        coordinated with SA-CMS Core bottom-up alignment (L1 -> L2 -> L3 + Episodic EMA) via callback.
        """
        qa_a = resolution.get("analysis") or QueryUnderstanding.analyze(resolved_query)
        dyn_weights = compute_dynamic_weights(str(qa_a.get("cms_weight_mode") or "detail"))
        cfg = config or self.hybrid_retriever.default_config

        with self.cms_memory.lock:
            enabled_doc_ids = {d.doc_id for d in self.documents.values() if d.enabled}
            allowed_ids = (
                set(active_doc_ids) & enabled_doc_ids
                if active_doc_ids is not None
                else enabled_doc_ids
            )

            def _sa_cms_align(q: str, l1_pairs: List[Tuple[float, Any]], doc_ids: Set[str]) -> Dict[str, Any]:
                routing = self.cms_memory.route_bottom_up(
                    q,
                    l1_pairs,
                    doc_ids,
                    weights=dyn_weights,
                    episodic_boosts=episodic_boosts,
                )
                return {
                    "section_boost": routing["section_boost"],
                    "document_boost": routing["document_boost"],
                    "weights": dyn_weights,
                }

            req = RetrievalRequest(
                raw_query=raw_query,
                resolved_query=resolved_query,
                allowed_doc_ids=allowed_ids,
                top_k=top_k,
                subject=str(resolution.get("subject") or qa_a.get("subject") or ""),
                intent=str(qa_a.get("intent") or "lookup"),
                context_type=str(resolution.get("context_type") or "new_topic"),
                is_compare=bool(qa_a.get("is_compare")),
                is_overview=bool(qa_a.get("is_overview")),
                is_section_list=bool(qa_a.get("is_section_list")),
                config=cfg,
                sa_cms_alignment_fn=_sa_cms_align,
            )
            return self.hybrid_retriever.search(req, self._make_corpus_view())

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
        episodic_boosts: Optional[Dict[Any, float]] = None,
    ) -> List[Dict[str, Any]]:
        norm_query = strip_accents(query.lower())
        with self.cms_memory.lock:
            enabled_doc_ids = {d.doc_id for d in self.documents.values() if d.enabled}
            allowed_ids = (
                set(active_doc_ids) & enabled_doc_ids
                if active_doc_ids is not None
                else enabled_doc_ids
            )
            if not allowed_ids:
                return []
            has_builtin_active = any(did.startswith("builtin_") for did in allowed_ids)
            has_upload_active = any(not did.startswith("builtin_") for did in allowed_ids)

            q_tokens = expand_query_tokens(query, include_ml_synonyms=has_builtin_active)
            if not q_tokens:
                return []
            q_tokens = self._fuzzy_expand_tokens(q_tokens)
            q_base_tokens = tokenize(query)
            q_accent_tokens = tokenize_accent(query)
            q_bigrams = make_bigrams(q_base_tokens)

            # Detect explicitly mentioned document filenames/stems so queries targeting 1-2 specific files lock cleanly
            mentioned_doc_ids: Set[str] = set()
            for did in allowed_ids:
                rec = self.documents.get(did)
                if rec is None:
                    continue
                raw_name = strip_accents(rec.name.lower())
                stem = strip_accents(Path(rec.name.split(" (")[0]).stem.lower())
                stem_clean = re.sub(r"^[0-9a-f]{8}_", "", stem)
                stem_spaced = re.sub(r"[_\-]+", " ", stem_clean).strip()
                if (len(stem_clean) >= 4 and stem_clean in norm_query) or (len(stem_spaced) >= 5 and stem_spaced in norm_query) or (len(raw_name.split(" (")[0]) >= 5 and raw_name.split(" (")[0] in norm_query):
                    mentioned_doc_ids.add(did)

            n_docs = max(1, len(self.chunks))
            k1, b = 1.5, 0.75

            # Detect explicit table / figure / chapter / section queries
            table_nums = re.findall(r"(?:table|bang)\s*(\d+)", norm_query)
            fig_nums = re.findall(r"(?:figure|fig|hinh)\s*(\d+)", norm_query)
            eq_nums = re.findall(r"(?:eq|equation|cong thuc|phuong trinh)\.?\s*\(?(\d+)\)?", norm_query)
            def _int_to_roman(n: int) -> str:
                vals = [(50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
                out = ""
                for v, sym in vals:
                    while n >= v:
                        out += sym
                        n -= v
                return out

            def _roman_to_int(s: str) -> Optional[int]:
                rmap = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
                total, prev = 0, 0
                for ch_r in reversed(s.lower()):
                    if ch_r not in rmap:
                        return None
                    val = rmap[ch_r]
                    total = total - val if val < prev else total + val
                    prev = val
                return total if total > 0 else None

            chap_raw = re.findall(r"(?:chuong|chapter|phan)\s*(\d+|[ivxlcdm]+)\b", norm_query)
            chap_variants: List[Tuple[str, str]] = []
            for cr in chap_raw:
                if cr.isdigit():
                    num = int(cr)
                    rom = _int_to_roman(num) if 1 <= num <= 50 else cr
                    chap_variants.append((cr, rom))
                else:
                    num_val = _roman_to_int(cr)
                    chap_variants.append((str(num_val) if num_val else cr, cr.lower()))
            chap_nums = [a for a, _ in chap_variants]
            wants_all = any(
                kw in norm_query
                for kw in (
                    "tong quan", "tom tat", "tat ca", "toan bo", "noi dung",
                    "chi tiet", "day du", "tron bo", "overview", "summarize", "all",
                    "muc con", "cac muc", "gom nhung", "phan nao",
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
                if ch.doc_id in mentioned_doc_ids:
                    score *= 3.0

                # Strong heading/entity boost for Table N, Figure N, Equation N, Chapter N (Arabic & Roman)
                sec_path_norm = strip_accents((ch.section_path or ch.section).lower())
                for cn_a, cn_r in chap_variants:
                    is_target_chap = bool(
                        re.search(rf"(?:chuong|chapter|phan)\s*(?:{re.escape(cn_a)}|{re.escape(cn_r)})\b", sec_path_norm)
                        or re.match(rf"^(?:{re.escape(cn_a)}|{re.escape(cn_r)})(?:\.\d+)*\b", sec_norm)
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

                # Boost chunk that actually contains a matching sub-heading (not just in its 180-char overlap tail)
                q_hdr_stop = {"cho", "toi", "hoi", "biet", "la", "gi", "cua", "ve", "phan", "muc", "trong", "nhu", "the", "nao"}
                q_hdr_core = {t for t in q_base_tokens if t not in q_hdr_stop}
                if len(q_hdr_core) >= 2:
                    sub_hd_re = re.compile(
                        r"(?m)^(?:#{1,4}\s+|(?:CH[UƯ]ƠNG|PH[AẦ]N|M[UỤ]C|B[AÀ]I|ĐI[EỀ]U|Chương|Phần|Mục|Bài|Điều)\s+(?:\d+|[IVXLCDM]+)\b[:.\s]*|[IVXLCDM]+\.\s+|\d+(?:\.\d+)*\.?\s+|[a-zA-Z]\)\s+)([^\n]{4,90})$"
                    )
                    for hm in sub_hd_re.finditer(ch.text):
                        if hm.start() > max(200, len(ch.text) - 180):
                            continue
                        htoks = set(tokenize(hm.group(1)))
                        if htoks and len(htoks & q_hdr_core) / len(htoks) >= 0.68:
                            score *= 2.4
                            break
                elif not has_upload_active and ch.doc_id in ("builtin_report", "builtin_mapping", "builtin_handoff"):
                    is_vi_query = any(ord(c) > 127 for c in query) or any(
                        w in norm_query for w in ("la gi", "so sanh", "ket qua", "bang", "huan luyen")
                    )
                    if is_vi_query:
                        score *= 1.15

                scored.append((score, ch))

            vec_hits = self.vector_store.search(query=query, top_k=max(top_k * 2, 12), allowed_doc_ids=allowed_ids)
            vec_score_map: Dict[str, float] = {h["chunk_id"]: float(h["vector_score"]) for h in vec_hits}
            raw_bm25_map: Dict[str, float] = {}
            l1_candidates: List[Tuple[float, DocChunk]] = []
            bm25_map: Dict[str, Tuple[float, DocChunk]] = {}
            for sc, ch in scored:
                raw_bm25_map[ch.chunk_id] = sc
                v_sc = vec_score_map.get(ch.chunk_id, 0.0)
                l1_sc = sc * (1.0 + 0.5 * v_sc)
                l1_candidates.append((l1_sc, ch))

            # Include ONLY high-confidence vector hits when BM25 had zero exact overlap (prevents hash-collision noise)
            chunk_by_id = {ch.chunk_id: ch for ch in self.chunks if ch.doc_id in allowed_ids}
            seen_l1 = {ch.chunk_id for _, ch in l1_candidates}
            for cid, v_sc in vec_score_map.items():
                if cid not in seen_l1 and cid in chunk_by_id and v_sc >= 0.34:
                    l1_candidates.append((v_sc * 2.0, chunk_by_id[cid]))

            # Step 2 & 3 (Đoạn -> Mục -> Tài liệu): bottom-up consolidation with Dynamic Weights + Episodic EMA
            qa_info = QueryUnderstanding.analyze(query)
            dyn_weights = compute_dynamic_weights(qa_info["cms_weight_mode"])
            routing = self.cms_memory.route_bottom_up(
                query,
                l1_candidates,
                allowed_ids,
                weights=dyn_weights,
                episodic_boosts=episodic_boosts,
            )
            sec_boost = routing["section_boost"]
            doc_boost = routing["document_boost"]
            w1, w2, w3 = dyn_weights["w1"], dyn_weights["w2"], dyn_weights["w3"]
            for l1_sc, ch in l1_candidates:
                sb = sec_boost.get((ch.doc_id, ch.section_path or ch.section), 0.0)
                db = doc_boost.get(ch.doc_id, 0.0)
                final_sc = l1_sc * (0.4 + w1 + w2 * sb + w3 * db)
                bm25_map[ch.chunk_id] = (final_sc, ch)

        fused = sorted(bm25_map.values(), key=lambda x: x[0], reverse=True)

        # Reranker: bounded O(1) Jaccard dedup on top-60 candidates WITHIN the same document
        reranked: List[Tuple[float, DocChunk]] = []
        seen_tok_sets: Dict[str, List[set]] = {}
        seen_sections_cmp: Dict[str, int] = {}
        for sc, ch in fused[:60]:
            tok_set = set(ch.tokens)
            is_dup = False
            for prev_t in seen_tok_sets.get(ch.doc_id, []):
                if tok_set and prev_t:
                    jacc = len(tok_set & prev_t) / max(1, len(tok_set | prev_t))
                    if jacc >= 0.85:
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
            reranked.append((adj_sc, ch))

        # Adaptive Intent-Aware Routing:
        # - Multi-Doc Synthesis ONLY when explicitly comparing / summarizing multiple files
        # - Single-Doc Precision Lock by default (zero cross-file contamination on specific questions!)
        explicit_multidoc = (
            bool(qa_info["is_compare"])
            or len(mentioned_doc_ids) >= 2
            or any(
                kw in norm_query
                for kw in (
                    "tat ca", "toan bo", "cac tai lieu", "cac file", "nhieu file", "nhieu tai lieu",
                    "ca 2", "ca hai", "2 tai lieu", "hai tai lieu", "2 file", "hai file",
                    "2 van ban", "hai van ban", "cac van ban", "tong hop", "so sanh",
                    "compare", "both", "all docs", "all files",
                )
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
                if s1 >= 1.25 * max(s2, 1e-6):
                    # Clear winning document -> hard-lock 100% to that file (0 cross-file noise)
                    return top1_chs[:base_k]
                # Genuine near-tie (s2 >= 0.80 * s1): keep ONLY top-2 docs with tight cutoff
                allowed_top2 = {top1_did, doc_ranked[1][0]}
                tight = [(sc, ch) for sc, ch in candidates if ch.doc_id in allowed_top2 and sc >= 0.72 * s1]
                return (tight or top1_chs)[:base_k]

            # Explicit Multi-Doc Synthesis / Comparison / Overview
            best_doc_score = doc_ranked[0][1][0][0]
            selected_docs = [
                (did, chs)
                for did, chs in doc_ranked[:8]
                if chs[0][0] >= best_doc_score * 0.28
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
        TOKEN_BUDGET = 6000
        CHAPTER_TOKEN_BUDGET = 20000

        def _is_toc_chunk(ch: DocChunk) -> bool:
            from webapp.doc_parser import is_toc_chunk

            return is_toc_chunk(ch)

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
                        re.search(rf"(?:chuong|chapter|phan)\s*(?:{re.escape(cn_a)}|{re.escape(cn_r)})\b", sec_norm)
                        or re.match(rf"^(?:{re.escape(cn_a)}|{re.escape(cn_r)})(?:\.\d+)*\b", strip_accents(ch.section.lower()))
                        for cn_a, cn_r in chap_variants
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
                            best_sec_key = (ch.doc_id, ch.section_path or ch.section)
                            best_sec_id = ch.section_id
                # Do NOT lock onto 1 single doc via Subtree Expansion when comparing/summarizing across multiple active docs
                multi_doc_overview = len(allowed_ids) >= 2 and (explicit_multidoc or wants_all or qa_info["is_overview"]) and not chap_nums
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
                            (ch.doc_id, ch.section_path or ch.section) == best_sec_key
                            or (best_sec_id and (best_sec_id in ch.ancestor_ids or ch.parent_section_id == best_sec_id or ch.parent_id == best_sec_id))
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
                    # Multi-page / adjacent-chunk continuation & cross-section noise pruning for single-topic QA
                    if top and not multi_doc_overview and not qa_info["is_compare"]:
                        top_sc, top_ch = top[0]
                        is_pdf_page = top_ch.section.startswith("Trang ")
                        doc_ordered = sorted(
                            (c for c in self.chunks if c.doc_id == top_ch.doc_id and not c.is_boilerplate),
                            key=lambda c: c.order_index,
                        )
                        pos_in_doc = next((i for i, c in enumerate(doc_ordered) if c.chunk_id == top_ch.chunk_id), -1)

                        filtered_top: List[Tuple[float, DocChunk]] = []
                        seen_cids: Set[str] = set()
                        new_head_start_re = re.compile(
                            r"^\s*(?:#{1,4}\s+|(?:CH[UƯ]ƠNG|PH[AẦ]N|B[AÀ]I|ĐI[EỀ]U)\s+(?:\d+|[IVXLCDM]+)\b|\d+(?:\.\d+)*\.?\s+[A-ZÀ-Ỹ]|[IVXLCDM]+\.\s+[A-ZÀ-Ỹ])"
                        )

                        # Pull 1 preceding chunk if top_ch started mid-section across a page break
                        if pos_in_doc > 0 and not new_head_start_re.match(top_ch.text.lstrip()):
                            prev_ch = doc_ordered[pos_in_doc - 1]
                            if (is_pdf_page or prev_ch.section == top_ch.section) and prev_ch.order_index == top_ch.order_index - 1:
                                prev_sc = max(top_sc * 0.92, bm25_map[prev_ch.chunk_id][0] if prev_ch.chunk_id in bm25_map else top_sc * 0.90)
                                filtered_top.append((prev_sc, prev_ch))
                                seen_cids.add(prev_ch.chunk_id)

                        filtered_top.append((top_sc, top_ch))
                        seen_cids.add(top_ch.chunk_id)

                        # Pull up to 5 consecutive continuation chunks across pages until next major heading or budget
                        if pos_in_doc >= 0:
                            running_tok = sum(max(1, len(c.text) // 4) for _, c in filtered_top)
                            expected_ord = top_ch.order_index + 1
                            for nxt_ch in doc_ordered[pos_in_doc + 1 : pos_in_doc + 6]:
                                if nxt_ch.order_index != expected_ord:
                                    break
                                if not is_pdf_page and nxt_ch.section != top_ch.section:
                                    break
                                if is_pdf_page and new_head_start_re.match(nxt_ch.text.lstrip()):
                                    break
                                nxt_tok = max(1, len(nxt_ch.text) // 4)
                                if running_tok + nxt_tok > TOKEN_BUDGET:
                                    break
                                adj_sc = max(top_sc * 0.85, bm25_map[nxt_ch.chunk_id][0] if nxt_ch.chunk_id in bm25_map else top_sc * 0.82)
                                filtered_top.append((adj_sc, nxt_ch))
                                seen_cids.add(nxt_ch.chunk_id)
                                running_tok += nxt_tok
                                expected_ord += 1

                        # Keep remaining reranked chunks only if strongly relevant or in the same section
                        for sc_val, ch in top[1:]:
                            if ch.chunk_id in seen_cids:
                                continue
                            same_sec = (ch.doc_id == top_ch.doc_id and ch.section == top_ch.section)
                            if same_sec or sc_val >= top_sc * 0.58:
                                filtered_top.append((sc_val, ch))
                                seen_cids.add(ch.chunk_id)
                        top = filtered_top[:max(top_k, min(10, len(filtered_top)))]
        max_s = top[0][0] if top else 1.0

        results = []
        for rank, (sc, ch) in enumerate(top, 1):
            rel_pct = min(99, max(15, int(round(100.0 * sc / max(max_s, 1e-6)))))
            doc_rec = self.documents.get(ch.doc_id)
            doc_ver = int(doc_rec.version) if doc_rec is not None else int(ch.document_version)
            results.append({
                "index": rank,
                "document_id": ch.doc_id,
                "document_version": doc_ver,
                "page_number": ch.page_number,
                "section_id": ch.section_id,
                "parent_section_id": ch.parent_section_id,
                "heading": ch.section,
                "heading_path": ch.section_path or ch.section,
                "segment_id": ch.chunk_id,
                "chunk_index": ch.order_index,
                "start_offset": ch.start_position,
                "end_offset": ch.end_position,
                "original_content": ch.text,
                "embedding_id": ch.embedding_id,
                "chunk_id": ch.chunk_id,
                "node_id": ch.node_id,
                "parent_id": ch.parent_id,
                "doc_id": ch.doc_id,
                "doc_name": ch.doc_name,
                "section": ch.section,
                "section_path": ch.section_path or ch.section,
                "level": ch.level,
                "order_index": ch.order_index,
                "start_position": ch.start_position,
                "end_position": ch.end_position,
                "source_type": "local",
                "retrieval_engine": "legacy_sa_cms_rag",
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
    def _synthesize_cms_rag_result(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        detail_level: str = "detailed",
        contradictions: Optional[List[Dict[str, Any]]] = None,
        resolved_bridges: Optional[List[str]] = None,
        fact_graph: Any = None,
        depth_mode: str = "",
        force_table: bool = False,
    ) -> Any:
        q_tokens = set(self._fuzzy_expand_tokens(expand_query_tokens(query, include_ml_synonyms=any(c["doc_id"].startswith("builtin_") for c in citations))))
        norm_q = strip_accents(query.lower())
        qa_info = QueryUnderstanding.analyze(query)
        is_chap_overview = bool(re.findall(r"(?:chuong|chapter|phan)\s*\d+", norm_q)) and any(
            kw in norm_q
            for kw in ("tong quan", "tom tat", "tat ca", "toan bo", "noi dung", "overview", "summarize", "all")
        )
        return self.synthesizer.synthesize(
            query=query,
            citations=citations,
            q_tokens=q_tokens,
            extra={
                "is_chapter_overview": is_chap_overview,
                "is_overview": bool(qa_info.get("is_overview")),
                "is_compare": bool(qa_info["is_compare"]),
                "detail_level": detail_level,
                "depth_mode": depth_mode,
                "force_table": force_table,
                "resolved_bridges": list(resolved_bridges or []),
                "fact_graph": fact_graph,
                "contradictions": list(contradictions or []),
            },
        )

    def _synthesize_cms_rag_answer(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        detail_level: str = "detailed",
        contradictions: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        return self._synthesize_cms_rag_result(
            query=query,
            citations=citations,
            detail_level=detail_level,
            contradictions=contradictions,
        ).answer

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
        episodic_boosts: Optional[Dict[Any, float]] = None,
        detail_level: str = "detailed",
        use_hybrid_retrieval: Optional[bool] = None,
        retrieval_config: Optional[Dict[str, Any]] = None,
        section_pipeline_config: Optional[SectionPipelineConfig] = None,
    ) -> Dict[str, Any]:
        _ = allow_online  # Strictly 100% internal document-grounded processing (zero external LLM/Web calls)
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

        def clarify(resolution):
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

        if resolution.get("clarification_needed"):
            return clarify(resolution)

        enabled_doc_ids = {d.doc_id for d in self.documents.values() if d.enabled}
        allowed_ids = (
            set(active_doc_ids) & enabled_doc_ids
            if active_doc_ids is not None
            else enabled_doc_ids
        )
        eff_active_doc_ids = (
            [did for did in active_doc_ids if did in enabled_doc_ids]
            if active_doc_ids is not None
            else None
        )

        # --- Natural-Language Chat-Session Summarization (Homegrown Zero-LLM: Head 3 + Head 5 + Head 1 MMR) ---
        if norm_mode not in ("full_context", "pure_sa_cms"):
            try:
                from webapp.studio.chat_summary import detect_chat_summary_intent, summarize_chat_session

                if detect_chat_summary_intent(query, has_history=bool(history)):
                    ordered_allowed_cs = [
                        did for did in (active_doc_ids if active_doc_ids is not None else list(self.documents.keys()))
                        if did in allowed_ids
                    ]
                    cs = summarize_chat_session(
                        messages=history or [],
                        engine=self,
                        active_doc_ids=ordered_allowed_cs,
                        max_bullets=10,
                    )
                    gates = self._compute_gate_activations(query, [], mode=norm_mode)
                    tel_cs = dict(cs.get("telemetry") or {})
                    tel_cs.update(
                        {
                            "refused": bool(tel_cs.get("refused")) or (not ordered_allowed_cs),
                            "studio_task": "chat_summary",
                            "turn_count": cs.get("turn_count", 0),
                            "answered_count": cs.get("answered_count", 0),
                            "unanswered_count": cs.get("unanswered_count", 0),
                        }
                    )
                    return {
                        "answer": cs["export_markdown"],
                        "citations": cs.get("citations") or [],
                        "resolution": resolution,
                        "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                        "telemetry": tel_cs,
                        "gate_activations": gates,
                    }
            except Exception:
                pass

        # --- Natural-Language Conversational Mindmap Drawing (Homegrown Zero-LLM: SA-CMS + H2 + H1 + H5) ---
        if norm_mode not in ("full_context", "pure_sa_cms"):
            try:
                from webapp.studio.mindmap import build_conversational_mindmap, detect_mindmap_intent

                if detect_mindmap_intent(query):
                    ordered_allowed_mm = [
                        did for did in (active_doc_ids if active_doc_ids is not None else list(self.documents.keys()))
                        if did in allowed_ids
                    ]
                    mm_res = build_conversational_mindmap(self, query=query, doc_ids=ordered_allowed_mm)
                    gates = self._compute_gate_activations(query, [], mode=norm_mode)
                    return {
                        "answer": mm_res["answer"],
                        "citations": mm_res["citations"],
                        "mindmap": mm_res["mindmap"],
                        "resolution": resolution,
                        "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                        "telemetry": mm_res["telemetry"],
                        "gate_activations": gates,
                    }
            except Exception:
                pass

        # --- Conversational NotebookLM Studio Commands in DocChat (Quiz / Audio / 2-Doc Compare) ---
        synthesis_directives: Dict[str, Any] = {"depth_mode": "", "force_table": False}
        if norm_mode not in ("full_context", "pure_sa_cms"):
            try:
                from webapp.studio.chat_router import detect_synthesis_directives, try_route_conversational_studio

                synthesis_directives = detect_synthesis_directives(query)
                ordered_allowed_st = [
                    did for did in (active_doc_ids if active_doc_ids is not None else list(self.documents.keys()))
                    if did in allowed_ids
                ]
                studio_chat = try_route_conversational_studio(self, query=query, allowed_doc_ids=ordered_allowed_st)
                if studio_chat is not None:
                    gates = self._compute_gate_activations(query, [], mode=norm_mode)
                    tel_st = dict(studio_chat.get("telemetry") or {})
                    tel_st["latency_sec"] = round(time.perf_counter() - t0, 3)
                    return {
                        "answer": studio_chat["answer"],
                        "citations": studio_chat.get("citations") or [],
                        "resolution": resolution,
                        "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                        "telemetry": tel_st,
                        "gate_activations": gates,
                    }
            except Exception:
                pass

        # --- Multi-Document Summary & Q&A Generator (Homegrown Zero-LLM: SA-CMS + H1/H3/H5/H6) ---
        if norm_mode not in ("full_context", "pure_sa_cms") and allowed_ids:
            try:
                from webapp.studio.multidoc_ai import (
                    detect_multidoc_studio_intent,
                    generate_multidoc_qa,
                    synthesize_multidoc_summary,
                )

                ordered_allowed = [
                    did for did in (active_doc_ids if active_doc_ids is not None else list(self.documents.keys()))
                    if did in allowed_ids
                ]
                studio_intent = detect_multidoc_studio_intent(query, len(ordered_allowed))
                if studio_intent == "multidoc_summary":
                    s_res = synthesize_multidoc_summary(self, doc_ids=ordered_allowed, query=query)
                    gates = self._compute_gate_activations(query, [], mode=norm_mode)
                    return {
                        "answer": s_res["answer"],
                        "citations": s_res["citations"],
                        "resolution": resolution,
                        "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                        "telemetry": s_res["telemetry"],
                        "gate_activations": gates,
                    }
                if studio_intent == "multidoc_qa":
                    q_res = generate_multidoc_qa(self, doc_ids=ordered_allowed, num_questions=8, include_cross_doc=True)
                    gates = self._compute_gate_activations(query, [], mode=norm_mode)
                    return {
                        "answer": q_res["answer"],
                        "citations": q_res["citations"],
                        "resolution": resolution,
                        "context_fusion": ContextFusion.fuse(query, resolution, conv_state, user_ctx, []),
                        "telemetry": q_res["telemetry"],
                        "gate_activations": gates,
                    }
            except Exception:
                pass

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
            citations = self.retrieve(query=retrieval_query, top_k=min(5, top_k), active_doc_ids=eff_active_doc_ids) if has_content_match else []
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
                answer = STANDARD_REFUSAL_MESSAGE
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
                answer = STANDARD_REFUSAL_MESSAGE

            telemetry = {
                "engine": "Pure SA-CMS Memory (Internal L2 Fact-Cards + L3 Memory, No M0 RAG)",
                "mode": "pure_sa_cms",
                "refused": not bool(recalled_lines),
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

        # --- Mode 3: Optional Section Routing Adapter (Non-Frozen) -> Fallback to FROZEN SA-CMS + Hybrid Retrieval ---
        eff_cfg = HybridRetrievalConfig.from_dict(retrieval_config, base=self.hybrid_retriever.default_config)
        if use_hybrid_retrieval is not None:
            eff_cfg.enabled = bool(use_hybrid_retrieval)

        qa_a = resolution.get("analysis") or {}
        contradictions: List[Dict[str, Any]] = []
        evidence_verification: Dict[str, Any] = {}
        channel_counts: Dict[str, int] = {}
        retrieval_timings: Dict[str, float] = {}
        retrieval_mode_label = "hybrid_retrieval_rrf" if eff_cfg.enabled else "legacy_sa_cms_rag"

        # Struct-HOPE AI v8.0: Cached FactGraphIndex + Domain-Agnostic Rigid Code / Version / Dimension Audit
        fact_graph = None
        use_v8_fg = os.environ.get("USE_V8_FACT_GRAPH", "1").strip().lower() not in ("0", "false", "no", "off")
        if use_v8_fg and allowed_ids:
            try:
                from webapp.reasoning.fact_graph import FactGraphIndex

                fg_cache = getattr(self, "_fact_graph_cache", None)
                if fg_cache is None:
                    fg_cache = {}
                    self._fact_graph_cache = fg_cache
                fg_key = (tuple(sorted(allowed_ids)), len(self.chunks))
                fact_graph = fg_cache.get(fg_key)
                if fact_graph is None:
                    allowed_chs = [ch for ch in self.chunks if ch.doc_id in allowed_ids]
                    d_names = {d.doc_id: d.name for d in self.documents.values()}
                    fact_graph = FactGraphIndex.build_from_chunks(allowed_chs, doc_names=d_names)
                    if len(fg_cache) > 16:
                        fg_cache.clear()
                    fg_cache[fg_key] = fact_graph
                if not qa_a.get("is_overview") and not qa_a.get("is_compare"):
                    fg_audit = fact_graph.audit_query_grounding(retrieval_query)
                    if not fg_audit.ok:
                        gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
                        context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, [])
                        return {
                            "answer": f"{STANDARD_REFUSAL_MESSAGE}\n\n> *{fg_audit.reason}*",
                            "citations": [],
                            "resolution": resolution,
                            "context_fusion": context_fusion,
                            "evidence_verification": {
                                "should_answer": False,
                                "fact_graph_refused": True,
                                "reason": fg_audit.reason,
                            },
                            "telemetry": {
                                "engine": "Struct-HOPE v8 Grounding Guard (FactGraphIndex)",
                                "mode": "hybrid_sa_cms",
                                "retrieval_mode": retrieval_mode_label,
                                "refused": True,
                                "v8_fact_graph_refused": True,
                                "fact_graph_reason": fg_audit.reason,
                                "latency_sec": round(time.perf_counter() - t0, 3),
                            },
                            "gate_activations": gates,
                        }
            except Exception:
                fact_graph = None

        # Step 3a: Non-frozen SectionRoutingAdapter (only fires for explicit full-section title queries;
        # detail queries or non-matching queries return None and fall through 100% unchanged to FROZEN core)
        eff_sec_cfg = section_pipeline_config or self.section_pipeline_config
        section_routed = None
        if eff_sec_cfg.enable_section_routing:
            with self.cms_memory.lock:
                section_routed = SectionRoutingAdapter.try_route(
                    query=retrieval_query,
                    chunks=self.chunks,
                    documents=self.documents,
                    allowed_doc_ids=allowed_ids,
                    config=eff_sec_cfg,
                    history=history,
                    original_query=query,
                    vector_backend=self.vector_store.backend,
                )

        joined = None
        if (section_routed is None and eff_cfg.enabled and fact_graph is not None
                and all(os.environ.get(flag, "1").strip().lower() not in ("0", "false", "off", "no")
                        for flag in ("USE_V8_ITERATIVE_2HOP", "USE_V7_EVIDENCE_FUSION",
                                     "USE_V7_RELATION_EXECUTOR", "USE_RELATIONAL_QA"))):
            from webapp.reasoning.relational_qa import answer_relational
            t_join = time.perf_counter()
            joined = answer_relational(retrieval_query, fact_graph)
        if joined is not None:
            citations = joined.citations
            retrieve_ms = round((time.perf_counter() - t_join) * 1000, 2)
            verify_ms = 0.0
            retrieval_mode_label = "typed_relation_lookup"
            retrieval_timings = {"relation_lookup_ms": retrieve_ms, "total_ms": retrieve_ms}
            evidence_verification = {
                "should_answer": not joined.refused, "refused": joined.refused,
                "reason": "incomplete_chain" if joined.refused else "sentence_bound",
                "counts": {label: sum(c["evidence_label"] == label for c in citations)
                           for label in ("direct_answer", "supporting")},
            }
        elif section_routed is not None:
            if section_routed.get("clarification_question"):
                return clarify({**resolution, "clarification_needed": True,
                                "clarification_question": section_routed["clarification_question"]})
            citations = section_routed["citations"]
            retrieve_ms = float(section_routed["route_ms"])
            verify_ms = 0.0
            retrieval_mode_label = "section_routing_adapter"
            retrieval_timings = {"section_route_ms": retrieve_ms, "total_ms": retrieve_ms}
            evidence_verification = {
                "should_answer": True,
                "confidence": section_routed["matched_H"],
                "counts": {"direct_answer": len(citations), "supporting": 0, "weak": 0, "irrelevant": 0, "contradictory": 0},
                "contradictions": [],
                "verify_ms": 0.0,
            }
        elif eff_cfg.enabled:
            hr_res = self.retrieve_hybrid(
                raw_query=query,
                resolved_query=retrieval_query,
                resolution=resolution,
                top_k=top_k,
                active_doc_ids=eff_active_doc_ids,
                episodic_boosts=episodic_boosts,
                config=eff_cfg,
            )
            citations = hr_res.evidences
            contradictions = hr_res.contradictions
            evidence_verification = hr_res.evidence_verification
            channel_counts = hr_res.channel_counts
            retrieval_timings = hr_res.timings_ms
            retrieve_ms = float(retrieval_timings.get("total_ms", 0.0))
            verify_ms = float(retrieval_timings.get("verify_ms", 0.0))

            if not hr_res.should_answer:
                gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
                context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, [])
                return {
                    "answer": hr_res.refusal_message or STANDARD_REFUSAL_MESSAGE,
                    "citations": [],
                    "resolution": resolution,
                    "context_fusion": context_fusion,
                    "evidence_verification": evidence_verification,
                    "telemetry": {
                        "engine": "SA-CMS Core + Hybrid Retrieval Module (Refusal Gate)",
                        "mode": "hybrid_sa_cms",
                        "retrieval_mode": retrieval_mode_label,
                        "hybrid_retrieval_enabled": True,
                        "channel_counts": channel_counts,
                        "timings_ms": retrieval_timings,
                        "active_retrieval_config": hr_res.active_config,
                        "refused": True,
                        "retrieve_ms": retrieve_ms,
                        "verify_ms": verify_ms,
                        "synth_ms": 0.0,
                        "context_type": resolution.get("context_type", "new_topic"),
                        "episodic_boosts_count": len(episodic_boosts or {}),
                        "confidence": hr_res.confidence,
                        "latency_sec": round(time.perf_counter() - t0, 3),
                    },
                    "gate_activations": gates,
                }
        else:
            # Legacy retrieval path preserved for direct A/B comparison when Hybrid Retrieval is toggled OFF
            t_ret0 = time.perf_counter()
            citations = self.retrieve(
                query=retrieval_query,
                top_k=top_k,
                active_doc_ids=eff_active_doc_ids,
                episodic_boosts=episodic_boosts,
            )
            retrieve_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
            exact_structural_hit = bool(citations and citations[0].get("is_section_exact"))
            is_doc_overview_only = bool(qa_a.get("is_overview") and not resolution.get("subject"))
            verification = EvidenceVerifier.verify(
                query=retrieval_query,
                hits=[(c, float(c.get("score", 0.0))) for c in citations],
                allowed_doc_ids=allowed_ids,
                subject=str(resolution.get("subject") or ""),
                intent=str(qa_a.get("intent") or "lookup"),
                section_scoped=exact_structural_hit,
                overview_mode=is_doc_overview_only,
            )
            verify_ms = round(float(verification.verify_ms), 2)
            evidence_verification = verification.to_metadata()
            contradictions = verification.contradictions
            retrieval_timings = {"legacy_retrieve_ms": retrieve_ms, "verify_ms": verify_ms, "total_ms": round(retrieve_ms + verify_ms, 2)}

            if not verification.should_answer:
                gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
                context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, [])
                return {
                    "answer": verification.refusal_message or STANDARD_REFUSAL_MESSAGE,
                    "citations": [],
                    "resolution": resolution,
                    "context_fusion": context_fusion,
                    "evidence_verification": evidence_verification,
                    "telemetry": {
                        "engine": "Legacy SA-CMS Retrieval (Refusal Gate)",
                        "mode": "hybrid_sa_cms",
                        "retrieval_mode": retrieval_mode_label,
                        "hybrid_retrieval_enabled": False,
                        "refused": True,
                        "retrieve_ms": retrieve_ms,
                        "verify_ms": verify_ms,
                        "synth_ms": 0.0,
                        "context_type": resolution.get("context_type", "new_topic"),
                        "episodic_boosts_count": len(episodic_boosts or {}),
                        "confidence": round(float(verification.confidence), 4),
                        "latency_sec": round(time.perf_counter() - t0, 3),
                    },
                    "gate_activations": gates,
                }

            ass_by_cid = {a.chunk_id: a for a in verification.assessments}
            verified_citations: List[Dict[str, Any]] = []
            for new_idx, (cit_obj, _) in enumerate(verification.selected_hits, 1):
                c_copy = dict(cit_obj)
                c_copy["index"] = new_idx
                ass = ass_by_cid.get(str(c_copy.get("chunk_id") or ""))
                if ass is not None:
                    c_copy["evidence_label"] = ass.label
                    c_copy["evidence_score"] = round(float(ass.evidence_score), 4)
                    c_copy["evidence_reason"] = ass.reason
                verified_citations.append(c_copy)
            citations = verified_citations

        # Non-frozen Out-of-Scope Guard (rejects clearly unrelated queries without modifying FROZEN core scores)
        if (
            eff_sec_cfg.enable_out_of_scope_guard
            and section_routed is None
            and joined is None
            and OutOfScopeGuard.should_refuse(retrieval_query, citations)
        ):
            gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
            context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, [])
            return {
                "answer": STANDARD_REFUSAL_MESSAGE,
                "citations": [],
                "resolution": resolution,
                "context_fusion": context_fusion,
                "evidence_verification": {**evidence_verification, "should_answer": False, "out_of_scope_refused": True},
                "telemetry": {
                    "engine": "SA-CMS Core + Hybrid Retrieval (Out-of-Scope Refusal Guard)",
                    "mode": "hybrid_sa_cms",
                    "retrieval_mode": retrieval_mode_label,
                    "hybrid_retrieval_enabled": eff_cfg.enabled,
                    "channel_counts": channel_counts,
                    "timings_ms": retrieval_timings,
                    "refused": True,
                    "retrieve_ms": retrieve_ms,
                    "verify_ms": verify_ms,
                    "synth_ms": 0.0,
                    "context_type": resolution.get("context_type", "new_topic"),
                    "latency_sec": round(time.perf_counter() - t0, 3),
                },
                "gate_activations": gates,
            }

        # Struct-HOPE AI v8.0: True Iterative 2-Hop / Bridge-Entity Retrieval Controller (bounded <=2 rounds)
        resolved_bridges: List[str] = []
        v8_multihop_tel: Dict[str, Any] = {"enabled": False, "hops_executed": 0, "bridges": []}
        if joined is not None:
            v8_multihop_tel = {
                "enabled": True, "bridges": joined.bridges,
                "hops_executed": 1 if joined.telemetry["answer_type"] == "table" else len(joined.bridges),
            }
        elif section_routed is None and not qa_a.get("is_overview") and citations:
            try:
                from webapp.reasoning.multihop_controller import run_iterative_multihop_recovery

                allowed_chs_mh = [ch for ch in self.chunks if ch.doc_id in allowed_ids]
                d_names_mh = {d.doc_id: d.name for d in self.documents.values()}
                citations, resolved_bridges, v8_multihop_tel = run_iterative_multihop_recovery(
                    retrieval_query,
                    citations,
                    allowed_chs_mh,
                    d_names_mh,
                    fact_graph=fact_graph,
                )
            except Exception:
                pass

        context_fusion = ContextFusion.fuse(query, resolution, conv_state, user_ctx, citations)
        t_syn0 = time.perf_counter()
        if joined:
            synth_res = SynthesisResult(joined.answer, "typed_relation_lookup", joined.telemetry)
        else:
            synth_res = self._synthesize_cms_rag_result(
                retrieval_query,
                citations,
                detail_level=detail_level,
                contradictions=contradictions,
                resolved_bridges=resolved_bridges,
                fact_graph=fact_graph,
                depth_mode=str(synthesis_directives.get("depth_mode") or ""),
                force_table=bool(synthesis_directives.get("force_table")),
            )
        answer = synth_res.answer
        synth_tel = getattr(synth_res, "telemetry", None) or {}
        synth_ms = round((time.perf_counter() - t_syn0) * 1000.0, 2)

        # Missing-entity abstention from v7 Grounded Reasoner (never guess YES/NO or winner when Entity B is missing)
        if synth_tel.get("v7_abstain_missing_entity"):
            gates = self._compute_gate_activations(query, [], mode="hybrid_sa_cms")
            return {
                "answer": answer,
                "citations": [],
                "resolution": resolution,
                "context_fusion": context_fusion,
                "evidence_verification": {**evidence_verification, "refused": True, "reason": "missing_entity_abstention"},
                "telemetry": {
                    "engine": "Struct-HOPE v7 Grounded Reasoner (Abstention)",
                    "mode": "hybrid_sa_cms",
                    "retrieval_mode": retrieval_mode_label,
                    "hybrid_retrieval_enabled": eff_cfg.enabled,
                    "refused": True,
                    "missing_entities": synth_tel.get("missing_entities") or [],
                    "v7_reasoning": synth_tel.get("v7_reasoning") or {},
                    "retrieve_ms": retrieve_ms,
                    "verify_ms": verify_ms,
                    "synth_ms": synth_ms,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                },
                "gate_activations": gates,
            }

        # Attach sentence/span highlight offsets onto citations for NotebookLM Source Highlight Viewer
        ev_chain = synth_tel.get("evidence_chain") or []
        hl_target = synth_tel.get("highlight_target")
        chain_by_chunk: Dict[str, Dict[str, Any]] = {}
        for ev_item in ev_chain:
            cid_ev = str(ev_item.get("chunk_id") or "")
            if cid_ev and cid_ev not in chain_by_chunk:
                chain_by_chunk[cid_ev] = ev_item
        # Joined answers already have per-sentence offsets, including repeated chunks.
        for cit in ([] if joined is not None else citations):
            cid_c = str(cit.get("chunk_id") or "")
            if hl_target and str(hl_target.get("chunk_id") or "") == cid_c:
                cit["highlight_sentence_id"] = hl_target.get("sentence_id", "")
                cit["highlight_start"] = hl_target.get("sent_start")
                cit["highlight_end"] = hl_target.get("sent_end")
                cit["highlight_span_start"] = hl_target.get("span_start")
                cit["highlight_span_end"] = hl_target.get("span_end")
                cit["highlight_span_text"] = hl_target.get("span_text", "")
            elif cid_c in chain_by_chunk:
                ev_it = chain_by_chunk[cid_c]
                cit["highlight_sentence_id"] = ev_it.get("sentence_id", "")
                cit["highlight_start"] = ev_it.get("start_offset")
                cit["highlight_end"] = ev_it.get("end_offset")
        ram_mb = 0.0
        try:
            import psutil  # type: ignore[import-not-found]
            ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
        gates = self._compute_gate_activations(query, citations, mode="hybrid_sa_cms")
        surprisals = (
            self.neural_bridge.score_passages_surprisal([c["text"][:240] for c in citations[:3]], max_len=48)
            if (len(citations) >= 2 and not citations[0].get("is_section_exact"))
            else []
        )
        for idx_s, nll_val in enumerate(surprisals):
            citations[idx_s]["struct_hope_lss_nll"] = nll_val

        h1_active = False
        h4_active = False
        h5_active = False
        h6_active = False
        try:
            from src.unified_encoder.runtime import UnifiedEncoderRuntime

            h1_active = UnifiedEncoderRuntime.is_head1_enabled()
            h4_active = UnifiedEncoderRuntime.is_head4_enabled()
            h5_active = UnifiedEncoderRuntime.is_head5_enabled()
            h6_active = UnifiedEncoderRuntime.is_head6_enabled()
        except Exception:
            pass
        doc_router_top1 = None
        top_doc_domain = "general"
        top_doc_versions: List[str] = []
        if citations:
            cs0 = citations[0].get("channel_scores")
            if isinstance(cs0, dict) and "doc_router" in cs0:
                doc_router_top1 = cs0["doc_router"]
            top_did = str(citations[0].get("doc_id") or "")
            if top_did:
                d_node = self.cms_memory.get_document_node(top_did)
                if d_node is not None:
                    top_doc_domain = str(getattr(d_node, "domain_tag", "general") or "general")
                    top_doc_versions = list(getattr(d_node, "version_tags", []) or [])

        telemetry = {
            "engine": (
                "SA-CMS FactGraph + Typed Relations" if joined else
                f"SA-CMS Core + Hybrid Retrieval ({gates['checkpoint']})"
                if (eff_cfg.enabled and gates.get("source") == "struct_hope_sft_tensors")
                else (
                    f"SA-CMS Core + Hybrid Retrieval ({self.vector_store.backend})"
                    if eff_cfg.enabled
                    else f"Legacy SA-CMS Retrieval ({self.vector_store.backend})"
                )
            ),
            "mode": "hybrid_sa_cms",
            "retrieval_mode": retrieval_mode_label,
            "hybrid_retrieval_enabled": eff_cfg.enabled,
            "head1_contrastive_active": h1_active,
            "head4_doc_router_active": h4_active,
            "head5_answer_span_active": h5_active,
            "head6_polarity_active": h6_active,
            "head7_used": bool(synth_tel.get("head7_used")),
            "v8_multihop": v8_multihop_tel,
            "refused": bool(joined and joined.refused),
            "comparison_winner": str(synth_tel.get("comparison_winner") or ""),
            "extracted_span": str(synth_tel.get("extracted_span") or ""),
            "span_confidence": float(synth_tel.get("span_confidence") or 0.0),
            "polarity_label": str(synth_tel.get("polarity_label") or ""),
            "polarity_confidence": float(synth_tel.get("polarity_confidence") or 0.0),
            "v7_reasoning": synth_tel.get("v7_reasoning") or {},
            "derivation": str(synth_tel.get("derivation") or ""),
            "domain_tag": top_doc_domain,
            "version_tags": top_doc_versions,
            "doc_router_top1_prob": doc_router_top1,
            "channel_counts": channel_counts,
            "timings_ms": retrieval_timings,
            "active_retrieval_config": eff_cfg.to_dict(),
            "device": gates.get("device", "CPU/RAM + Vector L0"),
            "neural_source": gates.get("source", "heuristic_fallback_no_checkpoint"),
            "neural_ms": gates.get("neural_ms", 0.0),
            "retrieved_chunks": len(citations),
            "retrieve_ms": retrieve_ms,
            "verify_ms": verify_ms,
            "synth_ms": synth_ms,
            "contextualized": was_contextualized,
            "context_type": resolution.get("context_type", "new_topic"),
            "resolved_entity": resolution.get("resolved_entity", ""),
            "intent": qa_a.get("intent", "lookup"),
            "episodic_boosts_count": len(episodic_boosts or {}),
            "contradictions_count": len(contradictions),
            "confidence": float(evidence_verification.get("confidence", 0.0)),
            "cms_weights": citations[0].get("cms_weights") if citations else compute_dynamic_weights("detail"),
            "subtree_expanded": bool(citations and citations[0].get("is_section_exact")),
            "token_budget_fallback": bool(citations and citations[0].get("token_budget_fallback")),
            "peak_ram_mb": ram_mb,
            "memory_stats": self.cms_memory.get_stats(),
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

        return {
            "answer": answer,
            "lead_answer": str(synth_tel.get("lead_answer") or ""),
            "answer_type": str(synth_tel.get("answer_type") or ""),
            "verdict": str(synth_tel.get("verdict") or ""),
            "evidence_chain": ev_chain,
            "highlight_target": hl_target,
            "claims": synth_tel.get("claims") or [],
            "derivation": str(synth_tel.get("derivation") or ""),
            "citations": citations,
            "resolution": resolution,
            "context_fusion": context_fusion,
            "evidence_verification": evidence_verification,
            "telemetry": telemetry,
            "gate_activations": gates,
        }
