"""
Bilingual (Vietnamese + English) Document Q&A Engine with Hybrid BM25 Retrieval
and optional HOPE-CMS (SmolLM2-135M + Continuum Memory System) Online Adaptation.

Features:
- Auto-indexes the Nested Learning paper (paper_text.txt), complete tables/figures report
  (docs/PAPER_COMPLETE_REPORT.md), equation mapping (docs/PAPER_EQUATION_MAPPING.md),
  and live training/handoff report (AI_HANDOFF_REPORT.md).
- Supports uploading arbitrary .pdf, .txt, .md, .json, .csv files from the web UI.
- Vietnamese diacritic-insensitive + English bilingual tokenization with technical phrase boosting.
- Dual generation engines:
  1. `cms_rag`: Fast, zero-hallucination structured Markdown synthesis with exact citations [1], [2], ...
  2. `hope_smollm`: Loads `PretrainedCMSLanguageModel` (SmolLM2-135M + 3-level CMS) on GPU/CPU,
     performs online CMS adaptation (Eq. 71) over retrieved context, and generates neural answers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import re
import time
import unicodedata
import uuid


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
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or", "in", "on", "for",
    "with", "that", "this", "it", "as", "by", "at", "from", "we", "our", "can", "how", "what",
    "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "co", "hay",
    "toi", "minh", "ban", "giup", "ve", "la gi", "nhu the nao", "nao", "bao nhieu", "ra sao", "tai sao",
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


def expand_query_tokens(query: str) -> List[str]:
    base = tokenize(query)
    norm_q = strip_accents(query.lower())
    extra: List[str] = []
    for vi_phrase, en_terms in VI_EN_SYNONYM_MAP.items():
        if vi_phrase in norm_q:
            for term in en_terms:
                extra.extend(tokenize(term))
    # Detect explicit Table N / Figure N / Eq N references and boost strongly
    for m in re.finditer(r"(?:table|bang)\s*(\d+)", norm_q):
        extra.extend([f"table", m.group(1), f"table{m.group(1)}"])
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

        # Lazy-loaded HOPE-CMS neural model (SmolLM2-135M + 3-level CMS)
        self._hope_cms_model = None
        self._hope_cms_device = "cpu"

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
        for sec in sections:
            sec = sec.strip()
            if not sec:
                continue
            first_line = sec.splitlines()[0].lstrip("#").strip()
            heading = first_line[:90] if first_line else "Tổng quan"

            # Keep full table sections intact (e.g. Table 1 & Table 2 with two sub-tables)
            if len(sec) <= max_chars or ("| :---" in sec and len(sec) <= 10000):
                chunks.append(DocChunk(
                    chunk_id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section=heading,
                    text=sec,
                ))
                idx += 1
            else:
                paras = sec.split("\n\n")
                buf = ""
                for p in paras:
                    if buf and len(buf) + len(p) + 2 > max_chars:
                        chunks.append(DocChunk(
                            chunk_id=f"{doc_id}_{idx}",
                            doc_id=doc_id,
                            doc_name=doc_name,
                            section=heading,
                            text=buf.strip(),
                        ))
                        idx += 1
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
                    ))
                    idx += 1
        return chunks

    @staticmethod
    def _chunk_paper_pages(text: str, doc_id: str, doc_name: str, max_chars: int = 1300) -> List[DocChunk]:
        """Splits extracted PDF text by page markers (`=== PAGE N ===`) with overlap."""
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        pages = re.split(r"===\s*PAGE\s+(\d+)\s*===", clean)
        chunks: List[DocChunk] = []
        idx = 0

        if len(pages) < 3:
            return DocumentRAGEngine._chunk_plain_text(clean, doc_id, doc_name, max_chars=max_chars)

        # Page 1 is before first === PAGE 2 === marker
        page_pairs: List[Tuple[str, str]] = [("Trang 1", pages[0].strip())]
        for i in range(1, len(pages) - 1, 2):
            page_pairs.append((f"Trang {pages[i]}", pages[i + 1].strip()))

        for page_lbl, body in page_pairs:
            if not body:
                continue
            # Detect prominent section/table title on page
            sec_match = re.search(r"(?m)^((?:\d+(?:\.\d+)?\s+[A-Z][^\n]{3,70})|(?:Table\s+\d+:[^\n]{3,80})|(?:Figure\s+\d+:[^\n]{3,80})|(?:Appendix\s+[A-Z][^\n]{3,70}))", body)
            sec_title = f"{page_lbl} — {sec_match.group(1).strip()[:70]}" if sec_match else page_lbl

            start = 0
            while start < len(body):
                end = min(len(body), start + max_chars)
                if end < len(body):
                    nl = body.rfind("\n", start + max_chars // 2, end)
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
                    ))
                    idx += 1
                if end >= len(body):
                    break
                start = max(end - 180, start + 200)
        return chunks

    @staticmethod
    def _chunk_plain_text(text: str, doc_id: str, doc_name: str, max_chars: int = 1200) -> List[DocChunk]:
        clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()
        chunks: List[DocChunk] = []
        idx = 0
        start = 0
        while start < len(clean):
            end = min(len(clean), start + max_chars)
            if end < len(clean):
                cut = clean.rfind("\n", start + max_chars // 2, end)
                if cut != -1:
                    end = cut
            piece = clean[start:end].strip()
            if piece:
                chunks.append(DocChunk(
                    chunk_id=f"{doc_id}_{idx}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    section=f"Đoạn {idx + 1}",
                    text=piece,
                ))
                idx += 1
            if end >= len(clean):
                break
            start = max(end - 150, start + 200)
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
    ) -> DocumentRecord:
        if is_paper_pages:
            new_chunks = self._chunk_paper_pages(text, doc_id, name)
        elif is_markdown:
            new_chunks = self._chunk_markdown(text, doc_id, name)
        else:
            new_chunks = self._chunk_plain_text(text, doc_id, name)

        for ch in new_chunks:
            ch.tokens = tokenize(ch.section + " " + ch.text)
            counts: Dict[str, int] = {}
            for t in ch.tokens:
                counts[t] = counts.get(t, 0) + 1
            ch.token_counts = counts

        self.chunks.extend(new_chunks)
        rec = DocumentRecord(
            doc_id=doc_id,
            name=name,
            source_path=source_path,
            category=category,
            num_chunks=len(new_chunks),
            char_count=len(text),
            added_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            enabled=True,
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
            if fpath.is_file() and fpath.suffix.lower() in (".txt", ".md", ".pdf", ".json", ".csv"):
                try:
                    text = self._extract_file_text(fpath)
                    doc_id = f"upload_{fpath.stem}"
                    self._add_document_from_text(
                        doc_id=doc_id,
                        name=fpath.name,
                        source_path=f"webapp/uploads/{fpath.name}",
                        text=text,
                        category="uploaded",
                        is_markdown=(fpath.suffix.lower() == ".md"),
                    )
                except Exception:
                    continue

    @staticmethod
    def _extract_file_text(fpath: Path) -> str:
        ext = fpath.suffix.lower()
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(fpath))
            parts = []
            for idx, page in enumerate(reader.pages, 1):
                txt = page.extract_text() or ""
                if txt.strip():
                    parts.append(f"=== PAGE {idx} ===\n{txt.strip()}")
            return "\n\n".join(parts)
        if ext == ".json":
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                return json.dumps(obj, indent=2, ensure_ascii=False)
            except Exception:
                return raw
        return fpath.read_text(encoding="utf-8", errors="replace")

    def upload_document(self, filename: str, content_bytes: bytes) -> DocumentRecord:
        safe_name = re.sub(r"[^a-zA-Z0-9._\-\u00C0-\u024F\u1E00-\u1EFF ]+", "_", filename).strip()
        if not safe_name:
            safe_name = f"document_{uuid.uuid4().hex[:6]}.txt"
        dest = self.uploads_dir / safe_name
        dest.write_bytes(content_bytes)

        text = self._extract_file_text(dest)
        if not text.strip():
            dest.unlink(missing_ok=True)
            raise ValueError("Tệp không chứa văn bản có thể trích xuất được.")

        doc_id = f"upload_{dest.stem}_{uuid.uuid4().hex[:4]}"
        rec = self._add_document_from_text(
            doc_id=doc_id,
            name=safe_name,
            source_path=f"webapp/uploads/{safe_name}",
            text=text,
            category="uploaded",
            is_markdown=(dest.suffix.lower() == ".md"),
            is_paper_pages=(dest.suffix.lower() == ".pdf"),
        )
        self._rebuild_index()
        return rec

    def delete_document(self, doc_id: str) -> bool:
        """
        Deletes ANY document from the active Knowledge Base:
        - Uploaded documents: removed from memory index AND deleted from `webapp/uploads/`.
        - Built-in project documents: removed from memory index & persisted as hidden
          (without deleting actual source files on disk; can be restored anytime).
        """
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
        self._rebuild_index()
        return True

    def clear_all_documents(self) -> int:
        """Deletes every document currently in the Knowledge Base."""
        all_ids = list(self.documents.keys())
        count = 0
        for did in all_ids:
            if self.delete_document(did):
                count += 1
        return count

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
    def _rebuild_index(self) -> None:
        df: Dict[str, int] = {}
        total_len = 0
        for ch in self.chunks:
            total_len += len(ch.tokens)
            for term in ch.token_counts.keys():
                df[term] = df.get(term, 0) + 1
        self._df = df
        self._avg_dl = max(1.0, total_len / max(1, len(self.chunks)))

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        q_tokens = expand_query_tokens(query)
        if not q_tokens:
            return []

        norm_query = strip_accents(query.lower())
        n_docs = max(1, len(self.chunks))
        k1, b = 1.5, 0.75

        allowed_ids = (
            set(active_doc_ids)
            if active_doc_ids is not None
            else {d.doc_id for d in self.documents.values() if d.enabled}
        )

        # Detect explicit table / figure queries to boost exact heading match
        table_nums = re.findall(r"(?:table|bang)\s*(\d+)", norm_query)
        fig_nums = re.findall(r"(?:figure|fig|hinh)\s*(\d+)", norm_query)
        eq_nums = re.findall(r"(?:eq|equation|cong thuc|phuong trinh)\.?\s*\(?(\d+)\)?", norm_query)

        scored: List[Tuple[float, DocChunk]] = []
        q_unique = list(dict.fromkeys(q_tokens))

        for ch in self.chunks:
            if ch.doc_id not in allowed_ids:
                continue
            dl = max(1, len(ch.tokens))
            score = 0.0
            for term in q_unique:
                tf = ch.token_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 1)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))

            if score <= 0.0:
                continue

            sec_norm = strip_accents(ch.section.lower())
            txt_norm = strip_accents(ch.text.lower())

            # Strong heading/entity boost for Table N, Figure N, Equation N
            for tn in table_nums:
                if f"table {tn}" in sec_norm:
                    score *= 4.5
                elif f"table {tn}" in txt_norm:
                    score *= 1.3
            for fn in fig_nums:
                if f"figure {fn}" in sec_norm or f"fig. {fn}" in sec_norm:
                    score *= 4.0
                elif f"figure {fn}" in txt_norm:
                    score *= 1.3
            for en in eq_nums:
                if f"({en})" in ch.text or f"eq. {en}" in txt_norm or f"equation {en}" in txt_norm:
                    score *= 2.2

            # Prefer structured complete report when asking for Tables/Figures/Numbers
            if (table_nums or fig_nums) and ch.doc_id == "builtin_report":
                score *= 1.45
            # Prefer live AI Handoff Report when asking about training progress, RTX GPU, or checkpoints
            if any(kw in norm_query for kw in ("checkpoint", "tien do", "rtx", "huan luyen")) and ch.doc_id == "builtin_handoff":
                score *= 1.65

            # Prefer Vietnamese structured reports slightly when question is in Vietnamese
            is_vi_query = any(ord(c) > 127 for c in query) or any(w in norm_query for w in ("la gi", "so sanh", "ket qua", "bang", "huan luyen"))
            if is_vi_query and ch.doc_id in ("builtin_report", "builtin_mapping", "builtin_handoff"):
                score *= 1.25
            # Boost user-uploaded files when enabled so user's custom files are always surfaced
            if ch.doc_id.startswith("upload_"):
                score *= 1.20

            scored.append((score, ch))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]
        max_s = top[0][0] if top else 1.0

        results = []
        for rank, (sc, ch) in enumerate(top, 1):
            rel_pct = min(99, max(15, int(round(100.0 * sc / max(max_s, 1e-6)))))
            results.append({
                "index": rank,
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "doc_name": ch.doc_name,
                "section": ch.section,
                "score": round(sc, 3),
                "relevance_pct": rel_pct,
                "text": ch.text,
                "snippet": ch.text[:320].replace("\n", " ").strip() + ("..." if len(ch.text) > 320 else ""),
            })
        return results

    # -------------------------------------------------------------------------
    # Answer Synthesis: Mode 1 (CMS-RAG Hybrid) & Mode 2 (HOPE-CMS SmolLM2 GPU)
    # -------------------------------------------------------------------------
    def _ensure_hope_cms_loaded(self):
        if self._hope_cms_model is not None:
            return self._hope_cms_model
        import torch
        from nested_learning.hope.pretrained import PretrainedCMSLanguageModel

        self._hope_cms_device = "cuda" if torch.cuda.is_available() else "cpu"
        self._hope_cms_model = PretrainedCMSLanguageModel(
            model_name_or_path="HuggingFaceTB/SmolLM2-135M",
            num_levels=3,
            lowest_freq_chunk=64,
            base_lr=2e-3,
            cms_variant="independent",
            adapted_layers="top_half",
            device=self._hope_cms_device,
        )
        return self._hope_cms_model

    def _synthesize_cms_rag_answer(self, query: str, citations: List[Dict[str, Any]]) -> str:
        if not citations:
            return (
                "Không tìm thấy thông tin phù hợp trong các tài liệu đang bật.\n\n"
                "**Gợi ý:**\n"
                "- Kiểm tra xem bạn đã bật tài liệu liên quan ở cột **Kho Tài Liệu** bên trái chưa.\n"
                "- Hoặc tải thêm tài liệu `.pdf`, `.md`, `.txt` mới bằng nút **📎** ngay khung nhập liệu."
            )

        q_tokens = set(expand_query_tokens(query))
        primary = citations[0]
        parts: List[str] = []

        # If the top hit is a structured Markdown table or structured report section, present it cleanly!
        if "| :---" in primary["text"] or "| :-:" in primary["text"]:
            parts.append(f"Dựa trên tài liệu **{primary['doc_name']}** (*{primary['section']}*) `[1]`, dưới đây là nội dung & số liệu chính xác:\n")
            parts.append(primary["text"])
            if len(citations) > 1:
                parts.append("\n### Thông tin bổ sung từ các nguồn liên quan")
                for c in citations[1:3]:
                    key_lines = self._extract_best_sentences(c["text"], q_tokens, max_items=2)
                    if key_lines:
                        parts.append(f"- **{c['section']}** `[{c['index']}]`: " + " ".join(key_lines))
            return "\n\n".join(parts)

        # General structured answer grounded strictly in retrieved passages
        parts.append(f"Dựa trên phân tích các tài liệu đang hoạt động, dưới đây là câu trả lời tổng hợp cho câu hỏi của bạn:\n")

        # Lead summary from top 1-2 passages
        lead_sents = self._extract_best_sentences(primary["text"], q_tokens, max_items=3)
        if lead_sents:
            parts.append(f"### Tóm tắt chính `[{primary['index']}]`")
            parts.append(" ".join(lead_sents))

        # Detailed structured breakdown across top retrieved sources
        detail_bullets: List[str] = []
        for c in citations[:4]:
            sents = self._extract_best_sentences(c["text"], q_tokens, max_items=2)
            if not sents:
                continue
            excerpt = " ".join(sents)
            # Avoid duplicating exact lead text
            if c["index"] == 1 and excerpt == " ".join(lead_sents):
                continue
            detail_bullets.append(f"- **{c['section']}** (*{c['doc_name'].split(' (')[0]}*) `[{c['index']}]`: {excerpt}")

        if detail_bullets:
            parts.append("### Chi tiết trích xuất từ tài liệu")
            parts.append("\n".join(detail_bullets))

        parts.append(
            f"> *Ghi chú: Câu trả lời được tổng hợp hoàn toàn từ **{len(citations)} đoạn trích** trong kho tài liệu "
            f"(độ khớp cao nhất: **{primary['relevance_pct']}%**). Bấm vào các thẻ nguồn bên dưới để xem nguyên văn.*"
        )
        return "\n\n".join(parts)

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

    def _synthesize_hope_cms_gpu_answer(
        self,
        query: str,
        citations: List[Dict[str, Any]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Runs REAL online Continuum Memory System (CMS Eq. 71) adaptation on SmolLM2-135M (RTX 3050 GPU)
        over the retrieved passages, then generates a neural answer + grounded citations!
        """
        import torch

        if not citations:
            return self._synthesize_cms_rag_answer(query, citations), {}

        t0 = time.perf_counter()
        model = self._ensure_hope_cms_loaded()

        # Build compact retrieved context for online CMS adaptation
        ctx_text = "\n\n".join(f"[{c['index']}] {c['section']}:\n{c['text'][:650]}" for c in citations[:3])
        ctx_ids = model.tokenizer(ctx_text, return_tensors="pt", truncation=True, max_length=384).input_ids

        # Execute Section 7.3 & Equation (71) online multi-timescale CMS update!
        cms_stats = model.stream_context_online(
            ctx_ids,
            step_chunk_size=16,
            update_cms=True,
            reset_before=True,
            flush_remainder=True,
        )

        # Neural continuation using the CMS-adapted SmolLM2-135M backbone
        prompt = (
            f"Context:\n{ctx_text[:900]}\n\n"
            f"Question: {query}\n"
            f"Concise grounded answer:"
        )
        p_ids = model.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=420).input_ids.to(model.device_obj)

        gen_tokens: List[int] = []
        curr_ids = p_ids
        with torch.no_grad():
            for _ in range(72):
                logits, _, _ = model.forward(curr_ids)
                next_logits = logits[0, -1, :].float()
                # Mild repetition penalty to keep 135M output crisp
                for prev_t in set(gen_tokens[-16:]):
                    next_logits[prev_t] -= 1.2
                next_id = int(next_logits.argmax().item())
                if next_id == model.tokenizer.eos_token_id:
                    break
                gen_tokens.append(next_id)
                curr_ids = torch.cat([curr_ids, torch.tensor([[next_id]], device=model.device_obj)], dim=1)
                decoded_so_far = model.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                if "\nQuestion:" in decoded_so_far or "\n\n\n" in decoded_so_far:
                    break

        neural_text = model.tokenizer.decode(gen_tokens, skip_special_tokens=True).split("\nQuestion:")[0].strip()
        model.reset_memories()
        elapsed = round(time.perf_counter() - t0, 2)

        rag_summary = self._synthesize_cms_rag_answer(query, citations)
        combined = (
            f"### Phản hồi sinh trực tiếp từ `SmolLM2-135M + HOPE-CMS` (RTX 3050 Online Adaptation)\n"
            f"{neural_text or '*(Mô hình 135M đã hoàn tất thích nghi bộ nhớ CMS trên ngữ cảnh truy xuất.)*'}\n\n"
            f"---\n\n"
            f"### Tổng hợp đối chiếu nguyên văn từ tài liệu\n"
            f"{rag_summary}"
        )
        telemetry = {
            "engine": "SmolLM2-135M + 3-level HOPE-CMS",
            "device": self._hope_cms_device,
            "cms_tokens_adapted": cms_stats.get("tokens_processed", 0),
            "cms_stream_ppl": round(cms_stats.get("perplexity", 0.0), 3),
            "cms_updates_per_level": cms_stats.get("total_updates_per_level", []),
            "latency_sec": elapsed,
        }
        return combined, telemetry

    def answer_question(
        self,
        query: str,
        mode: str = "cms_rag",
        top_k: int = 5,
        active_doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        citations = self.retrieve(query=query, top_k=top_k, active_doc_ids=active_doc_ids)

        telemetry: Dict[str, Any] = {}
        if mode == "hope_smollm":
            answer, telemetry = self._synthesize_hope_cms_gpu_answer(query, citations)
        else:
            answer = self._synthesize_cms_rag_answer(query, citations)
            telemetry = {
                "engine": "HOPE CMS-RAG Hybrid (BM25 + Bilingual Synthesis)",
                "device": "CPU/RAM Instant",
                "retrieved_chunks": len(citations),
                "latency_sec": round(time.perf_counter() - t0, 3),
            }

        return {
            "answer": answer,
            "citations": citations,
            "telemetry": telemetry,
        }
