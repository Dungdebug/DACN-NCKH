"""
Offline Universal Document Parser (.docx/.pdf/.txt/.md), 2-Pass Test-Time Consolidation,
Per-Document Memory Bank + Macro Router, and Grounded Decoding for Struct-HOPE / HOPE.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.struct_hope.models import HopeConfig, HopeLanguageModel, build_model, detach_memory_states
from src.struct_hope.tokenizer_bpe import StructBPETokenizer, markdown_to_structured_stream

REFUSAL_VI = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
REFUSAL_EN = "Insufficient information in the provided document to answer this question."


def _iter_docx_blocks(doc: DocxDocument):
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def parse_docx_to_structured_stream(docx_path: Path, title_override: Optional[str] = None) -> Dict[str, Any]:
    docx_path = Path(docx_path)
    doc = Document(str(docx_path))
    title = (title_override or docx_path.stem).strip()

    lines: List[str] = ["[DOC]"]
    h1_count = h2_count = para_count = table_count = 0
    headings: List[str] = []
    has_explicit_h1 = False

    for blk in _iter_docx_blocks(doc):
        if isinstance(blk, Paragraph):
            txt = " ".join(blk.text.split()).strip()
            if not txt:
                continue
            style_name = (blk.style.name if blk.style else "").lower()
            if "heading 1" in style_name or style_name == "title":
                lines.append(f"[H1] {txt}")
                headings.append(txt)
                h1_count += 1
                has_explicit_h1 = True
            elif "heading" in style_name:
                lines.append(f"[H2] {txt}")
                headings.append(txt)
                h2_count += 1
            else:
                lines.append(f"[PARA] {txt}")
                para_count += 1
        elif isinstance(blk, Table):
            rows_md = []
            for row in blk.rows:
                cells = [" ".join(c.text.split()).strip() for c in row.cells]
                if any(cells):
                    rows_md.append("| " + " | ".join(cells) + " |")
            if rows_md:
                lines.append("[TABLE]")
                lines.extend(rows_md)
                table_count += 1

    if not has_explicit_h1 and title:
        lines.insert(1, f"[H1] {title}")
        h1_count += 1

    lines.append("[/DOC]")
    stream = "\n".join(lines)
    return {
        "title": title,
        "stream": stream,
        "stats": {
            "h1_count": h1_count,
            "h2_count": h2_count,
            "para_count": para_count,
            "table_count": table_count,
            "char_count": len(stream),
        },
        "headings": headings,
    }


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(str(pdf_path))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception:
        pass
    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            return "\n\n".join(page.get_text("text") for page in doc)
    except Exception:
        pass
    raise RuntimeError("PDF parsing requires `pypdf` or `pymupdf` (`fitz`) installed offline.")


def _count_stream_stats(stream: str) -> Tuple[Dict[str, int], List[str]]:
    h1_count = h2_count = para_count = table_count = 0
    headings: List[str] = []
    for ln in stream.splitlines():
        s = ln.strip()
        if s.startswith("[H1]"):
            h1_count += 1
            headings.append(s[4:].strip())
        elif s.startswith("[H2]"):
            h2_count += 1
            headings.append(s[4:].strip())
        elif s.startswith("[PARA]"):
            para_count += 1
        elif s.startswith("[TABLE]"):
            table_count += 1
    return (
        {
            "h1_count": h1_count,
            "h2_count": h2_count,
            "para_count": para_count,
            "table_count": table_count,
            "char_count": len(stream),
        },
        headings,
    )


def parse_pdf_to_structured_stream(pdf_path: Path, title_override: Optional[str] = None) -> Dict[str, Any]:
    pdf_path = Path(pdf_path)
    title = (title_override or pdf_path.stem).strip()
    raw = _extract_pdf_text(pdf_path)
    md_lines: List[str] = []
    heading_pat = re.compile(r"^(?:(?:chapter|section|phần|chương)\s+\d+|\d+(?:\.\d+){0,2}[\.\)]\s+\S|abstract$|introduction$|conclusion$|references$)", re.I)

    for ln in raw.splitlines():
        s = " ".join(ln.split()).strip()
        if not s:
            md_lines.append("")
            continue
        is_short_upper = 4 <= len(s) <= 85 and s.isupper() and any(ch.isalpha() for ch in s)
        if is_short_upper or (len(s) <= 95 and heading_pat.match(s)):
            md_lines.append(f"## {s}")
        else:
            md_lines.append(s)

    stream = markdown_to_structured_stream(title, "\n".join(md_lines))
    stats, headings = _count_stream_stats(stream)
    return {"title": title, "stream": stream, "stats": stats, "headings": headings}


def parse_text_to_structured_stream(file_path: Path, title_override: Optional[str] = None) -> Dict[str, Any]:
    file_path = Path(file_path)
    title = (title_override or file_path.stem).strip()
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    stream = markdown_to_structured_stream(title, raw)
    stats, headings = _count_stream_stats(stream)
    return {"title": title, "stream": stream, "stats": stats, "headings": headings}


def parse_document_to_structured_stream(file_path: Path, title_override: Optional[str] = None) -> Dict[str, Any]:
    """Universal offline structure parser for .docx, .pdf, .txt, and .md files."""
    p = Path(file_path)
    ext = p.suffix.lower()
    if ext == ".docx":
        return parse_docx_to_structured_stream(p, title_override=title_override)
    if ext == ".pdf":
        return parse_pdf_to_structured_stream(p, title_override=title_override)
    if ext in (".txt", ".md", ".markdown", ".csv", ".json"):
        return parse_text_to_structured_stream(p, title_override=title_override)
    raise ValueError(f"Unsupported document format '{ext}'. Supported: .docx, .pdf, .txt, .md")


def extract_macro_vector(memory_states: List[Dict[str, Any]]) -> torch.Tensor:
    """Extracts a unit-normalized FP32 representative vector from slow-timescale states (f_low / s_low)."""
    vecs: List[torch.Tensor] = []
    for st in memory_states:
        if "s_low" in st and isinstance(st["s_low"], torch.Tensor):
            vecs.append(st["s_low"].detach().float().reshape(-1))
        elif "M_slow" in st and isinstance(st["M_slow"], torch.Tensor):
            vecs.append(st["M_slow"].detach().float().mean(dim=-1).reshape(-1))
    if not vecs:
        return torch.zeros(1, dtype=torch.float32)
    stacked = torch.stack(vecs, dim=0).mean(dim=0)
    return F.normalize(stacked, p=2, dim=0, eps=1e-6).cpu()


def _apply_no_repeat_ngram_mask(logits: torch.Tensor, history: List[int], ngram_size: int) -> torch.Tensor:
    if ngram_size <= 1 or len(history) < ngram_size - 1:
        return logits
    prefix = tuple(history[-(ngram_size - 1) :])
    banned = set()
    for i in range(len(history) - ngram_size + 1):
        if tuple(history[i : i + ngram_size - 1]) == prefix:
            banned.add(history[i + ngram_size - 1])
    if banned:
        logits = logits.clone()
        for tid in banned:
            if 0 <= tid < logits.numel():
                logits[tid] = -float("inf")
    return logits


class StructHopeDocEngine:
    """2-Phase Offline Document Memory Engine with 2-Pass Consolidation & Grounded Decoding."""

    def __init__(
        self,
        model: HopeLanguageModel,
        tokenizer: StructBPETokenizer,
        device: Optional[torch.device] = None,
        chunk_size: int = 512,
    ) -> None:
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.chunk_size = int(chunk_size)
        self.use_amp = self.device.type == "cuda"

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        tokenizer_path: Path,
        device: Optional[torch.device] = None,
    ) -> "StructHopeDocEngine":
        dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tok = StructBPETokenizer.load(Path(tokenizer_path))
        ckpt = torch.load(str(checkpoint_path), map_location=dev, weights_only=False)
        cfg = HopeConfig(**ckpt["model_cfg"])
        model = build_model(ckpt.get("arch", "struct_hope"), cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model=model, tokenizer=tok, device=dev)

    @torch.no_grad()
    def _forward_chunks(
        self,
        ids: List[int],
        mem_states: List[Dict[str, Any]],
        eta_scale: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        n_chunks = 0
        for start in range(0, len(ids), self.chunk_size):
            chunk = ids[start : start + self.chunk_size]
            x = torch.tensor([chunk], dtype=torch.long, device=self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                _, _, mem_states = self.model(x, targets=None, memory_states=mem_states, eta_scale=eta_scale)
            mem_states = detach_memory_states(mem_states)
            n_chunks += 1
        return mem_states, n_chunks

    @torch.no_grad()
    def ingest_stream(
        self,
        structured_stream: str,
        save_memory_path: Optional[Path] = None,
        metadata: Optional[Dict[str, Any]] = None,
        consolidation_passes: int = 2,
        init_memory_states: Optional[List[Dict[str, Any]]] = None,
        first_pass_eta_scale: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(structured_stream)
        if not ids:
            raise ValueError("Empty document token stream.")

        mem_states = (
            [{k: (v.clone().to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()} for st in init_memory_states]
            if init_memory_states is not None
            else self.model.init_memory_states(1, self.device)
        )

        # Pass 1: standard ingestion
        mem_states, n_chunks = self._forward_chunks(ids, mem_states, eta_scale=first_pass_eta_scale)
        # Pass 2+: test-time consolidation with eta_scale = 0.5x
        passes_run = 1
        for _ in range(max(0, int(consolidation_passes) - 1)):
            mem_states, _ = self._forward_chunks(ids, mem_states, eta_scale=0.5)
            passes_run += 1

        macro_vec = extract_macro_vector(mem_states)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        info: Dict[str, Any] = {
            "tokens_ingested": len(ids),
            "chunks_processed": n_chunks,
            "consolidation_passes": passes_run,
            "ingest_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round((len(ids) * passes_run) / max(1e-6, elapsed_ms / 1000.0), 1),
        }

        if save_memory_path is not None:
            save_path = Path(save_memory_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cpu_states = [
                {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                for st in mem_states
            ]
            tmp = save_path.with_suffix(save_path.suffix + ".tmp")
            torch.save(
                {
                    "memory_states": cpu_states,
                    "macro_vec": macro_vec,
                    "structured_stream": structured_stream,
                    "ingest_info": info,
                    "metadata": metadata or {},
                },
                str(tmp),
            )
            os.replace(str(tmp), str(save_path))
            info["memory_file"] = str(save_path)
            info["memory_bytes"] = int(save_path.stat().st_size)

        return mem_states, info

    def ingest_document(
        self,
        file_path: Path,
        save_memory_path: Optional[Path] = None,
        consolidation_passes: int = 2,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        parsed = parse_document_to_structured_stream(file_path)
        mem_states, info = self.ingest_stream(
            parsed["stream"],
            save_memory_path=save_memory_path,
            metadata={"title": parsed["title"], "stats": parsed["stats"], "headings": parsed["headings"]},
            consolidation_passes=consolidation_passes,
        )
        info["docx_stats"] = parsed["stats"]
        info["stats"] = parsed["stats"]
        info["title"] = parsed["title"]
        info["stream"] = parsed["stream"]
        return mem_states, info

    def ingest_docx(
        self,
        docx_path: Path,
        save_memory_path: Optional[Path] = None,
        consolidation_passes: int = 2,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        return self.ingest_document(docx_path, save_memory_path=save_memory_path, consolidation_passes=consolidation_passes)

    def load_memory_state(self, memory_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        payload = torch.load(str(memory_path), map_location=self.device, weights_only=False)
        states = [
            {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in payload["memory_states"]
        ]
        meta = dict(payload.get("metadata", {}))
        if "macro_vec" in payload:
            meta["macro_vec"] = payload["macro_vec"]
        if "structured_stream" in payload:
            meta["structured_stream"] = payload["structured_stream"]
        return states, meta

    @torch.no_grad()
    def encode_query_macro_vec(self, query: str) -> torch.Tensor:
        # Prefix with [H1] to trigger low-timescale (s_low) state update in the exact same vector space as documents
        ids = self.tokenizer.encode(f"[H1] [Q] {query.strip()}")
        if not ids:
            return torch.zeros(self.model.cfg.d_model, dtype=torch.float32)
        mem_states = self.model.init_memory_states(1, self.device)
        mem_states, _ = self._forward_chunks(ids[: self.chunk_size], mem_states, eta_scale=1.0)
        return extract_macro_vector(mem_states)

    @torch.no_grad()
    def generate_from_memory(
        self,
        prompt: str,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.85,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        confidence_threshold: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        work_states = [
            {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in memory_states
        ]
        prompt_ids = self.tokenizer.encode(prompt) or [self.tokenizer.eos_id]
        generated: List[int] = []
        confidences: List[float] = []
        stop_ids = {self.tokenizer.eos_id, self.tokenizer.doc_id, self.tokenizer.doc_end_id}
        max_ctx = self.model.cfg.max_seq_len
        ctx_ids = list(prompt_ids[-max_ctx:])

        for _ in range(max(1, int(max_new_tokens))):
            x = torch.tensor([ctx_ids[-max_ctx:]], dtype=torch.long, device=self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                logits, _, _ = self.model(x, targets=None, memory_states=work_states, eta_scale=0.0)
            next_logits = logits[0, -1, :].float()

            # Repetition penalty over already generated tokens
            if repetition_penalty > 1.0 and generated:
                for tid in set(generated[-128:]):
                    if next_logits[tid] > 0:
                        next_logits[tid] = next_logits[tid] / repetition_penalty
                    else:
                        next_logits[tid] = next_logits[tid] * repetition_penalty

            # No-repeat n-gram blocking
            if no_repeat_ngram_size >= 2 and generated:
                next_logits = _apply_no_repeat_ngram_mask(next_logits, generated, no_repeat_ngram_size)

            raw_probs = F.softmax(next_logits, dim=-1)
            if temperature <= 1e-5:
                next_id = int(torch.argmax(next_logits).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cum - sorted_probs > top_p] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-8)
                next_id = int(sorted_idx[int(torch.multinomial(sorted_probs, 1).item())].item())

            if next_id in stop_ids:
                break

            confidences.append(float(raw_probs[next_id].item()))
            generated.append(next_id)
            ctx_ids.append(next_id)

            # Stop immediately on closing tag `[/A]`
            if len(generated) >= 3:
                tail_txt = self.tokenizer.decode(generated[-8:], skip_special_tokens=False)
                if "[/A]" in tail_txt:
                    break

        raw_answer = self.tokenizer.decode(generated, skip_special_tokens=True)
        if "[/A]" in raw_answer:
            raw_answer = raw_answer.split("[/A]", 1)[0]
        answer = raw_answer.strip()

        early_confs = confidences[: min(8, len(confidences))]
        avg_conf = (sum(early_confs) / len(early_confs)) if early_confs else 0.0
        refused = False
        if confidence_threshold > 0.0 and (not answer or avg_conf < confidence_threshold):
            is_vi = any(ord(ch) > 127 for ch in prompt)
            answer = REFUSAL_VI if is_vi else REFUSAL_EN
            refused = True

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "answer": answer,
            "generated_tokens": len(generated),
            "avg_confidence": round(avg_conf, 4),
            "refused": refused,
            "latency_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round(len(generated) / max(1e-6, elapsed_ms / 1000.0), 1),
        }

    def answer_question(
        self,
        question: str,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 256,
        confidence_threshold: float = 0.0,
    ) -> Dict[str, Any]:
        prompt = f"[TASK:QA]\n[Q] {question.strip()}\n[A]"
        return self.generate_from_memory(
            prompt,
            memory_states,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_p=0.85,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            confidence_threshold=confidence_threshold,
        )

    def summarize_document(
        self,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 256,
        confidence_threshold: float = 0.0,
    ) -> Dict[str, Any]:
        prompt = "[TASK:SUM]\n[A]"
        return self.generate_from_memory(
            prompt,
            memory_states,
            max_new_tokens=max_new_tokens,
            temperature=0.4,
            top_p=0.90,
            repetition_penalty=1.35,
            no_repeat_ngram_size=3,
            confidence_threshold=confidence_threshold,
        )


def split_stream_into_section_blocks(
    stream: str,
    tokenizer: StructBPETokenizer,
    max_block_tokens: int = 2500,
    target_block_tokens: int = 1800,
) -> List[Dict[str, Any]]:
    """
    Splits a structured stream along `[H1]` / `[H2]` boundaries into section-level blocks
    (~1,500-2,500 tokens each) when total length exceeds `max_block_tokens`.
    """
    total_toks = len(tokenizer.encode(stream))
    if total_toks <= max_block_tokens:
        return [{"section_index": 0, "section_title": "Full Document", "stream": stream, "tokens": total_toks}]

    raw_lines = [ln for ln in stream.splitlines() if ln.strip() not in ("[DOC]", "[/DOC]")]
    doc_h1 = ""
    raw_sections: List[Tuple[str, List[str]]] = []
    cur_title = "Introduction"
    cur_lines: List[str] = []

    for ln in raw_lines:
        s = ln.strip()
        if s.startswith("[H1]"):
            if cur_lines:
                raw_sections.append((cur_title, cur_lines))
                cur_lines = []
            cur_title = s[4:].strip() or cur_title
            if not doc_h1:
                doc_h1 = s
            cur_lines.append(s)
        elif s.startswith("[H2]"):
            if cur_lines:
                raw_sections.append((cur_title, cur_lines))
                cur_lines = []
            cur_title = s[4:].strip() or cur_title
            cur_lines.append(s)
        else:
            cur_lines.append(s)
    if cur_lines:
        raw_sections.append((cur_title, cur_lines))

    # Pack adjacent sections into blocks of ~target_block_tokens (capped at max_block_tokens)
    blocks: List[Dict[str, Any]] = []
    buf_lines: List[str] = []
    buf_titles: List[str] = []
    buf_toks = 0

    def _flush_block() -> None:
        nonlocal buf_lines, buf_titles, buf_toks
        if not buf_lines:
            return
        header = [doc_h1] if (doc_h1 and not buf_lines[0].startswith("[H1]")) else []
        blk_stream = "\n".join(["[DOC]", *header, *buf_lines, "[/DOC]"])
        blk_toks = len(tokenizer.encode(blk_stream))
        title_lbl = " / ".join(dict.fromkeys(t for t in buf_titles if t))[:120] or f"Section {len(blocks) + 1}"
        blocks.append({
            "section_index": len(blocks),
            "section_title": title_lbl,
            "stream": blk_stream,
            "tokens": blk_toks,
        })
        buf_lines, buf_titles, buf_toks = [], [], 0

    for sec_title, sec_lines in raw_sections:
        sec_text = "\n".join(sec_lines)
        sec_toks = len(tokenizer.encode(sec_text))
        if sec_toks > max_block_tokens:
            _flush_block()
            # Split oversized single section cleanly at line boundaries
            sub_lines: List[str] = []
            sub_toks = 0
            part = 1
            for ln in sec_lines:
                lt = len(tokenizer.encode(ln))
                if sub_lines and (sub_toks + lt > target_block_tokens):
                    buf_lines = sub_lines
                    buf_titles = [f"{sec_title} (Part {part})"]
                    _flush_block()
                    sub_lines = [f"[H2] {sec_title} (cont.)"]
                    sub_toks = len(tokenizer.encode(sub_lines[0]))
                    part += 1
                sub_lines.append(ln)
                sub_toks += lt
            if sub_lines:
                buf_lines = sub_lines
                buf_titles = [f"{sec_title} (Part {part})" if part > 1 else sec_title]
                _flush_block()
            continue

        if buf_lines and (buf_toks + sec_toks > max_block_tokens or buf_toks >= target_block_tokens):
            _flush_block()
        buf_lines.extend(sec_lines)
        buf_titles.append(sec_title)
        buf_toks += sec_toks

    _flush_block()
    return blocks


class DocumentMemoryBank:
    """
    Per-Document & Section-Level `.mem.pt` Bank + Pure `s_low` Cosine Similarity Macro Router.
    - Documents > 2,500 tokens are automatically partitioned along `[H1]`/`[H2]` boundaries
      into ~1,500-2,500 token section blocks, each consolidated with 2-Pass Consolidation.
    - Routing uses PURE Cosine Similarity on slow-timescale `s_low` vectors (zero BM25/keywords).
    - Top-1 (default): loads `.mem.pt` directly.
    - Top-2 (cross-section/cross-doc): loads Block 1 `.mem.pt` then runs sequential
      consolidation (`eta_scale = 0.5`) over Block 2's structured stream (never averages weights).
    """

    def __init__(self, bank_dir: Path, engine: StructHopeDocEngine) -> None:
        self.bank_dir = Path(bank_dir)
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.index_path = self.bank_dir / "bank_index.json"
        self.entries: Dict[str, Dict[str, Any]] = self._load_index()

    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        if not self.index_path.exists():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_index(self) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.entries, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.index_path))

    def add_document(
        self,
        file_path: Path,
        doc_id: Optional[str] = None,
        consolidation_passes: int = 2,
        max_block_tokens: int = 2500,
    ) -> Dict[str, Any]:
        p = Path(file_path)
        base_id = doc_id or hashlib.sha1(f"{p.name}:{p.stat().st_size}".encode("utf-8")).hexdigest()[:12]
        parsed = parse_document_to_structured_stream(p)
        blocks = split_stream_into_section_blocks(
            parsed["stream"],
            self.engine.tokenizer,
            max_block_tokens=max_block_tokens,
            target_block_tokens=min(1800, max_block_tokens),
        )

        # Remove stale section entries for same parent base_id
        for k in list(self.entries.keys()):
            if k == base_id or k.startswith(f"{base_id}__sec"):
                del self.entries[k]

        created_entries: List[Dict[str, Any]] = []
        total_mem_bytes = 0
        total_toks = 0

        for blk in blocks:
            sid = base_id if len(blocks) == 1 else f"{base_id}__sec{blk['section_index']:02d}"
            mem_path = self.bank_dir / f"{sid}.mem.pt"
            _, info = self.engine.ingest_stream(
                blk["stream"],
                save_memory_path=mem_path,
                metadata={
                    "parent_doc_id": base_id,
                    "title": parsed["title"],
                    "section_title": blk["section_title"],
                    "section_index": blk["section_index"],
                    "total_sections": len(blocks),
                    "stats": parsed["stats"],
                },
                consolidation_passes=consolidation_passes,
            )
            mbytes = info.get("memory_bytes", int(mem_path.stat().st_size))
            total_mem_bytes += mbytes
            total_toks += info["tokens_ingested"]
            entry = {
                "doc_id": sid,
                "parent_doc_id": base_id,
                "title": parsed["title"],
                "section_title": blk["section_title"],
                "section_index": blk["section_index"],
                "total_sections": len(blocks),
                "file_name": p.name if len(blocks) == 1 else f"{p.name} § {blk['section_title']}",
                "mem_path": str(mem_path),
                "memory_bytes": mbytes,
                "tokens_ingested": info["tokens_ingested"],
                "consolidation_passes": info["consolidation_passes"],
                "stats": parsed["stats"],
            }
            self.entries[sid] = entry
            created_entries.append(entry)

        self._save_index()
        return {
            "doc_id": base_id,
            "title": parsed["title"],
            "file_name": p.name,
            "mem_path": created_entries[0]["mem_path"],
            "memory_bytes": total_mem_bytes,
            "tokens_ingested": total_toks,
            "consolidation_passes": consolidation_passes,
            "section_blocks": len(blocks),
            "stats": parsed["stats"],
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        return [e for e in self.entries.values() if Path(e["mem_path"]).exists()]

    def route(self, query: str, top_k: int = 1, allowed_doc_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        candidates = self.list_documents()
        if allowed_doc_ids is not None:
            allowed_set = set(allowed_doc_ids)
            candidates = [
                c for c in candidates
                if c["doc_id"] in allowed_set or c.get("parent_doc_id") in allowed_set
            ]
        if not candidates:
            return []

        q_vec = self.engine.encode_query_macro_vec(query)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for entry in candidates:
            payload = torch.load(entry["mem_path"], map_location="cpu", weights_only=False)
            d_vec = payload.get("macro_vec")
            cos_sim = 0.0
            if isinstance(d_vec, torch.Tensor) and d_vec.numel() == q_vec.numel():
                cos_sim = float(F.cosine_similarity(q_vec.unsqueeze(0), d_vec.float().unsqueeze(0)).item())
            scored.append((cos_sim, {**entry, "cosine_similarity": round(cos_sim, 4)}))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[: max(1, min(2, int(top_k)))]]

    def route_and_load(
        self,
        query: str,
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        routed = self.route(query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
        if not routed:
            raise ValueError("DocumentMemoryBank is empty or no allowed documents matched.")

        # Top-1: load .mem.pt directly
        mem_states, _ = self.engine.load_memory_state(Path(routed[0]["mem_path"]))

        # Top-2: sequential consolidation (eta_scale = 0.5) over Doc 2 stream — NEVER average weights
        if len(routed) >= 2:
            payload2 = torch.load(routed[1]["mem_path"], map_location="cpu", weights_only=False)
            stream2 = str(payload2.get("structured_stream") or "").strip()
            if stream2:
                mem_states, _ = self.engine.ingest_stream(
                    stream2,
                    consolidation_passes=1,
                    init_memory_states=mem_states,
                    first_pass_eta_scale=0.5,
                )
        return mem_states, routed

    def query_bank(
        self,
        query: str,
        task: str = "QA",
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
        confidence_threshold: float = 0.0,
        min_cos_threshold: float = 0.05,
        max_new_tokens: int = 256,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Routes via pure `s_low` Cosine Similarity with OOD refusal gate (`best_cos < 0.05`) for QA."""
        task_u = (task or "QA").strip().upper()
        route_q = query.strip() if query.strip() else "Summarize main structure and key findings"
        routed = self.route(route_q, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
        if not routed:
            raise ValueError("DocumentMemoryBank is empty or no allowed documents matched.")

        best_cos = float(routed[0].get("cosine_similarity", 0.0))
        if task_u == "QA" and best_cos < float(min_cos_threshold):
            return (
                {
                    "answer": f"{REFUSAL_EN} (router_cos={best_cos:.4f} < {min_cos_threshold:.2f})",
                    "generated_tokens": 0,
                    "avg_confidence": 0.0,
                    "best_cos": round(best_cos, 4),
                    "refused": True,
                    "latency_ms": 0.0,
                    "tokens_per_sec": 0.0,
                },
                routed,
            )

        mem_states, routed = self.route_and_load(route_q, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
        if task_u == "SUM":
            out = self.engine.summarize_document(
                mem_states, max_new_tokens=max_new_tokens, confidence_threshold=confidence_threshold
            )
        else:
            out = self.engine.answer_question(
                query.strip(), mem_states, max_new_tokens=max_new_tokens, confidence_threshold=confidence_threshold
            )
        out["best_cos"] = round(best_cos, 4)
        return out, routed
