"""
v2.1 High-Speed Offline Document Engine for Struct-HOPE / HOPE (GTX 1650 Ti 4GB):
- Batched Ingestion (B = 16, torch.inference_mode + FP16 AMP) -> Single `.bank.pt` per doc + RAM cache
- Fine-Grained 512-token Section Blocks (64-token intra-section overlap)
- GPU Matrix Multi-Scale Router (`0.4 * cos(s_low) + 0.6 * cos(s_mid)`, < 1 ms matmul, 0% BM25/keywords)
- Out-of-Domain Guard (`best_score < 0.05` on QA -> instant refusal)
- Read-Only Fast GPU Decode (`eta_scale = 0.0`, single-stream, GPU tensor rep_penalty=1.30 & 3-gram block)
- Semantic-Routed Context Re-Injection (~384 local tokens) + `evidence_snippet` + Fast Hierarchical Summary
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from webapp.vector_store import embed_text_local

REFUSAL_VI = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
REFUSAL_EN = "Insufficient information in the provided document to answer this question."

_CONTENT_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into", "about",
    "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "does", "do", "did",
    "can", "could", "should", "would", "may", "might", "will", "shall", "have", "has", "had",
    "and", "or", "but", "if", "then", "than", "not", "no", "nor", "so", "such", "very",
    "paper", "document", "section", "figure", "table", "also", "more", "most", "using", "used",
    "la", "cua", "va", "trong", "cho", "voi", "nay", "kia", "cac", "nhung", "mot", "duoc",
    "tai", "lieu", "bai", "bao", "gi", "nao", "nhu", "the", "co", "khong", "ve", "tu",
})


_SUMMARY_INTENT_RE = re.compile(
    r"(?:tóm\s*tắt|tom\s*tat|summarize|summarise|summary|tổng\s*kết|tong\s*ket|"
    r"nội\s*dung\s*chính|noi\s*dung\s*chinh|nói\s*về\s*gì|noi\s*ve\s*gi)",
    re.I,
)


def _has_summary_intent(query: str) -> bool:
    return bool(_SUMMARY_INTENT_RE.search(query or ""))


def _match_mentioned_doc_ids(query: str, doc_cache: Dict[str, Dict[str, Any]]) -> List[str]:
    q_low = (query or "").lower()
    if not q_low:
        return []
    matched: List[str] = []
    for pid, payload in doc_cache.items():
        fname = str(payload.get("file_name") or "").strip().lower()
        title = str(payload.get("title") or "").strip().lower()
        stem = Path(fname).stem.lower() if fname else ""
        if (fname and fname in q_low) or (stem and len(stem) >= 4 and stem in q_low) or (title and len(title) >= 4 and title in q_low):
            matched.append(pid)
    return matched


def _embed_384d_content(text: str) -> torch.Tensor:
    """Stopword-filtered, repetition-capped 384-d CPU embedding (0 MB VRAM) via webapp.vector_store.embed_text_local."""
    cleaned = re.sub(r"\[/?(?:DOC|H1|H2|PARA|TABLE|TASK:[A-Z]*|Q|A)\]\s*", " ", text or "")
    tokens = re.findall(r"[A-Za-zÀ-ỹ0-9_+-]+", cleaned)
    counts: Dict[str, int] = {}
    filtered: List[str] = []
    for t in tokens:
        tl = t.lower()
        if len(tl) < 2 or tl in _CONTENT_STOPWORDS:
            continue
        c = counts.get(tl, 0) + 1
        if c <= 2:  # Cap repetition so boilerplate/repeated terms never drown out real concepts
            counts[tl] = c
            filtered.append(tl)
    payload = " ".join(filtered) if filtered else cleaned
    return torch.from_numpy(embed_text_local(payload, dim=384)).float()


def _split_clean_sentences(stream: str) -> List[str]:
    """Extracts clean prose sentences from a structured block stream (skipping tables & headings)."""
    para_lines: List[str] = []
    in_table = False
    for raw_ln in (stream or "").splitlines():
        s = raw_ln.strip()
        if not s or s in ("[DOC]", "[/DOC]"):
            continue
        if s.startswith("[TABLE]"):
            in_table = True
            continue
        if s.startswith("[H1]") or s.startswith("[H2]"):
            in_table = False
            continue
        if s.startswith("[PARA]"):
            in_table = False
            para_lines.append(s[6:].strip())
        elif not in_table:
            para_lines.append(s)

    text = re.sub(r"\s+", " ", " ".join(para_lines)).strip()
    if not text:
        return []
    raw_sents = re.split(r"(?<=[.!?])\s+", text)
    table_junk = set("✗✓✘✔|")
    clean: List[str] = []
    for sent in raw_sents:
        s = sent.strip()
        if len(s) < 30:
            continue
        if len(s) > 460:
            s = s[:460].rsplit(" ", 1)[0].rstrip(",;:- ") + "..."
        if any(ch in table_junk for ch in s):
            continue
        if _latin_alpha_ratio(s) < 0.60:
            continue
        if re.match(r"^(?:\[\d+\]|\(\d+\)|Table\s+\d+|Figure\s+\d+|Fig\.\s*\d+|Eq\.\s*\(?\d+|\d+\))", s, re.I):
            continue
        clean.append(s)
    if not clean and raw_sents:
        clean = [s.strip() for s in raw_sents if len(s.strip()) >= 25][:2]
    return clean


def _extract_top_evidence_sentences(query: str, stream: str, top_n: int = 2) -> Tuple[List[str], float]:
    """Selects top-N verbatim sentences from a routed block via 384-d CPU cosine similarity."""
    sents = _split_clean_sentences(stream)
    if not sents:
        fallback = _clean_evidence_text(stream, max_chars=480)
        return ([fallback], 0.5) if fallback else ([], 0.0)
    q_vec = _embed_384d_content(query)
    s_mat = torch.stack([_embed_384d_content(s) for s in sents], dim=0)
    sims = torch.mv(s_mat, q_vec)
    k = max(1, min(int(top_n), len(sents)))
    top_vals, top_idxs = torch.topk(sims, k=k)
    chosen_idxs = sorted(int(i) for i in top_idxs.tolist())
    return [sents[i] for i in chosen_idxs], round(float(top_vals[0].item()), 4)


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


_REFERENCE_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:references|bibliography|acknowledg(?:e)?ments?|tài liệu tham khảo)\s*$",
    re.I,
)
_DOI_ARXIV_ID_RE = re.compile(r"(?:10\.\d{4,}|arXiv:|https?://|www\.|S\d{6,}|\d{5,})", re.I)
_INLINE_CITE_END_RE = re.compile(
    r"(?:section|sec\.|fig\.|figure|table|eq\.|equation|appendix)\s*\d+(?:\.\d+)*\)\.?$",
    re.I,
)
_FORBIDDEN_HEADING_CHARS = set("✗✓✘✔×÷±≤≥≈≠∞∑∏∫√∂∇∈∉⊂⊃∪∩→←↔⇒⇔∀∃•▪◦|={};<>")


def _is_latin_letter(ch: str) -> bool:
    o = ord(ch)
    return (65 <= o <= 90) or (97 <= o <= 122) or (0x00C0 <= o <= 0x024F) or (0x1E00 <= o <= 0x1EFF)


def _is_math_or_symbol_unicode(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x0370 <= o <= 0x03FF)    # Greek (Θ, α, β...)
        or (0x2190 <= o <= 0x22FF) # Arrows & Mathematical Operators
        or (0x2700 <= o <= 0x27BF) # Dingbats (✗, ✓...)
        or (0x1D400 <= o <= 0x1D7FF)  # Mathematical Alphanumeric Symbols (𝚯, 𝑴, 𝑭...)
    )


def _latin_alpha_ratio(text: str) -> float:
    norm = unicodedata.normalize("NFC", text or "")
    non_ws = [ch for ch in norm if not ch.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for ch in non_ws if _is_latin_letter(ch)) / float(len(non_ws))


def _is_valid_pdf_heading(line: str) -> bool:
    """Strict filter rejecting math/table rows, DOIs, arXiv IDs, and inline citation fragments."""
    s = " ".join((line or "").split()).strip()
    if not (4 <= len(s) <= 120):
        return False
    if _REFERENCE_HEADING_RE.match(s):
        return True
    if any(ch in _FORBIDDEN_HEADING_CHARS or _is_math_or_symbol_unicode(ch) for ch in s):
        return False
    if _DOI_ARXIV_ID_RE.search(s):
        return False
    if s.endswith(".") or s.endswith(").") or _INLINE_CITE_END_RE.search(s):
        return False
    if s.count(")") > s.count("(") or s.count("(") > s.count(")"):
        return False
    # Reject table/metric rows with multiple decimals or excessive digits
    if len(re.findall(r"\d+\.\d+", s)) >= 2 or re.search(r"\d{4,}", s):
        return False
    if _latin_alpha_ratio(s) < 0.65:
        return False
    return True


def _is_reference_heading(title: str) -> bool:
    return bool(_REFERENCE_HEADING_RE.match(" ".join((title or "").split()).strip()))


def _prose_alpha_ratio(stream: str) -> float:
    cleaned = re.sub(r"\[/?(?:DOC|H1|H2|PARA|TABLE)\]\s*", " ", stream or "")
    return _latin_alpha_ratio(cleaned)


def parse_pdf_to_structured_stream(pdf_path: Path, title_override: Optional[str] = None) -> Dict[str, Any]:
    pdf_path = Path(pdf_path)
    title = (title_override or pdf_path.stem).strip()
    raw = _extract_pdf_text(pdf_path)
    md_lines: List[str] = []
    num_heading_pat = re.compile(r"^\d+(?:\.\d+){0,2}[\.\)]?\s+[A-Z][A-Za-z]")
    named_heading_pat = re.compile(
        r"^(?:(?:chapter|section|phần|chương)\s+\d+|abstract$|introduction$|related work$|background$|method(?:ology)?$|experiments?$|results?$|discussion$|conclusion(?:s)?$|references$|bibliography$|acknowledg(?:e)?ments?$)",
        re.I,
    )
    for ln in raw.splitlines():
        s = " ".join(ln.split()).strip()
        if not s:
            md_lines.append("")
            continue
        is_short_upper = 4 <= len(s) <= 85 and s.isupper() and any(_is_latin_letter(ch) for ch in s)
        if _is_valid_pdf_heading(s) and (
            _REFERENCE_HEADING_RE.match(s)
            or is_short_upper
            or (len(s) <= 95 and (num_heading_pat.match(s) or named_heading_pat.match(s)))
        ):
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


def extract_multiscale_vectors_batched(memory_states: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns unit-normalized `(low_vecs [B, D], mid_vecs [B, D])` FP32 tensors."""
    low_list: List[torch.Tensor] = []
    mid_list: List[torch.Tensor] = []
    for st in memory_states:
        if "s_low" in st and isinstance(st["s_low"], torch.Tensor):
            low_list.append(st["s_low"].detach().float())
        if "s_mid" in st and isinstance(st["s_mid"], torch.Tensor):
            mid_list.append(st["s_mid"].detach().float())
    if not low_list:
        z = torch.zeros((1, 1), dtype=torch.float32)
        return z, z
    low_m = F.normalize(torch.stack(low_list, dim=0).mean(dim=0), p=2, dim=-1, eps=1e-6).cpu()
    mid_m = F.normalize(torch.stack(mid_list, dim=0).mean(dim=0), p=2, dim=-1, eps=1e-6).cpu()
    return low_m, mid_m


def extract_multiscale_vectors(memory_states: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
    low_b, mid_b = extract_multiscale_vectors_batched(memory_states)
    return low_b[0], mid_b[0]


def extract_macro_vector(memory_states: List[Dict[str, Any]]) -> torch.Tensor:
    low_v, _ = extract_multiscale_vectors(memory_states)
    return low_v


def _apply_no_repeat_ngram_mask(logits: torch.Tensor, history: List[int], ngram_size: int) -> torch.Tensor:
    if ngram_size <= 1 or len(history) < ngram_size - 1:
        return logits
    prefix = tuple(history[-(ngram_size - 1) :])
    banned = [history[i + ngram_size - 1] for i in range(len(history) - ngram_size + 1) if tuple(history[i : i + ngram_size - 1]) == prefix]
    if banned:
        idx = torch.tensor(banned, dtype=torch.long, device=logits.device)
        logits = logits.clone()
        logits.index_fill_(0, idx, -float("inf"))
    return logits


def _clean_decoded_answer(raw_text: str, hit_max_tokens: bool = False) -> str:
    txt = raw_text or ""
    if "[/A]" in txt:
        txt = txt.split("[/A]", 1)[0]
    txt = re.sub(r"\[/?(?:A|Q|DOC|H1|H2|PARA|TABLE|TASK:[A-Z]*)?$", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""

    if hit_max_tokens or (len(txt) > 48 and txt[-1] not in ".!?"):
        last_punct = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"), txt.rfind(";"))
        if last_punct >= int(len(txt) * 0.40):
            txt = txt[: last_punct + 1].strip()
        elif hit_max_tokens and " " in txt:
            txt = txt.rsplit(" ", 1)[0].rstrip(",:- ") + "."

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
    deduped: List[str] = []
    for s in sents:
        if not deduped or s.lower() != deduped[-1].lower():
            deduped.append(s)
    return " ".join(deduped).strip()


def _clean_evidence_text(stream: str, max_chars: int = 900) -> str:
    cleaned = re.sub(r"\[/?(?:DOC|H1|H2|PARA|TABLE)\]\s*", "", stream or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_chars] + ("..." if len(cleaned) > max_chars else "")


class StructHopeDocEngine:
    """v2.1 High-Speed Offline Engine: Batched B=16 Ingestion, Read-Only eta=0.0 Fast GPU Decode & Context Re-Injection."""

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

    @torch.inference_mode()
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

    @torch.inference_mode()
    def ingest_blocks_batched(
        self,
        block_streams: List[str],
        batch_size: int = 16,
        consolidation_passes: int = 2,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[List[List[Dict[str, Any]]], torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Batched parallel ingestion (B = 16) with FP16 AMP + FP32 memory states and 2-Pass Consolidation.
        Returns `(per_block_cpu_states, low_vecs [N, D], mid_vecs [N, D], stats)`.
        """
        t0 = time.perf_counter()
        encoded = [self.tokenizer.encode(s)[: self.chunk_size] for s in block_streams]
        encoded = [ids if ids else [self.tokenizer.doc_id, self.tokenizer.doc_end_id] for ids in encoded]
        total_toks = sum(len(ids) for ids in encoded)

        all_states: List[List[Dict[str, Any]]] = []
        low_chunks: List[torch.Tensor] = []
        mid_chunks: List[torch.Tensor] = []
        n_total = len(encoded)
        pad_id = self.tokenizer.pad_id

        for start in range(0, n_total, max(1, int(batch_size))):
            batch_ids = encoded[start : start + int(batch_size)]
            B = len(batch_ids)
            max_len = min(self.chunk_size, max(len(ids) for ids in batch_ids))
            x = torch.full((B, max_len), pad_id, dtype=torch.long, device=self.device)
            for bi, ids in enumerate(batch_ids):
                x[bi, : len(ids)] = torch.tensor(ids[:max_len], dtype=torch.long, device=self.device)

            mem_states = self.model.init_memory_states(B, self.device)
            # Pass 1: eta_scale = 1.0
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                _, _, mem_states = self.model(x, targets=None, memory_states=mem_states, eta_scale=1.0)
            mem_states = detach_memory_states(mem_states)

            # Pass 2+: test-time consolidation with eta_scale = 0.5
            for _ in range(max(0, int(consolidation_passes) - 1)):
                with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                    _, _, mem_states = self.model(x, targets=None, memory_states=mem_states, eta_scale=0.5)
                mem_states = detach_memory_states(mem_states)

            low_b, mid_b = extract_multiscale_vectors_batched(mem_states)
            low_chunks.append(low_b)
            mid_chunks.append(mid_b)

            # Unpack per-block CPU FP32 states
            cpu_layers = [
                {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                for st in mem_states
            ]
            for bi in range(B):
                blk_st: List[Dict[str, Any]] = []
                for lyr in cpu_layers:
                    blk_st.append({
                        k: (v[bi : bi + 1].clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in lyr.items()
                    })
                all_states.append(blk_st)

            if progress_cb:
                progress_cb(min(n_total, start + B), n_total)

        low_mat = torch.cat(low_chunks, dim=0) if low_chunks else torch.zeros((0, self.model.cfg.d_model))
        mid_mat = torch.cat(mid_chunks, dim=0) if mid_chunks else torch.zeros((0, self.model.cfg.d_model))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (
            all_states,
            low_mat,
            mid_mat,
            {
                "tokens_ingested": total_toks,
                "blocks_processed": n_total,
                "consolidation_passes": int(consolidation_passes),
                "ingest_ms": round(elapsed_ms, 2),
                "tokens_per_sec": round((total_toks * max(1, int(consolidation_passes))) / max(1e-6, elapsed_ms / 1000.0), 1),
            },
        )

    @torch.inference_mode()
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
        mem_states, n_chunks = self._forward_chunks(ids, mem_states, eta_scale=first_pass_eta_scale)
        passes_run = 1
        for _ in range(max(0, int(consolidation_passes) - 1)):
            mem_states, _ = self._forward_chunks(ids, mem_states, eta_scale=0.5)
            passes_run += 1

        macro_vec, mid_vec = extract_multiscale_vectors(mem_states)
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
                    "mid_vec": mid_vec,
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
        for key in ("macro_vec", "mid_vec", "structured_stream"):
            if key in payload:
                meta[key] = payload[key]
        return states, meta

    @torch.inference_mode()
    def encode_query_multiscale_vecs(self, query: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prefixes `[H1] [H2]` so both `s_low` and `s_mid` activate in the exact same vector spaces as ingested blocks."""
        ids = self.tokenizer.encode(f"[H1] [H2] [Q] {query.strip()}")
        if not ids:
            z = torch.zeros(self.model.cfg.d_model, dtype=torch.float32)
            return z, z
        mem_states = self.model.init_memory_states(1, self.device)
        mem_states, _ = self._forward_chunks(ids[: self.chunk_size], mem_states, eta_scale=1.0)
        return extract_multiscale_vectors(mem_states)

    @torch.inference_mode()
    def encode_query_macro_vec(self, query: str) -> torch.Tensor:
        low_v, _ = self.encode_query_multiscale_vecs(query)
        return low_v

    @torch.inference_mode()
    def generate_from_memory(
        self,
        prompt: str,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 96,
        temperature: float = 0.15,
        top_p: float = 0.85,
        repetition_penalty: float = 1.30,
        no_repeat_ngram_size: int = 3,
        confidence_threshold: float = 0.0,
        ban_first_token_ids: Optional[List[int]] = None,
        num_beams: int = 1,
    ) -> Dict[str, Any]:
        """Fast single-stream GPU decoding with Read-Only `eta_scale = 0.0` (never mutates original `.bank.pt` states)."""
        t0 = time.perf_counter()
        work_states = [
            {k: (v.clone().to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in memory_states
        ]
        prompt_ids = self.tokenizer.encode(prompt) or [self.tokenizer.eos_id]
        max_ctx = self.model.cfg.max_seq_len
        ctx_ids = list(prompt_ids[-max_ctx:])

        # Step 1: One forward pass over prompt ([context] + [TASK] + [Q] + [A]) updating memory on the query
        x_prompt = torch.tensor([ctx_ids], dtype=torch.long, device=self.device)
        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
            logits, _, work_states = self.model(x_prompt, targets=None, memory_states=work_states, eta_scale=0.5)
        work_states = detach_memory_states(work_states)

        stop_ids = {self.tokenizer.eos_id, self.tokenizer.doc_id, self.tokenizer.doc_end_id}
        generated: List[int] = []
        confidences: List[float] = []
        seen_mask = torch.zeros(self.model.cfg.vocab_size, dtype=torch.bool, device=self.device)
        ban_first_t = (
            torch.tensor(ban_first_token_ids, dtype=torch.long, device=self.device)
            if ban_first_token_ids
            else None
        )
        hit_max = True

        for step_i in range(max(1, int(max_new_tokens))):
            if step_i > 0:
                x = torch.tensor([ctx_ids[-max_ctx:]], dtype=torch.long, device=self.device)
                # Read-only fast decode (eta_scale = 0.0): skips FP32 fast-weight/momentum updates
                with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                    logits, _, _ = self.model(x, targets=None, memory_states=work_states, eta_scale=0.0)

            next_logits = logits[0, -1, :].float()

            if step_i == 0 and ban_first_t is not None and ban_first_t.numel() > 0:
                next_logits = next_logits.clone()
                next_logits.index_fill_(0, ban_first_t, -float("inf"))

            # GPU-native repetition penalty
            if repetition_penalty > 1.0 and generated:
                pos_mask = seen_mask & (next_logits > 0)
                neg_mask = seen_mask & (next_logits <= 0)
                next_logits = torch.where(pos_mask, next_logits / repetition_penalty, next_logits)
                next_logits = torch.where(neg_mask, next_logits * repetition_penalty, next_logits)

            # GPU-native no-repeat 3-gram blocking
            if no_repeat_ngram_size >= 2 and len(generated) >= no_repeat_ngram_size - 1:
                next_logits = _apply_no_repeat_ngram_mask(next_logits, generated, no_repeat_ngram_size)

            raw_probs = F.softmax(next_logits, dim=-1)
            if temperature <= 1e-5:
                next_id_t = torch.argmax(next_logits)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs = torch.where((cum - sorted_probs) > top_p, torch.zeros_like(sorted_probs), sorted_probs)
                sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-8)
                next_id_t = sorted_idx[torch.multinomial(sorted_probs, 1).squeeze(0)]

            next_id = int(next_id_t.item())
            if next_id in stop_ids:
                hit_max = False
                break

            seen_mask[next_id] = True
            confidences.append(float(raw_probs[next_id].item()))
            generated.append(next_id)
            ctx_ids.append(next_id)

            if len(generated) >= 3 and "[/A]" in self.tokenizer.decode(generated[-8:], skip_special_tokens=False):
                hit_max = False
                break

        raw_answer = self.tokenizer.decode(generated, skip_special_tokens=True)
        answer = _clean_decoded_answer(raw_answer, hit_max_tokens=hit_max)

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

    @torch.inference_mode()
    def score_sentence_surprisal(
        self,
        sentences: List[str],
        memory_states: List[Dict[str, Any]],
        max_len: int = 96,
    ) -> List[float]:
        """Computes mean token NLL (Local Surprisal Score) per sentence in 1 batched read-only GPU pass."""
        if not sentences:
            return []
        pad_id = self.tokenizer.pad_id
        encoded = [self.tokenizer.encode(s)[:max_len] for s in sentences]
        valid_len = max((len(ids) for ids in encoded), default=0)
        if valid_len < 2:
            return [0.0 for _ in sentences]

        B = len(encoded)
        x = torch.full((B, valid_len), pad_id, dtype=torch.long, device=self.device)
        for i, ids in enumerate(encoded):
            if ids:
                x[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)

        # Broadcast single-block memory states across B sentences without mutating them (eta_scale = 0.0)
        batched_states: List[Dict[str, Any]] = []
        for st in memory_states:
            d: Dict[str, Any] = {}
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    vt = v.to(self.device)
                    if vt.shape[0] == 1 and B > 1:
                        vt = vt.expand(B, *vt.shape[1:]).contiguous()
                    d[k] = vt
                else:
                    d[k] = v
            batched_states.append(d)

        with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
            logits, _, _ = self.model(x[:, :-1], targets=None, memory_states=batched_states, eta_scale=0.0)

        targets = x[:, 1:].contiguous()
        loss_tok = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=pad_id,
            reduction="none",
        ).view(B, -1)
        mask = (targets != pad_id).float()
        mean_nll = (loss_tok * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        return [float(v) for v in mean_nll.detach().cpu().tolist()]

    def _build_reinjected_prompt(self, context_stream: Optional[str], task_tail: str, max_ctx_tokens: int = 384) -> str:
        if not context_stream:
            return task_tail
        ctx_ids = self.tokenizer.encode(context_stream)
        if len(ctx_ids) > max_ctx_tokens:
            ctx_ids = ctx_ids[:max_ctx_tokens]
        ctx_txt = self.tokenizer.decode(ctx_ids, skip_special_tokens=False).strip()
        if not ctx_txt.endswith("[/DOC]"):
            ctx_txt = f"{ctx_txt}\n[/DOC]"
        return f"{ctx_txt}\n{task_tail}"

    def answer_question(
        self,
        question: str,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 96,
        confidence_threshold: float = 0.0,
        context_stream: Optional[str] = None,
        num_beams: int = 1,
    ) -> Dict[str, Any]:
        task_tail = f"[TASK:QA]\n[Q] {question.strip()}\n[A]"
        prompt = self._build_reinjected_prompt(context_stream, task_tail, max_ctx_tokens=384)
        return self.generate_from_memory(
            prompt,
            memory_states,
            max_new_tokens=max_new_tokens,
            temperature=0.15,
            top_p=0.85,
            repetition_penalty=1.30,
            no_repeat_ngram_size=3,
            confidence_threshold=confidence_threshold,
            num_beams=1,
        )

    def summarize_document(
        self,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 64,
        confidence_threshold: float = 0.0,
        context_stream: Optional[str] = None,
        num_beams: int = 1,
    ) -> Dict[str, Any]:
        prompt = self._build_reinjected_prompt(context_stream, "[TASK:SUM]\n[A]", max_ctx_tokens=384)
        # Prevent [TASK:SUM] from collapsing onto the QA refusal opener when summarizing a valid block
        ban_ids: List[int] = []
        for phrase in (" Insufficient", "Insufficient", " Không", "Không"):
            pids = self.tokenizer.encode(phrase)
            if pids:
                ban_ids.append(pids[0])
        return self.generate_from_memory(
            prompt,
            memory_states,
            max_new_tokens=max_new_tokens,
            temperature=0.15,
            top_p=0.75,
            repetition_penalty=1.35,
            no_repeat_ngram_size=3,
            confidence_threshold=confidence_threshold,
            ban_first_token_ids=ban_ids,
            num_beams=1,
        )


def _tail_overlap_text(lines: List[str], tokenizer: StructBPETokenizer, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not lines:
        return ""
    body = " ".join(
        re.sub(r"^\[(?:H1|H2|PARA|TABLE)\]\s*", "", ln).strip()
        for ln in lines
        if not ln.startswith("[H1]") and not ln.startswith("[H2]")
    ).strip()
    if not body:
        return ""
    ids = tokenizer.encode(body)
    if not ids:
        return ""
    ov_txt = tokenizer.decode(ids[-overlap_tokens:], skip_special_tokens=True).strip()
    return f"[PARA] {ov_txt}" if ov_txt else ""


def split_stream_into_section_blocks(
    stream: str,
    tokenizer: StructBPETokenizer,
    max_block_tokens: int = 512,
    target_block_tokens: int = 480,
    overlap_tokens: int = 64,
) -> List[Dict[str, Any]]:
    """Splits a structured stream along `[H1]`/`[H2]`/`[PARA]` boundaries into 512-token blocks with 64-token overlap."""
    total_toks = len(tokenizer.encode(stream))
    if total_toks <= max_block_tokens:
        return [
            {
                "section_index": 0,
                "section_title": "Full Document",
                "stream": stream,
                "tokens": total_toks,
                "is_reference": False,
            }
        ]

    raw_lines = [ln.strip() for ln in stream.splitlines() if ln.strip() and ln.strip() not in ("[DOC]", "[/DOC]")]
    doc_h1 = ""
    raw_sections: List[Tuple[str, List[str], bool]] = []
    cur_title = "Overview"
    cur_lines: List[str] = []
    in_references = False
    cur_is_ref = False

    for s in raw_lines:
        if s.startswith("[H1]"):
            if cur_lines:
                raw_sections.append((cur_title, cur_lines, cur_is_ref))
                cur_lines = []
            cur_title = s[4:].strip() or cur_title
            if _is_reference_heading(cur_title):
                in_references = True
            cur_is_ref = in_references
            if not doc_h1:
                doc_h1 = s
            cur_lines.append(s)
        elif s.startswith("[H2]"):
            if cur_lines:
                raw_sections.append((cur_title, cur_lines, cur_is_ref))
                cur_lines = []
            cur_title = s[4:].strip() or cur_title
            if _is_reference_heading(cur_title):
                in_references = True
            cur_is_ref = in_references
            cur_lines.append(s)
        else:
            cur_lines.append(s)
    if cur_lines:
        raw_sections.append((cur_title, cur_lines, cur_is_ref))

    blocks: List[Dict[str, Any]] = []

    def _emit_block(title_lbl: str, blk_lines: List[str], is_ref: bool) -> None:
        if not blk_lines:
            return
        header = [doc_h1] if (doc_h1 and not blk_lines[0].startswith("[H1]")) else []
        blk_stream = "\n".join(["[DOC]", *header, *blk_lines, "[/DOC]"])
        blk_toks = len(tokenizer.encode(blk_stream))
        blocks.append({
            "section_index": len(blocks),
            "section_title": title_lbl[:120] or f"Section {len(blocks) + 1}",
            "stream": blk_stream,
            "tokens": blk_toks,
            "is_reference": bool(is_ref),
        })

    buf_lines: List[str] = []
    buf_titles: List[str] = []
    buf_toks = 0
    buf_is_ref = False

    def _flush_buf() -> None:
        nonlocal buf_lines, buf_titles, buf_toks, buf_is_ref
        if not buf_lines:
            return
        _emit_block(" / ".join(dict.fromkeys(t for t in buf_titles if t)), buf_lines, buf_is_ref)
        buf_lines, buf_titles, buf_toks, buf_is_ref = [], [], 0, False

    for sec_title, sec_lines, sec_is_ref in raw_sections:
        if buf_lines and buf_is_ref != sec_is_ref:
            _flush_buf()
        sec_toks = len(tokenizer.encode("\n".join(sec_lines)))
        if sec_toks > max_block_tokens:
            _flush_buf()
            sub_lines: List[str] = []
            sub_toks = 0
            part = 1
            for ln in sec_lines:
                lt = len(tokenizer.encode(ln))
                if lt > max_block_tokens - 32:
                    if sub_lines and any(not x.startswith("[H1]") and not x.startswith("[H2]") for x in sub_lines):
                        _emit_block(f"{sec_title} (Part {part})" if part > 1 else sec_title, sub_lines, sec_is_ref)
                        part += 1
                    sub_lines, sub_toks = [], 0
                    clean_ln = re.sub(r"^\[(?:PARA|TABLE)\]\s*", "", ln).strip()
                    p_ids = tokenizer.encode(clean_ln)
                    step = max(128, target_block_tokens - overlap_tokens)
                    for st_i in range(0, len(p_ids), step):
                        seg_txt = tokenizer.decode(p_ids[st_i : st_i + target_block_tokens], skip_special_tokens=True).strip()
                        if seg_txt:
                            lbl = f"{sec_title} (Part {part})" if part > 1 else sec_title
                            _emit_block(lbl, [f"[H2] {sec_title}", f"[PARA] {seg_txt}"], sec_is_ref)
                            part += 1
                    continue

                if sub_lines and (sub_toks + lt > target_block_tokens):
                    _emit_block(f"{sec_title} (Part {part})" if part > 1 else sec_title, sub_lines, sec_is_ref)
                    ov = _tail_overlap_text(sub_lines, tokenizer, overlap_tokens)
                    part += 1
                    sub_lines = [f"[H2] {sec_title}"] + ([ov] if ov else [])
                    sub_toks = len(tokenizer.encode("\n".join(sub_lines)))
                sub_lines.append(ln)
                sub_toks += lt
            if sub_lines:
                _emit_block(f"{sec_title} (Part {part})" if part > 1 else sec_title, sub_lines, sec_is_ref)
            continue

        if buf_lines and (buf_toks + sec_toks > max_block_tokens or buf_toks >= target_block_tokens):
            _flush_buf()
        if not buf_lines:
            buf_is_ref = sec_is_ref
        buf_lines.extend(sec_lines)
        buf_titles.append(sec_title)
        buf_toks += sec_toks

    _flush_buf()
    return blocks


class DocumentMemoryBank:
    """
    Persistent Single-File `.bank.pt` per Document + RAM Cache + GPU Matrix Multi-Scale Router (< 1 ms).
    - Batched ingestion (`B = 16`, 512 tokens/block, 64-token overlap).
    - GPU Matrix Router: `0.4 * (low_mat @ q_low) + 0.6 * (mid_mat @ q_mid)` (0% BM25/keywords).
    - Semantic-Routed Context Re-Injection (~384 local tokens) + `evidence_snippet`.
    - Fast Hierarchical Summary (4-5 representative sections, <= 64 tok/section).
    """

    def __init__(self, bank_dir: Path, engine: StructHopeDocEngine) -> None:
        self.bank_dir = Path(bank_dir)
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.index_path = self.bank_dir / "bank_index.json"

        # RAM cache: parent_doc_id -> full loaded `.bank.pt` dict
        self._doc_cache: Dict[str, Dict[str, Any]] = {}
        # Flattened block catalog aligned with GPU matrices `[N_blocks, D]` & CPU 384-d matrix `[N_blocks, 384]`
        self._block_refs: List[Dict[str, Any]] = []
        self._gpu_low_mat: Optional[torch.Tensor] = None
        self._gpu_mid_mat: Optional[torch.Tensor] = None
        self._gpu_low_mean: Optional[torch.Tensor] = None
        self._gpu_mid_mean: Optional[torch.Tensor] = None
        self._cpu_sem_mat: Optional[torch.Tensor] = None
        self._cpu_title_mat: Optional[torch.Tensor] = None
        self._use_mean_centering: bool = False
        self.entries: Dict[str, Dict[str, Any]] = {}

        self._load_all_persisted_banks()

    def _load_all_persisted_banks(self) -> None:
        self._doc_cache.clear()
        self.entries.clear()
        for bp in sorted(self.bank_dir.glob("*.bank.pt")):
            try:
                payload = torch.load(str(bp), map_location="cpu", weights_only=False)
                pid = str(payload.get("doc_id") or bp.stem.replace(".bank", ""))
                payload["bank_path"] = str(bp)
                payload["memory_bytes"] = int(bp.stat().st_size)
                self._doc_cache[pid] = payload
            except Exception:
                continue
        self._rebuild_gpu_index()

    def _rebuild_gpu_index(self) -> None:
        self._block_refs = []
        self.entries = {}
        low_list: List[torch.Tensor] = []
        mid_list: List[torch.Tensor] = []
        sem_list: List[torch.Tensor] = []
        title_list: List[torch.Tensor] = []

        for pid, payload in self._doc_cache.items():
            blocks = payload.get("blocks") or []
            low_vecs = payload.get("low_vecs")
            mid_vecs = payload.get("mid_vecs")
            sem_vecs = payload.get("sem_vecs")
            title_vecs = payload.get("title_vecs")
            n_blk = len(blocks)
            if n_blk == 0 or not isinstance(low_vecs, torch.Tensor):
                continue
            low_list.append(low_vecs.float())
            mid_list.append((mid_vecs if isinstance(mid_vecs, torch.Tensor) else low_vecs).float())
            if not isinstance(sem_vecs, torch.Tensor) or sem_vecs.shape[0] != n_blk:
                sem_vecs = torch.stack([_embed_384d_content(str(b.get("stream") or "")) for b in blocks], dim=0)
                payload["sem_vecs"] = sem_vecs
            if not isinstance(title_vecs, torch.Tensor) or title_vecs.shape[0] != n_blk:
                title_vecs = torch.stack([_embed_384d_content(str(b.get("section_title") or "")) for b in blocks], dim=0)
                payload["title_vecs"] = title_vecs
            sem_list.append(sem_vecs.float().cpu())
            title_list.append(title_vecs.float().cpu())

            for idx, blk in enumerate(blocks):
                sid = pid if n_blk == 1 else f"{pid}__sec{idx:02d}"
                ref = {
                    "doc_id": sid,
                    "parent_doc_id": pid,
                    "block_idx": idx,
                    "title": payload.get("title", pid),
                    "source_file_name": payload.get("file_name", pid),
                    "section_title": blk.get("section_title", "Full Document"),
                    "section_index": idx,
                    "total_sections": n_blk,
                    "file_name": payload.get("file_name", pid) if n_blk == 1 else f"{payload.get('file_name', pid)} § {blk.get('section_title', '')}",
                    "mem_path": payload.get("bank_path", ""),
                    "memory_bytes": int(payload.get("memory_bytes", 0)),
                    "tokens_ingested": int(blk.get("tokens", 0)),
                    "is_reference": bool(blk.get("is_reference", False)),
                    "consolidation_passes": int(payload.get("consolidation_passes", 2)),
                    "stats": payload.get("stats") or {},
                }
                self._block_refs.append(ref)
                self.entries[sid] = ref

        if low_list:
            self._cpu_sem_mat = F.normalize(torch.cat(sem_list, dim=0).cpu(), p=2, dim=-1, eps=1e-6)
            self._cpu_title_mat = F.normalize(torch.cat(title_list, dim=0).cpu(), p=2, dim=-1, eps=1e-6)
            low_raw = torch.cat(low_list, dim=0).to(self.engine.device)
            mid_raw = torch.cat(mid_list, dim=0).to(self.engine.device)
            non_ref_mask = torch.tensor(
                [not r.get("is_reference", False) for r in self._block_refs],
                dtype=torch.bool,
                device=self.engine.device,
            )
            n_valid = int(non_ref_mask.sum().item())
            if n_valid >= 3:
                self._gpu_low_mean = low_raw[non_ref_mask].mean(dim=0)
                self._gpu_mid_mean = mid_raw[non_ref_mask].mean(dim=0)
                self._gpu_low_mat = F.normalize(low_raw - self._gpu_low_mean, p=2, dim=-1, eps=1e-6)
                self._gpu_mid_mat = F.normalize(mid_raw - self._gpu_mid_mean, p=2, dim=-1, eps=1e-6)
                self._use_mean_centering = True
            else:
                self._gpu_low_mean = None
                self._gpu_mid_mean = None
                self._gpu_low_mat = F.normalize(low_raw, p=2, dim=-1, eps=1e-6)
                self._gpu_mid_mat = F.normalize(mid_raw, p=2, dim=-1, eps=1e-6)
                self._use_mean_centering = False
        else:
            self._cpu_sem_mat = None
            self._cpu_title_mat = None
            self._gpu_low_mat = None
            self._gpu_mid_mat = None
            self._gpu_low_mean = None
            self._gpu_mid_mean = None
            self._use_mean_centering = False

        self._save_index()

    def _save_index(self) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.list_grouped_documents(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.index_path))

    def add_document(
        self,
        file_path: Path,
        doc_id: Optional[str] = None,
        consolidation_passes: int = 2,
        max_block_tokens: int = 512,
        overlap_tokens: int = 64,
        batch_size: int = 16,
        progress_cb: Optional[Callable[[str, int, str], None]] = None,
    ) -> Dict[str, Any]:
        p = Path(file_path)
        base_id = doc_id or hashlib.sha1(f"{p.name}:{p.stat().st_size}".encode("utf-8")).hexdigest()[:12]

        if progress_cb:
            progress_cb("Parsing", 10, f"Đang phân tích cấu trúc {p.name}...")
        parsed = parse_document_to_structured_stream(p)

        if progress_cb:
            progress_cb("Chunking", 22, "Đang chia khối 512 tokens (gối đầu 64 tokens)...")
        blocks = split_stream_into_section_blocks(
            parsed["stream"],
            self.engine.tokenizer,
            max_block_tokens=max_block_tokens,
            target_block_tokens=min(480, max_block_tokens),
            overlap_tokens=overlap_tokens,
        )

        def _batch_cb(done: int, total: int) -> None:
            if progress_cb:
                pct = 25 + int((done / max(1, total)) * 70)
                progress_cb("2-Pass Batched Consolidation", pct, f"Nén batch B={batch_size}: {done}/{total} khối...")

        states_list, low_mat, mid_mat, ingest_stats = self.engine.ingest_blocks_batched(
            [b["stream"] for b in blocks],
            batch_size=batch_size,
            consolidation_passes=consolidation_passes,
            progress_cb=_batch_cb,
        )
        sem_mat = torch.stack([_embed_384d_content(b["stream"]) for b in blocks], dim=0)
        title_mat = torch.stack([_embed_384d_content(b["section_title"]) for b in blocks], dim=0)

        bank_path = self.bank_dir / f"{base_id}.bank.pt"
        payload = {
            "doc_id": base_id,
            "title": parsed["title"],
            "file_name": p.name,
            "bank_path": str(bank_path),
            "consolidation_passes": int(consolidation_passes),
            "tokens_ingested": int(ingest_stats["tokens_ingested"]),
            "ingest_ms": float(ingest_stats["ingest_ms"]),
            "ingest_tok_per_sec": float(ingest_stats["tokens_per_sec"]),
            "stats": parsed["stats"],
            "low_vecs": low_mat,
            "mid_vecs": mid_mat,
            "sem_vecs": sem_mat,
            "title_vecs": title_mat,
            "blocks": [
                {
                    "section_index": b["section_index"],
                    "section_title": b["section_title"],
                    "tokens": b["tokens"],
                    "is_reference": bool(b.get("is_reference", False)),
                    "stream": b["stream"],
                    "memory_states": states_list[i],
                }
                for i, b in enumerate(blocks)
            ],
        }
        tmp = bank_path.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        os.replace(str(tmp), str(bank_path))
        payload["memory_bytes"] = int(bank_path.stat().st_size)

        self._doc_cache[base_id] = payload
        self._rebuild_gpu_index()

        if progress_cb:
            progress_cb("Ready", 100, f"Hoàn tất {len(blocks)} khối trong {ingest_stats['ingest_ms']:.0f}ms ({ingest_stats['tokens_per_sec']:.0f} tok/s).")

        return {
            "doc_id": base_id,
            "parent_doc_id": base_id,
            "title": parsed["title"],
            "file_name": p.name,
            "mem_path": str(bank_path),
            "memory_bytes": payload["memory_bytes"],
            "tokens_ingested": payload["tokens_ingested"],
            "ingest_ms": payload["ingest_ms"],
            "ingest_tok_per_sec": payload["ingest_tok_per_sec"],
            "consolidation_passes": int(consolidation_passes),
            "section_blocks": len(blocks),
            "stats": parsed["stats"],
        }

    def delete_document(self, parent_doc_id: str) -> int:
        payload = self._doc_cache.pop(parent_doc_id, None)
        removed = 0
        if payload is not None:
            removed = len(payload.get("blocks") or [])
            bp = Path(payload.get("bank_path", ""))
            if bp.exists():
                try:
                    bp.unlink()
                except Exception:
                    pass
            self._rebuild_gpu_index()
        return removed

    def list_documents(self) -> List[Dict[str, Any]]:
        return list(self._block_refs)

    def list_grouped_documents(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for pid, p in self._doc_cache.items():
            out.append({
                "doc_id": pid,
                "title": p.get("title", pid),
                "file_name": p.get("file_name", pid),
                "section_blocks": len(p.get("blocks") or []),
                "memory_bytes": int(p.get("memory_bytes", 0)),
                "tokens_ingested": int(p.get("tokens_ingested", 0)),
                "ingest_ms": float(p.get("ingest_ms", 0.0)),
                "consolidation_passes": int(p.get("consolidation_passes", 2)),
                "stats": p.get("stats") or {},
            })
        return out

    def _get_block_data(self, ref: Dict[str, Any]) -> Dict[str, Any]:
        payload = self._doc_cache[ref["parent_doc_id"]]
        return payload["blocks"][int(ref["block_idx"])]

    def route(
        self,
        query: str,
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
        router_mode: str = "hybrid_384d",
    ) -> List[Dict[str, Any]]:
        routed, _ = self.route_with_timing(
            query,
            top_k=top_k,
            allowed_doc_ids=allowed_doc_ids,
            router_mode=router_mode,
        )
        return routed

    @torch.inference_mode()
    def route_with_timing(
        self,
        query: str,
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
        exclude_references: bool = True,
        router_mode: str = "hybrid_384d",
    ) -> Tuple[List[Dict[str, Any]], float]:
        if not self._block_refs or self._gpu_low_mat is None or self._gpu_mid_mat is None:
            return [], 0.0

        mode = (router_mode or "hybrid_384d").strip().lower()
        if mode == "hybrid_384d" and self._cpu_sem_mat is not None:
            t_mat0 = time.perf_counter()
            q_sem = _embed_384d_content(query)
            cos_body = torch.mv(self._cpu_sem_mat, q_sem)
            if self._cpu_title_mat is not None:
                cos_title = torch.mv(self._cpu_title_mat, q_sem)
                scores = 0.70 * cos_body + 0.30 * cos_title
            else:
                scores = cos_body
            dev_mask = torch.device("cpu")
            cos_low_t: Optional[torch.Tensor] = None
            cos_mid_t: Optional[torch.Tensor] = None
        else:
            mode = "pure_struct_hope"
            q_low, q_mid = self.engine.encode_query_multiscale_vecs(query)
            t_mat0 = time.perf_counter()
            q_low_g = q_low.to(self.engine.device)
            q_mid_g = q_mid.to(self.engine.device)
            if self._use_mean_centering and self._gpu_low_mean is not None and self._gpu_mid_mean is not None:
                q_low_g = F.normalize(q_low_g - self._gpu_low_mean, p=2, dim=-1, eps=1e-6)
                q_mid_g = F.normalize(q_mid_g - self._gpu_mid_mean, p=2, dim=-1, eps=1e-6)
            else:
                q_low_g = F.normalize(q_low_g, p=2, dim=-1, eps=1e-6)
                q_mid_g = F.normalize(q_mid_g, p=2, dim=-1, eps=1e-6)

            cos_low_t = torch.mv(self._gpu_low_mat, q_low_g)
            cos_mid_t = torch.mv(self._gpu_mid_mat, q_mid_g)
            scores = 0.4 * cos_low_t + 0.6 * cos_mid_t
            dev_mask = self.engine.device

        mask = torch.ones(len(self._block_refs), dtype=torch.bool, device=dev_mask)
        if allowed_doc_ids is not None:
            allowed_set = set(allowed_doc_ids)
            mask = mask & torch.tensor(
                [r["doc_id"] in allowed_set or r["parent_doc_id"] in allowed_set for r in self._block_refs],
                dtype=torch.bool,
                device=dev_mask,
            )
        if exclude_references:
            non_ref_mask = mask & torch.tensor(
                [not r.get("is_reference", False) for r in self._block_refs],
                dtype=torch.bool,
                device=dev_mask,
            )
            if bool(non_ref_mask.any().item()):
                mask = non_ref_mask

        if not bool(mask.any().item()):
            return [], 0.0

        valid_scores = scores[mask]
        n_valid = int(valid_scores.numel())
        median_score = float(valid_scores.median().item())
        std_score = float(valid_scores.std(unbiased=False).item()) if n_valid > 1 else 0.0
        masked_scores = torch.where(mask, scores, torch.full_like(scores, -1e9))

        k = max(1, min(2, int(top_k), n_valid))
        top_vals, top_idxs = torch.topk(masked_scores, k=k)
        route_ms = (time.perf_counter() - t_mat0) * 1000.0

        routed: List[Dict[str, Any]] = []
        for idx_t, sc_t in zip(top_idxs.tolist(), top_vals.tolist()):
            if sc_t <= -1e8:
                continue
            ref = self._block_refs[int(idx_t)]
            z_margin = (float(sc_t) - median_score) / max(std_score, 1e-4) if n_valid >= 3 else 0.0
            c_low = round(float(cos_low_t[int(idx_t)].item()), 4) if cos_low_t is not None else 0.0
            c_mid = round(float(cos_mid_t[int(idx_t)].item()), 4) if cos_mid_t is not None else 0.0
            routed.append({
                **ref,
                "router_mode": mode,
                "cos_low": c_low,
                "cos_mid": c_mid,
                "cos_sem": round(float(sc_t), 4) if mode == "hybrid_384d" else 0.0,
                "cosine_similarity": round(float(sc_t), 4),
                "median_score": round(median_score, 4),
                "std_score": round(std_score, 4),
                "z_margin": round(z_margin, 3),
                "n_candidates": n_valid,
            })
        return routed, round(route_ms, 3)

    def route_and_load(
        self,
        query: str,
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        routed = self.route(query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
        if not routed:
            raise ValueError("DocumentMemoryBank is empty or no allowed documents matched.")

        blk0 = self._get_block_data(routed[0])
        mem_states = [
            {k: (v.to(self.engine.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in blk0["memory_states"]
        ]
        if len(routed) >= 2:
            blk1 = self._get_block_data(routed[1])
            stream2 = str(blk1.get("stream") or "").strip()
            if stream2:
                mem_states, _ = self.engine.ingest_stream(
                    stream2,
                    consolidation_passes=1,
                    init_memory_states=mem_states,
                    first_pass_eta_scale=0.5,
                )
        return mem_states, routed

    def summarize_hierarchical(
        self,
        allowed_doc_ids: Optional[List[str]] = None,
        max_sections: int = 5,
        tokens_per_section: int = 64,
        num_beams: int = 1,
        router_mode: str = "hybrid_384d",
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Surprise-Guided Extractive Summary (0% hallucination): 384-d centrality + StructHOPE token NLL (LSS)."""
        t0 = time.perf_counter()
        refs = self.list_documents()
        if allowed_doc_ids is not None:
            allowed_set = set(allowed_doc_ids)
            refs = [r for r in refs if r["doc_id"] in allowed_set or r["parent_doc_id"] in allowed_set]
        if not refs:
            raise ValueError("DocumentMemoryBank is empty or no allowed documents matched.")

        body_refs = [r for r in refs if not r.get("is_reference", False)]
        if body_refs:
            refs = body_refs

        # Keep genuine prose blocks with >= 1 clean sentence and alpha ratio >= 0.70
        prose_refs: List[Dict[str, Any]] = []
        for r in refs:
            blk = self._get_block_data(r)
            stream = str(blk.get("stream") or "")
            if _prose_alpha_ratio(stream) >= 0.70 and len(_split_clean_sentences(stream)) >= 1:
                prose_refs.append(r)
        if prose_refs:
            refs = prose_refs

        # Distinct clean sections, skipping bare filename/cover block if real sections exist
        seen_titles = set()
        distinct_refs = []
        for r in refs:
            base_t = re.sub(r"\s*\(Part\s+\d+\)$", "", r.get("section_title", "")).strip()
            if base_t not in seen_titles:
                seen_titles.add(base_t)
                distinct_refs.append(r)
        non_cover = [r for r in distinct_refs if r.get("section_title", "").strip() != r.get("title", "").strip()]
        pool = non_cover if len(non_cover) >= 2 else (distinct_refs if len(distinct_refs) >= 2 else refs)

        if len(pool) <= max_sections:
            picked = pool[:max_sections]
        else:
            idxs = sorted({round(i * (len(pool) - 1) / max(1, max_sections - 1)) for i in range(max_sections)})
            picked = [pool[i] for i in idxs[:max_sections]]

        parts: List[str] = []
        evidence_snippets: List[Dict[str, str]] = []
        total_words = 0

        for ref in picked:
            blk = self._get_block_data(ref)
            stream = str(blk.get("stream") or "")
            sents = _split_clean_sentences(stream)[:16]
            sec_lbl = ref.get("section_title") or ref.get("file_name") or "Section"

            if not sents:
                fallback_txt = _clean_evidence_text(stream, max_chars=240)
                parts.append(f"### {sec_lbl}\n{fallback_txt}")
                total_words += len(fallback_txt.split())
            else:
                # 1. Semantic centrality (384-d CPU)
                s_mat = torch.stack([_embed_384d_content(s) for s in sents], dim=0)
                centroid = F.normalize(s_mat.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6).squeeze(0)
                centrality = torch.mv(s_mat, centroid).tolist()

                # 2. Local Surprisal Score (StructHOPE batched read-only NLL)
                nlls = self.engine.score_sentence_surprisal(sents, blk["memory_states"])
                nll_min = min(nlls) if nlls else 0.0
                nll_span = max(1e-4, (max(nlls) - nll_min)) if nlls else 1.0
                norm_lss = [(v - nll_min) / nll_span for v in nlls]

                # Combined score: 0.65 semantic centrality + 0.35 StructHOPE surprisal + mild lead prior
                scored = [
                    (0.65 * centrality[i] + 0.35 * norm_lss[i] + (0.04 if i < 2 else 0.0), i)
                    for i in range(len(sents))
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                keep_n = 2 if len(sents) >= 2 else 1
                chosen_idxs = sorted(idx for _, idx in scored[:keep_n])
                summary_txt = " ".join(sents[i] for i in chosen_idxs)
                parts.append(f"### {sec_lbl}\n{summary_txt}")
                total_words += len(summary_txt.split())

            evidence_snippets.append({
                "doc_name": ref.get("source_file_name") or ref.get("title", ""),
                "section_title": sec_lbl,
                "text": _clean_evidence_text(stream, max_chars=420),
            })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return (
            {
                "answer": "\n\n".join(parts),
                "generated_tokens": total_words,
                "avg_confidence": 1.0,
                "router_mode": (router_mode or "hybrid_384d").strip().lower(),
                "refused": False,
                "route_ms": 0.0,
                "hierarchical_sections": len(picked),
                "evidence_snippet": evidence_snippets[0] if evidence_snippets else None,
                "evidence_list": evidence_snippets,
                "latency_ms": round(elapsed_ms, 2),
                "tokens_per_sec": round(total_words / max(1e-6, elapsed_ms / 1000.0), 1),
            },
            picked,
        )

    def query_bank(
        self,
        query: str,
        task: str = "QA",
        top_k: int = 1,
        allowed_doc_ids: Optional[List[str]] = None,
        confidence_threshold: float = 0.0,
        min_cos_threshold: Optional[float] = None,
        max_new_tokens: int = 96,
        num_beams: int = 1,
        router_mode: str = "hybrid_384d",
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        mode = (router_mode or "hybrid_384d").strip().lower()
        task_u = (task or "QA").strip().upper()
        auto_routed_sum = False
        eff_allowed = allowed_doc_ids
        if eff_allowed is None and (query or "").strip():
            mentioned = _match_mentioned_doc_ids(query, self._doc_cache)
            if mentioned:
                eff_allowed = mentioned

        if task_u == "QA" and _has_summary_intent(query):
            task_u = "SUM"
            auto_routed_sum = True

        if task_u == "SUM":
            res_sum, picked_sum = self.summarize_hierarchical(
                allowed_doc_ids=eff_allowed,
                max_sections=5,
                tokens_per_section=64,
                router_mode=mode,
            )
            if auto_routed_sum:
                res_sum["auto_routed_task"] = "SUM"
            return res_sum, picked_sum

        route_q = query.strip()
        routed, route_ms = self.route_with_timing(
            route_q,
            top_k=top_k,
            allowed_doc_ids=eff_allowed,
            router_mode=mode,
        )
        if not routed:
            raise ValueError("DocumentMemoryBank is empty or no allowed documents matched.")

        active_mode = str(routed[0].get("router_mode", mode))
        eff_thresh = float(min_cos_threshold) if min_cos_threshold is not None else (0.22 if active_mode == "hybrid_384d" else 0.05)

        best_score = float(routed[0].get("cosine_similarity", 0.0))
        z_margin = float(routed[0].get("z_margin", 0.0))
        n_cand = int(routed[0].get("n_candidates", 1))
        blk0 = self._get_block_data(routed[0])
        evidence = {
            "doc_name": routed[0].get("source_file_name") or routed[0].get("title", ""),
            "section_title": routed[0].get("section_title", "Full Document"),
            "text": _clean_evidence_text(blk0.get("stream", ""), max_chars=900),
        }

        is_ood = best_score < eff_thresh or (
            active_mode == "pure_struct_hope"
            and self._use_mean_centering
            and n_cand >= 10
            and best_score < 0.20
            and z_margin < 2.2
        )
        if is_ood:
            return (
                {
                    "answer": f"{REFUSAL_EN} (score={best_score:.4f} < {eff_thresh:.2f}, mode={active_mode})",
                    "generated_tokens": 0,
                    "avg_confidence": 0.0,
                    "router_mode": active_mode,
                    "best_cos": round(best_score, 4),
                    "cos_low": routed[0].get("cos_low", 0.0),
                    "cos_mid": routed[0].get("cos_mid", 0.0),
                    "z_margin": round(z_margin, 3),
                    "route_ms": route_ms,
                    "evidence_snippet": None,
                    "key_evidence": [],
                    "refused": True,
                    "latency_ms": route_ms,
                    "tokens_per_sec": 0.0,
                },
                routed,
            )

        mem_states = [
            {k: (v.to(self.engine.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in blk0["memory_states"]
        ]
        if len(routed) >= 2:
            blk1 = self._get_block_data(routed[1])
            s2 = str(blk1.get("stream") or "").strip()
            if s2:
                mem_states, _ = self.engine.ingest_stream(s2, consolidation_passes=1, init_memory_states=mem_states, first_pass_eta_scale=0.5)

        # Semantic-Routed Context Re-Injection (~384 local tokens of the winning block)
        out = self.engine.answer_question(
            route_q,
            mem_states,
            max_new_tokens=max_new_tokens,
            confidence_threshold=confidence_threshold,
            context_stream=blk0.get("stream"),
        )
        model_raw_answer = str(out.get("answer") or "").strip()
        key_sents, sent_sim = _extract_top_evidence_sentences(route_q, str(blk0.get("stream") or ""), top_n=2)
        grounded_text = " ".join(key_sents).strip()

        if active_mode == "hybrid_384d" and grounded_text:
            looks_refusal = "insufficient information" in model_raw_answer.lower() or "không đủ thông tin" in model_raw_answer.lower()
            looks_degraded = len(model_raw_answer) < 28 or _latin_alpha_ratio(model_raw_answer) < 0.65
            if looks_refusal or looks_degraded:
                out["answer"] = grounded_text
                out["refused"] = False
            else:
                out["answer"] = f"{model_raw_answer}\n\n**Chứng cứ trực tiếp ({evidence['section_title']}):** {grounded_text}"

        out["model_raw_answer"] = model_raw_answer
        out["grounded_answer"] = grounded_text
        out["key_evidence"] = key_sents
        out["evidence_sent_cos"] = sent_sim
        out["router_mode"] = active_mode
        out["best_cos"] = round(best_score, 4)
        out["cos_low"] = routed[0].get("cos_low", 0.0)
        out["cos_mid"] = routed[0].get("cos_mid", 0.0)
        out["z_margin"] = round(z_margin, 3)
        out["route_ms"] = route_ms
        out["evidence_snippet"] = evidence
        return out, routed
