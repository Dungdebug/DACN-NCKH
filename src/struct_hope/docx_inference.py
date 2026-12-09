"""
Offline .docx Structural Parser & 2-Phase Memory-Grounded Inference Engine for Struct-HOPE / HOPE.
"""

from __future__ import annotations

import os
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
from src.struct_hope.tokenizer_bpe import StructBPETokenizer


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


class StructHopeDocEngine:
    """2-Phase Offline Document Memory Engine (Ingest -> Save .mem.pt -> Query/Summarize)."""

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
    def ingest_stream(
        self,
        structured_stream: str,
        save_memory_path: Optional[Path] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(structured_stream)
        if not ids:
            raise ValueError("Empty document token stream.")

        mem_states = self.model.init_memory_states(1, self.device)
        n_chunks = 0
        for start in range(0, len(ids), self.chunk_size):
            chunk = ids[start : start + self.chunk_size]
            x = torch.tensor([chunk], dtype=torch.long, device=self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                _, _, mem_states = self.model(x, targets=None, memory_states=mem_states)
            mem_states = detach_memory_states(mem_states)
            n_chunks += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        info = {
            "tokens_ingested": len(ids),
            "chunks_processed": n_chunks,
            "ingest_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round(len(ids) / max(1e-6, elapsed_ms / 1000.0), 1),
        }

        if save_memory_path is not None:
            save_path = Path(save_memory_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cpu_states = [
                {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                for st in mem_states
            ]
            tmp = save_path.with_suffix(save_path.suffix + ".tmp")
            torch.save({"memory_states": cpu_states, "ingest_info": info, "metadata": metadata or {}}, str(tmp))
            os.replace(str(tmp), str(save_path))
            info["memory_file"] = str(save_path)

        return mem_states, info

    def ingest_docx(
        self,
        docx_path: Path,
        save_memory_path: Optional[Path] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        parsed = parse_docx_to_structured_stream(docx_path)
        mem_states, info = self.ingest_stream(
            parsed["stream"],
            save_memory_path=save_memory_path,
            metadata={"title": parsed["title"], "stats": parsed["stats"], "headings": parsed["headings"]},
        )
        info["docx_stats"] = parsed["stats"]
        info["title"] = parsed["title"]
        return mem_states, info

    def load_memory_state(self, memory_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        payload = torch.load(str(memory_path), map_location=self.device, weights_only=False)
        states = [
            {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in payload["memory_states"]
        ]
        return states, payload.get("metadata", {})

    @torch.no_grad()
    def generate_from_memory(
        self,
        prompt: str,
        memory_states: List[Dict[str, Any]],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        work_states = [
            {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in memory_states
        ]
        prompt_ids = self.tokenizer.encode(prompt) or [self.tokenizer.eos_id]
        generated: List[int] = []
        stop_ids = {self.tokenizer.eos_id, self.tokenizer.doc_id, self.tokenizer.doc_end_id}
        max_ctx = self.model.cfg.max_seq_len
        ctx_ids = list(prompt_ids[-max_ctx:])

        for _ in range(max(1, max_new_tokens)):
            x = torch.tensor([ctx_ids[-max_ctx:]], dtype=torch.long, device=self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=torch.float16):
                logits, _, _ = self.model(x, targets=None, memory_states=work_states)
            next_logits = logits[0, -1, :].float()

            if temperature <= 1e-5:
                next_id = int(torch.argmax(next_logits).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                sorted_probs[cum - sorted_probs > top_p] = 0.0
                sorted_probs /= sorted_probs.sum().clamp(min=1e-8)
                next_id = int(sorted_idx[int(torch.multinomial(sorted_probs, 1).item())].item())

            if next_id in stop_ids:
                break
            generated.append(next_id)
            ctx_ids.append(next_id)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "answer": self.tokenizer.decode(generated, skip_special_tokens=True).strip(),
            "generated_tokens": len(generated),
            "latency_ms": round(elapsed_ms, 2),
            "tokens_per_sec": round(len(generated) / max(1e-6, elapsed_ms / 1000.0), 1),
        }

    def answer_question(self, question: str, memory_states: List[Dict[str, Any]], max_new_tokens: int = 96) -> Dict[str, Any]:
        return self.generate_from_memory(f"[Q] {question.strip()}\n[A] ", memory_states, max_new_tokens=max_new_tokens)

    def summarize_document(self, memory_states: List[Dict[str, Any]], max_new_tokens: int = 128) -> Dict[str, Any]:
        return self.generate_from_memory(
            "[Q] Summarize the main structure, sections, and key findings of this document.\n[A] ",
            memory_states,
            max_new_tokens=max_new_tokens,
        )
