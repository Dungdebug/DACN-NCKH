"""
Compact BPE Tokenizer (vocab_size = 8,192 / 16,384) with Document Structure Special Tokens
and uint16 Memmap Binary Dataset Packer for GTX 1650 Ti (4GB VRAM) from-scratch training.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

STRUCT_SPECIAL_TOKENS: Tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "[DOC]",
    "[/DOC]",
    "[H1]",
    "[H2]",
    "[PARA]",
    "[TABLE]",
    "[Q]",
    "[A]",
)


def markdown_to_structured_stream(title: str, raw_text: str) -> str:
    """Converts Markdown/text documents into a hierarchical [DOC]/[H1]/[H2]/[PARA]/[TABLE] stream."""
    lines = (raw_text or "").splitlines()
    out: List[str] = ["[DOC]"]
    if title:
        out.append(f"[H1] {title.strip()}")

    in_table = False
    para_buf: List[str] = []

    def _flush_para() -> None:
        if para_buf:
            text = " ".join(para_buf).strip()
            if text:
                out.append(f"[PARA] {text}")
            para_buf.clear()

    for ln in lines:
        s = ln.strip()
        if not s:
            _flush_para()
            in_table = False
            continue
        if s.startswith("### ") or s.startswith("## "):
            _flush_para()
            in_table = False
            heading = re.sub(r"^#{2,4}\s+", "", s).strip()
            if heading:
                out.append(f"[H2] {heading}")
        elif s.startswith("# "):
            _flush_para()
            in_table = False
            heading = s[2:].strip()
            if heading and heading.lower() != (title or "").strip().lower():
                out.append(f"[H1] {heading}")
        elif "|" in s and s.count("|") >= 2:
            _flush_para()
            if not in_table:
                out.append("[TABLE]")
                in_table = True
            out.append(s)
        else:
            in_table = False
            para_buf.append(s)

    _flush_para()
    out.append("[/DOC]")
    return "\n".join(out)


class StructBPETokenizer:
    """Lightweight HuggingFace `tokenizers` ByteLevel BPE wrapper with structural token IDs."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.special_ids: Dict[str, int] = {
            tok: int(tokenizer.token_to_id(tok))
            for tok in STRUCT_SPECIAL_TOKENS
            if tokenizer.token_to_id(tok) is not None
        }

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return self.special_ids["<PAD>"]

    @property
    def eos_id(self) -> int:
        return self.special_ids["<EOS>"]

    @property
    def doc_id(self) -> int:
        return self.special_ids["[DOC]"]

    @property
    def doc_end_id(self) -> int:
        return self.special_ids["[/DOC]"]

    @property
    def h1_id(self) -> int:
        return self.special_ids["[H1]"]

    @property
    def h2_id(self) -> int:
        return self.special_ids["[H2]"]

    @property
    def table_id(self) -> int:
        return self.special_ids["[TABLE]"]

    @property
    def q_id(self) -> int:
        return self.special_ids["[Q]"]

    @property
    def a_id(self) -> int:
        return self.special_ids["[A]"]

    def encode(self, text: str) -> List[int]:
        return list(self.tokenizer.encode(text).ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "StructBPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
    ) -> "StructBPETokenizer":
        tok = Tokenizer(models.BPE(unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(STRUCT_SPECIAL_TOKENS),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)


def measure_compression_ratio(
    tokenizer: StructBPETokenizer,
    sample_en: Optional[str] = None,
    sample_vi: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes BPE compression efficiency (tokens/word and chars/token) for EN and VI."""
    en_txt = sample_en or (
        "Structure-triggered continuum memory updates mid-scale parameters at section and table boundaries, "
        "preserving long-range document semantics while preventing cross-document interference during multi-hop question answering."
    )
    vi_txt = sample_vi or (
        "Bộ nhớ liên tục kích hoạt theo cấu trúc cập nhật tham số thang trung ngay tại ranh giới tiểu mục và bảng biểu, "
        "giúp bảo toàn ngữ nghĩa tài liệu dài và hạn chế nhiễu chéo khi hỏi đáp đa tài liệu."
    )

    def _stats(txt: str) -> Dict[str, Any]:
        words = [w for w in txt.split() if w.strip()]
        ids = tokenizer.encode(txt)
        n_tok = len(ids)
        n_word = max(1, len(words))
        return {
            "words": len(words),
            "tokens": n_tok,
            "tokens_per_word": round(n_tok / n_word, 3),
            "chars_per_token": round(len(txt) / max(1, n_tok), 3),
        }

    en_s = _stats(en_txt)
    vi_s = _stats(vi_txt)
    return {
        "vocab_size": tokenizer.vocab_size,
        "english": en_s,
        "vietnamese": vi_s,
        "vi_compression_warning": vi_s["tokens_per_word"] > 2.4,
    }


def pack_streams_to_memmap(
    tokenizer: StructBPETokenizer,
    streams: Iterable[str],
    output_bin_path: Path,
) -> Dict[str, int]:
    """Encodes structured text streams into a flat uint16 binary file for zero-RAM memmap reading."""
    if tokenizer.vocab_size > 65535:
        raise ValueError("vocab_size must be <= 65535 for uint16 memmap packing")
    output_bin_path = Path(output_bin_path)
    output_bin_path.parent.mkdir(parents=True, exist_ok=True)

    eos = tokenizer.eos_id
    chunks: List[np.ndarray] = []
    num_docs = 0
    total_tokens = 0

    for text in streams:
        ids = tokenizer.encode(text)
        if not ids:
            continue
        ids.append(eos)
        arr = np.asarray(ids, dtype=np.uint16)
        chunks.append(arr)
        num_docs += 1
        total_tokens += int(arr.size)

    flat = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.uint16)
    tmp_path = output_bin_path.with_suffix(output_bin_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(flat.tobytes())
    tmp_path.replace(output_bin_path)

    meta = {"num_docs": num_docs, "total_tokens": total_tokens, "dtype": "uint16"}
    meta_path = output_bin_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
