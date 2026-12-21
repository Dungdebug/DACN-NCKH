"""
Unified Zero-LLM Homegrown Multi-Task Heads built on frozen from-scratch `Struct-HOPE` + `embed_text_local`.

Provenance (100% Homegrown — ZERO External Pretrained AI Models):
  - Frozen Backbone: `checkpoints/struct_hope_sft/best.pt` (from-scratch 15.16M Struct-HOPE)
    fused with deterministic `webapp.vector_store.embed_text_local(dim=384)` -> 384-d vector.
  - Custom Trained Heads (PyTorch, this module):
      * Head 2 (`StructureClassifierHead`): 6-class document line structure classifier
        combining 384-d homegrown embedding + 12 deterministic layout/surface features -> [B, 6].
      * Head 3 (`SentenceRefusalHead`): bi-encoder interaction & refusal verification head
        over `[u, v, |u - v|, u * v, lex_4]` ([B, 1540]) -> `[relevance_logit, answerable_logit]`
        with validation-calibrated temperature scaling.
"""

from __future__ import annotations

import math
import os
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

EMBED_DIM: int = 384
LAYOUT_FEATURE_DIM: int = 12
PAIR_LEXICAL_FEATURE_DIM: int = 4

STRUCTURE_LABELS: List[str] = [
    "CHAPTER",
    "SECTION",
    "SUBSECTION",
    "BULLET_ITEM",
    "BODY",
    "TOC_FOOTNOTE",
]
STRUCTURE_LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(STRUCTURE_LABELS)}
STRUCTURE_ID_TO_LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(STRUCTURE_LABELS)}
NUM_STRUCTURE_LABELS: int = len(STRUCTURE_LABELS)

DEFAULT_PROVENANCE: Dict[str, Any] = {
    "backbone": "struct_hope_sft/best.pt (from-scratch 15.16M) + embed_text_local",
    "backbone_frozen": True,
    "external_pretrained_models": [],
    "zero_llm": True,
    "homegrown_100pct": True,
    "trained_heads": ["structure_classifier", "sentence_refusal_gate"],
}

# Pre-compiled surface regexes (Vietnamese & English academic/technical docs)
_CHAPTER_RE = re.compile(
    r"^(?:#\s+|(?:chuong|phan|chapter|part)\s+(?:\d+|[ivxlcdm]+)\b|[ivxlcdm]+\.\s*[a-z])",
    re.IGNORECASE,
)
_SECTION_NUM_RE = re.compile(
    r"^(?:##\s+|\d+\.\d+\.?(?:\s+|$)|\d+\.\s+[A-Za-z])",
)
_SUBSECTION_NUM_RE = re.compile(
    r"^(?:###+\s+|\d+\.\d+\.\d+\.?(?:\s+|$)|[a-z]\)\s+|\([a-z0-9]{1,2}\)\s+)",
    re.IGNORECASE,
)
_BULLET_RE = re.compile(
    r"^(?:[-*+•▪◦●‣–—]\s+|\[\d+\]\s+\S|\d+\)\s+)",
)
_TOC_LEADER_RE = re.compile(r"(?:\.{3,}|…{2,}|_{4,})")
_STUCK_PAGENO_RE = re.compile(r"[A-Za-zÀ-ỹ]\s*\t+\s*\d{1,3}$|[A-Za-zÀ-ỹ]\d{1,3}$")
_PURE_PAGENO_RE = re.compile(r"^(?:trang|page|p\.)?\s*\d{1,4}(?:\s*/\s*\d{1,4})?$", re.IGNORECASE)
_FOOTNOTE_CAPTION_RE = re.compile(
    r"^(?:\[\d+\]|\*\s+|†|‡|nguon\s*:|source\s*:|ghi\s*chu\s*:|note\s*:|hinh\s+\d|bang\s+\d|figure\s+\d|fig\.\s*\d|table\s+\d|muc\s+luc|danh\s+muc)",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?;:]$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_VI_EN_STOPWORDS = frozenset(
    {
        "la", "cua", "va", "cac", "co", "trong", "cho", "voi", "den", "tu", "ve",
        "duoc", "nhung", "mot", "nay", "khi", "theo", "nhu", "tai", "gi", "nao",
        "bao", "nhieu", "ai", "o", "dau", "sao", "hay", "hoac", "bi", "se", "da",
        "dang", "de", "boi", "tren", "duoi", "ra", "vao", "thi", "ma", "neu",
        "the", "a", "an", "of", "to", "in", "for", "on", "at", "by", "with",
        "from", "as", "is", "are", "was", "were", "be", "and", "or", "that",
        "this", "what", "which", "who", "how", "when", "where", "why", "do",
        "does", "did", "can", "could", "should", "would", "about", "into",
    }
)


def set_deterministic_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def normalize_vi_ascii(text: str) -> str:
    """Normalize Vietnamese/Unicode string to accent-stripped lowercase ASCII."""
    s = unicodedata.normalize("NFC", text or "")
    s = s.replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return s.lower().strip()


def _tokenize_vi(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_vi_ascii(text))


def extract_layout_features(
    line: str,
    *,
    font_size_ratio: float = 1.0,
    is_bold: bool = False,
    page_pos_ratio: float = 0.5,
) -> List[float]:
    """
    Extract 12 deterministic, bounded float32 layout + surface features for Head 2.

    Feature order (dim = 12):
      0. font_size_ratio     : relative line font size vs document median, clamped [0.3, 3.5]
      1. is_bold             : 1.0 if bold styling, else 0.0
      2. page_pos_ratio      : vertical position ratio on page, clamped [0.0, 1.0]
      3. log_char_len        : min(log1p(len(clean_line)) / 6.0, 1.5)
      4. word_count_norm     : min(word_count / 30.0, 1.5)
      5. upper_ratio         : uppercase fraction over alphabetic chars in [0.0, 1.0]
      6. starts_chapter_kw   : 1.0 if chapter / part / H1 cue
      7. starts_section_num  : 1.0 if 2-level section numbering or H2 cue
      8. starts_subsec_num   : 1.0 if 3+-level numbering / alpha-subitem or H3 cue
      9. starts_bullet_cue   : 1.0 if bullet/dash/list marker
     10. ends_sentence_punct : 1.0 if ends with sentence punctuation (. ! ? ;)
     11. toc_footnote_cue    : 1.0 if TOC dotted leader, stuck page no, caption, or footnote cue
    """
    raw = unicodedata.normalize("NFC", line or "").strip()
    norm = normalize_vi_ascii(raw)

    fsr = float(font_size_ratio) if math.isfinite(font_size_ratio) else 1.0
    fsr = max(0.3, min(3.5, fsr))
    bold_f = 1.0 if bool(is_bold) else 0.0
    ppr = float(page_pos_ratio) if math.isfinite(page_pos_ratio) else 0.5
    ppr = max(0.0, min(1.0, ppr))

    # Strip leading markdown hashes when measuring text length/case so MD & PDF align
    body_text = re.sub(r"^#{1,6}\s+", "", raw).strip()
    char_len = len(body_text)
    log_char_len = min(math.log1p(char_len) / 6.0, 1.5)

    words = body_text.split()
    word_count_norm = min(len(words) / 30.0, 1.5)

    alpha_chars = [ch for ch in body_text if ch.isalpha()]
    upper_ratio = (sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)) if alpha_chars else 0.0

    # Strip markdown bold/italic wrappers for structural prefix checks
    clean_prefix = re.sub(r"^[*_`]+", "", raw).strip()
    norm_prefix = normalize_vi_ascii(clean_prefix)

    is_toc_or_fn = (
        bool(_TOC_LEADER_RE.search(raw))
        or bool(_PURE_PAGENO_RE.match(norm_prefix))
        or bool(_FOOTNOTE_CAPTION_RE.match(norm_prefix))
        or (len(raw) <= 130 and bool(_STUCK_PAGENO_RE.search(raw)) and not raw.endswith("."))
    )

    starts_chapter = 1.0 if (bool(_CHAPTER_RE.match(norm_prefix)) and len(raw) <= 140) else 0.0
    starts_subsec = 1.0 if (bool(_SUBSECTION_NUM_RE.match(norm_prefix)) and len(raw) <= 140) else 0.0
    starts_section = (
        1.0
        if (starts_subsec == 0.0 and bool(_SECTION_NUM_RE.match(norm_prefix)) and len(raw) <= 140)
        else 0.0
    )
    starts_bullet = 1.0 if bool(_BULLET_RE.match(clean_prefix)) else 0.0

    # Sentence-ending punctuation (exclude trailing colon on short standalone headings)
    ends_punct = 1.0 if (bool(_SENTENCE_END_RE.search(body_text)) and not body_text.endswith(":")) else 0.0
    toc_fn_f = 1.0 if is_toc_or_fn else 0.0

    return [
        fsr,
        bold_f,
        ppr,
        float(log_char_len),
        float(word_count_norm),
        float(upper_ratio),
        starts_chapter,
        starts_section,
        starts_subsec,
        starts_bullet,
        ends_punct,
        toc_fn_f,
    ]


def extract_pair_lexical_features(query: str, text: str) -> List[float]:
    """
    Extract 4 fast normalized Vietnamese-aware lexical features for Head 3.

    Feature order (dim = 4):
      0. token_coverage   : fraction of unique query content tokens found in candidate text [0, 1]
      1. bigram_coverage  : fraction of query word bigrams found in candidate text [0, 1]
      2. exact_phrase_hit : 1.0 exact normalized phrase substring hit; 0.5 partial contiguous span; else 0.0
      3. length_ratio     : min(|q_tokens| / max(|t_tokens|, 1), 2.0) / 2.0 in [0, 1]
    """
    q_norm = normalize_vi_ascii(query)
    t_norm = normalize_vi_ascii(text)
    q_toks = _TOKEN_RE.findall(q_norm)
    t_toks = _TOKEN_RE.findall(t_norm)

    if not q_toks or not t_toks:
        return [0.0, 0.0, 0.0, 0.0]

    q_content = [tok for tok in q_toks if tok not in _VI_EN_STOPWORDS]
    if not q_content:
        q_content = q_toks

    t_set = set(t_toks)
    q_unique = set(q_content)
    token_cov = sum(1 for tok in q_unique if tok in t_set) / max(len(q_unique), 1)

    if len(q_toks) >= 2:
        q_bigrams = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}
        t_bigrams = {(t_toks[i], t_toks[i + 1]) for i in range(len(t_toks) - 1)}
        bigram_cov = len(q_bigrams & t_bigrams) / max(len(q_bigrams), 1)
    else:
        bigram_cov = 1.0 if q_toks[0] in t_set else 0.0

    q_joined = " ".join(q_toks)
    t_joined = " ".join(t_toks)
    q_content_joined = " ".join(q_content)

    if q_joined and q_joined in t_joined:
        exact_hit = 1.0
    elif len(q_content) >= 2 and q_content_joined in t_joined:
        exact_hit = 1.0
    else:
        # Check longest contiguous content-token run (len >= 2) present in t_joined
        best_run = 0
        if len(q_content) >= 2:
            for i in range(len(q_content) - 1):
                for j in range(i + 2, min(len(q_content), i + 6) + 1):
                    sub = " ".join(q_content[i:j])
                    if sub in t_joined:
                        best_run = max(best_run, j - i)
                    else:
                        break
        exact_hit = 0.5 if best_run >= 2 else 0.0

    len_ratio = min(len(q_toks) / max(len(t_toks), 1), 2.0) / 2.0
    return [float(token_cov), float(bigram_cov), float(exact_hit), float(len_ratio)]


class StructureClassifierHead(nn.Module):
    """
    Head 2: Document Line Structure Classifier.

    Input:
      - emb:          Tensor[B, 384] (frozen homegrown Struct-HOPE + local_hash embedding)
      - layout_feats: Tensor[B, 12]  (from `extract_layout_features`)
      (or pre-concatenated Tensor[B, 396])
    Architecture:
      [B, 396] -> Linear(396, 128) -> LayerNorm(128) -> GELU -> Dropout(0.15) -> Linear(128, 6)
    Output:
      - logits: Tensor[B, 6] corresponding to `STRUCTURE_LABELS`
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        layout_dim: int = LAYOUT_FEATURE_DIM,
        hidden_dim: int = 128,
        num_classes: int = NUM_STRUCTURE_LABELS,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.layout_dim = int(layout_dim)
        self.input_dim = self.embed_dim + self.layout_dim
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout)

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(
        self,
        emb: torch.Tensor,
        layout_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layout_feats is not None:
            if emb.ndim != 2 or emb.shape[1] != self.embed_dim:
                raise ValueError(f"Expected emb shape [B, {self.embed_dim}], got {tuple(emb.shape)}")
            if layout_feats.ndim != 2 or layout_feats.shape[1] != self.layout_dim:
                raise ValueError(
                    f"Expected layout_feats shape [B, {self.layout_dim}], got {tuple(layout_feats.shape)}"
                )
            if emb.shape[0] != layout_feats.shape[0]:
                raise ValueError(
                    f"Batch size mismatch: emb={emb.shape[0]} vs layout_feats={layout_feats.shape[0]}"
                )
            x = torch.cat([emb, layout_feats], dim=-1)  # [B, 396]
        else:
            if emb.ndim != 2 or emb.shape[1] != self.input_dim:
                raise ValueError(
                    f"Expected pre-concatenated input shape [B, {self.input_dim}], got {tuple(emb.shape)}"
                )
            x = emb  # [B, 396]
        return self.net(x)  # [B, 6]


class SentenceRefusalHead(nn.Module):
    """
    Head 3: Sentence Relevance & Refusal Verification Gate.

    Inputs:
      - u:         Tensor[B, 384] (homegrown query embedding)
      - v:         Tensor[B, 384] (homegrown candidate sentence/chunk embedding)
      - lex_feats: Tensor[B, 4]   (from `extract_pair_lexical_features`)
    Feature interaction:
      x = [u, v, |u - v|, u * v, lex_feats]  -> [B, 1540]
    Architecture:
      [B, 1540] -> Linear(1540, 256) -> LayerNorm(256) -> GELU -> Dropout(0.2)
                -> Linear(256, 64) -> GELU -> Linear(64, 2)
    Output:
      - logits: Tensor[B, 2] -> [:, 0] = relevance_logit, [:, 1] = answerable_logit
    Calibration:
      - Learnable scalar `temperature` parameter (clamped to [0.05, 10.0]) calibrated on Val.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        lex_dim: int = PAIR_LEXICAL_FEATURE_DIM,
        hidden_dim: int = 256,
        bottleneck_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.lex_dim = int(lex_dim)
        self.input_dim = self.embed_dim * 4 + self.lex_dim
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.dropout_p = float(dropout)

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, 2),
        )
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def build_interaction(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        lex_feats: torch.Tensor,
    ) -> torch.Tensor:
        if u.ndim != 2 or u.shape[1] != self.embed_dim:
            raise ValueError(f"Expected u shape [B, {self.embed_dim}], got {tuple(u.shape)}")
        if v.ndim != 2 or v.shape[1] != self.embed_dim:
            raise ValueError(f"Expected v shape [B, {self.embed_dim}], got {tuple(v.shape)}")
        if lex_feats.ndim != 2 or lex_feats.shape[1] != self.lex_dim:
            raise ValueError(f"Expected lex_feats shape [B, {self.lex_dim}], got {tuple(lex_feats.shape)}")
        if not (u.shape[0] == v.shape[0] == lex_feats.shape[0]):
            raise ValueError(
                f"Batch size mismatch: u={u.shape[0]}, v={v.shape[0]}, lex_feats={lex_feats.shape[0]}"
            )
        diff = torch.abs(u - v)  # [B, 384]
        prod = u * v  # [B, 384]
        return torch.cat([u, v, diff, prod, lex_feats], dim=-1)  # [B, 1540]

    def effective_temperature(self) -> torch.Tensor:
        return self.temperature.clamp(min=0.05, max=10.0)

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        lex_feats: torch.Tensor,
        *,
        apply_temperature: bool = False,
    ) -> torch.Tensor:
        x = self.build_interaction(u, v, lex_feats)  # [B, 1540]
        logits = self.net(x)  # [B, 2]
        if apply_temperature:
            logits = logits / self.effective_temperature()
        return logits

    def predict_proba(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        lex_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Return temperature-calibrated probabilities `[B, 2]` for `[relevance, answerable]`."""
        scaled_logits = self.forward(u, v, lex_feats, apply_temperature=True)
        return torch.sigmoid(scaled_logits)


class UnifiedZeroLLMHeads(nn.Module):
    """
    Container module packaging Head 2 (`StructureClassifierHead`) and Head 3 (`SentenceRefusalHead`)
    along with calibrated thresholds, label maps, config, and strict provenance metadata.
    """

    def __init__(
        self,
        *,
        embed_dim: int = EMBED_DIM,
        layout_dim: int = LAYOUT_FEATURE_DIM,
        lex_dim: int = PAIR_LEXICAL_FEATURE_DIM,
        structure_hidden_dim: int = 128,
        structure_dropout: float = 0.15,
        refusal_hidden_dim: int = 256,
        refusal_bottleneck_dim: int = 64,
        refusal_dropout: float = 0.2,
        relevance_threshold: float = 0.5,
        refusal_threshold: float = 0.5,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.config: Dict[str, Any] = {
            "embed_dim": int(embed_dim),
            "layout_dim": int(layout_dim),
            "lex_dim": int(lex_dim),
            "structure_hidden_dim": int(structure_hidden_dim),
            "structure_dropout": float(structure_dropout),
            "refusal_hidden_dim": int(refusal_hidden_dim),
            "refusal_bottleneck_dim": int(refusal_bottleneck_dim),
            "refusal_dropout": float(refusal_dropout),
        }
        self.structure_head = StructureClassifierHead(
            embed_dim=embed_dim,
            layout_dim=layout_dim,
            hidden_dim=structure_hidden_dim,
            num_classes=NUM_STRUCTURE_LABELS,
            dropout=structure_dropout,
        )
        self.sentence_refusal_head = SentenceRefusalHead(
            embed_dim=embed_dim,
            lex_dim=lex_dim,
            hidden_dim=refusal_hidden_dim,
            bottleneck_dim=refusal_bottleneck_dim,
            dropout=refusal_dropout,
        )
        self.relevance_threshold: float = float(relevance_threshold)
        self.refusal_threshold: float = float(refusal_threshold)
        self.structure_labels: List[str] = list(STRUCTURE_LABELS)
        self.label_to_id: Dict[str, int] = dict(STRUCTURE_LABEL_TO_ID)
        self.id_to_label: Dict[int, str] = dict(STRUCTURE_ID_TO_LABEL)
        self.provenance: Dict[str, Any] = dict(DEFAULT_PROVENANCE)
        if provenance:
            self.provenance.update(provenance)

    def classify_structure(
        self,
        emb: torch.Tensor,
        layout_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `[B, 6]` structure logits."""
        return self.structure_head(emb, layout_feats)

    def score_sentence_refusal(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        lex_feats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        """Predict `[B, 2]` calibrated `[relevance_prob, answerable_prob]`."""
        logits = self.sentence_refusal_head(u, v, lex_feats, apply_temperature=apply_temperature)
        return torch.sigmoid(logits)

    def save_checkpoint(
        self,
        path: Union[str, Path],
        *,
        metrics: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "format_version": 1,
            "config": dict(self.config),
            "thresholds": {
                "relevance_threshold": float(self.relevance_threshold),
                "refusal_threshold": float(self.refusal_threshold),
                "temperature": float(self.sentence_refusal_head.effective_temperature().item()),
            },
            "label_maps": {
                "structure_labels": list(self.structure_labels),
                "label_to_id": dict(self.label_to_id),
                "id_to_label": {str(k): v for k, v in self.id_to_label.items()},
            },
            "provenance": dict(self.provenance),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metrics": metrics or {},
        }
        if extra_meta:
            payload["extra_meta"] = extra_meta
        torch.save(payload, str(ckpt_path))
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Tuple["UnifiedZeroLLMHeads", Dict[str, Any]]:
        ckpt_path = Path(path)
        payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
        cfg = payload["config"]
        thresholds = payload.get("thresholds", {})
        model = cls(
            embed_dim=cfg["embed_dim"],
            layout_dim=cfg["layout_dim"],
            lex_dim=cfg["lex_dim"],
            structure_hidden_dim=cfg["structure_hidden_dim"],
            structure_dropout=cfg["structure_dropout"],
            refusal_hidden_dim=cfg["refusal_hidden_dim"],
            refusal_bottleneck_dim=cfg["refusal_bottleneck_dim"],
            refusal_dropout=cfg["refusal_dropout"],
            relevance_threshold=thresholds.get("relevance_threshold", 0.5),
            refusal_threshold=thresholds.get("refusal_threshold", 0.5),
            provenance=payload.get("provenance"),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(map_location)
        model.eval()
        meta = {
            "thresholds": thresholds,
            "label_maps": payload.get("label_maps", {}),
            "provenance": payload.get("provenance", {}),
            "metrics": payload.get("metrics", {}),
            "extra_meta": payload.get("extra_meta", {}),
        }
        return model, meta
