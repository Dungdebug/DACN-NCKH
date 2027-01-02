"""
Unified Zero-LLM Homegrown Multi-Task Heads (v3.0 — 5 Trained Heads) built on frozen from-scratch
`Struct-HOPE` + `embed_text_local`.

Provenance (100% Homegrown — ZERO External Pretrained AI Models):
  - Frozen Backbone: `checkpoints/struct_hope_sft/best.pt` (from-scratch 15.16M Struct-HOPE)
    fused with deterministic `webapp.vector_store.embed_text_local(dim=384)` -> 384-d vector
    plus per-token `[B, T, 384]` Struct-HOPE hidden states.
  - Custom Trained Heads (PyTorch, this module):
      * Head 1 v3 (`ContrastiveProjectionHead`): residual MLP (`LN -> 384 -> 768 -> GELU -> Drop -> 384`)
        projecting frozen 384-d vectors into a symmetric contrastive retrieval space `[B, 384]` (L2-norm).
      * Head 2 (`StructureClassifierHead`): 6-class document line structure classifier
        combining raw frozen 384-d embedding + 12 deterministic layout/surface features -> `[B, 6]`.
      * Head 3 v3 (`SentenceRefusalHead`): bi-encoder interaction & refusal verification head
        over Head-1 projected `[u, v, |u - v|, u * v, lex_4]` (`1540 -> 384 -> 96 -> 2`)
        with separate validation-calibrated temperatures `[T_rel, T_ans]`.
      * Head 4 v3 (`DocRouterHead`): coarse-to-fine SA-CMS Level-3 document router over
        `[u * d_max, |u - d_max|, u * d_mean, cos_max, cos_mean, doc_lex_6]` (`1160 -> 256 -> 64 -> 1`)
        with validation-calibrated temperature scaling.
      * Head 5 (`AnswerSpanHead`): extractive sub-span pointer over frozen Struct-HOPE token states
        `[B, T, 384]` conditioned on Head-1 query vector `[B, 384]` (`1536 -> 256 -> ResConv1d(k=3) -> 2`)
        producing pad-masked `(start_logits, end_logits)` with calibrated temperature.
"""

from __future__ import annotations

import hashlib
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
import torch.nn.functional as F

EMBED_DIM: int = 384
LAYOUT_FEATURE_DIM: int = 12
PAIR_LEXICAL_FEATURE_DIM: int = 4
DOC_ROUTER_LEX_DIM: int = 6
POLARITY_FEATURE_DIM: int = 12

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

POLARITY_LABELS: List[str] = ["NO", "YES", "NEUTRAL"]
POLARITY_LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(POLARITY_LABELS)}
POLARITY_ID_TO_LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(POLARITY_LABELS)}
NUM_POLARITY_LABELS: int = len(POLARITY_LABELS)

DEFAULT_PROVENANCE: Dict[str, Any] = {
    "backbone": "struct_hope_sft/best.pt (from-scratch 15.16M) + embed_text_local",
    "backbone_frozen": True,
    "external_pretrained_models": [],
    "zero_llm": True,
    "homegrown_100pct": True,
    "trained_heads": [
        "contrastive_projection",
        "structure_classifier",
        "sentence_refusal_gate",
        "doc_router",
        "answer_span_extractor",
        "polarity_yesno_entailment",
    ],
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


def extract_doc_router_features(
    query: str,
    chunks_texts: Sequence[str],
    chunks_headings: Sequence[str],
    bm25_score: float,
    top1_bm25: float,
) -> List[float]:
    """
    Extract 6 deterministic, bounded float32 document-level features for Head 4 (`DocRouterHead`).

    Feature order (dim = 6):
      0. max_chunk_kw_cov     : max over chunks of unique query content token coverage in [0, 1]
      1. union_top2_kw_cov    : query content token coverage of the union of top-2 chunks in [0, 1]
      2. max_bigram_cov       : max over chunks of query word bigram coverage in [0, 1]
      3. heading_exact_hit    : 1.0 if normalized heading/query phrase exact substring match;
                                0.5 if >=50% heading content tokens hit in query; else 0.0
      4. bm25_norm            : bm25_score / max(top1_bm25, 1e-6) clamped to [0, 1] (0.0 if top1_bm25 <= 0)
      5. bm25_margin_vs_top1  : tanh((bm25_score - top1_bm25) / 5.0) in [-1, 1] (0.0 when tied with top-1)
    """
    q_norm = normalize_vi_ascii(query)
    q_toks = _TOKEN_RE.findall(q_norm)
    q_content = [tok for tok in q_toks if tok not in _VI_EN_STOPWORDS]
    if not q_content:
        q_content = q_toks
    q_unique = set(q_content)
    q_bigrams = (
        {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)}
        if len(q_toks) >= 2
        else set()
    )
    q_joined = " ".join(q_toks)
    q_content_joined = " ".join(q_content)

    n_chunks = max(len(chunks_texts), len(chunks_headings))
    max_chunk_kw_cov = 0.0
    max_bigram_cov = 0.0
    chunk_hits: List[Tuple[float, set]] = []

    if q_unique and n_chunks > 0:
        for i in range(n_chunks):
            txt = chunks_texts[i] if i < len(chunks_texts) else ""
            hd = chunks_headings[i] if i < len(chunks_headings) else ""
            combined = f"{hd} {txt}".strip() if hd else txt
            c_toks = _TOKEN_RE.findall(normalize_vi_ascii(combined))
            if not c_toks:
                continue
            c_set = set(c_toks)
            matched = q_unique & c_set
            cov = len(matched) / max(len(q_unique), 1)
            if cov > max_chunk_kw_cov:
                max_chunk_kw_cov = cov
            chunk_hits.append((cov, matched))

            if q_bigrams:
                c_bigrams = {(c_toks[j], c_toks[j + 1]) for j in range(len(c_toks) - 1)}
                bg_cov = len(q_bigrams & c_bigrams) / max(len(q_bigrams), 1)
            elif q_toks:
                bg_cov = 1.0 if q_toks[0] in c_set else 0.0
            else:
                bg_cov = 0.0
            if bg_cov > max_bigram_cov:
                max_bigram_cov = bg_cov

    if chunk_hits and q_unique:
        chunk_hits.sort(key=lambda item: item[0], reverse=True)
        union_matched = set(chunk_hits[0][1])
        if len(chunk_hits) >= 2:
            union_matched |= chunk_hits[1][1]
        union_top2_kw_cov = len(union_matched) / max(len(q_unique), 1)
    else:
        union_top2_kw_cov = 0.0

    heading_exact_hit = 0.0
    if q_toks and chunks_headings:
        for hd in chunks_headings:
            h_norm = normalize_vi_ascii(hd)
            h_toks = _TOKEN_RE.findall(h_norm)
            if not h_toks:
                continue
            h_joined = " ".join(h_toks)
            if len(h_joined) >= 3 and (
                h_joined in q_joined
                or (len(q_joined) >= 4 and q_joined in h_joined)
                or (len(q_content_joined) >= 4 and q_content_joined in h_joined)
            ):
                heading_exact_hit = 1.0
                break
            h_content = [t for t in h_toks if t not in _VI_EN_STOPWORDS] or h_toks
            h_set = set(h_content)
            if len(h_set) >= 1 and q_unique:
                ov_h = len(h_set & q_unique) / len(h_set)
                ov_q = len(h_set & q_unique) / len(q_unique)
                if ov_h >= 0.5 or ov_q >= 0.5:
                    heading_exact_hit = max(heading_exact_hit, 0.5)

    s_bm25 = float(bm25_score) if (bm25_score is not None and math.isfinite(float(bm25_score))) else 0.0
    t1_bm25 = float(top1_bm25) if (top1_bm25 is not None and math.isfinite(float(top1_bm25))) else 0.0
    s_bm25 = max(0.0, s_bm25)
    t1_bm25 = max(0.0, t1_bm25)

    bm25_norm = min(1.0, s_bm25 / max(t1_bm25, 1e-6)) if t1_bm25 > 1e-6 else 0.0
    bm25_margin_vs_top1 = float(math.tanh((s_bm25 - t1_bm25) / 5.0)) if t1_bm25 > 1e-6 else 0.0

    return [
        float(max_chunk_kw_cov),
        float(union_top2_kw_cov),
        float(max_bigram_cov),
        float(heading_exact_hit),
        float(bm25_norm),
        float(bm25_margin_vs_top1),
    ]


_POL_COMPARE_RE = re.compile(
    r"\b(?:both|same|identical|cả\s+hai|ca\s+hai|cùng|cung|giống\s+nhau|giong\s+nhau|đều|deu)\b",
    re.IGNORECASE,
)
_POL_NEG_Q_RE = re.compile(
    r"\b(?:not|never|neither|without|cannot|can't|isn't|aren't|wasn't|weren't|didn't|doesn't|don't|"
    r"khong\s+phai|chua|cam|ngoai\s+tru|khac\s+nhau)\b",
    re.IGNORECASE,
)
_POL_NEG_CTX_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|without|cannot|can't|isn't|aren't|wasn't|weren't|didn't|"
    r"doesn't|don't|failed|unable|unlike|instead|however|although|whereas|different|differ|"
    r"khong|chua|cam|khong\s+duoc|khong\s+phai|khac\s+voi|trai\s+nguoc|ngoai\s+tru)\b",
    re.IGNORECASE,
)
_POL_EN_BOTH_PREFIX_RE = re.compile(
    r"^(?:are|were|do|did|does|is|was|have|has|can|could|would)\s+both\s+(.+?)\s+and\s+(.+?)\s+(.+)$",
    re.IGNORECASE,
)
_POL_EN_BOTH_ENT_RE = re.compile(
    r"^(?:are|were|do|did|does|is|was|have|has|can|could|would)\s+(?:both\s+)?(.+?)\s+and\s+(.+?)\s+"
    r"(?:both|all|of\s+the\s+same|in\s+the\s+same|from\s+the\s+same|the\s+same|located|born|based|"
    r"founded|created|written|directed|released|published|members|part|types|kinds|forms|genres|nationalit)",
    re.IGNORECASE,
)
_POL_VI_BOTH_ENT_RE = re.compile(
    r"^(?:liệu\s+|có\s+phải\s+|cả\s+hai\s+)?(.+?)\s+và\s+(.+?)\s+(?:có\s+|đều\s+|cùng\s+)",
    re.IGNORECASE,
)
_POL_STOP_PRED = _VI_EN_STOPWORDS | frozenset(
    {
        "both", "same", "all", "type", "kind", "form", "based", "located", "born",
        "yes", "no", "true", "false", "phai", "khong", "dung", "sai", "cung", "deu",
        "ca", "hai", "lieu", "co", "giong", "nhau", "tai", "lieu", "quy", "dinh",
    }
)
_POL_NATIONALITIES = frozenset(
    {
        "american", "british", "english", "scottish", "welsh", "irish", "french", "german",
        "italian", "spanish", "russian", "chinese", "japanese", "korean", "indian", "canadian",
        "australian", "mexican", "brazilian", "dutch", "swedish", "norwegian", "danish", "polish",
        "greek", "turkish", "vietnamese", "thai", "indonesian", "filipino", "austrian", "swiss",
        "belgian", "portuguese", "argentine", "chilean", "colombian", "cuban", "egyptian", "iranian",
        "israeli", "pakistani", "ukrainian", "czech", "hungarian", "romanian", "finnish", "nz",
        "united", "states", "kingdom", "england", "scotland", "france", "germany", "italy", "spain",
        "russia", "china", "japan", "korea", "india", "canada", "australia", "vietnam", "usa", "uk",
    }
)
_POL_ENTITY_ROLES = frozenset(
    {
        "singer", "singers", "musician", "musicians", "actor", "actors", "actress", "actresses",
        "writer", "writers", "author", "authors", "novelist", "poet", "poets", "director", "directors",
        "politician", "politicians", "statesman", "president", "minister", "footballer", "player",
        "players", "athlete", "painter", "artist", "scientist", "physicist", "chemist", "mathematician",
        "magazine", "magazines", "newspaper", "newspapers", "film", "films", "movie", "movies",
        "band", "bands", "album", "song", "novel", "book", "company", "companies", "university",
        "city", "town", "village", "river", "mountain", "species", "genus", "plant", "plants",
        "animal", "bird", "fish", "insect", "mammal", "rock", "pop", "jazz", "classical", "hip",
        "comedy", "drama", "horror", "thriller", "documentary", "animation", "fantasy", "sci",
    }
)


def _split_polarity_entities(query: str) -> Tuple[List[str], str]:
    """
    Extract comparison entities `(ent_a, ent_b)` and predicate text from Yes/No queries.
    Purely general EN/VI linguistic parsing with zero dataset-specific rules.
    """
    q = (query or "").strip().rstrip("?.! ").strip()
    m_en = _POL_EN_BOTH_ENT_RE.search(q)
    if m_en:
        ent_a = m_en.group(1).strip(" ,\"'")
        ent_b = m_en.group(2).strip(" ,\"'")
        pred_start = m_en.end(2)
        pred = q[pred_start:].strip()
        if len(ent_a) >= 2 and len(ent_b) >= 2:
            return [ent_a, ent_b], pred

    # Handle "Are both <Entity A> and <Entity B> <predicate>?" (e.g., "Are both X and Y genera?")
    m_both_pre = _POL_EN_BOTH_PREFIX_RE.match(q)
    if m_both_pre:
        ent_a = m_both_pre.group(1).strip(" ,\"'")
        rest_b_and_pred = f"{m_both_pre.group(2)} {m_both_pre.group(3)}".strip()
        # Split entity B (capitalized proper noun phrase) from trailing lowercase predicate
        toks_r = rest_b_and_pred.split()
        split_i = 1
        while split_i < len(toks_r):
            w = toks_r[split_i]
            if w[0].isupper() or (w.lower() in ("of", "the", "de", "la", "van", "von", "st.") and split_i + 1 < len(toks_r) and toks_r[split_i + 1][0].isupper()):
                split_i += 1
            else:
                break
        ent_b = " ".join(toks_r[:split_i]).strip(" ,\"'")
        pred = " ".join(toks_r[split_i:]).strip()
        if len(ent_a) >= 2 and len(ent_b) >= 2 and pred:
            return [ent_a, ent_b], pred

    m_vi = _POL_VI_BOTH_ENT_RE.search(q)
    if m_vi:
        ent_a = m_vi.group(1).strip(" ,\"'")
        ent_b = m_vi.group(2).strip(" ,\"'")
        pred = q[m_vi.end(2):].strip()
        if len(ent_a) >= 2 and len(ent_b) >= 2:
            return [ent_a, ent_b], pred

    if _POL_COMPARE_RE.search(q):
        m_and = re.search(r"\s+(?:and|và)\s+", q, flags=re.IGNORECASE)
        if m_and:
            left = re.sub(
                r"^(?:are|were|do|did|does|is|was|have|has|both|có\s+phải|cả\s+hai)\s+",
                "",
                q[: m_and.start()].strip(),
                flags=re.IGNORECASE,
            ).strip()
            right_raw = q[m_and.end():].strip()
            m_cue = _POL_COMPARE_RE.search(right_raw)
            if m_cue and m_cue.start() >= 2:
                ent_b = right_raw[: m_cue.start()].strip(" ,\"'")
                pred = right_raw[m_cue.start():].strip()
                if len(left) >= 2 and len(ent_b) >= 2:
                    return [left, ent_b], pred

    return [], q


def _entity_local_window(
    evidence: str,
    entity: str,
    *,
    other_entity: str = "",
    window_chars: int = 380,
) -> str:
    """
    Return the local sentence/section window belonging to `entity` inside `evidence`,
    stopping before or excluding sentences dominated by `other_entity` so Entity A and
    Entity B attributes never bleed into each other.
    """
    ev_norm = normalize_vi_ascii(evidence)
    ent_toks = [t for t in _tokenize_vi(entity) if t not in _VI_EN_STOPWORDS and len(t) >= 2]
    if not ent_toks:
        return ""
    ent_set = set(ent_toks)
    other_toks = [t for t in _tokenize_vi(other_entity) if t not in _VI_EN_STOPWORDS and len(t) >= 2]
    other_set = set(other_toks) - ent_set

    segs = [s.strip() for s in re.split(r"(?:\n+|(?<=[.!?])\s+)", ev_norm) if s.strip()]
    if not segs:
        return ""

    ent_phrase = " ".join(ent_toks)
    other_phrase = " ".join(other_toks) if other_toks else ""
    # Distinctive tokens unique to `entity` (so "Elko Regional Airport" does NOT false-match "Pensacola International Airport")
    distinct_ent = ent_set - set(other_toks)
    distinct_other = set(other_toks) - ent_set

    matched_segs: List[Tuple[float, int, str]] = []
    for idx_s, seg in enumerate(segs):
        s_toks = set(_tokenize_vi(seg))
        if ent_phrase in seg:
            cov = 1.0
        else:
            raw_cov = len(ent_set & s_toks) / max(len(ent_set), 1)
            # Require at least 1 distinctive token when both entities share generic nouns (e.g., "airport", "university")
            if distinct_ent and not (distinct_ent & s_toks):
                continue
            cov = raw_cov
        if cov < 0.50:
            continue
        other_cov = (
            1.0
            if (other_phrase and other_phrase in seg)
            else (len(distinct_other & s_toks) / max(len(distinct_other), 1) if distinct_other else 0.0)
        )
        # Prefer sentences specifically about `entity` rather than `other_entity`
        if other_cov >= 0.75 and cov < other_cov:
            continue
        matched_segs.append((cov - 0.35 * other_cov, idx_s, seg))

    if not matched_segs:
        return ""

    matched_segs.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    _, best_idx, best_seg = matched_segs[0]
    chosen = [best_seg]
    # Include immediate continuation sentence only if it does NOT switch to `other_entity`
    if best_idx + 1 < len(segs):
        nxt = segs[best_idx + 1]
        nxt_toks = set(_tokenize_vi(nxt))
        nxt_other = (
            1.0
            if (other_phrase and other_phrase in nxt)
            else (len(other_set & nxt_toks) / max(len(other_set), 1) if other_set else 0.0)
        )
        if nxt_other < 0.50:
            chosen.append(nxt)
    return " ".join(chosen)[: window_chars + 120]


def _token_match_soft(pred_tok: str, ctx_toks: Set[str]) -> bool:
    """Match exact token or singular/plural stem (e.g., singers <-> singer, writers <-> writer)."""
    if pred_tok in ctx_toks:
        return True
    if len(pred_tok) >= 4:
        if pred_tok.endswith("ies") and (pred_tok[:-3] + "y") in ctx_toks:
            return True
        if pred_tok.endswith("es") and pred_tok[:-2] in ctx_toks:
            return True
        if pred_tok.endswith("s") and pred_tok[:-1] in ctx_toks:
            return True
        if (pred_tok + "s") in ctx_toks or (pred_tok + "es") in ctx_toks:
            return True
    return False


def extract_polarity_features(
    query: str,
    evidence: str,
    cosine_sim: float = 0.0,
) -> List[float]:
    """
    Extract 12 deterministic, language-general polarity/entailment features for Head 6 (`PolarityHead`).
    Covers both single-entity factual verification (VI/EN) and 2-entity comparison Yes/No queries.
    """
    q_norm = normalize_vi_ascii(query)
    ev_norm = normalize_vi_ascii(evidence)
    q_toks = _tokenize_vi(query)
    ev_toks = _tokenize_vi(evidence)
    ev_set = set(ev_toks)

    is_compare_both = 1.0 if _POL_COMPARE_RE.search(query or "") else 0.0
    has_neg_q = 1.0 if _POL_NEG_Q_RE.search(q_norm) else 0.0
    has_neg_ctx = 1.0 if _POL_NEG_CTX_RE.search(ev_norm) else 0.0

    entities, pred_text = _split_polarity_entities(query)
    ent_all_toks: Set[str] = set()
    for ent in entities:
        ent_all_toks.update(_tokenize_vi(ent))

    pred_toks = [
        t for t in _tokenize_vi(pred_text)
        if t not in _POL_STOP_PRED and t not in ent_all_toks and len(t) >= 2
    ]
    if not pred_toks:
        pred_toks = [
            t for t in q_toks
            if t not in _POL_STOP_PRED and t not in ent_all_toks and len(t) >= 2
        ]
    pred_set = set(pred_toks)

    pred_hits = sum(1 for t in pred_set if _token_match_soft(t, ev_set))
    pred_cov = float(pred_hits) / float(max(len(pred_set), 1)) if pred_set else 0.0

    neg_near_pred = 0.0
    if pred_set and ev_toks:
        neg_positions = [
            i for i, tok in enumerate(ev_toks)
            if tok in {
                "not", "never", "no", "none", "neither", "nor", "without", "cannot",
                "unlike", "instead", "different", "khong", "chua", "cam", "khac", "ngoai",
            }
        ]
        if neg_positions:
            for i, tok in enumerate(ev_toks):
                if any(_token_match_soft(pt, {tok}) for pt in pred_set):
                    if any(abs(i - np_idx) <= 6 for np_idx in neg_positions):
                        neg_near_pred = 1.0
                        break

    entity_cov = 0.0
    min_ent_pred_cov = pred_cov
    max_ent_pred_cov = pred_cov
    ent_pred_gap = 0.0
    shared_attr_jaccard = 0.0
    conflict_attr_signal = 0.0

    if len(entities) >= 2:
        win_a = _entity_local_window(evidence, entities[0], other_entity=entities[1])
        win_b = _entity_local_window(evidence, entities[1], other_entity=entities[0])
        found = int(bool(win_a)) + int(bool(win_b))
        entity_cov = float(found) / 2.0

        toks_a = set(_tokenize_vi(win_a))
        toks_b = set(_tokenize_vi(win_b))
        if pred_set:
            cov_a = sum(1 for t in pred_set if _token_match_soft(t, toks_a)) / float(len(pred_set)) if win_a else 0.0
            cov_b = sum(1 for t in pred_set if _token_match_soft(t, toks_b)) / float(len(pred_set)) if win_b else 0.0
            min_ent_pred_cov = min(cov_a, cov_b)
            max_ent_pred_cov = max(cov_a, cov_b)
            ent_pred_gap = max_ent_pred_cov - min_ent_pred_cov
        else:
            min_ent_pred_cov = entity_cov
            max_ent_pred_cov = entity_cov

        if win_a and win_b:
            desc_a = toks_a - _POL_STOP_PRED - ent_all_toks
            desc_b = toks_b - _POL_STOP_PRED - ent_all_toks
            union_d = desc_a | desc_b
            shared_attr_jaccard = float(len(desc_a & desc_b)) / float(max(len(union_d), 1))

            nat_a = toks_a & _POL_NATIONALITIES
            nat_b = toks_b & _POL_NATIONALITIES
            role_a = toks_a & _POL_ENTITY_ROLES
            role_b = toks_b & _POL_ENTITY_ROLES
            yrs_a = {t for t in toks_a if len(t) == 4 and t.isdigit() and t[:2] in ("18", "19", "20")}
            yrs_b = {t for t in toks_b if len(t) == 4 and t.isdigit() and t[:2] in ("18", "19", "20")}
            # Preceding-modifier comparison for "same <noun>" queries (e.g., "prefecture level city" vs "county level city")
            same_noun_conflict = False
            if re.search(r"\b(?:same|identical|cung|giong)\b", q_norm):
                mod_a_set: Set[str] = set()
                mod_b_set: Set[str] = set()
                a_seq = _tokenize_vi(win_a)
                b_seq = _tokenize_vi(win_b)
                for pt in pred_set:
                    for idx_t, tk in enumerate(a_seq):
                        if idx_t > 0 and _token_match_soft(pt, {tk}):
                            prev_tk = a_seq[idx_t - 1]
                            if prev_tk not in _POL_STOP_PRED and prev_tk not in ent_all_toks and prev_tk not in pred_set:
                                mod_a_set.add(prev_tk)
                    for idx_t, tk in enumerate(b_seq):
                        if idx_t > 0 and _token_match_soft(pt, {tk}):
                            prev_tk = b_seq[idx_t - 1]
                            if prev_tk not in _POL_STOP_PRED and prev_tk not in ent_all_toks and prev_tk not in pred_set:
                                mod_b_set.add(prev_tk)
                if mod_a_set and mod_b_set and not (mod_a_set & mod_b_set):
                    same_noun_conflict = True
                    min_ent_pred_cov = min(min_ent_pred_cov, 0.25)
                    ent_pred_gap = max(ent_pred_gap, 0.75)

            if (
                same_noun_conflict
                or (nat_a and nat_b and not (nat_a & nat_b) and any(k in q_norm for k in ("same", "national", "country", "from", "american", "british", "english", "french", "german", "chinese", "vietnamese")))
                or (role_a and role_b and not (role_a & role_b))
                or (yrs_a and yrs_b and not (yrs_a & yrs_b) and any(k in q_norm for k in ("year", "born", "nam", "same")))
            ):
                conflict_attr_signal = 1.0
    else:
        q_nums = {t for t in q_toks if any(ch.isdigit() for ch in t)}
        ev_nums = {t for t in ev_toks if any(ch.isdigit() for ch in t)}
        if q_nums:
            entity_cov = float(len(q_nums & ev_nums)) / float(len(q_nums))
            if ev_nums and not (q_nums & ev_nums):
                conflict_attr_signal = 1.0
        else:
            entity_cov = pred_cov

    cos_clamped = float(max(-1.0, min(1.0, float(cosine_sim))))
    return [
        float(is_compare_both),
        float(has_neg_q),
        float(has_neg_ctx),
        float(neg_near_pred),
        float(pred_cov),
        float(entity_cov),
        float(min_ent_pred_cov),
        float(max_ent_pred_cov),
        float(ent_pred_gap),
        float(shared_attr_jaccard),
        float(conflict_attr_signal),
        float(cos_clamped),
    ]


class ContrastiveProjectionHead(nn.Module):
    """
    Head 1 v3: Symmetric Contrastive Retrieval Projection Head.

    Projects frozen 384-d homegrown vectors into a high-separation contrastive retrieval space:
      h = Linear(384, 768) -> GELU -> Dropout(0.10) -> Linear(768, 384) applied to LayerNorm(x)
      z = F.normalize(x + clamp(res_scale, 0, 2) * h, p=2, dim=-1, eps=1e-12)
    Exact zero vectors (blank strings) remain zero vectors.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = 768,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        self.ln = nn.LayerNorm(self.embed_dim)
        self.fc1 = nn.Linear(self.embed_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout_p)
        self.fc2 = nn.Linear(self.hidden_dim, self.embed_dim)
        # Small residual initialization so initial space stays close to frozen homegrown backbone
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def effective_res_scale(self) -> torch.Tensor:
        return self.res_scale.clamp(min=0.0, max=2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.embed_dim:
            raise ValueError(f"Expected x shape [B, {self.embed_dim}], got {tuple(x.shape)}")
        nonzero = (x.norm(p=2, dim=-1, keepdim=True) > 1e-8).to(dtype=x.dtype)
        h = self.fc2(self.drop(self.act(self.fc1(self.ln(x)))))  # [B, 384]
        z = F.normalize(x + self.effective_res_scale() * h, p=2, dim=-1, eps=1e-12)  # [B, 384]
        return z * nonzero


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
        hidden_dim: int = 384,
        bottleneck_dim: int = 96,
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
        self.temperature = nn.Parameter(torch.ones(2, dtype=torch.float32))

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


class DocRouterHead(nn.Module):
    """
    Head 4: Coarse-to-Fine SA-CMS Level-3 Document Router.

    Inputs:
      - u:       Tensor[B, 384] (query Head-1 embedding)
      - d_max:   Tensor[B, 384] (best-chunk Head-1 embedding of candidate doc)
      - d_mean:  Tensor[B, 384] (mean / Level-3 summary Head-1 embedding of candidate doc)
      - doc_lex: Tensor[B, 6]   (from `extract_doc_router_features`)
    Feature interaction:
      cos_max  = (u * d_max).sum(-1, keepdim=True)
      cos_mean = (u * d_mean).sum(-1, keepdim=True)
      x = cat([u * d_max, |u - d_max|, u * d_mean, cos_max, cos_mean, doc_lex], dim=-1) -> [B, 1160]
    Architecture:
      [B, 1160] -> Linear(1160, 192) -> LayerNorm(192) -> GELU -> Dropout(0.15)
                -> Linear(192, 64) -> GELU -> Linear(64, 1)
    Output:
      - logits: Tensor[B]
    Calibration:
      - Learnable scalar `temperature` parameter (clamped to [0.05, 10.0]).
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        doc_lex_dim: int = DOC_ROUTER_LEX_DIM,
        hidden_dim: int = 256,
        bottleneck_dim: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.doc_lex_dim = int(doc_lex_dim)
        self.input_dim = self.embed_dim * 3 + 2 + self.doc_lex_dim  # 1160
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
            nn.Linear(self.bottleneck_dim, 1),
        )
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def build_interaction(
        self,
        u: torch.Tensor,
        d_max: torch.Tensor,
        d_mean: torch.Tensor,
        doc_lex: torch.Tensor,
    ) -> torch.Tensor:
        if u.ndim != 2 or u.shape[1] != self.embed_dim:
            raise ValueError(f"Expected u shape [B, {self.embed_dim}], got {tuple(u.shape)}")
        if d_max.ndim != 2 or d_max.shape[1] != self.embed_dim:
            raise ValueError(f"Expected d_max shape [B, {self.embed_dim}], got {tuple(d_max.shape)}")
        if d_mean.ndim != 2 or d_mean.shape[1] != self.embed_dim:
            raise ValueError(f"Expected d_mean shape [B, {self.embed_dim}], got {tuple(d_mean.shape)}")
        if doc_lex.ndim != 2 or doc_lex.shape[1] != self.doc_lex_dim:
            raise ValueError(f"Expected doc_lex shape [B, {self.doc_lex_dim}], got {tuple(doc_lex.shape)}")
        if not (u.shape[0] == d_max.shape[0] == d_mean.shape[0] == doc_lex.shape[0]):
            raise ValueError(
                f"Batch size mismatch: u={u.shape[0]}, d_max={d_max.shape[0]}, "
                f"d_mean={d_mean.shape[0]}, doc_lex={doc_lex.shape[0]}"
            )
        cos_max = (u * d_max).sum(dim=-1, keepdim=True)  # [B, 1]
        cos_mean = (u * d_mean).sum(dim=-1, keepdim=True)  # [B, 1]
        return torch.cat(
            [u * d_max, torch.abs(u - d_max), u * d_mean, cos_max, cos_mean, doc_lex],
            dim=-1,
        )  # [B, 1160]

    def effective_temperature(self) -> torch.Tensor:
        return self.temperature.clamp(min=0.05, max=10.0)

    def forward(
        self,
        u: torch.Tensor,
        d_max: torch.Tensor,
        d_mean: torch.Tensor,
        doc_lex: torch.Tensor,
        *,
        apply_temperature: bool = False,
    ) -> torch.Tensor:
        x = self.build_interaction(u, d_max, d_mean, doc_lex)  # [B, 1160]
        logits = self.net(x).squeeze(-1)  # [B]
        if apply_temperature:
            logits = logits / self.effective_temperature()
        return logits

    def predict_proba(
        self,
        u: torch.Tensor,
        d_max: torch.Tensor,
        d_mean: torch.Tensor,
        doc_lex: torch.Tensor,
    ) -> torch.Tensor:
        """Return temperature-calibrated document routing probabilities `[B]` in `[0, 1]`."""
        return torch.sigmoid(self.forward(u, d_max, d_mean, doc_lex, apply_temperature=True))


class AnswerSpanHead(nn.Module):
    """
    Head 5: Extractive Sub-Span Pointer over Frozen `Struct-HOPE` Token Hidden States.

    Inputs:
      - token_hidden: Tensor[B, T, 384] (L2-normalized per-token hidden states from `encode_token_hidden_states`)
      - token_mask:   Tensor[B, T]      (1.0 on real tokens, 0.0 on `<PAD>`)
      - query_vec:    Tensor[B, 384]    (Head-1 projected query embedding)
    Feature interaction:
      u = query_vec.unsqueeze(1).expand_as(token_hidden)
      x = cat([h, u, h * u, |h - u|], dim=-1) -> [B, T, 1536]
    Architecture:
      h1 = Dropout(GELU(LayerNorm(Linear(1536, 256)(x)))) * mask
      h2 = LayerNorm(h1 + GELU(Conv1d(256, 256, k=3, pad=1)(h1.T).T))
      logits = Linear(256, 2)(h2) -> start_logits [B, T], end_logits [B, T]
      Pad positions (`token_mask <= 0.5`) are masked with `-1e4`.
    Calibration:
      - Learnable scalar `temperature` parameter (clamped to `[0.1, 10.0]`) calibrated on Val.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.input_dim = self.embed_dim * 4  # 1536
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)

        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        self.conv = nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1)
        self.conv_ln = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, 2)
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def effective_temperature(self) -> torch.Tensor:
        return self.temperature.clamp(min=0.1, max=10.0)

    def forward(
        self,
        token_hidden: torch.Tensor,
        token_mask: torch.Tensor,
        query_vec: torch.Tensor,
        *,
        apply_temperature: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if token_hidden.ndim != 3 or token_hidden.shape[2] != self.embed_dim:
            raise ValueError(
                f"Expected token_hidden shape [B, T, {self.embed_dim}], got {tuple(token_hidden.shape)}"
            )
        bsz, seq_len, _ = token_hidden.shape
        if token_mask.ndim != 2 or token_mask.shape != (bsz, seq_len):
            raise ValueError(
                f"Expected token_mask shape {(bsz, seq_len)}, got {tuple(token_mask.shape)}"
            )
        if query_vec.ndim != 2 or query_vec.shape != (bsz, self.embed_dim):
            raise ValueError(
                f"Expected query_vec shape {(bsz, self.embed_dim)}, got {tuple(query_vec.shape)}"
            )

        u = query_vec.unsqueeze(1).expand_as(token_hidden)  # [B, T, 384]
        x = torch.cat(
            [token_hidden, u, token_hidden * u, torch.abs(token_hidden - u)],
            dim=-1,
        )  # [B, T, 1536]
        h1 = self.proj(x)  # [B, T, 256]
        # Zero pad positions BEFORE Conv1d so pad tokens cannot bleed into boundary real tokens
        real_mask = (token_mask > 0.5).to(dtype=h1.dtype).unsqueeze(-1)  # [B, T, 1]
        h1 = h1 * real_mask
        c_out = F.gelu(self.conv(h1.transpose(1, 2)).transpose(1, 2))  # [B, T, 256]
        h2 = self.conv_ln(h1 + c_out)  # [B, T, 256]
        logits = self.out(h2)  # [B, T, 2]
        if apply_temperature:
            logits = logits / self.effective_temperature()

        pad_mask = token_mask <= 0.5  # [B, T]
        start_logits = logits[:, :, 0].masked_fill(pad_mask, -1e4)  # [B, T]
        end_logits = logits[:, :, 1].masked_fill(pad_mask, -1e4)  # [B, T]
        return start_logits, end_logits


def _decode_answer_span_core(
    text: str,
    char_spans: Sequence[Tuple[int, int]],
    start_logits: Union[np.ndarray, Sequence[float]],
    end_logits: Union[np.ndarray, Sequence[float]],
    max_span_tokens: int = 24,
) -> Tuple[str, float, int, int, int, int]:
    """Internal helper returning `(verbatim_span, conf, best_s, best_e, char_start, char_end)`."""
    real_len = len(char_spans)
    if not text or real_len == 0:
        return "", 0.0, 0, 0, 0, 0

    s_arr = np.asarray(start_logits[:real_len], dtype=np.float64)
    e_arr = np.asarray(end_logits[:real_len], dtype=np.float64)
    if s_arr.size == 0 or e_arr.size == 0 or not (np.isfinite(s_arr).all() and np.isfinite(e_arr).all()):
        return "", 0.0, 0, 0, 0, 0

    s_shift = s_arr - np.max(s_arr)
    log_ps = s_shift - np.log(np.sum(np.exp(s_shift)) + 1e-12)
    e_shift = e_arr - np.max(e_arr)
    log_pe = e_shift - np.log(np.sum(np.exp(e_shift)) + 1e-12)
    ps = np.exp(log_ps)
    pe = np.exp(log_pe)

    max_len = max(1, int(max_span_tokens))
    scores = log_ps[:, None] + log_pe[None, :]  # [L, L]
    idx = np.arange(real_len)
    valid = (idx[None, :] >= idx[:, None]) & (idx[None, :] < idx[:, None] + max_len)

    starts_c = np.asarray([sp[0] for sp in char_spans], dtype=np.int64)
    ends_c = np.asarray([sp[1] for sp in char_spans], dtype=np.int64)
    valid &= ends_c[None, :] > starts_c[:, None]

    if not np.any(valid):
        return "", 0.0, 0, 0, 0, 0

    masked_scores = np.where(valid, scores, -1e18)
    flat_best = int(np.argmax(masked_scores))
    best_s, best_e = divmod(flat_best, real_len)
    conf = float(math.sqrt(max(0.0, float(ps[best_s] * pe[best_e]))))

    slen = len(text)
    c_start = max(0, min(int(char_spans[best_s][0]), slen))
    c_end = max(c_start, min(int(char_spans[best_e][1]), slen))

    while c_start < c_end and text[c_start].isspace():
        c_start += 1
    while c_end > c_start and text[c_end - 1].isspace():
        c_end -= 1

    # Gentle word-boundary alignment so BPE tokens never split a word in half
    steps = 0
    while c_start > 0 and c_start < slen and text[c_start].isalnum() and text[c_start - 1].isalnum() and steps < 24:
        c_start -= 1
        steps += 1
    steps = 0
    while 0 < c_end < slen and text[c_end - 1].isalnum() and text[c_end].isalnum() and steps < 24:
        c_end += 1
        steps += 1
    if 0 < c_end < slen and text[c_end - 1].isdigit() and text[c_end] == "%":
        c_end += 1

    while c_start < c_end and text[c_start].isspace():
        c_start += 1
    while c_end > c_start and text[c_end - 1].isspace():
        c_end -= 1

    span = text[c_start:c_end]
    if not span:
        return "", conf, int(best_s), int(best_e), 0, 0
    return span, conf, int(best_s), int(best_e), c_start, c_end


def decode_answer_span_from_logits(
    text: str,
    char_spans: Sequence[Tuple[int, int]],
    start_logits: Union[np.ndarray, Sequence[float]],
    end_logits: Union[np.ndarray, Sequence[float]],
    max_span_tokens: int = 24,
) -> Tuple[str, float, int, int]:
    """
    Decode the highest-probability valid extractive sub-span `0 <= s <= e < min(L, s + max_span_tokens)`
    maximizing `log_p_start[s] + log_p_end[e]`, returning `(verbatim_span, confidence, best_s, best_e)`.

    Applies gentle word-boundary alignment so subword BPE boundaries never chop a word in half,
    while guaranteeing `verbatim_span in text`.
    """
    span, conf, best_s, best_e, _cs, _ce = _decode_answer_span_core(
        text, char_spans, start_logits, end_logits, max_span_tokens=max_span_tokens
    )
    return span, conf, best_s, best_e


def decode_answer_span_with_char_offsets(
    text: str,
    char_spans: Sequence[Tuple[int, int]],
    start_logits: Union[np.ndarray, Sequence[float]],
    end_logits: Union[np.ndarray, Sequence[float]],
    max_span_tokens: int = 24,
) -> Tuple[str, float, int, int]:
    """
    Like `decode_answer_span_from_logits`, but returns exact aligned Unicode character
    offsets `(verbatim_span, confidence, char_start, char_end)` such that
    `text[char_start:char_end] == verbatim_span` when `verbatim_span` is non-empty.
    """
    span, conf, _best_s, _best_e, c_start, c_end = _decode_answer_span_core(
        text, char_spans, start_logits, end_logits, max_span_tokens=max_span_tokens
    )
    if not span:
        return "", float(conf), 0, 0
    return span, float(conf), c_start, c_end


class PolarityHead(nn.Module):
    """
    Head 6 (`PolarityHead`): Dual-Branch Homegrown Yes/No & Entailment Verification Head.

    Prevents the 1536-d semantic interaction from drowning out the 12-d structural polarity signals:
      - Semantic branch: `[u, v, |u - v|, u * v]` (`1536 -> 128 -> 32`, Dropout 0.30)
      - Polarity-feature branch: `pol_12` (`12 -> 64 -> 32`, LayerNorm + GELU)
      - Fusion classifier: `[sem_32, pol_32]` (`64 -> 32 -> 3` logits for `[NO, YES, NEUTRAL]`)
    with validation-calibrated scalar temperature scaling.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        polarity_feat_dim: int = POLARITY_FEATURE_DIM,
        hidden_dim: int = 128,
        bottleneck_dim: int = 32,
        num_classes: int = NUM_POLARITY_LABELS,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.polarity_feat_dim = int(polarity_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.num_classes = int(num_classes)
        self.sem_in_dim = 4 * self.embed_dim

        self.sem_branch = nn.Sequential(
            nn.LayerNorm(self.sem_in_dim),
            nn.Linear(self.sem_in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(min(0.45, float(dropout) + 0.10)),
            nn.Linear(self.hidden_dim, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.GELU(),
        )
        self.feat_branch = nn.Sequential(
            nn.LayerNorm(self.polarity_feat_dim),
            nn.Linear(self.polarity_feat_dim, 64),
            nn.GELU(),
            nn.Dropout(float(dropout) * 0.5),
            nn.Linear(64, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.bottleneck_dim * 2, self.bottleneck_dim),
            nn.GELU(),
            nn.Dropout(float(dropout) * 0.5),
            nn.Linear(self.bottleneck_dim, self.num_classes),
        )
        # Wide&Deep direct residual path from 12-d structural polarity features so strong
        # contradiction / entity-gap signals are never drowned out by high-dim embeddings
        self.feat_skip = nn.Linear(self.polarity_feat_dim, self.num_classes)
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def effective_temperature(self) -> torch.Tensor:
        return self.temperature.clamp(min=0.25, max=10.0)

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        pol_feats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        if u.ndim != 2 or v.ndim != 2 or u.shape != v.shape:
            raise ValueError(f"Expected matching [B, {self.embed_dim}] tensors, got {tuple(u.shape)} vs {tuple(v.shape)}")
        if pol_feats.ndim != 2 or pol_feats.shape[0] != u.shape[0] or pol_feats.shape[1] != self.polarity_feat_dim:
            raise ValueError(
                f"Expected pol_feats shape [{u.shape[0]}, {self.polarity_feat_dim}], got {tuple(pol_feats.shape)}"
            )
        sem_in = torch.cat([u, v, torch.abs(u - v), u * v], dim=-1)
        h_sem = self.sem_branch(sem_in)
        h_feat = self.feat_branch(pol_feats)
        logits = self.fusion(torch.cat([h_sem, h_feat], dim=-1)) + self.feat_skip(pol_feats)
        if apply_temperature:
            logits = logits / self.effective_temperature()
        return logits

    def predict_proba(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        pol_feats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        return torch.softmax(self.forward(u, v, pol_feats, apply_temperature=apply_temperature), dim=-1)


class UnifiedZeroLLMHeads(nn.Module):
    """
    Container module packaging all 6 Homegrown AI v4.0 trained heads:
      - Head 1 v4: `ContrastiveProjectionHead` (384 -> 768 -> 384)
      - Head 2:    `StructureClassifierHead` (396 -> 128 -> 6)
      - Head 3 v3: `SentenceRefusalHead` (1540 -> 384 -> 96 -> 2)
      - Head 4 v3: `DocRouterHead` (1160 -> 256 -> 64 -> 1)
      - Head 5:    `AnswerSpanHead` (1536 -> 256 -> ResConv1d(3) -> 2)
      - Head 6 v4: `PolarityHead` (1548 -> 256 -> 64 -> 3: NO / YES / NEUTRAL)
    along with calibrated thresholds, label maps, config, and strict provenance metadata.
    """

    def __init__(
        self,
        *,
        embed_dim: int = EMBED_DIM,
        layout_dim: int = LAYOUT_FEATURE_DIM,
        lex_dim: int = PAIR_LEXICAL_FEATURE_DIM,
        doc_lex_dim: int = DOC_ROUTER_LEX_DIM,
        polarity_feat_dim: int = POLARITY_FEATURE_DIM,
        contrastive_hidden_dim: int = 768,
        contrastive_dropout: float = 0.10,
        structure_hidden_dim: int = 128,
        structure_dropout: float = 0.15,
        refusal_hidden_dim: int = 384,
        refusal_bottleneck_dim: int = 96,
        refusal_dropout: float = 0.2,
        doc_router_hidden_dim: int = 256,
        doc_router_bottleneck_dim: int = 64,
        doc_router_dropout: float = 0.15,
        answer_span_hidden_dim: int = 256,
        answer_span_dropout: float = 0.15,
        polarity_hidden_dim: int = 128,
        polarity_bottleneck_dim: int = 32,
        polarity_dropout: float = 0.25,
        relevance_threshold: float = 0.5,
        refusal_threshold: float = 0.5,
        polarity_threshold: float = 0.55,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.config: Dict[str, Any] = {
            "embed_dim": int(embed_dim),
            "layout_dim": int(layout_dim),
            "lex_dim": int(lex_dim),
            "doc_lex_dim": int(doc_lex_dim),
            "polarity_feat_dim": int(polarity_feat_dim),
            "contrastive_hidden_dim": int(contrastive_hidden_dim),
            "contrastive_dropout": float(contrastive_dropout),
            "structure_hidden_dim": int(structure_hidden_dim),
            "structure_dropout": float(structure_dropout),
            "refusal_hidden_dim": int(refusal_hidden_dim),
            "refusal_bottleneck_dim": int(refusal_bottleneck_dim),
            "refusal_dropout": float(refusal_dropout),
            "doc_router_hidden_dim": int(doc_router_hidden_dim),
            "doc_router_bottleneck_dim": int(doc_router_bottleneck_dim),
            "doc_router_dropout": float(doc_router_dropout),
            "answer_span_hidden_dim": int(answer_span_hidden_dim),
            "answer_span_dropout": float(answer_span_dropout),
            "polarity_hidden_dim": int(polarity_hidden_dim),
            "polarity_bottleneck_dim": int(polarity_bottleneck_dim),
            "polarity_dropout": float(polarity_dropout),
        }
        self.contrastive_head = ContrastiveProjectionHead(
            embed_dim=embed_dim,
            hidden_dim=contrastive_hidden_dim,
            dropout=contrastive_dropout,
        )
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
        self.doc_router_head = DocRouterHead(
            embed_dim=embed_dim,
            doc_lex_dim=doc_lex_dim,
            hidden_dim=doc_router_hidden_dim,
            bottleneck_dim=doc_router_bottleneck_dim,
            dropout=doc_router_dropout,
        )
        self.answer_span_head = AnswerSpanHead(
            embed_dim=embed_dim,
            hidden_dim=answer_span_hidden_dim,
            dropout=answer_span_dropout,
        )
        self.polarity_head = PolarityHead(
            embed_dim=embed_dim,
            polarity_feat_dim=polarity_feat_dim,
            hidden_dim=polarity_hidden_dim,
            bottleneck_dim=polarity_bottleneck_dim,
            num_classes=NUM_POLARITY_LABELS,
            dropout=polarity_dropout,
        )
        self.has_contrastive_head: bool = True
        self.has_doc_router_head: bool = True
        self.has_answer_span_head: bool = True
        self.has_polarity_head: bool = True
        self.relevance_threshold: float = float(relevance_threshold)
        self.refusal_threshold: float = float(refusal_threshold)
        self.polarity_threshold: float = float(polarity_threshold)
        self.structure_labels: List[str] = list(STRUCTURE_LABELS)
        self.label_to_id: Dict[str, int] = dict(STRUCTURE_LABEL_TO_ID)
        self.id_to_label: Dict[int, str] = dict(STRUCTURE_ID_TO_LABEL)
        self.polarity_labels: List[str] = list(POLARITY_LABELS)
        self.provenance: Dict[str, Any] = dict(DEFAULT_PROVENANCE)
        if provenance:
            self.provenance.update(provenance)

    def project_contrastive(self, x: torch.Tensor) -> torch.Tensor:
        """Project frozen `[B, 384]` embeddings into Head-1 contrastive retrieval space `[B, 384]`."""
        return self.contrastive_head(x)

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

    def score_doc_router(
        self,
        u: torch.Tensor,
        d_max: torch.Tensor,
        d_mean: torch.Tensor,
        doc_lex: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        """Predict `[B]` calibrated document routing probabilities in `[0, 1]`."""
        logits = self.doc_router_head(u, d_max, d_mean, doc_lex, apply_temperature=apply_temperature)
        return torch.sigmoid(logits)

    def predict_answer_span(
        self,
        token_hidden: torch.Tensor,
        token_mask: torch.Tensor,
        query_vec: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict pad-masked `(start_logits [B, T], end_logits [B, T])` for extractive answer spans."""
        return self.answer_span_head(
            token_hidden,
            token_mask,
            query_vec,
            apply_temperature=apply_temperature,
        )

    def score_polarity(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        pol_feats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        """Predict `[B, 3]` calibrated `[P(NO), P(YES), P(NEUTRAL)]` polarity probabilities."""
        return self.polarity_head.predict_proba(
            u, v, pol_feats, apply_temperature=apply_temperature
        )

    def save_checkpoint(
        self,
        path: Union[str, Path],
        *,
        metrics: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        temps = self.sentence_refusal_head.effective_temperature().detach().cpu().tolist()
        t_rel = float(temps[0])
        t_ans = float(temps[1]) if len(temps) > 1 else t_rel
        t_doc = float(self.doc_router_head.effective_temperature().item())
        t_span = float(self.answer_span_head.effective_temperature().item())
        t_pol = float(self.polarity_head.effective_temperature().item())
        payload: Dict[str, Any] = {
            "format_version": 4,
            "config": dict(self.config),
            "thresholds": {
                "relevance_threshold": float(self.relevance_threshold),
                "refusal_threshold": float(self.refusal_threshold),
                "polarity_threshold": float(self.polarity_threshold),
                "temperature": [t_rel, t_ans],
                "temperature_rel": t_rel,
                "temperature_ans": t_ans,
                "doc_router_temperature": t_doc,
                "answer_span_temperature": t_span,
                "polarity_temperature": t_pol,
            },
            "label_maps": {
                "structure_labels": list(self.structure_labels),
                "label_to_id": dict(self.label_to_id),
                "id_to_label": {str(k): v for k, v in self.id_to_label.items()},
                "polarity_labels": list(self.polarity_labels),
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
        fmt_ver = int(payload.get("format_version", 1))
        cfg = payload["config"]
        thresholds = payload.get("thresholds", {})
        model = cls(
            embed_dim=cfg["embed_dim"],
            layout_dim=cfg["layout_dim"],
            lex_dim=cfg["lex_dim"],
            doc_lex_dim=cfg.get("doc_lex_dim", DOC_ROUTER_LEX_DIM),
            polarity_feat_dim=cfg.get("polarity_feat_dim", POLARITY_FEATURE_DIM),
            contrastive_hidden_dim=cfg.get("contrastive_hidden_dim", 512),
            contrastive_dropout=cfg.get("contrastive_dropout", 0.10),
            structure_hidden_dim=cfg["structure_hidden_dim"],
            structure_dropout=cfg["structure_dropout"],
            refusal_hidden_dim=cfg.get("refusal_hidden_dim", 256),
            refusal_bottleneck_dim=cfg.get("refusal_bottleneck_dim", 64),
            refusal_dropout=cfg["refusal_dropout"],
            doc_router_hidden_dim=cfg.get("doc_router_hidden_dim", 192),
            doc_router_bottleneck_dim=cfg.get("doc_router_bottleneck_dim", 64),
            doc_router_dropout=cfg.get("doc_router_dropout", 0.15),
            answer_span_hidden_dim=cfg.get("answer_span_hidden_dim", 256),
            answer_span_dropout=cfg.get("answer_span_dropout", 0.15),
            polarity_hidden_dim=cfg.get("polarity_hidden_dim", 128),
            polarity_bottleneck_dim=cfg.get("polarity_bottleneck_dim", 32),
            polarity_dropout=cfg.get("polarity_dropout", 0.25),
            relevance_threshold=thresholds.get("relevance_threshold", 0.5),
            refusal_threshold=thresholds.get("refusal_threshold", 0.5),
            polarity_threshold=thresholds.get("polarity_threshold", 0.55),
            provenance=payload.get("provenance"),
        )
        sd = dict(payload["state_dict"])
        # Backward compatibility: v1 scalar temperature (1,) -> v2/v3/v4 per-head temperature (2,)
        t_key = "sentence_refusal_head.temperature"
        if t_key in sd and isinstance(sd[t_key], torch.Tensor) and sd[t_key].numel() == 1:
            sd[t_key] = sd[t_key].reshape(1).repeat(2)

        has_c = any(k.startswith("contrastive_head.") for k in sd)
        has_d = any(k.startswith("doc_router_head.") for k in sd)
        has_s = any(k.startswith("answer_span_head.") for k in sd)
        has_p = any(k.startswith("polarity_head.") for k in sd)
        model.has_contrastive_head = has_c
        model.has_doc_router_head = has_d
        model.has_answer_span_head = has_s
        model.has_polarity_head = has_p

        if fmt_ver >= 4 and has_c and has_d and has_s and has_p:
            model.load_state_dict(sd, strict=True)
        else:
            model.load_state_dict(sd, strict=False)

        model.to(map_location)
        model.eval()
        extra_meta = payload.get("extra_meta", {})
        manifest = payload.get("bundle_manifest")
        if not isinstance(manifest, dict) and isinstance(extra_meta, dict):
            manifest = extra_meta.get("bundle_manifest")
        if isinstance(manifest, dict):
            exp_bb = str(manifest.get("backbone_sha256") or "").strip().lower()
            if exp_bb:
                repo_root = Path(__file__).resolve().parents[2]
                candidates: List[Path] = []
                bb_rel = manifest.get("backbone_path")
                if bb_rel:
                    p_rel = Path(str(bb_rel))
                    candidates.append(p_rel if p_rel.is_absolute() else (repo_root / p_rel))
                env_bb = os.environ.get("STRUCT_HOPE_CKPT", "").strip()
                if env_bb:
                    candidates.append(Path(env_bb))
                candidates.extend(
                    [
                        repo_root / "checkpoints" / "struct_hope_sft" / "best.pt",
                        repo_root / "checkpoints" / "struct_hope" / "best.pt",
                    ]
                )
                bb_file = next((p for p in candidates if p.is_file()), None)
                if bb_file is not None:
                    h = hashlib.sha256()
                    with bb_file.open("rb") as fh:
                        for blk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(blk)
                    cur_bb = h.hexdigest()
                    if not cur_bb.startswith(exp_bb):
                        raise ValueError(
                            f"Bundle mismatch: checkpoint expects backbone_sha256={exp_bb}, "
                            f"got {cur_bb[:len(exp_bb)]} ({bb_file})"
                        )
        meta = {
            "format_version": fmt_ver,
            "has_contrastive_head": has_c,
            "has_doc_router_head": has_d,
            "has_answer_span_head": has_s,
            "has_polarity_head": has_p,
            "thresholds": thresholds,
            "label_maps": payload.get("label_maps", {}),
            "provenance": payload.get("provenance", {}),
            "metrics": payload.get("metrics", {}),
            "extra_meta": extra_meta,
        }
        if isinstance(manifest, dict):
            meta["bundle_manifest"] = manifest
        return model, meta
