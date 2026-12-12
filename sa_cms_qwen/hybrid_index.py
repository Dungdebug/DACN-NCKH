"""
Phase 1b & 2a — Semantic Hybrid Retrieval Index (Vietnamese Dense Vector + Okapi BM25 + RRF)
keyed 1-to-1 by `Paragraph_ID`:

- Contextualized embedding text: `f"[{section_title}] ({block_type}): {text}"` so exercises
  without explicit topic keywords still carry their section's semantic topic.
- Supports Vietnamese dense embeddings via HuggingFace `transformers` (`BAAI/bge-m3` or
  `keepitreal/vietnamese-sbert`) with a fast deterministic 384-d offline fallback.
- Reciprocal Rank Fusion (RRF) prioritizing Dense (0.7) over BM25 (0.3) + `block_type` bonus.
- Automatic Theory Context Expansion: pulls in linked `theory` paragraphs (`related_ids`)
  whenever an `example` or `exercise` paragraph is retrieved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import json
import math
import re
import unicodedata

import numpy as np
import torch

from sa_cms_qwen.structure_parser import ParagraphNode
from webapp.vector_store import embed_text_local


_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "for", "with", "that", "this", "it", "as", "by", "at", "from",
    "la", "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc",
    "khong", "co", "hay", "ve", "nao", "gi", "nhu", "the", "tai", "lieu",
})


def strip_accents_lower(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def tokenize_bilingual(text: str) -> List[str]:
    norm = strip_accents_lower(text)
    toks = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", norm)
    out: List[str] = []
    for t in toks:
        if (len(t) >= 2 or t.isdigit()) and t not in _STOPWORDS:
            out.append(t)
            if "-" in t or "_" in t:
                for sub in re.split(r"[-_]", t):
                    if (len(sub) >= 2 or sub.isdigit()) and sub not in _STOPWORDS:
                        out.append(sub)
    return out


@dataclass
class RetrievalHit:
    paragraph_id: str
    section_id: str
    doc_id: str
    doc_name: str
    section_title: str
    text: str
    block_type: str = "theory"
    related_ids: List[str] = field(default_factory=list)
    dense_score: float = 0.0  # Cosine similarity in [0, 1]
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    hybrid_score: float = 0.0  # Alias for rrf_score (for backward compatibility)
    expanded_from_related: bool = False
    page_number: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TransformersDenseEncoder:
    """
    Encodes Vietnamese/English text using HuggingFace `transformers` (`BAAI/bge-m3` or
    `keepitreal/vietnamese-sbert`) with mean pooling + L2 normalization.
    Falls back cleanly to local 384-d signed-hash embeddings when `use_hf_embedding=False`.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-m3",
        use_hf_embedding: bool = False,
        fallback_dim: int = 384,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.use_hf_embedding = bool(use_hf_embedding)
        self.fallback_dim = int(fallback_dim)
        self.device = device
        self._tokenizer = None
        self._model = None

    def _lazy_load_hf(self) -> bool:
        if not self.use_hf_embedding:
            return False
        if self._model is not None:
            return self._model is not False
        try:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModel.from_pretrained(self.model_id)
            self._model.to(self.device)
            self._model.eval()
            return True
        except Exception:
            self._model = False
            return False

    @torch.no_grad()
    def encode(self, text: str) -> np.ndarray:
        if self._lazy_load_hf():
            enc = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self._model(**enc)
            hidden = out.last_hidden_state  # [1, T, H]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            vec = pooled[0].float().cpu().numpy()
            norm = float(np.linalg.norm(vec))
            return (vec / norm).astype(np.float32) if norm > 1e-12 else vec.astype(np.float32)

        return embed_text_local(text, dim=self.fallback_dim)


class HybridParagraphIndex:
    """
    Hybrid Dense Vector + Okapi BM25 + RRF (0.7 Dense / 0.3 BM25) index bound 1-to-1 with `Paragraph_ID`.
    Supports `block_type` bonus and automatic related `theory` context expansion.
    """

    def __init__(
        self,
        dense_dim: int = 384,
        rrf_dense_weight: float = 0.70,
        rrf_bm25_weight: float = 0.30,
        rrf_k: int = 60,
        block_type_bonus: float = 0.008,
        k1: float = 1.5,
        b: float = 0.75,
        embedding_model_id: str = "BAAI/bge-m3",
        use_hf_embedding: bool = False,
        device: str = "cpu",
    ) -> None:
        self.dense_dim = int(dense_dim)
        self.rrf_dense_weight = float(rrf_dense_weight)
        self.rrf_bm25_weight = float(rrf_bm25_weight)
        self.rrf_k = int(rrf_k)
        self.block_type_bonus = float(block_type_bonus)
        self.k1 = float(k1)
        self.b = float(b)

        self.encoder = TransformersDenseEncoder(
            model_id=embedding_model_id,
            use_hf_embedding=use_hf_embedding,
            fallback_dim=self.dense_dim,
            device=device,
        )

        self._paragraphs: Dict[str, ParagraphNode] = {}
        self._vectors: Dict[str, np.ndarray] = {}
        self._tf: Dict[str, Dict[str, int]] = {}
        self._dl: Dict[str, int] = {}
        self._df: Dict[str, int] = {}
        self._avg_dl: float = 1.0

    @staticmethod
    def build_contextualized_text(p: ParagraphNode) -> str:
        """Prepends section title and knowledge block label so exercises retain topic semantics."""
        return f"[{p.section_title}] ({p.block_type}): {p.text}"

    def _recompute_bm25_stats(self) -> None:
        df: Dict[str, int] = {}
        total_dl = 0
        for pid, tf_map in self._tf.items():
            total_dl += self._dl.get(pid, 0)
            for term in tf_map.keys():
                df[term] = df.get(term, 0) + 1
        self._df = df
        self._avg_dl = total_dl / max(1, len(self._paragraphs))

    def add_paragraphs(self, paragraphs: Iterable[ParagraphNode]) -> int:
        added = 0
        for p in paragraphs:
            pid = p.paragraph_id
            self._paragraphs[pid] = p
            contextualized = self.build_contextualized_text(p)
            self._vectors[pid] = self.encoder.encode(contextualized)
            toks = tokenize_bilingual(contextualized)
            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tf[pid] = tf
            self._dl[pid] = len(toks)
            added += 1
        self._recompute_bm25_stats()
        return added

    def remove_document(self, doc_id: str) -> int:
        to_remove = [pid for pid, p in self._paragraphs.items() if p.doc_id == doc_id]
        for pid in to_remove:
            self._paragraphs.pop(pid, None)
            self._vectors.pop(pid, None)
            self._tf.pop(pid, None)
            self._dl.pop(pid, None)
        self._recompute_bm25_stats()
        return len(to_remove)

    def clear(self) -> None:
        self._paragraphs.clear()
        self._vectors.clear()
        self._tf.clear()
        self._dl.clear()
        self._df.clear()
        self._avg_dl = 1.0

    def get_paragraph(self, paragraph_id: str) -> Optional[ParagraphNode]:
        return self._paragraphs.get(paragraph_id)

    def __len__(self) -> int:
        return len(self._paragraphs)

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_doc_ids: Optional[Set[str]] = None,
        target_type: str = "all",
        expand_related_theory: bool = True,
    ) -> List[RetrievalHit]:
        """
        Hybrid RRF retrieval (0.7 Dense / 0.3 BM25) with optional `block_type` bonus
        and automatic pulling of linked `theory` paragraphs (`related_ids`) for `example`/`exercise` hits.
        """
        if not self._paragraphs or not query.strip():
            return []

        q_vec = self.encoder.encode(query)
        q_toks = tokenize_bilingual(query)
        n_docs = len(self._paragraphs)

        scored_dense: List[Tuple[str, float]] = []
        scored_bm25: List[Tuple[str, float]] = []
        dense_map: Dict[str, float] = {}
        bm25_map: Dict[str, float] = {}

        for pid, p in self._paragraphs.items():
            if allowed_doc_ids is not None and p.doc_id not in allowed_doc_ids:
                continue

            # Cosine similarity in [0, 1]
            p_vec = self._vectors[pid]
            dense = float(np.dot(q_vec, p_vec)) if q_vec.shape == p_vec.shape else 0.0
            dense = max(0.0, min(1.0, dense))
            dense_map[pid] = dense
            scored_dense.append((pid, dense))

            # Okapi BM25
            tf_map = self._tf[pid]
            dl = self._dl[pid]
            bm25 = 0.0
            for t in q_toks:
                f = tf_map.get(t, 0)
                if f <= 0:
                    continue
                df = self._df.get(t, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self._avg_dl))
                bm25 += idf * (f * (self.k1 + 1.0)) / max(1e-6, denom)
            bm25_map[pid] = bm25
            scored_bm25.append((pid, bm25))

        if not scored_dense:
            return []

        # Compute 1-based ranks for RRF
        scored_dense.sort(key=lambda x: x[1], reverse=True)
        scored_bm25.sort(key=lambda x: x[1], reverse=True)
        dense_rank = {pid: rank for rank, (pid, _) in enumerate(scored_dense, 1)}
        bm25_rank = {pid: rank for rank, (pid, _) in enumerate(scored_bm25, 1)}

        norm_target = (target_type or "all").strip().lower()
        hits: List[RetrievalHit] = []
        for pid in dense_map.keys():
            p = self._paragraphs[pid]
            r_d = dense_rank[pid]
            r_b = bm25_rank[pid]
            rrf = (self.rrf_dense_weight / (self.rrf_k + r_d)) + (self.rrf_bm25_weight / (self.rrf_k + r_b))
            if norm_target in ("theory", "example", "exercise") and p.block_type == norm_target:
                rrf += self.block_type_bonus

            hits.append(
                RetrievalHit(
                    paragraph_id=pid,
                    section_id=p.section_id,
                    doc_id=p.doc_id,
                    doc_name=p.doc_name,
                    section_title=p.section_title,
                    text=p.text,
                    block_type=p.block_type,
                    related_ids=list(p.related_ids),
                    dense_score=round(dense_map[pid], 4),
                    bm25_score=round(bm25_map[pid], 4),
                    rrf_score=round(rrf, 6),
                    hybrid_score=round(rrf, 6),
                    expanded_from_related=False,
                    page_number=p.page_number,
                )
            )

        hits.sort(key=lambda h: (h.rrf_score, h.dense_score), reverse=True)
        top_hits = hits[: max(1, int(top_k))]

        # Automatic Theory Context Expansion: pull linked `theory` paragraphs for retrieved `example`/`exercise`
        if expand_related_theory:
            seen_ids = {h.paragraph_id for h in top_hits}
            expanded: List[RetrievalHit] = []
            for h in top_hits:
                if h.block_type in ("example", "exercise") and h.related_ids:
                    for rel_id in h.related_ids:
                        if rel_id in seen_ids:
                            continue
                        rel_p = self._paragraphs.get(rel_id)
                        if rel_p is None:
                            continue
                        if allowed_doc_ids is not None and rel_p.doc_id not in allowed_doc_ids:
                            continue
                        seen_ids.add(rel_id)
                        expanded.append(
                            RetrievalHit(
                                paragraph_id=rel_p.paragraph_id,
                                section_id=rel_p.section_id,
                                doc_id=rel_p.doc_id,
                                doc_name=rel_p.doc_name,
                                section_title=rel_p.section_title,
                                text=rel_p.text,
                                block_type=rel_p.block_type,
                                related_ids=list(rel_p.related_ids),
                                dense_score=round(dense_map.get(rel_id, 0.0), 4),
                                bm25_score=round(bm25_map.get(rel_id, 0.0), 4),
                                rrf_score=round(h.rrf_score * 0.95, 6),
                                hybrid_score=round(h.rrf_score * 0.95, 6),
                                expanded_from_related=True,
                                page_number=rel_p.page_number,
                            )
                        )
            top_hits.extend(expanded)

        return top_hits

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dense_dim": self.dense_dim,
            "rrf_dense_weight": self.rrf_dense_weight,
            "rrf_bm25_weight": self.rrf_bm25_weight,
            "rrf_k": self.rrf_k,
            "block_type_bonus": self.block_type_bonus,
            "k1": self.k1,
            "b": self.b,
            "paragraphs": [p.to_dict() for p in self._paragraphs.values()],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        self.clear()
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.dense_dim = int(data.get("dense_dim", self.dense_dim))
        self.rrf_dense_weight = float(data.get("rrf_dense_weight", self.rrf_dense_weight))
        self.rrf_bm25_weight = float(data.get("rrf_bm25_weight", self.rrf_bm25_weight))
        self.rrf_k = int(data.get("rrf_k", self.rrf_k))
        self.block_type_bonus = float(data.get("block_type_bonus", self.block_type_bonus))
        self.k1 = float(data.get("k1", self.k1))
        self.b = float(data.get("b", self.b))
        paras = [ParagraphNode.from_dict(p) for p in data.get("paragraphs", [])]
        self.add_paragraphs(paras)
