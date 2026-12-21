"""
Lazy Thread-Safe Runtime for Unified Zero-LLM Multi-Task Heads (`checkpoints/unified_zero_llm/heads.pt`).

Shares the frozen 100% homegrown `webapp.neural_encoder.StructHopeHomegrownEncoder` backbone
(`checkpoints/struct_hope_sft/best.pt` + `embed_text_local`) with custom-trained Head 2
(`StructureClassifierHead`) and Head 3 (`SentenceRefusalHead`).
100% homegrown, offline & Zero-LLM. Never crashes if checkpoint is missing — degrades cleanly to `None`.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from src.unified_encoder.model import (
    UnifiedZeroLLMHeads,
    extract_layout_features,
    extract_pair_lexical_features,
)
from webapp.neural_encoder import HOMEGROWN_MAX_LENGTH, _resolve_device, get_homegrown_encoder

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "unified_zero_llm" / "heads.pt"
)


class UnifiedEncoderRuntime:
    """Thread-safe lazy singleton executing trained Head 2 & Head 3 on top of shared StructHopeHomegrownEncoder."""

    _instances: Dict[Tuple[str, str], "UnifiedEncoderRuntime"] = {}
    _instances_lock = threading.Lock()
    _MAX_CACHE_ENTRIES = 2048

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = _resolve_device(device)
        self.encoder = get_homegrown_encoder(device=self.device)
        self.max_length: int = HOMEGROWN_MAX_LENGTH
        self.heads, self.meta = UnifiedZeroLLMHeads.load_checkpoint(
            self.checkpoint_path,
            map_location=self.device,
        )
        self.heads.eval()
        for param in self.heads.parameters():
            param.requires_grad_(False)

        thresholds = self.meta.get("thresholds", {}) if isinstance(self.meta, dict) else {}
        self.relevance_threshold: float = float(
            thresholds.get("relevance_threshold", self.heads.relevance_threshold)
        )
        self.refusal_threshold: float = float(
            thresholds.get("refusal_threshold", self.heads.refusal_threshold)
        )
        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._passage_cache: Dict[str, np.ndarray] = {}

    @classmethod
    def resolve_checkpoint_path(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> Path:
        if checkpoint_path is not None:
            return Path(checkpoint_path)
        env_path = os.environ.get("UNIFIED_HEADS_CKPT", "").strip()
        if env_path:
            return Path(env_path)
        return DEFAULT_CHECKPOINT_PATH

    @classmethod
    def checkpoint_available(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        try:
            return cls.resolve_checkpoint_path(checkpoint_path).is_file()
        except Exception:
            return False

    @classmethod
    def is_head2_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        return (
            os.environ.get("USE_HEAD2_STRUCTURE", "0").strip() == "1"
            and cls.checkpoint_available(checkpoint_path)
        )

    @classmethod
    def is_head3_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        return (
            os.environ.get("USE_HEAD3_RERANK_REFUSAL", "0").strip() == "1"
            and cls.checkpoint_available(checkpoint_path)
        )

    @classmethod
    def get_instance(
        cls,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> Optional["UnifiedEncoderRuntime"]:
        ckpt = cls.resolve_checkpoint_path(checkpoint_path)
        if not ckpt.is_file():
            return None
        resolved_dev = _resolve_device(device)
        key = (str(ckpt.resolve()), resolved_dev)
        inst = cls._instances.get(key)
        if inst is not None:
            return inst
        with cls._instances_lock:
            inst = cls._instances.get(key)
            if inst is None:
                try:
                    inst = cls(checkpoint_path=ckpt, device=resolved_dev)
                    cls._instances[key] = inst
                except Exception:
                    return None
            return inst

    def _encode_passages_cached(self, texts: Sequence[str]) -> np.ndarray:
        """Encode passages with bounded in-memory cache to avoid redundant backbone forward passes."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.encoder.dim), dtype=np.float32)

        keys = [(t or "").strip()[:2000] for t in texts]
        out = np.zeros((n, self.encoder.dim), dtype=np.float32)
        missing_idx: List[int] = []
        missing_texts: List[str] = []

        with self._cache_lock:
            for i, k in enumerate(keys):
                vec = self._passage_cache.get(k)
                if vec is not None:
                    out[i] = vec
                else:
                    missing_idx.append(i)
                    missing_texts.append(k)

        if missing_texts:
            encoded = self.encoder.encode_passages(
                missing_texts,
                batch_size=32,
                max_length=self.max_length,
            )
            with self._cache_lock:
                if len(self._passage_cache) + len(missing_texts) > self._MAX_CACHE_ENTRIES:
                    self._passage_cache.clear()
                for local_i, orig_i in enumerate(missing_idx):
                    vec = encoded[local_i]
                    out[orig_i] = vec
                    self._passage_cache[keys[orig_i]] = vec
        return out

    def classify_lines(
        self,
        lines: Sequence[str],
        layout_meta: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Classify document lines using trained Head 2 (`StructureClassifierHead`).

        Uses `encode_raw_embeddings(max_length=256, normalize=True)` + `extract_layout_features(...)`
        matching exact training provenance. Returns `[(label, confidence), ...]`.
        """
        if not lines:
            return []

        embs_np = self.encoder.encode_raw_embeddings(
            lines,
            batch_size=32,
            max_length=self.max_length,
            normalize=True,
        )
        feats_list: List[List[float]] = []
        for idx, ln in enumerate(lines):
            meta = layout_meta[idx] if (layout_meta is not None and idx < len(layout_meta)) else {}
            feats_list.append(
                extract_layout_features(
                    ln,
                    font_size_ratio=float(meta.get("font_size_ratio", 1.0)),
                    is_bold=bool(meta.get("is_bold", False)),
                    page_pos_ratio=float(meta.get("page_pos_ratio", 0.5)),
                )
            )

        with self._infer_lock, torch.inference_mode():
            emb_t = torch.from_numpy(embs_np).to(device=self.device, dtype=torch.float32)
            feat_t = torch.tensor(feats_list, device=self.device, dtype=torch.float32)
            logits = self.heads.classify_structure(emb_t, feat_t)  # [N, 6]
            probs = torch.softmax(logits, dim=-1)
            confs, pred_ids = probs.max(dim=-1)

        id_map = self.heads.id_to_label
        return [
            (id_map.get(int(pid), "BODY"), float(conf))
            for pid, conf in zip(pred_ids.tolist(), confs.tolist())
        ]

    def score_query_texts(
        self,
        query: str,
        texts: Sequence[str],
    ) -> List[Tuple[float, float]]:
        """
        Score `(query, text)` pairs with trained Head 3 (`SentenceRefusalHead`).

        Uses `encode_query` + `encode_passages` + `extract_pair_lexical_features`
        with validation-calibrated temperature scaling.
        Returns `[(relevance_prob, answerable_prob), ...]`.
        """
        if not texts:
            return []

        q_vec = self.encoder.encode_query(query, max_length=self.max_length)  # (384,)
        p_vecs = self._encode_passages_cached(texts)  # [N, 384]
        lex_list = [extract_pair_lexical_features(query, t) for t in texts]

        with self._infer_lock, torch.inference_mode():
            u_t = (
                torch.from_numpy(q_vec)
                .to(device=self.device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(len(texts), -1)
                .contiguous()
            )
            v_t = torch.from_numpy(p_vecs).to(device=self.device, dtype=torch.float32)
            lex_t = torch.tensor(lex_list, device=self.device, dtype=torch.float32)
            probs = self.heads.score_sentence_refusal(u_t, v_t, lex_t, apply_temperature=True)  # [N, 2]

        return [(float(r), float(a)) for r, a in probs.tolist()]


def is_head2_enabled() -> bool:
    """Module-level convenience helper for Head 2 Structure Classifier toggle."""
    return UnifiedEncoderRuntime.is_head2_enabled()


def is_head3_enabled() -> bool:
    """Module-level convenience helper for Head 3 Sentence Relevance & Refusal Gate toggle."""
    return UnifiedEncoderRuntime.is_head3_enabled()
