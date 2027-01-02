"""
Lazy Thread-Safe Runtime for Unified Zero-LLM Multi-Task Heads (`checkpoints/unified_zero_llm/heads.pt`).

Shares the frozen 100% homegrown `webapp.neural_encoder.StructHopeHomegrownEncoder` backbone
(`checkpoints/struct_hope_sft/best.pt` + `embed_text_local`) with custom-trained Head 2
(`StructureClassifierHead`) and Head 3 (`SentenceRefusalHead`).
100% homegrown, offline & Zero-LLM. Never crashes if checkpoint is missing — degrades cleanly to `None`.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from src.unified_encoder.model import (
    UnifiedZeroLLMHeads,
    decode_answer_span_from_logits,
    extract_doc_router_features,
    extract_layout_features,
    extract_pair_lexical_features,
)
from webapp.neural_encoder import HOMEGROWN_MAX_LENGTH, _resolve_device, get_homegrown_encoder
from webapp.torch_guard import is_torch_main_thread, run_on_torch_thread

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "unified_zero_llm" / "heads.pt"
)


class UnifiedEncoderRuntime:
    """Thread-safe lazy singleton executing trained Head 2 & Head 3 on top of shared StructHopeHomegrownEncoder."""

    _instances: Dict[Tuple[str, str], "UnifiedEncoderRuntime"] = {}
    _instances_lock = threading.Lock()
    _MAX_CACHE_ENTRIES = 16384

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
        self._passage_cache: "OrderedDict[Tuple[str, bool, str], np.ndarray]" = OrderedDict()
        self._h3_pair_cache: "OrderedDict[Tuple[str, str, str], Tuple[float, float]]" = OrderedDict()
        self._bundle_sig: str = self._compute_bundle_sig()
        self._validate_bundle_manifest()

    def _compute_bundle_sig(self) -> str:
        import hashlib

        def _fhash(p: Any) -> str:
            try:
                fp = Path(str(p))
                if not fp.is_file():
                    return "none"
                h = hashlib.sha256()
                with fp.open("rb") as fh:
                    h.update(fh.read(65536))
                return h.hexdigest()[:12]
            except Exception:
                return "err"

        b_hash = _fhash(getattr(self.encoder, "checkpoint_path", ""))
        t_hash = _fhash(getattr(self.encoder, "tokenizer_path", ""))
        h_hash = _fhash(self.checkpoint_path)
        return f"{b_hash}:{t_hash}:{h_hash}"

    def _validate_bundle_manifest(self) -> None:
        manifest = self.meta.get("bundle_manifest") if isinstance(self.meta, dict) else None
        if not isinstance(manifest, dict):
            return
        def _full_sha(p: Any) -> str:
            fp = Path(str(p))
            if not fp.is_file():
                return ""
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            return h.hexdigest()

        exp_tok = str(manifest.get("tokenizer_sha256") or "").strip().lower()
        exp_bb = str(manifest.get("backbone_sha256") or "").strip().lower()
        cur_tok = _full_sha(getattr(self.encoder, "tokenizer_path", ""))
        cur_bb = _full_sha(getattr(self.encoder, "checkpoint_path", ""))
        if exp_tok and cur_tok and not cur_tok.startswith(exp_tok):
            raise RuntimeError(
                f"Bundle mismatch: heads.pt expects tokenizer sha256={exp_tok}, active encoder has {cur_tok[:len(exp_tok)]}"
            )
        if exp_bb and cur_bb and not cur_bb.startswith(exp_bb):
            raise RuntimeError(
                f"Bundle mismatch: heads.pt expects backbone sha256={exp_bb}, active encoder has {cur_bb[:len(exp_bb)]}"
            )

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
    def _checkpoint_has_head(
        cls,
        head_prefix: str,
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> bool:
        ckpt = cls.resolve_checkpoint_path(checkpoint_path)
        if not ckpt.is_file():
            return False
        try:
            resolved = str(ckpt.resolve())
            mtime_ns = int(ckpt.stat().st_mtime_ns)
        except OSError:
            return False
        cache_attr = "_head_presence_cache"
        cache: Dict[Tuple[str, int, str], bool] = getattr(cls, cache_attr, {})
        key = (resolved, mtime_ns, head_prefix)
        if key in cache:
            return cache[key]
        if not is_torch_main_thread():
            return run_on_torch_thread(cls._checkpoint_has_head, head_prefix, checkpoint_path)
        try:
            payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            sd = payload.get("state_dict") or {}
            present = any(k.startswith(head_prefix) for k in sd)
        except Exception:
            present = False
        cache[key] = present
        setattr(cls, cache_attr, cache)
        return present

    @classmethod
    def is_head1_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        raw = os.environ.get("USE_HEAD1_CONTRASTIVE", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return cls._checkpoint_has_head("contrastive_head.", checkpoint_path)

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
    def is_head4_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        raw = os.environ.get("USE_HEAD4_DOC_ROUTER", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return cls._checkpoint_has_head("doc_router_head.", checkpoint_path)

    @classmethod
    def is_head5_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        raw = os.environ.get("USE_HEAD5_SPAN", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return cls._checkpoint_has_head("answer_span_head.", checkpoint_path)

    @classmethod
    def is_head6_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        raw = os.environ.get("USE_HEAD6_POLARITY", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return cls._checkpoint_has_head("polarity_head.", checkpoint_path)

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
        bb_env = os.environ.get("STRUCT_HOPE_CKPT", "").strip()
        tok_env = os.environ.get("STRUCT_HOPE_TOKENIZER", "").strip()
        key = (str(ckpt.resolve()), bb_env, tok_env, resolved_dev)
        inst = cls._instances.get(key)
        if inst is not None:
            return inst
        if not is_torch_main_thread():
            return run_on_torch_thread(cls.get_instance, checkpoint_path, device)
        with cls._instances_lock:
            inst = cls._instances.get(key)
            if inst is None:
                try:
                    inst = cls(checkpoint_path=ckpt, device=resolved_dev)
                    cls._instances[key] = inst
                except Exception:
                    if os.environ.get("STRICT_EVAL_FAIL_FAST", "0").strip() == "1":
                        raise
                    return None
            return inst

    @staticmethod
    def _text_digest(text: Optional[str]) -> str:
        return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()

    def _put_cache_locked(self, cache_key: Tuple[str, bool, str], vec: np.ndarray) -> None:
        self._passage_cache[cache_key] = np.array(vec, copy=True)
        self._passage_cache.move_to_end(cache_key)
        while len(self._passage_cache) > self._MAX_CACHE_ENTRIES:
            self._passage_cache.popitem(last=False)

    def _encode_passages_cached(self, texts: Sequence[str]) -> np.ndarray:
        """Encode passages with bounded LRU in-memory cache keyed by (bundle_sig, head1_active, sha1)."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.encoder.dim), dtype=np.float32)

        h1_active = self.encoder.is_head1_contrastive_active()
        bsig = self._bundle_sig
        cleaned = [(t or "").strip() for t in texts]
        keys = [self._text_digest(c) for c in cleaned]
        out = np.zeros((n, self.encoder.dim), dtype=np.float32)
        missing_idx: List[int] = []
        missing_texts: List[str] = []

        with self._cache_lock:
            for i, k in enumerate(keys):
                ck = (bsig, h1_active, k)
                vec = self._passage_cache.get(ck)
                if vec is not None:
                    self._passage_cache.move_to_end(ck)
                    out[i] = vec
                else:
                    missing_idx.append(i)
                    missing_texts.append(cleaned[i])

        if missing_texts:
            encoded = self.encoder.encode_passages(
                missing_texts,
                batch_size=64,
                max_length=self.max_length,
            )
            with self._cache_lock:
                for local_i, orig_i in enumerate(missing_idx):
                    vec = encoded[local_i]
                    out[orig_i] = vec
                    self._put_cache_locked((bsig, h1_active, keys[orig_i]), vec)
        return out

    def prewarm_passages(self, texts: Sequence[str]) -> int:
        """
        Batch-encode uncached passages/sentences in one GPU pass (batch_size=64) to warm the LRU cache.

        Returns the count of newly encoded and cached unique passages.
        """
        if not texts:
            return 0
        h1_active = self.encoder.is_head1_contrastive_active()
        bsig = self._bundle_sig
        missing_keys: List[str] = []
        missing_texts: List[str] = []
        seen_local = set()

        with self._cache_lock:
            for t in texts:
                c = (t or "").strip()
                if not c:
                    continue
                k = self._text_digest(c)
                if k in seen_local:
                    continue
                seen_local.add(k)
                ck = (bsig, h1_active, k)
                if ck in self._passage_cache:
                    self._passage_cache.move_to_end(ck)
                else:
                    missing_keys.append(k)
                    missing_texts.append(c)

        if not missing_texts:
            return 0

        encoded = self.encoder.encode_passages(
            missing_texts,
            batch_size=64,
            max_length=self.max_length,
        )
        with self._cache_lock:
            for k, vec in zip(missing_keys, encoded):
                self._put_cache_locked((bsig, h1_active, k), vec)
        return len(missing_keys)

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
        if not is_torch_main_thread():
            return run_on_torch_thread(self.classify_lines, lines, layout_meta)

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
        q_clean = (query or "").strip()
        if not q_clean:
            return [(0.0, 0.0) for _ in texts]
        if not is_torch_main_thread():
            return run_on_torch_thread(self.score_query_texts, query, texts)

        q_key = self._text_digest(q_clean)
        bsig = self._bundle_sig
        out: List[Optional[Tuple[float, float]]] = [None] * len(texts)
        miss_idx: List[int] = []
        miss_texts: List[str] = []
        miss_keys: List[str] = []

        with self._cache_lock:
            for i, t in enumerate(texts):
                t_clean = (t or "").strip()
                if not t_clean:
                    out[i] = (0.0, 0.0)
                    continue
                tk = self._text_digest(t_clean)
                ck = (bsig, q_key, tk)
                hit = self._h3_pair_cache.get(ck)
                if hit is not None:
                    self._h3_pair_cache.move_to_end(ck)
                    out[i] = hit
                else:
                    miss_idx.append(i)
                    miss_texts.append(t)
                    miss_keys.append(tk)

        if miss_texts:
            q_vec = self.encoder.encode_query(query, max_length=self.max_length)  # (384,)
            p_vecs = self._encode_passages_cached(miss_texts)  # [M, 384]
            lex_list = [extract_pair_lexical_features(query, t) for t in miss_texts]

            with self._infer_lock, torch.inference_mode():
                u_t = (
                    torch.from_numpy(q_vec)
                    .to(device=self.device, dtype=torch.float32)
                    .unsqueeze(0)
                    .expand(len(miss_texts), -1)
                    .contiguous()
                )
                v_t = torch.from_numpy(p_vecs).to(device=self.device, dtype=torch.float32)
                lex_t = torch.tensor(lex_list, device=self.device, dtype=torch.float32)
                probs = self.heads.score_sentence_refusal(u_t, v_t, lex_t, apply_temperature=True)  # [M, 2]

            pairs = [(float(r), float(a)) for r, a in probs.tolist()]
            with self._cache_lock:
                for local_i, orig_i in enumerate(miss_idx):
                    pair = pairs[local_i]
                    out[orig_i] = pair
                    ck = (bsig, q_key, miss_keys[local_i])
                    self._h3_pair_cache[ck] = pair
                    self._h3_pair_cache.move_to_end(ck)
                    while len(self._h3_pair_cache) > 8192:
                        self._h3_pair_cache.popitem(last=False)

        return [p if p is not None else (0.0, 0.0) for p in out]

    def score_documents(
        self,
        query: str,
        doc_candidates: Sequence[Dict[str, Any]],
    ) -> List[float]:
        """
        Score candidate documents using trained Head 4 (`DocRouterHead`, SA-CMS Level-3 Router).

        Each dict in `doc_candidates` should contain:
          - `doc_id`: str
          - `texts`: List[str] (top chunk texts / Level-3 summary of that doc)
          - `headings`: List[str]
          - `bm25_score`: float

        Returns `List[float]` calibrated routing probabilities in `[0, 1]` aligned with `doc_candidates`.
        """
        if not doc_candidates:
            return []
        if not is_torch_main_thread():
            return run_on_torch_thread(self.score_documents, query, doc_candidates)

        q_vec = self.encoder.encode_query(query, max_length=self.max_length)  # (384,)
        top1_bm25 = max(
            (float(c.get("bm25_score", 0.0) or 0.0) for c in doc_candidates),
            default=0.0,
        )

        # Flatten all candidate chunk texts for a single cached batched encode
        flat_texts: List[str] = []
        doc_slices: List[Tuple[int, int]] = []
        doc_lex_list: List[List[float]] = []

        for cand in doc_candidates:
            texts = [str(t) for t in (cand.get("texts") or []) if str(t).strip()]
            headings = [str(h) for h in (cand.get("headings") or [])]
            bm25_sc = float(cand.get("bm25_score", 0.0) or 0.0)
            doc_lex_list.append(
                extract_doc_router_features(query, texts, headings, bm25_sc, top1_bm25)
            )
            if not texts:
                fallback = " ".join(h for h in headings if h.strip()).strip() or str(cand.get("doc_id") or "")
                texts = [fallback] if fallback else [""]
            start = len(flat_texts)
            flat_texts.extend(texts)
            doc_slices.append((start, len(flat_texts)))

        all_chunk_vecs = self._encode_passages_cached(flat_texts)  # [M_total, 384]
        n_docs = len(doc_candidates)
        d_max_arr = np.zeros((n_docs, self.encoder.dim), dtype=np.float32)
        d_mean_arr = np.zeros((n_docs, self.encoder.dim), dtype=np.float32)

        for i, (start, end) in enumerate(doc_slices):
            if end <= start:
                continue
            c_vecs = all_chunk_vecs[start:end]  # [M_i, 384]
            sims = np.matmul(c_vecs, q_vec)  # [M_i]
            best_idx = int(np.argmax(sims))
            d_max_arr[i] = c_vecs[best_idx]
            mean_v = np.mean(c_vecs, axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-12:
                mean_v = mean_v / norm
            d_mean_arr[i] = mean_v

        with self._infer_lock, torch.inference_mode():
            u_t = (
                torch.from_numpy(q_vec)
                .to(device=self.device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(n_docs, -1)
                .contiguous()
            )
            d_max_t = torch.from_numpy(d_max_arr).to(device=self.device, dtype=torch.float32)
            d_mean_t = torch.from_numpy(d_mean_arr).to(device=self.device, dtype=torch.float32)
            lex_t = torch.tensor(doc_lex_list, device=self.device, dtype=torch.float32)
            probs = self.heads.score_doc_router(
                u_t, d_max_t, d_mean_t, lex_t, apply_temperature=True
            )  # [N_docs]

        return [float(p) for p in probs.tolist()]

    def extract_answer_span(
        self,
        query: str,
        text: str,
        max_span_tokens: int = 24,
    ) -> Tuple[str, float]:
        """
        Extract the best verbatim answer sub-span from `text` conditioned on `query` using trained
        Head 5 (`AnswerSpanHead`).

        Returns `(verbatim_span, calibrated_confidence)` where `verbatim_span in text`.
        """
        if not (query or "").strip() or not (text or "").strip():
            return "", 0.0
        if not getattr(self.heads, "has_answer_span_head", False):
            return "", 0.0
        if not is_torch_main_thread():
            return run_on_torch_thread(self.extract_answer_span, query, text, max_span_tokens)

        q_vec = self.encoder.encode_query(query, max_length=self.max_length)  # (384,)
        hidden_np, mask_np, char_spans_list = self.encoder.encode_token_hidden_states(
            [text],
            max_length=self.max_length,
            batch_size=1,
        )
        if not char_spans_list or not char_spans_list[0]:
            return "", 0.0
        char_spans = char_spans_list[0]

        with self._infer_lock, torch.inference_mode():
            h_t = torch.from_numpy(hidden_np).to(device=self.device, dtype=torch.float32)  # [1, T, 384]
            m_t = torch.from_numpy(mask_np).to(device=self.device, dtype=torch.float32)  # [1, T]
            q_t = (
                torch.from_numpy(q_vec)
                .to(device=self.device, dtype=torch.float32)
                .unsqueeze(0)
            )  # [1, 384]
            start_logits, end_logits = self.heads.predict_answer_span(
                h_t, m_t, q_t, apply_temperature=True
            )
            s_np = start_logits[0].detach().cpu().numpy()
            e_np = end_logits[0].detach().cpu().numpy()

        span, conf, _s, _e = decode_answer_span_from_logits(
            text,
            char_spans,
            s_np,
            e_np,
            max_span_tokens=max_span_tokens,
        )
        return span, float(conf)

    def extract_answer_spans_batch(
        self,
        query: str,
        texts: Sequence[str],
        max_span_tokens: int = 24,
    ) -> List[Dict[str, Any]]:
        """
        Batched Head 5 (`AnswerSpanHead`) extraction over multiple candidate evidence sentences.
        Returns one dict per input text with exact Unicode char offsets:
          `{"text": span, "start_char": int, "end_char": int, "confidence": float}`.
        """
        from src.unified_encoder.model import decode_answer_span_with_char_offsets

        clean_texts = [str(t or "") for t in texts]
        empty_out = [{"text": "", "start_char": 0, "end_char": 0, "confidence": 0.0} for _ in clean_texts]
        if not (query or "").strip() or not clean_texts:
            return empty_out
        if not getattr(self.heads, "has_answer_span_head", False):
            return empty_out
        if not is_torch_main_thread():
            return run_on_torch_thread(self.extract_answer_spans_batch, query, clean_texts, max_span_tokens)

        non_empty_idx = [i for i, t in enumerate(clean_texts) if t.strip()]
        if not non_empty_idx:
            return empty_out
        sub_texts = [clean_texts[i] for i in non_empty_idx]

        q_vec = self.encoder.encode_query(query, max_length=self.max_length)  # (384,)
        hidden_np, mask_np, char_spans_list = self.encoder.encode_token_hidden_states(
            sub_texts,
            max_length=self.max_length,
            batch_size=min(16, len(sub_texts)),
        )
        with self._infer_lock, torch.inference_mode():
            h_t = torch.from_numpy(hidden_np).to(device=self.device, dtype=torch.float32)
            m_t = torch.from_numpy(mask_np).to(device=self.device, dtype=torch.float32)
            q_t = (
                torch.from_numpy(q_vec)
                .to(device=self.device, dtype=torch.float32)
                .unsqueeze(0)
                .expand(len(sub_texts), -1)
                .contiguous()
            )
            start_logits, end_logits = self.heads.predict_answer_span(
                h_t, m_t, q_t, apply_temperature=True
            )
            s_np = start_logits.detach().cpu().numpy()
            e_np = end_logits.detach().cpu().numpy()

        out = list(empty_out)
        for loc_i, orig_i in enumerate(non_empty_idx):
            c_spans = char_spans_list[loc_i] if loc_i < len(char_spans_list) else []
            if not c_spans:
                continue
            span, conf, cs, ce = decode_answer_span_with_char_offsets(
                clean_texts[orig_i],
                c_spans,
                s_np[loc_i],
                e_np[loc_i],
                max_span_tokens=max_span_tokens,
            )
            out[orig_i] = {
                "text": span,
                "start_char": int(cs),
                "end_char": int(ce),
                "confidence": round(float(conf), 4),
            }
        return out

    def predict_polarity(
        self,
        query: str,
        evidence: str,
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict calibrated Yes/No/Neutral polarity for `(query, evidence)` using trained
        Head 6 (`PolarityHead`).

        Returns `(label, confidence, {"NO": p0, "YES": p1, "NEUTRAL": p2})`.
        """
        from src.unified_encoder.model import POLARITY_LABELS, extract_polarity_features

        empty_probs = {"NO": 0.0, "YES": 0.0, "NEUTRAL": 1.0}
        if not (query or "").strip() or not (evidence or "").strip():
            return "NEUTRAL", 1.0, empty_probs
        if not getattr(self.heads, "has_polarity_head", False):
            return "NEUTRAL", 0.0, empty_probs
        if not is_torch_main_thread():
            return run_on_torch_thread(self.predict_polarity, query, evidence)

        q_vec = self.encoder.encode_query(query, max_length=self.max_length)
        ev_vecs = self._encode_passages_cached([evidence[:1800]])
        ev_vec = ev_vecs[0]
        cos_val = float(np.dot(q_vec, ev_vec))
        pol_feats = extract_polarity_features(query, evidence[:1800], cos_val)

        with self._infer_lock, torch.inference_mode():
            u_t = torch.from_numpy(q_vec).to(device=self.device, dtype=torch.float32).unsqueeze(0)
            v_t = torch.from_numpy(ev_vec).to(device=self.device, dtype=torch.float32).unsqueeze(0)
            f_t = torch.tensor([pol_feats], device=self.device, dtype=torch.float32)
            probs = self.heads.score_polarity(u_t, v_t, f_t, apply_temperature=True)[0].detach().cpu().tolist()

        prob_map = {lbl: round(float(p), 4) for lbl, p in zip(POLARITY_LABELS, probs)}
        best_i = int(np.argmax(probs))
        return POLARITY_LABELS[best_i], float(probs[best_i]), prob_map

    def predict_polarity_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> List[Tuple[str, float, Dict[str, float]]]:
        """Batched Head 6 (`PolarityHead`) classification over `(claim, evidence)` pairs."""
        from src.unified_encoder.model import POLARITY_LABELS, extract_polarity_features

        empty_item = ("NEUTRAL", 1.0, {"NO": 0.0, "YES": 0.0, "NEUTRAL": 1.0})
        if not pairs:
            return []
        if not getattr(self.heads, "has_polarity_head", False):
            return [("NEUTRAL", 0.0, {"NO": 0.0, "YES": 0.0, "NEUTRAL": 1.0}) for _ in pairs]
        if not is_torch_main_thread():
            return run_on_torch_thread(self.predict_polarity_batch, list(pairs))

        valid_idx = [
            i for i, (q, ev) in enumerate(pairs) if (q or "").strip() and (ev or "").strip()
        ]
        if not valid_idx:
            return [empty_item for _ in pairs]

        qs = [str(pairs[i][0]).strip() for i in valid_idx]
        evs = [str(pairs[i][1]).strip()[:1800] for i in valid_idx]
        q_vecs = np.stack([self.encoder.encode_query(q, max_length=self.max_length) for q in qs], axis=0)
        ev_vecs = self._encode_passages_cached(evs)
        feats = [
            extract_polarity_features(q, ev, float(np.dot(qv, evv)))
            for q, ev, qv, evv in zip(qs, evs, q_vecs, ev_vecs)
        ]

        with self._infer_lock, torch.inference_mode():
            u_t = torch.from_numpy(q_vecs).to(device=self.device, dtype=torch.float32)
            v_t = torch.from_numpy(ev_vecs).to(device=self.device, dtype=torch.float32)
            f_t = torch.tensor(feats, device=self.device, dtype=torch.float32)
            probs_all = self.heads.score_polarity(u_t, v_t, f_t, apply_temperature=True).detach().cpu().tolist()

        out: List[Tuple[str, float, Dict[str, float]]] = [empty_item for _ in pairs]
        for loc_i, orig_i in enumerate(valid_idx):
            probs = probs_all[loc_i]
            prob_map = {lbl: round(float(p), 4) for lbl, p in zip(POLARITY_LABELS, probs)}
            best_i = int(np.argmax(probs))
            out[orig_i] = (POLARITY_LABELS[best_i], float(probs[best_i]), prob_map)
        return out


def is_head1_enabled() -> bool:
    """Module-level convenience helper for Head 1 Contrastive Projection toggle."""
    return UnifiedEncoderRuntime.is_head1_enabled()


def is_head2_enabled() -> bool:
    """Module-level convenience helper for Head 2 Structure Classifier toggle."""
    return UnifiedEncoderRuntime.is_head2_enabled()


def is_head3_enabled() -> bool:
    """Module-level convenience helper for Head 3 Sentence Relevance & Refusal Gate toggle."""
    return UnifiedEncoderRuntime.is_head3_enabled()


def is_head4_enabled() -> bool:
    """Module-level convenience helper for Head 4 DocRouter toggle."""
    return UnifiedEncoderRuntime.is_head4_enabled()


def is_head5_enabled(checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
    """Module-level convenience helper for Head 5 AnswerSpanHead toggle."""
    return UnifiedEncoderRuntime.is_head5_enabled(checkpoint_path=checkpoint_path)


def is_head6_enabled(checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
    """Module-level convenience helper for Head 6 PolarityHead toggle."""
    return UnifiedEncoderRuntime.is_head6_enabled(checkpoint_path=checkpoint_path)
