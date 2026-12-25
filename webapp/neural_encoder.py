"""
100% Homegrown Neural Encoder (`StructHopeHomegrownEncoder`) — ZERO External AI Models.

Built strictly on top of this repository's own from-scratch components:
  1. Frozen `Struct-HOPE` backbone (~15.16M params, trained from scratch in this repo):
     `checkpoints/struct_hope_sft/best.pt` (fallback: `checkpoints/struct_hope/best.pt`)
     with custom BPE tokenizer `data/struct_hope_bin/bpe_8k_struct.json`.
     Extracts 384-d hidden states via `tok_emb + pos_emb -> 6x HopeBlock (eta_scale=0.0) -> ln_f`,
     de-biased by subtracting `ln_f.bias`, FP32 masked mean-pooled over real tokens, L2-normalized.
  2. Deterministic Vietnamese-diacritic + bigram local embedding:
     `webapp.vector_store.embed_text_local(text, dim=384)`.
  3. Unified homegrown 384-d representation:
     `v = L2Norm(alpha * struct_hope_vec + (1.0 - alpha) * hash_vec)` (default `alpha = 0.35`).

100% homegrown and offline: zero external pretrained models, zero third-party model downloads, zero external APIs.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from src.struct_hope.models import HopeConfig, build_model
from src.struct_hope.tokenizer_bpe import StructBPETokenizer
from webapp.torch_guard import is_torch_main_thread, run_on_torch_thread

REPO_ROOT = Path(__file__).resolve().parent.parent
PRIMARY_STRUCT_HOPE_CKPT = REPO_ROOT / "checkpoints" / "struct_hope_sft" / "best.pt"
FALLBACK_STRUCT_HOPE_CKPT = REPO_ROOT / "checkpoints" / "struct_hope" / "best.pt"
DEFAULT_STRUCT_HOPE_TOKENIZER = REPO_ROOT / "data" / "struct_hope_bin" / "bpe_8k_struct.json"
DEFAULT_UNIFIED_HEADS_CKPT = REPO_ROOT / "checkpoints" / "unified_zero_llm" / "heads.pt"

HOMEGROWN_EMBED_DIM: int = 384
HOMEGROWN_MAX_LENGTH: int = 256
DEFAULT_FUSION_ALPHA: float = 0.35


def _resolve_unified_heads_ckpt() -> Path:
    env_ckpt = os.environ.get("UNIFIED_HEADS_CKPT", "").strip()
    if env_ckpt:
        return Path(env_ckpt)
    return DEFAULT_UNIFIED_HEADS_CKPT


def _is_head1_env_enabled() -> bool:
    raw = os.environ.get("USE_HEAD1_CONTRASTIVE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _resolve_device(device: Optional[str] = None) -> str:
    raw = (device if device is not None else os.environ.get("EMBED_DEVICE", "")).strip().lower()
    if not raw or raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if raw.startswith("cuda"):
        return raw if torch.cuda.is_available() else "cpu"
    return "cpu"


def _resolve_checkpoint_path(checkpoint_path: Optional[Union[str, Path]] = None) -> Path:
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    env_ckpt = os.environ.get("STRUCT_HOPE_CKPT", "").strip()
    if env_ckpt:
        return Path(env_ckpt)
    if PRIMARY_STRUCT_HOPE_CKPT.is_file():
        return PRIMARY_STRUCT_HOPE_CKPT
    return FALLBACK_STRUCT_HOPE_CKPT


def _resolve_tokenizer_path(tokenizer_path: Optional[Union[str, Path]] = None) -> Path:
    if tokenizer_path is not None:
        return Path(tokenizer_path)
    env_tok = os.environ.get("STRUCT_HOPE_TOKENIZER", "").strip()
    if env_tok:
        return Path(env_tok)
    return DEFAULT_STRUCT_HOPE_TOKENIZER


def _resolve_fusion_alpha(fusion_alpha: Optional[float] = None) -> float:
    if fusion_alpha is not None:
        val = float(fusion_alpha)
    else:
        raw = os.environ.get("STRUCT_HOPE_FUSION_ALPHA", "").strip()
        val = float(raw) if raw else DEFAULT_FUSION_ALPHA
    return max(0.0, min(1.0, val))


def _encode_local_hash_batch(texts: Sequence[str], dim: int = HOMEGROWN_EMBED_DIM) -> np.ndarray:
    from webapp.vector_store import embed_text_local

    if not texts:
        return np.zeros((0, dim), dtype=np.float32)
    return np.stack([embed_text_local(t, dim=dim) for t in texts], axis=0).astype(np.float32, copy=False)


class StructHopeHomegrownEncoder:
    """Thread-safe lazy singleton fusing frozen from-scratch `StructHOPE` + `embed_text_local` (384-d)."""

    _instances: Dict[Tuple[str, str, str, float], "StructHopeHomegrownEncoder"] = {}
    _instances_lock = threading.Lock()

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        fusion_alpha: Optional[float] = None,
    ) -> None:
        self.checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
        self.tokenizer_path = _resolve_tokenizer_path(tokenizer_path)
        self.device = _resolve_device(device)
        self.fusion_alpha = _resolve_fusion_alpha(fusion_alpha)
        self.dim = HOMEGROWN_EMBED_DIM
        self.max_length = HOMEGROWN_MAX_LENGTH
        self.model_name = f"struct_hope_homegrown({self.checkpoint_path.parent.name}/{self.checkpoint_path.name}+local_hash)"
        self._tokenizer: Optional[StructBPETokenizer] = None
        self._model: Any = None
        self._cfg: Optional[HopeConfig] = None
        self._arch: str = "struct_hope"
        self._head1: Any = None
        self._head1_ckpt_sig: Optional[Tuple[str, int]] = None
        self._load_lock = threading.Lock()
        self._head1_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @classmethod
    def get_instance(
        cls,
        checkpoint_path: Optional[Union[str, Path]] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        fusion_alpha: Optional[float] = None,
    ) -> "StructHopeHomegrownEncoder":
        ckpt = _resolve_checkpoint_path(checkpoint_path)
        tok = _resolve_tokenizer_path(tokenizer_path)
        resolved_dev = _resolve_device(device)
        alpha = round(_resolve_fusion_alpha(fusion_alpha), 4)
        key = (str(ckpt.resolve()), str(tok.resolve()), resolved_dev, alpha)
        inst = cls._instances.get(key)
        if inst is not None:
            return inst
        with cls._instances_lock:
            inst = cls._instances.get(key)
            if inst is None:
                inst = cls(
                    checkpoint_path=ckpt,
                    tokenizer_path=tok,
                    device=resolved_dev,
                    fusion_alpha=alpha,
                )
                cls._instances[key] = inst
            return inst

    def ensure_loaded(self) -> None:
        """Lazy load local from-scratch `StructHOPE` checkpoint and BPE tokenizer (100% offline)."""
        if self._model is not None and self._tokenizer is not None:
            return
        if not is_torch_main_thread():
            run_on_torch_thread(self.ensure_loaded)
            return
        with self._load_lock:
            if self._model is not None and self._tokenizer is not None:
                return
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"From-scratch Struct-HOPE checkpoint not found: {self.checkpoint_path}"
                )
            if not self.tokenizer_path.is_file():
                raise FileNotFoundError(
                    f"From-scratch Struct-HOPE tokenizer not found: {self.tokenizer_path}"
                )

            payload = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
            cfg_dict = payload.get("model_cfg") or payload.get("cfg") or {}
            cfg = HopeConfig(**cfg_dict)
            arch = str(payload.get("arch") or "struct_hope")
            model = build_model(arch, cfg)

            state_dict = payload.get("model_state_dict") or payload.get("state_dict") or payload.get("model")
            if not isinstance(state_dict, dict):
                raise RuntimeError(f"Invalid Struct-HOPE checkpoint format at {self.checkpoint_path}")
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)

            tokenizer = StructBPETokenizer.load(self.tokenizer_path)

            self._cfg = cfg
            self._arch = arch
            self._model = model
            self._tokenizer = tokenizer
            self.dim = int(cfg.d_model)

    def _run_struct_hope_hidden(self, inp: torch.Tensor) -> torch.Tensor:
        """
        Run frozen `StructHOPE` backbone on `inp: [B, T]` -> de-biased FP32 hidden `[B, T, D]`.

        Because `CausalSelfAttention` is strictly causal and `HopeBlock` is evaluated with
        fresh initial memory states and `eta_scale=0.0`, real token representations `0..L_b-1`
        are mathematically invariant to right-padding and batch size.
        """
        assert self._model is not None and self._cfg is not None
        cfg = self._cfg
        model = self._model
        bsz, max_t = inp.shape
        use_cuda = self.device.startswith("cuda")

        def _run_blocks(use_fp16: bool) -> torch.Tensor:
            mem_states = model.init_memory_states(bsz, inp.device)
            doc_boundary = (inp == cfg.doc_token_id).any(dim=1).float()
            has_mid = bool(((inp == cfg.h2_token_id) | (inp == cfg.table_token_id)).any().item())
            has_low = bool(((inp == cfg.h1_token_id) | (inp == cfg.doc_token_id)).any().item())
            pos = torch.arange(0, max_t, device=inp.device, dtype=torch.long).unsqueeze(0)

            if use_fp16 and use_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    x = model.drop(model.tok_emb(inp) + model.pos_emb(pos))
                    for idx, blk in enumerate(model.blocks):
                        x, _ = blk(x, mem_states[idx], doc_boundary, has_mid, has_low, eta_scale=0.0)
                    h = model.ln_f(x)
            else:
                x = model.drop(model.tok_emb(inp) + model.pos_emb(pos))
                for idx, blk in enumerate(model.blocks):
                    x, _ = blk(x, mem_states[idx], doc_boundary, has_mid, has_low, eta_scale=0.0)
                h = model.ln_f(x)
            return h.to(dtype=torch.float32)

        with torch.inference_mode():
            hidden = _run_blocks(use_fp16=use_cuda)
            if use_cuda and not torch.isfinite(hidden).all():
                hidden = _run_blocks(use_fp16=False)

            # Remove learned LayerNorm affine bias (weight-derived, zero data leakage) to reduce LM anisotropy
            if model.ln_f.bias is not None:
                hidden = hidden - model.ln_f.bias.detach().to(dtype=torch.float32)
            return hidden

    def _forward_struct_hope_batch(
        self,
        batch_texts: Sequence[str],
        max_length: int,
    ) -> np.ndarray:
        """
        Extract L2-normalized FP32 neural representations `[B, 384]` directly from frozen `StructHOPE`.

        Shapes:
          - input_ids: [B, T] (right-padded with `<PAD>`, `T <= min(max_length, cfg.max_seq_len)`)
          - mask:      [B, T, 1] float32 (1.0 on real tokens, 0.0 on `<PAD>`)
          - hidden:    [B, T, 384] (`tok_emb + pos_emb -> blocks(eta_scale=0.0) -> ln_f`)
          - pooled:    [B, 384] FP32 masked mean-pooled & L2-normalized
        """
        assert self._model is not None and self._tokenizer is not None and self._cfg is not None
        cfg = self._cfg
        tok = self._tokenizer

        eff_max = max(1, min(int(max_length), int(cfg.max_seq_len)))
        ids_list: List[List[int]] = []
        max_t = 1
        for text in batch_texts:
            ids = tok.encode(text)[:eff_max]
            if not ids:
                ids = [tok.eos_id]
            ids_list.append(ids)
            if len(ids) > max_t:
                max_t = len(ids)

        bsz = len(ids_list)
        inp = torch.full((bsz, max_t), tok.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((bsz, max_t, 1), dtype=torch.float32, device=self.device)
        for b, ids in enumerate(ids_list):
            n_tok = len(ids)
            inp[b, :n_tok] = torch.tensor(ids, dtype=torch.long, device=self.device)
            mask[b, :n_tok, 0] = 1.0

        with torch.inference_mode():
            hidden = self._run_struct_hope_hidden(inp)  # [B, T, D]
            summed = (hidden * mask).sum(dim=1)  # [B, D]
            counts = mask.sum(dim=1).clamp(min=1e-9)  # [B, 1]
            pooled = summed / counts  # [B, D]
            pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)  # [B, D]
            return pooled.detach().cpu().numpy().astype(np.float32, copy=False)

    def encode_token_hidden_states(
        self,
        texts: Sequence[str],
        max_length: int = HOMEGROWN_MAX_LENGTH,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, List[List[Tuple[int, int]]]]:
        """
        Extract per-token L2-normalized FP32 hidden states from frozen `StructHOPE` WITHOUT pooling.

        Returns:
          - hidden_np:  np.ndarray `[B, T, 384]` float32 (L2-normalized per real token, 0.0 on `<PAD>`)
          - mask_np:    np.ndarray `[B, T]` float32 (`1.0` on real tokens, `0.0` on `<PAD>`)
          - char_spans: List[List[Tuple[int, int]]] of length `B`; entry `b` has length `real_len`
                        with clamped `(char_start, char_end)` offsets directly into `texts[b]`.
        """
        self.ensure_loaded()
        assert self._model is not None and self._tokenizer is not None and self._cfg is not None

        n = len(texts)
        if n == 0:
            return (
                np.zeros((0, 1, self.dim), dtype=np.float32),
                np.zeros((0, 1), dtype=np.float32),
                [],
            )
        if not is_torch_main_thread():
            return run_on_torch_thread(
                self.encode_token_hidden_states,
                texts,
                max_length=max_length,
                batch_size=batch_size,
            )

        tok = self._tokenizer
        eff_max = max(1, min(int(max_length), int(self._cfg.max_seq_len)))

        ids_list: List[List[int]] = []
        char_spans: List[List[Tuple[int, int]]] = []
        real_lens: List[int] = []
        global_max_t = 1

        for raw in texts:
            s = raw or ""
            slen = len(s)
            if not s.strip():
                ids_list.append([tok.eos_id])
                char_spans.append([])
                real_lens.append(0)
                continue
            enc = tok.tokenizer.encode(s)
            ids = list(enc.ids)[:eff_max]
            raw_offsets = list(enc.offsets)[:eff_max]
            if not ids:
                ids_list.append([tok.eos_id])
                char_spans.append([])
                real_lens.append(0)
                continue
            spans_b: List[Tuple[int, int]] = []
            for cs, ce in raw_offsets:
                cs_c = max(0, min(int(cs), slen))
                ce_c = max(cs_c, min(int(ce), slen))
                spans_b.append((cs_c, ce_c))
            ids_list.append(ids)
            char_spans.append(spans_b)
            n_tok = len(ids)
            real_lens.append(n_tok)
            if n_tok > global_max_t:
                global_max_t = n_tok

        hidden_out = np.zeros((n, global_max_t, self.dim), dtype=np.float32)
        mask_out = np.zeros((n, global_max_t), dtype=np.float32)
        bs = max(1, int(batch_size))

        with self._infer_lock, torch.inference_mode():
            for start in range(0, n, bs):
                end = min(start + bs, n)
                sub_ids = ids_list[start:end]
                sub_lens = real_lens[start:end]
                sub_max_t = max(1, max(len(x) for x in sub_ids))
                cur_b = end - start

                inp = torch.full((cur_b, sub_max_t), tok.pad_id, dtype=torch.long, device=self.device)
                mask = torch.zeros((cur_b, sub_max_t), dtype=torch.float32, device=self.device)
                for loc_i, (ids_b, rlen) in enumerate(zip(sub_ids, sub_lens)):
                    inp[loc_i, : len(ids_b)] = torch.tensor(ids_b, dtype=torch.long, device=self.device)
                    if rlen > 0:
                        mask[loc_i, :rlen] = 1.0

                h = self._run_struct_hope_hidden(inp)  # [cur_b, sub_max_t, D]
                h = F.normalize(h, p=2, dim=-1, eps=1e-12) * mask.unsqueeze(-1)
                hidden_out[start:end, :sub_max_t, :] = h.detach().cpu().numpy().astype(np.float32, copy=False)
                mask_out[start:end, :sub_max_t] = mask.detach().cpu().numpy().astype(np.float32, copy=False)

        return hidden_out, mask_out, char_spans

    def encode_raw_embeddings(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        max_length: int = HOMEGROWN_MAX_LENGTH,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode texts into unified 384-d homegrown vectors:
          `L2Norm(alpha * struct_hope_vec + (1 - alpha) * local_hash_vec)`

        Returns:
            np.ndarray of shape `[len(texts), self.dim]` (float32). Blank strings map to zero vectors.
        """
        self.ensure_loaded()
        n = len(texts)
        out = np.zeros((n, self.dim), dtype=np.float32)
        if n == 0:
            return out

        valid_indices: List[int] = []
        valid_texts: List[str] = []
        for idx, t in enumerate(texts):
            s = (t or "").strip()
            if s:
                valid_indices.append(idx)
                valid_texts.append(s)

        if not valid_texts:
            return out
        if not is_torch_main_thread():
            return run_on_torch_thread(
                self.encode_raw_embeddings,
                texts,
                batch_size=batch_size,
                max_length=max_length,
                normalize=normalize,
            )

        bs = max(1, int(batch_size))
        alpha = self.fusion_alpha
        beta = 1.0 - alpha

        with self._infer_lock:
            for start in range(0, len(valid_texts), bs):
                sub_texts = valid_texts[start : start + bs]
                sub_idx = valid_indices[start : start + bs]
                hope_vecs = self._forward_struct_hope_batch(sub_texts, max_length=max_length)
                if alpha >= 1.0:
                    fused = hope_vecs
                else:
                    hash_vecs = _encode_local_hash_batch(sub_texts, dim=self.dim)
                    fused = alpha * hope_vecs + beta * hash_vecs
                if normalize:
                    norms = np.linalg.norm(fused, axis=1, keepdims=True)
                    fused = fused / np.clip(norms, 1e-12, None)
                out[sub_idx] = fused.astype(np.float32, copy=False)
        return out

    def _ensure_head1_loaded(self) -> Any:
        """Lazily load optional Head 1 (`ContrastiveProjectionHead`) from `heads.pt` on CPU (<0.3ms/query)."""
        ckpt = _resolve_unified_heads_ckpt()
        if not ckpt.is_file():
            return None
        try:
            sig = (str(ckpt.resolve()), int(ckpt.stat().st_mtime_ns))
        except OSError:
            return None
        if self._head1_ckpt_sig == sig:
            return self._head1
        if not is_torch_main_thread():
            return run_on_torch_thread(self._ensure_head1_loaded)

        with self._head1_lock:
            if self._head1_ckpt_sig == sig:
                return self._head1
            try:
                payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
                sd = payload.get("state_dict") or {}
                c_prefix = "contrastive_head."
                c_sd = {k[len(c_prefix) :]: v for k, v in sd.items() if k.startswith(c_prefix)}
                if not c_sd:
                    self._head1 = None
                    self._head1_ckpt_sig = sig
                    return None
                from src.unified_encoder.model import ContrastiveProjectionHead

                cfg = payload.get("config") or {}
                head1 = ContrastiveProjectionHead(
                    embed_dim=int(cfg.get("embed_dim", self.dim)),
                    hidden_dim=int(cfg.get("contrastive_hidden_dim", 512)),
                    dropout=float(cfg.get("contrastive_dropout", 0.10)),
                )
                head1.load_state_dict(c_sd, strict=True)
                head1.to("cpu")
                head1.eval()
                for param in head1.parameters():
                    param.requires_grad_(False)
                self._head1 = head1
                self._head1_ckpt_sig = sig
                return self._head1
            except Exception:
                self._head1 = None
                self._head1_ckpt_sig = sig
                return None

    def is_head1_contrastive_active(self) -> bool:
        """Return True iff Head 1 contrastive projection is enabled via env AND loaded from checkpoint."""
        if not _is_head1_env_enabled():
            return False
        return self._ensure_head1_loaded() is not None

    def _apply_head1_if_enabled(self, vecs: np.ndarray) -> np.ndarray:
        """Apply optional FP32 Head 1 projection `[N, 384] -> [N, 384]` when enabled (thread-safe, <0.3ms)."""
        if vecs.shape[0] == 0 or not _is_head1_env_enabled():
            return vecs
        head1 = self._ensure_head1_loaded()
        if head1 is None:
            return vecs
        if not is_torch_main_thread():
            return run_on_torch_thread(self._apply_head1_if_enabled, vecs)
        with torch.inference_mode():
            x_t = torch.from_numpy(np.ascontiguousarray(vecs, dtype=np.float32))
            z_t = head1(x_t)  # [N, 384]
            return z_t.numpy().astype(np.float32, copy=False)

    def encode_queries(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        max_length: int = HOMEGROWN_MAX_LENGTH,
    ) -> np.ndarray:
        """Encode queries -> `[N, 384]` L2-normalized float32 homegrown embeddings (with optional Head 1)."""
        raw = self.encode_raw_embeddings(texts, batch_size=batch_size, max_length=max_length, normalize=True)
        return self._apply_head1_if_enabled(raw)

    def encode_query(self, text: str, max_length: int = HOMEGROWN_MAX_LENGTH) -> np.ndarray:
        """Encode a single query -> `(384,)` L2-normalized float32 homegrown embedding."""
        return self.encode_queries([text], batch_size=1, max_length=max_length)[0]

    def encode_passages(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        max_length: int = HOMEGROWN_MAX_LENGTH,
    ) -> np.ndarray:
        """Encode passages -> `[N, 384]` L2-normalized float32 homegrown embeddings (with optional Head 1)."""
        raw = self.encode_raw_embeddings(texts, batch_size=batch_size, max_length=max_length, normalize=True)
        return self._apply_head1_if_enabled(raw)

    def info(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "arch": self._arch,
            "checkpoint_path": str(self.checkpoint_path),
            "tokenizer_path": str(self.tokenizer_path),
            "device": self.device,
            "dim": self.dim,
            "max_length": self.max_length,
            "fusion_alpha": self.fusion_alpha,
            "loaded": self._model is not None,
            "head1_contrastive_active": self.is_head1_contrastive_active(),
            "homegrown_100pct": True,
            "external_pretrained_models": [],
            "zero_llm": True,
        }


def get_homegrown_encoder(
    checkpoint_path: Optional[Union[str, Path]] = None,
    tokenizer_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
    fusion_alpha: Optional[float] = None,
) -> StructHopeHomegrownEncoder:
    """Return the thread-safe singleton `StructHopeHomegrownEncoder`."""
    return StructHopeHomegrownEncoder.get_instance(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=device,
        fusion_alpha=fusion_alpha,
    )
