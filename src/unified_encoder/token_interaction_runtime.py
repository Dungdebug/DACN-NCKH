"""
Struct-HOPE AI v8.0 — Cached FP16 Token-Level Interaction Runtime
(`Head 7A Salience MaxSim` + `Head 7B Bidirectional Q<->P Cross-Attention` +
 `Head 3 v4 6-Signal Sufficiency` + `Head 5 v2 Biaffine Multi-Span` + `Head 6 v6 Clause NLI`).

100% Homegrown, Zero-LLM, Offline Air-Gap, Thread-Safe, SHA-256 Bundle-Isolated.
Caches projected passage token states `(p_ctx_fp16 [L_p, 128], p_64_fp16 [L_p, 64], char_spans)`
so query-time MaxSim takes ~1 ms and Cross-Attention + H3v4/H5v2/H6v6 takes ~6-10 ms on GTX 1650 Ti.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from src.unified_encoder.model import (
    POLARITY_LABELS,
    extract_pair_lexical_features,
    extract_polarity_features,
)
from src.unified_encoder.token_interaction import (
    SUFFICIENCY_SIGNALS,
    TokenInteractionSuite,
    decode_multispan_from_outputs,
)
from webapp.neural_encoder import StructHopeHomegrownEncoder
from webapp.torch_guard import is_torch_main_thread, run_on_torch_thread


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_V8_TOKEN_CKPT = ROOT / "checkpoints" / "unified_zero_llm_v8" / "token_interaction_v8.pt"


def _sha256_prefix(p: Path) -> str:
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


class TokenInteractionRuntime:
    """Thread-safe singleton runtime wrapping trained `TokenInteractionSuite` + frozen VI50-SFT backbone."""

    _instances: Dict[Tuple[str, str], "TokenInteractionRuntime"] = {}
    _lock = threading.Lock()
    _MAX_PASSAGE_CACHE = 4096

    def __init__(self, checkpoint_path: Path, device: Optional[str] = None) -> None:
        self.checkpoint_path = checkpoint_path.resolve()
        dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev_str)

        payload = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        self.meta: Dict[str, Any] = payload
        self.manifest: Dict[str, Any] = payload.get("bundle_manifest") or {}

        bb_rel = self.manifest.get("backbone_path") or "checkpoints/struct_hope_vi50_sft/best.pt"
        tok_rel = self.manifest.get("tokenizer_path") or ".research/bilingual_100m_vi50/data/bpe_8k_struct.json"
        bb_path = (ROOT / bb_rel).resolve()
        tok_path = (ROOT / tok_rel).resolve()

        # Strict SHA-256 bundle compatibility guard!
        exp_bb = str(self.manifest.get("backbone_sha256") or "")
        exp_tok = str(self.manifest.get("tokenizer_sha256") or "")
        cur_bb = _sha256_prefix(bb_path)
        cur_tok = _sha256_prefix(tok_path)
        if exp_bb and cur_bb and exp_bb != cur_bb:
            raise RuntimeError(f"v8 Bundle mismatch: expected backbone {exp_bb}, got {cur_bb}")
        if exp_tok and cur_tok and exp_tok != cur_tok:
            raise RuntimeError(f"v8 Bundle mismatch: expected tokenizer {exp_tok}, got {cur_tok}")

        self.encoder = StructHopeHomegrownEncoder(
            checkpoint_path=bb_path,
            tokenizer_path=tok_path,
            device=str(self.device),
            fusion_alpha=1.0,
        )
        cfg = payload.get("config") or {}
        self.suite = TokenInteractionSuite(**cfg)
        self.suite.load_state_dict(payload["state_dict"], strict=True)
        self.suite.to(self.device)
        self.suite.eval()
        for p in self.suite.parameters():
            p.requires_grad_(False)

        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        # Cached FP16 passage states on CPU: key -> (p_ctx_fp16 [L, 128], p_64_fp16 [L, 64], char_spans)
        self._p_cache: "OrderedDict[str, Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]" = OrderedDict()

    @classmethod
    def resolve_checkpoint(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> Path:
        if checkpoint_path is not None:
            return Path(checkpoint_path)
        env_p = os.environ.get("V8_TOKEN_INTERACTION_CKPT", "").strip()
        return Path(env_p) if env_p else DEFAULT_V8_TOKEN_CKPT

    @classmethod
    def is_enabled(cls, checkpoint_path: Optional[Union[str, Path]] = None) -> bool:
        raw = os.environ.get("USE_HEAD7_TOKEN_INTERACTION", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        return cls.resolve_checkpoint(checkpoint_path).is_file()

    @classmethod
    def get_instance(
        cls,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> Optional["TokenInteractionRuntime"]:
        if not cls.is_enabled(checkpoint_path):
            return None
        ckpt = cls.resolve_checkpoint(checkpoint_path)
        dev_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        key = (str(ckpt.resolve()), dev_str)
        inst = cls._instances.get(key)
        if inst is not None:
            return inst
        if not is_torch_main_thread():
            return run_on_torch_thread(cls.get_instance, checkpoint_path, device)
        with cls._lock:
            inst = cls._instances.get(key)
            if inst is None:
                try:
                    inst = cls(ckpt, device=dev_str)
                    cls._instances[key] = inst
                except Exception:
                    if os.environ.get("STRICT_EVAL_FAIL_FAST", "0").strip() == "1":
                        raise
                    return None
            return inst

    def _get_or_encode_passages(
        self, texts: Sequence[str], max_p_len: int = 160
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]:
        norm_keys = [(t or "").strip()[:1200] for t in texts]
        missing_idx: List[int] = []
        missing_texts: List[str] = []
        cached_rows: List[Optional[Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]]] = [None] * len(texts)

        with self._cache_lock:
            for i, k in enumerate(norm_keys):
                hit = self._p_cache.get(k)
                if hit is not None:
                    self._p_cache.move_to_end(k)
                    cached_rows[i] = hit
                else:
                    missing_idx.append(i)
                    missing_texts.append(k)

        if missing_texts:
            with self._infer_lock, torch.inference_mode():
                hidden_np, mask_np, spans_batch = self.encoder.encode_token_hidden_states(
                    missing_texts, max_length=max_p_len, batch_size=32
                )
                hidden_t = torch.from_numpy(hidden_np).to(self.device)
                mask_t = torch.from_numpy(mask_np).to(self.device)
                p_ctx, p_64 = self.suite.encode_bi_tokens(hidden_t, mask_t)
            with self._cache_lock:
                for loc_i, orig_i in enumerate(missing_idx):
                    vlen = max(1, min(int(mask_np[loc_i].sum()), p_ctx.shape[1]))
                    row = (
                        p_ctx[loc_i, :vlen].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                        p_64[loc_i, :vlen].detach().to(device="cpu", dtype=torch.float16).contiguous(),
                        spans_batch[loc_i][:vlen],
                    )
                    cached_rows[orig_i] = row
                    k = norm_keys[orig_i]
                    self._p_cache[k] = row
                    self._p_cache.move_to_end(k)
                    while len(self._p_cache) > self._MAX_PASSAGE_CACHE:
                        self._p_cache.popitem(last=False)

        # Pad batch to max length in this batch
        B = len(cached_rows)
        L_max = max(r[0].shape[0] for r in cached_rows if r is not None)
        d_ctx = cached_rows[0][0].shape[1]
        d_64 = cached_rows[0][1].shape[1]
        p_ctx_b = torch.zeros((B, L_max, d_ctx), dtype=torch.float32)
        p_64_b = torch.zeros((B, L_max, d_64), dtype=torch.float32)
        p_mask_b = torch.zeros((B, L_max), dtype=torch.float32)
        spans_out: List[List[Tuple[int, int]]] = []
        for i, row in enumerate(cached_rows):
            assert row is not None
            n = row[0].shape[0]
            p_ctx_b[i, :n] = row[0].float()
            p_64_b[i, :n] = row[1].float()
            p_mask_b[i, :n] = 1.0
            raw_t = texts[i] or ""
            lead = len(raw_t) - len(raw_t.lstrip())
            if lead > 0:
                spans_out.append([(s + lead, e + lead) if e > s else (0, 0) for s, e in row[2]])
            else:
                spans_out.append(row[2])

        return (
            p_ctx_b.to(self.device, non_blocking=True),
            p_64_b.to(self.device, non_blocking=True),
            p_mask_b.to(self.device, non_blocking=True),
            spans_out,
        )

    def _encode_query(self, query: str, max_q_len: int = 48) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._infer_lock, torch.inference_mode():
            qh_np, qm_np, _ = self.encoder.encode_token_hidden_states([query], max_length=max_q_len, batch_size=1)
            qh = torch.from_numpy(qh_np).to(self.device)
            qm = torch.from_numpy(qm_np).to(self.device)
            q_ctx, q_64, q_w = self.suite.encode_query_tokens(qh, qm)
        return q_ctx, q_64, q_w, qm

    def score_maxsim_batch(self, query: str, passages: Sequence[str]) -> List[Dict[str, Any]]:
        """Fast (~1 ms cached) Head 7A Salience MaxSim reranking for top 16-32 candidates."""
        if not passages:
            return []
        if not is_torch_main_thread():
            return run_on_torch_thread(self.score_maxsim_batch, query, passages)
        q_ctx, q_64, q_w, qm = self._encode_query(query)
        _, p_64, pm, _ = self._get_or_encode_passages(passages)
        B = len(passages)
        with self._infer_lock, torch.inference_mode():
            w_ms, stats, _ = self.suite.maxsim.score_projected(
                q_64.expand(B, -1, -1), q_w.expand(B, -1), qm.expand(B, -1), p_64, pm
            )
        ms_list = w_ms.cpu().tolist()
        st_list = stats.cpu().tolist()
        return [
            {
                "maxsim": round(float(ms_list[i]), 4),
                "min_salient_sim": round(float(st_list[i][2]), 4),
                "low_match_frac": round(float(st_list[i][5]), 4),
                "stats": [round(float(v), 4) for v in st_list[i]],
            }
            for i in range(B)
        ]

    def verify_and_extract_batch(
        self,
        query: str,
        passages: Sequence[str],
        *,
        run_span: bool = True,
        run_nli: bool = False,
        use_structural_nli: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Jointly executes Head 7B Cross-Attention + Head 3 v4 6-Signal Sufficiency
        + Head 5 v2 Biaffine Multi-Span + Head 6 v6 Clause NLI in ONE batched GPU pass!
        """
        if not passages:
            return []
        if not is_torch_main_thread():
            return run_on_torch_thread(
                self.verify_and_extract_batch,
                query,
                passages,
                run_span=run_span,
                run_nli=run_nli,
                use_structural_nli=use_structural_nli,
            )

        q_ctx, q_64, q_w, qm = self._encode_query(query)
        p_ctx, p_64, pm, spans_batch = self._get_or_encode_passages(passages)
        B = len(passages)
        lex_t = torch.tensor(
            [extract_pair_lexical_features(query, p) for p in passages],
            device=self.device,
            dtype=torch.float32,
        )
        pol_t = (
            torch.tensor(
                [extract_polarity_features(query, p) for p in passages],
                device=self.device,
                dtype=torch.float32,
            )
            if run_nli
            else None
        )

        with self._infer_lock, torch.inference_mode():
            out = self.suite.forward_pair(
                q_ctx.expand(B, -1, -1),
                q_64.expand(B, -1, -1),
                q_w.expand(B, -1),
                qm.expand(B, -1),
                p_ctx,
                p_64,
                pm,
                lex_feats=lex_t,
                pol_feats=pol_t,
                run_sufficiency=True,
                run_span=run_span,
                run_nli=run_nli,
                use_structural_nli=use_structural_nli,
            )
            suff_probs = torch.sigmoid(out["sufficiency_logits"]).cpu().tolist()
            ms_scores = out["maxsim_score"].cpu().tolist()
            ms_stats = out["maxsim_stats"].cpu().tolist()
            nli_probs = torch.softmax(out["nli_logits"], dim=-1).cpu().tolist() if run_nli else None

        results: List[Dict[str, Any]] = []
        for i in range(B):
            sp_dict = {name: round(float(suff_probs[i][k]), 4) for k, name in enumerate(SUFFICIENCY_SIGNALS)}
            row: Dict[str, Any] = {
                "maxsim": round(float(ms_scores[i]), 4),
                "min_salient_sim": round(float(ms_stats[i][2]), 4),
                "sufficiency": sp_dict,
            }
            if run_span:
                sp_out = out["span"]
                row["multispan"] = decode_multispan_from_outputs(
                    passages[i] or "",
                    spans_batch[i],
                    sp_out["start_logits"][i].cpu(),
                    sp_out["end_logits"][i].cpu(),
                    sp_out["bio_logits"][i].cpu(),
                    float(sp_out["null_logit"][i].item()),
                    span_matrix=sp_out["span_matrix"][i].cpu() if "span_matrix" in sp_out else None,
                )
            if run_nli and nli_probs is not None:
                pv = nli_probs[i]
                best_k = int(max(range(3), key=lambda k: pv[k]))
                row["nli"] = {
                    "label": POLARITY_LABELS[best_k],
                    "confidence": round(float(pv[best_k]), 4),
                    "probs": {POLARITY_LABELS[k]: round(float(pv[k]), 4) for k in range(3)},
                }
            results.append(row)
        return results
