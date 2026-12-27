"""
GPU Training & Calibration Pipeline for 100% Homegrown AI v3.0 Multi-Task Heads (`UnifiedZeroLLMHeads` v3 — 5 Heads).

Trains across multiple deterministic seeds (default: 42, 123, 2026) on frozen 100% homegrown
`StructHopeHomegrownEncoder` (`checkpoints/struct_hope_sft/best.pt` + `embed_text_local`):
  - Head 1 v3 (`ContrastiveProjectionHead`, 384->768->384): symmetric InfoNCE + hard-negative margin retrieval projection
  - Head 2    (`StructureClassifierHead`, 396->128->6): 6-class document line structure classifier (raw frozen embeddings)
  - Head 3 v3 (`SentenceRefusalHead`, 1540->384->96->2): relevance + refusal verification gate (Head-1 embeddings)
    with Chunk & Sentence-Span Pairwise Margin Ranking Loss and separate `[T_rel, T_ans]` temperature calibration
  - Head 4 v3 (`DocRouterHead`, 1160->256->64->1): coarse-to-fine SA-CMS Level-3 document router on harder K=20 episodes
    with Listwise CE + BCE loss and calibrated temperature
  - Head 5    (`AnswerSpanHead`, 1536->256->ResConv1d(3)->2): extractive sub-span pointer over frozen Struct-HOPE
    token hidden states conditioned on Head-1 query vectors with calibrated temperature

Outputs:
  - Checkpoint: `checkpoints/unified_zero_llm/heads.pt` (`format_version: 3`, < 10 MB)
  - Train log:  `.research/heads_train_log.json` (per-seed metrics, mean +/- std, peak VRAM, leakage audit)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.unified_encoder.dataset_builder import (
    REPO_ROOT,
    ContrastiveSample,
    DocRouterEpisode,
    PairSample,
    PolaritySample,
    SpanSample,
    StructureSample,
    build_datasets,
    mine_oos_hard_negatives,
)
from src.unified_encoder.model import (
    NUM_POLARITY_LABELS,
    NUM_STRUCTURE_LABELS,
    POLARITY_LABELS,
    STRUCTURE_LABELS,
    UnifiedZeroLLMHeads,
    decode_answer_span_from_logits,
    extract_doc_router_features,
    extract_polarity_features,
    normalize_vi_ascii,
    set_deterministic_seed,
)
from webapp.neural_encoder import (
    HOMEGROWN_MAX_LENGTH,
    StructHopeHomegrownEncoder,
    get_homegrown_encoder,
)


# ---------------------------------------------------------------------------
# Pure-NumPy deterministic evaluation metrics (zero external metric deps)
# ---------------------------------------------------------------------------

def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, Any]:
    num_classes = len(labels)
    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    supports: List[int] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        sup = int(np.sum(y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[labels[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        if sup > 0:
            f1s.append(f1)
            supports.append(sup)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = (
        float(np.sum([f * s for f, s in zip(f1s, supports)]) / max(sum(supports), 1))
        if supports
        else 0.0
    )
    acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
    }


def compute_binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_refusal_metrics(
    ans_true: np.ndarray,
    ans_prob: np.ndarray,
    threshold: float,
    pair_types: Sequence[str] = (),
) -> Dict[str, Any]:
    pred_ans = (ans_prob >= threshold).astype(np.int64)
    ans_stats = compute_binary_f1(ans_true, pred_ans)

    ref_true = (ans_true == 0).astype(np.int64)
    ref_pred = (pred_ans == 0).astype(np.int64)
    ref_stats = compute_binary_f1(ref_true, ref_pred)

    n_unans = int(np.sum(ans_true == 0))
    n_ans = int(np.sum(ans_true == 1))
    far = float(np.sum((ans_true == 0) & (pred_ans == 1)) / max(n_unans, 1))
    frr = float(np.sum((ans_true == 1) & (pred_ans == 0)) / max(n_ans, 1))

    oos_far = None
    if pair_types:
        oos_mask = np.array([pt == "neg_oos_hard" for pt in pair_types], dtype=bool)
        if np.any(oos_mask):
            oos_far = round(float(np.mean(pred_ans[oos_mask] == 1)), 4)

    out: Dict[str, Any] = {
        "refusal_threshold": round(float(threshold), 4),
        "refusal_accuracy": ans_stats["accuracy"],
        "refusal_f1": ref_stats["f1"],
        "refusal_precision": ref_stats["precision"],
        "refusal_recall": ref_stats["recall"],
        "answerable_f1": ans_stats["f1"],
        "far": round(far, 4),
        "frr": round(frr, 4),
    }
    if oos_far is not None:
        out["oos_hard_far"] = oos_far
    return out


def compute_sentence_span_metrics(
    pairs: Sequence[PairSample],
    ans_prob: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate sentence-level answer-span selection on query-shared `*_sent_pos_ans`
    vs `*_sent_neg_same_para` pairs:
      - `sent_ans_acc1`: fraction of queries where max(ans_p(pos_sent)) > max(ans_p(neg_same_para_sents))
      - `sent_ans_mrr` : mean reciprocal rank of top pos_sent among same-paragraph candidates
    Broken down by overall, VI (`vi_*`), and EN (`en_*`).
    """
    grouped: Dict[Tuple[str, str], Dict[str, List[int]]] = defaultdict(lambda: {"pos": [], "neg": []})
    for idx, p in enumerate(pairs):
        if p.pair_type.endswith("_sent_pos_ans"):
            grouped[(p.lang, p.query)]["pos"].append(idx)
        elif p.pair_type.endswith("_sent_neg_same_para"):
            grouped[(p.lang, p.query)]["neg"].append(idx)

    def _agg(rows: List[Tuple[float, float, float]]) -> Dict[str, Any]:
        if not rows:
            return {"query_count": 0, "acc1": 0.0, "mrr": 0.0, "margin_mean": 0.0}
        arr = np.asarray(rows, dtype=np.float64)
        return {
            "query_count": int(len(rows)),
            "acc1": round(float(np.mean(arr[:, 0])), 4),
            "mrr": round(float(np.mean(arr[:, 1])), 4),
            "margin_mean": round(float(np.mean(arr[:, 2])), 4),
        }

    all_rows: List[Tuple[float, float, float]] = []
    lang_rows: Dict[str, List[Tuple[float, float, float]]] = {"vi": [], "en": []}

    for (lang, _q), buckets in grouped.items():
        pos_ids = buckets["pos"]
        neg_ids = buckets["neg"]
        if not pos_ids or not neg_ids:
            continue
        max_pos = max(float(ans_prob[i]) for i in pos_ids)
        neg_vals = [float(ans_prob[j]) for j in neg_ids]
        max_neg = max(neg_vals)
        hit = 1.0 if max_pos > max_neg else 0.0
        # Conservative tie-breaking: negatives >= max_pos rank ahead of positive
        rank = 1 + sum(1 for nv in neg_vals if nv >= max_pos)
        rr = 1.0 / float(rank)
        margin = max_pos - max_neg
        rec = (hit, rr, margin)
        all_rows.append(rec)
        if lang in lang_rows:
            lang_rows[lang].append(rec)

    overall = _agg(all_rows)
    vi_m = _agg(lang_rows["vi"])
    en_m = _agg(lang_rows["en"])
    return {
        "sent_ans_query_count": overall["query_count"],
        "sent_ans_acc1": overall["acc1"],
        "sent_ans_mrr": overall["mrr"],
        "sent_ans_margin_mean": overall["margin_mean"],
        "vi_sent_ans_acc1": vi_m["acc1"],
        "vi_sent_ans_mrr": vi_m["mrr"],
        "vi_sent_ans_query_count": vi_m["query_count"],
        "en_sent_ans_acc1": en_m["acc1"],
        "en_sent_ans_mrr": en_m["mrr"],
        "en_sent_ans_query_count": en_m["query_count"],
        "by_language": {
            "vi": vi_m,
            "en": en_m,
        },
    }


# ---------------------------------------------------------------------------
# Master Raw Embedding Table (frozen backbone encoded ONCE across all 4 heads)
# ---------------------------------------------------------------------------

class RawEmbeddingTable:
    """Encodes all unique strings ONCE with frozen `encode_raw_embeddings` and supports fast Head-1 projection."""

    def __init__(self, texts: Sequence[str], vecs: np.ndarray) -> None:
        self.text_to_idx: Dict[str, int] = {t: i for i, t in enumerate(texts)}
        self.raw_vecs: np.ndarray = vecs.astype(np.float32, copy=False)  # [V, 384]

    @classmethod
    def build(
        cls,
        encoder: StructHopeHomegrownEncoder,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        max_length: int = HOMEGROWN_MAX_LENGTH,
    ) -> "RawEmbeddingTable":
        unique_texts: List[str] = []
        seen: Dict[str, int] = {}
        for t in texts:
            if t not in seen:
                seen[t] = len(unique_texts)
                unique_texts.append(t)
        # Sort by length before batching to minimize causal padding waste (mathematically identical)
        order = sorted(range(len(unique_texts)), key=lambda i: len(unique_texts[i]))
        sorted_texts = [unique_texts[i] for i in order]
        sorted_vecs = encoder.encode_raw_embeddings(
            sorted_texts,
            batch_size=batch_size,
            max_length=max_length,
            normalize=True,
        )
        vecs = np.empty_like(sorted_vecs)
        for pos, orig_i in enumerate(order):
            vecs[orig_i] = sorted_vecs[pos]
        return cls(unique_texts, vecs)

    def indices(self, texts: Sequence[str]) -> np.ndarray:
        return np.fromiter((self.text_to_idx[t] for t in texts), dtype=np.int64, count=len(texts))

    def lookup_raw(self, texts: Sequence[str]) -> np.ndarray:
        return self.raw_vecs[self.indices(texts)]

    def project_all_head1(
        self,
        model: UnifiedZeroLLMHeads,
        device: torch.device,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Project all cached raw vectors `[V, 384]` through frozen Head 1 -> `[V, 384]` float32."""
        model.contrastive_head.eval()
        n = self.raw_vecs.shape[0]
        out = np.empty_like(self.raw_vecs)
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x_t = torch.from_numpy(self.raw_vecs[start:end]).to(device=device, dtype=torch.float32)
                z_t = model.project_contrastive(x_t)
                out[start:end] = z_t.cpu().numpy()
        return out


# ---------------------------------------------------------------------------
# Head 1: Contrastive Projection Head (Symmetric InfoNCE + Hard-Neg Margin)
# ---------------------------------------------------------------------------

def _eval_contrastive_split(
    q_vecs: np.ndarray,
    pos_vecs: np.ndarray,
    hneg_vecs: np.ndarray,
    doc_ids: Sequence[str],
) -> Dict[str, float]:
    """Compute pos/neg/wrong-doc cosine, margin, and retrieval MRR@5 on a language val split."""
    n = len(doc_ids)
    if n == 0:
        return {"pos_cos": 0.0, "hard_neg_cos": 0.0, "wrong_doc_cos": 0.0, "margin": 0.0, "mrr_at_5": 0.0}

    pos_cos = np.sum(q_vecs * pos_vecs, axis=1)
    hneg_cos = np.sum(q_vecs * hneg_vecs, axis=1)

    # Full similarity matrix against all positive passages in this val split
    sims = np.matmul(q_vecs, pos_vecs.T)  # [N, N]
    doc_arr = np.asarray(doc_ids)
    same_doc_mask = doc_arr[:, None] == doc_arr[None, :]

    wrong_doc_vals = sims[~same_doc_mask]
    wrong_doc_cos = float(np.mean(wrong_doc_vals)) if wrong_doc_vals.size > 0 else float(np.mean(hneg_cos))

    # Retrieval MRR@5 (deduplicating passages by exact pos_vecs or ranking against full pool)
    mrr_sum = 0.0
    top1_hits = 0
    for i in range(n):
        row = sims[i]
        # Rank descending; any passage from the same gold doc counts as a hit
        order = np.argsort(-row)[:5]
        rr = 0.0
        for rank_idx, j in enumerate(order, start=1):
            if doc_ids[int(j)] == doc_ids[i]:
                rr = 1.0 / rank_idx
                if rank_idx == 1:
                    top1_hits += 1
                break
        mrr_sum += rr

    return {
        "pos_cos": round(float(np.mean(pos_cos)), 4),
        "hard_neg_cos": round(float(np.mean(hneg_cos)), 4),
        "wrong_doc_cos": round(wrong_doc_cos, 4),
        "margin": round(float(np.mean(pos_cos)) - wrong_doc_cos, 4),
        "hard_margin": round(float(np.mean(pos_cos - hneg_cos)), 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "top1_acc": round(top1_hits / n, 4),
    }


def _mine_cross_doc_hard_negs(
    q_vecs: np.ndarray,
    p_vecs: np.ndarray,
    doc_ids: Sequence[str],
) -> np.ndarray:
    """For each sample i, find index j with highest raw cosine where doc_ids[j] != doc_ids[i]."""
    n = len(doc_ids)
    out = np.zeros(n, dtype=np.int64)
    if n <= 1:
        return out
    doc_arr = np.asarray(doc_ids)
    # Chunked matmul to keep peak memory tiny
    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = np.matmul(q_vecs[start:end], p_vecs.T)  # [C, N]
        same_mask = doc_arr[start:end, None] == doc_arr[None, :]
        sims[same_mask] = -1e9
        out[start:end] = np.argmax(sims, axis=1)
    return out


def train_head1_contrastive(
    model: UnifiedZeroLLMHeads,
    train_samples: Sequence[ContrastiveSample],
    val_samples: Sequence[ContrastiveSample],
    emb_table: RawEmbeddingTable,
    *,
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 128,
    lr: float = 2.5e-4,
    weight_decay: float = 0.10,
    tau: float = 0.07,
    margin: float = 0.25,
    anchor_weight: float = 2.0,
    patience: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.contrastive_head.to(device)

    # Separate VI & EN train samples and oversample VI (~3x..5x) so VI and EN stay ~50/50 balanced
    vi_train = [s for s in train_samples if s.lang == "vi"]
    en_train = [s for s in train_samples if s.lang == "en"]
    vi_mult = max(3, min(5, int(round(len(en_train) / max(len(vi_train), 1))))) if en_train else 1
    balanced_train: List[ContrastiveSample] = (vi_train * vi_mult) + en_train

    rng_np = np.random.default_rng(seed)
    perm = rng_np.permutation(len(balanced_train))
    balanced_train = [balanced_train[int(i)] for i in perm]

    tr_q_raw = emb_table.lookup_raw([s.query for s in balanced_train])
    tr_p_raw = emb_table.lookup_raw([s.pos_text for s in balanced_train])
    tr_hn_raw = emb_table.lookup_raw([s.hard_neg_text for s in balanced_train])
    tr_doc_ids = [s.doc_id for s in balanced_train]
    doc_to_int: Dict[str, int] = {}
    tr_doc_int = np.empty(len(tr_doc_ids), dtype=np.int64)
    for i, did in enumerate(tr_doc_ids):
        if did not in doc_to_int:
            doc_to_int[did] = len(doc_to_int)
        tr_doc_int[i] = doc_to_int[did]

    # Also mine top-1 cross-doc raw hard negatives within each language of train split
    tr_cneg_raw = tr_hn_raw.copy()
    for lang_tag in ("vi", "en"):
        idxs = [i for i, s in enumerate(balanced_train) if s.lang == lang_tag]
        if len(idxs) > 10:
            # Deduplicate by (query, pos) to speed up mining
            sub_q = tr_q_raw[idxs]
            sub_p = tr_p_raw[idxs]
            sub_d = [tr_doc_ids[i] for i in idxs]
            mined_local = _mine_cross_doc_hard_negs(sub_q, sub_p, sub_d)
            for loc_i, orig_i in enumerate(idxs):
                tr_cneg_raw[orig_i] = sub_p[int(mined_local[loc_i])]

    # Prepare VI Val & EN Val separately for balanced model selection
    vi_val = [s for s in val_samples if s.lang == "vi"]
    en_val = [s for s in val_samples if s.lang == "en"]

    def _pack_val(items: Sequence[ContrastiveSample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        if not items:
            z = np.zeros((0, emb_table.raw_vecs.shape[1]), dtype=np.float32)
            return z, z, z, []
        return (
            emb_table.lookup_raw([s.query for s in items]),
            emb_table.lookup_raw([s.pos_text for s in items]),
            emb_table.lookup_raw([s.hard_neg_text for s in items]),
            [s.doc_id for s in items],
        )

    vi_vq, vi_vp, vi_vh, vi_vd = _pack_val(vi_val)
    en_vq, en_vp, en_vh, en_vd = _pack_val(en_val)

    raw_vi_metrics = _eval_contrastive_split(vi_vq, vi_vp, vi_vh, vi_vd)
    raw_en_metrics = _eval_contrastive_split(en_vq, en_vp, en_vh, en_vd)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    g = torch.Generator()
    g.manual_seed(seed)
    train_ds = TensorDataset(
        torch.from_numpy(tr_q_raw).float(),
        torch.from_numpy(tr_p_raw).float(),
        torch.from_numpy(tr_hn_raw).float(),
        torch.from_numpy(tr_cneg_raw).float(),
        torch.from_numpy(tr_doc_int).long(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False)

    vi_vq_t = torch.from_numpy(vi_vq).float().to(device)
    vi_vp_t = torch.from_numpy(vi_vp).float().to(device)
    vi_vh_t = torch.from_numpy(vi_vh).float().to(device)
    en_vq_t = torch.from_numpy(en_vq).float().to(device)
    en_vp_t = torch.from_numpy(en_vp).float().to(device)
    en_vh_t = torch.from_numpy(en_vh).float().to(device)

    best_score = -1e9
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    best_vi_m: Dict[str, float] = raw_vi_metrics
    best_en_m: Dict[str, float] = raw_en_metrics
    no_improve = 0
    final_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for bq, bp, bhn, bcn, bdoc in train_loader:
            bq = bq.to(device)
            bp = bp.to(device)
            bhn = bhn.to(device)
            bcn = bcn.to(device)
            bdoc = bdoc.to(device)
            bsz = bq.shape[0]
            if bsz < 2:
                continue

            optimizer.zero_grad(set_to_none=True)
            zq = head(bq)  # [B, 384]
            zp = head(bp)  # [B, 384]
            zhn = head(bhn)  # [B, 384]
            zcn = head(bcn)  # [B, 384]

            # Symmetric InfoNCE with hard negatives & false-negative same-doc masking
            keys = torch.cat([zp, zhn, zcn], dim=0)  # [3B, 384]
            logits_q2p = torch.matmul(zq, keys.T) / tau  # [B, 3B]
            same_doc = (bdoc.unsqueeze(1) == bdoc.unsqueeze(0))  # [B, B]
            eye = torch.eye(bsz, dtype=torch.bool, device=device)
            fn_mask = same_doc & (~eye)
            logits_q2p[:, :bsz] = logits_q2p[:, :bsz].masked_fill(fn_mask, -1e4)

            logits_p2q = torch.matmul(zp, zq.T) / tau  # [B, B]
            logits_p2q = logits_p2q.masked_fill(fn_mask, -1e4)

            targets = torch.arange(bsz, dtype=torch.long, device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits_q2p, targets) + F.cross_entropy(logits_p2q, targets))

            # Explicit Hard-Negative Margin Loss (same-doc + cross-doc hard negatives)
            pos_sim = (zq * zp).sum(dim=-1)
            hn_sim = (zq * zhn).sum(dim=-1)
            cn_sim = (zq * zcn).sum(dim=-1)
            loss_margin = 0.5 * (
                F.relu(margin - pos_sim + hn_sim).mean() + F.relu(margin - pos_sim + cn_sim).mean()
            )
            # Identity-preservation anchor prevents MLP from overwriting unseen entity hash coordinates
            loss_anchor = 0.5 * (
                (1.0 - (zq * bq).sum(dim=-1)).mean() + (1.0 - (zp * bp).sum(dim=-1)).mean()
            )

            loss = loss_nce + 1.0 * loss_margin + anchor_weight * loss_anchor
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 1 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Head 1 grad_norm at epoch {epoch}")
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        head.eval()
        with torch.inference_mode():
            vi_m = (
                _eval_contrastive_split(
                    head(vi_vq_t).cpu().numpy(),
                    head(vi_vp_t).cpu().numpy(),
                    head(vi_vh_t).cpu().numpy(),
                    vi_vd,
                )
                if len(vi_vd) > 0
                else raw_vi_metrics
            )
            en_m = (
                _eval_contrastive_split(
                    head(en_vq_t).cpu().numpy(),
                    head(en_vp_t).cpu().numpy(),
                    head(en_vh_t).cpu().numpy(),
                    en_vd,
                )
                if len(en_vd) > 0
                else raw_en_metrics
            )

        # Balanced bilingual selection score prioritizing MRR@5 + cosine margin on BOTH VI and EN
        # while explicitly penalizing any regression below raw frozen EN/VI MRR@5.
        en_drop_pen = 2.5 * max(0.0, float(raw_en_metrics["mrr_at_5"]) - float(en_m["mrr_at_5"]))
        vi_drop_pen = 2.5 * max(0.0, float(raw_vi_metrics["mrr_at_5"]) - float(vi_m["mrr_at_5"]))
        score = (
            0.40 * vi_m["mrr_at_5"]
            + 0.40 * en_m["mrr_at_5"]
            + 0.10 * vi_m["margin"]
            + 0.10 * en_m["margin"]
            - en_drop_pen
            - vi_drop_pen
        )
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_vi_m = vi_m
            best_en_m = en_m
            final_train_loss = total_loss / max(n_batches, 1)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    return {
        "best_epoch": best_epoch,
        "vi_oversample_mult": vi_mult,
        "train_samples_balanced": len(balanced_train),
        "final_train_loss": round(final_train_loss, 4),
        "res_scale": round(float(head.effective_res_scale().item()), 4),
        "raw_vi_val": raw_vi_metrics,
        "raw_en_val": raw_en_metrics,
        "vi_val": best_vi_m,
        "en_val": best_en_m,
        "vi_mrr_at_5": best_vi_m["mrr_at_5"],
        "en_mrr_at_5": best_en_m["mrr_at_5"],
        "vi_margin": best_vi_m["margin"],
        "en_margin": best_en_m["margin"],
        "en_pos_cos": best_en_m["pos_cos"],
        "en_wrong_doc_cos": best_en_m["wrong_doc_cos"],
    }


# ---------------------------------------------------------------------------
# Head 2: Structure Classifier (on raw frozen embeddings + 12 layout feats)
# ---------------------------------------------------------------------------

def train_head2_structure(
    model: UnifiedZeroLLMHeads,
    train_emb: np.ndarray,
    train_layout: np.ndarray,
    train_y: np.ndarray,
    val_emb: np.ndarray,
    val_layout: np.ndarray,
    val_y: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    patience: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.structure_head.to(device)

    counts = np.bincount(train_y, minlength=NUM_STRUCTURE_LABELS).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_w = (len(train_y) / (NUM_STRUCTURE_LABELS * counts)) ** 0.75
    class_weights = torch.tensor(raw_w / np.mean(raw_w), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    g = torch.Generator()
    g.manual_seed(seed)
    train_ds = TensorDataset(
        torch.from_numpy(train_emb).float(),
        torch.from_numpy(train_layout).float(),
        torch.from_numpy(train_y).long(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    val_emb_t = torch.from_numpy(val_emb).float().to(device)
    val_layout_t = torch.from_numpy(val_layout).float().to(device)

    best_macro_f1 = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for b_emb, b_lay, b_y in train_loader:
            b_emb = b_emb.to(device)
            b_lay = b_lay.to(device)
            b_y = b_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = head(b_emb, b_lay)  # [B, 6]
            loss = criterion(logits, b_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 2 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Head 2 grad_norm at epoch {epoch}")
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(val_emb_t, val_layout_t)
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
        val_m = compute_multiclass_metrics(val_y, val_preds, STRUCTURE_LABELS)
        train_loss = total_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_macro_f1": val_m["macro_f1"], "val_acc": val_m["accuracy"]})

        if val_m["macro_f1"] > best_macro_f1 + 1e-4:
            best_macro_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        val_logits = head(val_emb_t, val_layout_t)
        val_preds = val_logits.argmax(dim=-1).cpu().numpy()
    final_metrics = compute_multiclass_metrics(val_y, val_preds, STRUCTURE_LABELS)
    final_metrics["best_epoch"] = best_epoch
    final_metrics["epochs_run"] = len(history)
    final_metrics["final_train_loss"] = history[best_epoch - 1]["train_loss"] if best_epoch > 0 else 0.0
    return final_metrics


# ---------------------------------------------------------------------------
# Head 3 v2: Sentence Relevance & Refusal Gate (Head-1 embeddings + Pairwise Margin)
# ---------------------------------------------------------------------------

def train_head3_sentence_refusal(
    model: UnifiedZeroLLMHeads,
    train_pairs: Sequence[PairSample],
    val_pairs: Sequence[PairSample],
    emb_table: RawEmbeddingTable,
    head1_vecs: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 96,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    rank_margin: float = 0.25,
    sent_rank_margin: float = 0.35,
    patience: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.sentence_refusal_head.to(device)

    # Balance VI (~50%) and EN (~50%) in training by oversampling VI pairs (preserving all OOS hard negatives)
    vi_tr = [p for p in train_pairs if p.lang == "vi"]
    en_tr = [p for p in train_pairs if p.lang == "en"]
    vi_mult = max(2, min(5, int(round(len(en_tr) / max(len(vi_tr), 1))))) if en_tr else 1
    bal_train: List[PairSample] = (vi_tr * vi_mult) + en_tr

    train_u = head1_vecs[emb_table.indices([p.query for p in bal_train])]
    train_v = head1_vecs[emb_table.indices([p.candidate for p in bal_train])]
    train_lex = np.asarray([p.lex_features for p in bal_train], dtype=np.float32)
    train_y = np.asarray([[p.rel_label, p.ans_label] for p in bal_train], dtype=np.float32)

    # 1. Chunk-level query-shared (pos_idx, neg_idx) pairs for Pairwise Margin Ranking Loss (rel=1,ans=1 vs rel=0,ans=0)
    by_q_pos: Dict[str, List[int]] = defaultdict(list)
    by_q_neg: Dict[str, List[int]] = defaultdict(list)
    # 2. Sentence-level query-shared (*_sent_pos_ans vs *_sent_neg_same_para) pairs strictly on ans_label logit
    by_q_spos: Dict[str, List[int]] = defaultdict(list)
    by_q_sneg: Dict[str, List[int]] = defaultdict(list)

    for i, p in enumerate(bal_train):
        if p.pair_type.endswith("_sent_pos_ans"):
            by_q_spos[p.query].append(i)
        elif p.pair_type.endswith("_sent_neg_same_para"):
            by_q_sneg[p.query].append(i)
        elif p.ans_label == 1:
            by_q_pos[p.query].append(i)
        elif p.rel_label == 0 and p.ans_label == 0:
            by_q_neg[p.query].append(i)

    rank_pos_idx: List[int] = []
    rank_neg_idx: List[int] = []
    rng_py = np.random.default_rng(seed + 7)
    for q_str, pids in by_q_pos.items():
        nids = by_q_neg.get(q_str)
        if not nids:
            continue
        for pi in pids:
            ni = nids[int(rng_py.integers(0, len(nids)))]
            rank_pos_idx.append(pi)
            rank_neg_idx.append(ni)
    rank_pos_arr = np.asarray(rank_pos_idx, dtype=np.int64)
    rank_neg_arr = np.asarray(rank_neg_idx, dtype=np.int64)

    sent_pos_idx: List[int] = []
    sent_neg_idx: List[int] = []
    for q_str, pids in by_q_spos.items():
        nids = by_q_sneg.get(q_str)
        if not nids:
            continue
        for pi in pids:
            ni = nids[int(rng_py.integers(0, len(nids)))]
            sent_pos_idx.append(pi)
            sent_neg_idx.append(ni)
    sent_pos_arr = np.asarray(sent_pos_idx, dtype=np.int64)
    sent_neg_arr = np.asarray(sent_neg_idx, dtype=np.int64)

    val_u = head1_vecs[emb_table.indices([p.query for p in val_pairs])]
    val_v = head1_vecs[emb_table.indices([p.candidate for p in val_pairs])]
    val_lex = np.asarray([p.lex_features for p in val_pairs], dtype=np.float32)
    val_y = np.asarray([[p.rel_label, p.ans_label] for p in val_pairs], dtype=np.float32)
    val_pair_types = [p.pair_type for p in val_pairs]
    val_langs = np.asarray([p.lang for p in val_pairs])

    is_sent_val = np.array(
        [pt.endswith(("_sent_pos_ans", "_sent_neg_same_para", "_sent_neg_same_doc")) for pt in val_pair_types],
        dtype=bool,
    )
    chunk_val_mask = ~is_sent_val
    chunk_val_pts = [pt for pt, keep in zip(val_pair_types, chunk_val_mask.tolist()) if keep]

    pos_rel = max(float(np.sum(train_y[:, 0] == 1)), 1.0)
    neg_rel = max(float(np.sum(train_y[:, 0] == 0)), 1.0)
    pos_ans = max(float(np.sum(train_y[:, 1] == 1)), 1.0)
    neg_ans = max(float(np.sum(train_y[:, 1] == 0)), 1.0)
    pw_rel = torch.tensor([min(2.5, max(0.5, neg_rel / pos_rel))], dtype=torch.float32, device=device)
    pw_ans = torch.tensor([min(2.5, max(0.5, neg_ans / pos_ans))], dtype=torch.float32, device=device)

    bce_rel = nn.BCEWithLogitsLoss(pos_weight=pw_rel)
    bce_ans = nn.BCEWithLogitsLoss(pos_weight=pw_ans)

    mlp_params = [p for name, p in head.named_parameters() if name != "temperature"]
    optimizer = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    g = torch.Generator()
    g.manual_seed(seed + 1)
    tr_u_t = torch.from_numpy(train_u).float()
    tr_v_t = torch.from_numpy(train_v).float()
    tr_lex_t = torch.from_numpy(train_lex).float()
    tr_y_t = torch.from_numpy(train_y).float()

    train_loader = DataLoader(
        TensorDataset(tr_u_t, tr_v_t, tr_lex_t, tr_y_t),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )

    val_u_t = torch.from_numpy(val_u).float().to(device)
    val_v_t = torch.from_numpy(val_v).float().to(device)
    val_lex_t = torch.from_numpy(val_lex).float().to(device)
    val_rel_true = val_y[:, 0].astype(np.int64)
    val_ans_true = val_y[:, 1].astype(np.int64)

    best_score = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    no_improve = 0
    history: List[Dict[str, float]] = []

    n_rank = len(rank_pos_arr)
    n_sent_rank = len(sent_pos_arr)

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for bu, bv, blex, by in train_loader:
            bu, bv, blex, by = bu.to(device), bv.to(device), blex.to(device), by.to(device)
            # Mild lexical dropout (12%) so Head 3 leverages Head-1 neural geometry too
            drop_mask = (torch.rand((blex.shape[0], 1), device=device) < 0.12).float()
            blex_aug = blex * (1.0 - 0.70 * drop_mask)

            optimizer.zero_grad(set_to_none=True)
            logits = head(bu, bv, blex_aug, apply_temperature=False)  # [B, 2]
            loss_rel = bce_rel(logits[:, 0:1], by[:, 0:1])
            loss_ans = bce_ans(logits[:, 1:2], by[:, 1:2])
            loss = loss_rel + 1.25 * loss_ans

            # Chunk-level Pairwise Margin Ranking Loss (margin=0.25) on query-matched (pos, neg) pairs
            if n_rank > 0:
                r_take = min(batch_size, n_rank)
                r_sel = rng_py.integers(0, n_rank, size=r_take)
                pi = rank_pos_arr[r_sel]
                ni = rank_neg_arr[r_sel]
                up = tr_u_t[pi].to(device)
                vp = tr_v_t[pi].to(device)
                lp = tr_lex_t[pi].to(device)
                un = tr_u_t[ni].to(device)
                vn = tr_v_t[ni].to(device)
                ln = tr_lex_t[ni].to(device)
                log_p = head(up, vp, lp, apply_temperature=False)
                log_n = head(un, vn, ln, apply_temperature=False)
                prob_p = torch.sigmoid(log_p)
                prob_n = torch.sigmoid(log_n)
                loss_rank_prob = (
                    F.relu(rank_margin - (prob_p[:, 0] - prob_n[:, 0])).mean()
                    + F.relu(rank_margin - (prob_p[:, 1] - prob_n[:, 1])).mean()
                )
                loss_rank_logit = (
                    F.relu(rank_margin - (log_p[:, 0] - log_n[:, 0])).mean()
                    + F.relu(rank_margin - (log_p[:, 1] - log_n[:, 1])).mean()
                )
                loss = loss + 1.0 * loss_rank_prob + 0.15 * loss_rank_logit

            # Sentence-Level Answer-Span Pairwise Margin Ranking Loss (margin=0.35)
            # strictly on ans_label logit/prob (logits[:, 1]) between *_sent_pos_ans vs *_sent_neg_same_para
            if n_sent_rank > 0:
                s_take = min(batch_size, n_sent_rank)
                s_sel = rng_py.integers(0, n_sent_rank, size=s_take)
                spi = sent_pos_arr[s_sel]
                sni = sent_neg_arr[s_sel]
                sup = tr_u_t[spi].to(device)
                svp = tr_v_t[spi].to(device)
                slp = tr_lex_t[spi].to(device)
                sun = tr_u_t[sni].to(device)
                svn = tr_v_t[sni].to(device)
                sln = tr_lex_t[sni].to(device)
                slog_p = head(sup, svp, slp, apply_temperature=False)
                slog_n = head(sun, svn, sln, apply_temperature=False)
                sprob_p = torch.sigmoid(slog_p)
                sprob_n = torch.sigmoid(slog_n)
                loss_sent_logit = F.relu(sent_rank_margin - (slog_p[:, 1] - slog_n[:, 1])).mean()
                loss_sent_prob = F.relu(sent_rank_margin - (sprob_p[:, 1] - sprob_n[:, 1])).mean()
                loss = loss + 1.25 * loss_sent_prob + 0.35 * loss_sent_logit

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 3 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(mlp_params, max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Head 3 grad_norm at epoch {epoch}")
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        head.eval()
        with torch.inference_mode():
            v_logits = head(val_u_t, val_v_t, val_lex_t, apply_temperature=False)
            v_probs = torch.sigmoid(v_logits).cpu().numpy()

        rel_f1 = compute_binary_f1(
            val_rel_true[chunk_val_mask], (v_probs[chunk_val_mask, 0] >= 0.5).astype(np.int64)
        )["f1"]
        ref_m = compute_refusal_metrics(
            val_ans_true[chunk_val_mask], v_probs[chunk_val_mask, 1], threshold=0.5, pair_types=chunk_val_pts
        )
        sent_m = compute_sentence_span_metrics(val_pairs, v_probs[:, 1])
        if sent_m["vi_sent_ans_query_count"] > 0 and sent_m["en_sent_ans_query_count"] > 0:
            sent_bal = 0.5 * (sent_m["vi_sent_ans_acc1"] + sent_m["en_sent_ans_acc1"])
        else:
            sent_bal = sent_m["sent_ans_acc1"]
        composite = 0.30 * rel_f1 + 0.35 * ref_m["refusal_f1"] + 0.15 * ref_m["answerable_f1"] + 0.20 * sent_bal
        train_loss = total_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_rel_f1": rel_f1,
                "val_refusal_f1": ref_m["refusal_f1"],
                "val_far": ref_m["far"],
                "val_frr": ref_m["frr"],
                "val_sent_ans_acc1": sent_m["sent_ans_acc1"],
                "val_vi_sent_ans_acc1": sent_m["vi_sent_ans_acc1"],
                "val_en_sent_ans_acc1": sent_m["en_sent_ans_acc1"],
            }
        )

        if composite > best_score + 1e-4:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()

    # --- Post-hoc Separate 2-Element Temperature Calibration [T_rel, T_ans] on Combined Val ---
    with torch.no_grad():
        raw_val_logits = head(val_u_t, val_v_t, val_lex_t, apply_temperature=False).detach().clone()
    val_y_t = torch.from_numpy(val_y).float().to(device)
    nll_before = float(F.binary_cross_entropy_with_logits(raw_val_logits, val_y_t).item())

    head.temperature.data.fill_(1.0)
    temp_opt = torch.optim.LBFGS([head.temperature], lr=0.25, max_iter=60)

    def _closure() -> torch.Tensor:
        temp_opt.zero_grad()
        t_val = head.temperature.clamp(min=0.25, max=5.0)
        loss_cal = F.binary_cross_entropy_with_logits(raw_val_logits / t_val, val_y_t)
        loss_cal.backward()
        return loss_cal

    temp_opt.step(_closure)
    with torch.no_grad():
        head.temperature.data.clamp_(min=0.25, max=5.0)
        cal_logits = raw_val_logits / head.effective_temperature()
        nll_after = float(F.binary_cross_entropy_with_logits(cal_logits, val_y_t).item())
        cal_probs = torch.sigmoid(cal_logits).cpu().numpy()

    # --- Threshold Calibration on Chunk-Level Val (preserving chunk refusal & OOS-Hard FAR == 0.00) ---
    best_rel_th = 0.5
    best_rel_f1 = -1.0
    for th in np.linspace(0.20, 0.80, 61):
        f1 = compute_binary_f1(
            val_rel_true[chunk_val_mask], (cal_probs[chunk_val_mask, 0] >= th).astype(np.int64)
        )["f1"]
        if f1 > best_rel_f1:
            best_rel_f1 = f1
            best_rel_th = float(th)

    # Search refusal_threshold with explicit constraint FAR <= 0.08 AND FRR <= 0.10, prioritizing OOS-Hard FAR == 0.00
    best_ref_th = 0.5
    best_feasible_score = -1e9
    best_fallback_th = 0.5
    best_fallback_key = (1e9, -1e9)
    for th in np.linspace(0.25, 0.75, 101):
        m = compute_refusal_metrics(
            val_ans_true[chunk_val_mask], cal_probs[chunk_val_mask, 1], threshold=float(th), pair_types=chunk_val_pts
        )
        oos_far = float(m.get("oos_hard_far", 0.0) or 0.0)
        score = m["refusal_f1"] + 0.5 * m["answerable_f1"] - 1.5 * oos_far - 0.01 * ((float(th) - 0.50) ** 2)
        if m["far"] <= 0.08 and m["frr"] <= 0.10:
            if score > best_feasible_score:
                best_feasible_score = score
                best_ref_th = float(th)
        viol = max(0.0, m["far"] - 0.08) + max(0.0, m["frr"] - 0.10) + 2.0 * oos_far
        key = (round(viol, 5), -score)
        if key < best_fallback_key:
            best_fallback_key = key
            best_fallback_th = float(th)

    if best_feasible_score < -1e8:
        best_ref_th = best_fallback_th

    model.relevance_threshold = round(best_rel_th, 4)
    model.refusal_threshold = round(best_ref_th, 4)

    rel_final = compute_binary_f1(
        val_rel_true[chunk_val_mask], (cal_probs[chunk_val_mask, 0] >= best_rel_th).astype(np.int64)
    )
    ref_final = compute_refusal_metrics(
        val_ans_true[chunk_val_mask], cal_probs[chunk_val_mask, 1], threshold=best_ref_th, pair_types=chunk_val_pts
    )
    sent_final = compute_sentence_span_metrics(val_pairs, cal_probs[:, 1])

    all_rel_final = compute_binary_f1(val_rel_true, (cal_probs[:, 0] >= best_rel_th).astype(np.int64))
    all_ref_final = compute_refusal_metrics(
        val_ans_true, cal_probs[:, 1], threshold=best_ref_th, pair_types=val_pair_types
    )

    # Per-language Val breakdown (VI Val vs EN Val on chunk-level pairs + sentence-span Acc@1/MRR)
    per_lang: Dict[str, Any] = {}
    for lang_tag in ("vi", "en"):
        mask = (val_langs == lang_tag) & chunk_val_mask
        if np.any(mask):
            l_rel = compute_binary_f1(val_rel_true[mask], (cal_probs[mask, 0] >= best_rel_th).astype(np.int64))
            l_pts = [pt for pt, keep in zip(val_pair_types, mask.tolist()) if keep]
            l_ref = compute_refusal_metrics(val_ans_true[mask], cal_probs[mask, 1], threshold=best_ref_th, pair_types=l_pts)
            per_lang[lang_tag] = {
                "count": int(np.sum(mask)),
                "relevance_f1": l_rel["f1"],
                **l_ref,
                "sent_span": sent_final["by_language"].get(lang_tag, {}),
            }

    t_list = head.effective_temperature().detach().cpu().tolist()
    return {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "vi_oversample_mult": vi_mult,
        "train_samples_balanced": len(bal_train),
        "pairwise_rank_pairs": n_rank,
        "sent_rank_pairs": n_sent_rank,
        "sent_rank_margin": sent_rank_margin,
        "final_train_loss": history[best_epoch - 1]["train_loss"] if best_epoch > 0 else 0.0,
        "temperature_rel": round(float(t_list[0]), 4),
        "temperature_ans": round(float(t_list[1]), 4),
        "val_nll_before_cal": round(nll_before, 4),
        "val_nll_after_cal": round(nll_after, 4),
        "relevance_threshold": round(best_rel_th, 4),
        "relevance_f1": rel_final["f1"],
        "relevance_precision": rel_final["precision"],
        "relevance_recall": rel_final["recall"],
        "relevance_accuracy": rel_final["accuracy"],
        **ref_final,
        "sent_ans_query_count": sent_final["sent_ans_query_count"],
        "sent_ans_acc1": sent_final["sent_ans_acc1"],
        "sent_ans_mrr": sent_final["sent_ans_mrr"],
        "sent_ans_margin_mean": sent_final["sent_ans_margin_mean"],
        "vi_sent_ans_acc1": sent_final["vi_sent_ans_acc1"],
        "vi_sent_ans_mrr": sent_final["vi_sent_ans_mrr"],
        "en_sent_ans_acc1": sent_final["en_sent_ans_acc1"],
        "en_sent_ans_mrr": sent_final["en_sent_ans_mrr"],
        "sentence_span": sent_final,
        "all_pairs_metrics": {
            "count": int(len(val_pairs)),
            "relevance_f1": all_rel_final["f1"],
            **all_ref_final,
        },
        "by_language": per_lang,
    }


# ---------------------------------------------------------------------------
# Head 4: Coarse-to-Fine SA-CMS Level-3 DocRouter (on Head-1 embeddings)
# ---------------------------------------------------------------------------

def _featurize_doc_router_episodes(
    episodes: Sequence[DocRouterEpisode],
    emb_table: RawEmbeddingTable,
    head1_vecs: np.ndarray,
) -> Dict[str, Any]:
    """Convert DocRouterEpisodes into episode-grouped arrays for fast vectorized GPU training/eval."""
    dim = head1_vecs.shape[1]
    ep_u: List[np.ndarray] = []
    ep_dmax: List[np.ndarray] = []
    ep_dmean: List[np.ndarray] = []
    ep_lex: List[np.ndarray] = []
    ep_gold: List[int] = []
    ep_langs: List[str] = []

    for ep in episodes:
        k = len(ep.candidates)
        if k < 2:
            continue
        u_vec = head1_vecs[emb_table.text_to_idx[ep.query]]  # (384,)
        top1_bm25 = max((c.bm25_score for c in ep.candidates), default=0.0)

        u_mat = np.broadcast_to(u_vec[None, :], (k, dim)).copy()
        dmax_mat = np.zeros((k, dim), dtype=np.float32)
        dmean_mat = np.zeros((k, dim), dtype=np.float32)
        lex_mat = np.zeros((k, 6), dtype=np.float32)
        gold_idx = -1

        for ci, cand in enumerate(ep.candidates):
            if cand.is_gold == 1:
                gold_idx = ci
            lex_mat[ci] = extract_doc_router_features(
                ep.query, cand.texts, cand.headings, cand.bm25_score, top1_bm25
            )
            if cand.texts:
                c_idxs = [emb_table.text_to_idx[t] for t in cand.texts]
                c_vecs = head1_vecs[c_idxs]  # [M, 384]
                sims = np.matmul(c_vecs, u_vec)
                dmax_mat[ci] = c_vecs[int(np.argmax(sims))]
                mv = np.mean(c_vecs, axis=0)
                norm = float(np.linalg.norm(mv))
                dmean_mat[ci] = (mv / norm) if norm > 1e-12 else mv

        if gold_idx < 0:
            continue
        ep_u.append(u_mat)
        ep_dmax.append(dmax_mat)
        ep_dmean.append(dmean_mat)
        ep_lex.append(lex_mat)
        ep_gold.append(gold_idx)
        ep_langs.append(ep.lang)

    return {
        "u": ep_u,
        "d_max": ep_dmax,
        "d_mean": ep_dmean,
        "lex": ep_lex,
        "gold": ep_gold,
        "langs": ep_langs,
    }


def _eval_doc_router_episodes(
    head: nn.Module,
    packed: Dict[str, Any],
    device: torch.device,
    *,
    apply_temperature: bool = False,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Evaluate DocRouter episodes -> overall + VI + EN Top-1 Acc, Top-3 Recall, MRR, plus flat logits/labels."""
    n_ep = len(packed["gold"])
    if n_ep == 0:
        empty = {"count": 0, "top1_acc": 0.0, "top3_recall": 0.0, "mrr": 0.0}
        return {"overall": empty, "vi": empty, "en": empty}, torch.zeros(0, device=device), torch.zeros(0, device=device)

    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    stats_by_group: Dict[str, List[Tuple[int, int, float]]] = {"overall": [], "vi": [], "en": []}

    head.eval()
    with torch.inference_mode():
        # Group episodes of identical candidate count K for fast batched GPU forward
        by_k: Dict[int, List[int]] = defaultdict(list)
        for i in range(n_ep):
            by_k[packed["u"][i].shape[0]].append(i)

        for k, idxs in by_k.items():
            u_b = torch.from_numpy(np.stack([packed["u"][i] for i in idxs], axis=0)).float().to(device)  # [M, K, 384]
            dmax_b = torch.from_numpy(np.stack([packed["d_max"][i] for i in idxs], axis=0)).float().to(device)
            dmean_b = torch.from_numpy(np.stack([packed["d_mean"][i] for i in idxs], axis=0)).float().to(device)
            lex_b = torch.from_numpy(np.stack([packed["lex"][i] for i in idxs], axis=0)).float().to(device)
            m = len(idxs)
            logits_flat = head(
                u_b.reshape(m * k, -1),
                dmax_b.reshape(m * k, -1),
                dmean_b.reshape(m * k, -1),
                lex_b.reshape(m * k, -1),
                apply_temperature=apply_temperature,
            )  # [M*K]
            logits_ep = logits_flat.view(m, k)  # [M, K]

            labels_ep = torch.zeros((m, k), dtype=torch.float32, device=device)
            scores_np = logits_ep.cpu().numpy()
            for loc_i, orig_i in enumerate(idxs):
                g_idx = packed["gold"][orig_i]
                labels_ep[loc_i, g_idx] = 1.0
                order = np.argsort(-scores_np[loc_i])
                rank = int(np.where(order == g_idx)[0][0]) + 1
                tup = (1 if rank == 1 else 0, 1 if rank <= 3 else 0, 1.0 / rank)
                stats_by_group["overall"].append(tup)
                lang_tag = packed["langs"][orig_i]
                if lang_tag in stats_by_group:
                    stats_by_group[lang_tag].append(tup)

            all_logits.append(logits_flat)
            all_labels.append(labels_ep.reshape(-1))

    summary: Dict[str, Any] = {}
    for grp, rows in stats_by_group.items():
        if not rows:
            summary[grp] = {"count": 0, "top1_acc": 0.0, "top3_recall": 0.0, "mrr": 0.0}
        else:
            arr = np.asarray(rows, dtype=np.float64)
            summary[grp] = {
                "count": len(rows),
                "top1_acc": round(float(np.mean(arr[:, 0])), 4),
                "top3_recall": round(float(np.mean(arr[:, 1])), 4),
                "mrr": round(float(np.mean(arr[:, 2])), 4),
            }

    return summary, torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def train_head4_doc_router(
    model: UnifiedZeroLLMHeads,
    train_episodes: Sequence[DocRouterEpisode],
    val_episodes: Sequence[DocRouterEpisode],
    emb_table: RawEmbeddingTable,
    head1_vecs: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.doc_router_head.to(device)

    # Balance VI and EN episodes in train (oversample VI ~3x..5x so VI and EN stay balanced)
    vi_eps = [e for e in train_episodes if e.lang == "vi"]
    en_eps = [e for e in train_episodes if e.lang == "en"]
    vi_mult = max(2, min(5, int(round(len(en_eps) / max(len(vi_eps), 1))))) if en_eps else 1
    bal_train_eps = (vi_eps * vi_mult) + en_eps

    tr_packed = _featurize_doc_router_episodes(bal_train_eps, emb_table, head1_vecs)
    val_packed = _featurize_doc_router_episodes(val_episodes, emb_table, head1_vecs)

    # All episodes should have uniform K (typically 10); group by K for clean batching
    n_tr = len(tr_packed["gold"])
    k_counts = Counter(arr.shape[0] for arr in tr_packed["u"])
    main_k = k_counts.most_common(1)[0][0]
    keep_idx = [i for i in range(n_tr) if tr_packed["u"][i].shape[0] == main_k]

    u_arr = np.stack([tr_packed["u"][i] for i in keep_idx], axis=0)  # [N_ep, K, 384]
    dmax_arr = np.stack([tr_packed["d_max"][i] for i in keep_idx], axis=0)
    dmean_arr = np.stack([tr_packed["d_mean"][i] for i in keep_idx], axis=0)
    lex_arr = np.stack([tr_packed["lex"][i] for i in keep_idx], axis=0)  # [N_ep, K, 6]
    gold_arr = np.asarray([tr_packed["gold"][i] for i in keep_idx], dtype=np.int64)  # [N_ep]

    mlp_params = [p for name, p in head.named_parameters() if name != "temperature"]
    optimizer = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    bce_doc = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(main_k - 1) * 0.5], device=device))

    g = torch.Generator()
    g.manual_seed(seed + 11)
    train_ds = TensorDataset(
        torch.from_numpy(u_arr).float(),
        torch.from_numpy(dmax_arr).float(),
        torch.from_numpy(dmean_arr).float(),
        torch.from_numpy(lex_arr).float(),
        torch.from_numpy(gold_arr).long(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    best_score = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    no_improve = 0
    final_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for bu, bdmax, bdmean, blex, bgold in train_loader:
            bu = bu.to(device)
            bdmax = bdmax.to(device)
            bdmean = bdmean.to(device)
            blex = blex.to(device)
            bgold = bgold.to(device)
            bsz, k_len, _ = bu.shape

            # Subtle BM25 dropout (15% of episodes) so DocRouter fuses semantic + lexical signals cleanly
            bm25_drop = (torch.rand((bsz, 1, 1), device=device) < 0.15).float()
            blex_aug = blex.clone()
            blex_aug[:, :, 4:6] = blex_aug[:, :, 4:6] * (1.0 - bm25_drop)

            optimizer.zero_grad(set_to_none=True)
            logits_flat = head(
                bu.reshape(bsz * k_len, -1),
                bdmax.reshape(bsz * k_len, -1),
                bdmean.reshape(bsz * k_len, -1),
                blex_aug.reshape(bsz * k_len, -1),
                apply_temperature=False,
            )  # [B*K]
            logits_ep = logits_flat.view(bsz, k_len)  # [B, K]
            loss_ce = F.cross_entropy(logits_ep, bgold)

            labels_ep = torch.zeros_like(logits_ep)
            labels_ep.scatter_(1, bgold.unsqueeze(1), 1.0)
            loss_bce = bce_doc(logits_flat, labels_ep.reshape(-1))

            loss = loss_ce + 0.5 * loss_bce
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 4 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(mlp_params, max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Head 4 grad_norm at epoch {epoch}")
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        val_summary, _, _ = _eval_doc_router_episodes(head, val_packed, device, apply_temperature=False)
        vi_mrr = val_summary["vi"]["mrr"]
        en_mrr = val_summary["en"]["mrr"]
        vi_t1 = val_summary["vi"]["top1_acc"]
        en_t1 = val_summary["en"]["top1_acc"]
        score = 0.25 * (vi_mrr + en_mrr + vi_t1 + en_t1)

        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            final_train_loss = total_loss / max(n_batches, 1)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()

    # Post-hoc scalar temperature calibration on Val episodes minimizing BCE NLL
    _, raw_val_logits, val_labels = _eval_doc_router_episodes(head, val_packed, device, apply_temperature=False)
    nll_before = float(F.binary_cross_entropy_with_logits(raw_val_logits, val_labels).item()) if raw_val_logits.numel() > 0 else 0.0

    head.temperature.data.fill_(1.0)
    if raw_val_logits.numel() > 0:
        temp_opt = torch.optim.LBFGS([head.temperature], lr=0.25, max_iter=50)

        def _closure() -> torch.Tensor:
            temp_opt.zero_grad()
            t_val = head.temperature.clamp(min=0.25, max=5.0)
            loss_cal = F.binary_cross_entropy_with_logits(raw_val_logits / t_val, val_labels)
            loss_cal.backward()
            return loss_cal

        temp_opt.step(_closure)
        with torch.no_grad():
            head.temperature.data.clamp_(min=0.25, max=5.0)
            cal_logits = raw_val_logits / head.effective_temperature()
            nll_after = float(F.binary_cross_entropy_with_logits(cal_logits, val_labels).item())
    else:
        nll_after = 0.0

    final_summary, _, _ = _eval_doc_router_episodes(head, val_packed, device, apply_temperature=True)
    return {
        "best_epoch": best_epoch,
        "vi_oversample_mult": vi_mult,
        "train_episodes_balanced": len(keep_idx),
        "final_train_loss": round(final_train_loss, 4),
        "temperature": round(float(head.effective_temperature().item()), 4),
        "val_nll_before_cal": round(nll_before, 4),
        "val_nll_after_cal": round(nll_after, 4),
        "overall": final_summary["overall"],
        "vi_val": final_summary["vi"],
        "en_val": final_summary["en"],
        "vi_top1_acc": final_summary["vi"]["top1_acc"],
        "vi_top3_recall": final_summary["vi"]["top3_recall"],
        "vi_mrr": final_summary["vi"]["mrr"],
        "en_top1_acc": final_summary["en"]["top1_acc"],
        "en_top3_recall": final_summary["en"]["top3_recall"],
        "en_mrr": final_summary["en"]["mrr"],
        "overall_top1_acc": final_summary["overall"]["top1_acc"],
        "overall_mrr": final_summary["overall"]["mrr"],
        "train_k": int(main_k),
        "val_k_by_lang": {
            "vi": int(max((val_packed["u"][i].shape[0] for i in range(len(val_packed["gold"])) if val_packed["langs"][i] == "vi"), default=0)),
            "en": int(max((val_packed["u"][i].shape[0] for i in range(len(val_packed["gold"])) if val_packed["langs"][i] == "en"), default=0)),
        },
    }


# ---------------------------------------------------------------------------
# Head 5 (v3.0): Extractive Sub-Span Pointer over Frozen Struct-HOPE Tokens
# ---------------------------------------------------------------------------

_SPAN_TOK_RE = re.compile(r"[a-z0-9]+")


def _span_em_and_f1(pred: str, gold: str) -> Tuple[float, float]:
    p_toks = _SPAN_TOK_RE.findall(normalize_vi_ascii(pred))
    g_toks = _SPAN_TOK_RE.findall(normalize_vi_ascii(gold))
    if not p_toks and not g_toks:
        return 1.0, 1.0
    if not p_toks or not g_toks:
        return 0.0, 0.0
    em = 1.0 if p_toks == g_toks else 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 2.0 * prec * rec / (prec + rec)
    return em, f1


def _align_char_span_to_tokens(
    char_start: int,
    char_end: int,
    char_spans: Sequence[Tuple[int, int]],
    max_span_tokens: int = 48,
) -> Optional[Tuple[int, int]]:
    hits = [
        t
        for t, (ts, te) in enumerate(char_spans)
        if te > ts and te > char_start and ts < char_end
    ]
    if not hits:
        return None
    s_tok, e_tok = hits[0], hits[-1]
    if e_tok < s_tok or (e_tok - s_tok) >= max_span_tokens:
        return None
    return int(s_tok), int(e_tok)


class TokenHiddenTable:
    """Pre-extracts frozen Struct-HOPE token hidden states `[V, T_max, 384]` ONCE in FP16 RAM."""

    def __init__(
        self,
        contexts: Sequence[str],
        hidden_fp16: np.ndarray,
        mask_u8: np.ndarray,
        char_spans: List[List[Tuple[int, int]]],
    ) -> None:
        self.ctx_to_idx: Dict[str, int] = {c: i for i, c in enumerate(contexts)}
        self.hidden_fp16: np.ndarray = hidden_fp16  # [V, T_max, 384] float16
        self.mask_u8: np.ndarray = mask_u8  # [V, T_max] uint8
        self.char_spans: List[List[Tuple[int, int]]] = char_spans

    @classmethod
    def build(
        cls,
        encoder: StructHopeHomegrownEncoder,
        contexts: Sequence[str],
        *,
        batch_size: int = 64,
        max_length: int = HOMEGROWN_MAX_LENGTH,
    ) -> "TokenHiddenTable":
        unique_ctxs: List[str] = []
        seen: Dict[str, int] = {}
        for c in contexts:
            if c not in seen:
                seen[c] = len(unique_ctxs)
                unique_ctxs.append(c)

        n = len(unique_ctxs)
        if n == 0:
            return cls(
                [],
                np.zeros((0, 1, encoder.dim), dtype=np.float16),
                np.zeros((0, 1), dtype=np.uint8),
                [],
            )

        # Process sorted by length in chunks of 256 so peak VRAM & temp RAM stay minimal
        order = sorted(range(n), key=lambda i: len(unique_ctxs[i]))
        chunk_size = 256
        chunk_results: List[Tuple[List[int], np.ndarray, np.ndarray, List[List[Tuple[int, int]]]]] = []
        global_t = 1
        for start in range(0, n, chunk_size):
            sub_order = order[start : start + chunk_size]
            sub_texts = [unique_ctxs[i] for i in sub_order]
            h_np, m_np, spans = encoder.encode_token_hidden_states(
                sub_texts,
                max_length=max_length,
                batch_size=batch_size,
            )
            if h_np.shape[1] > global_t:
                global_t = h_np.shape[1]
            chunk_results.append(
                (sub_order, h_np.astype(np.float16, copy=False), (m_np > 0.5).astype(np.uint8), spans)
            )

        hidden_all = np.zeros((n, global_t, encoder.dim), dtype=np.float16)
        mask_all = np.zeros((n, global_t), dtype=np.uint8)
        spans_all: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

        for sub_order, h_fp16, m_u8, spans in chunk_results:
            t_cur = h_fp16.shape[1]
            for loc_i, orig_i in enumerate(sub_order):
                hidden_all[orig_i, :t_cur, :] = h_fp16[loc_i]
                mask_all[orig_i, :t_cur] = m_u8[loc_i]
                spans_all[orig_i] = spans[loc_i]

        return cls(unique_ctxs, hidden_all, mask_all, spans_all)


def _eval_answer_span_split(
    head: nn.Module,
    items: Sequence[Tuple[SpanSample, int, int, int]],  # (sample, ctx_idx, y_start, y_end)
    q_vecs: np.ndarray,
    tok_table: TokenHiddenTable,
    device: torch.device,
    *,
    apply_temperature: bool = False,
    batch_size: int = 64,
    max_span_tokens: int = 24,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Head 5 -> overall + VI + EN Span EM / Token-F1, plus raw logits & target tensors."""
    n = len(items)
    if n == 0:
        empty = {"count": 0, "em": 0.0, "f1": 0.0, "conf_mean": 0.0}
        z_log = torch.zeros((0, 1), device=device)
        z_y = torch.zeros((0,), dtype=torch.long, device=device)
        return {"overall": empty, "vi": empty, "en": empty}, z_log, z_log, z_y, z_y

    head.eval()
    all_s_logits: List[torch.Tensor] = []
    all_e_logits: List[torch.Tensor] = []
    all_y_s: List[int] = []
    all_y_e: List[int] = []
    rows_by_grp: Dict[str, List[Tuple[float, float, float]]] = {"overall": [], "vi": [], "en": []}

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sub = items[start:end]
            c_idxs = [it[1] for it in sub]
            h_b = torch.from_numpy(tok_table.hidden_fp16[c_idxs]).to(device=device, dtype=torch.float32)
            m_b = torch.from_numpy(tok_table.mask_u8[c_idxs]).to(device=device, dtype=torch.float32)
            q_b = torch.from_numpy(q_vecs[start:end]).to(device=device, dtype=torch.float32)

            s_log, e_log = head(h_b, m_b, q_b, apply_temperature=apply_temperature)
            all_s_logits.append(s_log)
            all_e_logits.append(e_log)

            s_np = s_log.cpu().numpy()
            e_np = e_log.cpu().numpy()
            for loc_i, (sp_sample, c_idx, ys, ye) in enumerate(sub):
                all_y_s.append(ys)
                all_y_e.append(ye)
                pred_span, conf, _ps, _pe = decode_answer_span_from_logits(
                    sp_sample.context,
                    tok_table.char_spans[c_idx],
                    s_np[loc_i],
                    e_np[loc_i],
                    max_span_tokens=max_span_tokens,
                )
                em, f1 = _span_em_and_f1(pred_span, sp_sample.answer_text)
                rec = (em, f1, conf)
                rows_by_grp["overall"].append(rec)
                if sp_sample.lang in rows_by_grp:
                    rows_by_grp[sp_sample.lang].append(rec)

    summary: Dict[str, Any] = {}
    for grp, rows in rows_by_grp.items():
        if not rows:
            summary[grp] = {"count": 0, "em": 0.0, "f1": 0.0, "conf_mean": 0.0}
        else:
            arr = np.asarray(rows, dtype=np.float64)
            summary[grp] = {
                "count": len(rows),
                "em": round(float(np.mean(arr[:, 0])), 4),
                "f1": round(float(np.mean(arr[:, 1])), 4),
                "conf_mean": round(float(np.mean(arr[:, 2])), 4),
            }

    return (
        summary,
        torch.cat(all_s_logits, dim=0),
        torch.cat(all_e_logits, dim=0),
        torch.tensor(all_y_s, dtype=torch.long, device=device),
        torch.tensor(all_y_e, dtype=torch.long, device=device),
    )


def train_head5_answer_span(
    model: UnifiedZeroLLMHeads,
    train_spans: Sequence[SpanSample],
    val_spans: Sequence[SpanSample],
    emb_table: RawEmbeddingTable,
    head1_vecs: np.ndarray,
    tok_table: TokenHiddenTable,
    *,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    patience: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.answer_span_head.to(device)

    def _align_list(samples: Sequence[SpanSample]) -> List[Tuple[SpanSample, int, int, int]]:
        aligned: List[Tuple[SpanSample, int, int, int]] = []
        for sp in samples:
            c_idx = tok_table.ctx_to_idx.get(sp.context)
            if c_idx is None:
                continue
            spans_c = tok_table.char_spans[c_idx]
            se = _align_char_span_to_tokens(sp.char_start, sp.char_end, spans_c)
            if se is None:
                continue
            aligned.append((sp, c_idx, se[0], se[1]))
        return aligned

    tr_aligned = _align_list(train_spans)
    val_aligned = _align_list(val_spans)

    # Oversample VI spans cleanly so VI is ~35-40% and EN is ~60-65%
    vi_tr = [x for x in tr_aligned if x[0].lang == "vi"]
    en_tr = [x for x in tr_aligned if x[0].lang == "en"]
    vi_mult = max(1, min(4, int(round((0.62 * len(en_tr)) / max(len(vi_tr), 1))))) if (vi_tr and en_tr) else 1
    bal_train = (vi_tr * vi_mult) + en_tr

    rng_np = np.random.default_rng(seed + 29)
    perm = rng_np.permutation(len(bal_train))
    bal_train = [bal_train[int(i)] for i in perm]

    tr_ctx_idx = np.asarray([x[1] for x in bal_train], dtype=np.int64)
    tr_q_vecs = head1_vecs[emb_table.indices([x[0].query for x in bal_train])]
    tr_y_start = np.asarray([x[2] for x in bal_train], dtype=np.int64)
    tr_y_end = np.asarray([x[3] for x in bal_train], dtype=np.int64)

    val_q_vecs = head1_vecs[emb_table.indices([x[0].query for x in val_aligned])]

    mlp_params = [p for name, p in head.named_parameters() if name != "temperature"]
    optimizer = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    n_tr = len(bal_train)
    best_score = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    no_improve = 0
    final_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        head.train()
        ep_perm = rng_np.permutation(n_tr)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_tr, batch_size):
            b_ids = ep_perm[start : start + batch_size]
            c_ids = tr_ctx_idx[b_ids]
            h_b = torch.from_numpy(tok_table.hidden_fp16[c_ids]).to(device=device, dtype=torch.float32)
            m_b = torch.from_numpy(tok_table.mask_u8[c_ids]).to(device=device, dtype=torch.float32)
            q_b = torch.from_numpy(tr_q_vecs[b_ids]).to(device=device, dtype=torch.float32)
            ys_b = torch.from_numpy(tr_y_start[b_ids]).to(device=device, dtype=torch.long)
            ye_b = torch.from_numpy(tr_y_end[b_ids]).to(device=device, dtype=torch.long)

            # Trim sequence dim to batch max real length for faster GPU Conv1d/Linear throughput
            b_max_t = int(m_b.sum(dim=1).max().item())
            b_max_t = max(1, b_max_t)
            h_b = h_b[:, :b_max_t, :]
            m_b = m_b[:, :b_max_t]

            optimizer.zero_grad(set_to_none=True)
            s_log, e_log = head(h_b, m_b, q_b, apply_temperature=False)
            loss = 0.5 * (F.cross_entropy(s_log, ys_b) + F.cross_entropy(e_log, ye_b))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 5 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(mlp_params, max_norm=1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite Head 5 grad_norm at epoch {epoch}")
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        val_sum, _, _, _, _ = _eval_answer_span_split(
            head, val_aligned, val_q_vecs, tok_table, device, apply_temperature=False, batch_size=batch_size
        )
        vi_s = val_sum["vi"]
        en_s = val_sum["en"]
        score = 0.5 * (0.65 * vi_s["f1"] + 0.35 * vi_s["em"]) + 0.5 * (0.65 * en_s["f1"] + 0.35 * en_s["em"])
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            final_train_loss = total_loss / max(n_batches, 1)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()

    # Post-hoc scalar temperature calibration on Val minimizing joint start+end CE NLL
    _, raw_s, raw_e, val_ys, val_ye = _eval_answer_span_split(
        head, val_aligned, val_q_vecs, tok_table, device, apply_temperature=False, batch_size=batch_size
    )
    if val_ys.numel() > 0:
        nll_before = float(0.5 * (F.cross_entropy(raw_s, val_ys) + F.cross_entropy(raw_e, val_ye)).item())
        head.temperature.data.fill_(1.0)
        temp_opt = torch.optim.LBFGS([head.temperature], lr=0.25, max_iter=50)

        def _closure() -> torch.Tensor:
            temp_opt.zero_grad()
            t_val = head.temperature.clamp(min=0.25, max=5.0)
            loss_cal = 0.5 * (F.cross_entropy(raw_s / t_val, val_ys) + F.cross_entropy(raw_e / t_val, val_ye))
            loss_cal.backward()
            return loss_cal

        temp_opt.step(_closure)
        with torch.no_grad():
            head.temperature.data.clamp_(min=0.25, max=5.0)
            t_eff = head.effective_temperature()
            nll_after = float(
                0.5 * (F.cross_entropy(raw_s / t_eff, val_ys) + F.cross_entropy(raw_e / t_eff, val_ye)).item()
            )
    else:
        nll_before = 0.0
        nll_after = 0.0

    final_sum, _, _, _, _ = _eval_answer_span_split(
        head, val_aligned, val_q_vecs, tok_table, device, apply_temperature=True, batch_size=batch_size
    )
    return {
        "best_epoch": best_epoch,
        "vi_oversample_mult": vi_mult,
        "train_samples_aligned": len(tr_aligned),
        "train_samples_balanced": len(bal_train),
        "val_samples_aligned": len(val_aligned),
        "vi_share_train": round(len(vi_tr) * vi_mult / max(len(bal_train), 1), 4),
        "final_train_loss": round(final_train_loss, 4),
        "temperature": round(float(head.effective_temperature().item()), 4),
        "val_nll_before_cal": round(nll_before, 4),
        "val_nll_after_cal": round(nll_after, 4),
        "overall": final_sum["overall"],
        "vi_val": final_sum["vi"],
        "en_val": final_sum["en"],
        "val_em": final_sum["overall"]["em"],
        "val_f1": final_sum["overall"]["f1"],
        "vi_em": final_sum["vi"]["em"],
        "vi_f1": final_sum["vi"]["f1"],
        "en_em": final_sum["en"]["em"],
        "en_f1": final_sum["en"]["f1"],
    }


# ---------------------------------------------------------------------------
# Head 6: Polarity / Yes-No & Entailment Head (NO / YES / NEUTRAL)
# ---------------------------------------------------------------------------


def _eval_polarity_split(
    probs_np: np.ndarray,
    labels_np: np.ndarray,
    langs: Sequence[str],
    threshold: float = 0.55,
) -> Dict[str, Any]:
    if len(labels_np) == 0:
        return {
            "count": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "binary_acc": 0.0,
            "binary_precision_at_th": 0.0,
            "binary_coverage_at_th": 0.0,
            "vi_binary_acc": 0.0,
            "en_binary_acc": 0.0,
        }
    preds = np.argmax(probs_np, axis=1)
    mc = compute_multiclass_metrics(labels_np, preds, POLARITY_LABELS)

    def _bin_stats(mask: np.ndarray) -> Tuple[float, float, float, float]:
        idx = np.where(mask & (labels_np < 2))[0]
        if len(idx) == 0:
            return 0.0, 0.0, 0.0, 0.0
        y_b = labels_np[idx]
        p_no = probs_np[idx, 0]
        p_yes = probs_np[idx, 1]
        p_neu = probs_np[idx, 2]
        pred_b = (p_yes >= p_no).astype(np.int64)
        raw_acc = float(np.mean(pred_b == y_b))
        conf_b = np.maximum(p_no, p_yes)
        decided = (conf_b >= threshold) & (p_neu < conf_b)
        cov = float(np.mean(decided))
        prec = float(np.mean(pred_b[decided] == y_b[decided])) if np.any(decided) else 0.0
        e2e_acc = float(np.mean(decided & (pred_b == y_b)))
        return round(raw_acc, 4), round(prec, 4), round(cov, 4), round(e2e_acc, 4)

    all_mask = np.ones(len(labels_np), dtype=bool)
    vi_mask = np.asarray([lg == "vi" for lg in langs], dtype=bool)
    en_mask = np.asarray([lg == "en" for lg in langs], dtype=bool)

    bin_acc, bin_prec, bin_cov, bin_e2e = _bin_stats(all_mask)
    vi_acc, vi_prec, vi_cov, vi_e2e = _bin_stats(vi_mask)
    en_acc, en_prec, en_cov, en_e2e = _bin_stats(en_mask)

    return {
        "count": int(len(labels_np)),
        "accuracy": mc["accuracy"],
        "macro_f1": mc["macro_f1"],
        "weighted_f1": mc["weighted_f1"],
        "per_class": mc["per_class"],
        "binary_acc": bin_acc,
        "binary_acc_e2e_at_th": bin_e2e,
        "binary_precision_at_th": bin_prec,
        "binary_coverage_at_th": bin_cov,
        "vi_binary_acc": vi_acc,
        "vi_binary_acc_e2e": vi_e2e,
        "vi_binary_prec": vi_prec,
        "vi_binary_cov": vi_cov,
        "en_binary_acc": en_acc,
        "en_binary_acc_e2e": en_e2e,
        "en_binary_prec": en_prec,
        "en_binary_cov": en_cov,
    }


def train_head6_polarity(
    model: UnifiedZeroLLMHeads,
    train_samples: Sequence[PolaritySample],
    val_samples: Sequence[PolaritySample],
    emb_table: RawEmbeddingTable,
    head1_vecs: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    patience: int = 9,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.polarity_head.to(device)
    if not train_samples or not val_samples:
        return {
            "best_epoch": 0,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "macro_f1": 0.0,
            "accuracy": 0.0,
            "binary_acc": 0.0,
            "en_binary_acc": 0.0,
            "vi_binary_acc": 0.0,
            "temperature": 1.0,
            "polarity_threshold": 0.55,
        }

    vi_tr = [s for s in train_samples if s.lang == "vi"]
    en_tr = [s for s in train_samples if s.lang == "en"]
    vi_mult = max(1, min(3, int(round(len(en_tr) / max(len(vi_tr), 1))))) if (vi_tr and en_tr) else 1
    en_mult = max(1, min(3, int(round(len(vi_tr) / max(len(en_tr), 1))))) if (vi_tr and en_tr) else 1
    bal_train: List[PolaritySample] = (vi_tr * vi_mult) + (en_tr * en_mult)
    rng_np = np.random.default_rng(seed)
    bal_train = [bal_train[int(i)] for i in rng_np.permutation(len(bal_train))]

    def _featurize(items: Sequence[PolaritySample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        u = head1_vecs[emb_table.indices([s.query for s in items])]
        v = head1_vecs[emb_table.indices([s.evidence for s in items])]
        cos_arr = np.sum(u * v, axis=1)
        feats = np.asarray(
            [extract_polarity_features(s.query, s.evidence, float(cos_arr[i])) for i, s in enumerate(items)],
            dtype=np.float32,
        )
        y = np.asarray([int(s.label) for s in items], dtype=np.int64)
        langs = [s.lang for s in items]
        return u.astype(np.float32), v.astype(np.float32), feats, y, langs

    tr_u, tr_v, tr_f, tr_y, _ = _featurize(bal_train)
    va_u, va_v, va_f, va_y, va_langs = _featurize(val_samples)

    counts = np.bincount(tr_y, minlength=NUM_POLARITY_LABELS).astype(np.float32)
    cls_w = np.clip(len(tr_y) / np.maximum(counts * NUM_POLARITY_LABELS, 1.0), 0.6, 2.0)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    train_ds = TensorDataset(
        torch.from_numpy(tr_u),
        torch.from_numpy(tr_v),
        torch.from_numpy(tr_f),
        torch.from_numpy(tr_y),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    va_u_t = torch.from_numpy(va_u).to(device)
    va_v_t = torch.from_numpy(va_v).to(device)
    va_f_t = torch.from_numpy(va_f).to(device)
    va_y_t = torch.from_numpy(va_y).to(device)

    train_params = [p for n, p in head.named_parameters() if n != "temperature"]
    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    no_improve = 0
    final_train_loss = 0.0

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_b = 0
        for bu, bv, bf, by in train_loader:
            bu, bv, bf, by = bu.to(device), bv.to(device), bf.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(bu, bv, bf, apply_temperature=False)
            loss = F.cross_entropy(logits, by, weight=cls_w_t, label_smoothing=0.03)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Head 6 loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_b += 1
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            va_probs = torch.softmax(head(va_u_t, va_v_t, va_f_t, apply_temperature=False), dim=-1).cpu().numpy()
        m_ep = _eval_polarity_split(va_probs, va_y, va_langs, threshold=0.55)
        sel = 0.45 * m_ep["macro_f1"] + 0.30 * m_ep["en_binary_acc"] + 0.25 * m_ep["vi_binary_acc"]
        if sel > best_score + 1e-4:
            best_score = sel
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            final_train_loss = total_loss / max(n_b, 1)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    head.load_state_dict(best_state)
    head.eval()

    # Temperature calibration on validation split via L-BFGS (use no_grad + clone so tensor works in autograd)
    with torch.no_grad():
        raw_val_logits = head(va_u_t, va_v_t, va_f_t, apply_temperature=False).detach().clone()
        nll_before = float(F.cross_entropy(raw_val_logits, va_y_t).item())

    head.temperature.data.fill_(1.0)
    head.temperature.requires_grad_(True)
    opt_cal = torch.optim.LBFGS([head.temperature], lr=0.2, max_iter=50)

    def _closure() -> torch.Tensor:
        opt_cal.zero_grad()
        loss_c = F.cross_entropy(raw_val_logits / head.effective_temperature(), va_y_t)
        loss_c.backward()
        return loss_c

    opt_cal.step(_closure)
    head.temperature.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(False)

    with torch.inference_mode():
        cal_logits = raw_val_logits / head.effective_temperature()
        nll_after = float(F.cross_entropy(cal_logits, va_y_t).item())
        cal_probs = torch.softmax(cal_logits, dim=-1).cpu().numpy()

    # Select calibrated confidence threshold balancing end-to-end binary accuracy & precision
    best_th = 0.52
    best_th_obj = -1.0
    for th in np.linspace(0.45, 0.78, 12):
        m_th = _eval_polarity_split(cal_probs, va_y, va_langs, threshold=float(th))
        obj = 0.50 * m_th["binary_precision_at_th"] + 0.50 * m_th["binary_acc_e2e_at_th"]
        if m_th["binary_coverage_at_th"] >= 0.50 and obj > best_th_obj:
            best_th_obj = obj
            best_th = float(round(float(th), 3))

    model.polarity_threshold = best_th
    final_m = _eval_polarity_split(cal_probs, va_y, va_langs, threshold=best_th)
    return {
        "best_epoch": best_epoch,
        "train_samples": len(train_samples),
        "train_samples_balanced": len(bal_train),
        "val_samples": len(val_samples),
        "final_train_loss": round(final_train_loss, 4),
        "temperature": round(float(head.effective_temperature().item()), 4),
        "val_nll_before_cal": round(nll_before, 4),
        "val_nll_after_cal": round(nll_after, 4),
        "polarity_threshold": best_th,
        **final_m,
    }


def _aggregate_seed_metrics(runs: Sequence[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs if k in r and r[k] is not None]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=0)), 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 100% Homegrown AI v3.0 Multi-Task Heads (5 Heads) on CUDA.")
    ap.add_argument("--seeds", type=str, default="42,123,2026", help="Comma-separated training seeds.")
    ap.add_argument("--dataset-seed", type=int, default=42, help="Fixed seed for doc-disjoint dataset split.")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--embed-batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=HOMEGROWN_MAX_LENGTH)
    ap.add_argument("--doc-router-k", type=int, default=20)
    ap.add_argument("--oos-top-k", type=int, default=3)
    ap.add_argument("--sft-max-qa-docs", type=int, default=2200)
    ap.add_argument("--sft-max-refusal-docs", type=int, default=550)
    ap.add_argument("--include-vi-qa", action="store_true")
    ap.add_argument("--vi-qa-dir", type=str, default="data/external_vi_qa")
    ap.add_argument("--ckpt-path", type=str, default="checkpoints/unified_zero_llm/heads.pt")
    ap.add_argument("--log-path", type=str, default=".research/heads_train_log.json")
    ap.add_argument(
        "--init-h1-h5-from",
        type=str,
        default="",
        help="Optional v3 checkpoint path to freeze proven H1-H5 weights and train Head 6 (3 seeds) incrementally.",
    )
    ap.add_argument(
        "--base-log-path",
        type=str,
        default="",
        help="Optional v3 train log JSON to carry forward verified H1-H5 multi-seed metrics when using --init-h1-h5-from.",
    )
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be specified via --seeds")

    t0 = time.perf_counter()
    set_deterministic_seed(args.dataset_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[Homegrown-AI-v4.0] Device={device} | Seeds={seeds} | max_length={args.max_length} | "
        f"doc_router_k={args.doc_router_k}"
    )

    # 1. Build leak-free doc-disjoint datasets for all 5 heads
    t_ds = time.perf_counter()
    vi_qa_path = Path(args.vi_qa_dir)
    if not vi_qa_path.is_absolute():
        vi_qa_path = REPO_ROOT / vi_qa_path
    ds = build_datasets(
        repo_root=REPO_ROOT,
        seed=args.dataset_seed,
        include_vi_qa=bool(args.include_vi_qa),
        vi_qa_dir=vi_qa_path,
        include_sft_en=True,
        sft_max_qa_docs=int(args.sft_max_qa_docs),
        sft_max_refusal_docs=int(args.sft_max_refusal_docs),
        doc_router_k=int(args.doc_router_k),
    )
    leakage_audit = ds["leakage_audit"]
    assert leakage_audit["overlap_count"] == 0, f"Leakage audit failed: {leakage_audit}"

    c_train: List[ContrastiveSample] = ds["contrastive_train"]
    c_val: List[ContrastiveSample] = ds["contrastive_val"]
    s_train: List[StructureSample] = ds["structure_train"]
    s_val: List[StructureSample] = ds["structure_val"]
    p_train_base: List[PairSample] = list(ds["pairs_train"])
    p_val_base: List[PairSample] = list(ds["pairs_val"])
    ep_train: List[DocRouterEpisode] = ds["doc_router_train"]
    ep_val: List[DocRouterEpisode] = ds["doc_router_val"]
    sp_train: List[SpanSample] = ds["spans_train"]
    sp_val: List[SpanSample] = ds["spans_val"]
    pol_train: List[PolaritySample] = ds["polarity_train"]
    pol_val: List[PolaritySample] = ds["polarity_val"]

    print(
        f"[Dataset] Zero-Leakage VERIFIED (overlap=0, sources={leakage_audit['benchmark_index']['sources_scanned_count']}) | "
        f"Head1 train={len(c_train)} val={len(c_val)} | "
        f"Head2 train={len(s_train)} val={len(s_val)} | "
        f"Head3 base train={len(p_train_base)} val={len(p_val_base)} | "
        f"Head4(K={args.doc_router_k}) ep train={len(ep_train)} val={len(ep_val)} | "
        f"Head5 span train={len(sp_train)} val={len(sp_val)} | "
        f"Head6 polarity train={len(pol_train)} val={len(pol_val)} ({time.perf_counter()-t_ds:.2f}s)"
    )

    # Fast incremental path: preserve proven H1-H5 weights and train Dual-Branch Head 6 across all seeds
    if args.init_h1_h5_from:
        base_ckpt_p = Path(args.init_h1_h5_from)
        if not base_ckpt_p.is_absolute():
            base_ckpt_p = REPO_ROOT / base_ckpt_p
        base_model, base_meta = UnifiedZeroLLMHeads.load_checkpoint(base_ckpt_p, map_location=device)
        base_model.eval()
        for p in base_model.parameters():
            p.requires_grad_(False)

        t_enc = time.perf_counter()
        encoder = get_homegrown_encoder(device=str(device))
        encoder.ensure_loaded()
        enc_info = encoder.info()
        pol_texts = [t for s in (pol_train + pol_val) for t in (s.query, s.evidence)]
        emb_table = RawEmbeddingTable.build(
            encoder, pol_texts, batch_size=args.embed_batch_size, max_length=args.max_length
        )
        embed_sec = time.perf_counter() - t_enc
        head1_vecs = emb_table.project_all_head1(base_model, device=device)

        h6_runs: List[Dict[str, Any]] = []
        best_h6_score = -1.0
        best_h6_seed = seeds[0]
        best_h6_state: Dict[str, torch.Tensor] = {}
        best_h6_th = 0.60
        best_h6_m: Dict[str, Any] = {}
        h6_sec_total = 0.0

        for seed in seeds:
            set_deterministic_seed(seed)
            base_model.polarity_head = UnifiedZeroLLMHeads().polarity_head.to(device)
            t_h6 = time.perf_counter()
            m6 = train_head6_polarity(
                base_model,
                pol_train,
                pol_val,
                emb_table,
                head1_vecs,
                device=device,
                epochs=min(args.epochs, 40),
                batch_size=64,
                seed=seed,
            )
            h6_sec_total += time.perf_counter() - t_h6
            h6_runs.append({"seed": seed, **m6})
            sc6 = 0.45 * float(m6["macro_f1"]) + 0.35 * float(m6["en_binary_acc"]) + 0.20 * float(m6["vi_binary_acc"])
            print(
                f"[Inc-Head6 Seed {seed}] MacroF1={m6['macro_f1']} Acc={m6['accuracy']} "
                f"BinAcc={m6['binary_acc']} (EN={m6['en_binary_acc']}, VI={m6['vi_binary_acc']}) "
                f"Prec@th={m6['binary_precision_at_th']} Cov@th={m6['binary_coverage_at_th']} "
                f"th={m6['polarity_threshold']} T={m6['temperature']}"
            )
            if sc6 > best_h6_score:
                best_h6_score = sc6
                best_h6_seed = seed
                best_h6_state = {k: v.detach().cpu().clone() for k, v in base_model.polarity_head.state_dict().items()}
                best_h6_th = float(base_model.polarity_threshold)
                best_h6_m = m6

        base_model.polarity_head.load_state_dict(best_h6_state)
        base_model.polarity_threshold = best_h6_th
        base_model.has_polarity_head = True
        base_model.provenance["trained_heads"] = list(UnifiedZeroLLMHeads().provenance["trained_heads"])
        base_model.eval()

        head6_summary = _aggregate_seed_metrics(
            h6_runs,
            ["accuracy", "macro_f1", "binary_acc", "en_binary_acc", "vi_binary_acc", "binary_precision_at_th", "binary_coverage_at_th", "temperature", "polarity_threshold"],
        )

        base_log: Dict[str, Any] = {}
        if args.base_log_path:
            blp = Path(args.base_log_path)
            if not blp.is_absolute():
                blp = REPO_ROOT / blp
            if blp.is_file():
                base_log = json.loads(blp.read_text(encoding="utf-8"))

        ckpt_path = REPO_ROOT / args.ckpt_path
        total_params = sum(p.numel() for p in base_model.parameters())
        extra_meta = dict(base_meta.get("extra_meta") or {})
        extra_meta.update(
            {
                "format_version": 4,
                "version": "v4.0",
                "head6_selected_seed": best_h6_seed,
                "head6_encoding": f"Head-1 projected (u, v) + extract_polarity_features(12-d) -> DualBranch PolarityHead(NO/YES/NEUTRAL)",
                "total_head_params": total_params,
                "leakage_audit": leakage_audit,
            }
        )
        merged_metrics = dict(base_meta.get("metrics") or {})
        merged_metrics["head6_polarity"] = best_h6_m
        ms_sum = dict(merged_metrics.get("multi_seed_summary") or {})
        ms_sum["head6_polarity"] = head6_summary
        merged_metrics["multi_seed_summary"] = ms_sum
        base_model.save_checkpoint(ckpt_path, metrics=merged_metrics, extra_meta=extra_meta)
        ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

        reloaded, reload_meta = UnifiedZeroLLMHeads.load_checkpoint(ckpt_path, map_location=device)
        assert reload_meta["format_version"] == 4 and reload_meta["has_polarity_head"] is True
        with torch.inference_mode():
            u_chk = torch.from_numpy(head1_vecs[:16]).to(device)
            pol12 = torch.rand((16, 12), device=device)
            assert torch.allclose(
                base_model.score_polarity(u_chk, u_chk, pol12),
                reloaded.score_polarity(u_chk, u_chk, pol12),
                atol=1e-6,
            )

        log_payload = dict(base_log) if base_log else {}
        log_payload["format_version"] = 4
        log_payload["version"] = "v4.0"
        log_payload["provenance"] = base_model.provenance
        log_payload["leakage_audit"] = leakage_audit
        log_payload["checkpoint"] = {
            "path": str(args.ckpt_path),
            "format_version": 4,
            "size_mb": round(ckpt_mb, 3),
            "total_params": total_params,
            "selected_seed": int(base_log.get("checkpoint", {}).get("selected_seed", best_h6_seed)),
            "head6_selected_seed": best_h6_seed,
            "reload_verified": True,
        }
        ds_block = dict(log_payload.get("dataset") or {})
        ds_block["head6_polarity_train"] = len(pol_train)
        ds_block["head6_polarity_val"] = len(pol_val)
        log_payload["dataset"] = ds_block
        m_block = dict(log_payload.get("metrics") or {})
        m_block["head6_polarity"] = best_h6_m
        m_sum = dict(m_block.get("multi_seed_summary") or {})
        m_sum["head6_polarity"] = head6_summary
        m_block["multi_seed_summary"] = m_sum
        m_block["head6_per_seed"] = h6_runs
        log_payload["metrics"] = m_block
        log_path = REPO_ROOT / args.log_path
        log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[DONE-INC] Saved {args.ckpt_path} ({ckpt_mb:.2f} MB, v4.0, H6 seed={best_h6_seed}) | "
            f"Embed={embed_sec:.1f}s | H6={h6_sec_total:.1f}s"
        )
        print(f"[3-Seed Summary Head6] {json.dumps(head6_summary)}")
        return

    # 2. Load frozen 100% homegrown Struct-HOPE + local_hash encoder & cache embeddings + token states ONCE
    t_enc = time.perf_counter()
    encoder = get_homegrown_encoder(device=str(device))
    encoder.ensure_loaded()
    enc_info = encoder.info()
    print(f"[Backbone] {enc_info}")

    all_texts: List[str] = []
    for c in c_train + c_val:
        all_texts.extend((c.query, c.pos_text, c.hard_neg_text))
    for s in s_train + s_val:
        all_texts.append(s.text)
    for p in p_train_base + p_val_base:
        all_texts.extend((p.query, p.candidate))
    for sp in ("train", "val"):
        all_texts.extend(ds["oos_queries_by_split"][sp])
        all_texts.extend(txt for _did, txt in ds["passages_by_split"][sp])
    for ep in ep_train + ep_val:
        all_texts.append(ep.query)
        for cand in ep.candidates:
            all_texts.extend(cand.texts)
    for sp_item in sp_train + sp_val:
        all_texts.append(sp_item.query)
    for pol_item in pol_train + pol_val:
        all_texts.extend((pol_item.query, pol_item.evidence))

    emb_table = RawEmbeddingTable.build(
        encoder, all_texts, batch_size=args.embed_batch_size, max_length=args.max_length
    )
    embed_sec = time.perf_counter() - t_enc
    print(f"[Raw Embeddings Cached] {emb_table.raw_vecs.shape[0]} unique texts in {embed_sec:.2f}s")

    t_tok = time.perf_counter()
    tok_table = TokenHiddenTable.build(
        encoder,
        [sp_item.context for sp_item in sp_train + sp_val],
        batch_size=64,
        max_length=args.max_length,
    )
    tok_cache_sec = time.perf_counter() - t_tok
    print(
        f"[Token Hidden States Cached] {tok_table.hidden_fp16.shape[0]} unique span contexts "
        f"shape={tuple(tok_table.hidden_fp16.shape)} fp16 in {tok_cache_sec:.2f}s"
    )

    # Head 2 tensors (raw frozen embeddings — identical across seeds)
    h2_train_emb = emb_table.lookup_raw([s.text for s in s_train])
    h2_val_emb = emb_table.lookup_raw([s.text for s in s_val])
    h2_train_lay = np.asarray([s.layout_features for s in s_train], dtype=np.float32)
    h2_val_lay = np.asarray([s.layout_features for s in s_val], dtype=np.float32)
    h2_train_y = np.asarray([s.label_id for s in s_train], dtype=np.int64)
    h2_val_y = np.asarray([s.label_id for s in s_val], dtype=np.int64)

    # 3. Train ALL 5 heads across all seeds and retain the best Val composite checkpoint
    per_seed_results: List[Dict[str, Any]] = []
    best_model: Optional[UnifiedZeroLLMHeads] = None
    best_seed: int = seeds[0]
    best_composite: float = -1.0
    best_metrics_pack: Dict[str, Any] = {}
    timings = {"head1": 0.0, "head2": 0.0, "head3": 0.0, "head4": 0.0, "head5": 0.0, "head6": 0.0}

    for seed in seeds:
        set_deterministic_seed(seed)
        model = UnifiedZeroLLMHeads().to(device)

        # Stage A: Train & freeze Head 1 v4 (Contrastive Projection 384 -> 768 -> 384, EN+VI balanced)
        t_h1 = time.perf_counter()
        head1_m = train_head1_contrastive(
            model,
            c_train,
            c_val,
            emb_table,
            device=device,
            epochs=min(args.epochs, 24),
            batch_size=max(args.batch_size, 128),
            seed=seed,
        )
        h1_sec = time.perf_counter() - t_h1
        timings["head1"] += h1_sec

        # Project entire vocabulary through frozen Head 1 for Head 3 v3, Head 4 v3 & Head 5
        head1_vecs = emb_table.project_all_head1(model, device=device)

        # Stage B: Train Head 2 (Structure Classifier on RAW frozen embeddings)
        t_h2 = time.perf_counter()
        head2_m = train_head2_structure(
            model,
            h2_train_emb,
            h2_train_lay,
            h2_train_y,
            h2_val_emb,
            h2_val_lay,
            h2_val_y,
            device=device,
            epochs=args.epochs,
            batch_size=64,
            seed=seed,
        )
        h2_sec = time.perf_counter() - t_h2
        timings["head2"] += h2_sec

        # Mine OOS hard negatives using Head-1 projected embeddings (matching Head 3 v3 runtime!)
        p_train_seed = list(p_train_base)
        p_val_seed = list(p_val_base)
        oos_cos_stats: Dict[str, float] = {}
        for sp, target_list in (("train", p_train_seed), ("val", p_val_seed)):
            oos_qs = ds["oos_queries_by_split"][sp]
            passages = ds["passages_by_split"][sp]
            q_vecs = head1_vecs[emb_table.indices(oos_qs)]
            p_vecs = head1_vecs[emb_table.indices([p[1] for p in passages])]
            sims = np.matmul(q_vecs, p_vecs.T)
            top1_cos = np.max(sims, axis=1)
            oos_cos_stats[f"{sp}_oos_top1_cos_mean"] = round(float(np.mean(top1_cos)), 4)
            oos_cos_stats[f"{sp}_oos_top1_cos_p90"] = round(float(np.percentile(top1_cos, 90)), 4)
            mined = mine_oos_hard_negatives(
                oos_qs,
                passages,
                q_vecs,
                p_vecs,
                split=sp,
                top_k=args.oos_top_k,
                include_unigram_collision=True,
            )
            target_list.extend(mined)

        # Stage C: Train Head 3 v3 (Sentence Relevance & Refusal Gate 1540 -> 384 -> 96 -> 2)
        t_h3 = time.perf_counter()
        head3_m = train_head3_sentence_refusal(
            model,
            p_train_seed,
            p_val_seed,
            emb_table,
            head1_vecs,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=seed,
        )
        h3_sec = time.perf_counter() - t_h3
        timings["head3"] += h3_sec
        head3_m["oos_cosine_floor"] = oos_cos_stats

        # Stage D: Train Head 4 v3 (Coarse-to-Fine DocRouter 1160 -> 256 -> 64 -> 1 on K=20 episodes)
        t_h4 = time.perf_counter()
        head4_m = train_head4_doc_router(
            model,
            ep_train,
            ep_val,
            emb_table,
            head1_vecs,
            device=device,
            epochs=min(args.epochs, 35),
            batch_size=64,
            seed=seed,
        )
        h4_sec = time.perf_counter() - t_h4
        timings["head4"] += h4_sec

        # Stage E: Train Head 5 (Extractive Sub-Span Pointer over Struct-HOPE Token States)
        t_h5 = time.perf_counter()
        head5_m = train_head5_answer_span(
            model,
            sp_train,
            sp_val,
            emb_table,
            head1_vecs,
            tok_table,
            device=device,
            epochs=min(args.epochs, 30),
            batch_size=64,
            seed=seed,
        )
        h5_sec = time.perf_counter() - t_h5
        timings["head5"] += h5_sec

        # Stage F: Train Head 6 v4 (Polarity / Yes-No & Entailment Head, 1548 -> 256 -> 64 -> 3)
        t_h6 = time.perf_counter()
        head6_m = train_head6_polarity(
            model,
            pol_train,
            pol_val,
            emb_table,
            head1_vecs,
            device=device,
            epochs=min(args.epochs, 35),
            batch_size=64,
            seed=seed,
        )
        h6_sec = time.perf_counter() - t_h6
        timings["head6"] += h6_sec

        composite = (
            0.18 * (0.5 * head1_m["vi_mrr_at_5"] + 0.5 * head1_m["en_mrr_at_5"])
            + 0.12 * float(head2_m["macro_f1"])
            + 0.22 * (
                0.35 * float(head3_m["relevance_f1"])
                + 0.45 * float(head3_m["refusal_f1"])
                + 0.20 * float(head3_m["sent_ans_acc1"])
            )
            + 0.18 * (0.5 * float(head4_m["vi_top1_acc"]) + 0.5 * float(head4_m["en_top1_acc"]))
            + 0.16 * (0.5 * float(head5_m["vi_f1"]) + 0.5 * float(head5_m["en_f1"]))
            + 0.14 * (0.5 * float(head6_m["macro_f1"]) + 0.5 * float(head6_m["binary_acc"]))
        )
        print(
            f"[Seed {seed}] "
            f"H1v4(ep={head1_m['best_epoch']} VI MRR5={head1_m['vi_mrr_at_5']}, EN MRR5={head1_m['en_mrr_at_5']}) | "
            f"H2(MacroF1={head2_m['macro_f1']}) | "
            f"H3v3(RelF1={head3_m['relevance_f1']}, RefF1={head3_m['refusal_f1']}, OOS_FAR={head3_m.get('oos_hard_far')}, SentAcc1={head3_m['sent_ans_acc1']}) | "
            f"H4v3(VI Top1={head4_m['vi_top1_acc']}, EN Top1={head4_m['en_top1_acc']}) | "
            f"H5(EM={head5_m['val_em']}/F1={head5_m['val_f1']} [VI={head5_m['vi_f1']}, EN={head5_m['en_f1']}]) | "
            f"H6v4(MacroF1={head6_m['macro_f1']}, BinAcc={head6_m['binary_acc']} [EN={head6_m['en_binary_acc']}, VI={head6_m['vi_binary_acc']}], th={head6_m['polarity_threshold']}, T={head6_m['temperature']}) | "
            f"comp={composite:.4f}"
        )

        per_seed_results.append(
            {
                "seed": seed,
                "composite_score": round(composite, 4),
                "train_sec": {
                    "head1": round(h1_sec, 2),
                    "head2": round(h2_sec, 2),
                    "head3": round(h3_sec, 2),
                    "head4": round(h4_sec, 2),
                    "head5": round(h5_sec, 2),
                    "head6": round(h6_sec, 2),
                },
                "head1_contrastive": head1_m,
                "head2_structure": head2_m,
                "head3_sentence_refusal": head3_m,
                "head4_doc_router": head4_m,
                "head5_answer_span": head5_m,
                "head6_polarity": head6_m,
            }
        )
        if composite > best_composite:
            best_composite = composite
            best_seed = seed
            best_model = model
            best_metrics_pack = {
                "head1_contrastive": head1_m,
                "head2_structure": head2_m,
                "head3_sentence_refusal": head3_m,
                "head4_doc_router": head4_m,
                "head5_answer_span": head5_m,
                "head6_polarity": head6_m,
            }

    assert best_model is not None

    head1_summary = _aggregate_seed_metrics(
        [r["head1_contrastive"] for r in per_seed_results],
        ["vi_mrr_at_5", "en_mrr_at_5", "vi_margin", "en_margin", "en_pos_cos", "en_wrong_doc_cos", "res_scale"],
    )
    head2_summary = _aggregate_seed_metrics(
        [r["head2_structure"] for r in per_seed_results],
        ["macro_f1", "weighted_f1", "accuracy"],
    )
    head3_summary = _aggregate_seed_metrics(
        [r["head3_sentence_refusal"] for r in per_seed_results],
        [
            "relevance_f1",
            "relevance_accuracy",
            "refusal_f1",
            "refusal_accuracy",
            "answerable_f1",
            "far",
            "frr",
            "oos_hard_far",
            "sent_ans_acc1",
            "sent_ans_mrr",
            "sent_ans_margin_mean",
            "vi_sent_ans_acc1",
            "vi_sent_ans_mrr",
            "en_sent_ans_acc1",
            "en_sent_ans_mrr",
            "temperature_rel",
            "temperature_ans",
            "refusal_threshold",
        ],
    )
    head4_summary = _aggregate_seed_metrics(
        [r["head4_doc_router"] for r in per_seed_results],
        ["vi_top1_acc", "vi_top3_recall", "vi_mrr", "en_top1_acc", "en_top3_recall", "en_mrr", "overall_top1_acc", "overall_mrr", "temperature"],
    )
    head5_summary = _aggregate_seed_metrics(
        [r["head5_answer_span"] for r in per_seed_results],
        ["val_em", "val_f1", "vi_em", "vi_f1", "en_em", "en_f1", "temperature"],
    )
    head6_summary = _aggregate_seed_metrics(
        [r["head6_polarity"] for r in per_seed_results],
        ["accuracy", "macro_f1", "binary_acc", "en_binary_acc", "vi_binary_acc", "binary_precision_at_th", "binary_coverage_at_th", "temperature", "polarity_threshold"],
    )

    # 4. Save best checkpoint (`format_version: 4`) & verify exact roundtrip reload across ALL 6 heads
    ckpt_path = REPO_ROOT / args.ckpt_path
    total_params = sum(p.numel() for p in best_model.parameters())
    extra_meta = {
        "format_version": 4,
        "version": "v4.0",
        "seeds": seeds,
        "selected_seed": best_seed,
        "dataset_seed": args.dataset_seed,
        "max_length": args.max_length,
        "doc_router_k": int(args.doc_router_k),
        "fusion_alpha": encoder.fusion_alpha,
        "head1_encoding": f"encode_raw_embeddings(max_length={args.max_length}, normalize=True) -> ContrastiveProjectionHead(768)",
        "head2_encoding": f"encode_raw_embeddings(max_length={args.max_length}, normalize=True)",
        "head3_encoding": f"Head-1 projected encode_queries / encode_passages (max_length={args.max_length})",
        "head4_encoding": f"Head-1 projected (u, d_max, d_mean) + extract_doc_router_features(6-d), K={args.doc_router_k}",
        "head5_encoding": f"encode_token_hidden_states(max_length={args.max_length}, L2-norm per token) + Head-1 query_vec",
        "head6_encoding": f"Head-1 projected (u, v) + extract_polarity_features(12-d) -> PolarityHead(NO/YES/NEUTRAL)",
        "total_head_params": total_params,
        "leakage_audit": leakage_audit,
    }
    best_model.save_checkpoint(
        ckpt_path,
        metrics={
            "selected_seed": best_seed,
            **best_metrics_pack,
            "multi_seed_summary": {
                "head1_contrastive": head1_summary,
                "head2_structure": head2_summary,
                "head3_sentence_refusal": head3_summary,
                "head4_doc_router": head4_summary,
                "head5_answer_span": head5_summary,
                "head6_polarity": head6_summary,
            },
        },
        extra_meta=extra_meta,
    )
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # Roundtrip reload verification across all 6 heads
    reloaded, reload_meta = UnifiedZeroLLMHeads.load_checkpoint(ckpt_path, map_location=device)
    assert reload_meta["format_version"] == 4
    assert reload_meta["has_answer_span_head"] is True
    assert reload_meta["has_polarity_head"] is True
    best_model.eval()
    with torch.inference_mode():
        x_chk = torch.from_numpy(h2_val_emb[:16]).to(device)
        z1 = best_model.project_contrastive(x_chk)
        z2 = reloaded.project_contrastive(x_chk)
        c1 = best_model.classify_structure(x_chk, torch.from_numpy(h2_val_lay[:16]).to(device))
        c2 = reloaded.classify_structure(x_chk, torch.from_numpy(h2_val_lay[:16]).to(device))
        lex4 = torch.rand((16, 4), device=device)
        r1 = best_model.score_sentence_refusal(z1, z1, lex4)
        r2 = reloaded.score_sentence_refusal(z2, z2, lex4)
        lex6 = torch.rand((16, 6), device=device)
        d1 = best_model.score_doc_router(z1, z1, z1, lex6)
        d2 = reloaded.score_doc_router(z2, z2, z2, lex6)
        h_tok = torch.from_numpy(tok_table.hidden_fp16[:16]).to(device=device, dtype=torch.float32)
        m_tok = torch.from_numpy(tok_table.mask_u8[:16]).to(device=device, dtype=torch.float32)
        s1_a, e1_a = best_model.predict_answer_span(h_tok, m_tok, z1)
        s2_a, e2_a = reloaded.predict_answer_span(h_tok, m_tok, z2)
        pol12 = torch.rand((16, 12), device=device)
        p1 = best_model.score_polarity(z1, z1, pol12)
        p2 = reloaded.score_polarity(z2, z2, pol12)
        if not (
            torch.allclose(z1, z2, atol=1e-6)
            and torch.allclose(c1, c2, atol=1e-6)
            and torch.allclose(r1, r2, atol=1e-6)
            and torch.allclose(d1, d2, atol=1e-6)
            and torch.allclose(s1_a, s2_a, atol=1e-6)
            and torch.allclose(e1_a, e2_a, atol=1e-6)
            and torch.allclose(p1, p2, atol=1e-6)
        ):
            raise RuntimeError("Checkpoint reload verification failed!")

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    wall_sec = round(time.perf_counter() - t0, 2)

    log_payload: Dict[str, Any] = {
        "format_version": 4,
        "version": "v4.0",
        "provenance": best_model.provenance,
        "leakage_audit": leakage_audit,
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "peak_vram_mb": peak_vram_mb,
            "wall_clock_sec": wall_sec,
            "embed_cache_sec": round(embed_sec, 2),
            "token_cache_sec": round(tok_cache_sec, 2),
            "head_train_sec_total": {k: round(v, 2) for k, v in timings.items()},
        },
        "backbone_info": enc_info,
        "checkpoint": {
            "path": str(args.ckpt_path),
            "format_version": 4,
            "size_mb": round(ckpt_mb, 3),
            "total_params": total_params,
            "selected_seed": best_seed,
            "reload_verified": True,
        },
        "config": {
            **best_model.config,
            "seeds": seeds,
            "selected_seed": best_seed,
            "dataset_seed": args.dataset_seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "doc_router_k": int(args.doc_router_k),
            "fusion_alpha": encoder.fusion_alpha,
            "oos_top_k": args.oos_top_k,
            "sft_max_qa_docs": args.sft_max_qa_docs,
            "sft_max_refusal_docs": args.sft_max_refusal_docs,
        },
        "dataset": {
            "train_doc_count": len(ds["doc_ids_by_split"]["train"]),
            "val_doc_count": len(ds["doc_ids_by_split"]["val"]),
            "unique_texts_encoded": int(emb_table.raw_vecs.shape[0]),
            "unique_span_contexts_encoded": int(tok_table.hidden_fp16.shape[0]),
            "head1_contrastive_train": len(c_train),
            "head1_contrastive_val": len(c_val),
            "head2_structure_train": len(s_train),
            "head2_structure_val": len(s_val),
            "head3_base_pairs_train": len(p_train_base),
            "head3_base_pairs_val": len(p_val_base),
            "head4_episodes_train": len(ep_train),
            "head4_episodes_val": len(ep_val),
            "head5_spans_train": len(sp_train),
            "head5_spans_val": len(sp_val),
            "head6_polarity_train": len(pol_train),
            "head6_polarity_val": len(pol_val),
        },
        "metrics": {
            "selected_seed": best_seed,
            **best_metrics_pack,
            "multi_seed_summary": {
                "seeds": seeds,
                "head1_contrastive": head1_summary,
                "head2_structure": head2_summary,
                "head3_sentence_refusal": head3_summary,
                "head4_doc_router": head4_summary,
                "head5_answer_span": head5_summary,
                "head6_polarity": head6_summary,
            },
            "per_seed": per_seed_results,
        },
    }

    log_path = REPO_ROOT / args.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] Saved {args.ckpt_path} ({ckpt_mb:.2f} MB, v4.0, seed={best_seed}) & {args.log_path} | "
        f"Peak VRAM={peak_vram_mb} MB | Total={wall_sec}s"
    )
    print(f"[3-Seed Summary Head1] {json.dumps(head1_summary)}")
    print(f"[3-Seed Summary Head2] {json.dumps(head2_summary)}")
    print(f"[3-Seed Summary Head3] {json.dumps(head3_summary)}")
    print(f"[3-Seed Summary Head4] {json.dumps(head4_summary)}")
    print(f"[3-Seed Summary Head5] {json.dumps(head5_summary)}")
    print(f"[3-Seed Summary Head6] {json.dumps(head6_summary)}")


if __name__ == "__main__":
    main()
