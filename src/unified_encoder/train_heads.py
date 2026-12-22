"""
GPU Training & Calibration Pipeline for 100% Homegrown Zero-LLM Multi-Task Heads (Milestones 2 & 3).

Trains across multiple deterministic seeds (default: 42, 123, 2026):
  - Head 2 (`StructureClassifierHead`): 6-class document line structure classifier
  - Head 3 (`SentenceRefusalHead`): sentence relevance + refusal verification gate
on cached 384-d embeddings from frozen 100% homegrown `StructHopeHomegrownEncoder`
(`checkpoints/struct_hope_sft/best.pt` + `embed_text_local`).

Outputs:
  - Checkpoint: `checkpoints/unified_zero_llm/heads.pt` (< 5 MB)
  - Train log:  `.research/heads_train_log.json` (per-seed metrics + mean +/- std)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.unified_encoder.dataset_builder import (
    REPO_ROOT,
    PairSample,
    StructureSample,
    build_datasets,
    mine_oos_hard_negatives,
)
from src.unified_encoder.model import (
    NUM_STRUCTURE_LABELS,
    STRUCTURE_LABELS,
    UnifiedZeroLLMHeads,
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
) -> Dict[str, float]:
    """
    Evaluate refusal gate at `threshold`:
      - Answer if `ans_prob >= threshold`, Refuse if `ans_prob < threshold`.
      - FAR (False Answer Rate) = P(pred_ans=1 | ans_true=0)
      - FRR (False Refusal Rate) = P(pred_ans=0 | ans_true=1)
      - Refusal F1 treats `refuse` (`ans==0`) as the positive detection class.
    """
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


# ---------------------------------------------------------------------------
# Embedding caching helpers (frozen homegrown Struct-HOPE + local_hash)
# ---------------------------------------------------------------------------

def _encode_unique(
    encoder: StructHopeHomegrownEncoder,
    texts: Sequence[str],
    mode: str,
    batch_size: int = 64,
    max_length: int = HOMEGROWN_MAX_LENGTH,
) -> np.ndarray:
    """Encode a list of texts by deduplicating identical strings first -> [N, 384] float32."""
    unique_texts: List[str] = []
    text_to_idx: Dict[str, int] = {}
    map_idx = np.empty(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        idx = text_to_idx.get(t)
        if idx is None:
            idx = len(unique_texts)
            text_to_idx[t] = idx
            unique_texts.append(t)
        map_idx[i] = idx

    if mode == "raw":
        u_vecs = encoder.encode_raw_embeddings(unique_texts, batch_size=batch_size, max_length=max_length, normalize=True)
    elif mode == "query":
        u_vecs = encoder.encode_queries(unique_texts, batch_size=batch_size, max_length=max_length)
    elif mode == "passage":
        u_vecs = encoder.encode_passages(unique_texts, batch_size=batch_size, max_length=max_length)
    else:
        raise ValueError(f"Unknown encode mode: {mode}")

    return u_vecs[map_idx]


# ---------------------------------------------------------------------------
# Head 2 & Head 3 training loops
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

    # Smooth inverse-frequency class weights normalized to mean 1.0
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
            val_logits = head(val_emb_t, val_layout_t)  # [N_val, 6]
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


def train_head3_sentence_refusal(
    model: UnifiedZeroLLMHeads,
    train_u: np.ndarray,
    train_v: np.ndarray,
    train_lex: np.ndarray,
    train_y: np.ndarray,  # [N, 2] float32 -> [rel, ans]
    val_u: np.ndarray,
    val_v: np.ndarray,
    val_lex: np.ndarray,
    val_y: np.ndarray,  # [N_val, 2] float32
    val_pair_types: Sequence[str],
    *,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    patience: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    head = model.sentence_refusal_head.to(device)

    # Positive class weights for balanced BCE
    pos_rel = max(float(np.sum(train_y[:, 0] == 1)), 1.0)
    neg_rel = max(float(np.sum(train_y[:, 0] == 0)), 1.0)
    pos_ans = max(float(np.sum(train_y[:, 1] == 1)), 1.0)
    neg_ans = max(float(np.sum(train_y[:, 1] == 0)), 1.0)
    pw_rel = torch.tensor([min(2.5, max(0.5, neg_rel / pos_rel))], dtype=torch.float32, device=device)
    pw_ans = torch.tensor([min(2.5, max(0.5, neg_ans / pos_ans))], dtype=torch.float32, device=device)

    bce_rel = nn.BCEWithLogitsLoss(pos_weight=pw_rel)
    bce_ans = nn.BCEWithLogitsLoss(pos_weight=pw_ans)

    # Optimize MLP weights only during main loop; temperature is calibrated afterward on Val
    mlp_params = [p for name, p in head.named_parameters() if name != "temperature"]
    optimizer = torch.optim.AdamW(mlp_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    g = torch.Generator()
    g.manual_seed(seed + 1)
    train_ds = TensorDataset(
        torch.from_numpy(train_u).float(),
        torch.from_numpy(train_v).float(),
        torch.from_numpy(train_lex).float(),
        torch.from_numpy(train_y).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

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

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for bu, bv, blex, by in train_loader:
            bu, bv, blex, by = bu.to(device), bv.to(device), blex.to(device), by.to(device)
            # Subtle lexical-feature dropout (15% of batch) so Head 3 relies on neural representations too
            drop_mask = (torch.rand((blex.shape[0], 1), device=device) < 0.15).float()
            blex_aug = blex * (1.0 - 0.75 * drop_mask)
            optimizer.zero_grad(set_to_none=True)
            logits = head(bu, bv, blex_aug, apply_temperature=False)  # [B, 2]
            loss_rel = bce_rel(logits[:, 0:1], by[:, 0:1])
            loss_ans = bce_ans(logits[:, 1:2], by[:, 1:2])
            loss = loss_rel + 1.25 * loss_ans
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
            v_logits = head(val_u_t, val_v_t, val_lex_t, apply_temperature=False)  # [N_val, 2]
            v_probs = torch.sigmoid(v_logits).cpu().numpy()

        rel_f1 = compute_binary_f1(val_rel_true, (v_probs[:, 0] >= 0.5).astype(np.int64))["f1"]
        ref_m = compute_refusal_metrics(val_ans_true, v_probs[:, 1], threshold=0.5)
        composite = 0.45 * rel_f1 + 0.55 * ref_m["refusal_f1"]
        train_loss = total_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_rel_f1": rel_f1,
                "val_refusal_f1": ref_m["refusal_f1"],
                "val_far": ref_m["far"],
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

    # --- Post-hoc Validation Temperature Calibration (minimizing Val NLL) ---
    with torch.no_grad():
        raw_val_logits = head(val_u_t, val_v_t, val_lex_t, apply_temperature=False).detach().clone()
    val_y_t = torch.from_numpy(val_y).float().to(device)
    nll_before = float(F.binary_cross_entropy_with_logits(raw_val_logits, val_y_t).item())

    head.temperature.data.fill_(1.0)
    temp_opt = torch.optim.LBFGS([head.temperature], lr=0.25, max_iter=50)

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

    # --- Validation Threshold Calibration ---
    # 1) Relevance threshold maximizing Val Relevance F1
    best_rel_th = 0.5
    best_rel_f1 = -1.0
    for th in np.linspace(0.20, 0.80, 61):
        f1 = compute_binary_f1(val_rel_true, (cal_probs[:, 0] >= th).astype(np.int64))["f1"]
        if f1 > best_rel_f1:
            best_rel_f1 = f1
            best_rel_th = float(th)

    # 2) Refusal threshold maximizing Val Refusal F1 subject to FAR <= 10%
    #    Bounded to [0.30, 0.75] with mild calibration prior toward 0.50 to avoid extreme cutoff overfitting
    best_ref_th = 0.5
    best_ref_score = -1.0
    best_fallback_th = 0.5
    best_fallback_far = 1.1
    for th in np.linspace(0.30, 0.75, 46):
        m = compute_refusal_metrics(val_ans_true, cal_probs[:, 1], threshold=float(th), pair_types=val_pair_types)
        if m["far"] <= 0.10:
            score = m["refusal_f1"] + 0.05 * m["answerable_f1"] - 0.015 * ((float(th) - 0.50) ** 2)
            if score > best_ref_score:
                best_ref_score = score
                best_ref_th = float(th)
        if m["far"] < best_fallback_far:
            best_fallback_far = m["far"]
            best_fallback_th = float(th)

    if best_ref_score < 0.0:
        best_ref_th = best_fallback_th

    model.relevance_threshold = round(best_rel_th, 4)
    model.refusal_threshold = round(best_ref_th, 4)

    rel_final = compute_binary_f1(val_rel_true, (cal_probs[:, 0] >= best_rel_th).astype(np.int64))
    ref_final = compute_refusal_metrics(val_ans_true, cal_probs[:, 1], threshold=best_ref_th, pair_types=val_pair_types)

    return {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "final_train_loss": history[best_epoch - 1]["train_loss"] if best_epoch > 0 else 0.0,
        "temperature": round(float(head.effective_temperature().item()), 4),
        "val_nll_before_cal": round(nll_before, 4),
        "val_nll_after_cal": round(nll_after, 4),
        "relevance_threshold": round(best_rel_th, 4),
        "relevance_f1": rel_final["f1"],
        "relevance_precision": rel_final["precision"],
        "relevance_recall": rel_final["recall"],
        "relevance_accuracy": rel_final["accuracy"],
        **ref_final,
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
    ap = argparse.ArgumentParser(description="Train 100% Homegrown Zero-LLM Multi-Task Heads on GTX 1650 Ti.")
    ap.add_argument("--seeds", type=str, default="42,123,2026", help="Comma-separated training seeds for mean +/- std.")
    ap.add_argument("--dataset-seed", type=int, default=42, help="Fixed seed for doc-disjoint dataset construction.")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--embed-batch-size", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=HOMEGROWN_MAX_LENGTH)
    ap.add_argument("--oos-top-k", type=int, default=3)
    ap.add_argument("--include-vi-qa", action="store_true", help="Include prepared UIT-ViQuAD2.0 + ViMQA Head 3 pairs from data/external_vi_qa/.")
    ap.add_argument("--vi-qa-dir", type=str, default="data/external_vi_qa")
    ap.add_argument("--vi-qa-max-train-pairs", type=int, default=8000)
    ap.add_argument("--vi-qa-max-val-pairs", type=int, default=1600)
    ap.add_argument("--ckpt-path", type=str, default="checkpoints/unified_zero_llm/heads.pt")
    ap.add_argument("--log-path", type=str, default=".research/heads_train_log.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed must be specified via --seeds")

    t0 = time.perf_counter()
    set_deterministic_seed(args.dataset_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"[Homegrown-Zero-LLM] Device={device} | Seeds={seeds} | max_length={args.max_length}")

    # 1. Build doc-disjoint datasets (fixed dataset_seed so all training seeds evaluate on identical Val split)
    t_ds = time.perf_counter()
    vi_qa_path = Path(args.vi_qa_dir)
    if not vi_qa_path.is_absolute():
        vi_qa_path = REPO_ROOT / vi_qa_path
    ds = build_datasets(
        repo_root=REPO_ROOT,
        seed=args.dataset_seed,
        include_vi_qa=bool(args.include_vi_qa),
        vi_qa_dir=vi_qa_path,
        vi_qa_max_train_pairs=int(args.vi_qa_max_train_pairs),
        vi_qa_max_val_pairs=int(args.vi_qa_max_val_pairs),
    )
    s_train: List[StructureSample] = ds["structure_train"]
    s_val: List[StructureSample] = ds["structure_val"]
    p_train: List[PairSample] = list(ds["pairs_train"])
    p_val: List[PairSample] = list(ds["pairs_val"])
    print(
        f"[Dataset] Doc-disjoint: train_docs={len(ds['doc_ids_by_split']['train'])}, "
        f"val_docs={len(ds['doc_ids_by_split']['val'])} | "
        f"Head2 train={len(s_train)}, val={len(s_val)} | "
        f"Head3 pre-OOS train={len(p_train)}, val={len(p_val)} ({time.perf_counter()-t_ds:.2f}s)"
    )

    # 2. Load frozen 100% homegrown Struct-HOPE + local_hash encoder & precompute embeddings
    t_enc = time.perf_counter()
    encoder = get_homegrown_encoder(device=str(device))
    encoder.ensure_loaded()
    enc_info = encoder.info()
    print(f"[Backbone] {enc_info}")

    # Mine top-K OOS hard negatives strictly within each split's own document pool
    oos_cos_stats: Dict[str, float] = {}
    for sp, target_list in (("train", p_train), ("val", p_val)):
        oos_qs = ds["oos_queries_by_split"][sp]
        passages = ds["passages_by_split"][sp]
        q_vecs = _encode_unique(
            encoder, oos_qs, mode="query", batch_size=args.embed_batch_size, max_length=args.max_length
        )
        p_vecs = _encode_unique(
            encoder, [p[1] for p in passages], mode="passage", batch_size=args.embed_batch_size, max_length=args.max_length
        )
        sims = np.matmul(q_vecs, p_vecs.T)
        top1_cos = np.max(sims, axis=1)
        oos_cos_stats[f"{sp}_oos_top1_cos_mean"] = round(float(np.mean(top1_cos)), 4)
        oos_cos_stats[f"{sp}_oos_top1_cos_p90"] = round(float(np.percentile(top1_cos, 90)), 4)
        mined = mine_oos_hard_negatives(oos_qs, passages, q_vecs, p_vecs, split=sp, top_k=args.oos_top_k)
        target_list.extend(mined)

    # Cache Head 2 embeddings (raw normalized homegrown embeddings)
    h2_train_emb = _encode_unique(
        encoder, [s.text for s in s_train], mode="raw", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h2_val_emb = _encode_unique(
        encoder, [s.text for s in s_val], mode="raw", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h2_train_lay = np.asarray([s.layout_features for s in s_train], dtype=np.float32)
    h2_val_lay = np.asarray([s.layout_features for s in s_val], dtype=np.float32)
    h2_train_y = np.asarray([s.label_id for s in s_train], dtype=np.int64)
    h2_val_y = np.asarray([s.label_id for s in s_val], dtype=np.int64)

    # Cache Head 3 embeddings (`encode_queries` for u, `encode_passages` for v)
    h3_train_u = _encode_unique(
        encoder, [p.query for p in p_train], mode="query", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h3_train_v = _encode_unique(
        encoder, [p.candidate for p in p_train], mode="passage", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h3_train_lex = np.asarray([p.lex_features for p in p_train], dtype=np.float32)
    h3_train_y = np.asarray([[p.rel_label, p.ans_label] for p in p_train], dtype=np.float32)

    h3_val_u = _encode_unique(
        encoder, [p.query for p in p_val], mode="query", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h3_val_v = _encode_unique(
        encoder, [p.candidate for p in p_val], mode="passage", batch_size=args.embed_batch_size, max_length=args.max_length
    )
    h3_val_lex = np.asarray([p.lex_features for p in p_val], dtype=np.float32)
    h3_val_y = np.asarray([[p.rel_label, p.ans_label] for p in p_val], dtype=np.float32)
    h3_val_types = [p.pair_type for p in p_val]

    embed_sec = time.perf_counter() - t_enc
    print(
        f"[Embeddings Cached] {embed_sec:.2f}s | Head3 final train={len(p_train)}, val={len(p_val)} | "
        f"OOS top-1 cosine floor={oos_cos_stats}"
    )

    # 3. Train both heads across all seeds and retain the best Val composite checkpoint
    per_seed_results: List[Dict[str, Any]] = []
    best_model: UnifiedZeroLLMHeads | None = None
    best_seed: int = seeds[0]
    best_composite: float = -1.0
    best_h2_metrics: Dict[str, Any] = {}
    best_h3_metrics: Dict[str, Any] = {}
    total_h2_sec = 0.0
    total_h3_sec = 0.0

    for seed in seeds:
        set_deterministic_seed(seed)
        model = UnifiedZeroLLMHeads().to(device)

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
            batch_size=args.batch_size,
            seed=seed,
        )
        h2_sec = time.perf_counter() - t_h2
        total_h2_sec += h2_sec

        t_h3 = time.perf_counter()
        head3_m = train_head3_sentence_refusal(
            model,
            h3_train_u,
            h3_train_v,
            h3_train_lex,
            h3_train_y,
            h3_val_u,
            h3_val_v,
            h3_val_lex,
            h3_val_y,
            h3_val_types,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=seed,
        )
        h3_sec = time.perf_counter() - t_h3
        total_h3_sec += h3_sec

        composite = (
            0.40 * float(head2_m["macro_f1"])
            + 0.30 * float(head3_m["relevance_f1"])
            + 0.30 * float(head3_m["refusal_f1"])
        )
        print(
            f"[Seed {seed}] Head2 Macro-F1={head2_m['macro_f1']} (Acc={head2_m['accuracy']}) | "
            f"Head3 Rel-F1={head3_m['relevance_f1']} Ref-F1={head3_m['refusal_f1']} "
            f"FAR={head3_m['far']} OOS-FAR={head3_m.get('oos_hard_far')} "
            f"T={head3_m['temperature']} th_ref={head3_m['refusal_threshold']} | comp={composite:.4f}"
        )
        per_seed_results.append(
            {
                "seed": seed,
                "composite_score": round(composite, 4),
                "head2_train_sec": round(h2_sec, 2),
                "head3_train_sec": round(h3_sec, 2),
                "head2_structure": head2_m,
                "head3_sentence_refusal": head3_m,
            }
        )
        if composite > best_composite:
            best_composite = composite
            best_seed = seed
            best_model = model
            best_h2_metrics = head2_m
            best_h3_metrics = head3_m

    assert best_model is not None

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
            "temperature",
            "refusal_threshold",
        ],
    )

    # 4. Save best checkpoint & verify clean reload
    ckpt_path = REPO_ROOT / args.ckpt_path
    total_params = sum(p.numel() for p in best_model.parameters())
    extra_meta = {
        "seeds": seeds,
        "selected_seed": best_seed,
        "dataset_seed": args.dataset_seed,
        "max_length": args.max_length,
        "fusion_alpha": encoder.fusion_alpha,
        "head2_encoding": f"encode_raw_embeddings(max_length={args.max_length}, normalize=True)",
        "head3_encoding": f"encode_queries / encode_passages (max_length={args.max_length})",
        "total_head_params": total_params,
    }
    best_model.save_checkpoint(
        ckpt_path,
        metrics={
            "selected_seed": best_seed,
            "head2_structure": best_h2_metrics,
            "head3_sentence_refusal": best_h3_metrics,
            "multi_seed_summary": {
                "head2_structure": head2_summary,
                "head3_sentence_refusal": head3_summary,
            },
        },
        extra_meta=extra_meta,
    )
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # Roundtrip verification on Val tensors
    reloaded, _ = UnifiedZeroLLMHeads.load_checkpoint(ckpt_path, map_location=device)
    best_model.eval()
    with torch.inference_mode():
        c1 = best_model.classify_structure(
            torch.from_numpy(h2_val_emb[:16]).to(device), torch.from_numpy(h2_val_lay[:16]).to(device)
        )
        c2 = reloaded.classify_structure(
            torch.from_numpy(h2_val_emb[:16]).to(device), torch.from_numpy(h2_val_lay[:16]).to(device)
        )
        r1 = best_model.score_sentence_refusal(
            torch.from_numpy(h3_val_u[:16]).to(device),
            torch.from_numpy(h3_val_v[:16]).to(device),
            torch.from_numpy(h3_val_lex[:16]).to(device),
        )
        r2 = reloaded.score_sentence_refusal(
            torch.from_numpy(h3_val_u[:16]).to(device),
            torch.from_numpy(h3_val_v[:16]).to(device),
            torch.from_numpy(h3_val_lex[:16]).to(device),
        )
        if not (torch.allclose(c1, c2, atol=1e-6) and torch.allclose(r1, r2, atol=1e-6)):
            raise RuntimeError("Checkpoint reload verification failed!")

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    wall_sec = round(time.perf_counter() - t0, 2)

    log_payload: Dict[str, Any] = {
        "provenance": best_model.provenance,
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "peak_vram_mb": peak_vram_mb,
            "wall_clock_sec": wall_sec,
            "embed_cache_sec": round(embed_sec, 2),
            "head2_train_sec_total": round(total_h2_sec, 2),
            "head3_train_sec_total": round(total_h3_sec, 2),
        },
        "backbone_info": enc_info,
        "checkpoint": {
            "path": str(args.ckpt_path),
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
            "fusion_alpha": encoder.fusion_alpha,
            "oos_top_k": args.oos_top_k,
            "include_vi_qa": bool(args.include_vi_qa),
            "vi_qa_dir": str(args.vi_qa_dir),
            "external_vi_qa_pairs": ds.get("external_vi_qa_pairs", {"train": 0, "val": 0}),
            "head2_encoding": extra_meta["head2_encoding"],
            "head3_encoding": extra_meta["head3_encoding"],
        },
        "dataset": {
            "train_doc_count": len(ds["doc_ids_by_split"]["train"]),
            "val_doc_count": len(ds["doc_ids_by_split"]["val"]),
            "train_doc_ids": ds["doc_ids_by_split"]["train"],
            "val_doc_ids": ds["doc_ids_by_split"]["val"],
            "head2_train_samples": len(s_train),
            "head2_val_samples": len(s_val),
            "head2_train_label_dist": dict(Counter(s.label for s in s_train)),
            "head2_val_label_dist": dict(Counter(s.label for s in s_val)),
            "head3_train_samples": len(p_train),
            "head3_val_samples": len(p_val),
            "head3_train_pair_types": dict(Counter(p.pair_type for p in p_train)),
            "head3_val_pair_types": dict(Counter(p.pair_type for p in p_val)),
            "oos_cosine_floor_diagnostic": oos_cos_stats,
        },
        "metrics": {
            "selected_seed": best_seed,
            "head2_structure": best_h2_metrics,
            "head3_sentence_refusal": best_h3_metrics,
            "multi_seed_summary": {
                "seeds": seeds,
                "head2_structure": head2_summary,
                "head3_sentence_refusal": head3_summary,
            },
            "per_seed": per_seed_results,
        },
    }

    log_path = REPO_ROOT / args.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] Saved {args.ckpt_path} ({ckpt_mb:.2f} MB, seed={best_seed}) & {args.log_path} | "
        f"Peak VRAM={peak_vram_mb} MB | Total={wall_sec}s"
    )
    print(f"[3-Seed Summary Head2] {json.dumps(head2_summary)}")
    print(f"[3-Seed Summary Head3] {json.dumps(head3_summary)}")


if __name__ == "__main__":
    main()
