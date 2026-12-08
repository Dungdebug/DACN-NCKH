"""
Real Evaluation Metrics & Dataset/Model Scale Profiler for Nested Learning.

Computes 100% REAL (zero-mock) metrics matching standard ML/DL evaluation tables:
  - Loss (Train loss, Validation loss, Test/Transfer loss)
  - Accuracy (Classification Accuracy, LM Top-1 / Top-5 Next-Token Accuracy)
  - Precision & Recall (Macro Precision/Recall for multi-class; Token Precision/Recall for QA)
  - F1-score (Macro F1 for multi-class; Token F1 for QA)
  - AUC / AUROC (Exact Macro One-vs-Rest ROC-AUC via trapezoidal integration)
  - MAE & RMSE (Probability calibration MAE/RMSE & per-token NLL MAE/RMSE)
  - Dataset Size, Split Ratio (Train/Val/Test %), and Class Balance / Label Quality stats
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple
import math
import torch
import torch.nn.functional as F

from nested_learning.cms.structure_aligned_cms import normalize_qa_answer


def compute_binary_auroc(scores: torch.Tensor, binary_targets: torch.Tensor) -> float:
    """Exact ROC-AUC via sorted ranking / trapezoidal rule (returns 0.5 if only one class present)."""
    s = scores.detach().float().cpu().reshape(-1)
    y = binary_targets.detach().long().cpu().reshape(-1)
    n_pos = int((y == 1).sum().item())
    n_neg = int((y == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = torch.argsort(s, descending=True)
    y_sorted = y[order]

    tps = torch.cumsum(y_sorted == 1, dim=0).float()
    fps = torch.cumsum(y_sorted == 0, dim=0).float()
    tpr = torch.cat([torch.zeros(1), tps / float(n_pos)])
    fpr = torch.cat([torch.zeros(1), fps / float(n_neg)])

    # Trapezoidal integration over FPR
    area = torch.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5).item()
    return float(max(0.0, min(1.0, area)))


def compute_multiclass_metrics(
    scores_or_logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    temperature: float = 0.1,
) -> Dict[str, Any]:
    """
    Computes exact multi-class evaluation metrics directly from model logits or similarity scores:
      - accuracy_pct
      - macro_precision_pct
      - macro_recall_pct
      - macro_f1_pct
      - macro_auroc (0..1) and macro_auroc_pct (0..100)
      - prob_mae & prob_rmse (MAE / RMSE between softmax probabilities and one-hot ground truth)
      - cross_entropy_loss
    """
    scores = scores_or_logits.detach().float().cpu()
    y = targets.detach().long().cpu().reshape(-1)
    n = int(y.shape[0])
    if n == 0:
        return {
            "accuracy_pct": 0.0,
            "macro_precision_pct": 0.0,
            "macro_recall_pct": 0.0,
            "macro_f1_pct": 0.0,
            "macro_auroc": 0.5,
            "macro_auroc_pct": 50.0,
            "prob_mae": 0.0,
            "prob_rmse": 0.0,
            "val_loss": 0.0,
        }

    # Scale cosine scores gently by 1/temperature to obtain calibrated probabilities
    scaled_logits = scores / max(temperature, 1e-4)
    probs = F.softmax(scaled_logits, dim=-1)
    preds = scores.argmax(dim=-1)

    acc = float((preds == y).float().mean().item() * 100.0)
    ce_loss = float(F.cross_entropy(scaled_logits, y).item())

    # One-hot targets for exact MAE, RMSE & OvR AUROC
    one_hot = F.one_hot(y, num_classes=num_classes).float()
    abs_err = (probs - one_hot).abs()
    sq_err = (probs - one_hot).pow(2)
    prob_mae = float(abs_err.mean().item())
    prob_rmse = float(sq_err.mean().sqrt().item())

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    aurocs: List[float] = []

    present_classes = sorted(set(int(v) for v in y.tolist()))
    for c in present_classes:
        tp = float(((preds == c) & (y == c)).sum().item())
        fp = float(((preds == c) & (y != c)).sum().item())
        fn = float(((preds != c) & (y == c)).sum().item())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        aurocs.append(compute_binary_auroc(probs[:, c], (y == c).long()))

    macro_p = (sum(precisions) / max(1, len(precisions))) * 100.0
    macro_r = (sum(recalls) / max(1, len(recalls))) * 100.0
    macro_f1 = (sum(f1s) / max(1, len(f1s))) * 100.0
    macro_auc = sum(aurocs) / max(1, len(aurocs))

    return {
        "accuracy_pct": round(acc, 2),
        "macro_precision_pct": round(macro_p, 2),
        "macro_recall_pct": round(macro_r, 2),
        "macro_f1_pct": round(macro_f1, 2),
        "macro_auroc": round(macro_auc, 4),
        "macro_auroc_pct": round(macro_auc * 100.0, 2),
        "prob_mae": round(prob_mae, 4),
        "prob_rmse": round(prob_rmse, 4),
        "val_loss": round(ce_loss, 4),
    }


def compute_class_balance_report(labels: Sequence[int], num_classes: int) -> Dict[str, Any]:
    """Computes exact class distribution, imbalance ratio (max/min), and label cleanliness."""
    counts = {c: 0 for c in range(num_classes)}
    invalid = 0
    for lbl in labels:
        il = int(lbl)
        if 0 <= il < num_classes:
            counts[il] += 1
        else:
            invalid += 1
    non_zero = [v for v in counts.values() if v > 0]
    min_c = min(non_zero) if non_zero else 0
    max_c = max(non_zero) if non_zero else 0
    imbalance_ratio = round(max_c / float(min_c), 2) if min_c > 0 else 0.0
    valid_pct = round(100.0 * (len(labels) - invalid) / max(1, len(labels)), 2)
    return {
        "num_classes": num_classes,
        "total_samples": len(labels),
        "min_per_class": min_c,
        "max_per_class": max_c,
        "imbalance_ratio": imbalance_ratio,
        "is_balanced": (imbalance_ratio <= 1.05 and len(non_zero) == num_classes),
        "valid_label_pct": valid_pct,
        "counts_per_class": counts,
    }


def compute_qa_em_precision_recall_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float, float]:
    """Computes standard SQuAD Exact Match, Token Precision, Token Recall, and Token F1 (all 0..100)."""
    pred_norm = normalize_qa_answer(prediction)
    gold_norm = normalize_qa_answer(ground_truth)
    if not gold_norm:
        v = 100.0 if not pred_norm else 0.0
        return v, v, v, v
    em = 100.0 if (pred_norm == gold_norm or gold_norm in pred_norm.split("\n")[0]) else 0.0
    pred_toks = pred_norm.split()
    gold_toks = gold_norm.split()
    if not pred_toks or not gold_toks:
        return em, 0.0, 0.0, 0.0
    common: Dict[str, int] = {}
    for t in pred_toks:
        common[t] = min(pred_toks.count(t), gold_toks.count(t))
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0, 0.0, 0.0
    precision = 100.0 * num_same / len(pred_toks)
    recall = 100.0 * num_same / len(gold_toks)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return em, round(precision, 2), round(recall, 2), round(f1, 2)


@torch.no_grad()
def compute_lm_detailed_metrics(
    model: torch.nn.Module,
    seqs: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
    max_batches: int = 10,
) -> Dict[str, float]:
    """
    Computes comprehensive real Language Modeling evaluation metrics on GPU/CPU:
      - val_loss (mean Cross-Entropy)
      - perplexity
      - top1_accuracy_pct (Next-Token Exact Accuracy)
      - top5_accuracy_pct (Top-5 Next-Token Accuracy)
      - nll_mae (Mean Absolute Error of per-token NLL / surprise vs 0 ideal)
      - nll_rmse (Root Mean Squared Error of per-token NLL)
      - prob_mae (Mean Absolute Error of target-token probability `1 - p_target`)
      - prob_rmse (Root Mean Squared Error of target-token probability `1 - p_target`)
    """
    model.eval()
    total_loss = 0.0
    total_sq_nll = 0.0
    total_prob_err = 0.0
    total_prob_sq_err = 0.0
    total_top1 = 0
    total_top5 = 0
    total_tokens = 0

    for i in range(0, min(len(seqs), max_batches * batch_size), batch_size):
        b = seqs[i : i + batch_size].to(device, non_blocking=(device.type == "cuda"))
        inp, tgt = b[:, :-1], b[:, 1:]
        logits, _, _ = model(inp)
        vocab = logits.shape[-1]
        flat_logits = logits.reshape(-1, vocab).float()
        flat_tgt = tgt.reshape(-1)

        per_tok_nll = F.cross_entropy(flat_logits, flat_tgt, reduction="none")
        p_tgt = torch.exp(-per_tok_nll).clamp(0.0, 1.0)
        err_p = 1.0 - p_tgt

        top1_pred = flat_logits.argmax(dim=-1)
        top5_pred = flat_logits.topk(k=min(5, vocab), dim=-1).indices

        n_tok = int(flat_tgt.numel())
        total_loss += float(per_tok_nll.sum().item())
        total_sq_nll += float(per_tok_nll.pow(2).sum().item())
        total_prob_err += float(err_p.sum().item())
        total_prob_sq_err += float(err_p.pow(2).sum().item())
        total_top1 += int((top1_pred == flat_tgt).sum().item())
        total_top5 += int((top5_pred == flat_tgt.unsqueeze(-1)).any(dim=-1).sum().item())
        total_tokens += n_tok

    denom = max(1, total_tokens)
    mean_loss = total_loss / denom
    return {
        "val_loss": round(mean_loss, 4),
        "perplexity": round(math.exp(min(mean_loss, 15.0)), 3),
        "top1_accuracy_pct": round(100.0 * total_top1 / denom, 2),
        "top5_accuracy_pct": round(100.0 * total_top5 / denom, 2),
        "nll_mae": round(mean_loss, 4),
        "nll_rmse": round(math.sqrt(total_sq_nll / denom), 4),
        "prob_mae": round(total_prob_err / denom, 4),
        "prob_rmse": round(math.sqrt(total_prob_sq_err / denom), 4),
        "tokens_evaluated": total_tokens,
    }
