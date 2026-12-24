"""
Quantitative Evaluation & Convergence Plotting Suite for BaselineHOPE vs StructHOPE (+ Ablations).
"""

from __future__ import annotations

import json
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from src.struct_hope.docx_inference import StructHopeDocEngine
from src.struct_hope.models import HopeLanguageModel, detach_memory_states
from src.struct_hope.tokenizer_bpe import StructBPETokenizer, markdown_to_structured_stream
from src.struct_hope.trainer import MemmapStreamCursor, evaluate_perplexity


def _norm_eval_text(text: str) -> List[str]:
    s = (text or "").lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    return [tok for tok in s.split() if tok not in {"a", "an", "the"}]


def compute_exact_match(pred: str, gold: str) -> float:
    g = _norm_eval_text(gold)
    return 1.0 if g and _norm_eval_text(pred) == g else 0.0


def compute_token_f1(pred: str, gold: str) -> float:
    p_toks, g_toks = _norm_eval_text(pred), _norm_eval_text(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec, rec = num_same / len(p_toks), num_same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def compute_rouge_l(pred: str, ref: str) -> float:
    p_toks, r_toks = _norm_eval_text(pred)[:160], _norm_eval_text(ref)[:160]
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = p_toks[i - 1]
        for j in range(1, n + 1):
            curr[j] = (prev[j - 1] + 1) if pi == r_toks[j - 1] else (prev[j] if prev[j] >= curr[j - 1] else curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return (2.0 * prec * rec) / (prec + rec)


@torch.no_grad()
def evaluate_model_comprehensive(
    model: HopeLanguageModel,
    tokenizer: StructBPETokenizer,
    val_bin: Path,
    qa_corpus_json: Optional[Path] = None,
    chunk_size: int = 512,
    eval_chunks: int = 64,
    qa_samples: int = 24,
    summary_samples: int = 12,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.type == "cuda"
    model = model.to(dev)
    model.eval()
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    ppl_res = evaluate_perplexity(model, Path(val_bin), chunk_size=chunk_size, eval_chunks=eval_chunks, device=dev, use_amp=use_cuda)

    cursor = MemmapStreamCursor(Path(val_bin), batch_size=1, chunk_size=chunk_size)
    mem_states = model.init_memory_states(1, dev)
    doc_b_losses: List[float] = []
    sec_b_losses: List[float] = []
    t_inf0 = time.perf_counter()
    inf_tokens = 0
    for _ in range(max(1, eval_chunks)):
        x, y = cursor.next_chunk(dev)
        with torch.cuda.amp.autocast(enabled=use_cuda, dtype=torch.float16):
            _, loss, mem_states = model(x, targets=y, memory_states=mem_states)
        mem_states = detach_memory_states(mem_states)
        inf_tokens += int(x.numel())
        if loss is not None and torch.isfinite(loss):
            lv = float(loss.item())
            if bool((x == tokenizer.doc_id).any().item()):
                doc_b_losses.append(lv)
            if bool(((x == tokenizer.h2_id) | (x == tokenizer.table_id)).any().item()):
                sec_b_losses.append(lv)
    inf_tok_s = inf_tokens / max(1e-6, time.perf_counter() - t_inf0)

    em_scores: List[float] = []
    f1_scores: List[float] = []
    rouge_scores: List[float] = []

    if qa_corpus_json is not None and Path(qa_corpus_json).exists():
        data = json.loads(Path(qa_corpus_json).read_text(encoding="utf-8"))
        docs = data.get("documents") or []
        questions = data.get("questions") or []
        doc_map = {str(d.get("document_id")): d for d in docs if d.get("document_id")}
        engine = StructHopeDocEngine(model=model, tokenizer=tokenizer, device=dev, chunk_size=chunk_size)

        ans_qs = [q for q in questions if q.get("answerable", True) and q.get("gold_answer") and str(q.get("document_id")) in doc_map]
        stride = max(1, len(ans_qs) // max(1, qa_samples))
        for q in ans_qs[::stride][:qa_samples]:
            d = doc_map[str(q["document_id"])]
            stream = markdown_to_structured_stream(str(d.get("title") or ""), str(d.get("text") or d.get("content") or "")[:2000])
            m_st, _ = engine.ingest_stream(stream)
            pred = engine.answer_question(str(q["question"]), m_st, max_new_tokens=48)["answer"]
            gold = str(q["gold_answer"])
            em_scores.append(compute_exact_match(pred, gold))
            f1_scores.append(compute_token_f1(pred, gold))

        sum_stride = max(1, len(docs) // max(1, summary_samples))
        for d in docs[::sum_stride][:summary_samples]:
            raw_txt = str(d.get("text") or d.get("content") or "").strip()
            if len(raw_txt) < 250:
                continue
            stream = markdown_to_structured_stream(str(d.get("title") or ""), raw_txt[:2400])
            m_st, _ = engine.ingest_stream(stream)
            out = engine.summarize_document(m_st, max_new_tokens=64)["answer"]
            ref_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"^#+\s+.*$", "", raw_txt, flags=re.M)) if len(s.strip()) >= 30]
            ref_summary = " ".join(ref_sents[:2])[:400]
            if ref_summary:
                rouge_scores.append(compute_rouge_l(out, ref_summary))

    peak_vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if use_cuda else 0.0
    return {
        "params": model.count_parameters(),
        "val_loss": ppl_res["val_loss"],
        "val_ppl": ppl_res["val_ppl"],
        "doc_boundary_loss": round(sum(doc_b_losses) / len(doc_b_losses), 5) if doc_b_losses else None,
        "section_boundary_loss": round(sum(sec_b_losses) / len(sec_b_losses), 5) if sec_b_losses else None,
        "qa_samples_eval": len(f1_scores),
        "qa_em_pct": round(sum(em_scores) / max(1, len(em_scores)) * 100.0, 2) if em_scores else 0.0,
        "qa_f1_pct": round(sum(f1_scores) / max(1, len(f1_scores)) * 100.0, 2) if f1_scores else 0.0,
        "summary_samples_eval": len(rouge_scores),
        "summary_rouge_l_pct": round(sum(rouge_scores) / max(1, len(rouge_scores)) * 100.0, 2) if rouge_scores else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "infer_tok_per_sec": round(inf_tok_s, 1),
    }


def _load_jsonl_series(log_path: Path) -> Tuple[List[int], List[float], List[int], List[float]]:
    tr_toks, tr_loss, val_toks, val_ppl = [], [], [], []
    if not log_path.exists():
        return tr_toks, tr_loss, val_toks, val_ppl
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") in ("nan_rollback", "milestone_saved"):
            continue
        t = int(rec.get("tokens_seen") or 0)
        if rec.get("train_loss") is not None:
            tr_toks.append(t)
            tr_loss.append(float(rec["train_loss"]))
        if rec.get("val_ppl") is not None:
            val_toks.append(t)
            val_ppl.append(float(rec["val_ppl"]))
    return tr_toks, tr_loss, val_toks, val_ppl


def plot_convergence_curves(log_files: Dict[str, Path], output_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    plotted_any = False
    for label, path in log_files.items():
        tr_t, tr_l, va_t, va_p = _load_jsonl_series(Path(path))
        if tr_t:
            axes[0].plot([x / 1e6 for x in tr_t], tr_l, label=label, linewidth=1.8)
            plotted_any = True
        if va_t:
            axes[1].plot([x / 1e6 for x in va_t], va_p, marker="o", markersize=3.5, label=label, linewidth=1.8)
            plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return None

    axes[0].set_title("Training Loss vs Tokens Seen (Real Corpus)")
    axes[0].set_xlabel("Tokens Seen (Millions)")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation Perplexity vs Tokens Seen")
    axes[1].set_xlabel("Tokens Seen (Millions)")
    axes[1].set_ylabel("Validation PPL (Lower is Better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png))
    plt.close(fig)
    return output_png
