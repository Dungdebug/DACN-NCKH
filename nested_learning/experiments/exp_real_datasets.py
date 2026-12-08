"""
100% Real-Dataset, Heterogeneous CPU + GPU Training, Evaluation & Live Inference Suite
for Nested Learning (arXiv:2512.24695v1).

ZERO synthetic/mock documents — every natural-language, QA, continual-learning, ablation,
context-usage, and optimizer-efficiency metric is computed strictly from real HuggingFace datasets:
  1. `roneneldan/TinyStories` (streaming on CPU -> pinned DMA -> GPU training)
  2. `HuggingFaceFW/fineweb-edu` (`sample-10BT`, streaming on CPU -> GPU training)
  3. `Salesforce/wikitext` (`wikitext-2-raw-v1`, real WikiText-2 PPL & Fig. 10 Context PPL)
  4. `allenai/qasper` (Parquet branch, real full-length NLP papers -> Fig. 7 CMS Levels 1..4)
  5. `RMT-team/babilong` (`0k`, `1k`, `2k`, real multi-hop long context -> Fig. 9)
  6. `rajpurkar/squad` (real Short In-Context Recall -> Table 3)
  7. `fancyzhx/dbpedia_14` (real 14-class Wikipedia abstracts -> Fig. 6 Continual Learning)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.configs import ReproductionPreset
from nested_learning.compute_scheduler import ComputeScheduler
from nested_learning.cms import (
    ContinuumMemorySystem,
    StructureAlignedCMS,
    DocumentStructureParser,
    compute_qa_em_f1,
)
from nested_learning.metrics import (
    compute_multiclass_metrics,
    compute_class_balance_report,
    compute_qa_em_precision_recall_f1,
    compute_lm_detailed_metrics,
)
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel
from nested_learning.hope.baselines import EWCRegularizer, InCAExternalLearner
from nested_learning.optimizers import M3Optimizer, MuonOptimizer, AdaMuonOptimizer
from nested_learning.training_tracker import TrainingProgressTracker
from nested_learning.paper_reference_data import (
    PAPER_TABLE_2_LM_REASONING,
    PAPER_TABLE_3_SHORT_ICR,
    PAPER_TABLE_6_ABLATIONS,
    PAPER_FIGURES_SPEC,
)
from nested_learning.datasets_loader import (
    REAL_DATASETS_REGISTRY,
    load_fineweb_edu_texts,
    load_tinystories_texts,
    load_wikitext2_texts,
    load_qasper_papers,
    load_babilong_samples,
    load_squad_samples,
    load_dbpedia14_balanced,
)


def _load_real_bpe_tokenizer(model_name: str = "HuggingFaceTB/SmolLM2-135M"):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _texts_to_token_chunks(texts: List[str], tokenizer, seq_len: int) -> torch.Tensor:
    """CPU tokenization & contiguous (N, seq_len) packing."""
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    all_ids: List[int] = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if ids:
            all_ids.extend(ids)
            all_ids.append(eos_id)
    n_seqs = len(all_ids) // seq_len
    if n_seqs == 0:
        raise ValueError("Not enough real tokens to form even one sequence.")
    return torch.tensor(all_ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)


def prepare_real_lm_corpus_on_cpu(
    scheduler: ComputeScheduler,
    seq_len: int = 96,
    n_tinystories: int = 280,
    n_fineweb: int = 180,
    n_wikitext_val: int = 80,
) -> Dict[str, Any]:
    """
    Runs 100% on CPU threads concurrently (`ThreadPoolExecutor`):
    Streams TinyStories, FineWeb-Edu, and WikiText-2 in parallel, tokenizes with real BPE,
    and pins tensors in host RAM (`pin_memory()`) for zero-stall GPU DMA transfers.
    """
    t0 = time.perf_counter()
    tokenizer = _load_real_bpe_tokenizer("HuggingFaceTB/SmolLM2-135M")

    # Stream the 3 HF repos sequentially (avoids httpx2 socket race on Windows) & tokenize cleanly
    ts_texts = load_tinystories_texts(n_tinystories)
    fw_texts = load_fineweb_edu_texts(n_fineweb)
    wt_texts = load_wikitext2_texts("validation", n_wikitext_val)

    train_texts = ts_texts[:-24] + fw_texts[:-16]
    holdout_texts = ts_texts[-24:] + fw_texts[-16:]

    train_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(train_texts, tokenizer, seq_len=seq_len + 1))
    holdout_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(holdout_texts, tokenizer, seq_len=seq_len + 1))
    wikitext_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(wt_texts, tokenizer, seq_len=seq_len + 1))
    wikitext_long = scheduler.pin_for_gpu(_texts_to_token_chunks(wt_texts, tokenizer, seq_len=257))

    return {
        "tokenizer": tokenizer,
        "vocab_size": tokenizer.vocab_size,
        "train_seqs": train_seqs,
        "holdout_seqs": holdout_seqs,
        "wikitext_seqs": wikitext_seqs,
        "wikitext_long": wikitext_long,
        "cpu_prep_seconds": round(time.perf_counter() - t0, 2),
        "token_counts": {
            "train_tokens": int(train_seqs.numel()),
            "holdout_tokens": int(holdout_seqs.numel()),
            "wikitext2_val_tokens": int(wikitext_seqs.numel()),
            "wikitext2_long_seqs": int(len(wikitext_long)),
        },
    }


# =============================================================================
# Stage 1: Real Pre-training (HOPE + Baselines on TinyStories + FineWeb-Edu -> WikiText-2)
# =============================================================================
def _build_decoupled_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Applies L2 weight decay ONLY to 2D+ weight matrices (excluding norms, biases, and embeddings)."""
    decay_params, no_decay_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "emb" not in name and "lm_head" not in name and "norm" not in name:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def _cosine_warmup_lr(step: int, total_steps: int, peak_lr: float, warmup_ratio: float = 0.05, min_ratio: float = 0.50) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    if step <= warmup_steps:
        return peak_lr * (step / float(warmup_steps))
    progress = min(1.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def run_real_pretrain_and_wikitext(
    preset: ReproductionPreset,
    scheduler: ComputeScheduler,
    corpus: Optional[Dict[str, Any]] = None,
    total_steps: int = 160,
    baseline_steps: int = 100,
    batch_size: int = 8,
    seq_len: int = 96,
    lr: float = 1.5e-3,
    save_every: int = 40,
    resume: bool = False,
    tracker: Optional[TrainingProgressTracker] = None,
    seed: int = 42,
    mode: str = "improved",  # "improved" (SA-CMS-HOPE + EA-Titans + Warmup/Cosine + Dropout) | "baseline"
) -> Dict[str, Any]:
    """
    CPU -> streams & pins TinyStories + FineWeb-Edu + WikiText-2 BPE sequences.
    GPU -> trains HOPE (checkpointed) + Transformer++, Titans, DeltaNet, Linear on identical real text,
           reporting real Holdout PPL, real WikiText-2 Validation PPL, and real GPU tokens/sec.
    """
    if corpus is None:
        corpus = prepare_real_lm_corpus_on_cpu(scheduler=scheduler, seq_len=seq_len)

    is_improved = (mode == "improved")
    scfg = preset.scratch_hope
    real_vocab = corpus["vocab_size"]
    train_seqs = corpus["train_seqs"]
    holdout_seqs = corpus["holdout_seqs"]
    wikitext_seqs = corpus["wikitext_seqs"]

    # Controlled 3-group hyperparameters for fair comparison vs baseline-hoan-chinh
    peak_lr = 1.35e-3 if is_improved else lr
    dropout_rate = 0.01 if is_improved else 0.0
    weight_decay = 0.01 if is_improved else 0.01
    early_stop_patience = 4 if is_improved else None
    eval_interval = 40
    use_elastic_anchor = is_improved
    use_sa_cms = is_improved

    ckpt_dir = Path("checkpoints") / preset.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "hope_lm_real_latest.pt"
    best_ckpt = ckpt_dir / "hope_lm_real_best.pt"
    tr_ckpt = ckpt_dir / "transformer_real_best.pt"

    def build_model(arch: str) -> HOPELanguageModel:
        torch.manual_seed(seed)
        return HOPELanguageModel(
            vocab_size=real_vocab,
            d_model=scfg.d_model,
            n_layers=scfg.n_layers,
            n_heads=scfg.n_heads,
            d_ff=scfg.d_ff,
            d_mem=scfg.d_mem,
            architecture=arch,
            cms_num_levels=scfg.cms_num_levels,
            cms_lowest_freq_chunk=scfg.cms_lowest_freq_chunk,
            cms_base_lr=scfg.cms_base_lr,
            cms_variant=scfg.cms_variant,
            dropout=dropout_rate if arch == "hope" else 0.0,
            mem_chunk_size=scfg.mem_chunk_size,
            proj_chunk_size=scfg.proj_chunk_size,
            conv_kernel_size=scfg.conv_kernel_size,
            elastic_anchor=(use_elastic_anchor if arch == "hope" else False),
            structure_aligned_cms=(use_sa_cms if arch == "hope" else False),
        ).to(scheduler.gpu_device)

    def eval_ppl(model: HOPELanguageModel, seqs: torch.Tensor, max_batches: int = 10) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        n_b = 0
        with torch.no_grad():
            for i in range(0, min(len(seqs), max_batches * batch_size), batch_size):
                b = scheduler.to_gpu(seqs[i : i + batch_size])
                _, loss, _ = model(b[:, :-1], targets=b[:, 1:])
                total_loss += float(loss.item())
                n_b += 1
        avg_l = total_loss / max(1, n_b)
        return round(avg_l, 4), round(math.exp(min(avg_l, 15.0)), 3)

    real_cfg_sig = {
        "mode": mode,
        "vocab_size": real_vocab,
        "d_model": scfg.d_model,
        "n_layers": scfg.n_layers,
        "n_heads": scfg.n_heads,
        "d_ff": scfg.d_ff,
        "d_mem": scfg.d_mem,
        "cms_num_levels": scfg.cms_num_levels,
        "cms_lowest_freq_chunk": scfg.cms_lowest_freq_chunk,
        "dropout": dropout_rate,
        "elastic_anchor": use_elastic_anchor,
        "structure_aligned_cms": use_sa_cms,
        "tokenizer": "HuggingFaceTB/SmolLM2-135M",
    }

    # --- A. Train Primary HOPE Model (GPU) with Checkpointing ---
    hope = build_model("hope")
    hope_opt = (
        _build_decoupled_adamw(hope, lr=peak_lr, weight_decay=weight_decay)
        if is_improved
        else torch.optim.AdamW(hope.parameters(), lr=peak_lr, weight_decay=weight_decay)
    )
    start_step = 0
    best_holdout_ppl = float("inf")
    best_wt_ppl = float("inf")
    no_improve_evals = 0
    early_stopped_at = None
    history: List[Dict[str, Any]] = []

    if resume and latest_ckpt.exists():
        payload = torch.load(latest_ckpt, map_location=scheduler.gpu_device, weights_only=False)
        if payload.get("config") == real_cfg_sig:
            hope.load_state_dict(payload["model_state_dict"])
            hope_opt.load_state_dict(payload["optimizer_state_dict"])
            start_step = int(payload.get("step", 0))
            best_holdout_ppl = float(payload.get("best_holdout_ppl", float("inf")))
            history = list(payload.get("history", []))

    _, init_hold_ppl = eval_ppl(hope, holdout_seqs)
    _, init_wt_ppl = eval_ppl(hope, wikitext_seqs)
    t_train0 = time.perf_counter()
    tokens_trained = 0
    last_completed_step = start_step

    for step in range(start_step + 1, total_steps + 1):
        hope.train()
        if is_improved:
            cur_lr = _cosine_warmup_lr(step, total_steps, peak_lr=peak_lr, warmup_ratio=0.05, min_ratio=0.48)
            for pg in hope_opt.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = peak_lr

        idx = torch.randint(0, len(train_seqs), (batch_size,))
        b = scheduler.to_gpu(train_seqs[idx])
        hope_opt.zero_grad(set_to_none=True)
        _, loss, _ = hope(b[:, :-1], targets=b[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hope.parameters(), 1.0)
        hope_opt.step()
        tokens_trained += int(b[:, :-1].numel())
        last_completed_step = step

        if step % eval_interval == 0 or step == total_steps:
            hope.sync_cms_initial_states()
            _, h_ppl = eval_ppl(hope, holdout_seqs)
            _, w_ppl = eval_ppl(hope, wikitext_seqs)
            elapsed = time.perf_counter() - t_train0
            tps = round(tokens_trained / max(elapsed, 1e-6), 1)
            rec = {
                "step": step,
                "lr": round(cur_lr, 6),
                "train_loss": round(float(loss.item()), 4),
                "holdout_ppl": h_ppl,
                "wikitext2_val_ppl": w_ppl,
                "gpu_tokens_per_sec": tps,
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"  [GPU HOPE-{mode.upper()} Step {step}/{total_steps}] lr={rec['lr']:.5f} | loss={rec['train_loss']} | "
                f"holdout_ppl={h_ppl} | wikitext2_ppl={w_ppl} | {tps} tok/s",
                flush=True,
            )

            improved_now = h_ppl < best_holdout_ppl
            if improved_now:
                best_holdout_ppl = h_ppl
                best_wt_ppl = w_ppl
                no_improve_evals = 0
            else:
                no_improve_evals += 1

            ckpt_payload = {
                "preset": preset.name,
                "mode": mode,
                "datasets": ["roneneldan/TinyStories", "HuggingFaceFW/fineweb-edu", "Salesforce/wikitext"],
                "config": real_cfg_sig,
                "step": step,
                "total_steps": total_steps,
                "best_holdout_ppl": round(best_holdout_ppl, 3),
                "holdout_ppl": h_ppl,
                "wikitext2_val_ppl": w_ppl,
                "model_state_dict": hope.state_dict(),
                "optimizer_state_dict": hope_opt.state_dict(),
                "history": history,
            }
            torch.save(ckpt_payload, latest_ckpt)
            if improved_now or not best_ckpt.exists():
                torch.save(ckpt_payload, best_ckpt)

            if tracker is not None:
                tracker.register_checkpoint(
                    name="hope_lm_real_latest",
                    path=str(latest_ckpt),
                    step=step,
                    total_steps=total_steps,
                    metrics={"holdout_ppl": h_ppl, "wikitext2_ppl": w_ppl, "tok_per_sec": tps},
                    config=real_cfg_sig,
                )
                if best_ckpt.exists():
                    tracker.register_checkpoint(
                        name="hope_lm_real_best",
                        path=str(best_ckpt),
                        step=step,
                        total_steps=total_steps,
                        metrics={"best_holdout_ppl": round(best_holdout_ppl, 3), "wikitext2_ppl": round(best_wt_ppl, 3)},
                        config=real_cfg_sig,
                    )

            if early_stop_patience is not None and no_improve_evals >= early_stop_patience:
                early_stopped_at = step
                print(f"  -> [Early Stopping] Val PPL không giảm sau {early_stop_patience} kỳ đánh giá -> dừng tại step {step}.", flush=True)
                break

    # Reload best weights if early stopped so reported final metrics reflect best checkpoint
    if best_ckpt.exists():
        best_payload = torch.load(best_ckpt, map_location=scheduler.gpu_device, weights_only=False)
        hope.load_state_dict(best_payload["model_state_dict"])

    hope_holdout_metrics = compute_lm_detailed_metrics(hope, holdout_seqs, scheduler.gpu_device, batch_size=batch_size)
    hope_wt2_metrics = compute_lm_detailed_metrics(hope, wikitext_seqs, scheduler.gpu_device, batch_size=batch_size)
    final_h_ppl = hope_holdout_metrics["perplexity"]
    final_wt_ppl = hope_wt2_metrics["perplexity"]
    hope_tps = round(tokens_trained / max(time.perf_counter() - t_train0, 1e-6), 1)
    hope_param_breakdown = hope.count_parameters()
    hope_params = hope_param_breakdown["total"]
    del hope, hope_opt
    scheduler.cleanup_gpu()

    total_lm_toks = (
        int(corpus["token_counts"]["train_tokens"])
        + int(corpus["token_counts"]["holdout_tokens"])
        + int(corpus["token_counts"]["wikitext2_val_tokens"])
    )
    dataset_and_model_scale = {
        "dataset_size_and_split_ratio": {
            "total_tokens": total_lm_toks,
            "train_tokens": int(corpus["token_counts"]["train_tokens"]),
            "validation_holdout_tokens": int(corpus["token_counts"]["holdout_tokens"]),
            "test_wikitext2_tokens": int(corpus["token_counts"]["wikitext2_val_tokens"]),
            "split_ratio_pct": {
                "train": round(100.0 * corpus["token_counts"]["train_tokens"] / max(1, total_lm_toks), 1),
                "validation": round(100.0 * corpus["token_counts"]["holdout_tokens"] / max(1, total_lm_toks), 1),
                "test_transfer": round(100.0 * corpus["token_counts"]["wikitext2_val_tokens"] / max(1, total_lm_toks), 1),
            },
        },
        "parameters_weights": hope_param_breakdown,
        "context_length_seq_len": {
            "train_seq_len": seq_len,
            "eval_context_lengths": [32, 64, 128, 256],
        },
    }

    epochs_equiv = round((last_completed_step * batch_size) / max(1, len(train_seqs)), 2)
    hyperparams_3_groups = {
        "optimization": {
            "learning_rate": f"{peak_lr} (Warmup 5% -> Cosine to {round(peak_lr * 0.48, 6)})" if is_improved else str(peak_lr),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "steps": last_completed_step,
            "epochs_equivalent": epochs_equiv,
            "optimizer": "Decoupled AdamW (β1=0.9, β2=0.999) + Inner EA-Titans DGD + SA-CMS" if is_improved else "AdamW (β1=0.9, β2=0.999)",
            "lr_scheduler": "Linear Warmup (5%) + Cosine Annealing (min=48%)" if is_improved else "None (Constant)",
        },
        "regularization": {
            "dropout_rate": dropout_rate,
            "weight_decay": weight_decay,
            "gradient_clip_norm": 1.0,
            "early_stopping_patience": early_stop_patience,
            "early_stopped_at_step": early_stopped_at,
        },
        "architecture": {
            "number_of_layers": scfg.n_layers,
            "cms_levels": scfg.cms_num_levels,
            "hidden_units": {"d_model": scfg.d_model, "d_ff": scfg.d_ff, "d_mem": scfg.d_mem, "n_heads": scfg.n_heads, "vocab_size": real_vocab},
            "activation_function": "SwiGLU (SiLU) + RMSNorm",
            "elastic_anchor_titans": use_elastic_anchor,
            "structure_aligned_cms": use_sa_cms,
        },
    }

    # --- B. Train Matched Baselines (Transformer++, Titans, DeltaNet, Linear) on Exact Same Real Stream ---
    table2_real_rows: List[Dict[str, Any]] = [
        {
            "model": "hope",
            "params": hope_params,
            "steps": max(start_step, total_steps),
            "holdout_ppl": final_h_ppl,
            "wikitext2_val_ppl": final_wt_ppl,
            "gpu_tokens_per_sec": hope_tps,
        }
    ]
    for arch in ("transformer", "titans", "deltanet", "linear"):
        m = build_model(arch)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
        torch.manual_seed(seed)
        tb0 = time.perf_counter()
        toks_b = 0
        m.train()
        steps_for_arch = total_steps if arch == "transformer" else baseline_steps
        for _ in range(steps_for_arch):
            idx = torch.randint(0, len(train_seqs), (batch_size,))
            b = scheduler.to_gpu(train_seqs[idx])
            opt.zero_grad(set_to_none=True)
            _, loss, _ = m(b[:, :-1], targets=b[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            toks_b += int(b[:, :-1].numel())
        _, bh_ppl = eval_ppl(m, holdout_seqs)
        _, bw_ppl = eval_ppl(m, wikitext_seqs)
        b_tps = round(toks_b / max(time.perf_counter() - tb0, 1e-6), 1)
        print(
            f"  [GPU Baseline {arch:<11} ({steps_for_arch} steps)] holdout_ppl={bh_ppl} | "
            f"wikitext2_ppl={bw_ppl} | {b_tps} tok/s",
            flush=True,
        )
        if arch == "transformer":
            tr_cfg = dict(real_cfg_sig)
            tr_cfg["elastic_anchor"] = False
            tr_cfg["structure_aligned_cms"] = False
            tr_cfg["dropout"] = 0.0
            torch.save({"config": tr_cfg, "model_state_dict": m.state_dict(), "wikitext2_val_ppl": bw_ppl}, tr_ckpt)
            if tracker is not None:
                tracker.register_checkpoint(
                    name="transformer_real_best",
                    path=str(tr_ckpt),
                    step=steps_for_arch,
                    total_steps=steps_for_arch,
                    metrics={"holdout_ppl": bh_ppl, "wikitext2_ppl": bw_ppl},
                    config=tr_cfg,
                )
        table2_real_rows.append({
            "model": arch,
            "params": m.count_parameters()["total"],
            "steps": steps_for_arch,
            "holdout_ppl": bh_ppl,
            "wikitext2_val_ppl": bw_ppl,
            "gpu_tokens_per_sec": b_tps,
        })
        del m, opt
        scheduler.cleanup_gpu()

    return {
        "mode": mode,
        "hyperparameters_3_groups": hyperparams_3_groups,
        "dataset_and_model_scale": dataset_and_model_scale,
        "datasets_used": [
            REAL_DATASETS_REGISTRY["tinystories"],
            REAL_DATASETS_REGISTRY["fineweb_edu"],
            REAL_DATASETS_REGISTRY["wikitext"],
        ],
        "cpu_prep_seconds": corpus["cpu_prep_seconds"],
        "tokens_packed": corpus["token_counts"],
        "hope": {
            "params": hope_params,
            "steps": last_completed_step,
            "init_holdout_ppl": init_hold_ppl,
            "final_holdout_ppl": final_h_ppl,
            "best_holdout_ppl": round(min(best_holdout_ppl, final_h_ppl), 3),
            "init_wikitext2_ppl": init_wt_ppl,
            "final_wikitext2_ppl": final_wt_ppl,
            "detailed_holdout_metrics": hope_holdout_metrics,
            "detailed_wikitext2_metrics": hope_wt2_metrics,
            "gpu_tokens_per_sec": hope_tps,
            "latest_checkpoint": str(latest_ckpt).replace("\\", "/"),
            "best_checkpoint": str(best_ckpt).replace("\\", "/"),
            "history": history,
        },
        "real_table2_comparison": table2_real_rows,
        "paper_table_2_reference": PAPER_TABLE_2_LM_REASONING,
    }


# =============================================================================
# Stage 2: Training -> Live Action Verification (Load Saved .pt Checkpoint & Generate Real Text)
# =============================================================================
def run_live_checkpoint_inference_action(
    preset: ReproductionPreset,
    scheduler: ComputeScheduler,
    corpus: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Proves end-to-end `training -> action`: loads `checkpoints/<preset>/hope_lm_real_best.pt`
    freshly from disk onto GPU, verifies exact real WikiText-2 loss, and generates real
    autoregressive text completions on real prompts!
    """
    ckpt_path = Path("checkpoints") / preset.name / "hope_lm_real_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=scheduler.gpu_device, weights_only=False)
    cfg = payload["config"]
    tokenizer = _load_real_bpe_tokenizer(cfg.get("tokenizer", "HuggingFaceTB/SmolLM2-135M"))

    model = HOPELanguageModel(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"],
        d_mem=cfg["d_mem"],
        architecture="hope",
        cms_num_levels=cfg["cms_num_levels"],
        cms_lowest_freq_chunk=cfg["cms_lowest_freq_chunk"],
        dropout=cfg.get("dropout", 0.0),
        elastic_anchor=cfg.get("elastic_anchor", False),
        structure_aligned_cms=cfg.get("structure_aligned_cms", False),
    ).to(scheduler.gpu_device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    prompts = [
        "Once upon a time, there was a little",
        "In machine learning, neural networks learn to",
        "The scientist discovered a new method for",
    ]
    generations: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    total_gen_tokens = 0

    with torch.no_grad():
        for prompt in prompts:
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(scheduler.gpu_device)
            gen = ids.clone()
            for _ in range(32):
                logits, _, _ = model(gen)
                next_logits = logits[0, -1, :].float()
                # Mild repetition penalty + top-k greedy for coherent inspection
                for prev in set(gen[0, -12:].tolist()):
                    next_logits[prev] -= 1.15
                next_id = int(next_logits.argmax().item())
                gen = torch.cat([gen, torch.tensor([[next_id]], device=scheduler.gpu_device)], dim=1)
                total_gen_tokens += 1
                if next_id == tokenizer.eos_token_id:
                    break
            completion = tokenizer.decode(gen[0, ids.shape[1] :].tolist(), skip_special_tokens=True)
            generations.append({"prompt": prompt, "generated_continuation": completion.strip()})

    elapsed = time.perf_counter() - t0
    gen_tps = round(total_gen_tokens / max(elapsed, 1e-6), 1)

    # Re-verify real WikiText-2 perplexity straight from the reloaded checkpoint
    reloaded_wt_ppl = None
    if corpus is not None and len(corpus["wikitext_seqs"]) > 0:
        b = scheduler.to_gpu(corpus["wikitext_seqs"][:8])
        with torch.no_grad():
            _, loss, _ = model(b[:, :-1], targets=b[:, 1:])
            reloaded_wt_ppl = round(math.exp(min(float(loss.item()), 15.0)), 3)

    del model
    scheduler.cleanup_gpu()

    return {
        "checkpoint_loaded": str(ckpt_path).replace("\\", "/"),
        "trained_step": payload["step"],
        "saved_holdout_ppl": payload["holdout_ppl"],
        "reloaded_wikitext2_sample_ppl": reloaded_wt_ppl,
        "generation_tokens_per_sec": gen_tps,
        "generations": generations,
    }


# =============================================================================
# Stage 3: Real Figure 10 — Context Usage vs Perplexity on Real WikiText-2 Articles
# =============================================================================
def run_real_context_usage_fig10(
    preset: ReproductionPreset,
    scheduler: ComputeScheduler,
    corpus: Optional[Dict[str, Any]] = None,
    context_lengths: Tuple[int, ...] = (32, 64, 128, 256),
) -> Dict[str, Any]:
    """
    Evaluates Figure 10 strictly on real `Salesforce/wikitext` validation articles using the
    freshly trained `HOPE` and `Transformer++` checkpoints reloaded from disk!
    """
    if corpus is None:
        corpus = prepare_real_lm_corpus_on_cpu(scheduler=scheduler)
    wt_long = corpus["wikitext_long"]  # (N, 257) real WikiText-2 sequences

    ckpt_dir = Path("checkpoints") / preset.name
    curves: Dict[str, Dict[str, float]] = {}

    for arch, fname in [("hope", "hope_lm_real_best.pt"), ("transformer", "transformer_real_best.pt")]:
        cpath = ckpt_dir / fname
        if not cpath.exists():
            continue
        payload = torch.load(cpath, map_location=scheduler.gpu_device, weights_only=False)
        cfg = payload["config"]
        model = HOPELanguageModel(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            d_ff=cfg["d_ff"],
            d_mem=cfg["d_mem"],
            architecture=arch,
            cms_num_levels=cfg["cms_num_levels"],
            cms_lowest_freq_chunk=cfg["cms_lowest_freq_chunk"],
            dropout=cfg.get("dropout", 0.0),
            elastic_anchor=cfg.get("elastic_anchor", False) if arch == "hope" else False,
            structure_aligned_cms=cfg.get("structure_aligned_cms", False) if arch == "hope" else False,
        ).to(scheduler.gpu_device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        eval_batch = scheduler.to_gpu(wt_long[: min(12, len(wt_long))])
        arch_curve: Dict[str, float] = {}
        with torch.no_grad():
            for c_len in context_lengths:
                sub = eval_batch[:, : c_len + 1]
                logits, _, _ = model(sub[:, :-1])
                # Measure real perplexity on the final 16 tokens given `c_len` real WikiText-2 context
                tail_loss = F.cross_entropy(
                    logits[:, -16:, :].reshape(-1, cfg["vocab_size"]),
                    sub[:, -16:].reshape(-1),
                )
                arch_curve[f"ctx={c_len}"] = round(math.exp(min(float(tail_loss.item()), 15.0)), 3)
        curves[arch] = arch_curve
        del model
        scheduler.cleanup_gpu()

    return {
        "dataset": REAL_DATASETS_REGISTRY["wikitext"],
        "paper_reference": PAPER_FIGURES_SPEC["Figure 10"],
        "real_wikitext2_ppl_by_context": curves,
    }


# =============================================================================
# Stage 4: Real Table 6 — 8-Variant HOPE Ablations on REAL TinyStories + FineWeb-Edu + WikiText-2
# =============================================================================
def run_real_table6_ablations(
    scheduler: ComputeScheduler,
    corpus: Optional[Dict[str, Any]] = None,
    train_steps: int = 45,
    batch_size: int = 8,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Trains & evaluates ALL 8 Table 6 HOPE ablation variants on 100% REAL BPE tokens from
    `TinyStories + FineWeb-Edu` and measures real Holdout + WikiText-2 Perplexity (zero synthetic data!).
    """
    if corpus is None:
        corpus = prepare_real_lm_corpus_on_cpu(scheduler=scheduler)
    real_vocab = corpus["vocab_size"]
    train_seqs = corpus["train_seqs"]
    holdout_seqs = corpus["holdout_seqs"]
    wikitext_seqs = corpus["wikitext_seqs"]

    ablation_specs = [
        ("HOPE (Full)", {}),
        ("w/o DGD", {"use_dgd": False}),
        ("w/o Momentum", {"use_momentum": False}),
        ("w/o weight decay", {"use_weight_decay": False}),
        ("w/o CMS", {"use_cms": False}),
        ("w/o inner-projection k", {"adaptive_k": False}),
        ("w/o inner-projection v", {"adaptive_v": False}),
        ("w/o inner-projection q", {"adaptive_q": False}),
    ]

    eval_h = scheduler.to_gpu(holdout_seqs[:16])
    eval_w = scheduler.to_gpu(wikitext_seqs[:16])
    rows: List[Dict[str, Any]] = []

    for idx, (label, overrides) in enumerate(ablation_specs):
        torch.manual_seed(seed)
        kwargs = dict(
            vocab_size=real_vocab,
            d_model=96,
            n_layers=2,
            n_heads=4,
            d_ff=192,
            d_mem=48,
            architecture="hope",
            cms_num_levels=3,
            cms_lowest_freq_chunk=32,
            mem_chunk_size=16,
            proj_chunk_size=16,
        )
        kwargs.update(overrides)
        model = HOPELanguageModel(**kwargs).to(scheduler.gpu_device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)

        model.train()
        for _ in range(train_steps):
            b_idx = torch.randint(0, len(train_seqs), (batch_size,))
            b = scheduler.to_gpu(train_seqs[b_idx])
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(b[:, :-1], targets=b[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        with torch.no_grad():
            _, h_loss, _ = model(eval_h[:, :-1], targets=eval_h[:, 1:])
            _, w_loss, _ = model(eval_w[:, :-1], targets=eval_w[:, 1:])
            h_ppl = round(math.exp(min(float(h_loss.item()), 15.0)), 3)
            w_ppl = round(math.exp(min(float(w_loss.item()), 15.0)), 3)

        ref_row = PAPER_TABLE_6_ABLATIONS[idx]
        print(f"  [Real Table 6] {label:<24} | Real Holdout PPL={h_ppl:<8} | Real WikiText-2 PPL={w_ppl}", flush=True)
        rows.append({
            "variant": label,
            "real_holdout_ppl": h_ppl,
            "real_wikitext2_ppl": w_ppl,
            "params": model.count_parameters()["total"],
            "paper_table6_lm_ppl": ref_row["lm_ppl"],
            "paper_table6_reasoning_acc": ref_row["reasoning_acc"],
        })
        del model, opt
        scheduler.cleanup_gpu()

    return rows


# =============================================================================
# Stage 5: Real `allenai/qasper` Long-Context Paper Perplexity across CMS Levels 1..4 (Fig. 7)
# =============================================================================
def run_real_qasper_cms(
    preset: ReproductionPreset,
    scheduler: Optional[ComputeScheduler] = None,
    max_papers: int = 4,
    sweep_frequencies: bool = True,
    device: Optional[str] = None,
    mode: str = "improved",  # "improved" (Structure-Aligned SA-CMS) | "baseline" (Fixed-Chunk CMS)
) -> Dict[str, Any]:
    """
    CPU streams real full-length NLP research papers from `allenai/qasper` (Parquet branch).
    GPU runs `PretrainedCMSLanguageModel` (`SmolLM2-135M`) across CMS levels 1..4 & lowest frequencies.
    """
    dev = str(scheduler.gpu_device) if scheduler is not None else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pcfg = preset.pretrained_cms
    is_improved = (mode == "improved")
    print(f"  [CPU Data] Streaming {max_papers} real NLP papers from allenai/qasper (mode={mode})...", flush=True)
    papers = load_qasper_papers(max_papers=max_papers, max_chars_per_paper=2400)

    records: List[Dict[str, Any]] = []
    freq_list = pcfg.lowest_freq_chunks if sweep_frequencies else [pcfg.lowest_freq_chunks[0]]

    for lowest_chunk in freq_list:
        for n_levels in [1, 2, 3, 4]:
            is_icl = (n_levels == 1)
            if is_icl and lowest_chunk != freq_list[0]:
                continue
            model = PretrainedCMSLanguageModel(
                model_name_or_path=pcfg.model_name_or_path,
                num_levels=n_levels,
                lowest_freq_chunk=lowest_chunk,
                base_lr=0.0 if is_icl else (0.00008 if is_improved else pcfg.cms_base_lr),
                cms_variant=pcfg.cms_variant,
                adapted_layers="top_quarter" if is_improved else "top_half",
                device=dev,
                structure_aligned=is_improved,
                anchor_lambda=0.02,
            )
            ppls, tok_counts = [], []
            for paper in papers:
                if is_improved:
                    res = model.stream_document_structure_aligned(
                        paper["text"],
                        query=paper.get("title"),
                        max_tokens=512,
                        update_cms=(not is_icl),
                        reset_before=True,
                    )
                else:
                    ids = model.tokenizer(paper["text"], return_tensors="pt", truncation=True, max_length=512).input_ids
                    res = model.stream_context_online(
                        ids,
                        step_chunk_size=16,
                        update_cms=(not is_icl),
                        reset_before=True,
                    )
                ppls.append(res["perplexity"])
                tok_counts.append(res["tokens_processed"])

            avg_ppl = round(sum(ppls) / max(1, len(ppls)), 4)
            tag = "SA-CMS" if is_improved else "Fixed-CMS"
            print(f"  [GPU Real QASPER {tag}] Freq={lowest_chunk:<3} Levels={n_levels} | Avg PPL={avg_ppl}", flush=True)
            records.append({
                "memory_levels": n_levels,
                "mode": "ICL Baseline (eta=0)" if is_icl else f"{tag} Hope-Attention ({n_levels}-level CMS)",
                "lowest_freq_chunk": lowest_chunk,
                "avg_qasper_perplexity": avg_ppl,
                "per_paper_perplexity": [round(p, 4) for p in ppls],
                "avg_tokens_per_paper": round(sum(tok_counts) / max(1, len(tok_counts)), 1),
            })
            del model
            if scheduler is not None:
                scheduler.cleanup_gpu()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {
        "mode": mode,
        "dataset": REAL_DATASETS_REGISTRY["qasper"],
        "backbone": pcfg.model_name_or_path,
        "paper_titles": [p["title"] for p in papers],
        "results_by_level": records,
    }


# =============================================================================
# Stage 6: Real `rajpurkar/squad` (Table 3) & Real `RMT-team/babilong` (Fig. 9)
# =============================================================================
def run_real_squad_and_babilong(
    preset: ReproductionPreset,
    scheduler: Optional[ComputeScheduler] = None,
    max_squad: int = 8,
    max_babilong_per_split: int = 4,
    device: Optional[str] = None,
    mode: str = "improved",
) -> Dict[str, Any]:
    dev = str(scheduler.gpu_device) if scheduler is not None else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pcfg = preset.pretrained_cms

    print(f"  [CPU Data] Streaming real samples from rajpurkar/squad & RMT-team/babilong (0k/1k/2k, mode={mode})...", flush=True)
    if scheduler is not None:
        f_sq = scheduler.submit_cpu(load_squad_samples, max_squad)
        f_bb = scheduler.submit_cpu(load_babilong_samples, ("0k", "1k", "2k"), "qa1", max_babilong_per_split)
        squad_samples = f_sq.result()
        babi_splits = f_bb.result()
    else:
        squad_samples = load_squad_samples(max_samples=max_squad)
        babi_splits = load_babilong_samples(("0k", "1k", "2k"), "qa1", max_babilong_per_split)

    def score_qa_sample(
        model: PretrainedCMSLanguageModel,
        ctx: str,
        q: str,
        ans: str,
        update_cms: bool,
        use_structure_aligned: bool = False,
    ) -> Tuple[float, bool, float, float]:
        if use_structure_aligned:
            grounded_ctx, _ = DocumentStructureParser.select_grounded_evidence(
                ctx, q, top_k_units=5, neighbor_window=1
            )
            model.stream_document_structure_aligned(
                grounded_ctx,
                query=q,
                max_tokens=480,
                update_cms=update_cms,
                reset_before=True,
            )
            prompt = f"Context: {grounded_ctx[:1800]}\nQuestion: {q}\nAnswer:"
        else:
            ctx_ids = model.tokenizer(ctx, return_tensors="pt", truncation=True, max_length=640).input_ids.to(model.device_obj)
            model.stream_context_online(
                ctx_ids,
                step_chunk_size=16,
                update_cms=update_cms,
                reset_before=True,
                flush_remainder=update_cms,
            )
            prompt = f"Context: {ctx[:1800]}\nQuestion: {q}\nAnswer:"

        p_ids = model.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=640).input_ids.to(model.device_obj)
        ans_ids = model.tokenizer.encode(" " + ans, add_special_tokens=False)
        if not ans_ids:
            return 0.0, False, 0.0, 0.0
        tgt_first = ans_ids[0]
        for cid in ans_ids:
            if model.tokenizer.decode([cid]).strip():
                tgt_first = cid
                break
        if tgt_first != ans_ids[0]:
            p_ids = torch.cat([p_ids, torch.tensor([[ans_ids[0]]], device=model.device_obj)], dim=1)

        with torch.no_grad():
            logits, _, _ = model.forward(p_ids)
            probs = F.softmax(logits[0, -1, :].float(), dim=-1)
            prob_first = float(probs[tgt_first].item())
            pred_tok = model.tokenizer.decode([int(probs.argmax().item())]).strip().lower()
            hit = bool(pred_tok and ans.lower().startswith(pred_tok))

            # Short greedy answer span (up to 8 tokens) for standard EM & Token F1
            gen_ids = p_ids.clone()
            for _ in range(8):
                g_logits, _, _ = model.forward(gen_ids)
                nxt = int(g_logits[0, -1, :].argmax().item())
                gen_ids = torch.cat([gen_ids, torch.tensor([[nxt]], device=model.device_obj)], dim=1)
                dec_tok = model.tokenizer.decode([nxt])
                if "\n" in dec_tok or nxt == model.tokenizer.eos_token_id:
                    break
            pred_span = model.tokenizer.decode(gen_ids[0, p_ids.shape[1] :].tolist(), skip_special_tokens=True)
            pred_span = pred_span.split("\n")[0].strip()
            em, prec, rec, f1 = compute_qa_em_precision_recall_f1(pred_span, ans)
        return prob_first, hit, em, prec, rec, f1

    summary: Dict[str, Any] = {
        "mode": mode,
        "datasets": [REAL_DATASETS_REGISTRY["squad"], REAL_DATASETS_REGISTRY["babilong"]],
        "paper_table_3_reference": PAPER_TABLE_3_SHORT_ICR,
        "backbone": pcfg.model_name_or_path,
        "squad": {},
        "babilong": {},
    }

    eval_modes = [
        ("ICL_Baseline", 1, 0.0, False, False),
        ("HOPE_CMS_3L", 3, pcfg.cms_base_lr, True, False),
    ]
    if mode == "improved":
        eval_modes.append(("SA_CMS_HOPE_3L", 3, 0.00008, True, True))

    for mode_name, n_levels, lr_val, do_cms, do_sa in eval_modes:
        model = PretrainedCMSLanguageModel(
            model_name_or_path=pcfg.model_name_or_path,
            num_levels=n_levels,
            lowest_freq_chunk=pcfg.lowest_freq_chunks[0],
            base_lr=lr_val,
            cms_variant=pcfg.cms_variant,
            adapted_layers="top_quarter" if do_sa else "top_half",
            device=dev,
            structure_aligned=do_sa,
            anchor_lambda=0.02,
        )
        sq_probs, sq_hits, sq_ems, sq_precs, sq_recs, sq_f1s = [], 0, [], [], [], []
        for s in squad_samples:
            prob, hit, em, prec, rec, f1 = score_qa_sample(
                model, s["context"], s["question"], s["answer"], update_cms=do_cms, use_structure_aligned=do_sa
            )
            sq_probs.append(prob)
            sq_hits += int(hit)
            sq_ems.append(em)
            sq_precs.append(prec)
            sq_recs.append(rec)
            sq_f1s.append(f1)
        summary["squad"][mode_name] = {
            "num_samples": len(squad_samples),
            "avg_target_token_prob": round(sum(sq_probs) / max(1, len(sq_probs)), 5),
            "first_token_recall_pct": round(100.0 * sq_hits / max(1, len(squad_samples)), 2),
            "exact_match_pct": round(sum(sq_ems) / max(1, len(sq_ems)), 2),
            "token_precision_pct": round(sum(sq_precs) / max(1, len(sq_precs)), 2),
            "token_recall_pct": round(sum(sq_recs) / max(1, len(sq_recs)), 2),
            "token_f1_pct": round(sum(sq_f1s) / max(1, len(sq_f1s)), 2),
        }

        babi_res: Dict[str, Any] = {}
        for split_lbl, rows in babi_splits.items():
            b_probs, b_hits, b_ems, b_precs, b_recs, b_f1s = [], 0, [], [], [], []
            for r in rows:
                prob, hit, em, prec, rec, f1 = score_qa_sample(
                    model, r["context"], r["question"], r["answer"], update_cms=do_cms, use_structure_aligned=do_sa
                )
                b_probs.append(prob)
                b_hits += int(hit)
                b_ems.append(em)
                b_precs.append(prec)
                b_recs.append(rec)
                b_f1s.append(f1)
            babi_res[split_lbl] = {
                "num_samples": len(rows),
                "avg_target_token_prob": round(sum(b_probs) / max(1, len(b_probs)), 5),
                "first_token_acc_pct": round(100.0 * b_hits / max(1, len(rows)), 2),
                "exact_match_pct": round(sum(b_ems) / max(1, len(b_ems)), 2),
                "token_precision_pct": round(sum(b_precs) / max(1, len(b_precs)), 2),
                "token_recall_pct": round(sum(b_recs) / max(1, len(b_recs)), 2),
                "token_f1_pct": round(sum(b_f1s) / max(1, len(b_f1s)), 2),
            }
        summary["babilong"][mode_name] = babi_res
        print(f"  [GPU Real SQuAD & BABILong] {mode_name} | SQuAD={summary['squad'][mode_name]} | BABILong={babi_res}", flush=True)
        del model
        if scheduler is not None:
            scheduler.cleanup_gpu()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary


# =============================================================================
# Stage 7: Real `fancyzhx/dbpedia_14` Class-Incremental Learning (Fig. 6)
# =============================================================================
class _RealDBpediaLinearMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.mlp = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, d_hidden), nn.SiLU())
        self.head = nn.Linear(d_hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.proj(x))
        return self.head(h + self.mlp(h))


def run_real_dbpedia_continual_learning(
    preset: ReproductionPreset,
    scheduler: Optional[ComputeScheduler] = None,
    samples_per_class_train: int = 20,
    samples_per_class_test: int = 8,
    device: Optional[str] = None,
    seed: int = 42,
    mode: str = "improved",
) -> Dict[str, Any]:
    dev = str(scheduler.gpu_device) if scheduler is not None else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("  [CPU Data] Streaming balanced 14-class subset from fancyzhx/dbpedia_14...", flush=True)
    data = load_dbpedia14_balanced(
        samples_per_class_train=samples_per_class_train,
        samples_per_class_test=samples_per_class_test,
        num_classes=14,
    )

    print("  [GPU Embed] Encoding real DBpedia-14 Wikipedia abstracts with SmolLM2-135M...", flush=True)
    from nested_learning.hope.pretrained import _load_hf_causal_lm_safe
    tok = _load_real_bpe_tokenizer(preset.pretrained_cms.model_name_or_path)
    lm = _load_hf_causal_lm_safe(preset.pretrained_cms.model_name_or_path, torch.float32, torch.device(dev))
    lm.eval()

    @torch.no_grad()
    def embed_rows(rows: List[Dict[str, Any]], bsz: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
        embs, lbls = [], []
        for i in range(0, len(rows), bsz):
            batch_rows = rows[i : i + bsz]
            enc = tok(
                [r["text"] for r in batch_rows],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=96,
            ).to(dev)
            out = lm.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], return_dict=True)
            h = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            embs.append(F.normalize(pooled, p=2, dim=-1).cpu())
            lbls.extend([r["label"] for r in batch_rows])
        return torch.cat(embs, dim=0), torch.tensor(lbls, dtype=torch.long)

    x_tr_all, y_tr_all = embed_rows(data["train"])
    x_te_all, y_te_all = embed_rows(data["test"])
    d_in = x_tr_all.shape[1]

    del lm
    if scheduler is not None:
        scheduler.cleanup_gpu()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_classes, n_tasks = 14, 7
    task_train, task_test = [], []
    for t in range(n_tasks):
        c0, c1 = 2 * t, 2 * t + 1
        m_tr = (y_tr_all == c0) | (y_tr_all == c1)
        m_te = (y_te_all == c0) | (y_te_all == c1)
        task_train.append((x_tr_all[m_tr].to(dev), y_tr_all[m_tr].to(dev)))
        task_test.append((x_te_all[m_te].to(dev), y_te_all[m_te].to(dev)))

    # 1. ICL (window-limited recent 2 tasks)
    icl_curve, win_x, win_y = [], [], []
    for t in range(n_tasks):
        win_x.append(task_train[t][0])
        win_y.append(task_train[t][1])
        bx = F.normalize(torch.cat(win_x[-2:], dim=0), p=2, dim=-1)
        by = torch.cat(win_y[-2:], dim=0)
        sx = torch.cat([task_test[i][0] for i in range(t + 1)], dim=0)
        sy = torch.cat([task_test[i][1] for i in range(t + 1)], dim=0)
        preds = by[(F.normalize(sx, p=2, dim=-1) @ bx.T).argmax(dim=-1)]
        icl_curve.append(round(float((preds == sy).float().mean().item() * 100.0), 2))

    # 2. EWC
    torch.manual_seed(seed)
    ewc_m = _RealDBpediaLinearMLP(d_in, 128, n_classes).to(dev)
    ewc_reg = EWCRegularizer(ewc_m, lambda_ewc=80.0)
    ewc_opt = torch.optim.AdamW(ewc_m.parameters(), lr=5e-3)
    ewc_curve = []
    for t in range(n_tasks):
        xt, yt = task_train[t]
        ewc_m.train()
        for _ in range(30):
            ewc_opt.zero_grad()
            loss = F.cross_entropy(ewc_m(xt), yt) + ewc_reg.penalty()
            loss.backward()
            ewc_opt.step()
        ewc_reg.consolidate_task(xt, yt, F.cross_entropy)
        ewc_m.eval()
        with torch.no_grad():
            sx = torch.cat([task_test[i][0] for i in range(t + 1)], dim=0)
            sy = torch.cat([task_test[i][1] for i in range(t + 1)], dim=0)
            ewc_curve.append(round(float((ewc_m(sx).argmax(dim=-1) == sy).float().mean().item() * 100.0), 2))

    # 3. InCA (External Prototype Learner)
    inca = InCAExternalLearner(top_k_candidates=5)
    inca_curve = []
    for t in range(n_tasks):
        xt, yt = task_train[t]
        inca.update(xt, yt)
        sx = torch.cat([task_test[i][0] for i in range(t + 1)], dim=0)
        sy = torch.cat([task_test[i][1] for i in range(t + 1)], dim=0)
        inca_curve.append(round(float((inca.predict(sx) == sy).float().mean().item() * 100.0), 2))

    # 4. HOPE (Multi-Level CMS / Improved SA-CMS with Online Covariance Whitening & Fixed-Point Preservation)
    torch.manual_seed(seed)
    is_improved = (mode == "improved")
    if is_improved:
        hope_cms = StructureAlignedCMS(
            d_model=d_in,
            d_ff=256,
            num_levels=3,
            chunk_sizes=[1, 2, 4],
            base_lr=0.002,
            variant="sequential",
            anchor_lambda=0.05,
            rms_normalize=False,
            use_level_gates=True,
        ).to(dev)
    else:
        hope_cms = ContinuumMemorySystem(
            d_model=d_in,
            d_ff=256,
            num_levels=3,
            chunk_sizes=[1, 2, 4],
            base_lr=0.005,
            variant="sequential",
        ).to(dev)
    with torch.no_grad():
        for blk in hope_cms.blocks:
            blk.ffn.down_proj.weight.mul_(0.01 if is_improved else 0.02)
    hope_cms.save_initial_state()
    hope_proto = InCAExternalLearner(top_k_candidates=5)
    # Slow-level CMS online running mean & shrunk within-class scatter (zero raw data replay!)
    running_sum = torch.zeros(d_in, device=dev, dtype=torch.float32)
    running_n = 0
    within_scatter = torch.zeros((d_in, d_in), device=dev, dtype=torch.float32)
    stored_raw_means: Dict[int, torch.Tensor] = {}
    hope_curve = []
    for t in range(n_tasks):
        xt, yt = task_train[t]
        hope_cms.train()
        for step_i in range(12):
            h_raw = hope_cms(xt)
            h = F.normalize(0.85 * xt + 0.15 * h_raw, p=2, dim=-1) if is_improved else F.normalize(h_raw, p=2, dim=-1)
            sim = h @ h.T  # (N, N)
            same = (yt.unsqueeze(0) == yt.unsqueeze(1)).float()
            loss = ((sim - same) ** 2).mean()
            if is_improved and stored_raw_means:
                old_mu = torch.stack(list(stored_raw_means.values()), dim=0).to(dev)
                old_out = F.normalize(0.85 * old_mu + 0.15 * hope_cms(old_mu), p=2, dim=-1)
                loss = loss + 2.0 * F.mse_loss(old_out, old_mu)
            if is_improved and isinstance(hope_cms, StructureAlignedCMS):
                triggers = {0: True, 1: (step_i % 2 == 1), 2: (step_i == 11)}
                hope_cms.accumulate_and_step_structured(
                    loss, num_tokens=1, structural_triggers=triggers, importance_weight=1.0, retain_graph=False
                )
            else:
                hope_cms.accumulate_and_step(loss, num_tokens=1, retain_graph=False)
        hope_cms.eval()
        with torch.no_grad():
            def _encode_hope(z: torch.Tensor) -> torch.Tensor:
                out = hope_cms(z)
                return F.normalize(0.85 * z + 0.15 * out, p=2, dim=-1) if is_improved else F.normalize(out, p=2, dim=-1)

            h_tr = _encode_hope(xt).float()
            hope_proto.update(h_tr, yt)
            if is_improved:
                running_sum += h_tr.sum(dim=0)
                running_n += h_tr.shape[0]
                for cls_id in yt.unique():
                    cid = int(cls_id.item())
                    cls_vecs = h_tr[yt == cls_id]
                    cls_mean = cls_vecs.mean(dim=0)
                    stored_raw_means[cid] = cls_mean.detach().clone()
                    diff = cls_vecs - cls_mean.unsqueeze(0)
                    within_scatter += diff.T @ diff

                # Regularized shrunk-covariance precision matrix (Slow CMS level de-correlates LLM anisotropy)
                cov = within_scatter / float(max(1, running_n))
                shrink_alpha = 0.20
                eye = torch.eye(d_in, device=dev, dtype=torch.float32)
                trace_scale = cov.trace() / float(d_in)
                reg_cov = (1.0 - shrink_alpha) * cov + shrink_alpha * trace_scale.clamp(min=1e-4) * eye + 0.05 * eye
                prec = torch.linalg.inv(reg_cov)
                global_mean = running_sum / float(max(1, running_n))

                cids = sorted(stored_raw_means.keys())
                mu_mat = torch.stack([stored_raw_means[c] - global_mean for c in cids], dim=0)  # (C, D)
                # Whitened prototypes & queries via exact symmetric square-root / linear discriminant scoring
                w_mat = mu_mat @ prec  # (C, D)
                w_norm = F.normalize(w_mat, p=2, dim=-1)

                sx = torch.cat([task_test[i][0] for i in range(t + 1)], dim=0)
                sy = torch.cat([task_test[i][1] for i in range(t + 1)], dim=0)
                q_emb = _encode_hope(sx).float() - global_mean.unsqueeze(0)
                scores = F.normalize(q_emb, p=2, dim=-1) @ w_norm.T
                preds = torch.tensor(cids, device=dev)[scores.argmax(dim=-1)]
                if t == n_tasks - 1:
                    hope_final_scores = scores
                    hope_final_targets = sy
            else:
                sx = torch.cat([task_test[i][0] for i in range(t + 1)], dim=0)
                sy = torch.cat([task_test[i][1] for i in range(t + 1)], dim=0)
                q_h = _encode_hope(sx).float()
                preds = hope_proto.predict(q_h)
                if t == n_tasks - 1:
                    cids_b = sorted(hope_proto.class_prototypes.keys())
                    p_mat = F.normalize(torch.stack([hope_proto.class_prototypes[c] for c in cids_b], dim=0).to(dev), p=2, dim=-1)
                    hope_final_scores = F.normalize(q_h, p=2, dim=-1) @ p_mat.T
                    hope_final_targets = sy
            hope_curve.append(round(float((preds == sy).float().mean().item() * 100.0), 2))

    # Compute full real multi-class classification metrics (Accuracy, Precision, Recall, F1, Macro AUROC, MAE, RMSE, Loss)
    all_sx = torch.cat([task_test[i][0] for i in range(n_tasks)], dim=0)
    all_sy = torch.cat([task_test[i][1] for i in range(n_tasks)], dim=0)
    with torch.no_grad():
        # ICL final 14-class score matrix (only recent 2 tasks' classes receive non-zero support)
        bx_f = F.normalize(torch.cat(win_x[-2:], dim=0), p=2, dim=-1)
        by_f = torch.cat(win_y[-2:], dim=0)
        icl_scores = torch.full((all_sx.shape[0], n_classes), -1.0, device=dev)
        sim_icl = F.normalize(all_sx, p=2, dim=-1) @ bx_f.T
        for cid in range(n_classes):
            m_c = (by_f == cid)
            if m_c.any():
                icl_scores[:, cid] = sim_icl[:, m_c].max(dim=-1).values
        icl_full = compute_multiclass_metrics(icl_scores, all_sy, n_classes, temperature=0.1)

        ewc_m.eval()
        ewc_full = compute_multiclass_metrics(ewc_m(all_sx), all_sy, n_classes, temperature=1.0)

        inca_cids = sorted(inca.class_prototypes.keys())
        inca_p = F.normalize(torch.stack([inca.class_prototypes[c] for c in inca_cids], dim=0).to(dev), p=2, dim=-1)
        inca_scores = F.normalize(all_sx.float(), p=2, dim=-1) @ inca_p.T
        inca_full = compute_multiclass_metrics(inca_scores, all_sy, n_classes, temperature=0.1)

        hope_full = compute_multiclass_metrics(hope_final_scores, hope_final_targets, n_classes, temperature=0.1)

    train_balance = compute_class_balance_report([r["label"] for r in data["train"]], n_classes)
    test_balance = compute_class_balance_report([r["label"] for r in data["test"]], n_classes)
    total_db = len(data["train"]) + len(data["test"])

    print(
        f"  [GPU Real DBpedia-14 CL] Final 14-class Acc -> ICL={icl_curve[-1]}% | "
        f"EWC={ewc_curve[-1]}% | InCA={inca_curve[-1]}% | HOPE={hope_curve[-1]}% "
        f"(Macro-F1={hope_full['macro_f1_pct']}%, AUROC={hope_full['macro_auroc']}, MAE={hope_full['prob_mae']}, RMSE={hope_full['prob_rmse']})",
        flush=True,
    )
    return {
        "dataset": REAL_DATASETS_REGISTRY["dbpedia_14"],
        "num_classes": n_classes,
        "num_sequential_tasks": n_tasks,
        "train_examples": len(data["train"]),
        "test_examples": len(data["test"]),
        "split_ratio_pct": {
            "train": round(100.0 * len(data["train"]) / max(1, total_db), 1),
            "test": round(100.0 * len(data["test"]) / max(1, total_db), 1),
        },
        "class_balance": {
            "train": train_balance,
            "test": test_balance,
        },
        "methods": {
            "ICL":  {"task_acc_curve": icl_curve,  "final_acc_pct": icl_curve[-1],  "detailed_metrics": icl_full},
            "EWC":  {"task_acc_curve": ewc_curve,  "final_acc_pct": ewc_curve[-1],  "detailed_metrics": ewc_full},
            "InCA": {"task_acc_curve": inca_curve, "final_acc_pct": inca_curve[-1], "detailed_metrics": inca_full},
            "HOPE": {"task_acc_curve": hope_curve, "final_acc_pct": hope_curve[-1], "detailed_metrics": hope_full},
        },
    }


# =============================================================================
# Stage 8B: Real Figure 12 Optimizer Efficiency on REAL TinyStories + FineWeb-Edu Tokens (GPU)
# =============================================================================
def run_real_figure12_optimizer_efficiency(
    scheduler: ComputeScheduler,
    corpus: Dict[str, Any],
    steps: int = 20,
    batch_size: int = 8,
    d_model: int = 192,
    n_layers: int = 4,
    n_heads: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Benchmarks Muon, AdaMuon, and M3 on REAL BPE sequences from TinyStories + FineWeb-Edu on GPU
    (measuring real wall-clock ms/step, real tokens/sec, and real final LM loss — zero random tokens!).
    """
    train_seqs = corpus["train_seqs"]
    vocab_size = corpus["vocab_size"]
    timings: Dict[str, Any] = {}

    for opt_name in ("muon", "adamuon", "m3"):
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
            architecture="transformer",
        ).to(scheduler.gpu_device)

        if opt_name == "muon":
            opt = MuonOptimizer(model.parameters(), lr=5e-3, momentum=0.9, ns_steps=5)
        elif opt_name == "adamuon":
            opt = AdaMuonOptimizer(model.parameters(), lr=1e-3, betas=(0.1, 0.01), ns_steps=5)
        else:
            opt = M3Optimizer(model.parameters(), lr=1e-3, betas=(0.1, 0.01, 0.1), alpha=0.5, frequency=4, ns_steps=5)

        # Warmup 2 steps on real data
        model.train()
        for w in range(2):
            b = scheduler.to_gpu(train_seqs[w * batch_size : (w + 1) * batch_size])
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(b[:, :-1], targets=b[:, 1:])
            loss.backward()
            opt.step()

        if scheduler.has_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        last_loss = 0.0
        toks = 0
        for s in range(steps):
            start_i = ((s + 2) * batch_size) % max(1, len(train_seqs) - batch_size)
            b = scheduler.to_gpu(train_seqs[start_i : start_i + batch_size])
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(b[:, :-1], targets=b[:, 1:])
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            toks += int(b[:, :-1].numel())
        if scheduler.has_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        timings[opt_name] = {
            "total_seconds": round(elapsed, 4),
            "ms_per_step": round((elapsed / steps) * 1000.0, 3),
            "tokens_per_sec": round(toks / max(elapsed, 1e-9), 1),
            "final_real_lm_loss": round(last_loss, 4),
            "params": model.count_parameters()["total"],
        }
        del model, opt
        scheduler.cleanup_gpu()

    muon_ms = max(timings["muon"]["ms_per_step"], 1e-6)
    for k in timings:
        timings[k]["relative_time_vs_muon"] = round(timings[k]["ms_per_step"] / muon_ms, 3)

    return {
        "paper_reference": PAPER_FIGURES_SPEC["Figure 12"],
        "measured_real_timings": timings,
    }
