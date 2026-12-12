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
from nested_learning.cms import ContinuumMemorySystem
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel
from nested_learning.hope.baselines import EWCRegularizer, InCAExternalLearner
from nested_learning.optimizers import M3Optimizer, MuonOptimizer, AdaMuonOptimizer
from nested_learning.metrics import (
    bootstrap_ci_95,
    compute_continual_forgetting_metrics,
    paired_significance_test,
)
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

    # Concurrent CPU streaming across all 3 HuggingFace repos simultaneously!
    f_ts = scheduler.submit_cpu(load_tinystories_texts, n_tinystories)
    f_fw = scheduler.submit_cpu(load_fineweb_edu_texts, n_fineweb)
    f_wt = scheduler.submit_cpu(load_wikitext2_texts, "validation", n_wikitext_val)

    ts_texts = f_ts.result()
    fw_texts = f_fw.result()
    wt_texts = f_wt.result()

    train_texts = ts_texts[:-24] + fw_texts[:-16]
    holdout_texts = ts_texts[-24:] + fw_texts[-16:]

    train_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(train_texts, tokenizer, seq_len=seq_len + 1))
    holdout_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(holdout_texts, tokenizer, seq_len=seq_len + 1))
    wikitext_seqs = scheduler.pin_for_gpu(_texts_to_token_chunks(wt_texts, tokenizer, seq_len=seq_len + 1))
    # Longer WikiText-2 sequences for Figure 10 Context Usage vs Perplexity (len=257)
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
) -> Dict[str, Any]:
    """
    CPU -> streams & pins TinyStories + FineWeb-Edu + WikiText-2 BPE sequences.
    GPU -> trains HOPE (checkpointed) + Transformer++, Titans, DeltaNet, Linear on identical real text,
           reporting real Holdout PPL, real WikiText-2 Validation PPL, and real GPU tokens/sec.
    """
    if corpus is None:
        corpus = prepare_real_lm_corpus_on_cpu(scheduler=scheduler, seq_len=seq_len)

    scfg = preset.scratch_hope
    real_vocab = corpus["vocab_size"]
    train_seqs = corpus["train_seqs"]
    holdout_seqs = corpus["holdout_seqs"]
    wikitext_seqs = corpus["wikitext_seqs"]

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
            mem_chunk_size=scfg.mem_chunk_size,
            proj_chunk_size=scfg.proj_chunk_size,
            conv_kernel_size=scfg.conv_kernel_size,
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
        "vocab_size": real_vocab,
        "d_model": scfg.d_model,
        "n_layers": scfg.n_layers,
        "n_heads": scfg.n_heads,
        "d_ff": scfg.d_ff,
        "d_mem": scfg.d_mem,
        "cms_num_levels": scfg.cms_num_levels,
        "cms_lowest_freq_chunk": scfg.cms_lowest_freq_chunk,
        "tokenizer": "HuggingFaceTB/SmolLM2-135M",
    }

    # --- A. Train Primary HOPE Model (GPU) with Checkpointing ---
    hope = build_model("hope")
    hope_opt = torch.optim.AdamW(hope.parameters(), lr=lr, weight_decay=0.01)
    start_step = 0
    best_holdout_ppl = float("inf")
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

    for step in range(start_step + 1, total_steps + 1):
        hope.train()
        idx = torch.randint(0, len(train_seqs), (batch_size,))
        b = scheduler.to_gpu(train_seqs[idx])
        hope_opt.zero_grad(set_to_none=True)
        _, loss, _ = hope(b[:, :-1], targets=b[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hope.parameters(), 1.0)
        hope_opt.step()
        tokens_trained += int(b[:, :-1].numel())

        if step % save_every == 0 or step == total_steps:
            hope.sync_cms_initial_states()
            _, h_ppl = eval_ppl(hope, holdout_seqs)
            _, w_ppl = eval_ppl(hope, wikitext_seqs)
            elapsed = time.perf_counter() - t_train0
            tps = round(tokens_trained / max(elapsed, 1e-6), 1)
            rec = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "holdout_ppl": h_ppl,
                "wikitext2_val_ppl": w_ppl,
                "gpu_tokens_per_sec": tps,
                "elapsed_sec": round(elapsed, 2),
            }
            history.append(rec)
            print(
                f"  [GPU HOPE Step {step}/{total_steps}] loss={rec['train_loss']} | "
                f"holdout_ppl={h_ppl} | wikitext2_ppl={w_ppl} | {tps} tok/s",
                flush=True,
            )

            ckpt_payload = {
                "preset": preset.name,
                "datasets": ["roneneldan/TinyStories", "HuggingFaceFW/fineweb-edu", "Salesforce/wikitext"],
                "config": real_cfg_sig,
                "step": step,
                "total_steps": total_steps,
                "best_holdout_ppl": min(best_holdout_ppl, h_ppl),
                "holdout_ppl": h_ppl,
                "wikitext2_val_ppl": w_ppl,
                "model_state_dict": hope.state_dict(),
                "optimizer_state_dict": hope_opt.state_dict(),
                "history": history,
            }
            torch.save(ckpt_payload, latest_ckpt)
            if h_ppl < best_holdout_ppl:
                best_holdout_ppl = h_ppl
                ckpt_payload["best_holdout_ppl"] = best_holdout_ppl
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
                        metrics={"best_holdout_ppl": round(best_holdout_ppl, 3), "wikitext2_ppl": w_ppl},
                        config=real_cfg_sig,
                    )

    _, final_h_ppl = eval_ppl(hope, holdout_seqs)
    _, final_wt_ppl = eval_ppl(hope, wikitext_seqs)
    hope_tps = round(tokens_trained / max(time.perf_counter() - t_train0, 1e-6), 1)
    hope_params = hope.count_parameters()["total"]
    del hope, hope_opt
    scheduler.cleanup_gpu()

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
            torch.save({"config": real_cfg_sig, "model_state_dict": m.state_dict(), "wikitext2_val_ppl": bw_ppl}, tr_ckpt)
            if tracker is not None:
                tracker.register_checkpoint(
                    name="transformer_real_best",
                    path=str(tr_ckpt),
                    step=steps_for_arch,
                    total_steps=steps_for_arch,
                    metrics={"holdout_ppl": bh_ppl, "wikitext2_ppl": bw_ppl},
                    config=real_cfg_sig,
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
        "datasets_used": [
            REAL_DATASETS_REGISTRY["tinystories"],
            REAL_DATASETS_REGISTRY["fineweb_edu"],
            REAL_DATASETS_REGISTRY["wikitext"],
        ],
        "cpu_prep_seconds": corpus["cpu_prep_seconds"],
        "tokens_packed": corpus["token_counts"],
        "hope": {
            "params": hope_params,
            "steps": max(start_step, total_steps),
            "init_holdout_ppl": init_hold_ppl,
            "final_holdout_ppl": final_h_ppl,
            "best_holdout_ppl": round(min(best_holdout_ppl, final_h_ppl), 3),
            "init_wikitext2_ppl": init_wt_ppl,
            "final_wikitext2_ppl": final_wt_ppl,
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
    stability_diagnostics: Dict[str, Dict[str, Any]] = {}
    per_seq_nll_max: Dict[str, List[float]] = {}
    max_ctx = max(context_lengths)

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
            elastic_anchor=bool(cfg.get("elastic_anchor", False)),
            structure_aligned_cms=bool(cfg.get("structure_aligned_cms", False)),
        ).to(scheduler.gpu_device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()

        eval_batch = scheduler.to_gpu(wt_long[: min(12, len(wt_long))])
        arch_curve: Dict[str, float] = {}
        arch_ci: Dict[str, Dict[str, Any]] = {}
        ppl_vals: List[float] = []
        with torch.no_grad():
            for c_len in context_lengths:
                sub = eval_batch[:, : c_len + 1]
                logits, _, _ = model(sub[:, :-1])
                per_tok = F.cross_entropy(
                    logits[:, -16:, :].reshape(-1, cfg["vocab_size"]),
                    sub[:, -16:].reshape(-1),
                    reduction="none",
                ).view(sub.shape[0], 16)
                seq_nlls = per_tok.mean(dim=1).detach().cpu().tolist()
                mean_nll = sum(seq_nlls) / max(1, len(seq_nlls))
                ppl = round(math.exp(min(float(mean_nll), 15.0)), 3)
                arch_curve[f"ctx={c_len}"] = ppl
                arch_ci[f"ctx={c_len}"] = scheduler.run_cpu_bootstrap_ci([math.exp(min(v, 15.0)) for v in seq_nlls])
                ppl_vals.append(ppl)
                if c_len == max_ctx:
                    per_seq_nll_max[arch] = seq_nlls
        ratio = round(max(ppl_vals) / max(1e-6, min(ppl_vals)), 3) if ppl_vals else 1.0
        stability_diagnostics[arch] = {
            "is_stable": bool(ppl_vals and math.isfinite(max(ppl_vals)) and ratio < 5.0),
            "max_to_min_ppl_ratio": ratio,
            "bootstrap_ci95_by_context": arch_ci,
        }
        curves[arch] = arch_curve
        del model
        scheduler.cleanup_gpu()

    paired_tests = {}
    if "hope" in per_seq_nll_max and "transformer" in per_seq_nll_max:
        paired_tests["hope_vs_transformer_nll_at_max_ctx"] = scheduler.run_cpu_paired_test(
            per_seq_nll_max["hope"], per_seq_nll_max["transformer"]
        )

    return {
        "data_origin": "measured_run",
        "preset": preset.name,
        "dataset": REAL_DATASETS_REGISTRY["wikitext"],
        "real_wikitext2_ppl_by_context": curves,
        "stability_diagnostics": stability_diagnostics,
        "cpu_paired_tests": paired_tests,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Figure 10",
            "spec": PAPER_FIGURES_SPEC["Figure 10"],
        },
        "paper_reference": PAPER_FIGURES_SPEC["Figure 10"],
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
) -> Dict[str, Any]:
    """
    CPU streams real full-length NLP research papers from `allenai/qasper` (Parquet branch).
    GPU runs `PretrainedCMSLanguageModel` (`SmolLM2-135M`) across CMS levels 1..4 & lowest frequencies.
    """
    dev = str(scheduler.gpu_device) if scheduler is not None else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pcfg = preset.pretrained_cms
    print(f"  [CPU Data] Streaming {max_papers} real NLP papers from allenai/qasper...", flush=True)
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
                base_lr=0.0 if is_icl else pcfg.cms_base_lr,
                cms_variant=pcfg.cms_variant,
                adapted_layers="top_half",
                device=dev,
            )
            ppls, tok_counts = [], []
            for paper in papers:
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
            print(f"  [GPU Real QASPER] Freq={lowest_chunk:<3} Levels={n_levels} | Avg PPL={avg_ppl}", flush=True)
            records.append({
                "memory_levels": n_levels,
                "mode": "ICL Baseline (eta=0)" if is_icl else f"Hope-Attention ({n_levels}-level CMS)",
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
) -> Dict[str, Any]:
    dev = str(scheduler.gpu_device) if scheduler is not None else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pcfg = preset.pretrained_cms

    print("  [CPU Data] Streaming real samples from rajpurkar/squad & RMT-team/babilong (0k/1k/2k)...", flush=True)
    if scheduler is not None:
        f_sq = scheduler.submit_cpu(load_squad_samples, max_squad)
        f_bb = scheduler.submit_cpu(load_babilong_samples, ("0k", "1k", "2k"), "qa1", max_babilong_per_split)
        squad_samples = f_sq.result()
        babi_splits = f_bb.result()
    else:
        squad_samples = load_squad_samples(max_samples=max_squad)
        babi_splits = load_babilong_samples(("0k", "1k", "2k"), "qa1", max_babilong_per_split)

    def score_qa_sample(model: PretrainedCMSLanguageModel, ctx: str, q: str, ans: str, update_cms: bool) -> Tuple[float, bool]:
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
            return 0.0, False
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
        return prob_first, hit

    summary: Dict[str, Any] = {
        "datasets": [REAL_DATASETS_REGISTRY["squad"], REAL_DATASETS_REGISTRY["babilong"]],
        "paper_table_3_reference": PAPER_TABLE_3_SHORT_ICR,
        "backbone": pcfg.model_name_or_path,
        "squad": {},
        "babilong": {},
    }

    for mode_name, n_levels, lr_val, do_cms in [
        ("ICL_Baseline", 1, 0.0, False),
        ("HOPE_CMS_3L",  3, pcfg.cms_base_lr, True),
    ]:
        model = PretrainedCMSLanguageModel(
            model_name_or_path=pcfg.model_name_or_path,
            num_levels=n_levels,
            lowest_freq_chunk=pcfg.lowest_freq_chunks[0],
            base_lr=lr_val,
            cms_variant=pcfg.cms_variant,
            adapted_layers="top_half",
            device=dev,
        )
        sq_probs, sq_hits = [], 0
        for s in squad_samples:
            prob, hit = score_qa_sample(model, s["context"], s["question"], s["answer"], update_cms=do_cms)
            sq_probs.append(prob)
            sq_hits += int(hit)
        summary["squad"][mode_name] = {
            "num_samples": len(squad_samples),
            "avg_target_token_prob": round(sum(sq_probs) / max(1, len(sq_probs)), 5),
            "first_token_recall_pct": round(100.0 * sq_hits / max(1, len(squad_samples)), 2),
        }

        babi_res: Dict[str, Any] = {}
        for split_lbl, rows in babi_splits.items():
            b_probs, b_hits = [], 0
            for r in rows:
                prob, hit = score_qa_sample(model, r["context"], r["question"], r["answer"], update_cms=do_cms)
                b_probs.append(prob)
                b_hits += int(hit)
            babi_res[split_lbl] = {
                "num_samples": len(rows),
                "avg_target_token_prob": round(sum(b_probs) / max(1, len(b_probs)), 5),
                "first_token_acc_pct": round(100.0 * b_hits / max(1, len(rows)), 2),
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
    icl_curve, icl_matrix, win_x, win_y = [], [], [], []
    for t in range(n_tasks):
        win_x.append(task_train[t][0])
        win_y.append(task_train[t][1])
        bx = F.normalize(torch.cat(win_x[-2:], dim=0), p=2, dim=-1)
        by = torch.cat(win_y[-2:], dim=0)
        row_t = []
        for j in range(t + 1):
            pj = by[(F.normalize(task_test[j][0], p=2, dim=-1) @ bx.T).argmax(dim=-1)]
            row_t.append(round(float((pj == task_test[j][1]).float().mean().item() * 100.0), 2))
        icl_matrix.append(row_t)
        icl_curve.append(round(sum(row_t) / len(row_t), 2))

    # 2. EWC
    torch.manual_seed(seed)
    ewc_m = _RealDBpediaLinearMLP(d_in, 128, n_classes).to(dev)
    ewc_reg = EWCRegularizer(ewc_m, lambda_ewc=80.0)
    ewc_opt = torch.optim.AdamW(ewc_m.parameters(), lr=5e-3)
    ewc_curve, ewc_matrix = [], []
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
            row_t = []
            for j in range(t + 1):
                acc_j = float((ewc_m(task_test[j][0]).argmax(dim=-1) == task_test[j][1]).float().mean().item() * 100.0)
                row_t.append(round(acc_j, 2))
            ewc_matrix.append(row_t)
            ewc_curve.append(round(sum(row_t) / len(row_t), 2))

    # 3. InCA (External Prototype Learner)
    inca = InCAExternalLearner(top_k_candidates=5)
    inca_curve, inca_matrix = [], []
    for t in range(n_tasks):
        xt, yt = task_train[t]
        inca.update(xt, yt)
        row_t = []
        for j in range(t + 1):
            acc_j = float((inca.predict(task_test[j][0]) == task_test[j][1]).float().mean().item() * 100.0)
            row_t.append(round(acc_j, 2))
        inca_matrix.append(row_t)
        inca_curve.append(round(sum(row_t) / len(row_t), 2))

    # 4. HOPE (Multi-Level CMS Metric-Space Adaptation — metric contrastive/cosine loss avoids softmax bias!)
    torch.manual_seed(seed)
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
            blk.ffn.down_proj.weight.mul_(0.02)
    hope_cms.save_initial_state()
    hope_proto = InCAExternalLearner(top_k_candidates=5)
    hope_curve, hope_matrix = [], []
    for t in range(n_tasks):
        xt, yt = task_train[t]
        hope_cms.train()
        # Local class-compactness + separation loss (no discriminative 14-way softmax bias!)
        for _ in range(12):
            h = F.normalize(hope_cms(xt), p=2, dim=-1)
            sim = h @ h.T  # (N, N)
            same = (yt.unsqueeze(0) == yt.unsqueeze(1)).float()
            loss = ((sim - same) ** 2).mean()
            hope_cms.accumulate_and_step(loss, num_tokens=1, retain_graph=False)
        hope_cms.eval()
        with torch.no_grad():
            hope_proto.update(F.normalize(hope_cms(xt), p=2, dim=-1), yt)
            row_t = []
            for j in range(t + 1):
                preds_j = hope_proto.predict(F.normalize(hope_cms(task_test[j][0]), p=2, dim=-1))
                row_t.append(round(float((preds_j == task_test[j][1]).float().mean().item() * 100.0), 2))
            hope_matrix.append(row_t)
            hope_curve.append(round(sum(row_t) / len(row_t), 2))

    icl_forg = compute_continual_forgetting_metrics(icl_matrix)
    ewc_forg = compute_continual_forgetting_metrics(ewc_matrix)
    inca_forg = compute_continual_forgetting_metrics(inca_matrix)
    hope_forg = compute_continual_forgetting_metrics(hope_matrix)

    if scheduler is not None:
        cpu_stats = {
            "hope_final_task_ci95": scheduler.run_cpu_bootstrap_ci(hope_matrix[-1]),
            "hope_vs_icl_final_tasks": scheduler.run_cpu_paired_test(hope_matrix[-1], icl_matrix[-1]),
            "hope_vs_ewc_final_tasks": scheduler.run_cpu_paired_test(hope_matrix[-1], ewc_matrix[-1]),
        }
    else:
        cpu_stats = {
            "hope_final_task_ci95": bootstrap_ci_95(hope_matrix[-1]),
            "hope_vs_icl_final_tasks": paired_significance_test(hope_matrix[-1], icl_matrix[-1]),
            "hope_vs_ewc_final_tasks": paired_significance_test(hope_matrix[-1], ewc_matrix[-1]),
        }

    print(
        f"  [GPU Real DBpedia-14 CL] Final 14-class Acc -> ICL={icl_curve[-1]}% (Forg={icl_forg['avg_forgetting_pct']}%) | "
        f"EWC={ewc_curve[-1]}% (Forg={ewc_forg['avg_forgetting_pct']}%) | "
        f"InCA={inca_curve[-1]}% (Forg={inca_forg['avg_forgetting_pct']}%) | "
        f"HOPE={hope_curve[-1]}% (Forg={hope_forg['avg_forgetting_pct']}%)",
        flush=True,
    )
    return {
        "data_origin": "measured_run",
        "preset": preset.name,
        "dataset": REAL_DATASETS_REGISTRY["dbpedia_14"],
        "num_classes": n_classes,
        "num_sequential_tasks": n_tasks,
        "train_examples": len(data["train"]),
        "test_examples": len(data["test"]),
        "methods": {
            "ICL":  {"task_acc_curve": icl_curve,  "task_acc_matrix": icl_matrix,  "final_acc_pct": icl_curve[-1],  "forgetting_metrics": icl_forg},
            "EWC":  {"task_acc_curve": ewc_curve,  "task_acc_matrix": ewc_matrix,  "final_acc_pct": ewc_curve[-1],  "forgetting_metrics": ewc_forg},
            "InCA": {"task_acc_curve": inca_curve, "task_acc_matrix": inca_matrix, "final_acc_pct": inca_curve[-1], "forgetting_metrics": inca_forg},
            "HOPE": {"task_acc_curve": hope_curve, "task_acc_matrix": hope_matrix, "final_acc_pct": hope_curve[-1], "forgetting_metrics": hope_forg},
        },
        "cpu_statistical_tests": cpu_stats,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Figure 6",
            "spec": PAPER_FIGURES_SPEC["Figure 6"],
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
