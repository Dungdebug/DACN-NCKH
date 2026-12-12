"""
Paper Experiments on Long-Context Understanding & Context-Usage Scaling.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Section 9.2, Table 1 (page 35): Complete 6-task RULER Needle-in-a-Haystack Suite:
   - Single-needle: S-NIAH-1 (pass-key), S-NIAH-2 (number), S-NIAH-3 (UUID)
   - Multi-needle: MK-NIAH-1 (multi-key), MQ-NIAH (multi-query), MV-NIAH (multi-value)
   comparing Transformer, Hope-Attention, DeltaNet, Titans, and HOPE across context lengths.
2. Section 9.2, Figure 9 (pages 35–37): BABILong Multi-Hop Fact Reasoning Benchmark
   across growing distraction context lengths (fine-tuned HOPE vs Titans vs Transformer).
3. Section 9.6, Figure 10 (page 39): Effect of Context Usage on Model Perplexity
   verifying decreasing perplexity as available context grows.
"""

from typing import Dict, Any, List, Optional, Tuple
import math
import torch
import torch.nn.functional as F

from nested_learning.hope.model import HOPELanguageModel
from nested_learning.metrics import bootstrap_ci_95, paired_significance_test
from nested_learning.paper_reference_data import PAPER_TABLE_1_NIAH, PAPER_FIGURES_SPEC


# =============================================================================
# Section 9.2 — Table 1: Complete 6-Task Needle-in-a-Haystack (RULER) Suite
# =============================================================================
NIAH_TASKS = (
    "S-NIAH-1",  # pass-key retrieval (single needle, distinct token key -> value)
    "S-NIAH-2",  # number in haystack (single numerical sequence needle)
    "S-NIAH-3",  # uuid in haystack (multi-token composite key -> value needle)
    "MK-NIAH-1", # multi-key line retrieval (multiple key->value distractors, query 1)
    "MQ-NIAH",   # multi-query retrieval (multiple queries at sequence end)
    "MV-NIAH",   # multi-value retrieval (same key updated with multiple values)
)


def _sample_niah_batch(
    task: str,
    batch_size: int,
    ctx_len: int,
    vocab_size: int,
    device: str,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates token-level RULER NIAH sequences with haystack noise + embedded needle(s) + query mask.
    Token layout:
      0..3      : special markers (PAD=0, NEEDLE_SEP=1, QUERY_MARK=2, MULTI_SEP=3)
      4..19     : distractor haystack filler vocabulary
      20..41    : needle keys
      42..63    : needle values
    Returns:
      seq: (B, ctx_len) token IDs
      tgt: (B, ctx_len) next-token targets (with -100 ignored outside query answer positions for eval)
      query_positions: (B, num_answers) indices where answers are predicted
    """
    assert vocab_size >= 64
    seq = torch.randint(4, 20, (batch_size, ctx_len), device=device, generator=generator)
    mask = torch.full((batch_size, ctx_len), -100, dtype=torch.long, device=device)

    for b in range(batch_size):
        if task in ("S-NIAH-1", "S-NIAH-2"):
            key_tok = int(torch.randint(20, 42, (1,), device=device, generator=generator).item())
            val_tok = int(torch.randint(42, 64, (1,), device=device, generator=generator).item())
            pos = int(torch.randint(2, max(3, ctx_len - 8), (1,), device=device, generator=generator).item())
            seq[b, pos] = 1
            seq[b, pos + 1] = key_tok
            seq[b, pos + 2] = val_tok
            # Query at end of haystack
            seq[b, -3] = 2
            seq[b, -2] = key_tok
            seq[b, -1] = val_tok
            mask[b, -2] = val_tok  # predicting -1 from -2
        elif task == "S-NIAH-3":
            # Composite 2-token UUID key -> 2-token value
            k1 = int(torch.randint(20, 42, (1,), device=device, generator=generator).item())
            k2 = int(torch.randint(20, 42, (1,), device=device, generator=generator).item())
            v1 = int(torch.randint(42, 64, (1,), device=device, generator=generator).item())
            v2 = int(torch.randint(42, 64, (1,), device=device, generator=generator).item())
            pos = int(torch.randint(2, max(3, ctx_len - 12), (1,), device=device, generator=generator).item())
            seq[b, pos : pos + 5] = torch.tensor([1, k1, k2, v1, v2], device=device)
            seq[b, -5:] = torch.tensor([2, k1, k2, v1, v2], device=device)
            mask[b, -3] = v1
            mask[b, -2] = v2
        elif task == "MK-NIAH-1":
            # 4 distinct keys scattered across haystack; query 1 randomly
            keys = torch.randperm(22, device=device, generator=generator)[:4] + 20
            vals = torch.randperm(22, device=device, generator=generator)[:4] + 42
            step = max(4, (ctx_len - 8) // 4)
            for i in range(4):
                p = min(ctx_len - 7, 1 + i * step)
                seq[b, p : p + 3] = torch.tensor([1, int(keys[i]), int(vals[i])], device=device)
            q_i = int(torch.randint(0, 4, (1,), device=device, generator=generator).item())
            seq[b, -3:] = torch.tensor([2, int(keys[q_i]), int(vals[q_i])], device=device)
            mask[b, -2] = int(vals[q_i])
        elif task == "MQ-NIAH":
            # 3 keys scattered, query 2 of them sequentially at the end
            keys = torch.randperm(22, device=device, generator=generator)[:3] + 20
            vals = torch.randperm(22, device=device, generator=generator)[:3] + 42
            step = max(4, (ctx_len - 10) // 3)
            for i in range(3):
                p = min(ctx_len - 9, 1 + i * step)
                seq[b, p : p + 3] = torch.tensor([1, int(keys[i]), int(vals[i])], device=device)
            seq[b, -6:] = torch.tensor([2, int(keys[0]), int(vals[0]), 2, int(keys[2]), int(vals[2])], device=device)
            mask[b, -5] = int(vals[0])
            mask[b, -2] = int(vals[2])
        else:  # MV-NIAH (multi-value for same key)
            key_tok = int(torch.randint(20, 42, (1,), device=device, generator=generator).item())
            vals = torch.randperm(22, device=device, generator=generator)[:2] + 42
            p1 = max(2, ctx_len // 4)
            p2 = max(p1 + 4, ctx_len // 2)
            seq[b, p1 : p1 + 3] = torch.tensor([1, key_tok, int(vals[0])], device=device)
            seq[b, p2 : p2 + 3] = torch.tensor([1, key_tok, int(vals[1])], device=device)
            seq[b, -4:] = torch.tensor([2, key_tok, int(vals[0]), int(vals[1])], device=device)
            mask[b, -3] = int(vals[0])
            mask[b, -2] = int(vals[1])

    return seq[:, :-1], mask[:, :-1], seq[:, 1:]


def run_table1_niah_suite(
    context_lengths: Tuple[int, ...] = (32, 48, 64),
    train_steps: int = 40,
    batch_size: int = 16,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.2, Table 1 (page 35):
    Trains and evaluates Transformer, Hope-Attention, DeltaNet, Titans, and HOPE on ALL 6 RULER
    Needle-In-A-Haystack tasks (S-NIAH-1/2/3, MK-NIAH-1, MQ-NIAH, MV-NIAH) across 3 context lengths.
    Returns both measured local accuracies and verbatim paper Table 1 numbers (4K/8K/16K).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 64
    archs = ("transformer", "hope_attention", "deltanet", "titans", "hope")

    results: Dict[str, Dict[str, Dict[str, float]]] = {t: {} for t in NIAH_TASKS}

    for arch in archs:
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            architecture=arch,
            cms_num_levels=3,
            cms_lowest_freq_chunk=32,
            mem_chunk_size=8,
            proj_chunk_size=16,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        # Multi-task training across all 6 NIAH setups on shortest/medium contexts
        model.train()
        for step in range(train_steps):
            task = NIAH_TASKS[step % len(NIAH_TASKS)]
            c_len = context_lengths[step % min(2, len(context_lengths))]
            inp, eval_mask, full_tgt = _sample_niah_batch(task, batch_size, c_len, vocab_size, dev)
            # Combine LM loss + emphasized answer loss
            opt.zero_grad()
            logits, lm_loss, _ = model(inp, targets=full_tgt)
            ans_loss = F.cross_entropy(logits.reshape(-1, vocab_size), eval_mask.reshape(-1), ignore_index=-100)
            loss = 0.2 * lm_loss + ans_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        g_eval = torch.Generator(device=dev).manual_seed(seed + 777)

        for task in NIAH_TASKS:
            results[task][arch] = {}
            for c_len in context_lengths:
                inp, eval_mask, _ = _sample_niah_batch(task, 32, c_len, vocab_size, dev, generator=g_eval)
                with torch.no_grad():
                    logits, _, _ = model(inp)
                    preds = logits.argmax(dim=-1)
                    valid = eval_mask != -100
                    acc = float((preds[valid] == eval_mask[valid]).float().mean().item() * 100.0)
                results[task][arch][f"L={c_len}"] = round(acc, 2)

    return {
        "data_origin": "measured_run",
        "preset": "local_synthetic_ruler",
        "measured_niah": results,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Table 1",
            "table": PAPER_TABLE_1_NIAH,
        },
        "paper_table_1_reference": PAPER_TABLE_1_NIAH,
    }


# =============================================================================
# Section 9.2 — Figure 9: BABILong Multi-Hop Fact Reasoning Benchmark
# =============================================================================
def _sample_babilong_batch(
    batch_size: int,
    ctx_len: int,
    vocab_size: int,
    device: str,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    2-hop supporting-fact chain embedded in long distractor haystack (mirrors BABILong QA2):
      Fact 1 (early): [FACT=1, Entity, Object]
      Fact 2 (mid):   [MOVE=2, Object, Room]
      Query (end):    [QUERY=3, Entity] -> predict Room
    """
    seq = torch.randint(4, 20, (batch_size, ctx_len), device=device, generator=generator)
    ans = torch.zeros(batch_size, dtype=torch.long, device=device)
    for b in range(batch_size):
        ent = int(torch.randint(20, 32, (1,), device=device, generator=generator).item())
        obj = int(torch.randint(32, 46, (1,), device=device, generator=generator).item())
        room = int(torch.randint(46, 62, (1,), device=device, generator=generator).item())
        p1 = int(torch.randint(1, max(2, ctx_len // 3), (1,), device=device, generator=generator).item())
        p2 = int(torch.randint(p1 + 4, max(p1 + 5, (2 * ctx_len) // 3), (1,), device=device, generator=generator).item())
        seq[b, p1 : p1 + 3] = torch.tensor([1, ent, obj], device=device)
        seq[b, p2 : p2 + 3] = torch.tensor([2, obj, room], device=device)
        seq[b, -2] = 3
        seq[b, -1] = ent
        ans[b] = room
    return seq, ans


def run_figure9_babilong_benchmark(
    context_lengths: Tuple[int, ...] = (32, 64, 128),
    train_steps: int = 50,
    batch_size: int = 16,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.2, Figure 9 (pages 35–37):
    Evaluates multi-hop fact reasoning across growing distractor lengths for Transformer,
    Titans, and HOPE (comparing zero-shot vs fine-tuned as highlighted in Figure 9).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 64
    results: Dict[str, Any] = {}

    for arch in ("transformer", "titans", "hope"):
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            architecture=arch,
            cms_num_levels=3,
            cms_lowest_freq_chunk=32,
            mem_chunk_size=8,
            proj_chunk_size=16,
        ).to(dev)

        # Evaluate zero-shot (before fine-tuning)
        model.eval()
        zero_shot = {}
        g_eval = torch.Generator(device=dev).manual_seed(seed + 505)
        with torch.no_grad():
            for c_len in context_lengths:
                inp, ans = _sample_babilong_batch(32, c_len, vocab_size, dev, generator=g_eval)
                logits, _, _ = model(inp)
                acc = float((logits[:, -1, :].argmax(dim=-1) == ans).float().mean().item() * 100.0)
                zero_shot[f"L={c_len}"] = round(acc, 2)

        # Fine-tune on shortest context length, then evaluate length generalization across all lengths
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        model.train()
        for _ in range(train_steps):
            inp, ans = _sample_babilong_batch(batch_size, context_lengths[0], vocab_size, dev)
            opt.zero_grad()
            logits, _, _ = model(inp)
            loss = F.cross_entropy(logits[:, -1, :], ans)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        finetuned = {}
        g_eval2 = torch.Generator(device=dev).manual_seed(seed + 505)
        with torch.no_grad():
            for c_len in context_lengths:
                inp, ans = _sample_babilong_batch(32, c_len, vocab_size, dev, generator=g_eval2)
                logits, _, _ = model(inp)
                acc = float((logits[:, -1, :].argmax(dim=-1) == ans).float().mean().item() * 100.0)
                finetuned[f"L={c_len}"] = round(acc, 2)

        results[arch] = {
            "zero_shot_acc_pct": zero_shot,
            "finetuned_acc_pct": finetuned,
        }

    return {
        "paper_reference": PAPER_FIGURES_SPEC["Figure 9"],
        "models": results,
    }


# =============================================================================
# Section 9.6 — Figure 10: Effect of Context Usage on Model Perplexity
# =============================================================================
def run_figure10_context_usage_perplexity(
    context_lengths: Tuple[int, ...] = (32, 64, 128, 256),
    train_steps: int = 35,
    device: Optional[str] = None,
    seed: int = 42,
    preset_name: str = "small_gpu",
) -> Dict[str, Any]:
    """
    Section 9.6, Figure 10 (page 39):
    Evaluates the effect of context usage on model perplexity with fast-weight length-extrapolation
    stability diagnostics and CPU 95% bootstrap confidence intervals.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 64

    def make_structured_doc(bsz: int, total_len: int, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        # Document has sequence-specific grammar/motif repeated with minor variation -> longer context lowers PPL
        motif_len = 16
        motifs = torch.randint(4, vocab_size, (bsz, motif_len), device=dev, generator=gen)
        reps = (total_len // motif_len) + 1
        seq = motifs.repeat(1, reps)[:, :total_len].clone()
        # Inject 10% stochastic variation so task is non-trivial
        noise_mask = torch.rand(bsz, total_len, device=dev, generator=gen) < 0.10
        noise_toks = torch.randint(4, vocab_size, (bsz, total_len), device=dev, generator=gen)
        seq[noise_mask] = noise_toks[noise_mask]
        return seq

    curves: Dict[str, Dict[str, float]] = {}
    stability_report: Dict[str, Dict[str, Any]] = {}
    per_seq_long_losses: Dict[str, List[float]] = {}
    max_len = max(context_lengths)
    g_eval = torch.Generator(device=dev).manual_seed(seed + 888)
    eval_docs = make_structured_doc(16, max_len + 1, gen=g_eval)

    for arch in ("transformer", "titans", "hope"):
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            architecture=arch,
            cms_num_levels=3,
            cms_lowest_freq_chunk=32,
            mem_chunk_size=16,
            proj_chunk_size=16,
            elastic_anchor=(arch in ("titans", "hope")),
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        model.train()
        for _ in range(train_steps):
            batch = make_structured_doc(16, 96)
            opt.zero_grad()
            _, loss, _ = model(batch[:, :-1], targets=batch[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        arch_curve: Dict[str, float] = {}
        arch_ci: Dict[str, Dict[str, Any]] = {}
        ppl_seq: List[float] = []
        with torch.no_grad():
            for c_len in context_lengths:
                sub = eval_docs[:, : c_len + 1]
                logits, _, _ = model(sub[:, :-1])
                # Compute per-sequence tail cross-entropy (final 16 tokens) for bootstrap CI on CPU
                tail_logits = logits[:, -16:, :].reshape(-1, vocab_size)
                tail_tgts = sub[:, -16:].reshape(-1)
                per_tok = F.cross_entropy(tail_logits, tail_tgts, reduction="none").view(sub.shape[0], 16)
                per_seq_nll = per_tok.mean(dim=1).detach().cpu().tolist()
                mean_loss = sum(per_seq_nll) / max(1, len(per_seq_nll))
                ppl = round(math.exp(min(float(mean_loss), 15.0)), 3)
                arch_curve[f"ctx={c_len}"] = ppl
                arch_ci[f"ctx={c_len}"] = bootstrap_ci_95([math.exp(min(v, 15.0)) for v in per_seq_nll])
                ppl_seq.append(ppl)
                if c_len == max_len:
                    per_seq_long_losses[arch] = per_seq_nll

        min_ppl = min(ppl_seq) if ppl_seq else 1.0
        max_ppl = max(ppl_seq) if ppl_seq else 1.0
        ratio = round(max_ppl / max(1e-6, min_ppl), 3)
        stability_report[arch] = {
            "is_stable": bool(math.isfinite(max_ppl) and ratio < 5.0),
            "max_to_min_ppl_ratio": ratio,
            "ppl_delta_short_to_long": round(ppl_seq[-1] - ppl_seq[0], 3) if len(ppl_seq) >= 2 else 0.0,
            "bootstrap_ci95_by_context": arch_ci,
        }
        curves[arch] = arch_curve
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    paired_long = {}
    if "hope" in per_seq_long_losses and "transformer" in per_seq_long_losses:
        paired_long["hope_vs_transformer_nll_at_max_ctx"] = paired_significance_test(
            per_seq_long_losses["hope"], per_seq_long_losses["transformer"]
        )

    return {
        "data_origin": "measured_run",
        "preset": preset_name,
        "perplexity_by_context_length": curves,
        "stability_diagnostics": stability_report,
        "cpu_paired_tests": paired_long,
        "paper_reference_only": {
            "data_origin": "paper_reference_verbatim",
            "source": "arXiv:2512.24695v1 Figure 10",
            "spec": PAPER_FIGURES_SPEC["Figure 10"],
        },
        "paper_reference": PAPER_FIGURES_SPEC["Figure 10"],
    }
