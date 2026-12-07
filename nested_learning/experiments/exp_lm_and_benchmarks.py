"""
Paper Experiments on Language Modeling, Common-Sense Reasoning, Short In-Context Recall & MAD Synthetic Benchmark.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Section 9.3, Table 2 (page 37): Language Modeling & Common-Sense Reasoning
   (WikiText, LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, SIQA, BoolQ)
   comparing Transformer++, Linear/RetNet, DeltaNet, Titans, and HOPE.
2. Section 9.4, Table 3 (page 38): Short In-Context Recall Tasks
   (SWDE, NQ, DROP, FDA, SQuAD, TQA) comparing Transformers, DeltaNet, Titans, and HOPE.
3. Section 9.4, Table 4 (page 38): Complete 5-task MAD Synthetic Benchmark (Poli et al. 2024):
   Compression, In-Context Recall (ICR), Fuzzy ICR, Selective Copying, and Memorization.
"""

from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import math
import time
import torch
import torch.nn.functional as F

from nested_learning.configs import ReproductionPreset
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.training_tracker import TrainingProgressTracker
from nested_learning.paper_reference_data import (
    PAPER_TABLE_2_LM_REASONING,
    PAPER_TABLE_3_SHORT_ICR,
    PAPER_TABLE_4_MAD,
)


# =============================================================================
# Dedicated Checkpointed HOPE Language Model Training (Supports Resume)
# =============================================================================
def train_hope_lm_with_checkpoint(
    preset: ReproductionPreset,
    total_steps: int = 120,
    batch_size: int = 8,
    seq_len: int = 64,
    lr: float = 1.5e-3,
    save_every: int = 30,
    resume: bool = True,
    tracker: Optional[TrainingProgressTracker] = None,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Trains the preset's `HOPELanguageModel` (e.g., 5.4M-param HOPE in `small_gpu`) on a structured
    multi-timescale sequence modeling benchmark with full PyTorch checkpoint saving & resume:
      - `checkpoints/<preset>/hope_lm_latest.pt` (saved every `save_every` steps & at end)
      - `checkpoints/<preset>/hope_lm_best.pt`   (best validation perplexity)
    Updates `TrainingProgressTracker` & `AI_HANDOFF_REPORT.md` automatically at every checkpoint!
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    scfg = preset.scratch_hope

    ckpt_dir = Path("checkpoints") / preset.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "hope_lm_latest.pt"
    best_ckpt = ckpt_dir / "hope_lm_best.pt"

    torch.manual_seed(seed)
    model = HOPELanguageModel(
        vocab_size=scfg.vocab_size,
        d_model=scfg.d_model,
        n_layers=scfg.n_layers,
        n_heads=scfg.n_heads,
        d_ff=scfg.d_ff,
        d_mem=scfg.d_mem,
        architecture="hope",
        cms_num_levels=scfg.cms_num_levels,
        cms_lowest_freq_chunk=scfg.cms_lowest_freq_chunk,
        cms_base_lr=scfg.cms_base_lr,
        cms_variant=scfg.cms_variant,
        mem_chunk_size=scfg.mem_chunk_size,
        proj_chunk_size=scfg.proj_chunk_size,
        conv_kernel_size=scfg.conv_kernel_size,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    start_step = 0
    best_val_ppl = float("inf")
    history: List[Dict[str, Any]] = []

    if resume and latest_ckpt.exists():
        payload = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        if payload.get("config") == preset.to_dict()["scratch_hope"]:
            model.load_state_dict(payload["model_state_dict"])
            opt.load_state_dict(payload["optimizer_state_dict"])
            start_step = int(payload.get("step", 0))
            best_val_ppl = float(payload.get("best_val_ppl", float("inf")))
            history = list(payload.get("history", []))

    # Deterministic structured multi-scale corpus (local bigram + periodic associative recall + motif)
    v_eff = min(scfg.vocab_size, 256)
    g_corpus = torch.Generator(device=dev).manual_seed(seed + 1337)
    transition = torch.randint(4, v_eff, (v_eff,), device=dev, generator=g_corpus)

    def sample_batch(bsz: int, length: int, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        seq = torch.zeros((bsz, length), dtype=torch.long, device=dev)
        # First 16 tokens: sequence-specific motif; remaining tokens mix transition grammar + motif recall
        motif = torch.randint(4, v_eff, (bsz, 16), device=dev, generator=gen)
        seq[:, :16] = motif
        for t in range(16, length):
            if t % 8 < 4:
                seq[:, t] = motif[:, t % 16]
            else:
                seq[:, t] = transition[seq[:, t - 1]]
        return seq

    g_val = torch.Generator(device=dev).manual_seed(seed + 9001)
    val_batch = sample_batch(16, seq_len, gen=g_val)

    def evaluate() -> Tuple[float, float]:
        model.eval()
        with torch.no_grad():
            _, v_loss, _ = model(val_batch[:, :-1], targets=val_batch[:, 1:])
            vl = float(v_loss.item())
            return vl, math.exp(min(vl, 15.0))

    init_val_loss, init_val_ppl = evaluate()
    t0 = time.perf_counter()

    for step in range(start_step + 1, total_steps + 1):
        model.train()
        batch = sample_batch(batch_size, seq_len)
        opt.zero_grad()
        _, loss, _ = model(batch[:, :-1], targets=batch[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % save_every == 0 or step == total_steps:
            model.sync_cms_initial_states()
            val_loss, val_ppl = evaluate()
            rec = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 3),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            history.append(rec)
            ckpt_payload = {
                "preset": preset.name,
                "config": preset.to_dict()["scratch_hope"],
                "step": step,
                "total_steps": total_steps,
                "best_val_ppl": min(best_val_ppl, val_ppl),
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "history": history,
            }
            torch.save(ckpt_payload, latest_ckpt)
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                ckpt_payload["best_val_ppl"] = best_val_ppl
                torch.save(ckpt_payload, best_ckpt)

            if tracker is not None:
                tracker.register_checkpoint(
                    name="hope_lm_latest",
                    path=str(latest_ckpt),
                    step=step,
                    total_steps=total_steps,
                    metrics={"val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 3), "best_val_ppl": round(best_val_ppl, 3)},
                    config={"d_model": scfg.d_model, "n_layers": scfg.n_layers, "params": model.count_parameters()["total"]},
                )
                if best_ckpt.exists():
                    tracker.register_checkpoint(
                        name="hope_lm_best",
                        path=str(best_ckpt),
                        step=step,
                        total_steps=total_steps,
                        metrics={"best_val_ppl": round(best_val_ppl, 3)},
                        config={"d_model": scfg.d_model, "n_layers": scfg.n_layers, "params": model.count_parameters()["total"]},
                    )

    final_val_loss, final_val_ppl = evaluate()
    return {
        "preset": preset.name,
        "params": model.count_parameters(),
        "resumed_from_step": start_step,
        "final_step": max(start_step, total_steps),
        "init_val_ppl": round(init_val_ppl, 3),
        "final_val_loss": round(final_val_loss, 4),
        "final_val_ppl": round(final_val_ppl, 3),
        "best_val_ppl": round(min(best_val_ppl, final_val_ppl), 3),
        "latest_checkpoint": str(latest_ckpt).replace("\\", "/"),
        "best_checkpoint": str(best_ckpt).replace("\\", "/"),
        "history": history,
    }


# =============================================================================
# Section 9.3 — Table 2: Language Modeling & Common-Sense Reasoning
# =============================================================================
def run_table2_lm_and_reasoning(
    train_steps: int = 50,
    batch_size: int = 16,
    seq_len: int = 64,
    vocab_size: int = 128,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.3, Table 2 (page 37):
    Evaluates Language Modeling (next-token perplexity) and Common-Sense Reasoning
    (multiple-choice log-likelihood accuracy over relational rules) across Transformer++,
    Linear/RetNet, DeltaNet, Titans, and HOPE, paired with verbatim Table 2 paper results
    for 760M/30B and 1.3B/100B scales.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Structured compositional corpus with latent causal rules (mimicking LM + reasoning transitions)
    torch.manual_seed(seed)
    rule_table = torch.randint(4, vocab_size, (vocab_size, vocab_size), device=dev)

    def sample_lm_batch(bsz: int, length: int, gen: Optional[torch.Generator] = None) -> torch.Tensor:
        seq = torch.zeros((bsz, length), dtype=torch.long, device=dev)
        seq[:, 0] = torch.randint(4, vocab_size, (bsz,), device=dev, generator=gen)
        seq[:, 1] = torch.randint(4, vocab_size, (bsz,), device=dev, generator=gen)
        for t in range(2, length):
            if t % 4 == 0:
                seq[:, t] = torch.randint(4, vocab_size, (bsz,), device=dev, generator=gen)
            else:
                seq[:, t] = rule_table[seq[:, t - 2], seq[:, t - 1]]
        return seq

    g_eval = torch.Generator(device=dev).manual_seed(seed + 101)
    eval_lm = sample_lm_batch(32, seq_len, gen=g_eval)

    # Multiple-choice reasoning queries: given (a, b), choose true completion rule_table[a, b] vs 3 distractors
    mc_a = torch.randint(4, vocab_size, (64,), device=dev, generator=g_eval)
    mc_b = torch.randint(4, vocab_size, (64,), device=dev, generator=g_eval)
    mc_true = rule_table[mc_a, mc_b]
    mc_distractors = torch.randint(4, vocab_size, (64, 3), device=dev, generator=g_eval)

    archs = ("transformer", "linear", "deltanet", "titans", "hope")
    measured: List[Dict[str, Any]] = []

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
            mem_chunk_size=16,
            proj_chunk_size=16,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        model.train()
        for _ in range(train_steps):
            batch = sample_lm_batch(batch_size, seq_len)
            opt.zero_grad()
            _, loss, _ = model(batch[:, :-1], targets=batch[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        with torch.no_grad():
            _, val_loss, _ = model(eval_lm[:, :-1], targets=eval_lm[:, 1:])
            ppl = math.exp(min(float(val_loss.item()), 15.0))

            # Multiple-choice reasoning accuracy
            prompts = torch.stack([mc_a, mc_b], dim=1)  # (64, 2)
            logits, _, _ = model(prompts)
            last_logp = F.log_softmax(logits[:, -1, :], dim=-1)  # (64, V)
            cands = torch.cat([mc_true.unsqueeze(1), mc_distractors], dim=1)  # (64, 4), index 0 is true
            cand_scores = torch.gather(last_logp, 1, cands)
            mc_acc = float((cand_scores.argmax(dim=-1) == 0).float().mean().item() * 100.0)

        measured.append({
            "model": arch,
            "lm_perplexity": round(ppl, 3),
            "reasoning_mc_acc_pct": round(mc_acc, 2),
            "params": model.count_parameters()["total"],
        })

    return {
        "measured_local": measured,
        "paper_table_2_reference": PAPER_TABLE_2_LM_REASONING,
    }


# =============================================================================
# Section 9.4 — Table 3: Short In-Context Recall Tasks (SWDE, NQ, DROP, FDA, SQuAD, TQA)
# =============================================================================
SHORT_ICR_TASKS = ("SWDE", "NQ", "DROP", "FDA", "SQUAD", "TQA")


def _sample_short_icr_batch(
    task: str,
    batch_size: int,
    vocab_size: int,
    device: str,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates short in-context extraction tasks mirroring SWDE (attribute extraction),
    NQ/SQuAD/TQA (entity-span QA), FDA (field lookup), and DROP (counting/discrete offset).
    """
    seq_len = 36
    seq = torch.randint(4, 20, (batch_size, seq_len), device=device, generator=generator)
    targets = torch.zeros(batch_size, dtype=torch.long, device=device)
    n_fields = 5 if task in ("SWDE", "FDA") else 4

    for b in range(batch_size):
        fields = torch.randperm(20, device=device, generator=generator)[:n_fields] + 20
        vals = torch.randperm(20, device=device, generator=generator)[:n_fields] + 40
        for i in range(n_fields):
            p = 2 + i * 5
            seq[b, p : p + 3] = torch.tensor([1, int(fields[i]), int(vals[i])], device=device)
        q_i = int(torch.randint(0, n_fields, (1,), device=device, generator=generator).item())
        seq[b, -2] = 2
        seq[b, -1] = int(fields[q_i])
        if task == "DROP":
            # Discrete arithmetic/offset over retrieved value (mirrors DROP discrete reasoning)
            targets[b] = 40 + ((int(vals[q_i]) - 40 + 1) % 20)
        else:
            targets[b] = int(vals[q_i])
    return seq, targets


def run_table3_short_in_context_recall(
    train_steps: int = 45,
    batch_size: int = 16,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.4, Table 3 (page 38):
    Evaluates Transformer, DeltaNet, Titans, and HOPE on short in-context recall tasks
    mirroring SWDE, NQ, DROP, FDA, SQuAD, and TQA, paired with verbatim Paper Table 3 results.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 64
    archs = ("transformer", "deltanet", "titans", "hope")
    rows: List[Dict[str, Any]] = []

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

        model.train()
        for step in range(train_steps):
            task = SHORT_ICR_TASKS[step % len(SHORT_ICR_TASKS)]
            inp, tgt = _sample_short_icr_batch(task, batch_size, vocab_size, dev)
            opt.zero_grad()
            logits, _, _ = model(inp)
            loss = F.cross_entropy(logits[:, -1, :], tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        g_eval = torch.Generator(device=dev).manual_seed(seed + 303)
        row: Dict[str, Any] = {"model": arch}
        with torch.no_grad():
            for task in SHORT_ICR_TASKS:
                inp, tgt = _sample_short_icr_batch(task, 32, vocab_size, dev, generator=g_eval)
                logits, _, _ = model(inp)
                acc = float((logits[:, -1, :].argmax(dim=-1) == tgt).float().mean().item() * 100.0)
                row[task] = round(acc, 2)
        rows.append(row)

    return {
        "measured_local": rows,
        "paper_table_3_reference": PAPER_TABLE_3_SHORT_ICR,
    }


# =============================================================================
# Section 9.4 — Table 4: MAD Synthetic Benchmark (Poli et al. 2024) — ALL 5 Tasks
# =============================================================================
MAD_TASKS = ("Compression", "ICR", "Fuzzy_ICR", "Selective_Copying", "Memorization")


def _sample_mad_batch(
    task: str,
    batch_size: int,
    vocab_size: int,
    device: str,
    fixed_mem_map: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Implements all 5 synthetic tasks of the MAD benchmark (Poli et al. 2024; Paper Section 9.4 Table 4):
      1. Compression: Compress a token stream into a compact summary token (parity/hash bucket)
      2. ICR (In-Context Recall): Exact key->value associative recall in context
      3. Fuzzy ICR: Multi-token / noisy-key associative recall (key spans 2 tokens with variation)
      4. Selective Copying: Copy only marked signal tokens while ignoring noise tokens
      5. Memorization: Retrieve persistent static dataset facts (fixed_mem_map) not shown in context
    Returns (input_ids, target_ids) where ignored positions have target = -100.
    """
    L = 32
    inp = torch.randint(4, 20, (batch_size, L), device=device, generator=generator)
    tgt = torch.full((batch_size, L), -100, dtype=torch.long, device=device)

    if task == "Compression":
        # Compress 8 payload tokens into 4 compressed pair-sum tokens after SEP=1
        payload = torch.randint(4, 24, (batch_size, 8), device=device, generator=generator)
        comp = 24 + ((payload[:, 0::2] + payload[:, 1::2]) % 20)  # (B, 4)
        inp[:, :8] = payload
        inp[:, 8] = 1
        inp[:, 9:13] = comp
        tgt[:, 8:12] = comp
    elif task == "ICR":
        # 6 key-value pairs followed by exact query of one key
        for b in range(batch_size):
            ks = torch.randperm(20, device=device, generator=generator)[:6] + 20
            vs = torch.randperm(20, device=device, generator=generator)[:6] + 40
            for i in range(6):
                inp[b, 2 * i] = ks[i]
                inp[b, 2 * i + 1] = vs[i]
            qi = int(torch.randint(0, 6, (1,), device=device, generator=generator).item())
            inp[b, -2] = ks[qi]
            tgt[b, -2] = vs[qi]
    elif task == "Fuzzy_ICR":
        # Fuzzy key: 2-token key (k_a, k_b) -> value; query uses (k_a, k_b_or_neighbor)
        for b in range(batch_size):
            ks = torch.randperm(16, device=device, generator=generator)[:4] + 20
            vs = torch.randperm(16, device=device, generator=generator)[:4] + 44
            for i in range(4):
                inp[b, 3 * i] = ks[i]
                inp[b, 3 * i + 1] = 4 + (int(ks[i]) % 4)
                inp[b, 3 * i + 2] = vs[i]
            qi = int(torch.randint(0, 4, (1,), device=device, generator=generator).item())
            inp[b, -3] = ks[qi]
            inp[b, -2] = 4 + (int(ks[qi]) % 4)
            tgt[b, -2] = vs[qi]
    elif task == "Selective_Copying":
        # Copy 4 tokens preceded by marker `1` out of distractor stream into final 4 positions
        for b in range(batch_size):
            sigs = torch.randint(24, 56, (4,), device=device, generator=generator)
            positions = [2, 8, 14, 20]
            for pos, sv in zip(positions, sigs):
                inp[b, pos] = 1
                inp[b, pos + 1] = sv
            inp[b, 26] = 2  # copy trigger
            inp[b, 27:31] = sigs
            tgt[b, 26:30] = sigs
    else:  # Memorization (static persistent fact table)
        keys = torch.randint(20, 40, (batch_size,), device=device, generator=generator)
        vals = fixed_mem_map[keys]
        inp[:, -2] = 3
        inp[:, -1] = keys
        tgt[:, -1] = vals

    return inp, tgt


def run_table4_mad_synthetic(
    train_steps_per_task: int = 40,
    batch_size: int = 16,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.4, Table 4 (page 38):
    Runs ALL 5 synthetic tasks of the MAD benchmark (Compression, ICR, Fuzzy ICR,
    Selective Copying, Memorization) for Transformer, DeltaNet, Titans, and HOPE,
    paired with verbatim Paper Table 4 numbers.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size = 64
    torch.manual_seed(seed)
    fixed_mem_map = torch.randint(40, 60, (vocab_size,), device=dev)

    archs = ("transformer", "deltanet", "titans", "hope")
    rows: List[Dict[str, Any]] = []

    for arch in archs:
        row: Dict[str, Any] = {"model": arch}
        for task in MAD_TASKS:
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

            model.train()
            for _ in range(train_steps_per_task):
                inp, tgt = _sample_mad_batch(task, batch_size, vocab_size, dev, fixed_mem_map)
                opt.zero_grad()
                logits, loss, _ = model(inp, targets=tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.sync_cms_initial_states()
            model.eval()
            g_eval = torch.Generator(device=dev).manual_seed(seed + 404)
            with torch.no_grad():
                inp_e, tgt_e = _sample_mad_batch(task, 32, vocab_size, dev, fixed_mem_map, generator=g_eval)
                logits_e, _, _ = model(inp_e)
                valid = tgt_e != -100
                acc = float((logits_e.argmax(dim=-1)[valid] == tgt_e[valid]).float().mean().item() * 100.0)
            row[task] = round(acc, 2)
        rows.append(row)

    return {
        "measured_local": rows,
        "paper_table_4_reference": PAPER_TABLE_4_MAD,
    }
