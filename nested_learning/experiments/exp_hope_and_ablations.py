"""
Paper Experiments on HOPE Architecture: Formal Language Recognition (Table 5) & Ablation Study (Table 6).
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Section 9.5 & Table 5 (page 38): Complete 6-task Formal Language Recognition Benchmark (Irie et al. 2023):
   - Non-Star-Free Regular: Parity, (aa)*, (abab)*
   - Counter Languages: a^n b^n, a^n b^n c^n, Shuffle-2
   evaluated on Bin0 (in-distribution lengths) and Bin1 (out-of-distribution length generalization)
   across LSTM, Transformer, Linear, DeltaNet, and HOPE.
2. Section 9.6 & Table 6 (page 39): Complete 8-configuration Ablation Study on HOPE:
   - Full HOPE, w/o DGD, w/o Momentum, w/o weight decay, w/o CMS,
     w/o inner-projection k, w/o inner-projection v, w/o inner-projection q.
"""

from typing import Dict, Any, List, Optional, Tuple
import math
import torch
import torch.nn.functional as F

from nested_learning.hope.model import HOPELanguageModel
from nested_learning.paper_reference_data import (
    PAPER_TABLE_5_FORMAL_LANG,
    PAPER_TABLE_6_ABLATIONS,
)


FORMAL_LANGUAGES = ("Parity", "aa_star", "abab_star", "an_bn", "an_bn_cn", "Shuffle_2")


def _sample_formal_language_batch(
    task: str,
    batch_size: int,
    length: int,
    device: str,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates token sequences & per-step state/acceptance labels for all 6 Table 5 formal languages
    (following Irie et al. 2023; Paper Section 9.5 Table 5):
      Tokens: 1='0'/'a', 2='1'/'b', 3='c', 4='d'
      Labels: 5=state/accept_0 (valid/even/balanced), 6=state/accept_1 (invalid/odd/unbalanced)
    """
    inp = torch.ones((batch_size, length), dtype=torch.long, device=device)
    tgt = torch.full((batch_size, length), 5, dtype=torch.long, device=device)

    if task == "Parity":
        # Predict running parity sum_{i<=t} b_i mod 2 at every position
        bits = torch.randint(0, 2, (batch_size, length), device=device, generator=generator)
        inp = bits + 1
        tgt = (torch.cumsum(bits, dim=1) % 2) + 5
    elif task == "aa_star":
        # Non-star-free regular (aa)*: accept (5) iff prefix consists solely of 'a' and count is even
        syms = torch.randint(0, 2, (batch_size, length), device=device, generator=generator)
        # Ensure at least half are pure 'a' strings of varying parity
        syms[: batch_size // 2] = 0
        inp = syms + 1  # 1='a', 2='b'
        has_b = (torch.cumsum(syms, dim=1) > 0)
        pos_odd = (torch.arange(1, length + 1, device=device).unsqueeze(0) % 2 == 1)
        valid = (~has_b) & (~pos_odd)
        tgt = torch.where(valid, torch.tensor(5, device=device), torch.tensor(6, device=device))
    elif task == "abab_star":
        # Non-star-free regular (abab)*: repeating 4-cycle [a, b, a, b] -> state mod 4 == 0 accepted
        pattern = torch.tensor([1, 2, 1, 2], device=device)
        full_pat = pattern.repeat((length // 4) + 1)[:length].unsqueeze(0).expand(batch_size, -1).clone()
        # Corrupt half of batch at a random step
        corrupt_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        corrupt_mask[batch_size // 2 :] = True
        for b in range(batch_size // 2, batch_size):
            c_pos = int(torch.randint(0, length, (1,), device=device, generator=generator).item())
            full_pat[b, c_pos] = 3 - full_pat[b, c_pos]
        inp = full_pat
        expected = pattern.repeat((length // 4) + 1)[:length].unsqueeze(0)
        prefix_match = torch.cumprod((inp == expected).long(), dim=1).bool()
        mod4_ok = (torch.arange(1, length + 1, device=device).unsqueeze(0) % 4 == 0)
        valid = prefix_match & mod4_ok
        tgt = torch.where(valid, torch.tensor(5, device=device), torch.tensor(6, device=device))
    elif task == "an_bn":
        # Counter language a^n b^n: valid prefix/end when #a == #b and no 'a' after 'b'
        for b in range(batch_size):
            n = max(1, length // 2) if (b % 2 == 0) else int(torch.randint(1, max(2, length), (1,), device=device, generator=generator).item())
            n = min(n, length)
            seq = torch.cat([
                torch.ones(n, dtype=torch.long, device=device),
                torch.full((length - n,), 2, dtype=torch.long, device=device),
            ])
            inp[b] = seq
            cnt_a = torch.cumsum((seq == 1).long(), dim=0)
            cnt_b = torch.cumsum((seq == 2).long(), dim=0)
            bal = (cnt_a == cnt_b) & (cnt_a > 0)
            tgt[b] = torch.where(bal, torch.tensor(5, device=device), torch.tensor(6, device=device))
    elif task == "an_bn_cn":
        # Counter language a^n b^n c^n
        for b in range(batch_size):
            n = max(1, length // 3)
            if b % 2 == 1 and n > 1:
                n = n - 1
            rem = max(0, length - 2 * n)
            seq = torch.cat([
                torch.ones(n, dtype=torch.long, device=device),
                torch.full((n,), 2, dtype=torch.long, device=device),
                torch.full((rem,), 3, dtype=torch.long, device=device),
            ])[:length]
            inp[b] = seq
            ca = torch.cumsum((seq == 1).long(), dim=0)
            cb = torch.cumsum((seq == 2).long(), dim=0)
            cc = torch.cumsum((seq == 3).long(), dim=0)
            bal = (ca == cb) & (cb == cc) & (ca > 0)
            tgt[b] = torch.where(bal, torch.tensor(5, device=device), torch.tensor(6, device=device))
    else:  # Shuffle_2 (dyck-2 / balanced counts of two independent bracket pairs {1,2} and {3,4})
        for b in range(batch_size):
            seq = torch.randint(1, 5, (length,), device=device, generator=generator)
            if b % 2 == 0 and length >= 4:
                # Construct balanced shuffle of pairs (1,2) and (3,4)
                half = length // 2
                opens = torch.where(torch.rand(half, device=device, generator=generator) < 0.5, 1, 3)
                closes = opens + 1
                combined = torch.cat([opens, closes])
                perm = torch.randperm(combined.numel(), device=device, generator=generator)
                seq[: combined.numel()] = combined[perm]
            inp[b] = seq
            c1 = torch.cumsum((seq == 1).long(), dim=0) - torch.cumsum((seq == 2).long(), dim=0)
            c2 = torch.cumsum((seq == 3).long(), dim=0) - torch.cumsum((seq == 4).long(), dim=0)
            bal = (c1 == 0) & (c2 == 0)
            tgt[b] = torch.where(bal, torch.tensor(5, device=device), torch.tensor(6, device=device))

    return inp, tgt


def run_table5_formal_language_recognition(
    tasks: Tuple[str, ...] = FORMAL_LANGUAGES,
    bin0_len: int = 12,
    bin1_len: int = 20,
    train_steps: int = 80,
    batch_size: int = 32,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.5, Table 5 (page 38):
    Complete 6-task Formal Language Recognition suite (Parity, (aa)*, (abab)*, a^n b^n, a^n b^n c^n,
    Shuffle-2) evaluating Bin0 (in-distribution length) and Bin1 (length generalization) across
    LSTM, Transformer, Linear, DeltaNet, and HOPE.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    archs = ("lstm", "transformer", "linear", "deltanet", "hope")
    measured: Dict[str, Dict[str, Dict[str, float]]] = {}

    for arch in archs:
        measured[arch] = {}
        for task in tasks:
            torch.manual_seed(seed)
            model = HOPELanguageModel(
                vocab_size=8,
                d_model=48,
                n_layers=2,
                n_heads=4,
                d_ff=96,
                architecture=arch,
                cms_num_levels=2,
                cms_lowest_freq_chunk=16,
                mem_chunk_size=1,
                proj_chunk_size=4,
                conv_kernel_size=4,
            ).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

            model.train()
            for _ in range(train_steps):
                inp, tgt = _sample_formal_language_batch(task, batch_size, bin0_len, dev)
                opt.zero_grad()
                _, loss, _ = model(inp, targets=tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.sync_cms_initial_states()
            model.eval()
            g_eval = torch.Generator(device=dev).manual_seed(seed + 555)
            with torch.no_grad():
                inp0, tgt0 = _sample_formal_language_batch(task, 64, bin0_len, dev, generator=g_eval)
                logits0, _, _ = model(inp0)
                acc_bin0 = float((logits0.argmax(dim=-1) == tgt0).float().mean().item() * 100.0)

                inp1, tgt1 = _sample_formal_language_batch(task, 64, bin1_len, dev, generator=g_eval)
                logits1, _, _ = model(inp1)
                acc_bin1 = float((logits1.argmax(dim=-1) == tgt1).float().mean().item() * 100.0)

            measured[arch][task] = {
                "Bin0": round(acc_bin0, 2),
                "Bin1": round(acc_bin1, 2),
            }

    return {
        "bin0_len": bin0_len,
        "bin1_len": bin1_len,
        "measured_formal_languages": measured,
        "paper_table_5_reference": PAPER_TABLE_5_FORMAL_LANG,
    }


def run_table5_parity_state_tracking(
    seq_len: int = 12,
    train_steps: int = 150,
    batch_size: int = 32,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Backward-compatible focused Parity State-Tracking benchmark (subset of Table 5).
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    results: Dict[str, Any] = {}

    for arch in ("transformer", "hope"):
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=8,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            architecture=arch,
            cms_num_levels=2,
            cms_lowest_freq_chunk=16,
            mem_chunk_size=1,
            proj_chunk_size=4,
            conv_kernel_size=4,
        ).to(dev)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        model.train()

        for _ in range(train_steps):
            bits = torch.randint(0, 2, (batch_size, seq_len), device=dev)
            inp_tokens = bits + 1
            parity = torch.cumsum(bits, dim=1) % 2
            tgt_tokens = parity + 3

            opt.zero_grad()
            _, loss, _ = model(inp_tokens, targets=tgt_tokens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        with torch.no_grad():
            bits_eval = torch.randint(0, 2, (128, seq_len), device=dev)
            inp_eval = bits_eval + 1
            tgt_eval = (torch.cumsum(bits_eval, dim=1) % 2) + 3
            logits, eval_loss, _ = model(inp_eval, targets=tgt_eval)
            preds = logits.argmax(dim=-1)
            seq_acc = float((preds == tgt_eval).float().mean().item() * 100.0)
            last_acc = float((preds[:, -1] == tgt_eval[:, -1]).float().mean().item() * 100.0)

        results[arch] = {
            "eval_loss": round(float(eval_loss.item()), 4),
            "sequence_acc_pct": round(seq_acc, 2),
            "final_state_acc_pct": round(last_acc, 2),
        }

    return results


def run_table6_hope_ablation_study(
    train_steps: int = 45,
    batch_size: int = 16,
    seq_len: int = 48,
    vocab_size: int = 64,
    device: Optional[str] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Section 9.6, Table 6 (page 39):
    Evaluates all 8 ablation variants of HOPE on associative in-context recall + sequence modeling,
    and attaches the verbatim Paper Table 6 LM perplexity and Reasoning accuracy to every row.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def sample_associative_batch(bsz: int, length: int, rng_seed: Optional[int] = None) -> torch.Tensor:
        g = torch.Generator(device=dev).manual_seed(rng_seed) if rng_seed is not None else None
        n_pairs = 6
        keys = torch.randint(4, vocab_size // 2, (bsz, n_pairs), device=dev, generator=g)
        vals = torch.randint(vocab_size // 2, vocab_size, (bsz, n_pairs), device=dev, generator=g)
        pairs = torch.stack([keys, vals], dim=-1).reshape(bsz, 2 * n_pairs)
        repeats = (length // (2 * n_pairs)) + 1
        seq_parts = [pairs]
        for _ in range(repeats - 1):
            perm = torch.randperm(n_pairs, device=dev, generator=g)
            p_shuf = torch.stack([keys[:, perm], vals[:, perm]], dim=-1).reshape(bsz, 2 * n_pairs)
            seq_parts.append(p_shuf)
        return torch.cat(seq_parts, dim=1)[:, :length]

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

    eval_data = sample_associative_batch(64, seq_len, rng_seed=seed + 999)
    eval_inp, eval_tgt = eval_data[:, :-1], eval_data[:, 1:]

    rows: List[Dict[str, Any]] = []
    for idx, (label, overrides) in enumerate(ablation_specs):
        torch.manual_seed(seed)
        kwargs = dict(
            vocab_size=vocab_size,
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            architecture="hope",
            cms_num_levels=3,
            cms_lowest_freq_chunk=32,
            mem_chunk_size=16,
            proj_chunk_size=16,
        )
        kwargs.update(overrides)

        model = HOPELanguageModel(**kwargs).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

        model.train()
        for _ in range(train_steps):
            batch = sample_associative_batch(batch_size, seq_len)
            opt.zero_grad()
            _, loss, _ = model(batch[:, :-1], targets=batch[:, 1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.sync_cms_initial_states()
        model.eval()
        with torch.no_grad():
            logits, val_loss, _ = model(eval_inp, targets=eval_tgt)
            ppl = math.exp(min(float(val_loss.item()), 15.0))
            val_logits = logits[:, 0::2, :]
            val_targets = eval_tgt[:, 0::2]
            recall_acc = float((val_logits.argmax(dim=-1) == val_targets).float().mean().item() * 100.0)

        ref_row = PAPER_TABLE_6_ABLATIONS[idx]
        rows.append({
            "variant": label,
            "val_loss": round(float(val_loss.item()), 4),
            "perplexity": round(ppl, 3),
            "recall_acc_pct": round(recall_acc, 2),
            "params": model.count_parameters()["total"],
            "paper_table6_lm_ppl": ref_row["lm_ppl"],
            "paper_table6_reasoning_acc": ref_row["reasoning_acc"],
        })

    return rows
