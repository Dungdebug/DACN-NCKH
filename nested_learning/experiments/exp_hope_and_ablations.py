"""
Paper Experiments on HOPE Architecture: State-Tracking (Table 5) & Ablation Study (Table 6).
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Section 9.5 & Table 5 (page 38): Formal Language Recognition (Parity state-tracking task)
   comparing parallel Transformer++ vs. HOPE.
2. Section 9.6 & Table 6 (page 39): Complete 8-configuration Ablation Study on HOPE:
   - Full HOPE
   - w/o DGD
   - w/o Momentum
   - w/o weight decay
   - w/o CMS
   - w/o inner-projection k
   - w/o inner-projection v
   - w/o inner-projection q
"""

from typing import Dict, Any, List, Optional
import math
import torch
import torch.nn.functional as F

from nested_learning.hope.model import HOPELanguageModel


def run_table5_parity_state_tracking(
    seq_len: int = 12,
    train_steps: int = 150,
    batch_size: int = 32,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.5, Table 5 (page 38):
    Non-star-free regular language `Parity`: at every position t, predict `sum_{i=1}^t b_i mod 2`
    for binary input stream b_i in {0, 1} (encoded as tokens {1, 2}, target parity in {3, 4}).
    Uses token-level state update (`mem_chunk_size=1`) for HOPE to track parity transitions,
    evaluating length generalization / unseen random bitstreams.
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
            inp_tokens = bits + 1                           # {1, 2}
            parity = torch.cumsum(bits, dim=1) % 2          # {0, 1}
            tgt_tokens = parity + 3                         # {3, 4}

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
            # Final-step and sequence-wide parity accuracy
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
    Evaluates all 8 ablation variants of HOPE on associative in-context recall + sequence modeling.
    """
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def sample_associative_batch(bsz: int, length: int, rng_seed: Optional[int] = None) -> torch.Tensor:
        if rng_seed is not None:
            g = torch.Generator(device=dev).manual_seed(rng_seed)
        else:
            g = None
        # Generate repeated key->value pairs in-context so associative recall & compression matter
        n_pairs = 6
        keys = torch.randint(4, vocab_size // 2, (bsz, n_pairs), device=dev, generator=g)
        vals = torch.randint(vocab_size // 2, vocab_size, (bsz, n_pairs), device=dev, generator=g)
        pairs = torch.stack([keys, vals], dim=-1).reshape(bsz, 2 * n_pairs)
        # Repeat shuffled pairs across the sequence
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
    for label, overrides in ablation_specs:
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
        for step in range(train_steps):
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
            # Measure recall accuracy specifically on value positions (odd indices in eval_tgt -> even indices in logits)
            val_logits = logits[:, 0::2, :]
            val_targets = eval_tgt[:, 0::2]
            recall_acc = float((val_logits.argmax(dim=-1) == val_targets).float().mean().item() * 100.0)

        rows.append({
            "variant": label,
            "val_loss": round(float(val_loss.item()), 4),
            "perplexity": round(ppl, 3),
            "recall_acc_pct": round(recall_acc, 2),
            "params": model.count_parameters()["total"],
        })

    return rows
