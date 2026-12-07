"""
Baseline Sequence Mixers & Continual Learning Methods referenced in Nested Learning (arXiv:2512.24695v1).

Sequence Mixers (Section 5, Tables 1, 2, 3, 4, 5 & Figure 7):
1. `LinearAttentionMixer` (Section 5, Eq. 64–65 — Hebbian / RetNet-style linear recurrence)
2. `DeltaNetMixer` (Section 5, Eq. 66–67 — Delta-rule linear associative memory)
3. `LSTMSequenceMixer` (Section 9.5, Table 5 — Non-linear recurrent baseline)
4. `DuoAttentionMixer` (Section 9.1, Figure 7 — Streaming sink + local window heads + retrieval heads)

Continual Learning Baselines (Section 9.1, Figure 6):
5. `EWCRegularizer` (Elastic Weight Consolidation, Kirkpatrick et al. 2017)
6. `InCAExternalLearner` (In-Context Continual Learning with External Prototype Learner, Momeni et al. 2025)
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.hope.blocks import _apply_rotary_emb


class LinearAttentionMixer(nn.Module):
    """
    Linear Attention / RetNet-style Hebbian Associative Memory (Section 5, Equations 64–65):
        M_t = alpha * M_{t-1} + v_t k_t^T
        y_t = M_t q_t
    """

    def __init__(self, d_model: int, n_heads: int = 4, decay: float = 0.98):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.decay = decay

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        q = F.elu(self.q_proj(x).view(B, T, H, hd)) + 1.0
        k = F.elu(self.k_proj(x).view(B, T, H, hd)) + 1.0
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.v_proj(x).view(B, T, H, hd)

        if state is None:
            M = torch.zeros(B, H, hd, hd, device=x.device, dtype=x.dtype)
        else:
            M = state

        outs = []
        for t in range(T):
            kt = k[:, t]  # (B, H, hd)
            vt = v[:, t]
            qt = q[:, t]
            # Eq. (64)-(65): M_t = alpha * M_{t-1} + v_t k_t^T
            M = self.decay * M + torch.einsum("bhi,bhj->bhij", vt, kt)
            yt = torch.einsum("bhij,bhj->bhi", M, qt)
            outs.append(yt)

        out = torch.stack(outs, dim=1).reshape(B, T, D)
        new_state = M.detach() if persist_state else None
        return self.o_proj(out), new_state


class DeltaNetMixer(nn.Module):
    """
    DeltaNet Associative Memory (Schlag et al. 2021; Paper Section 5, Equations 66–67):
        M_t = M_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
        y_t = M_t q_t
    """

    def __init__(self, d_model: int, n_heads: int = 4, max_beta: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_beta = max_beta

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        H, hd = self.n_heads, self.head_dim

        q = F.normalize(self.q_proj(x).view(B, T, H, hd), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x).view(B, T, H, hd), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(x).view(B, T, H, hd)
        beta = self.max_beta * torch.sigmoid(self.beta_proj(x))  # (B, T, H)

        if state is None:
            M = torch.zeros(B, H, hd, hd, device=x.device, dtype=x.dtype)
        else:
            M = state

        outs = []
        for t in range(T):
            kt = k[:, t]  # (B, H, hd)
            vt = v[:, t]
            qt = q[:, t]
            bt = beta[:, t].unsqueeze(-1)  # (B, H, 1)

            # Delta update (Eq. 67): M_t = M_{t-1} - beta_t (M_{t-1} k_t - v_t) k_t^T
            pred_v = torch.einsum("bhij,bhj->bhi", M, kt)
            err = (vt - pred_v) * bt
            M = M + torch.einsum("bhi,bhj->bhij", err, kt)
            yt = torch.einsum("bhij,bhj->bhi", M, qt)
            outs.append(yt)

        out = torch.stack(outs, dim=1).reshape(B, T, D)
        new_state = M.detach() if persist_state else None
        return self.o_proj(out), new_state


class LSTMSequenceMixer(nn.Module):
    """
    LSTM Non-Linear Recurrent Sequence Mixer (Schmidhuber et al. 1997; Table 5 baseline).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        out, (h, c) = self.lstm(x, state)
        new_state = (h.detach(), c.detach()) if persist_state else None
        return self.out_proj(out), new_state


class DuoAttentionMixer(nn.Module):
    """
    DuoAttention Baseline (Xiao et al. 2025; Paper Section 9.1, Figure 7):
    Splits attention heads into:
    - Retrieval heads (fraction `retrieval_ratio`): full causal attention over entire KV context
    - Streaming heads (remaining heads): attention sink (first `sink_size` tokens) + sliding window (`window_size`)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        retrieval_ratio: float = 0.5,
        sink_size: int = 4,
        window_size: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_retrieval_heads = max(1, int(round(n_heads * retrieval_ratio)))
        self.sink_size = sink_size
        self.window_size = window_size
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        persist_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary_emb(q, start_pos=past_len)
        k = _apply_rotary_emb(k, start_pos=past_len)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_cache = (k.detach(), v.detach()) if persist_cache else None
        total_len = k.shape[2]

        q_idx = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)  # (T, 1)
        k_idx = torch.arange(0, total_len, device=x.device).unsqueeze(0)           # (1, L)
        causal_mask = k_idx <= q_idx

        # Retrieval heads: full causal mask
        nr = self.n_retrieval_heads
        out_ret = F.scaled_dot_product_attention(
            q[:, :nr], k[:, :nr], v[:, :nr],
            attn_mask=causal_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )

        # Streaming heads: sink tokens (< sink_size) OR recent window (>= q_idx - window_size)
        if nr < self.n_heads:
            sink_or_win = (k_idx < self.sink_size) | (k_idx > q_idx - self.window_size)
            stream_mask = causal_mask & sink_or_win
            out_str = F.scaled_dot_product_attention(
                q[:, nr:], k[:, nr:], v[:, nr:],
                attn_mask=stream_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
            attn_out = torch.cat([out_ret, out_str], dim=1)
        else:
            attn_out = out_ret

        out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out), new_cache


class EWCRegularizer:
    """
    Elastic Weight Consolidation (Kirkpatrick et al. 2017; Paper Section 9.1, Figure 6 baseline).
    Computes diagonal Fisher information on completed continual learning tasks and applies quadratic
    consolidation penalty:
        L_EWC(theta) = (lambda_ewc / 2) * sum_i F_i * (theta_i - theta*_i)^2
    """

    def __init__(self, model: nn.Module, lambda_ewc: float = 50.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchor_params: Dict[str, torch.Tensor] = {}

    def consolidate_task(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        loss_fn,
    ) -> None:
        """Estimates empirical diagonal Fisher on a finished task and merges into anchor."""
        self.model.zero_grad()
        logits = self.model(inputs)
        loss = loss_fn(logits, labels)
        loss.backward()

        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not p.requires_grad or p.grad is None:
                    continue
                f_cur = p.grad.detach().pow(2)
                if name in self.fisher:
                    self.fisher[name] = 0.5 * self.fisher[name] + 0.5 * f_cur
                else:
                    self.fisher[name] = f_cur.clone()
                self.anchor_params[name] = p.detach().clone()

    def penalty(self) -> torch.Tensor:
        if not self.fisher:
            p0 = next(self.model.parameters())
            return torch.zeros((), device=p0.device, dtype=p0.dtype)
        reg = None
        for name, p in self.model.named_parameters():
            if name in self.fisher:
                term = (self.fisher[name] * (p - self.anchor_params[name]).pow(2)).sum()
                reg = term if reg is None else reg + term
        return 0.5 * self.lambda_ewc * reg


class InCAExternalLearner:
    """
    In-Context Continual Learning with an External Learner (InCA, Momeni et al. 2025;
    Paper Section 9.1, Figure 6 baseline).
    Maintains an external class-prototype + Gaussian/cosine memory bank outside the backbone
    to select top-k candidate classes for in-context prompting without updating backbone weights.
    """

    def __init__(self, top_k_candidates: int = 5):
        self.top_k = top_k_candidates
        self.class_prototypes: Dict[int, torch.Tensor] = {}
        self.class_counts: Dict[int, int] = {}

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        """Updates running mean prototype for each seen class."""
        embs = F.normalize(embeddings.detach().float(), p=2, dim=-1)
        for vec, lbl_t in zip(embs, labels):
            lbl = int(lbl_t.item())
            if lbl not in self.class_prototypes:
                self.class_prototypes[lbl] = vec.clone()
                self.class_counts[lbl] = 1
            else:
                n = self.class_counts[lbl]
                self.class_prototypes[lbl] = (self.class_prototypes[lbl] * n + vec) / float(n + 1)
                self.class_counts[lbl] = n + 1

    @torch.no_grad()
    def predict(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Predicts class ID via cosine similarity against external prototype bank."""
        if not self.class_prototypes:
            return torch.zeros(embeddings.shape[0], dtype=torch.long, device=embeddings.device)
        class_ids = sorted(self.class_prototypes.keys())
        proto_mat = torch.stack([self.class_prototypes[c] for c in class_ids], dim=0).to(embeddings.device)
        proto_mat = F.normalize(proto_mat, p=2, dim=-1)
        q = F.normalize(embeddings.detach().float(), p=2, dim=-1)
        sims = q @ proto_mat.T  # (N, C)
        best_idx = sims.argmax(dim=-1)
        id_tensor = torch.tensor(class_ids, dtype=torch.long, device=embeddings.device)
        return id_tensor[best_idx]
