"""
Expressive Momentum Optimizers as Associative Memories.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 4.4: "More Expressive Designs for Momentum as an Associative Memory"
  * Delta Momentum (Equations 48–49 & Figure 4 Toy Function Eq. 53)
  * Deep Momentum Gradient Descent (DMGD) & Nonlinear Outputs (Equations 50–52)
"""

from typing import Iterable, Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


class DeltaMomentumOptimizer(Optimizer):
    """
    Delta Momentum Optimizer (Section 4.4, Equations 48–49).

    Minimizes the L2-regression internal associative memory objective for momentum:
        min_m  || m * grad L(W_i; x_i)^T - P_i ||_2^2

    Update rule (Equations 48–49):
        m_{i+1} = m_i (alpha_{i+1} I - g_tilde_i^T g_tilde_i) - eta_t P_i g_i
        W_{i+1} = W_i + m_{i+1}

    Provides gradient-dependent adaptive momentum decay that prevents stale momentum
    oscillation under rapidly varying curvature (illustrated in Figure 4, Eq. 53) and
    mitigates subspace interference across orthogonal continual tasks (Section 4.3).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        alpha: float = 0.9,
        normalize_grad_key: bool = True,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Invalid alpha (retention factor): {alpha}")

        defaults = dict(
            lr=lr,
            alpha=alpha,
            normalize_grad_key=normalize_grad_key,
            weight_decay=weight_decay,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            alpha = group["alpha"]
            normalize_key = group["normalize_grad_key"]
            wd = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad
                if wd != 0.0:
                    g = g.add(p, alpha=wd)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                m = state["momentum_buffer"]

                # Key normalization via Sherman-Morrison factor 1 / sqrt(1 + ||g||_F^2)
                # ensures 0 <= g_tilde^T g_tilde < I while recovering raw g^T g for small gradients.
                if normalize_key:
                    g_norm_sq = torch.sum(g * g)
                    g_key = g / torch.sqrt(1.0 + g_norm_sq + eps)
                else:
                    g_key = g

                if p.ndim == 2 and p.shape[1] <= 2048:
                    # Exact matrix Delta rule: m_{i+1} = m_i (alpha I - g_key^T g_key) - lr * g
                    gtg = g_key.transpose(0, 1) @ g_key  # (d_in, d_in)
                    m_decayed = alpha * m - (m @ gtg)
                    m.copy_(m_decayed - lr * g)
                elif p.ndim == 1 and p.numel() <= 512:
                    # Treat 1D vector w in R^d as 1 x d row vector: m_{i+1} = m_i (alpha I - g_key g_key^T) - lr * g
                    gtg = torch.outer(g_key, g_key)  # (d, d)
                    m_decayed = alpha * m - (m @ gtg)
                    m.copy_(m_decayed - lr * g)
                else:
                    # Scalable element-wise / coordinate Delta decay for high-dimensional tensors
                    decay_factor = alpha - (g_key * g_key)
                    m.mul_(decay_factor).add_(g, alpha=-lr)

                # Equation (48): W_{i+1} = W_i + m_{i+1}
                p.add_(m)

        return loss


class _MomentumMLP(nn.Module):
    """2-layer residual MLP compressing gradients into momentum updates (Section 4.4, Eq. 50)."""

    def __init__(self, dim: int, hidden_dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return -u + self.fc2(F.silu(self.fc1(u)))


class DeepMomentumGD(Optimizer):
    """
    Deep Momentum Gradient Descent (DMGD) (Section 4.4, Equations 50 & 52).

    Replaces linear matrix-valued momentum with a neural MLP associative memory m_i(.)
    that compresses past gradients via an internal objective L^(2):
        m_{i+1} = alpha_{i+1} m_i - eta_inner * grad L^(2)(m_i; u_i)
        W_{i+1} = W_i + lr * sigma(m_{i+1}(u_i))
    where u_i = grad L(W_i; x_i).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        inner_lr: float = 1e-2,
        alpha: float = 0.99,
        chunk_dim: int = 64,
        hidden_dim: int = 32,
        output_nonlinearity: str = "identity",  # "identity" | "tanh"
    ):
        defaults = dict(
            lr=lr,
            inner_lr=inner_lr,
            alpha=alpha,
            chunk_dim=chunk_dim,
            hidden_dim=hidden_dim,
            output_nonlinearity=output_nonlinearity,
        )
        super().__init__(params, defaults)

    def _apply_sigma(self, z: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "tanh":
            return torch.tanh(z)
        return z

    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            inner_lr = group["inner_lr"]
            alpha = group["alpha"]
            chunk_dim = group["chunk_dim"]
            hidden_dim = group["hidden_dim"]
            nonlin = group["output_nonlinearity"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                u_raw = p.grad.detach().reshape(-1)
                numel = u_raw.numel()
                d = min(chunk_dim, numel)

                # Pad to multiple of d so the MLP processes uniform chunks of gradient coordinates
                rem = numel % d
                pad_len = (d - rem) if rem != 0 else 0
                if pad_len > 0:
                    u_padded = F.pad(u_raw, (0, pad_len))
                else:
                    u_padded = u_raw
                u_chunks = u_padded.view(-1, d)  # (N_chunks, d)

                state = self.state[p]
                if "mlp_memory" not in state:
                    state["mlp_memory"] = _MomentumMLP(dim=d, hidden_dim=hidden_dim).to(
                        device=p.device, dtype=p.dtype
                    )

                mlp_mem: _MomentumMLP = state["mlp_memory"]

                # Inner-level optimization step on L^(2)(m_i; u_i): L2 regression toward -u_i
                with torch.enable_grad():
                    u_in = u_chunks.detach()
                    pred = mlp_mem(u_in)
                    # Internal L2 associative objective mapping gradient key u_i -> -u_i
                    inner_loss = 0.5 * F.mse_loss(pred, -u_in)
                    grads = torch.autograd.grad(inner_loss, list(mlp_mem.parameters()))

                with torch.no_grad():
                    for mp, mg in zip(mlp_mem.parameters(), grads):
                        mp.mul_(alpha).add_(mg, alpha=-inner_lr)

                    # Evaluate updated momentum memory m_{i+1}(u_i) (Eq. 50 & 52)
                    m_out = mlp_mem(u_chunks)
                    m_out = self._apply_sigma(m_out, nonlin)
                    update_vec = m_out.reshape(-1)[:numel].view_as(p)
                    p.add_(update_vec, alpha=lr)

        return loss
