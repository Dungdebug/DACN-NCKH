"""
Expressive Momentum Optimizers as Associative Memories.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 4.4: "More Expressive Designs for Momentum as an Associative Memory"
  * Preconditioned Momentum (Equations 46–47)
  * Delta Momentum (Equations 48–49 & Figure 4 Toy Function Eq. 53)
  * Deep Momentum Gradient Descent (DMGD) & Nonlinear Outputs (Equations 50 & 52, incl. Newton-Schulz)
  * Higher-Order Feature Map Momentum (Equation 51)
"""

from typing import Iterable, Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from nested_learning.optimizers.m3 import newton_schulz_orthogonalize


class DeltaMomentumOptimizer(Optimizer):
    """
    Delta Momentum Optimizer (Section 4.4, Equations 48–49).

    Minimizes the L2-regression internal associative memory objective for momentum:
        min_m  || m * grad L(W_i; x_i)^T - P_i ||_2^2

    Update rule (Equations 48–49):
        m_{i+1} = m_i (alpha_{i+1} I - g_tilde_i^T g_tilde_i) - eta_t P_i g_i
        W_{i+1} = W_i + m_{i+1}

    Supports optional diagonal/RMS preconditioning P_i (Equation 47 & 49):
        - `preconditioner='identity'`: P_i = I (standard Delta Momentum)
        - `preconditioner='rms'`: P_i = (sqrt(v_i) + eps)^{-1} (adaptive diagonal preconditioning)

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
        preconditioner: str = "identity",  # "identity" | "rms"
        precond_beta: float = 0.99,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Invalid alpha (retention factor): {alpha}")
        if preconditioner not in ("identity", "rms"):
            raise ValueError(f"Unknown preconditioner: {preconditioner}")

        defaults = dict(
            lr=lr,
            alpha=alpha,
            normalize_grad_key=normalize_grad_key,
            preconditioner=preconditioner,
            precond_beta=precond_beta,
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
            precond_mode = group["preconditioner"]
            precond_beta = group["precond_beta"]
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
                    state["step"] = 0
                    if precond_mode == "rms":
                        state["sq_avg"] = torch.zeros_like(p)

                state["step"] += 1
                m = state["momentum_buffer"]

                # Optional preconditioner P_i (Equation 47 & 49)
                if precond_mode == "rms":
                    sq = state["sq_avg"]
                    sq.mul_(precond_beta).addcmul_(g, g, value=1.0 - precond_beta)
                    bias_corr = 1.0 - precond_beta ** state["step"]
                    p_g = g / (torch.sqrt(sq / bias_corr) + eps)
                else:
                    p_g = g

                # Key normalization via Sherman-Morrison factor 1 / sqrt(1 + ||g||_F^2)
                # ensures 0 <= g_tilde^T g_tilde < I while recovering raw g^T g for small gradients.
                if normalize_key:
                    g_norm_sq = torch.sum(g * g)
                    g_key = g / torch.sqrt(1.0 + g_norm_sq + eps)
                else:
                    g_key = g

                if p.ndim == 2 and p.shape[1] <= 2048:
                    # Exact matrix Delta rule: m_{i+1} = m_i (alpha I - g_key^T g_key) - lr * P_i g
                    gtg = g_key.transpose(0, 1) @ g_key  # (d_in, d_in)
                    m_decayed = alpha * m - (m @ gtg)
                    m.copy_(m_decayed - lr * p_g)
                elif p.ndim == 1 and p.numel() <= 512:
                    # Treat 1D vector w in R^d as 1 x d row vector: m_{i+1} = m_i (alpha I - g_key g_key^T) - lr * P_i g
                    gtg = torch.outer(g_key, g_key)  # (d, d)
                    m_decayed = alpha * m - (m @ gtg)
                    m.copy_(m_decayed - lr * p_g)
                else:
                    # Scalable element-wise / coordinate Delta decay for high-dimensional tensors
                    decay_factor = alpha - (g_key * g_key)
                    m.mul_(decay_factor).add_(p_g, alpha=-lr)

                # Equation (48): W_{i+1} = W_i + m_{i+1}
                p.add_(m)

        return loss


class FeatureMapMomentumOptimizer(Optimizer):
    """
    Memory with Higher-Order Feature Maps Optimizer (Section 4.4, Equation 51, page 19):
        W_{i+1} = W_i + m_{i+1}
        m_{i+1} = alpha_{i+1} m_i - eta_t P_i phi(grad L(W_i; x_i))

    Supports polynomial / nonlinear feature maps phi(.) on gradients:
    - 'poly2': phi(g) = g + c * g * |g| (sign-preserving 2nd-order polynomial map)
    - 'poly3': phi(g) = g + c * g^3 / (1 + g^2) (bounded cubic higher-order map)
    - 'elu_plus': phi(g) = sign(g) * (elu(|g|) + 1) (Katharopoulos-style positive feature expansion)
    - 'tanh': phi(g) = tanh(g)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        alpha: float = 0.9,
        feature_map: str = "poly3",  # "poly2" | "poly3" | "elu_plus" | "tanh"
        feature_scale: float = 0.25,
        preconditioner: str = "identity",  # "identity" | "rms"
        precond_beta: float = 0.99,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        if feature_map not in ("poly2", "poly3", "elu_plus", "tanh"):
            raise ValueError(f"Unknown feature_map: {feature_map}")
        defaults = dict(
            lr=lr,
            alpha=alpha,
            feature_map=feature_map,
            feature_scale=feature_scale,
            preconditioner=preconditioner,
            precond_beta=precond_beta,
            weight_decay=weight_decay,
            eps=eps,
        )
        super().__init__(params, defaults)

    @staticmethod
    def apply_feature_map(g: torch.Tensor, mode: str, scale: float) -> torch.Tensor:
        if mode == "poly2":
            return g + scale * g * torch.abs(g)
        if mode == "poly3":
            return g + scale * (g * g * g) / (1.0 + g * g)
        if mode == "elu_plus":
            return torch.sign(g) * (F.elu(torch.abs(g)) + 1.0)
        return torch.tanh(g)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            alpha = group["alpha"]
            fmap = group["feature_map"]
            fscale = group["feature_scale"]
            precond_mode = group["preconditioner"]
            precond_beta = group["precond_beta"]
            wd = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    g = g.add(p, alpha=wd)

                phi_g = self.apply_feature_map(g, fmap, fscale)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    state["step"] = 0
                    if precond_mode == "rms":
                        state["sq_avg"] = torch.zeros_like(p)

                state["step"] += 1
                m = state["momentum_buffer"]

                if precond_mode == "rms":
                    sq = state["sq_avg"]
                    sq.mul_(precond_beta).addcmul_(phi_g, phi_g, value=1.0 - precond_beta)
                    bias_corr = 1.0 - precond_beta ** state["step"]
                    p_phi_g = phi_g / (torch.sqrt(sq / bias_corr) + eps)
                else:
                    p_phi_g = phi_g

                # Equation (51): m_{i+1} = alpha m_i - eta_t P_i phi(g_i); W_{i+1} = W_i + m_{i+1}
                m.mul_(alpha).add_(p_phi_g, alpha=-lr)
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

    Supports output nonlinearity sigma(.) in {'identity', 'tanh', 'newton_schulz'}
    (Paper p. 19 under Eq. 52 explicitly highlights sigma(.) = NewtonSchulz(.)).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        inner_lr: float = 1e-2,
        alpha: float = 0.99,
        chunk_dim: int = 64,
        hidden_dim: int = 32,
        output_nonlinearity: str = "identity",  # "identity" | "tanh" | "newton_schulz"
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            inner_lr=inner_lr,
            alpha=alpha,
            chunk_dim=chunk_dim,
            hidden_dim=hidden_dim,
            output_nonlinearity=output_nonlinearity,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    def _apply_sigma(self, z: torch.Tensor, mode: str, ns_steps: int = 5) -> torch.Tensor:
        if mode == "tanh":
            return torch.tanh(z)
        if mode == "newton_schulz" and z.ndim >= 2:
            o = newton_schulz_orthogonalize(z, steps=ns_steps, variant="quintic")
            return o * (z.norm() / (o.norm() + 1e-8))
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
            ns_steps = group["ns_steps"]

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
                    update_mat = m_out.reshape(-1)[:numel].view_as(p)
                    update_mat = self._apply_sigma(update_mat, nonlin, ns_steps=ns_steps)
                    p.add_(update_mat, alpha=lr)

        return loss
