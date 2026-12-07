"""
Multi-scale Momentum Muon (M3) Optimizer & Newton-Schulz Preconditioning.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 4.2: "Preconditioning and Approximation of Hessian" (Equations 42–44)
- Section 7.2: "Continuum Memory System In Optimizers — Multi-scale Momentum Muon (M3)"
  (Algorithm 1 & Equation 75, page 29)
"""

from typing import Iterable, Optional, Callable
import torch
from torch.optim import Optimizer


def newton_schulz_orthogonalize(
    G: torch.Tensor,
    steps: int = 5,
    variant: str = "quintic",  # "quintic" (Muon Jordan et al. 2024) | "cubic_eq44" (Paper Eq. 44)
    zeta: float = 0.25,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Newton-Schulz orthogonalization operator mapping momentum/gradient matrices to an orthogonal space.

    Supports:
    - 'quintic': Standard 5th-order Newton-Schulz iteration from Muon (Jordan et al. 2024).
    - 'cubic_eq44': Exact 3-degree polynomial gradient descent step derived in Paper Equation (44):
          O_{i+1} = O_i - zeta * (O_i - G_0 + 2 O_i (O_i^T O_i - I))
      minimizing L_tilde(O; G) = ||O^T O - I||_F^2 + 1/2 ||O - G||_F^2 (Equation 43).
    """
    if G.ndim < 2:
        return G / (G.norm() + eps)

    orig_shape = G.shape
    orig_dtype = G.dtype
    X = G.reshape(G.shape[0], -1).float()

    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.transpose(0, 1)
        transposed = True

    # Normalize Frobenius norm to ensure singular values lie in (0, 1] for convergence
    X = X / (X.norm() + eps)

    if variant == "cubic_eq44":
        G0 = X.clone()
        eye = torch.eye(X.shape[0], device=X.device, dtype=X.dtype)
        for _ in range(steps):
            # Note X has shape (rows <= cols), so X X^T is (rows, rows)
            xxt = X @ X.transpose(0, 1)
            X = X - zeta * (X - G0 + 2.0 * (xxt - eye) @ X)
    else:
        a, b, c = (3.4445, -4.7750, 2.0315)
        for _ in range(steps):
            A = X @ X.transpose(0, 1)
            B = b * A + c * (A @ A)
            X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)

    return X.reshape(orig_shape).to(orig_dtype)


class M3Optimizer(Optimizer):
    """
    Multi-scale Momentum Muon (M3) Optimizer (Section 7.2, Algorithm 1, page 29).

    Combines Adam's second-moment preconditioning, Muon's Newton-Schulz orthogonalization,
    and a two-level Continuum Memory System (fast momentum M^(1) updated every step,
    slow momentum M^(2) updated every `frequency` steps using chunk-accumulated gradients).

    Algorithm 1 faithful steps:
        1. Initialize M_0^(1) = 0, M_0^(2) = 0, V_0 = 0
        2. Every `frequency` steps (when step_t % frequency == 0):
               M_t^(2) = decay_3 * M_{t-1}^(2) + beta3 * sum_{i=(k-1)f+1}^{kf} g_i
               O_t^(2) = NewtonSchulz_T(M_t^(2))
        3. At every step t:
               M_t^(1) = decay_1 * M_{t-1}^(1) + beta1 * g_t
               V_t     = decay_2 * V_{t-1}     + beta2 * g_t^2
               O_t^(1) = NewtonSchulz_T(M_t^(1))
               Theta_t = Theta_{t-1} - lr * (O_t^(1) + alpha * O_t^(2)) / (sqrt(V_t) + eps)

    Args:
        params: Model parameters to optimize.
        lr: Learning rate eta > 0.
        betas: Tuple (beta1, beta2, beta3) in (0, 1).
        alpha: Aggregation weight >= 0 for slow orthogonalized momentum O^(2) (Alg. 1 Line 10).
        frequency: Slow-memory chunk length f >= 1 (hat{C} in Eq. 75).
        ns_steps: Number of Newton-Schulz iterations T (default 5).
        ns_variant: 'quintic' or 'cubic_eq44'.
        ema_mode: If True (default, practical stable scaling), uses EMA retention (1 - beta_i) on
                  M^(1), M^(2), V with bias correction on V_t. If False, uses literal unnormalized
                  running sums M_t = M_{t-1} + beta * g_t as written in Appendix B Eq. (102) / Alg. 1.
        weight_decay: Decoupled weight decay factor.
        eps: Numerical epsilon > 0.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple = (0.1, 0.01, 0.1),
        alpha: float = 0.5,
        frequency: int = 16,
        ns_steps: int = 5,
        ns_variant: str = "quintic",
        ema_mode: bool = True,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        if frequency < 1:
            raise ValueError(f"frequency f must be >= 1, got {frequency}")
        b1, b2, b3 = betas
        if not (0.0 < b1 < 1.0 and 0.0 < b2 < 1.0 and 0.0 < b3 < 1.0):
            raise ValueError(f"Momentum factors beta1, beta2, beta3 must be in (0, 1), got {betas}")
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")

        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            frequency=frequency,
            ns_steps=ns_steps,
            ns_variant=ns_variant,
            ema_mode=ema_mode,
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
            beta1, beta2, beta3 = group["betas"]
            alpha = group["alpha"]
            freq = group["frequency"]
            ns_steps = group["ns_steps"]
            ns_variant = group["ns_variant"]
            ema_mode = group["ema_mode"]
            wd = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["m1"] = torch.zeros_like(p)
                    state["m2"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["grad_chunk_sum"] = torch.zeros_like(p)
                    state["o2_cached"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                m1 = state["m1"]
                m2 = state["m2"]
                v = state["v"]
                grad_chunk_sum = state["grad_chunk_sum"]
                o2_cached = state["o2_cached"]

                # Accumulate gradient for slow memory M^(2) over chunk of length `freq`
                grad_chunk_sum.add_(g)

                # Slow memory update at chunk boundary t % freq == 0 (Algorithm 1 Lines 3–4 & Eq. 75)
                if t % freq == 0:
                    if ema_mode:
                        m2.mul_(1.0 - beta3).add_(grad_chunk_sum / float(freq), alpha=beta3)
                    else:
                        m2.add_(grad_chunk_sum, alpha=beta3)

                    if p.ndim >= 2:
                        o2_unit = newton_schulz_orthogonalize(
                            m2, steps=ns_steps, variant=ns_variant
                        )
                        # Preserve gradient momentum scale ||m2||_F so dividing by sqrt(V_t) is unit-consistent
                        o2_new = o2_unit * (m2.norm() / (o2_unit.norm() + eps))
                    else:
                        o2_new = m2.clone()
                    o2_cached.copy_(o2_new)
                    grad_chunk_sum.zero_()

                # Fast first momentum M^(1) & second momentum V_t (Algorithm 1 Lines 7–8)
                if ema_mode:
                    m1.mul_(1.0 - beta1).add_(g, alpha=beta1)
                    v.mul_(1.0 - beta2).addcmul_(g, g, value=beta2)
                    b1_corr = 1.0 - (1.0 - beta1) ** t
                    b2_corr = 1.0 - (1.0 - beta2) ** t
                    v_hat = v / b2_corr
                else:
                    m1.add_(g, alpha=beta1)
                    v.addcmul_(g, g, value=beta2)
                    b1_corr = 1.0
                    v_hat = v

                # Orthogonalize fast momentum M^(1) (Algorithm 1 Line 9)
                if p.ndim >= 2:
                    o1_unit = newton_schulz_orthogonalize(
                        m1, steps=ns_steps, variant=ns_variant
                    )
                    o1 = o1_unit * ((m1.norm() / b1_corr) / (o1_unit.norm() + eps))
                    combined = o1 + alpha * o2_cached
                else:
                    combined = (m1 / b1_corr) + alpha * o2_cached

                # Parameter update (Algorithm 1 Line 10 & Appendix B Eq. 102/105):
                # Theta_t <- Theta_{t-1} - lr * (O^(1) + alpha O^(2)) / (sqrt(V_t + lambda I) + eps)
                # Isotropic variance floor prevents orthogonalized entries from blowing up on near-zero grad coordinates.
                if p.ndim >= 2:
                    v_damped = v_hat + 0.05 * v_hat.mean()
                else:
                    v_damped = v_hat
                denom = torch.sqrt(v_damped) + eps
                p.addcdiv_(combined, denom, value=-lr)

        return loss


class MuonOptimizer(Optimizer):
    """
    Exact Muon Optimizer (Jordan et al. 2024; Paper Section 4.2, Equation 42, page 17):
        m_{t+1} = alpha * m_t - lr * grad L(W_t; x_{t+1})
        W_{t+1} = W_t + NewtonSchulz_T(m_{t+1})

    Used as a primary baseline alongside AdamW in Section 9.7 (Figure 11 & Figure 12).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        ns_steps: int = 5,
        ns_variant: str = "quintic",
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            ns_steps=ns_steps,
            ns_variant=ns_variant,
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
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
            ns_variant = group["ns_variant"]
            wd = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                m = state["momentum_buffer"]
                m.mul_(beta).add_(g)

                if p.ndim >= 2:
                    o_unit = newton_schulz_orthogonalize(m, steps=ns_steps, variant=ns_variant)
                    # RMS-matched scaling following Muon practice: sqrt(max(1, rows/cols))
                    scale = max(1.0, p.shape[0] / float(max(1, p.numel() // p.shape[0]))) ** 0.5
                    p.add_(o_unit, alpha=-lr * scale)
                else:
                    p.add_(m / (m.norm() + eps), alpha=-lr)

        return loss


class AdaMuonOptimizer(M3Optimizer):
    """
    AdaMuon Optimizer (Si et al. 2025; benchmarked in Paper Section 9.7, Figure 12, page 40).
    Combines single-scale Newton-Schulz orthogonalized momentum with Adam's second-moment
    adaptive denominator sqrt(V_t) + eps (equivalent to M3 with slow-memory weight alpha = 0).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple = (0.1, 0.01),
        ns_steps: int = 5,
        ns_variant: str = "quintic",
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        super().__init__(
            params=params,
            lr=lr,
            betas=(betas[0], betas[1], 0.1),
            alpha=0.0,
            frequency=1,
            ns_steps=ns_steps,
            ns_variant=ns_variant,
            ema_mode=True,
            weight_decay=weight_decay,
            eps=eps,
        )
