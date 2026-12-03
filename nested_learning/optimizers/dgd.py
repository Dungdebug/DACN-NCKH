"""
Delta Gradient Descent (DGD) Optimizer.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 4.5: "Going Beyond Simple Gradient Descent and Momentum" (Equations 54–57)
- Appendix C: "Delta Gradient Descent with Normalization" (Equations 112–121)
"""

from typing import Iterable, Optional, Callable, Dict, List
import torch
import torch.nn as nn
from torch.optim import Optimizer


def dgd_step_matrix(
    weight: torch.Tensor,
    grad_weight: torch.Tensor,
    layer_input: Optional[torch.Tensor],
    lr: float,
    retention: float = 1.0,
    normalize_input: bool = False,
    input_decay_scale: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Executes one exact step of Delta Gradient Descent (DGD) on a 2D weight matrix W in R^{d_out x d_in}.

    From Equation (56):
        W_{t+1} = argmin_W  1/2 ||W x_t - u_t||_2^2 + 1/(2 eta_t) ||W - W_t||_F^2,
        where u_t = -grad_{y_t} L(W_t; x_t).

    Via Sherman-Morrison Lemma (Equation 57 & Appendix C Equations 117–121):
        eta'_t = eta_t / (1 + eta_t * ||x_t||_2^2)
        W_{t+1} = W_t (alpha_t I - eta'_t x_t x_t^T) - eta'_t grad_{W_t} L(W_t; x_t)

    When x_t is unit-normalized (||x_t||_2 = 1), eta'_t = eta_t / (1 + eta_t), recovering Eq. (57) verbatim.

    Args:
        weight: Parameter matrix W_t of shape (d_out, d_in).
        grad_weight: Gradient dL/dW_t of shape (d_out, d_in).
        layer_input: Input tensor x_t of shape (..., d_in). If None, degrades to standard GD with retention.
        lr: Step size eta_t > 0.
        retention: Forget/retention gate alpha_t in (0, 1] (default 1.0 as in Eq. 57; <1.0 in Eq. 88).
        normalize_input: If True, L2-normalizes each x_t vector to unit norm before forming x_t x_t^T.
        eps: Numerical stability epsilon.

    Returns:
        Updated weight matrix W_{t+1} of shape (d_out, d_in).
    """
    if layer_input is None or weight.ndim != 2:
        eta_eff = lr / (1.0 + lr)
        return retention * weight - eta_eff * grad_weight

    d_out, d_in = weight.shape
    x = layer_input.detach().reshape(-1, d_in).to(dtype=weight.dtype, device=weight.device)
    if x.shape[0] == 0:
        eta_eff = lr / (1.0 + lr)
        return retention * weight - eta_eff * grad_weight

    if normalize_input:
        x = x / (x.norm(p=2, dim=-1, keepdim=True) + eps)

    # Mean squared L2 norm lambda^2 = E[||x_t||_2^2]
    lambda_sq = (x * x).sum(dim=-1).mean().item()
    eta_prime = lr / (1.0 + lr * lambda_sq)

    # Empirical input outer-product E[x_t x_t^T] in R^{d_in x d_in}
    n_tokens = x.shape[0]
    xxt = (x.transpose(0, 1) @ x) / float(n_tokens)  # (d_in, d_in)

    # W_{t+1} = W_t (alpha_t I - alpha_in x_t x_t^T) - eta'_t grad_W L(W_t; x_t) (Eq. 57 & App. C Eq. 121)
    updated = retention * weight - (eta_prime * input_decay_scale) * (weight @ xxt) - eta_prime * grad_weight
    return updated


class DeltaGD(Optimizer):
    """
    PyTorch Optimizer implementing Delta Gradient Descent (DGD) from Section 4.5 (Eq. 57).

    To capture per-layer inputs x_t automatically during forward passes of nn.Linear modules,
    call `optimizer.register_model(model)` after creating the optimizer.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        retention: float = 1.0,
        normalize_input: bool = True,
        input_decay_scale: float = 0.05,
        eps: float = 1e-8,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 < retention <= 1.0):
            raise ValueError(f"Retention alpha_t must be in (0, 1], got {retention}")

        defaults = dict(
            lr=lr,
            retention=retention,
            normalize_input=normalize_input,
            input_decay_scale=input_decay_scale,
            eps=eps,
        )
        super().__init__(params, defaults)
        self._input_cache: Dict[torch.nn.Parameter, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def register_model(self, model: nn.Module) -> None:
        """Registers forward pre-hooks on nn.Linear modules to capture x_t for Eq. (57)."""
        self.remove_hooks()
        for module in model.modules():
            if isinstance(module, nn.Linear) and module.weight.requires_grad:
                weight_param = module.weight

                def _make_hook(p: nn.Parameter):
                    def _hook(_mod: nn.Module, inputs: tuple):
                        if inputs and isinstance(inputs[0], torch.Tensor):
                            self._input_cache[p] = inputs[0].detach()
                    return _hook

                handle = module.register_forward_pre_hook(_make_hook(weight_param))
                self._hooks.append(handle)

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._input_cache.clear()

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            retention = group["retention"]
            normalize_input = group["normalize_input"]
            input_decay_scale = group["input_decay_scale"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                x_t = self._input_cache.get(p, None)

                if p.ndim == 2 and x_t is not None:
                    new_p = dgd_step_matrix(
                        weight=p,
                        grad_weight=grad,
                        layer_input=x_t,
                        lr=lr,
                        retention=retention,
                        normalize_input=normalize_input,
                        input_decay_scale=input_decay_scale,
                        eps=eps,
                    )
                    p.copy_(new_p)
                else:
                    # 1D biases / LayerNorms or unhooked tensors
                    eta_prime = lr / (1.0 + lr)
                    p.mul_(retention).add_(grad, alpha=-eta_prime)

        self._input_cache.clear()
        return loss
