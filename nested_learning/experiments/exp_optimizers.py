"""
Paper Experiments on Expressive Optimizers.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Figure 4 & Equation (53) (page 20): Time-varying curvature toy objective psi(r, theta)
   comparing Standard Momentum vs. Delta Momentum from initial point (r_0, theta_0) = (-3.5, 2.0).
2. Section 4.3 & Equation (45) (page 18): Continual Learning with Orthogonal Tasks.
3. Section 9.7 & Figure 11 (pages 39–40): Comparing AdamW, Muon (M3 w/ alpha=0), and M3 Optimizer.
"""

from typing import Dict, Any, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.optimizers import (
    DeltaGD,
    DeltaMomentumOptimizer,
    DeepMomentumGD,
    M3Optimizer,
)


def run_figure4_toy_curvature(
    steps: int = 250,
    lr: float = 0.025,
    k_val: float = 2.0,
    alpha_osc: float = 1.0,
    omega: float = 5.0,
) -> Dict[str, Any]:
    """
    Equation (53), page 20:
        psi(r, theta) = r^2 + k * (r - theta + alpha * sin(omega * r))^2
    Initial point: (r_0, theta_0) = (-3.5, 2.0), global minimum at (0, 0) with psi(0, 0) = 0.
    """
    def psi(params: torch.Tensor) -> torch.Tensor:
        r, th = params[0], params[1]
        return r * r + k_val * (r - th + alpha_osc * torch.sin(omega * r)) ** 2

    # 1. Standard Momentum SGD (high momentum oscillates across high-frequency sinusoidal canyon walls)
    p_std = nn.Parameter(torch.tensor([-3.5, 2.0], dtype=torch.float32))
    opt_std = torch.optim.SGD([p_std], lr=lr, momentum=0.95)
    std_losses: List[float] = []
    std_converged_step = steps

    for s in range(1, steps + 1):
        opt_std.zero_grad()
        loss = psi(p_std)
        std_losses.append(float(loss.item()))
        if loss.item() < 1e-3 and std_converged_step == steps:
            std_converged_step = s
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_std], max_norm=20.0)
        opt_std.step()

    # 2. Delta Momentum (Equations 48–49): rank-1 gradient outer product dampens cross-wall oscillation
    # while preserving momentum along the valley floor!
    p_delta = nn.Parameter(torch.tensor([-3.5, 2.0], dtype=torch.float32))
    opt_delta = DeltaMomentumOptimizer([p_delta], lr=lr, alpha=0.95, normalize_grad_key=True)
    delta_losses: List[float] = []
    delta_converged_step = steps

    for s in range(1, steps + 1):
        opt_delta.zero_grad()
        loss = psi(p_delta)
        delta_losses.append(float(loss.item()))
        if loss.item() < 1e-3 and delta_converged_step == steps:
            delta_converged_step = s
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p_delta], max_norm=20.0)
        opt_delta.step()

    return {
        "initial_point": [-3.5, 2.0],
        "standard_momentum": {
            "final_loss": round(std_losses[-1], 6),
            "final_point": [round(float(p_std[0].item()), 4), round(float(p_std[1].item()), 4)],
            "steps_to_1e-3": std_converged_step,
        },
        "delta_momentum": {
            "final_loss": round(delta_losses[-1], 6),
            "final_point": [round(float(p_delta[0].item()), 4), round(float(p_delta[1].item()), 4)],
            "steps_to_1e-3": delta_converged_step,
        },
    }


def run_orthogonal_continual_tasks(
    dim: int = 16,
    num_tasks: int = 4,
    steps_per_task: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 4.3, Equation (45) (page 18):
    Sequential orthogonal regression tasks T_1, ..., T_n where inputs live in orthogonal
    subspaces {u_i}_{i=1}^n. Evaluates average MSE across all seen tasks after sequential training.
    """
    torch.manual_seed(seed)
    # Construct orthonormal basis Q in R^{dim x dim}
    Q, _ = torch.linalg.qr(torch.randn(dim, dim))
    w_star = torch.randn(dim, 1)

    subspace_size = dim // num_tasks
    task_bases = [Q[:, i * subspace_size : (i + 1) * subspace_size] for i in range(num_tasks)]

    results: Dict[str, Any] = {}
    for name in ("sgd_momentum", "delta_gd", "delta_momentum", "dmgd"):
        torch.manual_seed(seed)
        model = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(model.weight)

        if name == "sgd_momentum":
            opt = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.95)
        elif name == "delta_gd":
            opt = DeltaGD(model.parameters(), lr=0.25, retention=1.0, normalize_input=False)
            opt.register_model(model)
        elif name == "delta_momentum":
            opt = DeltaMomentumOptimizer(model.parameters(), lr=0.08, alpha=0.90)
        else:
            opt = DeepMomentumGD(model.parameters(), lr=0.05, inner_lr=0.02, chunk_dim=dim)

        for t_idx in range(num_tasks):
            basis = task_bases[t_idx]  # (dim, sub)
            for _ in range(steps_per_task):
                coeffs = torch.randn(32, subspace_size)
                x = coeffs @ basis.T  # (32, dim) strictly in task t_idx subspace
                y = x @ w_star
                opt.zero_grad()
                loss = F.mse_loss(model(x), y)
                loss.backward()
                opt.step()

        # Evaluate final loss across all tasks 1..num_tasks
        per_task_mse = []
        with torch.no_grad():
            for t_idx in range(num_tasks):
                basis = task_bases[t_idx]
                x_eval = torch.randn(128, subspace_size) @ basis.T
                y_eval = x_eval @ w_star
                per_task_mse.append(round(float(F.mse_loss(model(x_eval), y_eval).item()), 6))

        results[name] = {
            "per_task_mse": per_task_mse,
            "avg_all_tasks_mse": round(sum(per_task_mse) / len(per_task_mse), 6),
        }

    return results


class _TinyViTClassifier(nn.Module):
    """Compact Vision Transformer used to benchmark AdamW vs Muon vs M3 (Section 9.7, Figure 11)."""

    def __init__(self, image_size: int = 16, patch_size: int = 4, d_model: int = 64, num_classes: int = 16):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size
        self.patch_size = patch_size
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        p = self.patch_size
        patches = img.unfold(2, p, p).unfold(3, p, p)
        patches = patches.contiguous().view(B, C, -1, p, p).permute(0, 2, 1, 3, 4)
        patches = patches.reshape(B, patches.shape[1], -1)
        x = self.patch_proj(patches) + self.pos_emb
        x = self.encoder(x)
        return self.head(x.mean(dim=1))


def run_m3_vs_adamw_muon_benchmark(
    steps: int = 80,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.7 (pages 39–40, Figure 11):
    Controlled ViT classification training comparing AdamW, Muon-style single-scale (M3 alpha=0),
    and full Multi-scale Momentum Muon (M3, Algorithm 1).
    """
    torch.manual_seed(seed)
    n_train, n_test, n_classes = 256, 64, 12
    prototypes = torch.randn(n_classes, 3, 16, 16)
    y_train = torch.randint(0, n_classes, (n_train,))
    x_train = prototypes[y_train] + 0.65 * torch.randn(n_train, 3, 16, 16)
    y_test = torch.randint(0, n_classes, (n_test,))
    x_test = prototypes[y_test] + 0.65 * torch.randn(n_test, 3, 16, 16)

    x_train, y_train = x_train.to(device), y_train.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    summary: Dict[str, Any] = {}
    for opt_name in ("adamw", "muon_single_scale", "m3_multiscale"):
        torch.manual_seed(seed)
        model = _TinyViTClassifier(num_classes=n_classes).to(device)

        if opt_name == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        elif opt_name == "muon_single_scale":
            opt = M3Optimizer(
                model.parameters(), lr=2e-3, betas=(0.1, 0.02, 0.1), alpha=0.0, frequency=8, ns_steps=5
            )
        else:
            opt = M3Optimizer(
                model.parameters(), lr=2e-3, betas=(0.1, 0.02, 0.15), alpha=0.5, frequency=8, ns_steps=5
            )

        model.train()
        for s in range(steps):
            idx = torch.randint(0, n_train, (batch_size,), device=device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            train_loss = float(F.cross_entropy(model(x_train), y_train).item())
            test_logits = model(x_test)
            test_loss = float(F.cross_entropy(test_logits, y_test).item())
            test_acc = float((test_logits.argmax(dim=-1) == y_test).float().mean().item() * 100.0)

        summary[opt_name] = {
            "train_loss": round(train_loss, 4),
            "test_loss": round(test_loss, 4),
            "test_acc_pct": round(test_acc, 2),
        }

    return summary
