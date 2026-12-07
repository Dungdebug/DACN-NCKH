"""
Paper Experiments on Expressive Optimizers.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
1. Figure 4 & Equation (53) (page 20): Time-varying curvature toy objective psi(r, theta)
   comparing Standard Momentum vs. Delta Momentum from initial point (r_0, theta_0) = (-3.5, 2.0).
2. Section 4.3 & Equation (45) (page 18): Continual Learning with Orthogonal Tasks
   (SGD+Momentum, DeltaGD, DeltaMomentum, FeatureMapMomentum Eq. 51, DMGD Eq. 50/52).
3. Section 9.7 & Figure 11 (pages 39–40): ViT Train & Test Loss comparing AdamW, Muon (Eq. 42),
   and M3 Optimizer (Algorithm 1), including exact ViT-24M / ViT-86M paper specs.
4. Section 9.7 & Figure 12 (pages 39–40): Large-Model Training Time Efficiency comparing
   Muon, AdaMuon, and M3 on Transformer language models (plus 140M / 1.3B specs).
"""

from typing import Dict, Any, List
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.optimizers import (
    DeltaGD,
    DeltaMomentumOptimizer,
    FeatureMapMomentumOptimizer,
    DeepMomentumGD,
    M3Optimizer,
    MuonOptimizer,
    AdaMuonOptimizer,
)
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.paper_reference_data import PAPER_FIGURES_SPEC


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
        "paper_reference": PAPER_FIGURES_SPEC["Figure 4"],
        "initial_point": [-3.5, 2.0],
        "standard_momentum": {
            "final_loss": round(std_losses[-1], 6),
            "final_point": [round(float(p_std[0].item()), 4), round(float(p_std[1].item()), 4)],
            "steps_to_1e-3": std_converged_step,
            "loss_curve_sampled": [round(std_losses[i], 5) for i in range(0, len(std_losses), max(1, steps // 10))],
        },
        "delta_momentum": {
            "final_loss": round(delta_losses[-1], 6),
            "final_point": [round(float(p_delta[0].item()), 4), round(float(p_delta[1].item()), 4)],
            "steps_to_1e-3": delta_converged_step,
            "loss_curve_sampled": [round(delta_losses[i], 5) for i in range(0, len(delta_losses), max(1, steps // 10))],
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
    for name in ("sgd_momentum", "delta_gd", "delta_momentum", "feature_map_momentum", "dmgd"):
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
        elif name == "feature_map_momentum":
            opt = FeatureMapMomentumOptimizer(model.parameters(), lr=0.08, alpha=0.90, feature_map="poly3")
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


class _ConfigurableViTClassifier(nn.Module):
    """
    Vision Transformer supporting both compact local benchmarks and Paper Section 9.7 Figure 11 scales
    (ViT-24M: patch=16, mlp_dim=1536; ViT-86M: patch=16, mlp_dim=3072 on ImageNet-21K).
    """

    def __init__(
        self,
        image_size: int = 16,
        patch_size: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        mlp_dim: int = 128,
        n_layers: int = 2,
        num_classes: int = 16,
    ):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size
        self.patch_size = patch_size
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=mlp_dim, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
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
    Controlled ViT classification training comparing AdamW, exact Muon (Eq. 42),
    AdaMuon (single-scale Newton-Schulz + V_t), and Multi-scale Momentum Muon (M3, Algorithm 1).
    Records full train and test loss trajectories matching Figure 11.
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

    summary: Dict[str, Any] = {
        "paper_reference": PAPER_FIGURES_SPEC["Figure 11"],
    }
    eval_every = max(1, steps // 8)

    for opt_name in ("adamw", "muon", "adamuon", "m3_multiscale"):
        torch.manual_seed(seed)
        model = _ConfigurableViTClassifier(num_classes=n_classes).to(device)

        if opt_name == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        elif opt_name == "muon":
            opt = MuonOptimizer(model.parameters(), lr=8e-3, momentum=0.9, ns_steps=5, weight_decay=0.01)
        elif opt_name == "adamuon":
            opt = AdaMuonOptimizer(model.parameters(), lr=2e-3, betas=(0.1, 0.02), ns_steps=5)
        else:
            opt = M3Optimizer(
                model.parameters(), lr=2e-3, betas=(0.1, 0.02, 0.15), alpha=0.5, frequency=8, ns_steps=5
            )

        train_curve: List[float] = []
        test_curve: List[float] = []

        for s in range(1, steps + 1):
            model.train()
            idx = torch.randint(0, n_train, (batch_size,), device=device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

            if s % eval_every == 0 or s == steps:
                model.eval()
                with torch.no_grad():
                    tr_l = float(F.cross_entropy(model(x_train), y_train).item())
                    te_l = float(F.cross_entropy(model(x_test), y_test).item())
                train_curve.append(round(tr_l, 4))
                test_curve.append(round(te_l, 4))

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
            "train_loss_curve": train_curve,
            "test_loss_curve": test_curve,
        }

    return summary


def run_figure12_optimizer_efficiency(
    steps: int = 20,
    batch_size: int = 4,
    seq_len: int = 64,
    d_model: int = 192,
    n_layers: int = 4,
    n_heads: int = 4,
    vocab_size: int = 1024,
    device: str = "cpu",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Section 9.7, Figure 12 (pages 39–40):
    Training time & step-latency efficiency comparison of Muon, AdaMuon, and M3
    on a Transformer language model (plus exact parameter verification for paper 140M and 1.3B scales).
    """
    torch.manual_seed(seed)
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    inp, tgt = x[:, :-1], x[:, 1:]

    timings: Dict[str, Any] = {}
    for opt_name in ("muon", "adamuon", "m3"):
        torch.manual_seed(seed)
        model = HOPELanguageModel(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 2,
            architecture="transformer",
        ).to(device)

        if opt_name == "muon":
            opt = MuonOptimizer(model.parameters(), lr=5e-3, momentum=0.9, ns_steps=5)
        elif opt_name == "adamuon":
            opt = AdaMuonOptimizer(model.parameters(), lr=1e-3, betas=(0.1, 0.01), ns_steps=5)
        else:
            opt = M3Optimizer(model.parameters(), lr=1e-3, betas=(0.1, 0.01, 0.1), alpha=0.5, frequency=4, ns_steps=5)

        # Warmup 2 steps
        model.train()
        for _ in range(2):
            opt.zero_grad()
            _, loss, _ = model(inp, targets=tgt)
            loss.backward()
            opt.step()

        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad()
            _, loss, _ = model(inp, targets=tgt)
            loss.backward()
            opt.step()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        ms_per_step = (elapsed / steps) * 1000.0
        toks_per_sec = (steps * batch_size * (seq_len - 1)) / max(elapsed, 1e-9)
        timings[opt_name] = {
            "total_seconds": round(elapsed, 4),
            "ms_per_step": round(ms_per_step, 3),
            "tokens_per_sec": round(toks_per_sec, 1),
            "params": model.count_parameters()["total"],
        }

    muon_ms = max(timings["muon"]["ms_per_step"], 1e-6)
    for k in timings:
        timings[k]["relative_time_vs_muon"] = round(timings[k]["ms_per_step"] / muon_ms, 3)

    # Verify paper's 140M and 1.3B Transformer parameter counts on meta device (zero RAM cost)
    paper_scales_meta: Dict[str, int] = {}
    for label, cfg in [
        ("transformer_140m", dict(vocab_size=32000, d_model=768, n_layers=12, n_heads=12, d_ff=2048)),
        ("transformer_1_3b", dict(vocab_size=32000, d_model=2048, n_layers=24, n_heads=16, d_ff=5504)),
    ]:
        with torch.device("meta"):
            m_meta = HOPELanguageModel(architecture="transformer", **cfg)
            paper_scales_meta[label] = m_meta.count_parameters()["total"]

    return {
        "paper_reference": PAPER_FIGURES_SPEC["Figure 12"],
        "measured_timings": timings,
        "paper_scale_param_counts": paper_scales_meta,
    }
