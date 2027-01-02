"""
Deep Self-Referential Titans — Self-Modifying Associative Memory Sequence Module.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 8.1: "Deep Self-Referential Titans" (Equations 76–89)
- Section 8.2: "Fast and Parallelizable Training" (Equations 90–93)
- Section 8.3: "Hope Neural Learning Module" (Equations 94–96, L2 normalization on q,k & Conv1d window=4)
- Section 9.6: "Hope: Ablation Studies" (Table 6 ablation flags: DGD, Momentum, Weight Decay, inner k/v/q)
"""

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


MEMORY_KEYS = ("k", "v", "q", "eta", "alpha", "memory")


def _silu_and_grad(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes SiLU(u) = u * sigmoid(u) and its exact derivative d/du SiLU(u)."""
    s = torch.sigmoid(u)
    val = u * s
    grad = s * (1.0 + u * (1.0 - s))
    return val, grad


class CausalLocalConv1d(nn.Module):
    """
    Causal depthwise 1D local convolution with window size 4 (Section 8.3, page 33).
    """

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=d_model,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, D)
            conv_cache: Optional previous (kernel_size - 1) tokens of shape (B, K-1, D)
        Returns:
            out: (B, T, D)
            new_cache: (B, K-1, D)
        """
        B, T, D = x.shape
        k_minus_1 = self.kernel_size - 1

        if conv_cache is not None and k_minus_1 > 0:
            x_cat = torch.cat([conv_cache, x], dim=1)  # (B, K-1+T, D)
            x_t = x_cat.transpose(1, 2)
            # Run conv without extra left padding since cache supplies exact history
            y_t = F.conv1d(
                x_t,
                self.conv.weight,
                self.conv.bias,
                stride=1,
                padding=0,
                groups=self.d_model,
            )
            new_cache = x_cat[:, -k_minus_1:, :].detach()
        else:
            x_t = x.transpose(1, 2)  # (B, D, T)
            y_t = self.conv(x_t)[..., :T]
            if k_minus_1 > 0:
                if T >= k_minus_1:
                    new_cache = x[:, -k_minus_1:, :].detach()
                else:
                    pad = torch.zeros(B, k_minus_1 - T, D, device=x.device, dtype=x.dtype)
                    new_cache = torch.cat([pad, x.detach()], dim=1)
            else:
                new_cache = torch.empty(B, 0, D, device=x.device, dtype=x.dtype)

        return F.silu(y_t.transpose(1, 2)), new_cache


class Residual2LayerMemoryInit(nn.Module):
    """
    Meta-learned initial state M_{square, 0} for a 2-layer MLP associative memory (Equations 89 & 91):
        M_square(z) = z + W_{square, 1} * SiLU(W_{square, 2} * z)
    where W_{square, 2} in R^{d_mem x d_model} and W_{square, 1} in R^{d_model x d_mem}.
    """

    def __init__(self, d_model: int, d_mem: int):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        # Initial meta-learned fast weights (outer-loop parameters)
        self.w1_init = nn.Parameter(torch.randn(d_model, d_mem) * (0.02 / (d_mem ** 0.5)))
        self.w2_init = nn.Parameter(torch.randn(d_mem, d_model) * (0.02 / (d_model ** 0.5)))

    def initial_fast_weights(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expands meta-learned initial weights to per-sequence fast weights (B, d_out, d_in)."""
        w1 = self.w1_init.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        w2 = self.w2_init.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
        return w1, w2

    @staticmethod
    def apply_functional(
        z: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluates M(z) = z + W_1 SiLU(W_2 z) in parallel across chunk tokens.
        Args:
            z:  (B, C, D)
            w1: (B, D, d_mem)
            w2: (B, d_mem, D)
        Returns:
            out: (B, C, D)
        """
        # u = z @ w2^T -> (B, C, d_mem)
        u = torch.bmm(z, w2.transpose(1, 2))
        h = F.silu(u)
        # h @ w1^T -> (B, C, D)
        return z + torch.bmm(h, w1.transpose(1, 2))


class DeepSelfReferentialTitans(nn.Module):
    """
    Deep Self-Referential Titans (Section 8.1 & 8.2, Equations 83–91 & 94–96).

    Implements:
    - Six self-modifying 2-layer MLP associative memories:
          square in {k, v, q, eta, alpha, memory}
    - Self-generated target values (Equation 84 / 87 / 95):
          v_hat_{square, t} = M_{square, t-1}(v_t)
    - Chunk-wise parallel forward & DGD update (Section 8.2, Equation 90):
          M_{square, t} = M_{square, t-1}(alpha_t I - eta_t k_t k_t^T)
                          - eta_t grad L(M_{square, chunk_start}; k_t, v_hat_{square, t})
      with two configurable chunk sizes (`mem_chunk_size` for M_memory and `proj_chunk_size`
      for M_{k,v,q,eta,alpha}, matching Section 8.2 page 32).
    - Also supports linear matrix-valued memory mode (Equations 92 & 93) and all Table 6 ablations:
      `use_dgd`, `use_momentum`, `use_weight_decay`, `adaptive_k`, `adaptive_v`, `adaptive_q`.
    """

    def __init__(
        self,
        d_model: int,
        d_mem: Optional[int] = None,
        mem_chunk_size: int = 16,
        proj_chunk_size: int = 16,
        conv_kernel_size: int = 4,
        memory_arch: str = "mlp",      # "mlp" (Eq. 89/91) | "linear_l2" (Eq. 93) | "linear_dot" (Eq. 92)
        max_inner_lr: float = 0.1,
        inner_momentum: float = 0.9,
        # Table 6 Ablation switches (all True = full HOPE)
        self_referential: bool = True,  # False -> Standard Titans baseline (Section 8.1, Eq. 76-78)
        use_dgd: bool = True,
        use_momentum: bool = True,
        use_weight_decay: bool = True,
        adaptive_k: bool = True,
        adaptive_v: bool = True,
        adaptive_q: bool = True,
        use_conv: bool = True,
        l2_norm_qk: bool = True,
        # Improved long-context stability mode (baseline-cai-tien)
        elastic_anchor: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem if d_mem is not None else max(32, d_model // 2)
        self.mem_chunk_size = max(1, mem_chunk_size)
        self.proj_chunk_size = max(1, proj_chunk_size)
        self.memory_arch = memory_arch
        self.max_inner_lr = max_inner_lr
        self.inner_momentum = inner_momentum
        self.self_referential = self_referential

        self.use_dgd = use_dgd
        self.use_momentum = use_momentum
        self.use_weight_decay = use_weight_decay
        self.adaptive_k = adaptive_k and self_referential
        self.adaptive_v = adaptive_v and self_referential
        self.adaptive_q = adaptive_q and self_referential
        self.use_conv = use_conv
        self.l2_norm_qk = l2_norm_qk
        self.elastic_anchor = bool(elastic_anchor)
        self.out_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.out_scale = nn.Parameter(torch.ones(d_model)) if self.elastic_anchor else None

        # Optional local causal convolution (window size = 4, Section 8.3)
        self.local_conv = CausalLocalConv1d(d_model, kernel_size=conv_kernel_size) if use_conv else None

        # Base outer-level stems (used directly when adaptive_{k,v,q}=False in Table 6 ablations,
        # and as input stem to break symmetry across k, v, q contexts)
        self.stem_k = nn.Linear(d_model, d_model, bias=False)
        self.stem_v = nn.Linear(d_model, d_model, bias=False)
        self.stem_q = nn.Linear(d_model, d_model, bias=False)

        # Readout heads mapping M_eta(x_t) -> scalar/token lr eta_t and M_alpha(x_t) -> retention alpha_t
        self.eta_head = nn.Linear(d_model, 1, bias=True)
        self.alpha_head = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.eta_head.bias, -2.0)   # initial sigmoid(-2) * max_lr ~ gentle inner lr
        nn.init.constant_(self.alpha_head.bias, 3.0)  # initial sigmoid(3) ~ 0.95 retention

        # Output projection back to residual stream
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Meta-learned initial states M_{square, 0} for square in {k, v, q, eta, alpha, memory}
        if memory_arch == "mlp":
            self.memories = nn.ModuleDict({
                name: Residual2LayerMemoryInit(d_model=d_model, d_mem=self.d_mem)
                for name in MEMORY_KEYS
            })
        elif memory_arch in ("linear_l2", "linear_dot"):
            self.linear_inits = nn.ParameterDict({
                name: nn.Parameter(torch.eye(d_model) * 0.02 + torch.randn(d_model, d_model) * 0.01)
                for name in MEMORY_KEYS
            })
        else:
            raise ValueError(f"Unknown memory_arch: {memory_arch}")

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
        """Initializes per-sequence fast-weight state from meta-learned M_{square, 0}."""
        state: Dict[str, Any] = {"step": 0, "conv_cache": None}
        if self.memory_arch == "mlp":
            fast_w = {}
            mom_w = {}
            for name in MEMORY_KEYS:
                w1, w2 = self.memories[name].initial_fast_weights(batch_size)
                w1 = w1.to(device=device, dtype=dtype)
                w2 = w2.to(device=device, dtype=dtype)
                fast_w[name] = (w1, w2)
                mom_w[name] = (torch.zeros_like(w1), torch.zeros_like(w2))
            state["fast_w"] = fast_w
            state["mom_w"] = mom_w
            if self.elastic_anchor:
                state["init_w"] = {k: (v[0], v[1]) for k, v in fast_w.items()}
        else:
            fast_m = {}
            mom_m = {}
            for name in MEMORY_KEYS:
                m0 = self.linear_inits[name].unsqueeze(0).expand(batch_size, -1, -1).contiguous()
                m0 = m0.to(device=device, dtype=dtype)
                fast_m[name] = m0
                mom_m[name] = torch.zeros_like(m0)
            state["fast_m"] = fast_m
            state["mom_m"] = mom_m
        return state

    def _update_mlp_memory_chunk(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        k_chunk: torch.Tensor,
        v_hat_chunk: torch.Tensor,
        eta_chunk: torch.Tensor,
        alpha_chunk: torch.Tensor,
        w1_init: Optional[torch.Tensor] = None,
        w2_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Chunk-parallel analytical gradient + DGD update for 2-layer MLP memory (Section 8.2, Eq. 90).
        Objective: L(M; k_t, v_hat_t) = 1/2 || (k_t + SiLU(k_t W_2^T) W_1^T) - v_hat_t ||_2^2

        Args:
            w1: (B, D, d_mem), w2: (B, d_mem, D)
            m1: (B, D, d_mem), m2: (B, d_mem, D)  [inner momentum buffers]
            k_chunk: (B, C, D)
            v_hat_chunk: (B, C, D)
            eta_chunk: (B, C, 1)
            alpha_chunk: (B, C, 1)
        """
        B, C, D = k_chunk.shape

        # Forward through chunk-start state M_{square, chunk_start}
        u = torch.clamp(torch.bmm(k_chunk, w2.transpose(1, 2)), min=-10.0, max=10.0)  # (B, C, d_mem)
        z, sigma_prime = _silu_and_grad(u)          # (B, C, d_mem)
        pred = k_chunk + torch.bmm(z, w1.transpose(1, 2))  # (B, C, D)
        err = torch.clamp(pred - v_hat_chunk, min=-10.0, max=10.0)  # (B, C, D)

        # Analytical gradients weighted by per-token learning rate eta_t:
        # Sherman-Morrison effective lr eta'_t = eta_t / (1 + eta_t * ||input||^2) when use_dgd=True
        k_norm_sq = (k_chunk * k_chunk).sum(dim=-1, keepdim=True)  # (B, C, 1)
        z_norm_sq = (z * z).sum(dim=-1, keepdim=True)              # (B, C, 1)

        if self.use_dgd:
            eta_w2 = eta_chunk / (1.0 + eta_chunk * k_norm_sq)
            eta_w1 = eta_chunk / (1.0 + eta_chunk * z_norm_sq)
        else:
            eta_w2 = eta_chunk
            eta_w1 = eta_chunk

        # Weighted gradients averaged/summed across chunk C (scaled by 1/C for chunk-size invariance)
        inv_c = 1.0 / float(C)
        err_w1 = err * eta_w1  # (B, C, D)
        grad_w1 = torch.bmm(err_w1.transpose(1, 2), z) * inv_c  # (B, D, d_mem)

        delta_u = torch.bmm(err, w1) * sigma_prime * eta_w2     # (B, C, d_mem)
        grad_w2 = torch.bmm(delta_u.transpose(1, 2), k_chunk) * inv_c  # (B, d_mem, D)

        # Retention / weight decay factor across chunk
        if self.use_weight_decay:
            alpha_bar = alpha_chunk.mean(dim=1).unsqueeze(-1)  # (B, 1, 1)
            if self.elastic_anchor:
                alpha_bar = torch.clamp(alpha_bar, min=0.50, max=0.985)
        else:
            alpha_bar = torch.ones((B, 1, 1), device=w1.device, dtype=w1.dtype)

        # Optional inner momentum (Table 6 row 2: "w/o Momentum")
        if self.use_momentum:
            m1_new = self.inner_momentum * m1 + grad_w1
            m2_new = self.inner_momentum * m2 + grad_w2
        else:
            m1_new = grad_w1
            m2_new = grad_w2

        # Soft momentum norm clamp prevents cumulative drift across long contexts (ctx=256+)
        mom_cap = 2.5 if self.elastic_anchor else 3.5
        m1_norm = m1_new.norm(dim=(-2, -1), keepdim=True) + 1e-6
        m2_norm = m2_new.norm(dim=(-2, -1), keepdim=True) + 1e-6
        m1_new = m1_new * torch.clamp(mom_cap / m1_norm, max=1.0)
        m2_new = m2_new * torch.clamp(mom_cap / m2_norm, max=1.0)

        # DGD state-dependent input outer-product decay W (alpha I - eta' x x^T) (Eq. 88 & 90)
        anchor_w1 = (1.0 - alpha_bar) * w1_init if (self.elastic_anchor and w1_init is not None) else 0.0
        anchor_w2 = (1.0 - alpha_bar) * w2_init if (self.elastic_anchor and w2_init is not None) else 0.0

        if self.use_dgd:
            k_scaled = k_chunk * torch.sqrt(eta_w2 * inv_c + 1e-12)
            kkt = torch.bmm(k_scaled.transpose(1, 2), k_scaled)  # (B, D, D)

            z_scaled = z * torch.sqrt(eta_w1 * inv_c + 1e-12)
            zzt = torch.bmm(z_scaled.transpose(1, 2), z_scaled)  # (B, d_mem, d_mem)

            w2_new = alpha_bar * w2 + anchor_w2 - torch.bmm(w2, kkt) - m2_new
            w1_new = alpha_bar * w1 + anchor_w1 - torch.bmm(w1, zzt) - m1_new
        else:
            w2_new = alpha_bar * w2 + anchor_w2 - m2_new
            w1_new = alpha_bar * w1 + anchor_w1 - m1_new

        # Smooth spectral/Frobenius norm safeguard to prevent fast-weight explosion on long sequences
        if self.elastic_anchor and w1_init is not None and w2_init is not None:
            max_w1_norm = 3.5 * w1_init.norm(dim=(-2, -1), keepdim=True) + 1.5
            max_w2_norm = 3.5 * w2_init.norm(dim=(-2, -1), keepdim=True) + 1.5
        else:
            bound = min(2.0 * (D ** 0.5), 12.0)
            max_w1_norm = bound
            max_w2_norm = bound
        w1_norm = w1_new.norm(dim=(-2, -1), keepdim=True) + 1e-6
        w2_norm = w2_new.norm(dim=(-2, -1), keepdim=True) + 1e-6
        w1_new = w1_new * torch.clamp(max_w1_norm / w1_norm, max=1.0)
        w2_new = w2_new * torch.clamp(max_w2_norm / w2_norm, max=1.0)

        return w1_new, w2_new, m1_new, m2_new

    def _update_linear_memory_chunk(
        self,
        M: torch.Tensor,
        mom: torch.Tensor,
        k_chunk: torch.Tensor,
        v_hat_chunk: torch.Tensor,
        eta_chunk: torch.Tensor,
        alpha_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact linear matrix-valued memory recurrence (Section 8.2, Equations 92 & 93, pages 32–33).
        """
        B, C, D = k_chunk.shape
        inv_c = 1.0 / float(C)
        k_norm_sq = (k_chunk * k_chunk).sum(dim=-1, keepdim=True)
        eta_eff = eta_chunk / (1.0 + eta_chunk * k_norm_sq) if self.use_dgd else eta_chunk

        if self.memory_arch == "linear_l2":
            # Equation (93): grad = (M_{chunk_start} k_t - v_hat_t) k_t^T
            pred = torch.bmm(k_chunk, M.transpose(1, 2))  # (B, C, D)
            err = (pred - v_hat_chunk) * eta_eff
            grad_M = torch.bmm(err.transpose(1, 2), k_chunk) * inv_c
        else:
            # Equation (92): dot-product associative objective -<M k_t, v_hat_t>, grad = -v_hat_t k_t^T
            v_scaled = -v_hat_chunk * eta_eff
            grad_M = torch.bmm(v_scaled.transpose(1, 2), k_chunk) * inv_c

        mom_new = (self.inner_momentum * mom + grad_M) if self.use_momentum else grad_M
        alpha_bar = alpha_chunk.mean(dim=1).unsqueeze(-1) if self.use_weight_decay else 1.0

        if self.use_dgd:
            k_scaled = k_chunk * torch.sqrt(eta_eff * inv_c + 1e-12)
            kkt = torch.bmm(k_scaled.transpose(1, 2), k_scaled)
            M_new = alpha_bar * M - torch.bmm(M, kkt) - mom_new
        else:
            M_new = alpha_bar * M - mom_new

        return M_new, mom_new

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, Any]] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Forward pass of Deep Self-Referential Titans over sequence x of shape (B, T, D).

        Processes sequence in chunks of size `step_c = min(mem_chunk_size, proj_chunk_size)`
        following Section 8.2 (Equation 90). When `step_c == 1`, recovers online token-by-token
        Equations (86)–(88) & (94)–(96) identically.
        """
        B, T, D = x.shape
        if state is None:
            state = self.init_state(B, device=x.device, dtype=x.dtype)
        if T == 0:
            return torch.empty_like(x), state

        # Apply causal local Conv1d (window size 4, Section 8.3)
        if self.local_conv is not None:
            x_conv, new_conv_cache = self.local_conv(x, conv_cache=state.get("conv_cache", None))
            state["conv_cache"] = new_conv_cache
        else:
            x_conv = x

        outputs = []

        # Pending chunk buffers so dual chunk sizes (Section 8.2: mem_chunk_size != proj_chunk_size)
        # accumulate ALL tokens across each memory's full chunk window before updating!
        mem_buf: Dict[str, list] = {"k": [], "v": [], "eta": [], "alpha": []}
        proj_buf: Dict[str, list] = {"k": [], "v": [], "eta": [], "alpha": []}

        start = 0
        while start < T:
            cur_pos = state["step"]
            to_mem = self.mem_chunk_size - (cur_pos % self.mem_chunk_size)
            to_proj = self.proj_chunk_size - (cur_pos % self.proj_chunk_size)
            end = start + min(to_mem, to_proj, T - start)
            x_c = x_conv[:, start:end, :]  # (B, c_len, D)
            c_len = end - start
            start = end

            # Base linear stems
            x_k = self.stem_k(x_c)
            x_v = self.stem_v(x_c)
            x_q = self.stem_q(x_c)

            if self.memory_arch == "mlp":
                fw = state["fast_w"]
                mw = state["mom_w"]

                # Equation (86)/(90)/(94): Generate k_t, v_t, q_t, eta_t, alpha_t from current memories
                k_t = Residual2LayerMemoryInit.apply_functional(x_k, *fw["k"]) if self.adaptive_k else x_k
                v_t = Residual2LayerMemoryInit.apply_functional(x_v, *fw["v"]) if self.adaptive_v else x_v
                q_t = Residual2LayerMemoryInit.apply_functional(x_q, *fw["q"]) if self.adaptive_q else x_q

                if self.l2_norm_qk:
                    k_t = F.normalize(k_t, p=2, dim=-1, eps=1e-6)
                    q_t = F.normalize(q_t, p=2, dim=-1, eps=1e-6)

                h_eta = Residual2LayerMemoryInit.apply_functional(x_c, *fw["eta"]) if self.self_referential else x_c
                h_alpha = Residual2LayerMemoryInit.apply_functional(x_c, *fw["alpha"]) if self.self_referential else x_c

                eta_t = self.max_inner_lr * torch.sigmoid(self.eta_head(h_eta))  # (B, c_len, 1)
                alpha_t = torch.sigmoid(self.alpha_head(h_alpha))                # (B, c_len, 1)

                # Retrieve output o_t = M_{memory, prev}(q_t) (Equation 94)
                o_t = Residual2LayerMemoryInit.apply_functional(q_t, *fw["memory"])
                outputs.append(o_t)

                # Buffer current mini-chunk for both memory and projection chunk windows (Section 8.2, Eq. 90)
                mem_buf["k"].append(k_t)
                mem_buf["v"].append(v_t)
                mem_buf["eta"].append(eta_t)
                mem_buf["alpha"].append(alpha_t)

                proj_buf["k"].append(k_t)
                proj_buf["v"].append(v_t)
                proj_buf["eta"].append(eta_t)
                proj_buf["alpha"].append(alpha_t)

                new_tokens_pos = state["step"] + c_len

                # Update M_memory when reaching mem_chunk_size boundary (or end of sequence)
                if (new_tokens_pos % self.mem_chunk_size == 0) or (end == T):
                    k_mem = torch.cat(mem_buf["k"], dim=1) if len(mem_buf["k"]) > 1 else mem_buf["k"][0]
                    v_mem = torch.cat(mem_buf["v"], dim=1) if len(mem_buf["v"]) > 1 else mem_buf["v"][0]
                    eta_mem = torch.cat(mem_buf["eta"], dim=1) if len(mem_buf["eta"]) > 1 else mem_buf["eta"][0]
                    alpha_mem = torch.cat(mem_buf["alpha"], dim=1) if len(mem_buf["alpha"]) > 1 else mem_buf["alpha"][0]

                    # Self-generated target (Eq. 87) when self_referential=True, else raw v_t (standard Titans Eq. 77)
                    v_hat_mem = (
                        Residual2LayerMemoryInit.apply_functional(v_mem, *fw["memory"])
                        if self.self_referential
                        else v_mem
                    )
                    init_w_mem = state.get("init_w", {}).get("memory", (None, None))
                    w1_m, w2_m, m1_m, m2_m = self._update_mlp_memory_chunk(
                        *fw["memory"], *mw["memory"], k_mem, v_hat_mem, eta_mem, alpha_mem,
                        w1_init=init_w_mem[0], w2_init=init_w_mem[1],
                    )
                    fw["memory"] = (w1_m, w2_m)
                    mw["memory"] = (m1_m, m2_m)
                    for key in mem_buf:
                        mem_buf[key].clear()

                # Update projection/control memories {k, v, q, eta, alpha} at proj_chunk_size boundary
                if (new_tokens_pos % self.proj_chunk_size == 0) or (end == T):
                    if self.self_referential:
                        k_proj = torch.cat(proj_buf["k"], dim=1) if len(proj_buf["k"]) > 1 else proj_buf["k"][0]
                        v_proj = torch.cat(proj_buf["v"], dim=1) if len(proj_buf["v"]) > 1 else proj_buf["v"][0]
                        eta_proj = torch.cat(proj_buf["eta"], dim=1) if len(proj_buf["eta"]) > 1 else proj_buf["eta"][0]
                        alpha_proj = torch.cat(proj_buf["alpha"], dim=1) if len(proj_buf["alpha"]) > 1 else proj_buf["alpha"][0]

                        for sq in ("k", "v", "q", "eta", "alpha"):
                            if sq == "k" and not self.adaptive_k:
                                continue
                            if sq == "v" and not self.adaptive_v:
                                continue
                            if sq == "q" and not self.adaptive_q:
                                continue
                            v_hat_sq = Residual2LayerMemoryInit.apply_functional(v_proj, *fw[sq])
                            init_w_sq = state.get("init_w", {}).get(sq, (None, None))
                            w1_s, w2_s, m1_s, m2_s = self._update_mlp_memory_chunk(
                                *fw[sq], *mw[sq], k_proj, v_hat_sq, eta_proj, alpha_proj,
                                w1_init=init_w_sq[0], w2_init=init_w_sq[1],
                            )
                            fw[sq] = (w1_s, w2_s)
                            mw[sq] = (m1_s, m2_s)
                    for key in proj_buf:
                        proj_buf[key].clear()

                state["step"] = new_tokens_pos

            else:
                # Linear matrix-valued memory (Equations 92 & 93)
                fm = state["fast_m"]
                mm = state["mom_m"]

                k_t = torch.bmm(x_k, fm["k"].transpose(1, 2)) if self.adaptive_k else x_k
                v_t = torch.bmm(x_v, fm["v"].transpose(1, 2)) if self.adaptive_v else x_v
                q_t = torch.bmm(x_q, fm["q"].transpose(1, 2)) if self.adaptive_q else x_q

                if self.l2_norm_qk:
                    k_t = F.normalize(k_t, p=2, dim=-1, eps=1e-6)
                    q_t = F.normalize(q_t, p=2, dim=-1, eps=1e-6)

                h_eta = torch.bmm(x_c, fm["eta"].transpose(1, 2)) if self.self_referential else x_c
                h_alpha = torch.bmm(x_c, fm["alpha"].transpose(1, 2)) if self.self_referential else x_c
                eta_t = self.max_inner_lr * torch.sigmoid(self.eta_head(h_eta))
                alpha_t = torch.sigmoid(self.alpha_head(h_alpha))

                o_t = torch.bmm(q_t, fm["memory"].transpose(1, 2))
                outputs.append(o_t)

                mem_buf["k"].append(k_t)
                mem_buf["v"].append(v_t)
                mem_buf["eta"].append(eta_t)
                mem_buf["alpha"].append(alpha_t)

                proj_buf["k"].append(k_t)
                proj_buf["v"].append(v_t)
                proj_buf["eta"].append(eta_t)
                proj_buf["alpha"].append(alpha_t)

                new_tokens_pos = state["step"] + c_len
                if (new_tokens_pos % self.mem_chunk_size == 0) or (end == T):
                    k_mem = torch.cat(mem_buf["k"], dim=1) if len(mem_buf["k"]) > 1 else mem_buf["k"][0]
                    v_mem = torch.cat(mem_buf["v"], dim=1) if len(mem_buf["v"]) > 1 else mem_buf["v"][0]
                    eta_mem = torch.cat(mem_buf["eta"], dim=1) if len(mem_buf["eta"]) > 1 else mem_buf["eta"][0]
                    alpha_mem = torch.cat(mem_buf["alpha"], dim=1) if len(mem_buf["alpha"]) > 1 else mem_buf["alpha"][0]

                    v_hat_mem = (
                        torch.bmm(v_mem, fm["memory"].transpose(1, 2))
                        if self.self_referential
                        else v_mem
                    )
                    fm["memory"], mm["memory"] = self._update_linear_memory_chunk(
                        fm["memory"], mm["memory"], k_mem, v_hat_mem, eta_mem, alpha_mem
                    )
                    for key in mem_buf:
                        mem_buf[key].clear()

                if (new_tokens_pos % self.proj_chunk_size == 0) or (end == T):
                    if self.self_referential:
                        k_proj = torch.cat(proj_buf["k"], dim=1) if len(proj_buf["k"]) > 1 else proj_buf["k"][0]
                        v_proj = torch.cat(proj_buf["v"], dim=1) if len(proj_buf["v"]) > 1 else proj_buf["v"][0]
                        eta_proj = torch.cat(proj_buf["eta"], dim=1) if len(proj_buf["eta"]) > 1 else proj_buf["eta"][0]
                        alpha_proj = torch.cat(proj_buf["alpha"], dim=1) if len(proj_buf["alpha"]) > 1 else proj_buf["alpha"][0]

                        for sq in ("k", "v", "q", "eta", "alpha"):
                            if (sq == "k" and not self.adaptive_k) or (sq == "v" and not self.adaptive_v) or (sq == "q" and not self.adaptive_q):
                                continue
                            v_hat_sq = torch.bmm(v_proj, fm[sq].transpose(1, 2))
                            fm[sq], mm[sq] = self._update_linear_memory_chunk(
                                fm[sq], mm[sq], k_proj, v_hat_sq, eta_proj, alpha_proj
                            )
                    for key in proj_buf:
                        proj_buf[key].clear()
                state["step"] = new_tokens_pos

        out_seq = torch.cat(outputs, dim=1)  # (B, T, D)
        if self.elastic_anchor:
            # Smooth identity-preserving soft-bound: exact identity near 0, strictly bounded on long ctx=256+
            out_seq = 6.0 * torch.tanh(out_seq / 6.0)
            out_seq = out_seq * self.out_scale.to(out_seq.dtype)
        out_seq = self.out_drop(self.out_proj(out_seq))

        if persist_state:
            # Detach fast weights across outer-loop streaming episodes to prevent unbounded computation graphs
            if self.memory_arch == "mlp":
                state["fast_w"] = {k: (v[0].detach(), v[1].detach()) for k, v in state["fast_w"].items()}
                state["mom_w"] = {k: (v[0].detach(), v[1].detach()) for k, v in state["mom_w"].items()}
            else:
                state["fast_m"] = {k: v.detach() for k, v in state["fast_m"].items()}
                state["mom_m"] = {k: v.detach() for k, v in state["mom_m"].items()}

        return out_seq, state
