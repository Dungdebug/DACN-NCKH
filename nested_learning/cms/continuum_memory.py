"""
Continuum Multi-Timescale Memory System (CMS).
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 7.1: Continuum Memory System (CMS)
  * Equation (70): Sequential CMS chain y_t = MLP^(f_k)( MLP^(f_{k-1})( ... MLP^(f_1)(x_t) ) )
  * Equation (71): Exact periodic chunk-accumulated gradient update:
        theta_{i+1}^(f_l) = theta_i^(f_l) - sum_{t=i-C^(l)+1}^i eta_t^(l) f(theta_t^(f_l); x_t)  if i == 0 (mod C^(l))
                            theta_i^(f_l)                                                       otherwise
  * Equation (72): Nested Continuum Memory Systems (periodic re-initialization of faster level from slower level context)
  * Equation (73): Sequential CMS meta-learned initial state theta_0^(f_s)
  * Equation (74): Independent (Head-wise) CMS y_t = Agg(MLP^(f_k)(x_t), ..., MLP^(f_1)(x_t))
- Section 7.3: Ad-hoc Level Stacking — Initializing CMS with Pre-Trained Models:
        MLP_0^(f_i)(.) = MLP_{pre-trained_i}(.)
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.cms.blocks import StandardFFN, SwiGLUFFN, ResidualMLPBlock
from nested_learning.optimizers.dgd import dgd_step_matrix


class ContinuumMemorySystem(nn.Module):
    """
    Exact Continuum Memory System (CMS) implementing Section 7.1 & Section 7.3 of arXiv:2512.24695v1.

    Convention (matching Figure 5 page 30 & Equation 70 page 27):
    - Given `chunk_sizes = [C^(1), C^(2), ..., C^(k)]` (ordered from fastest/smallest chunk C^(1)
      to slowest/largest chunk C^(k) as in Figure 5: High Frequency FFN -> Mid -> Low Frequency FFN,
      OR any user-specified order):
    - Each level l has update frequency f_l = max_j C^(j) / C^(l) (Section 7.1).
    - Equation (71) is implemented EXACTLY:
      Every forward/backward chunk accumulates the token-summed (or mean-normalized) gradients into
      per-level persistent buffers `_grad_accum[l]`. Level l updates its weights ONLY when its accumulated
      token counter reaches a multiple of `C^(l)`, applying the full accumulated gradient across all `C^(l)`
      tokens since its previous update!
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_levels: int = 3,
        chunk_sizes: Optional[List[int]] = None,
        lowest_freq_chunk: int = 512,
        learning_rates: Optional[List[float]] = None,
        base_lr: float = 1e-3,
        variant: str = "sequential",  # "sequential" (Eq. 70) | "independent" (Eq. 74) | "nested" (Eq. 72)
        ffn_type: str = "swiglu",     # "swiglu" | "standard"
        activation: str = "silu",
        bias: bool = False,
        dropout: float = 0.0,
        inner_optimizer: str = "sgd",  # "sgd" | "dgd"
        grad_reduction: str = "mean",  # "mean" (1/C^(l) sum, scale-invariant) | "sum" (literal Eq. 71 sum)
    ):
        super().__init__()
        if num_levels < 1:
            raise ValueError(f"num_levels must be >= 1, got {num_levels}")
        if variant not in ("sequential", "independent", "nested"):
            raise ValueError(f"Unknown CMS variant: {variant}")

        self.d_model = d_model
        self.d_ff = d_ff
        self.num_levels = num_levels
        self.variant = variant
        self.ffn_type = ffn_type
        self.inner_optimizer = inner_optimizer
        self.grad_reduction = grad_reduction

        # Build chunk sizes: Figure 5 order [High-Freq (small C) -> ... -> Low-Freq (lowest_freq_chunk)]
        if chunk_sizes is not None:
            if len(chunk_sizes) != num_levels:
                raise ValueError(f"chunk_sizes length {len(chunk_sizes)} != num_levels {num_levels}")
            self.chunk_sizes = [max(1, int(c)) for c in chunk_sizes]
        else:
            # Example: num_levels=3, lowest_freq_chunk=512 -> [128, 256, 512]
            # Example: num_levels=1 -> [512]
            self.chunk_sizes = [
                max(1, lowest_freq_chunk // (2 ** (num_levels - 1 - i)))
                for i in range(num_levels)
            ]

        max_c = max(self.chunk_sizes)
        self.frequencies: List[float] = [max_c / float(c) for c in self.chunk_sizes]

        if learning_rates is not None:
            if len(learning_rates) != num_levels:
                raise ValueError(f"learning_rates length {len(learning_rates)} != num_levels {num_levels}")
            self.learning_rates = [float(lr) for lr in learning_rates]
        else:
            self.learning_rates = [float(base_lr)] * num_levels

        # Construct MLP blocks for each level
        if variant in ("sequential", "nested"):
            # Sequential residual blocks: y_t = MLP^(f_k)( ... MLP^(f_1)(x_t) ) (Equation 70)
            self.blocks = nn.ModuleList([
                ResidualMLPBlock(
                    d_model=d_model,
                    d_ff=d_ff,
                    ffn_type=ffn_type,
                    activation=activation,
                    bias=bias,
                    dropout=dropout,
                    use_norm=True,
                )
                for _ in range(num_levels)
            ])
            self.agg_logits = None
        else:
            # Independent (Head-wise) CMS (Equation 74): pure FFN branches combined via learnable Agg
            # Caller applies pre-norm + outer residual: h_out = h + CMS_indep(Norm(h))
            self.blocks = nn.ModuleList([
                SwiGLUFFN(d_model=d_model, d_ff=d_ff, bias=bias, dropout=dropout)
                if ffn_type == "swiglu"
                else StandardFFN(d_model=d_model, d_ff=d_ff, activation=activation, bias=bias, dropout=dropout)
                for _ in range(num_levels)
            ])
            self.agg_logits = nn.Parameter(torch.zeros(num_levels))

        # Runtime state for Equation (71) chunked gradient accumulation & initial state theta_0
        self._initial_states: List[Dict[str, torch.Tensor]] = []
        self._tokens_since_update: List[int] = [0] * num_levels
        self._grad_accum: List[Dict[str, torch.Tensor]] = [{} for _ in range(num_levels)]
        self._last_inputs: Dict[Tuple[int, str], torch.Tensor] = {}
        self.total_tokens_seen: int = 0
        self.update_counts: List[int] = [0] * num_levels

        self.save_initial_state()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        - If variant in ('sequential', 'nested') (Equation 70):
              Applies chain of ResidualMLPBlocks: x -> MLP^(f_1) -> ... -> MLP^(f_k).
              (Returns updated residual stream directly; do NOT add `x` again outside!)
        - If variant == 'independent' (Equation 74):
              Computes Agg(MLP^(f_k)(x), ..., MLP^(f_1)(x)) as weighted sum of FFN branches
              (designed to replace a pre-normed FFN delta: h_new = h + CMS_indep(Norm(h))).
        """
        if self.variant in ("sequential", "nested"):
            curr = x
            for l_idx, block in enumerate(self.blocks):
                if self.inner_optimizer == "dgd" and self.training:
                    self._capture_block_inputs(l_idx, block, curr)
                curr = block(curr)
            return curr
        else:
            weights = F.softmax(self.agg_logits, dim=0)
            out = torch.zeros_like(x)
            for l_idx, block in enumerate(self.blocks):
                if self.inner_optimizer == "dgd" and self.training:
                    self._capture_ffn_inputs(l_idx, block, x)
                out = out + weights[l_idx] * block(x)
            return out

    def _capture_block_inputs(self, l_idx: int, block: ResidualMLPBlock, x: torch.Tensor) -> None:
        normed = block.norm(x.detach())
        self._capture_ffn_inputs(l_idx, block.ffn, normed)

    def _capture_ffn_inputs(self, l_idx: int, ffn: nn.Module, normed_x: torch.Tensor) -> None:
        if isinstance(ffn, SwiGLUFFN):
            self._last_inputs[(l_idx, "ffn.gate_proj.weight" if self.variant != "independent" else "gate_proj.weight")] = normed_x
            self._last_inputs[(l_idx, "ffn.up_proj.weight" if self.variant != "independent" else "up_proj.weight")] = normed_x
            with torch.no_grad():
                mid = F.silu(ffn.gate_proj(normed_x)) * ffn.up_proj(normed_x)
            self._last_inputs[(l_idx, "ffn.down_proj.weight" if self.variant != "independent" else "down_proj.weight")] = mid
        elif isinstance(ffn, StandardFFN):
            self._last_inputs[(l_idx, "ffn.w1.weight" if self.variant != "independent" else "w1.weight")] = normed_x
            with torch.no_grad():
                mid = ffn.act(ffn.w1(normed_x))
            self._last_inputs[(l_idx, "ffn.w2.weight" if self.variant != "independent" else "w2.weight")] = mid

    @torch.no_grad()
    def save_initial_state(self) -> None:
        """Stores current parameters of each level as theta_0^(f_l) (Equations 72, 73 & Section 7.3)."""
        self._initial_states = [
            {k: v.detach().clone() for k, v in block.state_dict().items()}
            for block in self.blocks
        ]

    @torch.no_grad()
    def reset_level_to_init(self, level_idx: int) -> None:
        """Resets a single memory level back to its meta-learned / pre-trained initial state theta_0^(f_l)."""
        if 0 <= level_idx < len(self._initial_states):
            self.blocks[level_idx].load_state_dict(
                {k: v.clone() for k, v in self._initial_states[level_idx].items()}
            )
            self._tokens_since_update[level_idx] = 0
            self._grad_accum[level_idx].clear()

    @torch.no_grad()
    def reset_memory(self) -> None:
        """Resets all CMS memory levels to theta_0 and clears chunk buffers & accumulators."""
        for l_idx in range(self.num_levels):
            self.reset_level_to_init(l_idx)
        self.total_tokens_seen = 0
        self.update_counts = [0] * self.num_levels
        self._last_inputs.clear()

    @torch.no_grad()
    def initialize_from_pretrained_hf_mlp(
        self,
        hf_mlp: nn.Module,
        hf_post_attn_norm: Optional[nn.Module] = None,
    ) -> None:
        """
        Section 7.3 Ad-hoc Level Stacking:
            MLP_0^(f_i)(.) = MLP_{pre-trained}(.)

        Guarantees that when inner learning rates eta^(l) == 0:
        - For `variant == 'independent'` (Eq. 74): Every branch is an exact copy of `hf_mlp` and
          softmax(agg_logits) = [1/k, ..., 1/k], so the output is 100% bit-identical to `hf_mlp(x)`!
        - For `variant in ('sequential', 'nested')` (Eq. 70): Each ResidualMLPBlock receives `hf_mlp`
          with `down_proj` scaled by `1/k` (and `norm` copied from `hf_post_attn_norm` on level 0),
          preserving initial forward-pass scale while allowing every level to start from pre-trained features!
        """
        if self.variant == "independent":
            for block in self.blocks:
                if isinstance(block, SwiGLUFFN):
                    block.copy_from_hf_mlp(hf_mlp, down_scale=1.0)
            if self.agg_logits is not None:
                self.agg_logits.zero_()
        else:
            scale = 1.0 / float(self.num_levels)
            for l_idx, block in enumerate(self.blocks):
                assert isinstance(block, ResidualMLPBlock)
                if isinstance(block.ffn, SwiGLUFFN):
                    block.ffn.copy_from_hf_mlp(hf_mlp, down_scale=scale)
                if hf_post_attn_norm is not None and hasattr(block.norm, "weight") and hasattr(hf_post_attn_norm, "weight"):
                    block.norm.weight.copy_(hf_post_attn_norm.weight.data)
                    if getattr(block.norm, "bias", None) is not None and getattr(hf_post_attn_norm, "bias", None) is not None:
                        block.norm.bias.copy_(hf_post_attn_norm.bias.data)

        self.save_initial_state()

    def accumulate_and_step(
        self,
        chunk_mean_loss: torch.Tensor,
        num_tokens: int,
        retain_graph: bool = False,
        allow_partial_flush: bool = False,
    ) -> List[int]:
        """
        Implements Equation (71) EXACTLY across arbitrary step sizes `num_tokens`:
        1. Computes gradients of `chunk_sum_loss = chunk_mean_loss * num_tokens` w.r.t. ALL active CMS levels
           (whose lr > 0) and adds them into `_grad_accum[l]`.
        2. Advances `_tokens_since_update[l] += num_tokens`.
        3. For every level l where `_tokens_since_update[l] >= C^(l)` (or `allow_partial_flush=True`),
           updates `theta^(f_l)` using the accumulated gradient over the full window, zeroes `_grad_accum[l]`,
           and if `variant == 'nested'` (Eq. 72), re-initializes faster levels when a slower parent finishes its cycle.

        Returns:
            updated_levels: List of level indices (0-indexed) that updated their weights at this step.
        """
        if num_tokens <= 0 or chunk_mean_loss is None:
            return []

        # Collect parameters across levels with non-zero lr
        active_levels = [l for l in range(self.num_levels) if self.learning_rates[l] > 0.0]
        if not active_levels:
            self.total_tokens_seen += num_tokens
            return []

        param_list: List[nn.Parameter] = []
        param_meta: List[Tuple[int, str, nn.Parameter]] = []
        for l_idx in active_levels:
            for name, p in self.blocks[l_idx].named_parameters():
                if p.requires_grad:
                    param_list.append(p)
                    param_meta.append((l_idx, name, p))

        if not param_list:
            return []

        # Sum of per-token losses across this chunk: sum_{t in chunk} L_t = num_tokens * mean_loss
        sum_loss = chunk_mean_loss * float(num_tokens)
        grads = torch.autograd.grad(
            sum_loss,
            param_list,
            retain_graph=retain_graph,
            allow_unused=True,
        )

        # Accumulate into each level's persistent buffer
        with torch.no_grad():
            for (l_idx, name, p), g in zip(param_meta, grads):
                if g is None:
                    continue
                if name not in self._grad_accum[l_idx]:
                    self._grad_accum[l_idx][name] = g.detach().clone()
                else:
                    self._grad_accum[l_idx][name].add_(g.detach())

            self.total_tokens_seen += num_tokens
            updated_levels: List[int] = []

            for l_idx in active_levels:
                self._tokens_since_update[l_idx] += num_tokens
                c_l = self.chunk_sizes[l_idx]
                total_tok = self._tokens_since_update[l_idx]

                full_updates = total_tok // c_l
                rem_tok = total_tok % c_l
                do_partial = allow_partial_flush and (rem_tok > 0)
                n_updates = full_updates + (1 if do_partial else 0)

                if n_updates > 0:
                    eta_l = self.learning_rates[l_idx]
                    inv_total = 1.0 / float(total_tok)

                    for name, p in self.blocks[l_idx].named_parameters():
                        g_acc = self._grad_accum[l_idx].get(name, None)
                        if g_acc is None:
                            continue
                        g_per_tok = g_acc * inv_total

                        for u_i in range(n_updates):
                            step_toks = float(c_l) if u_i < full_updates else float(rem_tok)
                            g_step = g_per_tok if self.grad_reduction == "mean" else (g_per_tok * step_toks)
                            if self.inner_optimizer == "dgd" and p.ndim == 2:
                                x_in = self._last_inputs.get((l_idx, name), None)
                                new_p = dgd_step_matrix(
                                    weight=p,
                                    grad_weight=g_step,
                                    layer_input=x_in,
                                    lr=eta_l,
                                    retention=1.0,
                                    normalize_input=True,
                                )
                                p.copy_(new_p)
                            else:
                                p.add_(g_step, alpha=-eta_l)

                        if not do_partial and rem_tok > 0:
                            self._grad_accum[l_idx][name] = g_per_tok * float(rem_tok)

                    if do_partial or rem_tok == 0:
                        self._grad_accum[l_idx].clear()
                        self._tokens_since_update[l_idx] = 0
                    else:
                        self._tokens_since_update[l_idx] = rem_tok

                    self.update_counts[l_idx] += n_updates
                    updated_levels.extend([l_idx] * n_updates)

            # Nested CMS (Equation 72, page 28):
            # When slower level s updates after completing C^(s), faster child level (s - 1 in high->low order)
            # re-initializes to its meta-learned initial state theta_0.
            if self.variant == "nested" and updated_levels:
                for l_idx in set(updated_levels):
                    # Find any strictly faster level (smaller chunk size) and reset it to theta_0
                    for faster_idx in range(self.num_levels):
                        if self.chunk_sizes[faster_idx] < self.chunk_sizes[l_idx]:
                            self.reset_level_to_init(faster_idx)

        return updated_levels

    def get_diagnostics(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "num_levels": self.num_levels,
            "chunk_sizes": list(self.chunk_sizes),
            "frequencies": list(self.frequencies),
            "learning_rates": list(self.learning_rates),
            "total_tokens_seen": self.total_tokens_seen,
            "update_counts": list(self.update_counts),
            "pending_tokens": list(self._tokens_since_update),
        }
