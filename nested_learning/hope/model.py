"""
HOPE & Hope-Attention Causal Language Models (Section 8.3 & Section 9 of arXiv:2512.24695v1).
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.cms.blocks import make_rmsnorm
from nested_learning.hope.blocks import HOPEBlock


class HOPELanguageModel(nn.Module):
    """
    Complete Causal Language Model implementing:
    1. `architecture='hope'`           — Deep Self-Referential Titans + CMS (Section 8.3, Eq. 94–97)
    2. `architecture='hope_attention'` — Softmax Global Attention + CMS (Section 8.3)
    3. `architecture='transformer'`    — Standard Transformer++ baseline (Attention + 1-level static FFN)
    4. `architecture='duo_attention'`  — DuoAttention baseline (Section 9.1, Fig. 7)
    5. `architecture='titans'`         — Non-self-referential Titans baseline (Section 8.1, Eq. 76–78)
    6. `architecture='deltanet'`       — DeltaNet linear delta-rule baseline (Section 5, Eq. 66–67)
    7. `architecture='linear'`         — Linear Attention / RetNet Hebbian baseline (Section 5, Eq. 64–65)
    8. `architecture='lstm'`           — LSTM non-linear recurrent baseline (Section 9.5, Table 5)

    Supports both:
    - Outer-loop pre-training / fine-tuning (meta-learning initial memory states M_{square, 0} and theta_0^(f_l))
    - Online multi-timescale streaming / continual adaptation via Equation (71) & Equation (90).
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: Optional[int] = None,
        architecture: str = "hope",  # "hope" | "hope_attention" | "transformer"
        # CMS parameters
        cms_num_levels: int = 3,
        cms_chunk_sizes: Optional[List[int]] = None,
        cms_lowest_freq_chunk: int = 512,
        cms_learning_rates: Optional[List[float]] = None,
        cms_base_lr: float = 1e-3,
        cms_variant: str = "sequential",
        cms_inner_optimizer: str = "sgd",
        ffn_type: str = "swiglu",
        dropout: float = 0.0,
        tie_weights: bool = True,
        # Titans & Ablation parameters (Section 8 & Table 6)
        d_mem: Optional[int] = None,
        mem_chunk_size: int = 16,
        proj_chunk_size: int = 16,
        conv_kernel_size: int = 4,
        memory_arch: str = "mlp",
        max_inner_lr: float = 0.1,
        use_dgd: bool = True,
        use_momentum: bool = True,
        use_weight_decay: bool = True,
         use_cms: Optional[bool] = None,
        adaptive_k: bool = True,
        adaptive_v: bool = True,
        adaptive_q: bool = True,
        use_conv: bool = True,
        l2_norm_qk: bool = True,
        # Improved SA-CMS & Elastic-Anchor Titans options (baseline-cai-tien)
        elastic_anchor: bool = False,
        structure_aligned_cms: bool = False,
    ):
        super().__init__()
        valid_archs = (
            "hope",
            "hope_attention",
            "transformer",
            "duo_attention",
            "titans",
            "deltanet",
            "linear",
            "lstm",
        )
        if architecture not in valid_archs:
            raise ValueError(f"Unknown architecture: {architecture}. Supported: {valid_archs}")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff if d_ff is not None else int(8 * d_model / 3 / 64 + 1) * 64
        self.architecture = architecture

        mixer_map = {
            "hope": "titans",
            "titans": "titans_baseline",
            "hope_attention": "attention",
            "transformer": "attention",
            "duo_attention": "duo_attention",
            "deltanet": "deltanet",
            "linear": "linear",
            "lstm": "lstm",
        }
        mixer_type = mixer_map[architecture]
        enable_cms = use_cms if use_cms is not None else (architecture in ("hope", "hope_attention"))

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.layers = nn.ModuleList([
            HOPEBlock(
                d_model=d_model,
                d_ff=self.d_ff,
                n_heads=n_heads,
                mixer_type=mixer_type,
                use_cms=enable_cms,
                cms_num_levels=cms_num_levels,
                cms_chunk_sizes=cms_chunk_sizes,
                cms_lowest_freq_chunk=cms_lowest_freq_chunk,
                cms_learning_rates=cms_learning_rates,
                cms_base_lr=cms_base_lr,
                cms_variant=cms_variant,
                cms_inner_optimizer=cms_inner_optimizer,
                ffn_type=ffn_type,
                dropout=dropout,
                d_mem=d_mem,
                mem_chunk_size=mem_chunk_size,
                proj_chunk_size=proj_chunk_size,
                conv_kernel_size=conv_kernel_size,
                memory_arch=memory_arch,
                max_inner_lr=max_inner_lr,
                use_dgd=use_dgd,
                use_momentum=use_momentum,
                use_weight_decay=use_weight_decay,
                adaptive_k=adaptive_k,
                adaptive_v=adaptive_v,
                adaptive_q=adaptive_q,
                use_conv=use_conv,
                l2_norm_qk=l2_norm_qk,
                elastic_anchor=elastic_anchor,
                structure_aligned_cms=structure_aligned_cms,
            )
            for _ in range(n_layers)
        ])

        self.final_norm = make_rmsnorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_parameters()
        self.sync_cms_initial_states()

    def _init_parameters(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "eta_head" in name or "alpha_head" in name:
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def sync_cms_initial_states(self) -> None:
        """Saves current CMS weights across all layers as theta_0 (call after outer-loop training)."""
        for layer in self.layers:
            if layer.cms is not None:
                layer.cms.save_initial_state()

    def load_state_dict(self, state_dict, strict: bool = True, *args, **kwargs):
        res = super().load_state_dict(state_dict, strict=strict, *args, **kwargs)
        self.sync_cms_initial_states()
        return res

    def reset_memories(self) -> None:
        """Resets all CMS blocks across all layers back to theta_0."""
        for layer in self.layers:
            layer.reset_memory()

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        cms_params = sum(
            p.numel() for layer in self.layers if layer.cms is not None for p in layer.cms.parameters()
        )
        return {"total": total, "cms": cms_params, "non_cms": total - cms_params}

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        layer_states: Optional[List[Any]] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Any]]]:
        """
        Args:
            input_ids: (B, T) token indices.
            targets: Optional (B, T) aligned next-token targets (or unshifted labels if same shape;
                     caller passes exact next-token targets `ids[:, 1:]` paired with `ids[:, :-1]`).
            layer_states: Optional list of per-layer Titans fast-weight dicts or Attention KV-caches.
            persist_state: If True, returns detached updated per-layer states for streaming.
        """
        x = self.emb_drop(self.tok_emb(input_ids))
        new_states: Optional[List[Any]] = [] if persist_state else None

        for idx, layer in enumerate(self.layers):
            st = layer_states[idx] if layer_states is not None else None
            x, updated_st = layer(x, mixer_state=st, persist_state=persist_state)
            if persist_state and new_states is not None:
                new_states.append(updated_st)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            flat_targets = targets.reshape(-1)
            if bool((flat_targets != -100).any().item()):
                loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    flat_targets,
                    ignore_index=-100,
                )
            else:
                loss = logits.sum() * 0.0

        return logits, loss, new_states

    def stream_sequence_online(
        self,
        token_ids: torch.Tensor,
        step_chunk_size: int = 16,
        update_cms: bool = True,
        reset_before: bool = True,
        flush_remainder: bool = False,
    ) -> Dict[str, Any]:
        """
        Streams a token sequence `(1, L)` or `(B, L)` through the model in chunks of `step_chunk_size`:
        - Maintains continuous Titans fast-weight state OR Attention KV-cache across chunks!
        - Accumulates NTP loss gradients and updates CMS levels strictly at their scheduled
          chunk multiples `C^(l)` according to Equation (71)!
        """
        if reset_before:
            self.reset_memories()

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)

        seq_len = token_ids.shape[1]
        if seq_len < 2:
            return {"avg_loss": 0.0, "perplexity": 1.0, "tokens_processed": 0, "layer_updates": {}}

        layer_states: Optional[List[Any]] = None
        total_nll = 0.0
        total_toks = 0
        updates_per_layer: Dict[int, List[int]] = {
            i: [0] * (self.layers[i].cms.num_levels if self.layers[i].cms is not None else 0)
            for i in range(self.n_layers)
        }

        for start in range(0, seq_len - 1, step_chunk_size):
            end = min(start + step_chunk_size, seq_len - 1)
            inp = token_ids[:, start:end]
            tgt = token_ids[:, start + 1 : end + 1]
            n_toks = inp.shape[1]

            is_last_chunk = (end >= seq_len - 1)

            if update_cms and any(layer.cms is not None for layer in self.layers):
                logits, loss, layer_states = self.forward(
                    inp, targets=tgt, layer_states=layer_states, persist_state=True
                )
                total_nll += loss.item() * n_toks
                total_toks += n_toks

                # Trigger exact Equation (71) accumulation + conditional update across all layers
                cms_layers = [idx for idx, lyr in enumerate(self.layers) if lyr.cms is not None]
                for c_pos, lyr_idx in enumerate(cms_layers):
                    retain = c_pos < (len(cms_layers) - 1)
                    updated_lvls = self.layers[lyr_idx].cms.accumulate_and_step(
                        chunk_mean_loss=loss,
                        num_tokens=n_toks,
                        retain_graph=retain,
                        allow_partial_flush=(flush_remainder and is_last_chunk),
                    )
                    for lvl in updated_lvls:
                        updates_per_layer[lyr_idx][lvl] += 1
            else:
                with torch.no_grad():
                    logits, loss, layer_states = self.forward(
                        inp, targets=tgt, layer_states=layer_states, persist_state=True
                    )
                    total_nll += loss.item() * n_toks
                    total_toks += n_toks

        avg_loss = total_nll / max(1, total_toks)
        ppl = math.exp(min(avg_loss, 20.0))
        return {
            "avg_loss": avg_loss,
            "perplexity": ppl,
            "tokens_processed": total_toks,
            "layer_states": layer_states,
            "updates_per_layer": updates_per_layer,
        }
