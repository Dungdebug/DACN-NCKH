"""
Ad-hoc Level Stacking for Pre-Trained Transformer Models (Hope-Attention on Llama-3 / SmolLM2).
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 7.3: "Ad-hoc Level Stacking: Initializing CMS with Pre-Trained Models" (pages 29–30)
      MLP_0^(f_i)(.) = MLP_{pre-trained_i}(.)
- Section 9.1: "Hope: Continual Learning and Long Context Understanding" (pages 34–36, Figure 6 & Figure 7)

Supports BOTH:
- Small GPU Preset: `HuggingFaceTB/SmolLM2-135M` (fits comfortably on 4GB VRAM Laptop GPUs)
- Exact Paper Preset: `meta-llama/Llama-3.2-3B` and `meta-llama/Llama-3.1-8B`
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.cms.continuum_memory import ContinuumMemorySystem


class _LayerFFNToCMSWrapper(nn.Module):
    """
    Replaces a HuggingFace Llama/SmolLM2 decoder layer's `mlp` module in-place with a
    multi-level `ContinuumMemorySystem` initialized directly from the pre-trained SwiGLU weights.

    Note on LlamaDecoderLayer forward contract:
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)   <-- THIS WRAPPER
        hidden_states = residual + hidden_states

    - When `cms.variant == 'independent'` (Eq. 74):
      `cms(normed_x)` computes `sum_i softmax(g)_i * SwiGLU^(f_i)(normed_x)`, which at `eta -> 0`
      is 100% bit-identical to `orig_mlp(normed_x)`!
    - When `cms.variant in ('sequential', 'nested')` (Eq. 70):
      Level 0 operates directly on `normed_x` (with `down_proj` scaled by `1/k`), and subsequent levels
      refine `normed_x + sum_{j < l} delta_j` through their RMSNorm + SwiGLU^(f_l) (`down_proj` scaled by `1/k`),
      returning the combined delta `sum_{l=1}^k delta_l` to be added to `residual` by `LlamaDecoderLayer`.
      At `num_levels == 1` and `eta -> 0`, this is ALSO 100% bit-identical to `orig_mlp(normed_x)`!
    """

    def __init__(
        self,
        orig_mlp: nn.Module,
        post_attn_norm: nn.Module,
        d_model: int,
        d_ff: int,
        num_levels: int,
        chunk_sizes: Optional[List[int]],
        lowest_freq_chunk: int,
        learning_rates: Optional[List[float]],
        base_lr: float,
        variant: str,
        inner_optimizer: str,
    ):
        super().__init__()
        self.cms = ContinuumMemorySystem(
            d_model=d_model,
            d_ff=d_ff,
            num_levels=num_levels,
            chunk_sizes=chunk_sizes,
            lowest_freq_chunk=lowest_freq_chunk,
            learning_rates=learning_rates,
            base_lr=base_lr,
            variant=variant,
            ffn_type="swiglu",
            bias=getattr(orig_mlp.down_proj, "bias", None) is not None,
            inner_optimizer=inner_optimizer,
        )
        # Move CMS to exact device & dtype of orig_mlp before copying pre-trained weights
        ref_param = next(orig_mlp.parameters())
        self.cms.to(device=ref_param.device, dtype=ref_param.dtype)
        self.cms.initialize_from_pretrained_hf_mlp(orig_mlp, hf_post_attn_norm=post_attn_norm)

        # In sequential/nested mode inside LlamaDecoderLayer, block 0 receives already-normed input
        # from `layer.post_attention_layernorm`, so disable redundant norm on block 0!
        if variant in ("sequential", "nested") and len(self.cms.blocks) > 0:
            self.cms.blocks[0].norm = nn.Identity()
            self.cms.save_initial_state()

    def forward(self, normed_x: torch.Tensor) -> torch.Tensor:
        if self.cms.variant == "independent":
            return self.cms(normed_x)
        else:
            # Return pure FFN delta over sequential chain so LlamaDecoderLayer adds `residual + delta` once!
            curr = normed_x
            total_delta = torch.zeros_like(normed_x)
            for l_idx, block in enumerate(self.cms.blocks):
                if self.cms.inner_optimizer == "dgd" and self.cms.training:
                    self.cms._capture_block_inputs(l_idx, block, curr)
                delta = block.ffn(block.norm(curr))
                total_delta = total_delta + delta
                curr = curr + delta
            return total_delta


class PretrainedCMSLanguageModel(nn.Module):
    """
    Adapts a pre-trained HuggingFace CausalLM (e.g., SmolLM2-135M, Llama-3.2-3B, Llama-3.1-8B)
    into Hope-Attention by replacing decoder layers' MLP blocks with ContinuumMemorySystem
    initialized from the pre-trained MLP weights (Section 7.3 & Section 9.1).
    """

    def __init__(
        self,
        model_name_or_path: str = "HuggingFaceTB/SmolLM2-135M",
        num_levels: int = 3,
        chunk_sizes: Optional[List[int]] = None,
        lowest_freq_chunk: int = 512,
        learning_rates: Optional[List[float]] = None,
        base_lr: float = 1e-3,
        cms_variant: str = "independent",  # "independent" (exact bit-identical at k>=1) | "sequential" | "nested"
        inner_optimizer: str = "sgd",
        adapted_layers: Union[str, Sequence[int]] = "all",  # "all" | "top_half" | list of layer indices
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.num_levels = num_levels
        self.cms_variant = cms_variant

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device_obj = torch.device(resolved_device)
        if torch_dtype is None:
            # FP32 gives clean online gradient updates on small models; BF16/FP16 for multi-billion models
            torch_dtype = torch.float32 if "135M" in model_name_or_path else torch.float16
        self.torch_dtype = torch_dtype

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.backbone = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
                local_files_only=True,
            ).to(self.device_obj)
        except Exception:
            self.backbone = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype,
            ).to(self.device_obj)

        # Freeze non-CMS parameters (attention, embeddings, norms, lm_head) during online CMS updates
        for p in self.backbone.parameters():
            p.requires_grad = False

        decoder_layers = self.backbone.model.layers
        n_total_layers = len(decoder_layers)
        d_model = self.backbone.config.hidden_size
        d_ff = self.backbone.config.intermediate_size
        self.vocab_size = self.backbone.config.vocab_size

        if adapted_layers == "all":
            target_indices = list(range(n_total_layers))
        elif adapted_layers == "top_half":
            target_indices = list(range(n_total_layers // 2, n_total_layers))
        elif isinstance(adapted_layers, Sequence):
            target_indices = [int(i) for i in adapted_layers]
        else:
            raise ValueError(f"Invalid adapted_layers: {adapted_layers}")

        self.adapted_layer_indices: List[int] = target_indices

        # Replace `layer.mlp` in-place with Section 7.3 pre-trained initialized CMS!
        for idx in self.adapted_layer_indices:
            layer = decoder_layers[idx]
            orig_mlp = layer.mlp
            post_norm = layer.post_attention_layernorm
            wrapper = _LayerFFNToCMSWrapper(
                orig_mlp=orig_mlp,
                post_attn_norm=post_norm,
                d_model=d_model,
                d_ff=d_ff,
                num_levels=num_levels,
                chunk_sizes=chunk_sizes,
                lowest_freq_chunk=lowest_freq_chunk,
                learning_rates=learning_rates,
                base_lr=base_lr,
                variant=cms_variant,
                inner_optimizer=inner_optimizer,
            )
            layer.mlp = wrapper

    def get_cms_modules(self) -> List[ContinuumMemorySystem]:
        decoder_layers = self.backbone.model.layers
        return [decoder_layers[i].mlp.cms for i in self.adapted_layer_indices]

    def get_cms_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for cms in self.get_cms_modules():
            params.extend(list(cms.parameters()))
        return params

    def reset_memories(self) -> None:
        """Resets every adapted layer's CMS back to its pre-trained initial state MLP_0^(f_l)."""
        for cms in self.get_cms_modules():
            cms.reset_memory()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        input_ids = input_ids.to(self.device_obj)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device_obj)

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=True,
        )
        logits = outputs.logits

        loss = None
        if targets is not None:
            targets = targets.to(self.device_obj)
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss, outputs.past_key_values if use_cache else None

    @staticmethod
    def _detach_past_key_values(past_kv: Any) -> Any:
        """Detaches KV-cache tensors across chunks so autograd only backpropagates within current chunk."""
        if past_kv is None:
            return None
        if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
            for i in range(len(past_kv.key_cache)):
                past_kv.key_cache[i] = past_kv.key_cache[i].detach()
                past_kv.value_cache[i] = past_kv.value_cache[i].detach()
            return past_kv
        if isinstance(past_kv, tuple):
            return tuple(
                tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in layer_kv)
                for layer_kv in past_kv
            )
        return past_kv

    def stream_context_online(
        self,
        token_ids: torch.Tensor,
        step_chunk_size: int = 32,
        update_cms: bool = True,
        reset_before: bool = True,
        flush_remainder: bool = False,
    ) -> Dict[str, Any]:
        """
        Streams a long sequence through the pre-trained model in chunks of `step_chunk_size`,
        maintaining full causal KV-cache across chunks while executing exact Equation (71)
        multi-timescale CMS updates across all adapted layers!
        """
        if reset_before:
            self.reset_memories()

        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        token_ids = token_ids.to(self.device_obj)

        seq_len = token_ids.shape[1]
        if seq_len < 2:
            return {"avg_loss": 0.0, "perplexity": 1.0, "tokens_processed": 0}

        cms_list = self.get_cms_modules()
        for p in self.get_cms_parameters():
            p.requires_grad_(update_cms)

        past_kv = None
        total_nll = 0.0
        total_toks = 0
        total_updates_per_level = [0] * self.num_levels

        for start in range(0, seq_len - 1, step_chunk_size):
            end = min(start + step_chunk_size, seq_len - 1)
            inp = token_ids[:, start:end]
            tgt = token_ids[:, start + 1 : end + 1]
            n_toks = inp.shape[1]
            is_last = (end >= seq_len - 1)

            if update_cms and any(c.learning_rates[l] > 0.0 for c in cms_list for l in range(c.num_levels)):
                logits, loss, past_kv = self.forward(
                    inp, targets=tgt, past_key_values=past_kv, use_cache=True
                )
                past_kv = self._detach_past_key_values(past_kv)
                total_nll += loss.item() * n_toks
                total_toks += n_toks

                for idx_c, cms in enumerate(cms_list):
                    retain = idx_c < (len(cms_list) - 1)
                    updated = cms.accumulate_and_step(
                        chunk_mean_loss=loss,
                        num_tokens=n_toks,
                        retain_graph=retain,
                        allow_partial_flush=(flush_remainder and is_last),
                    )
                    for lvl in updated:
                        total_updates_per_level[lvl] += 1
            else:
                with torch.no_grad():
                    logits, loss, past_kv = self.forward(
                        inp, targets=tgt, past_key_values=past_kv, use_cache=True
                    )
                    total_nll += loss.item() * n_toks
                    total_toks += n_toks

        avg_loss = total_nll / max(1, total_toks)
        ppl = math.exp(min(avg_loss, 20.0))
        return {
            "avg_loss": avg_loss,
            "perplexity": ppl,
            "tokens_processed": total_toks,
            "past_key_values": past_kv,
            "total_updates_per_level": total_updates_per_level,
        }
