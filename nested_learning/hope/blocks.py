"""
HOPE and Hope-Attention Neural Learning Module Blocks.
Paper Reference: Nested Learning (arXiv:2512.24695v1)
- Section 8.3: "Hope Neural Learning Module" (Equations 94–97 & Figure 5)
- Section 8.3: "Hope-Attention" (Replacing Self-Modifying Titans with Softmax Global Attention)
"""

from typing import Any, Dict, Optional, Tuple, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from nested_learning.cms.blocks import ResidualMLPBlock
from nested_learning.cms.continuum_memory import ContinuumMemorySystem
from nested_learning.cms.structure_aligned_cms import StructureAlignedCMS
from nested_learning.titans.self_referential_titans import DeepSelfReferentialTitans


def _apply_rotary_emb(x: torch.Tensor, start_pos: int = 0, base: float = 10000.0) -> torch.Tensor:
    """Applies standard Rotary Positional Embedding (RoPE) to (B, H, T, head_dim)."""
    B, H, T, D = x.shape
    half = D // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half))
    )
    positions = torch.arange(start_pos, start_pos + T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, half)
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)

    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    if 2 * half < D:
        return torch.cat([out1, out2, x[..., 2 * half :]], dim=-1)
    return torch.cat([out1, out2], dim=-1)


class CausalSoftmaxAttention(nn.Module):
    """
    Causal Global Softmax Attention with RoPE and KV-cache support.
    Used in Hope-Attention (Section 8.3) and Transformer++ baseline (Section 5, Eq. 62).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.0,
        l2_norm_qk: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.l2_norm_qk = l2_norm_qk
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        persist_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.l2_norm_qk:
            q = F.normalize(q, p=2, dim=-1, eps=1e-6) * math.sqrt(self.head_dim)
            k = F.normalize(k, p=2, dim=-1, eps=1e-6)

        q = _apply_rotary_emb(q, start_pos=past_len)
        k = _apply_rotary_emb(k, start_pos=past_len)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        new_cache = (k.detach(), v.detach()) if persist_cache else None

        total_len = k.shape[2]
        if past_len == 0:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Causal mask accounting for cached prefix of length past_len
            q_idx = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
            k_idx = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            causal_mask = k_idx <= q_idx  # (T, total_len)
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=causal_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out), new_cache


class HOPEBlock(nn.Module):
    """
    Unified HOPE / Hope-Attention / Transformer++ Block (Section 8.3, Equations 94–97 & Figure 5).

    Modes:
    - `mixer_type='titans'` + `use_cms=True`: Full HOPE block (Self-Modifying Titans + CMS)
    - `mixer_type='titans_baseline'` + `use_cms=False`: Standard non-self-referential Titans baseline (Eq. 76–78)
    - `mixer_type='attention'` + `use_cms=True`: Hope-Attention block (Softmax Global Attention + CMS)
    - `mixer_type='attention'` + `use_cms=False`: Standard Transformer++ block (Attention + static SwiGLU)
    - `mixer_type='duo_attention'` + `use_cms=False`: DuoAttention baseline (Section 9.1, Fig. 7)
    - `mixer_type='linear'` + `use_cms=False`: Linear Attention / RetNet baseline (Section 5, Eq. 64–65)
    - `mixer_type='deltanet'` + `use_cms=False`: DeltaNet baseline (Section 5, Eq. 66–67)
    - `mixer_type='lstm'` + `use_cms=False`: LSTM baseline (Section 9.5, Table 5)
    - `mixer_type='titans'` + `use_cms=False`: Table 6 Ablation ("HOPE w/o CMS")
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int = 4,
        mixer_type: str = "titans",  # "titans" | "attention"
        # CMS settings
        use_cms: bool = True,
        cms_num_levels: int = 3,
        cms_chunk_sizes: Optional[List[int]] = None,
        cms_lowest_freq_chunk: int = 512,
        cms_learning_rates: Optional[List[float]] = None,
        cms_base_lr: float = 1e-3,
        cms_variant: str = "sequential",  # "sequential" | "independent" | "nested"
        cms_inner_optimizer: str = "sgd",
        ffn_type: str = "swiglu",
        dropout: float = 0.0,
        # Self-Referential Titans settings & Table 6 ablations
        d_mem: Optional[int] = None,
        mem_chunk_size: int = 16,
        proj_chunk_size: int = 16,
        conv_kernel_size: int = 4,
        memory_arch: str = "mlp",
        max_inner_lr: float = 0.1,
        use_dgd: bool = True,
        use_momentum: bool = True,
        use_weight_decay: bool = True,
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
        self.d_model = d_model
        self.mixer_type = mixer_type
        self.use_cms = use_cms

        NormCls = nn.RMSNorm if hasattr(nn, "RMSNorm") else nn.LayerNorm
        self.pre_mixer_norm = NormCls(d_model)

        if mixer_type in ("titans", "titans_baseline"):
            self.mixer = DeepSelfReferentialTitans(
                d_model=d_model,
                d_mem=d_mem,
                mem_chunk_size=mem_chunk_size,
                proj_chunk_size=proj_chunk_size,
                conv_kernel_size=conv_kernel_size,
                memory_arch=memory_arch,
                max_inner_lr=max_inner_lr,
                self_referential=(mixer_type == "titans"),
                use_dgd=use_dgd,
                use_momentum=use_momentum,
                use_weight_decay=use_weight_decay,
                adaptive_k=adaptive_k,
                adaptive_v=adaptive_v,
                adaptive_q=adaptive_q,
                use_conv=use_conv,
                l2_norm_qk=l2_norm_qk,
                elastic_anchor=elastic_anchor,
                dropout=dropout,
            )
        elif mixer_type == "attention":
            self.mixer = CausalSoftmaxAttention(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
                l2_norm_qk=False,
            )
        elif mixer_type == "duo_attention":
            from nested_learning.hope.baselines import DuoAttentionMixer
            self.mixer = DuoAttentionMixer(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
            )
        elif mixer_type == "linear":
            from nested_learning.hope.baselines import LinearAttentionMixer
            self.mixer = LinearAttentionMixer(d_model=d_model, n_heads=n_heads)
        elif mixer_type == "deltanet":
            from nested_learning.hope.baselines import DeltaNetMixer
            self.mixer = DeltaNetMixer(d_model=d_model, n_heads=n_heads)
        elif mixer_type == "lstm":
            from nested_learning.hope.baselines import LSTMSequenceMixer
            self.mixer = LSTMSequenceMixer(d_model=d_model)
        else:
            raise ValueError(f"Unknown mixer_type: {mixer_type}")

        if use_cms:
            CMSCls = StructureAlignedCMS if structure_aligned_cms else ContinuumMemorySystem
            self.cms = CMSCls(
                d_model=d_model,
                d_ff=d_ff,
                num_levels=cms_num_levels,
                chunk_sizes=cms_chunk_sizes,
                lowest_freq_chunk=cms_lowest_freq_chunk,
                learning_rates=cms_learning_rates,
                base_lr=cms_base_lr,
                variant=cms_variant,
                ffn_type=ffn_type,
                dropout=0.0 if structure_aligned_cms else dropout,
                inner_optimizer=cms_inner_optimizer,
            )
            self.post_mixer_norm = NormCls(d_model) if cms_variant == "independent" else None
            self.static_ffn = None
        else:
            self.cms = None
            self.post_mixer_norm = None
            self.static_ffn = ResidualMLPBlock(
                d_model=d_model,
                d_ff=d_ff,
                ffn_type=ffn_type,
                dropout=dropout,
                use_norm=True,
            )

    def forward(
        self,
        x: torch.Tensor,
        mixer_state: Optional[Any] = None,
        persist_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        # 1. Sequence Mixer (Self-Referential Titans Eq. 94–96 OR Softmax Attention OR Paper Baselines)
        normed_x = self.pre_mixer_norm(x)
        if self.mixer_type in ("attention", "duo_attention"):
            mixer_out, new_state = self.mixer(
                normed_x, kv_cache=mixer_state, persist_cache=persist_state
            )
        else:
            mixer_out, new_state = self.mixer(
                normed_x, state=mixer_state, persist_state=persist_state
            )
        x = x + mixer_out

        # 2. Continuum Memory System (Equation 97 & Equations 70 / 74)
        if self.use_cms and self.cms is not None:
            if self.cms.variant == "independent":
                x = x + self.cms(self.post_mixer_norm(x))
            else:
                # Sequential / Nested CMS already applies per-level residual blocks cleanly
                x = self.cms(x)
        else:
            x = self.static_ffn(x)

        return x, new_state

    def reset_memory(self) -> None:
        if self.cms is not None:
            self.cms.reset_memory()
