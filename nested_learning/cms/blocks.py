"""
Feed-Forward Memory Blocks for Continuum Memory System (CMS).
Supports both Standard 2-layer MLP (Section 2, Eq. 89) and SwiGLU MLP (Section 3.2 page 12, Llama-3 / SmolLM2)
for exact Ad-hoc Level Stacking from pre-trained Transformer backbones (Section 7.3, page 29–30).
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardFFN(nn.Module):
    """
     pure 2-layer Feed-Forward transformation: W_2(sigma(W_1(x))).
    (Residual connection is managed cleanly by the enclosing CMS chain or Transformer block
    so there is never a double-residual bug.)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        activation: str = "silu",
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = nn.Linear(d_model, d_ff, bias=bias)
        self.w2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if activation == "silu":
            self.act = nn.SiLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(self.act(self.w1(x))))


class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network (Shazeer 2020; referenced in Paper Section 3.2 page 12):
        FFN(x) = down_proj( SiLU(gate_proj(x)) * up_proj(x) )
    Matches Llama-3 (3B/8B) and SmolLM2 architectures verbatim for exact weight copying in Section 7.3.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        bias: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))

    @torch.no_grad()
    def copy_from_hf_mlp(self, hf_mlp: nn.Module, down_scale: float = 1.0) -> None:
        """
        Copies weights directly from a HuggingFace LlamaMLP / SmolLM2 MLP module (Section 7.3).
        `down_scale` allows scaling `down_proj` (e.g. 1/k) when stacking k copies of a single
        pre-trained MLP sequentially so the initial forward pass matches the base model at eta -> 0.
        """
        self.gate_proj.weight.copy_(hf_mlp.gate_proj.weight.data)
        self.up_proj.weight.copy_(hf_mlp.up_proj.weight.data)
        self.down_proj.weight.copy_(hf_mlp.down_proj.weight.data * down_scale)
        if self.gate_proj.bias is not None and getattr(hf_mlp.gate_proj, "bias", None) is not None:
            self.gate_proj.bias.copy_(hf_mlp.gate_proj.bias.data)
        if self.up_proj.bias is not None and getattr(hf_mlp.up_proj, "bias", None) is not None:
            self.up_proj.bias.copy_(hf_mlp.up_proj.bias.data)
        if self.down_proj.bias is not None and getattr(hf_mlp.down_proj, "bias", None) is not None:
            self.down_proj.bias.copy_(hf_mlp.down_proj.bias.data * down_scale)


class _FallbackRMSNorm(nn.Module):
    """Weight-only RMSNorm fallback for PyTorch < 2.4 (matches nn.RMSNorm with zero bias parameter)."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


def make_rmsnorm(d_model: int) -> nn.Module:
    return nn.RMSNorm(d_model) if hasattr(nn, "RMSNorm") else _FallbackRMSNorm(d_model)


class ResidualMLPBlock(nn.Module):
    """
    Single MLP memory level M^(f_l)(x) = x + FFN^(f_l)(Norm(x)) (or without internal norm if pre-normed).
    Corresponds to Paper Section 2 (page 6) & Equation (89)/(91):
        M(x) = x + W_1 sigma(W_2 x)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        ffn_type: str = "swiglu",  # "swiglu" | "standard"
        activation: str = "silu",
        bias: bool = False,
        dropout: float = 0.0,
        use_norm: bool = True,
    ):
        super().__init__()
        self.use_norm = use_norm
        self.norm = make_rmsnorm(d_model) if use_norm else nn.Identity()

        if ffn_type == "swiglu":
            self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, bias=bias, dropout=dropout)
        elif ffn_type == "standard":
            self.ffn = StandardFFN(
                d_model=d_model, d_ff=d_ff, activation=activation, bias=bias, dropout=dropout
            )
        else:
            raise ValueError(f"Unknown ffn_type: {ffn_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))
