"""
Struct-HOPE AI v8.0 — Unified Token-Level Interaction & Cross-Attention Neural Suite
(100% Homegrown PyTorch, Zero-LLM, GTX 1650 Ti 4 GB VRAM Safe).

Solves both structural bottlenecks diagnosed in v7.1:
  1. Breaks the 384-d mean-pooling 256x compression bottleneck via cached FP16
     Bi-Contextual Token States + Salience-Weighted ColBERT MaxSim (`Head 7A`, ~1 ms CUDA).
  2. Breaks Struct-HOPE's unidirectional CausalSelfAttention right-context blindness via
     a shared Bidirectional Self-Attention Adapter (`BiContextualAdapter`) + 2-Layer
     Bidirectional Q<->P Cross-Attention (`Head 7B`, ~5-8 ms CUDA) feeding:
       - `EvidenceSufficiencyHeadV4` (`Head 3 v4`: 6-signal sufficiency & entity/attr OOS)
       - `MultiSpanPointerHeadV2`    (`Head 5 v2`: Biaffine Start/End + Null-Span + BIO Multi-Span)
       - `ClauseEntailmentHeadV6`    (`Head 6 v6`: Clause-Level NLI with ablatable structural skip)

Total size: ~0.95M parameters (~3.8 MB checkpoint), trained strictly on frozen
`Struct-HOPE VI50-SFT` token hidden states with zero benchmark leakage.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SUFFICIENCY_SIGNALS: Tuple[str, ...] = (
    "p_relevant",
    "p_entity",
    "p_attribute",
    "p_compatible",
    "p_answerable",
    "p_bridge",
)
MAXSIM_STAT_DIM = 6
BIO_O, BIO_B, BIO_I = 0, 1, 2


class BiContextualAdapter(nn.Module):
    """
    1-Layer Bidirectional Self-Attention Adapter (384 -> 128) atop frozen Struct-HOPE token states.
    Restores right-context visibility while remaining 100% bi-encoder cacheable for passages!
    """

    def __init__(self, embed_dim: int = 384, d_model: int = 128, n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.d_model = int(d_model)
        self.in_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        hidden: [B, L, 384], mask: [B, L] (1=valid, 0=pad) -> [B, L, 128]
        """
        x = self.in_proj(hidden)
        key_pad = ~(mask.bool())
        # Guard against all-pad rows so MultiheadAttention never emits NaN
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_pad, need_weights=False)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.ffn(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class SalienceMaxSimHead(nn.Module):
    """
    Head 7A: Salience-Weighted Token-Level Late Interaction (ColBERT-style MaxSim, d=64).
    Produces scalar `maxsim_score` + 6-d token-alignment statistics catching entity/attribute mismatches.
    """

    def __init__(self, d_model: int = 128, proj_dim: int = 64):
        super().__init__()
        self.d_model = int(d_model)
        self.proj_dim = int(proj_dim)
        self.q_proj = nn.Linear(d_model, proj_dim, bias=False)
        self.p_proj = nn.Linear(d_model, proj_dim, bias=False)
        self.q_salience = nn.Linear(d_model, 1)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))

    def project_query(self, q_ctx: torch.Tensor, q_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_64 = F.normalize(self.q_proj(q_ctx), p=2, dim=-1)
        raw_w = self.q_salience(q_ctx).squeeze(-1)  # [B, L_q]
        raw_w = raw_w.masked_fill(~q_mask.bool(), -1e4)
        w = torch.softmax(raw_w, dim=-1) * q_mask.to(q_ctx.dtype)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return q_64, w

    def project_passage(self, p_ctx: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.p_proj(p_ctx), p=2, dim=-1)

    def score_projected(
        self,
        q_64: torch.Tensor,
        q_w: torch.Tensor,
        q_mask: torch.Tensor,
        p_64: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        q_64: [B, L_q, 64], q_w: [B, L_q], q_mask: [B, L_q]
        p_64: [B, L_p, 64], p_mask: [B, L_p]
        Returns: (weighted_maxsim [B], maxsim_stats [B, 6], per_q_max [B, L_q])
        """
        sim = torch.bmm(q_64, p_64.transpose(1, 2))  # [B, L_q, L_p]
        p_pad = ~p_mask.bool()
        all_p_pad = p_pad.all(dim=1)
        if all_p_pad.any():
            p_pad = p_pad.clone()
            p_pad[all_p_pad, 0] = False
        sim = sim.masked_fill(p_pad.unsqueeze(1), -1e4)
        per_q_max = sim.amax(dim=-1)  # [B, L_q]
        q_valid = q_mask.bool()
        per_q_clean = torch.where(q_valid, per_q_max, torch.zeros_like(per_q_max))

        weighted_maxsim = (per_q_clean * q_w).sum(dim=-1)
        q_counts = q_valid.sum(dim=-1).clamp(min=1).to(q_64.dtype)
        mean_maxsim = per_q_clean.sum(dim=-1) / q_counts

        # Fully vectorized GPU stats (zero Python loop, zero CUDA sync!)
        masked_high = torch.where(q_valid, per_q_max, torch.full_like(per_q_max, 2.0))
        sorted_v, _ = torch.sort(masked_high, dim=-1)  # valid tokens first in ascending order
        q_has_valid = q_valid.any(dim=-1)
        n_valid = q_valid.sum(dim=-1).clamp(min=1)  # [B]
        idx_p10 = ((n_valid - 1).to(torch.float32) * 0.10).long().clamp(min=0)
        idx_p25 = ((n_valid - 1).to(torch.float32) * 0.25).long().clamp(min=0)
        b_arange = torch.arange(q_64.shape[0], device=q_64.device)
        p10 = torch.where(q_has_valid, sorted_v[b_arange, idx_p10], torch.zeros_like(mean_maxsim))
        p25 = torch.where(q_has_valid, sorted_v[b_arange, idx_p25], torch.zeros_like(mean_maxsim))
        # Salient min: min match among tokens with salience >= median valid weight
        w_med = q_w.sum(dim=-1, keepdim=True) / q_counts.unsqueeze(-1)
        sal_mask = q_valid & (q_w >= w_med * 0.90)
        # Fallback to all valid tokens if sal_mask empty for any row
        sal_mask = torch.where(sal_mask.any(dim=-1, keepdim=True), sal_mask, q_valid)
        min_sal = torch.where(sal_mask, per_q_max, torch.full_like(per_q_max, 2.0)).amin(dim=-1)
        min_sal = torch.where(q_valid.any(dim=-1), min_sal, torch.zeros_like(min_sal))
        low_frac = ((per_q_max < 0.35) & q_valid).to(q_64.dtype).sum(dim=-1) / q_counts
        stats = torch.stack([weighted_maxsim, mean_maxsim, min_sal, p10, p25, low_frac], dim=-1)  # [B, 6]
        return weighted_maxsim, stats, per_q_clean

    def forward(
        self,
        q_ctx: torch.Tensor,
        q_mask: torch.Tensor,
        p_ctx: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_64, q_w = self.project_query(q_ctx, q_mask)
        p_64 = self.project_passage(p_ctx)
        return self.score_projected(q_64, q_w, q_mask, p_64, p_mask)


class _CrossAttnLayer(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.p2q_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.q2p_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.p_norm1 = nn.LayerNorm(d_model)
        self.q_norm1 = nn.LayerNorm(d_model)
        self.p_ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model), nn.Dropout(dropout)
        )
        self.q_ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model), nn.Dropout(dropout)
        )
        self.p_norm2 = nn.LayerNorm(d_model)
        self.q_norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        q_mask: torch.Tensor,
        p: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_kpad = ~(q_mask.bool())
        p_kpad = ~(p_mask.bool())
        if q_kpad.all(dim=1).any():
            q_kpad = q_kpad.clone()
            q_kpad[q_kpad.all(dim=1), 0] = False
        if p_kpad.all(dim=1).any():
            p_kpad = p_kpad.clone()
            p_kpad[p_kpad.all(dim=1), 0] = False

        p_att, _ = self.p2q_attn(p, q, q, key_padding_mask=q_kpad, need_weights=False)
        q_att, _ = self.q2p_attn(q, p, p, key_padding_mask=p_kpad, need_weights=False)

        p_new = self.p_norm1(p + self.drop(p_att))
        p_new = self.p_norm2(p_new + self.p_ffn(p_new)) * p_mask.unsqueeze(-1).to(p.dtype)

        q_new = self.q_norm1(q + self.drop(q_att))
        q_new = self.q_norm2(q_new + self.q_ffn(q_new)) * q_mask.unsqueeze(-1).to(q.dtype)
        return q_new, p_new


class BidirectionalCrossAttentionHead(nn.Module):
    """Head 7B: 2-Layer Bidirectional Q<->P Cross-Attention Pair Encoder (d=128)."""

    def __init__(self, d_model: int = 128, n_layers: int = 2, n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.layers = nn.ModuleList(
            [_CrossAttnLayer(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim, dropout=dropout) for _ in range(n_layers)]
        )

    def forward(
        self,
        q_ctx: torch.Tensor,
        q_mask: torch.Tensor,
        p_ctx: torch.Tensor,
        p_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q, p = q_ctx, p_ctx
        for layer in self.layers:
            q, p = layer(q, q_mask, p, p_mask)
        return q, p


def _masked_mean_and_attn_pool(x: torch.Tensor, mask: torch.Tensor, attn_linear: nn.Linear) -> torch.Tensor:
    logits = attn_linear(x).squeeze(-1).masked_fill(~mask.bool(), -1e4)
    w = torch.softmax(logits, dim=-1) * mask.to(x.dtype)
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    return (x * w.unsqueeze(-1)).sum(dim=1)


class EvidenceSufficiencyHeadV4(nn.Module):
    """
    Head 3 v4: 6-Signal Evidence Sufficiency & Entity/Attribute OOS Verifier.
    Predicts `[p_relevant, p_entity, p_attribute, p_compatible, p_answerable, p_bridge]`.
    """

    def __init__(self, d_model: int = 128, lex_dim: int = 4, dropout: float = 0.20):
        super().__init__()
        self.q_pool = nn.Linear(d_model, 1)
        self.p_pool = nn.Linear(d_model, 1)
        in_dim = d_model * 4 + MAXSIM_STAT_DIM + int(lex_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, len(SUFFICIENCY_SIGNALS)),
        )
        self.temperature = nn.Parameter(torch.ones(len(SUFFICIENCY_SIGNALS), dtype=torch.float32))

    def forward(
        self,
        q_cross: torch.Tensor,
        q_mask: torch.Tensor,
        p_cross: torch.Tensor,
        p_mask: torch.Tensor,
        maxsim_stats: torch.Tensor,
        lex_feats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        qp = _masked_mean_and_attn_pool(q_cross, q_mask, self.q_pool)
        pp = _masked_mean_and_attn_pool(p_cross, p_mask, self.p_pool)
        feat = torch.cat([qp, pp, torch.abs(qp - pp), qp * pp, maxsim_stats, lex_feats], dim=-1)
        logits = self.mlp(feat)
        if apply_temperature:
            logits = logits / self.temperature.clamp(min=0.30, max=6.0)
        return logits


class MultiSpanPointerHeadV2(nn.Module):
    """
    Head 5 v2/v9: Query-Conditioned True Biaffine Start/End Span Matrix + Null-Span Abstention + BIO Multi-Span Tagger.
    Eliminates causal blindness via `P_cross` + 1-layer BiGRU and scores joint `(start, end)` span pairs
    explicitly via `h_start^T U h_end + s_i + e_j` (`use_biaffine=True`).
    """

    def __init__(self, d_model: int = 128, dropout: float = 0.25, use_biaffine: bool = False, biaffine_dim: int = 64):
        super().__init__()
        self.use_biaffine = bool(use_biaffine)
        self.biaffine_dim = int(biaffine_dim)
        self.q_pool = nn.Linear(d_model, 1)
        self.in_fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bigru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.start_head = nn.Linear(d_model, 1)
        self.end_head = nn.Linear(d_model, 1)
        if self.use_biaffine:
            self.start_proj = nn.Sequential(nn.Linear(d_model, biaffine_dim), nn.GELU(), nn.Dropout(dropout * 0.5))
            self.end_proj = nn.Sequential(nn.Linear(d_model, biaffine_dim), nn.GELU(), nn.Dropout(dropout * 0.5))
            self.biaffine_u = nn.Parameter(torch.empty(biaffine_dim, biaffine_dim))
            nn.init.xavier_uniform_(self.biaffine_u)
        self.bio_head = nn.Linear(d_model, 3)  # O / B-ANS / I-ANS
        self.null_head = nn.Sequential(
            nn.Linear(d_model * 2 + MAXSIM_STAT_DIM, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(
        self,
        q_cross: torch.Tensor,
        q_mask: torch.Tensor,
        p_cross: torch.Tensor,
        p_mask: torch.Tensor,
        maxsim_stats: torch.Tensor,
        *,
        apply_temperature: bool = True,
    ) -> Dict[str, torch.Tensor]:
        qp = _masked_mean_and_attn_pool(q_cross, q_mask, self.q_pool)  # [B, D]
        qp_exp = qp.unsqueeze(1).expand_as(p_cross)
        p_valid = p_mask.bool()
        p_f = p_valid.unsqueeze(-1).to(p_cross.dtype)
        fused = self.in_fuse(torch.cat([p_cross, qp_exp, p_cross * qp_exp], dim=-1)) * p_f
        lengths = p_valid.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            fused, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.bigru(packed)
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=p_cross.shape[1]
        )
        h = self.norm(fused + self.drop(seq_out)) * p_f

        t_scale = self.temperature.clamp(min=0.35, max=5.0) if apply_temperature else 1.0
        start_logits = self.start_head(h).squeeze(-1) / t_scale
        end_logits = self.end_head(h).squeeze(-1) / t_scale
        bio_logits = self.bio_head(h) / t_scale

        start_logits = start_logits.masked_fill(~p_valid, -1e4)
        end_logits = end_logits.masked_fill(~p_valid, -1e4)

        p_mean = (h * p_mask.unsqueeze(-1).to(h.dtype)).sum(dim=1) / p_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        null_logit = self.null_head(torch.cat([qp, p_mean, maxsim_stats], dim=-1)).squeeze(-1)  # [B]
        out: Dict[str, torch.Tensor] = {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "bio_logits": bio_logits,
            "null_logit": null_logit,
        }
        if self.use_biaffine:
            hs = self.start_proj(h)  # [B, L, d_b]
            he = self.end_proj(h)    # [B, L, d_b]
            bi = torch.einsum("bid,de,bje->bij", hs, self.biaffine_u, he) / math.sqrt(float(self.biaffine_dim))
            span_mat = (bi + start_logits.unsqueeze(2) + end_logits.unsqueeze(1)) / t_scale
            L = h.shape[1]
            idx = torch.arange(L, device=h.device)
            tri_ok = (idx.unsqueeze(0) >= idx.unsqueeze(1)) & ((idx.unsqueeze(0) - idx.unsqueeze(1)) < 24)
            valid_pair = p_valid.unsqueeze(2) & p_valid.unsqueeze(1) & tri_ok.unsqueeze(0)
            span_mat = span_mat.masked_fill(~valid_pair, -1e4)
            out["span_matrix"] = span_mat
        return out


class ClauseEntailmentHeadV6(nn.Module):
    """
    Head 6 v6: Bidirectional Cross-Attended Clause-Level NLI Verifier (`NO / YES / NEUTRAL`).
    Separates pure neural cross-attention logits from optional structural features so both
    pure-neural and combined ablations can be audited cleanly.
    """

    def __init__(self, d_model: int = 128, pol_feat_dim: int = 12, dropout: float = 0.25):
        super().__init__()
        self.q_pool = nn.Linear(d_model, 1)
        self.p_pool = nn.Linear(d_model, 1)
        self.pol_feat_dim = int(pol_feat_dim)
        in_neural = d_model * 4 + MAXSIM_STAT_DIM
        self.neural_mlp = nn.Sequential(
            nn.LayerNorm(in_neural),
            nn.Linear(in_neural, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 48),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(48, 3),
        )
        self.struct_mlp = nn.Sequential(
            nn.LayerNorm(pol_feat_dim),
            nn.Linear(pol_feat_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 3),
        )
        self.struct_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.temperature = nn.Parameter(torch.ones(1, dtype=torch.float32))

    def forward(
        self,
        q_cross: torch.Tensor,
        q_mask: torch.Tensor,
        p_cross: torch.Tensor,
        p_mask: torch.Tensor,
        maxsim_stats: torch.Tensor,
        pol_feats: Optional[torch.Tensor] = None,
        *,
        use_structural_feats: bool = True,
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        qp = _masked_mean_and_attn_pool(q_cross, q_mask, self.q_pool)
        pp = _masked_mean_and_attn_pool(p_cross, p_mask, self.p_pool)
        n_in = torch.cat([qp, pp, torch.abs(qp - pp), qp * pp, maxsim_stats], dim=-1)
        logits = self.neural_mlp(n_in)
        if use_structural_feats and pol_feats is not None:
            logits = logits + self.struct_gate.clamp(0.0, 1.0) * self.struct_mlp(pol_feats)
        if apply_temperature:
            logits = logits / self.temperature.clamp(min=0.30, max=6.0)
        return logits


class TokenInteractionSuite(nn.Module):
    """
    Complete v8.0 Token-Level Neural Container (`Head 7 + Head 3 v4 + Head 5 v2 + Head 6 v6`).
    """

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        d_model: int = 128,
        maxsim_dim: int = 64,
        n_heads: int = 4,
        cross_layers: int = 2,
        lex_dim: int = 4,
        pol_feat_dim: int = 12,
        dropout: float = 0.18,
        use_biaffine: bool = False,
        biaffine_dim: int = 64,
    ):
        super().__init__()
        self.config: Dict[str, Any] = {
            "embed_dim": int(embed_dim),
            "d_model": int(d_model),
            "maxsim_dim": int(maxsim_dim),
            "n_heads": int(n_heads),
            "cross_layers": int(cross_layers),
            "lex_dim": int(lex_dim),
            "pol_feat_dim": int(pol_feat_dim),
            "dropout": float(dropout),
            "use_biaffine": bool(use_biaffine),
            "biaffine_dim": int(biaffine_dim),
        }
        self.adapter = BiContextualAdapter(embed_dim=embed_dim, d_model=d_model, n_heads=n_heads, ff_dim=d_model * 2, dropout=dropout)
        self.maxsim = SalienceMaxSimHead(d_model=d_model, proj_dim=maxsim_dim)
        self.cross_attn = BidirectionalCrossAttentionHead(
            d_model=d_model, n_layers=cross_layers, n_heads=n_heads, ff_dim=d_model * 2, dropout=dropout
        )
        self.sufficiency_head = EvidenceSufficiencyHeadV4(d_model=d_model, lex_dim=lex_dim, dropout=dropout)
        self.multispan_head = MultiSpanPointerHeadV2(
            d_model=d_model, dropout=min(0.30, dropout + 0.07), use_biaffine=use_biaffine, biaffine_dim=biaffine_dim
        )
        self.clause_nli_head = ClauseEntailmentHeadV6(d_model=d_model, pol_feat_dim=pol_feat_dim, dropout=min(0.30, dropout + 0.07))

    def encode_bi_tokens(self, hidden: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cacheable passage representation: returns (p_ctx [B, L, 128], p_64 [B, L, 64])."""
        ctx = self.adapter(hidden, mask)
        proj = self.maxsim.project_passage(ctx)
        return ctx, proj

    def encode_query_tokens(self, hidden: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query representation: returns (q_ctx [B, L, 128], q_64 [B, L, 64], q_w [B, L])."""
        ctx = self.adapter(hidden, mask)
        q_64, q_w = self.maxsim.project_query(ctx, mask)
        return ctx, q_64, q_w

    def forward_pair(
        self,
        q_ctx: torch.Tensor,
        q_64: torch.Tensor,
        q_w: torch.Tensor,
        q_mask: torch.Tensor,
        p_ctx: torch.Tensor,
        p_64: torch.Tensor,
        p_mask: torch.Tensor,
        lex_feats: Optional[torch.Tensor] = None,
        pol_feats: Optional[torch.Tensor] = None,
        *,
        run_sufficiency: bool = True,
        run_span: bool = False,
        run_nli: bool = False,
        use_structural_nli: bool = True,
        apply_temperature: bool = True,
    ) -> Dict[str, Any]:
        w_maxsim, maxsim_stats, per_q_max = self.maxsim.score_projected(q_64, q_w, q_mask, p_64, p_mask)
        q_cross, p_cross = self.cross_attn(q_ctx, q_mask, p_ctx, p_mask)
        out: Dict[str, Any] = {
            "maxsim_score": w_maxsim,
            "maxsim_stats": maxsim_stats,
            "per_q_max": per_q_max,
            "q_cross": q_cross,
            "p_cross": p_cross,
        }
        if run_sufficiency:
            if lex_feats is None:
                lex_feats = torch.zeros((q_ctx.shape[0], self.config["lex_dim"]), device=q_ctx.device, dtype=q_ctx.dtype)
            out["sufficiency_logits"] = self.sufficiency_head(
                q_cross, q_mask, p_cross, p_mask, maxsim_stats, lex_feats, apply_temperature=apply_temperature
            )
        if run_span:
            out["span"] = self.multispan_head(
                q_cross, q_mask, p_cross, p_mask, maxsim_stats, apply_temperature=apply_temperature
            )
        if run_nli:
            out["nli_logits"] = self.clause_nli_head(
                q_cross, q_mask, p_cross, p_mask, maxsim_stats, pol_feats,
                use_structural_feats=use_structural_nli,
                apply_temperature=apply_temperature,
            )
        return out


def decode_multispan_from_outputs(
    text: str,
    char_spans: Sequence[Tuple[int, int]],
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    bio_logits: torch.Tensor,
    null_logit: float,
    *,
    span_matrix: Optional[torch.Tensor] = None,
    max_span_tokens: int = 20,
    max_spans: int = 3,
    null_threshold: float = 0.65,
) -> Dict[str, Any]:
    """
    Decodes primary span (True Biaffine Span Matrix when present, else factorized Start/End Pointer)
    + multi-span set (BIO tagger) with exact Unicode offsets and calibrated Null-Span abstention.
    """
    null_prob = float(torch.sigmoid(torch.tensor(float(null_logit))).item())
    n_tok = min(len(char_spans), int(start_logits.shape[0]))
    if n_tok <= 0 or not text:
        return {"abstained": True, "null_prob": round(null_prob, 4), "primary": None, "spans": []}

    # 1. Best valid pointer span (True Joint Biaffine Matrix when available!)
    best_sc = -1.0
    best_ij = (0, 0)
    if span_matrix is not None:
        sub_m = span_matrix[:n_tok, :n_tok].detach().float().cpu()
        flat_probs = torch.softmax(sub_m.reshape(-1), dim=0).reshape(n_tok, n_tok)
        for i in range(n_tok):
            cs_i = char_spans[i]
            if cs_i[1] <= cs_i[0]:
                continue
            for j in range(i, min(n_tok, i + max_span_tokens)):
                cs_j = char_spans[j]
                if cs_j[1] <= cs_j[0]:
                    continue
                sc = float(flat_probs[i, j].item())
                if sc > best_sc:
                    best_sc = sc
                    best_ij = (i, j)
        primary_conf = best_sc
        primary_tag = "head5_v9_biaffine"
    else:
        s_probs = torch.softmax(start_logits[:n_tok], dim=-1)
        e_probs = torch.softmax(end_logits[:n_tok], dim=-1)
        for i in range(n_tok):
            cs_i = char_spans[i]
            if cs_i[1] <= cs_i[0]:
                continue
            sp = float(s_probs[i].item())
            for j in range(i, min(n_tok, i + max_span_tokens)):
                cs_j = char_spans[j]
                if cs_j[1] <= cs_j[0]:
                    continue
                sc = sp * float(e_probs[j].item())
                if sc > best_sc:
                    best_sc = sc
                    best_ij = (i, j)
        primary_conf = math.sqrt(max(0.0, best_sc))
        primary_tag = "head5_v2_pointer"

    def _slice_span(i0: int, j0: int, conf_val: float, origin_sub: str) -> Optional[Dict[str, Any]]:
        c0 = max(0, min(len(text), int(char_spans[i0][0])))
        c1 = max(c0, min(len(text), int(char_spans[j0][1])))
        punct = ".,;:()[]\"'"
        c0_t, c1_t = c0, c1
        while c0_t < c1_t and (text[c0_t].isspace() or text[c0_t] in punct):
            c0_t += 1
        while c1_t > c0_t and (text[c1_t - 1].isspace() or text[c1_t - 1] in punct):
            c1_t -= 1
        if c1_t <= c0_t:
            return None
        clean = text[c0_t:c1_t]
        if not clean.strip():
            return None
        return {
            "text": clean,
            "start_char": c0_t,
            "end_char": c1_t,
            "confidence": round(float(conf_val) * (1.0 - null_prob), 4),
            "raw_span_prob": round(float(conf_val), 4),
            "origin": origin_sub,
        }

    primary = _slice_span(best_ij[0], best_ij[1], primary_conf, primary_tag)

    # 2. BIO Multi-Span extraction (e.g. "Intel N100" + "12 W", "42 MB" + "84.6%")
    bio_probs = torch.softmax(bio_logits[:n_tok], dim=-1)
    bio_preds = bio_probs.argmax(dim=-1).tolist()
    spans: List[Dict[str, Any]] = []
    cur_start: Optional[int] = None
    cur_scores: List[float] = []

    def _flush(end_i: int) -> None:
        nonlocal cur_start, cur_scores
        if cur_start is not None and end_i >= cur_start:
            mean_c = sum(cur_scores) / max(1, len(cur_scores))
            sp = _slice_span(cur_start, end_i, mean_c, "head5_v2_bio")
            if sp is not None:
                spans.append(sp)
        cur_start = None
        cur_scores = []

    for idx_t, lbl in enumerate(bio_preds):
        if lbl == BIO_B:
            _flush(idx_t - 1)
            cur_start = idx_t
            cur_scores = [float(bio_probs[idx_t, BIO_B].item())]
        elif lbl == BIO_I and cur_start is not None:
            cur_scores.append(float(bio_probs[idx_t, BIO_I].item()))
        else:
            _flush(idx_t - 1)
    _flush(n_tok - 1)

    # Merge primary pointer span if not already covered by BIO spans
    if primary is not None:
        dup = any(
            not (sp["end_char"] <= primary["start_char"] or sp["start_char"] >= primary["end_char"])
            for sp in spans
        )
        if not dup:
            spans.insert(0, primary)

    spans.sort(key=lambda x: x["confidence"], reverse=True)
    spans = spans[:max_spans]
    abstained = bool(null_prob >= null_threshold) or not spans
    return {
        "abstained": abstained,
        "null_prob": round(null_prob, 4),
        "primary": None if abstained else (primary or spans[0]),
        "spans": [] if abstained else spans,
    }
