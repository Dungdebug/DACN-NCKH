"""
BaselineHOPE & StructHOPE (From-Scratch, ~15.16M Params, GTX 1650 Ti 4GB Safe).

Implements:
  - BaselineHOPE: Causal Self-Attention + Fixed-Period Multi-Timescale CMS + Linear-Memory DGD.
  - StructHOPE: Adds 3 algorithmic contributions (individually toggleable for Ablation Study):
      1. ST-CMS (Structure-Triggered CMS): updates f_mid on [H2]/[TABLE], f_low on [H1]/[DOC].
      2. Structure-Gated DGD: injects document boundary b_t in {0,1} and Local Surprisal Score
         (LSS) into retention gate alpha_t, softly refreshing fast memory at [DOC] while
         preserving slow macro-summary memory.
      3. Asymmetric Lite-HOPE: frozen orthogonal W_q projection + L2-normalized linear memory.

All recurrent memory states (M_fast, M_slow, s_mid, s_low) are strictly kept in torch.float32.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HopeConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff_cms: int = 512
    d_mem: int = 128
    max_seq_len: int = 512
    dropout: float = 0.05
    tie_weights: bool = True

    mid_period_chunks: int = 4
    low_period_chunks: int = 16

    doc_token_id: int = 4
    doc_end_token_id: int = 5
    h1_token_id: int = 6
    h2_token_id: int = 7
    table_token_id: int = 9

    use_st_cms: bool = False
    use_struct_dgd: bool = False
    use_asymmetric_lite: bool = False
    use_elastic_anchor: bool = False
    per_stream_cms: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def detach_memory_states(states: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if states is None:
        return None
    detached: List[Dict[str, Any]] = []
    for layer_st in states:
        detached.append({k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in layer_st.items()})
    return detached


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T == 0:
            return torch.empty_like(x)
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class DualScaleDGDMemory(nn.Module):
    def __init__(self, cfg: HopeConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.d_mem = cfg.d_mem
        self.use_struct_dgd = cfg.use_struct_dgd
        self.use_asymmetric_lite = cfg.use_asymmetric_lite
        self.use_elastic_anchor = cfg.use_elastic_anchor

        self.w_q = nn.Linear(cfg.d_model, cfg.d_mem, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_mem, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_mem, bias=False)
        self.w_out = nn.Linear(cfg.d_mem, cfg.d_model, bias=False)

        if self.use_asymmetric_lite:
            nn.init.orthogonal_(self.w_q.weight)
            self.w_q.weight.requires_grad_(False)

        gate_in = cfg.d_model + (2 if self.use_struct_dgd else 0)
        self.gate_alpha = nn.Linear(gate_in, 2)
        self.gate_eta = nn.Linear(gate_in, 2)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

        if self.use_elastic_anchor:
            self.anchor_init_diag = nn.Parameter(torch.full((self.d_mem,), 0.02, dtype=torch.float32))
            self.out_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        else:
            self.anchor_init_diag = None
            self.out_scale = None

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        if self.use_elastic_anchor and self.anchor_init_diag is not None:
            m_init = torch.diag(self.anchor_init_diag.detach().float().to(device)).unsqueeze(0)
            m_init = m_init.expand(batch_size, -1, -1).contiguous()
            return {
                "M_fast": m_init.clone(),
                "M_slow": m_init.clone(),
                "mom_fast": torch.zeros((batch_size, self.d_mem, self.d_mem), dtype=torch.float32, device=device),
                "mom_slow": torch.zeros((batch_size, self.d_mem, self.d_mem), dtype=torch.float32, device=device),
            }
        return {
            "M_fast": torch.zeros((batch_size, self.d_mem, self.d_mem), dtype=torch.float32, device=device),
            "M_slow": torch.zeros((batch_size, self.d_mem, self.d_mem), dtype=torch.float32, device=device),
        }

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]],
        doc_boundary_flag: torch.Tensor,
        eta_scale: float = 1.0,
        telemetry_sink: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        device = x.device
        if state is None or state["M_fast"].size(0) != B:
            state = self.init_state(B, device)
        if T == 0:
            if telemetry_sink is not None:
                telemetry_sink["lss"] = 0.0
                telemetry_sink["m_fast_norm"] = float(state["M_fast"].float().flatten(1).norm(dim=-1).mean().item())
                telemetry_sink["m_slow_norm"] = float(state["M_slow"].float().flatten(1).norm(dim=-1).mean().item())
                telemetry_sink["alpha_fast"] = 1.0
                telemetry_sink["alpha_slow"] = 1.0
                telemetry_sink["eta_fast"] = 0.0
                telemetry_sink["eta_slow"] = 0.0
            return torch.empty_like(x), state

        q_raw = self.w_q(x)
        k_raw = self.w_k(x)
        v_raw = self.w_v(x)

        with (torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()):
            q = F.normalize(q_raw.float(), p=2, dim=-1, eps=1e-6)
            k = F.normalize(k_raw.float(), p=2, dim=-1, eps=1e-6)
            v = v_raw.float()

            M_fast = state["M_fast"].float()
            M_slow = state["M_slow"].float()

            mix = torch.sigmoid(self.mix_logit.float())
            mem_out = mix * torch.bmm(q, M_fast) + (1.0 - mix) * torch.bmm(q, M_slow)
            if self.use_elastic_anchor and self.out_scale is not None:
                mem_out = 6.0 * torch.tanh(mem_out / 6.0) * self.out_scale.float()

            # Read-only fast decode path: skip FP32 fast-weight/momentum updates when eta_scale == 0.0
            if eta_scale == 0.0:
                if telemetry_sink is not None:
                    err_fast = v - torch.bmm(k, M_fast)
                    lss_ro = (
                        err_fast.norm(dim=-1).mean(dim=-1, keepdim=True)
                        / (v.norm(dim=-1).mean(dim=-1, keepdim=True) + 1e-5)
                    ).clamp(0.0, 2.0)
                    telemetry_sink["lss"] = float(lss_ro.mean().item())
                    telemetry_sink["m_fast_norm"] = float(M_fast.flatten(1).norm(dim=-1).mean().item())
                    telemetry_sink["m_slow_norm"] = float(M_slow.flatten(1).norm(dim=-1).mean().item())
                    telemetry_sink["alpha_fast"] = 1.0
                    telemetry_sink["alpha_slow"] = 1.0
                    telemetry_sink["eta_fast"] = 0.0
                    telemetry_sink["eta_slow"] = 0.0
                return self.w_out(mem_out.to(x.dtype)), state

            err_fast = v - torch.bmm(k, M_fast)
            err_slow = v - torch.bmm(k, M_slow)
            lss = (
                err_fast.norm(dim=-1).mean(dim=-1, keepdim=True)
                / (v.norm(dim=-1).mean(dim=-1, keepdim=True) + 1e-5)
            ).clamp(0.0, 2.0)

            x_mean = x.float().mean(dim=1)
            b_flag = doc_boundary_flag.float().view(B, 1)
            gate_feat = torch.cat([x_mean, b_flag, lss], dim=-1) if self.use_struct_dgd else x_mean

            alpha_raw = torch.sigmoid(F.linear(gate_feat, self.gate_alpha.weight.float(), self.gate_alpha.bias.float()))
            eta_raw = 0.25 * torch.sigmoid(F.linear(gate_feat, self.gate_eta.weight.float(), self.gate_eta.bias.float()))

            alpha_fast = (0.50 + 0.48 * alpha_raw[:, 0:1]).unsqueeze(-1)
            alpha_slow = (0.90 + 0.095 * alpha_raw[:, 1:2]).unsqueeze(-1)
            eta_fast = eta_raw[:, 0:1].unsqueeze(-1)
            eta_slow = (0.35 * eta_raw[:, 1:2]).unsqueeze(-1)

            if self.use_elastic_anchor:
                alpha_fast = alpha_fast.clamp(min=0.50, max=0.985)
                alpha_slow = alpha_slow.clamp(min=0.90, max=0.985)

            if self.use_struct_dgd:
                reset_mask = b_flag.unsqueeze(-1)
                alpha_fast = alpha_fast * (1.0 - 0.65 * reset_mask)
                eta_slow = eta_slow * (0.5 + 0.5 * lss.unsqueeze(-1)).clamp(0.5, 1.5)

            if eta_scale != 1.0:
                scale = float(eta_scale)
                eta_fast = eta_fast * scale
                eta_slow = eta_slow * scale

            delta_fast = torch.bmm(k.transpose(1, 2), err_fast) / max(1, T)
            delta_slow = torch.bmm(k.transpose(1, 2), err_slow) / max(1, T)

            if self.use_elastic_anchor and self.anchor_init_diag is not None:
                prev_mf = state["mom_fast"].float() if "mom_fast" in state else torch.zeros_like(M_fast)
                prev_ms = state["mom_slow"].float() if "mom_slow" in state else torch.zeros_like(M_slow)
                mom_fast = 0.9 * prev_mf + eta_fast * delta_fast
                mom_slow = 0.9 * prev_ms + eta_slow * delta_slow

                mf_norm = mom_fast.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                ms_norm = mom_slow.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                mom_fast = mom_fast * torch.clamp(2.5 / mf_norm, max=1.0)
                mom_slow = mom_slow * torch.clamp(2.5 / ms_norm, max=1.0)

                m_init = torch.diag(self.anchor_init_diag.float()).unsqueeze(0)
                new_M_fast = alpha_fast * M_fast + (1.0 - alpha_fast) * m_init + mom_fast
                new_M_slow = alpha_slow * M_slow + (1.0 - alpha_slow) * m_init + mom_slow

                init_norm = m_init.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1)
                max_norm = 3.5 * init_norm + 1.5
                f_norm = new_M_fast.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                s_norm = new_M_slow.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
                new_M_fast = new_M_fast * torch.clamp(max_norm / f_norm, max=1.0)
                new_M_slow = new_M_slow * torch.clamp(max_norm / s_norm, max=1.0)
                next_state = {
                    "M_fast": new_M_fast,
                    "M_slow": new_M_slow,
                    "mom_fast": mom_fast,
                    "mom_slow": mom_slow,
                }
            else:
                new_M_fast = alpha_fast * M_fast + eta_fast * delta_fast
                new_M_slow = alpha_slow * M_slow + eta_slow * delta_slow

                max_norm = math.sqrt(float(self.d_mem)) * 2.0
                f_norm = new_M_fast.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
                s_norm = new_M_slow.flatten(1).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
                new_M_fast = new_M_fast * torch.clamp(max_norm / f_norm, max=1.0)
                new_M_slow = new_M_slow * torch.clamp(max_norm / s_norm, max=1.0)
                next_state = {"M_fast": new_M_fast, "M_slow": new_M_slow}

            if telemetry_sink is not None:
                telemetry_sink["lss"] = float(lss.mean().item())
                telemetry_sink["alpha_fast"] = float(alpha_fast.mean().item())
                telemetry_sink["alpha_slow"] = float(alpha_slow.mean().item())
                telemetry_sink["eta_fast"] = float(eta_fast.mean().item())
                telemetry_sink["eta_slow"] = float(eta_slow.mean().item())
                telemetry_sink["m_fast_norm"] = float(next_state["M_fast"].flatten(1).norm(dim=-1).mean().item())
                telemetry_sink["m_slow_norm"] = float(next_state["M_slow"].flatten(1).norm(dim=-1).mean().item())

        return self.w_out(mem_out.to(x.dtype)), next_state


class MultiTimescaleCMS(nn.Module):
    def __init__(self, cfg: HopeConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.use_st_cms = cfg.use_st_cms
        self.per_stream_cms = cfg.per_stream_cms and cfg.use_st_cms
        self.mid_period = cfg.mid_period_chunks
        self.low_period = cfg.low_period_chunks

        def _make_mlp() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_ff_cms, bias=False),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_ff_cms, cfg.d_model, bias=False),
            )

        self.mlp_fast = _make_mlp()
        self.mlp_mid = _make_mlp()
        self.mlp_low = _make_mlp()
        self.level_gates = nn.Parameter(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float32))

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, Any]:
        return {
            "s_mid": torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device),
            "s_low": torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device),
            "mid_age": torch.zeros(batch_size, dtype=torch.long, device=device) if self.per_stream_cms else 0,
            "low_age": torch.zeros(batch_size, dtype=torch.long, device=device) if self.per_stream_cms else 0,
        }

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, Any]],
        has_mid_boundary: Any,
        has_low_boundary: Any,
        eta_scale: float = 1.0,
        telemetry_sink: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B = x.size(0)
        device = x.device
        if state is None or state["s_mid"].size(0) != B:
            state = self.init_state(B, device)
        if x.size(1) == 0:
            if telemetry_sink is not None:
                w_f = F.softmax(self.level_gates.float(), dim=0)
                telemetry_sink["cms_w"] = [float(w_f[0].item()), float(w_f[1].item()), float(w_f[2].item())]
                telemetry_sink["h_norms"] = [0.0, 0.0, 0.0]
                telemetry_sink["trig_mid"] = False
                telemetry_sink["trig_low"] = False
            return torch.empty_like(x), state

        s_mid = state["s_mid"].float()
        s_low = state["s_low"].float()
        if self.per_stream_cms:
            mid_age = torch.as_tensor(state["mid_age"], device=device).expand(B) + 1
            low_age = torch.as_tensor(state["low_age"], device=device).expand(B) + 1
        else:
            mid_age = int(state["mid_age"]) + 1
            low_age = int(state["low_age"]) + 1

        h_fast = self.mlp_fast(x)
        h_mid = self.mlp_mid(x + s_mid.unsqueeze(1).to(x.dtype))
        h_low = self.mlp_low(x + s_low.unsqueeze(1).to(x.dtype))

        w = F.softmax(self.level_gates.to(x.dtype), dim=0)
        out = w[0] * h_fast + w[1] * h_mid + w[2] * h_low

        trig_mid = mid_age >= self.mid_period
        trig_low = low_age >= self.low_period
        if self.use_st_cms:
            trig_mid = has_mid_boundary | trig_mid
            trig_low = has_low_boundary | trig_low

        if telemetry_sink is not None:
            w_f = F.softmax(self.level_gates.float(), dim=0)
            hf_n = float(h_fast.float().norm(dim=-1).mean().item())
            hm_n = float(h_mid.float().norm(dim=-1).mean().item())
            hl_n = float(h_low.float().norm(dim=-1).mean().item())
            telemetry_sink["cms_w"] = [float(w_f[0].item()), float(w_f[1].item()), float(w_f[2].item())]
            telemetry_sink["h_norms"] = [hf_n, hm_n, hl_n]
            telemetry_sink["trig_mid"] = bool(trig_mid.any()) if self.per_stream_cms else trig_mid
            telemetry_sink["trig_low"] = bool(trig_low.any()) if self.per_stream_cms else trig_low

        if eta_scale == 0.0:
            return out, state

        with (torch.cuda.amp.autocast(enabled=False) if x.is_cuda else nullcontext()):
            if self.per_stream_cms:
                s_mid = torch.where(trig_mid.unsqueeze(-1), 0.70 * s_mid + 0.30 * h_mid.float().mean(dim=1), s_mid)
                s_low = torch.where(trig_low.unsqueeze(-1), 0.85 * s_low + 0.15 * h_low.float().mean(dim=1), s_low)
                mid_age = torch.where(trig_mid, torch.zeros_like(mid_age), mid_age)
                low_age = torch.where(trig_low, torch.zeros_like(low_age), low_age)
            else:
                if trig_mid:
                    s_mid = 0.70 * s_mid + 0.30 * h_mid.float().mean(dim=1)
                    mid_age = 0
                if trig_low:
                    s_low = 0.85 * s_low + 0.15 * h_low.float().mean(dim=1)
                    low_age = 0

        return out, {"s_mid": s_mid, "s_low": s_low, "mid_age": mid_age, "low_age": low_age}


class HopeBlock(nn.Module):
    def __init__(self, cfg: HopeConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.dgd = DualScaleDGDMemory(cfg)
        self.ln3 = nn.LayerNorm(cfg.d_model)
        self.cms = MultiTimescaleCMS(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def init_state(self, batch_size: int, device: torch.device) -> Dict[str, Any]:
        st: Dict[str, Any] = {}
        st.update(self.dgd.init_state(batch_size, device))
        st.update(self.cms.init_state(batch_size, device))
        return st

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, Any]],
        doc_boundary_flag: torch.Tensor,
        has_mid_boundary: Any,
        has_low_boundary: Any,
        eta_scale: float = 1.0,
        telemetry_sink: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        dgd_in = (
            {k: state[k] for k in ("M_fast", "M_slow", "mom_fast", "mom_slow") if k in state}
            if state is not None
            else None
        )
        cms_in = {k: state[k] for k in ("s_mid", "s_low", "mid_age", "low_age")} if state is not None else None

        x = x + self.drop(self.attn(self.ln1(x)))
        dgd_out, dgd_new = self.dgd(
            self.ln2(x), dgd_in, doc_boundary_flag, eta_scale=eta_scale, telemetry_sink=telemetry_sink
        )
        x = x + self.drop(dgd_out)
        cms_out, cms_new = self.cms(
            self.ln3(x), cms_in, has_mid_boundary, has_low_boundary, eta_scale=eta_scale, telemetry_sink=telemetry_sink
        )
        x = x + self.drop(cms_out)

        new_state: Dict[str, Any] = {}
        new_state.update(dgd_new)
        new_state.update(cms_new)
        return x, new_state


class HopeLanguageModel(nn.Module):
    def __init__(self, cfg: HopeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([HopeBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        if cfg.use_asymmetric_lite:
            for blk in self.blocks:
                nn.init.orthogonal_(blk.dgd.w_q.weight)
                blk.dgd.w_q.weight.requires_grad_(False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def init_memory_states(self, batch_size: int, device: torch.device) -> List[Dict[str, Any]]:
        return [blk.init_state(batch_size, device) for blk in self.blocks]

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        memory_states: Optional[List[Dict[str, Any]]] = None,
        eta_scale: float = 1.0,
        return_telemetry: bool = False,
    ):
        B, T = input_ids.shape
        device = input_ids.device
        if memory_states is None:
            memory_states = self.init_memory_states(B, device)

        doc_boundary_flag = (input_ids == self.cfg.doc_token_id).any(dim=1).float()
        has_mid_boundary = ((input_ids == self.cfg.h2_token_id) | (input_ids == self.cfg.table_token_id)).any(dim=1)
        has_low_boundary = ((input_ids == self.cfg.h1_token_id) | (input_ids == self.cfg.doc_token_id)).any(dim=1)
        per_stream = self.cfg.per_stream_cms and self.cfg.use_st_cms
        if not per_stream:
            has_mid_boundary = bool(has_mid_boundary.any())
            has_low_boundary = bool(has_low_boundary.any())

        pos = torch.arange(0, T, device=device, dtype=torch.long).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))

        new_states: List[Dict[str, Any]] = []
        layer_telemetry: List[Dict[str, Any]] = []
        for idx, blk in enumerate(self.blocks):
            sink: Optional[Dict[str, Any]] = {} if return_telemetry else None
            x, st_next = blk(
                x,
                memory_states[idx],
                doc_boundary_flag,
                has_mid_boundary,
                has_low_boundary,
                eta_scale=eta_scale,
                telemetry_sink=sink,
            )
            new_states.append(st_next)
            if sink is not None:
                layer_telemetry.append(sink)

        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None and bool((targets != -100).any().item()):
            loss = F.cross_entropy(logits.float().reshape(-1, self.cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
        if not return_telemetry:
            return logits, loss, new_states

        n_l = max(1, len(layer_telemetry))
        w_fast = sum(t["cms_w"][0] for t in layer_telemetry) / n_l
        w_mid = sum(t["cms_w"][1] for t in layer_telemetry) / n_l
        w_low = sum(t["cms_w"][2] for t in layer_telemetry) / n_l
        e_fast = sum(t["cms_w"][0] * t["h_norms"][0] for t in layer_telemetry) / n_l
        e_mid = sum(t["cms_w"][1] * t["h_norms"][1] for t in layer_telemetry) / n_l
        e_low = sum(t["cms_w"][2] * t["h_norms"][2] for t in layer_telemetry) / n_l
        e_sum = max(1e-6, e_fast + e_mid + e_low)
        telemetry = {
            "cms_level_gates": [round(w_fast, 4), round(w_mid, 4), round(w_low, 4)],
            "cms_energy_share": [round(e_fast / e_sum, 4), round(e_mid / e_sum, 4), round(e_low / e_sum, 4)],
            "lss_mean": round(sum(t["lss"] for t in layer_telemetry) / n_l, 4),
            "alpha_fast_mean": round(sum(t["alpha_fast"] for t in layer_telemetry) / n_l, 4),
            "alpha_slow_mean": round(sum(t["alpha_slow"] for t in layer_telemetry) / n_l, 4),
            "eta_fast_mean": round(sum(t["eta_fast"] for t in layer_telemetry) / n_l, 4),
            "eta_slow_mean": round(sum(t["eta_slow"] for t in layer_telemetry) / n_l, 4),
            "m_fast_norm": round(sum(t["m_fast_norm"] for t in layer_telemetry) / n_l, 4),
            "m_slow_norm": round(sum(t["m_slow_norm"] for t in layer_telemetry) / n_l, 4),
            "trig_mid_layers": sum(1 for t in layer_telemetry if t["trig_mid"]),
            "trig_low_layers": sum(1 for t in layer_telemetry if t["trig_low"]),
            "has_mid_boundary": bool(has_mid_boundary.any()) if per_stream else has_mid_boundary,
            "has_low_boundary": bool(has_low_boundary.any()) if per_stream else has_low_boundary,
            "doc_boundary_flag": float(doc_boundary_flag.mean().item()),
        }
        return logits, loss, new_states, telemetry


class BaselineHOPE(HopeLanguageModel):
    def __init__(self, cfg: Optional[HopeConfig] = None) -> None:
        base_cfg = cfg or HopeConfig()
        base_cfg.use_st_cms = False
        base_cfg.use_struct_dgd = False
        base_cfg.use_asymmetric_lite = False
        base_cfg.use_elastic_anchor = False
        super().__init__(base_cfg)


class StructHOPE(HopeLanguageModel):
    def __init__(self, cfg: Optional[HopeConfig] = None) -> None:
        prop_cfg = cfg or HopeConfig()
        prop_cfg.use_st_cms = True
        prop_cfg.use_struct_dgd = True
        prop_cfg.use_asymmetric_lite = True
        prop_cfg.use_elastic_anchor = True
        super().__init__(prop_cfg)


def build_model(arch: str, cfg: HopeConfig) -> HopeLanguageModel:
    key = (arch or "struct_hope").strip().lower()
    if key in ("baseline", "baseline_hope", "hope"):
        return BaselineHOPE(cfg)
    if key in ("struct_hope", "struct", "proposed"):
        return StructHOPE(cfg)
    if key == "ablation_no_st_cms":
        cfg.use_st_cms = False
        cfg.use_struct_dgd = True
        cfg.use_asymmetric_lite = True
        cfg.use_elastic_anchor = True
        return HopeLanguageModel(cfg)
    if key == "ablation_no_struct_dgd":
        cfg.use_st_cms = True
        cfg.use_struct_dgd = False
        cfg.use_asymmetric_lite = True
        cfg.use_elastic_anchor = True
        return HopeLanguageModel(cfg)
    if key == "ablation_no_elastic_anchor":
        cfg.use_st_cms = True
        cfg.use_struct_dgd = True
        cfg.use_asymmetric_lite = True
        cfg.use_elastic_anchor = False
        return HopeLanguageModel(cfg)
    if key == "struct_hope_stream":
        if not (cfg.use_st_cms or cfg.use_struct_dgd or cfg.use_asymmetric_lite or cfg.use_elastic_anchor):
            cfg.use_st_cms = True
            cfg.use_struct_dgd = True
            cfg.use_asymmetric_lite = True
            cfg.use_elastic_anchor = True
        else:
            cfg.use_st_cms = True
        cfg.per_stream_cms = True
        return HopeLanguageModel(cfg)
    raise ValueError(f"Unknown architecture: {arch}")
