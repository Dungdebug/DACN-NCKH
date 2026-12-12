"""
3-Level Gated Low-Rank Adapter (SA-CMS LoRA) injected into the top-K decoder layers
of a frozen Qwen2.5-3B-Instruct backbone:

    y_t = MLP_pre(x_t) + sum_{l=1}^{3} g_l(x_t) * (alpha_l / r_l) * B_l @ A_l @ x_t

Where:
  - Level 1 (Paragraph): updates at end of each paragraph, resets to 0 at end of each section.
  - Level 2 (Section):   updates at end of each section (+ Section Self-Study QA loss).
  - Level 3 (Document):  updates at end of each document (+ Document Self-Study QA loss),
                         persisted permanently to `.safetensors`.

Compatible with HuggingFace `transformers`, `peft`, and `safetensors`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from sa_cms_qwen.config import SACMSConfig


class GatedLoRABranch(nn.Module):
    """Single timescale LoRA branch: g_l(x_t) * (alpha_l / r_l) * B_l(A_l(dropout(x_t)))."""

    def __init__(self, d_model: int, rank: int, alpha: float, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)

        self.lora_A = nn.Linear(self.d_model, self.rank, bias=False)
        self.lora_B = nn.Linear(self.rank, self.d_model, bias=False)
        self.gate = nn.Linear(self.d_model, 1, bias=True)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        nn.init.zeros_(self.gate.weight)
        # Initialize gate bias to 0 -> sigmoid(0) = 0.5; output is still 0 because B = 0
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compute gate in input dtype/device
        g = torch.sigmoid(self.gate(x))  # [B, T, 1]
        delta = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling  # [B, T, D]
        return g * delta, g


class GatedMultiScaleLoRAMLP(nn.Module):
    """
    Wraps a frozen pretrained decoder MLP (`MLP_pre`) with 3 gated LoRA branches:
        y_t = MLP_pre(x_t) + sum_{l=1}^{3} g_l(x_t) * B_l A_l x_t
    """

    def __init__(
        self,
        base_mlp: nn.Module,
        d_model: int,
        ranks: Tuple[int, int, int] = (8, 16, 32),
        alphas: Tuple[float, float, float] = (16.0, 32.0, 64.0),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)

        self.branches = nn.ModuleDict(
            {
                "1": GatedLoRABranch(d_model, ranks[0], alphas[0], dropout=dropout),
                "2": GatedLoRABranch(d_model, ranks[1], alphas[1], dropout=dropout),
                "3": GatedLoRABranch(d_model, ranks[2], alphas[2], dropout=dropout),
            }
        )
        self.active_levels: Tuple[int, ...] = (1, 2, 3)
        self.last_gate_means: Dict[int, float] = {1: 0.5, 2: 0.5, 3: 0.5}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_mlp(x)
        for lvl in self.active_levels:
            branch = self.branches[str(lvl)]
            contrib, g = branch(x.to(branch.lora_A.weight.dtype))
            y = y + contrib.to(y.dtype)
            self.last_gate_means[lvl] = float(g.detach().float().mean().item())
        return y


class SACMSAdapterWrapper(nn.Module):
    """
    Manages the frozen Qwen2.5-3B-Instruct backbone + top-K `GatedMultiScaleLoRAMLP` adapters,
    multi-timescale gradient accumulation/stepping, Level-1 section reset, and `.safetensors` I/O.
    """

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        config: SACMSConfig,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.config = config

        # Freeze entire backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        layers = self._locate_decoder_layers(self.backbone)
        n_layers = len(layers)
        k = max(1, min(int(config.top_k_layers), n_layers))
        self.injected_layer_indices: List[int] = list(range(n_layers - k, n_layers))

        d_model = int(getattr(self.backbone.config, "hidden_size"))
        self.d_model = d_model

        # Match device & dtype of the backbone's MLP weights
        ref_param = next(layers[-1].mlp.parameters())
        target_device = ref_param.device
        # Keep adapter parameters in float32 for stable online gradient updates
        adapter_dtype = torch.float32

        self.cms_modules: Dict[int, GatedMultiScaleLoRAMLP] = {}
        for idx in self.injected_layer_indices:
            base_mlp = layers[idx].mlp
            if isinstance(base_mlp, GatedMultiScaleLoRAMLP):
                wrapped = base_mlp
            else:
                wrapped = GatedMultiScaleLoRAMLP(
                    base_mlp=base_mlp,
                    d_model=d_model,
                    ranks=config.lora_ranks,
                    alphas=config.lora_alphas,
                    dropout=config.lora_dropout,
                )
                wrapped.branches.to(device=target_device, dtype=adapter_dtype)
                layers[idx].mlp = wrapped
            self.cms_modules[idx] = wrapped

        # Independent gradient accumulators and step counters per timescale level (1, 2, 3)
        self._grad_accum: Dict[int, Dict[str, torch.Tensor]] = {1: {}, 2: {}, 3: {}}
        self._accum_steps: Dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.update_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}
        self.reset_counts: Dict[int, int] = {1: 0, 2: 0, 3: 0}

    @staticmethod
    def _locate_decoder_layers(backbone: nn.Module) -> nn.ModuleList:
        if hasattr(backbone, "model") and hasattr(backbone.model, "layers"):
            return backbone.model.layers
        if hasattr(backbone, "layers"):
            return backbone.layers
        raise ValueError("Không tìm thấy danh sách decoder layers (`model.layers`) trong backbone.")

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def set_active_levels(self, levels: Sequence[int] = (1, 2, 3)) -> None:
        tup = tuple(sorted(set(int(l) for l in levels if int(l) in (1, 2, 3))))
        for mod in self.cms_modules.values():
            mod.active_levels = tup

    def get_gate_activations(self) -> Dict[str, float]:
        means = {1: [], 2: [], 3: []}
        for mod in self.cms_modules.values():
            for lvl in (1, 2, 3):
                means[lvl].append(mod.last_gate_means.get(lvl, 0.5))
        return {
            f"g{lvl}": round(sum(vals) / max(1, len(vals)), 4)
            for lvl, vals in means.items()
        }

    def iter_level_parameters(self, level: int) -> List[Tuple[str, nn.Parameter]]:
        key = str(int(level))
        out: List[Tuple[str, nn.Parameter]] = []
        for idx in self.injected_layer_indices:
            branch = self.cms_modules[idx].branches[key]
            for pname, p in branch.named_parameters():
                out.append((f"layer_{idx}.level_{level}.{pname}", p))
        return out

    def count_adapter_parameters(self) -> Dict[str, int]:
        counts = {}
        total = 0
        for lvl in (1, 2, 3):
            c = sum(p.numel() for _, p in self.iter_level_parameters(lvl))
            counts[f"level_{lvl}"] = c
            total += c
        counts["total_adapter_params"] = total
        counts["total_backbone_params"] = sum(p.numel() for p in self.backbone.parameters()) - total
        return counts

    def build_peft_lora_config(self, level: int = 3) -> Any:
        """
        Builds an official HuggingFace `peft.LoraConfig` corresponding to a given SA-CMS level
        targeting the top-K decoder MLP projections (for PEFT ecosystem interoperability).
        """
        from peft import LoraConfig, TaskType  # type: ignore[import-not-found]

        idx = max(0, min(2, int(level) - 1))
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_ranks[idx],
            lora_alpha=int(self.config.lora_alphas[idx]),
            lora_dropout=self.config.lora_dropout,
            target_modules=["gate_proj", "up_proj", "down_proj"],
            layers_to_transform=self.injected_layer_indices,
            bias="none",
        )

    def forward(self, **kwargs: Any) -> Any:
        return self.backbone(**kwargs)

    @torch.no_grad()
    def generate_intent_json(self, query: str, max_new_tokens: int = 96) -> str:
        """
        Step 1 (Intent Router): Uses Qwen2.5-3B-Instruct to emit a short JSON object
        extracting `topic` and `target_type` (`theory` | `example` | `exercise` | `all`).
        Returns empty string when running on a tiny test tokenizer without chat template.
        """
        tok = self.tokenizer
        if not hasattr(self.backbone, "generate") or not hasattr(tok, "apply_chat_template"):
            return ""
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn là bộ định tuyến ý định câu hỏi học thuật. Hãy trích xuất chủ đề (topic) và "
                    "loại khối kiến thức cần tìm (target_type) thuộc 1 trong 4 giá trị: "
                    "'theory', 'example', 'exercise', 'all'. Chỉ trả về duy nhất 1 JSON hợp lệ dạng: "
                    '{"topic": "...", "target_type": "theory|example|exercise|all"}'
                ),
            },
            {"role": "user", "content": f"Câu hỏi: {query}"},
        ]
        try:
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(rendered, return_tensors="pt", truncation=True, max_length=256)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out_ids = self.backbone.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
            return tok.decode(gen_ids, skip_special_tokens=True).strip()
        except Exception:
            return ""

    def accumulate_level_gradients(
        self,
        loss: torch.Tensor,
        levels: Sequence[int] = (1, 2, 3),
        weight: float = 1.0,
    ) -> None:
        """Computes gradients of `loss` wrt requested SA-CMS levels and accumulates into per-level buffers."""
        named_params: List[Tuple[int, str, nn.Parameter]] = []
        param_tensors: List[nn.Parameter] = []
        for lvl in levels:
            for name, p in self.iter_level_parameters(int(lvl)):
                if p.requires_grad:
                    named_params.append((int(lvl), name, p))
                    param_tensors.append(p)

        if not param_tensors:
            return

        grads = torch.autograd.grad(
            loss * float(weight),
            param_tensors,
            retain_graph=False,
            allow_unused=True,
        )
        with torch.no_grad():
            for (lvl, name, _), g in zip(named_params, grads):
                if g is None:
                    continue
                g_fp32 = g.detach().float()
                if name not in self._grad_accum[lvl]:
                    self._grad_accum[lvl][name] = g_fp32.clone()
                else:
                    self._grad_accum[lvl][name].add_(g_fp32)
            for lvl in levels:
                self._accum_steps[int(lvl)] += 1

    @torch.no_grad()
    def step_level(
        self,
        level: int,
        lr: Optional[float] = None,
        grad_clip_norm: Optional[float] = None,
    ) -> bool:
        """Applies one clipped gradient step to all `(A_l, B_l, g_l)` of `level` and clears its buffer."""
        lvl = int(level)
        if self._accum_steps[lvl] <= 0 or not self._grad_accum[lvl]:
            return False

        eta = float(lr if lr is not None else self.config.level_lrs[lvl - 1])
        clip = float(grad_clip_norm if grad_clip_norm is not None else self.config.grad_clip_norm)
        denom = float(self._accum_steps[lvl])

        # Compute global gradient norm across this level for stable clipping
        sq_norm = 0.0
        avg_grads: Dict[str, torch.Tensor] = {}
        for name, g_sum in self._grad_accum[lvl].items():
            g_avg = g_sum / denom
            avg_grads[name] = g_avg
            sq_norm += float(g_avg.pow(2).sum().item())
        total_norm = math.sqrt(sq_norm)
        clip_scale = min(1.0, clip / (total_norm + 1e-6)) if clip > 0.0 else 1.0

        for name, p in self.iter_level_parameters(lvl):
            g_avg = avg_grads.get(name)
            if g_avg is None:
                continue
            p.sub_(g_avg.to(device=p.device, dtype=p.dtype), alpha=eta * clip_scale)

        self._grad_accum[lvl].clear()
        self._accum_steps[lvl] = 0
        self.update_counts[lvl] += 1
        return True

    @torch.no_grad()
    def reset_level(self, level: int = 1) -> None:
        """
        Resets a timescale level back to zero-delta initialization
        (required for Level 1 at every Section boundary).
        """
        lvl = int(level)
        key = str(lvl)
        for idx in self.injected_layer_indices:
            self.cms_modules[idx].branches[key].reset_parameters()
        self._grad_accum[lvl].clear()
        self._accum_steps[lvl] = 0
        self.reset_counts[lvl] += 1

    @torch.no_grad()
    def extract_cms_state_dict(self) -> Dict[str, torch.Tensor]:
        """Returns a flat CPU state dict containing ONLY `(A_l, B_l)` and gates `g_l` for `.safetensors`."""
        state: Dict[str, torch.Tensor] = {}
        for lvl in (1, 2, 3):
            for name, p in self.iter_level_parameters(lvl):
                state[name] = p.detach().to("cpu").clone().contiguous()
        return state

    @torch.no_grad()
    def load_cms_state_dict(self, state: Dict[str, torch.Tensor]) -> int:
        loaded = 0
        for lvl in (1, 2, 3):
            for name, p in self.iter_level_parameters(lvl):
                if name in state:
                    p.copy_(state[name].to(device=p.device, dtype=p.dtype))
                    loaded += 1
            self._grad_accum[lvl].clear()
            self._accum_steps[lvl] = 0
        return loaded

    def save_cms_safetensors(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors = self.extract_cms_state_dict()
        metadata = {
            "backbone_model_id": str(self.config.backbone_model_id),
            "top_k_layers": str(len(self.injected_layer_indices)),
            "lora_ranks": ",".join(str(r) for r in self.config.lora_ranks),
        }
        safetensors_save_file(tensors, str(p), metadata=metadata)
        return p

    def load_cms_safetensors(self, path: Path) -> int:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp trọng số bộ nhớ: {p}")
        tensors = safetensors_load_file(str(p), device="cpu")
        return self.load_cms_state_dict(tensors)


def load_qwen_sacms_model(
    config: SACMSConfig,
    hardware_profile: Optional[Dict[str, Any]] = None,
) -> SACMSAdapterWrapper:
    """
    Loads frozen `Qwen/Qwen2.5-3B-Instruct` using the scanned hardware profile
    (supporting bfloat16/float16/float32 and optional 4-bit/8-bit bitsandbytes quantization
    on low-VRAM GPUs) and injects 3-level Gated LoRA into top-K decoder layers.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sa_cms_qwen.config import resolve_sacms_hardware_profile

    profile = hardware_profile or resolve_sacms_hardware_profile(config, demo_tiny=False)
    device = str(profile["device"])
    dtype_name = str(profile["torch_dtype"])
    dtype = getattr(torch, dtype_name, torch.float32)
    quant = str(profile.get("quantization", "none"))

    tokenizer = AutoTokenizer.from_pretrained(config.backbone_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if device == "cuda" and quant in ("4bit", "8bit"):
        try:
            from transformers import BitsAndBytesConfig

            if quant == "4bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto"
        except Exception:
            quant = "none"

    backbone = AutoModelForCausalLM.from_pretrained(config.backbone_model_id, **load_kwargs)
    if "device_map" not in load_kwargs:
        backbone.to(device)
    backbone.eval()
    return SACMSAdapterWrapper(backbone=backbone, tokenizer=tokenizer, config=config)


def build_tiny_qwen_for_testing(config: Optional[SACMSConfig] = None) -> SACMSAdapterWrapper:
    """
    Constructs a real HuggingFace `Qwen2ForCausalLM` with tiny dimensions (for fast unit/CI tests
    and offline verification without downloading 6GB weights).
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = config or SACMSConfig(
        backbone_model_id="tiny-qwen2.5-test",
        top_k_layers=2,
        lora_ranks=(4, 6, 8),
        lora_alphas=(8.0, 12.0, 16.0),
        device="cpu",
    )
    qwen_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    backbone = Qwen2ForCausalLM(qwen_cfg)
    backbone.eval()

    class _ByteTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 512):
            ids = [min(255, max(2, b)) for b in text.encode("utf-8")][: max_length - 1] + [self.eos_token_id]
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            raw = bytes(int(i) for i in ids if 2 <= int(i) <= 255)
            return raw.decode("utf-8", errors="ignore")

    return SACMSAdapterWrapper(backbone=backbone, tokenizer=_ByteTokenizer(), config=cfg)
