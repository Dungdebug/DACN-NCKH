"""
Dual-Preset Configuration System for Nested Learning Reproduction (arXiv:2512.24695v1).

Provides two built-in presets selectable via CLI (`--preset`) or interactive menu:
1. `small_gpu`: Optimized to run end-to-end on 4GB VRAM GPUs (e.g., RTX 3050 / GTX 1650 Ti) or CPU,
                using `HuggingFaceTB/SmolLM2-135M` for Section 7.3/9.1 pre-trained experiments and
                a compact HOPE / Hope-Attention backbone while preserving 100% of the paper's equations.
2. `paper_exact`: Exact architectural scales and context/frequency schedules reported in the paper:
                - Pre-trained backbones (Section 9.1): `meta-llama/Llama-3.2-3B` & `meta-llama/Llama-3.1-8B`
                - Scratch HOPE backbones (Section 9.3, Table 2): `760M` and `1.3B`
                - Lowest frequencies (Figure 7): `[512, 2048, 8192]`
                - NIAH context lengths (Table 1): `[4096, 8192, 16384]`
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional
import os
import yaml
import torch


@dataclass
class ScratchModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    d_mem: int
    mem_chunk_size: int
    proj_chunk_size: int
    conv_kernel_size: int = 4
    cms_num_levels: int = 3
    cms_lowest_freq_chunk: int = 128
    cms_base_lr: float = 1e-3
    cms_variant: str = "sequential"


@dataclass
class PretrainedCMSConfig:
    model_name_or_path: str
    fallback_models: List[str]
    cms_variant: str
    adapted_layers: str
    memory_levels_to_test: List[int]
    lowest_freq_chunks: List[int]
    cms_base_lr: float
    step_chunk_size: int
    context_lengths: List[int]
    min_recommended_vram_gb: float


@dataclass
class ReproductionPreset:
    name: str
    display_title: str
    description: str
    scratch_hope: ScratchModelConfig
    pretrained_cms: PretrainedCMSConfig
    extra_scales: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


PRESET_SMALL_GPU = ReproductionPreset(
    name="small_gpu",
    display_title="Phương án 1: Small GPU / Local Runnable (RTX 3050 / GTX 1650 Ti ~4GB VRAM hoặc CPU)",
    description=(
        "Giữ nguyên 100% phương trình toán học của bài báo (DGD, M3, CMS Eq. 70-74, §7.3, "
        "Self-Referential Titans Eq. 83-97) nhưng dùng SmolLM2-135M và HOPE cỡ nhỏ để chạy "
        "trực tiếp ngay trên laptop GPU 4GB VRAM hoặc CPU."
    ),
    scratch_hope=ScratchModelConfig(
        vocab_size=2048,
        d_model=192,
        n_layers=4,
        n_heads=4,
        d_ff=512,
        d_mem=96,
        mem_chunk_size=16,
        proj_chunk_size=16,
        conv_kernel_size=4,
        cms_num_levels=3,
        cms_lowest_freq_chunk=64,
        cms_base_lr=5e-3,
        cms_variant="sequential",
    ),
    pretrained_cms=PretrainedCMSConfig(
        model_name_or_path="HuggingFaceTB/SmolLM2-135M",
        fallback_models=["HuggingFaceTB/SmolLM2-360M"],
        cms_variant="independent",
        adapted_layers="all",
        memory_levels_to_test=[1, 2, 3, 4],
        lowest_freq_chunks=[64, 128, 256],
        cms_base_lr=2e-3,
        step_chunk_size=32,
        context_lengths=[256, 512, 1024],
        min_recommended_vram_gb=2.0,
    ),
    extra_scales={},
)


PRESET_PAPER_EXACT = ReproductionPreset(
    name="paper_exact",
    display_title="Phương án 2: Paper Exact Scale (Llama-3 3B/8B, HOPE 760M/1.3B, Context 4K–16K)",
    description=(
        "Cấu hình khớp nguyên bản các thông số quy mô lớn trong bài báo arXiv:2512.24695v1: "
        "Llama-3-3B / Llama-3-8B cho Continual Learning & Figure 7 (Lowest Freq = 512, 2K, 8K; "
        "NIAH 4K-16K), và HOPE 760M / 1.3B với vocab 32K cho Language Modeling (Table 2)."
    ),
    scratch_hope=ScratchModelConfig(
        vocab_size=32000,
        d_model=1280,
        n_layers=22,
        n_heads=16,
        d_ff=1344,  # Parameter-matched across 4 CMS levels -> ~760M total params (Table 2)
        d_mem=384,
        mem_chunk_size=16,
        proj_chunk_size=64,
        conv_kernel_size=4,
        cms_num_levels=4,
        cms_lowest_freq_chunk=2048,
        cms_base_lr=1e-3,
        cms_variant="sequential",
    ),
    pretrained_cms=PretrainedCMSConfig(
        model_name_or_path="meta-llama/Llama-3.2-3B",
        fallback_models=["meta-llama/Meta-Llama-3-8B", "meta-llama/Llama-3.1-8B"],
        cms_variant="independent",
        adapted_layers="all",
        memory_levels_to_test=[1, 2, 3, 4],
        lowest_freq_chunks=[512, 2048, 8192],
        cms_base_lr=1e-3,
        step_chunk_size=128,
        context_lengths=[4096, 8192, 16384],
        min_recommended_vram_gb=16.0,
    ),
    extra_scales={
        "hope_760m": {
            "vocab_size": 32000,
            "d_model": 1280,
            "n_layers": 22,
            "n_heads": 16,
            "d_ff": 1344,
            "d_mem": 384,
            "cms_num_levels": 4,
            "training_tokens": "30B (FineWeb-Edu + long-context)",
        },
        "hope_1_3b": {
            "vocab_size": 32000,
            "d_model": 1536,
            "n_layers": 24,
            "n_heads": 16,
            "d_ff": 1664,
            "d_mem": 512,
            "cms_num_levels": 4,
            "training_tokens": "100B (FineWeb-Edu + long-context)",
        },
        "vit_24m_fig11": {
            "dataset": "ImageNet-21K (11M images, 10,450 classes)",
            "patch_size": 16,
            "mlp_dim": 1536,
            "target_params": "24M",
        },
        "vit_86m_fig11": {
            "dataset": "ImageNet-21K (11M images, 10,450 classes)",
            "patch_size": 16,
            "mlp_dim": 3072,
            "target_params": "86M",
        },
        "lm_140m_fig12": {
            "vocab_size": 32000,
            "d_model": 768,
            "n_layers": 12,
            "n_heads": 12,
            "d_ff": 2048,
            "optimizers": ["Muon", "AdaMuon", "M3"],
        },
        "lm_1_3b_fig12": {
            "vocab_size": 32000,
            "d_model": 2048,
            "n_layers": 24,
            "n_heads": 16,
            "d_ff": 5504,
            "optimizers": ["Muon", "AdaMuon", "M3"],
        },
    },
)


PRESETS: Dict[str, ReproductionPreset] = {
    "small_gpu": PRESET_SMALL_GPU,
    "paper_exact": PRESET_PAPER_EXACT,
}


def get_preset(name: str, yaml_override_path: Optional[str] = None) -> ReproductionPreset:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    preset = PRESETS[name]
    if yaml_override_path and os.path.exists(yaml_override_path):
        with open(yaml_override_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "scratch_hope" in data:
            for k, v in data["scratch_hope"].items():
                if hasattr(preset.scratch_hope, k):
                    setattr(preset.scratch_hope, k, v)
        if "pretrained_cms" in data:
            for k, v in data["pretrained_cms"].items():
                if hasattr(preset.pretrained_cms, k):
                    setattr(preset.pretrained_cms, k, v)
    return preset


def detect_hardware_info() -> Dict[str, Any]:
    from nested_learning.hardware_planner import scan_machine_hardware, build_adaptive_training_plan

    hw = scan_machine_hardware()
    plan = build_adaptive_training_plan(hw=hw)
    acc = hw["accelerator"]
    return {
        "cuda_available": acc["cuda_available"],
        "mps_available": acc["mps_available"],
        "accelerator_type": acc["type"],
        "device_name": acc["primary_gpu_name"],
        "vram_gb": acc["primary_vram_gb"],
        "free_vram_gb": acc["primary_free_vram_gb"],
        "gpu_count": acc["gpu_count"],
        "cpu_brand": hw["cpu"]["brand"],
        "cpu_physical_cores": hw["cpu"]["physical_cores"],
        "cpu_logical_threads": hw["cpu"]["logical_threads"],
        "ram_total_gb": hw["memory"]["ram_total_gb"],
        "ram_available_gb": hw["memory"]["ram_available_gb"],
        "hardware_tier": plan["tier_id"],
        "hardware_tier_label": plan["tier_label"],
        "recommended_preset": plan["recommended_preset_for_machine"],
        "recommended_training_params": plan["training_params"],
    }
