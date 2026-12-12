"""
Configuration & Hardware-Aware Resource Planner for the SA-CMS Qwen2.5-3B-Instruct System.

Automatically probes real CPU/RAM/GPU capabilities via `nested_learning.hardware_planner`
to choose safe `device`, `torch_dtype`, optional quantization (4-bit/8-bit on low VRAM),
CPU worker pool size, context length ceiling, and Self-Study QA budget, while keeping
explicit visibility on `demo_tiny`, `use_hf_embedding`, and `use_hf_nli` flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import importlib.util


REFUSAL_MESSAGE_VI = "Tài liệu được cung cấp không đề cập đến nội dung này."


@dataclass
class SACMSConfig:
    # Backbone & PEFT / Gated LoRA settings
    backbone_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    top_k_layers: int = 6  # K top decoder layers receiving 3-level Gated LoRA
    lora_ranks: Tuple[int, int, int] = (8, 16, 32)  # (r1: Paragraph, r2: Section, r3: Document)
    lora_alphas: Tuple[float, float, float] = (16.0, 32.0, 64.0)
    lora_dropout: float = 0.05

    # Phase 1: Structure Parsing, Boilerplate Filtering & Multi-Timescale Update
    max_paragraph_chars: int = 900
    max_seq_len: int = 512
    filter_boilerplate: bool = True
    level_lrs: Tuple[float, float, float] = (5e-4, 2e-4, 8e-5)  # (eta_1, eta_2, eta_3)
    grad_clip_norm: float = 1.0
    self_study_pairs_per_section: int = 2
    self_study_pairs_per_doc: int = 3
    self_study_max_new_tokens: int = 128

    # Phase 2: Vietnamese Dense Embedding, RRF (0.7 Dense / 0.3 BM25), Intent Routing & Refusal
    embedding_model_id: str = "BAAI/bge-m3"  # or "keepitreal/vietnamese-sbert"
    use_hf_embedding: bool = False  # Explicitly set True in production to use BAAI/bge-m3 / vietnamese-sbert
    top_k_retrieve: int = 5
    rrf_dense_weight: float = 0.70
    rrf_bm25_weight: float = 0.30
    rrf_k: int = 60
    block_type_bonus: float = 0.008
    cosine_refusal_threshold: float = 0.45  # Step 2 Cosine similarity refusal threshold (< 0.45 -> refuse)
    nli_model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    use_hf_nli: bool = False
    nli_entailment_threshold: float = 0.50
    max_answer_new_tokens: int = 320
    refusal_message: str = REFUSAL_MESSAGE_VI

    # Storage & Hardware Execution Policy
    repo_dir: Path = field(default_factory=lambda: Path("sa_cms_store"))
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    torch_dtype: str = "auto"  # "auto" | "bfloat16" | "float16" | "float32"
    quantization: str = "auto"  # "auto" | "none" | "4bit" | "8bit"
    cpu_workers: int = 0  # 0 -> auto from physical CPU cores
    auto_tune_hardware: bool = True


def _has_package(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


def resolve_sacms_hardware_profile(
    config: SACMSConfig,
    demo_tiny: bool = False,
    hw_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Scans real CPU/RAM/GPU hardware and derives a safe, explicit CPU/GPU execution profile
    for SA-CMS (device, dtype, quantization, CPU workers, context length & self-study budget).
    """
    if hw_override is not None:
        hw = hw_override
    else:
        from nested_learning.hardware_planner import scan_machine_hardware

        hw = scan_machine_hardware()

    acc = hw["accelerator"]
    cpu = hw["cpu"]
    mem = hw["memory"]
    phys_cores = max(1, int(cpu.get("physical_cores", 4)))
    avail_ram_gb = float(mem.get("ram_available_gb", 8.0))
    vram_gb = float(acc.get("primary_vram_gb", 0.0))
    free_vram_gb = float(acc.get("primary_free_vram_gb", 0.0))
    has_cuda = bool(acc.get("cuda_available", False))
    has_mps = bool(acc.get("mps_available", False))
    bf16_ok = bool(acc.get("bf16_supported", False))
    has_bnb = _has_package("bitsandbytes")

    # Resolve target device
    if demo_tiny:
        resolved_device = "cpu" if config.device in ("auto", "cpu") else config.device
    elif config.device == "auto":
        resolved_device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    else:
        resolved_device = config.device

    # Resolve dtype & quantization for Qwen2.5-3B-Instruct (~6 GB in fp16/bf16, ~2.3 GB in 4-bit NF4)
    warnings: List[str] = []
    if resolved_device == "cuda":
        resolved_dtype = (
            config.torch_dtype
            if config.torch_dtype != "auto"
            else ("bfloat16" if bf16_ok else "float16")
        )
        if demo_tiny:
            resolved_quant = "none"
        elif config.quantization != "auto":
            resolved_quant = config.quantization
        elif vram_gb < 7.0 or free_vram_gb < 5.5:
            if has_bnb:
                resolved_quant = "4bit"
            else:
                resolved_quant = "none"
                warnings.append(
                    f"GPU chỉ có {vram_gb} GB VRAM (trống {free_vram_gb} GB) và chưa cài `bitsandbytes` để lượng tử hóa 4-bit; "
                    "khuyến nghị cài `pip install bitsandbytes` hoặc chạy Qwen2.5-3B với CPU offload / GPU >= 8 GB VRAM."
                )
        elif vram_gb < 10.0 and has_bnb:
            resolved_quant = "8bit"
        else:
            resolved_quant = "none"
    elif resolved_device == "mps":
        resolved_dtype = "float16" if config.torch_dtype == "auto" else config.torch_dtype
        resolved_quant = "none"
    else:
        resolved_dtype = "float32" if config.torch_dtype == "auto" else config.torch_dtype
        resolved_quant = "none"

    # Safe context length, Self-Study QA budget, and CPU worker count
    cpu_workers = config.cpu_workers if config.cpu_workers > 0 else max(2, min(6, phys_cores // 2))
    if avail_ram_gb < 4.0:
        cpu_workers = min(cpu_workers, 2)

    safe_max_seq_len = int(config.max_seq_len)
    safe_ss_sec = int(config.self_study_pairs_per_section)
    safe_ss_doc = int(config.self_study_pairs_per_doc)
    if config.auto_tune_hardware and not demo_tiny:
        if resolved_device == "cuda" and (vram_gb < 6.0 or free_vram_gb < 3.5):
            safe_max_seq_len = min(safe_max_seq_len, 384)
            safe_ss_sec = min(safe_ss_sec, 1)
            safe_ss_doc = min(safe_ss_doc, 2)
        elif resolved_device == "cpu":
            safe_max_seq_len = min(safe_max_seq_len, 384)
            safe_ss_sec = min(safe_ss_sec, 1)

    # Explicit runtime mode clarity warnings (prevent silent hash/tiny confusion in production!)
    if demo_tiny:
        warnings.append(
            "Đang chạy ở chế độ `demo_tiny=True` (tiny Qwen2 test backbone, không phải Qwen2.5-3B-Instruct đầy đủ). "
            "Đặt `SA_CMS_DEMO_TINY=0` hoặc `SA_CMS_PROFILE=production` để dùng bản chính thức."
        )
    if not config.use_hf_embedding:
        warnings.append(
            f"Đang dùng embedding băm cục bộ 384-d (offline fallback) thay vì `{config.embedding_model_id}`. "
            "Đặt `SA_CMS_USE_HF_EMBED=1` (hoặc `use_hf_embedding=True`) để bật embedding ngữ nghĩa tiếng Việt chuẩn."
        )
    if not config.use_hf_nli:
        warnings.append(
            f"Đang dùng bộ kiểm chứng NLI cục bộ (offline fallback) thay vì Cross-Encoder `{config.nli_model_id}`. "
            "Đặt `SA_CMS_USE_HF_NLI=1` (hoặc `use_hf_nli=True`) để bật hậu kiểm NLI sâu."
        )

    return {
        "runtime_mode": "demo_tiny" if demo_tiny else "production_qwen",
        "backbone_model_id": config.backbone_model_id,
        "device": resolved_device,
        "torch_dtype": resolved_dtype,
        "quantization": resolved_quant,
        "embedding_backend": f"hf_transformers:{config.embedding_model_id}" if config.use_hf_embedding else "local_hash_384d_fallback",
        "nli_backend": f"hf_cross_encoder:{config.nli_model_id}" if config.use_hf_nli else "offline_nli_fallback",
        "cpu_workers": cpu_workers,
        "safe_max_seq_len": safe_max_seq_len,
        "safe_self_study_pairs_per_section": safe_ss_sec,
        "safe_self_study_pairs_per_doc": safe_ss_doc,
        "hardware_snapshot": {
            "cpu_brand": cpu.get("brand", "Unknown"),
            "cpu_physical_cores": phys_cores,
            "cpu_logical_threads": int(cpu.get("logical_threads", phys_cores)),
            "ram_available_gb": avail_ram_gb,
            "gpu_name": acc.get("primary_gpu_name", "CPU"),
            "gpu_total_vram_gb": vram_gb,
            "gpu_free_vram_gb": free_vram_gb,
            "bitsandbytes_installed": has_bnb,
        },
        "workload_partition": {
            "cpu": [
                "PDF/DOCX/DOC/TXT/MD extraction & hierarchical Document->Section->Paragraph parsing",
                "Academic boilerplate & abbreviation noise filtering",
                "Pedagogical block_type tagging (theory/example/exercise) & related_ids linking",
                "BM25 + RRF index bookkeeping, JSON structure store & snapshot/rollback I/O",
            ],
            "gpu": [
                f"Vietnamese semantic embeddings ({config.embedding_model_id}) when use_hf_embedding=True",
                "SelfStudyQAGenerator (L2 Section & L3 Document QA generation)",
                f"Backbone ({config.backbone_model_id}) + 3-level SA-CMS Gated LoRA (.safetensors) updates & generation",
                f"NLI Entailment Cross-Encoder ({config.nli_model_id}) when use_hf_nli=True",
            ],
        },
        "warnings": warnings,
    }
