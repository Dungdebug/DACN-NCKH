"""
Automatic Pre-Training Hardware Scanner & Adaptive Training Planner
for Nested Learning (arXiv:2512.24695v1).

Before starting or resuming training on ANY machine (local laptop, workstation,
cloud VM, or multi-GPU server), this module probes the REAL hardware:
  - CPU model, physical cores, logical threads, clock frequency
  - Host RAM (total & currently available) and free disk space
  - GPU count, exact model name(s), total & currently free VRAM,
    CUDA compute capability, TF32 / BF16 / FP16 support, or Apple Silicon MPS
  - Existing local checkpoints (`checkpoints/<preset>/hope_lm_real_latest.pt`)

It then classifies the machine into a concrete hardware tier and builds a safe,
optimal, zero-OOM training plan (preset, batch_size, seq_len, train_steps,
corpus sizes, precision, CPU worker pool & thread count, and ready-to-run commands).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import os
import platform
import shutil
import socket
import subprocess

import psutil
import torch


def _detect_cpu_brand() -> str:
    """Returns a human-readable CPU brand string across Windows, Linux, and macOS."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            import winreg  # type: ignore

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            brand, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if brand and str(brand).strip():
                return str(brand).strip()
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "model name" in line.lower() and ":" in line:
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                return out
        except Exception:
            pass

    proc = platform.processor() or platform.machine() or "Unknown CPU"
    return proc.strip()


def scan_machine_hardware(workspace_path: str = ".") -> Dict[str, Any]:
    """
    Probes the current machine's REAL CPU, RAM, Disk, and GPU(s).
    Zero hardcoding / zero simulation — all metrics come directly from OS, psutil, and PyTorch.
    """
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(os.path.abspath(workspace_path))
    cpu_freq = None
    try:
        cf = psutil.cpu_freq()
        if cf is not None:
            cpu_freq = {
                "current_mhz": round(float(cf.current), 1),
                "max_mhz": round(float(cf.max), 1),
            }
    except Exception:
        cpu_freq = None

    cpu_physical = int(psutil.cpu_count(logical=False) or 2)
    cpu_logical = int(psutil.cpu_count(logical=True) or cpu_physical)

    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and not has_cuda
    )

    gpus: List[Dict[str, Any]] = []
    bf16_supported = False
    tf32_supported = False
    fp16_tensor_cores = False

    if has_cuda:
        num_gpus = torch.cuda.device_count()
        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False

        for idx in range(num_gpus):
            props = torch.cuda.get_device_properties(idx)
            total_gb = round(props.total_memory / (1024 ** 3), 2)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(idx)
                free_gb = round(free_bytes / (1024 ** 3), 2)
            except Exception:
                free_gb = total_gb
            major, minor = int(props.major), int(props.minor)
            if idx == 0:
                tf32_supported = major >= 8
                fp16_tensor_cores = major >= 7
            gpus.append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "total_vram_gb": total_gb,
                    "free_vram_gb": free_gb,
                    "compute_capability": f"{major}.{minor}",
                    "multi_processor_count": int(props.multi_processor_count),
                    "tf32_supported": major >= 8,
                    "fp16_tensor_cores": major >= 7,
                }
            )

    primary_gpu_name = (
        gpus[0]["name"]
        if gpus
        else ("Apple Silicon MPS" if has_mps else "None (CPU Only)")
    )
    primary_vram_gb = gpus[0]["total_vram_gb"] if gpus else 0.0
    primary_free_vram_gb = gpus[0]["free_vram_gb"] if gpus else 0.0
    total_cluster_vram_gb = round(sum(g["total_vram_gb"] for g in gpus), 2)

    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda or "none"),
        "cpu": {
            "brand": _detect_cpu_brand(),
            "physical_cores": cpu_physical,
            "logical_threads": cpu_logical,
            "freq": cpu_freq,
        },
        "memory": {
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        },
        "accelerator": {
            "type": "cuda" if has_cuda else ("mps" if has_mps else "cpu"),
            "cuda_available": has_cuda,
            "mps_available": has_mps,
            "gpu_count": len(gpus),
            "primary_gpu_name": primary_gpu_name,
            "primary_vram_gb": primary_vram_gb,
            "primary_free_vram_gb": primary_free_vram_gb,
            "total_cluster_vram_gb": total_cluster_vram_gb,
            "bf16_supported": bf16_supported,
            "tf32_supported": tf32_supported,
            "fp16_tensor_cores": fp16_tensor_cores,
            "gpus": gpus,
        },
    }


def detect_existing_checkpoints(base_dir: str = "checkpoints") -> Dict[str, Dict[str, Any]]:
    """
    Inspects saved real checkpoints on disk (CPU map_location so GPU VRAM is untouched)
    to ensure `--resume` on a new machine stays compatible with prior training weights.
    """
    found: Dict[str, Dict[str, Any]] = {}
    root = Path(base_dir)
    if not root.exists():
        return found

    for preset_name in ("small_gpu", "paper_exact"):
        latest = root / preset_name / "hope_lm_real_latest.pt"
        if latest.exists():
            info: Dict[str, Any] = {
                "path": str(latest).replace("\\", "/"),
                "size_mb": round(latest.stat().st_size / (1024 ** 2), 2),
                "step": 0,
                "best_holdout_ppl": None,
                "config": {},
            }
            try:
                payload = torch.load(latest, map_location="cpu", weights_only=False)
                info["step"] = int(payload.get("step", 0))
                info["best_holdout_ppl"] = payload.get("best_holdout_ppl")
                info["config"] = payload.get("config", {})
            except Exception as exc:
                info["load_warning"] = f"{type(exc).__name__}: {exc}"
            found[preset_name] = info
    return found


def _classify_hardware_tier(hw: Dict[str, Any]) -> Dict[str, Any]:
    """Classifies scanned machine hardware into 1 of 6 concrete training tiers."""
    acc = hw["accelerator"]
    cpu = hw["cpu"]
    mem = hw["memory"]

    phys = max(1, int(cpu["physical_cores"]))
    ram_gb = float(mem["ram_total_gb"])
    avail_ram_gb = float(mem["ram_available_gb"])
    acc_type = acc["type"]
    vram_gb = float(acc["primary_vram_gb"])
    free_vram_gb = float(acc["primary_free_vram_gb"])
    gpu_count = int(acc["gpu_count"])
    bf16 = bool(acc["bf16_supported"])
    tf32 = bool(acc["tf32_supported"])
    fp16 = bool(acc["fp16_tensor_cores"])

    warnings: List[str] = []
    if avail_ram_gb < 4.0:
        warnings.append(
            f"RAM trống hiện tại thấp ({avail_ram_gb} GB) — sẽ giới hạn số worker CPU và kích thước bộ đệm để tránh tràn RAM."
        )
    if float(mem["disk_free_gb"]) < 5.0:
        warnings.append(
            f"Ổ đĩa còn trống ít ({mem['disk_free_gb']} GB) — lưu ý dung lượng cache HuggingFace & file checkpoint (.pt)."
        )

    # Tier selection based on real detected accelerator + VRAM
    if acc_type == "cpu":
        tier_id = "cpu_only"
        tier_label = "Tier 0 — CPU Only (Không có GPU rời)"
        default_preset = "small_gpu"
        batch_size = 4 if avail_ram_gb >= 6.0 else 2
        grad_accum_steps = 4 if batch_size <= 2 else 2
        seq_len = 64
        train_steps = 80
        baseline_steps = 50
        target_tokens = 2_000_000
        safe_vram_cap_mb = 0.0
        vram_memory_fraction = 0.0
        corpus_cfg = {"n_tinystories": 120, "n_fineweb": 80, "n_wikitext_val": 40}
        precision = "fp32"
        cpu_workers = max(2, min(4, phys // 2))
        torch_threads = max(2, min(12, phys - 1 if phys > 2 else phys))
        pin_memory = False
        struct_hope_cfg = {
            "micro_batch_size": 2,
            "grad_accum_steps": 4,
            "chunk_size": 256,
            "target_tokens": 2_000_000,
            "max_vram_mb": 0.0,
            "vram_memory_fraction": 0.0,
        }
        rationale = (
            f"Máy không có GPU CUDA/MPS ({cpu['brand']}, {phys} nhân vật lý, {ram_gb}GB RAM). "
            "Chọn preset `small_gpu` chạy hoàn toàn trên CPU với batch=4, grad_accum=2, seq=64 để đảm bảo ổn định."
        )
    elif acc_type == "mps":
        tier_id = "mps_apple"
        tier_label = "Tier 1 — Apple Silicon GPU (MPS)"
        default_preset = "small_gpu"
        batch_size = 6 if ram_gb >= 16.0 else 4
        grad_accum_steps = 2
        seq_len = 96
        train_steps = 160
        baseline_steps = 100
        target_tokens = 20_000_000
        safe_vram_cap_mb = round(min(ram_gb * 0.5, 8.0) * 1024.0, 1)
        vram_memory_fraction = 0.70
        corpus_cfg = {"n_tinystories": 240, "n_fineweb": 160, "n_wikitext_val": 60}
        precision = "fp32"
        cpu_workers = max(2, min(4, phys // 2))
        torch_threads = max(2, min(8, phys // 2))
        pin_memory = False
        struct_hope_cfg = {
            "micro_batch_size": 6,
            "grad_accum_steps": 3,
            "chunk_size": 384,
            "target_tokens": 20_000_000,
            "max_vram_mb": safe_vram_cap_mb,
            "vram_memory_fraction": vram_memory_fraction,
        }
        rationale = (
            f"Phát hiện Apple Silicon MPS ({ram_gb}GB Unified Memory). "
            "Chọn preset `small_gpu` tối ưu trên MPS với batch=6, grad_accum=2, seq=96."
        )
    elif vram_gb < 6.0:
        tier_id = "gpu_low_vram"
        tier_label = "Tier 2 — Entry / Laptop GPU (≤ 6 GB VRAM)"
        default_preset = "small_gpu"
        batch_size = 8
        grad_accum_steps = 2
        seq_len = 96
        train_steps = 160
        baseline_steps = 100
        target_tokens = 60_000_000
        vram_memory_fraction = 0.75
        safe_vram_cap_mb = round(max(1536.0, vram_gb * 1024.0 * vram_memory_fraction), 1)
        corpus_cfg = {"n_tinystories": 280, "n_fineweb": 180, "n_wikitext_val": 80}
        precision = "tf32" if tf32 else ("fp16" if fp16 else "fp32")
        cpu_workers = max(2, min(4, phys // 3 or 2))
        torch_threads = max(2, min(8, phys // 2))
        pin_memory = True
        struct_hope_cfg = {
            "micro_batch_size": 8 if vram_gb <= 4.2 else 10,
            "grad_accum_steps": 2,
            "chunk_size": 512,
            "target_tokens": 60_000_000,
            "max_vram_mb": safe_vram_cap_mb,
            "vram_memory_fraction": vram_memory_fraction,
        }
        rationale = (
            f"Phát hiện GPU {acc['primary_gpu_name']} ({vram_gb}GB VRAM, còn trống {free_vram_gb}GB). "
            f"Chọn preset `small_gpu`, trần VRAM an toàn {safe_vram_cap_mb} MB ({int(vram_memory_fraction*100)}%) + "
            f"precision={precision} để chạy ổn định không tràn VRAM."
        )
    elif vram_gb < 14.0:
        tier_id = "gpu_mid_vram"
        tier_label = "Tier 3 — Mid-Range GPU (6 – 14 GB VRAM)"
        default_preset = "small_gpu"
        batch_size = 16
        grad_accum_steps = 2
        seq_len = 128
        train_steps = 320
        baseline_steps = 160
        target_tokens = 100_000_000
        vram_memory_fraction = 0.82
        safe_vram_cap_mb = round(vram_gb * 1024.0 * vram_memory_fraction, 1)
        corpus_cfg = {"n_tinystories": 500, "n_fineweb": 320, "n_wikitext_val": 120}
        precision = "bf16" if bf16 else ("fp16" if fp16 else "fp32")
        cpu_workers = max(2, min(6, phys // 2))
        torch_threads = max(2, min(8, phys // 2))
        pin_memory = True
        struct_hope_cfg = {
            "micro_batch_size": 16,
            "grad_accum_steps": 2,
            "chunk_size": 512,
            "target_tokens": 100_000_000,
            "max_vram_mb": safe_vram_cap_mb,
            "vram_memory_fraction": vram_memory_fraction,
        }
        rationale = (
            f"Phát hiện GPU tầm trung {acc['primary_gpu_name']} ({vram_gb}GB VRAM, trống {free_vram_gb}GB). "
            f"Tăng batch_size=16, grad_accum=2, seq_len=128, 320 bước và trần VRAM {safe_vram_cap_mb} MB."
        )
    elif vram_gb < 32.0:
        tier_id = "gpu_high_vram"
        tier_label = "Tier 4 — High-End Workstation / Cloud GPU (14 – 32 GB VRAM)"
        default_preset = "paper_exact" if vram_gb >= 16.0 else "small_gpu"
        batch_size = 16 if default_preset == "small_gpu" else 8
        grad_accum_steps = 2 if default_preset == "small_gpu" else 4
        seq_len = 192
        train_steps = 500
        baseline_steps = 240
        target_tokens = 150_000_000
        vram_memory_fraction = 0.85
        safe_vram_cap_mb = round(vram_gb * 1024.0 * vram_memory_fraction, 1)
        corpus_cfg = {"n_tinystories": 900, "n_fineweb": 600, "n_wikitext_val": 160}
        precision = "bf16" if bf16 else ("fp16" if fp16 else "fp32")
        cpu_workers = max(4, min(8, phys // 2))
        torch_threads = max(4, min(12, phys // 2))
        pin_memory = True
        struct_hope_cfg = {
            "micro_batch_size": 24,
            "grad_accum_steps": 2,
            "chunk_size": 512,
            "target_tokens": 150_000_000,
            "max_vram_mb": safe_vram_cap_mb,
            "vram_memory_fraction": vram_memory_fraction,
        }
        rationale = (
            f"Phát hiện GPU VRAM lớn {acc['primary_gpu_name']} ({vram_gb}GB VRAM, trống {free_vram_gb}GB). "
            "Đủ khả năng chạy `paper_exact` (Llama-3-3B/8B, HOPE quy mô lớn) hoặc train tiếp checkpoint `small_gpu` ở tốc độ cao."
        )
    else:
        tier_id = "gpu_datacenter"
        tier_label = f"Tier 5 — Datacenter / Multi-GPU ({gpu_count}x GPU, {acc['total_cluster_vram_gb']} GB Total VRAM)"
        default_preset = "paper_exact"
        batch_size = 16
        grad_accum_steps = 4
        seq_len = 256
        train_steps = 1000
        baseline_steps = 400
        target_tokens = 300_000_000
        vram_memory_fraction = 0.88
        safe_vram_cap_mb = round(vram_gb * 1024.0 * vram_memory_fraction, 1)
        corpus_cfg = {"n_tinystories": 2000, "n_fineweb": 1500, "n_wikitext_val": 250}
        precision = "bf16" if bf16 else "tf32"
        cpu_workers = max(4, min(12, phys // 2))
        torch_threads = max(4, min(16, phys // 2))
        pin_memory = True
        struct_hope_cfg = {
            "micro_batch_size": 32,
            "grad_accum_steps": 2,
            "chunk_size": 512,
            "target_tokens": 300_000_000,
            "max_vram_mb": safe_vram_cap_mb,
            "vram_memory_fraction": vram_memory_fraction,
        }
        rationale = (
            f"Phát hiện cụm GPU máy chủ {gpu_count}x {acc['primary_gpu_name']} ({acc['total_cluster_vram_gb']}GB tổng VRAM). "
            "Khuyến nghị chạy `paper_exact` với BF16, seq_len=256, 1000+ bước trên tập FineWeb-Edu + TinyStories mở rộng."
        )

    # Dynamic OOM Guard: if CUDA GPU is currently busy with other processes and has low FREE VRAM
    if acc_type == "cuda" and free_vram_gb > 0:
        free_cap_mb = round(free_vram_gb * 1024.0 * 0.82, 1)
        if free_cap_mb < safe_vram_cap_mb:
            safe_vram_cap_mb = max(1024.0, free_cap_mb)
            struct_hope_cfg["max_vram_mb"] = safe_vram_cap_mb
        if free_vram_gb < 2.2:
            batch_size = max(2, batch_size // 2)
            grad_accum_steps = min(8, grad_accum_steps * 2)
            seq_len = min(seq_len, 64)
            struct_hope_cfg["micro_batch_size"] = max(2, struct_hope_cfg["micro_batch_size"] // 2)
            struct_hope_cfg["grad_accum_steps"] = min(8, struct_hope_cfg["grad_accum_steps"] * 2)
            warnings.append(
                f"VRAM trống thực tế chỉ còn {free_vram_gb} GB / {vram_gb} GB — tự động hạ batch_size={batch_size}, "
                f"tăng grad_accum_steps={grad_accum_steps}, seq_len={seq_len} để chống CUDA OOM."
            )
        elif free_vram_gb < 4.5 and batch_size > 8:
            batch_size = 8
            grad_accum_steps = max(grad_accum_steps, 2)
            seq_len = min(seq_len, 96)
            struct_hope_cfg["micro_batch_size"] = min(struct_hope_cfg["micro_batch_size"], 8)
            warnings.append(
                f"VRAM trống hiện tại là {free_vram_gb} GB / {vram_gb} GB — tự động giới hạn batch_size={batch_size}, "
                f"seq_len={seq_len}, trần VRAM={safe_vram_cap_mb} MB để đảm bảo an toàn."
            )

    if avail_ram_gb < 4.0:
        cpu_workers = min(cpu_workers, 2)
        corpus_cfg = {k: max(40, v // 2) for k, v in corpus_cfg.items()}

    return {
        "tier_id": tier_id,
        "tier_label": tier_label,
        "default_preset": default_preset,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "seq_len": seq_len,
        "train_steps": train_steps,
        "max_steps": train_steps,
        "baseline_steps": baseline_steps,
        "target_tokens": target_tokens,
        "safe_vram_cap_mb": safe_vram_cap_mb,
        "vram_memory_fraction": vram_memory_fraction,
        "corpus": corpus_cfg,
        "struct_hope_params": struct_hope_cfg,
        "precision": precision,
        "cpu_workers": cpu_workers,
        "torch_num_threads": torch_threads,
        "pin_memory": pin_memory,
        "rationale": rationale,
        "warnings": warnings,
    }


def build_adaptive_training_plan(
    hw: Optional[Dict[str, Any]] = None,
    existing_checkpoints: Optional[Dict[str, Dict[str, Any]]] = None,
    preset_override: Optional[str] = None,
    resume: bool = False,
    fresh: bool = False,
    user_train_steps: Optional[int] = None,
    user_batch_size: Optional[int] = None,
    user_seq_len: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Combines the real hardware scan with existing checkpoints & user CLI flags
    to output the final concrete training plan.
    """
    if hw is None:
        hw = scan_machine_hardware()
    if existing_checkpoints is None:
        existing_checkpoints = detect_existing_checkpoints()

    tier = _classify_hardware_tier(hw)
    warnings = list(tier["warnings"])

    # Smart preset selection:
    # - If user explicitly gave --preset, honor it.
    # - If user passed --resume (not --fresh) and a `small_gpu` checkpoint exists on disk,
    #   preserve `small_gpu` so weights load cleanly even when moving to a stronger GPU!
    resume_note: Optional[str] = None
    if preset_override:
        selected_preset = preset_override
    elif resume and not fresh and "small_gpu" in existing_checkpoints and tier["default_preset"] != "small_gpu":
        selected_preset = "small_gpu"
        ckpt_step = existing_checkpoints["small_gpu"]["step"]
        resume_note = (
            f"Phát hiện checkpoint thật `small_gpu` (step {ckpt_step}) từ máy trước trong khi máy mới mạnh hơn "
            f"({tier['tier_label']}). Giữ kiến trúc `small_gpu` để nối tiếp trọng số (resume), "
            "đồng thời tăng batch_size/steps/workers theo sức mạnh phần cứng mới!"
        )
    else:
        selected_preset = tier["default_preset"]

    # When resuming `small_gpu` on a high/datacenter GPU, allow larger batch size safely
    batch_size = tier["batch_size"]
    if selected_preset == "small_gpu" and tier["tier_id"] in ("gpu_high_vram", "gpu_datacenter"):
        batch_size = 24 if tier["tier_id"] == "gpu_high_vram" else 32
        if hw["accelerator"]["primary_free_vram_gb"] < 8.0:
            batch_size = 16

    seq_len = tier["seq_len"]
    train_steps = tier["train_steps"]
    baseline_steps = tier["baseline_steps"]

    # If resuming an existing checkpoint whose step >= planned train_steps, automatically extend target steps!
    ckpt_info = existing_checkpoints.get(selected_preset)
    if resume and not fresh and ckpt_info and user_train_steps is None:
        prev_step = int(ckpt_info.get("step", 0))
        if prev_step >= train_steps:
            train_steps = prev_step + max(80, tier["train_steps"] // 2)
            resume_note = (
                (resume_note + " " if resume_note else "")
                + f"Checkpoint hiện đang ở step {prev_step} — tự động đặt mục tiêu train tiếp lên {train_steps} bước."
            )

    # Apply explicit user CLI overrides if provided
    if user_train_steps is not None:
        train_steps = int(user_train_steps)
    if user_batch_size is not None:
        batch_size = int(user_batch_size)
    if user_seq_len is not None:
        seq_len = int(user_seq_len)

    # Safety warning if user forces paper_exact on a small GPU (< 14GB)
    if selected_preset == "paper_exact" and hw["accelerator"]["primary_vram_gb"] < 14.0:
        warnings.append(
            f"Bạn chọn preset `paper_exact` nhưng máy chỉ có {hw['accelerator']['primary_vram_gb']} GB VRAM "
            "(cần >= 16 GB VRAM cho Llama-3-3B / HOPE-760M). Khuyến nghị dùng `--preset small_gpu`."
        )

    # Check if previous machine in results/training_state_<preset>.json had different hardware
    migration_info: Optional[Dict[str, Any]] = None
    state_file = Path("results") / f"training_state_{selected_preset}.json"
    if state_file.exists():
        try:
            prev_state = json.loads(state_file.read_text(encoding="utf-8"))
            env = prev_state.get("environment", {})
            prev_hw = env.get("hardware", env)
            prev_gpu = prev_hw.get("device_name")
            curr_gpu = hw["accelerator"]["primary_gpu_name"]
            if prev_gpu and prev_gpu != curr_gpu:
                migration_info = {
                    "previous_gpu": prev_gpu,
                    "previous_vram_gb": prev_hw.get("vram_gb", 0.0),
                    "current_gpu": curr_gpu,
                    "current_vram_gb": hw["accelerator"]["primary_vram_gb"],
                }
        except Exception:
            pass

    rec_resume_cmd = (
        f"python -u run_paper.py --preset {selected_preset} --experiment real_pretrain "
        f"--resume --train-steps {train_steps} --batch-size {batch_size} --seq-len {seq_len}"
    )
    rec_fresh_cmd = (
        f"python -u run_paper.py --preset {selected_preset} --experiment all "
        f"--fresh --train-steps {train_steps} --batch-size {batch_size} --seq-len {seq_len}"
    )

    return {
        "hardware": hw,
        "tier_id": tier["tier_id"],
        "tier_label": tier["tier_label"],
        "selected_preset": selected_preset,
        "recommended_preset_for_machine": tier["default_preset"],
        "training_params": {
            "batch_size": batch_size,
            "grad_accum_steps": int(tier["grad_accum_steps"]),
            "seq_len": seq_len,
            "effective_batch_tokens": int(batch_size * int(tier["grad_accum_steps"]) * seq_len),
            "train_steps": train_steps,
            "max_steps": train_steps,
            "baseline_steps": min(baseline_steps, train_steps),
            "target_tokens": int(tier["target_tokens"]),
            "precision": tier["precision"],
            "safe_vram_cap_mb": float(tier["safe_vram_cap_mb"]),
            "vram_memory_fraction": float(tier["vram_memory_fraction"]),
            "pin_memory": tier["pin_memory"],
            "cpu_workers": tier["cpu_workers"],
            "torch_num_threads": tier["torch_num_threads"],
            "corpus": tier["corpus"],
            "struct_hope_params": tier["struct_hope_params"],
        },
        "existing_checkpoints": existing_checkpoints,
        "hardware_migration": migration_info,
        "rationale": tier["rationale"],
        "resume_note": resume_note,
        "warnings": warnings,
        "recommended_commands": {
            "continue_training": rec_resume_cmd,
            "fresh_full_pipeline": rec_fresh_cmd,
        },
    }


def format_hardware_plan_report(plan: Dict[str, Any]) -> str:
    """Formats a crisp, readable Vietnamese pre-training hardware scan & plan report."""
    hw = plan["hardware"]
    cpu = hw["cpu"]
    mem = hw["memory"]
    acc = hw["accelerator"]
    tp = plan["training_params"]

    lines = [
        "=" * 92,
        "QUÉT PHẦN CỨNG MÁY HIỆN TẠI (CPU / RAM / GPU) & ĐỀ XUẤT PHƯƠNG ÁN HUẤN LUYỆN",
        "=" * 92,
        f"  Máy / Hệ điều hành : {hw['hostname']} | {hw['os']} | Python {hw['python_version']} | PyTorch {hw['torch_version']}",
        f"  CPU                : {cpu['brand']}",
        f"                       {cpu['physical_cores']} nhân vật lý / {cpu['logical_threads']} luồng"
        + (f" ({cpu['freq']['max_mhz']} MHz max)" if cpu.get("freq") and cpu["freq"].get("max_mhz") else ""),
        f"  RAM & Ổ đĩa        : RAM {mem['ram_total_gb']} GB (đang trống {mem['ram_available_gb']} GB) | Ổ đĩa trống {mem['disk_free_gb']} GB",
    ]

    if acc["cuda_available"]:
        for g in acc["gpus"]:
            caps = []
            if g["tf32_supported"]:
                caps.append("TF32")
            if acc["bf16_supported"]:
                caps.append("BF16")
            if g["fp16_tensor_cores"]:
                caps.append("FP16-TC")
            cap_str = ", ".join(caps) if caps else "FP32"
            lines.append(
                f"  GPU [{g['index']}]            : {g['name']} | VRAM {g['total_vram_gb']} GB "
                f"(đang trống {g['free_vram_gb']} GB) | CC {g['compute_capability']} | {cap_str}"
            )
    else:
        lines.append(f"  GPU / Accelerator  : {acc['primary_gpu_name']} (CUDA không khả dụng)")

    lines.extend(
        [
            "-" * 92,
            f"  Phân hạng phần cứng: {plan['tier_label']}",
            f"  Phương án áp dụng  : preset=`{plan['selected_preset']}` | precision=`{tp['precision']}` | pin_memory={tp['pin_memory']}",
            f"  Phân bổ CPU        : {tp['cpu_workers']} worker stream/tokenize HF | {tp['torch_num_threads']} PyTorch intra-op threads",
            f"  Tham số huấn luyện : batch_size={tp['batch_size']} | grad_accum={tp.get('grad_accum_steps', 1)} | seq_len={tp['seq_len']} | "
            f"max_steps={tp['train_steps']} | target_tokens={tp.get('target_tokens', 0):,}",
            f"  Trần VRAM an toàn  : {tp.get('safe_vram_cap_mb', 0.0)} MB ({int(tp.get('vram_memory_fraction', 0.0)*100)}% GPU)",
            f"  Quy mô dữ liệu thật: TinyStories={tp['corpus']['n_tinystories']}, "
            f"FineWeb-Edu={tp['corpus']['n_fineweb']}, WikiText-2={tp['corpus']['n_wikitext_val']} văn bản",
            f"  Lý do lựa chọn     : {plan['rationale']}",
        ]
    )

    if plan.get("existing_checkpoints"):
        ck_parts = [
            f"{k} (step {v['step']}, {v['size_mb']} MB, best_ppl={v.get('best_holdout_ppl')})"
            for k, v in plan["existing_checkpoints"].items()
        ]
        lines.append(f"  Checkpoint sẵn có  : {', '.join(ck_parts)}")

    if plan.get("hardware_migration"):
        m = plan["hardware_migration"]
        lines.append(
            f"  Chuyển máy phát hiện: Trước đây train trên `{m['previous_gpu']}` ({m['previous_vram_gb']} GB) "
            f"-> Máy hiện tại `{m['current_gpu']}` ({m['current_vram_gb']} GB)"
        )

    if plan.get("resume_note"):
        lines.append(f"  Ghi chú Resume     : {plan['resume_note']}")

    for w in plan.get("warnings", []):
        lines.append(f"  [CẢNH BÁO]         : {w}")

    lines.extend(
        [
            "-" * 92,
            f"  Lệnh train tiếp đề xuất : {plan['recommended_commands']['continue_training']}",
            f"  Lệnh train mới từ đầu   : {plan['recommended_commands']['fresh_full_pipeline']}",
            "=" * 92,
        ]
    )
    return "\n".join(lines)


def save_hardware_plan(plan: Dict[str, Any], out_path: str = "results/hardware_plan.json") -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


if __name__ == "__main__":
    p = build_adaptive_training_plan(resume=True)
    save_hardware_plan(p)
    print(format_hardware_plan_report(p))
