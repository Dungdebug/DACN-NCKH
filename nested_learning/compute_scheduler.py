"""
Heterogeneous CPU + GPU Workload Scheduler & Real Hardware Telemetry Profiler.

Explicitly partitions work across this machine's hardware:
- **CPU (multi-core host, e.g. 14 physical / 20 logical threads):**
  * Concurrent HuggingFace dataset streaming & caching (`ThreadPoolExecutor`)
  * BPE tokenization, sequence packing, and pinned host-memory allocation (`pin_memory()`)
  * Lightweight scalar/low-dim tasks (Fig. 4 2D curvature, §4.3 16-dim orthogonal tasks, JSON/MD I/O)
  * Background prefetching of next stage's real dataset while GPU executes current stage
- **GPU (`cuda:0`, e.g. NVIDIA GeForce RTX 3050 Laptop 4GB VRAM):**
  * Heavy tensor ops: HOPE / Transformer++ / Titans / DeltaNet / Linear pre-training & eval
  * Multi-level CMS online gradient adaptation on `SmolLM2-135M`
  * Optimizer benchmarks (ViT Fig. 11, LM Fig. 12), Formal Languages (Table 5), MAD (Table 4), Ablations (Table 6)
  * End-to-end trained checkpoint inference & text generation
  * Automatic Ampere TF32 acceleration + VRAM cleanup between stages so 4GB VRAM never overflows
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional
import gc
import time
import psutil
import torch


class ComputeScheduler:
    """Manages explicit CPU vs GPU task assignment, pinned-memory transfers, and real hardware metrics."""

    def __init__(
        self,
        max_cpu_workers: Optional[int] = None,
        torch_num_threads: Optional[int] = None,
        pin_memory: Optional[bool] = None,
        precision: Optional[str] = None,
        hardware_plan: Optional[Dict[str, Any]] = None,
    ):
        self.has_cuda = torch.cuda.is_available()
        self.has_mps = bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and not self.has_cuda
        )
        if self.has_cuda:
            self.gpu_device = torch.device("cuda:0")
        elif self.has_mps:
            self.gpu_device = torch.device("mps")
        else:
            self.gpu_device = torch.device("cpu")
        self.cpu_device = torch.device("cpu")

        self.cpu_physical = psutil.cpu_count(logical=False) or 4
        self.cpu_logical = psutil.cpu_count(logical=True) or 4
        self.ram_total_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        self.gpu_name = (
            torch.cuda.get_device_name(0)
            if self.has_cuda
            else ("Apple Silicon MPS" if self.has_mps else "None (CPU Only)")
        )
        self.vram_total_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if self.has_cuda
            else 0.0
        )

        tp = (hardware_plan or {}).get("training_params", {})
        resolved_workers = max_cpu_workers or int(tp.get("cpu_workers", max(2, min(4, self.cpu_physical // 2))))
        resolved_threads = torch_num_threads or int(tp.get("torch_num_threads", max(2, min(8, self.cpu_physical // 2))))
        self.use_pin_memory = bool(pin_memory if pin_memory is not None else tp.get("pin_memory", self.has_cuda))
        self.precision = str(precision or tp.get("precision", "tf32" if self.has_cuda else "fp32"))
        self.hardware_tier = str((hardware_plan or {}).get("tier_id", "auto"))
        self.safe_vram_cap_mb = float(tp.get("safe_vram_cap_mb", round(self.vram_total_gb * 1024.0 * 0.75, 1) if self.has_cuda else 0.0))
        self.vram_memory_fraction = float(tp.get("vram_memory_fraction", 0.75 if self.has_cuda else 0.0))
        self.cpu_workers = resolved_workers
        self.torch_num_threads = resolved_threads

        # Reserve sensible PyTorch intra-op CPU threads so background prefetching stays smooth
        torch.set_num_threads(max(1, resolved_threads))
        if self.has_cuda:
            allow_tf32 = self.precision in ("tf32", "bf16")
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cudnn.benchmark = True

        self._cpu_pool = ThreadPoolExecutor(max_workers=resolved_workers, thread_name_prefix="nl_cpu")

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "cpu_physical_cores": self.cpu_physical,
            "cpu_logical_threads": self.cpu_logical,
            "cpu_workers": self.cpu_workers,
            "torch_num_threads": self.torch_num_threads,
            "ram_total_gb": self.ram_total_gb,
            "gpu_available": self.has_cuda or self.has_mps,
            "accelerator_device": str(self.gpu_device),
            "gpu_name": self.gpu_name,
            "vram_total_gb": self.vram_total_gb,
            "precision": self.precision,
            "pin_memory": self.use_pin_memory,
            "safe_vram_cap_mb": self.safe_vram_cap_mb,
            "vram_memory_fraction": self.vram_memory_fraction,
            "hardware_tier": self.hardware_tier,
            "workload_policy": {
                "cpu_tasks": [
                    "Async HF/local dataset streaming (TinyStories, FineWeb-Edu, WikiText-2, QASPER, BABILong, SQuAD, DBpedia-14)",
                    "BPE tokenization, sequence packing & pinned-memory DMA staging (pin_memory)",
                    "Statistical evaluation & light math (95% bootstrap CI, paired permutation/t-tests, Fig. 4 & §4.3)",
                    "Atomic JSON/Checkpoint/AI_HANDOFF_REPORT.md I/O",
                ],
                "gpu_tasks": [
                    "HOPE, Hope-Attention, Transformer++, Titans, DeltaNet, Linear forward/backward training & evaluation",
                    "SmolLM2-135M + Multi-level CMS periodic online updates (QASPER, SQuAD, BABILong, DBpedia-14)",
                    "Real-text 8-variant Table 6 Ablations, Table 5 Formal Languages, Table 4 MAD, Fig. 10-12",
                    "Live autoregressive inference from saved checkpoint (.pt) + VRAM cleanup between stages",
                ],
            },
        }

    def submit_cpu(self, fn: Callable, *args, **kwargs) -> Future:
        """Schedules an I/O, data-streaming, tokenization, or CPU-math/statistics job on the CPU thread pool."""
        return self._cpu_pool.submit(fn, *args, **kwargs)

    def run_cpu_bootstrap_ci(self, values, n_resamples: int = 2000, seed: int = 42) -> Dict[str, Any]:
        """Runs 95% bootstrap confidence interval calculation on the CPU worker pool."""
        from nested_learning.metrics import bootstrap_ci_95

        return self.submit_cpu(bootstrap_ci_95, values, n_resamples, seed).result()

    def run_cpu_paired_test(self, method_a, method_b, n_permutations: int = 2000, seed: int = 42) -> Dict[str, Any]:
        """Runs paired permutation + t-test statistical comparison on the CPU worker pool."""
        from nested_learning.metrics import paired_significance_test

        return self.submit_cpu(paired_significance_test, method_a, method_b, n_permutations, seed).result()

    def pin_for_gpu(self, tensor: torch.Tensor) -> torch.Tensor:
        """Pins a CPU tensor in page-locked host RAM for fast async DMA transfer to GPU."""
        if self.has_cuda and self.use_pin_memory and tensor.device.type == "cpu" and not tensor.is_pinned():
            try:
                return tensor.pin_memory()
            except Exception:
                return tensor
        return tensor

    def to_gpu(self, tensor: torch.Tensor) -> torch.Tensor:
        """Transfers tensor to GPU using non-blocking DMA when pinned."""
        return tensor.to(self.gpu_device, non_blocking=self.has_cuda)

    def cleanup_gpu(self) -> None:
        """Releases cached GPU blocks cleanly between stages to protect 4GB VRAM."""
        gc.collect()
        if self.has_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @contextmanager
    def profile_stage(self, assigned_compute: str):
        """
        Records real wall-clock duration, CPU utilization, process RAM, and peak GPU VRAM
        for a stage. Zero synthetic/estimated numbers — every figure is measured directly.
        """
        proc = psutil.Process()
        psutil.cpu_percent(interval=None)  # prime counter
        if self.has_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        stats: Dict[str, Any] = {"assigned_compute": assigned_compute}
        try:
            yield stats
        finally:
            if self.has_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            stats["wall_seconds"] = round(elapsed, 2)
            stats["cpu_percent"] = round(psutil.cpu_percent(interval=None), 1)
            stats["ram_rss_mb"] = round(proc.memory_info().rss / (1024 ** 2), 1)
            if self.has_cuda:
                stats["gpu_peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                stats["gpu_current_vram_mb"] = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            else:
                stats["gpu_peak_vram_mb"] = 0.0
                stats["gpu_current_vram_mb"] = 0.0

    def shutdown(self) -> None:
        self._cpu_pool.shutdown(wait=False)
