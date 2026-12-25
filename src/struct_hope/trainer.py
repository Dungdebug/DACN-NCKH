"""
Overnight-Safe From-Scratch Trainer for BaselineHOPE & StructHOPE on GTX 1650 Ti (4GB VRAM).

Includes:
  - Hard 0.75 VRAM cap (`torch.cuda.set_per_process_memory_fraction(0.75)` -> 3,072 MB)
  - FP16 AMP + GradScaler (never bfloat16) with FP32 recurrent memory states
  - Truncated BPTT (windowed `.backward()` + `.detach()`)
  - Immutable milestone checkpointing at `20,000,000` tokens (`checkpoint_20m.pt`)
  - FP16 NaN Guard & Auto-Rollback, Atomic `.tmp` Checkpointing, `--resume`, `.jsonl` logger
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.struct_hope.models import HopeConfig, HopeLanguageModel, detach_memory_states


@dataclass
class TrainConfig:
    arch: str = "struct_hope"
    train_bin: str = ""
    val_bin: str = ""
    output_dir: str = "checkpoints/struct_hope_run"
    log_jsonl: str = "results/struct_hope_train_log.jsonl"

    seed: int = 42
    target_tokens: int = 60_000_000
    max_steps: Optional[int] = None
    micro_batch_size: int = 10
    grad_accum_steps: int = 2
    chunk_size: int = 512
    tbptt_chunks: int = 2

    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.05
    warmup_steps: int = 200
    max_grad_norm: float = 1.0

    eval_interval_steps: int = 200
    eval_chunks: int = 32
    log_interval_steps: int = 10
    save_interval_sec: float = 1800.0
    max_vram_mb: float = 3072.0
    vram_memory_fraction: float = 0.75
    milestone_tokens: Tuple[int, ...] = (20_000_000,)
    resume: bool = False
    cpu_threads: int = 0
    step_cooldown_ms: float = 0.0
    max_gpu_temp_c: float = 0.0
    low_priority: bool = False


def _query_gpu_temp_c() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", errors="ignore").strip().splitlines()
        if out:
            return float(out[0].strip())
    except Exception:
        return None
    return None


def _apply_thermal_and_cpu_limits(train_cfg: TrainConfig) -> None:
    if train_cfg.cpu_threads and train_cfg.cpu_threads > 0:
        n_thr = max(1, int(train_cfg.cpu_threads))
        os.environ["OMP_NUM_THREADS"] = str(n_thr)
        os.environ["MKL_NUM_THREADS"] = str(n_thr)
        try:
            torch.set_num_threads(n_thr)
        except Exception:
            pass
    if train_cfg.low_priority and sys.platform == "win32":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
        except Exception:
            pass


class MemmapStreamCursor:
    def __init__(self, bin_path: Path, batch_size: int, chunk_size: int) -> None:
        self.data = np.memmap(str(bin_path), dtype=np.uint16, mode="r")
        self.n_tokens = int(self.data.size)
        self.batch_size = max(1, int(batch_size))
        self.chunk_size = int(chunk_size)
        if self.n_tokens < self.chunk_size + 2:
            raise ValueError(f"Binary corpus too small ({self.n_tokens} tokens) for chunk_size={self.chunk_size}")
        self.stride = max(self.chunk_size + 1, self.n_tokens // self.batch_size)
        self.cursor = 0

    def next_chunk(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        max_start = self.n_tokens - self.chunk_size - 1
        for lane in range(self.batch_size):
            pos = (self.cursor + lane * self.stride) % max(1, max_start)
            seg = self.data[pos : pos + self.chunk_size + 1]
            xs.append(seg[:-1].astype(np.int64, copy=False))
            ys.append(seg[1:].astype(np.int64, copy=False))
        self.cursor = (self.cursor + self.chunk_size) % max(1, max_start)
        x = torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys, axis=0)).to(device, non_blocking=True)
        return x, y


def _atomic_save_checkpoint(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(path))


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


@torch.no_grad()
def evaluate_perplexity(
    model: HopeLanguageModel,
    val_bin: Path,
    chunk_size: int,
    eval_chunks: int,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    model.eval()
    cursor = MemmapStreamCursor(val_bin, batch_size=1, chunk_size=chunk_size)
    mem_states = model.init_memory_states(1, device)
    losses: List[float] = []
    for _ in range(max(1, eval_chunks)):
        x, y = cursor.next_chunk(device)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
            _, loss, mem_states = model(x, targets=y, memory_states=mem_states)
        mem_states = detach_memory_states(mem_states)
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    model.train()
    mean_loss = float(sum(losses) / len(losses)) if losses else float("inf")
    ppl = math.exp(min(20.0, mean_loss)) if math.isfinite(mean_loss) else float("inf")
    return {"val_loss": round(mean_loss, 5), "val_ppl": round(ppl, 3)}


def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_training(
    model: HopeLanguageModel,
    model_cfg: HopeConfig,
    train_cfg: TrainConfig,
    smoke_test_only: bool = False,
) -> Dict[str, Any]:
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    use_amp = bool(use_cuda)

    _apply_thermal_and_cpu_limits(train_cfg)

    if use_cuda and 0.1 <= float(train_cfg.vram_memory_fraction) <= 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(float(train_cfg.vram_memory_fraction), device=0)
        except Exception:
            pass

    torch.manual_seed(train_cfg.seed)
    model = model.to(device)
    if use_cuda:
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=train_cfg.lr, betas=(0.9, 0.95), weight_decay=train_cfg.weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    train_cursor = MemmapStreamCursor(
        Path(train_cfg.train_bin), batch_size=train_cfg.micro_batch_size, chunk_size=train_cfg.chunk_size
    )
    val_bin_path = Path(train_cfg.val_bin) if train_cfg.val_bin and Path(train_cfg.val_bin).exists() else None

    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"
    log_path = Path(train_cfg.log_jsonl)

    tokens_per_step = train_cfg.micro_batch_size * train_cfg.chunk_size * train_cfg.grad_accum_steps
    total_steps = (
        100
        if smoke_test_only
        else (
            int(train_cfg.max_steps)
            if train_cfg.max_steps is not None
            else max(1, math.ceil(train_cfg.target_tokens / max(1, tokens_per_step)))
        )
    )

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    lr_scale = 1.0
    nan_rollbacks = 0
    saved_milestones: set = set()

    resume_ckpt = latest_ckpt if latest_ckpt.exists() else (best_ckpt if best_ckpt.exists() else None)
    if train_cfg.resume and resume_ckpt is not None and not smoke_test_only:
        ckpt = torch.load(str(resume_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        train_cursor.cursor = int(ckpt.get("data_cursor", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        saved_milestones = set(int(m) for m in ckpt.get("saved_milestones", []))

    mem_states = model.init_memory_states(train_cfg.micro_batch_size, device)
    last_save_t = time.monotonic()
    t_run0 = time.perf_counter()
    step_losses: List[float] = []

    for step in range(start_step + 1, total_steps + 1):
        t_step0 = time.perf_counter()
        cur_lr = _cosine_lr(
            step - 1,
            min(train_cfg.warmup_steps, max(5, total_steps // 10)),
            total_steps,
            train_cfg.lr * lr_scale,
            train_cfg.min_lr * lr_scale,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        bad_step = False
        tbptt_loss: Optional[torch.Tensor] = None
        chunks_in_window = 0

        for micro_idx in range(train_cfg.grad_accum_steps):
            x, y = train_cursor.next_chunk(device)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                _, loss, mem_states = model(x, targets=y, memory_states=mem_states)
                scaled_loss = loss / float(train_cfg.grad_accum_steps)

            if loss is None or not torch.isfinite(loss):
                bad_step = True
                break

            accum_loss += float(loss.item()) / float(train_cfg.grad_accum_steps)
            tbptt_loss = scaled_loss if tbptt_loss is None else (tbptt_loss + scaled_loss)
            chunks_in_window += 1

            if chunks_in_window >= max(1, train_cfg.tbptt_chunks) or (micro_idx == train_cfg.grad_accum_steps - 1):
                scaler.scale(tbptt_loss).backward()
                mem_states = detach_memory_states(mem_states)
                tbptt_loss = None
                chunks_in_window = 0

        if bad_step or not math.isfinite(accum_loss):
            nan_rollbacks += 1
            optimizer.zero_grad(set_to_none=True)
            mem_states = model.init_memory_states(train_cfg.micro_batch_size, device)
            lr_scale = max(0.1, lr_scale * 0.5)
            if latest_ckpt.exists():
                ckpt = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                if use_amp and ckpt.get("scaler_state_dict"):
                    scaler.load_state_dict(ckpt["scaler_state_dict"])
            _append_jsonl(
                log_path,
                {
                    "event": "nan_rollback",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "new_lr_scale": lr_scale,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )
            continue

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=train_cfg.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        tokens_seen += tokens_per_step
        step_losses.append(accum_loss)
        step_dt = max(1e-6, time.perf_counter() - t_step0)
        tok_per_sec = tokens_per_step / step_dt
        vram_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0

        val_metrics: Dict[str, float] = {}
        is_eval_step = val_bin_path is not None and (step % train_cfg.eval_interval_steps == 0 or step == total_steps)
        if is_eval_step:
            val_metrics = evaluate_perplexity(
                model,
                val_bin_path,
                chunk_size=train_cfg.chunk_size,
                eval_chunks=min(16, train_cfg.eval_chunks) if smoke_test_only else train_cfg.eval_chunks,
                device=device,
                use_amp=use_amp,
            )
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                if not smoke_test_only:
                    _atomic_save_checkpoint(
                        {
                            "arch": train_cfg.arch,
                            "model_cfg": model_cfg.to_dict(),
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if use_amp else None,
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "data_cursor": train_cursor.cursor,
                            "best_val_loss": best_val_loss,
                            "saved_milestones": sorted(saved_milestones),
                        },
                        best_ckpt,
                    )

        if step == 1 or step % train_cfg.log_interval_steps == 0 or step == total_steps or is_eval_step:
            _append_jsonl(
                log_path,
                {
                    "arch": train_cfg.arch,
                    "smoke_test": smoke_test_only,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "train_loss": round(accum_loss, 5),
                    "val_loss": val_metrics.get("val_loss"),
                    "val_ppl": val_metrics.get("val_ppl"),
                    "lr": round(cur_lr, 7),
                    "vram_mb": round(vram_mb, 2),
                    "tok_per_sec": round(tok_per_sec, 1),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            )

        if not smoke_test_only and train_cfg.milestone_tokens:
            for m_tok in train_cfg.milestone_tokens:
                m_int = int(m_tok)
                if m_int > 0 and m_int not in saved_milestones and tokens_seen >= m_int:
                    tag = f"{m_int // 1_000_000}m" if m_int % 1_000_000 == 0 else str(m_int)
                    m_path = out_dir / f"checkpoint_{tag}.pt"
                    if not m_path.exists():
                        _atomic_save_checkpoint(
                            {
                                "arch": train_cfg.arch,
                                "milestone_tokens": m_int,
                                "model_cfg": model_cfg.to_dict(),
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                                "step": step,
                                "tokens_seen": tokens_seen,
                                "data_cursor": train_cursor.cursor,
                                "best_val_loss": best_val_loss,
                                "saved_milestones": sorted(saved_milestones | {m_int}),
                            },
                            m_path,
                        )
                    saved_milestones.add(m_int)
                    _append_jsonl(
                        log_path,
                        {
                            "event": "milestone_saved",
                            "arch": train_cfg.arch,
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "milestone_tokens": m_int,
                            "checkpoint_path": str(m_path),
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )

        now_t = time.monotonic()
        if not smoke_test_only and (now_t - last_save_t >= train_cfg.save_interval_sec or step == total_steps):
            _atomic_save_checkpoint(
                {
                    "arch": train_cfg.arch,
                    "model_cfg": model_cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_amp else None,
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "data_cursor": train_cursor.cursor,
                    "best_val_loss": best_val_loss,
                    "saved_milestones": sorted(saved_milestones),
                },
                latest_ckpt,
            )
            last_save_t = now_t

        # Thermal-safe pacing: duty-cycle cooldown + closed-loop GPU temperature cap
        if train_cfg.step_cooldown_ms > 0.0:
            if use_cuda:
                torch.cuda.synchronize(device)
            time.sleep(float(train_cfg.step_cooldown_ms) / 1000.0)

        if use_cuda and train_cfg.max_gpu_temp_c > 0.0 and (step % 20 == 0):
            temp_c = _query_gpu_temp_c()
            if temp_c is not None and temp_c >= train_cfg.max_gpu_temp_c:
                cool_target = max(50.0, train_cfg.max_gpu_temp_c - 6.0)
                print(
                    f"[Thermal Guard] GPU={temp_c:.1f}C >= {train_cfg.max_gpu_temp_c:.1f}C at step {step}; "
                    f"pausing until <= {cool_target:.1f}C...",
                    flush=True,
                )
                waited_s = 0.0
                while temp_c is not None and temp_c > cool_target and waited_s < 180.0:
                    time.sleep(3.0)
                    waited_s += 3.0
                    temp_c = _query_gpu_temp_c()
                print(f"[Thermal Guard] Resuming at GPU={temp_c}C after {waited_s:.0f}s cooldown.", flush=True)

    elapsed_sec = time.perf_counter() - t_run0
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    init_loss = sum(step_losses[:10]) / max(1, len(step_losses[:10])) if step_losses else float("inf")
    final_loss = sum(step_losses[-10:]) / max(1, len(step_losses[-10:])) if step_losses else float("inf")
    avg_tok_s = tokens_seen / max(1e-6, elapsed_sec)

    return {
        "arch": train_cfg.arch,
        "smoke_test_only": smoke_test_only,
        "smoke_passed": (peak_vram_mb < train_cfg.max_vram_mb) and (final_loss < init_loss) and (nan_rollbacks == 0),
        "params": model.count_parameters(),
        "device": str(device),
        "steps_completed": total_steps - start_step,
        "tokens_seen": tokens_seen,
        "initial_loss_avg10": round(init_loss, 5),
        "final_loss_avg10": round(final_loss, 5),
        "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 3) if math.isfinite(best_val_loss) else None,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "max_vram_limit_mb": train_cfg.max_vram_mb,
        "avg_tok_per_sec": round(avg_tok_s, 1),
        "est_hours_60m_tokens": round((60_000_000 / max(1.0, avg_tok_s)) / 3600.0, 2),
        "nan_rollbacks": nan_rollbacks,
        "elapsed_sec": round(elapsed_sec, 2),
        "log_jsonl": str(log_path),
    }
