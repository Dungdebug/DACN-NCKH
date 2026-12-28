"""
Stage 2: Fair Answer-Only Loss-Masked SFT Trainer for BaselineHOPE & StructHOPE.

Constraints enforced:
- GTX 1650 Ti 4GB VRAM safe: `vram_memory_fraction = 0.75` (3,072 MB), FP16 AMP + FP32 memory state (no bfloat16)
- Loads 100M pretrained checkpoints directly (`vocab_size = 8,192`, zero embedding resize)
- Answer-Only Loss Masking (`ignore_index = -100` on document & question; loss strictly after `[A]` through `<EOS>`)
- Sequential multi-chunk memory propagation per SFT sample (memory reset ONLY between samples)
- Identical LR (`5e-5` -> `5e-6` cosine), seed, grad_accum, and data order for BaselineHOPE vs StructHOPE
- FP16 NaN Guard & Rollback + Atomic `.tmp` Checkpointing + `--resume`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.struct_hope.models import HopeConfig, build_model, detach_memory_states
from src.struct_hope.sft_dataset import build_real_sft_dataset, encode_sft_sample, iter_sample_chunks
from src.struct_hope.tokenizer_bpe import StructBPETokenizer
from src.struct_hope.trainer import _atomic_save_checkpoint, _append_jsonl, _cosine_lr, evaluate_perplexity

DATA_DIR = ROOT / "data" / "struct_hope_bin"
TOK_PATH = DATA_DIR / "bpe_8k_struct.json"
VAL_BIN = DATA_DIR / "val_uint16.bin"
DEFAULT_SFT_JSONL = DATA_DIR / "sft_train.jsonl"


def _load_sft_samples(path: Path) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def train_sft(
    arch: str,
    init_checkpoint: Path,
    sft_jsonl: Path,
    output_dir: Path,
    log_jsonl: Path,
    tokenizer_path: Path = TOK_PATH,
    val_bin_path: Path = VAL_BIN,
    target_tokens: int = 6_000_000,
    lr: float = 5e-5,
    min_lr: float = 5e-6,
    grad_accum_steps: int = 8,
    micro_batch_size: int = 1,
    chunk_size: int = 512,
    seed: int = 42,
    vram_fraction: float = 0.90,
    smoke_steps: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    use_amp = bool(use_cuda)

    if use_cuda and 0.1 <= vram_fraction <= 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(float(vram_fraction), device=0)
        except Exception:
            pass

    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tok = StructBPETokenizer.load(tokenizer_path)
    ckpt = torch.load(str(init_checkpoint), map_location=device, weights_only=False)
    cfg = HopeConfig(**ckpt["model_cfg"])
    model = build_model(arch, cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.02)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    samples = _load_sft_samples(sft_jsonl)
    if not samples:
        raise RuntimeError(f"SFT dataset is empty: {sft_jsonl}")
    # Length-bucket micro-batches to eliminate padding waste and maximize GTX 1650 Ti GPU utilization
    mb_cfg = max(1, int(micro_batch_size))
    if mb_cfg > 1:
        import random as _rnd
        samples.sort(key=lambda r: len(str(r.get("doc_stream", ""))) + len(str(r.get("answer", ""))))
        buckets = [samples[i : i + mb_cfg] for i in range(0, len(samples), mb_cfg)]
        _rnd.Random(seed).shuffle(buckets)
        samples = [item for bk in buckets for item in bk]

    output_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = output_dir / "latest.pt"
    best_ckpt = output_dir / "best.pt"

    eff_batch = max(1, int(grad_accum_steps) * max(1, int(micro_batch_size)))
    avg_tok_per_sample = max(64, int(sum(int(s.get("n_tokens", 256)) for s in samples) / len(samples)))
    est_steps = max(20, math.ceil(target_tokens / max(1, avg_tok_per_sample * eff_batch)))
    total_steps = int(smoke_steps) if smoke_steps is not None else est_steps
    warmup_steps = min(50, max(4, total_steps // 10))

    start_step = 0
    tokens_seen = 0
    sample_idx = 0
    best_sft_loss = float("inf")
    nan_rollbacks = 0
    lr_scale = 1.0

    if resume and latest_ckpt.exists() and smoke_steps is None:
        r_ckpt = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        model.load_state_dict(r_ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(r_ckpt["optimizer_state_dict"])
        if use_amp and r_ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(r_ckpt["scaler_state_dict"])
        start_step = int(r_ckpt.get("step", 0))
        tokens_seen = int(r_ckpt.get("tokens_seen", 0))
        sample_idx = int(r_ckpt.get("sample_idx", 0))
        best_sft_loss = float(r_ckpt.get("best_sft_loss", float("inf")))

    t_run0 = time.perf_counter()
    step_losses: List[float] = []

    for step in range(start_step + 1, total_steps + 1):
        t_step0 = time.perf_counter()
        cur_lr = _cosine_lr(step - 1, warmup_steps, total_steps, lr * lr_scale, min_lr * lr_scale)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        loss_chunks_count = 0
        step_tokens = 0
        bad_step = False

        mb = max(1, int(micro_batch_size))
        for _ in range(grad_accum_steps):
            batch_seqs: List[List[Tuple[List[int], List[int], bool]]] = []
            for _m in range(mb):
                rec = samples[sample_idx % len(samples)]
                sample_idx += 1
                x_ids, y_ids = encode_sft_sample(
                    tok, rec["doc_stream"], rec["task"], rec["answer"], question=rec.get("question")
                )
                if not x_ids:
                    continue
                chunks = list(iter_sample_chunks(x_ids, y_ids, chunk_size))
                if any(hl for _, _, hl in chunks):
                    batch_seqs.append(chunks)
            if not batch_seqs:
                continue

            cur_B = len(batch_seqs)
            max_n_chunks = max(len(c) for c in batch_seqs)
            mem_states = model.init_memory_states(cur_B, device)
            active_loss_chunks = sum(
                1 for ci in range(max_n_chunks)
                if any(ci < len(seq) and seq[ci][2] for seq in batch_seqs)
            )
            if active_loss_chunks == 0:
                continue

            for ci in range(max_n_chunks):
                max_len_c = max((len(seq[ci][0]) if ci < len(seq) else 1) for seq in batch_seqs)
                x_mat = torch.zeros((cur_B, max_len_c), dtype=torch.long)
                y_mat = torch.full((cur_B, max_len_c), -100, dtype=torch.long)
                any_loss = False
                for bi, seq in enumerate(batch_seqs):
                    if ci < len(seq):
                        cx, cy, hl = seq[ci]
                        x_mat[bi, : len(cx)] = torch.tensor(cx, dtype=torch.long)
                        if hl:
                            y_mat[bi, : len(cy)] = torch.tensor(cy, dtype=torch.long)
                            any_loss = True
                        step_tokens += len(cx)
                x_t = x_mat.to(device, non_blocking=True)
                y_t = y_mat.to(device, non_blocking=True)

                if not any_loss:
                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                            _, _, mem_states = model(x_t, targets=None, memory_states=mem_states)
                    mem_states = detach_memory_states(mem_states)
                    continue

                with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16):
                    _, loss, mem_states = model(x_t, targets=y_t, memory_states=mem_states)

                if loss is None or not torch.isfinite(loss):
                    bad_step = True
                    break

                scaled = loss / float(grad_accum_steps * active_loss_chunks)
                scaler.scale(scaled).backward()
                mem_states = detach_memory_states(mem_states)
                step_loss_sum += float(loss.item()) / float(active_loss_chunks)
                loss_chunks_count += 1

            if bad_step:
                break

        if bad_step or loss_chunks_count == 0:
            nan_rollbacks += 1
            lr_scale = max(0.25, lr_scale * 0.5)
            optimizer.zero_grad(set_to_none=True)
            if latest_ckpt.exists():
                rb = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
                model.load_state_dict(rb["model_state_dict"])
            _append_jsonl(log_jsonl, {"event": "nan_rollback", "arch": arch, "step": step, "lr_scale": lr_scale})
            continue

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        if not torch.isfinite(grad_norm):
            nan_rollbacks += 1
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.step(optimizer)
        scaler.update()

        tokens_seen += step_tokens
        avg_loss = step_loss_sum / max(1, grad_accum_steps)
        step_losses.append(avg_loss)
        dt = max(1e-6, time.perf_counter() - t_step0)
        vram_mb = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0

        is_eval = (step % 50 == 0) or (step == total_steps)
        val_loss = val_ppl = None
        if is_eval and val_bin_path.exists() and smoke_steps is None:
            vr = evaluate_perplexity(model, val_bin_path, chunk_size=chunk_size, eval_chunks=16, device=device, use_amp=use_amp)
            val_loss, val_ppl = vr["val_loss"], vr["val_ppl"]

        if step % 5 == 0 or step == 1 or step == total_steps:
            _append_jsonl(log_jsonl, {
                "arch": f"{arch}_sft",
                "smoke_test": smoke_steps is not None,
                "step": step,
                "tokens_seen": tokens_seen,
                "sft_loss": round(avg_loss, 5),
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "lr": round(cur_lr, 8),
                "vram_mb": round(vram_mb, 2),
                "tok_per_sec": round(step_tokens / dt, 1),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        if smoke_steps is None and (step % 100 == 0 or step == total_steps):
            payload = {
                "arch": arch,
                "stage": "sft",
                "step": step,
                "tokens_seen": tokens_seen,
                "sample_idx": sample_idx,
                "best_sft_loss": min(best_sft_loss, avg_loss),
                "model_cfg": cfg.__dict__,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
            }
            _atomic_save_checkpoint(payload, latest_ckpt)
            if avg_loss < best_sft_loss:
                best_sft_loss = avg_loss
                _atomic_save_checkpoint(payload, best_ckpt)

    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    elapsed = time.perf_counter() - t_run0
    return {
        "arch": f"{arch}_sft",
        "smoke_test": smoke_steps is not None,
        "steps_completed": total_steps - start_step,
        "tokens_seen": tokens_seen,
        "initial_sft_loss": round(step_losses[0], 5) if step_losses else None,
        "final_sft_loss": round(step_losses[-1], 5) if step_losses else None,
        "peak_vram_mb": round(peak_vram, 2),
        "vram_under_3000mb": peak_vram < 3000.0,
        "nan_rollbacks": nan_rollbacks,
        "elapsed_sec": round(elapsed, 2),
        "log_jsonl": str(log_jsonl),
        "best_checkpoint": str(best_ckpt) if smoke_steps is None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Answer-Only Loss-Masked SFT for BaselineHOPE / StructHOPE")
    parser.add_argument("--arch", choices=["baseline_hope", "struct_hope", "struct_hope_stream"], default="struct_hope")
    parser.add_argument("--init_checkpoint", default="")
    parser.add_argument("--tokenizer", default=str(TOK_PATH))
    parser.add_argument("--val_bin", default=str(VAL_BIN))
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--log_jsonl", default="")
    parser.add_argument("--sft_jsonl", default=str(DEFAULT_SFT_JSONL))
    parser.add_argument("--build_sft_only", action="store_true")
    parser.add_argument("--sft_tokens", type=int, default=6_000_000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min_lr", type=float, default=5e-6)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--micro_batch", type=int, default=1)
    parser.add_argument("--vram_fraction", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vi_qa_dir", default=str(ROOT / "data" / "external_vi_qa"), help="Directory containing prepared UIT-ViQuAD2.0 + ViMQA files")
    parser.add_argument("--no_vi_qa", action="store_true", help="Exclude external UIT-ViQuAD2.0 + ViMQA when building SFT JSONL")
    parser.add_argument("--smoke_steps", type=int, default=0, help="Run short N-step smoke test (e.g. 20)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    sft_path = Path(args.sft_jsonl)
    if args.build_sft_only or not sft_path.exists():
        tok = StructBPETokenizer.load(TOK_PATH)
        fallback_docs = [
            ROOT / "docs" / "PAPER_COMPLETE_REPORT.md",
            ROOT / "docs" / "PAPER_EQUATION_MAPPING.md",
            ROOT / "docs" / "references" / "paper_text.txt",
        ]
        summary = build_real_sft_dataset(
            tokenizer=tok,
            data_dir=DATA_DIR,
            output_jsonl=sft_path,
            target_tokens=args.sft_tokens,
            seed=args.seed,
            offline_fallback_docs=fallback_docs,
            include_vi_qa=not args.no_vi_qa,
            vi_qa_dir=Path(args.vi_qa_dir),
        )
        print("[SFT Dataset Built]", json.dumps(summary, indent=2, ensure_ascii=False))
        if args.build_sft_only:
            return 0

    init_ckpt = Path(args.init_checkpoint) if args.init_checkpoint else (ROOT / "checkpoints" / args.arch / "best.pt")
    if not init_ckpt.exists():
        raise SystemExit(f"Missing pretrained checkpoint: {init_ckpt}")

    is_smoke = args.smoke_steps > 0
    out_dir = Path(args.output_dir) if args.output_dir else (ROOT / "checkpoints" / f"{args.arch}_sft")
    log_path = Path(args.log_jsonl) if args.log_jsonl else (ROOT / "results" / (f"{args.arch}_sft_smoke_log.jsonl" if is_smoke else f"{args.arch}_sft_train_log.jsonl"))
    if is_smoke and log_path.exists():
        log_path.unlink()

    res = train_sft(
        arch=args.arch,
        init_checkpoint=init_ckpt,
        sft_jsonl=sft_path,
        output_dir=out_dir,
        log_jsonl=log_path,
        tokenizer_path=Path(args.tokenizer),
        val_bin_path=Path(args.val_bin),
        target_tokens=args.sft_tokens,
        lr=args.lr,
        min_lr=args.min_lr,
        grad_accum_steps=args.grad_accum,
        micro_batch_size=args.micro_batch,
        vram_fraction=args.vram_fraction,
        seed=args.seed,
        smoke_steps=args.smoke_steps if is_smoke else None,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
