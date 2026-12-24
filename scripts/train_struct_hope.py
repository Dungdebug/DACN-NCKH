"""
CLI Runner for BPE Prep, 100-Step GTX 1650 Ti Smoke Test & Overnight Training
for BaselineHOPE vs StructHOPE (+ Ablation variants) in D:\DACN-NCKH-baseline-hoan-chinh.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from nested_learning.hardware_planner import (
    build_adaptive_training_plan,
    format_hardware_plan_report,
    save_hardware_plan,
)
from scripts.build_struct_hope_corpus_60m import (
    TOK_PATH,
    TRAIN_BIN,
    VAL_BIN,
    build_corpus_to_target,
)
from src.struct_hope.models import HopeConfig, build_model
from src.struct_hope.tokenizer_bpe import StructBPETokenizer, measure_compression_ratio
from src.struct_hope.trainer import TrainConfig, run_training


def make_model_config(tok: StructBPETokenizer) -> HopeConfig:
    return HopeConfig(
        vocab_size=tok.vocab_size,
        d_model=384,
        n_heads=6,
        n_layers=6,
        d_ff_cms=512,
        d_mem=128,
        max_seq_len=512,
        dropout=0.05,
        tie_weights=True,
        doc_token_id=tok.doc_id,
        doc_end_token_id=tok.doc_end_id,
        h1_token_id=tok.h1_id,
        h2_token_id=tok.h2_id,
        table_token_id=tok.table_id,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="BaselineHOPE vs StructHOPE Runner (GTX 1650 Ti 4GB)")
    parser.add_argument("--mode", choices=["smoke_both", "smoke", "train"], default="smoke_both")
    parser.add_argument("--arch", choices=["baseline_hope", "struct_hope", "ablation_no_st_cms", "ablation_no_struct_dgd"], default="struct_hope")
    parser.add_argument("--run_name", default="", help="Optional checkpoint/log folder name override (e.g. struct_hope_20m_fair)")
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--target_tokens", type=int, default=None, help="Override target tokens (default: auto from hardware scan)")
    parser.add_argument("--micro_batch_size", type=int, default=None, help="Override micro_batch_size (default: auto from hardware scan)")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="Override grad_accum_steps (default: auto from hardware scan)")
    parser.add_argument("--chunk_size", type=int, default=None, help="Override chunk_size (default: auto from hardware scan)")
    parser.add_argument("--max_vram_mb", type=float, default=None, help="Override safe VRAM cap in MB (default: auto from hardware scan)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scan-only", action="store_true", help="Only scan hardware & save results/hardware_plan.json")
    args = parser.parse_args()

    # Auto-scan CPU/GPU/RAM before training and persist results/hardware_plan.json
    hw_plan = build_adaptive_training_plan(resume=args.resume)
    save_hardware_plan(hw_plan, str(ROOT / "results" / "hardware_plan.json"))
    print(format_hardware_plan_report(hw_plan), flush=True)
    if args.scan_only:
        return 0

    sh_auto = hw_plan["training_params"]["struct_hope_params"]
    resolved_micro_batch = int(args.micro_batch_size if args.micro_batch_size is not None else sh_auto["micro_batch_size"])
    resolved_grad_accum = int(args.grad_accum_steps if args.grad_accum_steps is not None else sh_auto["grad_accum_steps"])
    resolved_chunk_size = int(args.chunk_size if args.chunk_size is not None else sh_auto["chunk_size"])
    resolved_target_tokens = int(args.target_tokens if args.target_tokens is not None else sh_auto["target_tokens"])
    resolved_max_vram_mb = float(args.max_vram_mb if args.max_vram_mb is not None else sh_auto["max_vram_mb"])
    resolved_vram_frac = float(sh_auto["vram_memory_fraction"]) or 0.75

    if not TOK_PATH.exists() or not TRAIN_BIN.exists() or not VAL_BIN.exists():
        build_corpus_to_target(target_tokens=2_000_000, vocab_size=args.vocab_size, max_rounds=40, force_rebuild=True)

    tok = StructBPETokenizer.load(TOK_PATH)
    comp_report = measure_compression_ratio(tok)
    print(f"[BPE Compression] {json.dumps(comp_report)}")

    if args.mode == "smoke_both":
        results = {"bpe_compression": comp_report}
        for arch_name in ("baseline_hope", "struct_hope"):
            print(f"\n=== PREFLIGHT 100-STEP GPU SMOKE TEST: {arch_name.upper()} ===")
            cfg = make_model_config(tok)
            model = build_model(arch_name, cfg)
            tcfg = TrainConfig(
                arch=arch_name,
                train_bin=str(TRAIN_BIN),
                val_bin=str(VAL_BIN),
                output_dir=str(ROOT / "checkpoints" / f"{arch_name}_smoke"),
                log_jsonl=str(ROOT / "results" / f"{arch_name}_smoke_log.jsonl"),
                seed=args.seed,
                micro_batch_size=resolved_micro_batch,
                grad_accum_steps=resolved_grad_accum,
                chunk_size=resolved_chunk_size,
                lr=args.lr,
                eval_interval_steps=50,
                log_interval_steps=20,
                max_vram_mb=resolved_max_vram_mb if resolved_max_vram_mb > 0 else 3072.0,
                vram_memory_fraction=resolved_vram_frac,
            )
            res = run_training(model, cfg, tcfg, smoke_test_only=True)
            results[arch_name] = res
            print(json.dumps(res, indent=2))

        out_p = ROOT / "results" / "struct_hope_preflight_smoke.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return 0 if all(results[k]["smoke_passed"] for k in ("baseline_hope", "struct_hope")) else 1

    run_name = args.run_name.strip() or args.arch
    cfg = make_model_config(tok)
    model = build_model(args.arch, cfg)
    tcfg = TrainConfig(
        arch=args.arch,
        train_bin=str(TRAIN_BIN),
        val_bin=str(VAL_BIN),
        output_dir=str(ROOT / "checkpoints" / run_name),
        log_jsonl=str(ROOT / "results" / f"{run_name}_train_log.jsonl"),
        seed=args.seed,
        target_tokens=resolved_target_tokens,
        micro_batch_size=resolved_micro_batch,
        grad_accum_steps=resolved_grad_accum,
        chunk_size=resolved_chunk_size,
        lr=args.lr,
        max_vram_mb=resolved_max_vram_mb if resolved_max_vram_mb > 0 else 3072.0,
        vram_memory_fraction=resolved_vram_frac,
        resume=args.resume,
    )
    print(f"[Fair Train Config] {json.dumps(tcfg.__dict__, indent=2, ensure_ascii=False)}", flush=True)
    res = run_training(model, cfg, tcfg, smoke_test_only=(args.mode == "smoke"))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
