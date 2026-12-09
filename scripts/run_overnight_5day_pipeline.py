"""Unattended Overnight 5-Day Orchestrator for GTX 1650 Ti (4GB VRAM)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: List[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="5-Day Struct-HOPE Overnight Orchestrator (GTX 1650 Ti)")
    parser.add_argument(
        "--phase",
        choices=["corpus", "smoke", "train_baseline", "train_struct", "train_struct_20m_fair", "train_ablations", "eval", "all"],
        required=True,
    )
    parser.add_argument("--target_tokens", type=int, default=60_000_000)
    parser.add_argument("--corpus_tokens", type=int, default=20_000_000)
    parser.add_argument("--ablation_tokens", type=int, default=20_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force_rebuild", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    resume_flag = ["--resume"] if args.resume else []
    rebuild_flag = ["--force_rebuild"] if args.force_rebuild else []

    if args.phase in ("corpus", "all"):
        _run([py, "scripts/build_struct_hope_corpus_60m.py", "--target_tokens", str(args.corpus_tokens), *rebuild_flag])

    if args.phase in ("smoke", "all"):
        _run([py, "scripts/train_struct_hope.py", "--mode", "smoke_both", "--seed", str(args.seed)])

    if args.phase in ("train_baseline", "all"):
        _run([
            py, "scripts/train_struct_hope.py",
            "--mode", "train",
            "--arch", "baseline_hope",
            "--target_tokens", str(args.target_tokens),
            "--seed", str(args.seed),
            *resume_flag,
        ])

    if args.phase in ("train_struct", "all"):
        _run([
            py, "scripts/train_struct_hope.py",
            "--mode", "train",
            "--arch", "struct_hope",
            "--target_tokens", str(args.target_tokens),
            "--seed", str(args.seed),
            *resume_flag,
        ])

    if args.phase in ("train_struct_20m_fair",):
        _run([
            py, "scripts/train_struct_hope.py",
            "--mode", "train",
            "--arch", "struct_hope",
            "--run_name", "struct_hope_20m_fair",
            "--target_tokens", str(args.ablation_tokens),
            "--seed", str(args.seed),
            *resume_flag,
        ])

    if args.phase in ("train_ablations", "all"):
        for ab_arch in ("ablation_no_st_cms", "ablation_no_struct_dgd"):
            _run([
                py, "scripts/train_struct_hope.py",
                "--mode", "train",
                "--arch", ab_arch,
                "--target_tokens", str(args.ablation_tokens),
                "--seed", str(args.seed),
                *resume_flag,
            ])

    if args.phase in ("eval", "all"):
        _run([py, "scripts/eval_struct_hope_suite.py"])

    print("\n[✓] Pipeline phase completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
