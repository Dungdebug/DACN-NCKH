"""Evaluation & Ablation Benchmark Runner for BaselineHOPE vs StructHOPE (+ 20M Milestone Parity)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.struct_hope.evaluator import evaluate_model_comprehensive, plot_convergence_curves
from src.struct_hope.models import HopeConfig, build_model
from src.struct_hope.tokenizer_bpe import StructBPETokenizer

DATA_DIR = ROOT / "data" / "struct_hope_bin"
TOK_PATH = DATA_DIR / "bpe_8k_struct.json"
VAL_BIN = DATA_DIR / "val_uint16.bin"
VAL_QA_JSON = DATA_DIR / "val_qa_benchmark.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BaselineHOPE, StructHOPE, and Ablations")
    parser.add_argument("--eval_chunks", type=int, default=64)
    parser.add_argument("--qa_samples", type=int, default=24)
    parser.add_argument("--summary_samples", type=int, default=12)
    parser.add_argument("--smoke_logs", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "results" / "struct_hope_eval_comparison.json"))
    args = parser.parse_args()

    tok = StructBPETokenizer.load(TOK_PATH)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    candidates = [
        ("baseline_hope", ROOT / "checkpoints" / "baseline_hope" / "best.pt", ROOT / "checkpoints" / "baseline_hope" / "latest.pt"),
        ("baseline_hope_sft", ROOT / "checkpoints" / "baseline_hope_sft" / "best.pt", ROOT / "checkpoints" / "baseline_hope_sft" / "latest.pt"),
        ("baseline_hope_20m", ROOT / "checkpoints" / "baseline_hope" / "checkpoint_20m.pt", ROOT / "checkpoints" / "baseline_hope" / "checkpoint_20m.pt"),
        ("struct_hope", ROOT / "checkpoints" / "struct_hope" / "best.pt", ROOT / "checkpoints" / "struct_hope" / "latest.pt"),
        ("struct_hope_sft", ROOT / "checkpoints" / "struct_hope_sft" / "best.pt", ROOT / "checkpoints" / "struct_hope_sft" / "latest.pt"),
        ("struct_hope_20m", ROOT / "checkpoints" / "struct_hope" / "checkpoint_20m.pt", ROOT / "checkpoints" / "struct_hope" / "checkpoint_20m.pt"),
        ("struct_hope_20m_fair", ROOT / "checkpoints" / "struct_hope_20m_fair" / "best.pt", ROOT / "checkpoints" / "struct_hope_20m_fair" / "latest.pt"),
        ("ablation_no_st_cms", ROOT / "checkpoints" / "ablation_no_st_cms" / "best.pt", ROOT / "checkpoints" / "ablation_no_st_cms" / "latest.pt"),
        ("ablation_no_struct_dgd", ROOT / "checkpoints" / "ablation_no_struct_dgd" / "best.pt", ROOT / "checkpoints" / "ablation_no_struct_dgd" / "latest.pt"),
    ]

    report: Dict[str, dict] = {}
    for name, best_p, latest_p in candidates:
        ckpt_p = best_p if best_p.exists() else (latest_p if latest_p.exists() else None)
        if ckpt_p is None:
            continue
        print(f"[Eval] Loading {name} from {ckpt_p}...")
        ckpt = torch.load(str(ckpt_p), map_location=dev, weights_only=False)
        cfg = HopeConfig(**ckpt["model_cfg"])
        model = build_model(ckpt.get("arch", name), cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        report[name] = evaluate_model_comprehensive(
            model=model,
            tokenizer=tok,
            val_bin=VAL_BIN,
            qa_corpus_json=VAL_QA_JSON,
            eval_chunks=args.eval_chunks,
            qa_samples=args.qa_samples,
            summary_samples=args.summary_samples,
            device=dev,
        )
        report[name]["checkpoint"] = str(ckpt_p)
        report[name]["tokens_trained"] = int(ckpt.get("tokens_seen", 0))

    suffix = "smoke_log.jsonl" if args.smoke_logs else "train_log.jsonl"
    log_map = {
        "BaselineHOPE": ROOT / "results" / f"baseline_hope_{suffix}",
        "StructHOPE": ROOT / "results" / f"struct_hope_{suffix}",
        "Ablation: w/o ST-CMS": ROOT / "results" / f"ablation_no_st_cms_{suffix}",
        "Ablation: w/o Struct-DGD": ROOT / "results" / f"ablation_no_struct_dgd_{suffix}",
    }
    chart_out = ROOT / "results" / ("struct_hope_smoke_convergence.png" if args.smoke_logs else "struct_hope_convergence.png")
    saved_png = plot_convergence_curves(log_map, chart_out)

    leakage_p = DATA_DIR / "leakage_audit.json"
    leakage_audit = json.loads(leakage_p.read_text(encoding="utf-8")) if leakage_p.exists() else None

    def _fmt_md_table(title: str, keys: list) -> str:
        lines = [
            f"## {title}",
            "",
            "| Model | Tokens | Val PPL | Doc Loss | Sec Loss | QA EM (%) | QA F1 (%) | ROUGE-L (%) | VRAM (MB) | tok/s |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k in keys:
            if k not in report:
                continue
            m = report[k]
            lines.append(
                f"| `{k}` | {m.get('tokens_trained', 0):,} | {m.get('val_ppl', '-')} | "
                f"{m.get('doc_boundary_loss', '-')} | {m.get('section_boundary_loss', '-')} | "
                f"{m.get('qa_em_pct', 0.0)} | {m.get('qa_f1_pct', 0.0)} | {m.get('summary_rouge_l_pct', 0.0)} | "
                f"{m.get('peak_vram_mb', 0.0)} | {m.get('infer_tok_per_sec', 0.0)} |"
            )
        return "\n".join(lines)

    table1_keys = ["baseline_hope", "struct_hope", "baseline_hope_20m", "struct_hope_20m", "baseline_hope_sft", "struct_hope_sft"]
    table2_keys = ["struct_hope_20m_fair", "ablation_no_st_cms", "ablation_no_struct_dgd"]
    tables_md = (
        "# Struct-HOPE Quantitative Evaluation Report\n\n"
        + _fmt_md_table("Table 1: Main Fair Comparison — 50M Pretrain & Milestones", table1_keys)
        + "\n\n"
        + _fmt_md_table("Table 2: Fair 20M Ablation Study (Identical 20M Cosine LR Schedule)", table2_keys)
        + "\n"
    )
    tables_md_path = ROOT / "results" / "struct_hope_eval_tables.md"
    tables_md_path.write_text(tables_md, encoding="utf-8")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(dev),
        "leakage_audit": leakage_audit,
        "convergence_chart": str(saved_png) if saved_png else None,
        "tables_markdown": str(tables_md_path),
        "table_1_main": {k: report[k] for k in table1_keys if k in report},
        "table_2_ablation_20m": {k: report[k] for k in table2_keys if k in report},
        "models": report,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
