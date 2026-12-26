"""
Controlled Head-by-Head Ablation Study (Homegrown AI v4.0 — 6 Trained Heads H1-H6).

Evaluates the exact 114-query / 69-document multi-dataset RAG suite while toggling
each trained head (H1..H6) OFF one at a time, plus `0 Heads (Struct-HOPE raw + Hybrid)`
and `Legacy Baseline`, proving each head's quantitative contribution and verifying
Head 3 fallback rate == 0.0%.

100% Homegrown, Zero External LLM / API.
Outputs:
  - `results/head_ablation_v4.json`
  - `results/head_ablation_v4.md`
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from webapp.evidence_verifier import get_head3_telemetry, reset_head3_telemetry
from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import COMPARISON_PROFILES, RAGEvalManager, evaluate_predictions


def _build_variants() -> List[Dict[str, Any]]:
    base_full = copy.deepcopy(COMPARISON_PROFILES["full_architecture"]["improved"])
    base_legacy = copy.deepcopy(COMPARISON_PROFILES["full_architecture"]["baseline"])

    def _without(head_key: str, label: str, vid: str) -> Dict[str, Any]:
        spec = copy.deepcopy(base_full)
        spec["id"] = vid
        spec["label"] = label
        spec[head_key] = False
        return spec

    full_spec = copy.deepcopy(base_full)
    full_spec["id"] = "full_v4_6heads"
    full_spec["label"] = "Full Homegrown AI v4.0 (H1-H6)"

    no_heads = copy.deepcopy(base_full)
    no_heads["id"] = "no_heads_struct_hope"
    no_heads["label"] = "Struct-HOPE + Hybrid (0 Heads)"
    for k in ("use_head1", "use_head2", "use_head3", "use_head4", "use_head5", "use_head6"):
        no_heads[k] = False

    legacy_spec = copy.deepcopy(base_legacy)
    legacy_spec["id"] = "legacy_baseline"
    legacy_spec["label"] = "Legacy Baseline RAG (Hash, 0 Heads)"

    return [
        full_spec,
        _without("use_head6", "w/o Head 6 (Polarity Yes/No)", "wo_head6"),
        _without("use_head5", "w/o Head 5 (AnswerSpan)", "wo_head5"),
        _without("use_head4", "w/o Head 4 (DocRouter)", "wo_head4"),
        _without("use_head3", "w/o Head 3 (SentenceRefusal)", "wo_head3"),
        _without("use_head2", "w/o Head 2 (Structure)", "wo_head2"),
        _without("use_head1", "w/o Head 1 (Contrastive)", "wo_head1"),
        no_heads,
        legacy_spec,
    ]


def main() -> int:
    t0 = time.perf_counter()
    engine = DocumentRAGEngine(workspace_root=ROOT)
    mgr = RAGEvalManager(workspace_root=ROOT)
    bundles = mgr._discover_code_dataset_bundles(max_per_large_dataset=60, seed=42)
    variants = _build_variants()

    rows_out: List[Dict[str, Any]] = []
    for v_spec in variants:
        vt0 = time.perf_counter()
        reset_head3_telemetry()
        pooled_items: List[Dict[str, Any]] = []
        pooled_preds: List[Dict[str, Any]] = []
        per_ds_pass: Dict[str, float] = {}

        for b in bundles:
            ds_id = str(b.get("dataset_id") or b.get("id"))
            cfg_meta, preds, ds_eval = mgr._run_variant_on_bundle(
                variant_spec=v_spec,
                docs=b["docs"],
                items=b["items"],
                live_engine=engine,
                top_k=5,
            )
            per_ds_pass[ds_id] = float(ds_eval["metrics"]["pass_rate"]["value"] or 0.0)
            for it in b["items"]:
                it_copy = dict(it)
                it_copy["id"] = f"{ds_id}::{it['id']}"
                pooled_items.append(it_copy)
            for p in preds:
                p_copy = dict(p)
                p_copy["id"] = f"{ds_id}::{p['id']}"
                pooled_preds.append(p_copy)

        h3_tel = get_head3_telemetry()
        pooled_eval = evaluate_predictions(pooled_items, pooled_preds)
        m = pooled_eval["metrics"]

        def _mv(key: str) -> Any:
            return m.get(key, {}).get("value")

        entry = {
            "id": v_spec["id"],
            "label": v_spec["label"],
            "duration_sec": round(time.perf_counter() - vt0, 2),
            "pass_rate": _mv("pass_rate"),
            "strict_binary_pass_rate": _mv("strict_binary_pass_rate"),
            "binary_accuracy": _mv("binary_accuracy"),
            "recall_at_5": _mv("recall_at_5"),
            "mrr": _mv("mrr"),
            "cross_doc_contamination_rate": _mv("cross_doc_contamination_rate"),
            "token_f1": _mv("token_f1"),
            "required_fact_recall": _mv("required_fact_recall"),
            "refusal_precision": _mv("refusal_precision"),
            "refusal_recall": _mv("refusal_recall"),
            "output_tokens_avg": _mv("output_tokens_avg"),
            "latency_p50_ms": _mv("latency_p50_ms"),
            "per_dataset_pass_rate": per_ds_pass,
            "error_counts": pooled_eval.get("error_counts", {}),
            "head3_telemetry": h3_tel,
        }
        rows_out.append(entry)
        print(
            f"[Ablation] {entry['label']:<36} | Pass={entry['pass_rate']:.4f} "
            f"StrictBin={entry['strict_binary_pass_rate']:.4f} BinAcc={entry['binary_accuracy']} "
            f"TokF1={entry['token_f1']:.4f} OutTok={entry['output_tokens_avg']:.1f} "
            f"Leak={entry['cross_doc_contamination_rate']:.4f} H3Err={h3_tel['fallback_errors']} "
            f"({entry['duration_sec']}s)"
        )

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_duration_sec": round(time.perf_counter() - t0, 2),
        "total_queries": sum(len(b["items"]) for b in bundles),
        "total_documents": sum(len(b["docs"]) for b in bundles),
        "variants": rows_out,
    }
    json_path = ROOT / "results" / "head_ablation_v4.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Head-by-Head Ablation Study — Homegrown AI v4.0 (6 Trained Heads, 114q / 69 Docs)",
        "",
        "| Variant | Pass Rate | Strict Binary | Binary Acc | Recall@5 | Token F1 | Out Tokens | Leakage | H3 Fallback Err |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows_out:
        bin_acc = f"{r['binary_accuracy']*100:.1f}%" if r["binary_accuracy"] is not None else "—"
        md_lines.append(
            f"| {r['label']} | {r['pass_rate']*100:.2f}% | {r['strict_binary_pass_rate']*100:.2f}% | "
            f"{bin_acc} | {r['recall_at_5']*100:.2f}% | {r['token_f1']:.4f} | "
            f"{r['output_tokens_avg']:.1f} | {r['cross_doc_contamination_rate']*100:.2f}% | "
            f"{r['head3_telemetry']['fallback_errors']} |"
        )
    md_path = ROOT / "results" / "head_ablation_v4.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {json_path} & {md_path} in {payload['total_duration_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
