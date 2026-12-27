"""
Controlled Evaluation & Single-Variable Ablation on `Grounded-v7` (74q / 8 Docs, 100% Evidence-Complete).

Measures R0 (v6 Baseline, USE_V7_EVIDENCE_FUSION=0) vs R4 (Full v7 Reasoning) and
single-variable ablations (w/o Relation Executor, w/o Head 5, w/o Head 6) with
paired bootstrap 95% CI and exact McNemar test.

Outputs:
  - `results/grounded_v7_ablation.json`
  - `results/grounded_v7_ablation.md`
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import COMPARISON_PROFILES, RAGEvalManager, _binary_answer, _compute_fact_recall


BENCH_PATH = ROOT / "tests" / "benchmarks" / "grounded_v7_benchmark.json"


def _paired_bootstrap_ci(base: List[float], prop: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(base)
    if n == 0:
        return 0.0, 0.0
    diffs = []
    for _ in range(n_boot):
        s_b = 0.0
        s_p = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            s_b += base[i]
            s_p += prop[i]
        diffs.append((s_p - s_b) / n)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return round(lo * 100.0, 2), round(hi * 100.0, 2)


def _exact_mcnemar_p(base_pass: List[int], prop_pass: List[int]) -> float:
    b = sum(1 for x, y in zip(base_pass, prop_pass) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(base_pass, prop_pass) if x == 0 and y == 1)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p-value
    p_tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return round(min(1.0, 2.0 * p_tail), 6)


def _run_variant(
    live_eng: DocumentRAGEngine,
    mgr: RAGEvalManager,
    docs_tuples: List[Tuple[str, str, str]],
    items: List[Dict[str, Any]],
    env_overrides: Dict[str, str],
    label: str,
    vid: str,
) -> Dict[str, Any]:
    saved = {k: os.environ.get(k) for k in env_overrides}
    for k, v in env_overrides.items():
        os.environ[k] = v
    t0 = time.perf_counter()
    try:
        v_spec = dict(COMPARISON_PROFILES["full_architecture"]["improved"])
        v_spec["use_head5"] = env_overrides.get("USE_HEAD5_SPAN", "1") == "1"
        v_spec["use_head6"] = env_overrides.get("USE_HEAD6_POLARITY", "1") == "1"
        _, preds, _ev = mgr._run_variant_on_bundle(
            variant_spec=v_spec,
            docs=docs_tuples,
            items=items,
            live_engine=live_eng,
            top_k=5,
        )
        per_item: List[Dict[str, Any]] = []
        latencies: List[float] = []
        bin_total = 0
        bin_correct = 0
        bin_decided = 0
        fact_recalls: List[float] = []
        refusal_tp = refusal_fp = refusal_fn = 0
        h5_attempted = h5_accepted = 0
        h6_attempted = h6_influenced = 0
        lead_total = lead_correct = 0

        for it, res in zip(items, preds):
            lat_ms = float(res.get("latency_ms") or ((res.get("telemetry") or {}).get("latency_sec", 0.0) * 1000.0))
            latencies.append(lat_ms)

            ans = str(res.get("answer") or "")
            lead_ans = str(res.get("lead_answer") or "")
            tel = res.get("telemetry") or {}
            v7t = tel.get("v7_reasoning") or {}
            pred_refused = bool(tel.get("refused") or res.get("refused"))

            if v7t.get("head5_attempted"):
                h5_attempted += 1
            if v7t.get("head5_accepted"):
                h5_accepted += 1
            if v7t.get("head6_attempted"):
                h6_attempted += 1
            if v7t.get("head6_influenced"):
                h6_influenced += 1

            should_refuse = bool(it["should_refuse"])
            passed = False
            bin_ok = None
            fr = None
            lead_ok = None
            if should_refuse:
                if pred_refused:
                    passed = True
                    refusal_tp += 1
                else:
                    passed = False
                    refusal_fn += 1
            else:
                if pred_refused:
                    refusal_fp += 1
                    passed = False
                    if it.get("binary_gold"):
                        bin_total += 1
                        bin_ok = False
                else:
                    req_facts = it.get("required_facts") or []
                    if req_facts:
                        fr, _mf, _miss = _compute_fact_recall(ans, req_facts, pred_refused)
                        fact_recalls.append(fr)
                    if it.get("binary_gold"):
                        bin_total += 1
                        dec = _binary_answer(ans)
                        gold_bool = str(it["binary_gold"]).strip().lower() in ("yes", "true", "có", "co", "đúng", "dung")
                        if dec is not None:
                            bin_decided += 1
                        bin_ok = (dec is not None and bool(dec) == gold_bool)
                        if bin_ok:
                            bin_correct += 1
                        passed = bool(bin_ok)
                    else:
                        passed = (fr is None or fr >= 0.5)
                        if lead_ans and req_facts:
                            lead_total += 1
                            l_fr, _, _ = _compute_fact_recall(lead_ans, [req_facts[0]], False)
                            lead_ok = l_fr >= 0.5
                            if lead_ok:
                                lead_correct += 1
                            elif it.get("answer_type") == "factoid":
                                passed = False

            per_item.append(
                {
                    "id": it["id"],
                    "bucket": it["bucket"],
                    "passed": int(passed),
                    "binary_ok": bin_ok,
                    "lead_ok": lead_ok,
                    "fact_recall": fr,
                    "refused": pred_refused,
                    "lead_answer": (lead_ans or ans[:120])[:120],
                    "latency_ms": round(lat_ms, 1),
                }
            )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
    pass_rate = sum(x["passed"] for x in per_item) / max(1, len(per_item))
    bin_acc = bin_correct / max(1, bin_total)
    bin_prec = bin_correct / max(1, bin_decided) if bin_decided else 0.0
    bin_cov = bin_decided / max(1, bin_total)
    mean_fr = sum(fact_recalls) / max(1, len(fact_recalls))
    ref_prec = refusal_tp / max(1, refusal_tp + refusal_fp)
    ref_rec = refusal_tp / max(1, refusal_tp + refusal_fn)

    out = {
        "id": vid,
        "label": label,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "n_items": len(per_item),
        "pass_rate": round(pass_rate, 4),
        "binary_accuracy": round(bin_acc, 4),
        "binary_precision": round(bin_prec, 4),
        "binary_coverage": round(bin_cov, 4),
        "fact_recall": round(mean_fr, 4),
        "refusal_precision": round(ref_prec, 4),
        "refusal_recall": round(ref_rec, 4),
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
        "head5_attempted": h5_attempted,
        "head5_accepted": h5_accepted,
        "head6_attempted": h6_attempted,
        "head6_influenced": h6_influenced,
        "lead_verified_rate": round(lead_correct / max(1, lead_total), 4) if lead_total else None,
        "lead_correct_count": f"{lead_correct}/{lead_total}",
        "per_item": per_item,
    }
    print(
        f"[Grounded-v7] {label:<42} | Pass={pass_rate*100:5.2f}% | BinAcc={bin_acc*100:5.1f}% "
        f"(Prec={bin_prec*100:5.1f}%, Cov={bin_cov*100:5.1f}%) | FactRec={mean_fr*100:5.1f}% | "
        f"RefRec={ref_rec*100:5.1f}% | H5={h5_accepted}/{h5_attempted} | Lead={lead_correct}/{lead_total} | p50={p50:.0f}ms"
    )
    return out


def main() -> int:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    live_eng = DocumentRAGEngine(workspace_root=ROOT)
    mgr = RAGEvalManager(workspace_root=ROOT)
    docs_tuples = [(d["doc_id"], d["name"], d["text"]) for d in bench["documents"]]
    items = bench["items"]

    variants_spec = [
        ("r0_v6_baseline", "R0: v6 Baseline (w/o v7 Fusion/Executor)", {"USE_V7_EVIDENCE_FUSION": "0", "USE_V7_RELATION_EXECUTOR": "0", "USE_HEAD5_SPAN": "1", "USE_HEAD6_POLARITY": "1"}),
        ("r4_full_v7", "R4: Full v7 (Fusion + H5 + H6 + Executor)", {"USE_V7_EVIDENCE_FUSION": "1", "USE_V7_RELATION_EXECUTOR": "1", "USE_HEAD5_SPAN": "1", "USE_HEAD6_POLARITY": "1"}),
        ("r5_wo_h5", "R5: v7 w/o Head 5 (AnswerSpan)", {"USE_V7_EVIDENCE_FUSION": "1", "USE_V7_RELATION_EXECUTOR": "1", "USE_HEAD5_SPAN": "0", "USE_HEAD6_POLARITY": "1"}),
        ("r6_wo_h6", "R6: v7 w/o Head 6 (Polarity)", {"USE_V7_EVIDENCE_FUSION": "1", "USE_V7_RELATION_EXECUTOR": "1", "USE_HEAD5_SPAN": "1", "USE_HEAD6_POLARITY": "0"}),
        ("r8_wo_executor", "R8: v7 w/o Typed Relation Executor (Neural Only)", {"USE_V7_EVIDENCE_FUSION": "1", "USE_V7_RELATION_EXECUTOR": "0", "USE_HEAD5_SPAN": "1", "USE_HEAD6_POLARITY": "1"}),
    ]

    results = [_run_variant(live_eng, mgr, docs_tuples, items, env, lbl, vid) for vid, lbl, env in variants_spec]
    r0 = results[0]
    r4 = results[1]
    base_pass = [x["passed"] for x in r0["per_item"]]
    prop_pass = [x["passed"] for x in r4["per_item"]]
    ci_lo, ci_hi = _paired_bootstrap_ci([float(x) for x in base_pass], [float(x) for x in prop_pass])
    p_mcnemar = _exact_mcnemar_p(base_pass, prop_pass)

    payload = {
        "benchmark_id": bench["benchmark_id"],
        "benchmark_sha256": bench["sha256"],
        "n_items": bench["item_count"],
        "r4_vs_r0_stats": {
            "delta_pass_pp": round((r4["pass_rate"] - r0["pass_rate"]) * 100.0, 2),
            "bootstrap_95ci_pp": [ci_lo, ci_hi],
            "exact_mcnemar_p": p_mcnemar,
            "delta_binary_acc_pp": round((r4["binary_accuracy"] - r0["binary_accuracy"]) * 100.0, 2),
        },
        "variants": results,
    }
    out_json = ROOT / "results" / "grounded_v7_ablation.json"
    out_md = ROOT / "results" / "grounded_v7_ablation.md"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# Grounded-v7 Controlled Evaluation & Ablation ({bench['item_count']}q / {bench['doc_count']} Docs, sha256=`{bench['sha256']}`)",
        "",
        f"- **R4 vs R0 Pass Rate:** `{r0['pass_rate']*100:.2f}% -> {r4['pass_rate']*100:.2f}%` (**`+{payload['r4_vs_r0_stats']['delta_pass_pp']:.2f} pp`**, 95% CI `[{ci_lo}, {ci_hi}] pp`, exact McNemar `p={p_mcnemar}`)",
        f"- **R4 vs R0 Binary Accuracy:** `{r0['binary_accuracy']*100:.1f}% -> {r4['binary_accuracy']*100:.1f}%` (**`+{payload['r4_vs_r0_stats']['delta_binary_acc_pp']:.1f} pp`**)",
        "",
        "| Variant | Pass Rate | Binary Acc | Binary Prec | Binary Cov | Fact Recall | Refusal Rec | H5 Accepted | p50 / p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in results:
        md.append(
            f"| {r['label']} | {r['pass_rate']*100:.2f}% | {r['binary_accuracy']*100:.1f}% | "
            f"{r['binary_precision']*100:.1f}% | {r['binary_coverage']*100:.1f}% | "
            f"{r['fact_recall']*100:.1f}% | {r['refusal_recall']*100:.1f}% | "
            f"{r['head5_accepted']}/{r['head5_attempted']} | {r['latency_p50_ms']:.0f} / {r['latency_p95_ms']:.0f} |"
        )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
