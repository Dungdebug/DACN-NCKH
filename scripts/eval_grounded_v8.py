"""
Strict Scientific Evaluation & Ablation Harness on `Grounded-v8` (240q / 16 Unseen Docs).

Implements every methodological requirement agreed by GPT XHigh + Neon XHigh + Peer-Reviewer:
  - Strict Pass Criterion: CompleteRequiredFacts (100% of gold facts) AND ValidDocBinding
    AND NoWrongLead (checked across ALL answer types, not just factoids).
  - Full Fact Recall (counting false refusals as 0.0, not excluded).
  - Honest Neural Attribution: separates `h5_raw_accepted` vs `h5_rule_overridden` and
    `h6_decided` vs `h6_corroborated`.
  - True 3-Turn Dialogue Execution (`multiturn_coref`) passing live `history` + `conv_state`.
  - Mandatory Strongest Deterministic Control (`B1: local_hash + BM25 + rules, ALL neural heads OFF`).
  - Paired Bootstrap 95% CI (10,000 reps), exact two-sided McNemar p, and Holm-Bonferroni correction.
"""

from __future__ import annotations

import argparse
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

import re
from webapp.cms_memory import QueryUnderstanding
from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import _binary_answer, _compute_fact_recall
from webapp.reasoning.evidence_fusion import fold_vi


BENCH_PATH = ROOT / "tests" / "benchmarks" / "grounded_v8_benchmark.json"

_CMP_QUERY_RE = re.compile(
    r"(?:\b(?:giua|between)\b.*\b(?:va|and)\b|\b(?:or)\b.*\?$|"
    r"\b(?:cao hon|thap hon|lon hon|nho hon|nhieu hon|it hon|nhanh hon|lau hon|sau hon|som hon|muon hon|"
    r"higher|lower|larger|smaller|more|less|faster|slower|deeper|longer|shorter|stricter|better|older|younger)\b)",
    re.IGNORECASE,
)
_CMP_SEP_RE = re.compile(
    r"\s+(?:vs\.?|versus|cao\s+hơn|thấp\s+hơn|lớn\s+hơn|nhỏ\s+hơn|nhiều\s+hơn|ít\s+hơn|nhanh\s+hơn|sớm\s+hơn|lâu\s+hơn|sâu\s+hơn|so\s+với|compared\s+to|over|beats?)\s+|,\s*còn\s+",
    re.IGNORECASE,
)


def _is_comparative_item(it: Dict[str, Any]) -> bool:
    """Identifies non-binary comparative questions expecting `[winner, val_win, val_other]`."""
    if it.get("should_refuse") or it.get("binary_gold"):
        return False
    req_facts = it.get("required_facts") or []
    if len(req_facts) < 3:
        return False
    qf = fold_vi(str(it.get("query") or ""))
    return bool(_CMP_QUERY_RE.search(qf))


def _check_comparative_decision_line(decision_line: str, req_facts: List[str], comparison_winner: str = "") -> bool:
    """
    Strict anti-swap & anti-wrong-winner verifier for comparative answers:
      1. Requires an explicit comparative decision line (never passes neutral raw dumps/tables).
      2. Requires `winner = req_facts[0]` in the WINNER slot (left of separator) — catches unformatted wrong winners!
      3. Requires `val_win = req_facts[1]` in the winner slot and NOT `val_other = req_facts[2]`,
         and `val_other` in the loser slot and NOT `val_win` — catches swapped values 100%!
    """
    raw = (decision_line or "").strip()
    if not raw or raw.startswith("|") or raw.startswith("###"):
        return False
    clean = re.sub(r"[*`]+", "", raw).strip()
    winner, val_win, val_other = str(req_facts[0]), str(req_facts[1]), str(req_facts[2])

    if comparison_winner and _compute_fact_recall(comparison_winner, [winner], False)[0] < 0.5:
        return False

    m_sep = _CMP_SEP_RE.search(clean)
    if not m_sep:
        return False
    left_slot = clean[: m_sep.start()].strip()
    right_slot = clean[m_sep.end() :].strip()
    if not left_slot or not right_slot:
        return False

    win_in_left = _compute_fact_recall(left_slot, [winner], False)[0] >= 0.5
    val_win_in_left = _compute_fact_recall(left_slot, [val_win], False)[0] >= 0.5
    val_other_in_right = _compute_fact_recall(right_slot, [val_other], False)[0] >= 0.5
    same_val = fold_vi(val_win) == fold_vi(val_other)
    swapped_left = (not same_val) and (_compute_fact_recall(left_slot, [val_other], False)[0] >= 0.5)
    swapped_right = (not same_val) and (_compute_fact_recall(right_slot, [val_win], False)[0] >= 0.5)
    return bool(win_in_left and val_win_in_left and val_other_in_right and not swapped_left and not swapped_right)


def score_grounded_v8_item(
    it: Dict[str, Any],
    ans: str,
    lead_ans: str,
    cited_docs: set,
    pred_refused: bool,
    comparison_winner: str = "",
) -> Dict[str, Any]:
    """Pure hardened P0 scorer (unit-tested against swapped values & unformatted wrong winners)."""
    should_refuse = bool(it.get("should_refuse"))
    gold_docs = set(it.get("gold_doc_ids") or [])
    doc_ok = True if not gold_docs else gold_docs.issubset(cited_docs)

    passed = False
    bin_ok = None
    bin_decided = False
    fr = None
    lead_ok = None

    if should_refuse:
        passed = bool(pred_refused)
    else:
        req_facts = it.get("required_facts") or []
        if pred_refused:
            passed = False
            fr = 0.0
            if it.get("binary_gold"):
                bin_ok = False
        else:
            if req_facts:
                fr, _, _ = _compute_fact_recall(ans, req_facts, False)
            facts_complete = (fr is None or fr >= 0.999)
            if it.get("binary_gold"):
                dec = _binary_answer(ans)
                gold_bool = str(it["binary_gold"]).strip().lower() in ("yes", "true", "có")
                bin_decided = dec is not None
                bin_ok = (dec is not None and bool(dec) == gold_bool)
                lead_ok = True
                if lead_ans and req_facts:
                    if " vs " in lead_ans or ", còn " in lead_ans:
                        l_hits_b = sum(1 for rf in req_facts if _compute_fact_recall(lead_ans, [rf], False)[0] >= 0.5)
                        lead_ok = l_hits_b >= min(2, len(req_facts))
                passed = bool(bin_ok and doc_ok and facts_complete and lead_ok)
            elif _is_comparative_item(it):
                # MANDATORY comparative verdict check: `lead_ok` is NEVER None on comparative questions!
                first_line = (ans or "").strip().splitlines()[0] if (ans or "").strip() else ""
                decision_line = lead_ans or first_line
                lead_ok = _check_comparative_decision_line(decision_line, req_facts, comparison_winner=comparison_winner)
                passed = bool(facts_complete and doc_ok and lead_ok)
            else:
                passed = bool(facts_complete and doc_ok)
                if lead_ans and req_facts:
                    l_hits = sum(1 for rf in req_facts if _compute_fact_recall(lead_ans, [rf], False)[0] >= 0.5)
                    lead_ok = l_hits >= 1
                    if not lead_ok:
                        passed = False

    return {
        "passed": passed,
        "doc_ok": doc_ok,
        "bin_ok": bin_ok,
        "bin_decided": bin_decided,
        "fact_recall": fr,
        "lead_ok": lead_ok,
    }


def _paired_bootstrap_ci(
    base: List[float], prop: List[float], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(base)
    if n == 0:
        return 0.0, 0.0
    diffs = [0.0] * n_boot
    for k in range(n_boot):
        s = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            s += prop[i] - base[i]
        diffs[k] = s / n
    diffs.sort()
    return round(diffs[int(0.025 * n_boot)] * 100.0, 2), round(diffs[int(0.975 * n_boot)] * 100.0, 2)


def _exact_mcnemar(base_pass: List[int], prop_pass: List[int]) -> Dict[str, Any]:
    wins = sum(1 for x, y in zip(base_pass, prop_pass) if x == 0 and y == 1)
    losses = sum(1 for x, y in zip(base_pass, prop_pass) if x == 1 and y == 0)
    ties = len(base_pass) - wins - losses
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        k = min(wins, losses)
        p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"wins": wins, "losses": losses, "ties": ties, "p_raw": round(p, 6)}


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def _build_isolated_engine(docs: List[Dict[str, str]], embed_backend: str) -> Tuple[DocumentRAGEngine, Path]:
    import tempfile
    from webapp.cms_memory import MultiTimescaleMemory
    from webapp.hybrid_retrieval import HybridRetrievalConfig, HybridRetrievalEngine
    from webapp.rag_engine import expand_query_tokens
    from webapp.section_pipeline import SectionPipelineConfig
    from webapp.synthesizer import StructuredExtractiveSynthesizer
    from webapp.vector_store import LocalVectorStore

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"gv8_{embed_backend}_"))
    eval_eng = DocumentRAGEngine.__new__(DocumentRAGEngine)
    eval_eng.workspace_root = ROOT
    eval_eng.section_pipeline_config = SectionPipelineConfig(
        enable_heading_chunking=True,
        enable_section_routing=True,
        enable_small_to_big=True,
        enable_out_of_scope_guard=True,
    )
    eval_eng.uploads_dir = tmp_dir / "webapp" / "uploads"
    eval_eng.uploads_dir.mkdir(parents=True, exist_ok=True)
    eval_eng._hidden_builtins_path = eval_eng.uploads_dir / ".hidden_builtins.json"
    eval_eng._hidden_builtins = set()
    eval_eng.documents = {}
    eval_eng.chunks = []
    eval_eng._chunk_by_id = {}
    eval_eng._df = {}
    eval_eng._avg_dl = 1.0
    eval_eng._total_tokens_len = 0
    eval_eng.vector_store = LocalVectorStore(
        tmp_dir / "webapp" / "data",
        dim=384,
        preferred="numpy",
        embed_backend=embed_backend,
    )
    eval_eng.cms_memory = MultiTimescaleMemory(max_cached_docs=64)
    eval_eng.hybrid_retriever = HybridRetrievalEngine(
        default_config=HybridRetrievalConfig(),
        expand_tokens_fn=lambda q, inc_ml: expand_query_tokens(q, include_ml_synonyms=inc_ml),
    )
    eval_eng.synthesizer = StructuredExtractiveSynthesizer()
    if embed_backend == "hash":
        class _ZeroNeuralStub:
            def analyze_query_and_context(self, *a, **kw):
                return None
            def score_passages_surprisal(self, *a, **kw):
                return []
            def info(self):
                return {"active": False, "engine": "deterministic_hash"}
        eval_eng.neural_bridge = _ZeroNeuralStub()
    else:
        from webapp.neural_bridge import StructHopeNeuralBridge
        eval_eng.neural_bridge = StructHopeNeuralBridge(ROOT)
    eval_eng._self_study_cache = {}

    for d in docs:
        rec = eval_eng.upload_document(d["name"], d["text"].encode("utf-8"))
        old_id = rec.doc_id
        new_id = d["doc_id"]
        rec.doc_id = new_id
        del eval_eng.documents[old_id]
        eval_eng.documents[new_id] = rec
        doc_chunks = []
        for ch in eval_eng.chunks:
            if ch.doc_id == old_id:
                ch.doc_id = new_id
                if ch.section_id.startswith(f"{old_id}::"):
                    ch.section_id = ch.section_id.replace(f"{old_id}::", f"{new_id}::", 1)
                    ch.section_uid = ch.section_id
                if ch.parent_section_id and ch.parent_section_id.startswith(f"{old_id}::"):
                    ch.parent_section_id = ch.parent_section_id.replace(f"{old_id}::", f"{new_id}::", 1)
                if ch.parent_id and ch.parent_id.startswith(f"{old_id}::"):
                    ch.parent_id = ch.parent_id.replace(f"{old_id}::", f"{new_id}::", 1)
                doc_chunks.append(ch)
        eval_eng.cms_memory.remove_document(old_id)
        eval_eng.vector_store.delete_by_doc_id(old_id)
        eval_eng.cms_memory.index_document(new_id, rec.name, doc_chunks, warnings=rec.warnings)
        eval_eng.vector_store.upsert_chunks(
            [
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_name": ch.doc_name,
                    "section": ch.section,
                    "text": ch.text,
                }
                for ch in doc_chunks
            ]
        )
    eval_eng._recompute_bm25_stats()
    eval_eng.prewarm_unified_cache()
    return eval_eng, tmp_dir


def _run_variant(
    docs: List[Dict[str, str]],
    items: List[Dict[str, Any]],
    *,
    vid: str,
    label: str,
    embed_backend: str,
    env_overrides: Dict[str, str],
) -> Dict[str, Any]:
    saved = {k: os.environ.get(k) for k in env_overrides}
    for k, v in env_overrides.items():
        os.environ[k] = v
    t0 = time.perf_counter()
    try:
        # Reset cached Head 3 / UnifiedEncoder / TokenInteraction singletons when switching backbone/head flags
        try:
            from src.unified_encoder.runtime import UnifiedEncoderRuntime
            from src.unified_encoder.token_interaction_runtime import TokenInteractionRuntime
            from webapp.evidence_verifier import reset_head3_cache

            UnifiedEncoderRuntime._instances.clear()
            TokenInteractionRuntime._instances.clear()
            reset_head3_cache()
        except Exception:
            pass

        eng, tmp_dir = _build_isolated_engine(docs, embed_backend=embed_backend)
        all_doc_ids = [d["doc_id"] for d in docs]

        per_item: List[Dict[str, Any]] = []
        latencies: List[float] = []
        bucket_stats: Dict[str, Dict[str, int]] = {}
        bin_total = bin_correct = bin_decided = 0
        full_fact_recalls: List[float] = []
        ref_tp = ref_fp = ref_fn = 0
        h5_att = h5_raw_acc = h5_rule_ovr = 0
        h6_att = h6_dec = h6_corr = 0
        h7_att = 0

        # Track live dialogue state across 3-turn chains
        dlg_histories: Dict[str, List[Dict[str, str]]] = {}
        dlg_states: Dict[str, Dict[str, Any]] = {}

        for it in items:
            dlg_id = it.get("dialogue_id") or ""
            hist = list(dlg_histories.get(dlg_id, [])) if dlg_id else []
            c_state = dict(dlg_states.get(dlg_id, {})) if dlg_id else None

            tq = time.perf_counter()
            res = eng.answer_question(
                query=it["query"],
                mode="hybrid_sa_cms",
                top_k=5,
                active_doc_ids=all_doc_ids,
                allow_online=False,
                history=hist,
                conv_state=c_state,
            )
            lat_ms = (time.perf_counter() - tq) * 1000.0
            latencies.append(lat_ms)

            ans = str(res.get("answer") or "")
            cits = res.get("citations") or []
            tel = res.get("telemetry") or {}
            v7t = tel.get("v7_reasoning") or {}
            lead_ans = str(res.get("lead_answer") or v7t.get("lead_answer") or "")
            if not lead_ans and ans.startswith(("**Trọng tâm:**", "**Key answer:**", "**Có.**", "**Không.**", "**Yes.**", "**No.**")):
                lead_ans = ans.splitlines()[0]
            pred_refused = bool(tel.get("refused") or res.get("refused"))

            # Update dialogue state for next turn in multi-turn chain
            if dlg_id:
                dlg_histories.setdefault(dlg_id, []).append({"role": "user", "content": it["query"]})
                dlg_histories[dlg_id].append({"role": "assistant", "content": ans[:500]})
                if not pred_refused:
                    qa_info = QueryUnderstanding.analyze(it["query"])
                    ents = list(qa_info.get("entities") or [])
                    for e in QueryUnderstanding.extract_entities(ans[:500]):
                        if e not in ents:
                            ents.append(e)
                    topic = (cits[0].get("section") if cits else "") or qa_info.get("subject") or it["query"][:60]
                    dlg_states[dlg_id] = {
                        "active_topic": topic,
                        "entities": ents[:8],
                        "last_intent": qa_info.get("intent", "lookup"),
                        "last_query": it["query"],
                        "last_answer": ans[:350],
                        "last_doc_ids": [c.get("doc_id") for c in cits[:3] if c.get("doc_id")],
                        "comparison_winner": v7t.get("comparison_winner") or "",
                        "focus_attribute": v7t.get("focus_attribute") or "",
                    }

            if v7t.get("head5_attempted"):
                h5_att += 1
            if v7t.get("head5_accepted_unchanged"):
                h5_raw_acc += 1
            if v7t.get("head5_overridden_by_rule"):
                h5_rule_ovr += 1
            if v7t.get("head6_attempted"):
                h6_att += 1
            if v7t.get("head6_decided"):
                h6_dec += 1
            if v7t.get("head6_corroborated"):
                h6_corr += 1
            if tel.get("head7_used") or v7t.get("head7_used"):
                h7_att += 1

            should_refuse = bool(it["should_refuse"])
            cited_docs = {c.get("doc_id") for c in cits if c.get("doc_id")}
            sc = score_grounded_v8_item(
                it,
                ans=ans,
                lead_ans=lead_ans,
                cited_docs=cited_docs,
                pred_refused=pred_refused,
                comparison_winner=str(v7t.get("comparison_winner") or ""),
            )
            passed = bool(sc["passed"])
            doc_ok = bool(sc["doc_ok"])
            bin_ok = sc["bin_ok"]
            fr = sc["fact_recall"]
            lead_ok = sc["lead_ok"]

            if should_refuse:
                if pred_refused:
                    ref_tp += 1
                else:
                    ref_fn += 1
            else:
                if pred_refused:
                    ref_fp += 1
                if fr is not None:
                    full_fact_recalls.append(fr)
                if it.get("binary_gold"):
                    bin_total += 1
                    if sc["bin_decided"]:
                        bin_decided += 1
                    if bin_ok:
                        bin_correct += 1

            bkt = it["bucket"]
            bs = bucket_stats.setdefault(bkt, {"pass": 0, "total": 0})
            bs["total"] += 1
            bs["pass"] += int(passed)

            per_item.append(
                {
                    "id": it["id"],
                    "bucket": bkt,
                    "passed": int(passed),
                    "binary_ok": bin_ok,
                    "lead_ok": lead_ok,
                    "doc_ok": doc_ok,
                    "fact_recall": fr,
                    "refused": pred_refused,
                    "final_origin": v7t.get("final_origin") or "",
                    "lead_preview": (lead_ans or ans[:110])[:110],
                    "latency_ms": round(lat_ms, 1),
                }
            )
    finally:
        import shutil
        if "tmp_dir" in locals() and tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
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
    mean_fr = sum(full_fact_recalls) / max(1, len(full_fact_recalls))
    ref_prec = ref_tp / max(1, ref_tp + ref_fp)
    ref_rec = ref_tp / max(1, ref_tp + ref_fn)
    ref_f1 = (2 * ref_prec * ref_rec / (ref_prec + ref_rec)) if (ref_prec + ref_rec) > 0 else 0.0

    bkt_rates = {k: round(v["pass"] / max(1, v["total"]), 4) for k, v in bucket_stats.items()}
    out = {
        "id": vid,
        "label": label,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "n_items": len(per_item),
        "strict_pass_rate": round(pass_rate, 4),
        "full_fact_recall": round(mean_fr, 4),
        "binary_accuracy": round(bin_acc, 4),
        "binary_precision": round(bin_prec, 4),
        "binary_coverage": round(bin_cov, 4),
        "refusal_precision": round(ref_prec, 4),
        "refusal_recall": round(ref_rec, 4),
        "refusal_f1": round(ref_f1, 4),
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
        "honest_telemetry": {
            "h5_attempted": h5_att,
            "h5_raw_accepted": h5_raw_acc,
            "h5_rule_overridden": h5_rule_ovr,
            "h6_attempted": h6_att,
            "h6_decided": h6_dec,
            "h6_corroborated": h6_corr,
            "h7_used": h7_att,
        },
        "bucket_pass_rates": bkt_rates,
        "per_item": per_item,
    }
    print(
        f"[Grounded-v8] {label:<44} | Pass={pass_rate*100:5.2f}% | FR={mean_fr*100:5.1f}% | "
        f"Bin={bin_acc*100:5.1f}% | RefP/R={ref_prec*100:4.1f}/{ref_rec*100:4.1f}% | "
        f"H5raw={h5_raw_acc}/{h5_att}(ovr={h5_rule_ovr}) | H6dec={h6_dec}/{h6_att} | p50={p50:.0f}ms"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, default="b1_det,full", help="Comma-separated variant IDs")
    parser.add_argument("--out-prefix", type=str, default="grounded_v8_eval", help="Output filename prefix under results/")
    args = parser.parse_args()

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    docs = bench["documents"]
    items = bench["items"]

    catalog = {
        "b0_det": (
            "B0: Pre-v8 Deterministic Control (Hash + v7 Rules, 0 Neural)",
            "hash",
            {
                "USE_HEAD1_CONTRASTIVE": "0",
                "USE_HEAD2_STRUCTURE": "0",
                "USE_HEAD3_RERANK_REFUSAL": "0",
                "USE_HEAD4_DOC_ROUTER": "0",
                "USE_HEAD5_SPAN": "0",
                "USE_HEAD6_POLARITY": "0",
                "USE_HEAD7_TOKEN_INTERACTION": "0",
                "USE_V8_FACT_GRAPH": "0",
                "USE_V8_ITERATIVE_2HOP": "0",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "b1_det": (
            "B1: Strongest Deterministic Control (Hash + v8 Rules, 0 Neural)",
            "hash",
            {
                "USE_HEAD1_CONTRASTIVE": "0",
                "USE_HEAD2_STRUCTURE": "0",
                "USE_HEAD3_RERANK_REFUSAL": "0",
                "USE_HEAD4_DOC_ROUTER": "0",
                "USE_HEAD5_SPAN": "0",
                "USE_HEAD6_POLARITY": "0",
                "USE_HEAD7_TOKEN_INTERACTION": "0",
                "USE_V8_FACT_GRAPH": "1",
                "USE_V8_ITERATIVE_2HOP": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "full": (
            "Full Struct-HOPE v8.0 Pipeline (All Active Heads)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_V8_FACT_GRAPH": "1",
                "USE_V8_ITERATIVE_2HOP": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_h7a": (
            "Ablation: w/o Head 7A MaxSim Rerank (Downstream Heads ON)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_HEAD7A_MAXSIM": "0",
                "USE_HEAD3_V4": "1",
                "USE_HEAD5_V2": "1",
                "USE_HEAD6_V6": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_h3v4": (
            "Ablation: w/o Head 3 v4 (6-Signal Sufficiency ONLY)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_HEAD7A_MAXSIM": "1",
                "USE_HEAD3_V4": "0",
                "USE_HEAD5_V2": "1",
                "USE_HEAD6_V6": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_h7": (
            "Ablation: w/o Entire v8/v9 Suite (H7A+H3v4+H5v2+H6v6)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "0",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_h5": (
            "Ablation: w/o Head 5 (AnswerSpan)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "0",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_h6": (
            "Ablation: w/o Head 6 (Polarity)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "0",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_2hop": (
            "Ablation: w/o Iterative 2-Hop Controller",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_V8_ITERATIVE_2HOP": "0",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "1",
            },
        ),
        "wo_exec": (
            "Ablation: Neural-Primary (w/o Symbolic Executor)",
            "struct_hope",
            {
                "USE_HEAD1_CONTRASTIVE": "1",
                "USE_HEAD2_STRUCTURE": "1",
                "USE_HEAD3_RERANK_REFUSAL": "1",
                "USE_HEAD4_DOC_ROUTER": "1",
                "USE_HEAD5_SPAN": "1",
                "USE_HEAD6_POLARITY": "1",
                "USE_HEAD7_TOKEN_INTERACTION": "1",
                "USE_V7_EVIDENCE_FUSION": "1",
                "USE_V7_RELATION_EXECUTOR": "0",
            },
        ),
    }

    selected_ids = [v.strip() for v in args.variants.split(",") if v.strip() in catalog]
    results = []
    for vid in selected_ids:
        lbl, be, env = catalog[vid]
        results.append(_run_variant(docs, items, vid=vid, label=lbl, embed_backend=be, env_overrides=env))

    comparisons: List[Dict[str, Any]] = []
    by_id = {r["id"]: r for r in results}
    if "full" in by_id:
        full_pass = [x["passed"] for x in by_id["full"]["per_item"]]
        raw_ps: List[float] = []
        for r in results:
            if r["id"] == "full":
                continue
            b_pass = [x["passed"] for x in r["per_item"]]
            ci = _paired_bootstrap_ci([float(x) for x in b_pass], [float(x) for x in full_pass])
            mc = _exact_mcnemar(b_pass, full_pass)
            raw_ps.append(mc["p_raw"])
            comparisons.append(
                {
                    "vs": r["id"],
                    "delta_pass_pp": round((by_id["full"]["strict_pass_rate"] - r["strict_pass_rate"]) * 100.0, 2),
                    "bootstrap_95ci_pp": list(ci),
                    **mc,
                }
            )
        adj_ps = _holm_bonferroni(raw_ps)
        for comp, ap in zip(comparisons, adj_ps):
            comp["p_holm"] = ap

    payload = {
        "benchmark_id": bench["benchmark_id"],
        "benchmark_sha256": bench["sha256"],
        "n_items": bench["item_count"],
        "comparisons_vs_full": comparisons,
        "variants": results,
    }
    out_json = ROOT / "results" / f"{args.out_prefix}.json"
    out_md = ROOT / "results" / f"{args.out_prefix}.md"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# Grounded-v8 Strict Evaluation ({bench['item_count']}q / {bench['doc_count']} Unseen Docs, sha256=`{bench['sha256']}`)",
        "",
        "| Variant | Strict Pass | Full FR | Binary Acc | Refusal P/R (F1) | H5 Raw (Ovr) | H6 Dec (Corr) | p50 / p95 (ms) |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        ht = r["honest_telemetry"]
        md.append(
            f"| {r['label']} | {r['strict_pass_rate']*100:.2f}% | {r['full_fact_recall']*100:.1f}% | "
            f"{r['binary_accuracy']*100:.1f}% | {r['refusal_precision']*100:.1f}/{r['refusal_recall']*100:.1f}% ({r['refusal_f1']*100:.1f}%) | "
            f"{ht['h5_raw_accepted']}/{ht['h5_attempted']} ({ht['h5_rule_overridden']}) | "
            f"{ht['h6_decided']}/{ht['h6_attempted']} ({ht['h6_corroborated']}) | "
            f"{r['latency_p50_ms']:.0f} / {r['latency_p95_ms']:.0f} |"
        )
    if comparisons:
        md.extend(["", "## Paired Statistical Significance (Full vs Baseline/Ablations, 10,000 Bootstrap + Holm)", ""])
        for c in comparisons:
            md.append(
                f"- **Full vs `{c['vs']}`:** `{c['delta_pass_pp']:+.2f} pp` "
                f"(95% CI `[{c['bootstrap_95ci_pp'][0]}, {c['bootstrap_95ci_pp'][1]}] pp`, "
                f"W/L/T=`{c['wins']}/{c['losses']}/{c['ties']}`, `p_raw={c['p_raw']}`, `p_holm={c['p_holm']}`)"
            )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
