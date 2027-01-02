"""
Upstream Batch Head 5 Lead Answer & Grounding Verification (Struct-HOPE v7.0).

Fixes the `w/o Head 5 = 0.00%` ablation gap by running batched `AnswerSpanHead` across the
top H3-ranked evidence chain BEFORE answer formatting, applying typed/role verification
(e.g., discriminating VCU's founding year `1838` from `1854`), verifying 100% verbatim
existence in the source chunk, and attaching exact Unicode character offsets for the
NotebookLM Source Highlight Viewer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from webapp.reasoning.claim_verifier import ClaimVerificationResult, verify_and_execute_claims
from webapp.reasoning.evidence_fusion import (
    QueryPlan,
    SentenceEvidence,
    build_sentence_evidence_pool,
    fold_vi,
    plan_query,
    select_evidence_chain,
)


@dataclass
class GroundedLeadResult:
    lead_answer: str = ""
    lead_span: str = ""
    answer_type: str = "open"
    verdict: str = ""
    abstain_missing_entity: bool = False
    missing_entities: List[str] = field(default_factory=list)
    evidence_chain: List[Dict[str, Any]] = field(default_factory=list)
    highlight_target: Optional[Dict[str, Any]] = None
    claims: List[Dict[str, Any]] = field(default_factory=list)
    comparison_winner: str = ""
    derivation: str = ""
    telemetry: Dict[str, Any] = field(default_factory=dict)


_YEAR_PAT = re.compile(r"\b(?:18|19|20)\d{2}\b")
_PCT_PAT = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_NUM_UNIT_PAT = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9\-/])-?\d[\d,]*(?:[.,]\d+)?(?:/\d+(?:[.,]\d+)?)?(?:\s*(?:"
    r"%|gCO2/kWh|Wh/kg|km/h|m/s|tỷ\s*đồng|ty\s*dong|triệu\s*đồng|trieu\s*dong|nghìn\s*đồng|nghin\s*dong|đồng|dong|"
    r"tín\s*chỉ|tin\s*chi|hàng\s*container|hang\s*container|chu\s*kỳ|chu\s*ky|cycles|yêu\s*cầu\s*mỗi\s*giây|yêu\s*cầu/giây|"
    r"microseconds|minutes|phút|phut|seconds|giây|giay|hours|giờ|gio|days|ngày|ngay|months|tháng|thang|years|năm|nam|"
    r"°\s*C|°\s*F|degrees\s*C|degrees\s*F|độ\s*C|do\s*C|độ\s*F|do\s*F|mmHg|Gbps|Mbps|mWh|MWh|GWh|kWh|Wh|GHz|kHz|mHz|MHz|Hz|mK|mW|kW|MW|GW|MB|GB|TB|ms|ns|(?-i:(?:(?<=\s)|(?<=\d)(?<!(?:18|19|20)\d\d))s(?![A-Za-zÀ-ỹ0-9/]))|kg|km|MP|W|tấn|tan|hecta|điểm|diem"
    r"))?(?![A-Za-zÀ-ỹ0-9\-])",
    re.IGNORECASE,
)

_QUERY_UNIT_HINTS = (
    (("ty dong", "doanh thu", "loi nhuan"), ("ty dong", "trieu dong")),
    (("trieu dong", "chuyen toi da", "han muc", "thuong", "hoc phi", "tro cap", "stipend", "hoc bong"), ("trieu dong", "ty dong")),
    (("mmhg", "huyet ap"), ("mmhg",)),
    (("mb", "gb", "vram", "ram", "bo nho"), ("mb", "gb", "tb")),
    (("cong suat", "watt", "tieu thu", "dien nang", " w ", "kw", "mw"), ("mw", "kw", "gw", "w")),
    (("dung luong", "energy", "nang luong", "kwh", "mwh", "gwh"), ("mwh", "wh", "kwh", "gwh")),
    (("tan so", "frequency", "clock", "xung nhip", "ghz", "mhz", "khz", "hz"), ("ghz", "mhz", "khz", "hz")),
    (("mat do nang luong", "wh/kg"), ("wh/kg",)),
    (("ms", "do tre", "ngat mach", "latency"), ("ms", "ns", "s", "giay", "seconds")),
    (("phut", "minutes", "bao lau", "thoi gian", "co lap"), ("phut", "minutes", "gio", "hours", "giay", "seconds", "s", "ms")),
    (("ngay", "days", "luu tru", "nhat ky"), ("ngay", "days", "thang", "nam")),
    (("gio", "hours"), ("gio", "hours", "phut")),
    (("suc nang", "tai trong", "ap luc", "truc banh", "tan", "nang bao nhieu", "mass", "weight", "kg"), ("tan", "kg")),
    (("van toc", "toc do", "km/h", "m/s", "gio", "speed", "wind"), ("km/h", "m/s")),
    (("nhiet do", "do c", "°c", "°f", "mk", "how cold", "temperature"), ("°c", "° c", "do c", "degrees c", "°f", "° f", "do f", "degrees f", "mk")),
    (("tin chi",), ("tin chi",)),
    (("thong luong", "yeu cau moi giay"), ("yeu cau",)),
    (("gpa", "diem"), ("/4", "diem")),
    (("do sau", "depth", "meters", "met", "altitude", "do cao", "quy dao", "distance", "km"), ("meters", "met", "km")),
    (("chu ky", "cycles"), ("chu ky", "cycles")),
    (("gco2", "carbon", "phat thai"), ("gco2/kwh", "%")),
)


def _has_unit_hint(text_folded: str, hints: tuple[str, ...]) -> bool:
    for h in hints:
        if h.startswith("/") or h == "%" or "°" in h:
            if h in text_folded:
                return True
        elif re.search(rf"(?<![a-z/]){re.escape(h)}(?![a-z/])", text_folded):
            return True
    return False


def _expected_unit_hints(query_folded: str) -> tuple[str, ...]:
    padded = f" {query_folded} "
    hints: List[str] = []
    for triggers, units in _QUERY_UNIT_HINTS:
        if any(tr in padded for tr in triggers):
            hints.extend(units)
    if re.search(r"\bwh\b", query_folded):
        hints.extend(("mwh", "wh", "kwh", "gwh"))
    return tuple(dict.fromkeys(hints))


def _is_query_echo_span(span: str, plan: QueryPlan) -> bool:
    sp_f = fold_vi(span)
    if not sp_f or len(sp_f) < 1:
        return True
    if plan.answer_type == "comparison":
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(sp_f)}(?![a-z0-9])", plan.folded))


def _has_clean_boundaries(text: str, rel_start: int, rel_end: int) -> bool:
    if rel_start < 0 or rel_end > len(text) or rel_start >= rel_end:
        return False
    if rel_start > 0 and (text[rel_start - 1].isalnum() or text[rel_start - 1] == "-"):
        return False
    if rel_end < len(text) and (text[rel_end].isalnum() or text[rel_end] == "-"):
        return False
    return True


def _select_role_aligned_typed_span(
    plan: QueryPlan,
    sent: SentenceEvidence,
) -> Optional[Dict[str, Any]]:
    """
    When a sentence contains multiple numbers/years (e.g., VCU founded in 1838, renamed 1854, 1968),
    selects the exact typed span closest to the query's role cue (`founded`, `thương mại`, `R&D`, etc.)
    with exact Unicode character offsets inside `sent.text`.
    """
    if plan.expected_span_type not in ("year", "percent", "number"):
        return None
    pat = _YEAR_PAT if plan.expected_span_type == "year" else (_PCT_PAT if plan.expected_span_type == "percent" else _NUM_UNIT_PAT)
    matches = list(pat.finditer(sent.text))
    if not matches:
        return None

    unit_hints = _expected_unit_hints(plan.folded) if plan.expected_span_type == "number" else ()
    q_years = set(_YEAR_PAT.findall(plan.query))
    filtered = []
    for m in matches:
        val_txt = m.group(0).strip()
        if not val_txt or _is_query_echo_span(val_txt, plan):
            continue
        if plan.expected_span_type == "year" and val_txt in q_years:
            continue
        if plan.expected_span_type == "number":
            if re.fullmatch(r"(?:19|20)\d{2}", val_txt):
                continue
            if re.fullmatch(r"\d", val_txt):
                continue
        filtered.append(m)
    if not filtered:
        return None

    if unit_hints:
        unit_matched = [m for m in filtered if _has_unit_hint(fold_vi(m.group(0)), unit_hints)]
        if unit_matched:
            filtered = unit_matched
        else:
            # Strict dimensional safety: NEVER pick a number with an incompatible unit (e.g. "94.5%" or "60 kWh" for "công suất kW")!
            return None

    # Multi-entity single-sentence clause scoping (e.g. "Alpha có độ trễ 20 ms và Bravo có độ trễ 10 ms", query "Bravo")
    if len(filtered) >= 2:
        cl_bounds: List[tuple[int, int, str]] = []
        c_pos = 0
        for cm in re.finditer(
            r"(?:;+|,(?!\d)|\b(?:while|whereas|and|but|còn|con|trong\s+khi|nhưng|nhung|và|va)\b)",
            sent.text,
            re.IGNORECASE,
        ):
            cl_bounds.append((c_pos, cm.start(), sent.text[c_pos : cm.start()]))
            c_pos = cm.end()
        cl_bounds.append((c_pos, len(sent.text), sent.text[c_pos:]))
        if len(cl_bounds) >= 2:
            q_clause_toks = {
                t for t in re.findall(r"[a-z0-9]+", plan.folded)
                if len(t) >= 2 and t not in {
                    "what", "which", "how", "much", "many", "is", "are", "was", "were", "the", "of",
                    "bao", "nhieu", "la", "cua", "co", "dat", "trong", "cho", "voi", "va",
                }
            }
            cl_tok_sets = [set(re.findall(r"[a-z0-9]+", fold_vi(ct))) for _, _, ct in cl_bounds]
            cl_scores: List[int] = []
            for cts in cl_tok_sets:
                sc = 0
                for qt in q_clause_toks & cts:
                    df = sum(1 for other in cl_tok_sets if qt in other)
                    if df < len(cl_tok_sets):
                        sc += 2
                cl_scores.append(sc)
            max_cl_sc = max(cl_scores) if cl_scores else 0
            if max_cl_sc > 0:
                scoped_matches = [
                    m for m in filtered
                    if any(
                        cs <= m.start() < ce and sc == max_cl_sc
                        for (cs, ce, _), sc in zip(cl_bounds, cl_scores)
                    )
                ]
                if scoped_matches:
                    filtered = scoped_matches

    if len(filtered) == 1 and (plan.expected_span_type in ("year", "percent") or unit_hints):
        m = filtered[0]
        txt = m.group(0).strip()
        return {"text": txt, "start_char": m.start(), "end_char": m.start() + len(txt)}
    if not plan.role_cues and not unit_hints:
        return None

    s_fold = fold_vi(sent.text)
    q_subj_toks = [
        t for t in re.findall(r"[a-z0-9]+", plan.folded)
        if len(t) >= 3 and t not in {
            "what", "which", "year", "when", "where", "how", "much", "many", "was", "were", "the", "did", "does",
            "founded", "admitted", "first", "students", "bao", "nhieu", "nam", "nao", "cua", "trong", "cho",
            "giao", "thuc", "tre", "bat", "tay", "la", "duoc", "van", "hanh", "thuong", "mai",
        }
    ]
    if q_subj_toks and not any(st in s_fold for st in q_subj_toks):
        return None

    cue_positions = [s_fold.find(c) for c in plan.role_cues if s_fold.find(c) >= 0]
    anchor_pos = cue_positions[-1] if cue_positions else 0
    for c_pri in ("founded", "admitted", "born", "merged", "thuong mai", "doanh thu", "loi nhuan", "thong luong"):
        if c_pri in plan.folded and s_fold.find(c_pri) >= 0:
            anchor_pos = s_fold.find(c_pri)
            break

    best_m = None
    best_dist = 10**9
    for m in filtered:
        dist = abs(m.start() - anchor_pos)
        if m.start() < anchor_pos:
            dist += 18
        if dist < best_dist:
            best_dist = dist
            best_m = m
    if best_m is None:
        return None
    txt = best_m.group(0).strip()
    return {"text": txt, "start_char": best_m.start(), "end_char": best_m.start() + len(txt)}


def _span_matches_expected_type(span: str, expected_type: str, plan: Optional[QueryPlan] = None) -> bool:
    if not span:
        return False
    if expected_type == "year":
        return bool(_YEAR_PAT.search(span))
    if expected_type == "percent":
        return "%" in span
    if expected_type == "number":
        if not any(ch.isdigit() for ch in span):
            return False
        if re.fullmatch(r"(?:19|20)\d{2}", span.strip()) or re.fullmatch(r"\d", span.strip()):
            return False
        if plan is not None:
            hints = _expected_unit_hints(plan.folded)
            if hints and re.search(r"\b(?:nam|năm|thang|tháng)\b", fold_vi(span)):
                return False
        return True
    if expected_type == "person":
        if re.fullmatch(r"[\d\s.,%-]+", span.strip()):
            return False
        words = [w for w in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ'.-]*", span) if len(w) >= 2]
        cap_words = [w for w in words if w[0].isupper()]
        return len(cap_words) >= 2
    if expected_type == "place":
        if re.fullmatch(r"[\d\s.,%-]+", span.strip()):
            return False
        return any(ch.isalpha() for ch in span)
    return True


def build_grounded_lead_answer(
    query: str,
    citations: Sequence[Dict[str, Any]],
    *,
    head3_rt: Any = None,
    head5_rt: Any = None,
    head6_rt: Any = None,
    head7_rt: Any = None,
    resolved_bridges: Sequence[str] = (),
    use_evidence_fusion: bool = True,
    use_relation_executor: bool = True,
    is_overview: bool = False,
    is_compare_docs: bool = False,
) -> GroundedLeadResult:
    """
    Unified v7.0 Reasoning Orchestrator running BEFORE final answer formatting.
    Produces `GroundedLeadResult` with strict telemetry tracking:
      Configured -> Loaded -> Executed -> Influenced answer.
    """
    plan = plan_query(query)
    out = GroundedLeadResult(answer_type=plan.answer_type)
    tel: Dict[str, Any] = {
        "v7_reasoning_enabled": bool(use_evidence_fusion),
        "answer_type": plan.answer_type,
        "planned_entities": plan.entities,
        "comparison_op": plan.comparison_op,
        "evidence_candidates": 0,
        "evidence_selected": 0,
        "evidence_chain_complete": True,
        "head5_attempted": False,
        "head5_accepted": False,
        "head5_accepted_unchanged": False,
        "head5_overridden_by_rule": False,
        "head5_raw_span": "",
        "head5_raw_conf": 0.0,
        "head5_rejected_reason": "",
        "head5_changed_lead_answer": False,
        "head6_attempted": False,
        "head6_decided": False,
        "head6_corroborated": False,
        "head6_abstained": False,
        "head6_influenced": False,
        "head7_used": bool(head7_rt is not None),
        "comparison_winner": "",
        "final_origin": "",
        "executor_used": "",
    }
    if not citations or is_overview or (is_compare_docs and plan.answer_type != "comparison"):
        out.telemetry = tel
        return out

    pool = build_sentence_evidence_pool(
        query,
        citations,
        max_chunks=5,
        max_sentences=28,
        head3_rt=head3_rt if use_evidence_fusion else None,
        head7_rt=head7_rt if use_evidence_fusion else None,
        resolved_bridges=resolved_bridges,
    )
    tel["evidence_candidates"] = len(pool)
    if not pool:
        out.telemetry = tel
        return out

    chain, missing_ents = (
        select_evidence_chain(plan, pool, max_sentences=3, resolved_bridges=resolved_bridges)
        if use_evidence_fusion
        else (list(pool[:2]), [])
    )
    tel["evidence_selected"] = len(chain)
    tel["evidence_chain_complete"] = len(missing_ents) == 0

    out.evidence_chain = [
        {
            "doc_id": s.doc_id,
            "doc_name": s.doc_name,
            "document_version": s.document_version,
            "chunk_id": s.chunk_id,
            "section": s.section,
            "section_id": s.section_id,
            "sentence_id": s.sentence_id,
            "text": s.text,
            "start_offset": s.start_offset,
            "end_offset": s.end_offset,
            "page_number": s.page_number,
            "citation_index": s.citation_index,
            "h3_rel": s.h3_rel,
            "h3_ans": s.h3_ans,
            "score": s.score,
        }
        for s in chain
    ]

    # 1. Binary Verification & Dual-Entity Typed Comparison (Head 6 v6 + Relation Executor)
    if plan.answer_type in ("binary", "comparison"):
        cv: ClaimVerificationResult = verify_and_execute_claims(
            plan,
            chain,
            pool,
            head6_rt=head6_rt,
            head7_rt=head7_rt,
            use_relation_executor=use_relation_executor,
        )
        tel["head6_attempted"] = cv.head6_attempted
        tel["head6_decided"] = cv.head6_decided
        tel["head6_corroborated"] = cv.head6_corroborated
        tel["head6_influenced"] = cv.head6_decided
        tel["head6_raw_label"] = cv.head6_raw_label
        tel["head6_raw_conf"] = cv.head6_raw_conf
        tel["head6_raw_probs"] = cv.head6_raw_probs
        tel["comparison_winner"] = cv.comparison_winner
        tel["final_origin"] = cv.final_origin or ("typed_executor" if cv.executor_used else "")
        tel["executor_used"] = cv.executor_used
        if cv.abstain_missing_entity:
            tel["head6_abstained"] = True
            tel["evidence_chain_complete"] = False
            out.abstain_missing_entity = True
            out.missing_entities = cv.missing_entities
            out.verdict = "UNKNOWN"
            out.derivation = "abstain: missing grounded entity in retrieved sources"
            out.telemetry = tel
            return out
        if cv.handled and cv.lead_answer:
            out.verdict = cv.verdict
            out.lead_answer = cv.lead_answer
            out.claims = cv.claims
            out.comparison_winner = cv.comparison_winner
            out.derivation = cv.derivation
            if chain:
                out.highlight_target = {
                    "doc_id": chain[0].doc_id,
                    "chunk_id": chain[0].chunk_id,
                    "sentence_id": chain[0].sentence_id,
                    "sent_start": chain[0].start_offset,
                    "sent_end": chain[0].end_offset,
                    "span_start": chain[0].start_offset,
                    "span_end": chain[0].end_offset,
                }
            out.telemetry = tel
            return out

    # 2. Upstream Batch Head 5 v2 (Cross-Attn Biaffine Multi-Span) or legacy Head 5 across evidence chain
    # On multi-attribute conjunction queries ("X và Y là bao nhiêu?", "both X and Y"), abstain from emitting a
    # single-value badge so the full grounded sentence (containing all facts) leads cleanly without truncating fact #2.
    is_multi_attr_q = bool(
        re.search(
            r"\b(?:va|and)\s+(?:[a-z]+\s+){0,3}(?:bao nhieu|bao lau|la gi|may|nhu the nao|how many|how much|how long|what)\b|"
            r"\b(?:bao nhieu|bao lau|how many|how much)\b.+\b(?:va|and)\b.+\b(?:bao nhieu|bao lau|how many|how much|la bao nhieu|can gi|gi)\b|"
            r"\b(?:hieu suat|cong suat|han muc|van toc|suc nang|altitude|mass|latency|power|capacity|temperature|gpa)\b[^?]{0,40}\b(?:va|and)\b[^?]{0,40}\b(?:cong suat|dung luong|thoi gian|tam voi|tai trong|sai so|ngoai ngu|mass|power|latency|count|qubits|bandwidth|cycles|depth)\b",
            plan.folded,
        )
    )
    top_for_h5 = [] if is_multi_attr_q else list(chain[:4])
    best_span_info: Optional[Dict[str, Any]] = None
    best_span_score = -1.0
    h5_env_on = os.environ.get("USE_HEAD5_SPAN", "1").strip().lower() not in ("0", "false", "no", "off")
    h5_v2_on = os.environ.get("USE_HEAD5_V2", "1").strip().lower() not in ("0", "false", "no", "off")
    use_v8_h5 = bool(h5_env_on and h5_v2_on and head7_rt is not None and top_for_h5 and hasattr(head7_rt, "verify_and_extract_batch"))
    use_legacy_h5 = bool((not use_v8_h5) and h5_env_on and head5_rt is not None and top_for_h5 and hasattr(head5_rt, "extract_answer_spans_batch"))

    if use_v8_h5 or use_legacy_h5:
        tel["head5_attempted"] = True
        try:
            if use_v8_h5:
                v8_rows = head7_rt.verify_and_extract_batch(
                    query, [s.text for s in top_for_h5], run_span=True, run_nli=False
                )
                spans_out: List[Dict[str, Any]] = []
                for row in v8_rows:
                    ms = row.get("multispan") or {}
                    if ms.get("abstained"):
                        spans_out.append({"text": "", "confidence": 0.0, "start_char": -1, "end_char": -1, "extra_spans": []})
                    else:
                        prim = ms.get("primary") or {}
                        all_sp = ms.get("spans") or []
                        spans_out.append(
                            {
                                "text": str(prim.get("text") or ""),
                                "confidence": float(prim.get("confidence") or 0.0),
                                "start_char": int(prim.get("start_char", -1)),
                                "end_char": int(prim.get("end_char", -1)),
                                "extra_spans": [x for x in all_sp[1:3] if float(x.get("confidence") or 0.0) >= 0.45],
                                "is_v8_h5": True,
                            }
                        )
            else:
                spans_out = head5_rt.extract_answer_spans_batch(
                    query, [s.text for s in top_for_h5], max_span_tokens=20
                )
            best_raw_conf = -1.0
            for s_obj, sp in zip(top_for_h5, spans_out):
                raw_sp_txt = str(sp.get("text") or "").strip()
                raw_sp_conf = float(sp.get("confidence") or 0.0)
                raw_origin_tag = "head5_v2_neural_raw" if sp.get("is_v8_h5") else "head5_neural_raw"
                if raw_sp_txt and raw_sp_conf > best_raw_conf:
                    best_raw_conf = raw_sp_conf
                    tel["head5_raw_span"] = raw_sp_txt
                    tel["head5_raw_conf"] = round(raw_sp_conf, 4)

                sp_txt = raw_sp_txt
                sp_conf = raw_sp_conf
                origin = raw_origin_tag
                rel_start = int(sp.get("start_char", -1))
                rel_end = int(sp.get("end_char", -1))
                if not sp_txt or sp_txt not in s_obj.text:
                    continue
                if rel_start < 0 or s_obj.text[rel_start:rel_end] != sp_txt:
                    idx_f = s_obj.text.find(sp_txt)
                    if idx_f < 0:
                        continue
                    rel_start, rel_end = idx_f, idx_f + len(sp_txt)
                if len(sp_txt) < 2 or len(sp_txt) > 90 or "\n" in sp_txt or "|" in sp_txt:
                    continue
                if re.match(r"^[&|•\-–—:,;.()]+", sp_txt) or re.search(r"[&|•:,;]$", sp_txt):
                    continue
                # Reject malformed mid-phrase spans starting with stray digit + non-unit lowercase prose ("7 do đội...")
                if re.match(r"^\d+\s+(?:do|la|va|cua|tai|trong|cho|voi|duoc|bi|co|of|the|and|for|to|in|is|was)\b", fold_vi(sp_txt)):
                    continue
                # Reject truncated spans ending in dangling verbs/prepositions ("2026 nâng", "2024 trang")
                if re.search(r"\b(?:nang|trang|dat|co|la|cua|voi|va|tai|trong|cho|do|bi|the|and|of|in|to|for|is|are|was|were)$", fold_vi(sp_txt)):
                    continue
                if len(sp_txt) >= 0.72 * len(s_obj.text):
                    continue
                if not _has_clean_boundaries(s_obj.text, rel_start, rel_end):
                    continue
                if _is_query_echo_span(sp_txt, plan):
                    # Try role-aligned typed override — strictly attributed to rule, NEVER Head 5!
                    role_sp = _select_role_aligned_typed_span(plan, s_obj) if use_relation_executor else None
                    if role_sp is None:
                        continue
                    sp_txt = role_sp["text"]
                    rel_start, rel_end = int(role_sp["start_char"]), int(role_sp["end_char"])
                    origin = "role_typed_override"
                    sp_conf = 0.0

                type_ok = _span_matches_expected_type(sp_txt, plan.expected_span_type, plan)
                # Enforce word-boundary unit compatibility for neural numeric spans when query specifies a clear unit/dimension
                u_hints_h5 = _expected_unit_hints(plan.folded) if plan.expected_span_type == "number" else ()
                if type_ok and u_hints_h5 and not _has_unit_hint(fold_vi(sp_txt), u_hints_h5):
                    type_ok = False
                if type_ok and plan.expected_span_type == "person" and re.search(r"(?:\d|cang|tinh|tp\.|city|port|nam\s+\d)", fold_vi(sp_txt)):
                    type_ok = False
                if type_ok and plan.expected_span_type == "place" and re.search(r"^(?:dr\.?|prof\.?|mr\.?|ms\.?|ts\.?|pgs\.?|gs\.?|ky\s+su)\b", fold_vi(sp_txt)):
                    type_ok = False
                role_sp = _select_role_aligned_typed_span(plan, s_obj) if use_relation_executor else None
                if role_sp is not None and plan.expected_span_type in ("year", "percent", "number") and role_sp["text"] != sp_txt:
                    sp_txt = role_sp["text"]
                    rel_start, rel_end = int(role_sp["start_char"]), int(role_sp["end_char"])
                    origin = "role_typed_override"
                    sp_conf = 0.0
                    type_ok = True
                if not type_ok:
                    continue
                if _is_query_echo_span(sp_txt, plan):
                    continue
                q_toks_h5 = set(re.findall(r"[a-z0-9]{3,}", plan.folded))
                s_toks_h5 = set(re.findall(r"[a-z0-9]{3,}", fold_vi(s_obj.text)))
                subj_cov = len(q_toks_h5 & s_toks_h5) / max(1, len(q_toks_h5))
                is_neural_origin = origin in ("head5_neural_raw", "head5_v2_neural_raw")
                if is_neural_origin:
                    # Ultra-high-precision standalone headline gate: only emit a standalone `**Trọng tâm:**`
                    # badge when Head 5 v2 is virtually certain (prevents 1-word truncations from misleading
                    # the user); lower-confidence spans still populate `highlight_target` in Source Viewer.
                    if plan.expected_span_type in ("year", "percent"):
                        min_conf = 0.88 if sp.get("is_v8_h5") else 0.78
                    elif plan.expected_span_type == "number":
                        min_conf = 0.92 if sp.get("is_v8_h5") else 0.82
                    else:
                        min_conf = 0.95 if sp.get("is_v8_h5") else 0.86
                        if subj_cov < 0.50:
                            continue
                    if sp_conf < min_conf:
                        continue
                    # Support Multi-Span formatting from Head 5 v2 ONLY when 2nd span is also ultra-high-confidence
                    extra_parts: List[str] = []
                    for ex in (sp.get("extra_spans") or []):
                        ex_t = str(ex.get("text") or "").strip()
                        ex_c = float(ex.get("confidence") or 0.0)
                        if ex_c >= 0.90 and ex_t and ex_t != sp_txt and ex_t not in sp_txt and sp_txt not in ex_t and len(ex_t) <= 50:
                            if not _is_query_echo_span(ex_t, plan):
                                extra_parts.append(ex_t)
                    if extra_parts:
                        sp_txt = f"{sp_txt} • {extra_parts[0]}"
                eff_conf = sp_conf if is_neural_origin else 0.50
                comb_sc = 0.45 * eff_conf + 0.30 * s_obj.score + 0.25 * subj_cov + (0.15 if plan.expected_span_type != "general" else 0.0)
                if comb_sc > best_span_score:
                    best_span_score = comb_sc
                    best_span_info = {
                        "span": sp_txt,
                        "conf": round(sp_conf, 4) if is_neural_origin else 0.0,
                        "raw_span": raw_sp_txt,
                        "raw_conf": round(raw_sp_conf, 4),
                        "sent": s_obj,
                        "rel_start": rel_start,
                        "rel_end": rel_end,
                        "source": origin,
                    }
        except Exception as exc:
            tel["head5_rejected_reason"] = f"error:{exc}"

    # Fallback role-aligned verbatim typed span if Head 5 wasn't loaded or abstained on an unambiguous year/percent/number
    if best_span_info is None and use_relation_executor and top_for_h5 and plan.expected_span_type in ("year", "percent", "number"):
        for cand_s in top_for_h5[:3]:
            role_sp = _select_role_aligned_typed_span(plan, cand_s)
            if role_sp is not None:
                best_span_info = {
                    "span": role_sp["text"],
                    "conf": 0.0,
                    "raw_span": "",
                    "raw_conf": 0.0,
                    "sent": cand_s,
                    "rel_start": int(role_sp["start_char"]),
                    "rel_end": int(role_sp["end_char"]),
                    "source": "role_typed_fallback",
                }
                break

    if best_span_info is not None:
        s_obj: SentenceEvidence = best_span_info["sent"]
        sp_txt = best_span_info["span"]
        src_tag = best_span_info["source"]
        is_h5_raw = src_tag in ("head5_neural_raw", "head5_v2_neural_raw")
        tel["head5_accepted"] = is_h5_raw
        tel["head5_accepted_unchanged"] = is_h5_raw
        tel["head5_overridden_by_rule"] = src_tag == "role_typed_override"
        tel["head5_changed_lead_answer"] = is_h5_raw
        tel["head5_confidence"] = best_span_info["conf"]
        tel["final_origin"] = src_tag
        out.lead_span = sp_txt
        # Emit standalone `**Trọng tâm:**` prefix only when explicitly enabled (`USE_H5_STANDALONE_BADGE=1`);
        # by default Head 5 v9 powers exact `highlight_target` offsets in Source Viewer + Cloze Quiz/Summary
        # without risking 2-word out-of-context truncation above the verified grounded lead sentence.
        if os.environ.get("USE_H5_STANDALONE_BADGE", "0").strip() == "1":
            out.lead_answer = (
                f"**Trọng tâm:** {sp_txt} `[{s_obj.citation_index}]`"
                if plan.is_vi
                else f"**Key answer:** {sp_txt} `[{s_obj.citation_index}]`"
            )
        out.highlight_target = {
            "doc_id": s_obj.doc_id,
            "chunk_id": s_obj.chunk_id,
            "sentence_id": s_obj.sentence_id,
            "sent_start": s_obj.start_offset,
            "sent_end": s_obj.end_offset,
            "span_start": s_obj.start_offset + best_span_info["rel_start"],
            "span_end": s_obj.start_offset + best_span_info["rel_end"],
            "span_text": sp_txt,
        }
        out.derivation = f"{best_span_info['source']} (conf={best_span_info['conf']}, sent={s_obj.sentence_id})"
    elif tel["head5_attempted"] and not tel["head5_rejected_reason"]:
        tel["head5_rejected_reason"] = "below_threshold_or_type_mismatch"
        if chain:
            out.highlight_target = {
                "doc_id": chain[0].doc_id,
                "chunk_id": chain[0].chunk_id,
                "sentence_id": chain[0].sentence_id,
                "sent_start": chain[0].start_offset,
                "sent_end": chain[0].end_offset,
                "span_start": chain[0].start_offset,
                "span_end": chain[0].end_offset,
            }

    out.telemetry = tel
    return out
