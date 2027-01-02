"""
Per-Entity Claim Decomposition, Head 6 Verification & Typed Relation Executor (Struct-HOPE v7.0).

Solves the 16.67% Binary Accuracy root cause by:
  1. Decomposing dual-entity conjunctions ("Are A and B both P?") into independent Claim A & Claim B
     localized to each entity's own evidence sentence(s), then aggregating via a strict 3-state truth table.
  2. Executing deterministic typed comparisons on grounded values (years/dates, numbers/units,
     administrative/categorical attributes like prefecture-level vs county-level) rather than asking
     a 384-d pooled vector to guess numeric inequalities.
  3. Abstaining cleanly (`verdict = "UNKNOWN"`, `abstain_missing_entity = True`) whenever an entity
     referenced in a binary or comparative query has zero grounded evidence in the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from webapp.reasoning.evidence_fusion import (
    QueryPlan,
    SentenceEvidence,
    content_tokens,
    entity_matches_sentence,
    fold_vi,
)
from webapp.reasoning.fact_graph import (
    _PCT_NEG_LABELS,
    _PCT_POS_LABELS,
    percent_label_distances,
)


@dataclass
class ClaimVerificationResult:
    handled: bool = False
    verdict: str = ""  # "YES" | "NO" | "UNKNOWN" | ""
    lead_answer: str = ""
    derivation: str = ""
    claims: List[Dict[str, Any]] = field(default_factory=list)
    abstain_missing_entity: bool = False
    missing_entities: List[str] = field(default_factory=list)
    head6_attempted: bool = False
    head6_raw_label: str = ""
    head6_raw_conf: float = 0.0
    head6_raw_probs: Dict[str, float] = field(default_factory=dict)
    head6_decided: bool = False
    head6_corroborated: bool = False
    head6_influenced: bool = False  # Strictly True ONLY when Head 6 causally decided the verdict
    comparison_winner: str = ""
    final_origin: str = ""
    executor_used: str = ""


_YEAR_RE = re.compile(r"\b((?:18|19|20)\d{2})\b")
_NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9\-/])(-?\d[\d,]*(?:[.,]\d+)?)\s*"
    r"(%|gCO2/kWh|Wh/kg|km/h|m/s|tín\s*chỉ|tin\s*chi|tỷ\s*đồng|ty\s*dong|triệu\s*đồng|trieu\s*dong|nghìn\s*đồng|nghin\s*dong|đồng|dong|"
    r"yêu\s*cầu\s*mỗi\s*giây|yêu\s*cầu/giây|yêu\s*cầu|yeu\s*cau|chu\s*kỳ|chu\s*ky|(?:full\s+)?cycles|"
    r"microseconds|minutes|phút|phut|seconds|giây|giay|hours|giờ|gio|days|ngày|ngay|years|năm|nam|"
    r"meters|mét|met|°\s*C|°\s*F|degrees\s*C|degrees\s*F|độ\s*C|do\s*C|độ\s*F|do\s*F|mmHg|Gbps|Mbps|mWh|MWh|GWh|kWh|Wh|GHz|kHz|mHz|MHz|Hz|mK|mW|kW|MW|GW|MB|GB|TB|ms|ns|(?-i:(?:(?<=\s)|(?<=\d)(?<!(?:18|19|20)\d\d))s(?![A-Za-zÀ-ỹ0-9/]))|kg|km|W|tấn|tan|million|parameters|điểm|diem)?(?![A-Za-zÀ-ỹ0-9\-])",
    re.IGNORECASE,
)


def _normalize_si_unit(unit_raw: str) -> str:
    """Preserves case-sensitive SI milli- vs Mega- prefixes (`mW` = 1e-3 W vs `MW` = 1e6 W)."""
    raw = re.sub(r"\s+", " ", (unit_raw or "").strip())
    if raw == "mW":
        return "milli_w"
    if raw == "MW":
        return "mega_w"
    if raw == "mWh":
        return "milli_wh"
    if raw == "MWh":
        return "mega_wh"
    if raw == "mHz":
        return "milli_hz"
    if raw == "MHz":
        return "mega_hz"
    if raw == "mK":
        return "mk"
    return re.sub(r"\s+", " ", fold_vi(raw))


_UNIT_SCALE_CANON: Dict[str, float] = {
    "milli_w": 1e-3, "w": 1.0, "kw": 1e3, "mega_w": 1e6, "mw": 1e6, "gw": 1e9,
    "milli_wh": 1e-3, "wh": 1.0, "kwh": 1e3, "mega_wh": 1e6, "mwh": 1e6, "gwh": 1e9,
    "kg": 1.0, "tấn": 1e3, "tan": 1e3,
    "m/s": 1.0, "km/h": 1.0 / 3.6,
    "meters": 1.0, "mét": 1.0, "met": 1.0, "km": 1e3,
    "ns": 1e-9, "microseconds": 1e-6, "ms": 1e-3, "s": 1.0, "seconds": 1.0, "giây": 1.0, "giay": 1.0,
    "minutes": 60.0, "phút": 60.0, "phut": 60.0, "hours": 3600.0, "giờ": 3600.0, "gio": 3600.0,
    "days": 86400.0, "ngày": 86400.0, "ngay": 86400.0, "years": 31536000.0, "năm": 31536000.0, "nam": 31536000.0,
    "mb": 1.0, "gb": 1024.0, "tb": 1048576.0,
    "mbps": 1.0, "gbps": 1e3,
    "milli_hz": 1e-3, "hz": 1.0, "khz": 1e3, "mega_hz": 1e6, "mhz": 1e6, "ghz": 1e9,
    "°c": 1.0, "° c": 1.0, "độ c": 1.0, "do c": 1.0, "degrees c": 1.0,
    "°f": 1.0, "° f": 1.0, "độ f": 1.0, "do f": 1.0, "degrees f": 1.0, "mk": 1.0,
    "đồng": 1.0, "dong": 1.0, "nghìn đồng": 1e3, "nghin dong": 1e3,
    "triệu đồng": 1e6, "trieu dong": 1e6, "tỷ đồng": 1e9, "ty dong": 1e9,
}
_EN_NEG_RE = re.compile(
    r"\b(?:not|never|no\s+(?:flammable|liquid|external|cloud|manual|wired|third-party|commercial|paid|longer|need)|"
    r"free\s+of|without|cannot|can't|doesn't|don't|didn't|does\s+not|do\s+not|did\s+not|is\s+not|are\s+not|"
    r"fails\s+to|lacks|eliminates|excludes|prohibits|zero\s+flammable)\b",
    re.IGNORECASE,
)
_VI_NEG_RE = re.compile(
    r"\b(?:khong(?!\s+(?:gian|khi|day|nguoi\s+lai|chi|nhung|ngung|doi))|chua|nghiem\s+cam|cam|mien\s+tru|tranh)\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s*|,\s*(?:and|but|while|whereas|yet|nhưng|tuy nhiên|còn|trong khi)\b|\s+(?:but|whereas|while|tuy nhiên|nhưng|song)\s+|\s+and\s+(?=(?:does\s+not|do\s+not|did\s+not|is\s+not|are\s+not|cannot|can't|never|not|lacks|fails\s+to|has\s+no)\b)|\s+và\s+(?=(?:không|chưa|cấm)\b))",
    re.IGNORECASE,
)


def _split_atomic_clauses(sent: str) -> List[str]:
    parts = [p.strip(" ,;.") for p in _CLAUSE_SPLIT_RE.split(sent or "") if p and len(p.strip(" ,;.")) >= 4]
    return parts or ([sent.strip()] if (sent or "").strip() else [])


def _select_predicate_clause(query_pred_folded: str, sent_text: str) -> str:
    """
    Selects the atomic clause inside `sent_text` that actually expresses the queried predicate,
    preventing a negated sibling clause (e.g. 'requires CUDA 12.1 and does not support CPU-only')
    from falsely flipping an affirmative predicate ('Does X require CUDA 12.1?') to NO.
    Weights later/predicate-specific query tokens higher than leading subject tokens so shared
    subject names in Clause 0 never outweigh the actual queried attribute in Clause 1.
    """
    clauses = _split_atomic_clauses(sent_text)
    if len(clauses) <= 1:
        return sent_text
    q_seq = [w for w in re.findall(r"[a-z0-9]+", query_pred_folded) if (len(w) >= 2 or w.isdigit())]
    q_toks = content_tokens(query_pred_folded)
    if not q_toks:
        return sent_text
    # Positional weight: predicate tokens in the latter half of the query carry 2.2x weight vs leading subject
    n_q = max(1, len(q_seq))
    pos_weight: Dict[str, float] = {}
    for idx, w in enumerate(q_seq):
        if w not in q_toks:
            continue
        w_pos = 1.0 + 1.4 * (idx / max(1, n_q - 1))
        pos_weight[w] = max(pos_weight.get(w, 0.0), w_pos)

    clause_toks = [content_tokens(cl) for cl in clauses]
    best_cl = sent_text
    best_score = -1.0
    for cl, ctoks in zip(clauses, clause_toks):
        # Clause-distinctive tokens (appear in only 1 clause) get 1.6x boost
        sc = 0.0
        for w in q_toks & ctoks:
            df = sum(1 for other in clause_toks if w in other)
            distinct_mult = 1.6 if df == 1 else 0.7
            sc += pos_weight.get(w, 1.0) * distinct_mult
        if sc > best_score:
            best_score = sc
            best_cl = cl
    return best_cl if best_score > 0.0 else sent_text


def _localized_sentences(entity: str, chain: Sequence[SentenceEvidence], pool: Sequence[SentenceEvidence]) -> List[SentenceEvidence]:
    hits: List[SentenceEvidence] = []
    seen_ids: set = set()
    for src in (chain, pool):
        for s in src:
            if s.sentence_id in seen_ids:
                continue
            if entity_matches_sentence(entity, f"{s.section} {s.text}") >= 0.70:
                hits.append(s)
                seen_ids.add(s.sentence_id)
                if len(hits) >= 4:
                    return hits
    return hits


def _extract_primary_year(sent: str, role_cues: Sequence[str]) -> Optional[int]:
    matches = list(_YEAR_RE.finditer(sent))
    if not matches:
        return None
    if len(matches) == 1:
        return int(matches[0].group(1))
    s_fold = fold_vi(sent)
    # Score each year by proximity to role cues ("born", "founded", "formed", "khóa", "năm")
    cues = list(role_cues) + ["born", "founded", "formed", "sinh", "thanh lap", "ra mat"]
    best_y = int(matches[0].group(1))
    best_dist = 10**9
    for m in matches:
        y_pos = m.start()
        for cue in cues:
            c_pos = s_fold.find(cue)
            if c_pos >= 0:
                d = abs(y_pos - c_pos)
                if d < best_dist:
                    best_dist = d
                    best_y = int(m.group(1))
    return best_y


def _unit_matches_hint(unit_f: str, hints: Sequence[str]) -> bool:
    if not unit_f:
        return False
    for h in hints:
        if h == "%" or "/" in h or "°" in h:
            if unit_f == h or h in unit_f:
                return True
        elif re.fullmatch(re.escape(h), unit_f) or re.search(rf"(?<![a-z/]){re.escape(h)}(?![a-z/])", unit_f):
            return True
    return False


def _scope_sentence_for_entity(entity: str, other_entity: str, sent_text: str) -> str:
    """When two compared entities share one sentence, isolate the clause bound to `entity`."""
    if not sent_text or not other_entity or entity_matches_sentence(other_entity, sent_text) < 0.70:
        return sent_text
    for cl in _split_atomic_clauses(sent_text):
        if entity_matches_sentence(entity, cl) >= 0.70 and entity_matches_sentence(other_entity, cl) < 0.70:
            return cl
    fine_clauses = [
        p.strip(" ,;.")
        for p in re.split(
            r"(?:;\s*|,\s+|\s+(?:and|và|va|while|whereas|but|còn|con|trong\s+khi|nhưng|nhung)\s+)",
            sent_text,
            flags=re.IGNORECASE,
        )
        if p and len(p.strip(" ,;.")) >= 4
    ]
    for cl in fine_clauses:
        if entity_matches_sentence(entity, cl) >= 0.70 and entity_matches_sentence(other_entity, cl) < 0.70:
            return cl
    me = re.search(re.escape(entity.strip()), sent_text, re.IGNORECASE)
    mo = re.search(re.escape(other_entity.strip()), sent_text, re.IGNORECASE)
    if me and mo and me.start() != mo.start():
        return sent_text[me.start() : mo.start()].strip() if me.start() < mo.start() else sent_text[me.start() :].strip()
    return sent_text


def _extract_typed_number(sent: str, query_folded: str) -> Optional[Tuple[float, str, str]]:
    """
    Extracts the numeric value + unit strictly bound to the queried measurement dimension AND local
    attribute polarity (e.g., never selects `error rate %` when the query asks for `accuracy %`),
    converted to canonical SI base scale (so 1 kW > 900 W and 1 W > 2 mW!).
    """
    want_unit_hints: List[str] = []
    for triggers, units in [
        (("latency", "do tre", "inference latency", "ngat mach", "phan hoi", "charges faster", "charge", "sac"), ("ms", "ns", "s", "seconds", "giay", "minutes", "phut")),
        (
            (
                "accuracy", "f1", "efficiency", "hieu suat", "chinh xac", "precision", "recall", "pass rate",
                "percent", "ty le", "error rate", "error", "loss", "failure", "fail rate", "defect",
                "sai so", "ty le loi", "ti le loi", "hao phi",
            ),
            ("%",),
        ),
        (("vram", "ram", "memory", "footprint", "bo nho"), ("mb", "gb", "tb")),
        (("carbon", "gco2", "phat thai", "emission"), ("gco2/kwh",)),
        (("energy density", "mat do nang luong", "wh/kg"), ("wh/kg",)),
        (("power", "cong suat", "tieu thu", "watt", "electricity"), ("milli_w", "w", "kw", "mega_w", "mw", "gw")),
        (("capacity", "dung luong", "energy", "nang luong", "battery", "kwh", "mwh", "gwh"), ("milli_wh", "wh", "kwh", "mega_wh", "mwh", "gwh")),
        (("frequency", "tan so", "clock", "xung nhip", "ghz", "mhz", "khz", "hz"), ("milli_hz", "hz", "khz", "mega_hz", "mhz", "ghz")),
        (("temperature", "temp", "nhiet do", "cold", "colder", "warm", "warmer", "hot", "hotter", "lanh", "nong", "do c", "°c", "degrees c", "°f", "mk"), ("°c", "° c", "do c", "degrees c", "°f", "° f", "do f", "degrees f", "mk")),
        (("speed", "van toc", "toc do", "km/h", "m/s"), ("km/h", "m/s")),
        (("depth", "deeper", "do sau", "altitude", "do cao", "distance"), ("meters", "met", "km")),
        (("lifting", "suc nang", "tai trong", "mass", "weight", "truc banh", "tai trong truc"), ("tan", "kg")),
        (("thong luong", "throughput", "yeu cau"), ("yeu cau",)),
        (("tin chi", "credits"), ("tin chi",)),
        (("cycle", "cycles", "chu ky"), ("full cycles", "cycles", "chu ky")),
        (("thoi gian", "duration", "years", "bao lau", "bay lien tuc"), ("nam", "years", "days", "ngay", "hours", "gio", "minutes", "phut", "seconds", "giay", "s", "ms")),
        (("cost", "price", "fee", "hoc phi", "han muc", "doanh thu", "loi nhuan", "trieu dong", "ty dong"), ("dong", "nghin dong", "trieu dong", "ty dong")),
    ]:
        if any(tr in query_folded for tr in triggers):
            want_unit_hints.extend(units)
    if re.search(r"\bwh\b", query_folded):
        want_unit_hints.extend(("milli_wh", "wh", "kwh", "mega_wh", "mwh", "gwh"))
    want_unit_hints = list(dict.fromkeys(want_unit_hints))

    q_wants_pos_pct = any(re.search(rf"\b{re.escape(lbl)}\b", query_folded) for lbl in _PCT_POS_LABELS)
    q_wants_neg_pct = any(
        re.search(rf"\b{re.escape(lbl)}\b(?!\s+(?:nhuan|ich|suat))" if lbl == "loi" else rf"\b{re.escape(lbl)}\b", query_folded)
        for lbl in _PCT_NEG_LABELS
    )
    _spec_pct_groups = (
        ("accuracy", "chinh xac"),
        ("precision",),
        ("recall",),
        ("f1",),
        ("efficiency", "hieu suat"),
        ("pass rate", "ty le thanh cong"),
    )
    q_spec_pct_target: Tuple[str, ...] = ()
    q_spec_pct_others: List[str] = []
    for grp in _spec_pct_groups:
        if any(re.search(rf"\b{re.escape(lbl)}\b", query_folded) for lbl in grp):
            q_spec_pct_target = q_spec_pct_target + grp
        else:
            q_spec_pct_others.extend(grp)
    q_attr_toks = content_tokens(query_folded)

    from webapp.reasoning.fact_graph import _PCT_BARRIER_RE

    def _local_label_dist(txt: str, ms: int, me: int, labels: Sequence[str]) -> int:
        bf = fold_vi(txt[:ms])
        af = fold_vi(txt[me:])
        best = 10**6
        for lbl in labels:
            pat = rf"\b{re.escape(lbl)}\b"
            for km in re.finditer(pat, bf):
                between = bf[km.end():]
                gap = len(between) + (100 if _PCT_BARRIER_RE.search(between) else 0)
                if gap < best:
                    best = gap
            for km in re.finditer(pat, af):
                between = af[:km.start()]
                gap = len(between) + (100 if _PCT_BARRIER_RE.search(between) else 0)
                if gap < best:
                    best = gap
        return best

    candidates: List[Tuple[int, float, str, str]] = []
    for m in _NUM_UNIT_RE.finditer(sent):
        raw_s = m.group(1).strip()
        if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw_s):
            raw_num = raw_s.replace(",", "")
        else:
            raw_num = raw_s.replace(",", ".")
        unit_raw = (m.group(2) or "").strip()
        unit_f = _normalize_si_unit(unit_raw)
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not unit_f and 1900 <= val <= 2100 and want_unit_hints:
            continue
        if want_unit_hints:
            if not _unit_matches_hint(unit_f, want_unit_hints):
                continue
            prio = 3
        else:
            if not unit_f:
                continue  # Never compare bare unitless digits (like Tier IDs or section numbers!)
            prio = 1

        # Nearest-label attribute binding: bind each `%` to its closest attribute label (prevents `15% error rate and 85% accuracy` confusion!)
        win_start = max(0, m.start() - 48)
        win_end = min(len(sent), m.end() + 48)
        win_f = fold_vi(sent[win_start:win_end])
        if unit_f == "%":
            d_pos, d_neg = percent_label_distances(sent, m.start(), m.end())
            if q_wants_pos_pct and not q_wants_neg_pct:
                if d_neg < d_pos and d_neg <= 36:
                    continue
                if d_pos <= 36:
                    prio += max(1, 20 - d_pos // 2)
                if q_spec_pct_target and q_spec_pct_others:
                    d_tgt = _local_label_dist(sent, m.start(), m.end(), q_spec_pct_target)
                    d_oth = _local_label_dist(sent, m.start(), m.end(), q_spec_pct_others)
                    if d_oth < d_tgt and d_oth <= 36:
                        continue
                    if d_tgt < d_oth and d_tgt <= 36:
                        prio += 30 + max(1, 20 - d_tgt // 2)
            elif q_wants_neg_pct and not q_wants_pos_pct:
                if d_pos < d_neg and d_pos <= 36:
                    continue
                if d_neg <= 36:
                    prio += max(1, 20 - d_neg // 2)

        win_toks = content_tokens(win_f)
        prio += 2 * len(q_attr_toks & win_toks)
        canon_val = val * float(_UNIT_SCALE_CANON.get(unit_f, 1.0))
        candidates.append((prio, canon_val, unit_f, m.group(0).strip()))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, canon_val, unit_f, surface = candidates[0]
    return canon_val, unit_f, surface


def _check_predicate_support_on_sentence(
    predicate_folded: str,
    sent_text: str,
    raw_predicate: str = "",
) -> Tuple[str, str]:
    """
    Domain-agnostic symbolic check returning `(status, reason)` in `{"SUPPORT", "REFUTE", "UNKNOWN"}`.
    Restricted strictly to:
      1) Universal typed numeric/unit equality & mismatch,
      2) Universal prepositional proper-noun location/affiliation check (`located in X` / `ở tại X`,
         zero hardcoded gazetteers!).
    Open semantic/categorical predicates are left to Head 6 (`PolarityHead`).
    """
    s_fold = fold_vi(sent_text)
    if not predicate_folded or not s_fold:
        return "UNKNOWN", ""

    # 1. Universal typed numeric/unit verification with strict dimension & SI compatibility (never match 1 kWh to 1 kW!)
    from webapp.reasoning.fact_graph import _UNIT_TO_DIM

    src_num_pred = raw_predicate or predicate_folded
    pred_typed: List[Tuple[float, str, str, str]] = []
    for mp in _NUM_UNIT_RE.finditer(src_num_pred):
        u_raw = (mp.group(2) or "").strip()
        if not u_raw:
            continue
        r_s = mp.group(1).strip()
        n_s = r_s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", r_s) else r_s.replace(",", ".")
        try:
            v_p = float(n_s)
        except ValueError:
            continue
        u_n = _normalize_si_unit(u_raw)
        pred_typed.append((v_p * float(_UNIT_SCALE_CANON.get(u_n, 1.0)), _UNIT_TO_DIM.get(u_n, u_n), mp.group(0).strip(), u_n))
    if pred_typed:
        vp_canon, p_dim, p_surf, _ = pred_typed[0]
        sent_typed: List[Tuple[float, str]] = []
        for ms in _NUM_UNIT_RE.finditer(sent_text):
            su_raw = (ms.group(2) or "").strip()
            if not su_raw:
                continue
            su_n = _normalize_si_unit(su_raw)
            if _UNIT_TO_DIM.get(su_n, su_n) != p_dim:
                continue
            sr_s = ms.group(1).strip()
            sn_s = sr_s.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", sr_s) else sr_s.replace(",", ".")
            try:
                sv_p = float(sn_s)
            except ValueError:
                continue
            sent_typed.append((sv_p * float(_UNIT_SCALE_CANON.get(su_n, 1.0)), ms.group(0).strip()))
        if sent_typed:
            if any(abs(sv_c - vp_canon) <= 1e-6 * max(abs(sv_c), abs(vp_canon), 1e-12) for sv_c, _ in sent_typed):
                return "SUPPORT", f"Khớp giá trị `{p_surf}`"
            return "REFUTE", f"Tài liệu ghi `{sent_typed[0][1]}` ≠ `{p_surf}`"

    # 2. Universal prepositional proper-noun location check (zero hardcoded place names!)
    src_pred = raw_predicate or predicate_folded
    m_loc_q = re.search(
        r"\b(?:located\s+(?:in|at|near)|based\s+in|born\s+in|in\s+the\s+state\s+of|in\s+the\s+province\s+of|nằm\s+(?:ở|tại)|đặt\s+(?:ở|tại)|thuộc\s+(?:tỉnh|thành\s+phố|bang))\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ\s\-]{1,40})",
        src_pred,
    )
    if m_loc_q:
        target_loc = m_loc_q.group(1).strip(" ?.,;:\"'")
        target_loc_f = fold_vi(target_loc)
        if target_loc_f and len(target_loc_f) >= 3:
            if re.search(rf"\b{re.escape(target_loc_f)}\b", s_fold):
                return "SUPPORT", f"Khớp địa điểm `{target_loc}`"
            # Only refute when sentence explicitly states a different location with the same locative relation
            m_loc_s = re.search(
                r"\b(?:located\s+(?:in|at|near)|based\s+in|born\s+in|nằm\s+(?:ở|tại)|đặt\s+(?:ở|tại)|thuộc\s+(?:tỉnh|thành\s+phố|bang))\s+([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9,\s\-]{2,60})",
                sent_text,
            )
            if m_loc_s:
                found_loc = m_loc_s.group(1).strip(" .;,")
                return "REFUTE", f"Tài liệu ghi `{found_loc}` thay vì `{target_loc}`"

    return "UNKNOWN", ""


def verify_and_execute_claims(
    plan: QueryPlan,
    chain: Sequence[SentenceEvidence],
    pool: Sequence[SentenceEvidence],
    *,
    head6_rt: Any = None,
    head7_rt: Any = None,
    use_relation_executor: bool = True,
) -> ClaimVerificationResult:
    """
    Runs Per-Entity Claim Decomposition + Head 6 (`PolarityHead`) + Typed Deterministic Executor
    for binary verification and dual-entity comparison queries.
    """
    res = ClaimVerificationResult()
    if plan.answer_type not in ("binary", "comparison"):
        return res

    # --- Case 0: Dual-entity query where >= 1 named entity is COMPLETELY MISSING from corpus ---
    if len(plan.entities) >= 2:
        ent_a, ent_b = plan.entities[0], plan.entities[1]
        sents_a = _localized_sentences(ent_a, chain, pool)
        sents_b = _localized_sentences(ent_b, chain, pool)
        missing = []
        if not sents_a:
            missing.append(ent_a)
        if not sents_b:
            missing.append(ent_b)
        if missing and use_relation_executor:
            # For conjunction ("both A and B"), if the PRESENT entity ALREADY refutes the predicate,
            # logic allows a verified NO; otherwise missing entity => honest UNKNOWN / abstain!
            if plan.is_conjunction_both and len(missing) == 1:
                present_s = sents_a[0] if sents_a else sents_b[0]
                present_ent = ent_a if sents_a else ent_b
                st_p, rsn_p = _check_predicate_support_on_sentence(fold_vi(plan.predicate or plan.query), present_s.text)
                if st_p == "REFUTE":
                    lead = (
                        f"**Không.** Riêng {present_ent} không thỏa mãn điều kiện ({rsn_p}) `[{present_s.citation_index}]`."
                        if plan.is_vi
                        else f"**No.** {present_ent} does not satisfy the condition ({rsn_p}) `[{present_s.citation_index}]`."
                    )
                    return ClaimVerificationResult(
                        handled=True,
                        verdict="NO",
                        lead_answer=lead,
                        derivation=f"3-state conjunction: {present_ent}=REFUTE -> NO",
                        claims=[{"entity": present_ent, "status": "REFUTE", "reason": rsn_p}],
                        executor_used="3state_conjunction_refute",
                    )
            res.handled = True
            res.verdict = "UNKNOWN"
            res.abstain_missing_entity = True
            res.missing_entities = missing
            res.executor_used = "missing_entity_abstention"
            return res

        # --- Case 1: Generic Same-Attribute Comparison (domain-agnostic hyphenated-modifier match, e.g. X-level vs Y-level) ---
        if use_relation_executor and plan.comparison_op == "same" and sents_a and sents_b:
            m_a = re.search(r"\b([a-z]+-(?:level|class|tier|grade|type))\b", fold_vi(sents_a[0].text))
            m_b = re.search(r"\b([a-z]+-(?:level|class|tier|grade|type))\b", fold_vi(sents_b[0].text))
            if m_a and m_b:
                va, vb = m_a.group(1), m_b.group(1)
                is_same = va == vb
                verdict = "YES" if is_same else "NO"
                if plan.is_vi:
                    lead = f"**{'Có' if is_same else 'Không'}.** {ent_a} thuộc `{va}` `[{sents_a[0].citation_index}]`, trong khi {ent_b} thuộc `{vb}` `[{sents_b[0].citation_index}]`."
                else:
                    lead = f"**{'Yes' if is_same else 'No'}.** {ent_a} is `{va}` `[{sents_a[0].citation_index}]`, whereas {ent_b} is `{vb}` `[{sents_b[0].citation_index}]`."
                return ClaimVerificationResult(
                    handled=True,
                    verdict=verdict,
                    lead_answer=lead,
                    derivation=f"typed_category_compare: {va} {'==' if is_same else '!='} {vb}",
                    claims=[
                        {"entity": ent_a, "value": va, "sentence_id": sents_a[0].sentence_id},
                        {"entity": ent_b, "value": vb, "sentence_id": sents_b[0].sentence_id},
                    ],
                    final_origin="typed_executor",
                    executor_used="typed_category_compare",
                )

        # --- Case 2: Typed Numeric / Year Comparison ("Who is older, A or B?", "Is Stanford older than VCU?", "Alpha-1 vs Beta-2") ---
        if use_relation_executor and plan.comparison_op in ("older", "newer", "higher", "lower") and sents_a and sents_b:
            if plan.comparison_op in ("older", "newer"):
                ya, sa_yr = None, sents_a[0]
                for sx in sents_a:
                    ya = _extract_primary_year(_scope_sentence_for_entity(ent_a, ent_b, sx.text), plan.role_cues)
                    if ya is not None:
                        sa_yr = sx
                        break
                yb, sb_yr = None, sents_b[0]
                for sx in sents_b:
                    yb = _extract_primary_year(_scope_sentence_for_entity(ent_b, ent_a, sx.text), plan.role_cues)
                    if yb is not None:
                        sb_yr = sx
                        break
                if ya is not None and yb is not None:
                    if ya == yb:
                        if plan.is_binary_comparative:
                            lead = (
                                f"**Không.** {ent_a} ({ya}) `[{sa_yr.citation_index}]` bằng năm với {ent_b} ({yb}) `[{sb_yr.citation_index}]`."
                                if plan.is_vi
                                else f"**No.** {ent_a} ({ya}) `[{sa_yr.citation_index}]` and {ent_b} ({yb}) `[{sb_yr.citation_index}]` are from the same year."
                            )
                            return ClaimVerificationResult(
                                handled=True,
                                verdict="NO",
                                lead_answer=lead,
                                derivation=f"typed_year_tie: {ent_a}={ya}, {ent_b}={yb}, op={plan.comparison_op}",
                                comparison_winner="",
                                executor_used="typed_year_tie",
                            )
                        lead = (
                            f"**Cùng năm ({ya}):** {ent_a} `[{sa_yr.citation_index}]` và {ent_b} `[{sb_yr.citation_index}]` đều gắn với năm {ya}."
                            if plan.is_vi
                            else f"**Equal ({ya}):** Both {ent_a} `[{sa_yr.citation_index}]` and {ent_b} `[{sb_yr.citation_index}]` are from {ya}."
                        )
                        return ClaimVerificationResult(
                            handled=True,
                            verdict="",
                            lead_answer=lead,
                            derivation=f"typed_year_tie: {ent_a}={ya}, {ent_b}={yb}",
                            comparison_winner="",
                            executor_used="typed_year_tie",
                        )
                    # "older" / "earlier" => smaller year wins!
                    a_wins = (ya < yb) if plan.comparison_op == "older" else (ya > yb)
                    winner, w_year = (ent_a, ya) if a_wins else (ent_b, yb)
                    loser, l_year = (ent_b, yb) if a_wins else (ent_a, ya)
                    if plan.is_binary_comparative:
                        verdict = "YES" if a_wins else "NO"
                        if plan.is_vi:
                            lead = f"**{'Có' if a_wins else 'Không'}.** {ent_a} ({ya}) `[{sa_yr.citation_index}]` {'sớm hơn' if ya < yb else 'muộn hơn'} {ent_b} ({yb}) `[{sb_yr.citation_index}]`."
                        else:
                            lead = f"**{'Yes' if a_wins else 'No'}.** {ent_a} ({ya}) `[{sa_yr.citation_index}]` vs {ent_b} ({yb}) `[{sb_yr.citation_index}]` — {winner} is {'older/earlier' if plan.comparison_op == 'older' else 'newer/later'}."
                        return ClaimVerificationResult(
                            handled=True,
                            verdict=verdict,
                            lead_answer=lead,
                            derivation=f"typed_year_compare: {ent_a}={ya}, {ent_b}={yb}, op={plan.comparison_op}",
                            comparison_winner=winner,
                            executor_used="typed_year_compare",
                        )
                    else:
                        if plan.is_vi:
                            rel_vi = "sớm hơn/lớn tuổi hơn" if plan.comparison_op == "older" else "mới hơn/trẻ hơn"
                            lead = f"**{winner}** ({w_year}) `[{sa_yr.citation_index if a_wins else sb_yr.citation_index}]` {rel_vi} so với **{loser}** ({l_year}) `[{sb_yr.citation_index if a_wins else sa_yr.citation_index}]`."
                        else:
                            lead = f"**{winner}** ({w_year}) `[{sa_yr.citation_index if a_wins else sb_yr.citation_index}]` — compared to **{loser}** ({l_year}) `[{sb_yr.citation_index if a_wins else sa_yr.citation_index}]`."
                        return ClaimVerificationResult(
                            handled=True,
                            verdict="",
                            lead_answer=lead,
                            derivation=f"typed_year_compare: {ent_a}={ya}, {ent_b}={yb}, winner={winner}",
                            comparison_winner=winner,
                            executor_used="typed_year_compare",
                        )
            else:
                # Scan localized sentences for each entity to find the exact attribute-bound value
                na, sa_hit = None, sents_a[0]
                for sx in sents_a:
                    na = _extract_typed_number(_scope_sentence_for_entity(ent_a, ent_b, sx.text), plan.folded)
                    if na is not None:
                        sa_hit = sx
                        break
                nb, sb_hit = None, sents_b[0]
                for sx in sents_b:
                    nb = _extract_typed_number(_scope_sentence_for_entity(ent_b, ent_a, sx.text), plan.folded)
                    if nb is not None:
                        sb_hit = sx
                        break
                if na is not None and nb is not None:
                    va, _ua, sa_surf = na
                    vb, _ub, sb_surf = nb
                    # Strict same-dimension guard (never compare 42 MB memory against 9.2 ms time!)
                    from webapp.reasoning.fact_graph import _UNIT_TO_DIM

                    dim_a = _UNIT_TO_DIM.get(_ua, _ua)
                    dim_b = _UNIT_TO_DIM.get(_ub, _ub)
                    if dim_a != dim_b:
                        na = nb = None
                if na is not None and nb is not None:
                    va, _ua, sa_surf = na
                    vb, _ub, sb_surf = nb
                    if abs(va - vb) <= 1e-6 * max(abs(va), abs(vb), 1e-12):
                        if plan.is_binary_comparative:
                            lead = (
                                f"**Không.** {ent_a} (`{sa_surf}`) `[{sa_hit.citation_index}]` bằng {ent_b} (`{sb_surf}`) `[{sb_hit.citation_index}]`."
                                if plan.is_vi
                                else f"**No.** {ent_a} (`{sa_surf}`) `[{sa_hit.citation_index}]` equals {ent_b} (`{sb_surf}`) `[{sb_hit.citation_index}]`."
                            )
                            return ClaimVerificationResult(
                                handled=True,
                                verdict="NO",
                                lead_answer=lead,
                                derivation=f"typed_number_tie: {ent_a}={va}, {ent_b}={vb}, op={plan.comparison_op}",
                                comparison_winner="",
                                executor_used="typed_number_tie",
                            )
                        lead = (
                            f"**Bằng nhau:** {ent_a} (`{sa_surf}`) `[{sa_hit.citation_index}]` = {ent_b} (`{sb_surf}`) `[{sb_hit.citation_index}]`."
                            if plan.is_vi
                            else f"**Equal:** {ent_a} (`{sa_surf}`) `[{sa_hit.citation_index}]` = {ent_b} (`{sb_surf}`) `[{sb_hit.citation_index}]`."
                        )
                        return ClaimVerificationResult(
                            handled=True,
                            verdict="",
                            lead_answer=lead,
                            derivation=f"typed_number_tie: {ent_a}={va}, {ent_b}={vb}",
                            comparison_winner="",
                            executor_used="typed_number_tie",
                        )
                    # "faster" in latency/time/charging means LOWER ms/s/minutes; in speed means HIGHER km/h!
                    # Symmetric handling for "slower"/"chậm hơn".
                    eff_op = plan.comparison_op
                    if ("faster" in plan.folded or "nhanh hon" in plan.folded):
                        if _ua in ("km/h", "m/s") or any(k in plan.folded for k in ("speed", "van toc", "toc do")):
                            eff_op = "higher"
                        elif _ua in ("ms", "ns", "s", "seconds", "giay", "minutes", "phut") or any(k in plan.folded for k in ("latency", "do tre", "charge", "sac", "thoi gian", "phan hoi")):
                            eff_op = "lower"
                    elif ("slower" in plan.folded or "cham hon" in plan.folded):
                        if _ua in ("km/h", "m/s") or any(k in plan.folded for k in ("speed", "van toc", "toc do")):
                            eff_op = "lower"
                        elif _ua in ("ms", "ns", "s", "seconds", "giay", "minutes", "phut") or any(k in plan.folded for k in ("latency", "do tre", "charge", "sac", "thoi gian", "phan hoi")):
                            eff_op = "higher"
                    a_wins = (va > vb) if eff_op == "higher" else (va < vb)
                    winner, w_surf = (ent_a, sa_surf) if a_wins else (ent_b, sb_surf)
                    loser, l_surf = (ent_b, sb_surf) if a_wins else (ent_a, sa_surf)
                    if plan.is_binary_comparative:
                        verdict = "YES" if a_wins else "NO"
                        lead = (
                            f"**{'Có' if a_wins else 'Không'}.** {ent_a} đạt `{sa_surf}` `[{sa_hit.citation_index}]`, còn {ent_b} đạt `{sb_surf}` `[{sb_hit.citation_index}]`."
                            if plan.is_vi
                            else f"**{'Yes' if a_wins else 'No'}.** {ent_a} is `{sa_surf}` `[{sa_hit.citation_index}]` vs {ent_b} `{sb_surf}` `[{sb_hit.citation_index}]`."
                        )
                        return ClaimVerificationResult(
                            handled=True,
                            verdict=verdict,
                            lead_answer=lead,
                            derivation=f"typed_number_compare: {ent_a}={va}, {ent_b}={vb}, op={eff_op}",
                            comparison_winner=winner,
                            executor_used="typed_number_compare",
                        )
                    else:
                        lead = (
                            f"**{winner}** (`{w_surf}`) `[{sa_hit.citation_index if a_wins else sb_hit.citation_index}]` {'cao hơn' if eff_op == 'higher' else 'thấp hơn'} **{loser}** (`{l_surf}`) `[{sb_hit.citation_index if a_wins else sa_hit.citation_index}]`."
                            if plan.is_vi
                            else f"**{winner}** (`{w_surf}`) `[{sa_hit.citation_index if a_wins else sb_hit.citation_index}]` vs **{loser}** (`{l_surf}`) `[{sb_hit.citation_index if a_wins else sa_hit.citation_index}]`."
                        )
                        return ClaimVerificationResult(
                            handled=True,
                            verdict="",
                            lead_answer=lead,
                            derivation=f"typed_number_compare: {ent_a}={va}, {ent_b}={vb}, winner={winner}",
                            comparison_winner=winner,
                            executor_used="typed_number_compare",
                        )

        # --- Case 3: Dual-Entity Conjunction ("Are A and B both <P>?" / "Cả A và B đều <P>?") ---
        if plan.is_conjunction_both and sents_a and sents_b:
            pred_f = fold_vi(plan.predicate or plan.query)
            scoped_a = _scope_sentence_for_entity(ent_a, ent_b, sents_a[0].text)
            scoped_b = _scope_sentence_for_entity(ent_b, ent_a, sents_b[0].text)
            st_a, rsn_a = _check_predicate_support_on_sentence(pred_f, scoped_a, plan.predicate or plan.query) if use_relation_executor else ("UNKNOWN", "")
            st_b, rsn_b = _check_predicate_support_on_sentence(pred_f, scoped_b, plan.predicate or plan.query) if use_relation_executor else ("UNKNOWN", "")

            # Corroborate/resolve UNKNOWN sides using Head 6 v6 (Cross-Attn Clause NLI) or legacy Head 6
            h6_env_on = os.environ.get("USE_HEAD6_POLARITY", "1").strip().lower() not in ("0", "false", "no", "off")
            h6_v6_on = os.environ.get("USE_HEAD6_V6", "1").strip().lower() not in ("0", "false", "no", "off")
            h6_used = False
            h6_decided = False
            h6_origin = "head6_neural"
            h6_probs_last: Dict[str, float] = {}
            h6_lbl_last = ""
            h6_conf_last = 0.0
            if h6_env_on and ((h6_v6_on and head7_rt is not None) or head6_rt is not None) and (st_a == "UNKNOWN" or st_b == "UNKNOWN"):
                claim_pairs: List[Tuple[str, str]] = []
                claim_slots: List[int] = []
                if st_a == "UNKNOWN":
                    claim_pairs.append((f"{ent_a} {plan.predicate}".strip(), scoped_a))
                    claim_slots.append(0)
                if st_b == "UNKNOWN":
                    claim_pairs.append((f"{ent_b} {plan.predicate}".strip(), scoped_b))
                    claim_slots.append(1)
                try:
                    pol_list: List[Tuple[str, float, Dict[str, float]]] = []
                    if h6_v6_on and head7_rt is not None and hasattr(head7_rt, "verify_and_extract_batch"):
                        for q_c, ev_c in claim_pairs:
                            v8_out = head7_rt.verify_and_extract_batch(q_c, [ev_c], run_span=False, run_nli=True)
                            nli_d = (v8_out[0].get("nli") or {}) if v8_out else {}
                            pol_list.append((str(nli_d.get("label") or "NEUTRAL"), float(nli_d.get("confidence") or 0.0), dict(nli_d.get("probs") or {})))
                        h6_origin = "head6_v6_neural"
                    elif head6_rt is not None:
                        pol_list = (
                            head6_rt.predict_polarity_batch(claim_pairs)
                            if hasattr(head6_rt, "predict_polarity_batch")
                            else [head6_rt.predict_polarity(q_c, ev_c) for q_c, ev_c in claim_pairs]
                        )
                    h6_used = bool(pol_list)
                    th = 0.52 if h6_origin == "head6_v6_neural" else float(getattr(getattr(head6_rt, "heads", None), "polarity_threshold", 0.55) or 0.55)
                    for slot, (lbl, conf, probs) in zip(claim_slots, pol_list):
                        h6_probs_last = probs
                        h6_lbl_last = str(lbl)
                        h6_conf_last = float(conf)
                        if float(conf) >= th:
                            mapped = "SUPPORT" if lbl == "YES" else ("REFUTE" if lbl == "NO" else "UNKNOWN")
                            if mapped != "UNKNOWN":
                                h6_decided = True
                            if slot == 0:
                                st_a, rsn_a = mapped, f"Head 6 ({lbl} {conf:.2f})"
                            else:
                                st_b, rsn_b = mapped, f"Head 6 ({lbl} {conf:.2f})"
                except Exception:
                    pass

            # Strict 3-state Conjunction Truth Table
            if st_a == "SUPPORT" and st_b == "SUPPORT":
                verdict = "YES"
            elif st_a == "REFUTE" or st_b == "REFUTE":
                verdict = "NO"
            else:
                verdict = "UNKNOWN"

            if verdict in ("YES", "NO"):
                prefix = ("**Có.** " if verdict == "YES" else "**Không.** ") if plan.is_vi else ("**Yes.** " if verdict == "YES" else "**No.** ")
                detail = (
                    f"{ent_a}: {rsn_a or st_a} `[{sents_a[0].citation_index}]`; "
                    f"{ent_b}: {rsn_b or st_b} `[{sents_b[0].citation_index}]`."
                )
                return ClaimVerificationResult(
                    handled=True,
                    verdict=verdict,
                    lead_answer=prefix + detail,
                    derivation=f"3state_conjunction: A={st_a}, B={st_b} -> {verdict}",
                    claims=[
                        {"entity": ent_a, "status": st_a, "reason": rsn_a, "sentence_id": sents_a[0].sentence_id},
                        {"entity": ent_b, "status": st_b, "reason": rsn_b, "sentence_id": sents_b[0].sentence_id},
                    ],
                    head6_attempted=h6_used,
                    head6_raw_label=h6_lbl_last,
                    head6_raw_conf=round(h6_conf_last, 4),
                    head6_raw_probs=h6_probs_last,
                    head6_decided=h6_decided,
                    head6_corroborated=False,
                    head6_influenced=h6_decided,
                    final_origin="head6_neural" if h6_decided else "typed_executor",
                    executor_used="3state_conjunction",
                )
            elif sents_a[0].sentence_id != sents_b[0].sentence_id:
                return ClaimVerificationResult(
                    handled=False,
                    verdict="UNKNOWN",
                    derivation=f"3state_conjunction_unknown: A={st_a}, B={st_b}",
                    head6_attempted=h6_used,
                    head6_raw_label=h6_lbl_last,
                    head6_raw_conf=round(h6_conf_last, 4),
                    head6_raw_probs=h6_probs_last,
                )

    # --- Case 4: Single-Entity Binary Question (Atomic Clause Scoping + Head 6 Verification) ---
    if plan.answer_type == "binary" and chain:
        top_sent = chain[0]
        q_fold = plan.folded
        # Distinguish Vietnamese yes/no question marker "... không?" from negation inside predicate
        q_pred_only = re.sub(r"\b(?:dung|phai)?\s*khong\s*\??$", "", q_fold).strip()
        q_has_neg = bool(re.search(r"\b(without|never|not|khong duoc|khong ho tro)\b", q_pred_only))

        # Select the atomic clause matching the queried predicate (prevents mixed-clause false NO!)
        target_clause = _select_predicate_clause(q_pred_only, top_sent.text)
        ev_focus = target_clause if len(target_clause) >= 16 else " ".join(s.text for s in chain[:2])
        ev_fold = fold_vi(target_clause)
        ev_has_neg = bool(_EN_NEG_RE.search(target_clause)) or bool(_VI_NEG_RE.search(ev_fold))

        # Run Head 6 v6 (Cross-Attn Clause NLI) or legacy Head 6 on focused predicate clause
        h6_env_on = os.environ.get("USE_HEAD6_POLARITY", "1").strip().lower() not in ("0", "false", "no", "off")
        h6_v6_on = os.environ.get("USE_HEAD6_V6", "1").strip().lower() not in ("0", "false", "no", "off")
        h6_label, h6_conf, h6_probs = "NEUTRAL", 0.0, {}
        h6_attempted = False
        h6_origin = "head6_neural"
        if h6_env_on and h6_v6_on and head7_rt is not None and hasattr(head7_rt, "verify_and_extract_batch"):
            try:
                v8_nli = head7_rt.verify_and_extract_batch(plan.query, [ev_focus], run_span=False, run_nli=True)
                if v8_nli and v8_nli[0].get("nli"):
                    nd = v8_nli[0]["nli"]
                    h6_label = str(nd.get("label") or "NEUTRAL")
                    h6_conf = float(nd.get("confidence") or 0.0)
                    h6_probs = dict(nd.get("probs") or {})
                    h6_attempted = True
                    h6_origin = "head6_v6_neural"
            except Exception:
                pass
        elif h6_env_on and head6_rt is not None and hasattr(head6_rt, "predict_polarity"):
            try:
                h6_label, h6_conf, h6_probs = head6_rt.predict_polarity(plan.query, ev_focus)
                h6_attempted = True
            except Exception:
                pass

        # Deterministic clause-scoped verification (numeric contradiction + scoped negation alignment)
        q_toks = content_tokens(q_pred_only)
        s_toks = content_tokens(target_clause)
        full_s_toks = content_tokens(top_sent.text)
        tok_cov = len(q_toks & full_s_toks) / max(1, len(q_toks))
        clause_cov = len(q_toks & s_toks) / max(1, len(q_toks))

        final_verdict = ""
        exec_name = ""
        h6_decided = False
        h6_corroborated = False
        final_origin = ""

        if use_relation_executor and (tok_cov >= 0.42 or clause_cov >= 0.38):
            q_typed_nums = re.findall(
                r"(\d+(?:[.,]\d+)?)\s*(%|gb|mb|tb|ms|w|kw|mmhg|nam|tin chi|diem|ty dong|trieu dong)?",
                q_pred_only,
            )
            num_contradiction = False
            for qn_raw, qn_unit in q_typed_nums:
                qn_unit_c = (qn_unit or "").strip()
                if not qn_unit_c:
                    continue
                ev_same_unit = re.findall(rf"(-?\d+(?:[.,]\d+)?)\s*{re.escape(qn_unit_c)}(?![a-z/])", ev_fold)
                if not ev_same_unit:
                    continue
                qv = float(qn_raw.replace(",", "."))
                ev_vals = [float(x.replace(",", ".")) for x in ev_same_unit]
                is_at_least = bool(re.search(rf"(?:tu|at least|>=)\s*{re.escape(ev_same_unit[0])}", ev_fold))
                is_below = bool(re.search(rf"(?:duoi|under|below|<)\s*{re.escape(ev_same_unit[0])}", ev_fold))
                if is_at_least and qv >= ev_vals[0]:
                    continue
                if is_below and qv <= ev_vals[0]:
                    continue
                if not any(abs(ev_v - qv) <= 1e-6 * max(abs(ev_v), abs(qv), 1e-12) for ev_v in ev_vals):
                    num_contradiction = True
                    break

            if num_contradiction:
                final_verdict = "NO"
                exec_name = "numeric_contradiction_refute"
                final_origin = "typed_executor"
            elif ev_has_neg and not q_has_neg:
                final_verdict = "NO"
                exec_name = "clause_negation_refute"
                final_origin = "typed_executor"
            elif ev_has_neg and q_has_neg:
                final_verdict = "YES"
                exec_name = "clause_negation_aligned_yes"
                final_origin = "typed_executor"
            elif not ev_has_neg and not q_has_neg and tok_cov >= 0.55:
                final_verdict = "YES"
                exec_name = "clause_entailment_overlap_yes"
                final_origin = "typed_executor"

        # Strictly separate causal Head 6 decision vs passive corroboration (zero credit inflation!)
        th = 0.52 if h6_origin == "head6_v6_neural" else (
            float(getattr(getattr(head6_rt, "heads", None), "polarity_threshold", 0.55) or 0.55) if head6_rt else 0.55
        )
        if not final_verdict and h6_attempted and h6_label in ("YES", "NO") and float(h6_conf) >= th:
            final_verdict = h6_label
            h6_decided = True
            exec_name = h6_origin
            final_origin = h6_origin
        elif final_verdict and h6_attempted and h6_label == final_verdict:
            h6_corroborated = True

        if final_verdict in ("YES", "NO"):
            prefix = ("**Có.** " if final_verdict == "YES" else "**Không.** ") if plan.is_vi else ("**Yes.** " if final_verdict == "YES" else "**No.** ")
            return ClaimVerificationResult(
                handled=True,
                verdict=final_verdict,
                lead_answer=f"{prefix}{top_sent.text} `[{top_sent.citation_index}]`",
                derivation=f"single_binary ({exec_name}, tok_cov={tok_cov:.2f}, h6={h6_label}:{h6_conf:.2f})",
                claims=[{"entity": plan.query[:60], "status": "SUPPORT" if final_verdict == "YES" else "REFUTE", "sentence_id": top_sent.sentence_id}],
                head6_attempted=h6_attempted,
                head6_raw_label=str(h6_label),
                head6_raw_conf=round(float(h6_conf), 4),
                head6_raw_probs=h6_probs,
                head6_decided=h6_decided,
                head6_corroborated=h6_corroborated,
                head6_influenced=h6_decided,
                final_origin=final_origin,
                executor_used=exec_name,
            )

    return res
