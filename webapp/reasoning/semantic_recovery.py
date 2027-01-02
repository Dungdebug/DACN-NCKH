"""
Offline Bidirectional VI/EN Semantic & Paraphrase Recovery Helpers (Struct-HOPE).

100% local, deterministic, zero external API/LLM/pretrained models.
Toggleable via `USE_SEMANTIC_RECOVERY` (default `"1"`; set `"0"` for exact baseline ablation).

Design invariants:
  1. Unifies the project's existing domain-agnostic measurement, qualifier, and relational
     synonym concepts (from `evidence_verifier.py`, `relational_qa.py`, `lead_answer.py`,
     `fact_graph.py`) into bidirectional VI<->EN / VI<->VI / EN<->EN equivalence groups.
  2. Never merges distinct physical dimensions or opposite polarities
     (e.g., `power` != `energy_capacity`; `accuracy` != `error_rate`;
     `latency` != `charging_time` != `warranty` != `inspection_interval`;
     `maximum` != `minimum`; `required` != `prohibited`).
  3. Enforces unbridged entity/subject anchor fidelity (`unbridged_cov >= 0.50` + diacritic
     consistency on unbridged Vietnamese words) so synonym bridging can NEVER rescue an
     unrelated entity, wrong version, or out-of-scope topic.
"""

from __future__ import annotations

import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")
_VI_DIAC_RE = re.compile(r"[đăâêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]")


def is_semantic_recovery_enabled() -> bool:
    """Single ablation toggle for offline paraphrase/synonym recovery (default ON)."""
    raw = os.environ.get("USE_SEMANTIC_RECOVERY", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _fold(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s.lower()).strip()


def _phrase_in_text(phrase: str, folded_text: str, token_set: Set[str], raw_low: str) -> bool:
    if not phrase:
        return False
    if phrase.startswith("re:"):
        return bool(re.search(phrase[3:], raw_low))
    if any(sym in phrase for sym in ("%", "/", "°")):
        return phrase in raw_low or phrase in folded_text
    if " " in phrase:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", folded_text))
    return phrase in token_set


# Tuple schema: (concept_id, phrase_variants, unit_markers_optional, bm25_expansion_terms)
# Strictly domain-agnostic physical, engineering, computing, and organizational concepts.
_CONCEPT_GROUPS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    # --- Physical & engineering measurements (dimension-isolated!) ---
    (
        "power",
        (
            "cong suat", "dien nang tieu thu", "tieu thu dien", "ton dien", "muc tieu thu dien",
            "power draw", "power consumption", "power rating", "power usage", "power", "wattage", "watts",
        ),
        ("kw", "mw", "gw", r"re:\b\d+(?:[.,]\d+)?\s*w\b"),
        ("cong", "suat", "power", "watt", "kw", "mw"),
    ),
    (
        "energy_capacity",
        (
            "dung luong pin", "dung luong nang luong", "nang luong luu tru", "kha nang luu tru dien",
            "muc luu tru", "battery capacity", "energy capacity", "storage capacity", "energy",
        ),
        ("kwh", "mwh", "gwh", "wh"),
        ("nang", "luong", "capacity", "energy", "kwh", "wh"),
    ),
    (
        "energy_density",
        ("mat do nang luong", "energy density", "specific energy"),
        ("wh/kg",),
        ("density", "wh/kg", "mat", "nang", "luong"),
    ),
    (
        "latency",
        (
            "do tre", "thoi gian phan hoi", "thoi gian dap ung", "thoi gian suy luan", "tre phan hoi",
            "latency", "response time", "inference time", "inference latency", "delay", "turnaround",
        ),
        ("ms", "ns", "microseconds"),
        ("tre", "latency", "response", "inference", "ms"),
    ),
    (
        "charging_time",
        (
            "thoi gian sac", "sac day", "mat bao lau de sac", "thoi luong sac",
            "charging time", "charge time", "recharge time", "full charge",
        ),
        (),
        ("sac", "charge", "charging"),
    ),
    (
        "inspection_interval",
        (
            "chu ky kiem dinh", "kiem dinh dinh ky", "chu ky bao duong", "dinh ky kiem tra",
            "inspection interval", "calibration interval", "maintenance interval",
        ),
        (),
        ("kiem", "dinh", "inspection", "calibration", "interval"),
    ),
    (
        "warranty",
        ("thoi han bao hanh", "bao hanh", "warranty", "warranty period", "guarantee period"),
        (),
        ("bao", "hanh", "warranty"),
    ),
    (
        "lifespan_cycles",
        (
            "tuoi tho", "chu ky sac xa", "chu ky nap xa", "so chu ky", "vong doi",
            "lifespan", "lifetime", "cycle life", "full cycles", "cycles", "endurance",
        ),
        ("cycles",),
        ("tuoi", "tho", "cycles", "lifespan"),
    ),
    (
        "memory",
        (
            "bo nho", "dung luong ram", "dung luong bo nho", "vram", "ram",
            "memory footprint", "memory usage", "memory", "ram footprint",
        ),
        ("mb", "gb", "tb"),
        ("bo", "nho", "memory", "ram", "vram", "mb", "gb"),
    ),
    (
        "bandwidth_throughput",
        (
            "bang thong", "thong luong", "luu luong xu ly", "toc do truyen", "so yeu cau moi giay",
            "bandwidth", "throughput", "data rate", "transfer rate", "requests per second",
        ),
        ("gbps", "mbps"),
        ("bang", "thong", "luong", "bandwidth", "throughput", "gbps", "mbps"),
    ),
    (
        "frequency",
        ("tan so", "xung nhip", "nhip xung", "frequency", "clock rate", "clock speed"),
        ("hz", "khz", "mhz", "ghz"),
        ("frequency", "clock", "mhz", "ghz", "khz"),
    ),
    (
        "speed",
        (
            "van toc", "toc do di chuyen", "toc do chay", "toc do bay", "toc do",
            "speed", "velocity", "cruise speed", "top speed", "how fast",
        ),
        ("km/h", "m/s"),
        ("van", "toc", "speed", "velocity", "km/h"),
    ),
    (
        "depth",
        ("do sau", "lan sau", "muc sau", "depth", "diving depth", "how deep", "submersion"),
        (),
        ("sau", "depth", "meters"),
    ),
    (
        "altitude",
        ("do cao", "quy dao", "cao do", "altitude", "orbit", "orbital height", "elevation", "how high"),
        (),
        ("cao", "quy", "dao", "altitude", "orbit"),
    ),
    (
        "mass_payload",
        (
            "khoi luong", "trong luong", "can nang", "tai trong", "suc nang", "muc nang", "nang bao nhieu",
            "mass", "weight", "weighs", "payload", "lifting capacity", "lift capacity", "load capacity",
        ),
        ("kg", r"re:\b\d+(?:[.,]\d+)?\s*(?:tấn|tons?)\b"),
        ("khoi", "luong", "tai", "trong", "mass", "weight", "payload", "kg"),
    ),
    (
        "temperature",
        (
            "nhiet do", "muc nhiet", "do lanh", "do nong", "lanh den muc", "nong den muc",
            "temperature", "thermal", "operating temp", "how cold", "how hot",
        ),
        ("°c", "°f", r"re:\b\d+(?:[.,]\d+)?\s*mk\b", r"re:\bđộ\s*[cf]\b"),
        ("nhiet", "temperature", "thermal", "mk"),
    ),
    (
        "carbon_emission",
        (
            "phat thai", "khi thai", "luong cacbon", "cuong do carbon", "he so phat thai",
            "carbon intensity", "carbon emission", "emissions", "emission", "co2",
        ),
        ("gco2/kwh",),
        ("phat", "thai", "carbon", "emission", "gco2/kwh"),
    ),
    (
        "accuracy",
        (
            "do chinh xac", "chinh xac", "muc chinh xac",
            "accuracy", "precision", "recall", "f1", "pass rate", "success rate",
        ),
        (),
        ("chinh", "xac", "accuracy", "precision", "f1"),
    ),
    (
        "efficiency",
        ("hieu suat", "hieu nang chuyen doi", "efficiency", "conversion efficiency"),
        (),
        ("hieu", "suat", "efficiency"),
    ),
    (
        "error_rate",
        (
            "ty le loi", "ti le loi", "sai so", "muc sai lech", "hao phi",
            "error rate", "failure rate", "fail rate", "defect rate", "loss rate",
        ),
        (),
        ("sai", "loi", "error", "failure", "defect"),
    ),
    (
        "credits",
        ("tin chi", "so tin chi", "khoi luong hoc tap", "credits", "credit hours"),
        (),
        ("tin", "chi", "credits"),
    ),
    (
        "monetary_cost",
        (
            "gia ban", "gia mua", "chi phi", "hoc phi", "le phi", "han muc", "doanh thu", "loi nhuan", "tro cap", "hoc bong",
            "price", "cost", "fee", "tuition", "stipend", "revenue", "profit", "budget", "funding",
        ),
        (),
        ("chi", "phi", "gia", "cost", "price", "fee"),
    ),
    # --- Organizational / operational roles & verbs (polarity-safe) ---
    (
        "role_lead_author",
        (
            "tac gia", "nguoi phat trien", "truong nhom", "phu trach", "quan ly", "dieu phoi", "dan dat", "chi dao",
            "author", "authored", "leads", "led by", "directs", "directed by", "manages", "managed by",
            "oversees", "in charge of", "responsible for", "developed by", "develops", "designs", "designed by",
        ),
        (),
        ("phu", "trach", "quan", "ly", "manages", "directs", "leads", "author"),
    ),
    (
        "role_operate",
        ("van hanh", "khai thac", "dieu hanh", "operates", "operated by", "operator", "runs"),
        (),
        ("van", "hanh", "operates", "operator"),
    ),
    (
        "role_maintain",
        ("bao tri", "bao duong", "sua chua", "maintains", "maintained by", "services", "serviced by", "maintenance"),
        (),
        ("bao", "tri", "duong", "maintains", "maintenance"),
    ),
    (
        "role_inspect",
        ("kiem tra", "kiem dinh", "giam sat", "tham dinh", "inspects", "inspected by", "audits", "checks"),
        (),
        ("kiem", "tra", "inspects", "audits"),
    ),
    (
        "role_manufacture",
        ("san xuat", "che tao", "gia cong", "manufactures", "manufactured by", "produces", "built by", "manufacturer"),
        (),
        ("san", "xuat", "manufactures", "produces"),
    ),
    (
        "rel_uses_deploy",
        (
            "su dung", "trang bi", "lap dat", "trien khai", "tich hop", "ap dung", "chay tren",
            "uses", "used by", "deploys", "deployed", "equipped with", "installs", "installed", "runs on",
        ),
        (),
        ("dung", "trang", "uses", "equipped", "deployed"),
    ),
    (
        "rel_supports",
        (
            "ho tro", "tuong thich", "cho phep", "dap ung", "tinh nang",
            "supports", "support", "compatible", "enables", "provides", "offers", "accelerates",
        ),
        (),
        ("tro", "supports", "compatible"),
    ),
    (
        "rel_requires",
        (
            "yeu cau", "doi hoi", "bat buoc", "can co", "dieu kien",
            "requires", "required", "mandatory", "must", "prerequisite", "needs",
        ),
        (),
        ("yeu", "cau", "bat", "buoc", "requires", "mandatory"),
    ),
    (
        "rel_prohibits",
        (
            "nghiem cam", "khong duoc phep", r"re:\bbị\s+cấm\b",
            "prohibits", "prohibited", "forbidden", "banned", "disallowed", "must not",
        ),
        (),
        ("nghiem", "prohibited", "forbidden"),
    ),
    (
        "rel_location",
        (
            "dat tai", "nam tai", "nam o", "tru so", "toa lac", "dia diem", "dong tai",
            "located", "based in", "stationed", "headquarters", "headquartered", "situated",
        ),
        (),
        ("tru", "located", "based", "headquarters"),
    ),
    (
        "rel_founded",
        (
            "thanh lap", "ra doi", "khoi cong", "ra mat", "cong bo", "phat hanh",
            "founded", "established", "formed", "launched", "released", "introduced",
        ),
        (),
        ("thanh", "lap", "founded", "established", "launched"),
    ),
    (
        "mode_offline",
        ("ngoai tuyen", "khong can mang", "cuc bo", "tai cho", "offline", "air-gapped", "air gap", "on-device", "local-only"),
        (),
        ("ngoai", "tuyen", "offline", "local"),
    ),
    # --- Qualifiers (strictly split max vs min!) ---
    (
        "qual_max",
        ("toi da", "cuc dai", "cao nhat", "lon nhat", "lon toi da", "maximum", "max", "peak", "upper limit", "cap"),
        (),
        ("maximum", "peak", "cuc", "dai"),
    ),
    (
        "qual_min",
        ("toi thieu", "cuc tieu", "thap nhat", "nho nhat", "it nhat", "minimum", "min", "at least", "lower bound"),
        (),
        ("thieu", "minimum", "cuc", "tieu"),
    ),
)


def expand_concept_terms(query: str, *, max_terms: int = 8) -> List[str]:
    """
    Returns secondary-weight concept-equivalent terms (VI<->EN / VI<->VI / EN<->EN) for BM25
    recall of paraphrased queries, strictly excluding tokens already present in `query`.
    """
    if not query or not is_semantic_recovery_enabled():
        return []
    q_fold = _fold(query)
    q_low = query.lower()
    q_toks = set(_WORD_RE.findall(q_fold))
    if not q_toks:
        return []

    out: List[str] = []
    seen: Set[str] = set(q_toks)
    for _cid, phrases, _units, exp_terms in _CONCEPT_GROUPS:
        if any(_phrase_in_text(ph, q_fold, q_toks, q_low) for ph in phrases):
            for t in exp_terms:
                if t not in seen and (len(t) >= 2 or t.isdigit()):
                    seen.add(t)
                    out.append(t)
                    if len(out) >= max_terms:
                        return out
    return out


def compute_concept_bridge_hits(
    query: str,
    passage_text: str,
    q_content_set: Set[str],
    c_token_set: Set[str],
) -> Tuple[Set[str], List[str]]:
    """
    Identifies query content tokens conceptually evidenced in `passage_text` through
    bidirectional same-dimension synonym groups (VI<->EN, VI<->VI, EN<->EN).

    Safety guard:
      - Requires anchor fidelity on UNBRIDGED query tokens (`unbridged_cov >= 0.50`, plus
        diacritic consistency `>= 0.50` for unbridged accented Vietnamese words), OR when all
        query tokens belong to bridged concepts, requires >= 2 distinct matched concept groups.
      - Returns `(bridged_q_tokens, matched_concept_ids)` — empty if safety guard fails.
    """
    if not query or not passage_text or not q_content_set or not is_semantic_recovery_enabled():
        return set(), []

    q_fold = _fold(query)
    p_fold = _fold(passage_text)
    q_low = query.lower()
    p_low = passage_text.lower()
    q_all_toks = set(_WORD_RE.findall(q_fold))

    bridged_q_tokens: Set[str] = set()
    matched_concepts: List[str] = []

    for cid, phrases, unit_markers, _exp in _CONCEPT_GROUPS:
        matched_q_phrases = [ph for ph in phrases if _phrase_in_text(ph, q_fold, q_all_toks, q_low)]
        if not matched_q_phrases:
            continue
        passage_has_concept = any(_phrase_in_text(ph, p_fold, c_token_set, p_low) for ph in phrases)
        if not passage_has_concept and unit_markers:
            passage_has_concept = any(_phrase_in_text(um, p_fold, c_token_set, p_low) for um in unit_markers)
        if not passage_has_concept:
            continue

        matched_concepts.append(cid)
        for ph in matched_q_phrases:
            for tok in _WORD_RE.findall(ph):
                if tok in q_content_set:
                    bridged_q_tokens.add(tok)

    if not matched_concepts or not bridged_q_tokens:
        return set(), []

    # Anchor fidelity check on UNBRIDGED tokens (prevents unrelated entity/topic false matches!)
    unbridged = q_content_set - bridged_q_tokens
    if unbridged:
        unbridged_hits = unbridged & c_token_set
        has_real_anchor = any((not t.isdigit()) or len(t) >= 2 for t in unbridged_hits)
        if not has_real_anchor:
            return set(), []
        if len(unbridged_hits) / len(unbridged) < 0.50:
            return set(), []
        # Preserve Vietnamese diacritic fidelity on unbridged entity/subject words when both texts are VI
        q_nfc = unicodedata.normalize("NFC", query.lower())
        p_nfc = unicodedata.normalize("NFC", passage_text.lower())
        q_diac_unbridged = {
            w
            for w in re.findall(r"[^\W_]{2,}", q_nfc)
            if _VI_DIAC_RE.search(w) and _fold(w) in unbridged
        }
        p_diac_words = {w for w in re.findall(r"[^\W_]{2,}", p_nfc) if _VI_DIAC_RE.search(w)}
        if q_diac_unbridged and len(p_diac_words) >= 3:
            if len(q_diac_unbridged & p_diac_words) / len(q_diac_unbridged) < 0.50:
                return set(), []
    else:
        # Pure attribute/qualifier query with no separate entity token: require >= 2 distinct concepts
        if len(matched_concepts) < 2:
            return set(), []

    return bridged_q_tokens, matched_concepts


def check_neural_paraphrase_consensus(
    sufficiency: Dict[str, Any],
    maxsim: float,
    min_salient_sim: float,
    *,
    has_num_ok: bool,
    rigid_code_mismatch: bool,
    structural_marker_mismatch: bool,
    vi_short_oos_block: bool,
) -> Tuple[bool, str]:
    """
    Strict 6-signal Head 7B + Head 3 v4 + Head 7A paraphrase consensus verifier (0 extra forward passes).
    Fires ONLY when all independent grounding signals agree AND all hard safety guards pass.
    """
    if not is_semantic_recovery_enabled():
        return False, ""
    if rigid_code_mismatch or structural_marker_mismatch or vi_short_oos_block or not has_num_ok:
        return False, ""

    p_rel = float(sufficiency.get("p_relevant", 0.0) or 0.0)
    p_ent = float(sufficiency.get("p_entity", 0.0) or 0.0)
    p_attr = float(sufficiency.get("p_attribute", 0.0) or 0.0)
    p_compat = float(sufficiency.get("p_compatible", 0.0) or 0.0)
    p_ans = float(sufficiency.get("p_answerable", 0.0) or 0.0)

    ok = (
        p_rel >= 0.62
        and p_ent >= 0.62
        and p_attr >= 0.55
        and p_compat >= 0.75
        and p_ans >= 0.36
        and float(maxsim) >= 0.16
        and float(min_salient_sim) >= 0.05
    )
    if not ok:
        return False, ""
    tag = (
        f"[sem_recovery_h7_h3v4 rel={p_rel:.2f}, ent={p_ent:.2f}, "
        f"attr={p_attr:.2f}, compat={p_compat:.2f}, ans={p_ans:.2f}, "
        f"ms={float(maxsim):.2f}, min_sal={float(min_salient_sim):.2f}]"
    )
    return True, tag
