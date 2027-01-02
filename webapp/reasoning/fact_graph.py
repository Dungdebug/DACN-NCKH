"""
SA-CMS Grounded Fact-Tuple & Entity-Edge Knowledge Graph + Entity/Dimension Guard (Struct-HOPE v8.0).

100% Zero-LLM, Domain-Agnostic, Ingest/Query-Time Grounding Engine:
  1. Extracts structured `FactTuple`s (`subject`, `value_num`, `unit_norm`, `dimension`, `year`,
     `doc_id`, `chunk_id`, `sentence_id`) and `EntityEdge`s linking co-occurring named/code entities.
  2. Enforces **Rigid Code / Version / Dimensional OOS Grounding** for single-entity and multi-entity
     queries (catching unseen codes like `Helios-K9`, `Delta-9`, `v5.4`, `Tier-4` and incompatible
     requested dimensions like asking monetary `price/fee/học phí` when only `kWh/tín chỉ` exist).
  3. Powers O(1) superlative resolution (`highest-accuracy -> Zephyr-Q`), Hop-1 -> Hop-2 bridge
     entity extraction, and grounded `Entity x Attribute` Markdown Comparison Tables with deltas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from types import SimpleNamespace
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from webapp.reasoning.evidence_fusion import content_tokens, fold_vi, split_sentences_with_offsets


# Rigid alphanumeric code identifiers (MUST start with uppercase letter: Helios-K9, Mariner-C7, Beta-2, QubitCore-72, P1, S5)
_RIGID_CODE_RE = re.compile(
    r"\b([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9]*-[A-Za-z0-9]{1,8}|[A-Z]{1,4}-\d{1,5}|[A-Z]\d{1,3})\b"
)
_VERSION_TAG_RE = re.compile(
    r"\b(?:v\d+(?:\.\d+)?|version\s+\d+(?:\.\d+)?|phiên\s+bản\s+\d+(?:\.\d+)?|bản\s+(?:19|20)\d{2}|tier[-\s]?\d+|mức\s+\d+|cấp\s+độ\s+\d+|p[1-5])\b",
    re.IGNORECASE,
)
_PROPER_PHRASE_RE = re.compile(
    r"\b(?:Dr\.?\s+|Prof\.?\s+|PGS\.?\s*TS\.?\s+|TS\.?\s+|GS\.?\s+|ông\s+|bà\s+)?[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9\-]{1,}(?:\s+(?:[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9\-]{1,}|[A-Z](?![A-Za-zÀ-ỹ0-9])|số\s+\d+)){0,4}\b"
)
_NUM_UNIT_FULL_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9\-/])(-?\d[\d,]*(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)\s*"
    r"(%|gCO2/kWh|Wh/kg|km/h|m/s|tỷ\s*đồng|ty\s*dong|triệu\s*đồng|trieu\s*dong|nghìn\s*đồng|nghin\s*dong|đồng|dong|"
    r"tín\s*chỉ|tin\s*chi|chu\s*kỳ|chu\s*ky|(?:full\s+)?cycles|microseconds|minutes|phút|phut|"
    r"seconds|giây|giay|hours|giờ|gio|days|ngày|ngay|months|tháng|thang|years|năm|nam|meters|mét|met|"
    r"°\s*C|°\s*F|degrees\s*C|degrees\s*F|độ\s*C|do\s*C|độ\s*F|do\s*F|mmHg|Gbps|Mbps|mWh|MWh|GWh|kWh|Wh|GHz|kHz|mHz|MHz|Hz|mK|mW|kW|MW|GW|MB|GB|TB|ms|ns|(?-i:(?:(?<=\s)|(?<=\d)(?<!(?:18|19|20)\d\d))s(?![A-Za-zÀ-ỹ0-9/]))|kg|km|MP|W|tấn|tan|hecta)?(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)

_PCT_POS_LABELS = (
    "accuracy", "chinh xac", "precision", "recall", "f1",
    "efficiency", "hieu suat", "success", "pass rate", "ty le thanh cong",
)
_PCT_NEG_LABELS = (
    "error rate", "error", "loss", "failure rate", "failure", "fail rate",
    "defect", "ty le loi", "ti le loi", "loi", "sai so", "hao phi",
    "false positive", "false negative",
)
_PCT_BARRIER_RE = re.compile(
    r"[,;.()%]|\b(?:and|but|while|whereas|vs|versus|va|con|nhung|trong\s+khi)\b",
    re.IGNORECASE,
)


def percent_label_distances(sent: str, m_start: int, m_end: int) -> Tuple[int, int]:
    """Edge-to-edge distance from a `%` span to nearest local positive vs negative metric label."""
    before_f = fold_vi(sent[:m_start])
    after_f = fold_vi(sent[m_end:])

    def _min_dist(labels: Sequence[str]) -> int:
        best = 10**6
        for lbl in labels:
            pat = rf"\b{re.escape(lbl)}\b(?!\s+(?:nhuan|ich|suat))" if lbl == "loi" else rf"\b{re.escape(lbl)}\b"
            for km in re.finditer(pat, before_f):
                between = before_f[km.end():]
                gap = len(between) + (100 if _PCT_BARRIER_RE.search(between) else 0)
                if gap < best:
                    best = gap
            for km in re.finditer(pat, after_f):
                between = after_f[:km.start()]
                gap = len(between) + (100 if _PCT_BARRIER_RE.search(between) else 0)
                if gap < best:
                    best = gap
        return best

    return _min_dist(_PCT_POS_LABELS), _min_dist(_PCT_NEG_LABELS)

# Case-sensitive SI prefix preservation so milliwatts (`mW` = 1e-3 W) NEVER collide with megawatts (`MW` = 1e6 W)
def _normalize_si_unit(unit_raw: str) -> str:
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

# Universal SI, computing, academic, and economic measurement dimensions (100% domain-agnostic)
_UNIT_TO_DIM: Dict[str, str] = {
    "%": "percent",
    "milli_w": "power", "kw": "power", "mega_w": "power", "mw": "power", "gw": "power", "w": "power",
    "milli_wh": "energy", "wh": "energy", "kwh": "energy", "mega_wh": "energy", "mwh": "energy", "gwh": "energy",
    "wh/kg": "energy_density",
    "tấn": "mass", "tan": "mass", "kg": "mass",
    "km/h": "speed", "m/s": "speed",
    "km": "distance", "meters": "distance", "mét": "distance", "met": "distance",
    "ms": "time", "ns": "time", "microseconds": "time", "s": "time", "giây": "time", "giay": "time", "seconds": "time",
    "phút": "time", "phut": "time", "minutes": "time", "giờ": "time", "gio": "time", "hours": "time",
    "ngày": "time", "ngay": "time", "days": "time", "tháng": "time", "thang": "time", "months": "time",
    "năm": "time", "nam": "time", "years": "time",
    "mb": "memory", "gb": "memory", "tb": "memory",
    "gbps": "bandwidth", "mbps": "bandwidth",
    "milli_hz": "frequency", "hz": "frequency", "khz": "frequency", "mega_hz": "frequency", "mhz": "frequency", "ghz": "frequency",
    "mk": "temperature", "°c": "temperature", "° c": "temperature", "độ c": "temperature", "do c": "temperature", "degrees c": "temperature",
    "°f": "temperature", "° f": "temperature", "độ f": "temperature", "do f": "temperature", "degrees f": "temperature",
    "mmhg": "pressure",
    "gco2/kwh": "carbon_intensity",
    "tỷ đồng": "currency", "ty dong": "currency", "triệu đồng": "currency", "trieu dong": "currency",
    "nghìn đồng": "currency", "nghin dong": "currency", "đồng": "currency", "dong": "currency",
    "tín chỉ": "credits", "tin chi": "credits",
    "chu kỳ": "cycles", "chu ky": "cycles", "cycles": "cycles",
}

# Universal cross-domain physical & economic dimension triggers ONLY (domain-specific OOS left to Neural Head 7 + Head 3 v4!)
_REQUESTED_DIM_RULES: Tuple[Tuple[re.Pattern, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    (
        re.compile(
            r"\b(?:giá\s*bán|giá\s*vé|giá\s*mua|chi\s*phí\s*(?:bảo\s*dưỡng|vận\s*hành|lắp\s*đặt|đầu\s*tư|triển\s*khai)|học\s*phí|lệ\s*phí|thuế|lãi\s*suất|mức\s*phạt|"
            r"gia\s*ban|gia\s*ve|gia\s*mua|chi\s*phi\s*(?:bao\s*duong|van\s*hanh|lap\s*dat|dau\s*tu|trien\s*khai)|hoc\s*phi|le\s*phi|thue|lai\s*suat|muc\s*phat|"
            r"purchase\s*price|unit\s*price|retail\s*price|cost\s+per|license\s*fee|monetary\s*fine|annual\s*funding|tuition|salary|fee\b)\b",
            re.IGNORECASE,
        ),
        "monetary_cost",
        ("gia", "phi", "chi phi", "hoc phi", "ve", "thue", "lai suat", "phat", "price", "cost", "fee", "fine", "funding", "tuition", "euro", "usd", "yen", "dong", "vnd"),
        ("dong", "trieu dong", "ty dong", "usd", "dollar", "euro", "yen", "vnd", "$", "€", "¥"),
    ),
    (
        re.compile(r"\b(?:bảo\s*hành|bao\s*hanh|warranty)\b", re.IGNORECASE),
        "warranty",
        ("bao hanh", "warranty"),
        (),
    ),
    (
        re.compile(r"\b(?:số\s*nhân\s*viên|bao\s*nhiêu\s*nhân\s*viên|how\s+many\s+(?:employees|staff|workers))\b", re.IGNORECASE),
        "headcount",
        ("nhan vien", "employee", "employees", "staff", "workers"),
        (),
    ),
    (
        re.compile(r"\b(?:điện\s*áp|dien\s*ap|voltage)\b", re.IGNORECASE),
        "voltage",
        ("dien ap", "voltage", "volt"),
        (),
    ),
    (
        re.compile(r"\b(?:diện\s*tích|dien\s*tich|square\s*meters)\b", re.IGNORECASE),
        "area",
        ("dien tich", "square meter", "m2", "area"),
        (),
    ),
)

_GENERIC_CAPS_STOP = frozenset({
    "the", "this", "that", "these", "those", "what", "which", "where", "when", "who", "how",
    "does", "did", "was", "were", "are", "is", "can", "will", "between", "under", "during",
    "in", "on", "at", "for", "from", "with", "into", "about", "after", "before", "while",
    "giữa", "trong", "tại", "khi", "nếu", "mỗi", "các", "những", "một", "hệ", "thống",
    "báo", "cáo", "tài", "liệu", "quy", "định", "đơn", "vị", "chương", "trình",
    "mẫu", "dòng", "cụm", "sự", "cố", "mức", "phiên", "bản", "trung", "tâm", "thiết", "bị",
    "model", "system", "section", "table", "figure", "tier", "version", "report", "document",
})


# Universal SI scale factors to canonical base unit per dimension (prevents 900 W > 1 kW and 2 mW > 1 W!)
_UNIT_SCALE_TO_BASE: Dict[str, float] = {
    "milli_w": 1e-3, "w": 1.0, "kw": 1e3, "mega_w": 1e6, "mw": 1e6, "gw": 1e9,
    "milli_wh": 1e-3, "wh": 1.0, "kwh": 1e3, "mega_wh": 1e6, "mwh": 1e6, "gwh": 1e9,
    "kg": 1.0, "tấn": 1e3, "tan": 1e3,
    "m/s": 1.0, "km/h": 1.0 / 3.6,
    "meters": 1.0, "mét": 1.0, "met": 1.0, "km": 1e3,
    "ns": 1e-9, "microseconds": 1e-6, "ms": 1e-3, "s": 1.0, "seconds": 1.0, "giây": 1.0, "giay": 1.0,
    "minutes": 60.0, "phút": 60.0, "phut": 60.0, "hours": 3600.0, "giờ": 3600.0, "gio": 3600.0,
    "days": 86400.0, "ngày": 86400.0, "ngay": 86400.0, "months": 2592000.0, "tháng": 2592000.0, "thang": 2592000.0,
    "years": 31536000.0, "năm": 31536000.0, "nam": 31536000.0,
    "mb": 1.0, "gb": 1024.0, "tb": 1048576.0,
    "mbps": 1.0, "gbps": 1e3,
    "milli_hz": 1e-3, "hz": 1.0, "khz": 1e3, "mega_hz": 1e6, "mhz": 1e6, "ghz": 1e9,
    "°c": 1.0, "° c": 1.0, "độ c": 1.0, "do c": 1.0, "degrees c": 1.0,
    "°f": 1.0, "° f": 1.0, "độ f": 1.0, "do f": 1.0, "degrees f": 1.0, "mk": 1.0,
    "đồng": 1.0, "dong": 1.0, "nghìn đồng": 1e3, "nghin dong": 1e3,
    "triệu đồng": 1e6, "trieu dong": 1e6, "tỷ đồng": 1e9, "ty dong": 1e9,
}


def _to_base_value(val: float, unit_norm: str) -> float:
    return float(val) * float(_UNIT_SCALE_TO_BASE.get(unit_norm, 1.0))


@dataclass
class FactTuple:
    subject: str
    subject_norm: str
    value_surface: str
    value_num: float
    unit_norm: str
    dimension: str
    year: Optional[int]
    doc_id: str
    doc_name: str
    chunk_id: str
    sentence_id: str
    sentence_text: str
    citation_index: int = 0
    attr_tokens: Set[str] = field(default_factory=set)
    pct_polarity: str = ""


@dataclass
class EntityEdge:
    src_surface: str
    src_norm: str
    dst_surface: str
    dst_norm: str
    sentence_text: str
    doc_id: str
    chunk_id: str
    sentence_id: str


@dataclass
class GroundingAudit:
    ok: bool = True
    reason: str = ""
    missing_codes: List[str] = field(default_factory=list)
    missing_versions: List[str] = field(default_factory=list)
    missing_dimension: str = ""
    pinned_year: Optional[int] = None


def _parse_num(raw: str) -> Optional[float]:
    s = (raw or "").strip()
    if not s or "/" in s:
        return None
    # Distinguish Vietnamese/English thousands separator "4,000" / "6,200" vs decimal "94.5"
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def has_unit_measurement(text: str) -> bool:
    """Require an explicit measured quantity, not digits in a name or section ID."""
    return any(m.group(2) for m in _NUM_UNIT_FULL_RE.finditer(text))


def extract_rigid_codes(text: str) -> List[str]:
    """Extracts rigid alphanumeric/hyphenated codes (`Helios-K9`, `Mariner-C7`, `Beta-2`, `P1`, `S5`)."""
    out: List[str] = []
    seen: Set[str] = set()
    for m in _RIGID_CODE_RE.finditer(text or ""):
        raw = m.group(1).strip()
        low = fold_vi(raw)
        # Skip pure English hyphenated adjectives ("solid-state", "high-definition", "cross-doc", "pre-cooling", "tier-1" handled by version)
        if not any(ch.isdigit() for ch in raw):
            continue
        if re.fullmatch(r"(?:tier|level|grade|type|cap|muc)[-\s]?\d+", low):
            continue
        if re.fullmatch(r"10%|80%|co2|gco2", low):
            continue
        if low not in seen:
            seen.add(low)
            out.append(raw)
    return out


def extract_version_tags(text: str) -> List[str]:
    """Extracts explicit version/tier/priority tags (`v5.4`, `Tier-4`, `mức 5`, `P4`, `bản 2028`)."""
    out: List[str] = []
    seen: Set[str] = set()
    for m in _VERSION_TAG_RE.finditer(text or ""):
        raw = m.group(0).strip()
        norm = re.sub(r"\s+", " ", fold_vi(raw))
        if norm not in seen:
            seen.add(norm)
            out.append(raw)
    return out


def extract_named_entities(text: str) -> List[str]:
    """Extracts rigid codes + capitalized proper-noun entity phrases for bridge linking."""
    out: List[str] = []
    seen: Set[str] = set()
    for code in extract_rigid_codes(text):
        nf = fold_vi(code)
        if nf not in seen:
            seen.add(nf)
            out.append(code)
    for m in _PROPER_PHRASE_RE.finditer(text or ""):
        ph = m.group(0).strip(" .,:;()\"'")
        words = ph.split()
        # Trim leading generic sentence-start words
        while words and fold_vi(words[0]) in _GENERIC_CAPS_STOP:
            if len(words) == 2 and len(words[1]) == 1 and words[1].isupper() and fold_vi(words[0]) in (
                "model", "system", "tier", "version", "mau", "dong", "muc", "thiet",
            ):
                break
            words.pop(0)
        if not words:
            continue
        clean = " ".join(words).strip()
        if len(clean) < 3:
            continue
        nf = fold_vi(clean)
        if nf in _GENERIC_CAPS_STOP or nf in seen:
            continue
        if len(words) >= 2 or any(ch.isdigit() for ch in clean) or "-" in clean or (len(clean) >= 5 and clean[0].isupper()):
            seen.add(nf)
            out.append(clean)
    return out


class FactGraphIndex:
    """Lightweight O(1) fact-tuple & entity-edge graph constructed directly from active chunks."""

    def __init__(self) -> None:
        self.facts: List[FactTuple] = []
        self.edges: List[EntityEdge] = []
        self.by_subject: Dict[str, List[FactTuple]] = {}
        self.by_dim: Dict[str, List[FactTuple]] = {}
        self.edges_by_entity: Dict[str, List[EntityEdge]] = {}
        self.corpus_text_folded: str = ""
        self.corpus_codes_folded: Set[str] = set()
        self.corpus_versions_folded: Set[str] = set()
        self.corpus_years: Set[int] = set()
        self.doc_years: Dict[str, Set[int]] = {}
        self.source_chunks: Dict[str, Any] = {}
        self.source_names: Dict[str, str] = {}

    @cached_property
    def relations(self):
        """Build directed links only for a relational query, within this snapshot."""
        from webapp.reasoning.relational_qa import RelationIndex
        return RelationIndex(self)

    @classmethod
    def build_from_chunks(cls, chunks: Sequence[Any], doc_names: Optional[Dict[str, str]] = None) -> "FactGraphIndex":
        g = cls()
        doc_names = doc_names or {}
        blob_parts: List[str] = []
        for ch in chunks:
            doc_id = str(getattr(ch, "doc_id", "") or (ch.get("doc_id") if isinstance(ch, dict) else ""))
            d_name = str(
                doc_names.get(doc_id)
                or getattr(ch, "doc_name", "")
                or (ch.get("doc_name") if isinstance(ch, dict) else None)
                or doc_id
            ).split(" (")[0]
            sec = str(getattr(ch, "section", "") or (ch.get("section") if isinstance(ch, dict) else ""))
            chunk_id = str(getattr(ch, "chunk_id", "") or (ch.get("chunk_id") if isinstance(ch, dict) else ""))
            txt = str(getattr(ch, "text", "") or (ch.get("text") if isinstance(ch, dict) else ""))
            cit_idx = int((ch.get("index") if isinstance(ch, dict) else 0) or 0)
            if chunk_id:
                g.source_chunks[chunk_id] = SimpleNamespace(**ch) if isinstance(ch, dict) else ch
                g.source_names[doc_id] = d_name

            ctx_header = f"{d_name} {sec}"
            ctx_years = {int(y) for y in re.findall(r"(?:19|20)\d{2}", ctx_header)}
            g.doc_years.setdefault(doc_id, set()).update(ctx_years)
            g.corpus_years.update(ctx_years)

            full_chunk = f"{ctx_header} {txt}"
            blob_parts.append(fold_vi(full_chunk))
            for c in extract_rigid_codes(full_chunk):
                g.corpus_codes_folded.add(fold_vi(c))
            for v in extract_version_tags(full_chunk):
                g.corpus_versions_folded.add(re.sub(r"\s+", " ", fold_vi(v)))

            for s_i, (sent, _, _) in enumerate(split_sentences_with_offsets(txt)):
                sid = f"{chunk_id}::s{s_i}"
                s_years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", sent)}
                g.corpus_years.update(s_years)
                g.doc_years.setdefault(doc_id, set()).update(s_years)
                eff_year = sorted(s_years)[0] if len(s_years) == 1 else (sorted(ctx_years)[0] if len(ctx_years) == 1 else None)

                ents = extract_named_entities(sent)
                # Build bidirectional entity co-occurrence edges within each sentence
                for i in range(len(ents)):
                    for j in range(i + 1, len(ents)):
                        na, nb = fold_vi(ents[i]), fold_vi(ents[j])
                        if na == nb:
                            continue
                        e1 = EntityEdge(ents[i], na, ents[j], nb, sent, doc_id, chunk_id, sid)
                        e2 = EntityEdge(ents[j], nb, ents[i], na, sent, doc_id, chunk_id, sid)
                        g.edges.append(e1)
                        g.edges_by_entity.setdefault(na, []).append(e1)
                        g.edges_by_entity.setdefault(nb, []).append(e2)

                # Extract typed FactTuples; when >= 2 entities share a sentence, bind each fact
                # to the nearest preceding entity in the same clause rather than always ents[0].
                default_subj = ents[0] if ents else (sec or d_name)
                clause_spans: List[Tuple[int, int]] = []
                ent_spans: List[Tuple[int, int, str]] = []
                if len(ents) >= 2:
                    c_pos = 0
                    for cm in re.finditer(
                        r"(?:;+|,(?!\d)|\b(?:while|whereas|and|but|còn|con|trong\s+khi|nhưng|nhung|và|va)\b)",
                        sent,
                        re.IGNORECASE,
                    ):
                        clause_spans.append((c_pos, cm.start()))
                        c_pos = cm.end()
                    clause_spans.append((c_pos, len(sent)))
                    raw_ent_spans: List[Tuple[int, int, str]] = []
                    for e_name in ents:
                        for em in re.finditer(
                            rf"(?<![A-Za-zÀ-ỹ0-9-]){re.escape(e_name)}(?![A-Za-zÀ-ỹ0-9-])",
                            sent,
                        ):
                            raw_ent_spans.append((em.start(), em.end(), e_name))
                    raw_ent_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
                    last_end = -1
                    for es, ee, en in raw_ent_spans:
                        if es >= last_end:
                            ent_spans.append((es, ee, en))
                            last_end = ee

                s_toks = content_tokens(f"{sec} {sent}")
                for m in _NUM_UNIT_FULL_RE.finditer(sent):
                    val_num = _parse_num(m.group(1))
                    unit_raw = (m.group(2) or "").strip()
                    if val_num is None:
                        continue
                    unit_norm = _normalize_si_unit(unit_raw)
                    # Ignore bare years as metric values
                    if not unit_norm and 1900 <= val_num <= 2100:
                        continue
                    if not unit_norm:
                        continue
                    subj = default_subj
                    ft_year = eff_year
                    if ent_spans and clause_spans:
                        m_pos = m.start()
                        cl_s, cl_e = 0, len(sent)
                        for cs, ce in clause_spans:
                            if cs <= m_pos <= ce:
                                cl_s, cl_e = cs, ce
                                break
                        in_clause_prev = [en for es, _ee, en in ent_spans if cl_s <= es < m_pos]
                        if in_clause_prev:
                            subj = in_clause_prev[-1]
                        else:
                            sent_prev = [en for es, _ee, en in ent_spans if es < m_pos]
                            if sent_prev:
                                subj = sent_prev[-1]
                            else:
                                in_clause_any = [en for es, _ee, en in ent_spans if cl_s <= es < cl_e]
                                if in_clause_any:
                                    subj = in_clause_any[0]
                        cl_years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", sent[cl_s:cl_e])}
                        if len(cl_years) == 1:
                            ft_year = next(iter(cl_years))
                    subj_norm = fold_vi(subj)
                    dim = _UNIT_TO_DIM.get(unit_norm, unit_norm)
                    pct_pol = ""
                    if unit_norm == "%":
                        d_pos, d_neg = percent_label_distances(sent, m.start(), m.end())
                        if d_pos < d_neg and d_pos <= 36:
                            pct_pol = "pos"
                        elif d_neg < d_pos and d_neg <= 36:
                            pct_pol = "neg"
                    ft = FactTuple(
                        subject=subj,
                        subject_norm=subj_norm,
                        value_surface=m.group(0).strip(),
                        value_num=val_num,
                        unit_norm=unit_norm,
                        dimension=dim,
                        year=ft_year,
                        doc_id=doc_id,
                        doc_name=d_name,
                        chunk_id=chunk_id,
                        sentence_id=sid,
                        sentence_text=sent,
                        citation_index=cit_idx,
                        attr_tokens=s_toks,
                        pct_polarity=pct_pol,
                    )
                    g.facts.append(ft)
                    g.by_subject.setdefault(subj_norm, []).append(ft)
                    g.by_dim.setdefault(dim, []).append(ft)

        g.corpus_text_folded = "\n".join(blob_parts)
        return g

    def audit_query_grounding(self, query: str) -> GroundingAudit:
        """
        Domain-agnostic rigid code, version, year, and dimensional grounding audit.
        Catches unseen entity codes (`Helios-K9`, `Delta-9`, `Falcon-X9`), unseen versions/tiers
        (`v5.4`, `Tier-4`, `mức 5`, `P4`, `bản 2028`), and incompatible requested dimensions
        (`purchase price`, `học phí`, `chi phí bảo dưỡng`) with zero benchmark hardcoding.
        """
        q_fold = fold_vi(query)
        audit = GroundingAudit()

        # 1. Single explicit future/unseen year check (e.g. "bản 2028", "year 2029")
        q_years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", query or "")]
        if len(set(q_years)) == 1:
            audit.pinned_year = q_years[0]
            if self.corpus_years and q_years[0] not in self.corpus_years:
                # Only reject unseen future/specific version year when query asks about a specific year/revision
                if re.search(r"\b(?:bản|ban|năm|nam|khóa|khoa|revision|year|edition|20\d{2})\b", q_fold):
                    audit.ok = False
                    audit.missing_versions.append(str(q_years[0]))
                    audit.reason = f"Năm/phiên bản `{q_years[0]}` không tồn tại trong các tài liệu đang bật."
                    return audit

        # 2. Rigid alphanumeric code check (`Helios-K9`, `Neptune-C12`, `Delta-9`, `CryoSafe-120`, `Falcon-X9`, `S5`)
        q_codes = extract_rigid_codes(query)
        for code in q_codes:
            cf = fold_vi(code)
            if cf not in self.corpus_codes_folded and not re.search(rf"(?<![a-z0-9]){re.escape(cf)}(?![a-z0-9])", self.corpus_text_folded):
                audit.missing_codes.append(code)

        # Also check explicit model/code tokens after generic nouns (`Sao-Việt S5`, `mã hiệu X99`, `v5.4`, `Tier-4`, `mức 5`, `P4`)
        for vtag in extract_version_tags(query):
            vf = re.sub(r"\s+", " ", fold_vi(vtag))
            # Check exact presence (normalized) in corpus text
            vf_alt = vf.replace("ban ", "")
            if (
                vf not in self.corpus_versions_folded
                and not re.search(rf"(?<![a-z0-9]){re.escape(vf)}(?![a-z0-9])", self.corpus_text_folded)
                and not (vf.startswith("ban ") and vf_alt in self.corpus_text_folded)
            ):
                audit.missing_versions.append(vtag)

        if audit.missing_codes or audit.missing_versions:
            audit.ok = False
            miss_list = audit.missing_codes + audit.missing_versions
            audit.reason = f"Thực thể/phiên bản `{', '.join(miss_list)}` không có mặt trong tài liệu đang bật."
            return audit

        # 3. Universal requested-dimension / attribute-presence check
        for pat, dim_name, attr_cues, unit_cues in _REQUESTED_DIM_RULES:
            if not pat.search(query or ""):
                continue
            # Check whether ANY active sentence mentions a matching attribute cue AND (if required) compatible unit
            has_attr = any(
                re.search(rf"(?<![a-z0-9]){re.escape(ac)}(?![a-z0-9])", self.corpus_text_folded)
                for ac in attr_cues
            )
            if not has_attr:
                audit.ok = False
                audit.missing_dimension = dim_name
                audit.reason = f"Tài liệu đang bật không có dữ liệu về thuộc tính `{dim_name}` được hỏi."
                return audit
            if dim_name == "warranty":
                from webapp.reasoning.semantic_recovery import is_semantic_recovery_enabled

                if is_semantic_recovery_enabled():
                    ext_code_re = re.compile(
                        r"(?<![A-Za-zÀ-ỹ0-9-])(?<![A-Za-zÀ-ỹ0-9]_)"
                        r"([A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9]*(?:-[A-Za-zÀ-ỹ0-9]+)+(?:_[A-Za-z0-9]+)*(?:\.[A-Za-z0-9]+)?|"
                        r"[A-Z]{1,4}\d{1,5}[A-Za-z0-9]{0,4}(?:-[A-Za-zÀ-ỹ0-9]+)*(?:_[A-Za-z0-9]+)*(?:\.[A-Za-z0-9]+)?)"
                        r"(?![A-Za-zÀ-ỹ0-9-]|_[A-Za-zÀ-ỹ0-9]|\.[A-Za-z0-9])"
                    )

                    def _extract_full_codes(raw_text: str) -> List[str]:
                        out_c: List[str] = []
                        seen_c: Set[str] = set()
                        for cm in ext_code_re.finditer(raw_text or ""):
                            raw_c = cm.group(1).strip()
                            if not any(ch.isdigit() for ch in raw_c):
                                continue
                            low_c = fold_vi(raw_c)
                            if re.fullmatch(r"(?:tier|level|grade|type|cap|muc)[-\s]?\d+", low_c):
                                continue
                            if re.fullmatch(r"10%|80%|co2|gco2", low_c):
                                continue
                            if low_c not in seen_c:
                                seen_c.add(low_c)
                                out_c.append(raw_c)
                        return out_c

                    w_codes = _extract_full_codes(query) or list(q_codes)
                    if len(w_codes) == 1:
                        target_raw = w_codes[0]
                        target_cf = fold_vi(target_raw)
                        code_pat = re.compile(
                            rf"(?<![a-z0-9-])(?<![a-z0-9]_){re.escape(target_cf)}(?![a-z0-9-]|_[a-z0-9]|\.[a-z0-9])"
                        )
                        attr_pats = tuple(
                            re.compile(rf"(?<![a-z0-9]){re.escape(ac)}(?![a-z0-9])")
                            for ac in attr_cues
                        )
                        clause_split_re = re.compile(
                            r"(?:;+|,(?!\d)|\b(?:còn|con|trong\s+khi|nhưng|nhung|while|whereas|but)\b)",
                            re.IGNORECASE,
                        )
                        inline_head_re = re.compile(
                            r"^(?:#{1,6}\s+.+|(?:ch[uươ]ơng|ph[aầ]n|m[uụ]c|b[aà]i|section|chapter|\d+(?:\.\d+)*\.?)\s+[^\n]{2,80})$",
                            re.IGNORECASE,
                        )
                        and_other_code_re = re.compile(
                            r"\b(?:và|va|and)\s+(?:(?:thiết\s+bị|thiet\s+bi|mẫu|mau|dòng|dong|mã|ma|model|device|unit|system)\s+)?"
                            r"(?:[A-ZÀ-Ỹ][A-Za-zÀ-ỹ0-9]*(?:-[A-Za-zÀ-ỹ0-9]{1,8})+|[A-Z]{1,4}\d{1,5})"
                        )

                        def _has_target(txt_s: str) -> bool:
                            return bool(code_pat.search(fold_vi(txt_s)))

                        def _has_warranty(txt_s: str) -> bool:
                            f_s = fold_vi(txt_s)
                            return any(ap.search(f_s) for ap in attr_pats)

                        def _other_codes(txt_s: str) -> Set[str]:
                            return {fold_vi(c) for c in _extract_full_codes(txt_s) if fold_vi(c) != target_cf}

                        def _split_line_sents(line_s: str) -> List[str]:
                            masked = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", line_s)
                            out_s: List[str] = []
                            pos = 0
                            for sm in re.finditer(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\"'(])", masked):
                                seg = line_s[pos:sm.start()].strip()
                                if seg:
                                    out_s.append(seg)
                                pos = sm.end()
                            tail = line_s[pos:].strip()
                            if tail:
                                out_s.append(tail)
                            return out_s

                        def _same_sent_grounded(sent_s: str) -> bool:
                            if not (_has_target(sent_s) and _has_warranty(sent_s)):
                                return False
                            if not _other_codes(sent_s):
                                return True
                            raw_clauses = [c.strip() for c in clause_split_re.split(sent_s) if c.strip()]
                            clauses: List[str] = []
                            for cl in raw_clauses:
                                sub_pos = 0
                                for am in and_other_code_re.finditer(cl):
                                    prefix = cl[sub_pos:am.start()]
                                    m_t = code_pat.search(fold_vi(prefix))
                                    if m_t and len(re.findall(r"[a-z0-9]+", fold_vi(prefix)[m_t.end():])) >= 2:
                                        clauses.append(prefix.strip())
                                        sub_pos = am.start()
                                rem = cl[sub_pos:].strip()
                                if rem:
                                    clauses.append(rem)
                            for c_idx, cl in enumerate(clauses):
                                if not _has_warranty(cl):
                                    continue
                                if _has_target(cl):
                                    return True
                                if c_idx > 0 and not _other_codes(cl):
                                    prev_cl = clauses[c_idx - 1]
                                    if _has_target(prev_cl) and not _other_codes(prev_cl):
                                        return True
                            return False

                        def _chunk_grounds_warranty(ch_obj: Any) -> bool:
                            sec = str(getattr(ch_obj, "section", "") or "").strip()
                            sec_path = str(getattr(ch_obj, "section_path", "") or "").strip()
                            body = str(getattr(ch_obj, "text", "") or "")
                            if not _has_warranty(f"{sec} {sec_path} {body}"):
                                return False

                            if sec and (_has_target(sec) or _other_codes(sec)):
                                active_heading = sec
                            elif sec_path and (_has_target(sec_path) or _other_codes(sec_path)):
                                active_heading = sec_path
                            else:
                                active_heading = sec or sec_path
                            active_hd_level = 0

                            if (
                                active_heading
                                and body.strip()
                                and _has_target(active_heading)
                                and _has_warranty(active_heading)
                                and not _other_codes(active_heading)
                            ):
                                return True

                            sents: List[Tuple[str, str]] = []
                            table_warranty_col: Optional[int] = None
                            table_seen_sep = False
                            in_table_rows = False

                            for raw_ln in body.splitlines():
                                ln = raw_ln.strip()
                                if not ln:
                                    table_warranty_col = None
                                    table_seen_sep = False
                                    in_table_rows = False
                                    continue

                                if ln.startswith("|") and ln.count("|") >= 2:
                                    cells = [c.strip() for c in ln.strip("|").split("|")]
                                    if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells if c):
                                        table_seen_sep = True
                                        continue
                                    if not table_seen_sep and not in_table_rows:
                                        in_table_rows = True
                                        for col_i, cell in enumerate(cells):
                                            if _has_warranty(cell):
                                                table_warranty_col = col_i
                                                break
                                        if table_warranty_col is not None:
                                            continue
                                    elif table_warranty_col is not None:
                                        if (
                                            table_warranty_col < len(cells)
                                            and _has_target(ln)
                                            and not _other_codes(ln)
                                        ):
                                            val_cell = fold_vi(cells[table_warranty_col])
                                            if (
                                                re.search(r"[a-z0-9]", val_cell)
                                                and val_cell not in ("n/a", "na", "none", "null", "khong", "khong co", "chua ro", "chua co")
                                            ):
                                                return True
                                        continue
                                else:
                                    table_warranty_col = None
                                    table_seen_sep = False
                                    in_table_rows = False

                                if ln.startswith("#") or (len(ln) <= 90 and not ln.endswith(".") and inline_head_re.match(ln)):
                                    hd_lvl = len(ln) - len(ln.lstrip("#")) if ln.startswith("#") else 0
                                    clean_hd = ln.lstrip("#").strip()
                                    if clean_hd:
                                        if _has_target(clean_hd) and _has_warranty(clean_hd) and not _other_codes(clean_hd):
                                            return True
                                        if _has_target(clean_hd) or _other_codes(clean_hd):
                                            active_heading = clean_hd
                                            active_hd_level = hd_lvl
                                        elif hd_lvl > 0 and (
                                            (active_hd_level == 0 and hd_lvl >= 2)
                                            or (active_hd_level > 0 and hd_lvl > active_hd_level)
                                        ):
                                            if _has_warranty(clean_hd) and _has_target(active_heading) and not _other_codes(active_heading):
                                                return True
                                        else:
                                            active_heading = clean_hd
                                            active_hd_level = hd_lvl
                                    continue

                                for s_item in _split_line_sents(ln):
                                    sents.append((s_item, active_heading))

                            for i, (sent_s, eff_hd) in enumerate(sents):
                                if not _has_warranty(sent_s):
                                    continue
                                if _same_sent_grounded(sent_s):
                                    return True
                                if _other_codes(sent_s):
                                    continue
                                if i > 0:
                                    prev_s = sents[i - 1][0]
                                    if _has_target(prev_s) and not _other_codes(prev_s):
                                        return True
                                if eff_hd and _has_target(eff_hd) and not _other_codes(eff_hd):
                                    prev_switched = i > 0 and bool(_other_codes(sents[i - 1][0])) and not _has_target(sents[i - 1][0])
                                    if not prev_switched:
                                        return True
                            return False

                        if self.source_chunks:
                            warranty_grounded = any(_chunk_grounds_warranty(ch) for ch in self.source_chunks.values())
                        else:
                            warranty_grounded = any(
                                _has_target(blob) and _has_warranty(blob)
                                for blob in self.corpus_text_folded.splitlines()
                            )
                        if not warranty_grounded:
                            audit.ok = False
                            audit.missing_dimension = dim_name
                            audit.reason = (
                                f"Tài liệu đang bật không có thông tin bảo hành gắn trực tiếp với mã `{target_raw}`."
                            )
                            return audit
            if unit_cues and dim_name == "monetary_cost":
                # Even if generic words like "giá" or "đồng" appear elsewhere, verify monetary cost cue appears near a currency unit
                has_cost_with_currency = bool(
                    re.search(
                        r"(?:gia\s*ban|gia\s*ve|gia\s*mua|chi\s*phi|hoc\s*phi|le\s*phi|thue|lai\s*suat|muc\s*phat|"
                        r"price|cost|fee|fine|funding|tuition|salary)[^\n.]{0,80}\d|"
                        r"\d[^\n.]{0,50}(?:gia\s*ban|gia\s*ve|gia\s*mua|chi\s*phi|hoc\s*phi|price|cost|fee|fine|funding|tuition)",
                        self.corpus_text_folded,
                    )
                )
                if not has_cost_with_currency:
                    audit.ok = False
                    audit.missing_dimension = dim_name
                    audit.reason = "Tài liệu đang bật không ghi nhận số liệu chi phí/giá/mức phạt tiền tệ tương ứng."
                    return audit

        return audit

    def resolve_superlative_entity(self, query: str) -> Optional[Tuple[str, FactTuple]]:
        """
        Deterministically resolves superlative anchor queries (`highest-accuracy runtime`,
        `lowest memory`, `mẫu tàu vận tốc cao hơn`) directly from grounded `FactTuple`s.
        """
        qf = fold_vi(query)
        is_fastest = bool(re.search(r"\b(fastest|quickest|nhanh\s+nhat|nhanh\s+hon)\b", qf))
        is_slowest = bool(re.search(r"\b(slowest|cham\s+nhat|cham\s+hon)\b", qf))
        want_max = bool(re.search(r"\b(highest|largest|biggest|maximum|fastest|quickest|deepest|most|warmest|hottest|cao\s+nhat|lon\s+nhat|nhanh\s+nhat|sau\s+nhat|cao\s+hon)\b", qf))
        want_min = bool(re.search(r"\b(lowest|smallest|least|lightest|cheapest|shortest|slowest|coldest|coolest|thap\s+nhat|nho\s+nhat|it\s+nhat|nhe\s+nhat|cham\s+nhat|thap\s+hon)\b", qf))
        if not (want_max or want_min):
            return None

        dim_map = [
            (
                (
                    "accuracy", "f1", "hieu suat", "efficiency", "chinh xac", "precision", "recall", "pass rate",
                    "error rate", "error", "loss", "failure rate", "failure", "fail rate", "defect",
                    "sai so", "ty le loi", "ti le loi", "hao phi",
                ),
                "percent",
            ),
            (("memory", "ram", "vram", "bo nho"), "memory"),
            (("latency", "do tre", "response time", "inference time", "thoi gian", "phan hoi", "minutes", "phut", "charge", "sac"), "time"),
            (("energy density", "mat do nang luong", "wh/kg"), "energy_density"),
            (("cycle", "chu ky"), "cycles"),
            (("speed", "van toc", "toc do", "km/h"), "speed"),
            (("depth", "do sau"), "distance"),
            (("power", "cong suat", "watt"), "power"),
            (("capacity", "dung luong", "kwh", "mwh", "energy", "nang luong"), "energy"),
            (("frequency", "tan so", "mhz", "khz", "ghz", "hz"), "frequency"),
            (("temperature", "nhiet do", "do c", "°c", "coldest", "warmest", "hottest"), "temperature"),
            (("suc nang", "lifting", "tai trong", "mass", "weight"), "mass"),
        ]
        target_dim = ""
        for triggers, dname in dim_map:
            if any(tr in qf for tr in triggers):
                target_dim = dname
                break
        if not target_dim and (is_fastest or is_slowest):
            if len({ft.subject_norm for ft in (self.by_dim.get("speed") or [])}) >= 2:
                target_dim = "speed"
            elif len({ft.subject_norm for ft in (self.by_dim.get("time") or [])}) >= 2:
                target_dim = "time"
        if not target_dim:
            return None

        # On time/latency dimension, "fastest"/"nhanh nhất" means MINIMUM duration (e.g. 900 ms beats 1.5 s)
        if target_dim == "time":
            if is_fastest:
                want_max, want_min = False, True
            elif is_slowest:
                want_max, want_min = True, False

        cands = list(self.by_dim.get(target_dim) or [])
        if target_dim == "percent":
            q_pos = any(re.search(rf"\b{re.escape(lbl)}\b", qf) for lbl in _PCT_POS_LABELS)
            q_neg = any(
                re.search(rf"\b{re.escape(lbl)}\b(?!\s+(?:nhuan|ich|suat))" if lbl == "loi" else rf"\b{re.escape(lbl)}\b", qf)
                for lbl in _PCT_NEG_LABELS
            )
            if q_pos and not q_neg:
                cands = [ft for ft in cands if ft.pct_polarity != "neg"]
            elif q_neg and not q_pos:
                cands = [ft for ft in cands if ft.pct_polarity != "pos"]

        # Filter to target year when query pins a single year (e.g. "highest accuracy in 2025")
        q_years = {int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", query or "")}
        if len(q_years) == 1:
            target_yr = next(iter(q_years))
            yr_exact = [ft for ft in cands if ft.year == target_yr]
            if len({ft.subject_norm for ft in yr_exact}) >= 2:
                cands = yr_exact
            else:
                yr_str = str(target_yr)
                yr_cands = [
                    ft for ft in cands
                    if ft.year == target_yr or re.search(rf"\b{yr_str}\b", f"{ft.doc_name} {ft.sentence_text}")
                ]
                if len({ft.subject_norm for ft in yr_cands}) >= 2:
                    cands = yr_cands

        if len(cands) < 2:
            return None
        # Filter to candidates sharing context tokens with query if possible
        q_toks = content_tokens(query)
        scored = [ft for ft in cands if len(q_toks & ft.attr_tokens) >= 1]
        if len(scored) >= 2:
            cands = scored

        # Require >= 2 distinct subjects to compute a valid superlative
        distinct_subjs = {ft.subject_norm for ft in cands}
        if len(distinct_subjs) < 2:
            return None

        winner = (
            max(cands, key=lambda x: _to_base_value(x.value_num, x.unit_norm))
            if want_max
            else min(cands, key=lambda x: _to_base_value(x.value_num, x.unit_norm))
        )
        return winner.subject, winner

    def extract_bridge_entities(self, hop1_texts: Sequence[str], query: str) -> List[str]:
        """Extracts novel named/code entities appearing in Hop-1 evidence that are NOT already in `query`."""
        q_fold = fold_vi(query)
        q_toks = content_tokens(query)
        bridges: List[str] = []
        seen: Set[str] = set()
        for txt in hop1_texts:
            for ent in extract_named_entities(txt):
                ef = fold_vi(ent)
                if not ef or ef in seen or ef in q_fold:
                    continue
                etoks = content_tokens(ent)
                if etoks and etoks.issubset(q_toks):
                    continue
                seen.add(ef)
                bridges.append(ent)
        # Prioritize rigid alphanumeric codes (`Mariner-C7`, `Beta-2`, `Zephyr-Q`) first!
        bridges.sort(key=lambda e: (0 if any(c.isdigit() for c in e) or "-" in e else 1, -len(e)))
        return bridges[:6]

    def build_comparison_table(self, entities: Sequence[str], *, is_vi: bool = True) -> Optional[str]:
        """
        Builds a grounded Attribute x Entity Markdown comparison table with computed deltas
        directly from verified `FactTuple`s (works for single-doc AND cross-doc comparisons!).
        """
        if len(entities) < 2:
            return None
        ent_a, ent_b = entities[0], entities[1]
        ea_f, eb_f = fold_vi(ent_a), fold_vi(ent_b)

        def _facts_for(ef: str, other_ef: str) -> Dict[str, FactTuple]:
            out: Dict[str, FactTuple] = {}
            ef_toks = content_tokens(ef)
            for ft in self.facts:
                if (
                    ft.subject_norm == ef
                    or re.search(rf"(?<![a-z0-9-]){re.escape(ef)}(?![a-z0-9-])", ft.subject_norm)
                    or (ef_toks and ef_toks.issubset(content_tokens(ft.subject_norm)))
                ):
                    if ft.dimension not in out:
                        out[ft.dimension] = ft
            for ft in self.facts:
                if ft.dimension in out:
                    continue
                if other_ef and (
                    ft.subject_norm == other_ef
                    or re.search(rf"(?<![a-z0-9-]){re.escape(other_ef)}(?![a-z0-9-])", ft.subject_norm)
                ) and ef not in ft.subject_norm:
                    continue
                sf = fold_vi(f"{ft.doc_name} {ft.subject} {ft.sentence_text}")
                if ef in sf or (ef_toks and len(ef_toks & content_tokens(sf)) == len(ef_toks)):
                    out[ft.dimension] = ft
            return out

        fa = _facts_for(ea_f, eb_f)
        fb = _facts_for(eb_f, ea_f)
        common_dims = [d for d in fa if d in fb]
        if not common_dims:
            return None

        dim_labels_vi = {
            "percent": "Hiệu suất / Tỷ lệ (%)",
            "power": "Công suất",
            "energy": "Dung lượng năng lượng",
            "energy_density": "Mật độ năng lượng",
            "mass": "Khối lượng / Tải trọng",
            "speed": "Vận tốc",
            "distance": "Khoảng cách / Độ sâu",
            "time": "Thời gian / Độ trễ",
            "memory": "Bộ nhớ",
            "bandwidth": "Băng thông",
            "frequency": "Tần số",
            "temperature": "Nhiệt độ",
            "carbon_intensity": "Phát thải carbon",
            "cycles": "Tuổi thọ chu kỳ",
            "credits": "Tín chỉ",
            "currency": "Giá trị tài chính",
            "reach": "Tầm với",
        }
        hdr = (
            f"| Thuộc tính | {ent_a} | {ent_b} | Chênh lệch (Δ) |\n| :--- | :--- | :--- | :--- |"
            if is_vi
            else f"| Attribute | {ent_a} | {ent_b} | Delta (Δ) |\n| :--- | :--- | :--- | :--- |"
        )
        rows = [hdr]
        for dim in common_dims[:6]:
            a_ft, b_ft = fa[dim], fb[dim]
            lbl = dim_labels_vi.get(dim, dim) if is_vi else dim.replace("_", " ").title()
            c_a = f" `[{a_ft.citation_index}]`" if a_ft.citation_index else ""
            c_b = f" `[{b_ft.citation_index}]`" if b_ft.citation_index else ""
            if a_ft.unit_norm == b_ft.unit_norm:
                diff = b_ft.value_num - a_ft.value_num
                if abs(diff) <= 1e-6 * max(abs(a_ft.value_num), abs(b_ft.value_num), 1e-12):
                    delta_s = "Đồng nhất (0)" if is_vi else "Identical (0)"
                else:
                    sign = "+" if diff > 0 else ""
                    delta_s = f"{sign}{diff:g} {a_ft.unit_norm}".strip()
                    if a_ft.year and b_ft.year and a_ft.year != b_ft.year:
                        delta_s += f" ({a_ft.year}→{b_ft.year})"
            else:
                delta_s = "Khác đơn vị" if is_vi else "Different units"
            rows.append(f"| {lbl} | **{a_ft.value_surface}**{c_a} | **{b_ft.value_surface}**{c_b} | {delta_s} |")

        return "\n".join(rows)
