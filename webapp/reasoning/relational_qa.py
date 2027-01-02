"""Offline joins over explicit, sentence-backed relations in one FactGraph snapshot.

Co-occurrence alone is never a link. A measurement needs both a matching
attribute and a compatible physical dimension. No new text is indexed here.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional

from webapp.reasoning.evidence_fusion import fold_vi, plan_query, split_sentences_with_offsets
from webapp.reasoning.fact_graph import FactGraphIndex, extract_rigid_codes
from webapp.reasoning.multihop_controller import _chunk_to_citation_dict
from webapp.reasoning.semantic_recovery import is_semantic_recovery_enabled


def _words(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b")


_RETENTION = "Thời hạn lưu nhật ký"
_LOG_TERMS = r"(?:nhat ky|logs?)"
_KEEP_TERMS = r"(?:luu(?: tru| giu| lai)?|giu(?: lai)?|retain(?:s|ed)?|retention|keep(?:s)?|kept|stored?)"

# Labels, dimensions and bilingual paraphrases. Units alone are insufficient:
# two different durations (e.g. warranty and service interval) are not synonyms.
_METRICS = {
    _RETENTION: ("time", _words(
        rf"{_KEEP_TERMS}\b[^.;,]{{0,45}}\b{_LOG_TERMS}|{_LOG_TERMS}\b[^.;,]{{0,45}}\b{_KEEP_TERMS}"
    )),
    "Công suất": ("power", _words(r"cong suat|power(?: draw| consumption| rating)?|wattage|watts")),
    "Bộ nhớ": ("memory", _words(r"bo nho|ram|memory")),
    "Tần số": ("frequency", _words(r"tan so|frequency|clock rate")),
    "Băng thông": ("bandwidth", _words(r"bang thong|bandwidth|throughput")),
    "Nhiệt độ": ("temperature", _words(r"nhiet do|muc nhiet|temperature|how cold|how hot")),
    "Tốc độ": ("speed", _words(r"van toc|toc do|speed|velocity|how fast")),
    "Độ cao": ("distance", _words(r"do cao|altitude|height|how high")),
    "Độ sâu": ("distance", _words(r"do sau|lan sau|depth|how deep")),
    "Khối lượng": ("mass", _words(r"khoi luong|can nang|trong luong|mass|weight|weighs?")),
    "Sức nâng": ("mass", _words(r"suc nang|lifting capacity|lift capacity")),
    "Độ chính xác": ("percent", _words(r"do chinh xac|accuracy")),
    "Hiệu suất": ("percent", _words(r"hieu suat|efficiency")),
    "Độ trễ": ("time", _words(r"do tre|latency")),
    "Thời gian suy luận": ("time", _words(r"suy luan|inference")),
    "Thời gian sạc": ("time", _words(r"sac day|thoi gian sac|charging time|charge time")),
    "Chu kỳ kiểm định": ("time", _words(r"chu ky kiem dinh|kiem dinh dinh ky|inspection interval|calibration interval")),
    "Thời hạn bảo hành": ("time", _words(r"bao hanh|warranty")),
    "Giá bán": ("currency", _words(r"gia ban|retail price|selling price")),
}
_USES = _words(r"su dung|dung(?! luong)|trang bi|lap dat|trien khai|uses?|used|deploys?|deployed|equipped with|runs on")
_ROLES = {
    "Kiểm tra": _words(r"kiem tra|inspects?|inspected|checks?|checked"),
    "Bảo trì": _words(r"bao tri|bao duong|maintains?|maintained|services?|serviced"),
    "Phụ trách": _words(r"phu trach|quan ly|manages?|managed|oversees?|in charge of"),
    "Vận hành": _words(r"van hanh|operates?|operated"),
    "Phát triển": _words(r"phat trien|thiet ke|develops?|developed|designs?|designed"),
    "Sản xuất": _words(r"san xuat|manufactures?|manufactured|produces?|produced"),
}
_NEGATIVE = _words(r"khong|chua|ngung|se|du kien|co the|neu|not|never|no longer|might|will|formerly|would|if")
_HYPOTHETICAL = _words(r"từng|may (?:use|deploy|be|have|install|inspect|operate)")
_MULTI_CLAUSE = _words(r"va|hoac|con|nhung|and|or|while|but")
_WHICH_ITEM = _words(r"ma hieu (?:gi|nao)|(?:may|thiet bi|he thong|mo hinh|san pham) nao|(?:which|what) (?:device|model|system|machine)")
_TABLE = _words(r"lap bang|tao bang|ke bang|dang bang|bang gom|bang tong hop|table|tabulate")
_WHO = _words(r"ai|(?:doi|nhom|don vi|cong ty|ky su|nguoi|hang|to chuc) nao|who|which (?:team|group|company|engineer)")
_HOST = re.compile(
    r"^(?:(?:the|tại|ở|từ|của)\s+)?"
    r"(trạm|nhà máy|xưởng|cụm|cơ sở|bệnh viện|trường|cầu tàu|phòng thí nghiệm|phòng|trung tâm|dự án|chi nhánh|"
    r"máy chủ|tổ chức|đơn vị|khoa|viện|doanh nghiệp|hệ thống|mô hình|"
    r"station|factory|plant|site|lab|project|hospital|branch|server|cluster|depot|school|(?:\w+ )?vessel)\s+",
    re.I,
)
_ACTOR = re.compile(r"^(?:đội|nhóm|công ty|đơn vị|kỹ sư|hãng|team|group|engineer|company)\s+", re.I)
_ID = re.compile(r"\b(?:[A-Za-z][\w]*(?:-[A-Za-z0-9]+)+|[A-Za-z]{1,4}\d{1,5})\b")
_QUALIFIERS = (
    _words(r"toi da|cuc dai|max(?:imum)?|peak"),
    _words(r"toi thieu|cuc tieu|min(?:imum)?|it nhat|at least"),
    _words(r"trung binh|average|mean"),
    _words(r"dinh muc|rated|nominal"),
    _words(r"che do cho|standby|idle"),
    _words(r"kho|dry"),
    _words(r"uot|wet"),
)
_DATASET = re.compile(r"\b(?:tren (?:bo )?(?:tap(?: du lieu)?|du lieu)|on (?:the )?(?:dataset|benchmark))\s+([\w-]+)")


def _ids(text):
    return list(dict.fromkeys(extract_rigid_codes(text) + [
        m.group() for m in _ID.finditer(text)
        if any(c.isdigit() for c in m.group()) or m.group()[0].isupper()
    ]))


def _contains(text, label):
    return bool(re.search(r"(?<![\w-])" + re.escape(label) + r"(?![\w-])", text))


def _name(text, actor=False):
    """Read one proper name. Retain the type so Lab A and Plant A never merge."""
    text = text.strip(" \t-•*:#")
    prefix = (_ACTOR if actor else _HOST).match(text)
    rest = text[prefix.end():] if prefix else text
    parts = []
    for token in rest.split():
        word = token.strip(".,:;!?()")
        if not word or not (word[0].isupper() or word.isdigit() or (prefix and word == "số")):
            break
        parts.append(word)
    if not parts or len(parts) > 6 or (not prefix and len(parts) == 1 and not _ids(parts[0])):
        return ""
    label = prefix.group().strip() if prefix else ""
    if prefix and not actor:
        label = prefix.group(1)
    return (label + " " + " ".join(parts)).strip()


@dataclass(frozen=True)
class Source:
    chunk_id: str
    sid: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Link:
    host: str
    item: str
    source: Source


@dataclass(frozen=True)
class Value:
    text: str
    source: Source
    year: Optional[int] = None


def _relation(text, pattern, *, use=False):
    """Parse a single active or passive predicate without crossing a clause."""
    # Locate in a space-normalized copy so Vietnamese tone marks and whitespace
    # do not shift argument boundaries. Source offsets always use original text.
    clean = " ".join(text.split()).strip(" .")
    low = fold_vi(clean)
    match = pattern.search(low)
    if not match or pattern.search(low, match.end()) or len(clean) != len(low):
        return None
    left, right = clean[:match.start()].strip(), clean[match.end():].strip()
    passive = bool(re.search(r"\b(?:được|is|was|are|were)$", left, re.I)
                   and re.match(r"(?:tại|ở|bởi|at|by|in)\s", right, re.I))
    if passive:
        left, right = re.sub(r"^(?:tại|ở|bởi|at|by|in)\s+", "", right, flags=re.I), left
    if _MULTI_CLAUSE.search(fold_vi(left)) or re.search(r"[,;]", left):
        return None
    if use:
        host = _name(left)
        ids = _ids(right)
        item = ids[0] if len(ids) == 1 else _name(right) if not ids else ""
        if (not host or not item or any(code not in host for code in _ids(left))
                or _MULTI_CLAUSE.search(fold_vi(right.split(item)[0]))
                or re.match(r"\s+(?:và|hoặc|and|or)\s+[A-Z]", right.partition(item)[2])):
            return None
        return host, item
    actor, target = _name(left, actor=True), _name(right)
    if not target and len(_ids(right)) == 1:
        target = _ids(right)[0]
    if actor and target:
        return target, actor
    return None


class RelationIndex:
    """Typed adjacency lists. Each value retains independent source provenance."""

    def __init__(self, graph: FactGraphIndex):
        self.links: List[Link] = []
        self.roles = defaultdict(list)
        self.targets = {}
        self.metrics = defaultdict(list)
        facts = defaultdict(list)
        for f in graph.facts:
            facts[f.sentence_id].append(f)
        for cid, ch in graph.source_chunks.items():
            for i, (text, start, end) in enumerate(split_sentences_with_offsets(ch.text)):
                src = Source(cid, f"{cid}::s{i}", text, start, end)
                low = fold_vi(text)
                if _NEGATIVE.search(low) or _HYPOTHETICAL.search(text.casefold()):
                    continue
                if _USES.search(low):
                    pair = _relation(text, _USES, use=True)
                    if pair:
                        self.links.append(Link(*pair, src))
                if not _MULTI_CLAUSE.search(low) and not re.search(r"[,;]", low):
                    for role, pattern in _ROLES.items():
                        if pattern.search(low):
                            pair = _relation(text, pattern)
                            if pair:
                                self.targets[pair[0].casefold()] = pair[0]
                                self.roles[(pair[0].casefold(), role)].append(Value(pair[1], src))
                if not facts.get(src.sid):
                    continue
                ids = _ids(text)
                if len(ids) > 1:
                    continue
                for label, (dim, cue) in _METRICS.items():
                    candidates = [f for f in facts[src.sid] if f.dimension == dim]
                    if len(candidates) != 1 or not cue.search(low):
                        continue
                    f = candidates[0]
                    if label == _RETENTION:
                        # A restart deadline or a backup interval elsewhere in
                        # the sentence must not be treated as a retention policy.
                        before = low.partition(fold_vi(f.value_surface))[0]
                        if not cue.search(before) or re.search(
                            r"\b(?:backup|sao luu|khoi phuc|recovery|bao hanh|warranty|moi|every)\b", low
                        ):
                            continue
                    # Only bind subjects actually mentioned in this sentence.
                    subject = ids[0] if ids else f.subject
                    if not _contains(text, subject) or f.value_surface not in text:
                        continue
                    self.metrics[(subject.casefold(), label)].append(Value(f.value_surface, src, f.year))

    def values(self, item, label, query):
        years = re.findall(r"\b(?:19|20)\d{2}\b", query)
        dataset = _DATASET.search(query)
        return [v for v in self.metrics.get((item.casefold(), label), ())
                if (not years or str(v.year) in years)
                and (not dataset or _contains(fold_vi(v.source.text), dataset.group(1)))
                and all(not p.search(query) or p.search(fold_vi(v.source.text)) for p in _QUALIFIERS)]


@dataclass
class JoinedAnswer:
    answer: str
    citations: List[dict]
    telemetry: dict
    bridges: List[str]
    refused: bool = False


class _Evidence:
    """One reference per sentence, even when two rows cite the same chunk."""

    def __init__(self, graph):
        self.graph = graph
        self.citations = []
        self.chain = []
        self.numbers = {}
        self.highlight = None

    def cite(self, src, span=""):
        if src.sid not in self.numbers:
            n = self.numbers[src.sid] = len(self.chain) + 1
            ch = self.graph.source_chunks[src.chunk_id]
            cit = _chunk_to_citation_dict(ch, self.graph.source_names, n, 1.0, "typed_relation")
            cit.update(highlight_sentence_id=src.sid, highlight_start=src.start,
                       highlight_end=src.end, evidence_label="direct_answer" if span else "supporting")
            self.citations.append(cit)
            self.chain.append({
                **{k: cit[k] for k in ("doc_id", "doc_name", "document_version", "chunk_id",
                                        "section", "section_id", "page_number")},
                "sentence_id": src.sid, "text": src.text, "start_offset": src.start,
                "end_offset": src.end, "citation_index": n,
            })
        n = self.numbers[src.sid]
        if span and span in src.text:
            pos = src.start + src.text.index(span)
            self.citations[n-1].update(highlight_span_start=pos, highlight_span_end=pos+len(span),
                                       highlight_span_text=span)
            if self.highlight is None:
                self.highlight = {
                    "doc_id": self.citations[n-1]["doc_id"], "chunk_id": src.chunk_id,
                    "sentence_id": src.sid, "sent_start": src.start, "sent_end": src.end,
                    "span_start": pos, "span_end": pos + len(span), "span_text": span,
                }
        return f"[{n}]"

    def result(self, lead, body, bridges, *, table=False, refused=False, ambiguous=False):
        origin = "relation_table" if table else "relation_join" if bridges else "typed_measurement"
        return JoinedAnswer(lead + ("\n\n" + body if body else ""), self.citations, {
            "lead_answer": lead, "answer_type": "table" if table else "multihop" if bridges else "factoid",
            "evidence_chain": self.chain, "highlight_target": self.highlight,
            "derivation": body, "v7_reasoning": {
                "final_origin": origin, "evidence_chain_complete": not refused,
                "multiple_values": ambiguous,
            },
        }, bridges, refused)


def _distinct(values):
    unique = {}
    for v in values:
        unique.setdefault(v.text, v)
    return list(unique.values())


def _table(ev, idx, links, metrics, roles, query):
    # Keep the first occurrence of a repeated link (e.g. overlapping chunks).
    rows = {}
    for link in links:
        rows.setdefault((link.host.casefold(), link.item.casefold()), link)
    lines = []
    headers = ["Đối tượng", "Thiết bị / hệ thống"] + metrics + roles
    missing = multiple = False
    for link in list(rows.values())[:30]:
        ref = ev.cite(link.source)
        cells = [f"{link.host} {ref}", f"{link.item} {ref}"]
        for name in metrics + roles:
            vals = _distinct(idx.values(link.item, name, query) if name in metrics
                             else idx.roles.get((link.host.casefold(), name), []))
            missing |= not vals
            multiple |= len(vals) > 1
            cells.append(" / ".join(f"{v.text} {ev.cite(v.source, v.text)}" for v in vals) or "Chưa rõ")
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    head = "| " + " | ".join(headers) + " |\n|" + "---|" * len(headers)
    note = []
    if missing:
        note.append("“Chưa rõ” nghĩa là chưa tìm được bằng chứng trong nguồn đã chọn.")
    if multiple:
        note.append("Có ô có nhiều giá trị, xem từng nguồn trước khi kết luận.")
    if len(rows) > len(lines):
        note.append(f"Đang hiển thị {len(lines)}/{len(rows)} dòng.")
    result = ev.result(f"**{len(rows)} liên kết** trong các nguồn đã chọn.",
                     head + "\n" + "\n".join(lines) + ("\n\n" + " ".join(note) if note else ""),
                     list(dict.fromkeys(v.item for v in list(rows.values())[:30])), table=True, ambiguous=multiple)
    result.telemetry["v7_reasoning"]["evidence_chain_complete"] = not missing
    return result


def _lookup(ev, links, values, subject="", *, inverse=False):
    proofs = []
    bridges = []
    for link in links:
        proofs.append(f"{link.host} → {link.item} {ev.cite(link.source)}")
        bridges.append(link.host if inverse else link.item)
    vals = _distinct(values)
    if not vals:
        return ev.result("Chưa đủ bằng chứng để xác định từ các nguồn đã chọn.",
                         "\n\n".join(proofs), bridges, refused=True)
    cited = [f"**{v.text}** {ev.cite(v.source, v.text)}" for v in vals]
    if len(cited) > 1:
        return ev.result("Có nhiều kết quả, chưa thể chốt một giá trị duy nhất.",
                         "\n\n".join(proofs + [f"{c} — {v.source.text}" for c, v in zip(cited, vals)]),
                         bridges, ambiguous=True)
    # ContextResolver uses the first bold entity as the next pronoun's referent.
    lead = f"**{subject}** — {cited[0]}" if subject else cited[0]
    return ev.result(lead, "\n\n".join(proofs + [vals[0].source.text]), bridges)


def _by_actor(ev, idx, q, role, metric):
    """Actor -> managed entity -> installed item -> measurement."""
    paths = {}
    for link in idx.links:
        for actor in idx.roles.get((link.host.casefold(), role), ()):
            if _contains(q, fold_vi(actor.text)):
                first = Link(actor.text, link.host, actor.source)
                paths[(actor.text, link.host, link.item)] = (first, link)
    if not paths:
        return None
    if len(paths) != 1:
        lines = [f"{a.host} {ev.cite(a.source)} → {b.host} → {b.item} {ev.cite(b.source)}"
                 for a, b in paths.values()]
        return ev.result("Có nhiều thiết bị phù hợp. Bạn muốn hỏi thiết bị nào?",
                         "\n\n".join(lines), [b.item for a, b in paths.values()], ambiguous=True)
    first, second = next(iter(paths.values()))
    return _lookup(ev, [first, second], idx.values(second.item, metric, q), second.item)


def answer_relational(query: str, graph: FactGraphIndex) -> Optional[JoinedAnswer]:
    """Return None for unsupported plans so the ordinary retriever keeps ownership."""
    q = fold_vi(query)
    metrics = [k for k, (_, p) in _METRICS.items() if p.search(q)]
    if _RETENTION in metrics and not is_semantic_recovery_enabled():
        return None
    roles = [k for k, p in _ROLES.items() if p.search(q)]
    table = bool(_TABLE.search(q))
    find_item = bool(_WHICH_ITEM.search(q) and _USES.search(q))
    if not (metrics or roles or find_item) or _NEGATIVE.search(q) or not graph.source_chunks:
        return None
    if plan_query(query).answer_type in ("binary", "comparison") or _words(
        r"so sanh|compare|why|tai sao|vi sao|cao nhat|thap nhat|nhieu nhat|highest|lowest|difference|chenh"
    ).search(q):
        return None
    ids = _ids(query)
    via_actor = bool(len(metrics) == len(roles) == 1 and not ids and not find_item)
    if not table and ((not via_actor and len(metrics) + len(roles) + int(find_item) != 1) or len(ids) > 1
                      or _MULTI_CLAUSE.search(q)):
        return None
    ev = _Evidence(graph)
    if table:
        if not _words(r"thiet bi|may|he thong|san pham|devices?|systems?|equipment|models?").search(q):
            return None
        idx = graph.relations
        requested_ids = {x.casefold() for x in ids}
        links = [l for l in idx.links if not ids or l.item.casefold() in requested_ids]
        specific = [l for l in links if _contains(q, fold_vi(l.host))]
        if not specific:
            if not _words(r"tung|moi|tat ca|cac|all|each|per|every").search(q):
                return None
            links = [l for l in links if (m := _HOST.match(l.host)) and _contains(q, fold_vi(m.group(1)))]
        return _table(ev, idx, specific or links, metrics, roles, q) if specific or links else None

    if find_item:
        matches = [l for l in graph.relations.links if _contains(q, fold_vi(l.host))]
        if not matches or len({l.host.casefold() for l in matches}) != 1:
            return None
        return _lookup(ev, [], [Value(l.item, l.source) for l in matches])

    if roles and not via_actor:
        if not _WHO.search(q):
            return None
        idx = graph.relations
        if not _USES.search(q):
            targets = [t for t, name in idx.targets.items() if _contains(q, fold_vi(name))]
            if len(targets) != 1:
                return None
            values = idx.roles.get((targets[0], roles[0]), [])
            return _lookup(ev, [], values) if values else None
        if len(ids) != 1:
            return None
        links = [l for l in idx.links if l.item.casefold() == ids[0].casefold()]
        if not links:
            return None
        if len({l.host.casefold() for l in links}) > 1:
            return _table(ev, idx, links, [], roles, q)
        values = [v for l in links for v in idx.roles.get((l.host.casefold(), roles[0]), [])]
        return _lookup(ev, links[:1], values, inverse=True)

    if not _words(r"bao nhieu|bao lau|may (?:w|kw|thang|nam|gio)|la gi|muc nao|what|how").search(q):
        return None
    if _words(r"gia tien|gia mua|chi phi|kinh phi|thay doi|tang|giam|price of|cost|increase|decrease").search(q):
        return None
    idx = graph.relations
    if via_actor:
        return _by_actor(ev, idx, q, roles[0], metrics[0])
    links = [l for l in idx.links if _contains(q, fold_vi(l.host))]
    if links:
        if len({l.host.casefold() for l in links}) != 1:
            return None
        if ids:
            links = [l for l in links if l.item.casefold() == ids[0].casefold()]
        if not links:
            return None
        if len({l.item.casefold() for l in links}) > 1:
            body = "\n\n".join(f"{l.host} → {l.item} {ev.cite(l.source)}" for l in links)
            return ev.result("Có nhiều thiết bị phù hợp. Bạn muốn hỏi thiết bị nào?", body,
                             [l.item for l in links], ambiguous=True)
        return _lookup(ev, links[:1], idx.values(links[0].item, metrics[0], q), links[0].item)

    if len(ids) != 1 or _USES.search(q):
        return None
    values = idx.values(ids[0], metrics[0], q)
    if not values and _DATASET.search(q) and (ids[0].casefold(), metrics[0]) in idx.metrics:
        return ev.result("Chưa tìm thấy kết quả cho tập dữ liệu được hỏi trong các nguồn đã chọn.",
                         "", [], refused=True)
    return _lookup(ev, [], values, ids[0]) if values else None
