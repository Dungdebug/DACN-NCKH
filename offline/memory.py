"""Durable, versioned SA-CMS. SQLite owns the source, RAM is rebuildable."""

import hashlib
import io
import json
import re
import sqlite3
import tempfile
import threading
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from webapp.cms_memory import MultiTimescaleMemory
from webapp.doc_parser import extract_file_report

from .ranking import STOP, Index, Terms, fold, paired, ratio, words


def split_blocks(text):
    path = []
    page = 0
    buf = []
    table = ""

    def flush():
        if buf:
            yield (" › ".join(path) or "Nội dung", page, " ".join(buf))
            buf.clear()

    lines = text.splitlines() + [""]
    for line_no, line in enumerate(lines):
        s = line.strip()
        marker = re.fullmatch(r"=== PAGE (\d+) ===", s)
        heading = re.match(r"^(#{1,6})\s+(.+)", s)
        numbered = re.match(
            r"^(?:Chương |CHƯƠNG |Điều )?(\d+(?:\.\d+)*)[.)]?\s+[A-ZÀ-Ỹ]", s
        )
        is_title = (
            numbered
            and len(s) < 110
            and not s.endswith((".", ",", ";"))
            and ("." in numbered[1] or s.startswith(("Chương ", "CHƯƠNG ", "Điều ")))
        )
        row = s.startswith("|")
        if (
            not s
            or marker
            or heading
            or is_title
            or row
            or len(" ".join(buf)) + len(s) > 1050
            or re.match(r"^[-•*]\s", s)
        ):
            yield from flush()
        if not row:
            table = ""
        if marker:
            page = int(marker[1])
            continue
        if heading or is_title:
            level = len(heading[1]) if heading else numbered[1].count(".") + 1
            if is_title and not heading:
                parent = numbered[1].rpartition(".")[0]
                if not parent or not path or not path[0].startswith(parent + " "):
                    path = []
            path = path[: level - 1] + [heading[2] if heading else s]
            continue
        if row:
            if not table:
                table = s
                if line_no + 2 >= len(lines) or not lines[
                    line_no + 2
                ].strip().startswith("|"):
                    yield (" › ".join(path) or "Bảng", page, s)
                continue
            if set(s) <= {"|", "-", ":", " "}:
                continue
            yield (" › ".join(path) or "Bảng", page, table + "\n" + s)
            continue
        while len(s) > 1150:
            k = max(s.rfind(". ", 500, 1100) + 1, s.rfind(" ", 950, 1100))
            if k <= 0:
                k = 1050
            yield (" › ".join(path) or "Nội dung", page, s[:k])
            s = s[k:].strip()
        if s:
            buf.append(s)
    yield from flush()


SCHEMA = """
CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,name TEXT,raw BLOB,extracted TEXT,report TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS current(name TEXT PRIMARY KEY,id TEXT REFERENCES versions(id),enabled INTEGER);
CREATE TABLE IF NOT EXISTS blocks(id TEXT REFERENCES versions(id),pos INTEGER,section TEXT,page INTEGER,body TEXT,PRIMARY KEY(id,pos));
CREATE TABLE IF NOT EXISTS turns(seq INTEGER PRIMARY KEY,session TEXT,q TEXT,result TEXT);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session,seq);
CREATE TABLE IF NOT EXISTS traces(session TEXT,id TEXT,level INTEGER,node TEXT,value REAL,stamp INTEGER,PRIMARY KEY(session,id,level,node));
"""


class Library:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.key = None
        with self.connect() as db:
            db.execute("pragma journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("pragma foreign_keys=ON")
        db.execute("pragma synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, name, raw):
        name = Path(name.replace("\\", "/")).name
        ext = Path(name).suffix.lower()
        if ext not in {".docx", ".pdf", ".txt", ".md"} or len(raw) > 32 * 1024**2:
            raise ValueError("Chỉ nhận PDF, DOCX, Markdown hoặc TXT tối đa 32 MiB.")
        if ext == ".docx":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                if sum(i.file_size for i in z.infolist()) > 128 * 1024**2:
                    raise ValueError("DOCX quá lớn khi giải nén.")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / ("input" + ext)
            f.write_bytes(raw)
            report = extract_file_report(f)
            if ext == ".docx":
                from .ocr import read_scans

                read_scans(raw, report)
        blocks = list(split_blocks(report.text))
        if not blocks:
            raise ValueError(
                "Không đọc được nội dung. Kiểm tra OCR hoặc mật khẩu. Bản trước vẫn được giữ."
            )
        vid = hashlib.sha256(name.encode() + b"\0" + raw).hexdigest()
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "insert or ignore into versions(id,name,raw,extracted,report) values(?,?,?,?,?)",
                (vid, name, raw, report.text, json.dumps(report.to_dict())),
            ).rowcount:
                db.executemany(
                    "insert into blocks values(?,?,?,?,?)",
                    ((vid, n, *b) for n, b in enumerate(blocks)),
                )
            db.execute("insert or replace into current values(?,?,1)", (name, vid))
        return vid

    def activate(self, vid, enabled=True):
        with self.lock, self.connect() as db:
            if not db.execute(
                "insert or replace into current select name,id,? from versions where id=?",
                (int(enabled), vid),
            ).rowcount:
                raise ValueError("Không tìm thấy phiên bản.")

    def list(self):
        with self.connect() as db:
            return [
                dict(
                    name=n,
                    id=v,
                    active=bool(a),
                    enabled=bool(e and a),
                    created=t,
                    report=json.loads(r),
                )
                for n, v, a, e, t, r in db.execute(
                    "select v.name,v.id,v.id=c.id,c.enabled,created,report from versions v join current c on v.name=c.name order by v.name,v.rowid desc"
                )
            ]

    def backup(self, dest):
        with self.connect() as db, sqlite3.connect(dest) as out:
            db.backup(out)
            if out.execute("pragma integrity_check").fetchone()[0] != "ok":
                raise ValueError("Bản sao không toàn vẹn.")

    def _load(self, db):
        key = tuple(
            db.execute("select id,name from current where enabled=1 order by name")
        )
        if self.key == key:
            return
        mem = MultiTimescaleMemory(max_cached_docs=max(64, len(key)))
        chunks = []
        for vid, name in key:
            group = []
            for pos, sec, page, body in db.execute(
                "select pos,section,page,body from blocks where id=? order by pos",
                (vid,),
            ):
                group.append(
                    SimpleNamespace(
                        doc_id=vid,
                        doc_name=name,
                        section=sec,
                        page=page,
                        text=body,
                        pos=pos,
                        chunk_id=f"{vid}:{pos}",
                        section_id=vid + sec,
                        parent_section_id=vid + sec.rpartition(" › ")[0]
                        if " › " in sec
                        else None,
                    )
                )
            mem.index_document(vid, name, group)
            chunks.extend(group)
        idx = Index([x.section + "\n" + x.text for x in chunks])
        self.chunks, self.cms, self.idx, self.key = chunks, mem, idx, key

    def history(self, session):
        with self.connect() as db:
            return [
                dict(q=q, **json.loads(r))
                for q, r in db.execute(
                    "select q,result from turns where session=? order by seq desc limit 30",
                    (session,),
                )
            ][::-1]

    def ask(self, query, session="default"):
        query = query.strip()
        if not query or len(query) > 1200:
            raise ValueError("Câu hỏi cần từ 1 đến 1200 ký tự.")
        with self.lock, self.connect() as db:
            db.execute("begin immediate")
            self._load(db)
            step = (
                db.execute(
                    "select count(*) from turns where session=?", (session,)
                ).fetchone()[0]
                + 1
            )
            result = self._answer(db, query, session, step)
            db.execute(
                "insert into turns(session,q,result) values(?,?,?)",
                (session, query, json.dumps(result, ensure_ascii=False)),
            )
            return result

    def _answer(self, db, query, session, step):
        valid = dict(self.key)
        refusal = dict(
            answer="Chưa tìm thấy đủ bằng chứng trong tài liệu đang bật. Bạn có thể nêu rõ mục hoặc tên đối tượng cần tra cứu.",
            sources=[],
        )
        if not valid:
            return dict(answer="Hãy thêm hoặc bật tài liệu trước khi hỏi.", sources=[])
        follow = bool(
            re.search(
                r"^(con |vay |the |va )|\b(no|muc do|tren day|nay thi|do thi|ho thi|trong do|tiep theo)\b",
                fold(query),
            )
        )
        context = ""
        if follow:
            for row in db.execute(
                "select result from turns where session=? order by seq desc limit 4",
                (session,),
            ):
                prev = json.loads(row[0])["sources"]
                if not prev:
                    continue
                if prev[0]["id"] in valid:
                    context = prev[0]["section"]
                break
        q = Terms(query + " " + context)
        raw = Terms(query)
        ids = self.idx.candidates(q, 40)
        if context:
            ids = list(dict.fromkeys(self.idx.candidates(raw, 20) + ids))
        if not ids:
            return refusal
        ranked = self.idx.rank(q, ids)
        ordered = paired(self.idx, q, ids)
        # Reciprocal rank retains scale across heterogeneous document collections.
        prior = {j: 1 / (1 + k * 0.32) for k, (_, j) in enumerate(ordered)}

        def chunk(i):
            return self.chunks[i]

        route = self.cms.route_bottom_up(
            query, [(p, chunk(i)) for p, i in ranked], set(valid)
        )
        # Lazy decay in session turns. A version change isolates all old traces.
        trace = {}
        if context:
            for v, l, n, x, t in db.execute(
                "select id,level,node,value,stamp from traces where session=?",
                (session,),
            ):
                trace[v, l, n] = x * (0.45, 0.8, 0.94)[l] ** (step - t)

        def nodes(ch):
            return [str(ch.pos), ch.section, "*"]

        ignore = set(words(fold(" ".join(STOP)))) | set(
            "con vay thi nao nhu the gi giup toi hay tom tat liet ke cung cap lau duoc hoat dong moi can muon duoi day bao gom trinh bay chi tiet noi dung".split()
        )
        need = raw.fs - ignore
        need -= set(
            "what is are the of for in how many a an which does do and to used by on with as can why".split()
        )
        if not need:
            if (
                re.search(r"\b(tom tat|liet ke|muc luc|noi dung chinh)\b", fold(query))
                and len(valid) == 1
            ):
                src = []
                seen = set()
                for ch in self.chunks:
                    if ch.section in seen or fold(ch.section).startswith(
                        ("muc luc", "danh muc")
                    ):
                        continue
                    seen.add(ch.section)
                    src.append(
                        dict(
                            id=ch.doc_id,
                            name=ch.doc_name,
                            section=ch.section,
                            page=ch.page,
                            pos=ch.pos + 1,
                            text=ch.text,
                        )
                    )
                    if len(src) == 6:
                        break
                if src:
                    return dict(
                        answer="Một số đoạn mở đầu theo mục\n\n"
                        + "\n\n".join(
                            f"[{k}] {item['section']}\n{item['text']}"
                            for k, item in enumerate(src, 1)
                        ),
                        sources=src,
                    )
            return refusal
        unknown = need - self.idx.idf.keys()
        if (
            any(fold(x) in unknown and len(x) > 2 for x in raw.names if x != raw.w[0])
            or len(unknown) / len(need) > 0.5
            or (len(unknown) >= 2 and len(unknown) / len(need) > 0.14)
        ):
            return refusal
        anchors = {
            x
            for x in need
            if any(c.isdigit() for c in x)
            and any(c.isalpha() for c in x)
            and x in self.idx.idf
        }
        # Content-only cues must outrank table of contents and parent-title repetition.
        short = len(need) <= 4

        def heading(ch):
            leaf = ch.section.split(" › ")[-1]
            return set(words(fold(leaf)))

        # Distinct terms and phrases matter more than repeated section headings.
        weights = {t: 0.25 + self.idx.idf.get(t, 3) for t in sorted(need)}
        denom = sum(weights.values())

        def mass(ts):
            return sum(w for t, w in weights.items() if t in ts) / denom

        pairs = {z for z in raw.bi if set(z) & need}

        def lexical(d):
            return (
                0.52 * mass(d.fs)
                + 0.31 * ratio(pairs, d.bi)
                + 0.17 * ratio(raw.tri, d.tri)
            )

        lex = {i: lexical(self.idx.docs[i]) for _, i in ranked}
        content = {i: Terms(chunk(i).text) for _, i in ranked}

        def score(pair):
            p, i = pair
            ch = chunk(i)
            v = ch.doc_id
            m = sum(trace.get((v, l, n), 0) for l, n in enumerate(nodes(ch))) / 3
            leaf = heading(ch)
            title = mass(leaf)
            exact = " ".join(raw.f) in " ".join(content[i].f)
            penalty = (
                0.65
                if fold(ch.section).startswith(
                    ("muc luc", "danh muc hinh", "table of contents", "danh muc bang")
                )
                else 0
            )
            boost = (
                0.48 * ratio(anchors, self.idx.docs[i].fs)
                + 0.16 * title
                + 0.10 * exact
                + 0.08 * mass(content[i].fs)
                - penalty
            )
            if (
                short
                and title > 0.78
                and (ch.pos == 0 or i == 0 or chunk(i - 1).section != ch.section)
            ):
                boost += 0.13
            return (
                boost
                + 0.16 * prior[i]
                + 0.12 * p
                + 0.32 * lex[i]
                + 0.22 * lexical(content[i])
                + 0.08 * route["section_boost"].get((v, ch.section), 0)
                + 0.07 * route["document_boost"].get(v, 0)
                + 0.12 * m
            )

        scores = {i: score((p, i)) for p, i in ranked}
        ranked.sort(key=lambda pair: -scores[pair[1]])
        p, i = ranked[0]
        first = chunk(i)
        coverage = ratio(need, self.idx.docs[i].fs)
        if anchors - self.idx.docs[i].fs:
            return refusal
        if context and not (need & content[i].fs) and not (need & heading(first)):
            return refusal
        if coverage < 0.32 or (coverage < 0.55 and lex[i] < 0.22 and p < 0.18):
            return refusal
        multi = bool(
            re.search(
                r"\b(va|gom|liet ke|so sanh|cac|tom tat|nhung|phan loai)\b", fold(query)
            )
        )
        selected = [i]
        # Identify a heading or ancestor that explains most of a topic request.
        prefix = None
        for j, name in reversed(list(enumerate(first.section.split(" › ")))):
            if ratio(need, set(words(fold(name)))) >= 0.78 or (
                not multi
                and len(need) > 4
                and len(need & set(words(fold(name)))) >= 4
                and ratio(need, set(words(fold(name)))) >= 0.45
            ):
                prefix = " › ".join(first.section.split(" › ")[: j + 1])
                break
        if not prefix and (short or first.text.endswith(":") or multi):
            prefix = (
                first.section
                if first.section not in ("Nội dung", "Bảng")
                and (short or first.text.endswith(":") or mass(heading(first)) > 0.32)
                else None
            )
        if short and not multi:
            # Match a requested topic across possible ancestors, not just repeated body terms.
            matches = [
                (len(part), c.section.split(" › ")[: k + 1])
                for c in self.chunks
                if c.doc_id == first.doc_id
                for k, part in enumerate(c.section.split(" › "))
                if need <= set(words(fold(part)))
            ]
            if matches:
                match = min(matches, key=lambda t: (len(t[1]), t[0]))
                prefix = " › ".join(match[1])
        if (
            prefix
            and not short
            and not first.text.endswith(":")
            and mass(heading(first)) < 0.25
            and len(need) > 6
        ):
            prefix = None
        if prefix:
            family = [
                j
                for j, c in enumerate(self.chunks)
                if c.doc_id == first.doc_id
                and (c.section == prefix or c.section.startswith(prefix + " › "))
            ]
            seen_sections = set()
            for j in family:
                sec = chunk(j).section
                if sec not in seen_sections and j not in selected and len(selected) < 7:
                    selected.append(j)
                seen_sections.add(sec)
            for j in family:
                if len(selected) >= 8:
                    break
                if j not in selected:
                    selected.append(j)
        covered = set(self.idx.docs[i].fs)
        if multi:
            for clause in re.split(r"\s+(?:và|va|and)\s+|[;?]", query, flags=re.I):
                if clause == query or len(selected) >= 8:
                    continue
                sub = Terms(clause)
                keys = sub.fs & need
                if len(keys) < 2:
                    continue
                cand = [
                    j
                    for j in self.idx.candidates(sub, 40)
                    if chunk(j).doc_id == first.doc_id
                ]
                if not cand:
                    continue

                def evidence(j):
                    d = self.idx.docs[j]
                    return (
                        0.52 * ratio(keys, d.fs)
                        + 0.28 * ratio(sub.bi, d.bi)
                        + 0.2 * ratio(keys, Terms(chunk(j).text).fs)
                    )

                j = max(cand, key=evidence)
                if j not in selected and evidence(j) > 0.29:
                    selected.append(j)
                    covered.update(self.idx.docs[j].fs)
            remaining = [j for _, j in ranked if j not in selected]
            while remaining and len(selected) < 6:
                j = max(
                    remaining,
                    key=lambda k: scores[k] + 0.6 * mass(self.idx.docs[k].fs - covered),
                )
                remaining.remove(j)
                gain = mass(self.idx.docs[j].fs - covered)
                same = (
                    chunk(j).doc_id == first.doc_id
                    and chunk(j).section == first.section
                )
                if (
                    gain > 0.035
                    and lex[j] > 0.105
                    and (
                        same
                        or chunk(j).doc_id == first.doc_id
                        or "so sanh" in fold(query)
                    )
                ) or (same and scores[j] >= 0.58 * scores[i]):
                    selected.append(j)
                    covered.update(self.idx.docs[j].fs)
        if first.text.endswith(":") or (multi and not prefix):
            for j in range(i + 1, min(len(self.chunks), i + 6)):
                ch = chunk(j)
                if (
                    len(selected) >= 8
                    or ch.doc_id != first.doc_id
                    or ch.section != first.section
                ):
                    break
                if j not in selected and (
                    first.text.endswith(":") or ch.text.startswith(("-", "•"))
                ):
                    selected.append(j)
        if first.text.endswith(":") or (multi and not prefix):
            for j in range(i + 1, min(i + 6, len(self.chunks))):
                if (
                    len(selected) >= 8
                    or chunk(j).doc_id != first.doc_id
                    or not chunk(j).section.startswith(first.section + " › ")
                ):
                    break
                if j not in selected:
                    selected.append(j)
        # Limit repeated context in replies with long source paragraphs.
        sources = []
        seen = set()
        budget = 0
        for j in selected:
            ch = chunk(j)
            if ch.text in seen or (budget + len(ch.text) > 3300 and len(sources) >= 2):
                continue
            budget += len(ch.text)
            seen.add(ch.text)
            sources.append(
                dict(
                    id=ch.doc_id,
                    name=ch.doc_name,
                    section=ch.section,
                    page=ch.page,
                    pos=ch.pos + 1,
                    text=ch.text,
                )
            )
        for l, n in enumerate(nodes(first)):
            row = db.execute(
                "select value,stamp from traces where session=? and id=? and level=? and node=?",
                (session, first.doc_id, l, n),
            ).fetchone()
            decay = (0.45, 0.8, 0.94)[l]
            x = (row[0] * decay ** (step - row[1]) if row else 0) + (1 - decay)
            db.execute(
                "insert or replace into traces values(?,?,?,?,?,?)",
                (session, first.doc_id, l, n, x, step),
            )
        # Display each distinct leaf heading once.
        pieces = []
        labels = set()
        for k, source in enumerate(sources, 1):
            label = source["section"].split(" › ")[-1]
            title = label + "\n" if label not in labels and label != "Nội dung" else ""
            labels.add(label)
            pieces.append(f"[{k}] {title}{source['text']}")
        return dict(
            answer="\n\n".join(pieces),
            sources=sources,
            context=context,
            rank_score=round(p, 4),
        )
