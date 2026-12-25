"""Local extractive checks for the hybrid web route. No model downloads."""
import re
import unicodedata
from html import escape

def fold(text):
    text = unicodedata.normalize("NFD", text.lower().replace("Đ","D").replace("đ","d"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
STOP = set("la cua nam vao trong cho biet hay vui long toi bao nhieu may co duoc dat bang muc so va".split())
NUM = re.compile(r"\d+(?:[.,]\d+)*")
def rows(text):
    """Keep Markdown column labels together with their cells."""
    headers = None
    for line in text.splitlines():
        if line.count("|") >= 2:
            cells = [v.strip() for v in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", v) for v in cells):
                continue
            if headers is None:
                headers = cells
            elif len(headers)==len(cells):
                for label, value in zip(headers[1:],cells[1:]):
                    if value:
                        yield f"{headers[0]} {cells[0]} — {label}: {value}"
            continue
        headers = None
        for s in re.split(r"(?<=[.!?;])\s+",line):
            if s.strip():
                yield s.strip()

def verify(query, citations):
    q = fold(query)
    years = list(dict.fromkeys(YEAR.findall(q)))
    if not years or len(years)>4 or not re.search(r"\b(bao nhieu|so lieu|so sanh)\b",q):
        return None
    if re.search(r"\b(vi sao|tai sao|tinh toan|chenh lech|tom tat|giai thich|trung binh)\b",q):
        return None
    percent = "phan tram" in q or "%" in query
    core = YEAR.sub("",q.replace("so sanh","").replace("so lieu","").replace("phan tram",""))
    topics = [set(part.split())-STOP for part in re.split(r"\bva\b",core)]
    topics = [t for t in topics if t]
    if not topics or len(topics)>3 or sum(map(len,topics))>6:
        return None
    facts = []
    for c in citations:
        for line in rows(c.get("text","")):
            if len(line)>700 or line.endswith("?"):
                continue
            vals = NUM.findall(YEAR.sub("",line))
            if not vals or (percent and "%" not in line and "phan tram" not in fold(line)):
                continue
            facts.append((line,c,set(fold(line).split()),set(YEAR.findall(line)),vals))
    selected, missing, ambiguous = [], [], False
    for year in years:
        for i,topic in enumerate(topics):
            hits = [(s,c,v) for s,c,w,y,v in facts if y=={year} and topic<=w]
            if not hits:
                missing.append(year if len(topics)==1 else f"{year} (ý {i+1})")
                continue
            values = set()
            for s,c,v in sorted(hits,key=lambda x:len(x[0])):
                key=fold(s)
                if any(fold(prev)==key for prev,_ in selected):
                    continue
                values.add(tuple(v))
                if len(values)>1:
                    ambiguous=True
                if len(values)<=3:
                    selected.append((s,c))
    lines, refs = [], []
    if ambiguous:
        lines.append("Có nhiều số liệu khác nhau. Bạn hãy kiểm tra phạm vi của từng nguồn trước khi chọn số liệu.")
    for s,c in selected:
        if c not in refs:
            refs.append(c)
        lines.append(f"- {escape(s)} [{refs.index(c)+1}]")
    if missing:
        lines.append("Chưa đủ bằng chứng cho " + ", ".join(missing) + " trong các đoạn đã truy xuất.")
    return "\n\n".join(lines), [dict(c,index=i+1) for i,c in enumerate(refs)]

def improve(result,query,mode):
    if mode not in ('hybrid_sa_cms','cms_rag') or result.get('clarification_needed'):
        return result
    citations=result.get('citations') or []
    if not citations or any(c.get('is_section_exact') for c in citations):
        return result
    if (result.get("telemetry") or {}).get("contradictions_count") or (result.get('evidence_verification') or {}).get('contradictions'):
        return result
    decision=verify(query,citations) or complete_list(query,citations)
    if decision is None:
        return result
    answer,refs=decision
    return dict(result,answer=answer,citations=refs,
                telemetry=dict(result.get('telemetry') or {}, local_evidence_check=True,
                               retained_sources=len(refs), refused=not refs))

def complete_list(query,citations):
    """Only expand explicitly labeled lists in retrieved text."""
    q=fold(query)
    if not re.search(r'\b(gom|liet ke|cac buoc|danh sach)\b',q):
        return None
    topic=set(q.split())-set("hay liet ke gom co cac nhung gi nao la va cua bao cho toi danh sach".split())
    if len(topic)<2:
        return None
    for cite in citations:
        lines=[s.strip() for s in cite.get('text','').splitlines() if s.strip()]
        for idx,title in enumerate(lines):
            if not title.endswith(':') or not topic<=set(fold(title).split()):
                continue
            items=[]
            for s in lines[idx+1:]:
                if not re.match(r'^(?:[-+•*]|\d+[.)]|[a-z]\)|[Bb]ước \d+:?)\s+',s):
                    break
                items.append(s)
            if 2<=len(items)<=30 and sum(map(len,items))<4500:
                return escape(title)+' [1]\n\n'+'\n'.join(escape(s) for s in items),[dict(cite,index=1)]
    return None
