"""Associate PDF lines with typography without replacing extracted text."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median
import unicodedata, json, math

def key(line):
    return ''.join(unicodedata.normalize('NFC',line).casefold().split())

def capture(doc):
    lines=[]
    sizes=[]
    edges=Counter()
    for i,page in enumerate(doc,1):
        seen=set()
        for b in page.get_text("dict",flags=0)['blocks']:
            for line in b.get('lines',[]):
                spans=[s for s in line['spans'] if s['text'].strip()]
                if not spans:
                    continue
                name=key(''.join(s['text'] for s in spans))
                main=max(spans,key=lambda s:len(s['text']))
                size=main['size']
                sizes.append(size)
                y=line['bbox'][1]/max(1,page.rect.height)
                edge=y<.09 or y>.92
                if edge:
                    seen.add(name)
                lines.append((i,name,size,bool(main['flags']&16),y,edge))
        edges.update(seen)
    base=max(1,median(sizes)) if sizes else 1
    return {(i,s):dict(font_size_ratio=size/base,is_bold=bold,page_pos_ratio=y,
                       running=edge and edges[s]>=max(3,math.ceil(len(doc)*.6)))
            for i,s,size,bold,y,edge in lines}

@lru_cache(maxsize=1)
def model():
    return json.loads(Path(__file__).with_name("layout_weights.json").read_text(encoding="utf8"))

def level(line,m):
    if not m or m.get('running') or m['font_size_ratio']<1.1:
        return None
    from src.unified_encoder.model import extract_layout_features
    f=extract_layout_features(line,**{k:m[k] for k in ('font_size_ratio','is_bold','page_pos_ratio')})
    d=model()
    score=d['weights'][0]+sum(w*(x-u)/s for w,x,u,s in zip(d['weights'][1:],f,d['mean'],d['scale']))
    if score<1.1 or f[-1] or f[-2] or f[9]:
        return None
    return 1 if f[0]>=1.48 else 2 if f[0]>=1.22 else 3
