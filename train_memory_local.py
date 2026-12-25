"""Fit a lightweight relevance scorer for SA-CMS fact cards. No network or encoder required."""
from pathlib import Path
import json, random
import numpy as np
from src.unified_encoder.dataset_builder import _load_external_vi_qa_pairs

def fit(root):
    groups=[]
    for split in ['train','val']:
        rows=_load_external_vi_qa_pairs(root/'data/external_vi_qa',split,max_pairs=0,rng=random.Random(42))
        if not rows:
            raise ValueError(f"Missing {split} pairs")
        x=np.array([[1.]+p.lex_features for p in rows])
        y=np.array([p.rel_label for p in rows],float)
        groups.append((x,y,{' '.join(p.query.casefold().split()) for p in rows}))
    x,y,q=groups[0]
    v,t,r=groups[1]
    if q & r:
        raise ValueError(f"{len(q&r)} queries overlap")
    w=np.zeros(5)
    for _ in range(350):
        pred=1/(1+np.exp(-x@w))
        w-=.8*(x.T@(pred-y)/len(y)+.001*w)
    a=v@w>=0
    tp=int((a*t).sum())
    report=dict(weights=w.tolist(),train=len(y),validation=len(t),query_overlap=len(q&r),
                relevance_f1=round(2*tp/(a.sum()+t.sum()),5),positive_support=int(t.sum()))
    print(report)
    (root/'webapp/memory_weights.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    fit(Path(__file__).resolve().parent)
