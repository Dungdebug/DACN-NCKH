"""Train a small heading detector from local PDF/DOCX weak labels."""
from pathlib import Path
import argparse, random, json
import numpy as np
from src.unified_encoder.dataset_builder import extract_pdf_structure_samples,extract_docx_structure_samples

def fit(paths,output):
    samples=[]
    for i,p in enumerate(sorted(set(Path(p).resolve() for p in paths))):
        if not p.is_file() or p.suffix.lower() not in ('.pdf','.docx'):
            raise ValueError(p)
        args=p,str(i),'train'
        rows,_=extract_pdf_structure_samples(*args,rng=random.Random(42)) if p.suffix.lower()=='.pdf' else extract_docx_structure_samples(*args)
        samples.extend(rows)
    x=np.array([r.layout_features for r in samples])
    y=np.array([r.label in {'CHAPTER','SECTION','SUBSECTION'} for r in samples],float)
    if min(y.sum(),len(y)-y.sum())<5:
        raise ValueError("Cần ít nhất 5 tiêu đề và 5 dòng khác. Hãy bổ sung tài liệu.")
    mean=x.mean(0)
    scale=x.std(0).clip(.15)
    z=np.column_stack([np.ones(len(y)),(x-mean)/scale])
    w=np.zeros(z.shape[1])
    weights=np.where(y,0.5/y.mean(),0.5/(1-y.mean()))
    for _ in range(600):
        pred=1/(1+np.exp(-np.clip(z@w,-30,30)))
        w-=.15*(z.T@((pred-y)*weights)/len(y)+.012*w)
    data=dict(n=len(y),headings=int(y.sum()),mean=mean.tolist(),scale=scale.tolist(),weights=w.tolist())
    Path(output).write_text(json.dumps(data,indent=2),encoding='utf8')
    print('Rows',len(y),'heading labels',int(y.sum()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("files",nargs='+')
    parser.add_argument("--output",default="webapp/layout_weights.json")
    args=parser.parse_args()
    fit(args.files,args.output)
