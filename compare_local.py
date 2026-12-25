"""Run from each project root with PYTHONPATH=. and an isolated workspace."""
import json,tempfile,os,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
os.environ.update(EMBED_BACKEND='hash',USE_HEAD2_STRUCTURE='0',USE_HEAD3_RERANK_REFUSAL='0')
from webapp.rag_engine import DocumentRAGEngine
from unicodedata import normalize
def norm(s):
    return ' '.join(normalize('NFC',s).casefold().split())
with tempfile.TemporaryDirectory() as tmp:
    e=DocumentRAGEngine(Path(tmp))
    root=Path('tests/benchmarks')
    docs={e.upload_document(p.name,p.read_bytes()).doc_id:p.stem for p in sorted((root/'corpus').glob('*.md'))}
    rows=[]
    for line in (root/'vi_rag_6bucket_gold.jsonl').read_text(encoding='utf8').splitlines():
        item=json.loads(line)
        r=e.answer_question(item['query'],mode=os.getenv('CMS_EVAL_MODE','hybrid_sa_cms'),active_doc_ids=list(docs))
        refs=r['citations']
        facts=item.get('required_facts',[])
        ids=[docs.get(c['doc_id']) for c in refs[:5]]
        rows.append(dict(id=item['id'],refuse=item['should_refuse'],empty=not refs,refused=r['telemetry'].get('refused'),
                         hit=bool(set(ids)&set(item['gold_doc_ids'])),facts=len(facts),
                         found=sum(norm(f) in norm(r['answer']) for f in facts),answer=r['answer']))
    Path(sys.argv[1]).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    for group in (False,True):
        sub=[r for r in rows if r['refuse']==group]
        print(group,len(sub),{k:sum(r[k] for r in sub) for k in ('empty','hit','facts','found')})
