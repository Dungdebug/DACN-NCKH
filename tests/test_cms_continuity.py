from webapp.cms_memory import MultiTimescaleMemory
from webapp.rag_engine import DocChunk

def chunks(d):
    return [DocChunk(chunk_id=f'{d}-{i}',doc_id=d,doc_name=d,section=f'Mục {i}',
                    text=f'Kết quả đo nhiệt độ tại trạm số {i} là 25 độ.',
                    section_id=str(i), parent_section_id=str(i-1) if i else None) for i in range(3)]

def test_eviction_and_cleanup():
    m=MultiTimescaleMemory()
    for i in range(70):
        m.index_document(str(i),str(i),chunks(str(i)))
    assert m.get_stats()['cold_documents']==6
    assert len(m.get_section_summaries('0'))==3
    r=m.route_bottom_up('nhiệt độ',[(1,chunks('0')[2])],{'0'})
    assert r['document_boost']=={'0':1.0}
    assert m.get_stats()['vector_rebuilds']==1
    m.record_version_delta('0',{'version':2})
    m.index_document('0','0',chunks('0'))
    assert m.get_version_deltas()
    m.remove_document('0')
    assert not m.get_version_deltas()
    m.record_version_delta('2',{'version':2})
    m.clear()
    assert not m.get_version_deltas() and not m.get_section_summaries('2')

def test_ancestry_and_scope():
    m=MultiTimescaleMemory()
    for d in ['a','b']:
        m.index_document(d,d,chunks(d))
    q=[(1,chunks('a')[2]),(.5,chunks('a')[2]),(5,chunks('b')[2])]
    def route(items):
        return m.route_bottom_up('nhiệt độ',items,{'a'})['section_boost']
    scores=route(q)
    assert scores==route(q[::-1])==route(q[:1])
    assert scores['a','Mục 2']>scores['a','Mục 1']>scores['a','Mục 0']>0
    assert all(k[0]=='a' for k in scores)

def test_trained_ranking_and_isolation(monkeypatch):
    monkeypatch.setenv("CMS_LOCAL_RANKER","1")
    m=MultiTimescaleMemory()
    m.index_document("a","A",chunks("a"))
    m.index_document("b","B",chunks("b"))
    hits=m.recall_l2_l3_memory("Kết quả đo nhiệt độ tại trạm",{"a"})
    assert hits and all(h["source"].startswith("A") and 0<=h["lexical_relevance"]<=1 for h in hits)
    assert not m.recall_l2_l3_memory("Kết quả đo nhiệt độ tại trạm",set())
