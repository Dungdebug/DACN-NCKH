import io, json
from fastapi.testclient import TestClient
from docx import Document
from reportlab.pdfgen.canvas import Canvas
from webapp.server import app
from webapp.server import engine

def run():
    client=TestClient(app)
    assert client.get('/').status_code==200
    assert client.post('/api/auth/google',json={}).status_code==403
    doc=Document()
    for line in ['Báo cáo tài chính của công ty Minh An.', 'Doanh thu năm 2023 đạt 450 tỷ đồng.', 'Lợi nhuận năm 2024 đạt 100 tỷ đồng.', 'Doanh thu năm 2024 đạt 500 tỷ đồng.', 'Chi phí năm 2024 là 400 tỷ đồng.']:
        doc.add_paragraph(line)
    stream=io.BytesIO()
    doc.save(stream)
    pdf=io.BytesIO()
    page=Canvas(pdf)
    page.drawString(40,750,'Bao cao kinh doanh. Doanh thu nam 2024 dat 820 ty dong.')
    page.save()
    for name,data in [('mau.docx',stream.getvalue()),('mau.pdf',pdf.getvalue())]:
        r=client.post('/api/documents/upload',files={'file':(name,data)})
        r.raise_for_status()
        did=r.json()['document']['doc_id']
        assert client.get('/api/documents/'+did+'/outline').json()['sections']
        for question in ['Doanh thu năm 2024 là bao nhiêu?', 'Doanh thu năm 2025 là bao nhiêu?', 'Lợi nhuận năm 2024 là bao nhiêu?']:
            req=dict(query=question,active_doc_ids=[did],conversation_id=name+question)
            res=client.post('/api/chat',json=req).json()
            expected = {'mau.docx':['500','', '100'],'mau.pdf':['820','','']}[name][
                1 if '2025' in question else 2 if 'Lợi' in question else 0]
            events=[json.loads(line[6:]) for line in client.post('/api/chat/stream',json=dict(req,conversation_id='stream'+name+question)).text.splitlines() if line.startswith('data: ')]
            assert events[-1]['type']=='done', events
            streamed=''.join(e['content'] for e in events if e['type']=='delta')
            for text,refs in [(res['answer'],res['citations']),(streamed,events[0]['citations'])]:
                if expected:
                    assert expected in text and refs and all(c['doc_id']==did for c in refs),text
                else:
                    assert not refs and ('Chưa đủ' in text or 'Không đủ' in text),text
            print('PASS',name,question,streamed[:80])
if __name__=='__main__': run()
