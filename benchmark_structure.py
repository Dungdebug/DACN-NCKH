"""Run from repository root. All files and indices stay in a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from docx import Document
import pymupdf as pdf
import json
from webapp.rag_engine import DocumentRAGEngine

def measure():
    with TemporaryDirectory() as td:
        root=Path(td)
        engine=DocumentRAGEngine(root)
        d=Document()
        for region,amount in [('Miền Bắc',125),('Miền Nam',317)]:
            d.add_heading(region,1)
            d.add_heading('Kết quả',2)
            d.add_paragraph(f'Doanh thu năm 2024 đạt {amount} tỷ đồng.')
        d.add_heading('Phụ lục',1)
        d.add_heading('Dữ liệu',2)
        d.add_heading('Chi tiết',3)
        d.add_heading('Thử nghiệm',4)
        d.add_paragraph('Cỡ mẫu là 248 người tham gia khảo sát.')
        path=root/'regions.docx'
        d.save(path)
        doc=engine.upload_document(path.name,path.read_bytes())
        sections=engine.cms_memory.get_section_text_map(doc.doc_id)
        results={'separate_regions':sum(any(str(v) in s and str(w) not in s for s in sections.values()) for v,w in [(125,317),(317,125)]),
                 'word_level4':int(any(c.level==4 and '248' in c.text for c in engine.chunks))}
        p=pdf.open()
        titles=['Experimental setup','Observed outcomes','Limitations']
        for j,title in enumerate(titles):
            pg=p.new_page()
            pg.insert_text((40,65),title,fontname='hebo',fontsize=17)
            for i in range(5):
                pg.insert_text((40,100+i*22),f'Observation {j+1} sample {i+1} was recorded during a controlled trial.',fontsize=11)
        rec=engine.upload_document('trial.pdf',p.tobytes())
        chunks=[c for c in engine.chunks if c.doc_id==rec.doc_id]
        results['pdf_sections']=sum(any(c.section==t and f'Observation {i}' in c.text and c.page_number==i for c in chunks) for i,t in enumerate(titles,1))
        results['missing_year']=int(not engine.answer_question('Doanh thu năm 2025 là bao nhiêu?',active_doc_ids=[doc.doc_id])['citations'])
        return results

if __name__=='__main__':
    print(json.dumps(measure(),ensure_ascii=False))
