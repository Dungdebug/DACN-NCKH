from webapp.doc_parser import extract_docx_text
from webapp.report_structure import lookup,outline
from webapp.rag_engine import DocumentRAGEngine
from docx import Document

def test_word_report(tmp_path):
    d=Document()
    d.add_heading('CHƯƠNG 1: Giới thiệu',1)
    d.add_paragraph('Giới thiệu về hệ thống.')
    d.add_heading('CHƯƠNG 2: Kiểm tra',2)
    d.add_heading('2.1.Kết quả',3)
    d.add_paragraph('Nội dung thí nghiệm.')
    d.add_paragraph().add_run('Ý nghĩa công thức').bold=True
    d.add_paragraph('Đây là mô tả.')
    d.add_heading('Hình 2.1: Sơ đồ',3)
    d.add_heading('2.10. Phân tích',2)
    d.add_paragraph('Dữ liệu khác.')
    p=tmp_path/'report.docx'
    d.save(p)
    t=extract_docx_text(p)[0]
    chunks=DocumentRAGEngine._chunk_markdown(t,'a','report.docx')
    assert any(n['path']=='CHƯƠNG 2: Kiểm tra > 2.1. Kết quả > Ý nghĩa công thức' for n in outline(chunks))
    assert len(lookup('Chương 2 gồm những mục nào?',chunks,{'a'})[1])==2
    assert 'Dữ liệu khác' not in lookup('Mục 2.1',chunks,{'a'})[0]
    assert lookup('Hình 2.1',chunks,{'a'})[1][0]['section']=='Ý nghĩa công thức'
    assert lookup('Hình 2.1',chunks,set()) is None
    assert not lookup('Hình 2.10',chunks,{'a'})[1]
