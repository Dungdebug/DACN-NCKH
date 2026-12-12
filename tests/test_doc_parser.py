from __future__ import annotations

from pathlib import Path
import zipfile

from webapp.doc_parser import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    extract_file_text_with_warnings,
)


WORKSPACE = Path(__file__).resolve().parent.parent


def test_supported_extensions_include_txt_word_pdf():
    for ext in (".txt", ".docx", ".doc", ".pdf"):
        assert ext in SUPPORTED_UPLOAD_EXTENSIONS


def test_txt_utf8_and_utf16_vietnamese(tmp_path: Path):
    sample = "Chương 1: Giới thiệu\n\nHệ thống Struct-HOPE hỗ trợ tiếng Việt có dấu."
    p_utf8 = tmp_path / "sample_utf8.txt"
    p_utf8.write_text(sample, encoding="utf-8")
    txt8, w8 = extract_file_text_with_warnings(p_utf8)
    assert "Struct-HOPE hỗ trợ tiếng Việt" in txt8
    assert w8 == []

    p_utf16 = tmp_path / "sample_utf16.txt"
    p_utf16.write_bytes(sample.encode("utf-16"))
    txt16, w16 = extract_file_text_with_warnings(p_utf16)
    assert "Struct-HOPE hỗ trợ tiếng Việt" in txt16
    assert w16 == []


def test_real_docx_and_xml_table_extraction():
    real_docx = WORKSPACE / "webapp" / "uploads" / "BAOCAOCHUYENNGANH.docx"
    assert real_docx.exists()
    txt, warnings = extract_file_text_with_warnings(real_docx)
    assert len(txt) > 5000
    assert "APP" in txt.upper() or "CHI TIÊU" in txt.upper()
    assert "# " in txt or "## " in txt
    assert warnings == []


def test_doc_variants(tmp_path: Path):
    # 1. RTF saved with .doc extension
    p_rtf = tmp_path / "legacy_rtf.doc"
    p_rtf.write_text(r"{\rtf1\ansi {\b Bao cao nghien cuu Nested Learning}\par Noi dung chi tiet.}", encoding="utf-8")
    txt_rtf, _ = extract_file_text_with_warnings(p_rtf)
    assert "Nested Learning" in txt_rtf

    # 2. HTML Word document saved with .doc extension
    p_html = tmp_path / "legacy_html.doc"
    p_html.write_text("<html><body><h1>Tieu de</h1><p>Noi dung tai lieu Word HTML.</p></body></html>", encoding="utf-8")
    txt_html, _ = extract_file_text_with_warnings(p_html)
    assert "Noi dung tai lieu Word HTML." in txt_html

    # 3. Disguised .docx saved with .doc extension
    real_docx = WORKSPACE / "webapp" / "uploads" / "BAOCAOCHUYENNGANH.docx"
    p_zip_doc = tmp_path / "renamed.doc"
    p_zip_doc.write_bytes(real_docx.read_bytes())
    txt_zip, _ = extract_file_text_with_warnings(p_zip_doc)
    assert len(txt_zip) > 5000

    # 4. Synthetic OLE2 binary .doc with UTF-16LE text
    p_bin = tmp_path / "ole2_fallback.doc"
    ole_header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64
    payload = "Bao cao thi nghiem Struct-HOPE tren tap du lieu that.".encode("utf-16le")
    p_bin.write_bytes(ole_header + payload + b"\x00" * 32)
    txt_bin, _ = extract_file_text_with_warnings(p_bin)
    assert "Struct-HOPE" in txt_bin


def test_real_pdf_extraction():
    real_pdf = WORKSPACE / "webapp" / "uploads" / "2512.24695v1 _2_.pdf"
    assert real_pdf.exists()
    txt, _ = extract_file_text_with_warnings(real_pdf)
    assert "=== PAGE 1 ===" in txt
    assert "Nested Learning" in txt


def test_docx_inference_universal_parser_without_python_docx(tmp_path: Path):
    from src.struct_hope.docx_inference import parse_document_to_structured_stream

    # .docx
    real_docx = WORKSPACE / "webapp" / "uploads" / "BAOCAOCHUYENNGANH.docx"
    res_docx = parse_document_to_structured_stream(real_docx)
    assert "[DOC]" in res_docx["stream"]
    assert res_docx["stats"]["char_count"] > 5000

    # .txt
    p_txt = tmp_path / "note.txt"
    p_txt.write_text("# Muc 1\n\nDay la tai lieu van ban thuong.", encoding="utf-8")
    res_txt = parse_document_to_structured_stream(p_txt)
    assert "[DOC]" in res_txt["stream"]
    assert "tai lieu van ban thuong" in res_txt["stream"]

    # .doc
    p_doc = tmp_path / "note.doc"
    p_doc.write_text("<html><body><h2>Muc 2</h2><p>Tai lieu Word cu.</p></body></html>", encoding="utf-8")
    res_doc = parse_document_to_structured_stream(p_doc)
    assert "[DOC]" in res_doc["stream"]
    assert "Tai lieu Word cu." in res_doc["stream"]
