import io
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from offline.memory import Library


def make_doc():
    d = Document()
    d.add_heading("Gói Sao Mai", 1)
    d.add_heading("Bảo hành", 2)
    d.add_paragraph("Thời hạn bảo hành của máy là 24 tháng.")
    d.add_paragraph("Chi phí vận chuyển là 120 nghìn đồng.")
    t = d.add_table(rows=2, cols=2)
    for c, s in zip(t._cells, ["Thiết bị", "Giá bán", "Camera Iris", "765000 đồng"]):
        c.text = s
    f = io.BytesIO()
    d.save(f)
    return f.getvalue()


def test_api(tmp_path, monkeypatch):
    monkeypatch.setenv("STRUCTQA_HOME", str(tmp_path))
    from fastapi.testclient import TestClient

    from offline.server import app

    with TestClient(app, headers={"x-local": "1"}) as c:
        assert c.get("/").status_code == 200
        raw = make_doc()
        v = c.post("/upload", files={"file": ("doc.docx", raw)}).json()
        assert c.get("/source/" + v).content == raw
        ans = c.post(
            "/ask", json=dict(query="Giá bán Camera Iris bao nhiêu?", session="new")
        ).json()
        assert "765000" in ans["answer"] and "Giá bán" in ans["answer"]
        assert c.get("/backup").content.startswith(b"SQLite format")
        assert c.get("/history/new").json()[0]["answer"] == ans["answer"]


def test_memory(tmp_path):
    path = tmp_path / "test.sqlite"
    lib = Library(path)
    raw = make_doc()
    v = lib.add("D.docx", raw)
    assert lib.add("D.docx", raw) == v and len(lib.list()) == 1
    a = lib.ask("Thời hạn bảo hành của máy là bao lâu?")
    assert "24 tháng" in a["answer"] and "Sao Mai" in a["sources"][0]["section"]
    lib = Library(path)
    assert lib.ask("Còn chi phí vận chuyển?")["context"].startswith("Gói Sao Mai")
    assert not lib.history("other")
    lib.backup(tmp_path / "s.db")
    lib.activate(v, False)
    assert not lib.ask("Bảo hành?")["sources"]
    lib = Library(path)
    assert not lib.list()[0]["enabled"]
    lib.activate(v)
    new = lib.add("D.docx", raw + b" ")
    assert new != v
    assert not lib.ask("Còn chi phí vận chuyển?").get("context")
    lib.activate(v)
    assert lib.ask("Giá bán Camera Iris?")["sources"][0]["id"] == v
    assert len(Library(tmp_path / "s.db").history("default")) == 2
    with pytest.raises(Exception):
        lib.add("D.docx", b"corrupt")
    assert len(lib.list()) == 2
    assert not lib.ask("Dân số quần đảo Madagascar năm 2019?")["sources"]


def test_pdf(tmp_path):
    lib = Library(tmp_path / "db")
    with pymupdf.open() as d:
        d.new_page()
        p = d.new_page()
        p.insert_text((50, 70), "Warranty period for the Solaris camera is 37 months.")
        lib.add("w.pdf", d.tobytes())
    assert lib.list()[0]["report"]["failed_pages"] == [1]
    a = lib.ask("Solaris camera warranty period?")
    assert a["sources"][0]["page"] == 2 and "37 months" in a["answer"]


def test_ocr(tmp_path):
    import pytesseract
    from PIL import Image, ImageDraw, ImageFont

    if not shutil.which("tesseract") or "vie" not in pytesseract.get_languages():
        pytest.skip("OCR vie")
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if not font.exists():
        pytest.skip("font")
    im = Image.new("RGB", (1750, 360), "white")
    ImageDraw.Draw(im).text(
        (65, 125),
        "Mã hồ sơ của dự án Sao Bắc là 86245.",
        fill="black",
        font=ImageFont.truetype(str(font), 58),
    )
    b = io.BytesIO()
    im.save(b, format="PDF", resolution=180)
    l = Library(tmp_path / "db")
    l.add("scan.pdf", b.getvalue())
    assert l.list()[0]["report"]["ocr_pages"] == [1]
    assert "86245" in l.ask("Mã hồ sơ dự án Sao Bắc?")["answer"]
    image = io.BytesIO()
    im.save(image, format="PNG")
    doc = Document()
    doc.add_picture(image)
    word = io.BytesIO()
    doc.save(word)
    w = Library(tmp_path / "word")
    w.add("scan.docx", word.getvalue())
    assert "86245" in w.ask("Mã hồ sơ dự án Sao Bắc?")["answer"]


def test_many(tmp_path):
    l = Library(tmp_path / "db")

    def upload(i):
        l.add(f"{i}.txt", f"Ban quản lý hồ sơ KX{i} lưu phiếu số {2000 + i}.".encode())

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(upload, range(70)))
    assert len(l.list()) == 70
    for i in (0, 69):
        assert str(2000 + i) in l.ask(f"Hồ sơ KX{i} lưu phiếu số mấy?")["answer"]
    assert l.cms.get_stats()["level3_documents"] == 70


def test_recover(tmp_path):
    from offline.restore import restore

    l = Library(tmp_path / "qa.sqlite")
    l.add("doc.txt", "Hợp đồng của dự án Violet có mã AX469.".encode())
    l.ask("Hợp đồng Violet có mã gì?")
    l.backup(tmp_path / "copy.db")
    dest = tmp_path / "restored"
    restore(tmp_path / "copy.db", dest)
    restored = Library(dest / "library.sqlite")
    assert restored.history("default") == l.history("default")
    assert "AX469" in restored.ask("Mã hợp đồng của Violet?")["answer"]
    with pytest.raises(FileExistsError):
        restore(tmp_path / "copy.db", dest)


def test_two_sessions(tmp_path):
    path = tmp_path / "library.db"
    a = Library(path)
    for name, fee in [("Aster", 12), ("Nova", 54)]:
        a.add(
            name + ".md",
            f"# Dịch vụ {name}\n\nMã đơn vị là K{fee}.\n\nPhí hàng tháng là {fee} triệu đồng.".encode(),
        )
    for name in ("Nova", "Aster"):
        a.ask("Mã đơn vị dịch vụ " + name + " là gì?", name)
    for name, fee in [("Aster", 12), ("Nova", 54)]:
        r = Library(path).ask("Còn phí hàng tháng?", name)
        assert str(fee) + " triệu" in r["answer"]
        assert {s["name"] for s in r["sources"]} == {name + ".md"}
    with a.connect() as db:
        assert db.execute("select count(distinct level) from traces").fetchone() == (3,)
