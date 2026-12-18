"""
Unified Document Text Extractor for `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, `.csv`.

Design goals:
- Works out-of-the-box without optional heavy dependencies:
  * `.docx`: uses `python-docx` if installed, otherwise falls back to pure-Python OOXML
    (`zipfile` + `xml.etree.ElementTree`) preserving headings, lists, and Markdown tables.
  * `.doc`: detects disguised `.docx` / `.rtf` / HTML-Word files, tries LibreOffice or
    Windows Word COM if installed, and falls back to OLE2 UTF-16LE/ASCII text extraction.
  * `.pdf`: uses `pypdf` with optional `pymupdf` and `pytesseract` OCR fallback.
  * `.txt` / `.md` / `.csv` / `.json`: smart multi-encoding decoding (UTF-8-SIG, UTF-8,
    UTF-16, Windows-1258/1252) so Vietnamese plain-text files never break.
"""

from __future__ import annotations

from html import unescape
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile


SUPPORTED_UPLOAD_EXTENSIONS: Tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".doc",
    ".txt",
    ".md",
    ".json",
    ".csv",
)

_EXERCISE_BLOCK_RE = re.compile(
    r"(?:^\s*(?:bài\s*tập|bai\s*tap|câu\s*hỏi|cau\s*hoi|bài\s*\d+\s*[:.]|câu\s*\d+\s*[:.]|"
    r"exercise\s*\d*|problem\s*\d*|question\s*\d*|thực\s*hành|thuc\s*hanh)\b|"
    r"\b(?:hãy\s+(?:tính|chứng\s+minh|giải|viết|tìm|trình\s+bày|phân\s+tích|so\s+sánh)|"
    r"hay\s+(?:tinh|chung\s+minh|giai|viet|tim|trinh\s+bay|phan\s+tich|so\s+sanh)|"
    r"yêu\s+cầu\s+sinh\s+viên|tự\s+luyện|đề\s+bài)\b)",
    re.I,
)
_EXAMPLE_BLOCK_RE = re.compile(
    r"(?:^\s*(?:ví\s*dụ|vi\s*du|vd\s*\d*[:.]|example\s*\d*|minh\s*họa|minh\s*hoa|"
    r"bài\s*toán\s*mẫu|bai\s*toan\s*mau|case\s*study)\b|"
    r"\b(?:ví\s+dụ\s+minh\s+họa|vi\s+du\s+minh\s+hoa|xét\s+ví\s+dụ|xet\s+vi\s+du|"
    r"for\s+example|e\.g\.,|chẳng\s+hạn\s+như)\b)",
    re.I,
)


def classify_knowledge_block(text: str, section_title: str = "") -> str:
    """
    Classifies a paragraph into one of 3 pedagogical block types:
      - `exercise`: exercises, problems, review questions, assignments
      - `example`:  worked examples, illustrations, sample problems, case studies
      - `theory`:   definitions, theorems, formulas, conceptual explanations (default)
    """
    body = (text or "").strip()
    sec = (section_title or "").strip()
    if not body:
        return "theory"

    if _EXERCISE_BLOCK_RE.search(body) or _EXERCISE_BLOCK_RE.search(sec):
        # If body explicitly starts with "Ví dụ", prefer example even inside a mixed section
        if re.match(r"^\s*(?:ví\s*dụ|vi\s*du|example)\b", body, re.I):
            return "example"
        return "exercise"

    if _EXAMPLE_BLOCK_RE.search(body) or _EXAMPLE_BLOCK_RE.search(sec):
        return "example"

    return "theory"


_BOILERPLATE_SECTION_RE = re.compile(
    r"(?:^\s*(?:lời\s*cam\s*đoan|loi\s*cam\s*doan|lời\s*cảm\s*ơn|loi\s*cam\s*on|"
    r"mục\s*lục|muc\s*luc|danh\s*mục\s*(?:hình(?:\s*ảnh)?|bảng(?:\s*biểu)?|các\s*ký\s*hiệu|chữ\s*viết\s*tắt|từ\s*viết\s*tắt)|"
    r"danh\s*muc\s*(?:hinh(?:\s*anh)?|bang(?:\s*bieu)?|cac\s*ky\s*hieu|chu\s*viet\s*tat|tu\s*viet\s*tat)|"
    r"tài\s*liệu\s*tham\s*khảo|tai\s*lieu\s*tham\s*khao|nhận\s*xét\s*của\s*giảng\s*viên|"
    r"nhan\s*xet\s*cua\s*giang\s*vien|trang\s*bìa|trang\s*bia|"
    r"table\s*of\s*contents|list\s*of\s*(?:figures|tables|abbreviations|symbols)|"
    r"references|bibliography|acknowledg(?:e)?ments?|declaration)\b)",
    re.I,
)
_BOILERPLATE_PARA_RE = re.compile(
    r"(?:bộ\s*giáo\s*dục\s*và\s*đào\s*tạo|bo\s*giao\s*duc\s*va\s*dao\s*tao|"
    r"cộng\s*hòa\s*xã\s*hội\s*chủ\s*nghĩa\s*việt\s*nam|cong\s*hoa\s*xa\s*hoi\s*chu\s*nghia\s*viet\s*nam|"
    r"độc\s*lập\s*[-–]\s*tự\s*do\s*[-–]\s*hạnh\s*phúc|"
    r"nhóm\s*sinh\s*viên\s*thực\s*hiện|giảng\s*viên\s*hướng\s*dẫn|"
    r"chúng\s*em\s*xin\s*cam\s*đoan|chúng\s*em\s*xin\s*chân\s*thành\s*cảm\s*ơn|"
    r"hình\s*\d+(?:\.\d+)*\s*:[^\n]{0,80}\.{3,}\s*\d+|"
    r"\.{5,}\s*\d+\s*$)",
    re.I,
)
_ABBREV_LINE_RE = re.compile(
    r"^\s*(?:\|\s*)?[A-Z][A-Z0-9/\-]{1,10}\s*(?:\||[:\-–=])\s*[^\n]{2,80}\s*(?:\|\s*)?$"
)
_COVER_META_LINE_RE = re.compile(
    r"^\s*(?:người\s*thực\s*hiện|nguoi\s*thuc\s*hien|"
    r"sinh\s*viên\s*thực\s*hiện|sinh\s*vien\s*thuc\s*hien|"
    r"học\s*viên\s*thực\s*hiện|hoc\s*vien\s*thuc\s*hien|"
    r"tác\s*giả|tac\s*gia|"
    r"đơn\s*vị\s*(?:/\s*lớp)?|don\s*vi\s*(?:/\s*lop)?|"
    r"khoa\s*/\s*lớp|lớp\s*học\s*phần|"
    r"mã\s*(?:số\s*)?sinh\s*viên|mssv|"
    r"thời\s*gian\s*thực\s*hiện|thoi\s*gian\s*thuc\s*hien|"
    r"ngày\s*(?:thực\s*hiện|nộp)|năm\s*học|học\s*kỳ)\s*[:\-–]",
    re.I,
)


def is_boilerplate_section(section_title: str) -> bool:
    """Returns True for administrative/front-matter/back-matter headings (TOC, Thanks, References, Abbreviations)."""
    t = (section_title or "").strip()
    if not t:
        return False
    norm = _strip_accents(t).strip()
    return bool(_BOILERPLATE_SECTION_RE.search(t) or _BOILERPLATE_SECTION_RE.search(norm))


def is_boilerplate_paragraph(text: str, section_title: str = "") -> bool:
    """
    Detects non-substantive administrative paragraphs, TOC entries, cover page lines,
    and standalone abbreviation glossary entries (e.g., `AI | Trí tuệ nhân tạo`).
    """
    if is_boilerplate_section(section_title):
        return True
    body = (text or "").strip()
    if not body:
        return True
    if _BOILERPLATE_PARA_RE.search(body):
        return True

    # Detect pure TOC/index blocks, cover-page metadata lines, or pure abbreviation tables
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("| :---")]
    if lines:
        if len(body) <= 180 and all(_COVER_META_LINE_RE.match(ln) for ln in lines):
            return True
        abbrev_or_toc = 0
        for ln in lines:
            if _ABBREV_LINE_RE.match(ln) or re.search(r"(?:\.{3,}|\s)\d+\s*$", ln) and len(ln) < 90:
                abbrev_or_toc += 1
        if len(lines) >= 2 and (abbrev_or_toc / len(lines)) >= 0.65:
            return True
        if len(lines) == 1 and _ABBREV_LINE_RE.match(lines[0]) and len(lines[0]) <= 70:
            return True
    return False


def _strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def read_text_smart(fpath: Path) -> str:
    """Reads a text file trying common encodings (UTF-8-SIG, UTF-8, UTF-16, CP1258, CP1252)."""
    raw_bytes = fpath.read_bytes()
    if not raw_bytes:
        return ""
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8-sig", "utf-8", "cp1258", "cp1252"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def extract_document_aliases(text: str) -> Dict[str, List[str]]:
    """
    Zero-LLM alias & acronym extractor run on raw document text BEFORE boilerplate filtering.
    Harvests:
      1. Abbreviation tables / glossary lines (`| ACR | Full Form |` or `ACR : Full Form`)
      2. Schwartz-Hearst parenthetical definitions (`Full Form (ACR)` and `ACR (Full Form)`)
      3. Vietnamese/English alias phrases (`X (còn gọi là / hay / viết tắt là / tức là / aka Y)`)
    Returns bidirectional normalized mapping: norm_key -> list of normalized alias phrases.
    """
    aliases: Dict[str, List[str]] = {}
    if not text:
        return aliases

    _CLASSIFIER_PREFIX_RE = re.compile(
        r"^(?:tac\s+pham|co\s+che|he\s+thong|phuong\s+phap|mo\s+hinh|thuat\s+toan|giao\s+thuc|ky\s+thuat|cong\s+cu|nen\s+tang|kien\s+truc)\s+",
        re.IGNORECASE,
    )

    def _add_pair(a: str, b: str) -> None:
        na = re.sub(r"\s+", " ", _strip_accents(a).lower()).strip(" .,:;-–—|()[]\"'")
        nb = re.sub(r"\s+", " ", _strip_accents(b).lower()).strip(" .,:;-–—|()[]\"'")
        na = _CLASSIFIER_PREFIX_RE.sub("", na).strip()
        nb = _CLASSIFIER_PREFIX_RE.sub("", nb).strip()
        if not na or not nb or na == nb:
            return
        if len(na) < 2 or len(nb) < 2 or len(na) > 70 or len(nb) > 70:
            return
        if na.isdigit() or nb.isdigit():
            return
        if len(na) <= 2 and not a.strip().isupper():
            return
        if len(nb) <= 2 and not b.strip().isupper():
            return
        aliases.setdefault(na, [])
        if nb not in aliases[na] and len(aliases[na]) < 6:
            aliases[na].append(nb)
        aliases.setdefault(nb, [])
        if na not in aliases[nb] and len(aliases[nb]) < 6:
            aliases[nb].append(na)

    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("| :---") or len(s) > 160:
            continue
        m_tbl = re.match(r"^\|\s*([A-Z][A-Z0-9/\-]{1,12})\s*\|\s*([^|\n]{3,90})\s*\|", s)
        if m_tbl:
            _add_pair(m_tbl.group(1), m_tbl.group(2))
            continue
        m_ab = re.match(r"^([A-Z][A-Z0-9/\-]{1,12})\s*[:\-–=]\s*([^\n]{3,90})$", s)
        if m_ab and not re.match(r"^(?:CHUONG|PHAN|MUC|HINH|BANG|TABLE|FIGURE)\b", _strip_accents(m_ab.group(1)).upper()):
            _add_pair(m_ab.group(1), m_ab.group(2))

    for m in re.finditer(r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9\- ]{3,65}?)\s*\(([A-Z][A-Z0-9/\-]{1,12})\)", text):
        full_cand = m.group(1).strip()
        acr = m.group(2).strip()
        words = full_cand.split()
        if len(words) > len(acr) + 3:
            full_cand = " ".join(words[-(len(acr) + 2):])
        if len(full_cand.split()) >= 2:
            _add_pair(full_cand, acr)

    for m in re.finditer(r"\b([A-Z][A-Z0-9/\-]{1,12})\s*\(([^()\n]{4,65})\)", text):
        acr = m.group(1).strip()
        inside = m.group(2).strip()
        if len(inside.split()) >= 2 and not inside.isdigit():
            _add_pair(acr, inside)

    for m in re.finditer(
        r"([A-ZÀ-Ỹa-zà-ỹ][A-Za-zÀ-ỹ0-9\- ]{2,55}?)\s*"
        r"(?:\(\s*(?:còn\s+gọi\s+là|hay\s+còn\s+gọi\s+là|hay|tức\s+là|viết\s+tắt(?:\s+là)?|aka|also\s+known\s+as|or)\s+([^()\n]{2,55})\)|"
        r"(?:còn\s+gọi\s+là|hay\s+còn\s+gọi\s+là|tức\s+là|viết\s+tắt\s+là|also\s+known\s+as)\s+([A-ZÀ-Ỹa-zà-ỹ\"'][^.,;\n]{2,55}))",
        text,
        flags=re.IGNORECASE,
    ):
        left = m.group(1).strip()
        right = (m.group(2) or m.group(3) or "").strip()
        left = re.split(r"[,;:\n]", left)[-1].strip()
        if left and right and len(left.split()) <= 8 and len(right.split()) <= 8:
            _add_pair(left, right)

    return aliases


def _format_word_paragraph(txt: str, style_name: str = "", list_level: Optional[int] = None) -> str:
    txt = txt.strip()
    if not txt:
        return ""
    norm_line = _strip_accents(txt).strip()
    style_low = (style_name or "").lower()
    if style_low.startswith("heading 1") or style_low in ("heading1", "title"):
        return f"# {txt}"
    if style_low.startswith("heading 2") or style_low == "heading2":
        return f"## {txt}"
    if style_low.startswith("heading 3") or style_low == "heading3":
        return f"### {txt}"
    if len(txt) <= 110 and re.match(r"^(?:CHUONG|PHAN|Chuong|Phan)\s+\d+\b", norm_line, re.I):
        return f"# {txt}"
    if len(txt) <= 110 and re.match(r"^\d+\.\d+\.\d+\.?\s+[A-Za-z]", norm_line):
        return f"### {txt}"
    if len(txt) <= 110 and re.match(r"^\d+\.\d+\.?\s+[A-Za-z]", norm_line):
        return f"## {txt}"
    if (list_level is not None or "list" in style_low) and not txt.startswith(("-", "*", "•")):
        indent = "  " * min(3, max(0, list_level or 0))
        return f"{indent}- {txt}"
    return txt


def _extract_docx_via_xml(fpath: Path) -> str:
    """
    Recursive pure-Python `.docx` OOXML parser (zipfile + ElementTree).
    Walks w:body, w:sdt (content controls), w:txbxContent (textboxes/shapes),
    nested w:tbl (tables), and word/footnotes.xml so zero content is dropped.
    """
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    p_tag = f"{w_ns}p"
    tbl_tag = f"{w_ns}tbl"
    sdt_tag = f"{w_ns}sdt"
    sdt_content_tag = f"{w_ns}sdtContent"
    txbx_tag = f"{w_ns}txbxContent"
    t_tag = f"{w_ns}t"

    with zipfile.ZipFile(str(fpath), "r") as zf:
        names = set(zf.namelist())
        if "word/document.xml" not in names:
            raise ValueError("Tệp .docx không hợp lệ (thiếu word/document.xml).")
        root = ET.fromstring(zf.read("word/document.xml"))
        style_map: Dict[str, str] = {}
        if "word/styles.xml" in names:
            try:
                s_root = ET.fromstring(zf.read("word/styles.xml"))
                for st in s_root.findall(f"{w_ns}style"):
                    sid = st.attrib.get(f"{w_ns}styleId", "")
                    nm_el = st.find(f"{w_ns}name")
                    if sid and nm_el is not None:
                        style_map[sid] = nm_el.attrib.get(f"{w_ns}val", sid) or sid
            except Exception:
                pass
        footnotes_root = None
        if "word/footnotes.xml" in names:
            try:
                footnotes_root = ET.fromstring(zf.read("word/footnotes.xml"))
            except Exception:
                footnotes_root = None

    body = root.find(f"{w_ns}body")
    if body is None:
        return ""

    parts: List[str] = []
    seen_txbx: set = set()

    def _direct_p_text(p_el: ET.Element) -> str:
        """Collects text in paragraph excluding nested textbox content (handled separately)."""
        buf: List[str] = []

        def _walk_r(node: ET.Element) -> None:
            for ch in list(node):
                if ch.tag == txbx_tag:
                    continue
                if ch.tag == t_tag and ch.text:
                    buf.append(ch.text)
                else:
                    _walk_r(ch)

        _walk_r(p_el)
        return "".join(buf).strip()

    def _emit_paragraph(p_el: ET.Element) -> None:
        txt = _direct_p_text(p_el)
        if txt:
            style_id = ""
            list_level: Optional[int] = None
            p_pr = p_el.find(f"{w_ns}pPr")
            if p_pr is not None:
                p_style = p_pr.find(f"{w_ns}pStyle")
                if p_style is not None:
                    style_id = p_style.attrib.get(f"{w_ns}val", "") or ""
                num_pr = p_pr.find(f"{w_ns}numPr")
                if num_pr is not None:
                    ilvl_el = num_pr.find(f"{w_ns}ilvl")
                    try:
                        list_level = int(ilvl_el.attrib.get(f"{w_ns}val", "0")) if ilvl_el is not None else 0
                    except ValueError:
                        list_level = 0
            style_name = style_map.get(style_id, style_id)
            formatted = _format_word_paragraph(txt, style_name, list_level=list_level)
            if formatted:
                parts.append(formatted)
        # Also extract any embedded textboxes/shapes (`w:txbxContent`) inside this paragraph
        for tb in p_el.iter(txbx_tag):
            tid = id(tb)
            if tid in seen_txbx:
                continue
            seen_txbx.add(tid)
            _walk_container(tb)

    def _emit_table(tbl_el: ET.Element) -> None:
        rows_md: List[str] = []
        nested_tables: List[ET.Element] = []
        for tr in tbl_el.findall(f"{w_ns}tr"):
            cells: List[str] = []
            for tc in tr.findall(f"{w_ns}tc"):
                cell_paras: List[str] = []
                for ch in list(tc):
                    if ch.tag == p_tag:
                        p_txt = _direct_p_text(ch)
                        if p_txt:
                            cell_paras.append(p_txt)
                    elif ch.tag == tbl_tag:
                        nested_tables.append(ch)
                    elif ch.tag == sdt_tag:
                        sc = ch.find(sdt_content_tag)
                        if sc is not None:
                            for sp in sc.iter(p_tag):
                                stxt = _direct_p_text(sp)
                                if stxt:
                                    cell_paras.append(stxt)
                cells.append(" ".join(cell_paras).replace("\n", " ").replace("|", "/").strip())
            if not any(cells):
                continue
            rows_md.append("| " + " | ".join(cells) + " |")
            if len(rows_md) == 1:
                rows_md.append("| " + " | ".join([":---"] * len(cells)) + " |")
        if rows_md:
            parts.append("\n".join(rows_md))
        for nt in nested_tables:
            _emit_table(nt)

    def _walk_container(container: ET.Element) -> None:
        for child in list(container):
            if child.tag == p_tag:
                _emit_paragraph(child)
            elif child.tag == tbl_tag:
                _emit_table(child)
            elif child.tag == sdt_tag:
                sc = child.find(sdt_content_tag)
                if sc is not None:
                    _walk_container(sc)
            elif child.tag in (sdt_content_tag, txbx_tag):
                _walk_container(child)

    _walk_container(body)

    if footnotes_root is not None:
        fn_lines: List[str] = []
        for fn in footnotes_root.findall(f"{w_ns}footnote"):
            fn_type = fn.attrib.get(f"{w_ns}type", "")
            if fn_type in ("separator", "continuationSeparator"):
                continue
            fn_txt = " ".join(_direct_p_text(p) for p in fn.findall(p_tag) if _direct_p_text(p)).strip()
            if fn_txt:
                fn_lines.append(f"- {fn_txt}")
        if fn_lines:
            parts.append("### Ghi chú (Footnotes)\n" + "\n".join(fn_lines))

    return "\n\n".join(parts)


def extract_docx_text(fpath: Path) -> Tuple[str, List[str]]:
    """Extracts structured Markdown-like text from a `.docx` file (including textboxes, content controls, nested tables & footnotes)."""
    warnings: List[str] = []
    return _extract_docx_via_xml(fpath), warnings


def _strip_rtf(rtf_text: str) -> str:
    """Lightweight RTF-to-plain-text stripper preserving formatted groups like `{\\b ...}`."""
    text = re.sub(r"\{\\\*\\[^{}]*\}", "", rtf_text)
    text = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|pict|object|header|footer)[^{}]*\}", "", text)
    text = re.sub(r"\\par[d]?", "\n", text)
    text = re.sub(r"\\tab", "\t", text)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", errors="ignore"), text)
    text = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) % 65536), text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _strip_html(html_text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html_text)
    text = re.sub(r"(?i)<(?:br|/p|/div|/tr|/li|/h[1-6])\b[^>]*>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _extract_doc_via_soffice(fpath: Path) -> str:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return ""
    with tempfile.TemporaryDirectory() as tmpdir:
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", "txt:Text (encoded):UTF8", "--outdir", tmpdir, str(fpath)],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return ""
        txt_files = list(Path(tmpdir).glob("*.txt"))
        if txt_files:
            return read_text_smart(txt_files[0]).strip()
    return ""


def _extract_doc_via_windows_word(fpath: Path) -> str:
    if os.name != "nt":
        return ""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_txt = Path(tmpdir) / "converted.txt"
        src_esc = str(fpath.resolve()).replace("'", "''")
        dst_esc = str(out_txt.resolve()).replace("'", "''")
        ps_script = (
            "$ErrorActionPreference='Stop';"
            "$w = New-Object -ComObject Word.Application;"
            "$w.Visible = $false; $w.DisplayAlerts = 0;"
            "try {"
            f"  $d = $w.Documents.Open('{src_esc}', $false, $true);"
            f"  $d.SaveAs([ref]'{dst_esc}', [ref]7);"
            "  $d.Close($false);"
            "} finally { $w.Quit(); }"
        )
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                timeout=25,
                check=False,
            )
            if proc.returncode == 0 and out_txt.exists():
                converted = read_text_smart(out_txt).strip()
                # Reject binary garbage if Word opened a corrupted/non-OLE file as raw text
                if converted and "\x00" not in converted:
                    return converted
        except Exception:
            return ""
    return ""


def _extract_doc_binary_fallback(raw: bytes) -> str:
    """Best-effort UTF-16LE and ASCII text extraction from legacy OLE2 `.doc` binary streams."""
    utf16_chunks: List[str] = []
    # Scan UTF-16LE printable sequences (common in Vietnamese/Unicode Word 97-2003 files)
    decoded_u16 = raw.decode("utf-16le", errors="ignore")
    for m in re.finditer(r"[\x20-\x7E\u00C0-\u024F\u1E00-\u1EFF\t\r\n]{12,}", decoded_u16):
        seg = re.sub(r"[ \t]+", " ", m.group(0)).strip()
        if len(seg) >= 12 and sum(ch.isalpha() for ch in seg) >= 6:
            utf16_chunks.append(seg)

    if utf16_chunks:
        text = "\n\n".join(utf16_chunks)
        if len(text) >= 40:
            return text

    ascii_chunks: List[str] = []
    decoded_lat = raw.decode("latin-1", errors="ignore")
    for m in re.finditer(r"[A-Za-z0-9 ,.;:()\-_/\"'\n\r]{16,}", decoded_lat):
        seg = re.sub(r"[ \t]+", " ", m.group(0)).strip()
        if sum(ch.isalpha() for ch in seg) >= 8:
            ascii_chunks.append(seg)
    return "\n\n".join(ascii_chunks)


def extract_doc_text(fpath: Path) -> Tuple[str, List[str]]:
    """Extracts text from legacy `.doc` files (including disguised `.docx`, `.rtf`, or HTML-Word)."""
    warnings: List[str] = []
    raw = fpath.read_bytes()
    if not raw:
        return "", warnings

    # 1. Disguised .docx (ZIP archive)
    if raw.startswith(b"PK\x03\x04"):
        return extract_docx_text(fpath)

    # 2. RTF saved with .doc extension
    head_ascii = raw[:256].lstrip()
    if head_ascii.startswith(b"{\\rtf"):
        return _strip_rtf(read_text_smart(fpath)), warnings

    # 3. HTML / XML Word document saved with .doc extension
    head_low = head_ascii[:64].lower()
    if head_low.startswith((b"<html", b"<!doctype html", b"<?xml", b"<o:documentproperties")):
        return _strip_html(read_text_smart(fpath)), warnings

    # 4. Try LibreOffice or Windows MS Word COM for native OLE2 `.doc`
    txt = _extract_doc_via_soffice(fpath)
    if txt:
        return txt, warnings
    txt = _extract_doc_via_windows_word(fpath)
    if txt:
        return txt, warnings

    # 5. Pure-Python binary fallback
    txt = _extract_doc_binary_fallback(raw)
    if txt:
        warnings.append(
            "Tệp .doc cũ được trích xuất ở chế độ dự phòng (không có Microsoft Word/LibreOffice). "
            "Khuyến nghị lưu lại dưới dạng .docx để giữ nguyên tiêu đề và bảng biểu."
        )
        return txt, warnings

    raise ValueError(
        "Không thể trích xuất văn bản từ tệp .doc nhị phân cũ. "
        "Vui lòng mở bằng Word và lưu lại dưới định dạng .docx hoặc .pdf rồi tải lên."
    )


def extract_pdf_text(fpath: Path) -> Tuple[str, List[str]]:
    """Extracts page-marked text from `.pdf` using `pypdf` with optional `pymupdf`/OCR fallback."""
    warnings: List[str] = []
    parts: List[str] = []
    empty_pages: List[int] = []
    total_pages = 0
    fitz_doc = None
    try:
        import pymupdf  # type: ignore[import-not-found]
        fitz_doc = pymupdf.open(str(fpath))
    except Exception:
        fitz_doc = None

    try:
        from pypdf import PdfReader
        reader = PdfReader(str(fpath))
        total_pages = len(reader.pages)
        for idx, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            if len(txt) < 15 and fitz_doc is not None and idx - 1 < len(fitz_doc):
                txt_fitz = (fitz_doc[idx - 1].get_text("text") or "").strip()
                if len(txt_fitz) > len(txt):
                    txt = txt_fitz
            if len(txt) < 15 and fitz_doc is not None and idx - 1 < len(fitz_doc):
                try:
                    import io
                    import pytesseract  # type: ignore[import-not-found]
                    from PIL import Image  # type: ignore[import-not-found]
                    pix = fitz_doc[idx - 1].get_pixmap(dpi=180)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_txt = (pytesseract.image_to_string(img, lang="vie+eng") or "").strip()
                    if len(ocr_txt) > len(txt):
                        txt = ocr_txt
                except Exception:
                    pass
            if txt:
                parts.append(f"=== PAGE {idx} ===\n{txt}")
            else:
                empty_pages.append(idx)
    except Exception:
        if fitz_doc is not None:
            total_pages = len(fitz_doc)
            for idx, page in enumerate(fitz_doc, 1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    parts.append(f"=== PAGE {idx} ===\n{txt}")
                else:
                    empty_pages.append(idx)
        else:
            raise
    finally:
        if fitz_doc is not None:
            try:
                fitz_doc.close()
            except Exception:
                pass

    if empty_pages:
        preview = ", ".join(str(p) for p in empty_pages[:8])
        suffix = "..." if len(empty_pages) > 8 else ""
        warnings.append(
            f"Phát hiện {len(empty_pages)}/{max(1, total_pages)} trang PDF không trích xuất được văn bản "
            f"(trang {preview}{suffix} — có thể là ảnh scan chưa có OCR)."
        )
    return "\n\n".join(parts), warnings


def extract_file_text_with_warnings(fpath: Path) -> Tuple[str, List[str]]:
    """Extracts text + warnings from `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, `.csv`."""
    ext = fpath.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_text(fpath)
    if ext == ".docx":
        return extract_docx_text(fpath)
    if ext == ".doc":
        return extract_doc_text(fpath)
    if ext == ".json":
        raw = read_text_smart(fpath)
        try:
            obj = json.loads(raw)
            return json.dumps(obj, indent=2, ensure_ascii=False), []
        except Exception:
            return raw, []
    return read_text_smart(fpath), []
