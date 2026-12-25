"""
TDD suite for Hierarchical Cha -> Con -> Chau Tree Chunking, Recursive Subtree Retrieval,
and Strict Branch Scoping (Zero Cross-Section / Cross-Doc Leakage).

Reproduces and guards against:
  1. Losing parent/child/grandchild hierarchy across PDF pages and plain text paragraphs.
  2. Mid-section "reset"/cut-off when a parent section contains child headings (1. -> 1.1. -> a)).
  3. Half-answers polluted by unrelated sections/documents sharing common keywords.
"""

from __future__ import annotations

from pathlib import Path

from webapp.doc_parser import classify_heading
from webapp.rag_engine import DocumentRAGEngine
from webapp.synthesizer import StructuredExtractiveSynthesizer


def _make_isolated_engine(tmp_path: Path) -> DocumentRAGEngine:
    (tmp_path / "webapp" / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "webapp" / "data").mkdir(parents=True, exist_ok=True)
    return DocumentRAGEngine(tmp_path)


TEXTBOOK_PDF_PAGES = """=== PAGE 1 ===
MỤC LỤC
Chương 2: CHỦ NGHĨA DUY VẬT BIỆN CHỨNG .... 2
I. VẬT CHẤT VÀ Ý THỨC .... 2
II. PHÉP BIỆN CHỨNG DUY VẬT .... 4

=== PAGE 2 ===
Chương 2: CHỦ NGHĨA DUY VẬT BIỆN CHỨNG
I. VẬT CHẤT VÀ Ý THỨC
1. Nguồn gốc, bản chất và kết cấu của ý thức
Ý thức là một phạm trù trung tâm của triết học duy vật biện chứng, phản ánh thế giới khách quan vào bộ óc con người.
a) Nguồn gốc của ý thức
Nguồn gốc tự nhiên của ý thức bao gồm bộ óc người với cấu trúc thần kinh tinh vi và sự tác động của thế giới khách quan lên các giác quan.
2

=== PAGE 3 ===
Nguồn gốc xã hội của ý thức gồm hai nhân tố trực tiếp quyết định là lao động sáng tạo và ngôn ngữ giao tiếp trong cộng đồng.
___
1. V.I.Lênin: Toàn tập, NXB. Tiến bộ, Mátxcơva, 1980, t.18, tr. 151.
b) Bản chất của ý thức
Bản chất của ý thức là hình ảnh chủ quan của thế giới khách quan, mang tính năng động, sáng tạo và bản chất xã hội sâu sắc.
3

=== PAGE 4 ===
Tính sáng tạo của ý thức thể hiện ở khả năng khái quát hóa, trừu tượng hóa và dự báo tương lai trên cơ sở thực tiễn.
c) Kết cấu của ý thức
Kết cấu của ý thức theo chiều ngang gồm tri thức, tình cảm, niềm tin và ý chí, trong đó tri thức là yếu tố cốt lõi nhất.
II. PHÉP BIỆN CHỨNG DUY VẬT
1. Hai nguyên lý cơ bản
Nguyên lý về mối liên hệ phổ biến và nguyên lý về sự phát triển giải thích cách thế giới vận động không ngừng.
4

=== PAGE 5 ===
2. Các quy luật cơ bản
Quy luật lượng chất chỉ rõ sự tích lũy dần về lượng vượt điểm nút sẽ dẫn tới bước nhảy thay đổi căn bản về chất.
5
"""


def test_heading_level_classifier_cha_con_chau():
    h1 = classify_heading("Chương 2: CHỦ NGHĨA DUY VẬT BIỆN CHỨNG")
    h2 = classify_heading("I. VẬT CHẤT VÀ Ý THỨC")
    h3 = classify_heading("1. Nguồn gốc, bản chất và kết cấu của ý thức")
    h4 = classify_heading("1.1. Phạm trù vật chất")
    h5 = classify_heading("1.1.1. Định nghĩa vật chất của Lênin")
    h6 = classify_heading("a) Nguồn gốc của ý thức")

    assert h1 is not None and h2 is not None and h3 is not None
    assert h4 is not None and h5 is not None and h6 is not None
    assert h1[0] < h2[0] < h3[0] < h4[0] < h5[0] < h6[0]

    # Footnotes, quote-colons, lone page numbers, and normal prose MUST NOT be classified as headings
    assert classify_heading("1. V.I.Lênin: Toàn tập, NXB. Tiến bộ, tr. 151.") is None
    assert classify_heading('Ăngghen: "Vận động là phương thức tồn tại của vật chất."') is None
    assert classify_heading("42") is None
    assert classify_heading("Đây là một đoạn văn bản thông thường giải thích chi tiết nội dung bài học.") is None


def test_pdf_cross_page_hierarchy_tree_no_bleed_no_reset():
    chunks = DocumentRAGEngine._chunk_paper_pages(TEXTBOOK_PDF_PAGES, "pdf_triet", "triet_hoc.pdf")
    assert len(chunks) >= 6

    nguon_goc_chunks = [c for c in chunks if "Nguồn gốc của ý thức" in c.section]
    ban_chat_chunks = [c for c in chunks if "Bản chất của ý thức" in c.section]
    phep_bc_chunks = [c for c in chunks if "PHÉP BIỆN CHỨNG" in c.section_path]

    # a) Nguồn gốc spans Page 2 and Page 3 -> same section_id, full Cha > Con > Cháu path!
    assert len(nguon_goc_chunks) == 2
    assert nguon_goc_chunks[0].section_id == nguon_goc_chunks[1].section_id
    assert nguon_goc_chunks[0].page_number == 2 and nguon_goc_chunks[1].page_number == 3
    assert "Chương 2" in nguon_goc_chunks[1].section_path
    assert "I. VẬT CHẤT VÀ Ý THỨC" in nguon_goc_chunks[1].section_path
    assert "1. Nguồn gốc, bản chất và kết cấu của ý thức" in nguon_goc_chunks[1].section_path
    assert "a) Nguồn gốc của ý thức" in nguon_goc_chunks[1].section_path
    assert len(nguon_goc_chunks[0].ancestor_ids) >= 3

    # b) Bản chất starts mid-Page 3 -> MUST NOT bleed into a) Nguồn gốc
    assert len(ban_chat_chunks) == 2
    assert ban_chat_chunks[0].section_id != nguon_goc_chunks[0].section_id
    assert "Nguồn gốc xã hội" not in ban_chat_chunks[0].text
    assert "hình ảnh chủ quan" not in nguon_goc_chunks[1].text

    # Footnote must not corrupt hierarchy or leak into body
    assert all("V.I.Lênin: Toàn tập" not in c.section for c in chunks)
    # II. Phép biện chứng must NOT share ancestor I. Vật chất và ý thức
    assert phep_bc_chunks
    assert all("VẬT CHẤT VÀ Ý THỨC" not in c.section_path for c in phep_bc_chunks)


def test_recursive_subtree_parent_grandchild_and_zero_sibling_leak(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_id = eng._add_document_from_text(
        doc_id="upload_triet",
        name="triet_hoc.pdf",
        source_path="triet_hoc.pdf",
        text=TEXTBOOK_PDF_PAGES,
        category="uploaded",
        is_paper_pages=True,
    ).doc_id
    eng._rebuild_index()

    # 1. Ask Grandchild spanning 2 pages -> gets BOTH pages, zero leak from b), c), II.
    r_gc = eng.answer_question(
        "Nguồn gốc của ý thức",
        mode="hybrid_sa_cms",
        active_doc_ids=[doc_id],
        allow_online=False,
    )
    assert r_gc["telemetry"].get("refused") is not True
    ans_gc = r_gc["answer"]
    assert "bộ óc người" in ans_gc
    assert "lao động sáng tạo và ngôn ngữ" in ans_gc
    assert "hình ảnh chủ quan" not in ans_gc
    assert "Quy luật lượng chất" not in ans_gc

    # 2. Ask Parent L3 -> gets ALL children a), b), c) across pages 2-4, zero leak from II.
    r_parent = eng.answer_question(
        "Trình bày mục 1. Nguồn gốc, bản chất và kết cấu của ý thức",
        mode="hybrid_sa_cms",
        active_doc_ids=[doc_id],
        allow_online=False,
    )
    assert r_parent["telemetry"].get("refused") is not True
    ans_p = r_parent["answer"]
    assert "bộ óc người" in ans_p
    assert "lao động sáng tạo" in ans_p
    assert "hình ảnh chủ quan" in ans_p
    assert "tri thức là yếu tố cốt lõi" in ans_p
    assert "Quy luật lượng chất" not in ans_p
    assert "mối liên hệ phổ biến" not in ans_p

    # 3. Ask Great-Parent L2 (Ông) -> recursively pulls L3 + L6 descendants, zero leak from II.
    r_grand = eng.answer_question(
        "Nội dung mục I. Vật chất và ý thức",
        mode="hybrid_sa_cms",
        active_doc_ids=[doc_id],
        allow_online=False,
    )
    assert r_grand["telemetry"].get("refused") is not True
    ans_g = r_grand["answer"]
    assert "bộ óc người" in ans_g and "hình ảnh chủ quan" in ans_g and "tri thức là yếu tố cốt lõi" in ans_g
    assert "Quy luật lượng chất" not in ans_g


def test_specific_detail_question_no_other_section_contamination(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_md = (
        "# Chương 1: Lý luận chung\n\n"
        "## 1.1. Vai trò của lao động đối với ý thức\n"
        "Lao động giúp con người chế tạo công cụ sản xuất và cải biến giới tự nhiên có mục đích rõ ràng. "
        "Qua quá trình lao động tập thể, bộ óc người phát triển mạnh mẽ và năng lực tư duy trừu tượng được hình thành.\n\n"
        "Cùng với lao động, ngôn ngữ ra đời như cái vỏ vật chất của tư duy, giúp truyền đạt kinh nghiệm qua nhiều thế hệ.\n\n"
        "## 1.2. Vai trò của thực tiễn đối với nhận thức\n"
        "Thực tiễn là cơ sở, động lực, mục đích của nhận thức và là tiêu chuẩn duy nhất kiểm tra chân lý khách quan.\n\n"
        "## 1.3. Vai trò của ý thức đối với vật chất\n"
        "Ý thức có tính độc lập tương đối và tác động trở lại vật chất thông qua hoạt động thực tiễn có kế hoạch.\n"
    )
    doc_id = eng.upload_document("ly_luan.md", doc_md.encode("utf-8")).doc_id

    r = eng.answer_question(
        "Vai trò của lao động đối với ý thức là gì?",
        mode="hybrid_sa_cms",
        active_doc_ids=[doc_id],
        allow_online=False,
    )
    assert r["telemetry"].get("refused") is not True
    ans = r["answer"]
    # Must contain BOTH paragraphs of 1.1 (no half-answer)
    assert "chế tạo công cụ sản xuất" in ans
    assert "cái vỏ vật chất của tư duy" in ans
    # Must NOT drag in 1.2 or 1.3 despite shared terms ("vai trò", "ý thức", "vật chất")
    assert "tiêu chuẩn duy nhất kiểm tra chân lý" not in ans
    assert "tác động trở lại vật chất" not in ans


def test_find_exact_block_respects_heading_levels_no_reset_on_child():
    text = (
        "1. Cấu trúc hệ thống\n"
        "Hệ thống được tổ chức thành hai tầng chính.\n\n"
        "1.1. Tầng thu thập dữ liệu\n"
        "Thu thập tín hiệu thô từ môi trường.\n\n"
        "a) Cảm biến nhiệt độ\n"
        "Đo nhiệt độ môi trường với sai số 0.1 độ C.\n\n"
        "b) Bộ lọc nhiễu\n"
        "Loại bỏ nhiễu cao tần trước khi truyền.\n\n"
        "1.2. Tầng xử lý trung tâm\n"
        "Phân tích dữ liệu và đưa ra cảnh báo.\n\n"
        "2. Đánh giá hiệu năng\n"
        "Độ trễ trung bình đạt 12ms trên tập kiểm thử.\n"
    )
    blk = StructuredExtractiveSynthesizer.find_exact_block(
        "1. Cấu trúc hệ thống",
        text,
        {"cau", "truc", "he", "thong"},
    )
    assert blk is not None
    assert "Tầng thu thập dữ liệu" in blk
    assert "Cảm biến nhiệt độ" in blk
    assert "Bộ lọc nhiễu" in blk
    assert "Tầng xử lý trung tâm" in blk
    assert "Đánh giá hiệu năng" not in blk
    assert "12ms" not in blk


def test_bare_chapter_and_short_topic_queries_not_refused(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_chap = (
        "=== PAGE 1 ===\n"
        "CHƯƠNG I: TỔNG QUAN HỆ THỐNG\n"
        "1.1. Mục tiêu đề tài\n"
        "Xây dựng trợ lý quản lý tài chính cá nhân thông minh hỗ trợ phân tích chi tiêu theo tháng.\n"
        "1.2. Phạm vi ứng dụng\n"
        "Ứng dụng chạy đa nền tảng trên di động và trình duyệt web cho sinh viên.\n"
        "=== PAGE 2 ===\n"
        "CHƯƠNG II: THIẾT KẾ KIẾN TRÚC\n"
        "Kiến trúc hệ thống tách biệt tầng giao diện và tầng cơ sở dữ liệu.\n"
    )
    doc_fin = (
        "# Báo cáo tài chính Quý 4 năm 2025\n\n"
        "Doanh thu thuần Quý 4 năm 2025 đạt 215.8 tỷ đồng, tăng trưởng 24.6% so với cùng kỳ năm trước.\n"
    )
    id_chap = eng._add_document_from_text(
        "upload_chap", "bao_cao.pdf", "bao_cao.pdf", doc_chap, "uploaded", is_paper_pages=True
    ).doc_id
    id_fin = eng.upload_document("tai_chinh.md", doc_fin.encode("utf-8")).doc_id
    eng._rebuild_index()

    # 1. Bare chapter question ("chương 1 là gì") against Roman-numeral CHƯƠNG I
    r_ch1 = eng.answer_question("chương 1 là gì", mode="hybrid_sa_cms", active_doc_ids=[id_chap, id_fin], allow_online=False)
    assert r_ch1["telemetry"].get("refused") is not True, f"Refused bare chapter query: {r_ch1['telemetry']}"
    assert "Mục tiêu đề tài" in r_ch1["answer"] or "phân tích chi tiêu" in r_ch1["answer"]
    assert "THIẾT KẾ KIẾN TRÚC" not in r_ch1["answer"]

    # 2. Short 2-syllable Vietnamese topic query ("tài chính")
    r_fin = eng.answer_question("tài chính", mode="hybrid_sa_cms", active_doc_ids=[id_chap, id_fin], allow_online=False)
    assert r_fin["telemetry"].get("refused") is not True, f"Refused short topic query: {r_fin['telemetry']}"
    assert "215.8" in r_fin["answer"] or "tài chính" in r_fin["answer"].lower()


def test_wrong_subject_concept_refused_and_gemini_clean_format(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_mem = (
        "# Khái niệm Bộ nhớ liên tục\n\n"
        "Bộ nhớ liên tục là cơ chế lưu trữ tri thức đa thang thời gian nhằm ngăn chặn hiện tượng quên thảm khốc khi học trực tuyến.\n"
    )
    did = eng.upload_document("bo_nho_lien_tuc.md", doc_mem.encode("utf-8")).doc_id

    # 1. Partial-compound collision ("khái niệm học sâu" vs "khái niệm ... học trực tuyến") MUST be refused
    r_wrong = eng.answer_question("khái niệm học sâu", mode="hybrid_sa_cms", active_doc_ids=[did], allow_online=False)
    assert r_wrong["telemetry"].get("refused") is True, f"Wrong subject leaked: {r_wrong['answer']}"

    # 2. Genuine concept query MUST answer cleanly like Gemini (no robotic boilerplate/footer/followup spam)
    r_ok = eng.answer_question("khái niệm bộ nhớ liên tục", mode="hybrid_sa_cms", active_doc_ids=[did], allow_online=False)
    assert r_ok["telemetry"].get("refused") is not True
    ans = r_ok["answer"]
    assert "Bộ nhớ liên tục là cơ chế" in ans
    assert "Dựa trên phân tích" not in ans
    assert "Gợi ý câu hỏi tiếp theo" not in ans
    assert "Bấm thẻ nguồn bên dưới" not in ans


def test_glued_filename_and_student_id_doc_overview_across_many_docs(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    id_tc = eng.upload_document(
        "93259baf_05_tai_chinh_q4.md",
        "# Báo cáo tài chính Quý 4 năm 2025\n\nDoanh thu thuần Quý 4 đạt 215.8 tỷ đồng.\n".encode("utf-8"),
    ).doc_id
    id_bc = eng.upload_document(
        "BAOCAOCHUYENNGANH.md",
        (
            "# CHƯƠNG 1: TỔNG QUAN\n\nỨng dụng quản lý chi tiêu cá nhân thông minh cho sinh viên.\n\n"
            "# CHƯƠNG 3: KẾT LUẬN\n\n## 3.1. Ưu điểm\n\nGiao diện trực quan dễ sử dụng và phản hồi nhanh.\n"
        ).encode("utf-8"),
    ).doc_id
    id_ttd = eng.upload_document(
        "2380600401_Trần Thái Dương.md",
        "# CHƯƠNG I: TỔNG QUAN\n\nMô hình truyền tệp P2P kết hợp Client-Server bảo mật cao.\n".encode("utf-8"),
    ).doc_id
    all_ids = [id_tc, id_bc, id_ttd]

    # 1. Glued filename ("báo cáo chuyên ngành có gì" -> BAOCAOCHUYENNGANH.md, NOT tai_chinh_q4.md!)
    r_bc = eng.answer_question("báo cáo chuyên ngành có gì", mode="hybrid_sa_cms", active_doc_ids=all_ids, allow_online=False)
    assert r_bc["telemetry"].get("refused") is not True
    assert "quản lý chi tiêu" in r_bc["answer"]
    assert "Giao diện trực quan" in r_bc["answer"]
    assert "215.8" not in r_bc["answer"]

    # 2. Specific question inside glued named file
    r_uu = eng.answer_question("ưu điểm trong báo cáo chuyên ngành", mode="hybrid_sa_cms", active_doc_ids=all_ids, allow_online=False)
    assert r_uu["telemetry"].get("refused") is not True
    assert "Giao diện trực quan" in r_uu["answer"]
    assert "215.8" not in r_uu["answer"]

    # 3. Student-ID prefixed filename ("bài Trần Thái Dương nói về gì" -> 2380600401_Trần Thái Dương.md)
    r_ttd = eng.answer_question("bài Trần Thái Dương nói về gì", mode="hybrid_sa_cms", active_doc_ids=all_ids, allow_online=False)
    assert r_ttd["telemetry"].get("refused") is not True
    assert "Client-Server" in r_ttd["answer"]
    assert "215.8" not in r_ttd["answer"]


def test_docx_multilevel_numbering_all_chapters_and_remaining_followup(tmp_path: Path):
    from webapp.doc_parser import extract_file_text_with_warnings

    real_docx = Path(__file__).resolve().parent.parent / "webapp" / "uploads" / "BAOCAOCHUYENNGANH.docx"
    assert real_docx.exists()

    # 1. Word numbering.xml multilevel headings reconstructed & TOC style entries stripped
    txt, _ = extract_file_text_with_warnings(real_docx)
    assert "## 1.1." in txt and "Khảo sát hiện trường" in txt or "Khảo sát hiện trường" in txt
    assert "## 2.1." in txt
    assert "Khảo sát hiện trường3" not in txt
    assert "CHƯƠNG 3: KẾT LUẬN VÀ KIẾN NGHỊ39" not in txt

    eng = _make_isolated_engine(tmp_path)
    did = eng.upload_document("BAOCAOCHUYENNGANH.docx", real_docx.read_bytes()).doc_id

    # 2. Whole-doc overview MUST include ALL chapters (LỜI MỞ ĐẦU, CHƯƠNG 1, CHƯƠNG 2, CHƯƠNG 3)
    r_ovr = eng.answer_question("báo cáo chuyên ngành có gì", mode="hybrid_sa_cms", active_doc_ids=[did], allow_online=False)
    assert r_ovr["telemetry"].get("refused") is not True
    ans_ovr = r_ovr["answer"]
    assert "CHƯƠNG 1" in ans_ovr and "CHƯƠNG 2" in ans_ovr and "CHƯƠNG 3" in ans_ovr
    assert "- - " not in ans_ovr

    # 3. Follow-up "vậy còn những chương khác" after a partial overview returns remaining chapter(s), zero "- - " double bullets
    partial_history = [
        {"role": "user", "content": "báo cáo chuyên ngành có gì"},
        {
            "role": "assistant",
            "content": "**Tổng quan nội dung — BAOCAOCHUYENNGANH.docx:**\n\n### LỜI MỞ ĐẦU\n- Lý do chọn đề tài\n\n### CHƯƠNG 1: TỔNG QUAN VÀ CƠ SỞ LÝ THUYẾT\n- Khảo sát hiện trường",
        },
    ]
    r_rem = eng.answer_question(
        "vậy còn những chương khác",
        mode="hybrid_sa_cms",
        active_doc_ids=[did],
        history=partial_history,
        allow_online=False,
    )
    assert r_rem["telemetry"].get("refused") is not True
    ans_rem = r_rem["answer"]
    assert "CHƯƠNG 2" in ans_rem and "CHƯƠNG 3" in ans_rem
    assert "- - " not in ans_rem

    # 4. Short vague query "Tài chính?" returns concise direct answer, NOT a 5-paragraph preface dump
    r_short = eng.answer_question("Tài chính?", mode="hybrid_sa_cms", active_doc_ids=[did], allow_online=False)
    assert r_short["telemetry"].get("refused") is not True
    assert len(r_short["answer"]) < 1200
    assert "Mặc dù có nhiều phương pháp" not in r_short["answer"]
    assert "- - " not in r_short["answer"]
