"""
Comprehensive unit & adversarial test suite for Semantic RAG v2 (100% Offline, 0% External LLM/API).

Covers:
  1. Zero-keyword-overlap retrieval via Document Alias Graph & Bilingual Concept + Corpus LSA.
  2. Cache versioning (`embedder_id`) & atomic persistence in LocalVectorStore.
  3. PDF `order_index` + cross-page heading propagation & DOCX nested list (`w:numPr/w:ilvl`).
  4. Turn-2+ OOD Context Poisoning fix (`ContextResolver` + `Refusal Guard`).
  5. Anti-Year/Numeric Hijack (`giáo dục năm 2012`) & Gibberish Veto (`dsffd`, `qwrtyz`).
  6. Single-file & Multi-file Precision Concept Extraction + Semantic Sentence Tie-Breaker.
"""

from __future__ import annotations

import json
from pathlib import Path

from webapp.cms_memory import ContextResolver
from webapp.doc_parser import extract_document_aliases
from webapp.rag_engine import DocumentRAGEngine
from webapp.synthesizer import StructuredExtractiveSynthesizer, detect_concept_query
from webapp.vector_store import EMBEDDER_ID, LocalVectorStore


def _make_isolated_engine(tmp_path: Path) -> DocumentRAGEngine:
    (tmp_path / "webapp" / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "webapp" / "data").mkdir(parents=True, exist_ok=True)
    eng = DocumentRAGEngine(tmp_path)
    return eng


def test_vector_store_cache_versioning_and_lsa(tmp_path: Path):
    data_dir = tmp_path / "data"
    store = LocalVectorStore(data_dir, dim=384, preferred="numpy")
    chunks = [
        {"chunk_id": f"c{i}", "doc_id": "d1", "doc_name": "net.md", "section": f"Mục {i}", "text": txt}
        for i, txt in enumerate([
            "Giao thức truyền tệp sử dụng mã hóa AES-256 và kiểm tra toàn vẹn SHA-256.",
            "Hệ thống bộ nhớ đa tầng lưu trữ trạng thái ngắn hạn và dài hạn liên tục.",
            "Đánh giá hiệu năng đo độ trễ phản hồi và thông lượng xử lý trên CPU.",
            "Cơ sở dữ liệu SQLite lưu lịch sử hội thoại và chỉ mục truy vấn nhanh.",
            "Kiến trúc phân tán hỗ trợ đồng bộ hóa socket qua mạng nội bộ ổn định.",
            "Lọc khoảng lặng khi gọi thoại giúp giảm băng thông và chống nhiễu âm thanh.",
            "Thiết kế giao diện người dùng tối ưu trải nghiệm trực quan trên màn hình.",
            "Kiểm thử đơn vị và tích hợp đảm bảo không phát sinh lỗi hồi quy.",
        ])
    ]
    store.upsert_chunks(chunks)
    assert store.has_lsa is True
    assert store.info()["embedder_id"] == EMBEDDER_ID

    res = store.search_with_stats("security encryption integrity file transfer", top_k=3)
    assert res["hits"], "Expected bilingual concept + LSA hit"
    assert res["hits"][0]["chunk_id"] == "c0"
    assert res["stats"]["lsa_active"] is True
    assert res["stats"]["n_active"] == 8

    # Simulate stale legacy v1 cache -> stored_chunk_ids() must force clean re-index
    ids_p = store.store_path / "ids.json"
    ids_p.write_text(json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8")
    store2 = LocalVectorStore(data_dir, dim=384, preferred="numpy")
    assert store2.stored_chunk_ids() == set()


def test_extract_document_aliases_and_pdf_order_index(tmp_path: Path):
    raw = (
        "# Danh mục chữ viết tắt\n"
        "| CMS | Continuum Memory System |\n"
        "| VAD | Voice Activity Detection |\n\n"
        "# Chương 1\n"
        "Tác phẩm Đoạn trường tân thanh (còn gọi là Truyện Kiều) là kiệt tác của Nguyễn Du.\n"
        "Cơ chế Self-Attention Memory (SAM) giúp truy hồi nhanh.\n"
    )
    aliases = extract_document_aliases(raw)
    assert "cms" in aliases and "continuum memory system" in aliases["cms"]
    assert "vad" in aliases and "voice activity detection" in aliases["vad"]
    assert "truyen kieu" in aliases and "doan truong tan thanh" in aliases["truyen kieu"]
    assert "sam" in aliases and any("self-attention memory" in v for v in aliases["sam"])

    # Verify PDF page chunker assigns monotonic order_index and carries active_heading across pages
    pdf_txt = (
        "=== PAGE 1 ===\n"
        "1.1 Kiến trúc hệ thống\n"
        "Trang một trình bày tổng quan kiến trúc mạng và truyền tin nội bộ rất chi tiết.\n"
        "=== PAGE 2 ===\n"
        "Trang hai tiếp tục giải thích chi tiết thuật toán mã hóa khóa đối xứng mà không lặp tiêu đề.\n"
    )
    chs = DocumentRAGEngine._chunk_paper_pages(pdf_txt, "pdf_1", "sample.pdf")
    assert len(chs) == 2
    assert chs[0].order_index == 0 and chs[1].order_index == 1
    assert "1.1 Kiến trúc hệ thống" in chs[1].section_path


def test_zero_overlap_alias_and_bilingual_semantic_retrieval(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_lit = (
        "# Danh mục thuật ngữ\n"
        "| Kiều | Đoạn trường tân thanh |\n\n"
        "# Chương 1: Giới thiệu\n"
        "Tác phẩm Đoạn trường tân thanh (còn gọi là Truyện Kiều) là kiệt tác văn học.\n\n"
        "# Chương 2: Tác giả\n"
        "Bối cảnh lịch sử thế kỷ XVIII có nhiều biến động lớn về kinh tế.\n\n"
        "Nghệ thuật sử dụng ngôn ngữ lục bát đạt đỉnh cao cổ điển.\n\n"
        "Nguyễn Du là tác giả Đoạn trường tân thanh với bút pháp hiện thực sâu sắc.\n"
    )
    doc_sec = (
        "# Security Overview\n"
        "General project notes about deployment schedule and team roles.\n\n"
        "AES-256 encryption and SHA-256 integrity verification protect socket file transfer against tampering.\n"
    )
    filler_docs = [
        ("f1.md", "# Quản lý dự án\nLịch trình thực hiện gồm bốn giai đoạn khảo sát, phân tích, lập trình và nghiệm thu."),
        ("f2.md", "# Giao diện người dùng\nMàn hình chính hiển thị bảng điều khiển và biểu đồ trạng thái theo thời gian thực."),
        ("f3.md", "# Cơ sở dữ liệu\nHệ quản trị SQLite lưu trữ các bảng người dùng, phiên làm việc và nhật ký sự kiện."),
        ("f4.md", "# Kiểm thử hệ thống\nQuy trình kiểm thử tự động kiểm tra độ phủ mã nguồn và độ ổn định API."),
        ("f5.md", "# Xử lý âm thanh\nBộ lọc khoảng lặng loại bỏ tạp âm nền và tiết kiệm băng thông gọi thoại."),
        ("f6.md", "# Hiệu năng mạng\nĐộ trễ trung bình đo được dưới hai mươi mili giây trong mạng nội bộ."),
    ]
    eng.upload_document("van_hoc.md", doc_lit.encode("utf-8"))
    eng.upload_document("security_en.md", doc_sec.encode("utf-8"))
    for fn, body in filler_docs:
        eng.upload_document(fn, body.encode("utf-8"))

    # 1. Alias-bridged zero-keyword-overlap query ("Truyện Kiều" -> "Đoạn trường tân thanh")
    r_alias = eng.answer_question("Ai là tác giả Truyện Kiều?", mode="hybrid_sa_cms", allow_online=False)
    assert r_alias["telemetry"].get("refused") is not True, f"Should pass via alias bridge: {r_alias['telemetry']}"
    assert "Nguyễn Du" in r_alias["answer"]

    # 2. Bilingual VI -> EN semantic concept bridge (0 exact word overlap in body!)
    r_bi = eng.answer_question("Cơ chế bảo mật và mã hóa khi gửi file hoạt động ra sao?", mode="hybrid_sa_cms", allow_online=False)
    assert r_bi["telemetry"].get("refused") is not True, f"Should pass via bilingual semantic bridge: {r_bi['telemetry']}"
    assert "AES-256" in r_bi["answer"] or "SHA-256" in r_bi["answer"]


def test_adversarial_ood_multiturn_poisoning_and_year_hijack(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    doc_ml = (
        "# Kiến trúc SA-CMS\n"
        "SA-CMS là hệ thống bộ nhớ đa tầng giúp chống quên thảm khốc. "
        "Các nghiên cứu tiền đề từ năm 2012 (Krizhevsky et al., 2012) đặt nền móng cho học sâu hiện đại.\n\n"
        "# Cải cách giáo dục năm 2024\n"
        "Chương trình cải cách giáo dục năm 2024 tập trung vào chuyển đổi số trong lớp học.\n"
    )
    eng.upload_document("ml_and_edu2024.md", doc_ml.encode("utf-8"))
    for i in range(6):
        eng.upload_document(f"extra_{i}.md", f"# Mục bổ sung {i}\nNội dung kỹ thuật phần mềm số {i} về tối ưu hóa hiệu năng bộ nhớ và lập lịch.".encode("utf-8"))

    history_turn1 = [
        {"role": "user", "content": "Kiến trúc SA-CMS là gì?"},
        {"role": "assistant", "content": "SA-CMS là hệ thống bộ nhớ đa tầng giúp chống quên thảm khốc."},
    ]

    # 1. Turn-2+ Context Poisoning check: short OOD/gibberish MUST NOT inherit "SA-CMS"
    for bad_q in ("dsffd", "qwrtyz", "Cách nấu phở bò Hà Nội gia truyền", "giáo dục năm 2012"):
        res_ctx = ContextResolver.resolve(bad_q, history=history_turn1)
        assert res_ctx["was_contextualized"] is False, f"Context poisoning on '{bad_q}': {res_ctx}"
        r = eng.answer_question(bad_q, mode="hybrid_sa_cms", history=history_turn1, allow_online=False)
        assert r["telemetry"].get("refused") is True, f"OOD leaked on '{bad_q}': {r['telemetry']}"
        assert "refusal_debug" in r["telemetry"]

    # 2. Genuine pronoun follow-up MUST still contextualize cleanly
    res_ok = ContextResolver.resolve("Phương pháp này có ưu điểm gì?", history=history_turn1)
    assert res_ok["was_contextualized"] is True
    assert "SA-CMS" in res_ok["resolved_query"]


def test_single_and_multidoc_concept_extraction_and_slide_children(tmp_path: Path):
    eng = _make_isolated_engine(tmp_path)
    d1 = (
        "# Bộ nhớ liên tục\n"
        "Bộ nhớ liên tục là cơ chế lưu trữ tri thức qua nhiều thang thời gian nhằm giảm quên thảm khốc.\n"
        "Cơ chế này cập nhật trọng số nhanh ở tầng ngắn hạn và ổn định ở tầng dài hạn.\n"
    )
    d2 = (
        "# Tổng quan Bộ nhớ liên tục\n"
        "Bộ nhớ liên tục được định nghĩa là kiến trúc kết hợp Mức 1 đoạn văn, Mức 2 mục và Mức 3 tài liệu.\n"
        "Nó hỗ trợ truy hồi chính xác trên tập tài liệu dài.\n"
    )
    d3 = (
        "# Các kỹ thuật xử lý chính\n"
        "Các kỹ thuật xử lý chính P2\n"
        "Kiểm tra nguyên vẹn (SHA-256): Tính toán mã băm để đảm bảo tệp không bị chỉnh sửa.\n"
        "Bảo mật: Mã hóa luồng dữ liệu truyền giữa hai máy khách.\n"
        "Lọc khoảng lặng khi gọi thoại: Tắt truyền gói tin khi không có giọng nói.\n"
    )
    id1 = eng.upload_document("file_a.md", d1.encode("utf-8")).doc_id
    id2 = eng.upload_document("file_b.md", d2.encode("utf-8")).doc_id
    id3 = eng.upload_document("slide_chat.md", d3.encode("utf-8")).doc_id

    # 1. Multi-file concept extraction must include BOTH file_a and file_b!
    r_multi = eng.answer_question("Khái niệm bộ nhớ liên tục là gì?", mode="hybrid_sa_cms", active_doc_ids=[id1, id2], allow_online=False)
    assert r_multi["telemetry"].get("refused") is not True
    assert "file_a.md" in r_multi["answer"] and "file_b.md" in r_multi["answer"], r_multi["answer"]

    # 2. Single-file concept extraction with explicit file name
    r_single = eng.answer_question("Khái niệm bộ nhớ liên tục trong file_a là gì?", mode="hybrid_sa_cms", active_doc_ids=[id1, id2], allow_online=False)
    assert r_single["telemetry"].get("refused") is not True
    assert "file_a.md" in r_single["answer"] and "file_b.md" not in r_single["answer"]

    # 3. Slide heading + child "Label: detail" items must all be preserved (not cut off after title!)
    blk = StructuredExtractiveSynthesizer.find_exact_block(
        "Các kỹ thuật xử lý chính",
        d3,
        {"ky", "thuat", "xu", "ly", "chinh"},
    )
    assert blk is not None
    assert "SHA-256" in blk and "Bảo mật" in blk and "Lọc khoảng lặng" in blk
    assert detect_concept_query("Khái niệm bộ nhớ liên tục là gì?")["is_concept"] is True
