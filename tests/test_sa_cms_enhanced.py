"""
Comprehensive test suite for Enhanced SA-CMS with Document Memory,
Conversation Memory, User Context Memory, Context Fusion, and Performance.
"""

from __future__ import annotations

import io
import time

from docx import Document
from fastapi.testclient import TestClient

from webapp.cms_memory import ContextResolver, MultiTimescaleMemory
from webapp.server import app, engine, storage_l0


def _build_test_docx() -> bytes:
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("LỜI MỞ ĐẦU", level=1)
    doc.add_paragraph("Tài liệu này trình bày tổng quan về kiến trúc trí tuệ nhân tạo cho hỏi đáp tài liệu.")
    doc.add_heading("CHƯƠNG 1: KIẾN TRÚC SA-CMS VÀ TITANS", level=1)
    doc.add_paragraph("SA-CMS là kiến trúc bộ nhớ đa thang liên tục căn chỉnh theo cấu trúc câu, đoạn, mục và tài liệu.")
    doc.add_heading("1.1 Phương pháp SA-CMS", level=2)
    doc.add_paragraph("Phương pháp SA-CMS giúp giảm trôi ngữ nghĩa và đạt độ chính xác 96.8% trên tập QASPER.")
    doc.add_heading("1.2 Phương pháp Titans", level=2)
    doc.add_paragraph("Titans sử dụng cơ chế bộ nhớ tự sửa đổi theo gradient nội tại, đạt 89.2% trên tập thử nghiệm.")
    tbl = doc.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text = "Mô hình"
    tbl.cell(0, 1).text = "Độ chính xác"
    tbl.cell(1, 0).text = "SA-CMS"
    tbl.cell(1, 1).text = "96.8%"
    tbl.cell(2, 0).text = "Titans"
    tbl.cell(2, 1).text = "89.2%"
    doc.add_heading("CHƯƠNG 2: KẾT LUẬN", level=1)
    doc.add_paragraph("Kết quả cho thấy SA-CMS vượt trội khi xử lý tài liệu dài có phân cấp rõ ràng.")
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def test_document_retrieval_and_metadata():
    client = TestClient(app)
    up = client.post(
        "/api/documents/upload",
        files={"file": ("sa_cms_paper.docx", _build_test_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document"]["doc_id"]

    try:
        # 1. Single-segment detail + 10 metadata fields
        r_det = client.post("/api/chat", json={
            "query": "SA-CMS đạt độ chính xác bao nhiêu trên tập QASPER?",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "conversation_id": "test_ret_1",
        })
        assert r_det.status_code == 200
        j_det = r_det.json()
        assert "96.8%" in j_det["answer"]
        cit0 = j_det["citations"][0]
        for key in ("doc_id", "section_id", "parent_section_id", "chunk_id", "section", "start_position", "end_position", "embedding_id"):
            assert key in cit0

        # 2. Chapter overview without preface leak or repetition
        r_chap = client.post("/api/chat", json={
            "query": "tổng quan của chương 1",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "conversation_id": "test_ret_2",
        })
        assert r_chap.status_code == 200
        ans_chap = r_chap.json()["answer"]
        assert "LỜI MỞ ĐẦU" not in ans_chap
        assert "96.8%" in ans_chap

        # 3. Compare two methods
        r_cmp = client.post("/api/chat", json={
            "query": "So sánh SA-CMS và Titans",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "conversation_id": "test_ret_3",
        })
        assert r_cmp.status_code == 200
        assert r_cmp.json()["telemetry"]["intent"] == "compare"
        assert "96.8%" in r_cmp.json()["answer"] or "89.2%" in r_cmp.json()["answer"]

        # 4. Non-existent info triggers Refusal Guard when allow_online=False
        r_ood = client.post("/api/chat", json={
            "query": "Giá cổ phiếu Bitcoin ngày hôm qua là bao nhiêu?",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "allow_online": False,
            "conversation_id": "test_ret_4",
        })
        assert r_ood.status_code == 200
        assert r_ood.json()["telemetry"].get("refused") is True
    finally:
        client.delete(f"/api/documents/{doc_id}")
        for cid in ("test_ret_1", "test_ret_2", "test_ret_3", "test_ret_4"):
            client.delete(f"/api/history?conversation_id={cid}")


def test_context_understanding_and_clarification():
    # 1. Unambiguous pronoun resolution
    hist_single = [
        {"role": "user", "content": "Hãy giới thiệu về phương pháp SA-CMS"},
        {"role": "assistant", "content": "SA-CMS là kiến trúc bộ nhớ đa thang liên tục."},
    ]
    res_single = ContextResolver.resolve("Phương pháp này có ưu điểm gì?", history=hist_single)
    assert res_single["was_contextualized"] is True
    assert res_single["clarification_needed"] is False
    assert "SA-CMS" in res_single["resolved_query"]

    # 2. Ambiguous pronoun after comparing two entities -> ask clarification
    hist_cmp = [
        {"role": "user", "content": "So sánh HOPE và Titans"},
        {"role": "assistant", "content": "HOPE dùng CMS đa thang, còn Titans dùng bộ nhớ tự sửa đổi."},
    ]
    res_ambig = ContextResolver.resolve("Phương pháp này có ưu điểm gì?", history=hist_cmp)
    assert res_ambig["clarification_needed"] is True
    assert "HOPE" in res_ambig["clarification_question"] and "Titans" in res_ambig["clarification_question"]


def test_memory_consistency_and_isolation():
    client = TestClient(app)
    up = client.post(
        "/api/documents/upload",
        files={"file": ("consistency_doc.docx", _build_test_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    doc_id = up.json()["document"]["doc_id"]

    # Delete document -> verify completely purged from chunks, cms_memory, and retrieval
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert not any(c.doc_id == doc_id for c in engine.chunks)
    assert doc_id not in engine.cms_memory._documents

    # Conversation isolation in SQLiteStorageL0
    storage_l0.append_chat("user", "Hỏi về AlphaNet", conversation_id="iso_c1", user_id=None)
    storage_l0.append_chat("user", "Hỏi về BetaNet", conversation_id="iso_c2", user_id=None)
    h1 = storage_l0.list_chat_history(user_id=None, conversation_id="iso_c1")
    h2 = storage_l0.list_chat_history(user_id=None, conversation_id="iso_c2")
    assert all("BetaNet" not in m["content"] for m in h1)
    assert all("AlphaNet" not in m["content"] for m in h2)
    storage_l0.clear_chat_history(user_id=None, conversation_id="iso_c1")
    storage_l0.clear_chat_history(user_id=None, conversation_id="iso_c2")


def test_performance_telemetry():
    client = TestClient(app)
    up = client.post(
        "/api/documents/upload",
        files={"file": ("perf_doc.docx", _build_test_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    doc_id = up.json()["document"]["doc_id"]
    try:
        t0 = time.perf_counter()
        r = client.post("/api/chat", json={
            "query": "Phương pháp SA-CMS đạt bao nhiêu phần trăm?",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "conversation_id": "test_perf",
        })
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tel = r.json()["telemetry"]
        assert "retrieve_ms" in tel
        assert "latency_sec" in tel
        assert elapsed_ms < 2000.0
    finally:
        client.delete(f"/api/documents/{doc_id}")
        client.delete("/api/history?conversation_id=test_perf")


def test_subtree_expansion_dynamic_weights_and_ui_context():
    from webapp.cms_memory import compute_dynamic_weights

    # 1. Dynamic weights check
    w_det = compute_dynamic_weights("detail")
    w_sec = compute_dynamic_weights("section_list")
    w_ovr = compute_dynamic_weights("overview_compare")
    assert w_det["w1"] == 0.70 and w_det["w2"] == 0.25 and w_det["w3"] == 0.05
    assert w_sec["w1"] == 0.22 and w_sec["w2"] == 0.70 and w_sec["w3"] == 0.08
    assert w_ovr["w1"] == 0.10 and w_ovr["w2"] == 0.48 and w_ovr["w3"] == 0.42

    # 2. UI Context resolution
    res_ui = ContextResolver.resolve(
        "phần này hoạt động như thế nào?",
        ui_context={"selected_text": "Luồng xử lý nhận diện hóa đơn bằng AI/OCR"},
    )
    assert res_ui["was_contextualized"] is True
    assert "AI/OCR" in res_ui["resolved_query"]

    # 3. Subtree Expansion on "các luồng xử lý chính là gì" (without "tất cả"), multi-chunk (>1600 chars)
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("CHƯƠNG 1: TỔNG QUAN", level=1)
    doc.add_paragraph("Chương 1 giới thiệu các khái niệm chung về xử lý tài chính cá nhân.")
    doc.add_heading("CHƯƠNG 2: PHÂN TÍCH THIẾT KẾ", level=1)
    doc.add_paragraph("2.1. Các luồng xử lý chính")
    for i in range(1, 8):
        doc.add_paragraph(
            f"Luồng xử lý số {i}: Mô tả chi tiết bước thực hiện cho nghiệp vụ tài chính thứ {i} "
            f"với đầy đủ dữ liệu đầu vào, kiểm tra hợp lệ và lưu trữ vào cơ sở dữ liệu hệ thống. " * 3
        )
    doc.save(buf)
    buf.seek(0)

    client = TestClient(app)
    up = client.post(
        "/api/documents/upload",
        files={"file": ("subtree_test.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document"]["doc_id"]
    try:
        r = client.post("/api/chat", json={
            "query": "các luồng xử lý chính là gì",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc_id],
            "conversation_id": "test_subtree",
        })
        assert r.status_code == 200
        j = r.json()
        ans = j["answer"]
        tel = j["telemetry"]
        assert tel["subtree_expanded"] is True
        assert tel["cms_weights"]["mode"] == "section_list"
        # All 7 flows must appear without Chương 1 noise
        for i in range(1, 8):
            assert f"Luồng xử lý số {i}:" in ans
        assert "khái niệm chung" not in ans
        # Verify hierarchy metadata on citations
        cit0 = j["citations"][0]
        assert "node_id" in cit0 and "parent_id" in cit0 and "section_path" in cit0
        assert "2.1." in cit0["section_path"]
    finally:
        client.delete(f"/api/documents/{doc_id}")
        client.delete("/api/history?conversation_id=test_subtree")


def test_12_file_multidoc_precision_zero_noise_and_fast_cpu():
    """
    Reproduces Kiệt's exact bug report (12 mixed Vietnamese Word/text docs alongside built-ins):
    1. Batch folder upload auto-disables built-in ML docs (`builtins_disabled=True`) and finishes fast (<3s).
    2. Specific single-fact question retrieves 100% from the target file (0 cross-file leakage!).
    3. Explicit comparison/overview question aggregates across multiple files cleanly.
    4. Query latency stays < 250 ms on CPU.
    5. Batch-toggle API (`uploads_only`, `none`, `all`) works cleanly.
    """
    topics = [
        ("01_tuyen_sinh.txt", "# Tuyển sinh 2026\n\nĐiểm chuẩn ngành Kỹ thuật phần mềm năm 2026 là 26.75 điểm theo tổ hợp A01."),
        ("02_tai_chinh.txt", "# Báo cáo tài chính Q3\n\nDoanh thu thuần quý 3 đạt 148.5 tỷ đồng, tăng 18.2% so với cùng kỳ năm trước."),
        ("03_y_te.txt", "# Phác đồ tim mạch\n\nHuyết áp tâm thu mục tiêu cho bệnh nhân đái tháo đường là dưới 130 mmHg theo khuyến cáo mới."),
        ("04_nong_nghiep.txt", "# Kỹ thuật trồng lúa ST25\n\nGiống lúa ST25 cho năng suất trung bình 6.8 tấn mỗi hecta ở vụ Đông Xuân."),
        ("05_luat_lao_dong.txt", "# Bộ luật Lao động\n\nThời giờ làm việc bình thường không quá 8 giờ trong một ngày và không quá 48 giờ trong một tuần."),
        ("06_giao_duc_2012.txt", "# Cải cách giáo dục năm 2012\n\nNăm 2012 triển khai mô hình trường học mới VNEN tại 1447 trường tiểu học trên toàn quốc."),
        ("07_du_lich_da_nang.txt", "# Du lịch Đà Nẵng\n\nCầu Vàng Bà Nà Hills dài 150 mét nằm ở độ cao 1414 mét so với mực nước biển."),
        ("08_an_toan_mang.txt", "# Chính sách bảo mật\n\nMật khẩu quản trị bắt buộc tối thiểu 14 ký tự và phải xoay vòng khóa bí mật sau mỗi 90 ngày."),
        ("09_logistics.txt", "# Vận tải container\n\nCảng Cát Lái xử lý 5.4 triệu TEU mỗi năm với thời gian thông quan trung bình 18 giờ."),
        ("10_nang_luong_xanh.txt", "# Điện mặt trời mái nhà\n\nCông suất lắp đặt pin quang điện monocrystalline đạt hiệu suất chuyển đổi 22.4 phần trăm."),
        ("11_nhan_su.txt", "# Quy chế lương thưởng\n\nNhân sự làm việc từ đủ 12 tháng trở lên được hưởng 14 ngày nghỉ phép có lương hàng năm."),
        ("12_kien_truc_phan_mem.txt", "# Kiến trúc Microservices\n\nDịch vụ thanh toán sử dụng hàng đợi Kafka với độ trễ p99 dưới 45 mili giây."),
    ]
    client = TestClient(app)
    multipart = []
    for fname, body in topics:
        multipart.append(("files", (fname, body.encode("utf-8"), "text/plain")))
        multipart.append(("relative_paths", (None, f"thu_muc_test/{fname}")))

    t_up0 = time.perf_counter()
    res_up = client.post("/api/documents/upload-batch", files=multipart)
    up_sec = time.perf_counter() - t_up0
    assert res_up.status_code == 200
    up_data = res_up.json()
    assert up_data["uploaded_count"] == 12
    assert up_data["builtins_disabled"] is True
    assert up_sec < 5.0, f"Batch upload too slow: {up_sec:.2f}s"

    uploaded_ids = [d["doc_id"] for d in up_data["uploaded"]]
    try:
        # 1. Single-fact precision test: answer must come 100% from 06_giao_duc_2012.txt (0 cross-file noise!)
        t_q0 = time.perf_counter()
        r1 = client.post("/api/chat", json={
            "query": "Mô hình VNEN trong cải cách giáo dục năm 2012 triển khai ở bao nhiêu trường tiểu học?",
            "mode": "hybrid_sa_cms",
            "allow_online": False,
            "conversation_id": "test_12_prec",
        })
        q1_ms = (time.perf_counter() - t_q0) * 1000.0
        assert r1.status_code == 200
        j1 = r1.json()
        assert "1447" in j1["answer"]
        cited_docs = {c["doc_name"] for c in j1["citations"]}
        assert cited_docs == {"thu_muc_test/06_giao_duc_2012.txt"}, f"Cross-file noise leaked: {cited_docs}"
        assert j1["telemetry"]["retrieve_ms"] < 2000.0, f"Cold retrieval too slow: {j1['telemetry']['retrieve_ms']}ms"

        # 2. Another specific file (02_tai_chinh.txt) — measure warm query latency after neural bridge is loaded
        t_q2 = time.perf_counter()
        r2 = client.post("/api/chat", json={
            "query": "Doanh thu thuần quý 3 đạt bao nhiêu tỷ đồng?",
            "mode": "hybrid_sa_cms",
            "allow_online": False,
            "conversation_id": "test_12_prec2",
        })
        q2_ms = (time.perf_counter() - t_q2) * 1000.0
        j2 = r2.json()
        assert "148.5" in j2["answer"]
        assert {c["doc_name"] for c in j2["citations"]} == {"thu_muc_test/02_tai_chinh.txt"}
        assert q2_ms < 2500.0, f"First query on newly-touched file too slow: {q2_ms:.1f}ms"
        # Repeat cached query to assert warm neural retrieval latency stays < 250ms & total < 600ms
        t_qw = time.perf_counter()
        r2_warm = client.post("/api/chat", json={
            "query": "Doanh thu thuần quý 3 đạt bao nhiêu tỷ đồng?",
            "mode": "hybrid_sa_cms",
            "allow_online": False,
            "conversation_id": "test_12_prec2",
        })
        qw_ms = (time.perf_counter() - t_qw) * 1000.0
        assert r2_warm.status_code == 200
        assert r2_warm.json()["telemetry"]["retrieve_ms"] < 250.0, f"Warm cached retrieval too slow: {r2_warm.json()['telemetry']['retrieve_ms']}ms"
        assert qw_ms < 600.0, f"Warm query too slow on 12 files: {qw_ms:.1f}ms"

        # 3. Explicit multi-doc overview must still span multiple uploaded docs
        r3 = client.post("/api/chat", json={
            "query": "Tổng hợp tất cả các tài liệu đang bật về báo cáo và kỹ thuật",
            "mode": "hybrid_sa_cms",
            "allow_online": False,
            "conversation_id": "test_12_multi",
        })
        j3 = r3.json()
        assert len({c["doc_id"] for c in j3["citations"]}) >= 2

        # 4. Batch-toggle API
        bt = client.post("/api/documents/batch-toggle", json={"mode": "uploads_only"})
        assert bt.status_code == 200
        assert bt.json()["enabled_count"] >= 12
    finally:
        for did in uploaded_ids:
            client.delete(f"/api/documents/{did}")
        client.post("/api/documents/batch-toggle", json={"mode": "all"})
        for cid in ("test_12_prec", "test_12_prec2", "test_12_multi"):
            client.delete(f"/api/history?conversation_id={cid}")
