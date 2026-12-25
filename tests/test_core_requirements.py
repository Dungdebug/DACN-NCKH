from __future__ import annotations

from pathlib import Path
from webapp.rag_engine import DocumentRAGEngine


SAMPLE_DOC_V1 = """# Giới thiệu hệ thống SA-CMS

Hệ thống SA-CMS (Structure-Aligned Continuum Memory System) được thiết kế để quản lý bộ nhớ liên tục đa thang căn theo ranh giới cấu trúc tự nhiên của tài liệu.

## Kiến trúc 3 mức bộ nhớ

Mức 1 lưu trữ chi tiết từng đoạn văn bản kèm mã đoạn và chỉ mục vector. Mức 2 tóm tắt theo từng mục lớn và khái niệm cốt lõi. Mức 3 tổng hợp toàn văn tài liệu và mối liên hệ giữa các mục.

## Kết quả thực nghiệm phiên bản 1

Trên tập đánh giá chuẩn phiên bản 1, mô hình SA-CMS đạt độ chính xác 84.5% và độ trễ trung bình 120ms trên GPU 4GB VRAM.
"""

SAMPLE_DOC_V2 = """# Giới thiệu hệ thống SA-CMS (Phiên bản 2)

Hệ thống SA-CMS phiên bản 2 bổ sung cơ chế củng cố tri thức tự học và cập nhật phiên bản tài liệu trực tuyến.

## Kết quả thực nghiệm phiên bản 2

Trên tập đánh giá chuẩn phiên bản 2, mô hình SA-CMS đạt độ chính xác 91.2% và độ trễ trung bình 95ms trên GPU 4GB VRAM.
"""


def test_all_7_core_requirements_end_to_end(tmp_path: Path):
    # Create an isolated workspace root so built-in repo files do not interfere
    engine = DocumentRAGEngine(workspace_root=tmp_path)
    assert len(engine.documents) == 0

    # 1. Nạp và phân tích cấu trúc tài liệu (đoạn, mục, toàn văn)
    rec = engine.upload_document("sa_cms_spec.md", SAMPLE_DOC_V1.encode("utf-8"))
    assert rec.version == 1
    assert rec.num_chunks >= 3
    doc_chunks = [c for c in engine.chunks if c.doc_id == rec.doc_id]
    assert len({c.section for c in doc_chunks}) >= 2

    # 2. Cập nhật bộ nhớ đa thang (SA-CMS) 3 mức + chỉ mục truy hồi
    assert rec.doc_id in engine.cms_memory._documents
    sec_nodes = [n for n in engine.cms_memory._sections.values() if n.doc_id == rec.doc_id]
    assert len(sec_nodes) >= 2
    vec_hits = engine.vector_store.search("độ chính xác SA-CMS", top_k=3, allowed_doc_ids={rec.doc_id})
    assert len(vec_hits) >= 1

    # 3. Tự học bằng câu hỏi tự sinh & củng cố bộ nhớ
    ss_preview = engine.get_self_study_qa(rec.doc_id)
    assert ss_preview is not None and sum(len(s["qa_pairs"]) for s in ss_preview["sections"]) >= 2
    ss_res = engine.consolidate_self_study_qa(rec.doc_id)
    assert ss_res is not None and ss_res["consolidated_qa_count"] >= 1
    assert engine.documents[rec.doc_id].self_study_consolidated is True
    chunks_after_first = len(engine.chunks)
    # Idempotency check
    engine.consolidate_self_study_qa(rec.doc_id)
    assert len(engine.chunks) == chunks_after_first

    # 4 & 5. Chatbot hỏi đáp thông minh + Trích dẫn nguồn chứng cứ (có mã đoạn chunk_id)
    ans_ok = engine.answer_question(
        query="Độ chính xác và độ trễ của mô hình SA-CMS là bao nhiêu?",
        mode="hybrid_sa_cms",
        active_doc_ids=[rec.doc_id],
        allow_online=False,
    )
    assert ans_ok["telemetry"].get("refused", False) is False
    assert "84.5%" in ans_ok["answer"]
    assert len(ans_ok["citations"]) >= 1
    assert ans_ok["citations"][0]["chunk_id"].startswith(rec.doc_id)

    # 6. Từ chối trả lời khi không có thông tin
    ans_ood = engine.answer_question(
        query="Công thức nấu phở bò Nam Định gồm những gia vị nào?",
        mode="hybrid_sa_cms",
        active_doc_ids=[rec.doc_id],
        allow_online=False,
    )
    assert ans_ood["telemetry"]["refused"] is True
    assert any(k in ans_ood["answer"] for k in ("Từ chối", "Không đủ", "đủ căn cứ"))

    # 7. Quản lý kho tài liệu: Sao lưu -> Cập nhật phiên bản mới (v1 -> v2) -> Khôi phục bộ nhớ v1
    snap_dir = tmp_path / "webapp" / "data" / "snapshots"
    backup_v1 = engine.export_memory_snapshot(snap_dir, note="Bản sao lưu v1")
    assert backup_v1["doc_count"] == 1
    assert Path(tmp_path / backup_v1["mem_path"]).exists()

    rec_v2 = engine.update_document_version(rec.doc_id, "sa_cms_spec_v2.md", SAMPLE_DOC_V2.encode("utf-8"))
    assert rec_v2.doc_id == rec.doc_id
    assert rec_v2.version == 2
    ans_v2 = engine.answer_question(
        query="Độ chính xác của mô hình SA-CMS là bao nhiêu?",
        mode="hybrid_sa_cms",
        active_doc_ids=[rec.doc_id],
        allow_online=False,
    )
    assert "91.2%" in ans_v2["answer"]
    assert "84.5%" not in ans_v2["answer"]

    # Restore v1 memory snapshot
    restored = engine.restore_memory_snapshot(Path(backup_v1["mem_path"]))
    assert restored["restored_documents"] == 1
    assert engine.documents[rec.doc_id].version == 1
    assert engine.documents[rec.doc_id].self_study_consolidated is True
    ans_restored = engine.answer_question(
        query="Độ chính xác của mô hình SA-CMS là bao nhiêu?",
        mode="hybrid_sa_cms",
        active_doc_ids=[rec.doc_id],
        allow_online=False,
    )
    assert "84.5%" in ans_restored["answer"]
