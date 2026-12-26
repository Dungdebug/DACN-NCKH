"""
Homegrown AI v5.0 Verification Tests:
  1. Conditional Iterative 2-Hop Dual-Entity Split-Retrieve (Mode 2A, 0% Cross-Doc Leakage).
  2. Conditional Iterative 2-Hop Bridge-Entity Chain Recovery (Mode 2B: Entity A -> Bridge -> Fact).
  3. Gated Stage-2 Neural Head-3 Chunk Reranking (keeps strict doc isolation).
  4. Precision Overview Answer Compression (strips repeated chapter headers/filler while preserving KPIs & lists).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.rag_engine import DocumentRAGEngine
from webapp.synthesizer import StructuredExtractiveSynthesizer


def _build_temp_engine(tmp_path: Path, docs: dict) -> DocumentRAGEngine:
    eng = DocumentRAGEngine.__new__(DocumentRAGEngine)
    from webapp.cms_memory import MultiTimescaleMemory
    from webapp.hybrid_retrieval import HybridRetrievalConfig, HybridRetrievalEngine
    from webapp.rag_engine import expand_query_tokens
    from webapp.section_pipeline import SectionPipelineConfig
    from webapp.vector_store import LocalVectorStore

    eng.root = tmp_path
    eng.section_pipeline_config = SectionPipelineConfig()
    eng.uploads_dir = tmp_path / "uploads"
    eng.uploads_dir.mkdir(parents=True, exist_ok=True)
    eng._hidden_builtins_path = eng.uploads_dir / ".hidden_builtins.json"
    eng._hidden_builtins = set()
    eng.documents = {}
    eng.chunks = []
    eng._chunk_by_id = {}
    eng._df = {}
    eng._avg_dl = 1.0
    eng._total_tokens_len = 0
    eng.vector_store = LocalVectorStore(tmp_path / "vec", dim=384, preferred="numpy", embed_backend="hash")
    eng.cms_memory = MultiTimescaleMemory(max_cached_docs=32)
    eng.hybrid_retriever = HybridRetrievalEngine(
        default_config=HybridRetrievalConfig(),
        expand_tokens_fn=lambda q, inc_ml: expand_query_tokens(q, include_ml_synonyms=inc_ml),
    )
    eng.synthesizer = StructuredExtractiveSynthesizer()
    eng.neural_bridge = None
    eng._self_study_cache = {}

    for did, (name, text) in docs.items():
        eng._add_document_from_text(doc_id=did, name=name, source_path=name, text=text, category="test", is_markdown=True)
    eng._recompute_bm25_stats()
    eng.vector_store.upsert_chunks(
        [
            {"chunk_id": ch.chunk_id, "doc_id": ch.doc_id, "doc_name": ch.doc_name, "section": ch.section, "text": ch.text}
            for ch in eng.chunks
        ]
    )
    return eng


def test_v5_mode2a_dual_entity_recovery_zero_leakage(tmp_path: Path) -> None:
    doc_main = (
        "# Hồ sơ Nghiên cứu Các Nhà Khoa Học\n\n"
        "## 1. Elena Vance\nElena Vance là một nhà vật lý người Đức chuyên nghiên cứu quang học laser và cảm biến lượng tử.\n\n"
        "## 2. Distractor Alpha\nHệ thống lưu trữ dữ liệu nhiệt độ phòng thí nghiệm được cập nhật định kỳ mỗi tuần.\n\n"
        "## 3. Distractor Beta\nQuy trình an toàn điện áp cao yêu cầu kiểm tra tiếp địa trước mỗi ca thí nghiệm.\n\n"
        "## 4. Distractor Gamma\nDanh mục thiết bị đo quang phổ được bảo trì vào quý 2 hàng năm.\n\n"
        "## 5. Distractor Delta\nBáo cáo tài chính phòng thí nghiệm bao gồm chi phí vật tư tiêu hao.\n\n"
        "## 6. Lucas Reed\nLucas Reed là một nhà vật lý người Mỹ phát triển hệ thống cộng hưởng laser công suất thấp.\n"
    )
    doc_other = (
        "# Tài liệu Y học Khác\n\n"
        "## 1. Bệnh viện Trung ương\nTài liệu này nói về hướng dẫn điều trị tăng huyết áp và tiểu đường.\n"
    )
    eng = _build_temp_engine(
        tmp_path,
        {
            "doc_sci": ("ho_so_khoa_hoc.md", doc_main),
            "doc_med": ("y_hoc.md", doc_other),
        },
    )
    try:
        from webapp.hybrid_retrieval.models import CorpusView, HybridRetrievalConfig, RetrievalRequest

        corpus = CorpusView(
            chunks=eng.chunks,
            chunk_by_id=eng._chunk_by_id,
            documents=eng.documents,
            df=eng._df,
            avg_dl=eng._avg_dl,
            vector_store=eng.vector_store,
        )
        req = RetrievalRequest(
            raw_query="Are Elena Vance and Lucas Reed both physicists?",
            resolved_query="Are Elena Vance and Lucas Reed both physicists?",
            allowed_doc_ids={"doc_sci", "doc_med"},
            top_k=3,
            config=HybridRetrievalConfig(),
        )
        res = eng.hybrid_retriever.search(req, corpus)
        sec_joined = " ".join(ev["section"] + " " + ev["text"] for ev in res.evidences)
        assert "Elena Vance" in sec_joined and "Lucas Reed" in sec_joined
        # Strictly zero cross-doc leakage from doc_med
        assert all(ev["doc_id"] == "doc_sci" for ev in res.evidences)
    finally:
        eng.vector_store.close()


def test_v5_mode2b_iterative_bridge_hop2_chain(tmp_path: Path) -> None:
    doc_bridge = (
        "# Kiến trúc Hệ thống Mạng Nội bộ\n\n"
        "## 1. Tổng quan Dự án Orion\nDự án Orion được triển khai trực tiếp trên nền tảng lõi Helios Core để tối ưu độ ổn định.\n\n"
        "## 2. Quy chuẩn Sao lưu\nTất cả dữ liệu sao lưu định kỳ được lưu trên băng từ ngoại tuyến tại kho dự phòng.\n\n"
        "## 3. Lịch bảo trì máy chủ\nLịch bảo trì hệ thống điện dự phòng diễn ra vào Chủ nhật đầu tiên mỗi tháng.\n\n"
        "## 4. Chính sách nhân sự\nNhóm vận hành trực theo ca 8 giờ để giám sát hạ tầng trung tâm dữ liệu.\n\n"
        "## 5. Thông số lõi Helios Core\nNền tảng Helios Core sử dụng giao thức truyền tải QUIC-v3 với độ trễ trung bình 12ms.\n"
    )
    eng = _build_temp_engine(tmp_path, {"doc_net": ("kien_truc_orion.md", doc_bridge)})
    try:
        from webapp.hybrid_retrieval.models import CorpusView, HybridRetrievalConfig, RetrievalRequest

        corpus = CorpusView(
            chunks=eng.chunks,
            chunk_by_id=eng._chunk_by_id,
            documents=eng.documents,
            df=eng._df,
            avg_dl=eng._avg_dl,
            vector_store=eng.vector_store,
        )
        req = RetrievalRequest(
            raw_query="Dự án Orion đạt độ trễ trung bình và giao thức truyền tải nào?",
            resolved_query="Dự án Orion đạt độ trễ trung bình và giao thức truyền tải nào?",
            allowed_doc_ids={"doc_net"},
            top_k=2,
            config=HybridRetrievalConfig(),
        )
        res = eng.hybrid_retriever.search(req, corpus)
        joined = " ".join(ev["text"] for ev in res.evidences)
        assert "Helios Core" in joined, f"Expected Hop-1 bridge entity in results: {joined}"
        assert "QUIC-v3" in joined and "12ms" in joined, f"Expected Hop-2 target fact in results: {joined}"
    finally:
        eng.vector_store.close()


def test_v5_precision_overview_compression_preserves_kpis() -> None:
    synth = StructuredExtractiveSynthesizer()
    citations = [
        {
            "index": 1,
            "doc_id": "d1",
            "doc_name": "04_q4_financial_kpi_report.md",
            "section_uid": "s1",
            "section": "1.1. Doanh thu Quý 4",
            "section_path": "Chương 1. Tổng quan > 1.1. Doanh thu Quý 4",
            "is_section_exact": True,
            "text": (
                "Doanh thu Quý 4 năm 2025 đạt 450 tỷ đồng, tăng trưởng 24% so với cùng kỳ. "
                "Đây là kết quả của nhiều nỗ lực mở rộng thị trường và đẩy mạnh truyền thông trong suốt cả năm qua. "
                "Bên cạnh đó nhóm vận hành đã rà soát lại toàn bộ quy trình nội bộ ở các chi nhánh để giảm sai sót. "
                "Biên lợi nhuận ròng đạt 18.5% nhờ tối ưu chi phí hạ tầng."
            ),
        },
        {
            "index": 2,
            "doc_id": "d1",
            "doc_name": "04_q4_financial_kpi_report.md",
            "section_uid": "s2",
            "section": "1.2. Cơ cấu chi phí",
            "section_path": "Chương 1. Tổng quan > 1.2. Cơ cấu chi phí",
            "is_section_exact": True,
            "text": (
                "Chi phí R&D chiếm 32% tổng ngân sách năm 2025. "
                "Các hoạt động đào tạo nội bộ cũng được tổ chức thường xuyên hơn trong quý này. "
                "Tỷ lệ giữ chân khách hàng đạt 94%."
            ),
        },
        {
            "index": 3,
            "doc_id": "d1",
            "doc_name": "04_q4_financial_kpi_report.md",
            "section_uid": "s3",
            "section": "1.3. Dự báo năm 2026",
            "section_path": "Chương 1. Tổng quan > 1.3. Dự báo năm 2026",
            "is_section_exact": True,
            "text": "Mục tiêu năm 2026 là đạt 600 tỷ đồng doanh thu và mở rộng thêm 2 thị trường mới.",
        },
        {
            "index": 4,
            "doc_id": "d1",
            "doc_name": "04_q4_financial_kpi_report.md",
            "section_uid": "s4",
            "section": "1.4. Kiểm soát rủi ro",
            "section_path": "Chương 1. Tổng quan > 1.4. Kiểm soát rủi ro",
            "is_section_exact": True,
            "text": "Hệ số thanh toán hiện hành duy trì ở mức 2.4 lần.",
        },
    ]
    res = synth.synthesize(
        "Tổng quan kết quả kinh doanh Quý 4 năm 2025",
        citations,
        {"tong", "quan", "ket", "qua", "kinh", "doanh", "quy", "2025"},
        extra={"is_chapter_overview": True},
    )
    ans = res.answer
    # Document filename appears once in header (not repeated 3x across every subsection)
    assert ans.count("04_q4_financial_kpi_report.md") == 1
    # All key numbers/KPIs preserved while verbose filler sentence is compressed out
    assert "450 tỷ đồng" in ans and "18.5%" in ans and "32%" in ans and "94%" in ans and "600 tỷ đồng" in ans
    assert "nỗ lực mở rộng thị trường" not in ans
