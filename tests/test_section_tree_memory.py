from types import SimpleNamespace

from webapp.cms_memory import MultiTimescaleMemory
from webapp.rag_engine import DocumentRAGEngine
from webapp.section_pipeline import SectionPipelineConfig, SectionRoutingAdapter


def route(chunks, query, **kwargs):
    return SectionRoutingAdapter.try_route(
        query=query, chunks=chunks, documents={"a": SimpleNamespace(name="report.md")},
        allowed_doc_ids={"a"}, config=SectionPipelineConfig(), **kwargs,
    )


def test_nested_markdown_parents_and_repeated_leaf_titles():
    text = """# Chương 1: Tổng quan
## Quy trình chung
#### Phương pháp nghiên cứu
Khảo sát trực tiếp tại phòng thí nghiệm thứ nhất.
# Chương 2: Kết quả
## Quy trình chung
#### Phương pháp nghiên cứu
Đối chứng trên một tập mẫu độc lập ở phòng thứ hai."""
    chunks = DocumentRAGEngine._chunk_markdown(text, "a", "report.md")
    memory = MultiTimescaleMemory()
    memory.index_document("a", "report.md", chunks)
    nodes = memory.get_section_summaries("a")
    by_id = {n["section_id"]: n for n in nodes}
    assert len(by_id) == 6
    for ch in chunks:
        root, parent = ch.ancestor_ids
        assert by_id[ch.section_id]["parent_section_id"] == parent
        assert by_id[parent]["parent_section_id"] == root
        assert by_id[ch.section_id]["section_path"] == ch.section_path
        assert by_id[ch.section_id]["segment_count"] == 1
    scores = memory.route_bottom_up("nghiên cứu", [(1.0, chunks[1])], {"a"})["section_boost"]
    assert len(scores) == 3
    assert all(path.startswith("Chương 2") for _, path in scores)
    ambiguous = route(chunks, "Phương pháp nghiên cứu")
    assert not ambiguous["citations"]
    assert all(f"Chương {i}" in ambiguous["clarification_question"] for i in (1, 2))
    for q in ("Chương 2", "Phương pháp nghiên cứu trong chương 2"):
        result = route(chunks, q)
        assert [c["chunk_id"] for c in result["citations"]] == [chunks[1].chunk_id]


def test_plain_text_numbered_subtree_and_active_scope():
    text = """Chương 1: Kỹ thuật
I. Thiết bị
1. Xử lý dữ liệu
1.1. Thu thập tín hiệu
a) Kênh thứ nhất
Tín hiệu được ghi lại ở tần số một trăm hertz.
b) Kênh thứ hai
Tín hiệu tiếp theo chạy qua bộ lọc nhiễu.
1.2. Kết luận chung
Đây là một mục khác không được lấy vào."""
    chunks = DocumentRAGEngine._chunk_plain_text(text, "a", "report.txt")
    chunks += DocumentRAGEngine._chunk_plain_text(text, "b", "hidden.txt")
    result = route(chunks, "Mục 1.1")
    citations = result["citations"]
    assert len(citations) == 2
    assert all(c["doc_id"] == "a" and len(c["ancestor_ids"]) == 4 for c in citations)
    assert all(result["target_section_uid"] in c["ancestor_ids"] for c in citations)


def test_snapshot_keeps_parent_links_and_asks_for_ambiguous_branch(tmp_path):
    engine = DocumentRAGEngine(tmp_path)
    content = """# Chương 1: Cấu hình
## Dữ liệu đầu vào
Máy chủ ghi nhận thông tin từ cảm biến nhiệt độ.
# Chương 2: Kiểm thử
## Dữ liệu đầu vào
Máy chủ nhận tín hiệu giả lập để kiểm tra lỗi."""
    doc = engine.upload_document("test.md", content.encode("utf8"))
    snapshot = engine.export_memory_snapshot(tmp_path / "backup")
    engine.restore_memory_snapshot(snapshot["mem_path"])
    result = engine.answer_question("Dữ liệu đầu vào", active_doc_ids=[doc.doc_id])
    assert result["clarification_needed"] and not result["citations"]
    scoped = engine.answer_question("Dữ liệu đầu vào trong chương 2", active_doc_ids=[doc.doc_id])
    assert "giả lập" in scoped["answer"] and "nhiệt độ" not in scoped["answer"]
    assert scoped["citations"][0]["ancestor_ids"]
