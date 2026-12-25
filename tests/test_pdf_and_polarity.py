from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import evaluate_predictions
from webapp.section_pipeline import SectionPipelineConfig, SectionRoutingAdapter


def test_repeated_child_and_page_header(monkeypatch):
    monkeypatch.setenv("USE_HEAD2_STRUCTURE", "0")
    text = """=== PAGE 1 ===
MỤC LỤC
Chương 1: Tổng quan .... 1
Chương 2: Thực nghiệm .... 2
Kết luận chung .... 3
Chương 1: Tổng quan
1. Phương pháp nghiên cứu
Nhánh A dùng khảo sát trực tiếp.
=== PAGE 2 ===
Chương 2: Thực nghiệm
1. Phương pháp nghiên cứu
Nhánh B dùng thí nghiệm đối chứng.
=== PAGE 3 ===
1. Phương pháp nghiên cứu
Kết quả được kiểm tra độc lập.
2. Kết luận chung
Đây là một mục khác trong cùng chương."""
    chunks = DocumentRAGEngine._chunk_paper_pages(text, "doc", "doc.pdf")
    assert "Nhánh A" in chunks[0].text and "MỤC LỤC" not in chunks[0].text
    route = SectionRoutingAdapter.try_route(
        query="Phương pháp nghiên cứu trong chương 2", chunks=chunks, documents={},
        allowed_doc_ids={"doc"}, config=SectionPipelineConfig(),
    )
    citations = route["citations"]
    assert [c["page_number"] for c in citations] == [2, 3]
    assert len({c["section_uid"] for c in citations}) == 1
    assert "Nhánh B" in citations[0]["text"]
    assert "kiểm tra độc lập" in citations[1]["text"]


def test_binary_requires_decision_even_with_correct_document():
    answers = ["Yes.", "No evidence", "**Key answer:** No, they differ.", "Yes or no", "Không."]
    items = [{"id": str(i), "gold_answer": "no", "gold_doc_names": ["a.pdf"]}
             for i in range(len(answers))]
    predictions = [{"id": str(i), "answer": answer, "refused": False,
                    "citations": [{"doc_id": "a", "doc_name": "a.pdf"}]}
                   for i, answer in enumerate(answers)]
    result = evaluate_predictions(items, predictions)
    assert all(row["passed"] for row in result["items"])
    assert [row["strict_binary_passed"] for row in result["items"]] == [False, False, True, False, True]
    assert result["metrics"]["binary_accuracy"]["value"] == 0.4
    assert result["metrics"]["strict_binary_pass_rate"]["value"] == 0.4
    assert result["metrics"]["pass_rate"]["value"] == 1.0
