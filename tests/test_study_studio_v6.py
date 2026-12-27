"""
Unit & Integration Tests for Struct-HOPE Study Studio v6.0 (NotebookLM Offline — Zero-LLM):
1. Interactive Mindmap / Concept Hierarchy (SA-CMS + Head 2 + Head 1 + MMR)
2. 2-Document Structured Comparison (Bipartite Alignment + Numeric Conflict + Unique A/B)
3. Grounded MCQ Quiz & Exam Builder + Auto-Grading Weak-Section Diagnostic
4. Chat-Session Summarizer (Answered vs OOS Separation + MMR + Unread SA-CMS Suggestions)
5. Strict Focus Lock & Scope Leak Fixes (/api/evidence/search & _scoped_memory_conv_id)
6. Dashboard Algorithm Lineage Map & Air-Gap HTML Hygiene (0 Google GSI / 0 commercial bloat)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.cms_memory import MultiTimescaleMemory
from webapp.rag_engine import DocumentRAGEngine
from webapp.studio import (
    build_algorithm_lineage_payload,
    build_document_mindmap,
    compare_two_documents,
    detect_multidoc_studio_intent,
    generate_grounded_quiz_or_exam,
    generate_multidoc_qa,
    grade_exam_submission,
    summarize_chat_session,
    synthesize_multidoc_summary,
)


DOC_A_MD = """# Quy chế Đào tạo Đại học 2023

## 1. Khối lượng tín chỉ và thời gian học
Chương trình cử nhân chuẩn yêu cầu tối thiểu 120 tín chỉ tích lũy trong thời gian thiết kế 4 năm.
Sinh viên được phép đăng ký tối đa 24 tín chỉ trong một học kỳ chính và tối thiểu 12 tín chỉ.

## 2. Đánh giá điểm rèn luyện và học bổng
Điều kiện xét học bổng khuyến khích học tập loại Giỏi là điểm trung bình học kỳ đạt từ 3.20 điểm trở lên.
Mức học bổng loại Xuất sắc chiếm tỷ lệ 15% tổng quỹ học bổng toàn trường.

## 3. Chính sách bảo lưu cũ 2023
Sinh viên được bảo lưu kết quả học tập tối đa 2 học kỳ liên tiếp khi có giấy xác nhận hợp lệ.
"""

DOC_B_MD = """# Quy chế Đào tạo Đại học 2025

## 1. Khối lượng tín chỉ và thời gian học
Chương trình cử nhân cập nhật năm 2025 yêu cầu tối thiểu 135 tín chỉ tích lũy trong thời gian thiết kế 4 năm.
Sinh viên được phép đăng ký tối đa 24 tín chỉ trong một học kỳ chính và tối thiểu 14 tín chỉ.

## 2. Đánh giá điểm rèn luyện và học bổng
Điều kiện xét học bổng khuyến khích học tập loại Giỏi là điểm trung bình học kỳ đạt từ 3.40 điểm trở lên.
Mức học bổng loại Xuất sắc chiếm tỷ lệ 25% tổng quỹ học bổng toàn trường.

## 4. Quy định đồ án AI và NCKH 2025
Sinh viên tham gia nghiên cứu khoa học cấp trường năm 2025 được cộng tối đa 10 điểm rèn luyện vào học kỳ xét.
"""


def _make_mock_engine():
    """Builds a lightweight real SA-CMS + chunked Document engine for fast deterministic Studio tests."""
    cms = MultiTimescaleMemory()
    docs = {}
    all_chunks = []

    for doc_id, name, text in [
        ("doc_qc_2023", "Quy_che_2023.md", DOC_A_MD),
        ("doc_qc_2025", "Quy_che_2025.md", DOC_B_MD),
    ]:
        chunks = DocumentRAGEngine._chunk_markdown(text=text, doc_id=doc_id, doc_name=name)
        all_chunks.extend(chunks)
        docs[doc_id] = SimpleNamespace(
            doc_id=doc_id,
            name=name,
            num_chunks=len(chunks),
            enabled=True,
            category="uploaded",
        )
        cms.index_document(doc_id=doc_id, doc_name=name, chunks=chunks)

    return SimpleNamespace(documents=docs, chunks=all_chunks, cms_memory=cms)


def test_mindmap_hierarchy_and_mermaid():
    engine = _make_mock_engine()
    res = build_document_mindmap(engine, doc_id="doc_qc_2023", max_depth=3, max_concepts_per_section=2)
    assert res["doc_id"] == "doc_qc_2023"
    assert len(res["nodes"]) >= 4
    assert any(n["type"] == "document" for n in res["nodes"])
    assert any(n["type"] in ("chapter", "section") for n in res["nodes"])
    assert res["mermaid"].startswith("flowchart LR")
    # Every non-root node must connect via a valid edge
    node_ids = {n["id"] for n in res["nodes"]}
    for ed in res["edges"]:
        assert ed["source"] in node_ids and ed["target"] in node_ids


def test_compare_two_documents_detects_numeric_conflicts_and_uniques():
    engine = _make_mock_engine()
    res = compare_two_documents(engine, doc_a_id="doc_qc_2023", doc_b_id="doc_qc_2025")
    assert res["summary"]["aligned_count"] >= 2
    assert res["summary"]["conflict_count"] >= 1, f"Expected numeric conflict between 2023 and 2025 rules: {res}"
    # Must NEVER falsely claim Head 4 when Head 4 was not invoked
    assert not any("Head 4" in h for h in res["telemetry"]["provenance"]["neural"])
    # Unique sections should NOT be force-paired
    unique_a_secs = [u["section"] for u in res["unique_a"]]
    unique_b_secs = [u["section"] for u in res["unique_b"]]
    assert any("2023" in s or "bảo lưu" in s.lower() for s in unique_a_secs)
    assert any("2025" in s or "NCKH" in s for s in unique_b_secs)


def test_grounded_quiz_exam_and_weak_section_grading():
    engine = _make_mock_engine()
    quiz = generate_grounded_quiz_or_exam(
        engine,
        doc_ids=["doc_qc_2023", "doc_qc_2025"],
        num_questions=6,
        mode="exam",
        include_true_false=True,
        seed=42,
    )
    qs = quiz["questions"]
    assert len(qs) >= 3
    assert quiz["time_limit_min"] >= 5
    assert "# Đề Kiểm Tra Tự Động" in quiz["export_markdown"]

    for q in qs:
        assert q["citation"]["doc_id"] in {"doc_qc_2023", "doc_qc_2025"}
        assert q["citation"]["evidence"]
        assert len(q["options"]) in (2, 4)
        # All options must be surface-distinct
        assert len({o.lower().strip() for o in q["options"]}) == len(q["options"])
        if q["type"] == "mcq":
            assert q["correct_answer"].lower() in q["citation"]["evidence"].lower()

    # Deliberately answer every question WRONG to verify weak-section diagnostic triggers
    wrong_answers = {q["id"]: (q["correct_index"] + 1) % len(q["options"]) for q in qs}
    graded = grade_exam_submission(qs, wrong_answers)
    assert graded["correct"] == 0
    assert graded["score_pct"] == 0.0
    assert len(graded["weak_sections"]) >= 1
    assert "ôn lại mục này" in graded["weak_sections"][0]["recommendation"]


def test_chat_summary_separates_answered_and_refused_oos():
    engine = _make_mock_engine()
    messages = [
        {"role": "user", "content": "Quy chế 2023 yêu cầu bao nhiêu tín chỉ?"},
        {
            "role": "assistant",
            "content": "Chương trình cử nhân chuẩn yêu cầu tối thiểu 120 tín chỉ tích lũy trong thời gian thiết kế 4 năm. Sinh viên đăng ký tối đa 24 tín chỉ mỗi học kỳ.",
            "citations": [{"doc_id": "doc_qc_2023", "doc_name": "Quy_che_2023.md", "section": "1. Khối lượng tín chỉ và thời gian học", "chunk_id": "c1"}],
            "telemetry": {"refused": False},
        },
        {"role": "user", "content": "Giá vàng SJC hôm nay bao nhiêu?"},
        {
            "role": "assistant",
            "content": "Không tìm thấy thông tin về giá vàng trong tài liệu đang hoạt động (ngoài phạm vi).",
            "citations": [],
            "telemetry": {"refused": True},
        },
    ]
    res = summarize_chat_session(messages, engine=engine, active_doc_ids=["doc_qc_2023"], max_bullets=6)
    assert res["turn_count"] == 2
    assert res["answered_count"] == 1
    assert res["unanswered_count"] == 1
    assert len(res["core_facts"]) >= 1
    # Refused OOS content must NEVER leak into verified core facts
    joined_facts = " ".join(f["text"].lower() for f in res["core_facts"])
    assert "giá vàng" not in joined_facts
    assert len(res["suggested_sections"]) >= 1

    # Strict scope isolation: switching active_doc_ids to doc_qc_2025 must exclude doc_qc_2023 facts
    res_b = summarize_chat_session(messages, engine=engine, active_doc_ids=["doc_qc_2025"], max_bullets=6)
    assert res_b["answered_count"] == 0
    assert res_b["core_facts"] == []


def test_scope_isolation_and_airgap_dashboard_hygiene():
    from webapp.studio import scoped_memory_conv_id

    k_a = scoped_memory_conv_id("sess_1", ["doc_a"])
    k_b = scoped_memory_conv_id("sess_1", ["doc_b"])
    k_ab = scoped_memory_conv_id("sess_1", ["doc_b", "doc_a"])
    k_ba = scoped_memory_conv_id("sess_1", ["doc_a", "doc_b"])
    assert k_a != k_b
    assert k_ab == k_ba  # Order-invariant scope hash

    # Verify /api/evidence/search accepts active_doc_ids and algorithm-map uses WORKSPACE_ROOT (never undefined ROOT)
    srv_src = (ROOT / "webapp" / "server.py").read_text(encoding="utf-8")
    assert "def search_evidence(q: str, top_k: int = 5, active_doc_ids: Optional[str] = None)" in srv_src
    assert "build_algorithm_lineage_payload(WORKSPACE_ROOT)" in srv_src

    # Verify Dashboard Algorithm Lineage payload reads real verified ablation JSON
    algo = build_algorithm_lineage_payload(ROOT)
    assert algo["zero_llm_verified"] is True
    assert len(algo["layers"]) == 6
    assert len(algo["head_ablation_v4"]) >= 5

    # Verify index.html has zero external Google GSI script and zero commercial upgrade bloat
    html_text = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
    assert "accounts.google.com/gsi/client" not in html_text
    assert "profileUpgradeBtn" not in html_text
    assert "benchAlgoPanel" in html_text
    assert "studioPanel" in html_text


def test_multidoc_summary_and_multidoc_qa_generation():
    # 1. Intent detection must catch multi-doc summary & Q&A gen WITHOUT hijacking normal Q&A
    assert detect_multidoc_studio_intent("tóm tắt cả 2 tài liệu này giúp tôi", 2) == "multidoc_summary"
    assert detect_multidoc_studio_intent("tóm tắt tất cả các file", 3) == "multidoc_summary"
    assert detect_multidoc_studio_intent("sinh câu hỏi và giải đáp cho 2 tài liệu", 2) == "multidoc_qa"
    assert detect_multidoc_studio_intent("Chương 2 quy định bao nhiêu tín chỉ?", 2) is None
    assert detect_multidoc_studio_intent("Giá vàng hôm nay bao nhiêu?", 2) is None

    engine = _make_mock_engine()

    # 2. Multi-doc summary MUST cover 100% of BOTH loaded docs + cross-doc conflicts
    msum = synthesize_multidoc_summary(engine, doc_ids=["doc_qc_2023", "doc_qc_2025"], query="tóm tắt cả 2 tài liệu")
    assert msum["doc_count"] == 2
    assert msum["telemetry"]["refused"] is False
    assert "Quy_che_2023.md" in msum["answer"]
    assert "Quy_che_2025.md" in msum["answer"]
    assert len(msum["cross_doc"]["conflicts"]) >= 1
    assert len(msum["citations"]) >= 2

    # 3. Multi-doc Q&A generator MUST produce both cross-doc comparison Q&As AND per-doc Q&As
    mqa = generate_multidoc_qa(engine, doc_ids=["doc_qc_2023", "doc_qc_2025"], num_questions=6, include_cross_doc=True)
    assert len(mqa["qa_items"]) >= 4
    assert mqa["telemetry"]["cross_doc_count"] >= 1
    cited_docs = {c["doc_id"] for item in mqa["qa_items"] for c in item["citations"]}
    assert {"doc_qc_2023", "doc_qc_2025"}.issubset(cited_docs)
    assert "## Bộ " in mqa["export_markdown"]


def test_qa_regressions_no_cloze_leak_no_heading_echo_and_clean_chat_summary():
    """Regression suite for P0/P1 findings from the 7-flow live Chrome QA audit."""
    engine = _make_mock_engine()

    # 1. Quiz must NEVER use Markdown '# ' heading lines as stems and NEVER leak the answer inside [Mục: ...]
    quiz = generate_grounded_quiz_or_exam(
        engine,
        doc_ids=["doc_qc_2023", "doc_qc_2025"],
        num_questions=6,
        mode="quiz",
        include_true_false=True,
        seed=7,
    )
    for q in quiz["questions"]:
        assert not q["question"].lstrip().startswith("#"), f"Heading leaked into quiz stem: {q['question']}"
        if q["type"] == "mcq":
            first_line = q["question"].splitlines()[0]
            if first_line.startswith("[Mục:"):
                ans_norm = q["correct_answer"].strip().lower()
                if len(ans_norm) >= 4:
                    assert ans_norm not in first_line.lower(), f"Answer leaked in [Mục: ...]: {q['question']} vs {q['correct_answer']}"

    # 2. Multi-doc summary bullets must NEVER repeat 'Section: Section' or contain raw '# ' markdown headings
    msum = synthesize_multidoc_summary(engine, doc_ids=["doc_qc_2023", "doc_qc_2025"])
    for ds in msum["per_doc_summaries"]:
        for b in ds["bullets"]:
            assert not b["text"].lstrip().startswith("#")
            assert b["text"].strip().lower() != b["section"].strip().lower()

    # 3. Chat summary must strip `[1]` backticks and attribute multi-doc '### N. Tài liệu:' sections accurately
    md_turn = {
        "role": "assistant",
        "content": (
            "### 1. Tài liệu: `Quy_che_2023.md`\n"
            "- **Khối lượng tín chỉ**: Chương trình cử nhân chuẩn yêu cầu tối thiểu 120 tín chỉ `[1]`.\n"
            "### 2. Tài liệu: `Quy_che_2025.md`\n"
            "- **Khối lượng tín chỉ**: Chương trình cử nhân cập nhật năm 2025 yêu cầu tối thiểu 135 tín chỉ `[2]`.\n"
        ),
        "citations": [
            {"doc_id": "doc_qc_2023", "doc_name": "Quy_che_2023.md", "section": "1. Khối lượng tín chỉ"},
            {"doc_id": "doc_qc_2025", "doc_name": "Quy_che_2025.md", "section": "1. Khối lượng tín chỉ"},
        ],
        "telemetry": {"refused": False},
    }
    cs = summarize_chat_session(
        [{"role": "user", "content": "tóm tắt cả 2 tài liệu"}, md_turn],
        engine=engine,
        active_doc_ids=["doc_qc_2023", "doc_qc_2025"],
        max_bullets=6,
    )
    for f in cs["core_facts"]:
        assert "`[" not in f["text"], f"Raw backtick citation left in summary: {f['text']}"
        if "135 tín chỉ" in f["text"]:
            assert "Quy_che_2025" in f["doc_name"], f"Wrong doc attribution for 2025 fact: {f}"


def test_natural_language_chat_summary_intent_and_no_recursion():
    from webapp.studio import detect_chat_summary_intent

    # Must match natural Vietnamese & English conversation-summary requests
    assert detect_chat_summary_intent("tóm gọn lại cuộc trò chuyện này giúp tôi", has_history=True) is True
    assert detect_chat_summary_intent("tóm tắt những gì nãy giờ mình hỏi đi", has_history=True) is True
    assert detect_chat_summary_intent("tóm gọn lại đi", has_history=True) is True
    assert detect_chat_summary_intent("summarize our conversation", has_history=False) is True

    # Must NOT hijack document summary or normal Q&A
    assert detect_chat_summary_intent("tóm tắt cả 2 tài liệu này", has_history=True) is False
    assert detect_chat_summary_intent("tóm tắt chương 2 của file PDF", has_history=True) is False
    assert detect_chat_summary_intent("Quy chế 2023 yêu cầu bao nhiêu tín chỉ?", has_history=True) is False

    # Repeated chat summary turns must be skipped (no recursive self-summarization)
    engine = _make_mock_engine()
    msgs = [
        {"role": "user", "content": "Quy chế 2023 yêu cầu bao nhiêu tín chỉ?"},
        {
            "role": "assistant",
            "content": "Chương trình cử nhân chuẩn yêu cầu tối thiểu 120 tín chỉ tích lũy trong 4 năm.",
            "citations": [{"doc_id": "doc_qc_2023", "doc_name": "Quy_che_2023.md", "section": "1. Khối lượng tín chỉ", "relevance_pct": 88}],
            "telemetry": {"refused": False},
        },
        {"role": "user", "content": "tóm gọn lại cuộc trò chuyện này"},
        {
            "role": "assistant",
            "content": "# Ghi chú Ôn tập từ Phiên Hỏi Đáp (Struct-HOPE Zero-LLM)\n- Tổng lượt hỏi: 1",
            "citations": [],
            "telemetry": {"refused": False, "studio_task": "chat_summary"},
        },
    ]
    cs = summarize_chat_session(msgs, engine=engine, active_doc_ids=["doc_qc_2023"], max_bullets=6)
    assert cs["turn_count"] == 1
    assert cs["answered_count"] == 1
    assert cs["citations"] and cs["citations"][0]["index"] == 1
    assert cs["citations"][0]["relevance_pct"] == 88
    assert "latency_sec" in cs["telemetry"] and cs["telemetry"]["engine"].startswith("Struct-HOPE")
