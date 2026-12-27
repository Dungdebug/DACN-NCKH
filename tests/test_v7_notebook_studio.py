"""
Unit & Integration Tests for Struct-HOPE NotebookLM v7.0 Studio & Isolation:
  - Multi-Notebook SQLite CRUD & strict isolation (Notebook A vs Notebook B)
  - Pinned Studio Notes persistence per notebook (isolated from RAG index)
  - Source Highlight Viewer exact Unicode + UTF-16 offsets (Vietnamese diacritics) & version mismatch warning
  - Auto Notebook Briefing & Dynamic Verified Starter Questions (empty [] NEVER widens!)
  - Offline Audio Overview Script grounded dialogue & honest TTS provenance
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
from webapp.storage import SQLiteStorageL0
from webapp.studio import (
    build_conversational_mindmap,
    build_multidoc_mindmap,
    build_notebook_briefing,
    build_offline_audio_script,
    build_source_context,
    detect_mindmap_intent,
)


DOC_A = """# Quy chế Đào tạo 2024

## 1. Khối lượng tín chỉ
Chương trình kỹ sư khóa 2024 yêu cầu hoàn thành tối thiểu 150 tín chỉ trong thời gian chuẩn 5 năm.
Sinh viên đăng ký tối thiểu 12 tín chỉ và tối đa 22 tín chỉ mỗi học kỳ chính.

## 2. Học bổng khuyến khích
Học bổng loại Giỏi yêu cầu điểm trung bình từ 3.20 trở lên và điểm rèn luyện đạt tối thiểu 80 điểm.
"""

DOC_B = """# Báo cáo Hệ thống Mạng TCP 2025

## 1. Giao thức truyền tin
Ứng dụng sử dụng mô hình Client-Server kết hợp Java TCP Socket để truyền tin nhắn và tệp tin 20 GB.
Kiểm tra toàn vẹn dữ liệu bằng mã băm SHA-256 ở cả phía gửi và phía nhận.
"""


def _make_engine():
    cms = MultiTimescaleMemory()
    docs = {}
    all_chunks = []
    for doc_id, name, ver, text in [
        ("nb_doc_a", "Quy_che_2024.md", 2, DOC_A),
        ("nb_doc_b", "Mang_TCP_2025.md", 1, DOC_B),
    ]:
        chunks = DocumentRAGEngine._chunk_markdown(text=text, doc_id=doc_id, doc_name=name)
        all_chunks.extend(chunks)
        docs[doc_id] = SimpleNamespace(
            doc_id=doc_id,
            name=name,
            version=ver,
            num_chunks=len(chunks),
            enabled=True,
            category="uploaded",
        )
        cms.index_document(doc_id=doc_id, doc_name=name, chunks=chunks)
    return SimpleNamespace(documents=docs, chunks=all_chunks, cms_memory=cms)


def test_multi_notebook_isolation_and_pinned_notes(tmp_path):
    db = SQLiteStorageL0(tmp_path / "test_v7.db")
    nbs0 = db.list_notebooks()
    assert len(nbs0) == 1 and nbs0[0]["is_default"] is True

    nb_a = db.create_notebook("Môn Quy chế", doc_ids=["nb_doc_a"])
    nb_b = db.create_notebook("Môn Mạng TCP", doc_ids=["nb_doc_b"])
    assert nb_a["doc_ids"] == ["nb_doc_a"]
    assert nb_b["doc_ids"] == ["nb_doc_b"]

    note_a = db.create_studio_note(
        nb_a["notebook_id"],
        title="Mức tín chỉ 2024",
        content="Tối thiểu 150 tín chỉ trong 5 năm.",
        note_type="answer_note",
    )
    assert note_a["notebook_id"] == nb_a["notebook_id"]
    # Notebook B MUST NOT see Notebook A's pinned notes!
    assert len(db.list_studio_notes(nb_a["notebook_id"])) == 1
    assert len(db.list_studio_notes(nb_b["notebook_id"])) == 0

    # Default notebook cannot be deleted; custom notebook can be deleted cleanly
    assert db.delete_notebook("default") is False
    assert db.delete_notebook(nb_b["notebook_id"]) is True
    assert db.get_notebook(nb_b["notebook_id"]) is None


def test_source_highlight_viewer_exact_unicode_and_version_warning():
    eng = _make_engine()
    target_ch = next(c for c in eng.chunks if c.doc_id == "nb_doc_a" and "150 tín chỉ" in c.text)
    ctx = build_source_context(
        eng,
        doc_id="nb_doc_a",
        chunk_id=target_ch.chunk_id,
        span_text="150 tín chỉ",
        requested_version=1,  # Current version is 2 -> MUST trigger version_mismatch!
    )
    assert ctx["version_mismatch"] is True
    assert "v1" in ctx["version_warning"] and "v2" in ctx["version_warning"]
    hl = ctx["highlight"]
    full = ctx["context_text"]
    assert full[hl["sentence_start"] : hl["sentence_end"]] == hl["sentence_text"]
    assert "150 tín chỉ" in hl["sentence_text"]
    assert full[hl["span_start"] : hl["span_end"]] == "150 tín chỉ"
    # Verify UTF-16 offsets match JS string slicing accurately even with Vietnamese diacritics
    full_u16 = full.encode("utf-16-le")
    sliced_span = full_u16[hl["span_start_utf16"] * 2 : hl["span_end_utf16"] * 2].decode("utf-16-le")
    assert sliced_span == "150 tín chỉ"


def test_auto_briefing_empty_scope_and_offline_audio_script():
    eng = _make_engine()

    # Empty scope `doc_ids=[]` MUST stay empty (NEVER widen to all enabled docs!)
    empty_b = build_notebook_briefing(eng, notebook_id="nb_empty", doc_ids=[])
    assert empty_b["doc_count"] == 0
    assert empty_b["overview_bullets"] == []
    assert empty_b["starter_questions"] == []

    # Scoped briefing on nb_doc_a + nb_doc_b produces grounded bullets & verified answerable starter questions
    br = build_notebook_briefing(eng, notebook_id="nb_both", notebook_title="Ôn tập chung", doc_ids=["nb_doc_a", "nb_doc_b"])
    assert br["doc_count"] == 2
    assert len(br["overview_bullets"]) >= 2
    assert len(br["starter_questions"]) >= 2
    assert all(q["verified_answerable"] for q in br["starter_questions"])

    # Offline Audio Overview script must be grounded and explicitly state local OS TTS provenance
    audio = build_offline_audio_script(eng, notebook_id="nb_both", notebook_title="Ôn tập chung", doc_ids=["nb_doc_a", "nb_doc_b"])
    assert audio["doc_count"] == 2
    assert len(audio["turns"]) >= 4
    assert "localService === true" in audio["provenance"]["speech_playback"]
    assert "Người dẫn A" in audio["export_markdown"] and "Người dẫn B" in audio["export_markdown"]


def test_conversational_and_multidoc_mindmap_drawing():
    # 1. Intent precision: positive draw requests vs negative factual questions
    assert detect_mindmap_intent("vẽ sơ đồ tư duy bài này") is True
    assert detect_mindmap_intent("vẽ giúp mình mindmap về mạng TCP") is True
    assert detect_mindmap_intent("tạo sơ đồ tư duy tổng hợp cả 2 tài liệu") is True
    assert detect_mindmap_intent("draw a mind map of these sources") is True
    assert detect_mindmap_intent("Sơ đồ kiến trúc trong Hình 2 mô tả gì?") is False
    assert detect_mindmap_intent("Học bổng loại Giỏi yêu cầu bao nhiêu điểm?") is False

    eng = _make_engine()

    # 2. Multi-doc conversational drawing across 2 active sources
    res_multi = build_conversational_mindmap(eng, "vẽ sơ đồ tư duy tổng hợp cả 2 tài liệu", ["nb_doc_a", "nb_doc_b"])
    assert res_multi["telemetry"]["refused"] is False
    assert res_multi["telemetry"]["studio_task"] == "mindmap"
    mm = res_multi["mindmap"]
    assert mm is not None and mm["doc_id"] == "__multi__"
    assert set(mm["doc_ids"]) == {"nb_doc_a", "nb_doc_b"}
    assert len(mm["nodes"]) >= 5
    assert len(res_multi["citations"]) >= 1
    assert "flowchart LR" in mm["mermaid"]

    # 3. Topic-focused drawing highlights matching nodes without hallucinating outside docs
    res_topic = build_conversational_mindmap(eng, "vẽ sơ đồ tư duy về học bổng", ["nb_doc_a", "nb_doc_b"])
    assert res_topic["mindmap"]["focus_topic"]
    assert any(n.get("highlighted") for n in res_topic["mindmap"]["nodes"])

    # 4. Empty scope refuses cleanly
    res_empty = build_conversational_mindmap(eng, "vẽ sơ đồ tư duy", [])
    assert res_empty["telemetry"]["refused"] is True
    assert res_empty["mindmap"] is None

    # 5. Direct multi-doc builder works cleanly for Studio dropdown
    mm2 = build_multidoc_mindmap(eng, ["nb_doc_a", "nb_doc_b"], max_depth=3)
    assert mm2["telemetry"]["doc_count"] == 2
    assert any(n["doc_id"] == "nb_doc_a" for n in mm2["nodes"])
    assert any(n["doc_id"] == "nb_doc_b" for n in mm2["nodes"])
