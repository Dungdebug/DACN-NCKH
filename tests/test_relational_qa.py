"""Offline integration tests for sentence-grounded joins, independent of model weights."""
import shutil

import pytest

from scripts.eval_grounded_v8 import _build_isolated_engine
from webapp.reasoning.fact_graph import FactGraphIndex
from webapp.reasoning.relational_qa import answer_relational


DOCUMENTS = [
    {"doc_id": "sites", "name": "sites.md", "text": (
        "# Danh mục\nNhà máy Bình Minh sử dụng động cơ Nova-12. "
        "Nhà máy Tây Hồ sử dụng động cơ Nova-1.")},
    {"doc_id": "spec", "name": "spec.md", "text": (
        "# Thông số\nĐộng cơ Nova-1 có công suất 75 kW. Động cơ Nova-12 có công suất 33 kW. "
        "Thời hạn bảo hành của Nova-1 là 36 tháng. Chu kỳ kiểm định của Nova-1 là 9 tháng.")},
    {"doc_id": "teams", "name": "teams.md", "text": (
        "# Lịch\nNhóm An Bình bảo trì nhà máy Tây Hồ. Đội Sơn Ca kiểm tra nhà máy Tây Hồ. "
        "Nhóm Cánh Én bảo trì nhà máy Bình Minh.")},
]
POWER = "Động cơ dùng tại nhà máy Tây Hồ có công suất bao nhiêu?"
TEAM = "Nhóm nào bảo trì nhà máy sử dụng Nova-1?"
TABLE = "Lập bảng gồm tên nhà máy, thiết bị, công suất và nhóm bảo trì cho từng nhà máy."


def build(docs):
    return FactGraphIndex.build_from_chunks([dict(d, chunk_id=d["doc_id"], doc_name=d["name"]) for d in docs])


def assert_sources(result):
    for s in result["evidence_chain"]:
        c = result["citations"][s["citation_index"]-1]
        assert {"parent_section_id", "start_position", "end_position", "embedding_id"} <= c.keys()
        assert c["text"][c["highlight_start"]:c["highlight_end"]] == s["text"]
        assert c["highlight_sentence_id"] == s["sentence_id"]
        if "highlight_span_start" in c:
            assert c["text"][c["highlight_span_start"]:c["highlight_span_end"]] == c["highlight_span_text"]


@pytest.fixture
def engine(monkeypatch):
    for flag in ("USE_V8_FACT_GRAPH", "USE_V8_ITERATIVE_2HOP", "USE_V7_EVIDENCE_FUSION",
                 "USE_V7_RELATION_EXECUTOR", "USE_RELATIONAL_QA"):
        monkeypatch.setenv(flag, "1")
    e, tmp = _build_isolated_engine(DOCUMENTS, embed_backend="hash")
    e.root = tmp
    try:
        yield e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_multi_source_binding_scope_and_replacement(engine, monkeypatch):
    def ask(q, ids=None, **kwargs):
        return engine.answer_question(q, active_doc_ids=ids, allow_online=False,
                                      use_hybrid_retrieval=True, **kwargs)

    a = ask(POWER)
    assert "75 kW" in a["lead_answer"] and "33 kW" not in a["answer"]
    assert [c["doc_id"] for c in a["citations"]] == ["sites", "spec"]
    assert_sources(a)
    follow = ask("Chu kỳ kiểm định của nó là bao lâu?", history=[
        {"role": "user", "content": POWER}, {"role": "assistant", "content": a["answer"]}])
    assert "9 tháng" in follow["lead_answer"] and "36 tháng" not in follow["answer"]

    b = ask(TEAM)
    assert "Nhóm An Bình" in b["lead_answer"] and "Sơn Ca" not in b["answer"]
    assert [c["doc_id"] for c in b["citations"]] == ["sites", "teams"]
    assert_sources(b)
    limited = ask(POWER, ["sites"])
    assert limited["telemetry"]["refused"] and "75 kW" not in limited["answer"]
    assert all(c["doc_id"] == "sites" for c in limited["citations"])
    assert not ask(POWER, [])["citations"]
    engine.documents["teams"].enabled = False
    assert ask(TEAM)["telemetry"]["refused"]
    engine.documents["teams"].enabled = True

    count = len(engine.chunks)
    new = DOCUMENTS[1]["text"].replace("75 kW", "86 kW").encode()
    engine.update_document_version("spec", "spec.md", new)
    assert len(engine.chunks) == count
    updated = ask(POWER)
    assert "86 kW" in updated["lead_answer"] and "75 kW" not in updated["answer"]
    assert updated["citations"][-1]["document_version"] == 2
    monkeypatch.setenv("USE_RELATIONAL_QA", "0")
    assert ask(POWER)["telemetry"]["retrieval_mode"] != "typed_relation_lookup"


def test_table_keeps_per_sentence_provenance(engine):
    result = engine.answer_question(TABLE, allow_online=False, use_hybrid_retrieval=True)
    rows = [s for s in result["answer"].splitlines() if s.startswith("| Nhà máy")]
    assert len(rows) == 2
    assert all(x in rows[0] for x in ("Bình Minh", "Nova-12", "33 kW", "Cánh Én"))
    assert all(x in rows[1] for x in ("Tây Hồ", "Nova-1 ", "75 kW", "An Bình"))
    assert len(result["citations"]) == 6
    assert_sources(result)
    partial = engine.answer_question(TABLE, active_doc_ids=["sites", "teams"], allow_online=False,
                                     use_hybrid_retrieval=True)
    assert "Chưa rõ" in partial["answer"] and "kW" not in partial["answer"]


def test_three_sources_by_actor(engine):
    q = "Động cơ tại nhà máy do Nhóm An Bình bảo trì có công suất bao nhiêu?"
    a = engine.answer_question(q, allow_online=False, use_hybrid_retrieval=True)
    assert "75 kW" in a["lead_answer"] and "33 kW" not in a["answer"]
    assert [c["doc_id"] for c in a["citations"]] == ["teams", "sites", "spec"]
    assert a["telemetry"]["v8_multihop"]["hops_executed"] == 2
    assert_sources(a)
    direct = answer_relational("Ai kiểm tra nhà máy Tây Hồ?", build(DOCUMENTS))
    assert "Đội Sơn Ca" in direct.answer and "Nhóm An Bình" not in direct.answer


def test_conflict_missing_and_reordering():
    other = dict(name="revision.md", doc_id="revision", text="Nova-1 có công suất 61 kW.")
    for docs in [DOCUMENTS + [other], [other] + DOCUMENTS[::-1]]:
        ans = answer_relational(POWER, build(docs))
        assert "75 kW" in ans.answer and "61 kW" in ans.answer
        assert "kW" not in ans.telemetry["lead_answer"]
        assert ans.telemetry["v7_reasoning"]["multiple_values"]
    for sentence in ("Nova-1 không có công suất 30 kW.", "Nova-1 có công suất 30 kWh.",
                     "Nova-12 có công suất 30 kW.", "Nova-1 và Nova-12 có công suất 30 kW."):
        g = build([DOCUMENTS[0], dict(other, text=sentence)])
        assert answer_relational(POWER, g).refused


def test_dataset_names_are_not_interchangeable():
    g = build([dict(name="scores.md", doc_id="scores", text=(
        "Mô hình Beam-4 đạt độ chính xác 72% trên tập Mây. "
        "Mô hình Beam-4 đạt độ chính xác 94% trên tập Nắng."))])
    query = "Beam-4 đạt độ chính xác bao nhiêu trên tập "
    answer = answer_relational(query + "Mây?", g)
    assert "72%" in answer.answer and "94%" not in answer.answer
    assert answer_relational(query + "Sương?", g).refused


def test_log_retention_is_not_a_recovery_or_backup_interval(monkeypatch):
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    g = build([dict(name="ops.md", doc_id="ops", text=(
        "Hệ thống Cobalt-2 lưu nhật ký tối thiểu 45 ngày. "
        "Cobalt-2 sao lưu nhật ký mỗi 8 giờ. "
        "Cobalt-23 giữ lại log trong 14 ngày."))])
    for question in ("Cobalt-2 giữ log ít nhất bao lâu?", "How long does Cobalt-2 retain logs?"):
        answer = answer_relational(question, g)
        assert "45 ngày" in answer.answer
        assert "8 giờ" not in answer.answer and "14 ngày" not in answer.answer
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    assert answer_relational(question, g) is None


def test_numbers_in_names_do_not_count_as_measurements():
    from webapp.reasoning.fact_graph import has_unit_measurement
    assert not has_unit_measurement("Đường số 3 sử dụng máy N-17 và cảm biến Q9.")
    assert has_unit_measurement("Máy N-17 đạt tốc độ 48 km/h.")


def test_english_passive_and_ambiguity():
    docs = [
        dict(name="map", doc_id="map", text="Kernel-8 is used at Lab River. Lab Forest uses Kernel-9."),
        dict(name="mem", doc_id="mem", text="Kernel-8 needs 32 GB of memory. Kernel-9 needs 64 GB of memory."),
        dict(name="team", doc_id="team", text="Lab River is managed by Team Green."),
    ]
    g = build(docs)
    q = "How much memory does the system used at Lab River need?"
    answer = answer_relational(q, g)
    assert "32 GB" in answer.answer and "64 GB" not in answer.answer
    assert "Team Green" in answer_relational("Which team manages the lab that uses Kernel-8?", g).answer
    docs[0]["text"] += " Lab River uses Kernel-9."
    a = answer_relational(q, build(docs))
    assert "Kernel-8" in a.answer and "Kernel-9" in a.answer and "GB" not in a.answer


@pytest.mark.parametrize("q", [
    "So sánh công suất Nova-1 và Nova-12.", "Nova-1 có công suất 75 kW không?",
    "Công suất và độ ồn Nova-1 là bao nhiêu?", "Nova-1 có công suất tối đa bao nhiêu?",
    "Giá bán của Nova-1 là bao nhiêu?", "Which lab has the highest memory usage?",
])
def test_unsupported_plans_defer_to_main_pipeline(q):
    assert answer_relational(q, build(DOCUMENTS)) is None
