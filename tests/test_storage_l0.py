"""Unit tests for Level-0 Storage (SQLite Auth/History/Snapshots) and Local Vector Evidence Store."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.storage import SQLiteStorageL0
from webapp.vector_store import LocalVectorStore


def test_sqlite_auth_history_and_snapshots(tmp_path: Path):
    db = SQLiteStorageL0(tmp_path / "l0.sqlite3")

    user = db.register_user("nghiencuu", "secret123")
    assert user["username"] == "nghiencuu"
    assert db.authenticate("nghiencuu", "wrong") is None

    session = db.authenticate("nghiencuu", "secret123")
    assert session is not None and session["token"]
    resolved = db.get_user_by_token(session["token"])
    assert resolved is not None and resolved["id"] == user["id"]

    snap1 = db.create_snapshot("doc_1", "thesis.docx", mem_path="data/thesis.mem.pt", tokens_ingested=1024, user_id=user["id"])
    snap2 = db.create_snapshot("doc_1", "thesis.docx", mem_path="data/thesis_v2.mem.pt", tokens_ingested=2048, user_id=user["id"])
    assert snap1["version"] == 1 and snap2["version"] == 2
    assert len(db.list_snapshots(doc_id="doc_1")) == 2

    db.append_chat("user", "Struct-HOPE la gi?", conversation_id="c1", user_id=user["id"], snapshot_id=snap2["snapshot_id"])
    db.append_chat("assistant", "Kien truc bo nho da tan so.", conversation_id="c1", user_id=user["id"], citations=[{"index": 1}])
    hist = db.list_chat_history(user_id=user["id"], conversation_id="c1")
    assert len(hist) == 2 and hist[0]["role"] == "user" and hist[1]["citations"] == [{"index": 1}]

    assert db.logout(session["token"]) is True
    assert db.get_user_by_token(session["token"]) is None


def test_local_vector_evidence_store(tmp_path: Path):
    store = LocalVectorStore(tmp_path / "vec", dim=384)
    chunks = [
        {
            "chunk_id": "d1_0",
            "doc_id": "d1",
            "doc_name": "paper.md",
            "section": "Elastic Anchor",
            "text": "Elastic Anchor stabilizes Titans fast-weight norms across long contexts.",
        },
        {
            "chunk_id": "d2_0",
            "doc_id": "d2",
            "doc_name": "baocao.docx",
            "section": "Ket qua",
            "text": "Mo hinh Struct-HOPE dat dinh VRAM duoi 2800 MB tren GTX 1650 Ti.",
        },
    ]
    assert store.upsert_chunks(chunks) == 2
    assert store.count() == 2

    hits = store.search("VRAM GTX 1650 Ti Struct-HOPE", top_k=2)
    assert hits and hits[0]["chunk_id"] == "d2_0" and hits[0]["vector_score"] > 0.0

    filtered = store.search("VRAM GTX 1650 Ti", top_k=2, allowed_doc_ids={"d1"})
    assert all(h["doc_id"] == "d1" for h in filtered)

    store.delete_by_doc_id("d2")
    assert store.count() == 1


def test_sa_cms_observability_rq2_rq3_and_self_study(tmp_path: Path):
    from webapp.rag_engine import DocumentRAGEngine

    eng = DocumentRAGEngine(workspace_root=tmp_path)
    rec = eng.upload_document(
        "demo.md",
        (
            "# Struct-HOPE Overview\n\n"
            "Struct-HOPE integrates ST-CMS, Structure-Gated DGD, and Elastic Anchor.\n\n"
            "## VRAM Results\n\n"
            "Peak VRAM on GTX 1650 Ti is 2792.63 MB with 0 NaN rollbacks.\n"
        ).encode("utf-8"),
    )

    # RQ2: Gate activations sum to 100% and shift toward g3 for global summary queries
    res_global = eng.answer_question("Tóm tắt tổng quan toàn bài tài liệu này?", mode="hybrid_sa_cms")
    g_glob = res_global["gate_activations"]
    assert abs((g_glob["g1_paragraph_pct"] + g_glob["g2_section_pct"] + g_glob["g3_document_pct"]) - 100.0) <= 0.2

    res_local = eng.answer_question("Giá trị VRAM cụ thể bao nhiêu trên GTX 1650 Ti?", mode="hybrid_sa_cms")
    g_loc = res_local["gate_activations"]
    assert g_glob["g3_document_pct"] > g_loc["g3_document_pct"]

    # RQ3: Full Context vs Hybrid Refusal Guard
    res_fc = eng.answer_question("VRAM bao nhiêu?", mode="full_context")
    assert res_fc["telemetry"]["mode"] == "full_context"

    res_refuse = eng.answer_question("Công thức nấu phở bò Hà Nội gia truyền?", mode="hybrid_sa_cms")
    assert res_refuse["telemetry"].get("refused") is True and res_refuse["citations"] == []

    # Self-Study QA Log (Level 2 & Level 3)
    ss = eng.get_self_study_qa(rec.doc_id)
    assert ss is not None and ss["total_sections"] >= 2
    levels = {qa["level"] for sec in ss["sections"] for qa in sec["qa_pairs"]}
    assert "L2" in levels and "L3" in levels
