from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import torch

from src.struct_hope.docx_inference import DocumentMemoryBank, StructHopeDocEngine, split_stream_into_section_blocks
from src.struct_hope.models import HopeConfig, StructHOPE
from src.struct_hope.tokenizer_bpe import StructBPETokenizer
from webapp.server import ChatRequest, app

WORKSPACE = Path(__file__).resolve().parent.parent
TOK_PATH = WORKSPACE / "data" / "struct_hope_bin" / "bpe_8k_struct.json"


def test_struct_bridge_2hop_rrf_and_real_h1_title(tmp_path: Path):
    tok = StructBPETokenizer.load(TOK_PATH)
    # 1. Short <=512 token stream must extract real [H1] title, NOT generic "Full Document"
    blocks = split_stream_into_section_blocks("[DOC]\n[H1] Orion Satellite\n[PARA] Short text.\n[/DOC]", tok, max_block_tokens=512)
    assert len(blocks) == 1
    assert blocks[0]["section_title"] == "Orion Satellite"

    # 2. Multi-hop 2-Hop Bridge-Entity routing: Query names "Project Helios" -> Doc A mentions bridge entity "CryoCore-9" -> Doc B defines "CryoCore-9"
    cfg = HopeConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, d_mem=32, d_ff_cms=64, max_seq_len=256, dropout=0.0)
    torch.manual_seed(9)
    model = StructHOPE(cfg).eval()
    eng = StructHopeDocEngine(model=model, tokenizer=tok, device=torch.device("cpu"), chunk_size=256)
    bank = DocumentMemoryBank(tmp_path / "rrf_bank", eng)

    docs = [
        ("doc_a.md", "# Project Helios\n\nProject Helios relies exclusively on the CryoCore-9 propulsion module for orbital transfer.\n"),
        ("doc_b.md", "# CryoCore-9 Specification\n\nThe CryoCore-9 module operates at liquid helium temperature of 4.2 Kelvin.\n"),
        ("doc_c.md", "# Cafeteria Menu\n\nMonday serves vegetable soup and grilled chicken sandwiches.\n"),
        ("doc_d.md", "# Parking Rules\n\nEmployee vehicles require a blue barcode pass at gate 3.\n"),
    ]
    paths = []
    for fn, body in docs:
        p = tmp_path / fn
        p.write_text(body, encoding="utf-8")
        paths.append(p)
    bank.add_documents_batch(paths, consolidation_passes=1, max_block_tokens=512, overlap_tokens=64)

    routed, _ = bank.route_with_timing("What temperature does the propulsion module of Project Helios operate at?", top_k=2, router_mode="struct_bridge_rrf")
    top2_files = [r["source_file_name"] for r in routed[:2]]
    assert top2_files[0] == "doc_a.md"
    assert "doc_b.md" in top2_files, f"Expected 2-hop bridge to pull doc_b.md into top-2, got {top2_files}"


def test_cross_doc_conflict_auditor_oscilloscope_arena_and_airgap():
    # Air-gap privacy default per NĐ 13/2023/NĐ-CP
    assert ChatRequest(query="test").allow_online is False

    client = TestClient(app)
    doc_a = (
        "# Điều khoản phạt chậm thanh toán\n\n"
        "Mức phạt chậm thanh toán quy định là 5% giá trị hợp đồng và thời hạn bảo hành là 12 tháng.\n\n"
        "# Bảo mật dữ liệu khách hàng\n\n"
        "Hệ thống bắt buộc mã hóa toàn bộ hồ sơ dữ liệu khách hàng.\n"
    ).encode("utf-8")
    doc_b = (
        "# Phụ lục điều chỉnh thanh toán\n\n"
        "Mức phạt chậm thanh toán quy định là 12% giá trị hợp đồng và thời hạn bảo hành là 24 tháng.\n\n"
        "# Bảo mật dữ liệu khách hàng\n\n"
        "Hệ thống miễn mã hóa đối với hồ sơ dữ liệu khách hàng lưu tạm.\n"
    ).encode("utf-8")

    up_a = client.post("/api/documents/upload", files={"file": ("hop_dong_chinh.md", doc_a, "text/markdown")})
    up_b = client.post("/api/documents/upload", files={"file": ("phu_luc_01.md", doc_b, "text/markdown")})
    assert up_a.status_code == 200 and up_b.status_code == 200
    id_a = up_a.json()["document"]["doc_id"]
    id_b = up_b.json()["document"]["doc_id"]

    try:
        # 1. Cross-Doc Conflict Auditor API + Chat intent
        r_cf = client.get("/api/documents/conflicts")
        assert r_cf.status_code == 200
        cf_data = r_cf.json()
        assert cf_data["conflicts_count"] >= 2
        kinds = {c["kind"] for c in cf_data["conflicts"]}
        assert "numeric_mismatch" in kinds
        assert "policy_polarity_conflict" in kinds
        assert cf_data["audit_ms"] < 500.0

        r_chat_cf = client.post("/api/chat", json={
            "query": "Kiểm toán xem có mâu thuẫn nào giữa các tài liệu không?",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [id_a, id_b],
            "conversation_id": "test_comp_cf",
        })
        assert r_chat_cf.status_code == 200
        assert "Cross-Doc Conflict Auditor" in r_chat_cf.json()["answer"]

        # 2. Live Nested-Memory Oscilloscope XAI
        r_osc = client.get(f"/api/documents/{id_a}/oscilloscope?max_blocks=6&compare_baseline=true")
        assert r_osc.status_code == 200
        osc = r_osc.json()
        if (WORKSPACE / "checkpoints" / "struct_hope_sft" / "best.pt").exists():
            assert osc["available"] is True
            assert len(osc["blocks"]) >= 1
            b0 = osc["blocks"][0]
            assert b0["lss"] >= 0.0 and b0["m_slow_norm"] > 0.0

        # 3. Live 3-Way Judge Arena (100% Air-Gapped)
        r_ar = client.post("/api/chat/arena", json={
            "query": "Mức phạt chậm thanh toán là bao nhiêu?",
            "active_doc_ids": [id_a, id_b],
        })
        assert r_ar.status_code == 200
        ar = r_ar.json()
        assert ar["air_gapped"] is True
        assert "flat_rag" in ar and "baseline_hope" in ar and "struct_hope_sacms" in ar
        assert ar["audit_extras"]["conflicts_count"] >= 1

        # 4. Edge Pareto in /api/benchmark/compare
        r_bc = client.get("/api/benchmark/compare")
        assert r_bc.status_code == 200
        assert "edge_pareto" in r_bc.json()
        assert len(r_bc.json()["edge_pareto"]["models"]) == 3
    finally:
        client.delete(f"/api/documents/{id_a}")
        client.delete(f"/api/documents/{id_b}")
        client.delete("/api/history?conversation_id=test_comp_cf")
