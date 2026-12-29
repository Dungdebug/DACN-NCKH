from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import torch

from src.struct_hope.models import HopeConfig, StructHOPE
from webapp.neural_bridge import StructHopeNeuralBridge
from webapp.server import app, storage_l0

WORKSPACE = Path(__file__).resolve().parent.parent


def test_struct_hope_return_telemetry_bit_identical_and_real_tensors():
    cfg = HopeConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_mem=32,
        d_ff_cms=64,
        max_seq_len=64,
        dropout=0.0,
        doc_token_id=4,
        h1_token_id=5,
        h2_token_id=6,
    )
    torch.manual_seed(42)
    model = StructHOPE(cfg).eval()
    ids = torch.tensor([[4, 5, 6, 10, 11, 12, 13, 14]], dtype=torch.long)

    with torch.no_grad():
        logits_base, _, states_base = model(ids, eta_scale=1.0, return_telemetry=False)
        logits_tel, _, states_tel, tel = model(ids, eta_scale=1.0, return_telemetry=True)

    assert torch.equal(logits_base, logits_tel)
    assert torch.equal(states_base[0]["M_fast"], states_tel[0]["M_fast"])
    assert abs(sum(tel["cms_energy_share"]) - 1.0) < 0.02
    assert tel["lss_mean"] >= 0.0
    assert tel["m_fast_norm"] > 0.0 and tel["m_slow_norm"] > 0.0
    assert tel["trig_mid_layers"] == 2 and tel["trig_low_layers"] == 2


def test_real_struct_hope_neural_bridge_checkpoint_if_present():
    bridge = StructHopeNeuralBridge(WORKSPACE)
    info = bridge.info()
    if not info["available"]:
        # Graceful fallback when `.pt` checkpoints are absent on a clean clone
        assert bridge.analyze_query_and_context("test", []) is None
        return

    assert info["params"] == 15_163_494
    t0 = time.perf_counter()
    tel = bridge.analyze_query_and_context(
        "So sánh doanh thu quý 3",
        [{"doc_name": "bao_cao.docx", "section": "Tài chính", "text": "Doanh thu quý 3 đạt 148.5 tỷ đồng.", "relevance_pct": 95}],
        mode="hybrid_sa_cms",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert tel is not None
    assert tel["source"] == "struct_hope_sft_tensors"
    assert abs((tel["g1"] + tel["g2"] + tel["g3"]) - 1.0) < 0.02
    assert tel["m_fast_norm"] > 0.0 and tel["m_slow_norm"] > 0.0
    assert elapsed_ms < 2000.0

    nlls = bridge.score_passages_surprisal(["Doanh thu quý 3 đạt 148.5 tỷ đồng.", "Cầu Vàng dài 150 mét."])
    assert len(nlls) == 2 and all(v > 0.0 for v in nlls)


def test_multitier_version_delta_comparison_matrix_and_pure_sacms():
    client = TestClient(app)

    # 1. Upload v1 of a Vietnamese regulation/contract
    v1_text = (
        "# Điều khoản thanh toán\n\n"
        "Mức phạt chậm thanh toán quy định là 5% giá trị hợp đồng và thời hạn bảo hành là 12 tháng.\n\n"
        "# Phạm vi áp dụng\n\n"
        "Áp dụng cho toàn bộ nhà cung cấp phần mềm nội bộ.\n"
    ).encode("utf-8")
    v2_text = (
        "# Điều khoản thanh toán\n\n"
        "Mức phạt chậm thanh toán tăng lên 12% giá trị hợp đồng và thời hạn bảo hành mở rộng thành 24 tháng.\n\n"
        "# Phạm vi áp dụng\n\n"
        "Áp dụng cho toàn bộ nhà cung cấp phần mềm nội bộ.\n\n"
        "# Điều khoản bảo mật dữ liệu\n\n"
        "Mọi dữ liệu khách hàng bắt buộc mã hóa chuẩn AES-256.\n"
    ).encode("utf-8")

    up1 = client.post("/api/documents/upload", files={"file": ("hop_dong_test.md", v1_text, "text/markdown")})
    assert up1.status_code == 200
    doc1_id = up1.json()["document"]["doc_id"]

    # Second document for Cross-Doc Comparison Matrix
    doc2_text = (
        "# Báo cáo doanh thu Chi nhánh B\n\n"
        "Doanh thu quý 3 chi nhánh B đạt 210 tỷ đồng, tăng trưởng 24% so với quý trước.\n"
    ).encode("utf-8")
    doc3_text = (
        "# Báo cáo doanh thu Chi nhánh A\n\n"
        "Doanh thu quý 3 chi nhánh A đạt 145 tỷ đồng, tăng trưởng 15% so với quý trước.\n"
    ).encode("utf-8")
    up2 = client.post("/api/documents/upload", files={"file": ("chi_nhanh_b.md", doc2_text, "text/markdown")})
    up3 = client.post("/api/documents/upload", files={"file": ("chi_nhanh_a.md", doc3_text, "text/markdown")})
    doc2_id = up2.json()["document"]["doc_id"]
    doc3_id = up3.json()["document"]["doc_id"]

    try:
        # 2. Update v1 -> v2 and verify Level-3 Version-Delta Memory
        upd = client.post(
            f"/api/documents/{doc1_id}/update-version",
            files={"file": ("hop_dong_test.md", v2_text, "text/markdown")},
        )
        assert upd.status_code == 200
        delta_meta = upd.json().get("version_delta")
        assert delta_meta is not None and delta_meta["has_changes"] is True
        assert any("bảo mật" in s.lower() for s in delta_meta["added_sections"])

        r_delta = client.post("/api/chat", json={
            "query": "Bản v2 khác v1 ở đâu, có thay đổi gì?",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc1_id],
            "allow_online": False,
            "conversation_id": "test_nt_delta",
        })
        assert r_delta.status_code == 200
        ans_delta = r_delta.json()["answer"]
        assert "Version-Delta Memory" in ans_delta
        assert "12%" in ans_delta and "24" in ans_delta

        # 3. Cross-Doc Comparison Matrix across doc2 & doc3
        r_cmp = client.post("/api/chat", json={
            "query": "So sánh doanh thu quý 3 giữa chi nhánh A và chi nhánh B",
            "mode": "hybrid_sa_cms",
            "active_doc_ids": [doc2_id, doc3_id],
            "allow_online": False,
            "conversation_id": "test_nt_cmp",
        })
        assert r_cmp.status_code == 200
        j_cmp = r_cmp.json()
        assert "Ma trận đối chiếu đa tài liệu" in j_cmp["answer"]
        assert "| Tài liệu |" in j_cmp["answer"]
        assert "210" in j_cmp["answer"] and "145" in j_cmp["answer"]
        # Verify real Struct-HOPE gate source when checkpoint exists on machine
        gates = j_cmp["gate_activations"]
        if (WORKSPACE / "checkpoints" / "struct_hope_sft" / "best.pt").exists():
            assert gates["source"] == "struct_hope_sft_tensors"
            assert gates["m_slow_norm"] > 0.0

        # 4. Pure SA-CMS Memory (L2 Fact-Cards + L3, ZERO M0 RAG)
        r_pure = client.post("/api/chat", json={
            "query": "Mức phạt chậm thanh toán và thời hạn bảo hành là bao nhiêu?",
            "mode": "pure_sa_cms",
            "active_doc_ids": [doc1_id],
            "allow_online": False,
            "conversation_id": "test_nt_pure",
        })
        assert r_pure.status_code == 200
        j_pure = r_pure.json()
        assert j_pure["citations"] == []
        assert "12%" in j_pure["answer"]

        # 5. Health & Benchmark endpoints expose neural_bridge + multidoc_longctx
        h = client.get("/api/health").json()
        assert "neural_bridge" in h and "memory_stats" in h
        assert h["memory_stats"]["level2_fact_cards"] >= 1
        b = client.get("/api/benchmark/compare").json()
        assert "multidoc_longctx" in b

        # 6. Episodic EMA recorded in SQLite (scoped by notebook + active_doc_ids)
        from webapp.server import _resolve_notebook_allowed_docs
        from webapp.studio import scoped_memory_conv_id

        _nb_c, _eff_ids = _resolve_notebook_allowed_docs(None, [doc2_id, doc3_id], None)
        scoped_cid = scoped_memory_conv_id(f"{_nb_c['notebook_id']}::test_nt_cmp", _eff_ids)
        boosts = storage_l0.get_episodic_boosts(user_id=None, conversation_id=scoped_cid)
        assert len(boosts) >= 1
    finally:
        for did in (doc1_id, doc2_id, doc3_id):
            client.delete(f"/api/documents/{did}")
        for cid in ("test_nt_delta", "test_nt_cmp", "test_nt_pure"):
            client.delete(f"/api/history?conversation_id={cid}")
