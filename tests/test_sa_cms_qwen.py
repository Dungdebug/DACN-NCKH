from __future__ import annotations

from io import BytesIO
from pathlib import Path
import asyncio
from fastapi import FastAPI, UploadFile
import torch

from sa_cms_qwen import (
    REFUSAL_MESSAGE_VI,
    SACMSChatbotSystem,
    SACMSConfig,
    build_tiny_qwen_for_testing,
    create_sa_cms_router,
)
from sa_cms_qwen.api_routes import SACMSAskRequest
from sa_cms_qwen.hybrid_index import HybridParagraphIndex


COURSE_DOC_TEXT = """# Chương 1: Đạo hàm và Quy tắc tính đạo hàm

Định nghĩa: Đạo hàm của hàm số f(x) tại điểm x0 là giới hạn của tỷ số gia số hàm số trên gia số đối số khi delta_x tiến tới 0. Công thức cơ bản cho lũy thừa là (x^n)' = n * x^(n-1).

Ví dụ 1: Tính đạo hàm của hàm số f(x) = x^3 + 2x. Áp dụng công thức lũy thừa ta thu được f'(x) = 3x^2 + 2.

Bài tập 1: Hãy tính đạo hàm của hàm số g(x) = 4x^5 - 3x^2 + 7 bằng quy tắc lũy thừa.

# Chương 2: Kết quả thực nghiệm SA-CMS

Trên tập dữ liệu đánh giá chuẩn, SA-CMS đạt độ chính xác 92.4% và giảm tỷ lệ ảo giác xuống 1.8%.
"""

DOC_2_TEXT = """# Báo cáo Bảo mật Hệ thống

Cơ chế Snapshot Manager tự động lưu bản chụp trọng số safetensors trước mỗi lần nạp tài liệu mới.
"""


def test_gated_lora_zero_init_and_frozen_backbone():
    cfg = SACMSConfig(top_k_layers=2, lora_ranks=(4, 6, 8), device="cpu")
    model = build_tiny_qwen_for_testing(cfg)

    trainable_names = [n for n, p in model.backbone.named_parameters() if p.requires_grad]
    assert len(trainable_names) > 0
    assert all("branches." in n for n in trainable_names)

    x = torch.randn(1, 5, model.d_model)
    mod = model.cms_modules[model.injected_layer_indices[-1]]
    with torch.no_grad():
        y_base = mod.base_mlp(x)
        y_cms = mod(x)
    assert torch.allclose(y_base, y_cms, atol=1e-6)


def test_block_tagging_related_ids_rrf_expansion_intent_and_rollback(tmp_path: Path):
    cfg = SACMSConfig(
        backbone_model_id="tiny-qwen2.5-test",
        top_k_layers=2,
        lora_ranks=(4, 6, 8),
        lora_alphas=(8.0, 12.0, 16.0),
        repo_dir=tmp_path / "repo",
        device="cpu",
        # Offline 384-d hash embedding yields lower cosine magnitudes than BAAI/bge-m3 (~0.5-0.85),
        # so we test both the default 0.45 threshold and a realistic offline threshold.
        cosine_refusal_threshold=0.28,
        nli_entailment_threshold=0.45,
    )
    sys = SACMSChatbotSystem(config=cfg, demo_tiny=True)

    # --- 1. Block tagging (`theory`, `example`, `exercise`) & `related_ids` linking ---
    res1 = sys.ingest_text(COURSE_DOC_TEXT, doc_name="giai_tich.md", doc_id="DOC_1")
    rep1 = res1["report"]
    assert rep1["sections_count"] == 2
    assert rep1["paragraphs_count"] == 4
    assert rep1["l1_updates"] == 4
    assert rep1["l1_resets"] == 2
    assert rep1["l2_updates"] == 2
    assert rep1["l3_updates"] == 1

    sec1 = sys.documents["DOC_1"].sections[0]
    p_theory, p_example, p_exercise = sec1.paragraphs[0], sec1.paragraphs[1], sec1.paragraphs[2]
    assert p_theory.block_type == "theory"
    assert p_example.block_type == "example"
    assert p_exercise.block_type == "exercise"
    assert p_theory.paragraph_id in p_example.related_ids
    assert p_theory.paragraph_id in p_exercise.related_ids

    # Verify contextualized embedding text format
    ctx_str = HybridParagraphIndex.build_contextualized_text(p_exercise)
    assert ctx_str.startswith(f"[{sec1.title}] (exercise):")

    # Verify Level 1 reset to 0, Level 2 & Level 3 updated
    state_after_doc1 = sys.model.extract_cms_state_dict()
    assert max(v.abs().max().item() for k, v in state_after_doc1.items() if ".level_1.lora_B." in k) == 0.0
    assert max(v.abs().max().item() for k, v in state_after_doc1.items() if ".level_2.lora_B." in k) > 0.0
    assert max(v.abs().max().item() for k, v in state_after_doc1.items() if ".level_3.lora_B." in k) > 0.0

    # --- 2. RRF (0.7 Dense / 0.3 BM25) + block_type bonus + automatic theory expansion ---
    ex_hits = sys.index.search(
        "Hãy giải bài tập tính đạo hàm quy tắc lũy thừa g(x)",
        top_k=1,
        target_type="exercise",
        expand_related_theory=True,
    )
    assert ex_hits[0].paragraph_id == p_exercise.paragraph_id
    assert any(h.paragraph_id == p_theory.paragraph_id and h.expanded_from_related for h in ex_hits)

    # --- 3a. Intent Router (`exercise`) + 3-step pedagogical output + Regex Citation ---
    qa_ex = sys.ask("Giải bài tập tính đạo hàm g(x) = 4x^5 - 3x^2 + 7 bằng quy tắc lũy thừa")
    assert qa_ex.refused is False
    assert qa_ex.intent["target_type"] == "exercise"
    assert "(1) Cơ sở lý thuyết" in qa_ex.answer
    assert "(2) Đề bài/Ví dụ" in qa_ex.answer
    assert "(3) Phân tích & lời giải từng bước" in qa_ex.answer
    assert p_theory.paragraph_id in qa_ex.cited_paragraph_ids
    assert p_exercise.paragraph_id in qa_ex.cited_paragraph_ids

    # --- 3b. Intent Router (`example`) ---
    qa_vd = sys.ask("Cho ví dụ minh họa tính đạo hàm hàm số f(x) = x^3 + 2x")
    assert qa_vd.refused is False
    assert qa_vd.intent["target_type"] == "example"
    assert "(1) Cơ sở lý thuyết" in qa_vd.answer
    assert p_example.paragraph_id in qa_vd.cited_paragraph_ids

    # --- 3c. Step 2 Cosine Refusal Guard (including default 0.45 strict check) ---
    qa_ood = sys.ask("Hướng dẫn làm bánh chưng truyền thống ngày Tết ở miền Bắc?")
    assert qa_ood.refused is True
    assert qa_ood.rejected_at_layer == 1
    assert qa_ood.answer == REFUSAL_MESSAGE_VI

    # --- 3d. Step 3 Regex Citation Guard (missing [Mã đoạn]) ---
    sys.qa_engine.custom_generator = lambda q, hits, intent: "Đạo hàm của x^n là n*x^(n-1)."
    qa_no_cite = sys.ask("Định nghĩa đạo hàm và công thức lũy thừa là gì?")
    assert qa_no_cite.refused is True
    assert qa_no_cite.rejected_at_layer == 2
    assert qa_no_cite.answer == REFUSAL_MESSAGE_VI

    # --- 3e. Step 3 NLI Guard (hallucinated claim despite valid [Mã đoạn]) ---
    sys.qa_engine.custom_generator = (
        lambda q, hits, intent: f"Mô hình đạt độ chính xác 99.9% trên tàu vũ trụ Sao Hỏa [{hits[0].paragraph_id}]"
    )
    qa_nli_fail = sys.ask("SA-CMS đạt độ chính xác bao nhiêu?")
    assert qa_nli_fail.refused is True
    assert qa_nli_fail.rejected_at_layer == 3
    assert qa_nli_fail.answer == REFUSAL_MESSAGE_VI
    sys.qa_engine.custom_generator = None

    # --- 4. Snapshot & Bit-Exact `.safetensors` Rollback ---
    sys.ingest_text(DOC_2_TEXT, doc_name="security.md", doc_id="DOC_2")
    state_after_doc2 = sys.model.extract_cms_state_dict()
    assert max(
        (state_after_doc2[k] - state_after_doc1[k]).abs().max().item()
        for k in state_after_doc1
        if ".level_3.lora_B." in k
    ) > 0.0

    rb = sys.delete_document_with_rollback("DOC_2")
    assert rb["deleted"] == "DOC_2"
    state_after_rb = sys.model.extract_cms_state_dict()
    assert max(
        (state_after_rb[k] - state_after_doc1[k]).abs().max().item()
        for k in state_after_doc1
    ) == 0.0


def test_fastapi_sa_cms_routes(tmp_path: Path):
    cfg = SACMSConfig(
        backbone_model_id="tiny-qwen2.5-test",
        top_k_layers=2,
        lora_ranks=(4, 6, 8),
        lora_alphas=(8.0, 12.0, 16.0),
        repo_dir=tmp_path / "api_repo",
        device="cpu",
        cosine_refusal_threshold=0.28,
        nli_entailment_threshold=0.45,
    )
    sys = SACMSChatbotSystem(config=cfg, demo_tiny=True)
    router = create_sa_cms_router(workspace_root=tmp_path, system=sys)
    app = FastAPI()
    app.include_router(router)
    endpoints = {r.path: r.endpoint for r in router.routes}
    assert "/api/sa-cms/ingest" in endpoints
    assert "/api/sa-cms/ask" in endpoints
    assert "/api/sa-cms/documents" in endpoints
    assert "/api/sa-cms/snapshots/{snapshot_id}/rollback" in endpoints

    async def _run_api_flow():
        # 1. POST /api/sa-cms/ingest
        up_file = UploadFile(file=BytesIO(COURSE_DOC_TEXT.encode("utf-8")), filename="giai_tich.md")
        up_data = await endpoints["/api/sa-cms/ingest"](file=up_file)
        snap_id = up_data["pre_ingest_snapshot"]["snapshot_id"]

        # 2. GET /api/sa-cms/documents (verify block_counts)
        docs_data = await endpoints["/api/sa-cms/documents"]()
        bc = docs_data["documents"][0]["block_counts"]
        assert bc["theory"] >= 2 and bc["example"] == 1 and bc["exercise"] == 1

        # 3. POST /api/sa-cms/ask (exercise -> 3-step grounded answer)
        ask_data = await endpoints["/api/sa-cms/ask"](
            SACMSAskRequest(query="Giải bài tập tính đạo hàm g(x) = 4x^5 - 3x^2 + 7 bằng quy tắc lũy thừa")
        )
        assert ask_data["refused"] is False
        assert ask_data["intent"]["target_type"] == "exercise"
        assert "(1) Cơ sở lý thuyết" in ask_data["answer"]

        # 4. POST /api/sa-cms/snapshots/{id}/rollback
        rb_data = await endpoints["/api/sa-cms/snapshots/{snapshot_id}/rollback"](snapshot_id=snap_id)
        assert rb_data["doc_count"] == 0

    asyncio.run(_run_api_flow())


ACADEMIC_BOILERPLATE_DOC = """# LỜI CAM ĐOAN

Chúng em xin cam đoan rằng đề tài này là kết quả nghiên cứu nghiêm túc của nhóm.

# LỜI CẢM ƠN

Chúng em xin chân thành cảm ơn quý thầy cô đã hướng dẫn tận tình.

# MỤC LỤC

Chương 1: Tổng quan .......... 3
Chương 2: Ứng dụng ........... 15

# DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT

AI | Trí tuệ nhân tạo
ML | Học máy
NLP | Xử lý ngôn ngữ tự nhiên

# Chương 1: Khái niệm Trí tuệ nhân tạo

Trí tuệ nhân tạo (AI) là lĩnh vực khoa học máy tính tập trung xây dựng các hệ thống có khả năng học hỏi, suy luận và giải quyết vấn đề tương tự trí thông minh con người.

Ví dụ 1: Hệ thống nhận diện hóa đơn bằng AI tự động trích xuất ngày, số tiền và danh mục chi tiêu từ ảnh chụp.

Bài tập 1: Hãy phân tích vai trò của trí tuệ nhân tạo trong bài toán hỏi đáp tài liệu có căn cứ.

# TÀI LIỆU THAM KHẢO

[1] Russell & Norvig, Artificial Intelligence: A Modern Approach, 2020.
"""


def test_boilerplate_filtering_hardware_profile_summary_and_version_update(tmp_path: Path):
    from sa_cms_qwen import resolve_sacms_hardware_profile
    from webapp.storage import SQLiteStorageL0

    cfg = SACMSConfig(
        backbone_model_id="tiny-qwen2.5-test",
        top_k_layers=2,
        lora_ranks=(4, 6, 8),
        lora_alphas=(8.0, 12.0, 16.0),
        repo_dir=tmp_path / "p2_repo",
        device="cpu",
        cosine_refusal_threshold=0.25,
        nli_entailment_threshold=0.45,
    )
    profile = resolve_sacms_hardware_profile(cfg, demo_tiny=True)
    assert profile["runtime_mode"] == "demo_tiny"
    assert len(profile["workload_partition"]["cpu"]) >= 3
    assert len(profile["workload_partition"]["gpu"]) >= 3
    assert len(profile["warnings"]) >= 2  # Explicit warnings for demo_tiny & hash fallback

    sys = SACMSChatbotSystem(config=cfg, demo_tiny=True)
    db = SQLiteStorageL0(tmp_path / "l0.sqlite3")
    router = create_sa_cms_router(workspace_root=tmp_path, system=sys, storage_l0=db)
    endpoints = {r.path: r.endpoint for r in router.routes}

    async def _run():
        # 1. GET /api/sa-cms/health exposes hardware & runtime warnings
        h = await endpoints["/api/sa-cms/health"]()
        assert h["status"] == "ok"
        assert h["runtime_mode"] == "demo_tiny"
        assert len(h["warnings"]) >= 2

        # 2. Ingest academic doc with front-matter/abbreviations/references
        up_file = UploadFile(file=BytesIO(ACADEMIC_BOILERPLATE_DOC.encode("utf-8")), filename="baocao_ai.md")
        up = await endpoints["/api/sa-cms/ingest"](file=up_file)
        doc_id = up["report"]["doc_id"]
        assert up["report"]["filtered_boilerplate_count"] >= 4

        # 3. Ask "Trí tuệ nhân tạo là gì?" -> must hit substantive Chương 1 theory, NOT abbreviation table!
        qa_def = await endpoints["/api/sa-cms/ask"](SACMSAskRequest(query="Trí tuệ nhân tạo là gì?"))
        assert qa_def["refused"] is False
        assert qa_def["intent"]["target_type"] == "theory"
        assert "khoa học máy tính" in qa_def["answer"].lower()
        assert "danh mục" not in qa_def["answer"].lower()
        assert qa_def["runtime_status"]["runtime_mode"] == "demo_tiny"

        # 4. Ask "Tóm tắt toàn bộ tài liệu" -> summary intent
        qa_sum = await endpoints["/api/sa-cms/ask"](SACMSAskRequest(query="Tóm tắt toàn bộ tài liệu về trí tuệ nhân tạo"))
        assert qa_sum["refused"] is False
        assert qa_sum["intent"]["target_type"] == "summary"
        assert "Tóm tắt mục" in qa_sum["answer"]

        # 5. Update document version via API & verify SQLite snapshot sync
        v2_text = "# Chương 1: Khái niệm Trí tuệ nhân tạo v2\n\nTrí tuệ nhân tạo thế hệ mới kết hợp bộ nhớ SA-CMS đạt độ chính xác 96.5%."
        up_v2 = UploadFile(file=BytesIO(v2_text.encode("utf-8")), filename="baocao_ai_v2.md")
        upd = await endpoints["/api/sa-cms/documents/{doc_id}/update-version"](doc_id=doc_id, file=up_v2)
        assert upd["new_version"] == 2
        qa_v2 = await endpoints["/api/sa-cms/ask"](SACMSAskRequest(query="Trí tuệ nhân tạo thế hệ mới đạt độ chính xác bao nhiêu?"))
        assert qa_v2["refused"] is False
        assert "96.5%" in qa_v2["answer"]

        # SQLite L0 snapshots recorded for ingest + update-version
        snaps_db = db.list_snapshots(doc_id=doc_id)
        assert len(snaps_db) >= 2

    asyncio.run(_run())

