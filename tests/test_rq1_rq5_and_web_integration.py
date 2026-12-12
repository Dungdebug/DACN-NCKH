from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path

from fastapi import UploadFile

from sa_cms_qwen import (
    REFUSAL_MESSAGE_VI,
    SACMSChatbotSystem,
    SACMSConfig,
    create_sa_cms_router,
)
from sa_cms_qwen.api_routes import SACMSAskRequest


SAMPLE_VN_DOC = """# LỜI CAM ĐOAN

Chúng em xin cam đoan kết quả nghiên cứu này là trung thực.

# Chương 1: Khái niệm SA-CMS

Hệ thống SA-CMS sử dụng 3 mức adapter LoRA có cổng g1, g2, g3 để ghi nhớ tri thức theo đoạn, mục và toàn tài liệu.

Ví dụ 1: Khi cập nhật tài liệu mới, hệ thống tự động chụp bản sao lưu safetensors để có thể rollback chính xác.
"""


def test_unified_web_sa_cms_sse_self_study_and_rollback(tmp_path: Path):
    cfg = SACMSConfig(
        backbone_model_id="tiny-qwen2.5-web-test",
        top_k_layers=2,
        lora_ranks=(4, 6, 8),
        lora_alphas=(8.0, 12.0, 16.0),
        repo_dir=tmp_path / "web_repo",
        device="cpu",
        cosine_refusal_threshold=0.25,
        nli_entailment_threshold=0.45,
    )
    sys_inst = SACMSChatbotSystem(config=cfg, demo_tiny=True)
    router = create_sa_cms_router(workspace_root=tmp_path, system=sys_inst)
    endpoints = {r.path: r.endpoint for r in router.routes}

    async def _run():
        # 1. Ingest document via web route
        up_file = UploadFile(file=BytesIO(SAMPLE_VN_DOC.encode("utf-8")), filename="sa_cms_web.md")
        up_res = await endpoints["/api/sa-cms/ingest"](file=up_file)
        doc_id = up_res["report"]["doc_id"]
        snap_id = up_res["pre_ingest_snapshot"]["snapshot_id"]
        assert up_res["report"]["filtered_boilerplate_count"] >= 1

        # 2. Fetch persisted L2/L3 Self-Study QA for Inspector UI
        ss = await endpoints["/api/sa-cms/documents/{doc_id}/self-study"](doc_id=doc_id)
        assert ss["total_qa"] >= 2
        assert len(ss["sections"]) >= 1

        # 3. Stream grounded answer via SSE (/api/sa-cms/chat/stream)
        stream_resp = await endpoints["/api/sa-cms/chat/stream"](
            SACMSAskRequest(query="Hệ thống SA-CMS sử dụng mấy mức adapter LoRA có cổng?")
        )
        events = []
        async for chunk in stream_resp.body_iterator:
            line = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
            if line.startswith("data: "):
                events.append(json.loads(line[6:].strip()))

        meta = next(e for e in events if e["type"] == "meta")
        text = "".join(e["content"] for e in events if e["type"] == "delta")
        assert meta["telemetry"]["refused"] is False
        assert len(meta["citations"]) >= 1
        assert meta["citations"][0]["chunk_id"].startswith(doc_id)
        assert "g1_segment" in meta["gate_activations"]
        assert "g2_section" in meta["gate_activations"]
        assert "g3_document" in meta["gate_activations"]
        assert "3 mức adapter" in text

        # 4. Out-of-scope SSE query must return exact refusal message
        ood_resp = await endpoints["/api/sa-cms/chat/stream"](
            SACMSAskRequest(query="Hướng dẫn nấu bún bò Huế cay nồng chuẩn miền Trung?")
        )
        ood_events = []
        async for chunk in ood_resp.body_iterator:
            line = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
            if line.startswith("data: "):
                ood_events.append(json.loads(line[6:].strip()))
        ood_meta = next(e for e in ood_events if e["type"] == "meta")
        ood_text = "".join(e["content"] for e in ood_events if e["type"] == "delta")
        assert ood_meta["telemetry"]["refused"] is True
        assert ood_text.strip() == REFUSAL_MESSAGE_VI

        # 5. Rollback via snapshot route
        rb = await endpoints["/api/sa-cms/snapshots/{snapshot_id}/rollback"](snapshot_id=snap_id)
        assert rb["doc_count"] == 0

    asyncio.run(_run())
    sys_inst.shutdown()


def test_rq1_rq5_generated_artifacts_exist_and_complete():
    root = Path(__file__).resolve().parent.parent
    bench_file = root / "data" / "vn_sacms_eval_benchmark.json"
    eval_json = root / "results" / "rq1_rq5_sacms_eval.json"
    eval_md = root / "results" / "rq1_rq5_sacms_report.md"

    assert bench_file.exists()
    assert eval_json.exists()
    assert eval_md.exists()

    data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert data["data_origin"] == "measured_run"
    assert len(data["seeds"]) >= 2
    assert "SA_CMS_Hybrid_Full" in data["rq1_rq5_baselines"]["methods"]
    assert "B5_RandomBoundary_Ctrl" in data["rq1_rq5_baselines"]["methods"]
    assert "after_20_docs" in data["rq2_rq4_longhealth_forgetting"]["methods"]["SA_CMS_Hybrid_Full"]
    assert len(data["rq3_ablations"]) >= 8

    md_text = eval_md.read_text(encoding="utf-8")
    assert "Information Processing & Management" in md_text
    assert "Knowledge-Based Systems" in md_text
    assert "Expert Systems with Applications" in md_text
    assert "Scimago" in md_text
