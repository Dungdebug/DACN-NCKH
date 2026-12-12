"""
FastAPI Router for the Upgraded SA-CMS Qwen2.5-3B-Instruct System:
  - GET    /api/sa-cms/health                          -> Hardware scan, CPU/GPU split & explicit runtime flags
  - POST   /api/sa-cms/ingest                          -> Upload PDF/DOCX/DOC/TXT/MD -> Phase 1 + Auto-Snapshot
  - POST   /api/sa-cms/documents/{doc_id}/update-version -> Rollback old weights & ingest new version cleanly
  - DELETE /api/sa-cms/documents/{doc_id}              -> Delete document with exact `.safetensors` rollback
  - GET    /api/sa-cms/documents                       -> List documents + block_type breakdown & boilerplate stats
  - POST   /api/sa-cms/ask                             -> Step 1 Intent Router -> Step 2 Cosine Guard -> Step 3 QA
  - GET    /api/sa-cms/snapshots                       -> List `.safetensors` memory snapshots
  - POST   /api/sa-cms/snapshots/{id}/rollback         -> Roll back `.safetensors` weights + JSON + index
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import json
import os
import tempfile
import time

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from sa_cms_qwen.config import SACMSConfig
from sa_cms_qwen.pipeline import SACMSChatbotSystem
from webapp.doc_parser import SUPPORTED_UPLOAD_EXTENSIONS


class SACMSAskRequest(BaseModel):
    query: str
    top_k: int = 5
    allowed_doc_ids: Optional[List[str]] = None


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def create_sa_cms_router(
    workspace_root: Path,
    system: Optional[SACMSChatbotSystem] = None,
    storage_l0: Any = None,
) -> APIRouter:
    """
    Creates a FastAPI APIRouter exposing the 2-phase SA-CMS Qwen2.5-3B pipeline.
    Supports `SA_CMS_PROFILE=production` (or individual flags `SA_CMS_DEMO_TINY`,
    `SA_CMS_USE_HF_EMBED`, `SA_CMS_USE_HF_NLI`) so runtime mode is always explicit.
    """
    router = APIRouter(prefix="/api/sa-cms", tags=["SA-CMS Qwen2.5"])
    state: Dict[str, Any] = {"system": system}
    lock = asyncio.Lock()

    def _get_system() -> SACMSChatbotSystem:
        if state["system"] is None:
            is_prod = os.environ.get("SA_CMS_PROFILE", "").strip().lower() == "production"
            demo_tiny = _parse_bool_env("SA_CMS_DEMO_TINY", default=(not is_prod))
            use_hf_embed = _parse_bool_env("SA_CMS_USE_HF_EMBED", default=is_prod)
            use_hf_nli = _parse_bool_env("SA_CMS_USE_HF_NLI", default=is_prod)
            backbone = os.environ.get("SA_CMS_BACKBONE", "Qwen/Qwen2.5-3B-Instruct").strip()
            embed_model = os.environ.get("SA_CMS_EMBED_MODEL", "BAAI/bge-m3").strip()
            cfg = SACMSConfig(
                backbone_model_id=backbone,
                embedding_model_id=embed_model,
                use_hf_embedding=use_hf_embed,
                use_hf_nli=use_hf_nli,
                repo_dir=workspace_root / "webapp" / "data" / "sa_cms_qwen_store",
            )
            state["system"] = SACMSChatbotSystem(config=cfg, demo_tiny=demo_tiny)
        return state["system"]

    def _record_sqlite_snapshot(doc_id: str, doc_name: str, mem_path: str, tokens_est: int, note: str) -> None:
        if storage_l0 is not None:
            storage_l0.create_snapshot(
                doc_id=doc_id,
                doc_name=doc_name,
                mem_path=mem_path,
                model_arch="sa_cms_qwen2.5",
                tokens_ingested=max(0, int(tokens_est)),
                note=note,
            )

    @router.get("/health")
    async def sa_cms_health() -> Dict[str, Any]:
        async with lock:
            sys_inst = _get_system()
            return {
                "status": "ok",
                "total_documents": len(sys_inst.documents),
                "total_paragraphs": len(sys_inst.index),
                "total_snapshots": len(sys_inst.list_snapshots()),
                **sys_inst.get_runtime_status(),
            }

    @router.post("/ingest")
    async def sa_cms_ingest(file: UploadFile = File(...)) -> Dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .docx, .doc, .txt hoặc .md.",
            )
        content = await file.read()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")

        try:
            async with lock:
                sys_inst = _get_system()
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_file = Path(tmpdir) / Path(file.filename).name
                    tmp_file.write_bytes(content)
                    res = sys_inst.ingest_file(tmp_file)
                snap = res.get("pre_ingest_snapshot", {})
                rep = res.get("report", {})
                _record_sqlite_snapshot(
                    doc_id=rep.get("doc_id", "sa_cms"),
                    doc_name=rep.get("doc_name", file.filename),
                    mem_path=res.get("saved_paths", {}).get("memory_safetensors", ""),
                    tokens_est=int(rep.get("paragraphs_count", 0) * 120),
                    note=f"Ingested v{rep.get('version', 1)} | pre-snapshot={snap.get('snapshot_id', '')}",
                )
                return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi nạp tài liệu SA-CMS: {exc}")

    @router.post("/documents/{doc_id}/update-version")
    async def sa_cms_update_document_version(doc_id: str, file: UploadFile = File(...)) -> Dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
        ext = Path(file.filename).suffix.lower()
        if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .docx, .doc, .txt hoặc .md.",
            )
        content = await file.read()
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")

        try:
            async with lock:
                sys_inst = _get_system()
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_file = Path(tmpdir) / Path(file.filename).name
                    tmp_file.write_bytes(content)
                    res = sys_inst.update_document_version(doc_id, tmp_file)
                rep = res.get("report", {})
                _record_sqlite_snapshot(
                    doc_id=doc_id,
                    doc_name=rep.get("doc_name", file.filename),
                    mem_path=res.get("saved_paths", {}).get("memory_safetensors", ""),
                    tokens_est=int(rep.get("paragraphs_count", 0) * 120),
                    note=f"Updated version -> v{res.get('new_version', 2)}",
                )
                return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi cập nhật phiên bản SA-CMS: {exc}")

    @router.post("/ask")
    async def sa_cms_ask(req: SACMSAskRequest) -> Dict[str, Any]:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
        async with lock:
            sys_inst = _get_system()
            allowed = set(req.allowed_doc_ids) if req.allowed_doc_ids else None
            return sys_inst.ask(query=q, top_k=req.top_k, allowed_doc_ids=allowed).to_dict()

    @router.post("/chat/stream")
    async def sa_cms_chat_stream(req: SACMSAskRequest):
        """Unified SSE endpoint returning SA-CMS grounded answer, [Paragraph_ID] citations & (g1,g2,g3) gates."""
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

        async def event_generator():
            t0 = time.perf_counter()
            try:
                async with lock:
                    sys_inst = _get_system()
                    allowed = set(req.allowed_doc_ids) if req.allowed_doc_ids else None
                    res = sys_inst.ask(query=q, top_k=req.top_k, allowed_doc_ids=allowed)
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
                return

            ui_citations = []
            for idx, c in enumerate(res.citations, 1):
                ui_citations.append(
                    {
                        "index": idx,
                        "chunk_id": c["paragraph_id"],
                        "doc_id": c["doc_id"],
                        "doc_name": c["doc_name"],
                        "section": f"{c['section_title']} ({c.get('block_type', 'theory')})",
                        "page_number": c.get("page_number"),
                        "relevance_pct": round(float(c.get("dense_score", 0.0)) * 100.0, 1),
                        "text": c["text"],
                        "block_type": c.get("block_type", "theory"),
                        "expanded_from_related": bool(c.get("expanded_from_related", False)),
                        "source_type": "local",
                    }
                )

            g = res.gate_activations or {"g1": 0.33, "g2": 0.33, "g3": 0.34}
            g_sum = max(1e-6, float(g.get("g1", 0.33)) + float(g.get("g2", 0.33)) + float(g.get("g3", 0.34)))
            g1_ratio = round(float(g.get("g1", 0.33)) / g_sum, 4)
            g2_ratio = round(float(g.get("g2", 0.33)) / g_sum, 4)
            g3_ratio = round(float(g.get("g3", 0.34)) / g_sum, 4)
            top_rel_pct = ui_citations[0]["relevance_pct"] if ui_citations else 0.0
            gate_payload = {
                "g1_paragraph_pct": round(g1_ratio * 100.0, 1),
                "g2_section_pct": round(g2_ratio * 100.0, 1),
                "g3_document_pct": round(g3_ratio * 100.0, 1),
                "g1_segment": g1_ratio,
                "g2_section": g2_ratio,
                "g3_document": g3_ratio,
                "raw_gates": g,
                "m0_evidence_active": len(ui_citations) > 0,
                "m0_evidence_used": len(ui_citations) > 0,
                "m0_top_relevance_pct": top_rel_pct,
                "mode": "sa_cms_qwen",
                "intent": res.intent.get("target_type", "all"),
                "insight": (
                    f"Ý định `{res.intent.get('target_type', 'all')}` • Cosine={res.max_cosine_score:.3f} • "
                    f"{'Từ chối ở lớp ' + str(res.rejected_at_layer) if res.refused else 'Đạt hậu kiểm Regex + NLI'}"
                ),
            }
            telemetry = {
                "engine": f"SA-CMS Grounded ({res.runtime_status.get('backbone_model_id', 'Qwen2.5-3B')})",
                "mode": "sa_cms_qwen",
                "refused": res.refused,
                "rejected_at_layer": res.rejected_at_layer,
                "max_cosine_score": res.max_cosine_score,
                "intent": res.intent,
                "nli_scores": res.nli_scores,
                "runtime_status": res.runtime_status,
                "latency_sec": round(time.perf_counter() - t0, 3),
            }

            meta_payload = json.dumps(
                {
                    "type": "meta",
                    "citations": ui_citations,
                    "telemetry": telemetry,
                    "gate_activations": gate_payload,
                },
                ensure_ascii=False,
            )
            yield f"data: {meta_payload}\n\n"

            text = res.answer
            step = 36
            for i in range(0, len(text), step):
                yield f"data: {json.dumps({'type': 'delta', 'content': text[i : i + step]}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.006)
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    @router.get("/documents/{doc_id}/self-study")
    async def sa_cms_doc_self_study(doc_id: str) -> Dict[str, Any]:
        async with lock:
            sys_inst = _get_system()
            data = sys_inst.get_self_study_for_doc(doc_id)
            if data is None:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu trong kho SA-CMS.")
            return data

    @router.get("/documents")
    async def sa_cms_documents() -> Dict[str, Any]:
        async with lock:
            sys_inst = _get_system()
            docs_out: List[Dict[str, Any]] = []
            for doc in sys_inst.documents.values():
                paras = doc.all_paragraphs()
                counts = {"theory": 0, "example": 0, "exercise": 0}
                for p in paras:
                    counts[p.block_type] = counts.get(p.block_type, 0) + 1
                docs_out.append(
                    {
                        "doc_id": doc.doc_id,
                        "doc_name": doc.doc_name,
                        "version": doc.version,
                        "sections_count": len(doc.sections),
                        "paragraphs_count": len(paras),
                        "filtered_boilerplate_count": doc.filtered_boilerplate_count,
                        "block_counts": counts,
                    }
                )
            return {"documents": docs_out, "total_paragraphs": len(sys_inst.index)}

    @router.delete("/documents/{doc_id}")
    async def sa_cms_delete_document(doc_id: str) -> Dict[str, Any]:
        try:
            async with lock:
                sys_inst = _get_system()
                res = sys_inst.delete_document_with_rollback(doc_id)
                _record_sqlite_snapshot(
                    doc_id=doc_id,
                    doc_name=f"Deleted {doc_id}",
                    mem_path=str(sys_inst.storage.weights_path),
                    tokens_est=len(sys_inst.index) * 120,
                    note=f"Rollback after delete -> {res.get('rollback_snapshot')}",
                )
                return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/snapshots")
    async def sa_cms_snapshots() -> Dict[str, Any]:
        async with lock:
            sys_inst = _get_system()
            return {"snapshots": [s.to_dict() for s in sys_inst.list_snapshots()]}

    @router.post("/snapshots/{snapshot_id}/rollback")
    async def sa_cms_rollback(snapshot_id: str) -> Dict[str, Any]:
        try:
            async with lock:
                sys_inst = _get_system()
                res = sys_inst.rollback_to_snapshot(snapshot_id)
                _record_sqlite_snapshot(
                    doc_id="workspace_rollback",
                    doc_name=f"Rollback to {snapshot_id}",
                    mem_path=str(sys_inst.storage.weights_path),
                    tokens_est=res.get("paragraph_count", 0) * 120,
                    note=f"Manual rollback to {snapshot_id}",
                )
                return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    return router
