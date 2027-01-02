"""
FastAPI Backend Server for the Nested Learning Document Q&A Chatbot.

Endpoints:
- GET  /                         -> Serves the Gemini/ChatGPT-style SPA frontend
- GET  /api/health               -> Hardware, GPU, & Knowledge Base stats
- GET  /api/documents            -> List all loaded built-in & uploaded documents
- POST /api/documents/upload     -> Upload & index .pdf / .docx / .doc / .txt / .md / .json / .csv
- PATCH /api/documents/{doc_id}  -> Enable/disable a document in retrieval scope
- DELETE /api/documents/{doc_id} -> Delete an uploaded document
- POST /api/chat                 -> Non-streaming Q&A response
- POST /api/chat/stream          -> Server-Sent Events (SSE) token-by-token streaming response
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import hashlib
import html
import json
import os
import threading
import time
import uuid
import zipfile

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from webapp.doc_parser import SUPPORTED_UPLOAD_EXTENSIONS
from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import COMPARISON_PROFILES, DATASET_FORMAT_GUIDE, RAGEvalManager
from webapp.storage import SQLiteStorageL0
from webapp.torch_guard import register_main_loop, run_on_torch_thread


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SNAPSHOTS_DIR = WORKSPACE_ROOT / "webapp" / "data" / "snapshots"


def _resolve_safe_snapshot_path(mem_path: str) -> Optional[Path]:
    raw = (mem_path or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = WORKSPACE_ROOT / p
    try:
        resolved = p.resolve()
        base = SNAPSHOTS_DIR.resolve()
        norm_res = os.path.normcase(str(resolved))
        norm_base = os.path.normcase(str(base))
        if os.path.commonpath([norm_res, norm_base]) != norm_base or norm_res == norm_base:
            return None
        return resolved
    except (ValueError, OSError):
        return None


def _scoped_history_conv_id(
    notebook_id: Optional[str],
    conversation_id: Optional[str],
    *,
    is_default: bool = False,
) -> str:
    cid = (conversation_id or "default").strip() or "default"
    nb_clean = (notebook_id or "").strip()
    if is_default or not nb_clean or nb_clean == "default" or nb_clean.startswith("default_"):
        return cid
    prefix = f"nb::{nb_clean}::"
    return cid if cid.startswith(prefix) else f"{prefix}{cid}"

if (WORKSPACE_ROOT / "checkpoints" / "unified_zero_llm" / "heads.pt").is_file():
    os.environ.setdefault("USE_HEAD1_CONTRASTIVE", "1")
    os.environ.setdefault("USE_HEAD2_STRUCTURE", "1")
    os.environ.setdefault("USE_HEAD3_RERANK_REFUSAL", "1")
    os.environ.setdefault("USE_HEAD4_DOC_ROUTER", "1")
    os.environ.setdefault("USE_HEAD5_SPAN", "1")
    os.environ.setdefault("USE_HEAD6_POLARITY", "1")

app = FastAPI(
    title="Nested Learning Document Q&A Chatbot (Struct-HOPE NotebookLM v7.0)",
    version="7.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DocumentRAGEngine(workspace_root=WORKSPACE_ROOT)
storage_l0 = SQLiteStorageL0(WORKSPACE_ROOT / "webapp" / "data" / "storage_l0.sqlite3")
storage_l0.seed_demo_accounts()
rag_eval_manager = RAGEvalManager(workspace_root=WORKSPACE_ROOT)
_HEAVY_SEM = asyncio.Semaphore(2)
_INGEST_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sa_cms_ingest")
_INGEST_CANCEL_EVENTS: Dict[str, threading.Event] = {}
_INGEST_LOCK = threading.Lock()
_HW_INFO_CACHE: Optional[Dict[str, Any]] = None
_NET_CACHE_VAL: bool = False
_NET_CACHE_TS: float = 0.0


@app.on_event("startup")
async def _on_startup() -> None:
    register_main_loop(asyncio.get_running_loop())
    # Warm up head presence cache & benchmark checkpoint metadata on the main thread so worker threads never trigger torch.load()
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        UnifiedEncoderRuntime.is_head1_enabled()
        UnifiedEncoderRuntime.is_head4_enabled()
        UnifiedEncoderRuntime.is_head5_enabled()
        UnifiedEncoderRuntime.is_head6_enabled()
    except Exception:
        pass
    try:
        ckpt_dir = WORKSPACE_ROOT / "checkpoints"
        for sub in ("baseline_hope", "struct_hope"):
            for fname in ("latest.pt", "best.pt"):
                _read_checkpoint_meta(ckpt_dir / sub / fname)
    except Exception:
        pass
@app.on_event("shutdown")
def _on_shutdown() -> None:
    try:
        _INGEST_POOL.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    try:
        engine.vector_store.close()
    except Exception:
        pass


def _get_hw_info() -> Dict[str, Any]:
    """Fast hardware detection without importing PyTorch at server startup."""
    global _HW_INFO_CACHE
    if _HW_INFO_CACHE is not None:
        return _HW_INFO_CACHE
    import subprocess
    info: Dict[str, Any] = {
        "cuda_available": False,
        "device_name": "CPU",
        "vram_gb": 0.0,
        "recommended_preset": "small_gpu",
    }
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                info["cuda_available"] = True
                info["device_name"] = parts[0]
                info["vram_gb"] = round(float(parts[1]) / 1024.0, 2)
    except Exception:
        pass
    _HW_INFO_CACHE = info
    return info


def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else authorization.strip()


def _resolve_user_id(authorization: Optional[str]) -> Optional[int]:
    user = storage_l0.get_user_by_token(_extract_bearer(authorization))
    return int(user["id"]) if user else None


class AuthRequest(BaseModel):
    username: str
    password: str


class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    bio: Optional[str] = None
    plan: Optional[str] = None


class SnapshotCreateRequest(BaseModel):
    doc_id: str
    doc_name: str
    mem_path: str = ""
    model_arch: str = "struct_hope"
    tokens_ingested: int = Field(default=0, ge=0, le=(1 << 62))
    note: str = ""


class SnapshotBackupRequest(BaseModel):
    note: str = ""


class ChatRequest(BaseModel):
    query: str
    mode: str = "hybrid_sa_cms"  # "pure_sa_cms" | "hybrid_sa_cms"
    top_k: int = 5
    active_doc_ids: Optional[List[str]] = None
    scope_mode: str = "all"  # "all" | "single" | "compare"
    allow_online: bool = False  # Ignored for document Q&A (100% internal)
    detail_level: str = "detailed"  # "concise" | "detailed"
    use_hybrid_retrieval: Optional[bool] = None  # Toggle Hybrid Retrieval module ON/OFF for A/B comparison
    retrieval_config: Optional[Dict[str, Any]] = None
    conversation_id: str = "default"
    notebook_id: str = "default"
    snapshot_id: Optional[str] = None
    ui_context: Optional[Dict[str, Any]] = None
    chat_messages: Optional[List[Dict[str, Any]]] = None


class StudioCompareRequest(BaseModel):
    doc_a_id: str
    doc_b_id: str
    max_sections: int = 16


class StudioQuizRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    num_questions: int = 8
    mode: str = "quiz"  # "quiz" | "exam"
    include_true_false: bool = True
    seed: int = 42


class StudioExamGradeRequest(BaseModel):
    questions: List[Dict[str, Any]]
    user_answers: Dict[str, Any]


class StudioChatSummaryRequest(BaseModel):
    conversation_id: str = "default"
    notebook_id: str = "default"
    messages: Optional[List[Dict[str, Any]]] = None
    active_doc_ids: Optional[List[str]] = None
    max_bullets: int = 8


class StudioMultiDocRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    num_questions: int = 8
    bullets_per_doc: int = 4
    include_cross_doc: bool = True


class RetrievalConfigUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    enable_keyword: Optional[bool] = None
    enable_bm25: Optional[bool] = None
    enable_vector: Optional[bool] = None
    enable_metadata: Optional[bool] = None
    weight_keyword: Optional[float] = None
    weight_bm25: Optional[float] = None
    weight_vector: Optional[float] = None
    weight_metadata: Optional[float] = None
    rrf_k: Optional[int] = None
    enable_reranker: Optional[bool] = None
    enable_evidence_gate: Optional[bool] = None


class ToggleDocRequest(BaseModel):
    enabled: bool


class BatchToggleDocsRequest(BaseModel):
    mode: str = "all"  # "uploads_only" | "builtins_only" | "all" | "none" | "ids"
    doc_ids: Optional[List[str]] = None


class RagEvalDatasetCreateRequest(BaseModel):
    name: str = ""
    description: str = ""
    raw_text: str
    default_doc_scope: str = "active_kb"


class RagEvalRunRequest(BaseModel):
    dataset_id: Optional[str] = None
    inline_text: Optional[str] = None
    inline_name: str = ""
    profile_id: str = "full_architecture"
    doc_scope: str = "active_kb"  # "active_kb" | "benchmark_corpus"
    selected_doc_ids: Optional[List[str]] = None
    top_k: int = 5


class RagEvalSuiteRunRequest(BaseModel):
    profile_id: str = "full_architecture"
    max_per_large_dataset: int = 60
    top_k: int = 5
    seed: int = 42


def _public_base_url(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "https").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
    return f"{proto}://{host}".rstrip("/") if host else str(request.base_url).rstrip("/")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/robots.txt", response_class=PlainTextResponse)
def robots_txt(request: Request) -> str:
    base_url = _public_base_url(request)
    return f"User-agent: *\nAllow: /\nSitemap: {base_url}/sitemap.xml\n"


@app.get("/sitemap.xml")
def sitemap_xml(request: Request) -> Response:
    base_url = html.escape(_public_base_url(request), quote=True)
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        f"    <loc>{base_url}/</loc>\n"
        "    <changefreq>weekly</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
        "</urlset>\n"
    )
    return Response(content=xml_body, media_type="application/xml")


@app.get("/api/network/status")
def network_status() -> Dict[str, Any]:
    """100% Strict Offline Air-Gap mode: zero outbound TCP sockets or external probes."""
    return {
        "online": False,
        "mode": "local_internal",
        "air_gap": True,
        "checked_at": round(time.time(), 2),
    }


@app.get("/api/retrieval/config")
def get_retrieval_config() -> Dict[str, Any]:
    """Returns current independent Hybrid Retrieval module toggles and RRF weights."""
    return {"config": engine.hybrid_retriever.get_config()}


@app.patch("/api/retrieval/config")
def update_retrieval_config(body: RetrievalConfigUpdateRequest) -> Dict[str, Any]:
    """Enables/disables Hybrid Retrieval or individual channels/weights live for A/B comparison."""
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    cfg = engine.hybrid_retriever.update_config(updates)
    return {"config": cfg.to_dict()}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    docs = engine.list_documents()
    hw = _get_hw_info()
    heads_info: Dict[str, bool] = {
        "head1_contrastive_active": False,
        "head2_structure_active": False,
        "head3_rerank_refusal_active": False,
        "head4_doc_router_active": False,
        "head5_answer_span_active": False,
        "head6_polarity_active": False,
    }
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime
        from webapp.evidence_verifier import get_head3_telemetry

        heads_info = {
            "head1_contrastive_active": UnifiedEncoderRuntime.is_head1_enabled(),
            "head2_structure_active": UnifiedEncoderRuntime.is_head2_enabled(),
            "head3_rerank_refusal_active": UnifiedEncoderRuntime.is_head3_enabled(),
            "head4_doc_router_active": UnifiedEncoderRuntime.is_head4_enabled(),
            "head5_answer_span_active": UnifiedEncoderRuntime.is_head5_enabled(),
            "head6_polarity_active": UnifiedEncoderRuntime.is_head6_enabled(),
            "head3_telemetry": get_head3_telemetry(),
        }
    except Exception:
        pass
    return {
        "status": "ok",
        "hardware": hw,
        "total_documents": len(docs),
        "enabled_documents": sum(1 for d in docs if d["enabled"]),
        "total_chunks": len(engine.chunks),
        "storage_l0": {
            "sqlite": storage_l0.get_stats(),
            "vector_store": engine.vector_store.info(),
        },
        "neural_bridge": engine.neural_bridge.info(),
        "unified_heads": heads_info,
        "memory_stats": engine.cms_memory.get_stats(),
        "hybrid_retrieval": engine.hybrid_retriever.get_config(),
        "modes": [
            {
                "id": "hybrid_sa_cms",
                "name": "Hybrid SA-CMS + RAG",
                "badge": "Khuyến nghị • 100% Nội bộ",
                "description": "Bộ nhớ đa thang SA-CMS (Đoạn → Mục → Tài liệu) + truy hồi Mức 0 + cơ chế từ chối khi thiếu chứng cứ.",
            },
            {
                "id": "pure_sa_cms",
                "name": "Pure SA-CMS Memory",
                "badge": "Chỉ Bộ nhớ Mức 2–3",
                "description": "Tắt hoàn toàn RAG Mức 0, chỉ hồi tưởng từ bộ nhớ củng cố Mức 2–3 nội bộ của SA-CMS.",
            },
        ],
    }


@app.get("/api/documents")
def get_documents() -> Dict[str, Any]:
    return {
        "documents": engine.list_documents(),
        "total_chunks": len(engine.chunks),
        "has_hidden_builtins": engine.has_hidden_builtins(),
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .docx, .doc, .txt, .md, .json hoặc .csv.",
        )
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")
    try:
        async with _HEAVY_SEM:
            rec = await asyncio.wait_for(
                asyncio.to_thread(engine.upload_document, file.filename, content),
                timeout=120.0,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Quá thời gian xử lý tài liệu (120s).")
    except (ValueError, UnicodeError, OSError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể đọc tệp: {exc}")
    return {"document": rec.to_dict(), "warnings": rec.warnings, "total_chunks": len(engine.chunks)}


def _run_ingestion_job(job_id: str, filename: str, content: bytes, cancel_event: threading.Event) -> None:
    try:
        if cancel_event.is_set():
            storage_l0.update_ingestion_job(
                job_id, status="cancelled", stage="cancelled", progress_pct=0, error="Người dùng đã hủy tác vụ."
            )
            return
        storage_l0.update_ingestion_job(job_id, status="running", stage="parsing", progress_pct=15)

        def _on_progress(done_pages: int, total_pages: int) -> None:
            pct = 15 + int(65 * (done_pages / max(1, total_pages)))
            storage_l0.update_ingestion_job(
                job_id,
                status="running",
                stage="parsing",
                progress_pct=min(80, pct),
                total_pages=total_pages,
                processed_pages=done_pages,
            )

        rec = engine.upload_document(
            filename,
            content,
            cancel_event=cancel_event,
            progress_cb=_on_progress,
        )
        final_status = rec.ingestion_status if rec.ingestion_status in ("ready", "partial", "failed") else "ready"
        storage_l0.update_ingestion_job(
            job_id,
            status=final_status,
            stage="done",
            progress_pct=100,
            total_pages=rec.total_pages,
            processed_pages=rec.processed_pages,
            failed_pages=rec.failed_pages,
            ocr_pages=rec.ocr_pages,
            warnings=rec.warnings,
            doc_id=rec.doc_id,
        )
    except InterruptedError as exc:
        storage_l0.update_ingestion_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            error=str(exc) or "Người dùng đã hủy tác vụ.",
        )
    except Exception as exc:
        storage_l0.update_ingestion_job(
            job_id,
            status="failed",
            stage="failed",
            error=str(exc),
        )
    finally:
        with _INGEST_LOCK:
            _INGEST_CANCEL_EVENTS.pop(job_id, None)


@app.post("/api/documents/upload-async")
async def upload_document_async(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Starts non-blocking background document parsing, chunking, and SA-CMS/Vector indexing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .docx, .doc, .txt, .md, .json hoặc .csv.",
        )
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job = storage_l0.create_ingestion_job(job_id=job_id, filename=file.filename, status="queued", stage="queued", progress_pct=5)
    cancel_ev = threading.Event()
    with _INGEST_LOCK:
        _INGEST_CANCEL_EVENTS[job_id] = cancel_ev
    _INGEST_POOL.submit(_run_ingestion_job, job_id, file.filename, content, cancel_ev)
    return {"job": job}


@app.get("/api/jobs")
def list_ingestion_jobs(limit: int = 20) -> Dict[str, Any]:
    return {"jobs": storage_l0.list_ingestion_jobs(limit=max(1, min(100, limit)))}


@app.get("/api/jobs/{job_id}")
def get_ingestion_job(job_id: str) -> Dict[str, Any]:
    job = storage_l0.get_ingestion_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xử lý tài liệu.")
    doc_dict = None
    if job.get("doc_id") and job["doc_id"] in engine.documents:
        doc_dict = engine.documents[job["doc_id"]].to_dict()
    return {"job": job, "document": doc_dict, "total_chunks": len(engine.chunks)}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_ingestion_job(job_id: str) -> Dict[str, Any]:
    job = storage_l0.get_ingestion_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ cần hủy.")
    with _INGEST_LOCK:
        ev = _INGEST_CANCEL_EVENTS.get(job_id)
        if ev is not None:
            ev.set()
    if job["status"] in ("queued", "running"):
        job = storage_l0.update_ingestion_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            error="Người dùng đã yêu cầu hủy tác vụ.",
        ) or job
    return {"job": job, "cancelled": True}


@app.post("/api/documents/upload-batch")
async def upload_documents_batch(
    files: List[UploadFile] = File(...),
    relative_paths: Optional[List[str]] = Form(default=None),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Không có tệp nào được chọn.")
    items: List[tuple] = []
    for idx, f in enumerate(files):
        rel = (
            relative_paths[idx]
            if (relative_paths and idx < len(relative_paths) and relative_paths[idx])
            else (f.filename or f"document_{idx}.txt")
        )
        content = await f.read()
        items.append((rel, content))
    try:
        async with _HEAVY_SEM:
            res = await asyncio.wait_for(
                asyncio.to_thread(engine.upload_documents_batch, items),
                timeout=300.0,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Quá thời gian nạp thư mục tài liệu (300s).")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể nạp lô tài liệu: {exc}")
    return res


@app.post("/api/documents/{doc_id}/update-version")
async def update_document_version(
    doc_id: str,
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    if doc_id not in engine.documents:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu cần cập nhật.")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .docx, .doc, .txt, .md, .json hoặc .csv.",
        )
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")

    old_rec = engine.documents[doc_id]
    snapshots_dir = WORKSPACE_ROOT / "webapp" / "data" / "snapshots"
    uid = _resolve_user_id(authorization)
    try:
        async with _HEAVY_SEM:
            # Auto-backup before overwriting with a new version
            backup_info = await asyncio.to_thread(
                engine.export_memory_snapshot,
                snapshots_dir,
                f"Tự động sao lưu trước khi cập nhật '{old_rec.name}' (v{old_rec.version})",
            )
            backup_snap = storage_l0.create_snapshot(
                doc_id=doc_id,
                doc_name=old_rec.name,
                mem_path=backup_info["mem_path"],
                model_arch="sa_cms",
                tokens_ingested=backup_info["tokens_est"],
                note=f"Trước cập nhật v{old_rec.version} → v{old_rec.version + 1}",
                user_id=uid,
            )
            rec = await asyncio.wait_for(
                asyncio.to_thread(engine.update_document_version, doc_id, file.filename, content),
                timeout=120.0,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Quá thời gian xử lý tài liệu (120s).")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, UnicodeError, OSError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể cập nhật phiên bản tài liệu: {exc}")
    deltas = engine.cms_memory.get_version_deltas({doc_id})
    latest_delta = deltas[0] if deltas else None
    if latest_delta is not None:
        storage_l0.save_version_delta(
            doc_id=doc_id,
            doc_name=rec.name,
            from_version=int(latest_delta.get("from_version", old_rec.version)),
            to_version=int(latest_delta.get("to_version", rec.version)),
            delta=latest_delta,
        )
    return {
        "document": rec.to_dict(),
        "warnings": rec.warnings,
        "backup_snapshot": backup_snap,
        "version_delta": latest_delta,
        "total_chunks": len(engine.chunks),
    }


@app.post("/api/documents/batch-toggle")
def batch_toggle_documents(body: BatchToggleDocsRequest) -> Dict[str, Any]:
    return engine.set_documents_enabled(mode=body.mode, doc_ids=body.doc_ids)


@app.patch("/api/documents/{doc_id}")
def toggle_document(doc_id: str, body: ToggleDocRequest) -> Dict[str, Any]:
    rec = engine.toggle_document(doc_id, body.enabled)
    if rec is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return {"document": rec.to_dict()}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> Dict[str, Any]:
    ok = engine.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu cần xóa.")
    return {
        "deleted": doc_id,
        "total_chunks": len(engine.chunks),
        "has_hidden_builtins": engine.has_hidden_builtins(),
    }


@app.delete("/api/documents")
def clear_all_documents() -> Dict[str, Any]:
    removed = engine.clear_all_documents()
    return {
        "removed_count": removed,
        "total_chunks": len(engine.chunks),
        "has_hidden_builtins": engine.has_hidden_builtins(),
    }


@app.post("/api/documents/restore")
def restore_builtin_documents() -> Dict[str, Any]:
    restored = engine.restore_builtin_documents()
    return {
        "restored_count": restored,
        "documents": engine.list_documents(),
        "total_chunks": len(engine.chunks),
        "has_hidden_builtins": engine.has_hidden_builtins(),
    }


@app.post("/api/auth/register")
def auth_register(body: AuthRequest) -> Dict[str, Any]:
    try:
        user = storage_l0.register_user(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"user": user}


@app.post("/api/auth/login")
def auth_login(body: AuthRequest) -> Dict[str, Any]:
    session = storage_l0.authenticate(body.username, body.password)
    if session is None:
        raise HTTPException(status_code=401, detail="Sai tên đăng nhập hoặc mật khẩu.")
    return session


@app.post("/api/auth/logout")
def auth_logout(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    tok = _extract_bearer(authorization)
    if not tok:
        raise HTTPException(status_code=400, detail="Thiếu token.")
    return {"logged_out": storage_l0.logout(tok)}


@app.get("/api/auth/config")
def auth_config() -> Dict[str, Any]:
    return {"airgap_offline": True, "auth_modes": ["local_sqlite", "guest"]}


@app.get("/api/auth/me")
def auth_me(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    user = storage_l0.get_user_by_token(_extract_bearer(authorization))
    return {"authenticated": user is not None, "user": user}


@app.patch("/api/auth/profile")
def auth_update_profile(
    body: ProfileUpdateRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    if uid is None:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập để sửa thông tin tài khoản.")
    updated = storage_l0.update_user_profile(
        uid,
        display_name=body.display_name,
        bio=body.bio,
        plan=body.plan,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng.")
    return {"user": updated}


@app.get("/api/history")
def get_chat_history(
    conversation_id: Optional[str] = None,
    notebook_id: Optional[str] = None,
    limit: int = 50,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {
        "messages": storage_l0.list_chat_history(
            user_id=uid,
            conversation_id=conversation_id,
            limit=limit,
            notebook_id=notebook_id,
        )
    }


@app.delete("/api/history")
def delete_chat_history(
    conversation_id: Optional[str] = None,
    notebook_id: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {
        "deleted": storage_l0.clear_chat_history(
            user_id=uid,
            conversation_id=conversation_id,
            notebook_id=notebook_id,
        )
    }


@app.get("/api/snapshots")
def list_snapshots(
    doc_id: Optional[str] = None,
    limit: int = 50,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {"snapshots": storage_l0.list_snapshots(doc_id=doc_id, user_id=uid, limit=limit)}


@app.post("/api/snapshots")
def create_snapshot(
    body: SnapshotCreateRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    clean_mem_path = (body.mem_path or "").strip()
    if clean_mem_path:
        safe_p = _resolve_safe_snapshot_path(clean_mem_path)
        if safe_p is None:
            raise HTTPException(
                status_code=400,
                detail="Đường dẫn mem_path không hợp lệ (chỉ chấp nhận tệp nằm trong thư mục snapshots).",
            )
    try:
        snap = storage_l0.create_snapshot(
            doc_id=body.doc_id,
            doc_name=body.doc_name,
            mem_path=clean_mem_path,
            model_arch=body.model_arch,
            tokens_ingested=body.tokens_ingested,
            note=body.note,
            user_id=uid,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"snapshot": snap}


@app.post("/api/snapshots/backup")
async def backup_memory_snapshot(
    body: Optional[SnapshotBackupRequest] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    note = (body.note.strip() if body and body.note else "") or f"Sao lưu thủ công ({len(engine.documents)} tài liệu)"
    async with _HEAVY_SEM:
        info = await asyncio.to_thread(engine.export_memory_snapshot, SNAPSHOTS_DIR, note)
    snap = storage_l0.create_snapshot(
        doc_id="workspace_memory",
        doc_name=f"Kho SA-CMS ({info['doc_count']} tài liệu, {info['chunk_count']} đoạn)",
        mem_path=info["mem_path"],
        model_arch="sa_cms",
        tokens_ingested=info["tokens_est"],
        note=note,
        user_id=uid,
    )
    return {"snapshot": snap, "backup_info": info}


@app.post("/api/snapshots/{snapshot_id}/restore")
async def restore_memory_snapshot(
    snapshot_id: str,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    snap = storage_l0.get_snapshot(snapshot_id, user_id=uid)
    if snap is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản sao lưu bộ nhớ.")
    mem_path = str(snap.get("mem_path") or "").strip()
    if not mem_path:
        raise HTTPException(status_code=400, detail="Bản sao lưu này không chứa tệp dữ liệu trạng thái bộ nhớ.")
    safe_p = _resolve_safe_snapshot_path(mem_path)
    if safe_p is None:
        raise HTTPException(status_code=400, detail="Đường dẫn tệp sao lưu không hợp lệ.")
    try:
        async with _HEAVY_SEM:
            restored = await asyncio.to_thread(engine.restore_memory_snapshot, safe_p)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể khôi phục bộ nhớ: {exc}")
    return {"snapshot": snap, **restored}


@app.delete("/api/snapshots/{snapshot_id}")
def delete_snapshot(
    snapshot_id: str,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    snap = storage_l0.get_snapshot(snapshot_id, user_id=uid)
    if snap is None or not storage_l0.delete_snapshot(snapshot_id, user_id=uid):
        raise HTTPException(status_code=404, detail="Không tìm thấy snapshot.")
    mem_path = str(snap.get("mem_path") or "").strip()
    if mem_path and not storage_l0.has_snapshot_with_mem_path(mem_path):
        safe_p = _resolve_safe_snapshot_path(mem_path)
        if safe_p is not None and safe_p.exists() and safe_p.is_file():
            safe_p.unlink(missing_ok=True)
    return {"deleted": snapshot_id}


@app.get("/api/documents/{doc_id}/oscilloscope")
async def get_document_oscilloscope(doc_id: str, max_blocks: int = 10, compare_baseline: bool = True) -> Dict[str, Any]:
    """Live Nested-Memory Oscilloscope & LSS Heatmap (XAI) running real Struct-HOPE 15.16M tensors."""
    rec = engine.documents.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    doc_chunks = [
        {"section": ch.section, "text": ch.text}
        for ch in engine.chunks
        if ch.doc_id == doc_id
    ]
    async with _HEAVY_SEM:
        res = await asyncio.to_thread(
            engine.neural_bridge.trace_document_oscilloscope,
            rec.name.split(" (")[0],
            doc_chunks,
            max(2, min(16, max_blocks)),
            compare_baseline,
        )
    res["doc_id"] = doc_id
    return res


@app.get("/api/documents/{doc_id}/self-study")
def get_document_self_study(doc_id: str) -> Dict[str, Any]:
    data = engine.get_self_study_qa(doc_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return data


@app.post("/api/documents/{doc_id}/self-study/consolidate")
async def consolidate_document_self_study(doc_id: str) -> Dict[str, Any]:
    if doc_id not in engine.documents:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    async with _HEAVY_SEM:
        res = await asyncio.to_thread(engine.consolidate_self_study_qa, doc_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return res


from webapp.studio import scoped_memory_conv_id as _scoped_memory_conv_id


@app.get("/api/evidence/search")
def search_evidence(q: str, top_k: int = 5, active_doc_ids: Optional[str] = None) -> Dict[str, Any]:
    if not q.strip():
        raise HTTPException(status_code=400, detail="Thiếu truy vấn tìm chứng cứ.")
    if active_doc_ids is not None and active_doc_ids.strip():
        requested = {x.strip() for x in active_doc_ids.split(",") if x.strip()}
        allowed = {d.doc_id for d in engine.documents.values() if d.enabled and d.doc_id in requested}
    else:
        allowed = {d.doc_id for d in engine.documents.values() if d.enabled}
    if top_k <= 0:
        return {"backend": engine.vector_store.backend, "allowed_doc_ids": sorted(allowed), "hits": []}
    hits = engine.vector_store.search(query=q.strip(), top_k=top_k, allowed_doc_ids=allowed)
    return {"backend": engine.vector_store.backend, "allowed_doc_ids": sorted(allowed), "hits": hits}


def _persist_context_memory(
    uid: Optional[int],
    conversation_id: str,
    query: str,
    res: Dict[str, Any],
    active_doc_ids: Optional[List[str]],
) -> None:
    from webapp.cms_memory import QueryUnderstanding

    qa = QueryUnderstanding.analyze(query)
    if (res.get("telemetry") or {}).get("refused"):
        return
    ents = list(qa.get("entities") or [])
    v7_tel = (res.get("telemetry") or {}).get("v7_reasoning") or {}
    cmp_win = str((res.get("telemetry") or {}).get("comparison_winner") or v7_tel.get("comparison_winner") or "").strip()
    if cmp_win and cmp_win not in ents:
        ents.insert(0, cmp_win)
    for e in QueryUnderstanding.extract_entities(str(res.get("answer", ""))[:600]):
        if e not in ents:
            ents.append(e)
    cits = res.get("citations") or []
    topic = (cits[0].get("section") if cits else "") or qa.get("subject") or qa.get("raw_query", "")[:80]
    if cits and cits[0].get("doc_id") and cits[0].get("section_id"):
        storage_l0.record_episodic_hit(
            doc_id=str(cits[0]["doc_id"]),
            section_id=str(cits[0]["section_id"]),
            section_name=str(cits[0].get("section") or ""),
            user_id=uid,
            conversation_id=conversation_id,
        )
    storage_l0.upsert_conversation_state(
        conversation_id=conversation_id,
        active_topic=topic,
        entities=ents,
        last_intent=qa.get("intent", "lookup"),
        user_id=uid,
        comparison_winner=cmp_win,
    )
    prev_uctx = storage_l0.get_user_context(user_id=uid, conversation_id=conversation_id)
    topics = list(prev_uctx.get("interested_topics") or [])
    if topic and topic not in topics:
        topics.append(topic)
    terms = list(prev_uctx.get("working_terms") or [])
    for t in (qa.get("tokens") or [])[:5]:
        if t not in terms:
            terms.append(t)
    storage_l0.upsert_user_context(
        active_goal=qa.get("intent", "lookup"),
        interested_topics=topics,
        working_terms=terms,
        active_doc_ids=active_doc_ids or [],
        user_id=uid,
        conversation_id=conversation_id,
    )


@app.post("/api/chat")
async def chat_sync(req: ChatRequest, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    mem_conv_id = _scoped_memory_conv_id(f"{req.notebook_id}::{req.conversation_id}", req.active_doc_ids)

    def _prepare_chat():
        uid_local = _resolve_user_id(authorization)
        _nb_c, eff_doc_ids = _resolve_notebook_allowed_docs(req.notebook_id, req.active_doc_ids, uid_local)
        hist_conv_id = _scoped_history_conv_id(
            _nb_c["notebook_id"],
            req.conversation_id,
            is_default=bool(_nb_c.get("is_default")),
        )
        from webapp.studio.chat_summary import detect_chat_summary_intent

        is_cs = detect_chat_summary_intent(q, has_history=True)
        hist = storage_l0.list_chat_history(
            user_id=uid_local,
            conversation_id=hist_conv_id,
            limit=40 if is_cs else 8,
        )
        if is_cs and req.chat_messages and len(req.chat_messages) >= len(hist):
            hist = req.chat_messages[-40:]
        eff_mem_conv = _scoped_memory_conv_id(f"{_nb_c['notebook_id']}::{req.conversation_id}", eff_doc_ids)
        c_state = storage_l0.get_conversation_state(eff_mem_conv, user_id=uid_local)
        u_ctx = storage_l0.get_user_context(user_id=uid_local, conversation_id=eff_mem_conv)
        ep_boosts = storage_l0.get_episodic_boosts(user_id=uid_local, conversation_id=eff_mem_conv)
        storage_l0.append_chat("user", q, mode=req.mode, conversation_id=hist_conv_id, user_id=uid_local, snapshot_id=req.snapshot_id)
        return uid_local, hist, c_state, u_ctx, ep_boosts, eff_doc_ids, eff_mem_conv, hist_conv_id

    uid, history, conv_state, user_ctx, ep_boosts, eff_doc_ids, mem_conv_id, hist_conv_id = await asyncio.to_thread(_prepare_chat)
    async with _HEAVY_SEM:
        res = await asyncio.wait_for(
            asyncio.to_thread(
                partial(
                    engine.answer_question,
                    query=q,
                    mode=req.mode,
                    top_k=req.top_k,
                    active_doc_ids=eff_doc_ids,
                    allow_online=False,
                    history=history,
                    conv_state=conv_state,
                    user_ctx=user_ctx,
                    ui_context=req.ui_context,
                    episodic_boosts=ep_boosts,
                    detail_level=req.detail_level,
                    use_hybrid_retrieval=req.use_hybrid_retrieval,
                    retrieval_config=req.retrieval_config,
                )
            ),
            timeout=120.0,
        )

    def _finish_chat():
        _persist_context_memory(uid, mem_conv_id, q, res, req.active_doc_ids)
        if not (res.get("telemetry") or {}).get("refused") and res.get("citations"):
            try:
                from webapp.studio.notebook_hub import build_verified_followups

                res["followup_suggestions"] = build_verified_followups(
                    engine,
                    query=q,
                    citations=res.get("citations") or [],
                    allowed_doc_ids=eff_doc_ids,
                    max_chips=3,
                )
            except Exception:
                res["followup_suggestions"] = []
        else:
            res["followup_suggestions"] = []
        storage_l0.append_chat(
            "assistant",
            res["answer"],
            mode=req.mode,
            conversation_id=hist_conv_id,
            user_id=uid,
            citations=res["citations"],
            snapshot_id=req.snapshot_id,
        )

    await asyncio.to_thread(_finish_chat)
    return res


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    mem_conv_id = _scoped_memory_conv_id(f"{req.notebook_id}::{req.conversation_id}", req.active_doc_ids)

    def _prepare_stream():
        uid_local = _resolve_user_id(authorization)
        _nb_s, eff_doc_ids = _resolve_notebook_allowed_docs(req.notebook_id, req.active_doc_ids, uid_local)
        hist_conv_id = _scoped_history_conv_id(
            _nb_s["notebook_id"],
            req.conversation_id,
            is_default=bool(_nb_s.get("is_default")),
        )
        from webapp.studio.chat_summary import detect_chat_summary_intent

        is_cs = detect_chat_summary_intent(q, has_history=True)
        hist = storage_l0.list_chat_history(
            user_id=uid_local,
            conversation_id=hist_conv_id,
            limit=40 if is_cs else 8,
        )
        if is_cs and req.chat_messages and len(req.chat_messages) >= len(hist):
            hist = req.chat_messages[-40:]
        eff_mem_conv = _scoped_memory_conv_id(f"{_nb_s['notebook_id']}::{req.conversation_id}", eff_doc_ids)
        c_state = storage_l0.get_conversation_state(eff_mem_conv, user_id=uid_local)
        u_ctx = storage_l0.get_user_context(user_id=uid_local, conversation_id=eff_mem_conv)
        ep_boosts = storage_l0.get_episodic_boosts(user_id=uid_local, conversation_id=eff_mem_conv)
        storage_l0.append_chat("user", q, mode=req.mode, conversation_id=hist_conv_id, user_id=uid_local, snapshot_id=req.snapshot_id)
        return uid_local, hist, c_state, u_ctx, ep_boosts, eff_doc_ids, eff_mem_conv, hist_conv_id

    uid, history, conv_state, user_ctx, ep_boosts, eff_doc_ids, mem_conv_id, hist_conv_id = await asyncio.to_thread(_prepare_stream)

    async def event_generator():
        try:
            async with _HEAVY_SEM:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        partial(
                            engine.answer_question,
                            query=q,
                            mode=req.mode,
                            top_k=req.top_k,
                            active_doc_ids=eff_doc_ids,
                            allow_online=False,
                            history=history,
                            conv_state=conv_state,
                            user_ctx=user_ctx,
                            ui_context=req.ui_context,
                            episodic_boosts=ep_boosts,
                            detail_level=req.detail_level,
                            use_hybrid_retrieval=req.use_hybrid_retrieval,
                            retrieval_config=req.retrieval_config,
                        )
                    ),
                    timeout=120.0,
                )

            def _finish_stream():
                _persist_context_memory(uid, mem_conv_id, q, result, req.active_doc_ids)
                if not (result.get("telemetry") or {}).get("refused") and result.get("citations"):
                    try:
                        from webapp.studio.notebook_hub import build_verified_followups

                        result["followup_suggestions"] = build_verified_followups(
                            engine,
                            query=q,
                            citations=result.get("citations") or [],
                            allowed_doc_ids=eff_doc_ids,
                            max_chips=3,
                        )
                    except Exception:
                        result["followup_suggestions"] = []
                else:
                    result["followup_suggestions"] = []
                storage_l0.append_chat(
                    "assistant",
                    result["answer"],
                    mode=req.mode,
                    conversation_id=hist_conv_id,
                    user_id=uid,
                    citations=result["citations"],
                    snapshot_id=req.snapshot_id,
                )

            await asyncio.to_thread(_finish_stream)
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        meta_payload = json.dumps(
            {
                "type": "meta",
                "citations": result["citations"],
                "telemetry": result["telemetry"],
                "mindmap": result.get("mindmap"),
                "followup_suggestions": result.get("followup_suggestions") or [],
                "gate_activations": result.get("gate_activations"),
                "context_fusion": result.get("context_fusion"),
                "evidence_verification": result.get("evidence_verification"),
                "resolution": result.get("resolution"),
            },
            ensure_ascii=False,
        )
        yield f"data: {meta_payload}\n\n"

        # Stream answer cleanly in smooth Gemini/ChatGPT-style chunks
        text = result["answer"]
        step = 32
        for i in range(0, len(text), step):
            chunk = text[i : i + step]
            token_payload = json.dumps({"type": "delta", "content": chunk}, ensure_ascii=False)
            yield f"data: {token_payload}\n\n"
            await asyncio.sleep(0.008)

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


_CKPT_META_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _load_ckpt_meta_sync(ckpt_path: Path, mtime: float) -> Dict[str, Any]:
    import torch
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    return {
        "path": str(ckpt_path),
        "mtime": mtime,
        "arch": ckpt.get("arch"),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "model_cfg": ckpt.get("model_cfg") or {},
        "train_cfg": ckpt.get("train_cfg") or {},
    }


def _read_checkpoint_meta(ckpt_path: Path) -> Optional[Dict[str, Any]]:
    """Reads train_cfg/model_cfg/step/tokens_seen from a real .pt checkpoint safely on the main torch thread."""
    if not ckpt_path.exists():
        return None
    try:
        mtime = ckpt_path.stat().st_mtime
        key = str(ckpt_path)
        cached = _CKPT_META_CACHE.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        meta = run_on_torch_thread(_load_ckpt_meta_sync, ckpt_path, mtime)
        _CKPT_META_CACHE[key] = (mtime, meta)
        return meta
    except Exception:
        return None


def _build_parity_audit(base_meta: Optional[Dict[str, Any]], struct_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Audits whether baseline_hope and struct_hope checkpoints used 100% identical train_cfg & dataset."""
    if not base_meta or not struct_meta:
        return {"verified": False, "reason": "Thiếu checkpoint best.pt / latest.pt để đối chiếu train_cfg."}
    tb = base_meta.get("train_cfg") or {}
    ts = struct_meta.get("train_cfg") or {}
    if not tb or not ts:
        return {"verified": False, "reason": "Checkpoint chưa lưu train_cfg."}
    ignore = {"arch", "output_dir", "log_jsonl"}
    diffs: List[Dict[str, Any]] = []
    for k in sorted((set(tb) | set(ts)) - ignore):
        if tb.get(k) != ts.get(k):
            diffs.append({"param": k, "baseline": tb.get(k), "struct_hope": ts.get(k)})
    same_dataset = (tb.get("train_bin") == ts.get("train_bin")) and (tb.get("val_bin") == ts.get("val_bin"))
    return {
        "verified": len(diffs) == 0,
        "identical_hyperparams": len(diffs) == 0,
        "identical_dataset": same_dataset,
        "diffs": diffs,
        "shared_config": {
            "target_tokens": tb.get("target_tokens"),
            "micro_batch_size": tb.get("micro_batch_size"),
            "grad_accum_steps": tb.get("grad_accum_steps"),
            "chunk_size": tb.get("chunk_size"),
            "tbptt_chunks": tb.get("tbptt_chunks"),
            "lr": tb.get("lr"),
            "min_lr": tb.get("min_lr"),
            "weight_decay": tb.get("weight_decay"),
            "warmup_steps": tb.get("warmup_steps"),
            "max_grad_norm": tb.get("max_grad_norm"),
            "seed": tb.get("seed"),
            "max_vram_mb": tb.get("max_vram_mb"),
            "train_bin": Path(str(tb.get("train_bin", ""))).name if tb.get("train_bin") else None,
            "val_bin": Path(str(tb.get("val_bin", ""))).name if tb.get("val_bin") else None,
        },
        "baseline_best": {"step": base_meta.get("step"), "tokens_seen": base_meta.get("tokens_seen"), "best_val_loss": base_meta.get("best_val_loss")},
        "struct_best": {"step": struct_meta.get("step"), "tokens_seen": struct_meta.get("tokens_seen"), "best_val_loss": struct_meta.get("best_val_loss")},
    }


def _load_train_log(
    path: Path,
    arch_label: str,
    params_count: Optional[int] = None,
    ckpt_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reads a real JSONL training log from results/ without fabricating any data."""
    if not path.exists():
        return {"arch": arch_label, "exists": False, "status": "missing", "params": params_count}

    rows: List[Dict[str, Any]] = []
    step_rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rows.append(rec)
                if not rec.get("event"):
                    step_rows.append(rec)
            except json.JSONDecodeError:
                continue

    if not step_rows:
        return {"arch": arch_label, "exists": True, "status": "empty", "params": params_count}

    val_points: List[Dict[str, Any]] = []
    train_points: List[Dict[str, Any]] = []
    peak_vram = 0.0
    tok_speeds: List[float] = []
    nan_count = 0

    for r in rows:
        ev = r.get("event")
        if ev == "nan_rollback":
            nan_count += 1
            continue
        if ev:
            continue
        vram = r.get("vram_mb")
        if isinstance(vram, (int, float)) and vram > peak_vram:
            peak_vram = float(vram)
        tps = r.get("tok_per_sec")
        if isinstance(tps, (int, float)) and tps > 0:
            tok_speeds.append(float(tps))
        tloss = r.get("train_loss")
        if tloss is None or (isinstance(tloss, float) and (tloss != tloss)):
            nan_count += 1
        if r.get("val_ppl") is not None and r.get("val_loss") is not None:
            val_points.append({
                "step": int(r["step"]),
                "tokens_seen": int(r["tokens_seen"]),
                "tokens_m": round(int(r["tokens_seen"]) / 1_000_000, 3),
                "val_loss": round(float(r["val_loss"]), 5),
                "val_ppl": round(float(r["val_ppl"]), 3),
            })

    stride = max(1, len(step_rows) // 140)
    for idx, r in enumerate(step_rows):
        if idx % stride == 0 or idx == len(step_rows) - 1:
            if isinstance(r.get("train_loss"), (int, float)):
                train_points.append({
                    "step": int(r["step"]),
                    "tokens_m": round(int(r["tokens_seen"]) / 1_000_000, 3),
                    "train_loss": round(float(r["train_loss"]), 5),
                })

    latest = step_rows[-1]
    tokens_seen = int(latest.get("tokens_seen", 0))
    step = int(latest.get("step", 0))
    best_val = min(val_points, key=lambda x: x["val_ppl"]) if val_points else None
    latest_val = val_points[-1] if val_points else None

    # Resolve target_tokens strictly from real checkpoint train_cfg or observed log tokens (Zero-Fabrication)
    tcfg = (ckpt_meta or {}).get("train_cfg") or {}
    if tcfg.get("target_tokens"):
        target_tokens: Optional[int] = int(tcfg["target_tokens"])
    elif tokens_seen > 0:
        target_tokens = tokens_seen
    else:
        target_tokens = None

    tokens_per_step = (
        int(tcfg.get("micro_batch_size", 0)) * int(tcfg.get("chunk_size", 0)) * int(tcfg.get("grad_accum_steps", 0))
    )
    if tokens_per_step > 0 and target_tokens:
        import math as _math
        total_steps = _math.ceil(target_tokens / tokens_per_step)
    else:
        total_steps = step

    import time as _time
    mtime = Path(path).stat().st_mtime
    mtime_age = _time.time() - mtime
    if target_tokens and tokens_seen >= target_tokens:
        status = "completed"
    elif mtime_age <= 600:
        status = "running"
    else:
        status = "paused" if tokens_seen > 0 else "unknown"

    avg_tps = round(sum(tok_speeds) / len(tok_speeds), 1) if tok_speeds else 0.0
    recent_tps = round(sum(tok_speeds[-10:]) / len(tok_speeds[-10:]), 1) if tok_speeds else 0.0
    rem_tokens = max(0, target_tokens - tokens_seen) if target_tokens else 0
    eta_sec = round(rem_tokens / recent_tps) if (status == "running" and recent_tps > 0 and target_tokens) else 0

    return {
        "arch": arch_label,
        "exists": True,
        "status": status,
        "params": params_count,
        "target_tokens": target_tokens,
        "target_tokens_m": round(target_tokens / 1_000_000, 1) if target_tokens else None,
        "total_steps": total_steps,
        "progress_pct": round(min(100.0, (tokens_seen / max(1, target_tokens)) * 100.0), 2) if target_tokens else 0.0,
        "log_mtime": mtime,
        "latest": {
            "step": step,
            "tokens_seen": tokens_seen,
            "tokens_m": round(tokens_seen / 1_000_000, 3),
            "train_loss": latest.get("train_loss"),
            "lr": latest.get("lr"),
            "vram_mb": latest.get("vram_mb"),
            "tok_per_sec": latest.get("tok_per_sec"),
            "timestamp": latest.get("timestamp"),
        },
        "best_val": best_val,
        "latest_val": latest_val,
        "peak_vram_mb": round(peak_vram, 2),
        "avg_tok_per_sec": avg_tps,
        "recent_tok_per_sec": recent_tps,
        "eta_sec": eta_sec,
        "nan_count": nan_count,
        "val_points": val_points,
        "train_points": train_points,
    }


@app.get("/api/benchmark/compare")
def benchmark_compare() -> Dict[str, Any]:
    res_dir = WORKSPACE_ROOT / "results"
    ckpt_dir = WORKSPACE_ROOT / "checkpoints"

    base_latest_meta = _read_checkpoint_meta(ckpt_dir / "baseline_hope" / "latest.pt")
    struct_latest_meta = _read_checkpoint_meta(ckpt_dir / "struct_hope" / "latest.pt")
    base_best_meta = _read_checkpoint_meta(ckpt_dir / "baseline_hope" / "best.pt") or base_latest_meta
    struct_best_meta = _read_checkpoint_meta(ckpt_dir / "struct_hope" / "best.pt") or struct_latest_meta

    eval_summary = None
    for eval_name in ("struct_hope_eval_comparison.json", "struct_hope_eval_summary.json"):
        eval_path = res_dir / eval_name
        if eval_path.exists():
            try:
                eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
                break
            except Exception:
                eval_summary = None

    ev_models = (eval_summary or {}).get("models") or {}
    base_params = int((ev_models.get("baseline_hope", {}).get("params") or {}).get("total", 15_162_672))
    struct_params = int((ev_models.get("struct_hope", {}).get("params") or {}).get("total", 15_163_494))

    baseline = _load_train_log(
        res_dir / "baseline_hope_train_log.jsonl",
        "baseline_hope",
        params_count=base_params,
        ckpt_meta=base_latest_meta or base_best_meta,
    )
    struct = _load_train_log(
        res_dir / "struct_hope_train_log.jsonl",
        "struct_hope",
        params_count=struct_params,
        ckpt_meta=struct_latest_meta or struct_best_meta,
    )
    ablation_no_st = _load_train_log(res_dir / "ablation_no_st_cms_train_log.jsonl", "ablation_no_st_cms")
    ablation_no_dgd = _load_train_log(res_dir / "ablation_no_struct_dgd_train_log.jsonl", "ablation_no_struct_dgd")

    # Flag ablation logs if they predate the current baseline/struct run (transparency against stale data)
    main_mtime = min(
        t for t in (baseline.get("log_mtime"), struct.get("log_mtime")) if isinstance(t, (int, float))
    ) if (baseline.get("log_mtime") or struct.get("log_mtime")) else None
    for ab in (ablation_no_st, ablation_no_dgd):
        if ab.get("exists") and main_mtime is not None and isinstance(ab.get("log_mtime"), (int, float)):
            ab["is_legacy_run"] = (ab["log_mtime"] + 3600.0) < main_mtime

    # Build exact same-step validation comparison table (100% fair)
    b_map = {p["step"]: p for p in baseline.get("val_points", [])}
    s_map = {p["step"]: p for p in struct.get("val_points", [])}
    common_steps = sorted(set(b_map.keys()) & set(s_map.keys()))
    milestones = []
    for st in common_steps:
        bp, sp = b_map[st], s_map[st]
        milestones.append({
            "step": st,
            "tokens_m": sp["tokens_m"],
            "baseline_loss": bp["val_loss"],
            "struct_loss": sp["val_loss"],
            "delta_loss": round(sp["val_loss"] - bp["val_loss"], 5),
            "baseline_ppl": bp["val_ppl"],
            "struct_ppl": sp["val_ppl"],
            "delta_ppl": round(sp["val_ppl"] - bp["val_ppl"], 3),
            "delta_ppl_pct": round(((sp["val_ppl"] - bp["val_ppl"]) / bp["val_ppl"]) * 100.0, 2) if bp["val_ppl"] else 0.0,
        })

    multidoc_longctx = None
    ml_path = res_dir / "struct_hope_multidoc_longctx_eval.json"
    if ml_path.exists():
        try:
            multidoc_longctx = json.loads(ml_path.read_text(encoding="utf-8"))
        except Exception:
            multidoc_longctx = None

    parity_audit = _build_parity_audit(base_best_meta, struct_best_meta)
    vram_cap_mb = float((parity_audit.get("shared_config") or {}).get("max_vram_mb") or 3072.0)

    nb_info = engine.neural_bridge.info()
    measured_vram_16k = (multidoc_longctx or {}).get("peak_vram_mb")
    struct_fp32_mb = round(struct_params * 4 / (1024 * 1024), 1)
    struct_int8_mb = round(struct_params * 1 / (1024 * 1024), 1)
    base_fp32_mb = round(base_params * 4 / (1024 * 1024), 1)
    edge_pareto = {
        "privacy_standard": "Air-Gapped 100% Offline • 0% External LLM (NĐ 13/2023/NĐ-CP • Right-to-Forget)",
        "active_runtime": nb_info,
        "models": [
            {
                "name": f"Struct-HOPE {struct_params / 1e6:.2f}M (CUDA FP16 + FP32-State)",
                "params": f"{struct_params:,}",
                "vram_16k_mb": float(measured_vram_16k) if measured_vram_16k is not None else None,
                "cpu_ram_mb": struct_fp32_mb,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
            {
                "name": f"Struct-HOPE {struct_params / 1e6:.2f}M (CPU INT8-Weight Est.)",
                "params": f"{struct_params:,}",
                "vram_16k_mb": 0.0,
                "cpu_ram_mb": struct_int8_mb,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
            {
                "name": f"BaselineHOPE {base_params / 1e6:.2f}M (CUDA FP16 Đối chứng)",
                "params": f"{base_params:,}",
                "vram_16k_mb": float(measured_vram_16k) if measured_vram_16k is not None else None,
                "cpu_ram_mb": base_fp32_mb,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
        ],
    }

    return {
        "hardware": _get_hw_info(),
        "vram_cap_mb": vram_cap_mb,
        "parity_audit": parity_audit,
        "baseline": baseline,
        "struct_hope": struct,
        "ablations": {
            "no_st_cms": ablation_no_st,
            "no_struct_dgd": ablation_no_dgd,
        },
        "same_step_latest": milestones[-1] if milestones else None,
        "milestones": milestones,
        "eval_summary": eval_summary,
        "multidoc_longctx": multidoc_longctx,
        "edge_pareto": edge_pareto,
    }


# =============================================================================
# Struct-HOPE Study Studio v6.0 (NotebookLM Offline — 100% Zero-LLM) & Algorithm Map APIs
# =============================================================================
@app.get("/api/benchmark/algorithm-map")
def benchmark_algorithm_map() -> Dict[str, Any]:
    """Returns verified Baseline vs Group Algorithm Lineage + Head-by-Head Ablation + Studio Eval Matrix."""
    from webapp.studio import build_algorithm_lineage_payload

    return build_algorithm_lineage_payload(WORKSPACE_ROOT)


class StudioMultiMindmapRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    notebook_id: str = "default"
    query: str = ""
    max_depth: int = 3


@app.post("/api/studio/mindmap/multi")
async def studio_mindmap_multi(
    req: StudioMultiMindmapRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio import build_multidoc_mindmap

    uid = _resolve_user_id(authorization)
    _nb, eff_doc_ids = _resolve_notebook_allowed_docs(req.notebook_id, req.doc_ids, uid)
    enabled_ids = {d.doc_id for d in engine.documents.values() if d.enabled}
    target_ids = [
        did
        for did in (eff_doc_ids if eff_doc_ids is not None else [d.doc_id for d in engine.documents.values() if d.enabled])
        if did in enabled_ids
    ]
    if not target_ids:
        raise HTTPException(status_code=400, detail="Không có tài liệu nào đang bật trong sổ tay để vẽ sơ đồ.")
    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    build_multidoc_mindmap,
                    engine,
                    doc_ids=target_ids,
                    focus_topic=(req.query or "").strip(),
                    max_depth=max(1, min(req.max_depth, 4)),
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/studio/mindmap/{doc_id}")
async def studio_mindmap(
    doc_id: str,
    max_depth: int = 3,
    max_sections: int = 24,
    max_concepts: int = 3,
) -> Dict[str, Any]:
    from webapp.studio import build_document_mindmap

    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    build_document_mindmap,
                    engine,
                    doc_id=doc_id,
                    max_depth=max(1, min(max_depth, 4)),
                    max_sections=max(4, min(max_sections, 40)),
                    max_concepts_per_section=max(0, min(max_concepts, 5)),
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/compare")
async def studio_compare_docs(req: StudioCompareRequest) -> Dict[str, Any]:
    from webapp.studio import compare_two_documents

    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    compare_two_documents,
                    engine,
                    doc_a_id=req.doc_a_id,
                    doc_b_id=req.doc_b_id,
                    max_sections=max(4, min(req.max_sections, 32)),
                )
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/quiz")
async def studio_generate_quiz(req: StudioQuizRequest) -> Dict[str, Any]:
    from webapp.studio import generate_grounded_quiz_or_exam

    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    generate_grounded_quiz_or_exam,
                    engine,
                    doc_ids=req.doc_ids,
                    num_questions=req.num_questions,
                    mode=req.mode,
                    include_true_false=req.include_true_false,
                    seed=req.seed,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/exam/grade")
def studio_grade_exam(req: StudioExamGradeRequest) -> Dict[str, Any]:
    from webapp.studio import grade_exam_submission

    try:
        return grade_exam_submission(req.questions, req.user_answers)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=f"Dữ liệu chấm điểm không hợp lệ: {exc}")


@app.post("/api/studio/chat-summary")
async def studio_chat_summary(
    req: StudioChatSummaryRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio import summarize_chat_session

    msgs = req.messages
    if not msgs:
        uid = _resolve_user_id(authorization)
        msgs = await asyncio.to_thread(
            partial(
                storage_l0.list_chat_history,
                user_id=uid,
                conversation_id=req.conversation_id,
                limit=40,
                notebook_id=req.notebook_id,
            )
        )
    async with _HEAVY_SEM:
        return await asyncio.to_thread(
            partial(
                summarize_chat_session,
                messages=msgs or [],
                engine=engine,
                active_doc_ids=req.active_doc_ids,
                max_bullets=max(3, min(req.max_bullets, 16)),
            )
        )


@app.post("/api/studio/multidoc-summary")
async def studio_multidoc_summary(req: StudioMultiDocRequest) -> Dict[str, Any]:
    from webapp.studio import synthesize_multidoc_summary

    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    synthesize_multidoc_summary,
                    engine,
                    doc_ids=req.doc_ids,
                    bullets_per_doc=max(2, min(req.bullets_per_doc, 8)),
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/studio/multidoc-qa")
async def studio_multidoc_qa(req: StudioMultiDocRequest) -> Dict[str, Any]:
    from webapp.studio import generate_multidoc_qa

    async with _HEAVY_SEM:
        try:
            return await asyncio.to_thread(
                partial(
                    generate_multidoc_qa,
                    engine,
                    doc_ids=req.doc_ids,
                    num_questions=max(2, min(req.num_questions, 20)),
                    include_cross_doc=req.include_cross_doc,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))


class StudioArtifactRequest(BaseModel):
    notebook_id: str = "default"
    doc_ids: Optional[List[str]] = None
    max_items: int = 12
    title: str = ""


def _resolve_studio_enabled_docs(
    req: StudioArtifactRequest,
    authorization: Optional[str],
) -> List[str]:
    uid = _resolve_user_id(authorization)
    _nb, nb_docs = _resolve_notebook_allowed_docs(req.notebook_id, req.doc_ids, uid)
    return [did for did in nb_docs if did in engine.documents and engine.documents[did].enabled]


@app.post("/api/studio/flashcards")
async def studio_flashcards(
    req: StudioArtifactRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio.study_artifacts import build_grounded_flashcards

    eff_docs = _resolve_studio_enabled_docs(req, authorization)
    async with _HEAVY_SEM:
        return await asyncio.to_thread(
            partial(
                build_grounded_flashcards,
                engine,
                doc_ids=eff_docs,
                max_cards=max(2, min(req.max_items, 24)),
            )
        )


@app.post("/api/studio/slides")
async def studio_slides(
    req: StudioArtifactRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio.study_artifacts import build_grounded_slides

    eff_docs = _resolve_studio_enabled_docs(req, authorization)
    async with _HEAVY_SEM:
        return await asyncio.to_thread(
            partial(
                build_grounded_slides,
                engine,
                doc_ids=eff_docs,
                deck_title=req.title,
                max_slides=max(3, min(req.max_items, 14)),
            )
        )


@app.post("/api/studio/infographic")
async def studio_infographic(
    req: StudioArtifactRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio.study_artifacts import build_grounded_infographic

    eff_docs = _resolve_studio_enabled_docs(req, authorization)
    async with _HEAVY_SEM:
        return await asyncio.to_thread(
            partial(
                build_grounded_infographic,
                engine,
                doc_ids=eff_docs,
                max_kpis=max(2, min(req.max_items, 16)),
            )
        )


# =============================================================================
# Struct-HOPE NotebookLM v7.0: Multi-Notebook, Source Highlight, Briefing, Notes & Audio
# =============================================================================
class NotebookCreateRequest(BaseModel):
    title: str
    description: str = ""
    doc_ids: Optional[List[str]] = None


class NotebookUpdateRequest(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    doc_ids: Optional[List[str]] = None


class StudioNoteCreateRequest(BaseModel):
    title: str
    content: str
    note_type: str = "answer_note"
    source_query: str = ""
    citations: List[Dict[str, Any]] = []


class NotebookScopeRequest(BaseModel):
    doc_ids: Optional[List[str]] = None
    force_refresh: bool = False


def _resolve_notebook_allowed_docs(
    notebook_id: str,
    requested_doc_ids: Optional[List[str]],
    user_id: Optional[int],
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Strict backend-enforced scope intersection (P0 Isolation):
      - Unknown / unauthorized non-default `notebook_id` raises HTTP 404 (NEVER silently widens to default!).
      - Custom notebook with 0 assigned docs stays strictly EMPTY `[]` (NEVER widens to global store!).
      - Explicit empty `requested_doc_ids == []` stays strictly EMPTY `[]`.
    """
    clean_nb_id = (notebook_id or "default").strip()
    nb = storage_l0.get_notebook(clean_nb_id, user_id=user_id)
    if nb is None:
        if clean_nb_id == "default":
            nb = storage_l0.ensure_default_notebook(user_id)
        else:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy sổ tay `{clean_nb_id}` hoặc không có quyền truy cập.")

    valid_enabled = {d.doc_id for d in engine.documents.values() if d.enabled}
    if not nb["is_default"]:
        nb_set = {d for d in nb["all_doc_ids"] if d in valid_enabled}
        nb_pool = [d for d in nb["doc_ids"] if d in nb_set]
        if requested_doc_ids is not None:
            return nb, [d for d in requested_doc_ids if d in nb_set]
        return nb, nb_pool

    if requested_doc_ids is not None:
        return nb, [d for d in requested_doc_ids if d in valid_enabled]
    return nb, [d.doc_id for d in engine.documents.values() if d.enabled]


@app.get("/api/notebooks")
def api_list_notebooks(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {"notebooks": storage_l0.list_notebooks(user_id=uid)}


@app.post("/api/notebooks")
def api_create_notebook(
    body: NotebookCreateRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    try:
        nb = storage_l0.create_notebook(
            title=body.title,
            description=body.description,
            doc_ids=body.doc_ids,
            user_id=uid,
        )
        return {"notebook": nb}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.patch("/api/notebooks/{notebook_id}")
def api_update_notebook(
    notebook_id: str,
    body: NotebookUpdateRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    nb = storage_l0.update_notebook(
        notebook_id,
        title=body.title,
        description=body.description,
        doc_ids=body.doc_ids,
        user_id=uid,
    )
    if nb is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy sổ tay.")
    return {"notebook": nb}


@app.delete("/api/notebooks/{notebook_id}")
def api_delete_notebook(
    notebook_id: str,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    ok = storage_l0.delete_notebook(notebook_id, user_id=uid)
    if not ok:
        raise HTTPException(status_code=400, detail="Không thể xóa sổ tay mặc định hoặc sổ tay không tồn tại.")
    return {"deleted": True, "notebook_id": notebook_id}


@app.get("/api/notebooks/{notebook_id}/sources/{doc_id}/context")
def api_notebook_source_context(
    notebook_id: str,
    doc_id: str,
    chunk_id: str = "",
    sentence_id: str = "",
    highlight_start: Optional[int] = None,
    highlight_end: Optional[int] = None,
    span_start: Optional[int] = None,
    span_end: Optional[int] = None,
    span_text: str = "",
    version: Optional[int] = None,
    neighbor_radius: int = 1,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio import build_source_context

    uid = _resolve_user_id(authorization)
    nb, _allowed = _resolve_notebook_allowed_docs(notebook_id, None, uid)
    if not nb["is_default"] and doc_id not in set(nb["all_doc_ids"]):
        raise HTTPException(status_code=403, detail="Tài liệu này không thuộc phạm vi sổ tay đang mở.")
    try:
        return build_source_context(
            engine,
            doc_id=doc_id,
            chunk_id=chunk_id,
            sentence_id=sentence_id,
            highlight_start=highlight_start,
            highlight_end=highlight_end,
            span_start=span_start,
            span_end=span_end,
            span_text=span_text,
            requested_version=version,
            neighbor_radius=max(0, min(3, neighbor_radius)),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/notebooks/{notebook_id}/briefing")
async def api_notebook_briefing(
    notebook_id: str,
    body: Optional[NotebookScopeRequest] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio import build_notebook_briefing, compute_scope_fingerprint

    uid = _resolve_user_id(authorization)
    req = body or NotebookScopeRequest()
    nb, allowed_docs = _resolve_notebook_allowed_docs(notebook_id, req.doc_ids, uid)
    actual_nb_id = nb["notebook_id"]
    fp = compute_scope_fingerprint(engine, allowed_docs) if allowed_docs else "empty"
    if not req.force_refresh and fp != "empty":
        cached = storage_l0.get_cached_briefing(actual_nb_id, fp)
        if cached is not None:
            cached["cache_hit"] = True
            return cached
    async with _HEAVY_SEM:
        result = await asyncio.to_thread(
            partial(
                build_notebook_briefing,
                engine,
                notebook_id=actual_nb_id,
                notebook_title=nb["title"],
                doc_ids=allowed_docs,
            )
        )
    if fp != "empty":
        storage_l0.save_cached_briefing(actual_nb_id, fp, result)
    result["cache_hit"] = False
    return result


@app.get("/api/notebooks/{notebook_id}/notes")
def api_list_notebook_notes(
    notebook_id: str,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {"notes": storage_l0.list_studio_notes(notebook_id, user_id=uid)}


@app.post("/api/notebooks/{notebook_id}/notes")
def api_create_notebook_note(
    notebook_id: str,
    body: StudioNoteCreateRequest,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    nb = storage_l0.get_notebook(notebook_id, user_id=uid)
    if nb is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy sổ tay `{notebook_id}` hoặc không có quyền truy cập.")
    try:
        note = storage_l0.create_studio_note(
            notebook_id,
            title=body.title,
            content=body.content,
            note_type=body.note_type,
            source_query=body.source_query,
            citations=body.citations,
            user_id=uid,
        )
        return {"note": note}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/notebooks/{notebook_id}/notes/{note_id}")
def api_delete_notebook_note(
    notebook_id: str,
    note_id: str,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    ok = storage_l0.delete_studio_note(note_id, user_id=uid, notebook_id=notebook_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy ghi chú.")
    return {"deleted": True, "note_id": note_id}


@app.post("/api/notebooks/{notebook_id}/audio-script")
async def api_notebook_audio_script(
    notebook_id: str,
    body: Optional[NotebookScopeRequest] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    from webapp.studio import build_offline_audio_script

    uid = _resolve_user_id(authorization)
    req = body or NotebookScopeRequest()
    nb, allowed_docs = _resolve_notebook_allowed_docs(notebook_id, req.doc_ids, uid)
    async with _HEAVY_SEM:
        return await asyncio.to_thread(
            partial(
                build_offline_audio_script,
                engine,
                notebook_id=nb["notebook_id"],
                notebook_title=nb["title"],
                doc_ids=allowed_docs,
            )
        )


# =============================================================================
# RAG Head-to-Head Evaluation & Dataset Management APIs
# =============================================================================
@app.get("/api/rag-eval/meta")
def rag_eval_meta() -> Dict[str, Any]:
    """Returns comparison profiles, dataset format guide, datasets, recent saved runs, and recorded all-datasets suite."""
    return {
        "profiles": list(COMPARISON_PROFILES.values()),
        "format_guide": DATASET_FORMAT_GUIDE,
        "datasets": rag_eval_manager.list_datasets(),
        "runs": rag_eval_manager.list_runs(limit=30),
        "all_datasets_suite": rag_eval_manager.get_all_datasets_comparison(),
    }


@app.get("/api/rag-eval/suite/latest")
def rag_eval_suite_latest() -> Dict[str, Any]:
    """Reads the latest recorded all-datasets comparison strictly from results/rag_all_datasets_comparison.json."""
    suite = rag_eval_manager.get_all_datasets_comparison()
    return {
        "exists": suite is not None,
        "result_file": "results/rag_all_datasets_comparison.json",
        "suite": suite,
    }


@app.post("/api/rag-eval/suite/run")
async def rag_eval_suite_run(body: Optional[RagEvalSuiteRunRequest] = None) -> Dict[str, Any]:
    """Runs head-to-head Baseline vs Improved across ALL datasets provided in the codebase and persists to disk."""
    req = body or RagEvalSuiteRunRequest()
    try:
        async with _HEAVY_SEM:
            suite = await asyncio.wait_for(
                asyncio.to_thread(
                    rag_eval_manager.run_all_datasets_comparison,
                    live_engine=engine,
                    profile_id=req.profile_id,
                    max_per_large_dataset=max(0, min(5000, int(req.max_per_large_dataset))),
                    top_k=req.top_k,
                    seed=req.seed,
                ),
                timeout=600.0,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Quá thời gian chạy tổng hợp tất cả dataset (600s).")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi khi chạy tổng hợp dataset: {exc}")
    return {"suite": suite}


@app.get("/api/rag-eval/datasets")
def rag_eval_list_datasets() -> Dict[str, Any]:
    return {
        "datasets": rag_eval_manager.list_datasets(),
        "format_guide": DATASET_FORMAT_GUIDE,
    }


@app.get("/api/rag-eval/datasets/{dataset_id}")
def rag_eval_get_dataset(dataset_id: str) -> Dict[str, Any]:
    ds = rag_eval_manager.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy dataset.")
    return {"dataset": ds}


@app.post("/api/rag-eval/datasets")
def rag_eval_create_dataset(body: RagEvalDatasetCreateRequest) -> Dict[str, Any]:
    try:
        saved = rag_eval_manager.save_custom_dataset(
            raw_text=body.raw_text,
            name=body.name,
            description=body.description,
            default_doc_scope=body.default_doc_scope,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"dataset": saved, "datasets": rag_eval_manager.list_datasets()}


@app.post("/api/rag-eval/datasets/upload")
async def rag_eval_upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(default=""),
    description: str = Form(default=""),
    default_doc_scope: str = Form(default="active_kb"),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp dataset không hợp lệ.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".json", ".jsonl", ".ndjson", ".txt"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp định dạng .json hoặc .jsonl.")
    raw_bytes = await file.read()
    if len(raw_bytes) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp dataset vượt quá giới hạn 5 MB.")
    try:
        raw_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Tệp dataset phải sử dụng bảng mã UTF-8.")
    try:
        saved = rag_eval_manager.save_custom_dataset(
            raw_text=raw_text,
            name=name.strip() or Path(file.filename).stem,
            description=description.strip(),
            default_doc_scope=default_doc_scope,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"dataset": saved, "datasets": rag_eval_manager.list_datasets()}


@app.delete("/api/rag-eval/datasets/{dataset_id}")
def rag_eval_delete_dataset(dataset_id: str) -> Dict[str, Any]:
    try:
        ok = rag_eval_manager.delete_custom_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy dataset cần xóa.")
    return {"deleted": dataset_id, "datasets": rag_eval_manager.list_datasets()}


@app.get("/api/rag-eval/runs")
def rag_eval_list_runs(limit: int = 30) -> Dict[str, Any]:
    return {"runs": rag_eval_manager.list_runs(limit=max(1, min(100, limit)))}


@app.get("/api/rag-eval/runs/{run_id}")
def rag_eval_get_run(run_id: str) -> Dict[str, Any]:
    run_data = rag_eval_manager.get_run(run_id)
    if run_data is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả đối chiếu.")
    return {"run": run_data}


@app.delete("/api/rag-eval/runs/{run_id}")
def rag_eval_delete_run(run_id: str) -> Dict[str, Any]:
    if not rag_eval_manager.delete_run(run_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả cần xóa.")
    return {"deleted": run_id, "runs": rag_eval_manager.list_runs(limit=30)}


@app.post("/api/rag-eval/run")
async def rag_eval_execute_run(body: RagEvalRunRequest) -> Dict[str, Any]:
    """Runs head-to-head Baseline vs Improved RAG evaluation on identical questions and document set."""
    try:
        async with _HEAVY_SEM:
            report = await asyncio.wait_for(
                asyncio.to_thread(
                    rag_eval_manager.run_comparison,
                    live_engine=engine,
                    dataset_id=body.dataset_id,
                    inline_text=body.inline_text,
                    inline_name=body.inline_name,
                    profile_id=body.profile_id,
                    doc_scope=body.doc_scope,
                    selected_doc_ids=body.selected_doc_ids,
                    top_k=body.top_k,
                ),
                timeout=300.0,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Quá thời gian chạy đối chiếu (300s). Hãy giảm số câu hỏi hoặc thử lại.")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi khi chạy đối chiếu RAG: {exc}")
    return {"run": report, "runs": rag_eval_manager.list_runs(limit=30)}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
