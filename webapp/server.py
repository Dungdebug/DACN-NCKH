"""
FastAPI Backend Server for the Nested Learning Document Q&A Chatbot.

Endpoints:
- GET  /                         -> Serves the Gemini/ChatGPT-style SPA frontend
- GET  /api/health               -> Hardware, GPU, & Knowledge Base stats
- GET  /api/documents            -> List all loaded built-in & uploaded documents
- POST /api/documents/upload     -> Upload & index .pdf / .md / .txt / .json / .csv
- PATCH /api/documents/{doc_id}  -> Enable/disable a document in retrieval scope
- DELETE /api/documents/{doc_id} -> Delete an uploaded document
- POST /api/chat                 -> Non-streaming Q&A response
- POST /api/chat/stream          -> Server-Sent Events (SSE) token-by-token streaming response
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import importlib

from nested_learning.configs import detect_hardware_info
from webapp.rag_engine import DocumentRAGEngine
import webapp.comparison_data as comparison_data_mod


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Nested Learning Document Q&A Chatbot", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DocumentRAGEngine(workspace_root=WORKSPACE_ROOT)
HW_INFO = detect_hardware_info()


class ChatRequest(BaseModel):
    query: str
    mode: str = "cms_rag"  # "cms_rag" | "hope_smollm"
    top_k: int = 5
    active_doc_ids: Optional[List[str]] = None


class ToggleDocRequest(BaseModel):
    enabled: bool


@app.get("/")
def serve_index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    docs = engine.list_documents()
    return {
        "status": "ok",
        "hardware": HW_INFO,
        "total_documents": len(docs),
        "enabled_documents": sum(1 for d in docs if d["enabled"]),
        "total_chunks": len(engine.chunks),
        "modes": [
            {
                "id": "cms_rag",
                "name": "HOPE CMS-RAG",
                "badge": "Nhanh • Trích dẫn chuẩn",
                "description": "Truy xuất lai BM25 song ngữ Việt–Anh, giữ nguyên bảng số liệu & trích dẫn chính xác.",
            },
            {
                "id": "hope_smollm",
                "name": "SmolLM2-135M + HOPE-CMS",
                "badge": f"GPU ({HW_INFO['device_name'].replace('NVIDIA GeForce ', '')})" if HW_INFO["cuda_available"] else "CPU",
                "description": "Thích nghi bộ nhớ CMS trực tuyến (Eq. 71) trực tiếp trên ngữ cảnh truy xuất rồi sinh câu trả lời.",
            },
        ],
    }


@app.get("/api/dashboard/comparison")
def get_comparison_dashboard():
    importlib.reload(comparison_data_mod)
    payload = comparison_data_mod.build_comparison_dashboard_payload(WORKSPACE_ROOT)
    return JSONResponse(
        content=payload,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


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
    if ext not in (".pdf", ".txt", ".md", ".json", ".csv"):
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa hỗ trợ. Vui lòng chọn .pdf, .md, .txt, .json hoặc .csv.",
        )
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")
    try:
        rec = engine.upload_document(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể đọc tệp: {exc}")
    return {"document": rec.to_dict(), "total_chunks": len(engine.chunks)}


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


@app.post("/api/chat")
def chat_sync(req: ChatRequest) -> Dict[str, Any]:
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
    return engine.answer_question(
        query=q,
        mode=req.mode,
        top_k=req.top_k,
        active_doc_ids=req.active_doc_ids,
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    async def event_generator():
        # Run retrieval/inference off the event loop so server stays responsive
        result = await asyncio.to_thread(
            engine.answer_question,
            q,
            req.mode,
            req.top_k,
            req.active_doc_ids,
        )
        # First emit metadata (citations & telemetry)
        meta_payload = json.dumps(
            {
                "type": "meta",
                "citations": result["citations"],
                "telemetry": result["telemetry"],
            },
            ensure_ascii=False,
        )
        yield f"data: {meta_payload}\n\n"

        # Stream answer cleanly in smooth Gemini/ChatGPT-style chunks
        text = result["answer"]
        step = 18
        for i in range(0, len(text), step):
            chunk = text[i : i + step]
            token_payload = json.dumps({"type": "delta", "content": chunk}, ensure_ascii=False)
            yield f"data: {token_payload}\n\n"
            await asyncio.sleep(0.012)

        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
