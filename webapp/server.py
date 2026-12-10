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

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nested_learning.configs import detect_hardware_info
from webapp.rag_engine import DocumentRAGEngine
from webapp.storage import SQLiteStorageL0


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
storage_l0 = SQLiteStorageL0(WORKSPACE_ROOT / "webapp" / "data" / "storage_l0.sqlite3")
HW_INFO = detect_hardware_info()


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


class SnapshotCreateRequest(BaseModel):
    doc_id: str
    doc_name: str
    mem_path: str = ""
    model_arch: str = "struct_hope"
    tokens_ingested: int = 0
    note: str = ""


class ChatRequest(BaseModel):
    query: str
    mode: str = "hybrid_sa_cms"  # "full_context" | "pure_sa_cms" | "hybrid_sa_cms" | "hope_smollm"
    top_k: int = 5
    active_doc_ids: Optional[List[str]] = None
    allow_online: bool = True
    conversation_id: str = "default"
    snapshot_id: Optional[str] = None


class ToggleDocRequest(BaseModel):
    enabled: bool


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    docs = engine.list_documents()
    return {
        "status": "ok",
        "hardware": HW_INFO,
        "total_documents": len(docs),
        "enabled_documents": sum(1 for d in docs if d["enabled"]),
        "total_chunks": len(engine.chunks),
        "storage_l0": {
            "sqlite": storage_l0.get_stats(),
            "vector_store": engine.vector_store.info(),
        },
        "modes": [
            {
                "id": "hybrid_sa_cms",
                "name": "Hybrid SA-CMS + RAG",
                "badge": "RQ3 • Khuyến nghị",
                "description": "Kết hợp trí nhớ tham số SA-CMS + truy hồi chứng cứ Mức 0 (Vector/BM25) + cơ chế từ chối khi thiếu chứng cứ.",
            },
            {
                "id": "pure_sa_cms",
                "name": "Pure SA-CMS Memory",
                "badge": "RQ3 • Tắt RAG",
                "description": "Tắt hoàn toàn RAG và ngữ cảnh tài liệu, ép mô hình chỉ trả lời bằng trí nhớ trong trọng số Adapter.",
            },
            {
                "id": "full_context",
                "name": "Full Context",
                "badge": "RQ3 • Đối chứng",
                "description": "Nhét toàn văn các tài liệu đang bật trực tiếp vào cửa sổ ngữ cảnh (không lọc RAG).",
            },
            {
                "id": "hope_smollm",
                "name": "SmolLM2-135M + HOPE-CMS",
                "badge": f"GPU ({HW_INFO['device_name'].replace('NVIDIA GeForce ', '')})" if HW_INFO["cuda_available"] else "CPU",
                "description": "Thích nghi bộ nhớ CMS trực tuyến (Eq. 71) trực tiếp trên ngữ cảnh truy xuất rồi sinh câu trả lời.",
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


@app.get("/api/auth/me")
def auth_me(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    user = storage_l0.get_user_by_token(_extract_bearer(authorization))
    return {"authenticated": user is not None, "user": user}


@app.get("/api/history")
def get_chat_history(
    conversation_id: Optional[str] = None,
    limit: int = 50,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {"messages": storage_l0.list_chat_history(user_id=uid, conversation_id=conversation_id, limit=limit)}


@app.delete("/api/history")
def delete_chat_history(
    conversation_id: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    return {"deleted": storage_l0.clear_chat_history(user_id=uid, conversation_id=conversation_id)}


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
    snap = storage_l0.create_snapshot(
        doc_id=body.doc_id,
        doc_name=body.doc_name,
        mem_path=body.mem_path,
        model_arch=body.model_arch,
        tokens_ingested=body.tokens_ingested,
        note=body.note,
        user_id=uid,
    )
    return {"snapshot": snap}


@app.delete("/api/snapshots/{snapshot_id}")
def delete_snapshot(snapshot_id: str) -> Dict[str, Any]:
    if not storage_l0.delete_snapshot(snapshot_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy snapshot.")
    return {"deleted": snapshot_id}


@app.get("/api/documents/{doc_id}/self-study")
def get_document_self_study(doc_id: str) -> Dict[str, Any]:
    data = engine.get_self_study_qa(doc_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return data


@app.get("/api/evidence/search")
def search_evidence(q: str, top_k: int = 5) -> Dict[str, Any]:
    if not q.strip():
        raise HTTPException(status_code=400, detail="Thiếu truy vấn tìm chứng cứ.")
    allowed = {d.doc_id for d in engine.documents.values() if d.enabled}
    hits = engine.vector_store.search(query=q.strip(), top_k=top_k, allowed_doc_ids=allowed)
    return {"backend": engine.vector_store.backend, "hits": hits}


@app.post("/api/chat")
def chat_sync(req: ChatRequest, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
    uid = _resolve_user_id(authorization)
    storage_l0.append_chat("user", q, mode=req.mode, conversation_id=req.conversation_id, user_id=uid, snapshot_id=req.snapshot_id)
    res = engine.answer_question(
        query=q,
        mode=req.mode,
        top_k=req.top_k,
        active_doc_ids=req.active_doc_ids,
        allow_online=req.allow_online,
    )
    storage_l0.append_chat(
        "assistant",
        res["answer"],
        mode=req.mode,
        conversation_id=req.conversation_id,
        user_id=uid,
        citations=res["citations"],
        snapshot_id=req.snapshot_id,
    )
    return res


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")
    uid = _resolve_user_id(authorization)
    storage_l0.append_chat("user", q, mode=req.mode, conversation_id=req.conversation_id, user_id=uid, snapshot_id=req.snapshot_id)

    async def event_generator():
        try:
            # Run retrieval/inference off the event loop so server stays responsive
            result = await asyncio.to_thread(
                engine.answer_question,
                q,
                req.mode,
                req.top_k,
                req.active_doc_ids,
                req.allow_online,
            )
            storage_l0.append_chat(
                "assistant",
                result["answer"],
                mode=req.mode,
                conversation_id=req.conversation_id,
                user_id=uid,
                citations=result["citations"],
                snapshot_id=req.snapshot_id,
            )
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        # First emit metadata (citations, gate activations & telemetry)
        meta_payload = json.dumps(
            {
                "type": "meta",
                "citations": result["citations"],
                "telemetry": result["telemetry"],
                "gate_activations": result.get("gate_activations"),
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


def _load_train_log(path: Path, arch_label: str, params_count: Optional[int] = None) -> Dict[str, Any]:
    """Reads a real JSONL training log from results/ without fabricating any data."""
    if not path.exists():
        return {"arch": arch_label, "exists": False, "status": "missing", "params": params_count}

    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        return {"arch": arch_label, "exists": True, "status": "empty", "params": params_count}

    val_points: List[Dict[str, Any]] = []
    train_points: List[Dict[str, Any]] = []
    peak_vram = 0.0
    tok_speeds: List[float] = []
    nan_count = 0

    for r in rows:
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

    stride = max(1, len(rows) // 140)
    for idx, r in enumerate(rows):
        if idx % stride == 0 or idx == len(rows) - 1:
            if isinstance(r.get("train_loss"), (int, float)):
                train_points.append({
                    "step": int(r["step"]),
                    "tokens_m": round(int(r["tokens_seen"]) / 1_000_000, 3),
                    "train_loss": round(float(r["train_loss"]), 5),
                })

    latest = rows[-1]
    tokens_seen = int(latest.get("tokens_seen", 0))
    step = int(latest.get("step", 0))
    best_val = min(val_points, key=lambda x: x["val_ppl"]) if val_points else None
    latest_val = val_points[-1] if val_points else None

    target_tokens = 100_000_000 if arch_label in ("baseline_hope", "struct_hope") else 20_000_000
    age_sec = max(0.0, (Path(path).stat().st_mtime - 0))
    import time as _time
    mtime_age = _time.time() - age_sec
    if tokens_seen >= target_tokens:
        status = "completed"
    elif mtime_age <= 600:
        status = "running"
    else:
        status = "paused"

    avg_tps = round(sum(tok_speeds) / len(tok_speeds), 1) if tok_speeds else 0.0
    recent_tps = round(sum(tok_speeds[-10:]) / len(tok_speeds[-10:]), 1) if tok_speeds else 0.0
    rem_tokens = max(0, target_tokens - tokens_seen)
    eta_sec = round(rem_tokens / recent_tps) if (status == "running" and recent_tps > 0) else 0

    return {
        "arch": arch_label,
        "exists": True,
        "status": status,
        "params": params_count,
        "target_tokens": target_tokens,
        "progress_pct": round(min(100.0, (tokens_seen / target_tokens) * 100.0), 2),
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
    baseline = _load_train_log(res_dir / "baseline_hope_train_log.jsonl", "baseline_hope", params_count=15_162_672)
    struct = _load_train_log(res_dir / "struct_hope_train_log.jsonl", "struct_hope", params_count=15_163_494)
    ablation_no_st = _load_train_log(res_dir / "ablation_no_st_cms_train_log.jsonl", "ablation_no_st_cms")
    ablation_no_dgd = _load_train_log(res_dir / "ablation_no_struct_dgd_train_log.jsonl", "ablation_no_struct_dgd")

    # Build exact same-step validation comparison table (100% fair while training is live)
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

    eval_summary = None
    for eval_name in ("struct_hope_eval_comparison.json", "struct_hope_eval_summary.json"):
        eval_path = res_dir / eval_name
        if eval_path.exists():
            try:
                eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
                break
            except Exception:
                eval_summary = None

    return {
        "hardware": HW_INFO,
        "vram_cap_mb": 3072,
        "baseline": baseline,
        "struct_hope": struct,
        "ablations": {
            "no_st_cms": ablation_no_st,
            "no_struct_dgd": ablation_no_dgd,
        },
        "same_step_latest": milestones[-1] if milestones else None,
        "milestones": milestones,
        "eval_summary": eval_summary,
    }


# ==========================================================================
# Offline StructHOPE (.mem.pt) Memory-Bank & Macro-Router Endpoints (Pha 4)
# ==========================================================================
_OFFLINE_ENGINE = None
_OFFLINE_BANK = None
_OFFLINE_CKPT_LABEL = ""


def _get_offline_bank():
    global _OFFLINE_ENGINE, _OFFLINE_BANK, _OFFLINE_CKPT_LABEL
    if _OFFLINE_BANK is not None:
        return _OFFLINE_ENGINE, _OFFLINE_BANK, _OFFLINE_CKPT_LABEL

    from src.struct_hope.docx_inference import DocumentMemoryBank, StructHopeDocEngine

    tok_path = WORKSPACE_ROOT / "data" / "struct_hope_bin" / "bpe_8k_struct.json"
    ckpt_candidates = [
        ("StructHOPE-SFT", WORKSPACE_ROOT / "checkpoints" / "struct_hope_sft" / "best.pt"),
        ("StructHOPE-100M", WORKSPACE_ROOT / "checkpoints" / "struct_hope" / "best.pt"),
        ("BaselineHOPE-100M", WORKSPACE_ROOT / "checkpoints" / "baseline_hope" / "best.pt"),
    ]
    chosen_label, chosen_ckpt = "", None
    for lbl, p in ckpt_candidates:
        if p.exists():
            chosen_label, chosen_ckpt = lbl, p
            break
    if chosen_ckpt is None or not tok_path.exists():
        raise HTTPException(status_code=503, detail="Chưa tìm thấy checkpoint StructHOPE hoặc tokenizer bpe_8k_struct.json.")

    _OFFLINE_ENGINE = StructHopeDocEngine.from_checkpoint(chosen_ckpt, tok_path)
    _OFFLINE_BANK = DocumentMemoryBank(WORKSPACE_ROOT / "webapp" / "data" / "mem_bank", _OFFLINE_ENGINE)
    _OFFLINE_CKPT_LABEL = f"{chosen_label} ({chosen_ckpt.name}) • {_OFFLINE_ENGINE.device_label}"
    return _OFFLINE_ENGINE, _OFFLINE_BANK, _OFFLINE_CKPT_LABEL


class OfflineChatRequest(BaseModel):
    query: str
    task: str = "QA"  # "QA" | "SUM"
    top_k: int = 1    # 1 (Top-1 .bank.pt) | 2 (Sequential Top-2 consolidation)
    router_mode: str = "hybrid_384d"  # "hybrid_384d" | "pure_struct_hope"
    allow_online: bool = False  # Optional Online Wikipedia + MMR fallback when OOD (0% LLM API)
    allowed_doc_ids: Optional[List[str]] = None
    confidence_threshold: float = 0.0
    num_beams: int = 1


_OFFLINE_JOBS: Dict[str, Dict[str, Any]] = {}


@app.get("/api/offline/documents")
def offline_list_documents() -> Dict[str, Any]:
    try:
        _, bank, ckpt_label = _get_offline_bank()
    except HTTPException as exc:
        return {"ready": False, "detail": exc.detail, "checkpoint": "", "documents": [], "total_blocks": 0}
    return {
        "ready": True,
        "checkpoint": ckpt_label,
        "device": _OFFLINE_ENGINE.device_label if _OFFLINE_ENGINE is not None else "CPU",
        "documents": bank.list_grouped_documents(),
        "total_blocks": len(bank.list_documents()),
    }


@app.delete("/api/offline/documents/{doc_id}")
def offline_delete_document(doc_id: str) -> Dict[str, Any]:
    _, bank, ckpt_label = _get_offline_bank()
    removed = bank.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu trong Memory Bank.")
    return {
        "deleted": doc_id,
        "removed_blocks": removed,
        "checkpoint": ckpt_label,
        "documents": bank.list_grouped_documents(),
        "total_blocks": len(bank.list_documents()),
    }


@app.get("/api/offline/jobs/{job_id}")
def offline_get_job(job_id: str) -> Dict[str, Any]:
    job = _OFFLINE_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình nạp tài liệu.")
    return job


@app.post("/api/offline/upload")
async def offline_upload_document(file: UploadFile = File(...), async_mode: bool = True) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên tệp không hợp lệ.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".docx", ".pdf", ".txt", ".md"):
        raise HTTPException(status_code=400, detail=f"Định dạng '{ext}' chưa hỗ trợ. Chọn .docx, .pdf, .txt hoặc .md.")
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Tệp vượt quá giới hạn 25 MB.")

    _, bank, ckpt_label = _get_offline_bank()
    save_dir = WORKSPACE_ROOT / "webapp" / "uploads" / "offline_docs"
    save_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = save_dir / safe_name
    dest.write_bytes(content)

    if not async_mode:
        try:
            entry = await asyncio.to_thread(bank.add_document, dest, None, 2)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Không thể nạp tài liệu vào .mem.pt: {exc}")
        return {
            "status": "done",
            "document": entry,
            "checkpoint": ckpt_label,
            "documents": bank.list_grouped_documents(),
            "total_blocks": len(bank.list_documents()),
        }

    import uuid as _uuid

    job_id = _uuid.uuid4().hex[:12]
    _OFFLINE_JOBS[job_id] = {
        "job_id": job_id,
        "file_name": safe_name,
        "status": "running",
        "stage": "Parsing",
        "progress_pct": 5,
        "detail": f"Đang khởi tạo nạp {safe_name}...",
        "document": None,
        "documents": None,
        "checkpoint": ckpt_label,
    }

    def _progress_cb(stage: str, pct: int, detail: str) -> None:
        _OFFLINE_JOBS[job_id].update({"stage": stage, "progress_pct": int(pct), "detail": detail})

    async def _worker() -> None:
        try:
            entry = await asyncio.to_thread(bank.add_document, dest, None, 2, 512, 64, 16, _progress_cb)
            _OFFLINE_JOBS[job_id].update({
                "status": "done",
                "stage": "Ready",
                "progress_pct": 100,
                "detail": f"Hoàn tất {entry['section_blocks']} khối .bank.pt ({entry['tokens_ingested']:,} tok • {entry['ingest_ms']:.0f}ms).",
                "document": entry,
                "documents": bank.list_grouped_documents(),
                "total_blocks": len(bank.list_documents()),
            })
        except Exception as exc:
            _OFFLINE_JOBS[job_id].update({"status": "error", "stage": "Error", "detail": str(exc)})

    asyncio.create_task(_worker())
    return _OFFLINE_JOBS[job_id]


@app.post("/api/offline/chat")
async def offline_chat(req: OfflineChatRequest) -> Dict[str, Any]:
    _, bank, ckpt_label = _get_offline_bank()
    task = (req.task or "QA").strip().upper()
    q = (req.query or "").strip()
    if task == "QA" and not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    def _run():
        return bank.query_bank(
            query=q,
            task=task,
            top_k=req.top_k,
            allowed_doc_ids=req.allowed_doc_ids,
            confidence_threshold=req.confidence_threshold,
            min_cos_threshold=None,
            max_new_tokens=96 if task == "QA" else 64,
            num_beams=1,
            router_mode=req.router_mode,
            allow_online=req.allow_online,
        )

    try:
        out, routed = await asyncio.to_thread(_run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "answer": out["answer"],
        "task": task,
        "router_mode": out.get("router_mode", req.router_mode),
        "checkpoint": ckpt_label,
        "routed_documents": routed,
        "best_cos": out.get("best_cos", 0.0),
        "cos_low": out.get("cos_low", 0.0),
        "cos_mid": out.get("cos_mid", 0.0),
        "route_ms": out.get("route_ms", 0.0),
        "evidence_snippet": out.get("evidence_snippet"),
        "key_evidence": out.get("key_evidence", []),
        "model_raw_answer": out.get("model_raw_answer", ""),
        "avg_confidence": out.get("avg_confidence", 0.0),
        "refused": out.get("refused", False),
        "latency_ms": out.get("latency_ms", 0.0),
        "tokens_per_sec": out.get("tokens_per_sec", 0.0),
    }


@app.post("/api/offline/chat/stream")
async def offline_chat_stream(req: OfflineChatRequest):
    _, bank, ckpt_label = _get_offline_bank()
    task = (req.task or "QA").strip().upper()
    q = (req.query or "").strip()
    if task == "QA" and not q:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    async def event_gen():
        try:
            out, routed = await asyncio.to_thread(
                bank.query_bank,
                q,
                task,
                req.top_k,
                req.allowed_doc_ids,
                req.confidence_threshold,
                None,
                96 if task == "QA" else 64,
                1,
                req.router_mode,
                req.allow_online,
            )
        except ValueError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        meta_payload = json.dumps(
            {
                "type": "meta",
                "task": task,
                "router_mode": out.get("router_mode", req.router_mode),
                "checkpoint": ckpt_label,
                "routed_documents": routed,
                "best_cos": out.get("best_cos", 0.0),
                "cos_low": out.get("cos_low", 0.0),
                "cos_mid": out.get("cos_mid", 0.0),
                "route_ms": out.get("route_ms", 0.0),
                "evidence_snippet": out.get("evidence_snippet"),
                "key_evidence": out.get("key_evidence", []),
                "model_raw_answer": out.get("model_raw_answer", ""),
                "avg_confidence": out.get("avg_confidence", 0.0),
                "refused": out.get("refused", False),
                "latency_ms": out.get("latency_ms", 0.0),
                "tokens_per_sec": out.get("tokens_per_sec", 0.0),
            },
            ensure_ascii=False,
        )
        yield f"data: {meta_payload}\n\n"

        text = out.get("answer") or ""
        step = 160
        for i in range(0, len(text), step):
            yield f"data: {json.dumps({'type': 'delta', 'content': text[i : i + step]}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.004)

        yield f"data: {json.dumps({'type': 'done', 'latency_ms': out.get('latency_ms', 0.0)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
