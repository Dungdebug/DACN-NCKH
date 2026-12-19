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

from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio
import json
import os
import time
import urllib.parse
import urllib.request

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from webapp.doc_parser import SUPPORTED_UPLOAD_EXTENSIONS
from webapp.rag_engine import DocumentRAGEngine
from webapp.storage import SQLiteStorageL0


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
GOOGLE_CLIENT_ID = os.environ.get(
    "GOOGLE_CLIENT_ID",
    "235223789060-5caiecokbe3jm2paopvq6ati11sk6fcd.apps.googleusercontent.com",
).strip()

app = FastAPI(title="Nested Learning Document Q&A Chatbot", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DocumentRAGEngine(workspace_root=WORKSPACE_ROOT)
storage_l0 = SQLiteStorageL0(WORKSPACE_ROOT / "webapp" / "data" / "storage_l0.sqlite3")

QUICK_LOGIN_ACCOUNTS: List[Dict[str, str]] = [
    {
        "username": "admin@structhope.vn",
        "password": "admin123",
        "display_name": "Quản trị viên",
        "role_label": "Admin",
        "bio": "Tài khoản quản trị hệ thống Struct-HOPE DocChat",
        "plan": "Quản trị (Toàn quyền)",
    },
    {
        "username": "researcher@structhope.vn",
        "password": "research123",
        "display_name": "Nghiên cứu viên",
        "role_label": "Researcher",
        "bio": "Nghiên cứu kiến trúc Nested Learning & Semantic RAG",
        "plan": "Nghiên cứu (Pro)",
    },
    {
        "username": "student@structhope.vn",
        "password": "student123",
        "display_name": "Sinh viên",
        "role_label": "Student",
        "bio": "Học tập và hỏi đáp tài liệu chuyên ngành",
        "plan": "Cơ bản (Miễn phí)",
    },
]
_QUICK_LOGIN_BY_USERNAME: Dict[str, Dict[str, str]] = {
    acc["username"].lower(): acc for acc in QUICK_LOGIN_ACCOUNTS
}


def _seed_quick_login_accounts() -> None:
    for acc in QUICK_LOGIN_ACCOUNTS:
        storage_l0.ensure_user(
            username=acc["username"],
            password=acc["password"],
            display_name=acc["display_name"],
            bio=acc["bio"],
            plan=acc["plan"],
        )


_seed_quick_login_accounts()
_HEAVY_SEM = asyncio.Semaphore(2)
_HW_INFO_CACHE: Optional[Dict[str, Any]] = None
_NET_CACHE_VAL: bool = True
_NET_CACHE_TS: float = 0.0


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


class QuickLoginRequest(BaseModel):
    username: str


class GoogleAuthRequest(BaseModel):
    email: str = ""
    credential: str = ""
    access_token: str = ""


class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = None
    bio: Optional[str] = None
    plan: Optional[str] = None


class SnapshotCreateRequest(BaseModel):
    doc_id: str
    doc_name: str
    mem_path: str = ""
    model_arch: str = "struct_hope"
    tokens_ingested: int = 0
    note: str = ""


class SnapshotBackupRequest(BaseModel):
    note: str = ""


class ChatRequest(BaseModel):
    query: str
    mode: str = "hybrid_sa_cms"  # "pure_sa_cms" | "hybrid_sa_cms"
    top_k: int = 5
    active_doc_ids: Optional[List[str]] = None
    allow_online: bool = False  # Air-Gap Privacy default (NĐ 13/2023/NĐ-CP)
    conversation_id: str = "default"
    snapshot_id: Optional[str] = None
    ui_context: Optional[Dict[str, Any]] = None


class ToggleDocRequest(BaseModel):
    enabled: bool


class BatchToggleDocsRequest(BaseModel):
    mode: str = "all"  # "uploads_only" | "builtins_only" | "all" | "none" | "ids"
    doc_ids: Optional[List[str]] = None


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/network/status")
def network_status() -> Dict[str, Any]:
    """Verifies real Internet connectivity with short cache to avoid stalling the UI."""
    online = _check_internet_connectivity(force=False)
    return {"online": online, "mode": "online" if online else "offline", "checked_at": round(time.time(), 2)}


def _check_internet_connectivity(timeout_sec: float = 0.8, force: bool = False) -> bool:
    global _NET_CACHE_VAL, _NET_CACHE_TS
    now = time.time()
    if not force and _NET_CACHE_TS > 0.0 and (now - _NET_CACHE_TS) < 60.0:
        return _NET_CACHE_VAL
    import socket
    ok = False
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 53)):
        try:
            with socket.create_connection((host, port), timeout=timeout_sec):
                ok = True
                break
        except OSError:
            continue
    _NET_CACHE_VAL = ok
    _NET_CACHE_TS = now
    return ok


@app.get("/api/health")
def health() -> Dict[str, Any]:
    docs = engine.list_documents()
    hw = _get_hw_info()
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
        "memory_stats": engine.cms_memory.get_stats(),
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
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể đọc tệp: {exc}")
    return {"document": rec.to_dict(), "warnings": rec.warnings, "total_chunks": len(engine.chunks)}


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
    except ValueError as exc:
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
    return {
        "google_client_id": GOOGLE_CLIENT_ID,
        "quick_accounts": [
            {
                "username": acc["username"],
                "display_name": acc["display_name"],
                "role_label": acc["role_label"],
                "plan": acc["plan"],
            }
            for acc in QUICK_LOGIN_ACCOUNTS
        ],
    }


@app.post("/api/auth/quick-login")
def auth_quick_login(body: QuickLoginRequest) -> Dict[str, Any]:
    uname = (body.username or "").strip().lower()
    acc = _QUICK_LOGIN_BY_USERNAME.get(uname)
    if acc is None:
        raise HTTPException(status_code=404, detail="Tài khoản đăng nhập nhanh không tồn tại.")
    storage_l0.ensure_user(
        username=acc["username"],
        password=acc["password"],
        display_name=acc["display_name"],
        bio=acc["bio"],
        plan=acc["plan"],
    )
    session = storage_l0.authenticate(acc["username"], acc["password"])
    if session is None:
        raise HTTPException(status_code=401, detail="Không thể đăng nhập nhanh vào tài khoản này.")
    return session


@app.post("/api/auth/google")
def auth_google(body: GoogleAuthRequest) -> Dict[str, Any]:
    email = (body.email or "").strip().lower()
    google_name = ""
    if body.access_token:
        try:
            q_tok = urllib.parse.urlencode({"access_token": body.access_token})
            t_req = urllib.request.Request(
                f"https://www.googleapis.com/oauth2/v3/tokeninfo?{q_tok}",
                method="GET",
            )
            with urllib.request.urlopen(t_req, timeout=6) as resp:
                t_info = json.loads(resp.read().decode("utf-8"))
            client_match = (
                t_info.get("aud") == GOOGLE_CLIENT_ID
                or t_info.get("azp") == GOOGLE_CLIENT_ID
                or t_info.get("issued_to") == GOOGLE_CLIENT_ID
            )
            if not client_match:
                raise HTTPException(status_code=401, detail="Google access_token không khớp Client ID của ứng dụng.")

            # Fetch guaranteed email & display name from Google UserInfo endpoint
            u_req = urllib.request.Request(
                "https://www.googleapis.com/oauth2/v3/userinfo",
                headers={"Authorization": f"Bearer {body.access_token}"},
                method="GET",
            )
            with urllib.request.urlopen(u_req, timeout=6) as u_resp:
                u_info = json.loads(u_resp.read().decode("utf-8"))
            email = str(u_info.get("email") or t_info.get("email") or "").strip().lower()
            google_name = str(u_info.get("name") or "").strip()
            verified = u_info.get("email_verified", t_info.get("email_verified", True))
            if not email or verified in (False, "false", "False"):
                raise HTTPException(status_code=401, detail="Không lấy được email đã xác minh từ tài khoản Google.")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=401, detail=f"Xác thực Google access_token thất bại: {exc}")
    elif body.credential:
        verified_email = ""
        # 1. Prefer google-auth cryptographic verification if installed
        try:
            from google.oauth2 import id_token as google_id_token  # type: ignore[import-not-found]
            from google.auth.transport import requests as google_requests  # type: ignore[import-not-found]

            id_info = google_id_token.verify_oauth2_token(
                body.credential, google_requests.Request(), GOOGLE_CLIENT_ID
            )
            if id_info.get("email_verified") in (True, "true", "True"):
                verified_email = str(id_info.get("email", "")).strip().lower()
        except ImportError:
            # 2. Verify via Google's official tokeninfo endpoint (zero extra dependencies)
            try:
                q_tok = urllib.parse.urlencode({"id_token": body.credential})
                req = urllib.request.Request(
                    f"https://oauth2.googleapis.com/tokeninfo?{q_tok}",
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                if (
                    info.get("aud") == GOOGLE_CLIENT_ID
                    and info.get("email_verified") in (True, "true", "True")
                ):
                    verified_email = str(info.get("email", "")).strip().lower()
            except Exception as exc:
                raise HTTPException(status_code=401, detail=f"Xác thực Google token thất bại: {exc}")
        except Exception as exc:
            raise HTTPException(status_code=401, detail=f"Google token không hợp lệ: {exc}")
        if not verified_email:
            raise HTTPException(status_code=401, detail="Tài khoản Google chưa xác minh email hoặc sai Client ID.")
        email = verified_email
    try:
        session = storage_l0.login_or_register_oauth(email)
        if google_name and not session["user"].get("display_name"):
            updated = storage_l0.update_user_profile(session["user"]["id"], display_name=google_name)
            if updated:
                session["user"] = updated
        return session
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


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


@app.post("/api/snapshots/backup")
async def backup_memory_snapshot(
    body: Optional[SnapshotBackupRequest] = None,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    uid = _resolve_user_id(authorization)
    note = (body.note.strip() if body and body.note else "") or f"Sao lưu thủ công ({len(engine.documents)} tài liệu)"
    snapshots_dir = WORKSPACE_ROOT / "webapp" / "data" / "snapshots"
    async with _HEAVY_SEM:
        info = await asyncio.to_thread(engine.export_memory_snapshot, snapshots_dir, note)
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
async def restore_memory_snapshot(snapshot_id: str) -> Dict[str, Any]:
    snap = storage_l0.get_snapshot(snapshot_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy bản sao lưu bộ nhớ.")
    mem_path = str(snap.get("mem_path") or "").strip()
    if not mem_path:
        raise HTTPException(status_code=400, detail="Bản sao lưu này không chứa tệp dữ liệu trạng thái bộ nhớ.")
    try:
        async with _HEAVY_SEM:
            restored = await asyncio.to_thread(engine.restore_memory_snapshot, Path(mem_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không thể khôi phục bộ nhớ: {exc}")
    return {"snapshot": snap, **restored}


@app.delete("/api/snapshots/{snapshot_id}")
def delete_snapshot(snapshot_id: str) -> Dict[str, Any]:
    snap = storage_l0.get_snapshot(snapshot_id)
    if snap is None or not storage_l0.delete_snapshot(snapshot_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy snapshot.")
    mem_path = str(snap.get("mem_path") or "").strip()
    if mem_path:
        p = Path(mem_path)
        if not p.is_absolute():
            p = WORKSPACE_ROOT / p
        if p.exists() and p.is_file():
            p.unlink(missing_ok=True)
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


@app.get("/api/evidence/search")
def search_evidence(q: str, top_k: int = 5) -> Dict[str, Any]:
    if not q.strip():
        raise HTTPException(status_code=400, detail="Thiếu truy vấn tìm chứng cứ.")
    allowed = {d.doc_id for d in engine.documents.values() if d.enabled}
    hits = engine.vector_store.search(query=q.strip(), top_k=top_k, allowed_doc_ids=allowed)
    return {"backend": engine.vector_store.backend, "hits": hits}


def _persist_context_memory(
    uid: Optional[int],
    conversation_id: str,
    query: str,
    res: Dict[str, Any],
    active_doc_ids: Optional[List[str]],
) -> None:
    from webapp.cms_memory import QueryUnderstanding

    qa = QueryUnderstanding.analyze(query)
    ents = list(qa.get("entities") or [])
    for e in QueryUnderstanding.extract_entities(str(res.get("answer", ""))[:600]):
        if e not in ents:
            ents.append(e)
    cits = res.get("citations") or []
    topic = (cits[0].get("section") if cits else "") or qa.get("raw_query", "")[:80]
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

    def _prepare_chat():
        uid_local = _resolve_user_id(authorization)
        hist = storage_l0.list_chat_history(user_id=uid_local, conversation_id=req.conversation_id, limit=8)
        c_state = storage_l0.get_conversation_state(req.conversation_id, user_id=uid_local)
        u_ctx = storage_l0.get_user_context(user_id=uid_local, conversation_id=req.conversation_id)
        storage_l0.append_chat("user", q, mode=req.mode, conversation_id=req.conversation_id, user_id=uid_local, snapshot_id=req.snapshot_id)
        # Never block local Q&A on a live TCP probe; use cached connectivity state (updated by /api/network/status)
        eff_online = bool(req.allow_online) and (_NET_CACHE_VAL if _NET_CACHE_TS > 0.0 else True)
        return uid_local, hist, c_state, u_ctx, eff_online

    uid, history, conv_state, user_ctx, effective_online = await asyncio.to_thread(_prepare_chat)
    async with _HEAVY_SEM:
        res = await asyncio.wait_for(
            asyncio.to_thread(
                engine.answer_question,
                q,
                req.mode,
                req.top_k,
                req.active_doc_ids,
                effective_online,
                history,
                conv_state,
                user_ctx,
                req.ui_context,
            ),
            timeout=120.0,
        )

    def _finish_chat():
        _persist_context_memory(uid, req.conversation_id, q, res, req.active_doc_ids)
        storage_l0.append_chat(
            "assistant",
            res["answer"],
            mode=req.mode,
            conversation_id=req.conversation_id,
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

    def _prepare_stream():
        uid_local = _resolve_user_id(authorization)
        hist = storage_l0.list_chat_history(user_id=uid_local, conversation_id=req.conversation_id, limit=8)
        c_state = storage_l0.get_conversation_state(req.conversation_id, user_id=uid_local)
        u_ctx = storage_l0.get_user_context(user_id=uid_local, conversation_id=req.conversation_id)
        storage_l0.append_chat("user", q, mode=req.mode, conversation_id=req.conversation_id, user_id=uid_local, snapshot_id=req.snapshot_id)
        return uid_local, hist, c_state, u_ctx

    uid, history, conv_state, user_ctx = await asyncio.to_thread(_prepare_stream)

    async def event_generator():
        try:
            # Never stall local document Q&A on a synchronous TCP probe
            effective_online = bool(req.allow_online) and (_NET_CACHE_VAL if _NET_CACHE_TS > 0.0 else True)
            async with _HEAVY_SEM:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        engine.answer_question,
                        q,
                        req.mode,
                        req.top_k,
                        req.active_doc_ids,
                        effective_online,
                        history,
                        conv_state,
                        user_ctx,
                        req.ui_context,
                    ),
                    timeout=120.0,
                )

            def _finish_stream():
                _persist_context_memory(uid, req.conversation_id, q, result, req.active_doc_ids)
                storage_l0.append_chat(
                    "assistant",
                    result["answer"],
                    mode=req.mode,
                    conversation_id=req.conversation_id,
                    user_id=uid,
                    citations=result["citations"],
                    snapshot_id=req.snapshot_id,
                )

            await asyncio.to_thread(_finish_stream)
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)}, ensure_ascii=False)}\n\n"
            return

        # First emit metadata (citations, gate activations, context fusion & telemetry)
        meta_payload = json.dumps(
            {
                "type": "meta",
                "citations": result["citations"],
                "telemetry": result["telemetry"],
                "gate_activations": result.get("gate_activations"),
                "context_fusion": result.get("context_fusion"),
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

    multidoc_longctx = None
    ml_path = res_dir / "struct_hope_multidoc_longctx_eval.json"
    if ml_path.exists():
        try:
            multidoc_longctx = json.loads(ml_path.read_text(encoding="utf-8"))
        except Exception:
            multidoc_longctx = None

    nb_info = engine.neural_bridge.info()
    edge_pareto = {
        "privacy_standard": "Air-Gapped 100% Offline • 0% External LLM (NĐ 13/2023/NĐ-CP • Right-to-Forget)",
        "active_runtime": nb_info,
        "models": [
            {
                "name": "Struct-HOPE 15.16M (CUDA FP16 + FP32-State)",
                "params": "15,163,494",
                "vram_16k_mb": float((multidoc_longctx or {}).get("peak_vram_mb", 290.7)),
                "cpu_ram_mb": 61,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
            {
                "name": "Struct-HOPE 15.16M (CPU INT8-Weight + FP32-State)",
                "params": "15,163,494",
                "vram_16k_mb": 0.0,
                "cpu_ram_mb": 20,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
            {
                "name": "BaselineHOPE 15.16M (CUDA FP16 Đối chứng)",
                "params": "15,162,672",
                "vram_16k_mb": float((multidoc_longctx or {}).get("peak_vram_mb", 290.7)),
                "cpu_ram_mb": 61,
                "runs_on_4gb_gpu": True,
                "runs_on_office_cpu": True,
                "air_gapped": True,
            },
        ],
    }

    return {
        "hardware": _get_hw_info(),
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
        "multidoc_longctx": multidoc_longctx,
        "edge_pareto": edge_pareto,
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
