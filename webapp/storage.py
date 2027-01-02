"""
Level-0 Storage Layer (SQLite): Users/Auth Sessions, Chat History, and Memory Snapshot Versions.
Zero external dependencies (Python stdlib sqlite3 + PBKDF2-HMAC-SHA256).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_UNSET: Any = object()


DEFAULT_DEMO_ACCOUNTS: List[Dict[str, str]] = [
    {
        "username": "sinhvien@structhope.vn",
        "password": "123456",
        "display_name": "Nguyễn Minh Anh",
        "bio": "Sinh viên thực hiện đồ án chuyên ngành",
        "plan": "Cơ bản (Miễn phí)",
    },
    {
        "username": "nghiencuu@structhope.vn",
        "password": "123456",
        "display_name": "Trần Hoàng Nam",
        "bio": "Nghiên cứu viên NCKH — Kiến trúc Struct-HOPE & SA-CMS",
        "plan": "Pro Nghiên cứu",
    },
    {
        "username": "giangvien@structhope.vn",
        "password": "123456",
        "display_name": "TS. Lê Quốc Bảo",
        "bio": "Giảng viên hướng dẫn — Trưởng nhóm NCKH",
        "plan": "Nhóm NCKH",
    },
]


class SQLiteStorageL0:
    """Thread-safe SQLite store for user login, chat history, and versioned memory snapshots."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=15000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    display_name TEXT NOT NULL DEFAULT '',
                    bio TEXT NOT NULL DEFAULT '',
                    plan TEXT NOT NULL DEFAULT 'Cơ bản (Miễn phí)'
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    snapshot_id TEXT,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_user_conv
                    ON chat_history(user_id, conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS memory_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    user_id INTEGER,
                    doc_id TEXT NOT NULL,
                    doc_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    mem_path TEXT NOT NULL DEFAULT '',
                    model_arch TEXT NOT NULL DEFAULT 'struct_hope',
                    tokens_ingested INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
                );
                CREATE INDEX IF NOT EXISTS idx_snap_doc_ver
                    ON memory_snapshots(doc_id, version DESC);
                CREATE TABLE IF NOT EXISTS conversation_state (
                    user_key TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    active_topic TEXT NOT NULL DEFAULT '',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    last_intent TEXT NOT NULL DEFAULT '',
                    comparison_winner TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (user_key, conversation_id)
                );
                CREATE TABLE IF NOT EXISTS user_context_memory (
                    user_key TEXT PRIMARY KEY,
                    active_goal TEXT NOT NULL DEFAULT '',
                    interested_topics_json TEXT NOT NULL DEFAULT '[]',
                    working_terms_json TEXT NOT NULL DEFAULT '[]',
                    active_doc_ids_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    user_key TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    section_name TEXT NOT NULL DEFAULT '',
                    ema_weight REAL NOT NULL DEFAULT 0.5,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (user_key, doc_id, section_id)
                );
                CREATE TABLE IF NOT EXISTS cms_l3_deltas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    doc_name TEXT NOT NULL,
                    from_version INTEGER NOT NULL,
                    to_version INTEGER NOT NULL,
                    delta_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_l3_deltas_doc
                    ON cms_l3_deltas(doc_id, to_version DESC);
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress_pct INTEGER NOT NULL DEFAULT 0,
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    processed_pages INTEGER NOT NULL DEFAULT 0,
                    failed_pages_json TEXT NOT NULL DEFAULT '[]',
                    ocr_pages_json TEXT NOT NULL DEFAULT '[]',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error TEXT NOT NULL DEFAULT '',
                    doc_id TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_created
                    ON ingestion_jobs(created_at DESC);

                CREATE TABLE IF NOT EXISTS notebooks (
                    notebook_id TEXT PRIMARY KEY,
                    owner_key TEXT NOT NULL DEFAULT 'guest',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_notebooks_owner
                    ON notebooks(owner_key, updated_at DESC);

                CREATE TABLE IF NOT EXISTS notebook_documents (
                    notebook_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    document_version INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (notebook_id, doc_id)
                );

                CREATE TABLE IF NOT EXISTS studio_notes (
                    note_id TEXT PRIMARY KEY,
                    notebook_id TEXT NOT NULL DEFAULT 'default',
                    owner_key TEXT NOT NULL DEFAULT 'guest',
                    note_type TEXT NOT NULL DEFAULT 'answer_note',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_query TEXT NOT NULL DEFAULT '',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    pinned INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_studio_notes_nb
                    ON studio_notes(owner_key, notebook_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS notebook_briefings (
                    notebook_id TEXT NOT NULL,
                    scope_fingerprint TEXT NOT NULL,
                    briefing_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (notebook_id, scope_fingerprint)
                );
                """
            )
            # Safe migration for existing databases lacking profile columns
            existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "display_name" not in existing_cols:
                conn.execute("ALTER TABLE users ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
            if "bio" not in existing_cols:
                conn.execute("ALTER TABLE users ADD COLUMN bio TEXT NOT NULL DEFAULT ''")
            if "plan" not in existing_cols:
                conn.execute("ALTER TABLE users ADD COLUMN plan TEXT NOT NULL DEFAULT 'Cơ bản (Miễn phí)'")

            job_cols = {r[1] for r in conn.execute("PRAGMA table_info(ingestion_jobs)").fetchall()}
            if "processed_pages" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN processed_pages INTEGER NOT NULL DEFAULT 0")
            conv_cols = {r[1] for r in conn.execute("PRAGMA table_info(conversation_state)").fetchall()}
            if "comparison_winner" not in conv_cols:
                conn.execute("ALTER TABLE conversation_state ADD COLUMN comparison_winner TEXT NOT NULL DEFAULT ''")
            if "total_pages" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN total_pages INTEGER NOT NULL DEFAULT 0")
            if "failed_pages_json" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN failed_pages_json TEXT NOT NULL DEFAULT '[]'")
            if "ocr_pages_json" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN ocr_pages_json TEXT NOT NULL DEFAULT '[]'")
            if "warnings_json" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN warnings_json TEXT NOT NULL DEFAULT '[]'")
            if "error" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN error TEXT NOT NULL DEFAULT ''")
            if "doc_id" not in job_cols:
                conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN doc_id TEXT NOT NULL DEFAULT ''")

    @staticmethod
    def _hash_password(password: str, salt_hex: Optional[str] = None) -> str:
        salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return f"{salt.hex()}${dk.hex()}"

    @classmethod
    def _verify_password(cls, password: str, stored_hash: str) -> bool:
        if "$" not in stored_hash:
            return False
        salt_hex, _ = stored_hash.split("$", 1)
        expected = cls._hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(expected, stored_hash)

    # -------------------------------------------------------------------------
    # User & Session Management
    # -------------------------------------------------------------------------
    def register_user(self, username: str, password: str) -> Dict[str, Any]:
        uname = (username or "").strip().lower()
        if len(uname) < 3 or len(password or "") < 4:
            raise ValueError("Username must be >= 3 chars and password >= 4 chars.")
        now = time.time()
        pw_hash = self._hash_password(password)
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (uname, pw_hash, now),
                )
                uid = int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Username '{uname}' already exists.") from exc
        return {"id": uid, "username": uname, "created_at": now}

    def seed_demo_accounts(self) -> List[Dict[str, str]]:
        """Idempotently ensure the 3 built-in quick-login demo accounts exist."""
        now = time.time()
        with self._connect() as conn:
            for acc in DEFAULT_DEMO_ACCOUNTS:
                uname = acc["username"].strip().lower()
                existing = conn.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
                if existing is None:
                    pw_hash = self._hash_password(acc["password"])
                    conn.execute(
                        """
                        INSERT INTO users (username, password_hash, created_at, display_name, bio, plan)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (uname, pw_hash, now, acc["display_name"], acc["bio"], acc["plan"]),
                    )
        return [
            {
                "username": a["username"],
                "password": a["password"],
                "display_name": a["display_name"],
                "plan": a["plan"],
            }
            for a in DEFAULT_DEMO_ACCOUNTS
        ]

    def authenticate(self, username: str, password: str, ttl_seconds: int = 7 * 86400) -> Optional[Dict[str, Any]]:
        uname = (username or "").strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, display_name, bio, plan, created_at FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
            if row is None or not self._verify_password(password or "", row["password_hash"]):
                return None
            token = secrets.token_urlsafe(32)
            now = time.time()
            expires_at = now + ttl_seconds
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, int(row["id"]), now, expires_at),
            )
            return {
                "token": token,
                "user": {
                    "id": int(row["id"]),
                    "username": row["username"],
                    "display_name": row["display_name"] or "",
                    "bio": row["bio"] or "",
                    "plan": row["plan"] or "Cơ bản (Miễn phí)",
                    "created_at": float(row["created_at"]),
                },
                "expires_at": expires_at,
            }

    def get_user_by_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.display_name, u.bio, u.plan, u.created_at, s.expires_at
                FROM sessions s JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token.strip(),),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) < now:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
                return None
            return {
                "id": int(row["id"]),
                "username": row["username"],
                "display_name": row["display_name"] or "",
                "bio": row["bio"] or "",
                "plan": row["plan"] or "Cơ bản (Miễn phí)",
                "created_at": float(row["created_at"]),
            }

    def update_user_profile(
        self,
        user_id: int,
        display_name: Optional[str] = None,
        bio: Optional[str] = None,
        plan: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, display_name, bio, plan, created_at FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
            if row is None:
                return None
            new_name = (display_name if display_name is not None else row["display_name"]).strip()[:60]
            new_bio = (bio if bio is not None else row["bio"]).strip()[:200]
            new_plan = (plan if plan is not None else row["plan"]).strip()[:60] or "Cơ bản (Miễn phí)"
            conn.execute(
                "UPDATE users SET display_name = ?, bio = ?, plan = ? WHERE id = ?",
                (new_name, new_bio, new_plan, int(user_id)),
            )
            return {
                "id": int(row["id"]),
                "username": row["username"],
                "display_name": new_name,
                "bio": new_bio,
                "plan": new_plan,
                "created_at": float(row["created_at"]),
            }

    def logout(self, token: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
            return cur.rowcount > 0

    def login_or_register_oauth(self, email: str, ttl_seconds: int = 7 * 86400) -> Dict[str, Any]:
        uname = (email or "").strip().lower()
        if not uname or "@" not in uname:
            raise ValueError("Email Google không hợp lệ.")
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT id, username FROM users WHERE username = ?", (uname,)).fetchone()
            if row is None:
                pw_hash = self._hash_password(secrets.token_urlsafe(24))
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (uname, pw_hash, now),
                )
                uid = int(cur.lastrowid)
            else:
                uid = int(row["id"])
            token = secrets.token_urlsafe(32)
            expires_at = now + ttl_seconds
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, uid, now, expires_at),
            )
            return {
                "token": token,
                "user": {"id": uid, "username": uname},
                "expires_at": expires_at,
                "provider": "google",
            }

    # -------------------------------------------------------------------------
    # Chat History
    # -------------------------------------------------------------------------
    def append_chat(
        self,
        role: str,
        content: str,
        mode: str = "cms_rag",
        conversation_id: str = "default",
        user_id: Optional[int] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        snapshot_id: Optional[str] = None,
    ) -> int:
        now = time.time()
        cit_json = json.dumps(citations or [], ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history
                    (user_id, conversation_id, role, mode, content, citations_json, snapshot_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, conversation_id or "default", role, mode, content, cit_json, snapshot_id, now),
            )
            return int(cur.lastrowid)

    def list_chat_history(
        self,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
        limit: int = 50,
        notebook_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        else:
            clauses.append("user_id IS NULL")
        nb_clean = (notebook_id or "").strip()
        is_custom_nb = bool(nb_clean and nb_clean != "default" and not nb_clean.startswith("default_"))
        if is_custom_nb:
            prefix = f"nb::{nb_clean}::"
            if conversation_id:
                scoped_cid = conversation_id if conversation_id.startswith(prefix) else f"{prefix}{conversation_id}"
                clauses.append("conversation_id = ?")
                params.append(scoped_cid)
            else:
                esc_prefix = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                clauses.append("conversation_id LIKE ? ESCAPE '\\'")
                params.append(f"{esc_prefix}%")
        elif conversation_id:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        else:
            clauses.append("conversation_id NOT LIKE 'nb::%'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 500)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chat_history {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in reversed(rows):
            out.append(
                {
                    "id": int(r["id"]),
                    "user_id": r["user_id"],
                    "conversation_id": r["conversation_id"],
                    "role": r["role"],
                    "mode": r["mode"],
                    "content": r["content"],
                    "citations": json.loads(r["citations_json"] or "[]"),
                    "snapshot_id": r["snapshot_id"],
                    "created_at": float(r["created_at"]),
                }
            )
        return out

    def clear_chat_history(
        self,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
        notebook_id: Optional[str] = None,
    ) -> int:
        clauses: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        else:
            clauses.append("user_id IS NULL")
        nb_clean = (notebook_id or "").strip()
        is_custom_nb = bool(nb_clean and nb_clean != "default" and not nb_clean.startswith("default_"))
        if is_custom_nb:
            prefix = f"nb::{nb_clean}::"
            if conversation_id:
                scoped_cid = conversation_id if conversation_id.startswith(prefix) else f"{prefix}{conversation_id}"
                clauses.append("conversation_id = ?")
                params.append(scoped_cid)
            else:
                esc_prefix = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                clauses.append("conversation_id LIKE ? ESCAPE '\\'")
                params.append(f"{esc_prefix}%")
        elif conversation_id:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        else:
            clauses.append("conversation_id NOT LIKE 'nb::%'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            cur = conn.execute(f"DELETE FROM chat_history {where}", params)
            return int(cur.rowcount)

    def has_snapshot_with_mem_path(self, mem_path: str) -> bool:
        mp = (mem_path or "").strip()
        if not mp:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM memory_snapshots WHERE mem_path = ? LIMIT 1",
                (mp,),
            ).fetchone()
            return row is not None

    # -------------------------------------------------------------------------
    # Versioned Memory Snapshots
    # -------------------------------------------------------------------------
    def create_snapshot(
        self,
        doc_id: str,
        doc_name: str,
        mem_path: str = "",
        model_arch: str = "struct_hope",
        tokens_ingested: int = 0,
        note: str = "",
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        tokens_int = int(tokens_ingested)
        if tokens_int < 0 or tokens_int > (1 << 62):
            raise ValueError("tokens_ingested phải nằm trong khoảng 0 đến 2^62.")
        snap_id = f"snap_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._write_lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS v FROM memory_snapshots WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                next_ver = int(row["v"]) + 1
                conn.execute(
                    """
                    INSERT INTO memory_snapshots
                        (snapshot_id, user_id, doc_id, doc_name, version, mem_path, model_arch, tokens_ingested, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (snap_id, user_id, doc_id, doc_name, next_ver, mem_path, model_arch, tokens_int, note, now),
                )
        return {
            "snapshot_id": snap_id,
            "user_id": user_id,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "version": next_ver,
            "mem_path": mem_path,
            "model_arch": model_arch,
            "tokens_ingested": tokens_int,
            "note": note,
            "created_at": now,
        }

    def list_snapshots(
        self,
        doc_id: Optional[str] = None,
        user_id: Any = _UNSET,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if user_id is None:
            clauses.append("user_id IS NULL")
        elif user_id is not _UNSET:
            clauses.append("user_id = ?")
            params.append(int(user_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_snapshots {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_snapshot(self, snapshot_id: str, user_id: Any = _UNSET) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memory_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
        if row is None:
            return None
        if user_id is None:
            if row["user_id"] is not None:
                return None
        elif user_id is not _UNSET:
            if row["user_id"] != int(user_id):
                return None
        return dict(row)

    def delete_snapshot(self, snapshot_id: str, user_id: Any = _UNSET) -> bool:
        with self._connect() as conn:
            if user_id is None:
                cur = conn.execute(
                    "DELETE FROM memory_snapshots WHERE snapshot_id = ? AND user_id IS NULL",
                    (snapshot_id,),
                )
            elif user_id is not _UNSET:
                cur = conn.execute(
                    "DELETE FROM memory_snapshots WHERE snapshot_id = ? AND user_id = ?",
                    (snapshot_id, int(user_id)),
                )
            else:
                cur = conn.execute("DELETE FROM memory_snapshots WHERE snapshot_id = ?", (snapshot_id,))
            return cur.rowcount > 0

    @staticmethod
    def _user_key(user_id: Optional[int], conversation_id: Optional[str] = None) -> str:
        if user_id is not None:
            return f"uid:{int(user_id)}"
        return f"anon:{conversation_id or 'default'}"

    def get_conversation_state(
        self,
        conversation_id: str,
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        ukey = self._user_key(user_id, conversation_id)
        cid = conversation_id or "default"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_topic, entities_json, last_intent, comparison_winner, updated_at FROM conversation_state WHERE user_key = ? AND conversation_id = ?",
                (ukey, cid),
            ).fetchone()
        if row is None:
            return {"active_topic": "", "entities": [], "last_intent": "", "comparison_winner": "", "updated_at": 0.0}
        return {
            "active_topic": row["active_topic"],
            "entities": json.loads(row["entities_json"] or "[]"),
            "last_intent": row["last_intent"],
            "comparison_winner": row["comparison_winner"] or "",
            "updated_at": float(row["updated_at"]),
        }

    def upsert_conversation_state(
        self,
        conversation_id: str,
        active_topic: str,
        entities: List[str],
        last_intent: str = "",
        user_id: Optional[int] = None,
        comparison_winner: str = "",
    ) -> None:
        ukey = self._user_key(user_id, conversation_id)
        cid = conversation_id or "default"
        now = time.time()
        ent_json = json.dumps(list(dict.fromkeys(entities))[-16:], ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_state (user_key, conversation_id, active_topic, entities_json, last_intent, comparison_winner, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key, conversation_id) DO UPDATE SET
                    active_topic = excluded.active_topic,
                    entities_json = excluded.entities_json,
                    last_intent = excluded.last_intent,
                    comparison_winner = excluded.comparison_winner,
                    updated_at = excluded.updated_at
                """,
                (ukey, cid, active_topic[:200], ent_json, last_intent[:40], (comparison_winner or "")[:120], now),
            )

    def get_user_context(
        self,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        ukey = self._user_key(user_id, conversation_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_goal, interested_topics_json, working_terms_json, active_doc_ids_json, updated_at FROM user_context_memory WHERE user_key = ?",
                (ukey,),
            ).fetchone()
        if row is None:
            return {
                "active_goal": "",
                "interested_topics": [],
                "working_terms": [],
                "active_doc_ids": [],
                "updated_at": 0.0,
            }
        return {
            "active_goal": row["active_goal"],
            "interested_topics": json.loads(row["interested_topics_json"] or "[]"),
            "working_terms": json.loads(row["working_terms_json"] or "[]"),
            "active_doc_ids": json.loads(row["active_doc_ids_json"] or "[]"),
            "updated_at": float(row["updated_at"]),
        }

    def upsert_user_context(
        self,
        active_goal: str = "",
        interested_topics: Optional[List[str]] = None,
        working_terms: Optional[List[str]] = None,
        active_doc_ids: Optional[List[str]] = None,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
    ) -> None:
        ukey = self._user_key(user_id, conversation_id)
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_context_memory (user_key, active_goal, interested_topics_json, working_terms_json, active_doc_ids_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key) DO UPDATE SET
                    active_goal = excluded.active_goal,
                    interested_topics_json = excluded.interested_topics_json,
                    working_terms_json = excluded.working_terms_json,
                    active_doc_ids_json = excluded.active_doc_ids_json,
                    updated_at = excluded.updated_at
                """,
                (
                    ukey,
                    (active_goal or "")[:160],
                    json.dumps(list(dict.fromkeys(interested_topics or []))[-10:], ensure_ascii=False),
                    json.dumps(list(dict.fromkeys(working_terms or []))[-20:], ensure_ascii=False),
                    json.dumps(list(dict.fromkeys(active_doc_ids or []))[:30], ensure_ascii=False),
                    now,
                ),
            )

    # -------------------------------------------------------------------------
    # Level-1 Episodic Working Memory (EMA) & Level-3 Version-Delta Persistence
    # -------------------------------------------------------------------------
    def record_episodic_hit(
        self,
        doc_id: str,
        section_id: str,
        section_name: str = "",
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
        alpha: float = 0.35,
    ) -> None:
        ukey = self._user_key(user_id, conversation_id)
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT ema_weight, hit_count FROM episodic_memory WHERE user_key = ? AND doc_id = ? AND section_id = ?",
                (ukey, doc_id, section_id),
            ).fetchone()
            if row is None:
                ema = min(1.0, alpha)
                cnt = 1
            else:
                ema = min(1.0, (1.0 - alpha) * float(row["ema_weight"]) + alpha * 1.0)
                cnt = int(row["hit_count"]) + 1
            conn.execute(
                """
                INSERT INTO episodic_memory (user_key, doc_id, section_id, section_name, ema_weight, hit_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key, doc_id, section_id) DO UPDATE SET
                    section_name = excluded.section_name,
                    ema_weight = excluded.ema_weight,
                    hit_count = excluded.hit_count,
                    updated_at = excluded.updated_at
                """,
                (ukey, doc_id, section_id, (section_name or "")[:160], round(ema, 4), cnt, now),
            )

    def get_episodic_boosts(
        self,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
    ) -> Dict[tuple, float]:
        ukey = self._user_key(user_id, conversation_id)
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, section_id, ema_weight, updated_at FROM episodic_memory WHERE user_key = ? ORDER BY updated_at DESC LIMIT 40",
                (ukey,),
            ).fetchall()
        out: Dict[tuple, float] = {}
        for r in rows:
            age_hours = max(0.0, (now - float(r["updated_at"])) / 3600.0)
            decay = 0.5 ** (age_hours / 24.0)  # 24h half-life
            w = float(r["ema_weight"]) * decay
            if w >= 0.05:
                out[(str(r["doc_id"]), str(r["section_id"]))] = round(w, 4)
        return out

    def save_version_delta(
        self,
        doc_id: str,
        doc_name: str,
        from_version: int,
        to_version: int,
        delta: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cms_l3_deltas (doc_id, doc_name, from_version, to_version, delta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, doc_name, int(from_version), int(to_version), json.dumps(delta, ensure_ascii=False), time.time()),
            )

    def list_version_deltas(self, doc_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if doc_id:
                rows = conn.execute(
                    "SELECT * FROM cms_l3_deltas WHERE doc_id = ? ORDER BY to_version DESC LIMIT ?",
                    (doc_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM cms_l3_deltas ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["delta_json"] or "{}")
            d["id"] = int(r["id"])
            out.append(d)
        return out

    def create_ingestion_job(
        self,
        job_id: str,
        filename: str,
        status: str = "queued",
        stage: str = "queued",
        progress_pct: int = 0,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs
                    (job_id, filename, status, stage, progress_pct, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, filename, status, stage, int(progress_pct), now, now),
            )
        return self.get_ingestion_job(job_id) or {"job_id": job_id, "filename": filename, "status": status}

    def update_ingestion_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress_pct: Optional[int] = None,
        total_pages: Optional[int] = None,
        processed_pages: Optional[int] = None,
        failed_pages: Optional[List[int]] = None,
        ocr_pages: Optional[List[int]] = None,
        warnings: Optional[List[str]] = None,
        error: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        updates: List[str] = ["updated_at = ?"]
        params: List[Any] = [time.time()]
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if stage is not None:
            updates.append("stage = ?")
            params.append(stage)
        if progress_pct is not None:
            updates.append("progress_pct = ?")
            params.append(max(0, min(100, int(progress_pct))))
        if total_pages is not None:
            updates.append("total_pages = ?")
            params.append(int(total_pages))
        if processed_pages is not None:
            updates.append("processed_pages = ?")
            params.append(int(processed_pages))
        if failed_pages is not None:
            updates.append("failed_pages_json = ?")
            params.append(json.dumps(list(failed_pages), ensure_ascii=False))
        if ocr_pages is not None:
            updates.append("ocr_pages_json = ?")
            params.append(json.dumps(list(ocr_pages), ensure_ascii=False))
        if warnings is not None:
            updates.append("warnings_json = ?")
            params.append(json.dumps(list(warnings), ensure_ascii=False))
        if error is not None:
            updates.append("error = ?")
            params.append(str(error))
        if doc_id is not None:
            updates.append("doc_id = ?")
            params.append(str(doc_id))
        params.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE ingestion_jobs SET {', '.join(updates)} WHERE job_id = ?", params)
        return self.get_ingestion_job(job_id)

    @staticmethod
    def _row_to_job(r: sqlite3.Row) -> Dict[str, Any]:
        keys = set(r.keys())
        return {
            "job_id": r["job_id"],
            "filename": r["filename"],
            "status": r["status"],
            "stage": r["stage"],
            "progress_pct": int(r["progress_pct"]) if "progress_pct" in keys else 0,
            "total_pages": int(r["total_pages"]) if "total_pages" in keys else 0,
            "processed_pages": int(r["processed_pages"]) if "processed_pages" in keys else 0,
            "failed_pages": json.loads((r["failed_pages_json"] if "failed_pages_json" in keys else "[]") or "[]"),
            "ocr_pages": json.loads((r["ocr_pages_json"] if "ocr_pages_json" in keys else "[]") or "[]"),
            "warnings": json.loads((r["warnings_json"] if "warnings_json" in keys else "[]") or "[]"),
            "error": (r["error"] if "error" in keys else "") or "",
            "doc_id": (r["doc_id"] if "doc_id" in keys else "") or "",
            "created_at": float(r["created_at"]) if "created_at" in keys else 0.0,
            "updated_at": float(r["updated_at"]) if "updated_at" in keys else 0.0,
        }

    def get_ingestion_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ingestion_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_ingestion_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ingestion_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    # ------------------------------------------------------------------
    # Multi-Notebook Workspaces, Pinned Studio Notes & Briefing Cache (v7.0)
    # ------------------------------------------------------------------
    def ensure_default_notebook(self, user_id: Optional[int] = None) -> Dict[str, Any]:
        ukey = self._user_key(user_id)
        nb_id = "default" if ukey == "guest" else f"default_{ukey}"
        now = time.time()
        with self._write_lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO notebooks(notebook_id, owner_key, title, description, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (nb_id, ukey, "Sổ tay mặc định", "Kho tài liệu & nghiên cứu chính", now, now),
                )
                row = conn.execute("SELECT * FROM notebooks WHERE notebook_id = ?", (nb_id,)).fetchone()
        return self._format_notebook_row(row)

    def _format_notebook_row(self, row: sqlite3.Row) -> Dict[str, Any]:
        with self._connect() as conn:
            doc_rows = conn.execute(
                "SELECT doc_id, enabled, document_version FROM notebook_documents WHERE notebook_id = ?",
                (row["notebook_id"],),
            ).fetchall()
            note_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM studio_notes WHERE notebook_id = ? AND owner_key = ?",
                    (row["notebook_id"], row["owner_key"]),
                ).fetchone()[0]
            )
        return {
            "notebook_id": row["notebook_id"],
            "owner_key": row["owner_key"],
            "title": row["title"],
            "description": row["description"],
            "is_default": row["notebook_id"].startswith("default"),
            "doc_ids": [r["doc_id"] for r in doc_rows if int(r["enabled"]) == 1],
            "all_doc_ids": [r["doc_id"] for r in doc_rows],
            "note_count": note_cnt,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_notebooks(self, user_id: Optional[int] = None) -> List[Dict[str, Any]]:
        self.ensure_default_notebook(user_id)
        ukey = self._user_key(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notebooks WHERE owner_key = ? ORDER BY (CASE WHEN notebook_id LIKE 'default%' THEN 0 ELSE 1 END), updated_at DESC",
                (ukey,),
            ).fetchall()
        return [self._format_notebook_row(r) for r in rows]

    def get_notebook(self, notebook_id: str, user_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
        ukey = self._user_key(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM notebooks WHERE notebook_id = ? AND owner_key = ?",
                (notebook_id, ukey),
            ).fetchone()
            if row is None and notebook_id == "default":
                return self.ensure_default_notebook(user_id)
        return self._format_notebook_row(row) if row is not None else None

    def create_notebook(
        self,
        title: str,
        description: str = "",
        doc_ids: Optional[List[str]] = None,
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        clean_title = (title or "").strip()[:120]
        if not clean_title:
            raise ValueError("Tên sổ tay không được để trống.")
        ukey = self._user_key(user_id)
        nb_id = f"nb_{secrets.token_hex(6)}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO notebooks(notebook_id, owner_key, title, description, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (nb_id, ukey, clean_title, (description or "").strip()[:300], now, now),
            )
            for did in (doc_ids or []):
                conn.execute(
                    "INSERT OR REPLACE INTO notebook_documents(notebook_id, doc_id, enabled, document_version, updated_at) "
                    "VALUES (?, ?, 1, 1, ?)",
                    (nb_id, str(did), now),
                )
        return self.get_notebook(nb_id, user_id=user_id)  # type: ignore[return-value]

    def update_notebook(
        self,
        notebook_id: str,
        *,
        title: Optional[str] = None,
        description: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        user_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        nb = self.get_notebook(notebook_id, user_id=user_id)
        if nb is None:
            return None
        actual_id = nb["notebook_id"]
        now = time.time()
        with self._connect() as conn:
            if title is not None or description is not None:
                new_t = (title.strip()[:120] if title is not None and title.strip() else nb["title"])
                new_d = (description.strip()[:300] if description is not None else nb["description"])
                conn.execute(
                    "UPDATE notebooks SET title = ?, description = ?, updated_at = ? WHERE notebook_id = ?",
                    (new_t, new_d, now, actual_id),
                )
            if doc_ids is not None:
                conn.execute("DELETE FROM notebook_documents WHERE notebook_id = ?", (actual_id,))
                for did in dict.fromkeys(str(x) for x in doc_ids if x):
                    conn.execute(
                        "INSERT INTO notebook_documents(notebook_id, doc_id, enabled, document_version, updated_at) "
                        "VALUES (?, ?, 1, 1, ?)",
                        (actual_id, did, now),
                    )
                conn.execute("UPDATE notebooks SET updated_at = ? WHERE notebook_id = ?", (now, actual_id))
        return self.get_notebook(actual_id, user_id=user_id)

    def delete_notebook(self, notebook_id: str, user_id: Optional[int] = None) -> bool:
        nb = self.get_notebook(notebook_id, user_id=user_id)
        if nb is None or nb["is_default"]:
            return False
        actual_id = nb["notebook_id"]
        ukey = self._user_key(user_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM notebook_documents WHERE notebook_id = ?", (actual_id,))
            conn.execute("DELETE FROM studio_notes WHERE notebook_id = ? AND owner_key = ?", (actual_id, ukey))
            conn.execute("DELETE FROM notebook_briefings WHERE notebook_id = ?", (actual_id,))
            cur = conn.execute("DELETE FROM notebooks WHERE notebook_id = ? AND owner_key = ?", (actual_id, ukey))
        return cur.rowcount > 0

    def list_studio_notes(self, notebook_id: str, user_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        nb = self.get_notebook(notebook_id, user_id=user_id)
        actual_id = nb["notebook_id"] if nb else notebook_id
        ukey = self._user_key(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM studio_notes WHERE notebook_id = ? AND owner_key = ? ORDER BY created_at DESC LIMIT ?",
                (actual_id, ukey, limit),
            ).fetchall()
        out = []
        for r in rows:
            try:
                cits = json.loads(r["citations_json"] or "[]")
            except Exception:
                cits = []
            out.append(
                {
                    "note_id": r["note_id"],
                    "notebook_id": r["notebook_id"],
                    "note_type": r["note_type"],
                    "title": r["title"],
                    "content": r["content"],
                    "source_query": r["source_query"],
                    "citations": cits,
                    "pinned": bool(r["pinned"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def create_studio_note(
        self,
        notebook_id: str,
        *,
        title: str,
        content: str,
        note_type: str = "answer_note",
        source_query: str = "",
        citations: Optional[List[Dict[str, Any]]] = None,
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        nb = self.get_notebook(notebook_id, user_id=user_id)
        if nb is None:
            raise KeyError(f"Không tìm thấy sổ tay '{notebook_id}' hoặc không có quyền truy cập.")
        actual_id = nb["notebook_id"]
        ukey = self._user_key(user_id)
        note_id = f"note_{secrets.token_hex(6)}"
        now = time.time()
        clean_title = (title or "Ghi chú").strip()[:160]
        clean_content = (content or "").strip()[:12000]
        if not clean_content:
            raise ValueError("Nội dung ghi chú không được để trống.")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO studio_notes(note_id, notebook_id, owner_key, note_type, title, content, source_query, citations_json, pinned, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
                (
                    note_id,
                    actual_id,
                    ukey,
                    (note_type or "answer_note")[:40],
                    clean_title,
                    clean_content,
                    (source_query or "").strip()[:500],
                    json.dumps(citations or [], ensure_ascii=False),
                    now,
                ),
            )
        return {
            "note_id": note_id,
            "notebook_id": actual_id,
            "note_type": (note_type or "answer_note")[:40],
            "title": clean_title,
            "content": clean_content,
            "source_query": (source_query or "").strip()[:500],
            "citations": citations or [],
            "pinned": True,
            "created_at": now,
        }

    def delete_studio_note(
        self,
        note_id: str,
        user_id: Optional[int] = None,
        notebook_id: Optional[str] = None,
    ) -> bool:
        ukey = self._user_key(user_id)
        if notebook_id is not None:
            nb = self.get_notebook(notebook_id, user_id=user_id)
            if nb is None:
                return False
            actual_nb_id = nb["notebook_id"]
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM studio_notes WHERE note_id = ? AND notebook_id = ? AND owner_key = ?",
                    (note_id, actual_nb_id, ukey),
                )
            return cur.rowcount > 0
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM studio_notes WHERE note_id = ? AND owner_key = ?", (note_id, ukey))
        return cur.rowcount > 0

    def get_cached_briefing(self, notebook_id: str, scope_fingerprint: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT briefing_json FROM notebook_briefings WHERE notebook_id = ? AND scope_fingerprint = ?",
                (notebook_id, scope_fingerprint),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["briefing_json"])
        except Exception:
            return None

    def save_cached_briefing(self, notebook_id: str, scope_fingerprint: str, briefing: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO notebook_briefings(notebook_id, scope_fingerprint, briefing_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (notebook_id, scope_fingerprint, json.dumps(briefing, ensure_ascii=False), time.time()),
            )

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            users = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])
            chats = int(conn.execute("SELECT COUNT(*) FROM chat_history").fetchone()[0])
            snaps = int(conn.execute("SELECT COUNT(*) FROM memory_snapshots").fetchone()[0])
            deltas = int(conn.execute("SELECT COUNT(*) FROM cms_l3_deltas").fetchone()[0])
            episodic = int(conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0])
            jobs = int(conn.execute("SELECT COUNT(*) FROM ingestion_jobs").fetchone()[0])
        return {
            "db_path": str(self.db_path),
            "users": users,
            "chat_messages": chats,
            "snapshots": snaps,
            "version_deltas": deltas,
            "episodic_entries": episodic,
            "ingestion_jobs": jobs,
        }
