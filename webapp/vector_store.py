"""
Level-0 Evidence Vector Store (100% Offline, 0% External LLM/API, 0 MB GPU VRAM).

Dual-Space Local Semantic Retrieval:
  1. Bilingual (VI + EN) Concept-Bridged Feature Hashing (384-d L2-normalized float32):
     stopword-filtered unigrams, Vietnamese diacritic tokens, bigrams, char 3-grams,
     plus general bilingual concept equivalence clusters.
  2. Corpus-Trained Latent Semantic Analysis (LSA via TF-IDF + TruncatedSVD):
     learns corpus-specific co-occurrence semantics directly from active documents
     with ZERO pre-trained external weights and ZERO anisotropy on OOD queries.
  3. Safe persistence: embedder_id cache versioning + atomic os.replace() disk writes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


EMBEDDER_ID = "dual_hash_concept_lsa_v2"


def _normalize_for_embed(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D").lower()
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip()


_EMBED_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "not",
    "can", "will", "what", "which", "who", "when", "where", "why", "how", "into", "about",
    "cua", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong", "hay", "nay", "kia",
    "toi", "minh", "ban", "giup", "theo", "nhu", "khi", "den", "tai", "tu", "la", "va", "co", "ve",
})

# General-purpose bilingual (VI <-> EN) & academic/engineering concept clusters (0% external model).
# Only fires when a specific concept term appears; capped at 1 projection per cluster per text.
_SEMANTIC_CONCEPT_CLUSTERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("c_security", ("bao mat", "ma hoa", "toan ven", "xac thuc", "an toan", "mat khau", "chu ky so", "security", "encrypt", "encryption", "integrity", "auth", "authentication", "sha256", "sha-256", "aes", "rsa", "tls", "ssl", "hash")),
    ("c_memory", ("bo nho", "luu tru", "tri nho", "ghi nho", "memory", "storage", "cache", "cms", "continuum", "episodic", "associative", "retention")),
    ("c_continual", ("hoc lien tuc", "quen tham khoc", "cap nhat lien tuc", "continual", "continuum", "forgetting", "catastrophic", "consolidation", "plasticity")),
    ("c_optimization", ("toi uu", "toi uu hoa", "cap nhat trong so", "gradient", "optimizer", "optimization", "momentum", "dgd", "muon", "sgd", "adam", "loss")),
    ("c_architecture", ("kien truc", "cau truc", "thiet ke he thong", "mo hinh", "architecture", "design", "backbone", "framework", "pipeline", "module", "component")),
    ("c_performance", ("hieu nang", "toc do", "do tre", "thong luong", "nhanh", "cham", "performance", "latency", "throughput", "speed", "benchmark", "runtime", "vram", "ram")),
    ("c_network", ("truyen tin", "truyen tep", "gui file", "mang", "giao thuc", "ket noi", "dong bo", "socket", "tcp", "udp", "http", "websocket", "transfer", "protocol", "network", "messaging", "chat")),
    ("c_audio_voice", ("goi thoai", "am thanh", "giong noi", "loc khoang lang", "nhieu", "voice", "audio", "speech", "vad", "silence", "noise", "webrtc", "call")),
    ("c_database", ("co so du lieu", "csdl", "truy van", "bang du lieu", "chi muc", "database", "sql", "sqlite", "postgres", "query", "index", "schema", "record")),
    ("c_retrieval", ("truy xuat", "tim kiem", "truy hoi", "xep hang", "ngu nghia", "retrieval", "search", "rag", "ranking", "semantic", "bm25", "vector", "embedding", "recall")),
    ("c_summary", ("tom tat", "tong quan", "khai quat", "tong hop", "ket luan", "summary", "summarize", "overview", "abstract", "conclusion", "synthesis")),
    ("c_advantage", ("uu diem", "loi ich", "diem manh", "vuot troi", "hieu qua", "advantage", "benefit", "strength", "pro", "improvement", "outperform")),
    ("c_limitation", ("nhuoc diem", "han che", "kho khan", "thach thuc", "rui ro", "limitation", "drawback", "weakness", "challenge", "risk", "tradeoff")),
    ("c_workflow", ("quy trinh", "luong xu ly", "cac buoc", "workflow", "procedure", "lifecycle", "step by step")),
    ("c_evaluation", ("danh gia", "kiem thu", "thuc nghiem", "ket qua", "so lieu", "do chinh xac", "evaluation", "experiment", "result", "accuracy", "perplexity", "f1", "metric", "ablation")),
    ("c_training", ("huan luyen", "dao tao", "tien huan luyen", "tinh chinh", "training", "train", "pretrain", "finetune", "sft", "checkpoint", "epoch")),
    ("c_context_len", ("ngu canh dai", "cua so ngu canh", "do dai", "long context", "context window", "niah", "babilong", "longhealth", "16k", "100k")),
    ("c_author", ("tac gia", "nguoi viet", "sang tac", "bien soan", "nhom thuc hien", "author", "writer", "creator", "composed")),
    ("c_definition", ("khai niem", "dinh nghia", "ban chat", "la gi", "y nghia", "concept", "definition", "meaning", "paradigm")),
    ("c_ui_ux", ("giao dien", "nguoi dung", "trai nghiem", "man hinh", "bieu do", "interface", "frontend", "dashboard", "visualization", "ux")),
    ("c_error", ("loi", "su co", "ngoai le", "khac phuc", "sua loi", "error", "bug", "exception", "fault", "failure", "debug", "fix")),
    ("c_comparison", ("so sanh", "doi chieu", "khac biet", "tuong dong", "compare", "comparison", "versus", "baseline", "contrast")),
    ("c_compression", ("nen du lieu", "giam kich thuoc", "luong tu hoa", "compression", "quantization", "int8", "pruning", "compact")),
    ("c_formula", ("cong thuc toan", "phuong trinh", "toan hoc", "bien doi", "equation", "formula", "theorem", "derivation", "matrix")),
    ("c_user_auth", ("dang nhap", "dang ky", "tai khoan", "phan quyen", "phien lam viec", "login", "register", "account", "session", "oauth", "token", "permission")),
)

# Precompile boundary-aware regexes for concept phrases to avoid substring false hits (e.g. "ram" inside "diagram")
_CONCEPT_REGEXES: List[Tuple[str, re.Pattern]] = [
    (cid, re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + r")(?![a-z0-9])"))
    for cid, phrases in _SEMANTIC_CONCEPT_CLUSTERS
]


# Multi-word bilingual phrase -> canonical cross-lingual search tokens (0% external model, 0 OOD noise)
_BILINGUAL_PHRASE_BRIDGE: Dict[str, Tuple[str, ...]] = {
    "bao mat": ("security", "encryption", "integrity", "auth", "aes", "sha"),
    "ma hoa": ("encryption", "encrypt", "aes", "rsa", "cipher", "tls"),
    "toan ven": ("integrity", "sha", "sha256", "checksum", "hash"),
    "xac thuc": ("authentication", "auth", "login", "token", "oauth"),
    "gui file": ("file", "transfer", "socket", "upload", "tcp"),
    "truyen tep": ("file", "transfer", "socket", "tcp", "network"),
    "truyen tin": ("messaging", "chat", "socket", "network", "protocol"),
    "bo nho": ("memory", "storage", "cache", "cms", "continuum"),
    "hieu nang": ("performance", "latency", "throughput", "benchmark", "speed"),
    "do tre": ("latency", "delay", "ms", "runtime"),
    "co so du lieu": ("database", "sql", "sqlite", "postgres", "query"),
    "loc khoang lang": ("vad", "silence", "voice", "audio", "noise"),
    "goi thoai": ("voice", "call", "audio", "speech", "webrtc"),
    "giao dien": ("interface", "frontend", "ui", "dashboard"),
    "kiem thu": ("testing", "test", "pytest", "evaluation", "benchmark"),
    "kien truc": ("architecture", "design", "backbone", "framework", "pipeline"),
    "toi uu hoa": ("optimization", "optimizer", "gradient", "momentum"),
    "quen tham khoc": ("catastrophic", "forgetting", "continual"),
    "ngu canh dai": ("long", "context", "niah", "16k"),
    "security": ("bao", "mat", "ma", "hoa", "toan", "ven"),
    "encryption": ("ma", "hoa", "bao", "mat"),
    "integrity": ("toan", "ven", "nguyen", "ven"),
    "file transfer": ("truyen", "tep", "gui", "file"),
    "database": ("co", "so", "du", "lieu", "csdl"),
    "performance": ("hieu", "nang", "toc", "do", "do", "tre"),
    "latency": ("do", "tre", "thoi", "gian"),
    "architecture": ("kien", "truc", "cau", "truc", "thiet", "ke"),
}


def expand_bilingual_bridge_terms(text: str) -> List[str]:
    """Expands explicit multi-word VI<->EN technical phrases for zero-overlap cross-lingual retrieval."""
    norm = _normalize_for_embed(text)
    if not norm:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for phrase, targets in _BILINGUAL_PHRASE_BRIDGE.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", norm):
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
    return out


def extract_concept_tags(text: str) -> List[str]:
    """Returns matched bilingual semantic concept cluster IDs for normalized text."""
    norm = _normalize_for_embed(text)
    if not norm:
        return []
    return [cid for cid, pat in _CONCEPT_REGEXES if pat.search(norm)]


def embed_text_local(text: str, dim: int = 384) -> np.ndarray:
    """
    Deterministic CPU-only bilingual (VI + EN) dense embedding (dim=384, L2-normalized float32).
    Uses stopword-filtered dual-accent words + bigrams + downweighted (0.2x) char 3-grams
    + bilingual concept equivalence clusters with sublinear TF capping (0 MB VRAM, 0% external models).
    """
    vec = np.zeros(dim, dtype=np.float32)
    raw_low = unicodedata.normalize("NFC", (text or "").lower())
    norm = _normalize_for_embed(text)
    if not norm:
        return vec

    words = [w for w in re.findall(r"[a-z0-9]+", norm) if (len(w) >= 2 or w.isdigit()) and w not in _EMBED_STOPWORDS]
    accent_words = [
        aw for aw in re.findall(r"[^\W_]{2,}", raw_low)
        if not aw.isascii() and _normalize_for_embed(aw) not in _EMBED_STOPWORDS
    ]

    feat_weights: Dict[str, float] = {}
    tf_cap: Dict[str, int] = {}

    for w in words:
        c = tf_cap.get(w, 0) + 1
        tf_cap[w] = c
        if c <= 3:
            key = f"w:{w}"
            feat_weights[key] = feat_weights.get(key, 0.0) + (1.0 / (1.0 + 0.5 * (c - 1)))
        if c == 1 and len(w) >= 5:
            for i in range(len(w) - 2):
                ck = f"c:{w[i : i + 3]}"
                feat_weights[ck] = feat_weights.get(ck, 0.0) + 0.20

    # Preserve exact Vietnamese diacritics (e.g. bán vs bản vs bàn) at 0.90 weight
    ac_cap: Dict[str, int] = {}
    for aw in accent_words:
        c = ac_cap.get(aw, 0) + 1
        ac_cap[aw] = c
        if c <= 2:
            ak = f"a:{aw}"
            feat_weights[ak] = feat_weights.get(ak, 0.0) + 0.90

    for i in range(len(words) - 1):
        bk = f"b:{words[i]}_{words[i + 1]}"
        if bk not in feat_weights:
            feat_weights[bk] = 1.20

    # Bilingual semantic concept cluster projection (enables VI<->EN & paraphrase semantic bridging)
    for cid in extract_concept_tags(norm):
        # Spread across 2 deterministic orthogonal hash slots to reduce collisions
        feat_weights[f"sem1:{cid}"] = 0.72
        feat_weights[f"sem2:{cid}"] = 0.72

    for feat, wgt in feat_weights.items():
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * wgt

    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-8:
        vec /= nrm
    return vec


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(str(tmp), arr)
    os.replace(str(tmp), str(path))


class LocalVectorStore:
    """
    Unified local vector store supporting Qdrant local, ChromaDB local, or NumPy + LSA dual-space store.
    100% offline, 0% external LLM/API, 0 MB GPU VRAM.
    """

    COLLECTION = "struct_hope_evidence"

    def __init__(self, data_dir: Path, dim: int = 384, preferred: str = "auto") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.embedder_id = EMBEDDER_ID
        self.backend = "numpy_local"
        self.store_path = self.data_dir / "vectors_local"
        self._client = None
        self._collection = None
        self._mem_meta: Dict[str, Dict[str, Any]] = {}
        self._mem_vecs: Dict[str, np.ndarray] = {}
        self._mat: Optional[np.ndarray] = None
        self._mat_ids: List[str] = []
        self._mat_doc_ids: List[str] = []
        self._mat_id_to_idx: Dict[str, int] = {}
        self._mat_dirty: bool = True
        self._cache_embedder_id: str = ""

        # Corpus-trained Latent Semantic Analysis (TF-IDF + TruncatedSVD) state (lazy-fitted on first search)
        self._lsa_vectorizer = None
        self._lsa_svd = None
        self._lsa_mat: Optional[np.ndarray] = None
        self._lsa_ready: bool = False
        self._lsa_dirty: bool = True

        if preferred in ("auto", "qdrant"):
            if self._try_init_qdrant():
                return
        if preferred in ("auto", "chroma", "chromadb"):
            if self._try_init_chroma():
                return
        self._init_numpy_fallback()

    @property
    def has_lsa(self) -> bool:
        if self._mat_dirty and self.backend == "numpy_local":
            self._rebuild_mem_matrix()
        if self._lsa_dirty and self.backend == "numpy_local":
            self._fit_lsa_index()
        return self._lsa_ready and self._lsa_mat is not None

    def _try_init_qdrant(self) -> bool:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            q_path = self.data_dir / "qdrant_local"
            q_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(q_path))
            existing = {c.name for c in client.get_collections().collections}
            if self.COLLECTION not in existing:
                client.create_collection(
                    collection_name=self.COLLECTION,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )
            self._client = client
            self.backend = "qdrant_local"
            self.store_path = q_path
            return True
        except Exception:
            return False

    def _try_init_chroma(self) -> bool:
        try:
            import chromadb

            c_path = self.data_dir / "chroma_local"
            c_path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(c_path))
            self._client = client
            self._collection = client.get_or_create_collection(
                name=self.COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            self.backend = "chromadb_local"
            self.store_path = c_path
            return True
        except Exception:
            return False

    def _init_numpy_fallback(self) -> None:
        self.backend = "numpy_local"
        self.store_path = self.data_dir / "vectors_local"
        self.store_path.mkdir(parents=True, exist_ok=True)
        meta_p = self.store_path / "meta.json"
        npy_p = self.store_path / "vectors.npy"
        ids_p = self.store_path / "ids.json"
        legacy_npz = self.store_path / "vectors.npz"
        if meta_p.exists() and npy_p.exists() and ids_p.exists():
            try:
                self._mem_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                raw_ids = json.loads(ids_p.read_text(encoding="utf-8"))
                if isinstance(raw_ids, dict):
                    self._cache_embedder_id = str(raw_ids.get("embedder_id", ""))
                    cids = list(raw_ids.get("ids", []))
                else:
                    self._cache_embedder_id = "legacy_v1"
                    cids = list(raw_ids)
                mat = np.load(str(npy_p)).astype(np.float32, copy=False)
                if mat.ndim == 2 and mat.shape[0] == len(cids) and mat.shape[1] == self.dim:
                    self._mem_vecs = {cid: mat[i] for i, cid in enumerate(cids) if cid in self._mem_meta}
                    self._mat_dirty = True
                    return
            except Exception:
                self._mem_meta, self._mem_vecs = {}, {}
        if meta_p.exists() and legacy_npz.exists():
            try:
                self._cache_embedder_id = "legacy_npz"
                self._mem_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                npz = np.load(str(legacy_npz))
                self._mem_vecs = {k: npz[k].astype(np.float32) for k in npz.files if k in self._mem_meta}
                self._mat_dirty = True
            except Exception:
                self._mem_meta, self._mem_vecs = {}, {}

    def _fit_lsa_index(self) -> None:
        """Fits corpus-trained TF-IDF + TruncatedSVD latent semantic space (0% external weights, <60ms)."""
        self._lsa_vectorizer = None
        self._lsa_svd = None
        self._lsa_mat = None
        self._lsa_ready = False
        self._lsa_dirty = False

        n_docs = len(self._mat_ids)
        if n_docs < 6:
            return
        try:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
        except Exception:
            return

        corpus_texts: List[str] = []
        for cid in self._mat_ids:
            m = self._mem_meta.get(cid, {})
            raw_t = m.get("embed_text") or f"{m.get('doc_name', '')} {m.get('section', '')} {m.get('text', '')}"
            norm_t = _normalize_for_embed(raw_t)
            ctags = extract_concept_tags(norm_t)
            if ctags:
                norm_t = norm_t + " " + " ".join(ctags)
            corpus_texts.append(norm_t)

        try:
            vec = TfidfVectorizer(
                token_pattern=r"[a-z0-9_]{2,}",
                stop_words=list(_EMBED_STOPWORDS),
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=4500,
                min_df=1,
                max_df=0.92,
                dtype=np.float32,
            )
            X = vec.fit_transform(corpus_texts)
            if X.shape[1] < 4:
                return
            n_comp = min(48, X.shape[0] - 1, X.shape[1] - 1)
            if n_comp < 3:
                return
            svd = TruncatedSVD(n_components=n_comp, n_iter=2, random_state=42)
            Z = svd.fit_transform(X).astype(np.float32, copy=False)
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            Z = Z / norms
            self._lsa_vectorizer = vec
            self._lsa_svd = svd
            self._lsa_mat = Z
            self._lsa_ready = True
        except Exception:
            self._lsa_vectorizer = None
            self._lsa_svd = None
            self._lsa_mat = None
            self._lsa_ready = False

    def _encode_lsa_query(self, text: str) -> Tuple[Optional[np.ndarray], float]:
        """Returns (unit_lsa_vec, coverage_scale) so 1 stray syllable on a long OOD query cannot inflate LSA cosine."""
        if not self._lsa_ready or self._lsa_vectorizer is None or self._lsa_svd is None:
            return None, 0.0
        norm_q = _normalize_for_embed(text)
        if not norm_q:
            return None, 0.0
        base_words = [w for w in re.findall(r"[a-z0-9]{2,}", norm_q) if w not in _EMBED_STOPWORDS]
        ctags = extract_concept_tags(norm_q)
        aug_q = norm_q + (" " + " ".join(ctags) if ctags else "")
        try:
            q_tfidf = self._lsa_vectorizer.transform([aug_q])
            nnz = int(q_tfidf.nnz)
            if nnz == 0:
                return None, 0.0
            total_terms = max(1, len(base_words))
            # Prevent single-syllable fluke (e.g. "noi" in "Cách nấu phở bò Hà Nội gia truyền")
            if total_terms >= 4 and nnz < 2 and not ctags:
                return None, 0.0
            cov_scale = min(1.0, math.sqrt(min(1.0, nnz / total_terms)))
            q_z = self._lsa_svd.transform(q_tfidf).astype(np.float32, copy=False)[0]
            nrm = float(np.linalg.norm(q_z))
            if nrm <= 1e-8:
                return None, 0.0
            return q_z / nrm, cov_scale
        except Exception:
            return None, 0.0

    def _rebuild_mem_matrix(self) -> None:
        if not self._mem_vecs:
            self._mat = None
            self._mat_ids = []
            self._mat_doc_ids = []
            self._mat_id_to_idx = {}
            self._lsa_vectorizer = None
            self._lsa_svd = None
            self._lsa_mat = None
            self._lsa_ready = False
            self._lsa_dirty = False
            self._mat_dirty = False
            return
        ids = [cid for cid in self._mem_vecs.keys() if cid in self._mem_meta]
        self._mat_ids = ids
        self._mat_doc_ids = [str(self._mem_meta[cid].get("doc_id", "")) for cid in ids]
        self._mat_id_to_idx = {cid: i for i, cid in enumerate(ids)}
        self._mat = np.stack([self._mem_vecs[cid] for cid in ids], axis=0).astype(np.float32, copy=False)
        self._fit_lsa_index()
        self._mat_dirty = False

    def _save_numpy_fallback(self) -> None:
        self._mat_dirty = True
        self._rebuild_mem_matrix()
        self._cache_embedder_id = self.embedder_id
        _atomic_write_text(
            self.store_path / "meta.json",
            json.dumps(self._mem_meta, ensure_ascii=False),
        )
        npy_p = self.store_path / "vectors.npy"
        ids_p = self.store_path / "ids.json"
        legacy_npz = self.store_path / "vectors.npz"
        if self._mat is not None and len(self._mat_ids) > 0:
            _atomic_save_npy(npy_p, self._mat)
            _atomic_write_text(
                ids_p,
                json.dumps({"embedder_id": self.embedder_id, "ids": self._mat_ids}, ensure_ascii=False),
            )
        else:
            npy_p.unlink(missing_ok=True)
            ids_p.unlink(missing_ok=True)
        if legacy_npz.exists():
            try:
                legacy_npz.unlink()
            except OSError:
                pass

    def stored_chunk_ids(self) -> Optional[Set[str]]:
        """Returns indexed chunk IDs ONLY when cache embedder_id matches current encoder."""
        if self.backend == "numpy_local":
            if self._cache_embedder_id != self.embedder_id:
                return set()
            return set(self._mem_vecs.keys())
        return None

    @staticmethod
    def _point_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"struct_hope:{chunk_id}"))

    @staticmethod
    def _chunk_embed_text(ch: Dict[str, Any]) -> str:
        if ch.get("embed_text"):
            return str(ch["embed_text"])
        doc_short = str(ch.get("doc_name", "")).split(" (")[0]
        sec = str(ch.get("section", ""))
        txt = str(ch.get("text", ""))
        return f"{doc_short} | {sec}\n{txt}".strip()

    def upsert_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        if not chunks:
            return 0
        if self.backend == "qdrant_local":
            from qdrant_client.models import PointStruct

            points = []
            for ch in chunks:
                cid = str(ch["chunk_id"])
                vec = embed_text_local(self._chunk_embed_text(ch), dim=self.dim)
                points.append(
                    PointStruct(
                        id=self._point_uuid(cid),
                        vector=vec.tolist(),
                        payload={
                            "chunk_id": cid,
                            "doc_id": str(ch["doc_id"]),
                            "doc_name": str(ch["doc_name"]),
                            "section": str(ch.get("section", "")),
                            "text": str(ch.get("text", "")),
                        },
                    )
                )
            self._client.upsert(collection_name=self.COLLECTION, points=points)
            return len(points)

        if self.backend == "chromadb_local":
            ids, embeddings, docs, metas = [], [], [], []
            for ch in chunks:
                cid = str(ch["chunk_id"])
                vec = embed_text_local(self._chunk_embed_text(ch), dim=self.dim)
                ids.append(cid)
                embeddings.append(vec.tolist())
                docs.append(str(ch.get("text", "")))
                metas.append(
                    {
                        "chunk_id": cid,
                        "doc_id": str(ch["doc_id"]),
                        "doc_name": str(ch["doc_name"]),
                        "section": str(ch.get("section", "")),
                    }
                )
            self._collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)
            return len(ids)

        for ch in chunks:
            cid = str(ch["chunk_id"])
            emb_txt = self._chunk_embed_text(ch)
            self._mem_vecs[cid] = embed_text_local(emb_txt, dim=self.dim)
            self._mem_meta[cid] = {
                "chunk_id": cid,
                "doc_id": str(ch["doc_id"]),
                "doc_name": str(ch["doc_name"]),
                "section": str(ch.get("section", "")),
                "text": str(ch.get("text", "")),
                "embed_text": emb_txt[:2200],
            }
        self._save_numpy_fallback()
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        if self.backend == "qdrant_local":
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            self._client.delete(
                collection_name=self.COLLECTION,
                points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
            )
        elif self.backend == "chromadb_local":
            self._collection.delete(where={"doc_id": doc_id})
        else:
            drop_ids = [cid for cid, m in self._mem_meta.items() if m.get("doc_id") == doc_id]
            for cid in drop_ids:
                self._mem_meta.pop(cid, None)
                self._mem_vecs.pop(cid, None)
            self._save_numpy_fallback()

    def clear(self) -> None:
        if self.backend == "qdrant_local":
            from qdrant_client.models import Distance, VectorParams

            self._client.recreate_collection(
                collection_name=self.COLLECTION,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        elif self.backend == "chromadb_local":
            self._client.delete_collection(self.COLLECTION)
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            self._mem_meta.clear()
            self._mem_vecs.clear()
            self._save_numpy_fallback()

    def _compute_dual_sims(self, query: str, alias_expanded_query: Optional[str] = None) -> Tuple[Optional[np.ndarray], bool]:
        """Computes fused dual-space similarities (Hash+Concept + Corpus LSA) over all stored chunks."""
        if self._mat_dirty:
            self._rebuild_mem_matrix()
        if self._mat is None or not self._mat_ids:
            return None, False
        if self._lsa_dirty:
            self._fit_lsa_index()

        q_text = alias_expanded_query or query
        q_vec = embed_text_local(q_text, dim=self.dim)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return None, False

        hash_sims = self._mat @ q_vec
        q_lsa, cov_scale = self._encode_lsa_query(q_text)
        if q_lsa is not None and self._lsa_mat is not None and cov_scale > 0.0:
            lsa_sims = np.maximum(0.0, self._lsa_mat @ q_lsa) * float(cov_scale)
            # Blend hash+concept similarity with coverage-scaled corpus LSA similarity
            sims = np.maximum(0.68 * hash_sims + 0.32 * lsa_sims, 0.72 * lsa_sims)
            return sims.astype(np.float32, copy=False), True
        return hash_sims.astype(np.float32, copy=False), False

    def search_with_stats(
        self,
        query: str,
        top_k: int = 12,
        allowed_doc_ids: Optional[Set[str]] = None,
        alias_expanded_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Searches top-K passages AND returns corpus background distribution stats
        (n_active, median, mad, p75, max, lsa_active) for calibrated Dual-Path Refusal Guard.
        """
        empty_stats = {"n_active": 0, "median": 0.0, "mad": 0.0, "p75": 0.0, "max": 0.0, "lsa_active": False}
        if self.backend != "numpy_local":
            hits = self.search(alias_expanded_query or query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
            vals = np.array([h["vector_score"] for h in hits], dtype=np.float32) if hits else np.array([], dtype=np.float32)
            stats = dict(empty_stats)
            if vals.size:
                med = float(np.median(vals))
                stats.update({
                    "n_active": int(vals.size),
                    "median": round(med, 4),
                    "mad": round(float(np.median(np.abs(vals - med))), 4),
                    "p75": round(float(np.percentile(vals, 75)), 4),
                    "max": round(float(vals.max()), 4),
                })
            return {"hits": hits, "stats": stats}

        if allowed_doc_ids is not None and not allowed_doc_ids:
            return {"hits": [], "stats": empty_stats}

        sims, lsa_active = self._compute_dual_sims(query, alias_expanded_query=alias_expanded_query)
        if sims is None:
            return {"hits": [], "stats": empty_stats}

        if allowed_doc_ids is not None:
            mask = np.fromiter((did in allowed_doc_ids for did in self._mat_doc_ids), dtype=bool, count=len(self._mat_doc_ids))
            active_sims = sims[mask]
            masked_sims = np.where(mask, sims, -1.0)
        else:
            active_sims = sims
            masked_sims = sims

        if active_sims.size == 0:
            return {"hits": [], "stats": empty_stats}

        med = float(np.median(active_sims))
        mad = float(np.median(np.abs(active_sims - med)))
        p75 = float(np.percentile(active_sims, 75))
        s_max = float(active_sims.max())
        stats = {
            "n_active": int(active_sims.size),
            "median": round(med, 4),
            "mad": round(mad, 4),
            "p75": round(p75, 4),
            "max": round(s_max, 4),
            "lsa_active": bool(lsa_active),
        }

        pos_idx = np.flatnonzero(masked_sims > 0.0)
        if pos_idx.size == 0:
            return {"hits": [], "stats": stats}

        if pos_idx.size > top_k:
            sub_scores = masked_sims[pos_idx]
            part = np.argpartition(sub_scores, -top_k)[-top_k:]
            top_idx = pos_idx[part[np.argsort(sub_scores[part])[::-1]]]
        else:
            top_idx = pos_idx[np.argsort(masked_sims[pos_idx])[::-1]]

        out_hits: List[Dict[str, Any]] = []
        for idx in top_idx:
            cid = self._mat_ids[int(idx)]
            m = self._mem_meta.get(cid)
            if m is None:
                continue
            out_hits.append(
                {
                    "chunk_id": m["chunk_id"],
                    "doc_id": m["doc_id"],
                    "doc_name": m["doc_name"],
                    "section": m["section"],
                    "text": m["text"],
                    "vector_score": round(float(masked_sims[int(idx)]), 4),
                }
            )
        return {"hits": out_hits, "stats": stats}

    def score_chunk_ids(
        self,
        query: str,
        chunk_ids: Sequence[str],
        alias_expanded_query: Optional[str] = None,
    ) -> Dict[str, float]:
        """Returns exact dual-space vector scores for arbitrary chunk_ids (prevents 0.0 blindspots outside top-K)."""
        if not chunk_ids or self.backend != "numpy_local":
            return {}
        sims, _ = self._compute_dual_sims(query, alias_expanded_query=alias_expanded_query)
        if sims is None:
            return {}
        out: Dict[str, float] = {}
        for cid in chunk_ids:
            idx = self._mat_id_to_idx.get(cid)
            if idx is not None:
                out[cid] = round(max(0.0, float(sims[idx])), 4)
        return out

    def get_chunk_vectors(self, chunk_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        """Returns L2-normalized chunk vectors for Vector MMR redundancy filtering."""
        if self.backend != "numpy_local":
            return {}
        if self._mat_dirty:
            self._rebuild_mem_matrix()
        out: Dict[str, np.ndarray] = {}
        for cid in chunk_ids:
            v = self._mem_vecs.get(cid)
            if v is not None:
                out[cid] = v
        return out

    def score_texts(self, query: str, texts: Sequence[str]) -> List[float]:
        """Batched scoring of arbitrary candidate sentences/sub-windows against query (<3ms)."""
        if not texts:
            return []
        q_vec = embed_text_local(query, dim=self.dim)
        q_norm = float(np.linalg.norm(q_vec))
        t_vecs = np.stack([embed_text_local(t, dim=self.dim) for t in texts], axis=0)
        h_scores = np.maximum(0.0, t_vecs @ q_vec) if q_norm > 1e-8 else np.zeros(len(texts), dtype=np.float32)

        q_lsa, cov_scale = self._encode_lsa_query(query) if self.has_lsa else (None, 0.0)
        if q_lsa is not None and cov_scale > 0.0 and self._lsa_vectorizer is not None and self._lsa_svd is not None:
            try:
                norm_texts = []
                for t in texts:
                    nt = _normalize_for_embed(t)
                    ct = extract_concept_tags(nt)
                    norm_texts.append(nt + (" " + " ".join(ct) if ct else ""))
                X_t = self._lsa_vectorizer.transform(norm_texts)
                Z_t = self._lsa_svd.transform(X_t).astype(np.float32, copy=False)
                norms = np.linalg.norm(Z_t, axis=1, keepdims=True)
                norms = np.where(norms > 1e-8, norms, 1.0)
                Z_t = Z_t / norms
                l_scores = np.maximum(0.0, Z_t @ q_lsa) * float(cov_scale)
                fused = np.maximum(0.68 * h_scores + 0.32 * l_scores, 0.72 * l_scores)
                return [round(float(v), 4) for v in fused]
            except Exception:
                pass
        return [round(float(v), 4) for v in h_scores]

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        if self.backend == "numpy_local":
            return self.search_with_stats(query=query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)["hits"]

        q_vec = embed_text_local(query, dim=self.dim)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return []

        if self.backend == "qdrant_local":
            from qdrant_client.models import FieldCondition, Filter, MatchAny

            q_filter = None
            if allowed_doc_ids is not None:
                if not allowed_doc_ids:
                    return []
                q_filter = Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=sorted(allowed_doc_ids)))])
            if hasattr(self._client, "query_points"):
                resp = self._client.query_points(
                    collection_name=self.COLLECTION,
                    query=q_vec.tolist(),
                    query_filter=q_filter,
                    limit=top_k,
                )
                hits = resp.points
            else:
                hits = self._client.search(
                    collection_name=self.COLLECTION,
                    query_vector=q_vec.tolist(),
                    query_filter=q_filter,
                    limit=top_k,
                )
            return [
                {
                    "chunk_id": h.payload["chunk_id"],
                    "doc_id": h.payload["doc_id"],
                    "doc_name": h.payload["doc_name"],
                    "section": h.payload["section"],
                    "text": h.payload["text"],
                    "vector_score": round(float(h.score), 4),
                }
                for h in hits
            ]

        if self.backend == "chromadb_local":
            where = None
            if allowed_doc_ids is not None:
                if not allowed_doc_ids:
                    return []
                where = {"doc_id": {"$in": sorted(allowed_doc_ids)}}
            res = self._collection.query(query_embeddings=[q_vec.tolist()], n_results=top_k, where=where)
            out: List[Dict[str, Any]] = []
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for cid, doc_txt, meta, dist in zip(ids, docs, metas, dists):
                out.append(
                    {
                        "chunk_id": cid,
                        "doc_id": meta["doc_id"],
                        "doc_name": meta["doc_name"],
                        "section": meta["section"],
                        "text": doc_txt,
                        "vector_score": round(max(0.0, 1.0 - float(dist)), 4),
                    }
                )
            return out

        return []

    def count(self) -> int:
        if self.backend == "qdrant_local":
            return int(self._client.count(collection_name=self.COLLECTION, exact=True).count)
        if self.backend == "chromadb_local":
            return int(self._collection.count())
        return len(self._mem_vecs)

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "embedder_id": self.embedder_id,
            "lsa_active": self.has_lsa,
            "path": str(self.store_path),
            "dim": self.dim,
            "indexed_passages": self.count(),
        }
