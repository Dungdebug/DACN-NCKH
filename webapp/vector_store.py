"""
Level-0 Evidence Vector Store (Local Qdrant or ChromaDB, with zero-dependency local fallback).

Stores dense passage embeddings for the evidence citation branch without consuming GPU VRAM:
  1. Primary: `qdrant-client` local disk mode (`QdrantClient(path=...)`)
  2. Secondary: `chromadb` local disk mode (`chromadb.PersistentClient(path=...)`)
  3. Fallback: persisted NumPy cosine store (`vectors_fallback.npz` + `meta.json`) so the
     server never fails to start if neither optional vector package is installed yet.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np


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


def embed_text_local(text: str, dim: int = 384) -> np.ndarray:
    """
    Deterministic CPU-only bilingual (VI + EN) dense embedding (dim=384, L2-normalized float32).
    Uses stopword-filtered dual-accent words + bigrams + downweighted (0.2x) char 3-grams
    with sublinear TF capping to minimize hash collisions across 8-20+ multi-document collections (0 MB VRAM).
    """
    vec = np.zeros(dim, dtype=np.float32)
    raw_low = unicodedata.normalize("NFC", (text or "").lower())
    norm = _normalize_for_embed(text)
    if not norm:
        return vec

    words = [w for w in re.findall(r"[a-z0-9]+", norm) if (len(w) >= 2 or w.isdigit()) and w not in _EMBED_STOPWORDS]
    accent_words = [aw for aw in re.findall(r"[^\W_]{2,}", raw_low) if not aw.isascii() and _normalize_for_embed(aw) not in _EMBED_STOPWORDS]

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


class LocalVectorStore:
    """Unified local vector store supporting Qdrant local, ChromaDB local, or NumPy fallback."""

    COLLECTION = "struct_hope_evidence"

    def __init__(self, data_dir: Path, dim: int = 384, preferred: str = "auto") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.backend = "numpy_local"
        self.store_path = self.data_dir / "vectors_local"
        self._client = None
        self._collection = None
        self._mem_meta: Dict[str, Dict[str, Any]] = {}
        self._mem_vecs: Dict[str, np.ndarray] = {}
        self._mat: Optional[np.ndarray] = None
        self._mat_ids: List[str] = []
        self._mat_doc_ids: List[str] = []
        self._mat_dirty: bool = True

        if preferred in ("auto", "qdrant"):
            if self._try_init_qdrant():
                return
        if preferred in ("auto", "chroma", "chromadb"):
            if self._try_init_chroma():
                return
        self._init_numpy_fallback()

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
                cids = json.loads(ids_p.read_text(encoding="utf-8"))
                mat = np.load(str(npy_p)).astype(np.float32, copy=False)
                if mat.ndim == 2 and mat.shape[0] == len(cids) and mat.shape[1] == self.dim:
                    self._mem_vecs = {cid: mat[i] for i, cid in enumerate(cids) if cid in self._mem_meta}
                    self._mat_dirty = True
                    return
            except Exception:
                self._mem_meta, self._mem_vecs = {}, {}
        if meta_p.exists() and legacy_npz.exists():
            try:
                self._mem_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                npz = np.load(str(legacy_npz))
                self._mem_vecs = {k: npz[k].astype(np.float32) for k in npz.files if k in self._mem_meta}
                self._mat_dirty = True
            except Exception:
                self._mem_meta, self._mem_vecs = {}, {}

    def _rebuild_mem_matrix(self) -> None:
        if not self._mem_vecs:
            self._mat = None
            self._mat_ids = []
            self._mat_doc_ids = []
            self._mat_dirty = False
            return
        ids = [cid for cid in self._mem_vecs.keys() if cid in self._mem_meta]
        self._mat_ids = ids
        self._mat_doc_ids = [str(self._mem_meta[cid].get("doc_id", "")) for cid in ids]
        self._mat = np.stack([self._mem_vecs[cid] for cid in ids], axis=0).astype(np.float32, copy=False)
        self._mat_dirty = False

    def _save_numpy_fallback(self) -> None:
        self._mat_dirty = True
        self._rebuild_mem_matrix()
        (self.store_path / "meta.json").write_text(
            json.dumps(self._mem_meta, ensure_ascii=False),
            encoding="utf-8",
        )
        npy_p = self.store_path / "vectors.npy"
        ids_p = self.store_path / "ids.json"
        legacy_npz = self.store_path / "vectors.npz"
        if self._mat is not None and len(self._mat_ids) > 0:
            np.save(str(npy_p), self._mat)
            ids_p.write_text(json.dumps(self._mat_ids, ensure_ascii=False), encoding="utf-8")
        else:
            npy_p.unlink(missing_ok=True)
            ids_p.unlink(missing_ok=True)
        if legacy_npz.exists():
            try:
                legacy_npz.unlink()
            except OSError:
                pass

    def stored_chunk_ids(self) -> Optional[Set[str]]:
        """Returns the indexed chunk IDs for fast startup cache checks (numpy_local)."""
        if self.backend == "numpy_local":
            return set(self._mem_vecs.keys())
        return None

    @staticmethod
    def _point_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"struct_hope:{chunk_id}"))

    def upsert_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        if not chunks:
            return 0
        if self.backend == "qdrant_local":
            from qdrant_client.models import PointStruct

            points = []
            for ch in chunks:
                cid = str(ch["chunk_id"])
                vec = embed_text_local(f"{ch.get('section', '')} {ch.get('text', '')}", dim=self.dim)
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
                vec = embed_text_local(f"{ch.get('section', '')} {ch.get('text', '')}", dim=self.dim)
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
            self._mem_vecs[cid] = embed_text_local(f"{ch.get('section', '')} {ch.get('text', '')}", dim=self.dim)
            self._mem_meta[cid] = {
                "chunk_id": cid,
                "doc_id": str(ch["doc_id"]),
                "doc_name": str(ch["doc_name"]),
                "section": str(ch.get("section", "")),
                "text": str(ch.get("text", "")),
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

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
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

        if self._mat_dirty:
            self._rebuild_mem_matrix()
        if self._mat is None or not self._mat_ids:
            return []
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []

        sims = self._mat @ q_vec
        if allowed_doc_ids is not None:
            mask = np.fromiter((did in allowed_doc_ids for did in self._mat_doc_ids), dtype=bool, count=len(self._mat_doc_ids))
            sims = np.where(mask, sims, -1.0)

        pos_idx = np.flatnonzero(sims > 0.0)
        if pos_idx.size == 0:
            return []
        if pos_idx.size > top_k:
            sub_scores = sims[pos_idx]
            part = np.argpartition(sub_scores, -top_k)[-top_k:]
            top_idx = pos_idx[part[np.argsort(sub_scores[part])[::-1]]]
        else:
            top_idx = pos_idx[np.argsort(sims[pos_idx])[::-1]]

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
                    "vector_score": round(float(sims[int(idx)]), 4),
                }
            )
        return out_hits

    def count(self) -> int:
        if self.backend == "qdrant_local":
            return int(self._client.count(collection_name=self.COLLECTION, exact=True).count)
        if self.backend == "chromadb_local":
            return int(self._collection.count())
        return len(self._mem_vecs)

    def info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "path": str(self.store_path),
            "dim": self.dim,
            "indexed_passages": self.count(),
        }
