"""
Level-0 Evidence Vector Store (Local Qdrant or ChromaDB, with zero-dependency local fallback).

Stores dense passage embeddings for the evidence citation branch without consuming GPU VRAM:
  1. Primary: `qdrant-client` local disk mode (`QdrantClient(path=...)`)
  2. Secondary: `chromadb` local disk mode (`chromadb.PersistentClient(path=...)`)
  3. Fallback: persisted NumPy cosine store (`vectors.npy` + `ids.json` + `meta.json`) so the
     server never fails to start if neither optional vector package is installed yet.

100% local & offline (zero external API calls, 0 MB VRAM).
"""

from __future__ import annotations

import hashlib
import json
import os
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

    # Emphasize uppercase technical acronyms (NLP, CNN, VAD, SIP, JWT, LVEF, ARR, etc.)
    for acr in set(re.findall(r"\b[A-Z][A-Z0-9-]{1,7}\b", text or "")):
        if len(acr) >= 2:
            feat_weights[f"acr:{acr.lower()}"] = 2.20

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
    UPSERT_BATCH_SIZE = 256
    EMBED_BATCH_SIZE = 32
    HASH_EMBED_MODEL = "local_blake2b_hash"

    def __init__(
        self,
        data_dir: Path,
        dim: int = 384,
        preferred: str = "auto",
        embed_backend: Optional[str] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)

        requested = (
            embed_backend if embed_backend is not None else os.environ.get("EMBED_BACKEND", "hash")
        ).strip().lower()
        if requested not in ("hash", "struct_hope"):
            raise ValueError(f"Unsupported embed_backend={requested!r}; expected 'hash' or 'struct_hope'.")

        self.embed_backend: str = requested
        self.embed_model: str = self.HASH_EMBED_MODEL
        self.embed_fallback_reason: Optional[str] = None
        self._neural_encoder: Any = None

        if self.embed_backend == "struct_hope":
            try:
                from webapp.neural_encoder import get_homegrown_encoder

                enc = get_homegrown_encoder()
                enc.ensure_loaded()
                if enc.dim != self.dim:
                    raise ValueError(f"Struct-HOPE encoder dim={enc.dim} does not match store dim={self.dim}")
                self._neural_encoder = enc
                self.embed_model = enc.model_name
            except Exception as exc:
                self.embed_backend = "hash"
                self.embed_model = self.HASH_EMBED_MODEL
                self.embed_fallback_reason = f"{type(exc).__name__}: {exc}"
                self._neural_encoder = None

        self.backend = "numpy_local"
        self.store_path = self._storage_subdir("vectors_local")
        self._client: Any = None
        self._collection: Any = None
        self._qdrant_indexed_ids: Dict[str, str] = {}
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

    def _storage_subdir(self, base_name: str) -> Path:
        if self.embed_backend == "hash":
            return self.data_dir / base_name
        return self.data_dir / f"{base_name}_{self.embed_backend}"

    def _encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.embed_backend == "struct_hope" and self._neural_encoder is not None:
            return self._neural_encoder.encode_passages(texts, batch_size=self.EMBED_BATCH_SIZE)
        return np.stack([embed_text_local(t, dim=self.dim) for t in texts], axis=0).astype(np.float32, copy=False)

    def _encode_query(self, query: str) -> np.ndarray:
        if self.embed_backend == "struct_hope" and self._neural_encoder is not None:
            return self._neural_encoder.encode_query(query)
        return embed_text_local(query, dim=self.dim)

    def _qdrant_manifest_path(self) -> Path:
        return self.store_path / "indexed_ids.json"

    def _load_qdrant_manifest(self) -> None:
        mp = self._qdrant_manifest_path()
        if mp.exists():
            try:
                raw = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._qdrant_indexed_ids = {str(k): str(v) for k, v in raw.items()}
                    return
                if isinstance(raw, list):
                    self._qdrant_indexed_ids = {str(k): "" for k in raw}
                    return
            except Exception:
                self._qdrant_indexed_ids = {}
        self._sync_qdrant_manifest_from_store()

    def _sync_qdrant_manifest_from_store(self) -> None:
        if self.backend != "qdrant_local" or self._client is None:
            return
        rebuilt: Dict[str, str] = {}
        try:
            offset = None
            while True:
                points, offset = self._client.scroll(
                    collection_name=self.COLLECTION,
                    limit=512,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points or []:
                    pl = pt.payload or {}
                    cid = str(pl.get("chunk_id") or "")
                    did = str(pl.get("doc_id") or "")
                    if cid:
                        rebuilt[cid] = did
                if offset is None or not points:
                    break
            self._qdrant_indexed_ids = rebuilt
            self._save_qdrant_manifest()
        except Exception:
            self._qdrant_indexed_ids = {}

    def _save_qdrant_manifest(self) -> None:
        if self.backend != "qdrant_local":
            return
        try:
            self._qdrant_manifest_path().write_text(
                json.dumps(self._qdrant_indexed_ids, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _try_init_qdrant(self) -> bool:
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-not-found]
            from qdrant_client.models import Distance, VectorParams  # type: ignore[import-not-found]

            q_path = self._storage_subdir("qdrant_local")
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
            self._load_qdrant_manifest()
            return True
        except Exception:
            return False

    def _try_init_chroma(self) -> bool:
        try:
            import chromadb  # type: ignore[import-not-found]

            c_path = self._storage_subdir("chroma_local")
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
        self.store_path = self._storage_subdir("vectors_local")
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
        """Returns indexed chunk IDs for fast startup cache checks (skip unnecessary re-embedding)."""
        if self.backend == "numpy_local":
            return set(self._mem_vecs.keys())
        if self.backend == "qdrant_local":
            try:
                actual = self.count()
                if actual == 0:
                    if self._qdrant_indexed_ids:
                        self._qdrant_indexed_ids.clear()
                        self._save_qdrant_manifest()
                    return set()
                if len(self._qdrant_indexed_ids) != actual:
                    self._sync_qdrant_manifest_from_store()
                return set(self._qdrant_indexed_ids.keys())
            except Exception:
                return None
        return None

    @staticmethod
    def _point_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"struct_hope:{chunk_id}"))

    def upsert_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        if not chunks:
            return 0
        if self.backend == "qdrant_local":
            from qdrant_client.models import PointStruct  # type: ignore[import-not-found]

            total = 0
            bs = self.UPSERT_BATCH_SIZE
            for i in range(0, len(chunks), bs):
                batch = chunks[i : i + bs]
                batch_texts = [f"{ch.get('section', '')} {ch.get('text', '')}" for ch in batch]
                vecs = self._encode_passages(batch_texts)
                points = []
                for ch, vec in zip(batch, vecs):
                    cid = str(ch["chunk_id"])
                    did = str(ch["doc_id"])
                    payload: Dict[str, Any] = {
                        "chunk_id": cid,
                        "doc_id": did,
                        "doc_name": str(ch["doc_name"]),
                        "section": str(ch.get("section", "")),
                        "text": str(ch.get("text", "")),
                    }
                    for opt_k in ("page_number", "heading_path", "section_id", "parent_section_id", "document_version"):
                        if opt_k in ch and ch[opt_k] is not None:
                            payload[opt_k] = ch[opt_k]
                    points.append(
                        PointStruct(
                            id=self._point_uuid(cid),
                            vector=vec.tolist(),
                            payload=payload,
                        )
                    )
                    self._qdrant_indexed_ids[cid] = did
                self._client.upsert(collection_name=self.COLLECTION, points=points)
                total += len(points)
            self._save_qdrant_manifest()
            return total

        if self.backend == "chromadb_local":
            total = 0
            bs = self.UPSERT_BATCH_SIZE
            for i in range(0, len(chunks), bs):
                batch = chunks[i : i + bs]
                batch_texts = [f"{ch.get('section', '')} {ch.get('text', '')}" for ch in batch]
                vecs = self._encode_passages(batch_texts)
                ids, embeddings, docs, metas = [], [], [], []
                for ch, vec in zip(batch, vecs):
                    cid = str(ch["chunk_id"])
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
                total += len(ids)
            return total

        all_texts = [f"{ch.get('section', '')} {ch.get('text', '')}" for ch in chunks]
        vecs = self._encode_passages(all_texts)
        for ch, vec in zip(chunks, vecs):
            cid = str(ch["chunk_id"])
            self._mem_vecs[cid] = vec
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
            from qdrant_client.models import FieldCondition, Filter, MatchValue  # type: ignore[import-not-found]

            self._client.delete(
                collection_name=self.COLLECTION,
                points_selector=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
            )
            drop_ids = [cid for cid, did in self._qdrant_indexed_ids.items() if did == doc_id]
            for cid in drop_ids:
                self._qdrant_indexed_ids.pop(cid, None)
            self._save_qdrant_manifest()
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
            from qdrant_client.models import Distance, Filter, FilterSelector, VectorParams  # type: ignore[import-not-found]

            # Windows QdrantLocal bug workaround: explicitly purge points before fallback recreate
            try:
                self._client.delete(
                    collection_name=self.COLLECTION,
                    points_selector=FilterSelector(filter=Filter()),
                )
            except Exception:
                pass
            if self.count() > 0:
                try:
                    point_ids = []
                    offset = None
                    while True:
                        pts, offset = self._client.scroll(
                            collection_name=self.COLLECTION,
                            limit=1024,
                            offset=offset,
                            with_payload=False,
                            with_vectors=False,
                        )
                        point_ids.extend([p.id for p in (pts or [])])
                        if offset is None or not pts:
                            break
                    if point_ids:
                        from qdrant_client.models import PointIdsList  # type: ignore[import-not-found]
                        for i in range(0, len(point_ids), 1024):
                            self._client.delete(
                                collection_name=self.COLLECTION,
                                points_selector=PointIdsList(points=point_ids[i : i + 1024]),
                            )
                except Exception:
                    try:
                        self._client.delete_collection(collection_name=self.COLLECTION)
                        self._client.create_collection(
                            collection_name=self.COLLECTION,
                            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                        )
                    except Exception:
                        pass
            self._qdrant_indexed_ids.clear()
            self._save_qdrant_manifest()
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

    def close(self) -> None:
        if self.backend == "qdrant_local" and self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0:
            return []
        q_vec = self._encode_query(query)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return []

        if self.backend == "qdrant_local":
            from qdrant_client.models import FieldCondition, Filter, MatchAny  # type: ignore[import-not-found]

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
            out_qdrant: List[Dict[str, Any]] = []
            for h in hits:
                pl = h.payload or {}
                out_qdrant.append(
                    {
                        "chunk_id": str(pl.get("chunk_id", "")),
                        "doc_id": str(pl.get("doc_id", "")),
                        "doc_name": str(pl.get("doc_name", "")),
                        "section": str(pl.get("section", "")),
                        "text": str(pl.get("text", "")),
                        "vector_score": round(float(h.score), 4),
                    }
                )
            return out_qdrant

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
        out: Dict[str, Any] = {
            "backend": self.backend,
            "path": str(self.store_path),
            "dim": self.dim,
            "indexed_passages": self.count(),
            "embed_backend": self.embed_backend,
            "embed_model": self.embed_model,
        }
        if self.embed_fallback_reason:
            out["embed_fallback_reason"] = self.embed_fallback_reason
        return out
