"""
Storage & Snapshot Manager (3-Tier Persistence):
  (a) Structural JSON store (`structure_store.json`) + Hybrid Dense/BM25 index (`hybrid_index.json`)
  (b) Parametric memory weights (`.safetensors`) containing `(A_l, B_l)` and gates `g_l`
  (c) Snapshot & Rollback Manager (`snapshots/<snapshot_id>/` + `snapshots_manifest.json`)
      automatically backing up weights & index before every document ingestion so deletion
      or version updates can roll back weights bit-exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import shutil
import uuid

from sa_cms_qwen.adapter_model import SACMSAdapterWrapper
from sa_cms_qwen.hybrid_index import HybridParagraphIndex
from sa_cms_qwen.structure_parser import DocumentNode


@dataclass
class SnapshotRecord:
    snapshot_id: str
    created_at: str
    reason: str
    target_doc_id: str
    doc_ids: List[str]
    doc_count: int
    paragraph_count: int
    snapshot_dir: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SnapshotRecord":
        return cls(**d)


class StorageSnapshotManager:
    """
    Manages parallel persistence of JSON structure, hybrid index, `.safetensors` adapter weights,
    and versioned snapshots for exact rollback.
    """

    def __init__(self, repo_dir: Path) -> None:
        self.repo_dir = Path(repo_dir)
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.structure_path = self.repo_dir / "structure_store.json"
        self.index_path = self.repo_dir / "hybrid_index.json"
        self.weights_path = self.repo_dir / "sa_cms_memory.safetensors"
        self.snapshots_root = self.repo_dir / "snapshots"
        self.snapshots_root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.repo_dir / "snapshots_manifest.json"

    def save_active_state(
        self,
        documents: Dict[str, DocumentNode],
        index: HybridParagraphIndex,
        model: SACMSAdapterWrapper,
    ) -> Dict[str, str]:
        """Persists (a) JSON structure + hybrid index and (b) `.safetensors` adapter weights."""
        struct_payload = {
            "schema_version": 1,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "documents": {did: doc.to_dict() for did, doc in documents.items()},
        }
        self.structure_path.write_text(
            json.dumps(struct_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        index.save(self.index_path)
        model.save_cms_safetensors(self.weights_path)
        return {
            "structure_store": str(self.structure_path),
            "hybrid_index": str(self.index_path),
            "memory_safetensors": str(self.weights_path),
        }

    def load_active_state(
        self,
        index: HybridParagraphIndex,
        model: SACMSAdapterWrapper,
    ) -> Dict[str, DocumentNode]:
        """Loads persisted documents, hybrid index, and `.safetensors` adapter weights if present."""
        documents: Dict[str, DocumentNode] = {}
        if self.structure_path.exists():
            data = json.loads(self.structure_path.read_text(encoding="utf-8"))
            for did, d_obj in data.get("documents", {}).items():
                documents[did] = DocumentNode.from_dict(d_obj)
        if self.index_path.exists():
            index.load(self.index_path)
        if self.weights_path.exists():
            model.load_cms_safetensors(self.weights_path)
        return documents

    def _load_manifest(self) -> List[SnapshotRecord]:
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [SnapshotRecord.from_dict(item) for item in raw.get("snapshots", [])]

    def _save_manifest(self, records: List[SnapshotRecord]) -> None:
        self.manifest_path.write_text(
            json.dumps({"snapshots": [r.to_dict() for r in records]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_snapshots(self) -> List[SnapshotRecord]:
        return self._load_manifest()

    def create_snapshot(
        self,
        documents: Dict[str, DocumentNode],
        index: HybridParagraphIndex,
        model: SACMSAdapterWrapper,
        reason: str = "pre-ingest",
        target_doc_id: str = "",
    ) -> SnapshotRecord:
        """
        Automatically captures a complete snapshot (structure JSON + hybrid index + `.safetensors`)
        before modifying parametric memory.
        """
        snap_id = f"snap_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        snap_dir = self.snapshots_root / snap_id
        snap_dir.mkdir(parents=True, exist_ok=True)

        # Persist current active state first so snapshot copies are strictly consistent
        self.save_active_state(documents, index, model)
        shutil.copy2(self.structure_path, snap_dir / self.structure_path.name)
        shutil.copy2(self.index_path, snap_dir / self.index_path.name)
        shutil.copy2(self.weights_path, snap_dir / self.weights_path.name)

        rec = SnapshotRecord(
            snapshot_id=snap_id,
            created_at=datetime.now().isoformat(timespec="seconds"),
            reason=reason,
            target_doc_id=target_doc_id,
            doc_ids=sorted(documents.keys()),
            doc_count=len(documents),
            paragraph_count=len(index),
            snapshot_dir=str(snap_dir),
        )
        manifest = self._load_manifest()
        manifest.append(rec)
        self._save_manifest(manifest)
        return rec

    def find_pre_ingest_snapshot(self, doc_id: str) -> Optional[SnapshotRecord]:
        """Finds the latest snapshot taken right before `doc_id` was ingested/updated."""
        for rec in reversed(self._load_manifest()):
            if rec.target_doc_id == doc_id:
                return rec
        return None

    def rollback(
        self,
        snapshot_id: str,
        index: HybridParagraphIndex,
        model: SACMSAdapterWrapper,
    ) -> Dict[str, DocumentNode]:
        """Restores active structure JSON, hybrid index, and `.safetensors` weights from `snapshot_id`."""
        manifest = self._load_manifest()
        target = next((r for r in manifest if r.snapshot_id == snapshot_id), None)
        if target is None:
            raise KeyError(f"Không tìm thấy bản chụp '{snapshot_id}'.")

        snap_dir = Path(target.snapshot_dir)
        if not snap_dir.exists():
            raise FileNotFoundError(f"Thư mục bản chụp không tồn tại: {snap_dir}")

        shutil.copy2(snap_dir / self.structure_path.name, self.structure_path)
        shutil.copy2(snap_dir / self.index_path.name, self.index_path)
        shutil.copy2(snap_dir / self.weights_path.name, self.weights_path)
        return self.load_active_state(index=index, model=model)
