"""
Unified SA-CMS Chatbot System Facade combining:
  - Real Hardware Scanner & Explicit CPU/GPU Workload Partitioning
  - Phase 1: CPU Structure Parser (+ Boilerplate Filter + Block Tagging) -> Hybrid Index ->
             GPU 3-Level Gated LoRA Update + Self-Study QA
  - Phase 2: Intent Router -> RRF + Theory Expansion -> Cosine Guard -> 3-Level SA-CMS QA -> NLI
  - Storage: Synchronized JSON Structure + Hybrid Index + `.safetensors` Weights + Snapshot/Rollback
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
import gc

import torch

from sa_cms_qwen.adapter_model import (
    SACMSAdapterWrapper,
    build_tiny_qwen_for_testing,
    load_qwen_sacms_model,
)
from sa_cms_qwen.config import SACMSConfig, resolve_sacms_hardware_profile
from sa_cms_qwen.grounded_qa import GroundedQAEngine, IntentRoute, QAResponse, RetrievalHit
from sa_cms_qwen.hybrid_index import HybridParagraphIndex
from sa_cms_qwen.ingestion import IngestionReport, SACMSIngestor
from sa_cms_qwen.storage_manager import SnapshotRecord, StorageSnapshotManager
from sa_cms_qwen.structure_parser import DocumentNode, HierarchicalDocumentParser


class SACMSChatbotSystem:
    """End-to-end Hardware-Aware SA-CMS Document Q&A System on Qwen2.5-3B-Instruct."""

    def __init__(
        self,
        config: Optional[SACMSConfig] = None,
        model: Optional[SACMSAdapterWrapper] = None,
        demo_tiny: bool = False,
        custom_generator: Optional[Callable[[str, List[RetrievalHit], IntentRoute], str]] = None,
    ) -> None:
        self.config = config or SACMSConfig()
        self.demo_tiny = bool(demo_tiny)

        # Scan CPU/GPU/RAM before model init & apply safe hardware-tuned bounds
        self.hardware_profile = resolve_sacms_hardware_profile(self.config, demo_tiny=self.demo_tiny)
        if self.config.auto_tune_hardware:
            self.config.max_seq_len = int(self.hardware_profile["safe_max_seq_len"])
            self.config.self_study_pairs_per_section = int(self.hardware_profile["safe_self_study_pairs_per_section"])
            self.config.self_study_pairs_per_doc = int(self.hardware_profile["safe_self_study_pairs_per_doc"])

        # Dedicated CPU pool for parsing, boilerplate filtering, BM25 & snapshot I/O
        self._cpu_pool = ThreadPoolExecutor(
            max_workers=max(1, int(self.hardware_profile["cpu_workers"])),
            thread_name_prefix="sacms_cpu",
        )

        if model is not None:
            self.model = model
        elif self.demo_tiny:
            self.model = build_tiny_qwen_for_testing(self.config)
        else:
            self.model = load_qwen_sacms_model(self.config, hardware_profile=self.hardware_profile)

        self.parser = HierarchicalDocumentParser(
            max_paragraph_chars=self.config.max_paragraph_chars,
            filter_boilerplate=self.config.filter_boilerplate,
        )
        self.index = HybridParagraphIndex(
            rrf_dense_weight=self.config.rrf_dense_weight,
            rrf_bm25_weight=self.config.rrf_bm25_weight,
            rrf_k=self.config.rrf_k,
            block_type_bonus=self.config.block_type_bonus,
            embedding_model_id=self.config.embedding_model_id,
            use_hf_embedding=self.config.use_hf_embedding,
            device=str(self.model.device),
        )
        self.storage = StorageSnapshotManager(self.config.repo_dir)
        self.ingestor = SACMSIngestor(
            model=self.model,
            config=self.config,
            use_llm_self_study=(not self.demo_tiny),
        )
        self.qa_engine = GroundedQAEngine(
            model=self.model,
            index=self.index,
            config=self.config,
            custom_generator=custom_generator,
            runtime_status_provider=self.get_runtime_status,
        )

        # Restore existing repository state if present on disk
        self.documents: Dict[str, DocumentNode] = self.storage.load_active_state(
            index=self.index,
            model=self.model,
        )
        self._self_study_store: Dict[str, List[Dict[str, Any]]] = {}
        self._load_self_study_store()

    def _self_study_path(self) -> Path:
        return self.config.repo_dir / "self_study_qa.json"

    def _load_self_study_store(self) -> None:
        p = self._self_study_path()
        if p.exists():
            try:
                import json
                self._self_study_store = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                self._self_study_store = {}

    def _save_self_study_store(self) -> None:
        import json
        p = self._self_study_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._self_study_store, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_self_study_for_doc(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Returns persisted L2 (Section) & L3 (Document) Self-Study QA pairs for Inspector UI."""
        doc = self.documents.get(doc_id)
        if doc is None:
            return None
        pairs = self._self_study_store.get(doc_id)
        if pairs is None:
            # Generate lightweight fallback pairs on CPU without touching GPU weights
            sec_pairs = [
                p.to_dict()
                for s in doc.sections
                for p in self.ingestor.qa_gen._fallback_section_pairs(s, self.config.self_study_pairs_per_section)
            ]
            doc_pairs = [
                p.to_dict()
                for p in self.ingestor.qa_gen._fallback_document_pairs(doc, self.config.self_study_pairs_per_doc)
            ]
            pairs = sec_pairs + doc_pairs
            self._self_study_store[doc_id] = pairs
            self._save_self_study_store()

        sec_map: Dict[str, List[Dict[str, Any]]] = {}
        for item in pairs:
            sid = str(item.get("scope_id", doc_id))
            lvl = int(item.get("level", 2))
            sec_map.setdefault(sid, []).append(
                {
                    "level": f"L{lvl}",
                    "level_label": "Mức 2 (Mục)" if lvl == 2 else "Mức 3 (Tài liệu)",
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "quality_pct": 90,
                    "quality_flag": "ok",
                }
            )
        sec_title_lookup = {s.section_id: s.title for s in doc.sections}
        sections_out = []
        for idx, (sid, qa_list) in enumerate(sec_map.items(), 1):
            sections_out.append(
                {
                    "section_index": idx,
                    "section_title": sec_title_lookup.get(sid, f"Toàn văn: {doc.doc_name}"),
                    "chunk_count": len(qa_list),
                    "qa_pairs": qa_list,
                }
            )
        return {
            "doc_id": doc_id,
            "doc_name": doc.doc_name,
            "total_sections": len(sections_out),
            "total_qa": len(pairs),
            "sections": sections_out,
        }

    def _cleanup_gpu(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_runtime_status(self) -> Dict[str, Any]:
        """Returns explicit runtime mode, CPU/GPU split, embedding/NLI backends & config warnings."""
        return {
            "runtime_mode": self.hardware_profile["runtime_mode"],
            "demo_tiny": self.demo_tiny,
            "backbone_model_id": self.config.backbone_model_id,
            "device": str(self.model.device),
            "torch_dtype": self.hardware_profile["torch_dtype"],
            "quantization": self.hardware_profile["quantization"],
            "use_hf_embedding": self.config.use_hf_embedding,
            "embedding_backend": self.hardware_profile["embedding_backend"],
            "use_hf_nli": self.config.use_hf_nli,
            "nli_backend": self.hardware_profile["nli_backend"],
            "cosine_refusal_threshold": self.config.cosine_refusal_threshold,
            "filter_boilerplate": self.config.filter_boilerplate,
            "hardware_snapshot": self.hardware_profile["hardware_snapshot"],
            "workload_partition": self.hardware_profile["workload_partition"],
            "warnings": list(self.hardware_profile["warnings"]),
        }

    def _ingest_parsed_document(self, doc: DocumentNode, reason: str = "pre-ingest") -> Dict[str, Any]:
        # 1. CPU: Snapshot current parametric weights + JSON + index BEFORE ingestion
        pre_snap = self.storage.create_snapshot(
            documents=self.documents,
            index=self.index,
            model=self.model,
            reason=reason,
            target_doc_id=doc.doc_id,
        )

        # 2. CPU + GPU (optional HF embed): Register structure tree & hybrid Dense+BM25 index
        if doc.doc_id in self.documents:
            self.index.remove_document(doc.doc_id)
        self.documents[doc.doc_id] = doc
        self.index.add_paragraphs(doc.all_paragraphs())

        # 3. GPU: Phase 1 multi-timescale gradient updates + Self-Study QA (L1/L2/L3)
        report: IngestionReport = self.ingestor.ingest_document(doc)
        self._self_study_store[doc.doc_id] = list(report.self_study_samples)
        self._save_self_study_store()
        self._cleanup_gpu()

        # 4. CPU: Persist synchronized JSON structure, hybrid index, and `.safetensors` weights
        saved_paths = self.storage.save_active_state(
            documents=self.documents,
            index=self.index,
            model=self.model,
        )
        rep_dict = report.to_dict()
        rep_dict["filtered_boilerplate_count"] = doc.filtered_boilerplate_count
        return {
            "report": rep_dict,
            "pre_ingest_snapshot": pre_snap.to_dict(),
            "saved_paths": saved_paths,
            "runtime_status": self.get_runtime_status(),
        }

    def ingest_file(self, file_path: Path, doc_id: Optional[str] = None) -> Dict[str, Any]:
        # Run PDF/DOCX/TXT extraction & boilerplate/structure parsing on CPU worker pool
        doc = self._cpu_pool.submit(self.parser.parse_file, Path(file_path), doc_id, 1).result()
        return self._ingest_parsed_document(doc, reason=f"pre-ingest:{doc.doc_name}")

    def ingest_text(
        self,
        raw_text: str,
        doc_name: str,
        doc_id: Optional[str] = None,
        version: int = 1,
    ) -> Dict[str, Any]:
        doc = self._cpu_pool.submit(self.parser.parse_text, raw_text, doc_name, "", doc_id, version, None).result()
        return self._ingest_parsed_document(doc, reason=f"pre-ingest:{doc.doc_name}")

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> QAResponse:
        try:
            return self.qa_engine.answer(query=query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
        finally:
            self._cleanup_gpu()

    def list_snapshots(self) -> List[SnapshotRecord]:
        return self.storage.list_snapshots()

    def rollback_to_snapshot(self, snapshot_id: str) -> Dict[str, Any]:
        self.documents = self.storage.rollback(
            snapshot_id=snapshot_id,
            index=self.index,
            model=self.model,
        )
        self._cleanup_gpu()
        return {
            "rolled_back_to": snapshot_id,
            "doc_count": len(self.documents),
            "paragraph_count": len(self.index),
            "documents": sorted(self.documents.keys()),
        }

    def delete_document_with_rollback(self, doc_id: str) -> Dict[str, Any]:
        """
        Removes a document cleanly by rolling back `.safetensors` weights to the snapshot taken
        before `doc_id` was ingested, then re-ingesting any documents added *after* `doc_id`.
        """
        if doc_id not in self.documents:
            raise KeyError(f"Không tìm thấy tài liệu '{doc_id}'.")

        pre_snap = self.storage.find_pre_ingest_snapshot(doc_id)
        if pre_snap is None:
            self.documents.pop(doc_id, None)
            self.index.remove_document(doc_id)
            for lvl in (1, 2, 3):
                self.model.reset_level(lvl)
            self.storage.save_active_state(self.documents, self.index, self.model)
            return {"deleted": doc_id, "rollback_snapshot": None, "reingested_docs": [], "remaining_docs": len(self.documents)}

        later_docs = [
            d for did, d in self.documents.items()
            if did != doc_id and did not in set(pre_snap.doc_ids)
        ]
        self.documents = self.storage.rollback(pre_snap.snapshot_id, self.index, self.model)

        reingested: List[str] = []
        for ldoc in later_docs:
            self._ingest_parsed_document(ldoc, reason=f"replay-after-delete:{doc_id}")
            reingested.append(ldoc.doc_id)

        return {
            "deleted": doc_id,
            "rollback_snapshot": pre_snap.snapshot_id,
            "reingested_docs": reingested,
            "remaining_docs": len(self.documents),
        }

    def update_document_version(self, doc_id: str, new_file_path: Path) -> Dict[str, Any]:
        """Rolls back the old version's weights and ingests the new version cleanly."""
        if doc_id not in self.documents:
            raise KeyError(f"Không tìm thấy tài liệu '{doc_id}'.")
        next_ver = self.documents[doc_id].version + 1
        del_info = self.delete_document_with_rollback(doc_id)
        new_doc = self._cpu_pool.submit(self.parser.parse_file, Path(new_file_path), doc_id, next_ver).result()
        ingest_info = self._ingest_parsed_document(new_doc, reason=f"update-version:v{next_ver}")
        return {
            "doc_id": doc_id,
            "new_version": next_ver,
            "rollback_info": del_info,
            **ingest_info,
        }

    def shutdown(self) -> None:
        self._cpu_pool.shutdown(wait=False)
