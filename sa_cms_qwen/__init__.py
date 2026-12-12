"""SA-CMS (Structure-Aligned Continuum Memory System) on Qwen2.5-3B-Instruct."""

from sa_cms_qwen.adapter_model import (
    GatedLoRABranch,
    GatedMultiScaleLoRAMLP,
    SACMSAdapterWrapper,
    build_tiny_qwen_for_testing,
    load_qwen_sacms_model,
)
from sa_cms_qwen.api_routes import create_sa_cms_router
from sa_cms_qwen.config import REFUSAL_MESSAGE_VI, SACMSConfig, resolve_sacms_hardware_profile
from sa_cms_qwen.grounded_qa import GroundedQAEngine, IntentRoute, IntentRouter, NLIVerifier, QAResponse
from sa_cms_qwen.hybrid_index import HybridParagraphIndex, RetrievalHit
from sa_cms_qwen.ingestion import IngestionReport, SACMSIngestor, SelfStudyPair, SelfStudyQAGenerator
from sa_cms_qwen.pipeline import SACMSChatbotSystem
from sa_cms_qwen.storage_manager import SnapshotRecord, StorageSnapshotManager
from sa_cms_qwen.structure_parser import DocumentNode, HierarchicalDocumentParser, ParagraphNode, SectionNode

__all__ = [
    "REFUSAL_MESSAGE_VI",
    "SACMSConfig",
    "resolve_sacms_hardware_profile",
    "DocumentNode",
    "SectionNode",
    "ParagraphNode",
    "HierarchicalDocumentParser",
    "HybridParagraphIndex",
    "RetrievalHit",
    "GatedLoRABranch",
    "GatedMultiScaleLoRAMLP",
    "SACMSAdapterWrapper",
    "load_qwen_sacms_model",
    "build_tiny_qwen_for_testing",
    "SelfStudyPair",
    "SelfStudyQAGenerator",
    "IngestionReport",
    "SACMSIngestor",
    "NLIVerifier",
    "IntentRoute",
    "IntentRouter",
    "QAResponse",
    "GroundedQAEngine",
    "create_sa_cms_router",
    "SnapshotRecord",
    "StorageSnapshotManager",
    "SACMSChatbotSystem",
]
