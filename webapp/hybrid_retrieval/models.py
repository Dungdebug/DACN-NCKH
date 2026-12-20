"""
Typed Interface & Configuration Models for the Independent Hybrid Retrieval Module.

Defines a strict contract between SA-CMS Core (`webapp/cms_memory.py` + `webapp/rag_engine.py`)
and `webapp/hybrid_retrieval/` so both modules remain decoupled, independently testable,
and toggleable ON/OFF for A/B comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class HybridRetrievalConfig:
    """Runtime toggles and weights for each Hybrid Retrieval channel and RRF fusion."""

    enabled: bool = True
    enable_keyword: bool = True
    enable_bm25: bool = True
    enable_vector: bool = True
    enable_metadata: bool = True
    weight_keyword: float = 0.28
    weight_bm25: float = 0.34
    weight_vector: float = 0.20
    weight_metadata: float = 0.18
    rrf_k: int = 60
    candidate_pool_size: int = 40
    enable_reranker: bool = True
    enable_evidence_gate: bool = True
    enable_subtree_expansion: bool = True
    enable_multipage_continuation: bool = True
    token_budget: int = 6000
    chapter_token_budget: int = 20000

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], base: Optional["HybridRetrievalConfig"] = None) -> "HybridRetrievalConfig":
        cfg = HybridRetrievalConfig(**asdict(base)) if base is not None else cls()
        if not data:
            return cfg
        for k in (
            "enabled",
            "enable_keyword",
            "enable_bm25",
            "enable_vector",
            "enable_metadata",
            "enable_reranker",
            "enable_evidence_gate",
            "enable_subtree_expansion",
            "enable_multipage_continuation",
        ):
            if k in data and data[k] is not None:
                setattr(cfg, k, bool(data[k]))
        for k in ("weight_keyword", "weight_bm25", "weight_vector", "weight_metadata"):
            if k in data and data[k] is not None:
                setattr(cfg, k, max(0.0, float(data[k])))
        for k in ("rrf_k", "candidate_pool_size", "token_budget", "chapter_token_budget"):
            if k in data and data[k] is not None:
                setattr(cfg, k, max(1, int(data[k])))
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorpusView:
    """Read-only view over existing indexed chunks, documents, BM25 stats, and local vector store."""

    chunks: Sequence[Any]
    chunk_by_id: Dict[str, Any]
    documents: Dict[str, Any]
    df: Dict[str, int]
    avg_dl: float
    vector_store: Any = None
    section_summary_fn: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None


@dataclass
class ChannelHit:
    """Single scored hit produced by one retriever channel (keyword | bm25 | vector | metadata)."""

    chunk_id: str
    chunk: Any
    channel: str
    raw_score: float
    rank: int = 0
    matched_signals: List[str] = field(default_factory=list)


@dataclass
class FusedCandidate:
    """Candidate chunk after Reciprocal Rank Fusion across active retrieval channels."""

    chunk_id: str
    chunk: Any
    rrf_score: float
    final_score: float
    channel_scores: Dict[str, float] = field(default_factory=dict)
    channel_ranks: Dict[str, int] = field(default_factory=dict)
    matched_signals: List[str] = field(default_factory=list)


# Optional callback supplied by SA-CMS Core to apply Level 1 -> Level 2 -> Level 3 multi-scale weights
SACMSAlignmentFn = Callable[
    [str, List[Tuple[float, Any]], Set[str]],
    Dict[str, Any],
]


@dataclass
class RetrievalRequest:
    """Structured query + context payload sent from SA-CMS Core (or standalone caller) into Hybrid Retrieval."""

    raw_query: str
    resolved_query: str
    allowed_doc_ids: Set[str]
    top_k: int = 5
    subject: str = ""
    intent: str = "lookup"
    context_type: str = "new_topic"
    is_compare: bool = False
    is_overview: bool = False
    is_section_list: bool = False
    config: HybridRetrievalConfig = field(default_factory=HybridRetrievalConfig)
    sa_cms_alignment_fn: Optional[SACMSAlignmentFn] = None


@dataclass
class HybridRetrievalResult:
    """Verified evidence bundle returned by Hybrid Retrieval back to SA-CMS Context Integration."""

    should_answer: bool
    refusal_message: str
    confidence: float
    evidences: List[Dict[str, Any]]
    contradictions: List[Dict[str, Any]] = field(default_factory=list)
    evidence_verification: Dict[str, Any] = field(default_factory=dict)
    channel_counts: Dict[str, int] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    matched_section_exact: bool = False
    token_budget_fallback: bool = False
    cms_weights: Dict[str, Any] = field(default_factory=dict)
    active_config: Dict[str, Any] = field(default_factory=dict)
