"""
Struct-HOPE v7.0 Reasoning Package (100% Homegrown Zero-LLM).

Deep-module architecture separating neural scoring (Struct-HOPE + Heads H1/H3/H5/H6)
from verifiable deterministic relation execution and strict verbatim grounding:
  - `evidence_fusion.py`: Query/Relation Planner + Unicode-offset SentenceEvidence pool + H3 batch chain builder
  - `claim_verifier.py` : Per-entity Claim Decomposition + Head 6 3-state aggregator + Typed Relation Executor
  - `lead_answer.py`    : Upstream Batch Head 5 AnswerSpan Lead + Grounding Verification + telemetry contract
"""

from webapp.reasoning.claim_verifier import ClaimVerificationResult, verify_and_execute_claims
from webapp.reasoning.evidence_fusion import (
    QueryPlan,
    SentenceEvidence,
    build_sentence_evidence_pool,
    plan_query,
    select_evidence_chain,
)
from webapp.reasoning.lead_answer import GroundedLeadResult, build_grounded_lead_answer

__all__ = [
    "QueryPlan",
    "SentenceEvidence",
    "ClaimVerificationResult",
    "GroundedLeadResult",
    "plan_query",
    "build_sentence_evidence_pool",
    "select_evidence_chain",
    "verify_and_execute_claims",
    "build_grounded_lead_answer",
]
