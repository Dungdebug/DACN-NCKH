"""
Struct-HOPE Study Studio v6.0 (NotebookLM Offline — 100% Homegrown Zero-LLM).
"""

import hashlib
from typing import List, Optional

from webapp.studio.algorithm_map import build_algorithm_lineage_payload
from webapp.studio.chat_summary import detect_chat_summary_intent, summarize_chat_session
from webapp.studio.compare import compare_two_documents
from webapp.studio.mindmap import (
    build_conversational_mindmap,
    build_document_mindmap,
    build_multidoc_mindmap,
    detect_mindmap_intent,
)
from webapp.studio.notebook_hub import (
    build_notebook_briefing,
    build_offline_audio_script,
    compute_scope_fingerprint,
)
from webapp.studio.multidoc_ai import (
    detect_multidoc_studio_intent,
    generate_multidoc_qa,
    synthesize_multidoc_summary,
)
from webapp.studio.quiz_exam import generate_grounded_quiz_or_exam, grade_exam_submission
from webapp.studio.source_viewer import build_source_context


def scoped_memory_conv_id(conversation_id: str, active_doc_ids: Optional[List[str]]) -> str:
    """Isolates conv_state & episodic_boosts per active document scope to prevent cross-doc bleed on Focus switch."""
    if not active_doc_ids:
        return conversation_id
    sig = hashlib.sha1(",".join(sorted(set(str(x) for x in active_doc_ids))).encode("utf-8")).hexdigest()[:10]
    return f"{conversation_id}::scope_{sig}"


__all__ = [
    "build_document_mindmap",
    "build_multidoc_mindmap",
    "build_conversational_mindmap",
    "detect_mindmap_intent",
    "compare_two_documents",
    "generate_grounded_quiz_or_exam",
    "grade_exam_submission",
    "detect_chat_summary_intent",
    "summarize_chat_session",
    "build_algorithm_lineage_payload",
    "detect_multidoc_studio_intent",
    "synthesize_multidoc_summary",
    "generate_multidoc_qa",
    "build_source_context",
    "build_notebook_briefing",
    "build_offline_audio_script",
    "compute_scope_fingerprint",
    "scoped_memory_conv_id",
]
