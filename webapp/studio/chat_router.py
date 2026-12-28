"""
Conversational NotebookLM Studio & Synthesis Router (Struct-HOPE AI v8.0, 100% Zero-LLM).

Routes natural-language VI/EN Studio requests directly inside DocChat without hijacking
ordinary factual/comparison QA queries:
  - Explicit 2-document comparison ("so sánh 2 tài liệu này") -> `studio/compare.py`
  - Grounded quiz/exam creation ("tạo 5 câu trắc nghiệm phần X") -> `studio/quiz_exam.py`
  - Offline Audio Overview script ("tạo audio overview / podcast") -> `studio/notebook_hub.py`
  - Depth & table synthesis directives ("giải thích sâu hơn", "dễ hiểu hơn", "lập bảng so sánh")
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence


def _norm(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s.lower()).strip()


_QUIZ_CMD_RE = re.compile(
    r"(?:^|\b)(?:tao|sinh|lap|viet|ra|cho\s+(?:minh|toi|em)|generate|create|make)\s+"
    r"(?:giup|ho)?\s*(?:(\d{1,2})\s*)?(?:cau\s*(?:hoi\s*)?)?"
    r"(?:trac\s*nghiem|de\s*on(?:\s*tap)?|bai\s*kiem\s*tra|bo\s*quiz|quiz|flashcards?)\b",
    re.IGNORECASE,
)
_AUDIO_CMD_RE = re.compile(
    r"(?:^|\b)(?:tao|viet|sinh|nghe|bat|generate|create|make)\s+"
    r"(?:giup|ho)?\s*(?:ban\s*)?(?:audio\s*overview|kich\s*ban\s*(?:audio|podcast)|podcast\s*tong\s*quan|nghe\s*tong\s*quan)\b",
    re.IGNORECASE,
)
_COMPARE_2DOCS_CMD_RE = re.compile(
    r"(?:^|\b)(?:so\s*sanh|doi\s*chieu|compare)\s+(?:chi\s*tiet\s+)?(?:2|hai|ca\s*2|ca\s*hai|cac)\s*(?:tai\s*lieu|file|van\s*ban|documents?|sources?)\b",
    re.IGNORECASE,
)
_DEPTH_SIMPLE_RE = re.compile(
    r"\b(?:giai\s*thich\s*(?:de\s*hieu|ngan\s*gon|don\s*gian)|noi\s*don\s*gian|tom\s*gon\s*lai|explain\s+simply|eli5|simpler|shorter)\b",
    re.IGNORECASE,
)
_DEPTH_DEEP_RE = re.compile(
    r"\b(?:giai\s*thich\s*(?:sau\s*hon|chi\s*tiet\s*hon|ky\s*hon)|phan\s*tich\s*(?:sau|chi\s*tiet)|deep\s*dive|explain\s+in\s+detail|more\s+detail)\b",
    re.IGNORECASE,
)
_TABLE_DIRECTIVE_RE = re.compile(
    r"\b(?:lap\s*bang|ke\s*bang|dang\s*bang|thanh\s*bang|as\s+a\s+table|comparison\s+table|in\s+a\s+table)\b",
    re.IGNORECASE,
)


def detect_synthesis_directives(query: str) -> Dict[str, Any]:
    """Detects lightweight depth/format directives without hijacking retrieval."""
    qn = _norm(query)
    depth = ""
    if _DEPTH_SIMPLE_RE.search(qn):
        depth = "simple"
    elif _DEPTH_DEEP_RE.search(qn):
        depth = "deep"
    return {
        "depth_mode": depth,
        "force_table": bool(_TABLE_DIRECTIVE_RE.search(qn)),
    }


def try_route_conversational_studio(
    engine: Any,
    query: str,
    allowed_doc_ids: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """
    Handles explicit natural-language Studio commands in DocChat.
    Returns None for all regular factual/comparative/analytical Q&A queries.
    """
    raw = (query or "").strip()
    if not raw or len(raw) > 260:
        return None
    qn = _norm(raw)
    valid_ids = [did for did in dict.fromkeys(allowed_doc_ids or []) if did in engine.documents]

    # 1. Explicit Quiz / Exam generation command
    m_quiz = _QUIZ_CMD_RE.search(qn)
    if m_quiz:
        if not valid_ids:
            return {
                "answer": "Hiện chưa có tài liệu nào được bật để tạo câu hỏi trắc nghiệm. Hãy bật ít nhất 1 tài liệu ở cột **Nguồn**.",
                "citations": [],
                "telemetry": {"refused": True, "studio_task": "quiz_chat"},
            }
        from webapp.studio.quiz_exam import generate_grounded_quiz_or_exam

        n_q = int(m_quiz.group(1)) if m_quiz.group(1) else 5
        n_q = max(3, min(12, n_q))
        qz = generate_grounded_quiz_or_exam(engine, doc_ids=valid_ids, mode="quiz", num_questions=n_q)
        qs = qz.get("questions") or []
        lines = [f"### Bộ {len(qs)} câu hỏi Trắc nghiệm bám nguồn (100% Zero-LLM)\n"]
        cits: List[Dict[str, Any]] = []
        for idx, item in enumerate(qs, start=1):
            lines.append(f"**Câu {idx}:** {item.get('question', '')}")
            for opt_i, opt in enumerate(item.get("options") or []):
                letter = chr(65 + opt_i)
                lines.append(f"- **{letter}.** {opt}")
            ans_idx = int(item.get("correct_index", 0) or 0)
            ans_letter = chr(65 + ans_idx) if 0 <= ans_idx < 6 else "A"
            lines.append(f"> **Đáp án:** `{ans_letter}` — *{item.get('explanation', '')}* `[{idx}]`\n")
            cits.append(
                {
                    "index": idx,
                    "doc_id": item.get("doc_id", ""),
                    "doc_name": item.get("doc_name", ""),
                    "chunk_id": item.get("chunk_id", ""),
                    "section": item.get("section", ""),
                    "text": item.get("evidence_quote") or item.get("explanation", ""),
                    "source_type": "local",
                }
            )
        return {
            "answer": "\n".join(lines).strip(),
            "citations": cits[:8],
            "telemetry": {
                "refused": False,
                "studio_task": "quiz_chat",
                "engine": "Struct-HOPE Grounded Quiz (H3 + H5 + H1)",
                "question_count": len(qs),
            },
        }

    # 2. Explicit Audio Overview Script command
    if _AUDIO_CMD_RE.search(qn):
        if not valid_ids:
            return {
                "answer": "Hãy bật ít nhất 1 tài liệu ở cột **Nguồn** để tạo kịch bản Audio Overview ngoại tuyến.",
                "citations": [],
                "telemetry": {"refused": True, "studio_task": "audio_overview_chat"},
            }
        from webapp.studio.notebook_hub import build_offline_audio_script

        aud = build_offline_audio_script(engine, notebook_id="chat", notebook_title="Sổ tay hiện tại", doc_ids=valid_ids)
        return {
            "answer": aud.get("export_markdown", ""),
            "citations": aud.get("citations") or [],
            "telemetry": {
                "refused": False,
                "studio_task": "audio_overview_chat",
                "engine": "Struct-HOPE Offline Audio Script (100% Zero-LLM)",
                "turns": len(aud.get("turns") or []),
            },
        }

    # 3. Explicit 2-Document Comparison command ("so sánh 2 tài liệu này")
    if _COMPARE_2DOCS_CMD_RE.search(qn) and len(valid_ids) >= 2:
        from webapp.studio.compare import compare_two_documents

        cmp = compare_two_documents(engine, doc_a_id=valid_ids[0], doc_b_id=valid_ids[1], max_sections=16)
        doc_a = cmp.get("doc_a_name", valid_ids[0])
        doc_b = cmp.get("doc_b_name", valid_ids[1])
        summary = cmp.get("summary") or {}
        aligned = cmp.get("aligned_pairs") or []
        lines = [
            f"### Đối chiếu 2 tài liệu: **{doc_a}** vs **{doc_b}**\n",
            f"- **Tổng quan:** `{summary.get('aligned_count', 0)}` mục ghép cặp • `{summary.get('shared_count', 0)}` đồng nhất • `{summary.get('modified_count', 0)}` bổ sung/cập nhật • `{summary.get('conflict_count', 0)}` mâu thuẫn số liệu.\n",
            f"| Chủ đề / Mục | Trạng thái | {doc_a} | {doc_b} |",
            "| :--- | :---: | :--- | :--- |",
        ]
        cits: List[Dict[str, Any]] = []
        for p in aligned[:8]:
            st_map = {"conflict": "Mâu thuẫn", "modified": "Cập nhật", "shared": "Đồng nhất"}
            st_lbl = st_map.get(p.get("status", ""), p.get("status", ""))
            sa = str(p.get("snippet_a") or "")[:140].replace("|", "/").replace("\n", " ")
            sb = str(p.get("snippet_b") or "")[:140].replace("|", "/").replace("\n", " ")
            topic = str(p.get("section_a") or p.get("topic") or "")[:60].replace("|", "/")
            lines.append(f"| **{topic}** | {st_lbl} | {sa} | {sb} |")
            if len(cits) < 6:
                cits.append(
                    {
                        "index": len(cits) + 1,
                        "doc_id": valid_ids[0],
                        "doc_name": doc_a,
                        "section": p.get("section_a", ""),
                        "text": p.get("snippet_a", ""),
                        "source_type": "local",
                    }
                )
        return {
            "answer": "\n".join(lines),
            "citations": cits,
            "telemetry": {
                "refused": False,
                "studio_task": "compare_2docs_chat",
                "engine": "Struct-HOPE 2-Doc Compare (H1 Bipartite + SA-CMS + H6)",
            },
        }

    return None
