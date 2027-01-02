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
    r"(?:(?:giup|ho)\s+)?(?:(?:mot|a|an)\s+)?(?:1\s+(?=(?:bai|de|bo)\b))?"
    r"(?:(\d+)(?!\d)[\s-]*)?(?:cau\s*(?:hoi\s*)?|questions?\s+)?"
    r"(?:(?:(?:bai|de)\s*)?kiem\s*tra(?:\s+trac\s*nghiem)?|"
    r"(?:bai|de)\s*(?:thi|on(?:\s*tap)?)(?:\s+trac\s*nghiem)?|"
    r"(?:bo\s+)?trac\s*nghiem|bo\s*quiz|quiz|mock\s*exam|practice\s*test|exam|flashcards?)\b",
    re.IGNORECASE,
)
_QUIZ_COUNT_PREF_RE = re.compile(
    r"\b(\d+)(?:\s*|-)(?:cau\s+hoi|cau\s+(?:trac\s*nghiem|kiem\s*tra|thi|quiz)|trac\s*nghiem|kiem\s*tra|questions?)\b",
    re.IGNORECASE,
)
_QUIZ_COUNT_RE = re.compile(
    r"\b(\d+)(?:\s*|-)(?:cau(?!\s+(?:chuyen|noi|tho|van|truc|hinh|tao|do)\b)(?:\s*hoi)?|questions?)\b",
    re.IGNORECASE,
)
_EXAM_MODE_RE = re.compile(
    r"\b(?:(?:(?:bai|de)\s*)?kiem\s*tra|de\s*thi|de\s*on(?:\s*tap)?|mock\s*exam|practice\s*test|exam)\b",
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
    valid_ids = [
        did
        for did in dict.fromkeys(allowed_doc_ids or [])
        if did in engine.documents and bool(getattr(engine.documents.get(did), "enabled", True))
    ]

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

        pref_matches = _QUIZ_COUNT_PREF_RE.findall(qn)
        gen_matches = _QUIZ_COUNT_RE.findall(qn)
        raw_n = pref_matches[-1] if pref_matches else (gen_matches[-1] if gen_matches else m_quiz.group(1))
        n_q = int(raw_n) if raw_n else 5
        n_q = max(3, min(20, n_q))
        quiz_mode = "exam" if _EXAM_MODE_RE.search(qn) else "quiz"
        try:
            qz = generate_grounded_quiz_or_exam(engine, doc_ids=valid_ids, mode=quiz_mode, num_questions=n_q)
        except ValueError as exc:
            return {
                "answer": str(exc),
                "citations": [],
                "telemetry": {"refused": True, "studio_task": "quiz_chat"},
            }
        qs = qz.get("questions") or []
        title_lbl = "Đề kiểm tra" if quiz_mode == "exam" else "Bộ"
        lines = [f"### {title_lbl} {len(qs)} câu hỏi Trắc nghiệm bám nguồn (100% Zero-LLM)\n"]
        cits: List[Dict[str, Any]] = []
        for idx, item in enumerate(qs, start=1):
            lines.append(f"**Câu {idx}:** {item.get('question', '')}")
            for opt_i, opt in enumerate(item.get("options") or []):
                letter = chr(65 + opt_i)
                lines.append(f"- **{letter}.** {opt}")
            ans_idx = int(item.get("correct_index", 0) or 0)
            ans_letter = chr(65 + ans_idx) if 0 <= ans_idx < 6 else "A"
            cit = item.get("citation") or {}
            doc_id = cit.get("doc_id") or item.get("doc_id", "")
            doc_name = cit.get("doc_name") or item.get("doc_name", "")
            chunk_id = cit.get("chunk_id") or item.get("chunk_id", "")
            section = cit.get("section") or item.get("section", "")
            page_start = cit.get("page_start") if cit.get("page_start") is not None else item.get("page_start")
            evidence = cit.get("evidence") or item.get("evidence_quote") or item.get("explanation", "")
            expl = item.get("explanation", "")
            src_suffix = f" (*{doc_name}*)" if doc_name and doc_name not in expl else ""
            lines.append(f"> **Đáp án:** `{ans_letter}` — *{expl}*{src_suffix} `[{idx}]`\n")
            cit_entry: Dict[str, Any] = {
                "index": idx,
                "doc_id": doc_id,
                "doc_name": doc_name,
                "chunk_id": chunk_id,
                "section": section,
                "text": evidence,
                "source_type": "local",
            }
            if page_start is not None:
                cit_entry["page_start"] = page_start
            cits.append(cit_entry)
        return {
            "answer": "\n".join(lines).strip(),
            "citations": cits,
            "telemetry": {
                "refused": False,
                "studio_task": "quiz_chat",
                "mode": quiz_mode,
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
    if _COMPARE_2DOCS_CMD_RE.search(qn):
        if len(valid_ids) < 2:
            return {
                "answer": "Cần bật ít nhất 2 tài liệu ở cột **Nguồn** để so sánh đối chiếu 2 tài liệu.",
                "citations": [],
                "telemetry": {"refused": True, "studio_task": "compare_2docs_chat"},
            }
        from webapp.studio.compare import compare_two_documents

        try:
            cmp = compare_two_documents(engine, doc_a_id=valid_ids[0], doc_b_id=valid_ids[1], max_sections=16)
        except ValueError as exc:
            return {
                "answer": str(exc),
                "citations": [],
                "telemetry": {"refused": True, "studio_task": "compare_2docs_chat"},
            }
        doc_a_meta = cmp.get("doc_a") if isinstance(cmp.get("doc_a"), dict) else {}
        doc_b_meta = cmp.get("doc_b") if isinstance(cmp.get("doc_b"), dict) else {}
        doc_a_id = str(doc_a_meta.get("doc_id") or valid_ids[0])
        doc_b_id = str(doc_b_meta.get("doc_id") or valid_ids[1])
        doc_a = str(doc_a_meta.get("name") or cmp.get("doc_a_name") or doc_a_id)
        doc_b = str(doc_b_meta.get("name") or cmp.get("doc_b_name") or doc_b_id)
        summary = cmp.get("summary") or {}
        aligned = cmp.get("aligned_rows") or cmp.get("aligned_pairs") or []
        lines = [
            f"### Đối chiếu 2 tài liệu: **{doc_a}** vs **{doc_b}**\n",
            f"- **Tổng quan:** `{summary.get('aligned_count', len(aligned))}` mục ghép cặp • `{summary.get('shared_count', 0)}` đồng nhất • `{summary.get('modified_count', 0)}` bổ sung/cập nhật • `{summary.get('conflict_count', 0)}` mâu thuẫn số liệu.\n",
            f"| Chủ đề / Mục | Trạng thái | {doc_a} | {doc_b} |",
            "| :--- | :---: | :--- | :--- |",
        ]
        cits: List[Dict[str, Any]] = []
        seen_cits: Dict[tuple, int] = {}

        def _add_cmp_cit(
            side: Dict[str, Any],
            fallback_doc_id: str,
            doc_name: str,
            fallback_sec: str,
            fallback_txt: str,
        ) -> str:
            txt = str(side.get("excerpt") or fallback_txt or "").strip()
            if not txt:
                return ""
            did = str(side.get("doc_id") or fallback_doc_id)
            cid = str(side.get("chunk_id") or "")
            sec = str(side.get("section") or fallback_sec or "")
            key = (did, cid or sec)
            if key in seen_cits:
                return f" `[{seen_cits[key]}]`"
            if len(cits) >= 12:
                return ""
            idx = len(cits) + 1
            entry: Dict[str, Any] = {
                "index": idx,
                "doc_id": did,
                "doc_name": doc_name,
                "chunk_id": cid,
                "section": sec,
                "text": txt,
                "source_type": "local",
            }
            if side.get("page_start") is not None:
                entry["page_start"] = side.get("page_start")
            cits.append(entry)
            seen_cits[key] = idx
            return f" `[{idx}]`"

        st_map = {
            "conflict": "Mâu thuẫn",
            "modified": "Cập nhật",
            "shared": "Đồng nhất",
            "insufficient_context": "Chưa đủ ngữ cảnh",
        }
        for p in aligned[:8]:
            pa = p.get("doc_a") if isinstance(p.get("doc_a"), dict) else {}
            pb = p.get("doc_b") if isinstance(p.get("doc_b"), dict) else {}
            st_lbl = st_map.get(p.get("status", ""), p.get("status", ""))
            raw_sa = str(pa.get("excerpt") or p.get("snippet_a") or "")
            raw_sb = str(pb.get("excerpt") or p.get("snippet_b") or "")
            sec_a = str(pa.get("section") or p.get("section_a") or "")
            sec_b = str(pb.get("section") or p.get("section_b") or "")
            tag_a = _add_cmp_cit(pa, doc_a_id, doc_a, sec_a, raw_sa)
            tag_b = _add_cmp_cit(pb, doc_b_id, doc_b, sec_b, raw_sb)
            sa = raw_sa[:140].replace("|", "/").replace("\n", " ") + tag_a
            sb = raw_sb[:140].replace("|", "/").replace("\n", " ") + tag_b
            topic = str(p.get("topic") or sec_a or sec_b or "Mục chung")[:60].replace("|", "/")
            lines.append(f"| **{topic}** | {st_lbl} | {sa} | {sb} |")
        if not aligned:
            for u in (cmp.get("unique_a") or [])[:4]:
                raw_u = str(u.get("excerpt") or "")
                sec_u = str(u.get("section") or "Nội dung riêng")
                tag_u = _add_cmp_cit(u, doc_a_id, doc_a, sec_u, raw_u)
                lines.append(
                    f"| **{sec_u[:60].replace('|', '/')}** | Chỉ có ở A | "
                    f"{raw_u[:140].replace('|', '/').replace(chr(10), ' ')}{tag_u} | — |"
                )
            for u in (cmp.get("unique_b") or [])[:4]:
                raw_u = str(u.get("excerpt") or "")
                sec_u = str(u.get("section") or "Nội dung riêng")
                tag_u = _add_cmp_cit(u, doc_b_id, doc_b, sec_u, raw_u)
                lines.append(
                    f"| **{sec_u[:60].replace('|', '/')}** | Chỉ có ở B | — | "
                    f"{raw_u[:140].replace('|', '/').replace(chr(10), ' ')}{tag_u} |"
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
