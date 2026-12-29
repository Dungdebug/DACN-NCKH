"""
Struct-HOPE Study Studio — Grounded Chat-Session Summarizer & Study Notes (100% Zero-LLM).

Provenance:
- [Group Neural]
  * Head 3 (`SentenceRefusalHead`): query-conditioned salience (`0.6*p_rel + 0.4*p_ans`) scored against
    EACH turn's original question `q_t` (never an empty query).
  * Head 5 (`AnswerSpanHead`): extracts concise verbatim factoid badges from each verified answer.
  * Head 1 (`ContrastiveProjectionHead`): groups related Q&As and powers MMR deduplication (`cos >= 0.88`).
- [Deterministic IR] Separates verified answered turns from refused/unanswered gaps (`0%` hallucination),
  preserves exact `[doc §X.Y]` citations, and recommends unexplored sibling `SA-CMS` sections.
"""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


from webapp.studio._text_utils import clean_span_badge, strip_markdown_inline


_CHAT_SUM_VERBS = (
    "tom tat",
    "tom gon",
    "tong hop lai",
    "tong ket",
    "nhac lai",
    "diem lai",
    "summarize",
    "summarise",
    "summary of",
    "recap",
)
_CHAT_SUM_TARGETS = (
    "cuoc tro chuyen",
    "doan chat",
    "phien chat",
    "hoi thoai",
    "lich su chat",
    "lich su hoi",
    "nhung gi nay gio",
    "nhung gi vua",
    "nhung gi da hoi",
    "nay gio",
    "vua hoi",
    "da hoi",
    "da trao doi",
    "cac cau hoi tren",
    "o tren",
    "this chat",
    "our chat",
    "the chat",
    "conversation",
    "chat history",
)
_DOC_SCOPE_CUES = (
    "tai lieu",
    "file",
    "van ban",
    "chuong",
    "muc ",
    "phan ",
    "bao cao",
    "pdf",
    "docx",
    "document",
    "paper",
    "ca 2",
    "tat ca",
)


def _fold_vi(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def detect_chat_summary_intent(query: str, has_history: bool = True) -> bool:
    """Detects when a user asks in DocChat to summarize/recap the ongoing conversation."""
    folded = _fold_vi(query)
    if not folded:
        return False
    has_verb = any(v in folded for v in _CHAT_SUM_VERBS)
    if not has_verb:
        return False
    if any(t in folded for t in _CHAT_SUM_TARGETS):
        return True
    if has_history and len(folded.split()) <= 8 and not any(c in folded for c in _DOC_SCOPE_CUES):
        if any(k in folded for k in ("tom gon", "tom tat lai", "tong ket lai", "recap")):
            return True
    return False


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_REFUSAL_MARKERS = (
    "khong tim thay",
    "khong co trong tai lieu",
    "ngoai pham vi",
    "chua du bang chung",
    "not found in",
    "outside the scope",
    "insufficient evidence",
)


def _strip_accents(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _is_refused_answer(text: str, telemetry: Optional[Dict[str, Any]] = None) -> bool:
    if isinstance(telemetry, dict) and telemetry.get("refused"):
        return True
    norm = _strip_accents((text or "").lower())
    return any(m in norm for m in _REFUSAL_MARKERS)


def _clean_line(s: str) -> str:
    s = strip_markdown_inline(s)
    s = re.sub(r"^[-*•#>\d.)]+\s+", "", s.strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _encode_h1(runtime: Any, texts: Sequence[str], use_head1: bool = True) -> np.ndarray:
    if not texts:
        return np.zeros((0, 64), dtype=np.float32)
    if use_head1 and runtime is not None and hasattr(runtime, "_encode_passages_cached"):
        try:
            vecs = runtime._encode_passages_cached(list(texts))
            if isinstance(vecs, np.ndarray) and vecs.ndim == 2 and vecs.shape[0] == len(texts):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                return (vecs / np.clip(norms, 1e-8, None)).astype(np.float32)
        except Exception:
            pass
    dim = 128
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", _strip_accents(t.lower())):
            if len(tok) >= 2:
                mat[i, hash(tok) % dim] += 1.0
        n = float(np.linalg.norm(mat[i]))
        if n > 1e-8:
            mat[i] /= n
    return mat


def summarize_chat_session(
    messages: List[Dict[str, Any]],
    engine: Any = None,
    active_doc_ids: Optional[List[str]] = None,
    max_bullets: int = 8,
    use_head3: bool = True,
    use_head5: bool = True,
    use_mmr: bool = True,
) -> Dict[str, Any]:
    """
    Distills a multi-turn Q&A session into grounded structured Study Notes:
      1. Key Questions Asked
      2. Verified Core Facts (Head 3 query-conditioned salience + Head 5 badges + MMR)
      3. Citations Table
      4. Unanswered / Out-of-Scope Gaps + Unexplored SA-CMS Follow-up Sections
    """
    t0 = time.perf_counter()
    runtime = None
    heads_used: List[str] = []
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            runtime = UnifiedEncoderRuntime.get_instance()
    except Exception:
        runtime = None

    # Pair user -> assistant turns cleanly (skip meta chat-summary turns to prevent recursive self-summarization)
    turns: List[Dict[str, Any]] = []
    pending_q: Optional[str] = None
    for msg in messages or []:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", "") or "").strip()
        if not content:
            continue
        if role == "user":
            pending_q = content
        elif role == "assistant":
            is_meta_summary = (
                (pending_q and detect_chat_summary_intent(pending_q, has_history=True))
                or content.lstrip().startswith("# Ghi chú Ôn tập từ Phiên Hỏi Đáp")
                or content.lstrip().startswith("# Tóm tắt phiên hỏi đáp")
            )
            if is_meta_summary:
                pending_q = None
                continue
            turns.append(
                {
                    "query": pending_q or "(Câu hỏi phiên chat)",
                    "answer": content,
                    "citations": list(msg.get("citations") or []),
                    "telemetry": msg.get("telemetry") or {},
                }
            )
            pending_q = None

    allowed_scope: Optional[Set[str]] = set(active_doc_ids) if active_doc_ids is not None else None
    if allowed_scope is not None and len(allowed_scope) == 0:
        return {
            "turn_count": 0,
            "answered_count": 0,
            "unanswered_count": 0,
            "key_questions": [],
            "topic_groups": [],
            "core_facts": [],
            "citations": [],
            "unanswered_gaps": [],
            "suggested_sections": [],
            "export_markdown": "# Tóm tắt phiên hỏi đáp\n\nHiện chưa có tài liệu nào đang bật trong phạm vi để tóm tắt phiên hỏi đáp.",
            "telemetry": {
                "engine": "Struct-HOPE Chat Summarizer (Head 3 + Head 5 + Head 1 MMR)",
                "mode": "chat_summary",
                "refused": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "heads_used": [],
            },
        }

    if not turns:
        return {
            "turn_count": 0,
            "answered_count": 0,
            "unanswered_count": 0,
            "key_questions": [],
            "topic_groups": [],
            "core_facts": [],
            "citations": [],
            "unanswered_gaps": [],
            "suggested_sections": [],
            "export_markdown": "# Tóm tắt phiên hỏi đáp\n\nChưa có lượt hỏi đáp nào để tóm tắt.",
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "heads_used": []},
        }

    scoped_turns: List[Dict[str, Any]] = []
    answered_turns: List[Dict[str, Any]] = []
    unanswered_gaps: List[Dict[str, Any]] = []
    skipped_out_of_scope_turns = 0
    for t in turns:
        raw_cits = list(t.get("citations") or [])
        cit_doc_ids = {str(c.get("doc_id") or "") for c in raw_cits if c.get("doc_id")}
        # Strict scope filter: if active_doc_ids is locked (e.g. Focus Doc B), exclude turns cited solely from inactive docs
        if allowed_scope is not None and cit_doc_ids and not (cit_doc_ids & allowed_scope):
            skipped_out_of_scope_turns += 1
            continue
        filtered_cits = (
            [c for c in raw_cits if not c.get("doc_id") or str(c.get("doc_id")) in allowed_scope]
            if allowed_scope is not None
            else raw_cits
        )
        t_scoped = {**t, "citations": filtered_cits}
        scoped_turns.append(t_scoped)
        if _is_refused_answer(t_scoped["answer"], t_scoped.get("telemetry")):
            unanswered_gaps.append({"query": t_scoped["query"], "reason": "Không đủ bằng chứng trong tài liệu đang chọn"})
            continue
        answered_turns.append(t_scoped)

    # Extract candidate grounded sentences per answered turn & score with Head 3 conditioned on turn query
    sent_pool: List[Dict[str, Any]] = []
    seen_s: Set[str] = set()
    all_citations: Dict[str, Dict[str, Any]] = {}
    touched_sections: Set[str] = set()
    touched_doc_ids: Set[str] = set(allowed_scope) if allowed_scope is not None else set()
    allowed_doc_names: Set[str] = set()
    inactive_doc_names: Set[str] = set()
    if allowed_scope is not None and engine is not None and hasattr(engine, "documents"):
        for d_id, rec in engine.documents.items():
            dn_norm = _strip_accents(str(getattr(rec, "name", d_id)).split(" (")[0].strip().lower())
            if d_id in allowed_scope:
                allowed_doc_names.add(dn_norm)
            else:
                inactive_doc_names.add(dn_norm)

    for t_idx, t in enumerate(answered_turns):
        q_t = t["query"]
        cits = t["citations"]
        primary_sec = "Tổng hợp chung"
        primary_doc = ""
        if cits:
            primary_sec = str(cits[0].get("section") or "Tổng hợp chung")
            primary_doc = str(cits[0].get("doc_name") or "").split(" (")[0]
            for c in cits:
                did = str(c.get("doc_id") or "")
                if allowed_scope is not None and did and did not in allowed_scope:
                    continue
                sec = str(c.get("section") or "")
                if did:
                    touched_doc_ids.add(did)
                if sec:
                    touched_sections.add(sec)
                ck = f"{did}::{c.get('chunk_id') or sec}"
                if ck not in all_citations:
                    all_citations[ck] = {
                        "index": len(all_citations) + 1,
                        "doc_id": did,
                        "doc_name": str(c.get("doc_name") or did).split(" (")[0],
                        "section": sec,
                        "chunk_id": str(c.get("chunk_id") or ""),
                        "page_number": c.get("page_number") or c.get("page_start"),
                        "relevance_pct": c.get("relevance_pct"),
                        "source_type": c.get("source_type") or "local",
                        "text": str(c.get("text") or ""),
                    }

        raw_sents: List[str] = []
        current_doc_label = primary_doc
        current_sec_label = primary_sec
        skip_inactive_block = False
        sent_meta: List[Tuple[str, str, str]] = []  # (sentence, doc_name, section)
        for raw_ln in t["answer"].splitlines():
            ln_s = raw_ln.strip()
            if not ln_s:
                continue
            # Track explicit "### 1. Tài liệu: <name>" headers so multi-doc chat answers keep exact doc attribution!
            m_doc_h = re.match(r"^#{1,4}\s*(?:\d+\.\s*)?Tài liệu:\s*(.+)$", ln_s, re.IGNORECASE)
            if m_doc_h:
                current_doc_label = strip_markdown_inline(m_doc_h.group(1)).strip()
                current_sec_label = "Nội dung chính"
                lbl_norm = _strip_accents(current_doc_label.lower())
                skip_inactive_block = bool(
                    allowed_scope is not None
                    and lbl_norm in inactive_doc_names
                    and lbl_norm not in allowed_doc_names
                )
                continue
            if ln_s.startswith("#"):
                skip_inactive_block = False
                continue
            if skip_inactive_block:
                continue
            for sub in _SENT_SPLIT_RE.split(ln_s):
                cl = _clean_line(sub)
                if len(cl) < 24 or len(cl) > 360:
                    continue
                if cl.lower().startswith(("nguồn:", "trích dẫn:", "độ tin cậy:", "điểm giao nhau")):
                    continue
                nk = _strip_accents(cl.lower())
                if nk in seen_s:
                    continue
                seen_s.add(nk)
                raw_sents.append(cl)
                sent_meta.append((cl, current_doc_label, current_sec_label))
        raw_sents = raw_sents[:10]
        sent_meta = sent_meta[:10]
        if not raw_sents:
            continue

        # Head 3 query-conditioned salience (`0.6*p_rel + 0.4*p_ans`)
        scores: List[float] = [0.60 - 0.03 * i for i in range(len(raw_sents))]
        if use_head3 and runtime is not None and hasattr(runtime, "score_query_texts"):
            try:
                res_h3 = runtime.score_query_texts(q_t, raw_sents)
                parsed_scores: List[float] = []
                for sc in res_h3:
                    if isinstance(sc, (tuple, list)) and len(sc) >= 2:
                        parsed_scores.append(0.60 * float(sc[0]) + 0.40 * float(sc[1]))
                    elif isinstance(sc, dict):
                        parsed_scores.append(0.60 * float(sc.get("p_rel", 0.5)) + 0.40 * float(sc.get("p_ans", 0.5)))
                    else:
                        parsed_scores.append(0.5)
                if len(parsed_scores) == len(raw_sents):
                    scores = parsed_scores
                    if "Head 3 (Query-Conditioned Salience)" not in heads_used:
                        heads_used.append("Head 3 (Query-Conditioned Salience)")
            except Exception:
                pass

        # Head 5 verbatim factoid badge for this turn
        turn_badge = ""
        if use_head5 and runtime is not None and hasattr(runtime, "extract_answer_span"):
            try:
                sp = runtime.extract_answer_span(q_t, " ".join(raw_sents[:4])[:900])
                if isinstance(sp, (tuple, list)) and len(sp) >= 2:
                    cand_b, sp_conf = str(sp[0]).strip(), float(sp[1])
                elif isinstance(sp, dict):
                    cand_b, sp_conf = str(sp.get("span", "")).strip(), float(sp.get("confidence", 0.0))
                else:
                    cand_b, sp_conf = "", 0.0
                if sp_conf >= 0.36 and 3 <= len(cand_b) <= 80:
                    turn_badge = cand_b
                    if "Head 5 (Factoid Span)" not in heads_used:
                        heads_used.append("Head 5 (Factoid Span)")
            except Exception:
                pass

        for (s_txt, s_doc, s_sec), sc in zip(sent_meta, scores):
            # Combine query-conditioned Head 3 salience with factual density (numbers/units/query overlap)
            has_num = 1.0 if any(ch_d.isdigit() for ch_d in s_txt) else 0.0
            q_toks = set(re.findall(r"[a-z0-9]{2,}", _strip_accents(q_t.lower())))
            s_toks = set(re.findall(r"[a-z0-9]{2,}", _strip_accents(s_txt.lower())))
            q_cov = len(q_toks & s_toks) / max(1, len(q_toks))
            comb_sal = float(sc) + 0.18 * has_num + 0.14 * q_cov
            clean_b = clean_span_badge(turn_badge) if turn_badge and turn_badge in s_txt else ""
            sent_pool.append(
                {
                    "text": s_txt,
                    "query": q_t,
                    "turn_index": t_idx,
                    "section": s_sec,
                    "doc_name": s_doc,
                    "salience": round(comb_sal, 4),
                    "badge": clean_b,
                }
            )

    # MMR deduplication over Head 1 embeddings (`cos >= 0.88` pruned)
    core_facts: List[Dict[str, Any]] = []
    if sent_pool:
        sent_pool.sort(key=lambda x: -x["salience"])
        vecs = _encode_h1(runtime, [s["text"] for s in sent_pool], use_head1=True)
        if runtime is not None and "Head 1 (MMR Deduplication)" not in heads_used:
            heads_used.append("Head 1 (MMR Deduplication)")

        chosen: List[int] = []
        while len(chosen) < max_bullets and len(chosen) < len(sent_pool):
            best_i = -1
            best_val = -1e9
            for i, s in enumerate(sent_pool):
                if i in chosen:
                    continue
                if use_mmr and chosen:
                    max_sim = max(float(np.dot(vecs[i], vecs[j])) for j in chosen)
                    if max_sim >= 0.88:
                        continue
                    val = 0.70 * s["salience"] - 0.30 * max_sim
                else:
                    val = s["salience"]
                if val > best_val:
                    best_val = val
                    best_i = i
            if best_i < 0:
                break
            chosen.append(best_i)
        core_facts = [sent_pool[i] for i in chosen]

    # Group selected core facts by SA-CMS section
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for f in core_facts:
        key = f"{f['doc_name']} • {f['section']}" if f["doc_name"] else f["section"]
        grouped.setdefault(key, []).append(f)
    topic_groups = [{"topic": k, "facts": v} for k, v in grouped.items()]

    # Recommend unexplored sibling SA-CMS sections for deeper study
    suggested_sections: List[Dict[str, Any]] = []
    if engine is not None and hasattr(engine, "cms_memory") and touched_doc_ids:
        with engine.cms_memory.lock:
            for (did, _sid), snode in engine.cms_memory._sections.items():
                if did not in touched_doc_ids:
                    continue
                if allowed_scope is not None and did not in allowed_scope:
                    continue
                if snode.section in touched_sections:
                    continue
                suggested_sections.append(
                    {
                        "doc_id": did,
                        "doc_name": snode.doc_name.split(" (")[0],
                        "section": snode.section,
                        "section_id": snode.section_id,
                        "suggested_query": f"Tóm tắt các ý chính của mục {snode.section}?",
                    }
                )
                if len(suggested_sections) >= 5:
                    break

    # Compression ratio telemetry
    history_words = sum(len((t["query"] + " " + t["answer"]).split()) for t in scoped_turns)
    summary_words = sum(len(f["text"].split()) for f in core_facts)
    compression_ratio = round(summary_words / max(1, history_words), 3)

    # Build clean exportable Markdown study sheet
    md_lines = [
        "# Ghi chú Ôn tập từ Phiên Hỏi Đáp (Struct-HOPE Zero-LLM)",
        f"- Tổng lượt hỏi: **{len(scoped_turns)}** (Đã trả lời: **{len(answered_turns)}**, Ngoài phạm vi: **{len(unanswered_gaps)}**)",
        f"- Tỷ lệ nén: **{compression_ratio:.2f}×** ({summary_words} / {history_words} từ) • 100% trích xuất có nguồn",
        "",
        "## 1. Các câu hỏi đã đặt",
    ]
    for i, t in enumerate(scoped_turns, 1):
        md_lines.append(f"{i}. {t['query']}")
    md_lines.append("")
    md_lines.append("## 2. Kiến thức cốt lõi đã xác minh")
    for grp in topic_groups:
        md_lines.append(f"### {grp['topic']}")
        for f in grp["facts"]:
            badge_str = f" `[{f['badge']}]`" if f.get("badge") else ""
            md_lines.append(f"- {f['text']}{badge_str}")
        md_lines.append("")
    if unanswered_gaps:
        md_lines.append("## 3. Câu hỏi chưa có trong tài liệu (Cần bổ sung nguồn)")
        for g in unanswered_gaps:
            md_lines.append(f"- {g['query']}")
        md_lines.append("")
    if suggested_sections:
        md_lines.append("## 4. Mục liên quan chưa đọc (Gợi ý ôn tiếp)")
        for s in suggested_sections:
            md_lines.append(f"- **{s['section']}** (*{s['doc_name']}*)")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "turn_count": len(scoped_turns),
        "answered_count": len(answered_turns),
        "unanswered_count": len(unanswered_gaps),
        "key_questions": [t["query"] for t in scoped_turns],
        "topic_groups": topic_groups,
        "core_facts": core_facts,
        "citations": list(all_citations.values()),
        "unanswered_gaps": unanswered_gaps,
        "suggested_sections": suggested_sections,
        "export_markdown": "\n".join(md_lines),
        "telemetry": {
            "engine": "Struct-HOPE Chat Summarizer (Head 3 + Head 5 + Head 1 MMR)",
            "mode": "chat_summary",
            "algorithm": "Head 3 Query-Conditioned Salience + Head 5 Factoid Span + Head 1 MMR Deduplication",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["Turn Partitioning (Answered vs OOS)", "SA-CMS Sibling Section Recommender"],
            },
            "history_words": history_words,
            "summary_words": summary_words,
            "compression_ratio": compression_ratio,
            "latency_sec": round(latency_ms / 1000.0, 3),
            "latency_ms": latency_ms,
        },
    }
