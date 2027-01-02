"""
Struct-HOPE Study Studio — 2-Document Structured Comparison Engine (100% Zero-LLM).

Provenance:
- [Group Neural] Head 1 (`ContrastiveProjectionHead`) for dense cross-document section alignment;
  Head 6 (`PolarityHead`) strictly as a secondary corroborating signal (`conf >= 0.60` + entity/lexical overlap).
- [Deterministic IR / Rules] `SA-CMS` `SectionMemoryNode` & `fact_cards`, greedy max-weight bipartite matching
  ($S_{ij} = 0.65 \cos_{H1} + 0.35 J_{\text{lex}}$), `cms_memory.detect_cross_doc_conflicts()`,
  and explicit `unique_a` / `unique_b` buckets (never force-pairing unrelated sections).
"""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


from webapp.studio._text_utils import strip_markdown_inline, word_safe_truncate


_STOP = {
    "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong",
    "co", "la", "tu", "den", "ve", "theo", "tai", "khi", "nhu", "nay", "do",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
}
_NUM_UNIT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%|ms|s|giay|phut|gio|ngay|thang|nam|gb|mb|kb|trieu|ty|vnd|usd|mmhg|mg|ml|tin chi|diem)?",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _token_set(text: str) -> Set[str]:
    low = _strip_accents((text or "").lower())
    return {t for t in re.findall(r"[a-z0-9]+", low) if len(t) >= 2 and t not in _STOP}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _extract_numeric_tokens(text: str) -> List[Tuple[float, str, str]]:
    out: List[Tuple[float, str, str]] = []
    for m in _NUM_UNIT_RE.finditer(text or ""):
        raw_num = m.group(1).replace(",", ".")
        unit = _strip_accents((m.group(2) or "").lower())
        try:
            val = float(raw_num)
        except ValueError:
            continue
        out.append((val, unit, m.group(0).strip()))
    return out


def _collect_doc_sections(engine: Any, doc_id: str, max_sections: int = 24) -> List[Dict[str, Any]]:
    """Extracts clean section records for a document from SA-CMS + chunks."""
    doc_chunks = [c for c in engine.chunks if c.doc_id == doc_id and not getattr(c, "is_boilerplate", False)]
    if not doc_chunks:
        doc_chunks = [c for c in engine.chunks if c.doc_id == doc_id]

    cms_lookup: Dict[str, Any] = {}
    if hasattr(engine, "cms_memory"):
        with engine.cms_memory.lock:
            for (did, _sid), snode in engine.cms_memory._sections.items():
                if did == doc_id:
                    cms_lookup[snode.section.strip()] = snode
                    cms_lookup[snode.section_id] = snode

    sec_map: Dict[str, Dict[str, Any]] = {}
    for ch in doc_chunks:
        sec_title = (ch.section or "Nội dung chính").strip()
        sec_uid = (getattr(ch, "section_uid", "") or "").strip() or f"{doc_id}::{sec_title}"
        if sec_uid not in sec_map:
            snode = cms_lookup.get(sec_uid) or cms_lookup.get(sec_title)
            sec_map[sec_uid] = {
                "doc_id": doc_id,
                "section_uid": sec_uid,
                "section": sec_title,
                "page_start": int(getattr(ch, "page_start", 1) or 1),
                "chunk_id": ch.chunk_id,
                "texts": [],
                "summary": snode.summary if snode else "",
                "key_concepts": list(snode.key_concepts) if snode else [],
                "fact_cards": list(snode.fact_cards) if snode else [],
            }
        sec_map[sec_uid]["texts"].append(ch.text)

    out: List[Dict[str, Any]] = []
    for rec in sec_map.values():
        full_txt = " ".join(rec["texts"]).strip()
        rec["text"] = full_txt[:2200]
        rec["section"] = strip_markdown_inline(rec["section"]) or "Nội dung chính"
        rec["summary"] = word_safe_truncate(rec["summary"] or full_txt, 260)
        rec["lex_tokens"] = _token_set(f"{rec['section']} {' '.join(rec['key_concepts'])} {rec['summary'][:220]}")
        out.append(rec)
    return out[:max_sections]


def _encode_sections(runtime: Any, sections: Sequence[Dict[str, Any]], use_head1: bool = True) -> np.ndarray:
    texts = [f"{s['section']}. {s['summary'][:350]}" for s in sections]
    if not texts:
        return np.zeros((0, 128), dtype=np.float32)
    if use_head1 and runtime is not None and hasattr(runtime, "_encode_passages_cached"):
        try:
            vecs = runtime._encode_passages_cached(texts)
            if isinstance(vecs, np.ndarray) and vecs.ndim == 2 and vecs.shape[0] == len(texts):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                return (vecs / np.clip(norms, 1e-8, None)).astype(np.float32)
        except Exception:
            pass
    # Lexical BoW fallback for ablation `w/o Head 1`
    vocab: Dict[str, int] = {}
    tok_lists = [list(s["lex_tokens"]) for s in sections]
    for tl in tok_lists:
        for t in tl:
            if t not in vocab:
                vocab[t] = len(vocab)
    dim = max(1, len(vocab))
    mat = np.zeros((len(sections), dim), dtype=np.float32)
    for i, tl in enumerate(tok_lists):
        for t in tl:
            mat[i, vocab[t]] += 1.0
        n = float(np.linalg.norm(mat[i]))
        if n > 1e-8:
            mat[i] /= n
    return mat


def _detect_pair_status(
    sec_a: Dict[str, Any],
    sec_b: Dict[str, Any],
    cms_conflicts: List[Dict[str, Any]],
    runtime: Any,
    use_head6: bool = True,
    use_rules: bool = True,
) -> Tuple[str, str, float, List[str]]:
    """
    Classifies an aligned section pair into: `conflict`, `modified`, `shared`, or `insufficient_context`.
    Returns `(status, reason, confidence, signals_used)`.
    """
    signals: List[str] = []

    # 1. Check SA-CMS Fact-Card conflict hits + order-insensitive numeric multiset diff
    if use_rules:
        nums_a = _extract_numeric_tokens(sec_a["text"][:1200])
        nums_b = _extract_numeric_tokens(sec_b["text"][:1200])
        by_unit_a: Dict[str, List[Tuple[float, str]]] = {}
        by_unit_b: Dict[str, List[Tuple[float, str]]] = {}
        for v, u, raw in nums_a:
            if u:
                by_unit_a.setdefault(u, []).append((v, raw))
        for v, u, raw in nums_b:
            if u:
                by_unit_b.setdefault(u, []).append((v, raw))

        unmatched_by_unit: Dict[str, Tuple[List[Tuple[float, str]], List[Tuple[float, str]]]] = {}
        for u in sorted(set(by_unit_a) & set(by_unit_b)):
            list_a = sorted(by_unit_a[u], key=lambda x: x[0])
            list_b = sorted(by_unit_b[u], key=lambda x: x[0])
            unmatched_a: List[Tuple[float, str]] = []
            used_b: Set[int] = set()
            for va, ra in list_a:
                best_j = -1
                best_rel = 1.0
                for j, (vb, _rb) in enumerate(list_b):
                    if j in used_b:
                        continue
                    denom = max(abs(va), abs(vb))
                    rel = 0.0 if denom == 0 else abs(va - vb) / denom
                    if rel < 0.05 and rel < best_rel:
                        best_rel = rel
                        best_j = j
                if best_j >= 0:
                    used_b.add(best_j)
                else:
                    unmatched_a.append((va, ra))
            unmatched_b = [list_b[j] for j in range(len(list_b)) if j not in used_b]
            unmatched_by_unit[u] = (unmatched_a, unmatched_b)

        for cf in cms_conflicts:
            if (
                (cf.get("section_a") == sec_a["section"] and cf.get("section_b") == sec_b["section"])
                or (cf.get("section_a") == sec_b["section"] and cf.get("section_b") == sec_a["section"])
            ):
                # Suppress false numeric_mismatch when both sections share the exact same order-insensitive (val, unit) multiset
                if cf.get("kind") == "numeric_mismatch":
                    cf_nums_a = _extract_numeric_tokens(str(cf.get("val_a") or ""))
                    cf_nums_b = _extract_numeric_tokens(str(cf.get("val_b") or ""))
                    if cf_nums_a and cf_nums_b and cf_nums_a[0][1] and cf_nums_a[0][1] == cf_nums_b[0][1]:
                        u_cf = cf_nums_a[0][1]
                        if u_cf in unmatched_by_unit:
                            ua_u, ub_u = unmatched_by_unit[u_cf]
                            if not ua_u and not ub_u:
                                continue
                signals.append(f"SA-CMS {cf.get('kind', 'conflict')}")
                reason = f"Lệch {cf.get('subject', 'thông số')}: [{cf.get('val_a')}] vs [{cf.get('val_b')}]"
                return "conflict", reason, float(cf.get("similarity", 0.85)), signals

        for u, (unmatched_a, unmatched_b) in unmatched_by_unit.items():
            if unmatched_a and unmatched_b:
                va, ra = unmatched_a[0]
                vb, rb = unmatched_b[0]
                if max(abs(va), abs(vb)) > 0 and abs(va - vb) / max(abs(va), abs(vb)) >= 0.05:
                    signals.append("Numeric Delta Rule (>=5%)")
                    return "conflict", f"Chênh lệch chỉ số ({u}): {ra} vs {rb}", 0.82, signals

    # 2. Secondary Head 6 Polarity corroboration (ONLY when lexical overlap confirms shared topic)
    lex_ov = _jaccard(sec_a["lex_tokens"], sec_b["lex_tokens"])
    if use_head6 and runtime is not None and lex_ov >= 0.12 and hasattr(runtime, "predict_polarity"):
        try:
            q_probe = f"Hai nội dung này có thống nhất không? {sec_a['summary'][:240]}"
            pol = runtime.predict_polarity(q_probe, sec_b["summary"][:420])
            if isinstance(pol, (tuple, list)) and len(pol) >= 2:
                lbl, conf = str(pol[0]).upper(), float(pol[1])
            elif isinstance(pol, dict):
                lbl, conf = str(pol.get("label", "NEUTRAL")).upper(), float(pol.get("confidence", 0.0))
            else:
                lbl, conf = "NEUTRAL", 0.0
            if lbl == "NO" and conf >= 0.65:
                signals.append(f"Head 6 Polarity=NO ({conf:.2f})")
                return "conflict", f"Head 6 phát hiện tín hiệu mâu thuẫn ngữ nghĩa (conf={conf:.2f})", conf, signals
            if lbl == "YES" and conf >= 0.62:
                signals.append(f"Head 6 Polarity=YES ({conf:.2f})")
                return "shared", f"Nội dung tương đồng và thống nhất (Head 6 YES, conf={conf:.2f})", conf, signals
        except Exception:
            pass

    # 3. Lexical / normalized exactness fallback (honest distinction between shared vs modified vs insufficient)
    norm_a = _strip_accents(sec_a["text"][:600].lower())
    norm_b = _strip_accents(sec_b["text"][:600].lower())
    if norm_a == norm_b or lex_ov >= 0.60:
        return "shared", "Nội dung cốt lõi tương đồng giữa 2 tài liệu", round(max(0.65, lex_ov), 3), signals or ["Lexical Overlap"]
    if lex_ov >= 0.18:
        return "modified", "Cùng chủ đề nhưng có bổ sung/chỉnh sửa chi tiết giữa 2 bản", round(0.50 + 0.35 * lex_ov, 3), signals or ["Section Alignment"]
    return "insufficient_context", "Liên quan chủ đề nhưng chưa đủ chứng cứ kết luận mâu thuẫn hay đồng nhất", round(lex_ov, 3), signals


def compare_two_documents(
    engine: Any,
    doc_a_id: str,
    doc_b_id: str,
    max_sections: int = 16,
    align_threshold: float = 0.28,
    use_head1: bool = True,
    use_head6: bool = True,
    use_rules: bool = True,
) -> Dict[str, Any]:
    """
    Performs structured Zero-LLM side-by-side comparison of Doc A vs Doc B.
    """
    t0 = time.perf_counter()
    rec_a = engine.documents.get(doc_a_id)
    rec_b = engine.documents.get(doc_b_id)
    if rec_a is None or rec_b is None:
        raise KeyError("Không tìm thấy một hoặc cả hai tài liệu cần so sánh.")
    if not bool(getattr(rec_a, "enabled", True)) or not bool(getattr(rec_b, "enabled", True)):
        raise ValueError("Tài liệu đang bị tắt, hãy bật lại cả hai tài liệu trước khi so sánh.")
    if doc_a_id == doc_b_id:
        raise ValueError("Hãy chọn 2 tài liệu khác nhau để so sánh.")

    name_a = rec_a.name.split(" (")[0]
    name_b = rec_b.name.split(" (")[0]
    secs_a = _collect_doc_sections(engine, doc_a_id, max_sections=max_sections)
    secs_b = _collect_doc_sections(engine, doc_b_id, max_sections=max_sections)

    runtime = None
    heads_used: List[str] = []
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            runtime = UnifiedEncoderRuntime.get_instance()
    except Exception:
        runtime = None

    # Compute dense + lexical similarity matrix
    if use_head1 and runtime is not None:
        vecs_a = _encode_sections(runtime, secs_a, use_head1=True)
        vecs_b = _encode_sections(runtime, secs_b, use_head1=True)
        heads_used.append("Head 1 (Contrastive Alignment)")
        w_dense, w_lex = 0.65, 0.35
    else:
        # Pure lexical baseline for ablation w/o Head 1
        vecs_a = np.zeros((len(secs_a), 1), dtype=np.float32)
        vecs_b = np.zeros((len(secs_b), 1), dtype=np.float32)
        w_dense, w_lex = 0.0, 1.0

    # Greedy max-weight bipartite matching
    candidates: List[Tuple[float, float, float, int, int]] = []
    for i, sa in enumerate(secs_a):
        for j, sb in enumerate(secs_b):
            cos = max(0.0, float(np.dot(vecs_a[i], vecs_b[j]))) if w_dense > 0 else 0.0
            jac = _jaccard(sa["lex_tokens"], sb["lex_tokens"])
            title_jac = _jaccard(_token_set(sa["section"]), _token_set(sb["section"]))
            score = w_dense * cos + w_lex * max(jac, title_jac)
            eff_thresh = align_threshold if w_dense > 0 else 0.14
            if score >= eff_thresh and (jac >= 0.08 or title_jac >= 0.25 or cos >= 0.45):
                candidates.append((score, cos, jac, i, j))
    candidates.sort(key=lambda x: -x[0])

    matched_a: Set[int] = set()
    matched_b: Set[int] = set()
    pairs: List[Tuple[float, float, float, int, int]] = []
    for score, cos, jac, i, j in candidates:
        if i in matched_a or j in matched_b:
            continue
        matched_a.add(i)
        matched_b.add(j)
        pairs.append((score, cos, jac, i, j))

    # Run SA-CMS Fact-Card cross-doc conflict auditor scoped strictly to {doc_a_id, doc_b_id}
    cms_conflicts: List[Dict[str, Any]] = []
    if use_rules and hasattr(engine, "cms_memory"):
        cms_conflicts = engine.cms_memory.detect_cross_doc_conflicts(
            allowed_doc_ids={doc_a_id, doc_b_id},
            max_conflicts=20,
        )

    aligned_rows: List[Dict[str, Any]] = []
    contradictions: List[Dict[str, Any]] = []
    shared_facts: List[Dict[str, Any]] = []
    head6_fired = False

    for score, cos, jac, i, j in pairs:
        sa, sb = secs_a[i], secs_b[j]
        status, reason, conf, signals = _detect_pair_status(
            sa, sb, cms_conflicts, runtime, use_head6=use_head6, use_rules=use_rules
        )
        if any("Head 6" in s for s in signals):
            head6_fired = True
        row = {
            "topic": sa["section"],
            "similarity": round(score, 3),
            "dense_cos": round(cos, 3),
            "lexical_jaccard": round(jac, 3),
            "status": status,
            "reason": reason,
            "confidence": round(conf, 3),
            "signals": signals,
            "doc_a": {
                "doc_id": doc_a_id,
                "section": sa["section"],
                "section_uid": sa["section_uid"],
                "chunk_id": sa["chunk_id"],
                "page_start": sa["page_start"],
                "excerpt": word_safe_truncate(sa["summary"], 260),
            },
            "doc_b": {
                "doc_id": doc_b_id,
                "section": sb["section"],
                "section_uid": sb["section_uid"],
                "chunk_id": sb["chunk_id"],
                "page_start": sb["page_start"],
                "excerpt": word_safe_truncate(sb["summary"], 260),
            },
        }
        aligned_rows.append(row)
        if status == "conflict":
            contradictions.append(row)
        elif status == "shared":
            shared_facts.append(row)

    if head6_fired:
        heads_used.append("Head 6 (PolarityHead)")

    unique_a = [
        {
            "doc_id": doc_a_id,
            "section": secs_a[i]["section"],
            "section_uid": secs_a[i]["section_uid"],
            "chunk_id": secs_a[i]["chunk_id"],
            "page_start": secs_a[i]["page_start"],
            "excerpt": word_safe_truncate(secs_a[i]["summary"], 220),
        }
        for i in range(len(secs_a))
        if i not in matched_a
    ]
    unique_b = [
        {
            "doc_id": doc_b_id,
            "section": secs_b[j]["section"],
            "section_uid": secs_b[j]["section_uid"],
            "chunk_id": secs_b[j]["chunk_id"],
            "page_start": secs_b[j]["page_start"],
            "excerpt": word_safe_truncate(secs_b[j]["summary"], 220),
        }
        for j in range(len(secs_b))
        if j not in matched_b
    ]

    # Sort aligned rows: conflicts first, then modified, then shared
    order = {"conflict": 0, "modified": 1, "shared": 2, "insufficient_context": 3}
    aligned_rows.sort(key=lambda r: (order.get(r["status"], 9), -r["similarity"]))

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "doc_a": {"doc_id": doc_a_id, "name": name_a, "section_count": len(secs_a)},
        "doc_b": {"doc_id": doc_b_id, "name": name_b, "section_count": len(secs_b)},
        "summary": {
            "aligned_count": len(aligned_rows),
            "shared_count": len(shared_facts),
            "modified_count": sum(1 for r in aligned_rows if r["status"] == "modified"),
            "conflict_count": len(contradictions),
            "unique_a_count": len(unique_a),
            "unique_b_count": len(unique_b),
        },
        "aligned_rows": aligned_rows,
        "contradictions": contradictions,
        "cms_fact_conflicts": cms_conflicts,
        "unique_a": unique_a,
        "unique_b": unique_b,
        "telemetry": {
            "algorithm": "Head 1 Bipartite Alignment + SA-CMS Fact-Card Diff + Head 6 Polarity Audit",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["Greedy Max-Weight Bipartite Matching", "SA-CMS Numeric/Policy Conflict Auditor"],
            },
            "latency_ms": latency_ms,
        },
    }
