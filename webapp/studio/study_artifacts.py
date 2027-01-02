"""
Grounded Zero-LLM Study Studio Artifacts: Flashcards, Slides (HTML/Print PDF) & KPI Infographic SVG.

100% Homegrown, Offline Air-Gap, Zero External LLMs / Zero External Dependencies:
  - Reuses existing `FactGraphIndex` (canonical SI scaling + `FactTuple`), `Head 3/5` (`quiz_exam.py`),
    `SA-CMS` section hierarchy, and `source_viewer._utf16_offset` for UTF-16 Source Highlight jumping.
  - Every card, slide bullet, KPI tile, and SVG chart bar carries explicit traceable provenance:
    `doc_id`, `doc_name`, `chunk_id`, `sentence_id`, `utf16_start`, `utf16_end`, `cit_index`.
  - Strict empty-scope safety: `doc_ids == []` NEVER widens to inactive documents.
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from webapp.reasoning.evidence_fusion import split_sentences_with_offsets
from webapp.reasoning.fact_graph import FactGraphIndex, _to_base_value
from webapp.studio.source_viewer import _utf16_offset


_DIM_LABELS_VI: Dict[str, Tuple[str, str]] = {
    "percent": ("Hiệu suất / Tỷ lệ (%)", "%"),
    "power": ("Công suất (quy đổi W)", "W"),
    "energy": ("Dung lượng năng lượng (kWh)", "kWh"),
    "energy_density": ("Mật độ năng lượng (Wh/kg)", "Wh/kg"),
    "time": ("Thời gian / Độ trễ (quy đổi s)", "s"),
    "memory": ("Bộ nhớ / RAM (quy đổi MB)", "MB"),
    "speed": ("Vận tốc / Tốc độ (quy đổi m/s)", "m/s"),
    "distance": ("Khoảng cách / Độ sâu (quy đổi m)", "m"),
    "mass": ("Tải trọng / Khối lượng (quy đổi kg)", "kg"),
    "bandwidth": ("Băng thông (quy đổi Mbps)", "Mbps"),
    "frequency": ("Tần số (quy đổi Hz)", "Hz"),
    "carbon_intensity": ("Cường độ phát thải (gCO2/kWh)", "gCO2/kWh"),
    "currency": ("Giá trị tài chính (quy đổi đồng)", "đồng"),
    "cycles": ("Chu kỳ sạc xả / Tuổi thọ", "chu kỳ"),
    "credits": ("Số tín chỉ", "tín chỉ"),
}


def _resolve_valid_doc_ids(engine: Any, doc_ids: Optional[Sequence[str]]) -> List[str]:
    if doc_ids is not None:
        return [
            did
            for did in dict.fromkeys(doc_ids)
            if did in engine.documents and bool(getattr(engine.documents[did], "enabled", True))
        ]
    return [d.doc_id for d in engine.documents.values() if d.enabled]


def _short_doc_name(engine: Any, doc_id: str) -> str:
    rec = engine.documents.get(doc_id)
    raw = getattr(rec, "name", doc_id) if rec is not None else doc_id
    return str(raw).split(" (")[0].strip()


def _sentence_utf16_bounds(chunk_text: str, sentence_text: str, span_text: str = "") -> Tuple[int, int, int, int]:
    """Computes UTF-16 [sent_start, sent_end, span_start, span_end] inside `chunk_text`."""
    if not chunk_text or not sentence_text:
        return 0, 0, 0, 0
    s_pos = chunk_text.find(sentence_text)
    if s_pos < 0:
        s_pos = chunk_text.lower().find(sentence_text.lower())
    if s_pos < 0:
        return 0, 0, 0, 0
    s_end = s_pos + len(sentence_text)
    sp_s, sp_e = s_pos, s_end
    if span_text:
        rel = sentence_text.find(span_text)
        if rel < 0:
            rel = sentence_text.lower().find(span_text.lower())
        if rel >= 0:
            sp_s = s_pos + rel
            sp_e = sp_s + len(span_text)
    return (
        _utf16_offset(chunk_text, s_pos),
        _utf16_offset(chunk_text, s_end),
        _utf16_offset(chunk_text, sp_s),
        _utf16_offset(chunk_text, sp_e),
    )


def _chunk_page(ch: Any) -> int:
    if ch is None:
        return 1
    return int(getattr(ch, "page_number", None) or getattr(ch, "page_start", None) or 1)


def _register_citation(
    citations: List[Dict[str, Any]],
    cit_key_to_idx: Dict[Tuple[str, ...], int],
    *,
    doc_id: str,
    doc_name: str,
    doc_version: int,
    chunk_id: str,
    section: str,
    page_number: int,
    snippet: str,
) -> int:
    snip_clean = (snippet or "").strip()
    snip_key = re.sub(r"\s+", " ", snip_clean.lower())[:160]
    key = (doc_id, chunk_id, snip_key)
    if key in cit_key_to_idx:
        return cit_key_to_idx[key]
    idx = len(citations) + 1
    cit_key_to_idx[key] = idx
    citations.append(
        {
            "index": idx,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "document_version": doc_version,
            "chunk_id": chunk_id,
            "section": section,
            "page_number": page_number,
            "snippet": snip_clean[:280],
            "source_type": "local",
        }
    )
    return idx


def _round_robin_facts(facts: Sequence[Any], doc_ids: Sequence[str]) -> List[Any]:
    """Interleaves FactTuples round-robin by `doc_id` so multi-doc Flashcards & KPIs cover all active sources."""
    by_doc: Dict[str, List[Any]] = {}
    for ft in facts:
        by_doc.setdefault(ft.doc_id, []).append(ft)
    ordered: List[Any] = []
    max_n = max((len(v) for v in by_doc.values()), default=0)
    for r in range(max_n):
        for did in doc_ids:
            fl = by_doc.get(did) or []
            if r < len(fl):
                ordered.append(fl[r])
    return ordered


def _build_dim_question(subject: str, dimension: str, section: str) -> str:
    dim_prompts = {
        "percent": f"Chỉ số tỷ lệ / hiệu suất của {subject} là bao nhiêu?",
        "power": f"Công suất định mức của {subject} là bao nhiêu?",
        "energy": f"Dung lượng năng lượng của {subject} là bao nhiêu?",
        "energy_density": f"Mật độ năng lượng của {subject} là bao nhiêu?",
        "time": f"Thời gian / độ trễ / chu kỳ liên quan đến {subject} là bao nhiêu?",
        "memory": f"Mức bộ nhớ (RAM/VRAM) của {subject} là bao nhiêu?",
        "speed": f"Vận tốc / tốc độ của {subject} là bao nhiêu?",
        "distance": f"Khoảng cách / độ cao / độ sâu của {subject} là bao nhiêu?",
        "mass": f"Tải trọng / khối lượng của {subject} là bao nhiêu?",
        "carbon_intensity": f"Ngưỡng phát thải carbon của {subject} là bao nhiêu?",
        "cycles": f"Tuổi thọ chu kỳ thiết kế của {subject} là bao nhiêu?",
        "currency": f"Giá trị / hạn mức tài chính của {subject} là bao nhiêu?",
    }
    return dim_prompts.get(dimension, f'Thông số chính của "{subject}" trong mục "{section}" là gì?')


def build_grounded_flashcards(
    engine: Any,
    *,
    doc_ids: Optional[Sequence[str]] = None,
    max_cards: int = 12,
) -> Dict[str, Any]:
    """
    Generates 100% grounded Flashcards (Front -> Back + Verbatim Quote + UTF-16 Source Offset)
    strictly scoped to `doc_ids`, combining `FactGraphIndex` (`FactTuple`s) and `quiz_exam` (`Head 3/5` cloze).
    """
    t0 = time.perf_counter()
    valid_ids = _resolve_valid_doc_ids(engine, doc_ids)
    if not valid_ids:
        return {
            "doc_ids": [],
            "cards": [],
            "citations": [],
            "empty_message": "Chưa có tài liệu nào đang bật. Hãy bật ít nhất 1 nguồn ở cột trái để tạo Thẻ ghi nhớ.",
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "card_count": 0, "heads_used": []},
        }

    allowed_set = set(valid_ids)
    scoped_chunks = [ch for ch in engine.chunks if ch.doc_id in allowed_set]
    chunk_by_id = {ch.chunk_id: ch for ch in scoped_chunks}
    doc_names = {did: _short_doc_name(engine, did) for did in valid_ids}

    fg = FactGraphIndex.build_from_chunks(scoped_chunks, doc_names)
    citations: List[Dict[str, Any]] = []
    cit_map: Dict[Tuple[str, ...], int] = {}
    cards: List[Dict[str, Any]] = []
    seen_back: set = set()
    heads_used: List[str] = []

    # Source 1: FactGraph grounded numeric/entity cards (round-robin across active docs + year-disambiguated!)
    max_cards = max(0, int(max_cards))
    fg_cap = min(max_cards, max(4, max_cards // 2 + 2))
    for ft in _round_robin_facts(fg.facts, valid_ids):
        if len(cards) >= fg_cap:
            break
        key = (ft.doc_id, ft.subject_norm, ft.value_surface.lower())
        if key in seen_back:
            continue
        ch = chunk_by_id.get(ft.chunk_id)
        if ch is None:
            continue
        seen_back.add(key)
        d_rec = engine.documents.get(ft.doc_id)
        d_ver = int(getattr(d_rec, "version", 1) or 1)
        cit_idx = _register_citation(
            citations,
            cit_map,
            doc_id=ft.doc_id,
            doc_name=doc_names.get(ft.doc_id, ft.doc_name),
            doc_version=d_ver,
            chunk_id=ft.chunk_id,
            section=ch.section,
            page_number=_chunk_page(ch),
            snippet=ft.sentence_text,
        )
        s0, s1, sp0, sp1 = _sentence_utf16_bounds(ch.text, ft.sentence_text, ft.value_surface)
        subj_disp = ft.subject
        if ft.year and str(ft.year) not in subj_disp:
            subj_disp = f"{subj_disp} (bản {ft.year})"
        cards.append(
            {
                "card_id": f"fc_{len(cards) + 1}",
                "front": _build_dim_question(subj_disp, ft.dimension, ch.section),
                "back": ft.value_surface,
                "context_quote": ft.sentence_text,
                "tag": _DIM_LABELS_VI.get(ft.dimension, (ft.dimension, ""))[0],
                "source_kind": "fact_graph",
                "doc_id": ft.doc_id,
                "doc_name": doc_names.get(ft.doc_id, ft.doc_name),
                "document_version": d_ver,
                "section": ch.section,
                "chunk_id": ft.chunk_id,
                "sentence_id": ft.sentence_id,
                "utf16_sent_start": s0,
                "utf16_sent_end": s1,
                "utf16_span_start": sp0,
                "utf16_span_end": sp1,
                "cit_index": cit_idx,
            }
        )

    # Source 2: Reuse grounded Head 3 + Head 5 Cloze/Factoid items from quiz_exam.py
    if len(cards) < max_cards:
        try:
            from webapp.studio.quiz_exam import generate_grounded_quiz_or_exam

            qz = generate_grounded_quiz_or_exam(
                engine,
                doc_ids=valid_ids,
                num_questions=max(4, max_cards - len(cards) + 2),
                mode="quiz",
                include_true_false=False,
            )
            for h in ((qz.get("telemetry") or {}).get("provenance") or {}).get("neural") or []:
                if h not in heads_used:
                    heads_used.append(h)
            for qitem in qz.get("questions") or []:
                if len(cards) >= max_cards:
                    break
                if str(qitem.get("type") or "").lower() == "true_false":
                    continue
                qcit = qitem.get("citation") or {}
                ans_txt = str(qitem.get("correct_answer") or qitem.get("correct_text") or "").strip()
                if ans_txt.lower() in ("đúng", "sai", "true", "false"):
                    continue
                stem = str(qitem.get("question") or "").strip()
                did = str(qcit.get("doc_id") or qitem.get("doc_id") or "")
                cid = str(qcit.get("chunk_id") or qitem.get("chunk_id") or "")
                quote = str(qcit.get("evidence") or qitem.get("evidence_sentence") or qitem.get("source_quote") or qitem.get("explanation") or "").strip()
                if not ans_txt or not stem or did not in allowed_set:
                    continue
                if ("cloze", did, ans_txt.lower()) in seen_back or any(ans_txt.lower() == c["back"].lower() and did == c["doc_id"] for c in cards):
                    continue
                seen_back.add(("cloze", did, ans_txt.lower()))
                ch = chunk_by_id.get(cid)
                d_rec = engine.documents.get(did)
                d_ver = int(getattr(d_rec, "version", 1) or 1)
                sec = str(qcit.get("section") or qitem.get("section") or (ch.section if ch else ""))
                cit_idx = _register_citation(
                    citations,
                    cit_map,
                    doc_id=did,
                    doc_name=doc_names.get(did, did),
                    doc_version=d_ver,
                    chunk_id=cid,
                    section=sec,
                    page_number=_chunk_page(ch),
                    snippet=quote or stem,
                )
                s0, s1, sp0, sp1 = _sentence_utf16_bounds(ch.text if ch else "", quote, ans_txt)
                sid = f"{cid}::s0"
                if ch is not None and quote:
                    for si, (stxt, _, _) in enumerate(split_sentences_with_offsets(ch.text)):
                        if quote[:40].lower() in stxt.lower():
                            sid = f"{cid}::s{si}"
                            break
                cards.append(
                    {
                        "card_id": f"fc_{len(cards) + 1}",
                        "front": stem,
                        "back": ans_txt,
                        "context_quote": quote or (ch.text[:220] if ch else ""),
                        "tag": "Khái niệm / Dữ kiện gốc",
                        "source_kind": "head5_cloze",
                        "doc_id": did,
                        "doc_name": doc_names.get(did, did),
                        "document_version": d_ver,
                        "section": sec,
                        "chunk_id": cid,
                        "sentence_id": sid,
                        "utf16_sent_start": s0,
                        "utf16_sent_end": s1,
                        "utf16_span_start": sp0,
                        "utf16_span_end": sp1,
                        "cit_index": cit_idx,
                    }
                )
        except Exception:
            pass

    return {
        "doc_ids": valid_ids,
        "cards": cards,
        "citations": citations,
        "telemetry": {
            "algorithm": "FactGraphIndex (SI FactTuple) + Head 3/5 Grounded Cloze (100% Zero-LLM)",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["FactGraphIndex FactTuples", "UTF-16 Source Offset Verification"],
            },
            "card_count": len(cards),
            "doc_count": len(valid_ids),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }


def build_grounded_slides(
    engine: Any,
    *,
    doc_ids: Optional[Sequence[str]] = None,
    deck_title: str = "",
    max_slides: int = 10,
) -> Dict[str, Any]:
    """
    Constructs a clean 100% grounded presentation slide deck (HTML/CSS + window.print() PDF export)
    strictly scoped to `doc_ids`:
      - Slide 1: Cover / Scope KPIs
      - Slides 2..K: Top SA-CMS / Head 2 sections with verbatim grounded bullets & KPI badges
      - Optional KPI Comparison Slide (when FactGraph finds >=2 entities sharing an SI dimension)
      - Final Slide: Grounded Source Index
    """
    t0 = time.perf_counter()
    valid_ids = _resolve_valid_doc_ids(engine, doc_ids)
    max_slides = int(max_slides)
    if not valid_ids or max_slides <= 0:
        return {
            "doc_ids": valid_ids if valid_ids else [],
            "title": (deck_title or "").strip() or "Bản trình bày",
            "slides": [],
            "citations": [],
            "empty_message": (
                "Chưa có tài liệu nào đang bật để dựng Bản trình bày."
                if not valid_ids
                else "Số slide tối đa là 0."
            ),
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "slide_count": 0},
        }

    allowed_set = set(valid_ids)
    scoped_chunks = [ch for ch in engine.chunks if ch.doc_id in allowed_set]
    doc_names = {did: _short_doc_name(engine, did) for did in valid_ids}
    fg = FactGraphIndex.build_from_chunks(scoped_chunks, doc_names)
    facts_by_chunk: Dict[str, List[Any]] = {}
    for ft in fg.facts:
        facts_by_chunk.setdefault(ft.chunk_id, []).append(ft)

    citations: List[Dict[str, Any]] = []
    cit_map: Dict[Tuple[str, ...], int] = {}

    # Group non-TOC sections preserving document order
    sec_groups: List[Dict[str, Any]] = []
    seen_sec: Dict[Tuple[str, str], int] = {}
    for ch in scoped_chunks:
        sec = str(getattr(ch, "section", "") or "").strip() or "Nội dung chính"
        sec_l = sec.lower()
        if any(bad in sec_l for bad in ("mục lục", "table of contents", "tài liệu tham khảo")):
            continue
        txt = str(getattr(ch, "text", "") or "").strip()
        if len(txt) < 35:
            continue
        k = (ch.doc_id, sec_l)
        if k not in seen_sec:
            seen_sec[k] = len(sec_groups)
            sec_groups.append({"doc_id": ch.doc_id, "doc_name": doc_names[ch.doc_id], "section": sec, "chunks": [ch]})
        else:
            sec_groups[seen_sec[k]]["chunks"].append(ch)

    title_str = (deck_title or "").strip() or (
        doc_names[valid_ids[0]] if len(valid_ids) == 1 else f"Tổng hợp {len(valid_ids)} tài liệu nghiên cứu"
    )
    chunk_by_id = {ch.chunk_id: ch for ch in scoped_chunks}
    first_chunk_by_doc: Dict[str, Any] = {}
    for ch in scoped_chunks:
        first_chunk_by_doc.setdefault(ch.doc_id, ch)
    cover_bullets: List[Dict[str, Any]] = []
    for did in valid_ids[:5]:
        fch = first_chunk_by_doc.get(did)
        if fch is None:
            continue
        d_rec = engine.documents.get(did)
        d_ver = int(getattr(d_rec, "version", 1) or 1)
        c_idx = _register_citation(
            citations,
            cit_map,
            doc_id=did,
            doc_name=doc_names[did],
            doc_version=d_ver,
            chunk_id=fch.chunk_id,
            section=fch.section or "Nội dung chính",
            page_number=_chunk_page(fch),
            snippet=fch.text,
        )
        cover_bullets.append(
            {
                "text": f"Nguồn: {doc_names[did]}",
                "doc_id": did,
                "doc_name": doc_names[did],
                "chunk_id": fch.chunk_id,
                "sentence_id": f"{fch.chunk_id}::s0",
                "cit_index": c_idx,
            }
        )
    cover_kpis: List[Dict[str, Any]] = []
    if fg.facts:
        for ft in fg.facts[:3]:
            fch = chunk_by_id.get(ft.chunk_id) or first_chunk_by_doc.get(ft.doc_id)
            c_idx = _register_citation(
                citations,
                cit_map,
                doc_id=ft.doc_id,
                doc_name=doc_names.get(ft.doc_id, ft.doc_name),
                doc_version=int(getattr(engine.documents.get(ft.doc_id), "version", 1) or 1),
                chunk_id=ft.chunk_id,
                section=(fch.section if fch else "Nội dung chính"),
                page_number=_chunk_page(fch),
                snippet=ft.sentence_text,
            )
            cover_kpis.append(
                {
                    "label": ft.subject[:28],
                    "value": ft.value_surface,
                    "doc_id": ft.doc_id,
                    "chunk_id": ft.chunk_id,
                    "sentence_id": ft.sentence_id,
                    "cit_index": c_idx,
                }
            )
    slides: List[Dict[str, Any]] = [
        {
            "slide_no": 1,
            "kind": "cover",
            "title": title_str,
            "subtitle": f"Trích xuất 100% từ {len(valid_ids)} nguồn nội bộ ({len(sec_groups)} mục, {len(fg.facts)} số liệu) • Zero-LLM",
            "kpis": cover_kpis,
            "bullets": cover_bullets,
        }
    ]

    # Pick balanced content slides across active documents while strictly honoring `max_slides`
    max_slides = max(1, int(max_slides))
    include_refs = max_slides >= 2
    info = build_grounded_infographic(engine, doc_ids=valid_ids, max_kpis=6) if max_slides >= 3 else {}
    has_kpi_slide = bool(info.get("charts")) and max_slides >= 4
    reserved = 1 + (1 if include_refs else 0) + (1 if has_kpi_slide else 0)
    content_budget = max(0, max_slides - reserved)
    # Round-robin pick sections across docs so multi-doc decks represent every active doc
    by_doc_sec: Dict[str, List[Dict[str, Any]]] = {}
    for g in sec_groups:
        by_doc_sec.setdefault(g["doc_id"], []).append(g)
    picked_groups: List[Dict[str, Any]] = []
    max_len_g = max((len(v) for v in by_doc_sec.values()), default=0)
    for r in range(max_len_g):
        for did in valid_ids:
            gl = by_doc_sec.get(did) or []
            if r < len(gl) and len(picked_groups) < content_budget:
                picked_groups.append(gl[r])

    for g in picked_groups:
        ch0 = g["chunks"][0]
        d_rec = engine.documents.get(g["doc_id"])
        d_ver = int(getattr(d_rec, "version", 1) or 1)
        bullets: List[Dict[str, Any]] = []
        slide_kpis: List[Dict[str, str]] = []
        seen_b: set = set()
        for ch in g["chunks"][:2]:
            cit_idx = _register_citation(
                citations,
                cit_map,
                doc_id=ch.doc_id,
                doc_name=g["doc_name"],
                doc_version=d_ver,
                chunk_id=ch.chunk_id,
                section=g["section"],
                page_number=_chunk_page(ch),
                snippet=ch.text,
            )
            for si, (sent, _, _) in enumerate(split_sentences_with_offsets(ch.text)):
                st = sent.strip()
                if len(st) < 20 or st.startswith("#") or st.lower() in seen_b:
                    continue
                seen_b.add(st.lower())
                s0, s1, _, _ = _sentence_utf16_bounds(ch.text, st)
                bullets.append(
                    {
                        "text": st[:240],
                        "doc_id": ch.doc_id,
                        "doc_name": g["doc_name"],
                        "chunk_id": ch.chunk_id,
                        "sentence_id": f"{ch.chunk_id}::s{si}",
                        "utf16_sent_start": s0,
                        "utf16_sent_end": s1,
                        "cit_index": cit_idx,
                    }
                )
                if len(bullets) >= 4:
                    break
            for ft in (facts_by_chunk.get(ch.chunk_id) or [])[:3]:
                if len(slide_kpis) < 3:
                    slide_kpis.append(
                        {
                            "label": ft.subject[:28],
                            "value": ft.value_surface,
                            "doc_id": ft.doc_id,
                            "chunk_id": ft.chunk_id,
                            "sentence_id": ft.sentence_id,
                            "cit_index": cit_idx,
                        }
                    )
            if len(bullets) >= 4:
                break
        if bullets:
            # Disambiguate duplicate section titles across multi-doc decks (e.g. 2024 vs 2026)
            dup_title = sum(1 for pg in picked_groups if pg["section"].lower() == g["section"].lower()) > 1
            s_title = g["section"]
            if dup_title:
                m_yr = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", g["doc_name"])
                tag_s = m_yr.group(1) if m_yr else g["doc_name"].rsplit(".", 1)[0][-22:]
                s_title = f"{g['section']} ({tag_s})"
            slides.append(
                {
                    "slide_no": len(slides) + 1,
                    "kind": "content",
                    "title": s_title,
                    "subtitle": g["doc_name"],
                    "kpis": slide_kpis,
                    "bullets": bullets,
                }
            )

    # Optional quantitative KPI comparison slide when >=2 compatible FactTuples exist (re-registered in deck citations!)
    if info.get("charts") and len(slides) + (1 if include_refs else 0) < max_slides:
        top_ch = info["charts"][0]
        cmp_kpis: List[Dict[str, Any]] = []
        cmp_bullets: List[Dict[str, Any]] = []
        for b in top_ch["bars"][:5]:
            b_ch = chunk_by_id.get(b["chunk_id"])
            b_cit_idx = _register_citation(
                citations,
                cit_map,
                doc_id=b["doc_id"],
                doc_name=b["doc_name"],
                doc_version=int(b.get("document_version") or 1),
                chunk_id=b["chunk_id"],
                section=b["section"],
                page_number=_chunk_page(b_ch),
                snippet=b["sentence_text"],
            )
            if len(cmp_kpis) < 4:
                cmp_kpis.append(
                    {
                        "label": b["subject"][:28],
                        "value": b["value_surface"],
                        "doc_id": b["doc_id"],
                        "chunk_id": b["chunk_id"],
                        "sentence_id": b["sentence_id"],
                        "cit_index": b_cit_idx,
                    }
                )
            cmp_bullets.append(
                {
                    "text": f"{b['subject']}: {b['value_surface']} ({b['doc_name']})",
                    "doc_id": b["doc_id"],
                    "doc_name": b["doc_name"],
                    "chunk_id": b["chunk_id"],
                    "sentence_id": b["sentence_id"],
                    "cit_index": b_cit_idx,
                }
            )
        slides.append(
            {
                "slide_no": len(slides) + 1,
                "kind": "kpi_compare",
                "title": f"Đối chiếu định lượng: {top_ch['dimension_label']}",
                "subtitle": f"Quy đổi chuẩn SI ({top_ch['base_unit']}) • 100% FactGraph xác thực",
                "kpis": cmp_kpis,
                "bullets": cmp_bullets,
            }
        )

    # Final References slide (only when within `max_slides` budget)
    if include_refs and len(slides) < max_slides:
        slides.append(
            {
                "slide_no": len(slides) + 1,
                "kind": "references",
                "title": "Nguồn trích dẫn xác thực",
                "subtitle": "Bấm vào từng nguồn trong giao diện để mở đúng đoạn gốc bôi vàng",
                "kpis": [],
                "bullets": [
                    {
                        "text": f"[{c['index']}] {c['doc_name']} — {c['section']}",
                        "doc_id": c["doc_id"],
                        "doc_name": c["doc_name"],
                        "chunk_id": c["chunk_id"],
                        "sentence_id": f"{c['chunk_id']}::s0",
                        "cit_index": c["index"],
                    }
                    for c in citations[:8]
                ],
            }
        )

    return {
        "doc_ids": valid_ids,
        "title": title_str,
        "slides": slides,
        "citations": citations,
        "telemetry": {
            "algorithm": "SA-CMS Hierarchy + Head 2 Sections + FactGraph SI KPIs (HTML/CSS Print PDF)",
            "provenance": {
                "neural": [],
                "deterministic": ["SA-CMS Section Hierarchy", "FactGraphIndex SI KPIs", "Verbatim Sentence Extraction"],
            },
            "slide_count": len(slides),
            "doc_count": len(valid_ids),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }


def build_grounded_infographic(
    engine: Any,
    *,
    doc_ids: Optional[Sequence[str]] = None,
    max_kpis: int = 8,
    max_charts: int = 4,
) -> Dict[str, Any]:
    """
    Generates a strict KPI Card Strip + Inline SVG Comparison Charts from `FactGraphIndex`.
    Rule (Codex P2): NEVER plot incompatible dimensions together; hide charts cleanly if
    fewer than 2 distinct compatible values exist in every dimension.
    """
    t0 = time.perf_counter()
    valid_ids = _resolve_valid_doc_ids(engine, doc_ids)
    if not valid_ids:
        return {
            "doc_ids": [],
            "kpi_cards": [],
            "charts": [],
            "citations": [],
            "empty_message": "Chưa có tài liệu nào đang bật để tổng hợp KPI & biểu đồ số liệu.",
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "kpi_count": 0, "chart_count": 0},
        }

    allowed_set = set(valid_ids)
    scoped_chunks = [ch for ch in engine.chunks if ch.doc_id in allowed_set]
    chunk_by_id = {ch.chunk_id: ch for ch in scoped_chunks}
    doc_names = {did: _short_doc_name(engine, did) for did in valid_ids}
    fg = FactGraphIndex.build_from_chunks(scoped_chunks, doc_names)

    citations: List[Dict[str, Any]] = []
    cit_map: Dict[Tuple[str, ...], int] = {}
    kpi_cards: List[Dict[str, Any]] = []
    seen_kpi: set = set()

    # Detect duplicate document stems (e.g. Solar_2024 vs Solar_2026) & cross-doc shared subjects for year disambiguation
    doc_year_map: Dict[str, str] = {}
    doc_stems: Dict[str, str] = {}
    stem_counts: Dict[str, int] = {}
    for did in valid_ids:
        dn = doc_names.get(did, did)
        m_y = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", dn)
        if m_y:
            doc_year_map[did] = m_y.group(1)
        st = re.sub(r"\.(?:pdf|docx|doc|md|txt|csv|json|html|htm|rtf)$", "", dn, flags=re.IGNORECASE)
        st = re.sub(r"(?<!\d)(?:19|20)\d{2}(?!\d)", "", st)
        st = re.sub(r"[\s_\-]+", " ", st).strip().lower()
        doc_stems[did] = st
        if st:
            stem_counts[st] = stem_counts.get(st, 0) + 1
    subj_docs: Dict[str, set] = {}
    for ft in fg.facts:
        subj_docs.setdefault(ft.subject_norm, set()).add(ft.doc_id)

    for ft in _round_robin_facts(fg.facts, valid_ids):
        if len(kpi_cards) >= max_kpis:
            break
        k = (ft.doc_id, ft.subject_norm, ft.value_surface.lower())
        if k in seen_kpi:
            continue
        ch = chunk_by_id.get(ft.chunk_id)
        if ch is None:
            continue
        seen_kpi.add(k)
        d_rec = engine.documents.get(ft.doc_id)
        d_ver = int(getattr(d_rec, "version", 1) or 1)
        cit_idx = _register_citation(
            citations,
            cit_map,
            doc_id=ft.doc_id,
            doc_name=doc_names.get(ft.doc_id, ft.doc_name),
            doc_version=d_ver,
            chunk_id=ft.chunk_id,
            section=ch.section,
            page_number=_chunk_page(ch),
            snippet=ft.sentence_text,
        )
        s0, s1, sp0, sp1 = _sentence_utf16_bounds(ch.text, ft.sentence_text, ft.value_surface)
        dim_lbl, base_unit = _DIM_LABELS_VI.get(ft.dimension, (ft.dimension, ft.unit_norm))
        yr_tag = str(ft.year) if ft.year else doc_year_map.get(ft.doc_id, "")
        dup_stem = bool(doc_stems.get(ft.doc_id) and stem_counts.get(doc_stems[ft.doc_id], 0) > 1)
        dup_subj = len(subj_docs.get(ft.subject_norm, set())) > 1
        subj_lbl = ft.subject
        doc_lbl = doc_names.get(ft.doc_id, ft.doc_name)
        if yr_tag and (dup_stem or dup_subj):
            if yr_tag not in subj_lbl:
                subj_lbl = f"{subj_lbl} ({yr_tag})"
            if yr_tag not in doc_lbl:
                doc_lbl = f"{doc_lbl} ({yr_tag})"
        kpi_cards.append(
            {
                "subject": subj_lbl,
                "label": subj_lbl,
                "value_surface": ft.value_surface,
                "base_value": round(_to_base_value(ft.value_num, ft.unit_norm), 6),
                "dimension": ft.dimension,
                "dimension_label": dim_lbl,
                "base_unit": base_unit,
                "doc_id": ft.doc_id,
                "doc_name": doc_lbl,
                "doc_label": doc_lbl,
                "document_version": d_ver,
                "section": ch.section,
                "chunk_id": ft.chunk_id,
                "sentence_id": ft.sentence_id,
                "sentence_text": ft.sentence_text,
                "utf16_sent_start": s0,
                "utf16_sent_end": s1,
                "utf16_span_start": sp0,
                "utf16_span_end": sp1,
                "cit_index": cit_idx,
            }
        )

    # Group strictly by compatible SI dimension; require >=2 distinct positive values to draw a chart
    charts: List[Dict[str, Any]] = []
    for dim, fts in fg.by_dim.items():
        if len(charts) >= max_charts:
            break
        if dim not in _DIM_LABELS_VI:
            continue
        dim_lbl, base_unit = _DIM_LABELS_VI[dim]
        bars_raw: List[Dict[str, Any]] = []
        seen_subj_val: set = set()
        for ft in fts:
            ch = chunk_by_id.get(ft.chunk_id)
            if ch is None:
                continue
            bval = _to_base_value(ft.value_num, ft.unit_norm)
            if bval <= 0:
                continue
            sv_key = (ft.subject_norm, round(bval, 6))
            if sv_key in seen_subj_val:
                continue
            seen_subj_val.add(sv_key)
            d_rec = engine.documents.get(ft.doc_id)
            d_ver = int(getattr(d_rec, "version", 1) or 1)
            cit_idx = _register_citation(
                citations,
                cit_map,
                doc_id=ft.doc_id,
                doc_name=doc_names.get(ft.doc_id, ft.doc_name),
                doc_version=d_ver,
                chunk_id=ft.chunk_id,
                section=ch.section,
                page_number=_chunk_page(ch),
                snippet=ft.sentence_text,
            )
            s0, s1, sp0, sp1 = _sentence_utf16_bounds(ch.text, ft.sentence_text, ft.value_surface)
            label_s = ft.subject
            if ft.year and str(ft.year) not in label_s:
                label_s = f"{label_s} ({ft.year})"
            bars_raw.append(
                {
                    "subject": label_s,
                    "value_surface": ft.value_surface,
                    "base_value": round(bval, 6),
                    "doc_id": ft.doc_id,
                    "doc_name": doc_names.get(ft.doc_id, ft.doc_name),
                    "document_version": d_ver,
                    "section": ch.section,
                    "chunk_id": ft.chunk_id,
                    "sentence_id": ft.sentence_id,
                    "sentence_text": ft.sentence_text,
                    "utf16_sent_start": s0,
                    "utf16_sent_end": s1,
                    "utf16_span_start": sp0,
                    "utf16_span_end": sp1,
                    "cit_index": cit_idx,
                }
            )
        if len(bars_raw) < 2:
            continue
        bars_raw.sort(key=lambda x: x["base_value"], reverse=True)
        bars_top = bars_raw[:6]
        max_b = max(b["base_value"] for b in bars_top) or 1.0
        for b in bars_top:
            b["pct_width"] = round(max(6.0, (b["base_value"] / max_b) * 100.0), 1)
        charts.append(
            {
                "dimension": dim,
                "dimension_label": dim_lbl,
                "base_unit": base_unit,
                "bars": bars_top,
            }
        )

    return {
        "doc_ids": valid_ids,
        "kpi_cards": kpi_cards,
        "charts": charts,
        "citations": citations,
        "telemetry": {
            "algorithm": "FactGraphIndex Canonical SI Normalization + Inline SVG Chart Builder (Zero-LLM)",
            "provenance": {
                "neural": [],
                "deterministic": ["FactGraphIndex SI Conversion", "Strict Same-Dimension Chart Guard"],
            },
            "kpi_count": len(kpi_cards),
            "chart_count": len(charts),
            "doc_count": len(valid_ids),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
