"""
True Iterative 2-Hop / Bridge-Entity Retrieval Controller (Struct-HOPE AI v8.0).

Pipeline (`Decompose -> Hop 1 -> Bridge Extract -> Hop 2 Targeted Fetch -> Variable Binding`):
  1. Resolves superlative anchors (`highest-accuracy runtime -> Zephyr-Q`) from `FactGraphIndex`.
  2. Extracts novel bridge entities from Hop-1 sentences (e.g. `Cầu tàu số 7 -> Mariner-C7`,
     `RV Horizon -> Abyssal-6000`, `Chợ Rẫy -> Beta-2`) up to 2 iterations (3-hop chains!).
  3. Fetches missing Hop-2 / Hop-3 chunks strictly within `allowed_doc_ids` (0% cross-scope leakage)
     and propagates `resolved_bridges` to `evidence_fusion.py` & `lead_answer.py` so sibling
     distractors (`Alpha-1` vs `Beta-2`) cannot steal the bound entity slot.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from webapp.reasoning.evidence_fusion import content_tokens, fold_vi, split_sentences_with_offsets
from webapp.reasoning.fact_graph import FactGraphIndex, extract_named_entities


def _chunk_to_citation_dict(ch: Any, doc_names: Dict[str, str], index: int, score: float, reason: str) -> Dict[str, Any]:
    doc_id = str(getattr(ch, "doc_id", "") or "")
    d_name = str(doc_names.get(doc_id) or getattr(ch, "doc_name", "") or doc_id).split(" (")[0]
    return {
        "index": index,
        "doc_id": doc_id,
        "doc_name": d_name,
        "document_version": int(getattr(ch, "document_version", 1) or 1),
        "chunk_id": str(getattr(ch, "chunk_id", "") or ""),
        "section": str(getattr(ch, "section", "") or ""),
        "section_id": str(getattr(ch, "section_uid", "") or getattr(ch, "section_id", "") or ""),
        "parent_section_id": getattr(ch, "parent_section_id", None),
        "section_path": str(getattr(ch, "section_path", "") or ""),
        "page_number": int(getattr(ch, "page_start", None) or getattr(ch, "page_number", None) or 1),
        "start_position": int(getattr(ch, "start_position", 0) or 0),
        "end_position": int(getattr(ch, "end_position", 0) or 0),
        "embedding_id": str(getattr(ch, "embedding_id", "") or getattr(ch, "chunk_id", "")),
        "text": str(getattr(ch, "text", "") or ""),
        "evidence_label": "supporting",
        "evidence_score": round(score, 4),
        "evidence_reason": reason,
        "source_type": "local",
    }


def run_iterative_multihop_recovery(
    query: str,
    citations: Sequence[Dict[str, Any]],
    allowed_chunks: Sequence[Any],
    doc_names: Dict[str, str],
    *,
    fact_graph: Optional[FactGraphIndex] = None,
    max_rounds: int = 2,
    max_extra_chunks: int = 3,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """
    Performs bounded iterative 2-hop / 3-hop bridge recovery strictly inside `allowed_chunks`.
    Returns `(updated_citations, resolved_bridges, telemetry)`.
    """
    if os.environ.get("USE_V8_ITERATIVE_2HOP", "1").strip().lower() in ("0", "false", "no", "off"):
        return list(citations), [], {"enabled": False, "hops_executed": 0, "bridges": []}

    cits = [dict(c) for c in (citations or [])]
    if not allowed_chunks:
        return cits, [], {"enabled": True, "hops_executed": 0, "bridges": []}

    # Never inject distracting bridge chunks on single-hop binary verification queries!
    from webapp.reasoning.evidence_fusion import plan_query
    q_plan = plan_query(query)
    if q_plan.answer_type == "binary" and len(q_plan.entities) < 2:
        return cits, [], {"enabled": True, "hops_executed": 0, "bridges": [], "skipped": "single_hop_binary"}

    graph = fact_graph or FactGraphIndex.build_from_chunks(allowed_chunks, doc_names=doc_names)
    q_toks = content_tokens(query)
    existing_cids: Set[str] = {str(c.get("chunk_id") or "") for c in cits if c.get("chunk_id")}

    # If the top-2 citations already cover almost all query tokens and there is no superlative anchor, skip expansion
    top_cov_toks: Set[str] = set()
    for c in cits[:2]:
        top_cov_toks.update(content_tokens(f"{c.get('doc_name', '')} {c.get('section', '')} {c.get('text', '')}"))
    uncovered_init = q_toks - top_cov_toks
    sup_preview = graph.resolve_superlative_entity(query)
    if sup_preview is None and len(q_toks) >= 3 and len(uncovered_init) <= 1 and len(q_plan.entities) < 2:
        return cits, [], {"enabled": True, "hops_executed": 0, "bridges": [], "skipped": "already_covered"}
    resolved_bridges: List[str] = []
    seen_bridge_norm: Set[str] = set()
    extra_added = 0
    hops_executed = 0

    def _add_bridge(b: str) -> None:
        bf = fold_vi(b)
        if bf and bf not in seen_bridge_norm and len(bf) >= 3:
            seen_bridge_norm.add(bf)
            resolved_bridges.append(b)

    # 1. Superlative anchor resolution (e.g. "highest-accuracy runtime -> Zephyr-Q")
    sup = graph.resolve_superlative_entity(query)
    if sup is not None:
        sup_ent, sup_ft = sup
        _add_bridge(sup_ent)
        # Ensure the superlative winner's chunk is in citations
        if sup_ft.chunk_id and sup_ft.chunk_id not in existing_cids and extra_added < max_extra_chunks:
            for ch in allowed_chunks:
                if getattr(ch, "chunk_id", "") == sup_ft.chunk_id:
                    cits.append(
                        _chunk_to_citation_dict(
                            ch, doc_names, len(cits) + 1, 0.72, f"[v8 Superlative Anchor: {sup_ent}]"
                        )
                    )
                    existing_cids.add(sup_ft.chunk_id)
                    extra_added += 1
                    hops_executed += 1
                    break

    # 2. Seed Hop-1 anchor sentences from current top citations (or best matching chunk if citations empty/weak)
    hop_sentences: List[str] = []
    for c in cits[:3]:
        txt = str(c.get("text") or "")
        for s_txt, _, _ in split_sentences_with_offsets(txt):
            st = content_tokens(s_txt)
            if st and len(q_toks & st) >= 2:
                hop_sentences.append(s_txt)
    if not hop_sentences and cits:
        hop_sentences.append(str(cits[0].get("text") or "")[:400])

    # Extract Hop-1 bridges & run bounded iterative Hop-2 / Hop-3 fetch
    covered_toks: Set[str] = set()
    for c in cits[:3]:
        covered_toks.update(content_tokens(f"{c.get('doc_name', '')} {c.get('section', '')} {c.get('text', '')}"))

    frontier_texts = list(hop_sentences)
    for rnd in range(max_rounds):
        new_bridges = graph.extract_bridge_entities(frontier_texts, query)
        for b in new_bridges:
            _add_bridge(b)

        # Also check graph EntityEdges for query entities directly (catches Hop-1 even if top-1 chunk missed)
        if rnd == 0:
            for q_ent in extract_named_entities(query):
                qf = fold_vi(q_ent)
                for ed in (graph.edges_by_entity.get(qf) or [])[:4]:
                    _add_bridge(ed.dst_surface)

        if not resolved_bridges:
            break

        uncovered_q = q_toks - covered_toks
        # Score unseen chunks (AND already-present chunks to propagate bridge chains cleanly!)
        best_next_ch = None
        best_next_sc = 0.0
        best_next_bridge = ""
        best_next_sent = ""

        for ch in allowed_chunks:
            cid = str(getattr(ch, "chunk_id", "") or "")
            if getattr(ch, "is_boilerplate", False):
                continue
            ch_txt = str(getattr(ch, "text", "") or "")
            ch_fold = fold_vi(f"{getattr(ch, 'section', '')} {ch_txt}")
            ch_toks = content_tokens(ch_fold)

            for b in resolved_bridges[:4]:
                bf = fold_vi(b)
                if not bf:
                    continue
                if bf not in ch_fold:
                    continue
                # Find the specific sentence inside `ch` containing bridge `b`
                for s_txt, _, _ in split_sentences_with_offsets(ch_txt):
                    sf = fold_vi(s_txt)
                    if bf not in sf:
                        continue
                    s_toks = content_tokens(sf)
                    uncov_hits = len(uncovered_q & s_toks)
                    q_hits = len(q_toks & s_toks)
                    # Novelty: prefer chunks not already in citations OR sentences with uncovered query attributes
                    is_new_chunk = cid not in existing_cids
                    # Check if this sentence introduces a new bridge (for 3-hop chains like Vessel -> ROV -> Sonar)
                    sub_bridges = graph.extract_bridge_entities([s_txt], query)
                    has_new_bridge = any(fold_vi(sb) not in seen_bridge_norm for sb in sub_bridges)
                    sc = (
                        (1.2 if is_new_chunk else 0.35)
                        + 0.45 * uncov_hits
                        + 0.20 * q_hits
                        + (0.30 if has_new_bridge else 0.0)
                    )
                    if sc > best_next_sc and (is_new_chunk or has_new_bridge):
                        best_next_sc = sc
                        best_next_ch = ch
                        best_next_bridge = b
                        best_next_sent = s_txt

        if best_next_ch is None or best_next_sc < 0.60:
            break

        cid_win = str(getattr(best_next_ch, "chunk_id", "") or "")
        if cid_win not in existing_cids and extra_added < max_extra_chunks:
            cits.append(
                _chunk_to_citation_dict(
                    best_next_ch,
                    doc_names,
                    len(cits) + 1,
                    min(0.85, 0.50 + 0.10 * best_next_sc),
                    f"[v8 Hop-{rnd + 2} Bridge: {best_next_bridge}]",
                )
            )
            existing_cids.add(cid_win)
            extra_added += 1
            hops_executed += 1
            covered_toks.update(content_tokens(getattr(best_next_ch, "text", "")))

        frontier_texts = [best_next_sent] if best_next_sent else []
        if not frontier_texts:
            break

    # Re-index citations cleanly 1..N
    for i, c in enumerate(cits, start=1):
        c["index"] = i

    return cits, resolved_bridges[:4], {
        "enabled": True,
        "hops_executed": hops_executed,
        "extra_chunks_added": extra_added,
        "bridges": resolved_bridges[:4],
    }
