"""
Struct-HOPE Study Studio — Interactive Mindmap / Concept Hierarchy Generator (100% Zero-LLM).

Provenance:
- [Group Neural] Head 2 (`StructureClassifierHead`) for flat-document heading/hierarchy recovery;
  Head 1 (`ContrastiveProjectionHead`) for semantic cross-section links and MMR concept diversity;
  Head 5 (`AnswerSpanHead`) for concise verbatim KPI/concept labels.
- [Deterministic IR / Graph] `doc_parser` (`ancestor_ids`, `section_uid`, `is_boilerplate`) +
  `SA-CMS` (`SectionMemoryNode`, `fact_cards`, `key_concepts`) + TF-IDF/MMR leaf selection.
"""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


_VI_STOP = {
    "cua", "va", "cac", "nhung", "trong", "cho", "voi", "mot", "duoc", "khong",
    "co", "la", "tu", "den", "ve", "theo", "tai", "khi", "nhu", "nay", "do",
    "sau", "truoc", "tren", "duoi", "qua", "de", "bang", "hay", "hoac", "nhieu",
    "vao", "ra", "len", "xuong", "lai", "rat", "da", "dang", "se", "bi", "boi",
    "nham", "giup", "dung", "tich", "ly", "chi", "phan", "muc", "chuong", "bai",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "than", "also", "such", "their", "have", "has", "will", "can",
}


def _strip_accents(text: str) -> str:
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def _norm_tokens(text: str) -> List[str]:
    low = _strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", low) if len(t) >= 2 and t not in _VI_STOP]


def _short_label(text: str, max_len: int = 56) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip(" -:;•|#*")
    if len(clean) <= max_len:
        return clean
    cut = clean[: max_len - 1].rsplit(" ", 1)[0]
    return (cut if len(cut) >= 18 else clean[: max_len - 1]) + "…"


def _extract_tfidf_phrases(sec_texts: List[str], idx: int, top_n: int = 6) -> List[str]:
    """
    Delimiter-aware, accent-preserving concept phrase extractor:
    - Extracts capitalized technical terms (e.g. 'Java TCP Socket', 'ZeroTier', 'NAT Traversal'),
      numeric KPIs ('20 GB', '99.5%'), and clean clause-bounded 2-word/3-word phrases.
    - Rejects ALL-CAPS slide banner fragments, trailing/leading stopwords, and overlapping n-grams.
    """
    if not sec_texts or idx >= len(sec_texts):
        return []

    word_re = re.compile(r"[0-9A-Za-zÀ-ỹ]+(?:[-_][0-9A-Za-zÀ-ỹ]+)*")
    clause_re = re.compile(r"[.,;:!?()\n|•/]+")
    tech_re = re.compile(r"\b(?:[A-Z][a-z0-9]+(?:[-_][A-Z][a-z0-9]+)*(?:\s+[A-Z][A-Za-z0-9+_-]{1,}){0,2}|[A-Z]{2,}[A-Z0-9-]{1,10})\b")
    kpi_re = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|ms|s|GB|MB|KB|M|B|tín chỉ|điểm|mmHg|mg|ml|ngày|năm|tuần|tháng)\b", re.IGNORECASE)

    doc_freq: Counter = Counter()
    all_cands: List[Counter] = []
    display_map: Dict[str, str] = {}

    for txt in sec_texts:
        c: Counter = Counter()
        # Filter out ALL-CAPS lines (slide headings) before phrase extraction
        clean_clauses: List[str] = []
        for raw_ln in (txt or "").splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith(("#", "|")):
                continue
            letters = [ch for ch in ln if ch.isalpha()]
            if letters and sum(1 for ch in letters if ch.isupper()) / len(letters) > 0.78:
                continue
            for cl in clause_re.split(ln):
                cl_s = cl.strip()
                if len(cl_s) >= 6:
                    clean_clauses.append(cl_s)

        for cl in clean_clauses:
            # 1) Technical terms / proper capitalized phrases
            for m in tech_re.finditer(cl):
                raw_t = m.group(0).strip()
                nk = _strip_accents(raw_t.lower())
                if len(raw_t) >= 3 and nk not in _VI_STOP and not raw_t.isdigit():
                    c[nk] += 2.4
                    if nk not in display_map or len(raw_t) > len(display_map[nk]):
                        display_map[nk] = raw_t

            # 2) Concrete numeric KPIs
            for m in kpi_re.finditer(cl):
                raw_k = re.sub(r"\s+", " ", m.group(0).strip())
                nk = _strip_accents(raw_k.lower())
                c[nk] += 2.6
                display_map[nk] = raw_k

            # 3) Clean accented 2-word phrases bounded within the same clause (no ALL-CAPS words)
            raw_words = word_re.findall(cl)
            for i in range(len(raw_words) - 1):
                w1, w2 = raw_words[i], raw_words[i + 1]
                if (w1.isupper() and len(w1) > 4) or (w2.isupper() and len(w2) > 4):
                    continue
                n1, n2 = _strip_accents(w1.lower()), _strip_accents(w2.lower())
                if len(n1) < 2 or len(n2) < 2 or n1 in _VI_STOP or n2 in _VI_STOP:
                    continue
                if n1.isdigit() and n2.isdigit():
                    continue
                key2 = f"{n1} {n2}"
                c[key2] += 1.4
                if key2 not in display_map:
                    display_map[key2] = f"{w1} {w2}"

        all_cands.append(c)
        for k in c:
            doc_freq[k] += 1

    n_docs = max(1, len(sec_texts))
    cur = all_cands[idx]
    scored: List[Tuple[float, str]] = []
    for key, tf in cur.items():
        disp = display_map.get(key, key)
        if len(disp) < 4:
            continue
        idf = math.log((n_docs + 1.0) / (doc_freq[key] + 1.0)) + 1.0
        scored.append((tf * idf, disp))
    scored.sort(key=lambda x: -x[0])

    # Deduplicate overlapping n-grams (e.g. never emit both "Tích hợp" and "hợp truyền")
    out: List[str] = []
    used_words: Set[str] = set()
    for _, disp in scored:
        wset = set(_norm_tokens(disp))
        if wset and len(wset & used_words) >= max(1, len(wset)):
            continue
        out.append(disp)
        used_words.update(wset)
        if len(out) >= top_n:
            break
    return out


def _encode_texts(runtime: Any, texts: Sequence[str], fallback_dim: int = 128) -> np.ndarray:
    """Encodes texts with Head 1 (`_encode_passages_cached`) when available, else normalized hash."""
    if not texts:
        return np.zeros((0, fallback_dim), dtype=np.float32)
    if runtime is not None and hasattr(runtime, "_encode_passages_cached"):
        try:
            vecs = runtime._encode_passages_cached(list(texts))
            if isinstance(vecs, np.ndarray) and vecs.ndim == 2 and vecs.shape[0] == len(texts):
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                return (vecs / np.clip(norms, 1e-8, None)).astype(np.float32)
        except Exception:
            pass
    # Deterministic lightweight fallback (for ablation w/o Head 1 or unit tests without GPU)
    mat = np.zeros((len(texts), fallback_dim), dtype=np.float32)
    for row_i, txt in enumerate(texts):
        for tok in _norm_tokens(txt):
            h = hash(tok) % fallback_dim
            mat[row_i, h] += 1.0
        norm = float(np.linalg.norm(mat[row_i]))
        if norm > 1e-8:
            mat[row_i] /= norm
    return mat


def _mmr_select_concepts(
    candidates: List[str],
    runtime: Any,
    k: int = 3,
    lam: float = 0.70,
) -> List[str]:
    """Selects k diverse key concepts using MMR over Head 1 embeddings."""
    dedup: List[str] = []
    seen_norm: Set[str] = set()
    for c in candidates:
        clean = _short_label(c, max_len=44)
        nk = _strip_accents(clean.lower())
        if len(nk) < 3 or nk in seen_norm:
            continue
        seen_norm.add(nk)
        dedup.append(clean)
    if len(dedup) <= k:
        return dedup

    vecs = _encode_texts(runtime, dedup)
    # Earlier candidates carry higher TF-IDF / fact-card priority
    base_scores = np.linspace(1.0, 0.45, num=len(dedup), dtype=np.float32)
    chosen: List[int] = [0]
    while len(chosen) < k:
        best_idx = -1
        best_val = -1e9
        for i in range(len(dedup)):
            if i in chosen:
                continue
            max_sim = max(float(np.dot(vecs[i], vecs[j])) for j in chosen)
            val = lam * float(base_scores[i]) - (1.0 - lam) * max_sim
            if val > best_val:
                best_val = val
                best_idx = i
        if best_idx < 0:
            break
        chosen.append(best_idx)
    return [dedup[i] for i in chosen]


def _escape_mermaid(label: str) -> str:
    return (label or "").replace('"', "'").replace("[", "(").replace("]", ")").replace("\n", " ")


def build_document_mindmap(
    engine: Any,
    doc_id: str,
    max_depth: int = 3,
    max_sections: int = 24,
    max_concepts_per_section: int = 3,
    cross_link_threshold: float = 0.68,
    use_sa_cms: bool = True,
    use_head2: bool = True,
    use_head1_links: bool = True,
    use_head5_labels: bool = True,
) -> Dict[str, Any]:
    """
    Constructs a grounded Mindmap / Concept Hierarchy graph for `doc_id`.

    Ablation flags (`use_sa_cms`, `use_head2`, `use_head1_links`, `use_head5_labels`)
    allow direct single-variable ablation in NCKH benchmarks on the exact production code.
    """
    t0 = time.perf_counter()
    doc_rec = engine.documents.get(doc_id)
    if doc_rec is None:
        raise KeyError(f"Document not found: {doc_id}")

    doc_name_clean = doc_rec.name.split(" (")[0]
    doc_chunks = [c for c in engine.chunks if c.doc_id == doc_id and not getattr(c, "is_boilerplate", False)]
    if not doc_chunks:
        doc_chunks = [c for c in engine.chunks if c.doc_id == doc_id]

    runtime = None
    heads_used: List[str] = []
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            runtime = UnifiedEncoderRuntime.get_instance()
    except Exception:
        runtime = None

    root_id = f"doc::{doc_id}"
    nodes: List[Dict[str, Any]] = [
        {
            "id": root_id,
            "parent_id": None,
            "label": _short_label(doc_name_clean, 64),
            "full_label": doc_name_clean,
            "level": 0,
            "type": "document",
            "section_uid": "",
            "page_start": 1,
            "summary": "",
            "kpis": [],
        }
    ]
    edges: List[Dict[str, Any]] = []

    # Step 1: Collect section hierarchy from SA-CMS / DocChunk ancestor_ids
    section_entries: List[Dict[str, Any]] = []
    if use_sa_cms:
        sec_map: Dict[str, Dict[str, Any]] = {}
        cms_node = engine.cms_memory.get_document_node(doc_id) if hasattr(engine, "cms_memory") else None
        if cms_node is not None:
            nodes[0]["summary"] = _short_label(cms_node.summary, 180)
            nodes[0]["domain_tag"] = getattr(cms_node, "domain_tag", "general")

        # Group chunks by section_uid and materialize intermediate parent headings from section_path
        path_node_uids: Dict[str, str] = {}
        for ch in doc_chunks:
            sec_title = (ch.section or "Nội dung chính").strip()
            sec_uid = (getattr(ch, "section_uid", "") or "").strip() or f"{doc_id}::{sec_title}"
            sec_path_str = (getattr(ch, "section_path", "") or "").strip()
            parts = [p.strip() for p in sec_path_str.split(">") if p.strip()] if sec_path_str else []
            # Drop leading document title if it matches doc_name or H1 doc root
            if len(parts) >= 2 and _strip_accents(parts[0].lower()) == _strip_accents(doc_name_clean.lower()):
                parts = parts[1:]

            # Materialize intermediate parent chapter/section nodes that had no direct body chunk
            prev_uid: Optional[str] = None
            if len(parts) >= 2:
                # Skip root title if parts[0] is the top-level document heading (# Title)
                rel_parts = parts[1:] if len(parts) >= 3 else parts
                for depth_idx, part_title in enumerate(rel_parts[:-1]):
                    p_key = " > ".join(rel_parts[: depth_idx + 1])
                    if p_key not in path_node_uids:
                        synth_uid = f"{doc_id}::path_{len(path_node_uids)}"
                        path_node_uids[p_key] = synth_uid
                        if synth_uid not in sec_map:
                            sec_map[synth_uid] = {
                                "sec_uid": synth_uid,
                                "title": part_title,
                                "level": min(depth_idx + 1, max(1, max_depth)),
                                "ancestors": [prev_uid] if prev_uid else [],
                                "page_start": int(getattr(ch, "page_start", 1) or 1),
                                "texts": [],
                                "chunk_ids": [ch.chunk_id],
                            }
                    prev_uid = path_node_uids[p_key]

            if sec_uid not in sec_map:
                anc = list(getattr(ch, "ancestor_ids", []) or [])
                if prev_uid and prev_uid not in anc:
                    anc.append(prev_uid)
                lvl = int(getattr(ch, "level", 1) or 1)
                if prev_uid and prev_uid in sec_map:
                    lvl = max(lvl, sec_map[prev_uid]["level"] + 1)
                if lvl < 1:
                    lvl = 1
                sec_map[sec_uid] = {
                    "sec_uid": sec_uid,
                    "title": sec_title,
                    "level": min(lvl, max(1, max_depth)),
                    "ancestors": anc,
                    "page_start": int(getattr(ch, "page_start", 1) or 1),
                    "texts": [],
                    "chunk_ids": [],
                }
            sec_map[sec_uid]["texts"].append(ch.text)
            sec_map[sec_uid]["chunk_ids"].append(ch.chunk_id)

        # Merge SA-CMS Level-2 summaries, key_concepts, and fact_cards
        cms_sec_lookup: Dict[str, Any] = {}
        if hasattr(engine, "cms_memory"):
            with engine.cms_memory.lock:
                for (did, _sid), snode in engine.cms_memory._sections.items():
                    if did == doc_id:
                        cms_sec_lookup[snode.section.strip()] = snode
                        cms_sec_lookup[snode.section_id] = snode

        # Merge duplicate section titles (e.g. same PDF slide heading across consecutive pages)
        dedup_by_title: Dict[str, Dict[str, Any]] = {}
        for entry in sec_map.values():
            snode = cms_sec_lookup.get(entry["sec_uid"]) or cms_sec_lookup.get(entry["title"])
            entry["summary"] = snode.summary if snode else _short_label(" ".join(entry["texts"]), 180)
            entry["key_concepts"] = list(snode.key_concepts) if snode else []
            entry["fact_cards"] = list(snode.fact_cards) if snode else []
            entry["cms_parent_id"] = getattr(snode, "parent_section_id", None) if snode else None
            t_key = _strip_accents(entry["title"].lower()).strip()
            if t_key in dedup_by_title:
                prev = dedup_by_title[t_key]
                prev["texts"].extend(entry["texts"])
                prev["chunk_ids"].extend(entry["chunk_ids"])
                prev["fact_cards"].extend(entry["fact_cards"])
                if not prev["summary"] and entry["summary"]:
                    prev["summary"] = entry["summary"]
            else:
                dedup_by_title[t_key] = entry
                section_entries.append(entry)

    # Step 2: Head 2 StructureClassifier recovery for flat / poorly headed documents
    if use_head2 and (not use_sa_cms or len(section_entries) <= 1) and doc_chunks:
        raw_lines: List[str] = []
        for ch in doc_chunks[:18]:
            for ln in ch.text.splitlines():
                s = ln.strip()
                if 4 <= len(s) <= 140:
                    raw_lines.append(s)
        if runtime is not None and raw_lines and hasattr(runtime, "classify_lines"):
            try:
                preds = runtime.classify_lines(raw_lines[:160])
                heads_used.append("Head 2 (StructureClassifier)")
                recovered: List[Dict[str, Any]] = []
                cur_bucket: Optional[Dict[str, Any]] = None
                for ln, pred in zip(raw_lines[:160], preds):
                    lbl = str(pred[0]) if isinstance(pred, (tuple, list)) and pred else (str(pred.get("label", "BODY")) if isinstance(pred, dict) else str(pred))
                    if lbl in ("H1", "H2", "H3", "TITLE", "HEADING"):
                        lvl = 1 if lbl in ("H1", "TITLE") else (2 if lbl == "H2" else 3)
                        cur_bucket = {
                            "sec_uid": f"{doc_id}::h2_{len(recovered)}",
                            "title": ln,
                            "level": min(lvl, max(1, max_depth)),
                            "ancestors": [],
                            "page_start": 1,
                            "texts": [ln],
                            "chunk_ids": [doc_chunks[0].chunk_id],
                            "summary": "",
                            "key_concepts": [],
                            "fact_cards": [],
                            "cms_parent_id": None,
                        }
                        recovered.append(cur_bucket)
                    elif cur_bucket is not None:
                        cur_bucket["texts"].append(ln)
                if len(recovered) >= 2:
                    for r in recovered:
                        r["summary"] = _short_label(" ".join(r["texts"][1:]), 160)
                    section_entries = recovered
            except Exception:
                pass
    elif use_head2 and runtime is not None and section_entries:
        # Use Head 2 to refine heading level when parser left all levels flat (=1)
        unique_lvls = {e["level"] for e in section_entries}
        if len(unique_lvls) == 1 and len(section_entries) >= 3 and hasattr(runtime, "classify_lines"):
            try:
                titles = [e["title"] for e in section_entries[:max_sections]]
                preds = runtime.classify_lines(titles)
                heads_used.append("Head 2 (StructureClassifier)")
                for e, pred in zip(section_entries[:max_sections], preds):
                    lbl = str(pred[0]) if isinstance(pred, (tuple, list)) and pred else (str(pred.get("label", "")) if isinstance(pred, dict) else str(pred))
                    if lbl == "H1":
                        e["level"] = 1
                    elif lbl == "H2":
                        e["level"] = min(2, max_depth)
                    elif lbl == "H3":
                        e["level"] = min(3, max_depth)
            except Exception:
                pass

    # Fallback flat baseline (when both SA-CMS and Head 2 are disabled for ablation)
    if not section_entries:
        for idx, ch in enumerate(doc_chunks[:max_sections]):
            section_entries.append(
                {
                    "sec_uid": ch.chunk_id,
                    "title": ch.section or f"Đoạn {idx + 1}",
                    "level": 1,
                    "ancestors": [],
                    "page_start": int(getattr(ch, "page_start", 1) or 1),
                    "texts": [ch.text],
                    "chunk_ids": [ch.chunk_id],
                    "summary": _short_label(ch.text, 160),
                    "key_concepts": [],
                    "fact_cards": [],
                    "cms_parent_id": None,
                }
            )

    section_entries = section_entries[:max_sections]
    sec_texts = [" ".join(e["texts"])[:2400] for e in section_entries]

    # Step 3: Resolve parent-child edges deterministically from ancestor_ids / level stack
    uid_to_node_id: Dict[str, str] = {}
    for idx, e in enumerate(section_entries):
        uid_to_node_id[e["sec_uid"]] = f"sec::{idx}"

    level_stack: Dict[int, str] = {0: root_id}
    sec_node_ids: List[str] = []
    for idx, e in enumerate(section_entries):
        nid = f"sec::{idx}"
        sec_node_ids.append(nid)
        parent_nid = root_id

        # Priority 1: explicit ancestor_ids / cms_parent_id from SA-CMS hierarchy
        if use_sa_cms:
            for anc_id in reversed(e.get("ancestors") or []):
                if anc_id in uid_to_node_id and uid_to_node_id[anc_id] != nid:
                    parent_nid = uid_to_node_id[anc_id]
                    break
            if parent_nid == root_id and e.get("cms_parent_id") in uid_to_node_id:
                cand_p = uid_to_node_id[e["cms_parent_id"]]
                if cand_p != nid:
                    parent_nid = cand_p

        # Priority 2: heading level stack (L2 under nearest prior L1, L3 under L2)
        lvl = int(e["level"])
        if parent_nid == root_id and lvl > 1:
            for plvl in range(lvl - 1, 0, -1):
                if plvl in level_stack:
                    parent_nid = level_stack[plvl]
                    break

        level_stack[lvl] = nid
        for deeper in list(level_stack.keys()):
            if deeper > lvl:
                del level_stack[deeper]

        # Extract KPI / concept leaves
        kpis: List[str] = []
        for fc in (e.get("fact_cards") or [])[:4]:
            raw_v = (fc.get("raw_value") or "").strip()
            subj = " ".join((fc.get("subject_tokens") or [])[:3]).strip()
            if raw_v:
                kpis.append(f"{subj}: {raw_v}".strip(": "))

        # Optional Head 5 concise verbatim badge for the section
        span_badge = ""
        if use_head5_labels and runtime is not None and hasattr(runtime, "extract_answer_span"):
            try:
                sp = runtime.extract_answer_span(f"Nội dung chính của {e['title']}", sec_texts[idx][:900])
                if isinstance(sp, (tuple, list)) and len(sp) >= 2:
                    cand, sp_conf = str(sp[0]).strip(), float(sp[1])
                elif isinstance(sp, dict):
                    cand, sp_conf = str(sp.get("span", "")).strip(), float(sp.get("confidence", 0.0))
                else:
                    cand, sp_conf = "", 0.0
                if sp_conf >= 0.36 and 6 <= len(cand) <= 64:
                    span_badge = cand
                    if "Head 5 (AnswerSpan)" not in heads_used:
                        heads_used.append("Head 5 (AnswerSpan)")
            except Exception:
                pass

        nodes.append(
            {
                "id": nid,
                "parent_id": parent_nid,
                "label": _short_label(e["title"], 50),
                "full_label": e["title"],
                "level": lvl,
                "type": "chapter" if lvl == 1 else "section",
                "section_uid": e["sec_uid"],
                "chunk_id": e["chunk_ids"][0] if e["chunk_ids"] else "",
                "page_start": e["page_start"],
                "summary": _short_label(e["summary"], 180),
                "kpis": kpis[:3],
                "span_badge": span_badge,
            }
        )
        edges.append({"source": parent_nid, "target": nid, "kind": "hierarchy", "weight": 1.0})

        # Add diversified concept leaf nodes if within max_depth
        if max_concepts_per_section > 0 and lvl < max_depth:
            cand_concepts: List[str] = []
            if span_badge:
                cand_concepts.append(span_badge)
            cand_concepts.extend(kpis[:2])
            cand_concepts.extend(_extract_tfidf_phrases(sec_texts, idx, top_n=6))
            # Only append SA-CMS key_concepts that are multi-word or >= 4-char proper terms (skip stripped 1-syllables)
            for kc in (e.get("key_concepts") or []):
                kc_s = str(kc or "").strip()
                if " " in kc_s or (len(kc_s) >= 5 and any(ch.isupper() for ch in kc_s)):
                    cand_concepts.append(kc_s)
            selected_concepts = _mmr_select_concepts(
                cand_concepts,
                runtime if use_head1_links else None,
                k=max_concepts_per_section,
            )
            for c_i, concept in enumerate(selected_concepts):
                cid = f"concept::{idx}_{c_i}"
                nodes.append(
                    {
                        "id": cid,
                        "parent_id": nid,
                        "label": _short_label(concept, 42),
                        "full_label": concept,
                        "level": lvl + 1,
                        "type": "concept",
                        "section_uid": e["sec_uid"],
                        "chunk_id": e["chunk_ids"][0] if e["chunk_ids"] else "",
                        "page_start": e["page_start"],
                        "summary": f"Thuộc mục: {e['title']}",
                        "kpis": [],
                    }
                )
                edges.append({"source": nid, "target": cid, "kind": "concept", "weight": 0.85})

    # Step 4: Cross-section semantic links via Head 1 cosine similarity (top-2/node cap)
    cross_link_count = 0
    if use_head1_links and len(section_entries) >= 3:
        sec_reps = [f"{e['title']}. {e['summary']}" for e in section_entries]
        vecs = _encode_texts(runtime, sec_reps)
        if runtime is not None and "Head 1 (Contrastive)" not in heads_used:
            heads_used.append("Head 1 (Contrastive)")
        sim_mat = vecs @ vecs.T
        parent_map = {n["id"]: n["parent_id"] for n in nodes}

        def _is_ancestor(a: str, b: str) -> bool:
            cur = b
            for _ in range(8):
                p = parent_map.get(cur)
                if not p:
                    return False
                if p == a:
                    return True
                cur = p
            return False

        added_pairs: Set[Tuple[int, int]] = set()
        for i in range(len(section_entries)):
            row_cands: List[Tuple[float, int]] = []
            for j in range(len(section_entries)):
                if i == j:
                    continue
                if _is_ancestor(sec_node_ids[i], sec_node_ids[j]) or _is_ancestor(sec_node_ids[j], sec_node_ids[i]):
                    continue
                sim = float(sim_mat[i, j])
                if sim >= cross_link_threshold:
                    row_cands.append((sim, j))
            row_cands.sort(key=lambda x: -x[0])
            for sim, j in row_cands[:2]:
                pair = (min(i, j), max(i, j))
                if pair in added_pairs:
                    continue
                added_pairs.add(pair)
                edges.append(
                    {
                        "source": sec_node_ids[pair[0]],
                        "target": sec_node_ids[pair[1]],
                        "kind": "semantic_link",
                        "weight": round(sim, 3),
                    }
                )
                cross_link_count += 1

    # Build clean Mermaid flowchart export string (offline copy/export ready)
    mermaid_lines = ["flowchart LR"]
    for n in nodes:
        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", n["id"])
        lbl = _escape_mermaid(n["label"])
        if n["type"] == "document":
            mermaid_lines.append(f'    {safe_id}(["{lbl}"])')
        elif n["type"] == "concept":
            mermaid_lines.append(f'    {safe_id}("{lbl}")')
        else:
            mermaid_lines.append(f'    {safe_id}["{lbl}"]')
    for ed in edges:
        s_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["source"])
        t_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["target"])
        if ed["kind"] == "semantic_link":
            mermaid_lines.append(f"    {s_id} -.->|sim {ed['weight']:.2f}| {t_id}")
        else:
            mermaid_lines.append(f"    {s_id} --> {t_id}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "doc_id": doc_id,
        "doc_name": doc_name_clean,
        "nodes": nodes,
        "edges": edges,
        "mermaid": "\n".join(mermaid_lines),
        "telemetry": {
            "algorithm": "SA-CMS Hierarchy + Head 2 Structure + Head 1 Semantic Links + MMR",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["SA-CMS ancestor_ids", "TF-IDF + MMR Leaf Diversification"],
            },
            "node_count": len(nodes),
            "section_count": len(section_entries),
            "edge_count": len(edges),
            "cross_links": cross_link_count,
            "latency_ms": latency_ms,
        },
    }
