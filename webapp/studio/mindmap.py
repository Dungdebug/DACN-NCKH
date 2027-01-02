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
    clean = re.sub(r"\s+", " ", (text or "")).strip(" -—–:;•|#*=_~")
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


_TRAILING_DOC_META_RE = re.compile(
    r"\s+\((?:v\d+(?:\.\d+)*|ver\s*\d+|\d+(?:\.\d+)?\s*(?:trang|pages?|p\.|chunks?|kb|mb|gb|bytes?)|upload(?:ed)?|local|sample|demo|mẫu|bản\s*\d+|copy\s*\d*)[^)]*\)\s*$",
    re.IGNORECASE,
)


def _clean_doc_name(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if not name:
        return ""
    cleaned = _TRAILING_DOC_META_RE.sub("", name).strip()
    if cleaned == name:
        m = re.match(r"^(.+\.[a-z0-9]{1,5})\s+\([^)]+\)\s*$", name, flags=re.IGNORECASE)
        if m and m.group(1).strip():
            cleaned = m.group(1).strip()
    return cleaned or name


def _escape_mermaid(label: str) -> str:
    return (
        (label or "")
        .replace('"', "'")
        .replace("[", "(")
        .replace("]", ")")
        .replace("|", "/")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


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
    if not bool(getattr(doc_rec, "enabled", True)):
        raise ValueError(f"Tài liệu `{doc_id}` đang bị tắt, không thể vẽ sơ đồ tư duy.")

    doc_name_clean = _clean_doc_name(doc_rec.name) or doc_id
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
            parts = [p.strip() for p in sec_path_str.split(" > ") if p.strip()] if sec_path_str else []
            # Drop leading document title if it matches doc_name or H1 doc root
            if len(parts) >= 2 and _strip_accents(parts[0].lower()) == _strip_accents(doc_name_clean.lower()):
                parts = parts[1:]

            # Materialize intermediate parent chapter/section nodes that had no direct body chunk
            prev_uid: Optional[str] = None
            if len(parts) >= 2:
                # Skip root title if parts[0] is the top-level document heading (# Title)
                rel_parts = parts[1:] if len(parts) >= 3 else parts
                for depth_idx, part_title in enumerate(rel_parts[:-1]):
                    if not _short_label(part_title, 50):
                        continue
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
                    if lbl in ("H1", "H2", "H3", "TITLE", "HEADING") and _short_label(ln, 50):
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

    # Drop punctuation-only/empty headings (e.g. "## ---") before fallback & graph assembly
    section_entries = [e for e in section_entries if _short_label(e.get("title", ""), 50)]

    # Fallback flat baseline (when both SA-CMS and Head 2 are disabled for ablation)
    if not section_entries:
        for idx, ch in enumerate(doc_chunks[:max_sections]):
            sec_t = ch.section if _short_label(ch.section or "", 50) else f"Đoạn {idx + 1}"
            section_entries.append(
                {
                    "sec_uid": ch.chunk_id,
                    "title": sec_t,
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

    # Step 3b: Build grounded FactGraphIndex for this document (100% traceable doc_id/chunk_id/sentence_id)
    facts_by_chunk: Dict[str, List[Any]] = {}
    try:
        from webapp.reasoning.fact_graph import FactGraphIndex

        fg_doc = FactGraphIndex.build_from_chunks(doc_chunks, {doc_id: doc_name_clean})
        for ft in fg_doc.facts:
            facts_by_chunk.setdefault(ft.chunk_id, []).append(ft)
    except Exception:
        facts_by_chunk = {}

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

        # Add grounded FactGraph numeric/entity leaf nodes (100% traceable to doc_id/chunk_id/sentence_id)
        sec_facts: List[Any] = []
        seen_fkeys: Set[Tuple[str, str]] = set()
        for cid_ch in e.get("chunk_ids") or []:
            for ft in facts_by_chunk.get(cid_ch) or []:
                fk = (ft.subject_norm, ft.value_surface.lower())
                if fk in seen_fkeys:
                    continue
                seen_fkeys.add(fk)
                sec_facts.append(ft)

        added_fact_nodes = 0
        if sec_facts and lvl < max_depth:
            # Group by subject entity when >=2 distinct named entities share a section (natural 3-4 level hierarchy)
            by_subj: Dict[str, List[Any]] = {}
            for ft in sec_facts[:10]:
                s_lbl = _short_label(ft.subject, 34)
                by_subj.setdefault(s_lbl, []).append(ft)
            multi_entity_sec = len(by_subj) >= 2 and (lvl + 2) <= max_depth
            if multi_entity_sec:
                for e_i, (subj_lbl, fts) in enumerate(list(by_subj.items())[:4]):
                    ent_nid = f"entity::{idx}_{e_i}"
                    first_ft = fts[0]
                    nodes.append(
                        {
                            "id": ent_nid,
                            "parent_id": nid,
                            "label": subj_lbl,
                            "full_label": first_ft.subject,
                            "level": lvl + 1,
                            "type": "concept",
                            "doc_id": doc_id,
                            "doc_name": doc_name_clean,
                            "section_uid": e["sec_uid"],
                            "chunk_id": first_ft.chunk_id,
                            "sentence_id": first_ft.sentence_id,
                            "page_start": e["page_start"],
                            "summary": _short_label(first_ft.sentence_text, 160),
                            "kpis": [f.value_surface for f in fts[:3]],
                        }
                    )
                    edges.append({"source": nid, "target": ent_nid, "kind": "concept", "weight": 0.92})
                    for f_i, ft in enumerate(fts[:3]):
                        fnid = f"fact::{idx}_{e_i}_{f_i}"
                        flbl = _short_label(f"{ft.value_surface}", 36)
                        nodes.append(
                            {
                                "id": fnid,
                                "parent_id": ent_nid,
                                "label": flbl,
                                "full_label": f"{ft.subject}: {ft.value_surface}",
                                "level": lvl + 2,
                                "type": "fact",
                                "doc_id": ft.doc_id,
                                "doc_name": doc_name_clean,
                                "section_uid": e["sec_uid"],
                                "chunk_id": ft.chunk_id,
                                "sentence_id": ft.sentence_id,
                                "page_start": e["page_start"],
                                "summary": _short_label(ft.sentence_text, 180),
                                "dimension": ft.dimension,
                                "value_surface": ft.value_surface,
                                "kpis": [ft.value_surface],
                            }
                        )
                        edges.append({"source": ent_nid, "target": fnid, "kind": "fact", "weight": 0.9})
                        added_fact_nodes += 1
            else:
                for f_i, ft in enumerate(sec_facts[:4]):
                    fnid = f"fact::{idx}_{f_i}"
                    flbl = _short_label(f"{ft.subject}: {ft.value_surface}", 42)
                    nodes.append(
                        {
                            "id": fnid,
                            "parent_id": nid,
                            "label": flbl,
                            "full_label": f"{ft.subject}: {ft.value_surface}",
                            "level": lvl + 1,
                            "type": "fact",
                            "doc_id": ft.doc_id,
                            "doc_name": doc_name_clean,
                            "section_uid": e["sec_uid"],
                            "chunk_id": ft.chunk_id,
                            "sentence_id": ft.sentence_id,
                            "page_start": e["page_start"],
                            "summary": _short_label(ft.sentence_text, 180),
                            "dimension": ft.dimension,
                            "value_surface": ft.value_surface,
                            "kpis": [ft.value_surface],
                        }
                    )
                    edges.append({"source": nid, "target": fnid, "kind": "fact", "weight": 0.9})
                    added_fact_nodes += 1

        # Add diversified concept leaf nodes if within max_depth (only fill remaining budget when facts are sparse)
        rem_concepts = max(0, max_concepts_per_section - (1 if added_fact_nodes >= 2 else 0))
        if rem_concepts > 0 and lvl < max_depth:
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
                k=rem_concepts,
            )
            for c_i, concept in enumerate(selected_concepts):
                c_lbl = _short_label(concept, 42)
                if not c_lbl:
                    continue
                cid = f"concept::{idx}_{c_i}"
                nodes.append(
                    {
                        "id": cid,
                        "parent_id": nid,
                        "label": c_lbl,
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
    emitted_ids: Set[str] = set()
    for n in nodes:
        lbl = _escape_mermaid(n["label"]).strip()
        if not lbl:
            continue
        emitted_ids.add(n["id"])
        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", n["id"])
        if n["type"] == "document":
            mermaid_lines.append(f'    {safe_id}(["{lbl}"])')
        elif n["type"] == "concept":
            mermaid_lines.append(f'    {safe_id}("{lbl}")')
        else:
            mermaid_lines.append(f'    {safe_id}["{lbl}"]')
    for ed in edges:
        if ed["source"] not in emitted_ids or ed["target"] not in emitted_ids:
            continue
        s_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["source"])
        t_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["target"])
        if ed["kind"] == "semantic_link":
            mermaid_lines.append(f"    {s_id} -.->|sim {ed['weight']:.2f}| {t_id}")
        else:
            mermaid_lines.append(f"    {s_id} --> {t_id}")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    for n in nodes:
        n.setdefault("doc_id", doc_id)
        n.setdefault("doc_name", doc_name_clean)
    return {
        "doc_id": doc_id,
        "doc_ids": [doc_id],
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


_MINDMAP_DRAW_RE = re.compile(
    r"(?:^|\b)(?:ve|tao|dung|lap|sinh|xuat|hien\s*thi|draw|create|build|generate|make|plot|visualize)"
    r"(?:\s+(?:giup|ho|dum|cho))?(?:\s+(?:minh|toi|em|ban|tui))?"
    r"(?:\s+(?:mot|1|cai|ban|luon|ngay|duoc\s*khong|dc\s*ko))*"
    r"\s+(?:so\s*do\s*tu\s*duy|mind\s*map|mindmap|so\s*do(?:\s+(?:kien\s*truc|khai\s*niem|cau\s*truc|tong\s*quan|he\s*thong|luong|tom\s*tat))?|cay\s+(?:kien\s*thuc|khai\s*niem|muc\s*luc|tu\s*duy))\b",
    re.IGNORECASE,
)
_MINDMAP_DIRECT_RE = re.compile(
    r"^\s*(?:cho\s+(?:minh|toi|em)\s+)?(?:xem\s+)?(?:so\s*do\s*tu\s*duy|mind\s*map|mindmap)\b",
    re.IGNORECASE,
)
_MINDMAP_QUESTION_EXCLUSION_RE = re.compile(
    r"\b(?:la\s+gi|trong\s+hinh|o\s+hinh|hinh\s+\d+|bang\s+\d+|bao\s+nhieu|dung\s+khong|phai\s+khong|co\s+phai|so\s+sanh\s+so\s+do)\b",
    re.IGNORECASE,
)
_MINDMAP_TOPIC_RE = re.compile(
    r"(?:ve\s+chu\s+de|ve\s+phan|ve\s+muc|ve|cho\s+phan|cho\s+muc|about|on|of|for)\s+(.+)$",
    re.IGNORECASE,
)


def detect_mindmap_intent(query: str) -> bool:
    """Detects natural-language VI/EN requests to draw/generate a Mind Map without hijacking factual Q&A."""
    raw = (query or "").strip()
    if not raw or len(raw) > 260:
        return False
    norm = re.sub(r"\s+", " ", _strip_accents(raw.lower())).strip()
    if _MINDMAP_DRAW_RE.search(norm):
        return True
    if _MINDMAP_DIRECT_RE.search(norm) and not _MINDMAP_QUESTION_EXCLUSION_RE.search(norm):
        return True
    # Also catch conversational phrasings like "vẽ giúp mình cái mindmap của bài này"
    if re.search(r"\b(mind\s*map|mindmap|so\s*do\s*tu\s*duy)\b", norm) and not _MINDMAP_QUESTION_EXCLUSION_RE.search(norm):
        if re.search(r"\b(ve|tao|dung|lap|xem|cho|draw|make|build|generate|show|dc|duoc)\b", norm):
            return True
    return False


def _extract_mindmap_topic(query: str) -> str:
    """Extracts an optional focus topic phrase from a mindmap command (ignoring generic doc words)."""
    norm = re.sub(r"\s+", " ", _strip_accents((query or "").lower())).strip(" ?.!")
    m = _MINDMAP_TOPIC_RE.search(norm)
    if not m:
        return ""
    cand = m.group(1).strip(" ?.!,;:\"'")
    generic_tail = {
        "bai nay", "tai lieu nay", "tai lieu", "cac tai lieu", "cac tai lieu nay",
        "tai lieu dang bat", "cac tai lieu dang bat", "ca 2 tai lieu", "2 tai lieu",
        "ca hai tai lieu", "tat ca tai lieu", "tat ca", "file nay", "cac file nay",
        "this document", "these documents", "active documents", "all documents", "this paper",
        "so tay nay", "notebook nay", "toan bo", "noi dung nay", "noi dung chinh",
    }
    if not cand or cand in generic_tail or len(cand) < 3:
        return ""
    # Recover original accented slice roughly from raw query
    raw_clean = (query or "").strip(" ?.!")
    parts = re.split(r"\b(?:về\s+chủ\s+đề|về\s+phần|về\s+mục|về|cho\s+phần|cho\s+mục|about|of|for)\b", raw_clean, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2 and len(parts[1].strip(" ?.!,;:\"'")) >= 3:
        return parts[1].strip(" ?.!,;:\"'")[:80]
    return cand[:80]


def _apply_topic_highlight(mm: Dict[str, Any], focus_topic: str) -> Dict[str, Any]:
    """Marks matching branches with `highlighted=True` when the user requested a topic-focused mindmap."""
    if not focus_topic:
        mm["focus_topic"] = ""
        return mm
    topic_toks = set(_norm_tokens(focus_topic))
    if not topic_toks:
        mm["focus_topic"] = ""
        return mm
    nodes = mm.get("nodes") or []
    matched_ids: Set[str] = set()
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        if n.get("level", 0) == 0:
            continue
        hay = set(_norm_tokens(f"{n.get('full_label', '')} {n.get('summary', '')} {' '.join(n.get('kpis') or [])}"))
        if hay and (len(topic_toks & hay) >= 1):
            n["highlighted"] = True
            matched_ids.add(n["id"])
            # Propagate highlight marker up to parent branch so user sees the active path
            cur = n.get("parent_id")
            for _ in range(5):
                if not cur or cur not in by_id:
                    break
                if by_id[cur].get("level", 0) > 0:
                    by_id[cur]["highlighted"] = True
                cur = by_id[cur].get("parent_id")
    mm["focus_topic"] = focus_topic
    mm["matched_topic_nodes"] = len(matched_ids)
    return mm


def build_multidoc_mindmap(
    engine: Any,
    doc_ids: Sequence[str],
    focus_topic: str = "",
    max_depth: int = 4,
    max_sections_per_doc: int = 7,
    max_concepts_per_section: int = 2,
    cross_link_threshold: float = 0.70,
) -> Dict[str, Any]:
    """
    Builds a grounded single-doc or unified multi-document Mind Map across `doc_ids`.
    100% Zero-LLM: composes `build_document_mindmap` per source + Head 1 cross-document semantic links.
    """
    t0 = time.perf_counter()
    valid_ids = [
        did
        for did in dict.fromkeys(doc_ids or [])
        if did in engine.documents and bool(getattr(engine.documents.get(did), "enabled", True))
    ]
    if not valid_ids:
        raise ValueError("Không có tài liệu nào đang bật để vẽ sơ đồ tư duy.")

    if len(valid_ids) == 1:
        mm = build_document_mindmap(
            engine,
            doc_id=valid_ids[0],
            max_depth=max(1, min(max_depth, 4)),
            max_sections=20,
            max_concepts_per_section=max(1, min(max_concepts_per_section + 1, 3)),
        )
        return _apply_topic_highlight(mm, focus_topic)

    # Cap to top 6 active documents so the multi-doc radial canvas stays clean & readable
    capped_ids = valid_ids[:6]
    root_label = (
        f"Sơ đồ tư duy: {_short_label(focus_topic, 42)}"
        if focus_topic
        else f"Sơ đồ tổng hợp ({len(capped_ids)} tài liệu)"
    )
    root_id = "notebook::root"
    nodes: List[Dict[str, Any]] = [
        {
            "id": root_id,
            "parent_id": None,
            "label": root_label,
            "full_label": root_label,
            "level": 0,
            "type": "notebook",
            "doc_id": "",
            "doc_name": root_label,
            "section_uid": "",
            "page_start": 1,
            "summary": f"Tổng hợp cấu trúc từ {len(capped_ids)} tài liệu đang bật trong sổ tay.",
            "kpis": [],
        }
    ]
    edges: List[Dict[str, Any]] = []
    heads_used: List[str] = []
    sec_nodes_for_links: List[Dict[str, Any]] = []
    doc_names: List[str] = []

    for d_idx, did in enumerate(capped_ids):
        sub = build_document_mindmap(
            engine,
            doc_id=did,
            max_depth=min(max_depth, 4),
            max_sections=max_sections_per_doc,
            max_concepts_per_section=max_concepts_per_section,
            use_head1_links=False,
        )
        doc_names.append(sub["doc_name"])
        for h in ((sub.get("telemetry") or {}).get("provenance") or {}).get("neural") or []:
            if h not in heads_used:
                heads_used.append(h)

        id_map: Dict[str, str] = {}
        for n in sub.get("nodes") or []:
            orig_lvl = int(n.get("level", 0))
            is_leaf_fact = n.get("type") == "fact"
            if orig_lvl > max_depth or (orig_lvl >= max_depth and not is_leaf_fact):
                continue
            if orig_lvl == 0:
                new_parent = root_id
            else:
                parent_orig = n.get("parent_id") or ""
                if parent_orig not in id_map:
                    continue
                new_parent = id_map[parent_orig]
            new_id = f"d{d_idx}__{n['id']}"
            id_map[n["id"]] = new_id
            new_node = dict(n)
            new_node["id"] = new_id
            new_node["parent_id"] = new_parent
            new_node["level"] = orig_lvl + 1
            new_node["doc_id"] = did
            new_node["doc_name"] = sub["doc_name"]
            if orig_lvl == 0:
                new_node["type"] = "document"
            nodes.append(new_node)
            edges.append(
                {
                    "source": new_parent,
                    "target": new_id,
                    "kind": "fact" if new_node.get("type") == "fact" else ("concept" if new_node.get("type") == "concept" else "hierarchy"),
                    "weight": 1.0,
                }
            )
            if new_node.get("type") in ("chapter", "section"):
                sec_nodes_for_links.append(new_node)

    # Cross-document semantic links via Head 1 embeddings
    cross_links = 0
    runtime = None
    try:
        from src.unified_encoder.runtime import UnifiedEncoderRuntime

        if UnifiedEncoderRuntime.checkpoint_available():
            runtime = UnifiedEncoderRuntime.get_instance()
    except Exception:
        runtime = None

    if len(sec_nodes_for_links) >= 2:
        reps = [f"{n['full_label']}. {n.get('summary', '')}" for n in sec_nodes_for_links]
        vecs = _encode_texts(runtime, reps)
        if runtime is not None and "Head 1 (Contrastive)" not in heads_used:
            heads_used.append("Head 1 (Contrastive)")
        sim_mat = vecs @ vecs.T
        cand_pairs: List[Tuple[float, int, int]] = []
        for i in range(len(sec_nodes_for_links)):
            for j in range(i + 1, len(sec_nodes_for_links)):
                if sec_nodes_for_links[i]["doc_id"] == sec_nodes_for_links[j]["doc_id"]:
                    continue
                sim = float(sim_mat[i, j])
                if sim >= cross_link_threshold:
                    cand_pairs.append((sim, i, j))
        cand_pairs.sort(key=lambda x: -x[0])
        for sim, i, j in cand_pairs[:8]:
            edges.append(
                {
                    "source": sec_nodes_for_links[i]["id"],
                    "target": sec_nodes_for_links[j]["id"],
                    "kind": "semantic_link",
                    "weight": round(sim, 3),
                }
            )
            cross_links += 1

    mermaid_lines = ["flowchart LR"]
    emitted_ids_m: Set[str] = set()
    for n in nodes:
        lbl = _escape_mermaid(n["label"]).strip()
        if not lbl:
            continue
        emitted_ids_m.add(n["id"])
        safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", n["id"])
        if n["level"] == 0:
            mermaid_lines.append(f'    {safe_id}(["{lbl}"])')
        elif n.get("type") == "concept":
            mermaid_lines.append(f'    {safe_id}("{lbl}")')
        else:
            mermaid_lines.append(f'    {safe_id}["{lbl}"]')
    for ed in edges:
        if ed["source"] not in emitted_ids_m or ed["target"] not in emitted_ids_m:
            continue
        s_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["source"])
        t_id = re.sub(r"[^a-zA-Z0-9_]", "_", ed["target"])
        if ed["kind"] == "semantic_link":
            mermaid_lines.append(f"    {s_id} -.->|sim {ed['weight']:.2f}| {t_id}")
        else:
            mermaid_lines.append(f"    {s_id} --> {t_id}")

    mm = {
        "doc_id": "__multi__",
        "doc_ids": capped_ids,
        "doc_name": " + ".join(doc_names[:3]) + (f" (+{len(doc_names) - 3})" if len(doc_names) > 3 else ""),
        "nodes": nodes,
        "edges": edges,
        "mermaid": "\n".join(mermaid_lines),
        "telemetry": {
            "algorithm": "Multi-Doc SA-CMS Hierarchy + Head 2 Structure + Head 1 Cross-Doc Links + MMR",
            "provenance": {
                "neural": heads_used,
                "deterministic": ["SA-CMS Multi-Doc Graph", "TF-IDF + MMR Leaf Diversification"],
            },
            "node_count": len(nodes),
            "section_count": len(sec_nodes_for_links),
            "edge_count": len(edges),
            "cross_links": cross_links,
            "doc_count": len(capped_ids),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
    return _apply_topic_highlight(mm, focus_topic)


def build_conversational_mindmap(
    engine: Any,
    query: str,
    doc_ids: Sequence[str],
) -> Dict[str, Any]:
    """
    End-to-end conversational Mind Map handler invoked when a user asks in DocChat
    to draw a mind map (e.g. "vẽ sơ đồ tư duy bài này").
    Returns `{answer, citations, mindmap, telemetry}` strictly grounded in `doc_ids`.
    """
    t0 = time.perf_counter()
    valid_ids = [
        did
        for did in dict.fromkeys(doc_ids or [])
        if did in engine.documents and bool(getattr(engine.documents.get(did), "enabled", True))
    ]
    if not valid_ids:
        return {
            "answer": "Hiện chưa có tài liệu nào được bật trong sổ tay để vẽ sơ đồ tư duy. Hãy tích chọn hoặc tải lên ít nhất 1 tài liệu ở cột **Nguồn** rồi thử lại.",
            "citations": [],
            "mindmap": None,
            "telemetry": {
                "refused": True,
                "studio_task": "mindmap",
                "engine": "Struct-HOPE Mindmap Engine",
                "latency_sec": round(time.perf_counter() - t0, 3),
            },
        }

    q_norm = _strip_accents((query or "").lower())
    wants_all = bool(re.search(r"\b(tong\s*hop|ca\s*2|ca\s*hai|tat\s*ca|cac\s*tai\s*lieu|all|both|multi)\b", q_norm))

    # Smart target-document narrowing when user mentions a specific active doc name/stem
    target_ids = list(valid_ids)
    if len(valid_ids) > 1 and not wants_all:
        q_toks = set(_norm_tokens(q_norm))
        scored_docs: List[Tuple[int, str]] = []
        for did in valid_ids:
            d_rec = engine.documents[did]
            d_stem = re.sub(r"\.[a-z0-9]{1,5}$", "", _clean_doc_name(d_rec.name), flags=re.IGNORECASE)
            d_norm = _strip_accents(d_stem.lower())
            if len(d_norm) >= 4 and d_norm in q_norm:
                scored_docs.append((10, did))
                continue
            d_toks = {t for t in _norm_tokens(d_norm) if len(t) >= 4}
            hit = len(q_toks & d_toks)
            if hit >= 2 or (hit == 1 and any(any(c.isdigit() for c in t) for t in (q_toks & d_toks))):
                scored_docs.append((hit, did))
        if scored_docs:
            scored_docs.sort(key=lambda x: -x[0])
            top_sc = scored_docs[0][0]
            target_ids = [did for sc, did in scored_docs if sc == top_sc][:2]

    focus_topic = _extract_mindmap_topic(query)
    mm = build_multidoc_mindmap(engine, target_ids, focus_topic=focus_topic, max_depth=3)

    # Build real grounded citations from top represented sections in the drawn mindmap
    chunk_by_id = {ch.chunk_id: ch for ch in engine.chunks}
    citations: List[Dict[str, Any]] = []
    seen_cids: Set[str] = set()
    for n in mm.get("nodes") or []:
        cid = str(n.get("chunk_id") or "")
        if not cid or cid in seen_cids or cid not in chunk_by_id:
            continue
        seen_cids.add(cid)
        ch = chunk_by_id[cid]
        d_rec = engine.documents.get(ch.doc_id)
        citations.append(
            {
                "index": len(citations) + 1,
                "doc_id": ch.doc_id,
                "doc_name": (_clean_doc_name(d_rec.name) if d_rec else ch.doc_id),
                "document_version": int(getattr(d_rec, "version", 1) or 1) if d_rec else 1,
                "chunk_id": ch.chunk_id,
                "section": ch.section,
                "section_id": getattr(ch, "section_uid", "") or ch.section,
                "page_number": int(getattr(ch, "page_start", 1) or 1),
                "text": ch.text,
                "source_type": "local",
            }
        )
        if len(citations) >= 6:
            break

    nodes = mm.get("nodes") or []
    lvl1 = [n for n in nodes if int(n.get("level", 0)) == 1]
    tel_mm = mm.get("telemetry") or {}
    heads = ((tel_mm.get("provenance") or {}).get("neural") or [])
    heads_str = " + ".join(heads) if heads else "SA-CMS + TF-IDF/MMR"
    scope_desc = f"**{mm['doc_name']}**" if len(target_ids) == 1 else f"**{len(target_ids)} tài liệu đang bật** ({mm['doc_name']})"
    topic_line = f" (tô sáng nhánh liên quan chủ đề **\"{focus_topic}\"**)" if focus_topic else ""

    lines = [
        f"Đã dựng **Sơ đồ tư duy tương tác** cho {scope_desc}{topic_line} — gồm **{len(nodes)} nút**, **{len(lvl1)} nhánh chính** và **{tel_mm.get('cross_links', 0)} liên kết ngữ nghĩa chéo** (`{heads_str}`).",
        "",
        "*Mẹo tương tác:* Nhấn **+ / −** trên từng nút để mở rộng hoặc thu gọn nhánh, **kéo để di chuyển / cuộn để thu phóng**, nhấn **Phóng to** để xem toàn màn hình, hoặc **nhấn trực tiếp vào bất kỳ nút nào** để hỏi AI chi tiết về nhánh đó.",
    ]

    latency_sec = round(time.perf_counter() - t0, 3)
    telemetry = {
        "refused": False,
        "studio_task": "mindmap",
        "engine": f"Struct-HOPE Mindmap ({heads_str})",
        "node_count": len(nodes),
        "branch_count": len(lvl1),
        "cross_links": int(tel_mm.get("cross_links", 0)),
        "doc_count": len(target_ids),
        "latency_sec": latency_sec,
        "provenance": tel_mm.get("provenance"),
    }
    return {
        "answer": "\n".join(lines),
        "citations": citations,
        "mindmap": mm,
        "telemetry": telemetry,
    }
