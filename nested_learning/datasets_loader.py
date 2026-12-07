"""
Unified Real-Dataset Loader for Nested Learning (arXiv:2512.24695v1).

Supports all 7 official HuggingFace datasets selected for training & evaluation
(using streaming / compact subsets so everything runs smoothly on an RTX 3050 4GB GPU):
  1. `HuggingFaceFW/fineweb-edu` (sample-10BT, streaming) — Pre-training (§9.2–9.3)
  2. `roneneldan/TinyStories` (streaming)                 — Fast Local Pre-training (RTX 3050)
  3. `Salesforce/wikitext` (wikitext-2-raw-v1)            — Language Modeling Perplexity (Table 2)
  4. `allenai/qasper`                                     — Long-Context Paper QA & PPL (Fig. 7)
  5. `RMT-team/babilong` (0k, 1k, 2k)                     — Long-Context Multi-Hop Reasoning (Fig. 9)
  6. `rajpurkar/squad`                                    — Short In-Context Recall (Table 3)
  7. `fancyzhx/dbpedia_14`                                — Class-Incremental Learning (Fig. 6)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import os


REAL_DATASETS_REGISTRY: Dict[str, Dict[str, str]] = {
    "fineweb_edu": {
        "hf_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "license": "ODC-By 1.0",
        "paper_role": "Pre-training HOPE LM (§9.2–9.3)",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
    },
    "tinystories": {
        "hf_id": "roneneldan/TinyStories",
        "config": "default",
        "license": "CDLA-Sharing-1.0",
        "paper_role": "Fast Local Pre-training HOPE LM (RTX 3050 4GB)",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories",
    },
    "wikitext": {
        "hf_id": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "license": "CC BY-SA 3.0",
        "paper_role": "WikiText Language Modeling Perplexity (Table 2)",
        "url": "https://huggingface.co/datasets/Salesforce/wikitext",
    },
    "qasper": {
        "hf_id": "allenai/qasper",
        "config": "default",
        "license": "CC BY 4.0",
        "paper_role": "Long-Context Research Paper Perplexity (Fig. 7 Right)",
        "url": "https://huggingface.co/datasets/allenai/qasper",
    },
    "babilong": {
        "hf_id": "RMT-team/babilong",
        "config": "0k / 1k / 2k",
        "license": "Apache-2.0",
        "paper_role": "Long-Context Multi-Hop Reasoning (Fig. 9)",
        "url": "https://huggingface.co/datasets/RMT-team/babilong",
    },
    "squad": {
        "hf_id": "rajpurkar/squad",
        "config": "default",
        "license": "CC BY-SA 4.0",
        "paper_role": "Short In-Context Recall QA (Table 3)",
        "url": "https://huggingface.co/datasets/rajpurkar/squad",
    },
    "dbpedia_14": {
        "hf_id": "fancyzhx/dbpedia_14",
        "config": "default",
        "license": "CC BY-SA 3.0",
        "paper_role": "Class-Incremental Text Classification (Fig. 6)",
        "url": "https://huggingface.co/datasets/fancyzhx/dbpedia_14",
    },
}


def _import_load_dataset():
    # Disable hf_xet if needed to prevent Windows Python 3.15 connection resets
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from datasets import load_dataset
    return load_dataset


def load_fineweb_edu_texts(max_samples: int = 200, min_chars: int = 200) -> List[str]:
    """Streams real educational web documents from `HuggingFaceFW/fineweb-edu` (sample-10BT)."""
    load_dataset = _import_load_dataset()
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    texts: List[str] = []
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) >= min_chars:
            texts.append(txt[:2000])
            if len(texts) >= max_samples:
                break
    return texts


def load_tinystories_texts(max_samples: int = 300, min_chars: int = 120) -> List[str]:
    """Streams real narrative training samples from `roneneldan/TinyStories`."""
    load_dataset = _import_load_dataset()
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    texts: List[str] = []
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) >= min_chars:
            texts.append(txt[:1600])
            if len(texts) >= max_samples:
                break
    return texts


def load_wikitext2_texts(split: str = "validation", max_samples: int = 120, min_chars: int = 120) -> List[str]:
    """Loads real WikiText-2 articles/paragraphs from `Salesforce/wikitext` (wikitext-2-raw-v1)."""
    load_dataset = _import_load_dataset()
    ds = load_dataset("Salesforce/wikitext", name="wikitext-2-raw-v1", split=split, streaming=True)
    texts: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for row in ds:
        ln = (row.get("text") or "").strip()
        if not ln:
            continue
        buf.append(ln)
        buf_len += len(ln)
        if buf_len >= 600:
            merged = "\n".join(buf)
            if len(merged) >= min_chars:
                texts.append(merged[:1800])
                if len(texts) >= max_samples:
                    break
            buf, buf_len = [], 0
    if buf and len(texts) < max_samples:
        merged = "\n".join(buf)
        if len(merged) >= min_chars:
            texts.append(merged[:1800])
    return texts


def load_qasper_papers(max_papers: int = 5, max_chars_per_paper: int = 3200) -> List[Dict[str, str]]:
    """Loads real full-text NLP research papers from `allenai/qasper` (Section 9.1 Fig. 7 Right)."""
    load_dataset = _import_load_dataset()
    # Use HuggingFace's official auto-converted Parquet branch (required for datasets >= 4.0)
    ds = load_dataset("allenai/qasper", revision="refs/convert/parquet", split="validation", streaming=True)
    papers: List[Dict[str, str]] = []
    for row in ds:
        title = (row.get("title") or "Untitled Paper").strip()
        abstract = (row.get("abstract") or "").strip()
        full_text = row.get("full_text") or {}
        sec_names = full_text.get("section_name") or []
        sec_paras = full_text.get("paragraphs") or []

        parts = [f"Title: {title}"]
        if abstract:
            parts.append(f"Abstract: {abstract}")
        for s_name, paras in zip(sec_names, sec_paras):
            if s_name:
                parts.append(f"\nSection: {s_name}")
            if isinstance(paras, list):
                parts.append(" ".join(p.strip() for p in paras if p and p.strip()))
        body = "\n".join(parts).strip()
        if len(body) >= 300:
            papers.append({"title": title, "text": body[:max_chars_per_paper]})
            if len(papers) >= max_papers:
                break
    return papers


def load_babilong_samples(
    context_splits: tuple = ("0k", "1k", "2k"),
    task_name: str = "qa1",
    max_per_split: int = 6,
) -> Dict[str, List[Dict[str, str]]]:
    """
    Loads real BABILong multi-hop long-context QA examples from `RMT-team/babilong`
    (Section 9.2 Fig. 9) across context splits (e.g. '0k', '1k', '2k').
    """
    load_dataset = _import_load_dataset()
    out: Dict[str, List[Dict[str, str]]] = {}
    for cfg in context_splits:
        ds = load_dataset("RMT-team/babilong", name=cfg, split=task_name, streaming=True)
        rows: List[Dict[str, str]] = []
        for row in ds:
            ctx = (row.get("input") or "").strip()
            q = (row.get("question") or "").strip()
            ans = (row.get("target") or "").strip()
            if ctx and q and ans:
                rows.append({"context": ctx, "question": q, "answer": ans})
                if len(rows) >= max_per_split:
                    break
        out[cfg] = rows
    return out


def load_squad_samples(max_samples: int = 12) -> List[Dict[str, str]]:
    """Loads real Short In-Context Recall QA examples from `rajpurkar/squad` (Section 9.4 Table 3)."""
    load_dataset = _import_load_dataset()
    ds = load_dataset("rajpurkar/squad", split="validation", streaming=True)
    samples: List[Dict[str, str]] = []
    for row in ds:
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        ans = ans_list[0].strip() if ans_list else ""
        if ctx and q and ans:
            samples.append({"context": ctx, "question": q, "answer": ans})
            if len(samples) >= max_samples:
                break
    return samples


def load_dbpedia14_balanced(
    samples_per_class_train: int = 24,
    samples_per_class_test: int = 10,
    num_classes: int = 14,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads a balanced real-text subset of `fancyzhx/dbpedia_14` (14 Wikipedia ontology classes)
    for Class-Incremental Learning (Section 9.1 Fig. 6).
    """
    load_dataset = _import_load_dataset()
    result: Dict[str, List[Dict[str, Any]]] = {"train": [], "test": []}

    for split_name, quota in (("train", samples_per_class_train), ("test", samples_per_class_test)):
        ds = load_dataset("fancyzhx/dbpedia_14", split=split_name, streaming=True)
        counts = {c: 0 for c in range(num_classes)}
        target_total = quota * num_classes
        collected: List[Dict[str, Any]] = []

        for row in ds:
            lbl = int(row["label"])
            if lbl >= num_classes or counts[lbl] >= quota:
                continue
            title = (row.get("title") or "").strip()
            content = (row.get("content") or "").strip()
            text = f"{title}: {content}".strip()
            collected.append({"text": text[:600], "label": lbl})
            counts[lbl] += 1
            if len(collected) >= target_total:
                break
        result[split_name] = collected
    return result
