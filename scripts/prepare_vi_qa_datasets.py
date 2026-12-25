#!/usr/bin/env python3
"""
Download, normalize (Unicode NFC), zero-leakage filter, and export Vietnamese QA datasets:
  1. `taidng/UIT-ViQuAD2.0` (Vietnamese extractive QA + SQuAD 2.0 unanswerable refusal)
  2. `nguyenlab/vimqa`      (Vietnamese multi-hop QA with gold supporting facts & hard distractors)

Outputs written to `data/external_vi_qa/` (ready for all 3 training stages + RAG Dashboard eval):
  - `uit_viquad2_train.jsonl`, `uit_viquad2_val.jsonl`
  - `vimqa_train.jsonl`, `vimqa_val.jsonl`
  - `vi_qa_pretrain_streams_train.jsonl`, `vi_qa_pretrain_streams_val.jsonl`
  - `vi_qa_sft_train.jsonl`
  - `vi_qa_head3_train.jsonl`, `vi_qa_head3_val.jsonl`
  - `vi_qa_dashboard_val_sample.jsonl` (directly importable into the RAG Comparison Dashboard)
  - `manifest.json` (row counts, leakage audit, timestamps)
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.struct_hope.tokenizer_bpe import markdown_to_structured_stream
from src.unified_encoder.model import extract_pair_lexical_features

DEFAULT_OUT_DIR = ROOT / "data" / "external_vi_qa"
REFUSAL_VI = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."

UIT_VIQUAD_REPO = "taidng/UIT-ViQuAD2.0"
VIMQA_REPO = "nguyenlab/vimqa"


def _nfc(text: Any) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    s = re.sub(r"[ \t\u00a0]+", " ", s)
    return s.strip()


def _norm_key(text: Any) -> str:
    nfd = unicodedata.normalize("NFD", str(text or ""))
    s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _split_sentences_vi(text: str) -> List[str]:
    clean = _nfc(text)
    if not clean:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", clean) if len(p.strip()) >= 15]
    return parts if parts else [clean]


def _extract_answer_sentence(context: str, ans_text: str, ans_start: Optional[int] = None) -> str:
    """Extracts the sentence (plus optional neighbor if very short) containing the gold answer span."""
    ctx = _nfc(context)
    if not ctx:
        return ""
    sents = _split_sentences_vi(ctx)
    if not sents:
        return ctx[:500]
    if ans_text:
        ans_norm = _norm_key(ans_text)
        for i, s in enumerate(sents):
            if ans_text.lower() in s.lower() or (ans_norm and ans_norm in _norm_key(s)):
                if len(s) < 90 and i + 1 < len(sents):
                    return _nfc(f"{s} {sents[i + 1]}")[:650]
                return s[:650]
    if isinstance(ans_start, int) and 0 <= ans_start < len(ctx):
        lo = max(0, ans_start - 180)
        hi = min(len(ctx), ans_start + 320)
        return _nfc(ctx[lo:hi])
    return sents[0][:650]


def load_benchmark_exclusions(repo_root: Path = ROOT) -> Dict[str, Set[str]]:
    """Loads protected benchmark/val questions and titles to guarantee zero leakage."""
    titles: Set[str] = set()
    questions: Set[str] = set()

    gold_6b = repo_root / "tests" / "benchmarks" / "vi_rag_6bucket_gold.jsonl"
    if gold_6b.is_file():
        for line in gold_6b.read_text(encoding="utf-8-sig").splitlines():
            ln = line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if obj.get("query"):
                    questions.add(_norm_key(obj["query"]))
            except Exception:
                continue

    val_qa = repo_root / "data" / "struct_hope_bin" / "val_qa_benchmark.json"
    if val_qa.is_file():
        try:
            payload = json.loads(val_qa.read_text(encoding="utf-8"))
            for d in payload.get("documents") or []:
                if d.get("title"):
                    titles.add(_norm_key(d["title"]))
            for q in payload.get("questions") or []:
                if q.get("question"):
                    questions.add(_norm_key(q["question"]))
        except Exception:
            pass

    return {"titles": titles, "questions": questions}


def _load_hf_split(repo_id: str, config: Optional[str], split: str) -> List[Dict[str, Any]]:
    """Use a local Parquet mirror if configured, otherwise use Hugging Face."""
    if os.getenv("VI_QA_PARQUET_DIR"):
        import pyarrow.parquet as pq
        path = Path(os.environ["VI_QA_PARQUET_DIR"]) / f"{repo_id.split('/')[-1]}-{split}.parquet"
        return pq.read_table(path).to_pylist()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện `datasets`. Vui lòng cài đặt: pip install datasets pyarrow huggingface_hub"
        ) from exc

    ds = load_dataset(repo_id, name=config, split=split) if config else load_dataset(repo_id, split=split)
    return [dict(row) for row in ds]


def normalize_viquad_row(row: Dict[str, Any], split: str, idx: int) -> Optional[Dict[str, Any]]:
    question = _nfc(row.get("question"))
    context = _nfc(row.get("context"))
    title = _nfc(row.get("title") or "UIT-ViQuAD2.0")
    if not question or not context:
        return None

    is_imp = bool(row.get("is_impossible", False))
    ans_obj = row.get("answers") or {}
    ans_texts = [t for t in (_nfc(x) for x in (ans_obj.get("text") or [])) if t]
    ans_starts = list(ans_obj.get("answer_start") or [])
    if not ans_texts:
        is_imp = True

    plaus_obj = row.get("plausible_answers") or {}
    plaus_texts = [t for t in (_nfc(x) for x in (plaus_obj.get("text") or [])) if t] if isinstance(plaus_obj, dict) else []

    rid = _nfc(row.get("id") or row.get("uit_id") or f"viquad_{split}_{idx}")
    return {
        "id": rid,
        "dataset": "uit_viquad2",
        "split": split,
        "title": title,
        "context": context,
        "question": question,
        "answer": "" if is_imp else ans_texts[0],
        "answers": [] if is_imp else ans_texts,
        "answer_start": int(ans_starts[0]) if (not is_imp and ans_starts) else None,
        "is_impossible": is_imp,
        "plausible_answer": plaus_texts[0] if plaus_texts else "",
    }


def normalize_vimqa_row(row: Dict[str, Any], split: str, idx: int) -> Optional[Dict[str, Any]]:
    question = _nfc(row.get("question"))
    answer = _nfc(row.get("answer"))
    ctx = row.get("context") or {}
    titles = [_nfc(t) for t in (ctx.get("title") or [])]
    sents_groups = ctx.get("sentences") or []
    if not question or not answer or not titles or not sents_groups:
        return None

    paragraphs: List[Dict[str, Any]] = []
    for t, sents in zip(titles, sents_groups):
        cleaned_sents = [_nfc(s) for s in (sents or []) ]
        if t and any(cleaned_sents):
            paragraphs.append({"title": t, "sentences": cleaned_sents, "text": " ".join(cleaned_sents)})
    if not paragraphs:
        return None

    sf = row.get("supporting_facts") or {}
    sf_titles = [_nfc(t) for t in (sf.get("title") or [])]
    sf_sent_ids = [int(x) for x in (sf.get("sent_id") or [])]
    supporting_pairs: List[Dict[str, Any]] = [
        {"title": t, "sent_id": sid}
        for t, sid in zip(sf_titles, sf_sent_ids)
        if t
    ]

    rid = _nfc(row.get("id") or f"vimqa_{split}_{idx}")
    return {
        "id": rid,
        "dataset": "vimqa",
        "split": split,
        "question": question,
        "answer": answer,
        "type": _nfc(row.get("type") or "multihop"),
        "paragraphs": paragraphs,
        "supporting_facts": supporting_pairs,
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _build_viquad_sft_and_streams(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sft_rows: List[Dict[str, Any]] = []
    pretrain_streams: List[Dict[str, Any]] = []

    for r in rows:
        title = r["title"]
        ctx = r["context"][:2600]
        stream = markdown_to_structured_stream(title, f"## {title}\n{ctx}")
        q = r["question"]
        if r["is_impossible"]:
            sft_rows.append(
                {
                    "task": "REFUSAL",
                    "source": "uit_viquad2_unanswerable",
                    "doc_stream": stream,
                    "question": q,
                    "answer": REFUSAL_VI,
                }
            )
        else:
            ans = r["answer"][:380]
            sft_rows.append(
                {
                    "task": "QA",
                    "source": "uit_viquad2_train",
                    "doc_stream": stream,
                    "question": q,
                    "answer": ans,
                }
            )
            pretrain_streams.append(
                {
                    "source": "uit_viquad2",
                    "title": title,
                    "stream": f"{stream}\n[Q] {q}\n[A] {ans}",
                }
            )
    return sft_rows, pretrain_streams


def _build_vimqa_sft_and_streams(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    sft_rows: List[Dict[str, Any]] = []
    pretrain_streams: List[Dict[str, Any]] = []

    for r in rows:
        sf_title_set = {sf["title"] for sf in r["supporting_facts"]}
        gold_paras = [p for p in r["paragraphs"] if p["title"] in sf_title_set]
        distractors = [p for p in r["paragraphs"] if p["title"] not in sf_title_set]
        # Keep all gold supporting paragraphs + up to 2 distractors so sequence fits SFT/Pretrain budgets
        selected = (gold_paras[:4] + distractors[:2]) if gold_paras else r["paragraphs"][:4]
        doc_title = selected[0]["title"]
        md_parts = [f"## {p['title']}\n{p['text']}" for p in selected]
        stream = markdown_to_structured_stream(doc_title, "\n\n".join(md_parts)[:2800])
        q = r["question"]
        ans = r["answer"][:360]

        sft_rows.append(
            {
                "task": "QA",
                "source": f"vimqa_{r['type'] or 'multihop'}",
                "doc_stream": stream,
                "question": q,
                "answer": ans,
            }
        )
        pretrain_streams.append(
            {
                "source": "vimqa",
                "title": doc_title,
                "stream": f"{stream}\n[Q] {q}\n[A] {ans}",
            }
        )
    return sft_rows, pretrain_streams


def _build_head3_pairs_from_viquad(
    rows: Sequence[Dict[str, Any]],
    split: str,
    *,
    max_rows: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Converts UIT-ViQuAD2.0 rows into Head 3 `(query, candidate, rel_label, ans_label)` pairs:
      - Answerable:
          1. Positive answer sentence (`rel=1, ans=1`, `pos_viquad_span`)
          2. Same-context distractor sentence without answer (`rel=0, ans=0`, `neg_viquad_same_ctx`)
      - Unanswerable (`is_impossible=True`):
          1. Hard unanswerable topical context (`rel=1, ans=0`, `partial_viquad_unans`)
             -> directly trains Head 3 Refusal Gate on genuine Vietnamese unanswerable QA!
    """
    sampled = list(rows)
    rng.shuffle(sampled)
    if max_rows > 0:
        sampled = sampled[:max_rows]

    out: List[Dict[str, Any]] = []
    for r in sampled:
        q = r["question"]
        doc_id = f"viquad_{split}_{hashlib.md5(r['title'].encode('utf-8')).hexdigest()[:8]}"
        sents = _split_sentences_vi(r["context"])

        if r["is_impossible"]:
            cand = _extract_answer_sentence(r["context"], r.get("plausible_answer") or "")
            if len(cand) >= 20:
                out.append(
                    {
                        "query": q,
                        "candidate": cand,
                        "rel_label": 1,
                        "ans_label": 0,
                        "lex_features": extract_pair_lexical_features(q, cand),
                        "doc_id": doc_id,
                        "split": split,
                        "pair_type": "partial_viquad_unans",
                    }
                )
        else:
            pos_cand = _extract_answer_sentence(r["context"], r["answer"], r.get("answer_start"))
            if len(pos_cand) >= 20:
                out.append(
                    {
                        "query": q,
                        "candidate": pos_cand,
                        "rel_label": 1,
                        "ans_label": 1,
                        "lex_features": extract_pair_lexical_features(q, pos_cand),
                        "doc_id": doc_id,
                        "split": split,
                        "pair_type": "pos_viquad_span",
                    }
                )
            ans_norm = _norm_key(r["answer"])
            neg_cands = [
                s
                for s in sents
                if len(s) >= 25
                and s != pos_cand
                and (not ans_norm or ans_norm not in _norm_key(s))
            ]
            if neg_cands:
                neg = rng.choice(neg_cands)[:650]
                out.append(
                    {
                        "query": q,
                        "candidate": neg,
                        "rel_label": 0,
                        "ans_label": 0,
                        "lex_features": extract_pair_lexical_features(q, neg),
                        "doc_id": doc_id,
                        "split": split,
                        "pair_type": "neg_viquad_same_ctx",
                    }
                )
    return out


def _build_head3_pairs_from_vimqa(
    rows: Sequence[Dict[str, Any]],
    split: str,
    *,
    max_rows: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """
    Converts ViMQA multi-hop rows into Head 3 pairs:
      - Gold supporting sentences combined (`rel=1, ans=1`, `pos_vimqa_support`)
      - Hard multi-doc distractor paragraphs from the same 10-doc context (`rel=0, ans=0`, `neg_vimqa_distractor`)
        -> directly strengthens multi-doc disambiguation & reduces cross-doc leakage!
    """
    sampled = list(rows)
    rng.shuffle(sampled)
    if max_rows > 0:
        sampled = sampled[:max_rows]

    out: List[Dict[str, Any]] = []
    for r in sampled:
        q = r["question"]
        para_by_title = {p["title"]: p for p in r["paragraphs"]}
        sf_titles = {sf["title"] for sf in r["supporting_facts"]}

        support_sents: List[str] = []
        for sf in r["supporting_facts"]:
            p = para_by_title.get(sf["title"])
            if p and 0 <= sf["sent_id"] < len(p["sentences"]):
                s = p["sentences"][sf["sent_id"]]
                if s and s not in support_sents:
                    support_sents.append(s)

        doc_id = f"vimqa_{split}_{hashlib.md5(r['id'].encode('utf-8')).hexdigest()[:8]}"
        if support_sents:
            pos_cand = _nfc(" ".join(support_sents))[:700]
            if len(pos_cand) >= 20:
                out.append(
                    {
                        "query": q,
                        "candidate": pos_cand,
                        "rel_label": 1,
                        "ans_label": 1,
                        "lex_features": extract_pair_lexical_features(q, pos_cand),
                        "doc_id": doc_id,
                        "split": split,
                        "pair_type": "pos_vimqa_support",
                    }
                )

        distractors = [p for p in r["paragraphs"] if p["title"] not in sf_titles and len(p["text"]) >= 30]
        if distractors:
            rng.shuffle(distractors)
            for d_para in distractors[:2]:
                cand = d_para["text"][:650]
                out.append(
                    {
                        "query": q,
                        "candidate": cand,
                        "rel_label": 0,
                        "ans_label": 0,
                        "lex_features": extract_pair_lexical_features(q, cand),
                        "doc_id": doc_id,
                        "split": split,
                        "pair_type": "neg_vimqa_distractor",
                    }
                )
    return out


def _build_dashboard_val_sample(
    viquad_val: Sequence[Dict[str, Any]],
    vimqa_val: Sequence[Dict[str, Any]],
    sample_size: int = 40,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Exports a compact JSONL sample compatible with the Webapp RAG Evaluation Dashboard."""
    rng = random.Random(seed)
    vq_ans = [r for r in viquad_val if not r["is_impossible"]]
    vq_unans = [r for r in viquad_val if r["is_impossible"]]
    vm_all = list(vimqa_val)
    rng.shuffle(vq_ans)
    rng.shuffle(vq_unans)
    rng.shuffle(vm_all)

    n_vq_ans = min(len(vq_ans), max(1, sample_size // 3))
    n_vq_unans = min(len(vq_unans), max(1, sample_size // 3))
    n_vm = min(len(vm_all), max(1, sample_size - n_vq_ans - n_vq_unans))

    items: List[Dict[str, Any]] = []
    idx = 1
    for r in vq_ans[:n_vq_ans]:
        items.append(
            {
                "id": f"vq_val_{idx:02d}",
                "query": r["question"],
                "bucket": "uit_viquad2_answerable",
                "should_refuse": False,
                "gold_answer": r["answer"],
                "required_facts": [r["answer"]] if len(r["answer"]) <= 80 else [],
            }
        )
        idx += 1
    for r in vq_unans[:n_vq_unans]:
        items.append(
            {
                "id": f"vq_oos_{idx:02d}",
                "query": r["question"],
                "bucket": "uit_viquad2_unanswerable",
                "should_refuse": True,
                "gold_answer": REFUSAL_VI,
                "required_facts": [],
            }
        )
        idx += 1
    for r in vm_all[:n_vm]:
        items.append(
            {
                "id": f"vimqa_{idx:02d}",
                "query": r["question"],
                "bucket": f"vimqa_{r['type'] or 'multihop'}",
                "should_refuse": False,
                "gold_answer": r["answer"],
                "required_facts": [r["answer"]] if len(r["answer"]) <= 80 else [],
            }
        )
        idx += 1
    return items


def prepare_vi_qa_datasets(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    max_head3_viquad_train: int = 4000,
    max_head3_viquad_val: int = 800,
    max_head3_vimqa_train: int = 2500,
    max_head3_vimqa_val: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    exclusions = load_benchmark_exclusions(ROOT)
    blocked = 0

    print(f"[1/4] Loading {UIT_VIQUAD_REPO} (train + validation) from HuggingFace...")
    vq_train_raw = _load_hf_split(UIT_VIQUAD_REPO, "default", "train")
    vq_val_raw = _load_hf_split(UIT_VIQUAD_REPO, "default", "validation")

    print(f"[2/4] Loading {VIMQA_REPO} (default: train + validation) from HuggingFace...")
    vm_train_raw = _load_hf_split(VIMQA_REPO, "default", "train")
    vm_val_raw = _load_hf_split(VIMQA_REPO, "default", "validation")

    # Normalize validation splits first so we can strictly deduplicate train against val!
    vq_val: List[Dict[str, Any]] = []
    val_q_keys: Set[str] = set(exclusions["questions"])
    val_title_keys: Set[str] = set(exclusions["titles"])

    for i, raw in enumerate(vq_val_raw):
        norm = normalize_viquad_row(raw, "validation", i)
        if norm is not None:
            vq_val.append(norm)
            val_q_keys.add(_norm_key(norm["question"]))
            val_title_keys.add(_norm_key(norm["title"]))

    vm_val: List[Dict[str, Any]] = []
    for i, raw in enumerate(vm_val_raw):
        norm = normalize_vimqa_row(raw, "validation", i)
        if norm is not None:
            vm_val.append(norm)
            val_q_keys.add(_norm_key(norm["question"]))

    # Normalize train splits with strict zero-leakage check against val & benchmark exclusions
    vq_train: List[Dict[str, Any]] = []
    for i, raw in enumerate(vq_train_raw):
        norm = normalize_viquad_row(raw, "train", i)
        if norm is None:
            continue
        if _norm_key(norm["question"]) in val_q_keys or _norm_key(norm["title"]) in val_title_keys:
            blocked += 1
            continue
        vq_train.append(norm)

    vm_train: List[Dict[str, Any]] = []
    for i, raw in enumerate(vm_train_raw):
        norm = normalize_vimqa_row(raw, "train", i)
        if norm is None:
            continue
        if _norm_key(norm["question"]) in val_q_keys:
            blocked += 1
            continue
        vm_train.append(norm)

    print(
        f"[3/4] Normalized & leakage-filtered (blocked={blocked}): "
        f"UIT-ViQuAD2.0 train={len(vq_train)} (unans={sum(1 for r in vq_train if r['is_impossible'])}), "
        f"val={len(vq_val)} | ViMQA train={len(vm_train)}, val={len(vm_val)}"
    )

    # Save canonical normalized JSONLs
    _write_jsonl(out_dir / "uit_viquad2_train.jsonl", vq_train)
    _write_jsonl(out_dir / "uit_viquad2_val.jsonl", vq_val)
    _write_jsonl(out_dir / "vimqa_train.jsonl", vm_train)
    _write_jsonl(out_dir / "vimqa_val.jsonl", vm_val)

    # Build Stage 1 (Pretrain streams) & Stage 2 (SFT JSONL)
    vq_sft_tr, vq_pre_tr = _build_viquad_sft_and_streams(vq_train)
    vm_sft_tr, vm_pre_tr = _build_vimqa_sft_and_streams(vm_train)
    _, vq_pre_val = _build_viquad_sft_and_streams(vq_val)
    _, vm_pre_val = _build_vimqa_sft_and_streams(vm_val)

    sft_all = vq_sft_tr + vm_sft_tr
    rng.shuffle(sft_all)
    n_sft = _write_jsonl(out_dir / "vi_qa_sft_train.jsonl", sft_all)

    pre_tr_all = vq_pre_tr + vm_pre_tr
    rng.shuffle(pre_tr_all)
    n_pre_tr = _write_jsonl(out_dir / "vi_qa_pretrain_streams_train.jsonl", pre_tr_all)
    n_pre_val = _write_jsonl(out_dir / "vi_qa_pretrain_streams_val.jsonl", vq_pre_val + vm_pre_val)

    # Build Stage 3 (Unified Encoder Head 3 Sentence Relevance + Refusal pairs)
    h3_train = _build_head3_pairs_from_viquad(
        vq_train, "train", max_rows=max_head3_viquad_train, rng=rng
    ) + _build_head3_pairs_from_vimqa(
        vm_train, "train", max_rows=max_head3_vimqa_train, rng=rng
    )
    h3_val = _build_head3_pairs_from_viquad(
        vq_val, "val", max_rows=max_head3_viquad_val, rng=rng
    ) + _build_head3_pairs_from_vimqa(
        vm_val, "val", max_rows=max_head3_vimqa_val, rng=rng
    )
    rng.shuffle(h3_train)
    rng.shuffle(h3_val)
    n_h3_tr = _write_jsonl(out_dir / "vi_qa_head3_train.jsonl", h3_train)
    n_h3_val = _write_jsonl(out_dir / "vi_qa_head3_val.jsonl", h3_val)

    # Export a ready-to-import dashboard validation sample
    dash_sample = _build_dashboard_val_sample(vq_val, vm_val, sample_size=40, seed=seed)
    n_dash = _write_jsonl(out_dir / "vi_qa_dashboard_val_sample.jsonl", dash_sample)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "sources": [
            {
                "name": "UIT-ViQuAD 2.0",
                "repo_id": UIT_VIQUAD_REPO,
                "url": "https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0",
                "train_rows": len(vq_train),
                "train_answerable": sum(1 for r in vq_train if not r["is_impossible"]),
                "train_unanswerable": sum(1 for r in vq_train if r["is_impossible"]),
                "val_rows": len(vq_val),
                "val_answerable": sum(1 for r in vq_val if not r["is_impossible"]),
                "val_unanswerable": sum(1 for r in vq_val if r["is_impossible"]),
            },
            {
                "name": "ViMQA",
                "repo_id": VIMQA_REPO,
                "url": "https://huggingface.co/datasets/nguyenlab/vimqa",
                "train_rows": len(vm_train),
                "val_rows": len(vm_val),
            },
        ],
        "leakage_audit": {
            "zero_leakage_enforced": True,
            "blocked_train_overlaps": blocked,
            "val_question_registry_size": len(val_q_keys),
            "val_title_registry_size": len(val_title_keys),
        },
        "exports": {
            "vi_qa_pretrain_streams_train.jsonl": n_pre_tr,
            "vi_qa_pretrain_streams_val.jsonl": n_pre_val,
            "vi_qa_sft_train.jsonl": n_sft,
            "vi_qa_head3_train.jsonl": n_h3_tr,
            "vi_qa_head3_val.jsonl": n_h3_val,
            "vi_qa_dashboard_val_sample.jsonl": n_dash,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[4/4] DONE! Exported all files to {out_dir}")
    print(json.dumps(manifest["exports"], indent=2, ensure_ascii=False))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare UIT-ViQuAD2.0 and ViMQA for Struct-HOPE & Unified Heads training.")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--max-head3-viquad-train", type=int, default=4000, help="Max UIT-ViQuAD2.0 train rows converted to Head 3 pairs (0 = all)")
    ap.add_argument("--max-head3-viquad-val", type=int, default=800, help="Max UIT-ViQuAD2.0 val rows converted to Head 3 pairs (0 = all)")
    ap.add_argument("--max-head3-vimqa-train", type=int, default=2500, help="Max ViMQA train rows converted to Head 3 pairs (0 = all)")
    ap.add_argument("--max-head3-vimqa-val", type=int, default=500, help="Max ViMQA val rows converted to Head 3 pairs (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prepare_vi_qa_datasets(
        out_dir=Path(args.out_dir),
        max_head3_viquad_train=args.max_head3_viquad_train,
        max_head3_viquad_val=args.max_head3_viquad_val,
        max_head3_vimqa_train=args.max_head3_vimqa_train,
        max_head3_vimqa_val=args.max_head3_vimqa_val,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
