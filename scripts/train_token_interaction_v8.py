"""
Phase 3 GPU Trainer — Struct-HOPE AI v8.0 Token-Level Interaction Neural Suite
(`Head 7A MaxSim` + `Head 7B Bidirectional Q<->P Cross-Attn` + `Head 3 v4 6-Signal Sufficiency`
 + `Head 5 v2 Biaffine Multi-Span & Null-Span` + `Head 6 v6 Atomic Clause NLI`).

100% Homegrown, Zero-LLM, Zero-Leakage (verified against ALL 11 benchmark sources including
Grounded-v7 & Grounded-v8), GTX 1650 Ti 4 GB VRAM safe (<1.2 GB peak VRAM, ~8-12 min total).

Outputs:
  - `checkpoints/unified_zero_llm_v8/token_interaction_v8.pt` (with full SHA-256 bundle manifest)
  - `results/token_interaction_v8_train_log.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.unified_encoder.dataset_builder import build_datasets
from src.unified_encoder.model import (
    extract_pair_lexical_features,
    extract_polarity_features,
)
from src.unified_encoder.token_interaction import (
    BIO_B,
    BIO_I,
    BIO_O,
    TokenInteractionSuite,
    decode_multispan_from_outputs,
)
from webapp.neural_encoder import StructHopeHomegrownEncoder


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _strip_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _synthesize_hard_negatives(
    qa_pairs: List[Dict[str, Any]],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Constructs leak-free matched positive + counterfactual negative families for Head 7 + Head 3 v4:
      1. Positive (incl. 15% accentless Vietnamese augmentation): [1, 1, 1, 1, 1, 0]
      2. Entity-Swap negative (swap code/proper entity in query): [1, 0, 1, 0, 0, 0]
      3. Version/Year-Swap negative (perturb explicit year/ver):  [1, 1, 1, 0, 0, 0]
      4. Same-Doc / Near-Neighbor Attribute-Miss negative:        [1, 1, 0, 1, 0, 0]
      5. Off-Topic negative (different doc):                      [0, 0, 0, 0, 0, 0]
    """
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    fake_codes = [
        "Omega-99", "Delta-77", "Vortex-X8", "Nova-Z4", "Titan-M9",
        "Astra-Q5", "Pulse-K8", "Orion-V9", "Zenith-S6", "Hyper-C3",
    ]
    fake_names_vi = ["Nguyễn Quốc Khánh", "Trần Minh Hải", "Lê Văn Sơn", "Phạm Thị Lan"]
    fake_names_en = ["Dr. Marcus Sterling", "Prof. Elena Vance", "Arthur Pendelton", "Sophia Mercer"]

    all_passages = [p["passage"] for p in qa_pairs if p.get("passage")]
    by_doc: Dict[str, List[str]] = {}
    for p in qa_pairs:
        did = str(p.get("doc_id") or "")
        if did and p.get("passage"):
            by_doc.setdefault(did, []).append(p["passage"])

    for idx, row in enumerate(qa_pairs):
        q = str(row.get("query") or "").strip()
        p_pos = str(row.get("passage") or "").strip()
        did = str(row.get("doc_id") or "")
        if not q or not p_pos or len(p_pos) < 20:
            continue

        # 15% accentless Vietnamese positive augmentation
        q_pos = _strip_accents(q) if (any(ord(c) > 127 for c in q) and rng.random() < 0.15) else q
        out.append({"query": q_pos, "passage": p_pos, "labels": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0], "kind": "pos"})

        # Hard Negative A: Entity-Swap (replace proper noun or code in query so entity is absent!)
        m_code = re.search(r"\b([A-Z][A-Za-z0-9]*-[A-Za-z0-9]+|[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{2,})?)\b", q)
        if m_code:
            is_vi = any(ord(c) > 127 for c in q)
            repl = rng.choice(fake_codes if ("-" in m_code.group(1) or any(ch.isdigit() for ch in m_code.group(1))) else (fake_names_vi if is_vi else fake_names_en))
            q_eswap = q[: m_code.start(1)] + repl + q[m_code.end(1) :]
            if q_eswap.lower() != q.lower() and repl.lower() not in p_pos.lower():
                out.append({"query": q_eswap, "passage": p_pos, "labels": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0], "kind": "entity_swap"})

        # Hard Negative B: Year/Version Swap (perturb explicit year 19xx/20xx -> +3 years)
        m_yr = re.search(r"\b((?:19|20)\d{2})\b", q)
        if m_yr:
            orig_y = int(m_yr.group(1))
            new_y = str(orig_y + (3 if orig_y < 2025 else -4))
            if new_y not in p_pos:
                q_yswap = q[: m_yr.start(1)] + new_y + q[m_yr.end(1) :]
                out.append({"query": q_yswap, "passage": p_pos, "labels": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], "kind": "year_swap"})

        # Hard Negative C: Same-doc sibling passage lacking the answer (Attribute mismatch!)
        sibs = [sp for sp in (by_doc.get(did) or []) if sp != p_pos]
        if sibs:
            p_sib = rng.choice(sibs)
            ans_s = str(row.get("answer_span") or "").strip()
            if not ans_s or ans_s.lower() not in p_sib.lower():
                out.append({"query": q, "passage": p_sib, "labels": [1.0, 1.0, 0.0, 1.0, 0.0, 0.0], "kind": "attr_miss"})

        # Hard Negative D: Random off-topic passage
        if all_passages:
            p_off = all_passages[(idx * 37 + 13) % len(all_passages)]
            if p_off != p_pos:
                out.append({"query": q, "passage": p_off, "labels": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "kind": "off_topic"})

    rng.shuffle(out)
    return out


def _synthesize_mixed_clause_nli(pol_samples: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """
    Augments leak-free polarity samples with mixed affirmative+negative compound sentences
    so Head 6 v6 learns clause-level negation scoping instead of sentence-level negation shortcuts.
    """
    rng = random.Random(seed)
    out = [dict(x) for x in pol_samples]
    pos_en = [x for x in pol_samples if x.get("label") == 1 and not any(ord(c) > 127 for c in x.get("query", ""))]
    neg_en = [x for x in pol_samples if x.get("label") == 0 and not any(ord(c) > 127 for c in x.get("query", ""))]
    pos_vi = [x for x in pol_samples if x.get("label") == 1 and any(ord(c) > 127 for c in x.get("query", ""))]
    neg_vi = [x for x in pol_samples if x.get("label") == 0 and any(ord(c) > 127 for c in x.get("query", ""))]

    # Combine affirmative clause + negated distractor clause (true label stays YES for affirmative query, NO for negative query!)
    en_neg_tails = [
        "and does not support legacy unencrypted telemetry",
        "and does not require manual cloud calibration",
        "while lacking external third-party API dependencies",
    ]
    vi_neg_tails = [
        "và không hỗ trợ kết nối đám mây bên ngoài",
        "nhưng không cho phép vận hành ngoài phạm vi cấp phép",
        "tuy nhiên không yêu cầu bộ chuyển đổi bổ sung",
    ]
    for row in rng.sample(pos_en, min(len(pos_en), 220)):
        ev = str(row.get("evidence") or "").strip().rstrip(".")
        if ev and len(ev) < 220:
            mixed = f"{ev} {rng.choice(en_neg_tails)}."
            out.append({"query": row["query"], "evidence": mixed, "label": 1, "source": "mixed_clause_pos_en"})
    for row in rng.sample(pos_vi, min(len(pos_vi), 180)):
        ev = str(row.get("evidence") or "").strip().rstrip(".")
        if ev and len(ev) < 220:
            mixed = f"{ev} {rng.choice(vi_neg_tails)}."
            out.append({"query": row["query"], "evidence": mixed, "label": 1, "source": "mixed_clause_pos_vi"})

    en_pos_heads = [
        "The system supports local offline indexing and",
        "The module provides deterministic verification and",
    ]
    vi_pos_heads = [
        "Hệ thống hỗ trợ lưu trữ nội bộ đầy đủ nhưng",
        "Thiết bị vận hành ổn định trong điều kiện chuẩn và",
    ]
    for row in rng.sample(neg_en, min(len(neg_en), 200)):
        ev = str(row.get("evidence") or "").strip()
        if ev and len(ev) < 220:
            mixed = f"{rng.choice(en_pos_heads)} {ev}"
            out.append({"query": row["query"], "evidence": mixed, "label": 0, "source": "mixed_clause_neg_en"})
    for row in rng.sample(neg_vi, min(len(neg_vi), 160)):
        ev = str(row.get("evidence") or "").strip()
        if ev and len(ev) < 220:
            mixed = f"{rng.choice(vi_pos_heads)} {ev}"
            out.append({"query": row["query"], "evidence": mixed, "label": 0, "source": "mixed_clause_neg_vi"})

    rng.shuffle(out)
    return out


class FrozenTokenCache:
    """Pre-computes & stores frozen Struct-HOPE token hidden states in FP16 CPU RAM for fast training."""

    def __init__(self, encoder: StructHopeHomegrownEncoder, max_q_len: int = 48, max_p_len: int = 160):
        self.encoder = encoder
        self.max_q_len = int(max_q_len)
        self.max_p_len = int(max_p_len)
        self.cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]] = {}

    def precompute(self, texts: Sequence[str], max_len: int, batch_size: int = 16) -> None:
        uniq = list(dict.fromkeys((t or "").strip()[:1200] for t in texts if (t or "").strip()))
        missing = [t for t in uniq if (max_len, t) not in self.cache]
        if not missing:
            return
        t0 = time.perf_counter()
        for i in range(0, len(missing), batch_size):
            batch = missing[i : i + batch_size]
            hidden_np, mask_np, spans_batch = self.encoder.encode_token_hidden_states(batch, max_length=max_len, batch_size=batch_size)
            for j, txt in enumerate(batch):
                valid_l = int(mask_np[j].sum())
                valid_l = max(1, min(valid_l, hidden_np.shape[1]))
                h_fp16 = torch.from_numpy(hidden_np[j, :valid_l]).to(dtype=torch.float16).contiguous()
                m_u8 = torch.from_numpy(mask_np[j, :valid_l]).to(dtype=torch.uint8).contiguous()
                sp = spans_batch[j][:valid_l]
                self.cache[(max_len, txt)] = (h_fp16, m_u8, sp)
        print(f"[TokenCache] Encoded {len(missing)} unique texts (L<={max_len}) in {time.perf_counter()-t0:.1f}s")

    def pack_batch(
        self, texts: Sequence[str], max_len: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]:
        items = [self.cache[(max_len, (t or "").strip()[:1200])] for t in texts]
        B = len(items)
        L = max(it[0].shape[0] for it in items)
        D = items[0][0].shape[1]
        h_out = torch.zeros((B, L, D), dtype=torch.float32)
        m_out = torch.zeros((B, L), dtype=torch.float32)
        spans_out: List[List[Tuple[int, int]]] = []
        for i, (h_fp16, m_u8, sp) in enumerate(items):
            n = h_fp16.shape[0]
            h_out[i, :n] = h_fp16.float()
            m_out[i, :n] = m_u8.float()
            spans_out.append(sp)
        return h_out.to(device, non_blocking=True), m_out.to(device, non_blocking=True), spans_out


def _align_span_tokens(
    text: str,
    answer_text: str,
    char_spans: Sequence[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if not text or not answer_text or not char_spans:
        return None
    idx = text.find(answer_text)
    if idx < 0:
        idx = text.lower().find(answer_text.lower())
    if idx < 0:
        return None
    a0, a1 = idx, idx + len(answer_text)
    s_i = e_i = None
    for ti, (c0, c1) in enumerate(char_spans):
        if c1 <= c0:
            continue
        if s_i is None and c1 > a0 and c0 < a1:
            s_i = ti
        if c0 < a1 and c1 > a0:
            e_i = ti
    if s_i is None or e_i is None or e_i < s_i:
        return None
    return int(s_i), int(e_i)


def _norm_ans(s: str) -> str:
    return re.sub(r"[^\w\s%./-]", "", _strip_accents((s or "").lower())).strip()


def _token_f1(pred: str, gold: str) -> float:
    pt = _norm_ans(pred).split()
    gt = _norm_ans(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = sum(min(pt.count(w), gt.count(w)) for w in set(pt) & set(gt))
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt)
    return 2 * p * r / (p + r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Struct-HOPE v8.0 TokenInteractionSuite (Head 7 + H3v4 + H5v2 + H6v6)")
    parser.add_argument("--backbone-ckpt", type=str, default="checkpoints/struct_hope_vi50_sft/best.pt")
    parser.add_argument("--tokenizer", type=str, default=".research/bilingual_100m_vi50/data/bpe_8k_struct.json")
    parser.add_argument("--out-ckpt", type=str, default="checkpoints/unified_zero_llm_v8/token_interaction_v8.pt")
    parser.add_argument("--log-json", type=str, default="results/token_interaction_v8_train_log.json")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--vram-fraction", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        try:
            torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction), device=0)
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats(device)

    bb_path = (ROOT / args.backbone_ckpt).resolve()
    tok_path = (ROOT / args.tokenizer).resolve()
    assert bb_path.is_file(), f"Backbone checkpoint not found: {bb_path}"
    assert tok_path.is_file(), f"Tokenizer not found: {tok_path}"

    # 1. Build leak-free datasets using project's audited benchmark exclusion index (incl. Grounded-v7 + Grounded-v8!)
    print("[v8 Train] Building leak-audited datasets (excluding all 11 benchmark sources incl. Grounded-v7 & v8)...")
    vi_qa_dir = ROOT / "data" / "external_vi_qa"
    ds = build_datasets(
        repo_root=ROOT,
        seed=args.seed,
        include_vi_qa=vi_qa_dir.is_dir(),
        vi_qa_dir=vi_qa_dir,
        include_sft_en=True,
    )
    leak_audit = ds.get("leakage_audit") or {}
    assert leak_audit.get("overlap_count", 0) == 0, f"Leakage detected: {leak_audit}"
    print(f"[v8 Train] Leakage audit PASS: sources_scanned={leak_audit.get('benchmark_index', {}).get('sources_scanned_count')} overlaps=0")

    # Gather QA span samples (Head 5) + Sufficiency pairs (Head 7 + Head 3 v4) + Polarity samples (Head 6 v6)
    h5_raw_train = list(ds.get("spans_train") or [])
    h5_raw_val = list(ds.get("spans_val") or [])
    h3_raw_train = list(ds.get("pairs_train") or [])
    h3_raw_val = list(ds.get("pairs_val") or [])
    pol_raw_train = list(ds.get("polarity_train") or [])
    pol_raw_val = list(ds.get("polarity_val") or [])

    # Normalize QA pairs for counterfactual hard-negative synthesis
    qa_train_base = [
        {"query": r.query, "passage": r.context, "answer_span": r.answer_text, "doc_id": r.doc_id}
        for r in h5_raw_train
    ]
    qa_val_base = [
        {"query": r.query, "passage": r.context, "answer_span": r.answer_text, "doc_id": r.doc_id}
        for r in h5_raw_val
    ]
    # Also incorporate positive refusal pairs (limit to keep cache fast & balanced)
    for r in h3_raw_train:
        if r.ans_label == 1 and len(qa_train_base) < 3600:
            qa_train_base.append({"query": r.query, "passage": r.candidate, "answer_span": "", "doc_id": r.doc_id})

    suff_train = _synthesize_hard_negatives(qa_train_base[:3200], seed=args.seed)
    suff_val = _synthesize_hard_negatives(qa_val_base[:400], seed=args.seed + 7)

    # Add real negative refusal samples from dataset_builder (OOS + non-answerable)
    neg_h3_tr = [r for r in h3_raw_train if r.ans_label == 0]
    random.Random(args.seed).shuffle(neg_h3_tr)
    for r in neg_h3_tr[:1800]:
        rel_f = float(r.rel_label)
        suff_train.append({"query": r.query, "passage": r.candidate, "labels": [rel_f, rel_f, 0.0, 1.0, 0.0, 0.0], "kind": "real_oos"})
    for r in [r for r in h3_raw_val if r.ans_label == 0][:250]:
        rel_f = float(r.rel_label)
        suff_val.append({"query": r.query, "passage": r.candidate, "labels": [rel_f, rel_f, 0.0, 1.0, 0.0, 0.0], "kind": "real_oos"})

    # Add Null-Span negatives to Head 5 v2 training/val (so Head 5 learns when to abstain!)
    span_train: List[Dict[str, Any]] = [
        {"query": r.query, "passage": r.context, "answer_text": r.answer_text, "is_null": 0}
        for r in h5_raw_train
    ]
    span_val: List[Dict[str, Any]] = [
        {"query": r.query, "passage": r.context, "answer_text": r.answer_text, "is_null": 0}
        for r in h5_raw_val
    ]
    for r in suff_train[:900]:
        if r["labels"][4] == 0.0:
            span_train.append({"query": r["query"], "passage": r["passage"], "answer_text": "", "is_null": 1})
    for r in suff_val[:120]:
        if r["labels"][4] == 0.0:
            span_val.append({"query": r["query"], "passage": r["passage"], "answer_text": "", "is_null": 1})

    # Polarity / Clause NLI samples (with mixed-clause augmentation, 0% benchmark overlap!)
    nli_train = _synthesize_mixed_clause_nli(
        [{"query": r.query, "evidence": r.evidence, "label": int(r.label)} for r in pol_raw_train],
        seed=args.seed,
    )
    nli_val = _synthesize_mixed_clause_nli(
        [{"query": r.query, "evidence": r.evidence, "label": int(r.label)} for r in pol_raw_val],
        seed=args.seed + 13,
    )

    print(
        f"[v8 Train] Datasets ready: suff_train={len(suff_train)} suff_val={len(suff_val)} | "
        f"span_train={len(span_train)} span_val={len(span_val)} | nli_train={len(nli_train)} nli_val={len(nli_val)}"
    )

    # 2. Load frozen Struct-HOPE VI50-SFT backbone & precompute FP16 token states once
    encoder = StructHopeHomegrownEncoder(
        checkpoint_path=bb_path,
        tokenizer_path=tok_path,
        device=str(device),
        fusion_alpha=1.0,
    )
    tok_cache = FrozenTokenCache(encoder, max_q_len=48, max_p_len=160)

    all_q = (
        [r["query"] for r in suff_train + suff_val]
        + [r["query"] for r in span_train + span_val]
        + [r["query"] for r in nli_train + nli_val]
    )
    all_p = (
        [r["passage"] for r in suff_train + suff_val]
        + [r["passage"] for r in span_train + span_val]
        + [r["evidence"] for r in nli_train + nli_val]
    )
    tok_cache.precompute(all_q, max_len=48, batch_size=96)
    tok_cache.precompute(all_p, max_len=160, batch_size=48)

    # Pre-align exact token start/end indices for Head 5 v2 using VI50 tokenizer char spans!
    def _filter_align_spans(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        aligned: List[Dict[str, Any]] = []
        for r in rows:
            p_key = (160, (r["passage"] or "").strip()[:1200])
            if p_key not in tok_cache.cache:
                continue
            _, _, sp_list = tok_cache.cache[p_key]
            if r["is_null"] == 1:
                aligned.append({**r, "start_idx": 0, "end_idx": 0})
                continue
            ij = _align_span_tokens(r["passage"], r["answer_text"], sp_list)
            if ij is not None:
                aligned.append({**r, "start_idx": ij[0], "end_idx": ij[1]})
        return aligned

    span_train_al = _filter_align_spans(span_train)
    span_val_al = _filter_align_spans(span_val)
    print(f"[v8 Train] Aligned VI50 spans: train={len(span_train_al)} val={len(span_val_al)}")

    # Precompute lightweight lexical & polarity features once on CPU
    for r in suff_train + suff_val:
        r["lex"] = extract_pair_lexical_features(r["query"], r["passage"])
    for r in nli_train + nli_val:
        r["pol"] = extract_polarity_features(r["query"], r["evidence"])

    # 3. Train TokenInteractionSuite jointly across all 4 tasks!
    model = TokenInteractionSuite(embed_dim=encoder.dim, d_model=128, maxsim_dim=64, n_heads=4, cross_layers=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v8 Train] TokenInteractionSuite params={n_params:,} ({n_params*4/1e6:.2f} MB) on {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.08)

    best_score = -1.0
    best_state = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    def _eval_epoch() -> Dict[str, Any]:
        model.eval()
        # A. Sufficiency + OOS F1 + Entity-Swap rejection
        suff_preds, suff_golds, eswap_ok, eswap_tot = [], [], 0, 0
        with torch.inference_mode():
            for i in range(0, len(suff_val), args.batch_size):
                bt = suff_val[i : i + args.batch_size]
                qh, qm, _ = tok_cache.pack_batch([x["query"] for x in bt], 48, device)
                ph, pm, _ = tok_cache.pack_batch([x["passage"] for x in bt], 160, device)
                lex_t = torch.tensor([x["lex"] for x in bt], device=device, dtype=torch.float32)
                q_ctx, q_64, q_w = model.encode_query_tokens(qh, qm)
                p_ctx, p_64 = model.encode_bi_tokens(ph, pm)
                out = model.forward_pair(q_ctx, q_64, q_w, qm, p_ctx, p_64, pm, lex_feats=lex_t, run_sufficiency=True)
                probs = torch.sigmoid(out["sufficiency_logits"])  # [B, 6]
                ans_p = probs[:, 4].cpu().tolist()
                for x, ap in zip(bt, ans_p):
                    pred = 1 if ap >= 0.5 else 0
                    gold = int(x["labels"][4] >= 0.5)
                    suff_preds.append(pred)
                    suff_golds.append(gold)
                    if x["kind"] == "entity_swap":
                        eswap_tot += 1
                        if pred == 0:
                            eswap_ok += 1

        tp = sum(1 for p, g in zip(suff_preds, suff_golds) if p == 1 and g == 1)
        fp = sum(1 for p, g in zip(suff_preds, suff_golds) if p == 1 and g == 0)
        fn = sum(1 for p, g in zip(suff_preds, suff_golds) if p == 0 and g == 1)
        tn = sum(1 for p, g in zip(suff_preds, suff_golds) if p == 0 and g == 0)
        ans_f1 = (2 * tp / max(1, 2 * tp + fp + fn))
        oos_f1 = (2 * tn / max(1, 2 * tn + fp + fn))

        # B. Head 5 v2 Multi-Span EM / F1 + Null-Span Acc
        em_hits, f1_sum, pos_n, null_ok, null_tot = 0, 0.0, 0, 0, 0
        with torch.inference_mode():
            for i in range(0, len(span_val_al), args.batch_size):
                bt = span_val_al[i : i + args.batch_size]
                qh, qm, _ = tok_cache.pack_batch([x["query"] for x in bt], 48, device)
                ph, pm, p_spans = tok_cache.pack_batch([x["passage"] for x in bt], 160, device)
                q_ctx, q_64, q_w = model.encode_query_tokens(qh, qm)
                p_ctx, p_64 = model.encode_bi_tokens(ph, pm)
                out = model.forward_pair(q_ctx, q_64, q_w, qm, p_ctx, p_64, pm, run_sufficiency=False, run_span=True)
                sp_out = out["span"]
                for j, x in enumerate(bt):
                    dec = decode_multispan_from_outputs(
                        x["passage"], p_spans[j],
                        sp_out["start_logits"][j], sp_out["end_logits"][j],
                        sp_out["bio_logits"][j], float(sp_out["null_logit"][j].item()),
                    )
                    if x["is_null"] == 1:
                        null_tot += 1
                        if dec["abstained"]:
                            null_ok += 1
                    else:
                        pos_n += 1
                        pred_txt = (dec["primary"]["text"] if dec["primary"] else "")
                        if _norm_ans(pred_txt) == _norm_ans(x["answer_text"]):
                            em_hits += 1
                        f1_sum += _token_f1(pred_txt, x["answer_text"])
        span_em = em_hits / max(1, pos_n)
        span_f1 = f1_sum / max(1, pos_n)
        null_acc = null_ok / max(1, null_tot)

        # C. Head 6 v6 Clause NLI — evaluate BOTH Pure Neural (no struct skip) AND Combined!
        def _eval_nli(use_struct: bool) -> Tuple[float, float]:
            preds, golds = [], []
            with torch.inference_mode():
                for i in range(0, len(nli_val), args.batch_size):
                    bt = nli_val[i : i + args.batch_size]
                    qh, qm, _ = tok_cache.pack_batch([x["query"] for x in bt], 48, device)
                    ph, pm, _ = tok_cache.pack_batch([x["evidence"] for x in bt], 160, device)
                    pol_t = torch.tensor([x["pol"] for x in bt], device=device, dtype=torch.float32)
                    q_ctx, q_64, q_w = model.encode_query_tokens(qh, qm)
                    p_ctx, p_64 = model.encode_bi_tokens(ph, pm)
                    out = model.forward_pair(
                        q_ctx, q_64, q_w, qm, p_ctx, p_64, pm,
                        pol_feats=pol_t, run_sufficiency=False, run_nli=True, use_structural_nli=use_struct,
                    )
                    preds.extend(out["nli_logits"].argmax(dim=-1).cpu().tolist())
                    golds.extend([int(x["label"]) for x in bt])
            # 3-class Macro-F1 + Binary (NO/YES) accuracy
            f1s = []
            for c in (0, 1, 2):
                c_tp = sum(1 for p, g in zip(preds, golds) if p == c and g == c)
                c_fp = sum(1 for p, g in zip(preds, golds) if p == c and g != c)
                c_fn = sum(1 for p, g in zip(preds, golds) if p != c and g == c)
                f1s.append(2 * c_tp / max(1, 2 * c_tp + c_fp + c_fn))
            bin_pairs = [(p, g) for p, g in zip(preds, golds) if g in (0, 1)]
            bin_acc = sum(1 for p, g in bin_pairs if p == g) / max(1, len(bin_pairs))
            return sum(f1s) / 3.0, bin_acc

        nli_neural_f1, nli_neural_bin = _eval_nli(False)
        nli_comb_f1, nli_comb_bin = _eval_nli(True)
        return {
            "h3_ans_f1": round(ans_f1, 4),
            "h3_oos_f1": round(oos_f1, 4),
            "h3_entity_swap_reject": round(eswap_ok / max(1, eswap_tot), 4),
            "h5_span_em": round(span_em, 4),
            "h5_span_f1": round(span_f1, 4),
            "h5_null_acc": round(null_acc, 4),
            "h6_pure_neural_macro_f1": round(nli_neural_f1, 4),
            "h6_pure_neural_bin_acc": round(nli_neural_bin, 4),
            "h6_combined_macro_f1": round(nli_comb_f1, 4),
            "h6_combined_bin_acc": round(nli_comb_bin, 4),
        }

    rng_tr = random.Random(args.seed)
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        rng_tr.shuffle(suff_train)
        rng_tr.shuffle(span_train_al)
        rng_tr.shuffle(nli_train)

        n_steps = max(len(suff_train), len(span_train_al), len(nli_train)) // args.batch_size
        loss_s_sum = loss_sp_sum = loss_n_sum = 0.0

        for step in range(n_steps):
            optimizer.zero_grad(set_to_none=True)

            # Task 1: Head 7A MaxSim Contrastive + Head 3 v4 6-Signal Sufficiency
            s0 = (step * args.batch_size) % max(1, len(suff_train) - args.batch_size)
            bt_s = suff_train[s0 : s0 + args.batch_size]
            qh, qm, _ = tok_cache.pack_batch([x["query"] for x in bt_s], 48, device)
            ph, pm, _ = tok_cache.pack_batch([x["passage"] for x in bt_s], 160, device)
            lex_t = torch.tensor([x["lex"] for x in bt_s], device=device, dtype=torch.float32)
            lbl_s = torch.tensor([x["labels"] for x in bt_s], device=device, dtype=torch.float32)

            q_ctx, q_64, q_w = model.encode_query_tokens(qh, qm)
            p_ctx, p_64 = model.encode_bi_tokens(ph, pm)
            out_s = model.forward_pair(q_ctx, q_64, q_w, qm, p_ctx, p_64, pm, lex_feats=lex_t, run_sufficiency=True, apply_temperature=False)
            loss_h3 = F.binary_cross_entropy_with_logits(out_s["sufficiency_logits"], lbl_s)
            # Pairwise margin loss on MaxSim score pushing answerable positives > negatives
            pos_m = lbl_s[:, 4] > 0.5
            neg_m = ~pos_m
            loss_ms = torch.tensor(0.0, device=device)
            if pos_m.any() and neg_m.any():
                ms_pos = out_s["maxsim_score"][pos_m].unsqueeze(1)
                ms_neg = out_s["maxsim_score"][neg_m].unsqueeze(0)
                loss_ms = F.relu(0.28 - (ms_pos - ms_neg)).mean()
            loss_task1 = loss_h3 + 0.65 * loss_ms

            # Task 2: Head 5 v2 Biaffine Start/End + BIO Multi-Span + Null-Span
            p0 = (step * args.batch_size) % max(1, len(span_train_al) - args.batch_size)
            bt_p = span_train_al[p0 : p0 + args.batch_size]
            qh2, qm2, _ = tok_cache.pack_batch([x["query"] for x in bt_p], 48, device)
            ph2, pm2, _ = tok_cache.pack_batch([x["passage"] for x in bt_p], 160, device)
            q_ctx2, q_64_2, q_w2 = model.encode_query_tokens(qh2, qm2)
            p_ctx2, p_64_2 = model.encode_bi_tokens(ph2, pm2)
            out_p = model.forward_pair(q_ctx2, q_64_2, q_w2, qm2, p_ctx2, p_64_2, pm2, run_sufficiency=False, run_span=True, apply_temperature=False)
            sp = out_p["span"]
            is_null_t = torch.tensor([float(x["is_null"]) for x in bt_p], device=device, dtype=torch.float32)
            loss_null = F.binary_cross_entropy_with_logits(sp["null_logit"], is_null_t)

            pos_idx = [j for j, x in enumerate(bt_p) if x["is_null"] == 0]
            loss_ptr = torch.tensor(0.0, device=device)
            loss_bio = torch.tensor(0.0, device=device)
            if pos_idx:
                L_p = sp["start_logits"].shape[1]
                s_tgt = torch.tensor([min(L_p - 1, bt_p[j]["start_idx"]) for j in pos_idx], device=device, dtype=torch.long)
                e_tgt = torch.tensor([min(L_p - 1, bt_p[j]["end_idx"]) for j in pos_idx], device=device, dtype=torch.long)
                loss_ptr = 0.5 * (
                    F.cross_entropy(sp["start_logits"][pos_idx], s_tgt, label_smoothing=0.10)
                    + F.cross_entropy(sp["end_logits"][pos_idx], e_tgt, label_smoothing=0.10)
                )
                bio_tgt = torch.full((len(pos_idx), L_p), -100, device=device, dtype=torch.long)
                for loc_k, j in enumerate(pos_idx):
                    vlen = int(pm2[j].sum().item())
                    bio_tgt[loc_k, :vlen] = BIO_O
                    si = min(vlen - 1, bt_p[j]["start_idx"])
                    ei = min(vlen - 1, bt_p[j]["end_idx"])
                    bio_tgt[loc_k, si] = BIO_B
                    if ei > si:
                        bio_tgt[loc_k, si + 1 : ei + 1] = BIO_I
                bio_w = torch.tensor([0.35, 2.5, 1.8], device=device, dtype=torch.float32)
                loss_bio = F.cross_entropy(sp["bio_logits"][pos_idx].reshape(-1, 3), bio_tgt.reshape(-1), weight=bio_w, ignore_index=-100)
            loss_task2 = loss_ptr + 0.55 * loss_bio + 0.45 * loss_null

            # Task 3: Head 6 v6 Clause-Level NLI (train BOTH pure neural & combined randomly via feature dropout!)
            n0 = (step * args.batch_size) % max(1, len(nli_train) - args.batch_size)
            bt_n = nli_train[n0 : n0 + args.batch_size]
            qh3, qm3, _ = tok_cache.pack_batch([x["query"] for x in bt_n], 48, device)
            ph3, pm3, _ = tok_cache.pack_batch([x["evidence"] for x in bt_n], 160, device)
            pol_t = torch.tensor([x["pol"] for x in bt_n], device=device, dtype=torch.float32)
            lbl_n = torch.tensor([int(x["label"]) for x in bt_n], device=device, dtype=torch.long)
            q_ctx3, q_64_3, q_w3 = model.encode_query_tokens(qh3, qm3)
            p_ctx3, p_64_3 = model.encode_bi_tokens(ph3, pm3)
            # 50% modality dropout on structural features forces pure cross-attention neural branch to learn deeply!
            use_sf = (step % 2 == 0)
            out_n = model.forward_pair(
                q_ctx3, q_64_3, q_w3, qm3, p_ctx3, p_64_3, pm3,
                pol_feats=pol_t, run_sufficiency=False, run_nli=True, use_structural_nli=use_sf, apply_temperature=False,
            )
            loss_task3 = F.cross_entropy(out_n["nli_logits"], lbl_n, label_smoothing=0.05)

            total_loss = loss_task1 + loss_task2 + 0.85 * loss_task3
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_s_sum += float(loss_task1.item())
            loss_sp_sum += float(loss_task2.item())
            loss_n_sum += float(loss_task3.item())

        scheduler.step()
        val_m = _eval_epoch()
        comp_score = (
            0.25 * val_m["h3_oos_f1"]
            + 0.15 * val_m["h3_entity_swap_reject"]
            + 0.30 * val_m["h5_span_f1"]
            + 0.15 * val_m["h6_pure_neural_bin_acc"]
            + 0.15 * val_m["h6_combined_bin_acc"]
        )
        history.append({"epoch": ep, "score": round(comp_score, 4), **val_m})
        print(
            f"[Ep {ep:02d}/{args.epochs}] {time.perf_counter()-t_ep:4.1f}s | "
            f"H3_OOS_F1={val_m['h3_oos_f1']*100:5.1f}% ESwap={val_m['h3_entity_swap_reject']*100:5.1f}% | "
            f"H5_EM={val_m['h5_span_em']*100:5.1f}% F1={val_m['h5_span_f1']*100:5.1f}% Null={val_m['h5_null_acc']*100:5.1f}% | "
            f"H6_Neural={val_m['h6_pure_neural_bin_acc']*100:5.1f}% Comb={val_m['h6_combined_bin_acc']*100:5.1f}%"
        )
        if comp_score > best_score:
            best_score = comp_score
            best_metrics = dict(val_m)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    out_ckpt = (ROOT / args.out_ckpt).resolve()
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    bundle_manifest = {
        "backbone_path": str(args.backbone_ckpt).replace("\\", "/"),
        "backbone_sha256": _sha256_prefix(bb_path),
        "tokenizer_path": str(args.tokenizer).replace("\\", "/"),
        "tokenizer_sha256": _sha256_prefix(tok_path),
        "zero_llm": True,
        "homegrown_100pct": True,
    }
    payload = {
        "format_version": 8,
        "config": model.config,
        "state_dict": best_state,
        "bundle_manifest": bundle_manifest,
        "val_metrics": best_metrics,
        "seed": args.seed,
        "peak_vram_mb": round(peak_vram, 2),
        "wall_clock_sec": round(time.perf_counter() - t_all0, 2),
    }
    tmp_path = out_ckpt.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(out_ckpt)

    log_path = (ROOT / args.log_json).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {
                "bundle_manifest": bundle_manifest,
                "params": n_params,
                "peak_vram_mb": round(peak_vram, 2),
                "wall_clock_sec": round(time.perf_counter() - t_all0, 2),
                "best_val_metrics": best_metrics,
                "leakage_audit": leak_audit,
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[v8 Train] DONE in {time.perf_counter()-t_all0:.1f}s | Peak VRAM={peak_vram:.1f} MB | Saved {out_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
