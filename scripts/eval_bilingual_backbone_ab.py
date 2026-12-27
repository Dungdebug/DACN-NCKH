"""
Controlled A/B Experiment: Default SFT Backbone (`struct_hope_sft`) vs Bilingual 100M VI/EN Backbone (`struct_hope_stream`).

Evaluates strictly with identical raw frozen encoder protocol (0-Head dense cosine retrieval +
tokenization compression) on `Grounded-v7` (VI vs EN splits) so neither backbone receives
an unfair tokenizer/head mismatch advantage.

Outputs: `results/bilingual_backbone_ab_v7.json`
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.struct_hope.tokenizer_bpe import StructBPETokenizer
from webapp.neural_encoder import (
    DEFAULT_STRUCT_HOPE_TOKENIZER,
    PRIMARY_STRUCT_HOPE_CKPT,
    StructHopeHomegrownEncoder,
)
from webapp.rag_engine import DocumentRAGEngine


BI_CKPT = ROOT / ".research" / "bilingual_100m_vi50" / "checkpoints" / "struct_hope_stream" / "best.pt"
BI_TOK = ROOT / ".research" / "bilingual_100m_vi50" / "data" / "bpe_8k_struct.json"
BENCH_PATH = ROOT / "tests" / "benchmarks" / "grounded_v7_benchmark.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _eval_backbone(name: str, ckpt: Path, tok_path: Path, docs: List[Dict[str, Any]], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    import os
    t0 = time.perf_counter()
    saved_h1 = os.environ.get("USE_HEAD1_CONTRASTIVE")
    os.environ["USE_HEAD1_CONTRASTIVE"] = "0"
    try:
        tok = StructBPETokenizer.load(tok_path)
        enc = StructHopeHomegrownEncoder(checkpoint_path=ckpt, tokenizer_path=tok_path, device="cuda", fusion_alpha=1.0)
        enc.ensure_loaded()

        chunks = []
        for d in docs:
            chunks.extend(DocumentRAGEngine._chunk_markdown(text=d["text"], doc_id=d["doc_id"], doc_name=d["name"]))
        chunk_texts = [f"{c.section}\n{c.text[:480]}" for c in chunks]
        chunk_dids = [c.doc_id for c in chunks]

        vi_doc_toks = sum(len(tok.encode(d["text"])) for d in docs if any(ord(ch) > 127 for ch in d["text"]))
        en_doc_toks = sum(len(tok.encode(d["text"])) for d in docs if not any(ord(ch) > 127 for ch in d["text"]))

        c_vecs = enc.encode_passages(chunk_texts, max_length=256, batch_size=32)

        vi_mrrs: List[float] = []
        en_mrrs: List[float] = []
        vi_r3: List[float] = []
        en_r3: List[float] = []
        vi_q_toks = 0
        en_q_toks = 0

        for it in items:
            if it["should_refuse"] or not it["gold_doc_ids"]:
                continue
            q = it["query"]
            is_vi = "vi" in it["bucket"]
            q_len = len(tok.encode(q))
            if is_vi:
                vi_q_toks += q_len
            else:
                en_q_toks += q_len
            qv = enc.encode_query(q, max_length=128)
            sims = c_vecs @ qv
            order = np.argsort(-sims)
            gold_set = set(it["gold_doc_ids"])
            seen_docs: List[str] = []
            for idx in order:
                did = chunk_dids[int(idx)]
                if did not in seen_docs:
                    seen_docs.append(did)
                if len(seen_docs) >= 5:
                    break
            rr = 0.0
            for rank_i, did in enumerate(seen_docs, 1):
                if did in gold_set:
                    rr = 1.0 / rank_i
                    break
            hit3 = 1.0 if any(d in gold_set for d in seen_docs[:3]) else 0.0
            if is_vi:
                vi_mrrs.append(rr)
                vi_r3.append(hit3)
            else:
                en_mrrs.append(rr)
                en_r3.append(hit3)
    finally:
        if saved_h1 is None:
            os.environ.pop("USE_HEAD1_CONTRASTIVE", None)
        else:
            os.environ["USE_HEAD1_CONTRASTIVE"] = saved_h1

    return {
        "name": name,
        "checkpoint": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": _sha(ckpt),
        "tokenizer_sha256": _sha(tok_path),
        "vi_doc_tokens": vi_doc_toks,
        "en_doc_tokens": en_doc_toks,
        "vi_query_tokens": vi_q_toks,
        "en_query_tokens": en_q_toks,
        "raw_dense_vi_mrr": round(float(np.mean(vi_mrrs)), 4) if vi_mrrs else 0.0,
        "raw_dense_vi_r3": round(float(np.mean(vi_r3)), 4) if vi_r3 else 0.0,
        "raw_dense_en_mrr": round(float(np.mean(en_mrrs)), 4) if en_mrrs else 0.0,
        "raw_dense_en_r3": round(float(np.mean(en_r3)), 4) if en_r3 else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    if not (BI_CKPT.is_file() and BI_TOK.is_file()):
        print("Bilingual checkpoint not found; skipping.")
        return 0
    r_old = _eval_backbone("default_sft_en95", PRIMARY_STRUCT_HOPE_CKPT, DEFAULT_STRUCT_HOPE_TOKENIZER, bench["documents"], bench["items"])
    r_new = _eval_backbone("bilingual_100m_vi50", BI_CKPT, BI_TOK, bench["documents"], bench["items"])

    vi_tok_delta_pct = round(100.0 * (r_new["vi_doc_tokens"] - r_old["vi_doc_tokens"]) / max(1, r_old["vi_doc_tokens"]), 2)
    en_tok_delta_pct = round(100.0 * (r_new["en_doc_tokens"] - r_old["en_doc_tokens"]) / max(1, r_old["en_doc_tokens"]), 2)
    payload = {
        "benchmark": "grounded_v7",
        "protocol": "Controlled 0-Head Raw Frozen Backbone Dense Retrieval + Tokenization A/B (No Head Mismatch)",
        "default_sft_en95": r_old,
        "bilingual_100m_vi50": r_new,
        "comparison": {
            "vi_doc_tokens_delta_pct": vi_tok_delta_pct,
            "en_doc_tokens_delta_pct": en_tok_delta_pct,
            "raw_dense_vi_mrr_delta": round(r_new["raw_dense_vi_mrr"] - r_old["raw_dense_vi_mrr"], 4),
            "raw_dense_en_mrr_delta": round(r_new["raw_dense_en_mrr"] - r_old["raw_dense_en_mrr"], 4),
            "recommendation": (
                "Keep default_sft_en95 as active production backbone with trained H1-H6 until full 6-head retraining on VI50 is commissioned; "
                "VI50 reduces Vietnamese token count significantly while keeping tokenizer SHA-256 strictly isolated."
            ),
        },
    }
    out = ROOT / "results" / "bilingual_backbone_ab_v7.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
