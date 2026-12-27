"""
Controlled Head-to-Head RAG Evaluation & Dataset Manager for Struct-HOPE DocChat.

Supports:
- Selecting built-in datasets (e.g. `tests/benchmarks/vi_rag_6bucket_gold.jsonl`) or adding
  manual JSON / JSONL datasets persisted under `webapp/data/rag_eval/datasets/`.
- Running fair head-to-head comparisons between an Original (Baseline) configuration and an
  Improved configuration on the EXACT SAME questions and EXACT SAME document set (either the
  user's active/selected Knowledge Base PDF/Word/Markdown documents or the built-in 5-doc
  Vietnamese benchmark corpus) without mutating the live Knowledge Base or chat history.
- Computing only metrics whose corresponding ground-truth labels exist in the dataset:
  Pass Rate, Recall@5, MRR, nDCG@5, Cross-Doc Contamination Rate, Token F1, Exact Match,
  Required Fact Recall, Refusal Precision/Recall, and Latency p50/p95.
- Persisting comparison runs under `webapp/data/rag_eval/runs/` for dashboard inspection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from webapp.cms_memory import MultiTimescaleMemory
from webapp.hybrid_retrieval import HybridRetrievalConfig, HybridRetrievalEngine
from webapp.rag_engine import (
    DocChunk,
    DocumentRAGEngine,
    DocumentRecord,
    expand_query_tokens,
    strip_accents,
)
from webapp.section_pipeline import SectionPipelineConfig
from webapp.synthesizer import StructuredExtractiveSynthesizer
from webapp.vector_store import LocalVectorStore


_EVAL_RUN_LOCK = threading.Lock()


# =============================================================================
# Comparison Profiles (Explicit Original vs Improved Definitions)
# =============================================================================
COMPARISON_PROFILES: Dict[str, Dict[str, Any]] = {
    "full_architecture": {
        "id": "full_architecture",
        "name": "Bản gốc (Legacy SA-CMS + Hash) vs Bản cải tiến (Hybrid RRF + Struct-HOPE + Heads)",
        "short_name": "Bản gốc Legacy vs Bản cải tiến Full",
        "description": (
            "Đối chiếu toàn diện giữa kiến trúc RAG bản gốc (truy hồi Legacy SA-CMS đơn luồng, "
            "vector Hash 384-d, tắt Section Routing, Out-of-Scope Guard và 5 Heads) với bản cải tiến v3.0 "
            "(Hybrid RRF 4 kênh Keyword+BM25+Vector+Metadata, bộ mã hóa nội bộ Struct-HOPE 15.16M, "
            "Section Routing + Small-to-Big, Out-of-Scope Guard và 5 Heads tự huấn luyện H1–H5: "
            "Contrastive, Structure, Rerank/Refusal, DocRouter K=20 và AnswerSpan)."
        ),
        "baseline": {
            "label": "Bản gốc (Baseline Legacy RAG)",
            "embed_backend": "hash",
            "mode": "hybrid_sa_cms",
            "use_hybrid_retrieval": False,
            "section_routing": False,
            "out_of_scope_guard": False,
            "use_head1": False,
            "use_head2": False,
            "use_head3": False,
            "use_head4": False,
            "use_head5": False,
            "use_head6": False,
            "retrieval_config": {
                "enabled": False,
                "enable_keyword": False,
                "enable_bm25": True,
                "enable_vector": True,
                "enable_metadata": False,
                "enable_reranker": False,
                "enable_evidence_gate": True,
                "enable_subtree_expansion": False,
            },
        },
        "improved": {
            "label": "Bản cải tiến (Improved Hybrid + Struct-HOPE v4.0 + 6 Heads)",
            "embed_backend": "struct_hope",
            "mode": "hybrid_sa_cms",
            "use_hybrid_retrieval": True,
            "section_routing": True,
            "out_of_scope_guard": True,
            "use_head1": True,
            "use_head2": True,
            "use_head3": True,
            "use_head4": True,
            "use_head5": True,
            "use_head6": True,
            "retrieval_config": {
                "enabled": True,
                "enable_keyword": True,
                "enable_bm25": True,
                "enable_vector": True,
                "enable_metadata": True,
                "enable_reranker": True,
                "enable_evidence_gate": True,
                "enable_subtree_expansion": True,
                "enable_multipage_continuation": True,
            },
        },
    },
    "r0_vs_r3": {
        "id": "r0_vs_r3",
        "name": "Ablation R0 (Hash + Hybrid, không Heads) vs R3 (Struct-HOPE + Head 2 & Head 3)",
        "short_name": "Ablation R0 vs R3",
        "description": (
            "Đối chiếu kiểm soát chặt theo kịch bản nghiên cứu (run_rag_ablation.py): giữ nguyên Hybrid RRF "
            "4 kênh và Section Routing ở cả hai phía, chỉ thay đổi bộ mã hóa Hash → Struct-HOPE 15.16M và bật "
            "Head 2 (Structure) + Head 3 (Rerank/Refusal)."
        ),
        "baseline": {
            "label": "Bản gốc R0 (Hash + Hybrid, không Heads)",
            "embed_backend": "hash",
            "mode": "hybrid_sa_cms",
            "use_hybrid_retrieval": True,
            "section_routing": True,
            "out_of_scope_guard": True,
            "use_head1": False,
            "use_head2": False,
            "use_head3": False,
            "use_head4": False,
            "use_head5": False,
            "use_head6": False,
            "retrieval_config": {
                "enabled": True,
                "enable_keyword": True,
                "enable_bm25": True,
                "enable_vector": True,
                "enable_metadata": True,
                "enable_reranker": True,
                "enable_evidence_gate": True,
                "enable_subtree_expansion": True,
                "enable_multipage_continuation": True,
            },
        },
        "improved": {
            "label": "Bản cải tiến R3 (Struct-HOPE v4.0 + 6 Heads)",
            "embed_backend": "struct_hope",
            "mode": "hybrid_sa_cms",
            "use_hybrid_retrieval": True,
            "section_routing": True,
            "out_of_scope_guard": True,
            "use_head1": True,
            "use_head2": True,
            "use_head3": True,
            "use_head4": True,
            "use_head5": True,
            "use_head6": True,
            "retrieval_config": {
                "enabled": True,
                "enable_keyword": True,
                "enable_bm25": True,
                "enable_vector": True,
                "enable_metadata": True,
                "enable_reranker": True,
                "enable_evidence_gate": True,
                "enable_subtree_expansion": True,
                "enable_multipage_continuation": True,
            },
        },
    },
}


# =============================================================================
# Dataset Format Guide (Served to Frontend & Documentation)
# =============================================================================
DATASET_FORMAT_GUIDE: Dict[str, Any] = {
    "supported_formats": ["JSON (.json — mảng đối tượng hoặc object có khóa items/questions)", "JSONL (.jsonl — mỗi dòng 1 đối tượng JSON)"],
    "fields": [
        {
            "name": "query",
            "aliases": ["question", "prompt"],
            "type": "string",
            "required": True,
            "unlocks_metrics": ["latency_p50_ms", "latency_p95_ms"],
            "description": "Câu hỏi đầu vào (bắt buộc). Chỉ cần có query là hệ thống vẫn chạy đối chiếu và đo độ trễ p50/p95.",
        },
        {
            "name": "id",
            "aliases": [],
            "type": "string",
            "required": False,
            "unlocks_metrics": [],
            "description": "Mã định danh câu hỏi (ví dụ: 'q01'). Nếu bỏ trống sẽ tự sinh q01, q02...",
        },
        {
            "name": "bucket",
            "aliases": ["category"],
            "type": "string",
            "required": False,
            "unlocks_metrics": ["by_bucket"],
            "description": "Nhóm/loại câu hỏi (ví dụ: 'exact_heading', 'multidoc', 'out_of_scope') để thống kê theo nhóm.",
        },
        {
            "name": "gold_doc_ids / gold_doc_names",
            "aliases": ["expected_doc_ids", "doc_ids", "expected_doc_names", "doc_names", "gold_chunk_ids"],
            "type": "string[]",
            "required": False,
            "unlocks_metrics": ["recall_at_5", "mrr", "ndcg_at_5", "cross_doc_contamination_rate", "pass_rate"],
            "description": "Danh sách doc_id hoặc tên tệp PDF/Word/MD chuẩn chứa câu trả lời (khớp theo doc_id, tên tệp hoặc tên gốc không phần mở rộng). Dùng cho câu có thể trả lời.",
        },
        {
            "name": "gold_answer",
            "aliases": ["expected_answer", "reference_answer", "answer"],
            "type": "string",
            "required": False,
            "unlocks_metrics": ["token_f1", "exact_match", "pass_rate"],
            "description": "Câu trả lời tham chiếu chuẩn để tính Token F1 và Exact Match (chỉ áp dụng cho câu không bị gắn should_refuse=true).",
        },
        {
            "name": "required_facts",
            "aliases": ["expected_facts", "key_facts"],
            "type": "string[]",
            "required": False,
            "unlocks_metrics": ["required_fact_recall", "pass_rate"],
            "description": "Các thông tin/số liệu bắt buộc phải xuất hiện trong câu trả lời (ví dụ: ['148,5 tỷ VND', '19,4%']).",
        },
        {
            "name": "should_refuse",
            "aliases": ["unanswerable", "expect_refusal"],
            "type": "boolean",
            "required": False,
            "unlocks_metrics": ["refusal_precision", "refusal_recall", "pass_rate"],
            "description": "true nếu câu hỏi ngoài phạm vi tài liệu (hệ thống phải từ chối), false nếu câu hỏi có căn cứ trong tài liệu. Cần có ít nhất 1 mẫu true để tính Refusal Precision/Recall.",
        },
        {
            "name": "gold_section_keywords",
            "aliases": ["section_keywords"],
            "type": "string[]",
            "required": False,
            "unlocks_metrics": ["pass_rate"],
            "description": "Từ khóa tiêu đề mục tham chiếu (tùy chọn, dùng bổ sung nếu không có nhãn khác).",
        },
    ],
    "pass_criteria_summary": (
        "Câu có should_refuse=true: đạt khi hệ thống từ chối trả lời. "
        "Câu có thể trả lời: đạt khi không từ chối nhầm, truy xuất đúng tài liệu/đoạn chuẩn (nếu có nhãn doc/chunk), "
        "không trộn trích dẫn từ tài liệu ngoài nhãn (nếu có nhãn doc), đạt Required Fact Recall >= 50% (nếu có required_facts), "
        "và nếu chỉ có gold_answer thì đạt Token F1 >= 30% hoặc Exact Match. "
        "Với đáp án nhị phân (yes/no, có/không, đúng/sai), hệ thống ghi nhận thêm chỉ số phụ "
        "binary_accuracy và strict_binary_pass_rate để kiểm tra kết luận mở đầu rõ ràng."
    ),
    "sample_json": json.dumps(
        {
            "name": "Bộ test PDF/Word tùy chỉnh",
            "description": "Ví dụ gồm câu hỏi tra cứu số liệu và câu ngoài phạm vi",
            "items": [
                {
                    "id": "q01",
                    "query": "Doanh thu Quý 4 năm 2025 đạt bao nhiêu và tăng bao nhiêu phần trăm?",
                    "bucket": "single_fact",
                    "should_refuse": False,
                    "gold_doc_names": ["bao_cao_tai_chinh_q4.pdf"],
                    "gold_answer": "Doanh thu Quý 4 năm 2025 đạt 148,5 tỷ VND, tăng 19,4% so với cùng kỳ.",
                    "required_facts": ["148,5 tỷ VND", "19,4%"],
                },
                {
                    "id": "q02",
                    "query": "Công thức nấu phở bò Hà Nội chuẩn là gì?",
                    "bucket": "out_of_scope",
                    "should_refuse": True,
                },
            ],
        },
        indent=2,
        ensure_ascii=False,
    ),
    "sample_jsonl": "\n".join(
        [
            json.dumps(
                {
                    "id": "q01",
                    "query": "Cơ chế mã hóa dữ liệu nhạy cảm sử dụng thuật toán nào?",
                    "bucket": "security",
                    "should_refuse": False,
                    "gold_doc_names": ["tai_lieu_he_thong.docx"],
                    "gold_answer": "Hệ thống sử dụng AES-256 và JWT HS256.",
                    "required_facts": ["AES-256", "HS256"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "id": "q02",
                    "query": "Đội tuyển nào vô địch World Cup 2022?",
                    "bucket": "out_of_scope",
                    "should_refuse": True,
                },
                ensure_ascii=False,
            ),
        ]
    ),
}


# =============================================================================
# Text Normalization & Label Extraction Helpers
# =============================================================================
def _norm_strict(text: str) -> str:
    """NFC-normalized lowercase string preserving Vietnamese diacritics, stripping markdown & punctuation."""
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    # Remove markdown citations like [1], [2], headings, bold/italic markers, blockquote symbols
    s = re.sub(r"\[\d+\]", " ", s)
    s = re.sub(r"[`*_#>|~]", " ", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _strip_answer_boilerplate(text: str) -> str:
    """Strips UI markdown headers/footers added by the extractive synthesizer while preserving answer body."""
    lines: List[str] = []
    for raw_ln in str(text or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("> *") and ln.endswith("*"):
            continue
        lines.append(ln)
    return "\n".join(lines) if lines else str(text or "")


def _norm_fact(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", " ", s).strip()


def _norm_doc_keys(raw_label: str) -> Set[str]:
    """Produces normalized candidate keys for matching doc_id or filename robustly."""
    s = str(raw_label or "").strip()
    if not s:
        return set()
    low = strip_accents(s.lower()).replace("\\", "/")
    base = Path(low).name
    stem = Path(base).stem
    keys: Set[str] = {low, base, stem}
    # Handle uploaded doc_id patterns like upload_<stem>_<4hex> or upload_<8hex>_<stem>
    if stem.startswith("upload_"):
        inner = stem[len("upload_") :]
        keys.add(inner)
        m_tail = re.match(r"^(.+)_[0-9a-f]{4}$", inner)
        if m_tail:
            keys.add(m_tail.group(1))
        m_head = re.match(r"^[0-9a-f]{8}_(.+)$", inner)
        if m_head:
            keys.add(m_head.group(1))
    # Handle builtin_ prefixes
    if stem.startswith("builtin_"):
        keys.add(stem[len("builtin_") :])
    # Strip trailing parenthetical suffixes like " (2512.24695v1)"
    clean_paren = re.sub(r"\s*\([^)]*\)\s*$", "", base).strip()
    if clean_paren:
        keys.add(clean_paren)
        keys.add(Path(clean_paren).stem)
    return {k for k in keys if k}


def _to_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        v = val.strip()
        return [v] if v else []
    if isinstance(val, (list, tuple, set)):
        out: List[str] = []
        for item in val:
            s = str(item or "").strip()
            if s:
                out.append(s)
        return out
    return []


def _to_opt_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "co", "có"):
            return True
        if low in ("false", "0", "no", "khong", "không"):
            return False
    return None


def _normalize_item(raw: Any, idx: int) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Mục thứ {idx} không phải đối tượng JSON hợp lệ (dict).")
    query = str(raw.get("query") or raw.get("question") or raw.get("prompt") or "").strip()
    if not query:
        raise ValueError(f"Mục thứ {idx} thiếu trường bắt buộc 'query' (hoặc 'question').")

    qid = str(raw.get("id") or f"q{idx:02d}").strip()
    bucket = str(raw.get("bucket") or raw.get("category") or "").strip()

    should_refuse = None
    for k in ("should_refuse", "unanswerable", "expect_refusal"):
        if k in raw and raw[k] is not None:
            should_refuse = _to_opt_bool(raw[k])
            if should_refuse is None:
                raise ValueError(f"Mục '{qid}': trường '{k}' phải là kiểu boolean (true/false).")
            break

    gold_doc_ids = _to_str_list(
        raw.get("gold_doc_ids") if "gold_doc_ids" in raw else (raw.get("expected_doc_ids") or raw.get("doc_ids"))
    )
    gold_doc_names = _to_str_list(
        raw.get("gold_doc_names") if "gold_doc_names" in raw else (raw.get("expected_doc_names") or raw.get("doc_names"))
    )
    gold_chunk_ids = _to_str_list(
        raw.get("gold_chunk_ids") if "gold_chunk_ids" in raw else (raw.get("expected_chunk_ids") or raw.get("chunk_ids"))
    )
    gold_section_keywords = _to_str_list(
        raw.get("gold_section_keywords") if "gold_section_keywords" in raw else raw.get("section_keywords")
    )
    required_facts = _to_str_list(
        raw.get("required_facts") if "required_facts" in raw else (raw.get("expected_facts") or raw.get("key_facts"))
    )

    raw_ans = (
        raw.get("gold_answer")
        if "gold_answer" in raw
        else (raw.get("expected_answer") if "expected_answer" in raw else (raw.get("reference_answer") or raw.get("answer")))
    )
    gold_answer = str(raw_ans).strip() if raw_ans is not None and str(raw_ans).strip() else None

    return {
        "id": qid,
        "query": query,
        "bucket": bucket,
        "should_refuse": should_refuse,
        "gold_doc_ids": gold_doc_ids,
        "gold_doc_names": gold_doc_names,
        "gold_chunk_ids": gold_chunk_ids,
        "gold_section_keywords": gold_section_keywords,
        "gold_answer": gold_answer,
        "required_facts": required_facts,
    }


def parse_dataset_text(
    raw_text: str,
    *,
    default_name: str = "Dataset thủ công",
    default_description: str = "",
) -> Dict[str, Any]:
    """
    Parses JSON (array or wrapper object) or JSONL text into a validated dataset structure.
    """
    text = (raw_text or "").lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Nội dung dataset trống. Vui lòng nhập JSON hoặc JSONL hợp lệ.")

    name = default_name
    description = default_description
    raw_items: Optional[List[Any]] = None
    detected_format = "jsonl"

    # Try full JSON first
    parsed_json: Any = None
    try:
        parsed_json = json.loads(text)
    except json.JSONDecodeError:
        parsed_json = None

    if parsed_json is not None:
        detected_format = "json"
        if isinstance(parsed_json, list):
            raw_items = parsed_json
        elif isinstance(parsed_json, dict):
            if any(k in parsed_json for k in ("items", "questions", "records", "data")):
                for k in ("items", "questions", "records", "data"):
                    if k in parsed_json:
                        if not isinstance(parsed_json[k], list):
                            raise ValueError(f"Trường '{k}' trong JSON phải là một mảng danh sách câu hỏi.")
                        raw_items = parsed_json[k]
                        break
                if parsed_json.get("name"):
                    name = str(parsed_json["name"]).strip()
                if parsed_json.get("description"):
                    description = str(parsed_json["description"]).strip()
            elif any(k in parsed_json for k in ("query", "question", "prompt")):
                # Single JSON object item
                raw_items = [parsed_json]
            else:
                raise ValueError(
                    "Đối tượng JSON cần chứa khóa 'items' (hoặc 'questions'/'data') dạng mảng, "
                    "hoặc là một mảng JSON [...] / định dạng JSONL từng dòng."
                )
        else:
            raise ValueError("Dữ liệu JSON phải là mảng câu hỏi hoặc đối tượng chứa khóa 'items'.")
    else:
        # Parse as JSONL (line-delimited JSON objects)
        detected_format = "jsonl"
        raw_items = []
        for lineno, line in enumerate(text.splitlines(), 1):
            ln = line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi cú pháp JSONL tại dòng {lineno}: {exc.msg} (cột {exc.colno}).") from exc
            raw_items.append(obj)

    if not raw_items:
        raise ValueError("Dataset không chứa câu hỏi nào.")
    if len(raw_items) > 500:
        raise ValueError("Dataset vượt quá giới hạn 500 câu hỏi mỗi lần chạy.")

    items: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for idx, raw_obj in enumerate(raw_items, 1):
        norm = _normalize_item(raw_obj, idx)
        base_id = norm["id"]
        if base_id in seen_ids:
            norm["id"] = f"{base_id}_{idx}"
        seen_ids.add(norm["id"])
        items.append(norm)

    return {
        "name": name or default_name,
        "description": description or default_description,
        "format": detected_format,
        "items": items,
    }


def summarize_dataset_labels(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarizes ground-truth label coverage and which evaluation metrics can be computed."""
    total = len(items)
    retrieval_labeled = 0
    doc_labeled = 0
    answer_labeled = 0
    facts_labeled = 0
    refusal_labeled = 0
    refusal_positives = 0
    refusal_negatives = 0
    pass_labeled = 0
    buckets: Dict[str, int] = {}

    for it in items:
        b = str(it.get("bucket") or "").strip()
        if b:
            buckets[b] = buckets.get(b, 0) + 1

        sr = it.get("should_refuse")
        if sr is not None:
            refusal_labeled += 1
            if sr is True:
                refusal_positives += 1
            else:
                refusal_negatives += 1

        is_refusal = sr is True
        has_docs = bool(it.get("gold_doc_ids") or it.get("gold_doc_names"))
        has_chunks = bool(it.get("gold_chunk_ids"))
        has_ans = bool(it.get("gold_answer"))
        has_facts = bool(it.get("required_facts"))
        has_sec = bool(it.get("gold_section_keywords"))

        if not is_refusal:
            if has_docs or has_chunks:
                retrieval_labeled += 1
            if has_docs:
                doc_labeled += 1
            if has_ans:
                answer_labeled += 1
            if has_facts:
                facts_labeled += 1

        if sr is not None or (not is_refusal and (has_docs or has_chunks or has_ans or has_facts or has_sec)):
            pass_labeled += 1

    available_metrics = {
        "pass_rate": pass_labeled > 0,
        "recall_at_5": retrieval_labeled > 0,
        "mrr": retrieval_labeled > 0,
        "ndcg_at_5": retrieval_labeled > 0,
        "cross_doc_contamination_rate": doc_labeled > 0,
        "token_f1": answer_labeled > 0,
        "exact_match": answer_labeled > 0,
        "required_fact_recall": facts_labeled > 0,
        "refusal_precision": refusal_labeled > 0 and refusal_positives > 0,
        "refusal_recall": refusal_labeled > 0 and refusal_positives > 0,
        "latency_p50_ms": total > 0,
        "latency_p95_ms": total > 0,
    }

    return {
        "total_queries": total,
        "label_counts": {
            "pass_labeled": pass_labeled,
            "retrieval_labeled": retrieval_labeled,
            "doc_labeled": doc_labeled,
            "answer_labeled": answer_labeled,
            "facts_labeled": facts_labeled,
            "refusal_labeled": refusal_labeled,
            "refusal_positives": refusal_positives,
            "refusal_negatives": refusal_negatives,
        },
        "buckets": buckets,
        "available_metrics": available_metrics,
    }


# =============================================================================
# Conditional Metrics Computation
# =============================================================================
def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(ordered[lo], 2)
    frac = pos - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


_BPE_TOK_LOCK = threading.Lock()
_BPE_TOK_CACHE: Optional[Any] = None
_BPE_TOK_TRIED: bool = False


def _get_homegrown_bpe_tokenizer() -> Optional[Any]:
    global _BPE_TOK_CACHE, _BPE_TOK_TRIED
    if _BPE_TOK_TRIED:
        return _BPE_TOK_CACHE
    with _BPE_TOK_LOCK:
        if _BPE_TOK_TRIED:
            return _BPE_TOK_CACHE
        _BPE_TOK_TRIED = True
        try:
            root = Path(__file__).resolve().parent.parent
            tok_path = root / "data" / "struct_hope_bin" / "bpe_8k_struct.json"
            if tok_path.is_file():
                from src.struct_hope.tokenizer_bpe import StructBPETokenizer

                _BPE_TOK_CACHE = StructBPETokenizer.load(tok_path)
        except Exception:
            _BPE_TOK_CACHE = None
    return _BPE_TOK_CACHE


def _count_output_tokens(pred_answer: str) -> Tuple[int, int]:
    """Counts clean answer output tokens (using homegrown Struct-HOPE BPE tokenizer, fallback regex) and words."""
    clean = re.split(
        r"\n+(?:#{1,4}\s*Gợi ý câu hỏi tiếp theo|\*\*Gợi ý hỏi tiếp:\*\*)",
        pred_answer or "",
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not clean:
        return 0, 0
    words = len(clean.split())
    tok = _get_homegrown_bpe_tokenizer()
    if tok is not None:
        try:
            return max(1, len(tok.encode(clean))), words
        except Exception:
            pass
    return len(re.findall(r"[^\W_]+|[^\w\s]", clean)), words


def _compute_token_f1_and_em(pred_answer: str, gold_answer: str) -> Tuple[float, float]:
    pred_clean = _norm_strict(_strip_answer_boilerplate(pred_answer))
    gold_clean = _norm_strict(gold_answer)
    em = 1.0 if (pred_clean == gold_clean and gold_clean != "") else 0.0

    pred_toks = pred_clean.split()
    gold_toks = gold_clean.split()
    if not pred_toks and not gold_toks:
        return 1.0, 1.0
    if not pred_toks or not gold_toks:
        return 0.0, em
    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if common == 0:
        return 0.0, em
    prec = common / len(pred_toks)
    rec = common / len(gold_toks)
    f1 = (2.0 * prec * rec) / (prec + rec)
    return round(f1, 4), em


def _compute_fact_recall(pred_answer: str, required_facts: Sequence[str], refused: bool) -> Tuple[float, List[str], List[str]]:
    if not required_facts:
        return 0.0, [], []
    if refused:
        return 0.0, [], list(required_facts)
    norm_pred = _norm_fact(pred_answer)
    norm_pred_noacc = strip_accents(norm_pred)
    matched: List[str] = []
    missing: List[str] = []
    for fact in required_facts:
        nf = _norm_fact(fact)
        if not nf:
            continue
        is_hit = nf in norm_pred
        if not is_hit and nf.isascii():
            is_hit = nf in norm_pred_noacc
        if is_hit:
            matched.append(fact)
        else:
            missing.append(fact)
    denom = len(matched) + len(missing)
    return (round(len(matched) / denom, 4) if denom else 0.0), matched, missing


def _citation_matches_gold_doc(cit: Dict[str, Any], gold_key_sets: Sequence[Set[str]]) -> Optional[int]:
    """Returns matched gold index if citation belongs to one of the gold docs, else None."""
    c_keys = _norm_doc_keys(str(cit.get("doc_id") or "")) | _norm_doc_keys(str(cit.get("doc_name") or ""))
    if not c_keys:
        return None
    for idx, g_keys in enumerate(gold_key_sets):
        if c_keys & g_keys:
            return idx
    return None


def _build_gold_doc_groups(item: Dict[str, Any]) -> List[Set[str]]:
    """
    Merges `gold_doc_ids` and `gold_doc_names` into distinct gold document groups so that
    providing both ["01_ai"] and ["01_ai.md"] counts as 1 gold document, not 2.
    """
    ids = item.get("gold_doc_ids") or []
    names = item.get("gold_doc_names") or []
    groups: List[Set[str]] = []

    if ids and names and len(ids) == len(names):
        for did, dname in zip(ids, names):
            groups.append(_norm_doc_keys(did) | _norm_doc_keys(dname))
        return [g for g in groups if g]

    for raw in list(ids) + list(names):
        ks = _norm_doc_keys(raw)
        if not ks:
            continue
        merged = False
        for g in groups:
            if g & ks:
                g.update(ks)
                merged = True
                break
        if not merged:
            groups.append(set(ks))
    return groups


def _binary_answer(text: str, *, gold: bool = False) -> Optional[bool]:
    """Accept a standalone decision or a leading decision with a separator."""
    line = (text or "").strip().casefold().replace("**", "")
    if not gold:
        line = re.sub(r"^(?:key answer|answer|trọng tâm|trả lời|đáp án)\s*:\s*", "", line)
    labels = {"yes": True, "no": False, "có": True, "không": False, "đúng": True, "sai": False}
    if gold:
        return labels.get(line)
    match = re.match(r"^(yes|no|có|không|đúng|sai)(?=$|[.,!:;\n–—])", line)
    if not match or re.match(r"^[\s.,!:;/–—-]*(?:or|hoặc|hay|yes|no|có|không|đúng|sai)\b",
                             line[match.end():]):
        return None
    return labels[match.group()]


def evaluate_predictions(
    items: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes all conditional RAG evaluation metrics strictly when corresponding ground-truth
    labels exist. Returns both aggregate metrics (with `labeled_count` & `applicable` flags)
    and per-item evaluation breakdown.
    """
    pred_by_id = {str(p["id"]): p for p in predictions}
    latencies: List[float] = []
    output_tokens_list: List[float] = []
    output_words_list: List[float] = []

    pass_scores: List[float] = []
    strict_binary_scores: List[float] = []
    binary_scores: List[float] = []
    recall5_scores: List[float] = []
    mrr_scores: List[float] = []
    ndcg5_scores: List[float] = []
    contamination_scores: List[float] = []
    token_f1_scores: List[float] = []
    em_scores: List[float] = []
    fact_recall_scores: List[float] = []

    ref_tp = 0
    ref_fp = 0
    ref_fn = 0
    ref_tn = 0
    refusal_labeled_count = 0

    bucket_passes: Dict[str, List[float]] = {}
    error_counts: Dict[str, int] = {}
    per_item_results: List[Dict[str, Any]] = []

    for item in items:
        qid = str(item["id"])
        pred = pred_by_id.get(qid, {})
        answer = str(pred.get("answer") or "")
        pred_refused = bool(pred.get("refused", False))
        citations = list(pred.get("citations") or [])
        lat_ms = float(pred.get("latency_ms", 0.0))
        latencies.append(lat_ms)
        out_toks, out_words = _count_output_tokens(answer)
        output_tokens_list.append(float(out_toks))
        output_words_list.append(float(out_words))

        sr = item.get("should_refuse")
        is_refusal = sr is True
        gold_doc_groups = _build_gold_doc_groups(item) if not is_refusal else []
        gold_chunk_ids = set(item.get("gold_chunk_ids") or []) if not is_refusal else set()
        gold_answer = item.get("gold_answer") if not is_refusal else None
        required_facts = list(item.get("required_facts") or []) if not is_refusal else []
        section_kws = list(item.get("gold_section_keywords") or []) if not is_refusal else []

        # --- Refusal Guard ---
        if sr is not None:
            refusal_labeled_count += 1
            if sr is True and pred_refused:
                ref_tp += 1
            elif sr is False and pred_refused:
                ref_fp += 1
            elif sr is True and not pred_refused:
                ref_fn += 1
            else:
                ref_tn += 1

        # --- Retrieval Metrics (Recall@5, MRR, nDCG@5) ---
        item_recall5: Optional[float] = None
        item_mrr: Optional[float] = None
        item_ndcg5: Optional[float] = None
        item_contaminated: Optional[bool] = None

        if not is_refusal and (gold_chunk_ids or gold_doc_groups):
            if gold_chunk_ids:
                # Chunk-level ranked evaluation
                seen_chunks: Set[str] = set()
                ranked_cids: List[str] = []
                for c in citations:
                    cid = str(c.get("chunk_id") or "")
                    if cid and cid not in seen_chunks:
                        seen_chunks.add(cid)
                        ranked_cids.append(cid)
                top5 = ranked_cids[:5]
                matched_top5 = {cid for cid in top5 if cid in gold_chunk_ids}
                item_recall5 = round(len(matched_top5) / len(gold_chunk_ids), 4)
                first_rank = next((r for r, cid in enumerate(ranked_cids, 1) if cid in gold_chunk_ids), None)
                item_mrr = round(1.0 / first_rank, 4) if first_rank else 0.0
                dcg = sum((1.0 / math.log2(r + 1)) for r, cid in enumerate(top5, 1) if cid in gold_chunk_ids)
                idcg = sum((1.0 / math.log2(r + 1)) for r in range(1, min(5, len(gold_chunk_ids)) + 1))
                item_ndcg5 = round(dcg / idcg, 4) if idcg > 0 else 0.0
            else:
                # Document-level ranked evaluation (deduplicated top-5 docs preserving first-seen rank)
                seen_doc_sigs: Set[str] = set()
                ranked_doc_hits: List[Optional[int]] = []
                for c in citations:
                    sig = str(c.get("doc_id") or c.get("doc_name") or "").strip().lower()
                    if not sig or sig in seen_doc_sigs:
                        continue
                    seen_doc_sigs.add(sig)
                    ranked_doc_hits.append(_citation_matches_gold_doc(c, gold_doc_groups))

                top5_hits = ranked_doc_hits[:5]
                matched_gold_top5 = {g_idx for g_idx in top5_hits if g_idx is not None}
                item_recall5 = round(len(matched_gold_top5) / len(gold_doc_groups), 4)

                first_rank = next((r for r, g_idx in enumerate(ranked_doc_hits, 1) if g_idx is not None), None)
                item_mrr = round(1.0 / first_rank, 4) if first_rank else 0.0

                seen_rel_gold: Set[int] = set()
                dcg = 0.0
                for r, g_idx in enumerate(top5_hits, 1):
                    if g_idx is not None and g_idx not in seen_rel_gold:
                        seen_rel_gold.add(g_idx)
                        dcg += 1.0 / math.log2(r + 1)
                idcg = sum((1.0 / math.log2(r + 1)) for r in range(1, min(5, len(gold_doc_groups)) + 1))
                item_ndcg5 = round(dcg / idcg, 4) if idcg > 0 else 0.0

            recall5_scores.append(item_recall5)
            mrr_scores.append(item_mrr)
            ndcg5_scores.append(item_ndcg5)

        # --- Cross-Doc Contamination Rate (only when gold doc labels exist) ---
        if not is_refusal and gold_doc_groups:
            if citations and not pred_refused:
                foreign_exists = any(_citation_matches_gold_doc(c, gold_doc_groups) is None for c in citations)
                item_contaminated = bool(foreign_exists)
            else:
                item_contaminated = False
            contamination_scores.append(1.0 if item_contaminated else 0.0)

        # --- Answer Quality (Token F1, Exact Match, Required Fact Recall) ---
        item_f1: Optional[float] = None
        item_em: Optional[float] = None
        if not is_refusal and gold_answer:
            if pred_refused:
                item_f1, item_em = 0.0, 0.0
            else:
                item_f1, item_em = _compute_token_f1_and_em(answer, gold_answer)
            token_f1_scores.append(item_f1)
            em_scores.append(item_em)

        item_fact_recall: Optional[float] = None
        matched_facts: List[str] = []
        missing_facts: List[str] = []
        if not is_refusal and required_facts:
            item_fact_recall, matched_facts, missing_facts = _compute_fact_recall(answer, required_facts, pred_refused)
            fact_recall_scores.append(item_fact_recall)

        # --- Section Keyword Match (optional auxiliary check) ---
        item_section_hit: Optional[bool] = None
        if not is_refusal and section_kws:
            norm_secs = [
                strip_accents(f"{c.get('section', '')} {c.get('section_path', '')}".lower())
                for c in citations
            ]
            item_section_hit = any(
                strip_accents(kw.lower()) in sec_str
                for kw in section_kws
                for sec_str in norm_secs
            )

        # --- Pass / Fail Determination (only if at least 1 ground-truth label exists) ---
        has_any_label = (sr is not None) or (
            not is_refusal and bool(gold_doc_groups or gold_chunk_ids or gold_answer or required_facts or section_kws)
        )
        item_passed: Optional[bool] = None
        error_type: Optional[str] = None

        binary_gold = _binary_answer(gold_answer, gold=True) if gold_answer else None
        binary_correct = None
        strict_binary_passed = None
        if has_any_label:
            if is_refusal:
                if pred_refused:
                    item_passed = True
                else:
                    item_passed = False
                    error_type = "missed_refusal"
            else:
                if pred_refused:
                    item_passed = False
                    error_type = "false_refusal"
                elif item_recall5 is not None and item_recall5 <= 0.0:
                    item_passed = False
                    error_type = "retrieval_miss"
                elif item_contaminated is True:
                    item_passed = False
                    error_type = "cross_doc_leakage"
                elif item_fact_recall is not None and item_fact_recall < 0.5:
                    item_passed = False
                    error_type = "incomplete_answer"
                elif (
                    item_fact_recall is None
                    and item_recall5 is None
                    and item_f1 is not None
                    and item_f1 < 0.30
                    and item_em == 0.0
                ):
                    item_passed = False
                    error_type = "low_answer_overlap"
                elif (
                    item_fact_recall is None
                    and item_recall5 is None
                    and item_f1 is None
                    and item_section_hit is False
                ):
                    item_passed = False
                    error_type = "section_miss"
                else:
                    item_passed = True

            strict_binary_passed = item_passed
            if binary_gold is not None:
                decision = _binary_answer(answer)
                binary_correct = not pred_refused and decision == binary_gold
                binary_scores.append(float(binary_correct))
                if strict_binary_passed or error_type == "low_answer_overlap":
                    strict_binary_passed = binary_correct
            strict_binary_scores.append(float(strict_binary_passed))
            pass_scores.append(1.0 if item_passed else 0.0)
            b = str(item.get("bucket") or "").strip()
            if b:
                bucket_passes.setdefault(b, []).append(1.0 if item_passed else 0.0)
            if error_type:
                error_counts[error_type] = error_counts.get(error_type, 0) + 1

        per_item_results.append(
            {
                "id": qid,
                "bucket": str(item.get("bucket") or ""),
                "passed": item_passed,
                "strict_binary_passed": strict_binary_passed,
                "binary_correct": binary_correct,
                "error_type": error_type,
                "refused": pred_refused,
                "latency_ms": round(lat_ms, 2),
                "output_tokens": out_toks,
                "output_words": out_words,
                "recall_at_5": item_recall5,
                "mrr": item_mrr,
                "ndcg_at_5": item_ndcg5,
                "contaminated": item_contaminated,
                "token_f1": item_f1,
                "exact_match": item_em,
                "required_fact_recall": item_fact_recall,
                "matched_facts": matched_facts,
                "missing_facts": missing_facts,
                "answer": answer,
                "citations": [
                    {
                        "doc_id": str(c.get("doc_id") or ""),
                        "doc_name": str(c.get("doc_name") or ""),
                        "section": str(c.get("section_path") or c.get("section") or ""),
                        "score": c.get("score"),
                        "relevance_pct": c.get("relevance_pct"),
                    }
                    for c in citations[:5]
                ],
                "retrieval_mode": str(pred.get("retrieval_mode") or ""),
            }
        )

    def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    total = len(items)
    refusal_positives = ref_tp + ref_fn
    refusal_applicable = refusal_labeled_count > 0 and refusal_positives > 0
    if refusal_applicable:
        ref_prec: Optional[float] = round(ref_tp / (ref_tp + ref_fp), 4) if (ref_tp + ref_fp) > 0 else 0.0
        ref_rec: Optional[float] = round(ref_tp / refusal_positives, 4)
    else:
        ref_prec = None
        ref_rec = None

    p50 = _percentile(latencies, 50.0)
    p95 = _percentile(latencies, 95.0)
    out_tok_avg = round(sum(output_tokens_list) / len(output_tokens_list), 1) if output_tokens_list else None
    out_tok_p50 = _percentile(output_tokens_list, 50.0)
    out_tok_total = round(sum(output_tokens_list), 0) if output_tokens_list else None

    def _metric_entry(
        value: Optional[float],
        labeled_count: int,
        missing_reason: str,
        *,
        unit: str = "ratio",
        higher_is_better: bool = True,
    ) -> Dict[str, Any]:
        return {
            "value": value,
            "applicable": value is not None,
            "labeled_count": labeled_count,
            "total_count": total,
            "unit": unit,
            "higher_is_better": higher_is_better,
            "reason": "" if value is not None else missing_reason,
        }

    metrics: Dict[str, Dict[str, Any]] = {
        "strict_binary_pass_rate": _metric_entry(
            _mean_or_none(strict_binary_scores), len(strict_binary_scores), "Thiếu nhãn chuẩn",
            unit="ratio", higher_is_better=True,
        ),
        "binary_accuracy": _metric_entry(
            _mean_or_none(binary_scores), len(binary_scores), "Thiếu nhãn có/không",
            unit="ratio", higher_is_better=True,
        ),
        "pass_rate": _metric_entry(
            _mean_or_none(pass_scores),
            len(pass_scores),
            "Thiếu nhãn chuẩn (should_refuse / gold_doc / required_facts / gold_answer)",
            unit="ratio",
            higher_is_better=True,
        ),
        "recall_at_5": _metric_entry(
            _mean_or_none(recall5_scores),
            len(recall5_scores),
            "Thiếu nhãn gold_doc_ids / gold_doc_names / gold_chunk_ids",
            unit="ratio",
            higher_is_better=True,
        ),
        "mrr": _metric_entry(
            _mean_or_none(mrr_scores),
            len(mrr_scores),
            "Thiếu nhãn gold_doc_ids / gold_doc_names / gold_chunk_ids",
            unit="ratio",
            higher_is_better=True,
        ),
        "ndcg_at_5": _metric_entry(
            _mean_or_none(ndcg5_scores),
            len(ndcg5_scores),
            "Thiếu nhãn gold_doc_ids / gold_doc_names / gold_chunk_ids",
            unit="ratio",
            higher_is_better=True,
        ),
        "cross_doc_contamination_rate": _metric_entry(
            _mean_or_none(contamination_scores),
            len(contamination_scores),
            "Thiếu nhãn gold_doc_ids / gold_doc_names",
            unit="ratio",
            higher_is_better=False,
        ),
        "token_f1": _metric_entry(
            _mean_or_none(token_f1_scores),
            len(token_f1_scores),
            "Thiếu nhãn gold_answer",
            unit="ratio",
            higher_is_better=True,
        ),
        "exact_match": _metric_entry(
            _mean_or_none(em_scores),
            len(em_scores),
            "Thiếu nhãn gold_answer",
            unit="ratio",
            higher_is_better=True,
        ),
        "required_fact_recall": _metric_entry(
            _mean_or_none(fact_recall_scores),
            len(fact_recall_scores),
            "Thiếu nhãn required_facts",
            unit="ratio",
            higher_is_better=True,
        ),
        "refusal_precision": _metric_entry(
            ref_prec,
            refusal_labeled_count if refusal_applicable else 0,
            "Cần nhãn should_refuse kèm ít nhất 1 câu ngoài phạm vi (true)",
            unit="ratio",
            higher_is_better=True,
        ),
        "refusal_recall": _metric_entry(
            ref_rec,
            refusal_positives,
            "Cần nhãn should_refuse kèm ít nhất 1 câu ngoài phạm vi (true)",
            unit="ratio",
            higher_is_better=True,
        ),
        "latency_p50_ms": _metric_entry(
            p50,
            len(latencies),
            "Không có câu hỏi nào được chạy",
            unit="ms",
            higher_is_better=False,
        ),
        "latency_p95_ms": _metric_entry(
            p95,
            len(latencies),
            "Không có câu hỏi nào được chạy",
            unit="ms",
            higher_is_better=False,
        ),
        "output_tokens_avg": _metric_entry(
            out_tok_avg,
            len(output_tokens_list),
            "Không có câu hỏi nào được chạy",
            unit="tokens",
            higher_is_better=False,
        ),
        "output_tokens_p50": _metric_entry(
            out_tok_p50,
            len(output_tokens_list),
            "Không có câu hỏi nào được chạy",
            unit="tokens",
            higher_is_better=False,
        ),
        "output_tokens_total": _metric_entry(
            out_tok_total,
            len(output_tokens_list),
            "Không có câu hỏi nào được chạy",
            unit="tokens",
            higher_is_better=False,
        ),
    }

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for b_name, vals in sorted(bucket_passes.items()):
        by_bucket[b_name] = {
            "n": len(vals),
            "pass_rate": round(sum(vals) / len(vals), 4) if vals else None,
        }

    return {
        "evaluated": total,
        "metrics": metrics,
        "refusal_counts": {
            "tp": ref_tp,
            "fp": ref_fp,
            "fn": ref_fn,
            "tn": ref_tn,
            "labeled": refusal_labeled_count,
        },
        "by_bucket": by_bucket,
        "error_counts": error_counts,
        "items": per_item_results,
    }


# =============================================================================
# Isolated Evaluation Engine Construction (Zero Mutation of Live KB)
# =============================================================================
def _build_isolated_eval_engine(
    *,
    workspace_root: Path,
    live_engine: DocumentRAGEngine,
    tmp_dir: Path,
    embed_backend: str,
    doc_scope: str,
    selected_doc_ids: Optional[List[str]] = None,
) -> Tuple[DocumentRAGEngine, List[Dict[str, Any]], List[str]]:
    """
    Constructs a clean, isolated DocumentRAGEngine instance on `tmp_dir` with `preferred='numpy'`
    (never triggers Windows Qdrant file locks and never mutates `live_engine`), indexing the exact
    target document set (`active_kb` or `benchmark_corpus`).
    """
    eval_eng = DocumentRAGEngine.__new__(DocumentRAGEngine)
    eval_eng.root = tmp_dir
    eval_eng.section_pipeline_config = SectionPipelineConfig()
    eval_eng.uploads_dir = tmp_dir / "webapp" / "uploads"
    eval_eng.uploads_dir.mkdir(parents=True, exist_ok=True)
    eval_eng._hidden_builtins_path = eval_eng.uploads_dir / ".hidden_builtins.json"
    eval_eng._hidden_builtins = set()
    eval_eng.documents = {}
    eval_eng.chunks = []
    eval_eng._chunk_by_id = {}
    eval_eng._df = {}
    eval_eng._avg_dl = 1.0
    eval_eng._total_tokens_len = 0
    eval_eng.vector_store = LocalVectorStore(
        tmp_dir / "webapp" / "data",
        dim=384,
        preferred="numpy",
        embed_backend=embed_backend,
    )
    eval_eng.cms_memory = MultiTimescaleMemory(max_cached_docs=64)
    eval_eng.hybrid_retriever = HybridRetrievalEngine(
        default_config=HybridRetrievalConfig(),
        expand_tokens_fn=lambda q, inc_ml: expand_query_tokens(q, include_ml_synonyms=inc_ml),
    )
    eval_eng.synthesizer = StructuredExtractiveSynthesizer()
    eval_eng.neural_bridge = live_engine.neural_bridge
    eval_eng._self_study_cache = {}

    doc_summary: List[Dict[str, Any]] = []
    active_ids: List[str] = []

    if doc_scope == "benchmark_corpus":
        corpus_dir = workspace_root / "tests" / "benchmarks" / "corpus"
        corpus_files = sorted(corpus_dir.glob("*.md"), key=lambda p: p.name)
        if not corpus_files:
            raise ValueError(f"Không tìm thấy tệp corpus mẫu trong {corpus_dir}.")
        for fpath in corpus_files:
            rec = eval_eng.upload_document(fpath.name, fpath.read_bytes())
            # Give deterministic doc_id matching stem for clean traceability while keeping doc_name
            old_id = rec.doc_id
            stem_id = fpath.stem
            rec.doc_id = stem_id
            del eval_eng.documents[old_id]
            eval_eng.documents[stem_id] = rec
            for ch in eval_eng.chunks:
                if ch.doc_id == old_id:
                    ch.doc_id = stem_id
                    if ch.section_id.startswith(f"{old_id}::"):
                        ch.section_id = ch.section_id.replace(f"{old_id}::", f"{stem_id}::", 1)
                        ch.section_uid = ch.section_id
                    if ch.parent_section_id and ch.parent_section_id.startswith(f"{old_id}::"):
                        ch.parent_section_id = ch.parent_section_id.replace(f"{old_id}::", f"{stem_id}::", 1)
                    if ch.parent_id and ch.parent_id.startswith(f"{old_id}::"):
                        ch.parent_id = ch.parent_id.replace(f"{old_id}::", f"{stem_id}::", 1)
            eval_eng.cms_memory.remove_document(old_id)
            eval_eng.vector_store.delete_by_doc_id(old_id)
            doc_chunks = [c for c in eval_eng.chunks if c.doc_id == stem_id]
            eval_eng.cms_memory.index_document(stem_id, rec.name, doc_chunks, warnings=rec.warnings)
            eval_eng.vector_store.upsert_chunks(
                [
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "doc_name": ch.doc_name,
                        "section": ch.section,
                        "text": ch.text,
                    }
                    for ch in doc_chunks
                ]
            )
            active_ids.append(stem_id)
            doc_summary.append(
                {
                    "doc_id": stem_id,
                    "name": rec.name,
                    "category": "benchmark_corpus",
                    "num_chunks": len(doc_chunks),
                }
            )
        eval_eng._recompute_bm25_stats()
    else:
        # Clone selected (or all enabled) documents & chunks directly from live_engine (zero re-parsing!)
        with live_engine.cms_memory.lock:
            if selected_doc_ids:
                want_ids = set(selected_doc_ids)
                chosen_docs = [d for did, d in live_engine.documents.items() if did in want_ids]
            else:
                chosen_docs = [d for d in live_engine.documents.values() if d.enabled]

            if not chosen_docs:
                raise ValueError(
                    "Không có tài liệu nào đang bật/được chọn trong Kho tài liệu. "
                    "Hãy bật ít nhất 1 tài liệu PDF/Word/MD hoặc chuyển sang phạm vi 'Corpus mẫu 5 tài liệu'."
                )

            chosen_id_set = {d.doc_id for d in chosen_docs}
            cloned_chunks_by_doc: Dict[str, List[DocChunk]] = {d.doc_id: [] for d in chosen_docs}
            for ch in live_engine.chunks:
                if ch.doc_id not in chosen_id_set:
                    continue
                cloned_ch = replace(
                    ch,
                    tokens=list(ch.tokens),
                    token_counts=dict(ch.token_counts),
                    section_tokens=set(ch.section_tokens),
                    accent_tokens=set(ch.accent_tokens),
                    bigrams=set(ch.bigrams),
                )
                eval_eng.chunks.append(cloned_ch)
                cloned_chunks_by_doc[ch.doc_id].append(cloned_ch)

            for d in chosen_docs:
                d_copy = replace(d, enabled=True, warnings=list(d.warnings), ocr_pages=list(d.ocr_pages), failed_pages=list(d.failed_pages))
                eval_eng.documents[d_copy.doc_id] = d_copy
                active_ids.append(d_copy.doc_id)
                doc_chunks = cloned_chunks_by_doc.get(d_copy.doc_id, [])
                eval_eng.cms_memory.index_document(d_copy.doc_id, d_copy.name, doc_chunks, warnings=d_copy.warnings)
                doc_summary.append(
                    {
                        "doc_id": d_copy.doc_id,
                        "name": d_copy.name,
                        "category": d_copy.category,
                        "num_chunks": len(doc_chunks),
                    }
                )

        eval_eng._recompute_bm25_stats()
        if eval_eng.chunks:
            eval_eng.vector_store.upsert_chunks(
                [
                    {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "doc_name": ch.doc_name,
                        "section": ch.section,
                        "text": ch.text,
                    }
                    for ch in eval_eng.chunks
                ]
            )

    eval_eng.prewarm_unified_cache()
    return eval_eng, doc_summary, active_ids


def _run_variant(
    *,
    variant_spec: Dict[str, Any],
    items: Sequence[Dict[str, Any]],
    workspace_root: Path,
    live_engine: DocumentRAGEngine,
    doc_scope: str,
    selected_doc_ids: Optional[List[str]],
    top_k: int,
) -> Dict[str, Any]:
    """Runs a single RAG configuration variant in isolation and returns config + predictions + metrics."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"rag_eval_{variant_spec['embed_backend']}_"))
    eval_eng: Optional[DocumentRAGEngine] = None
    prev_env = {
        "USE_HEAD1_CONTRASTIVE": os.environ.get("USE_HEAD1_CONTRASTIVE"),
        "USE_HEAD2_STRUCTURE": os.environ.get("USE_HEAD2_STRUCTURE"),
        "USE_HEAD3_RERANK_REFUSAL": os.environ.get("USE_HEAD3_RERANK_REFUSAL"),
        "USE_HEAD4_DOC_ROUTER": os.environ.get("USE_HEAD4_DOC_ROUTER"),
        "USE_HEAD5_SPAN": os.environ.get("USE_HEAD5_SPAN"),
        "USE_HEAD6_POLARITY": os.environ.get("USE_HEAD6_POLARITY"),
    }
    try:
        is_sh_req = str(variant_spec.get("embed_backend", "hash")).lower() == "struct_hope"
        use_h1_req = bool(variant_spec.get("use_head1", is_sh_req))
        use_h4_req = bool(variant_spec.get("use_head4", is_sh_req))
        use_h5_req = bool(variant_spec.get("use_head5", is_sh_req))
        use_h6_req = bool(variant_spec.get("use_head6", is_sh_req))
        os.environ["USE_HEAD1_CONTRASTIVE"] = "1" if use_h1_req else "0"
        os.environ["USE_HEAD2_STRUCTURE"] = "1" if variant_spec.get("use_head2") else "0"
        os.environ["USE_HEAD3_RERANK_REFUSAL"] = "1" if variant_spec.get("use_head3") else "0"
        os.environ["USE_HEAD4_DOC_ROUTER"] = "1" if use_h4_req else "0"
        os.environ["USE_HEAD5_SPAN"] = "1" if use_h5_req else "0"
        os.environ["USE_HEAD6_POLARITY"] = "1" if use_h6_req else "0"

        t_init0 = time.perf_counter()
        eval_eng, doc_summary, active_ids = _build_isolated_eval_engine(
            workspace_root=workspace_root,
            live_engine=live_engine,
            tmp_dir=tmp_dir,
            embed_backend=str(variant_spec.get("embed_backend", "hash")),
            doc_scope=doc_scope,
            selected_doc_ids=selected_doc_ids,
        )
        setup_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

        # Check whether Head 1..5 are genuinely operational (both heads.pt AND Struct-HOPE backbone checkpoint exist)
        head1_actual = False
        head2_actual = False
        head3_actual = False
        head4_actual = False
        head5_actual = False
        head6_actual = False
        heads_fallback_reason: Optional[str] = None
        if use_h1_req or variant_spec.get("use_head2") or variant_spec.get("use_head3") or use_h4_req or use_h5_req or use_h6_req:
            try:
                from src.unified_encoder.runtime import UnifiedEncoderRuntime
                from webapp.neural_encoder import _resolve_checkpoint_path

                backbone_ckpt = _resolve_checkpoint_path()
                heads_ckpt_ok = UnifiedEncoderRuntime.checkpoint_available()
                if not heads_ckpt_ok:
                    heads_fallback_reason = "Thiếu checkpoint checkpoints/unified_zero_llm/heads.pt"
                elif not backbone_ckpt.is_file():
                    heads_fallback_reason = f"Thiếu backbone Struct-HOPE ({backbone_ckpt.name}) nên Heads tự hạ về rule-based"
                else:
                    head1_actual = UnifiedEncoderRuntime.is_head1_enabled()
                    head2_actual = UnifiedEncoderRuntime.is_head2_enabled()
                    head3_actual = UnifiedEncoderRuntime.is_head3_enabled()
                    head4_actual = UnifiedEncoderRuntime.is_head4_enabled()
                    head5_actual = UnifiedEncoderRuntime.is_head5_enabled()
                    head6_actual = UnifiedEncoderRuntime.is_head6_enabled()
            except Exception as exc:
                heads_fallback_reason = f"{type(exc).__name__}: {exc}"

        sec_cfg = SectionPipelineConfig(
            enable_heading_chunking=True,
            enable_section_routing=bool(variant_spec.get("section_routing", True)),
            enable_small_to_big=bool(variant_spec.get("section_routing", True)),
            enable_out_of_scope_guard=bool(variant_spec.get("out_of_scope_guard", True)),
        )
        ret_cfg_dict = dict(variant_spec.get("retrieval_config") or {})
        use_hybrid = bool(variant_spec.get("use_hybrid_retrieval", True))

        # Warmup first query (not timed) so lazy runtime caches don't skew Q1 p95 latency
        if items:
            _ = eval_eng.answer_question(
                query=str(items[0]["query"]),
                mode=str(variant_spec.get("mode", "hybrid_sa_cms")),
                top_k=top_k,
                active_doc_ids=active_ids,
                allow_online=False,
                use_hybrid_retrieval=use_hybrid,
                retrieval_config=ret_cfg_dict,
                section_pipeline_config=sec_cfg,
            )

        predictions: List[Dict[str, Any]] = []
        for it in items:
            t0 = time.perf_counter()
            res = eval_eng.answer_question(
                query=str(it["query"]),
                mode=str(variant_spec.get("mode", "hybrid_sa_cms")),
                top_k=top_k,
                active_doc_ids=active_ids,
                allow_online=False,
                use_hybrid_retrieval=use_hybrid,
                retrieval_config=ret_cfg_dict,
                section_pipeline_config=sec_cfg,
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tel = res.get("telemetry") or {}
            predictions.append(
                {
                    "id": str(it["id"]),
                    "answer": str(res.get("answer") or ""),
                    "lead_answer": str(res.get("lead_answer") or ""),
                    "refused": bool(tel.get("refused", False)),
                    "citations": list(res.get("citations") or []),
                    "latency_ms": lat_ms,
                    "retrieval_mode": str(tel.get("retrieval_mode") or ""),
                    "telemetry": {
                        "v7_reasoning": tel.get("v7_reasoning") or {},
                        "extracted_span": tel.get("extracted_span") or "",
                        "polarity_label": tel.get("polarity_label") or "",
                    },
                }
            )

        enc = getattr(eval_eng.vector_store, "_neural_encoder", None)
        resolved_config = {
            "label": str(variant_spec.get("label") or ""),
            "requested_embed_backend": str(variant_spec.get("embed_backend", "hash")),
            "actual_embed_backend": str(getattr(eval_eng.vector_store, "embed_backend", "hash")),
            "embed_model": str(getattr(eval_eng.vector_store, "embed_model", "unknown")),
            "embed_device": str(getattr(enc, "device", "cpu") if enc is not None else "cpu"),
            "embed_fallback_reason": getattr(eval_eng.vector_store, "embed_fallback_reason", None),
            "vector_store_backend": str(getattr(eval_eng.vector_store, "backend", "numpy_local")),
            "mode": str(variant_spec.get("mode", "hybrid_sa_cms")),
            "use_hybrid_retrieval": use_hybrid,
            "retrieval_engine": "hybrid_retrieval_rrf (4 kênh + RRF + Reranker)" if use_hybrid else "legacy_sa_cms_rag (đơn luồng)",
            "section_routing": bool(sec_cfg.enable_section_routing),
            "out_of_scope_guard": bool(sec_cfg.enable_out_of_scope_guard),
            "use_head1_requested": use_h1_req,
            "use_head1_active": head1_actual,
            "use_head2_requested": bool(variant_spec.get("use_head2", False)),
            "use_head2_active": head2_actual,
            "use_head3_requested": bool(variant_spec.get("use_head3", False)),
            "use_head3_active": head3_actual,
            "use_head4_requested": use_h4_req,
            "use_head4_active": head4_actual,
            "use_head5_requested": use_h5_req,
            "use_head5_active": head5_actual,
            "use_head6_requested": use_h6_req,
            "use_head6_active": head6_actual,
            "heads_fallback_reason": heads_fallback_reason,
            "top_k": top_k,
            "setup_ms": setup_ms,
            "total_chunks": len(eval_eng.chunks),
            "doc_count": len(doc_summary),
        }

        eval_out = evaluate_predictions(items, predictions)
        return {
            "config": resolved_config,
            "documents": doc_summary,
            **eval_out,
        }
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        if eval_eng is not None:
            try:
                eval_eng.vector_store.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# Persistent Dataset & Run Manager
# =============================================================================
class RAGEvalManager:
    """Manages built-in + manual JSON/JSONL datasets and persisted A/B comparison runs."""

    BUILTIN_GOLD_ID = "builtin_vi_rag_6bucket"

    def __init__(self, workspace_root: Path) -> None:
        self.root = Path(workspace_root)
        self.base_dir = self.root / "webapp" / "data" / "rag_eval"
        self.datasets_dir = self.base_dir / "datasets"
        self.runs_dir = self.base_dir / "runs"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _builtin_gold_path(self) -> Path:
        return self.root / "tests" / "benchmarks" / "vi_rag_6bucket_gold.jsonl"

    def _load_builtin_dataset(self) -> Optional[Dict[str, Any]]:
        p = self._builtin_gold_path()
        if not p.is_file():
            return None
        parsed = parse_dataset_text(
            p.read_text(encoding="utf-8-sig"),
            default_name="VI-RAG 6-Bucket Gold (36 câu chuẩn có sẵn)",
            default_description=(
                "Bộ benchmark chuẩn tiếng Việt 36 câu chia 6 nhóm (heading, short substring, song ngữ, "
                "đơn sự kiện, phân biệt đa tài liệu, ngoài phạm vi) gắn với 5 tài liệu trong tests/benchmarks/corpus/."
            ),
        )
        summary = summarize_dataset_labels(parsed["items"])
        return {
            "dataset_id": self.BUILTIN_GOLD_ID,
            "name": parsed["name"],
            "description": parsed["description"],
            "source": "builtin",
            "format": "jsonl",
            "default_doc_scope": "benchmark_corpus",
            "file_path": "tests/benchmarks/vi_rag_6bucket_gold.jsonl",
            "created_at": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
            **summary,
            "items": parsed["items"],
        }

    def list_datasets(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        builtin = self._load_builtin_dataset()
        if builtin is not None:
            meta = {k: v for k, v in builtin.items() if k != "items"}
            meta["preview_queries"] = [it["query"] for it in builtin["items"][:3]]
            out.append(meta)

        custom_files = sorted(self.datasets_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for fp in custom_files:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                items = data.get("items") or []
                summary = summarize_dataset_labels(items)
                out.append(
                    {
                        "dataset_id": str(data.get("dataset_id") or fp.stem),
                        "name": str(data.get("name") or fp.stem),
                        "description": str(data.get("description") or ""),
                        "source": "custom",
                        "format": str(data.get("format") or "json"),
                        "default_doc_scope": str(data.get("default_doc_scope") or "active_kb"),
                        "created_at": str(data.get("created_at") or ""),
                        **summary,
                        "preview_queries": [it.get("query", "") for it in items[:3]],
                    }
                )
            except Exception:
                continue
        return out

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        if dataset_id == self.BUILTIN_GOLD_ID:
            return self._load_builtin_dataset()
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", dataset_id or "")
        if not safe_id:
            return None
        fp = self.datasets_dir / f"{safe_id}.json"
        if not fp.is_file():
            return None
        data = json.loads(fp.read_text(encoding="utf-8"))
        items = data.get("items") or []
        summary = summarize_dataset_labels(items)
        return {
            **data,
            **summary,
            "items": items,
        }

    def save_custom_dataset(
        self,
        *,
        raw_text: str,
        name: str = "",
        description: str = "",
        default_doc_scope: str = "active_kb",
    ) -> Dict[str, Any]:
        parsed = parse_dataset_text(
            raw_text,
            default_name=name.strip() or f"Dataset thủ công {datetime.now().strftime('%H:%M:%S')}",
            default_description=description.strip(),
        )
        final_name = name.strip() or parsed["name"]
        final_desc = description.strip() or parsed["description"]
        slug = re.sub(r"[^a-z0-9]+", "_", strip_accents(final_name.lower())).strip("_")[:28] or "dataset"
        dataset_id = f"ds_{slug}_{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        summary = summarize_dataset_labels(parsed["items"])

        record = {
            "dataset_id": dataset_id,
            "name": final_name,
            "description": final_desc,
            "source": "custom",
            "format": parsed["format"],
            "default_doc_scope": default_doc_scope if default_doc_scope in ("active_kb", "benchmark_corpus") else "active_kb",
            "created_at": now_iso,
            "sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16],
            "items": parsed["items"],
        }
        fp = self.datasets_dir / f"{dataset_id}.json"
        fp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            **{k: v for k, v in record.items() if k != "items"},
            **summary,
            "preview_queries": [it["query"] for it in parsed["items"][:3]],
        }

    def delete_custom_dataset(self, dataset_id: str) -> bool:
        if dataset_id == self.BUILTIN_GOLD_ID:
            raise ValueError("Không thể xóa bộ dataset mẫu có sẵn.")
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", dataset_id or "")
        if not safe_id:
            return False
        fp = self.datasets_dir / f"{safe_id}.json"
        if not fp.is_file():
            return False
        fp.unlink(missing_ok=True)
        return True

    def list_runs(self, limit: int = 30) -> List[Dict[str, Any]]:
        run_files = sorted(self.runs_dir.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
        out: List[Dict[str, Any]] = []
        for fp in run_files:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                out.append(
                    {
                        "run_id": data.get("run_id", fp.stem),
                        "created_at": data.get("created_at", ""),
                        "dataset_id": data.get("dataset", {}).get("dataset_id", ""),
                        "dataset_name": data.get("dataset", {}).get("name", ""),
                        "total_queries": data.get("dataset", {}).get("total_queries", 0),
                        "profile_id": data.get("profile", {}).get("id", ""),
                        "profile_name": data.get("profile", {}).get("short_name", ""),
                        "doc_scope": data.get("doc_scope", "active_kb"),
                        "doc_count": len(data.get("documents") or []),
                        "duration_sec": data.get("duration_sec", 0.0),
                        "headline": data.get("headline") or {},
                    }
                )
            except Exception:
                continue
        return out

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", run_id or "")
        if not safe_id:
            return None
        fp = self.runs_dir / f"{safe_id}.json"
        if not fp.is_file():
            return None
        return json.loads(fp.read_text(encoding="utf-8"))

    def delete_run(self, run_id: str) -> bool:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", run_id or "")
        if not safe_id:
            return False
        fp = self.runs_dir / f"{safe_id}.json"
        if not fp.is_file():
            return False
        fp.unlink(missing_ok=True)
        return True

    def run_comparison(
        self,
        *,
        live_engine: DocumentRAGEngine,
        dataset_id: Optional[str] = None,
        inline_text: Optional[str] = None,
        inline_name: str = "",
        profile_id: str = "full_architecture",
        doc_scope: str = "active_kb",
        selected_doc_ids: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Executes a controlled head-to-head comparison and persists the full report."""
        profile = COMPARISON_PROFILES.get(profile_id)
        if profile is None:
            raise ValueError(f"Profile đối chiếu '{profile_id}' không hợp lệ. Chọn: {', '.join(COMPARISON_PROFILES.keys())}.")

        if doc_scope not in ("active_kb", "benchmark_corpus"):
            raise ValueError("Phạm vi tài liệu phải là 'active_kb' hoặc 'benchmark_corpus'.")

        if inline_text and inline_text.strip():
            parsed = parse_dataset_text(
                inline_text,
                default_name=inline_name.strip() or "Dataset chạy nhanh (inline)",
            )
            ds_obj = {
                "dataset_id": "inline_adhoc",
                "name": parsed["name"],
                "description": parsed["description"],
                "source": "inline",
                "format": parsed["format"],
                **summarize_dataset_labels(parsed["items"]),
                "items": parsed["items"],
            }
        elif dataset_id:
            loaded = self.get_dataset(dataset_id)
            if loaded is None:
                raise KeyError(f"Không tìm thấy dataset '{dataset_id}'.")
            ds_obj = loaded
        else:
            raise ValueError("Vui lòng chọn một dataset có sẵn hoặc cung cấp nội dung JSON/JSONL.")

        items = ds_obj["items"]
        clamped_top_k = max(1, min(10, int(top_k)))
        t_start = time.perf_counter()

        with _EVAL_RUN_LOCK:
            base_res = _run_variant(
                variant_spec=profile["baseline"],
                items=items,
                workspace_root=self.root,
                live_engine=live_engine,
                doc_scope=doc_scope,
                selected_doc_ids=selected_doc_ids,
                top_k=clamped_top_k,
            )
            imp_res = _run_variant(
                variant_spec=profile["improved"],
                items=items,
                workspace_root=self.root,
                live_engine=live_engine,
                doc_scope=doc_scope,
                selected_doc_ids=selected_doc_ids,
                top_k=clamped_top_k,
            )

        duration_sec = round(time.perf_counter() - t_start, 2)

        # Build unified metric delta summary
        metric_comparison: Dict[str, Dict[str, Any]] = {}
        for m_key, b_m in base_res["metrics"].items():
            i_m = imp_res["metrics"][m_key]
            b_val = b_m["value"]
            i_val = i_m["value"]
            delta: Optional[float] = None
            improved_flag: Optional[bool] = None
            if b_val is not None and i_val is not None:
                delta = round(i_val - b_val, 4)
                if abs(delta) < 1e-6:
                    improved_flag = None
                else:
                    improved_flag = (delta > 0) if b_m["higher_is_better"] else (delta < 0)
            metric_comparison[m_key] = {
                "applicable": b_m["applicable"] and i_m["applicable"],
                "labeled_count": b_m["labeled_count"],
                "total_count": b_m["total_count"],
                "unit": b_m["unit"],
                "higher_is_better": b_m["higher_is_better"],
                "reason": b_m["reason"],
                "baseline": b_val,
                "improved": i_val,
                "delta": delta,
                "improved_better": improved_flag,
            }

        # Merge per-item comparison rows
        base_by_id = {r["id"]: r for r in base_res["items"]}
        imp_by_id = {r["id"]: r for r in imp_res["items"]}
        item_comparisons: List[Dict[str, Any]] = []
        for it in items:
            qid = str(it["id"])
            b_it = base_by_id.get(qid, {})
            i_it = imp_by_id.get(qid, {})
            item_comparisons.append(
                {
                    "id": qid,
                    "query": it["query"],
                    "bucket": it.get("bucket", ""),
                    "should_refuse": it.get("should_refuse"),
                    "gold_doc_ids": it.get("gold_doc_ids", []),
                    "gold_doc_names": it.get("gold_doc_names", []),
                    "gold_answer": it.get("gold_answer"),
                    "required_facts": it.get("required_facts", []),
                    "baseline": b_it,
                    "improved": i_it,
                    "outcome_diff": (
                        "improved_win"
                        if (i_it.get("passed") is True and b_it.get("passed") is False)
                        else (
                            "baseline_win"
                            if (b_it.get("passed") is True and i_it.get("passed") is False)
                            else "same"
                        )
                    ),
                }
            )

        # Merge per-bucket comparison
        all_buckets = sorted(set(base_res["by_bucket"].keys()) | set(imp_res["by_bucket"].keys()))
        bucket_comparison = [
            {
                "bucket": b_name,
                "n": (imp_res["by_bucket"].get(b_name) or base_res["by_bucket"].get(b_name) or {}).get("n", 0),
                "baseline_pass_rate": (base_res["by_bucket"].get(b_name) or {}).get("pass_rate"),
                "improved_pass_rate": (imp_res["by_bucket"].get(b_name) or {}).get("pass_rate"),
            }
            for b_name in all_buckets
        ]

        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_path = self.runs_dir / f"{run_id}.json"
        rel_result_file = (
            str(out_path.relative_to(self.root)).replace("\\", "/")
            if out_path.is_relative_to(self.root)
            else str(out_path)
        )

        report: Dict[str, Any] = {
            "run_id": run_id,
            "result_file": rel_result_file,
            "created_at": created_at,
            "duration_sec": duration_sec,
            "doc_scope": doc_scope,
            "documents": imp_res["documents"],
            "dataset": {
                "dataset_id": ds_obj["dataset_id"],
                "name": ds_obj["name"],
                "description": ds_obj.get("description", ""),
                "source": ds_obj.get("source", "custom"),
                "total_queries": ds_obj["total_queries"],
                "label_counts": ds_obj["label_counts"],
                "available_metrics": ds_obj["available_metrics"],
            },
            "profile": {
                "id": profile["id"],
                "name": profile["name"],
                "short_name": profile["short_name"],
                "description": profile["description"],
            },
            "pass_criteria": DATASET_FORMAT_GUIDE["pass_criteria_summary"],
            "configs": {
                "baseline": base_res["config"],
                "improved": imp_res["config"],
            },
            "metrics": metric_comparison,
            "refusal_counts": {
                "baseline": base_res["refusal_counts"],
                "improved": imp_res["refusal_counts"],
            },
            "error_counts": {
                "baseline": base_res["error_counts"],
                "improved": imp_res["error_counts"],
            },
            "by_bucket": bucket_comparison,
            "items": item_comparisons,
            "headline": {
                "baseline_pass_rate": metric_comparison["pass_rate"]["baseline"],
                "improved_pass_rate": metric_comparison["pass_rate"]["improved"],
                "baseline_recall_at_5": metric_comparison["recall_at_5"]["baseline"],
                "improved_recall_at_5": metric_comparison["recall_at_5"]["improved"],
                "baseline_output_tokens_avg": metric_comparison["output_tokens_avg"]["baseline"],
                "improved_output_tokens_avg": metric_comparison["output_tokens_avg"]["improved"],
                "baseline_output_tokens_total": metric_comparison["output_tokens_total"]["baseline"],
                "improved_output_tokens_total": metric_comparison["output_tokens_total"]["improved"],
                "baseline_p50_ms": metric_comparison["latency_p50_ms"]["baseline"],
                "improved_p50_ms": metric_comparison["latency_p50_ms"]["improved"],
            },
        }

        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    # -------------------------------------------------------------------------
    # All Code-Provided Datasets Aggregate Comparison (100% Real File-Backed)
    # -------------------------------------------------------------------------
    @property
    def all_datasets_result_path(self) -> Path:
        return self.root / "results" / "rag_all_datasets_comparison.json"

    def get_all_datasets_comparison(self) -> Optional[Dict[str, Any]]:
        """Reads the recorded all-datasets comparison strictly from disk (zero fabrication)."""
        p = self.all_datasets_result_path
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("result_file", "results/rag_all_datasets_comparison.json")
                return data
        except Exception:
            return None
        return None

    def _discover_code_dataset_bundles(
        self,
        *,
        max_per_large_dataset: int = 60,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """
        Loads ALL datasets provided in the repository strictly from real files on disk:
          1. tests/benchmarks/vi_rag_6bucket_gold.jsonl + tests/benchmarks/corpus/*.md
          2. data/vn_sacms_eval_benchmark.json
          3. data/struct_hope_bin/val_qa_benchmark.json
          4. data/external_vi_qa/uit_viquad2_val.jsonl
          5. data/external_vi_qa/vimqa_val.jsonl
        """
        rng = random.Random(seed)
        bundles: List[Dict[str, Any]] = []

        # 1. VI-RAG 6-Bucket Gold (36 queries, 5 Vietnamese corpus docs)
        p_6b = self.root / "tests" / "benchmarks" / "vi_rag_6bucket_gold.jsonl"
        c_6b = self.root / "tests" / "benchmarks" / "corpus"
        if p_6b.is_file() and c_6b.is_dir():
            parsed = parse_dataset_text(p_6b.read_text(encoding="utf-8-sig"), default_name="VI-RAG 6-Bucket Gold")
            docs = []
            for fp in sorted(c_6b.glob("*.md"), key=lambda x: x.name):
                docs.append((fp.stem, fp.name, fp.read_text(encoding="utf-8-sig")))
            if docs and parsed["items"]:
                bundles.append({
                    "dataset_id": "vi_rag_6bucket_gold",
                    "name": "VI-RAG 6-Bucket Gold",
                    "source_file": "tests/benchmarks/vi_rag_6bucket_gold.jsonl",
                    "source_total_rows": len(parsed["items"]),
                    "docs": docs,
                    "items": parsed["items"],
                })

        # 2. VN SA-CMS Structured QA (18 queries, 4 Vietnamese docs)
        p_vn = self.root / "data" / "vn_sacms_eval_benchmark.json"
        if p_vn.is_file():
            vn_data = json.loads(p_vn.read_text(encoding="utf-8"))
            docs = [
                (str(d["doc_id"]), str(d.get("doc_name") or d["doc_id"]), str(d.get("text") or ""))
                for d in (vn_data.get("vietnamese_docs") or [])
                if d.get("text")
            ]
            items = []
            for idx, q in enumerate(vn_data.get("vietnamese_qa") or [], 1):
                ans_flag = bool(q.get("answerable", True))
                items.append({
                    "id": str(q.get("qid") or f"vn_{idx:02d}"),
                    "query": str(q.get("query") or "").strip(),
                    "bucket": str(q.get("expected_intent") or "vn_sacms"),
                    "should_refuse": not ans_flag,
                    "gold_doc_ids": [str(q["gold_doc_id"])] if (ans_flag and q.get("gold_doc_id")) else [],
                    "gold_doc_names": [],
                    "gold_chunk_ids": [],
                    "gold_section_keywords": [],
                    "gold_answer": str(q.get("gold_answer") or "").strip() if ans_flag else None,
                    "required_facts": list(q.get("key_facts") or []) if ans_flag else [],
                })
            items = [it for it in items if it["query"]]
            if docs and items:
                bundles.append({
                    "dataset_id": "vn_sacms_eval_benchmark",
                    "name": "VN SA-CMS Structured QA",
                    "source_file": "data/vn_sacms_eval_benchmark.json",
                    "source_total_rows": len(items),
                    "docs": docs,
                    "items": items,
                })

        # 3. HotpotQA Val Benchmark EN (100 queries, 103 docs)
        p_hp = self.root / "data" / "struct_hope_bin" / "val_qa_benchmark.json"
        if p_hp.is_file():
            hp_data = json.loads(p_hp.read_text(encoding="utf-8"))
            docs_all = [
                (str(d["document_id"]), str(d.get("title") or d["document_id"]), str(d.get("text") or ""))
                for d in (hp_data.get("documents") or [])
                if d.get("text")
            ]
            qs_all = list(hp_data.get("questions") or [])
            total_hp = len(qs_all)
            if max_per_large_dataset > 0 and len(qs_all) > max_per_large_dataset:
                qs_sampled = list(qs_all)
                rng.shuffle(qs_sampled)
                qs_sampled = qs_sampled[:max_per_large_dataset]
            else:
                qs_sampled = qs_all
            needed_doc_ids = {str(q.get("document_id") or "") for q in qs_sampled if q.get("document_id")}
            docs_sel = [d for d in docs_all if d[0] in needed_doc_ids] or docs_all[:60]
            items = []
            for idx, q in enumerate(qs_sampled, 1):
                g_ans = str(q.get("gold_answer") or "").strip()
                items.append({
                    "id": str(q.get("question_id") or f"hp_{idx:03d}"),
                    "query": str(q.get("question") or "").strip(),
                    "bucket": "hotpotqa_en",
                    "should_refuse": not bool(q.get("answerable", True)),
                    "gold_doc_ids": [str(q["document_id"])] if q.get("document_id") else [],
                    "gold_doc_names": [],
                    "gold_chunk_ids": [],
                    "gold_section_keywords": [],
                    "gold_answer": g_ans or None,
                    "required_facts": [g_ans] if (g_ans and len(g_ans) <= 80 and g_ans.lower() not in ("yes", "no")) else [],
                })
            items = [it for it in items if it["query"]]
            if docs_sel and items:
                bundles.append({
                    "dataset_id": "hotpotqa_val_benchmark",
                    "name": "HotpotQA Val Benchmark (EN)",
                    "source_file": "data/struct_hope_bin/val_qa_benchmark.json",
                    "source_total_rows": total_hp,
                    "docs": docs_sel,
                    "items": items,
                })

        # 4. UIT-ViQuAD 2.0 Validation (stratified deterministic sample with answerable + unanswerable)
        p_vq = self.root / "data" / "external_vi_qa" / "uit_viquad2_val.jsonl"
        if p_vq.is_file():
            vq_rows = [json.loads(ln) for ln in p_vq.read_text(encoding="utf-8").splitlines() if ln.strip()]
            total_vq = len(vq_rows)
            vq_ans = [r for r in vq_rows if not r.get("is_impossible")]
            vq_unans = [r for r in vq_rows if r.get("is_impossible")]
            rng.shuffle(vq_ans)
            rng.shuffle(vq_unans)
            if max_per_large_dataset > 0:
                n_un = min(len(vq_unans), max(1, max_per_large_dataset // 3))
                n_an = min(len(vq_ans), max_per_large_dataset - n_un)
                vq_sel = vq_ans[:n_an] + vq_unans[:n_un]
            else:
                vq_sel = vq_ans + vq_unans

            doc_map: Dict[str, Tuple[str, str, List[str]]] = {}
            items = []
            for idx, r in enumerate(vq_sel, 1):
                title = str(r.get("title") or f"ViQuAD_{idx}").strip()
                ctx = str(r.get("context") or "").strip()
                if not ctx or not r.get("question"):
                    continue
                t_key = strip_accents(title.lower())
                if t_key not in doc_map:
                    did = f"viquad_doc_{len(doc_map) + 1:03d}"
                    doc_map[t_key] = (did, f"{title}.md", [f"# {title}\n\n{ctx}"])
                else:
                    did, dname, parts = doc_map[t_key]
                    if ctx not in parts:
                        parts.append(ctx)
                did = doc_map[t_key][0]
                is_imp = bool(r.get("is_impossible"))
                ans_txt = str(r.get("answer") or "").strip()
                items.append({
                    "id": str(r.get("id") or f"vq_{idx:03d}"),
                    "query": str(r["question"]).strip(),
                    "bucket": "uit_viquad2_unans" if is_imp else "uit_viquad2_ans",
                    "should_refuse": is_imp,
                    "gold_doc_ids": [] if is_imp else [did],
                    "gold_doc_names": [],
                    "gold_chunk_ids": [],
                    "gold_section_keywords": [],
                    "gold_answer": None if is_imp else (ans_txt or None),
                    "required_facts": [] if is_imp else ([ans_txt] if (ans_txt and len(ans_txt) <= 80) else []),
                })
            docs = [(did, dname, "\n\n".join(parts)) for did, dname, parts in doc_map.values()]
            if docs and items:
                bundles.append({
                    "dataset_id": "uit_viquad2_val",
                    "name": "UIT-ViQuAD 2.0 Validation (VI)",
                    "source_file": "data/external_vi_qa/uit_viquad2_val.jsonl",
                    "source_total_rows": total_vq,
                    "docs": docs,
                    "items": items,
                })

        # 5. ViMQA Validation (Vietnamese multi-hop QA with supporting facts + distractors)
        p_vm = self.root / "data" / "external_vi_qa" / "vimqa_val.jsonl"
        if p_vm.is_file():
            vm_rows = [json.loads(ln) for ln in p_vm.read_text(encoding="utf-8").splitlines() if ln.strip()]
            total_vm = len(vm_rows)
            rng.shuffle(vm_rows)
            vm_sel = vm_rows[:max_per_large_dataset] if max_per_large_dataset > 0 else vm_rows

            doc_map_vm: Dict[str, Tuple[str, str, str]] = {}
            items = []
            for idx, r in enumerate(vm_sel, 1):
                q = str(r.get("question") or "").strip()
                ans_txt = str(r.get("answer") or "").strip()
                paras = list(r.get("paragraphs") or [])
                sf_titles = {str(sf.get("title") or "").strip() for sf in (r.get("supporting_facts") or []) if sf.get("title")}
                if not q or not paras:
                    continue
                # Include gold supporting paragraphs + up to 1 distractor per question to form multi-doc pool
                gold_ps = [p for p in paras if str(p.get("title") or "").strip() in sf_titles]
                dist_ps = [p for p in paras if str(p.get("title") or "").strip() not in sf_titles]
                chosen_ps = (gold_ps + dist_ps[:1]) if gold_ps else paras[:2]

                gold_doc_ids: List[str] = []
                for p in chosen_ps:
                    t = str(p.get("title") or "").strip()
                    txt = str(p.get("text") or "").strip()
                    if not t or not txt:
                        continue
                    tk = strip_accents(t.lower())
                    if tk not in doc_map_vm:
                        did = f"vimqa_doc_{len(doc_map_vm) + 1:03d}"
                        doc_map_vm[tk] = (did, f"{t}.md", f"# {t}\n\n{txt}")
                    did = doc_map_vm[tk][0]
                    if t in sf_titles and did not in gold_doc_ids:
                        gold_doc_ids.append(did)

                is_yn = ans_txt.lower() in ("đúng", "không", "có", "yes", "no")
                items.append({
                    "id": str(r.get("id") or f"vm_{idx:03d}"),
                    "query": q,
                    "bucket": f"vimqa_{r.get('type') or 'multihop'}",
                    "should_refuse": False,
                    "gold_doc_ids": gold_doc_ids,
                    "gold_doc_names": [],
                    "gold_chunk_ids": [],
                    "gold_section_keywords": [],
                    "gold_answer": ans_txt or None,
                    "required_facts": [ans_txt] if (ans_txt and not is_yn and len(ans_txt) <= 80) else [],
                })
            docs = list(doc_map_vm.values())
            if docs and items:
                bundles.append({
                    "dataset_id": "vimqa_val",
                    "name": "ViMQA Validation (Multi-hop VI)",
                    "source_file": "data/external_vi_qa/vimqa_val.jsonl",
                    "source_total_rows": total_vm,
                    "docs": docs,
                    "items": items,
                })

        return bundles

    @staticmethod
    def _run_variant_on_bundle(
        *,
        variant_spec: Dict[str, Any],
        docs: Sequence[Tuple[str, str, str]],
        items: Sequence[Dict[str, Any]],
        live_engine: DocumentRAGEngine,
        top_k: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        """Runs a single variant in isolation against an explicit list of (doc_id, doc_name, text) documents."""
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"rag_suite_{variant_spec['embed_backend']}_"))
        eval_eng: Optional[DocumentRAGEngine] = None
        prev_env = {
            "USE_HEAD1_CONTRASTIVE": os.environ.get("USE_HEAD1_CONTRASTIVE"),
            "USE_HEAD2_STRUCTURE": os.environ.get("USE_HEAD2_STRUCTURE"),
            "USE_HEAD3_RERANK_REFUSAL": os.environ.get("USE_HEAD3_RERANK_REFUSAL"),
            "USE_HEAD4_DOC_ROUTER": os.environ.get("USE_HEAD4_DOC_ROUTER"),
            "USE_HEAD5_SPAN": os.environ.get("USE_HEAD5_SPAN"),
            "USE_HEAD6_POLARITY": os.environ.get("USE_HEAD6_POLARITY"),
        }
        try:
            is_sh_req = str(variant_spec.get("embed_backend", "hash")).lower() == "struct_hope"
            use_h1_req = bool(variant_spec.get("use_head1", is_sh_req))
            use_h4_req = bool(variant_spec.get("use_head4", is_sh_req))
            use_h5_req = bool(variant_spec.get("use_head5", is_sh_req))
            use_h6_req = bool(variant_spec.get("use_head6", is_sh_req))
            os.environ["USE_HEAD1_CONTRASTIVE"] = "1" if use_h1_req else "0"
            os.environ["USE_HEAD2_STRUCTURE"] = "1" if variant_spec.get("use_head2") else "0"
            os.environ["USE_HEAD3_RERANK_REFUSAL"] = "1" if variant_spec.get("use_head3") else "0"
            os.environ["USE_HEAD4_DOC_ROUTER"] = "1" if use_h4_req else "0"
            os.environ["USE_HEAD5_SPAN"] = "1" if use_h5_req else "0"
            os.environ["USE_HEAD6_POLARITY"] = "1" if use_h6_req else "0"

            t_init0 = time.perf_counter()
            eval_eng = DocumentRAGEngine.__new__(DocumentRAGEngine)
            eval_eng.root = tmp_dir
            eval_eng.section_pipeline_config = SectionPipelineConfig()
            eval_eng.uploads_dir = tmp_dir / "webapp" / "uploads"
            eval_eng.uploads_dir.mkdir(parents=True, exist_ok=True)
            eval_eng._hidden_builtins_path = eval_eng.uploads_dir / ".hidden_builtins.json"
            eval_eng._hidden_builtins = set()
            eval_eng.documents = {}
            eval_eng.chunks = []
            eval_eng._chunk_by_id = {}
            eval_eng._df = {}
            eval_eng._avg_dl = 1.0
            eval_eng._total_tokens_len = 0
            eval_eng.vector_store = LocalVectorStore(
                tmp_dir / "webapp" / "data",
                dim=384,
                preferred="numpy",
                embed_backend=str(variant_spec.get("embed_backend", "hash")),
            )
            eval_eng.cms_memory = MultiTimescaleMemory(max_cached_docs=max(64, len(docs) + 16))
            eval_eng.hybrid_retriever = HybridRetrievalEngine(
                default_config=HybridRetrievalConfig(),
                expand_tokens_fn=lambda q, inc_ml: expand_query_tokens(q, include_ml_synonyms=inc_ml),
            )
            eval_eng.synthesizer = StructuredExtractiveSynthesizer()
            eval_eng.neural_bridge = live_engine.neural_bridge
            eval_eng._self_study_cache = {}

            active_ids: List[str] = []
            for did, dname, text in docs:
                eval_eng._add_document_from_text(
                    doc_id=did,
                    name=dname,
                    source_path=dname,
                    text=text,
                    category="suite",
                    is_markdown=True,
                )
                active_ids.append(did)

            eval_eng._recompute_bm25_stats()
            if eval_eng.chunks:
                eval_eng.vector_store.upsert_chunks(
                    [
                        {
                            "chunk_id": ch.chunk_id,
                            "doc_id": ch.doc_id,
                            "doc_name": ch.doc_name,
                            "section": ch.section,
                            "text": ch.text,
                        }
                        for ch in eval_eng.chunks
                    ]
                )
            eval_eng.prewarm_unified_cache()
            setup_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

            head1_actual = False
            head2_actual = False
            head3_actual = False
            head4_actual = False
            head5_actual = False
            head6_actual = False
            heads_fallback_reason: Optional[str] = None
            if use_h1_req or variant_spec.get("use_head2") or variant_spec.get("use_head3") or use_h4_req or use_h5_req or use_h6_req:
                try:
                    from src.unified_encoder.runtime import UnifiedEncoderRuntime
                    from webapp.neural_encoder import _resolve_checkpoint_path

                    backbone_ckpt = _resolve_checkpoint_path()
                    if not UnifiedEncoderRuntime.checkpoint_available():
                        heads_fallback_reason = "Thiếu checkpoint checkpoints/unified_zero_llm/heads.pt"
                    elif not backbone_ckpt.is_file():
                        heads_fallback_reason = f"Thiếu backbone Struct-HOPE ({backbone_ckpt.name}) nên Heads tự hạ về rule-based"
                    else:
                        head1_actual = UnifiedEncoderRuntime.is_head1_enabled()
                        head2_actual = UnifiedEncoderRuntime.is_head2_enabled()
                        head3_actual = UnifiedEncoderRuntime.is_head3_enabled()
                        head4_actual = UnifiedEncoderRuntime.is_head4_enabled()
                        head5_actual = UnifiedEncoderRuntime.is_head5_enabled()
                        head6_actual = UnifiedEncoderRuntime.is_head6_enabled()
                except Exception as exc:
                    heads_fallback_reason = f"{type(exc).__name__}: {exc}"

            sec_cfg = SectionPipelineConfig(
                enable_heading_chunking=True,
                enable_section_routing=bool(variant_spec.get("section_routing", True)),
                enable_small_to_big=bool(variant_spec.get("section_routing", True)),
                enable_out_of_scope_guard=bool(variant_spec.get("out_of_scope_guard", True)),
            )
            ret_cfg_dict = dict(variant_spec.get("retrieval_config") or {})
            use_hybrid = bool(variant_spec.get("use_hybrid_retrieval", True))

            if items:
                _ = eval_eng.answer_question(
                    query=str(items[0]["query"]),
                    mode=str(variant_spec.get("mode", "hybrid_sa_cms")),
                    top_k=top_k,
                    active_doc_ids=active_ids,
                    allow_online=False,
                    use_hybrid_retrieval=use_hybrid,
                    retrieval_config=ret_cfg_dict,
                    section_pipeline_config=sec_cfg,
                )

            predictions: List[Dict[str, Any]] = []
            for it in items:
                t0 = time.perf_counter()
                res = eval_eng.answer_question(
                    query=str(it["query"]),
                    mode=str(variant_spec.get("mode", "hybrid_sa_cms")),
                    top_k=top_k,
                    active_doc_ids=active_ids,
                    allow_online=False,
                    use_hybrid_retrieval=use_hybrid,
                    retrieval_config=ret_cfg_dict,
                    section_pipeline_config=sec_cfg,
                )
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                tel = res.get("telemetry") or {}
                predictions.append(
                    {
                        "id": str(it["id"]),
                        "answer": str(res.get("answer") or ""),
                        "lead_answer": str(res.get("lead_answer") or ""),
                        "refused": bool(tel.get("refused", False)),
                        "citations": list(res.get("citations") or []),
                        "latency_ms": lat_ms,
                        "retrieval_mode": str(tel.get("retrieval_mode") or ""),
                        "telemetry": {
                            "v7_reasoning": tel.get("v7_reasoning") or {},
                            "extracted_span": tel.get("extracted_span") or "",
                            "polarity_label": tel.get("polarity_label") or "",
                        },
                    }
                )

            enc = getattr(eval_eng.vector_store, "_neural_encoder", None)
            cfg_meta = {
                "label": str(variant_spec.get("label") or ""),
                "requested_embed_backend": str(variant_spec.get("embed_backend", "hash")),
                "actual_embed_backend": str(getattr(eval_eng.vector_store, "embed_backend", "hash")),
                "embed_model": str(getattr(eval_eng.vector_store, "embed_model", "unknown")),
                "embed_device": str(getattr(enc, "device", "cpu") if enc is not None else "cpu"),
                "embed_fallback_reason": getattr(eval_eng.vector_store, "embed_fallback_reason", None),
                "vector_store_backend": str(getattr(eval_eng.vector_store, "backend", "numpy_local")),
                "mode": str(variant_spec.get("mode", "hybrid_sa_cms")),
                "use_hybrid_retrieval": use_hybrid,
                "retrieval_engine": "hybrid_retrieval_rrf (4 kênh + RRF + Reranker)" if use_hybrid else "legacy_sa_cms_rag (đơn luồng)",
                "section_routing": bool(sec_cfg.enable_section_routing),
                "out_of_scope_guard": bool(sec_cfg.enable_out_of_scope_guard),
                "use_head1_requested": use_h1_req,
                "use_head1_active": head1_actual,
                "use_head2_requested": bool(variant_spec.get("use_head2", False)),
                "use_head2_active": head2_actual,
                "use_head3_requested": bool(variant_spec.get("use_head3", False)),
                "use_head3_active": head3_actual,
                "use_head4_requested": use_h4_req,
                "use_head4_active": head4_actual,
                "use_head5_requested": use_h5_req,
                "use_head5_active": head5_actual,
                "use_head6_requested": use_h6_req,
                "use_head6_active": head6_actual,
                "heads_fallback_reason": heads_fallback_reason,
                "top_k": top_k,
                "setup_ms": setup_ms,
                "total_chunks": len(eval_eng.chunks),
                "doc_count": len(docs),
            }
            eval_out = evaluate_predictions(items, predictions)
            return cfg_meta, predictions, eval_out
        finally:
            for k, prev in prev_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
            if eval_eng is not None:
                try:
                    eval_eng.vector_store.close()
                except Exception:
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _build_metric_comparison(base_metrics: Dict[str, Any], imp_metrics: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for m_key, b_m in base_metrics.items():
            i_m = imp_metrics[m_key]
            b_val = b_m["value"]
            i_val = i_m["value"]
            delta: Optional[float] = None
            improved_flag: Optional[bool] = None
            if b_val is not None and i_val is not None:
                delta = round(i_val - b_val, 4)
                if abs(delta) >= 1e-6:
                    improved_flag = (delta > 0) if b_m["higher_is_better"] else (delta < 0)
            out[m_key] = {
                "applicable": b_m["applicable"] and i_m["applicable"],
                "labeled_count": b_m["labeled_count"],
                "total_count": b_m["total_count"],
                "unit": b_m["unit"],
                "higher_is_better": b_m["higher_is_better"],
                "reason": b_m["reason"],
                "baseline": b_val,
                "improved": i_val,
                "delta": delta,
                "improved_better": improved_flag,
            }
        return out

    def run_all_datasets_comparison(
        self,
        *,
        live_engine: DocumentRAGEngine,
        profile_id: str = "full_architecture",
        max_per_large_dataset: int = 60,
        top_k: int = 5,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Runs Baseline vs Improved across ALL datasets provided in the repository and writes
        the exact measured report (per-dataset + pooled micro-average) to
        `results/rag_all_datasets_comparison.json`. Zero fabricated numbers.
        """
        profile = COMPARISON_PROFILES.get(profile_id)
        if profile is None:
            raise ValueError(f"Profile '{profile_id}' không hợp lệ.")

        bundles = self._discover_code_dataset_bundles(max_per_large_dataset=max_per_large_dataset, seed=seed)
        if not bundles:
            raise ValueError("Không tìm thấy tập dataset nào sẵn có trong mã nguồn để đối chiếu.")

        t_all0 = time.perf_counter()
        clamped_top_k = max(1, min(10, int(top_k)))

        pooled_items: List[Dict[str, Any]] = []
        pooled_base_preds: List[Dict[str, Any]] = []
        pooled_imp_preds: List[Dict[str, Any]] = []
        per_dataset_results: List[Dict[str, Any]] = []
        last_base_cfg: Dict[str, Any] = {}
        last_imp_cfg: Dict[str, Any] = {}
        total_docs_all = 0
        total_chunks_all = 0

        with _EVAL_RUN_LOCK:
            for b in bundles:
                t_ds0 = time.perf_counter()
                ds_id = b["dataset_id"]
                b_cfg, b_preds, b_eval = self._run_variant_on_bundle(
                    variant_spec=profile["baseline"],
                    docs=b["docs"],
                    items=b["items"],
                    live_engine=live_engine,
                    top_k=clamped_top_k,
                )
                i_cfg, i_preds, i_eval = self._run_variant_on_bundle(
                    variant_spec=profile["improved"],
                    docs=b["docs"],
                    items=b["items"],
                    live_engine=live_engine,
                    top_k=clamped_top_k,
                )
                last_base_cfg = b_cfg
                last_imp_cfg = i_cfg
                total_docs_all += len(b["docs"])
                total_chunks_all += int(i_cfg.get("total_chunks", 0))

                ds_metrics = self._build_metric_comparison(b_eval["metrics"], i_eval["metrics"])
                per_dataset_results.append({
                    "dataset_id": ds_id,
                    "name": b["name"],
                    "source_file": b["source_file"],
                    "source_total_rows": b["source_total_rows"],
                    "evaluated_queries": len(b["items"]),
                    "doc_count": len(b["docs"]),
                    "total_chunks": int(i_cfg.get("total_chunks", 0)),
                    "duration_sec": round(time.perf_counter() - t_ds0, 2),
                    "metrics": ds_metrics,
                    "refusal_counts": {
                        "baseline": b_eval["refusal_counts"],
                        "improved": i_eval["refusal_counts"],
                    },
                    "error_counts": {
                        "baseline": b_eval["error_counts"],
                        "improved": i_eval["error_counts"],
                    },
                })

                # Prefix IDs with dataset_id before pooling for exact micro-average evaluation
                for it in b["items"]:
                    it_copy = dict(it)
                    it_copy["id"] = f"{ds_id}::{it['id']}"
                    pooled_items.append(it_copy)
                for p in b_preds:
                    p_copy = dict(p)
                    p_copy["id"] = f"{ds_id}::{p['id']}"
                    pooled_base_preds.append(p_copy)
                for p in i_preds:
                    p_copy = dict(p)
                    p_copy["id"] = f"{ds_id}::{p['id']}"
                    pooled_imp_preds.append(p_copy)

        # True micro-average over all pooled questions across all discovered code datasets
        agg_base = evaluate_predictions(pooled_items, pooled_base_preds)
        agg_imp = evaluate_predictions(pooled_items, pooled_imp_preds)
        agg_metrics = self._build_metric_comparison(agg_base["metrics"], agg_imp["metrics"])

        duration_sec = round(time.perf_counter() - t_all0, 2)
        suite_id = f"suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        out_path = self.all_datasets_result_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        report: Dict[str, Any] = {
            "suite_id": suite_id,
            "data_origin": "measured_run",
            "result_file": "results/rag_all_datasets_comparison.json",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_sec": duration_sec,
            "seed": seed,
            "max_per_large_dataset": max_per_large_dataset,
            "top_k": clamped_top_k,
            "dataset_count": len(per_dataset_results),
            "total_evaluated_queries": len(pooled_items),
            "total_source_rows": sum(d["source_total_rows"] for d in per_dataset_results),
            "total_documents": total_docs_all,
            "total_chunks": total_chunks_all,
            "profile": {
                "id": profile["id"],
                "name": profile["name"],
                "short_name": profile["short_name"],
                "description": profile["description"],
            },
            "configs": {
                "baseline": last_base_cfg,
                "improved": last_imp_cfg,
            },
            "aggregate_metrics": agg_metrics,
            "aggregate_refusal_counts": {
                "baseline": agg_base["refusal_counts"],
                "improved": agg_imp["refusal_counts"],
            },
            "aggregate_error_counts": {
                "baseline": agg_base["error_counts"],
                "improved": agg_imp["error_counts"],
            },
            "per_dataset": per_dataset_results,
        }

        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(out_path)
        return report
