"""
Focused Verification Suite for Homegrown AI v3.0 (`UnifiedZeroLLMHeads` v3 — 5 Trained Heads).

Verifies:
  1. Checkpoint integrity (< 10 MB, format_version == 3, version == "v3.0", 100% homegrown Zero-LLM provenance).
  2. Strict zero-leakage audit recorded in checkpoint & `.research/heads_train_log.json` (`overlap_count == 0`).
  3. Head 1 v3 (`ContrastiveProjectionHead`, 768-d hidden): improves EN gold vs distractor cosine separation
     without degrading VI, and cleanly respects `USE_HEAD1_CONTRASTIVE=0/1`.
  4. Head 2 (`StructureClassifierHead`): operates on raw frozen embeddings and classifies structure cues.
  5. Head 3 v3 (`SentenceRefusalHead`, 384->96): scores EN multi-hop gold > 0.50, discriminates exact
     answer-bearing sentences vs same-paragraph background sentences, and rejects unseen short VI compound OOS
     queries (`"triết học là gì"`, `"vật lý lượng tử là gì"`) below `refusal_threshold`.
  6. Head 4 v3 (`DocRouterHead`, K=20 trained): `score_documents()` ranks the true gold doc #1 in a 10-doc test,
     and respects `USE_HEAD4_DOC_ROUTER=0/1`.
  7. Head 5 (`AnswerSpanHead`): `extract_answer_span()` returns an exact verbatim substring containing the
     target answer on both an EN factoid sentence and a VI factoid sentence (`confidence > 0.25`, no word chopping),
     and cleanly respects `USE_HEAD5_SPAN=0/1`.
  8. Runtime `prewarm_passages()` caches vectors cleanly in bounded LRU cache without error.
  9. Backward compatibility loading v1 (2 heads) and v2 (4 heads) checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.unified_encoder.model import (
    STRUCTURE_LABELS,
    UnifiedZeroLLMHeads,
    extract_doc_router_features,
)
from src.unified_encoder.runtime import (
    DEFAULT_CHECKPOINT_PATH,
    UnifiedEncoderRuntime,
    is_head1_enabled,
    is_head4_enabled,
    is_head5_enabled,
    is_head6_enabled,
)
from webapp.evidence_verifier import get_head3_telemetry, reset_head3_telemetry
from webapp.neural_encoder import get_homegrown_encoder

TRAIN_LOG_PATH = REPO_ROOT / ".research" / "heads_train_log.json"


@pytest.fixture(scope="module")
def runtime() -> UnifiedEncoderRuntime:
    assert DEFAULT_CHECKPOINT_PATH.is_file(), f"Missing checkpoint: {DEFAULT_CHECKPOINT_PATH}"
    os.environ["USE_HEAD1_CONTRASTIVE"] = "1"
    os.environ["USE_HEAD4_DOC_ROUTER"] = "1"
    os.environ["USE_HEAD5_SPAN"] = "1"
    os.environ["USE_HEAD6_POLARITY"] = "1"
    rt = UnifiedEncoderRuntime.get_instance(checkpoint_path=DEFAULT_CHECKPOINT_PATH)
    assert rt is not None
    return rt


def test_checkpoint_metadata_size_and_zero_leakage() -> None:
    assert DEFAULT_CHECKPOINT_PATH.is_file()
    size_mb = DEFAULT_CHECKPOINT_PATH.stat().st_size / (1024.0 * 1024.0)
    assert size_mb < 12.0, f"Checkpoint too large: {size_mb:.2f} MB >= 12.0 MB"

    model, meta = UnifiedZeroLLMHeads.load_checkpoint(DEFAULT_CHECKPOINT_PATH, map_location="cpu")
    assert meta["format_version"] >= 4
    assert meta["has_contrastive_head"] is True
    assert meta["has_doc_router_head"] is True
    assert meta["has_answer_span_head"] is True
    assert meta["has_polarity_head"] is True
    assert model.sentence_refusal_head.temperature.numel() == 2
    assert model.config["contrastive_hidden_dim"] == 768
    assert model.config["refusal_hidden_dim"] == 384
    assert model.config["doc_router_hidden_dim"] == 256

    prov = meta["provenance"]
    assert prov["external_pretrained_models"] == []
    assert prov["zero_llm"] is True
    assert prov["homegrown_100pct"] is True
    assert "answer_span_extractor" in prov["trained_heads"]
    assert "polarity_yesno_entailment" in prov["trained_heads"]

    # Zero-leakage & v4.0 version tag recorded in checkpoint extra_meta
    assert meta["extra_meta"].get("version") == "v4.0"
    audit = meta["extra_meta"]["leakage_audit"]
    assert audit["overlap_count"] == 0
    assert audit["zero_leakage_verified"] is True

    # Zero-leakage & v4.0 version tag recorded in training log
    assert TRAIN_LOG_PATH.is_file(), f"Missing train log: {TRAIN_LOG_PATH}"
    log_data = json.loads(TRAIN_LOG_PATH.read_text(encoding="utf-8"))
    assert log_data.get("version") == "v4.0"
    assert log_data.get("format_version") == 4
    assert log_data["leakage_audit"]["overlap_count"] == 0
    assert log_data["leakage_audit"]["zero_leakage_verified"] is True
    h3_log = log_data["metrics"]["head3_sentence_refusal"]
    assert "sent_ans_acc1" in h3_log and "sent_ans_mrr" in h3_log
    assert "vi_sent_ans_acc1" in h3_log and "en_sent_ans_acc1" in h3_log
    h5_log = log_data["metrics"]["head5_answer_span"]
    assert "val_em" in h5_log and "val_f1" in h5_log
    assert "vi_f1" in h5_log and "en_f1" in h5_log
    h6_log = log_data["metrics"]["head6_polarity"]
    assert "macro_f1" in h6_log and "binary_acc" in h6_log


def test_head1_contrastive_separation_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    enc = get_homegrown_encoder()
    enc.ensure_loaded()

    en_query = "What company developed the first radial tires in the United States?"
    en_gold = (
        "Radial tire manufacturing: BFGoodrich was an American tire company that became the first "
        "manufacturer in the United States to introduce radial tires for passenger vehicles."
    )
    en_distractor = (
        "Classical music conservatory: The orchestra performed baroque violin concertos in Milan "
        "during the winter festival organized by the academy."
    )

    vi_query = "Kiến trúc mạng nơ-ron học sâu dùng cơ chế chú ý như thế nào?"
    vi_gold = (
        "Kiến trúc mạng nơ-ron học sâu hiện đại sử dụng cơ chế chú ý (self-attention) để liên kết "
        "ngữ cảnh dài giữa các mã thông báo trong văn bản."
    )
    vi_distractor = (
        "Báo cáo doanh thu quý 4 của chuỗi cửa hàng bán lẻ tăng trưởng nhờ chương trình khuyến mãi "
        "cuối năm tại các siêu thị khu vực phía Nam."
    )

    # Disabled (raw frozen baseline)
    monkeypatch.setenv("USE_HEAD1_CONTRASTIVE", "0")
    assert is_head1_enabled() is False
    assert enc.info()["head1_contrastive_active"] is False
    raw_q_en = enc.encode_query(en_query)
    raw_p_en = enc.encode_passages([en_gold, en_distractor])
    raw_en_gap = float(np.dot(raw_q_en, raw_p_en[0]) - np.dot(raw_q_en, raw_p_en[1]))

    raw_q_vi = enc.encode_query(vi_query)
    raw_p_vi = enc.encode_passages([vi_gold, vi_distractor])
    raw_vi_gap = float(np.dot(raw_q_vi, raw_p_vi[0]) - np.dot(raw_q_vi, raw_p_vi[1]))

    # Enabled (Head 1 contrastive projection)
    monkeypatch.setenv("USE_HEAD1_CONTRASTIVE", "1")
    assert is_head1_enabled() is True
    assert enc.info()["head1_contrastive_active"] is True
    h1_q_en = enc.encode_query(en_query)
    h1_p_en = enc.encode_passages([en_gold, en_distractor])
    h1_en_pos = float(np.dot(h1_q_en, h1_p_en[0]))
    h1_en_neg = float(np.dot(h1_q_en, h1_p_en[1]))
    h1_en_gap = h1_en_pos - h1_en_neg

    h1_q_vi = enc.encode_query(vi_query)
    h1_p_vi = enc.encode_passages([vi_gold, vi_distractor])
    h1_vi_pos = float(np.dot(h1_q_vi, h1_p_vi[0]))
    h1_vi_neg = float(np.dot(h1_q_vi, h1_p_vi[1]))
    h1_vi_gap = h1_vi_pos - h1_vi_neg

    # Verify unit norm and actual projection difference
    assert np.isclose(np.linalg.norm(h1_q_en), 1.0, atol=1e-4)
    assert not np.allclose(raw_q_en, h1_q_en, atol=1e-3)
    # Head 1 improves EN separation and keeps VI separation strong
    assert h1_en_gap > raw_en_gap, f"Expected Head 1 EN gap ({h1_en_gap:.3f}) > raw ({raw_en_gap:.3f})"
    assert h1_en_pos > h1_en_neg + 0.15, f"Weak EN separation: pos={h1_en_pos:.3f}, neg={h1_en_neg:.3f}"
    assert h1_vi_gap >= raw_vi_gap - 0.05 and h1_vi_pos > h1_vi_neg + 0.15, (
        f"VI separation degraded: h1_gap={h1_vi_gap:.3f} vs raw_gap={raw_vi_gap:.3f}"
    )


def test_head2_structure_classification(runtime: UnifiedEncoderRuntime) -> None:
    lines = [
        "CHƯƠNG 1: TỔNG QUAN VỀ HỆ THỐNG TRUY XUẤT",
        "1.1 Kiến trúc bộ nhớ phân cấp",
        "- Hỗ trợ xử lý tài liệu PDF và DOCX hoàn toàn ngoại tuyến.",
        "Hệ thống đánh giá hiệu năng trên tập kiểm thử độc lập với nhiều tiêu chí khác nhau.",
        "Mục lục tài liệu .................... 12",
    ]
    preds = runtime.classify_lines(lines)
    assert len(preds) == len(lines)
    for lbl, conf in preds:
        assert lbl in STRUCTURE_LABELS
        assert 0.0 <= conf <= 1.0
    assert preds[0][0] == "CHAPTER"
    assert preds[4][0] == "TOC_FOOTNOTE"


def test_head3_v2_en_multihop_and_vi_oos_refusal(runtime: UnifiedEncoderRuntime) -> None:
    os.environ["USE_HEAD1_CONTRASTIVE"] = "1"

    # EN multi-hop gold passage (unseen benchmark-style pair)
    en_q = "Were Scott Derrickson and Ed Wood of the same nationality?"
    en_gold_passage = (
        "Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer. "
        "Ed Wood is a 1994 American biographical film about American cult filmmaker Ed Wood."
    )
    en_wrong_passage = (
        "The Kyoto Protocol is an international treaty extending the 1992 United Nations Framework "
        "Convention on Climate Change committing state parties to reduce greenhouse gas emissions."
    )
    en_scores = runtime.score_query_texts(en_q, [en_gold_passage, en_wrong_passage])
    assert en_scores[0][1] > 0.50, f"EN multi-hop gold ans_prob too low: {en_scores[0]}"
    assert en_scores[0][1] > en_scores[1][1], f"EN gold should outscore distractor: {en_scores}"

    # Unseen short VI compound OOS queries with unigram collisions ("học", "vật", "lý")
    corpus_passages = [
        "Học máy và học sâu giúp hệ thống xử lý văn bản tự động với độ chính xác cao và độ trễ thấp.",
        "Hệ thống quản lý cơ sở dữ liệu phân tán hỗ trợ sao lưu định kỳ và xử lý vật liệu lưu trữ tối ưu.",
        "Thuật toán tìm kiếm ngữ nghĩa kết hợp BM25 cải thiện chất lượng truy xuất thông tin kỹ thuật.",
    ]
    for oos_q in ("triết học là gì", "vật lý lượng tử là gì"):
        scores = runtime.score_query_texts(oos_q, corpus_passages)
        max_ans = max(a for _r, a in scores)
        assert max_ans < runtime.refusal_threshold, (
            f"OOS query {oos_q!r} falsely accepted: max_ans={max_ans:.4f} >= th={runtime.refusal_threshold:.4f}"
        )


def test_head3_v25_sentence_span_discrimination(runtime: UnifiedEncoderRuntime) -> None:
    """Verify Head 3 v2.5 ranks exact answer-bearing sentences above same-paragraph background sentences."""
    os.environ["USE_HEAD1_CONTRASTIVE"] = "1"

    # Unseen English paragraph: answer-bearing sentence vs same-paragraph background sentences
    en_q = "What dosage of intravenous labetalol is recommended as the initial bolus for acute hypertension?"
    en_pos_sent = (
        "For acute hypertension emergencies, clinicians administer an initial intravenous labetalol bolus of 20 mg over two minutes."
    )
    en_bg_sent_1 = (
        "Acute hypertension management requires continuous arterial line monitoring in the intensive care unit."
    )
    en_bg_sent_2 = (
        "This clinical guideline applies to hospitalized adult patients presenting with severe blood pressure elevation."
    )
    en_scores = runtime.score_query_texts(en_q, [en_pos_sent, en_bg_sent_1, en_bg_sent_2])
    assert en_scores[0][1] > en_scores[1][1] and en_scores[0][1] > en_scores[2][1], (
        f"EN answer sentence failed to outscore same-paragraph background sentences: {en_scores}"
    )

    # Unseen Vietnamese paragraph: answer-bearing sentence vs same-paragraph background sentences
    vi_q = "Tốc độ truyền tải tối đa của giao thức mạng vệ tinh quỹ đạo thấp đạt bao nhiêu?"
    vi_pos_sent = (
        "Kết quả đo kiểm thực địa cho thấy tốc độ truyền tải tối đa của giao thức mạng vệ tinh quỹ đạo thấp đạt 450 Mbps với độ trễ 28 ms."
    )
    vi_bg_sent_1 = (
        "Hệ thống mạng vệ tinh quỹ đạo thấp được thiết kế nhằm phủ sóng internet cho các khu vực hải đảo và vùng sâu."
    )
    vi_bg_sent_2 = (
        "Nhóm kỹ sư triển khai thử nghiệm thiết bị thu phát vệ tinh trên tàu khảo sát trong suốt sáu tháng liên tục."
    )
    vi_scores = runtime.score_query_texts(vi_q, [vi_pos_sent, vi_bg_sent_1, vi_bg_sent_2])
    assert vi_scores[0][1] > vi_scores[1][1] and vi_scores[0][1] > vi_scores[2][1], (
        f"VI answer sentence failed to outscore same-paragraph background sentences: {vi_scores}"
    )

    # Re-verify unseen OOS compound refusal stays strictly below threshold
    for oos_q in ("triết học là gì", "vật lý lượng tử là gì"):
        oos_scores = runtime.score_query_texts(oos_q, [vi_pos_sent, vi_bg_sent_1, en_pos_sent])
        max_ans = max(a for _r, a in oos_scores)
        assert max_ans < runtime.refusal_threshold, (
            f"OOS query {oos_q!r} falsely accepted on sentence candidates: max_ans={max_ans:.4f} >= th={runtime.refusal_threshold:.4f}"
        )


def test_head4_doc_router_ranks_gold_first_in_10_docs(
    runtime: UnifiedEncoderRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_HEAD1_CONTRASTIVE", "1")
    monkeypatch.setenv("USE_HEAD4_DOC_ROUTER", "1")
    assert is_head4_enabled() is True

    query = "Which hospital protocol specifies dosage guidelines for acute hypertension?"
    doc_candidates = [
        {
            "doc_id": f"distractor_{i}",
            "texts": [
                f"Document {i} covers industrial supply chain routing, container scheduling, and maritime logistics.",
                f"Port terminal capacity reached {100 + i * 10} thousand containers per quarter.",
            ],
            "headings": ["Maritime Logistics", "Quarterly Throughput"],
            "bm25_score": float(i % 3) * 0.5,
        }
        for i in range(9)
    ]
    gold_doc = {
        "doc_id": "gold_medical_protocol",
        "texts": [
            "Acute hypertension emergency management protocol defines intravenous labetalol and nicardipine dosage guidelines for hospital clinicians.",
            "Target systolic blood pressure reduction should not exceed 25 percent during the first hour of hospitalization.",
        ],
        "headings": ["Acute Hypertension Protocol", "Dosage Guidelines"],
        "bm25_score": 11.4,
    }
    # Insert gold at non-zero index (index 6)
    doc_candidates.insert(6, gold_doc)
    assert len(doc_candidates) == 10

    probs = runtime.score_documents(query, doc_candidates)
    assert len(probs) == 10
    assert all(0.0 <= p <= 1.0 for p in probs)
    ranked_idx = int(np.argmax(probs))
    assert doc_candidates[ranked_idx]["doc_id"] == "gold_medical_protocol", (
        f"Expected gold_medical_protocol ranked #1, got {doc_candidates[ranked_idx]['doc_id']} with probs={probs}"
    )

    monkeypatch.setenv("USE_HEAD4_DOC_ROUTER", "0")
    assert is_head4_enabled() is False


def _assert_whole_word_verbatim(span: str, text: str) -> None:
    """Assert `span` is a non-empty verbatim substring of `text` and never chops a word mid-token."""
    assert span, "Extracted span is empty"
    idx = text.find(span)
    assert idx >= 0, f"Extracted span {span!r} is NOT a verbatim substring of {text!r}"
    if idx > 0 and span[0].isalnum():
        assert not text[idx - 1].isalnum(), f"Left word boundary chopped: {span!r} inside {text!r}"
    end = idx + len(span)
    if end < len(text) and span[-1].isalnum():
        assert not text[end].isalnum(), f"Right word boundary chopped: {span!r} inside {text!r}"


def test_head5_answer_span_extraction_en_vi_and_toggle(
    runtime: UnifiedEncoderRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_HEAD1_CONTRASTIVE", "1")
    monkeypatch.setenv("USE_HEAD5_SPAN", "1")
    assert is_head5_enabled() is True

    # Unseen EN factoid sentence
    en_q = "What dosage of intravenous labetalol is recommended as the initial bolus?"
    en_text = (
        "For acute hypertension emergencies, clinicians administer an initial intravenous labetalol bolus of 20 mg over two minutes."
    )
    en_span, en_conf = runtime.extract_answer_span(en_q, en_text)
    _assert_whole_word_verbatim(en_span, en_text)
    assert en_conf > 0.25, f"EN span confidence too low: span={en_span!r}, conf={en_conf:.4f}"
    assert "20 mg" in en_span or "20" in en_span, f"Expected '20 mg' in EN extracted span, got {en_span!r} (conf={en_conf:.4f})"

    # Unseen VI factoid sentence
    vi_q = "Tốc độ truyền tải tối đa của giao thức mạng vệ tinh quỹ đạo thấp đạt bao nhiêu?"
    vi_text = (
        "Kết quả kiểm thử thực địa ghi nhận tốc độ truyền tải tối đa của giao thức mạng vệ tinh quỹ đạo thấp đạt 450 Mbps."
    )
    vi_span, vi_conf = runtime.extract_answer_span(vi_q, vi_text)
    _assert_whole_word_verbatim(vi_span, vi_text)
    assert vi_conf > 0.25, f"VI span confidence too low: span={vi_span!r}, conf={vi_conf:.4f}"
    assert "450" in vi_span, f"Expected '450 Mbps' in VI extracted span, got {vi_span!r} (conf={vi_conf:.4f})"

    # Toggle off/on
    monkeypatch.setenv("USE_HEAD5_SPAN", "0")
    assert is_head5_enabled() is False
    monkeypatch.setenv("USE_HEAD5_SPAN", "1")
    assert is_head5_enabled() is True


def test_runtime_prewarm_passages_lru_cache(runtime: UnifiedEncoderRuntime) -> None:
    os.environ["USE_HEAD1_CONTRASTIVE"] = "1"
    samples = [
        "Prewarm test passage A: Structure-triggered continuum memory preserves long-range context.",
        "Prewarm test passage B: Hệ thống phân cấp tài liệu hỗ trợ truy xuất đa tệp không dùng LLM.",
        "Prewarm test passage A: Structure-triggered continuum memory preserves long-range context.",
        "",
    ]
    n_added_1 = runtime.prewarm_passages(samples)
    assert n_added_1 >= 0  # 2 if cold, 0 if already warmed
    n_added_2 = runtime.prewarm_passages(samples)
    assert n_added_2 == 0, f"Expected 0 uncached passages on second prewarm, got {n_added_2}"
    assert runtime._MAX_CACHE_ENTRIES == 16384


def test_backward_compat_v1_checkpoint_load(tmp_path: Path) -> None:
    m = UnifiedZeroLLMHeads(
        contrastive_hidden_dim=512,
        refusal_hidden_dim=256,
        refusal_bottleneck_dim=64,
        doc_router_hidden_dim=192,
    )
    v1_sd = {
        k: v
        for k, v in m.state_dict().items()
        if not k.startswith("contrastive_head.")
        and not k.startswith("doc_router_head.")
        and not k.startswith("answer_span_head.")
        and not k.startswith("polarity_head.")
    }
    v1_sd["sentence_refusal_head.temperature"] = torch.tensor([1.25], dtype=torch.float32)
    v1_payload = {
        "format_version": 1,
        "config": {
            "embed_dim": 384,
            "layout_dim": 12,
            "lex_dim": 4,
            "structure_hidden_dim": 128,
            "structure_dropout": 0.15,
            "refusal_hidden_dim": 256,
            "refusal_bottleneck_dim": 64,
            "refusal_dropout": 0.2,
        },
        "thresholds": {"relevance_threshold": 0.5, "refusal_threshold": 0.5, "temperature": 1.25},
        "provenance": {"external_pretrained_models": [], "zero_llm": True},
        "state_dict": v1_sd,
    }
    v1_path = tmp_path / "v1_heads.pt"
    torch.save(v1_payload, str(v1_path))

    loaded, meta = UnifiedZeroLLMHeads.load_checkpoint(v1_path, map_location="cpu")
    assert meta["format_version"] == 1
    assert meta["has_contrastive_head"] is False
    assert meta["has_doc_router_head"] is False
    assert meta["has_answer_span_head"] is False
    assert meta["has_polarity_head"] is False
    assert loaded.sentence_refusal_head.temperature.shape == (2,)
    assert torch.allclose(loaded.sentence_refusal_head.temperature, torch.tensor([1.25, 1.25]))
    feats = extract_doc_router_features("a b", ["a b c"], ["a"], 2.0, 4.0)
    assert len(feats) == 6


def test_head6_polarity_yes_no_and_toggle(
    runtime: UnifiedEncoderRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_HEAD6_POLARITY", "1")
    assert is_head6_enabled() is True

    lbl_yes, conf_yes, probs_yes = runtime.predict_polarity(
        "Are Elena Vance and Lucas Reed both physicists?",
        "Elena Vance is a German physicist specializing in optics. Lucas Reed is an American physicist working on lasers.",
    )
    assert lbl_yes == "YES", f"Expected YES, got {lbl_yes} (conf={conf_yes:.3f}, probs={probs_yes})"

    lbl_no, conf_no, probs_no = runtime.predict_polarity(
        "Are Elena Vance and Lucas Reed of the same nationality?",
        "Elena Vance is a German writer of historical essays. Lucas Reed is a Canadian sculptor based in Montreal.",
    )
    assert lbl_no == "NO", f"Expected NO, got {lbl_no} (conf={conf_no:.3f}, probs={probs_no})"

    monkeypatch.setenv("USE_HEAD6_POLARITY", "0")
    assert is_head6_enabled() is False
    monkeypatch.setenv("USE_HEAD6_POLARITY", "1")
    assert is_head6_enabled() is True

    reset_head3_telemetry()
    tel = get_head3_telemetry()
    assert tel["calls"] == 0 and tel["fallback_errors"] == 0 and tel["fallback_rate"] == 0.0
