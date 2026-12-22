"""Tests for RAG head-to-head evaluation module, conditional metrics, persistence, and APIs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.rag_eval import (
    RAGEvalManager,
    evaluate_predictions,
    parse_dataset_text,
    summarize_dataset_labels,
)


def test_parse_json_and_jsonl_and_validation():
    # 1. JSON wrapper object with BOM
    json_raw = "\ufeff" + json.dumps(
        {
            "name": "Test Wrapper",
            "description": "Demo",
            "items": [
                {"id": "q1", "question": "Doanh thu Q4?", "gold_doc_names": ["q4.pdf"], "required_facts": ["148,5 tỷ"]},
                {"prompt": "Nấu phở bò?", "should_refuse": True},
            ],
        },
        ensure_ascii=False,
    )
    parsed = parse_dataset_text(json_raw)
    assert parsed["name"] == "Test Wrapper"
    assert parsed["format"] == "json"
    assert len(parsed["items"]) == 2
    assert parsed["items"][0]["query"] == "Doanh thu Q4?"
    assert parsed["items"][1]["id"] == "q02"
    assert parsed["items"][1]["should_refuse"] is True

    # 2. JSONL format
    jsonl_raw = (
        '{"id": "a1", "query": "Học sâu là gì?", "gold_answer": "Mạng nơ-ron nhiều tầng"}\n'
        '{"id": "a2", "query": "World Cup 2022?", "should_refuse": true}\n'
    )
    parsed_l = parse_dataset_text(jsonl_raw)
    assert parsed_l["format"] == "jsonl"
    assert len(parsed_l["items"]) == 2
    assert parsed_l["items"][0]["gold_answer"] == "Mạng nơ-ron nhiều tầng"

    # 3. Invalid JSONL raises ValueError with clear message
    with pytest.raises(ValueError):
        parse_dataset_text('{"id":"x1","query":"ok"}\n{broken_json')

    # 4. Missing query raises ValueError
    with pytest.raises(ValueError):
        parse_dataset_text('[{"id": "x1"}]')


def test_conditional_metrics_only_compute_when_labels_exist():
    # Case A: Queries ONLY (zero ground-truth labels) -> only latency p50/p95 applicable!
    items_unlabeled = parse_dataset_text('[{"id":"q1","query":"Câu 1"},{"id":"q2","query":"Câu 2"}]')["items"]
    preds_unlabeled = [
        {"id": "q1", "answer": "Trả lời 1", "refused": False, "citations": [], "latency_ms": 10.0},
        {"id": "q2", "answer": "Trả lời 2", "refused": False, "citations": [], "latency_ms": 30.0},
    ]
    res_a = evaluate_predictions(items_unlabeled, preds_unlabeled)
    for key in (
        "pass_rate",
        "recall_at_5",
        "mrr",
        "ndcg_at_5",
        "cross_doc_contamination_rate",
        "token_f1",
        "exact_match",
        "required_fact_recall",
        "refusal_precision",
        "refusal_recall",
    ):
        assert res_a["metrics"][key]["applicable"] is False
        assert res_a["metrics"][key]["value"] is None
    assert res_a["metrics"]["latency_p50_ms"]["value"] == 20.0
    assert res_a["metrics"]["latency_p95_ms"]["value"] == 29.0

    # Case B: Only gold_doc_names -> retrieval + contamination + pass_rate applicable; answer & refusal N/A
    items_doc_only = parse_dataset_text(
        json.dumps([{"id": "q1", "query": "Hỏi về tài liệu A", "gold_doc_names": ["doc_a.pdf"]}])
    )["items"]
    preds_doc_only = [
        {
            "id": "q1",
            "answer": "Nội dung từ A",
            "refused": False,
            "citations": [
                {"doc_id": "upload_doc_b_1234", "doc_name": "doc_b.pdf", "section": "Mục 1"},
                {"doc_id": "upload_doc_a_5678", "doc_name": "doc_a.pdf", "section": "Mục 2"},
            ],
            "latency_ms": 25.0,
        }
    ]
    res_b = evaluate_predictions(items_doc_only, preds_doc_only)
    assert res_b["metrics"]["recall_at_5"]["value"] == 1.0
    assert res_b["metrics"]["mrr"]["value"] == 0.5  # rank 2
    assert res_b["metrics"]["ndcg_at_5"]["value"] == pytest.approx(0.6309, abs=1e-3)
    assert res_b["metrics"]["cross_doc_contamination_rate"]["value"] == 1.0  # doc_b leaked
    assert res_b["metrics"]["pass_rate"]["value"] == 0.0  # failed due to cross_doc_leakage
    assert res_b["metrics"]["token_f1"]["value"] is None
    assert res_b["metrics"]["exact_match"]["value"] is None
    assert res_b["metrics"]["required_fact_recall"]["value"] is None
    assert res_b["metrics"]["refusal_precision"]["value"] is None
    assert res_b["metrics"]["refusal_recall"]["value"] is None

    # Case C: Full labels (answerable + out-of-scope) -> all 12 metrics applicable & exact
    items_full = parse_dataset_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "query": "Doanh thu Q4?",
                    "bucket": "fact",
                    "should_refuse": False,
                    "gold_doc_names": ["q4.pdf"],
                    "gold_answer": "Doanh thu 148 tỷ VND",
                    "required_facts": ["148 tỷ", "VND"],
                },
                {
                    "id": "q2",
                    "query": "Nấu phở bò?",
                    "bucket": "oos",
                    "should_refuse": True,
                },
            ],
            ensure_ascii=False,
        )
    )["items"]
    preds_full = [
        {
            "id": "q1",
            "answer": "Doanh thu 148 tỷ VND",
            "refused": False,
            "citations": [{"doc_id": "upload_q4_aaaa", "doc_name": "q4.pdf", "section": "Q4"}],
            "latency_ms": 40.0,
        },
        {
            "id": "q2",
            "answer": "Không tìm thấy nội dung đủ căn cứ.",
            "refused": True,
            "citations": [],
            "latency_ms": 12.0,
        },
    ]
    res_c = evaluate_predictions(items_full, preds_full)
    assert res_c["metrics"]["pass_rate"]["value"] == 1.0
    assert res_c["metrics"]["recall_at_5"]["value"] == 1.0
    assert res_c["metrics"]["mrr"]["value"] == 1.0
    assert res_c["metrics"]["ndcg_at_5"]["value"] == 1.0
    assert res_c["metrics"]["cross_doc_contamination_rate"]["value"] == 0.0
    assert res_c["metrics"]["token_f1"]["value"] == 1.0
    assert res_c["metrics"]["exact_match"]["value"] == 1.0
    assert res_c["metrics"]["required_fact_recall"]["value"] == 1.0
    assert res_c["metrics"]["refusal_precision"]["value"] == 1.0
    assert res_c["metrics"]["refusal_recall"]["value"] == 1.0
    assert res_c["metrics"]["latency_p50_ms"]["value"] == 26.0
    assert res_c["refusal_counts"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1, "labeled": 2}


def test_rag_eval_manager_persistence_and_head_to_head_run(tmp_path: Path):
    from webapp.rag_engine import DocumentRAGEngine

    eng = DocumentRAGEngine(workspace_root=tmp_path)
    eng.upload_document(
        "finance_q4.md",
        (
            "# Báo cáo Tài chính Quý 4 năm 2025\n\n"
            "## Doanh thu và lợi nhuận\n\n"
            "Tổng doanh thu Quý 4 năm 2025 đạt 148,5 tỷ VND, tăng 19,4% YoY. "
            "Biên lợi nhuận gộp đạt 64,8% và EBITDA đạt 34,2 tỷ VND.\n"
        ).encode("utf-8"),
    )
    eng.upload_document(
        "cardiology.md",
        (
            "# Hướng dẫn Tim mạch\n\n"
            "## Chẩn đoán Tăng huyết áp\n\n"
            "Tăng huyết áp được chẩn đoán khi huyết áp tâm thu >= 140 mmHg và/hoặc tâm trương >= 90 mmHg.\n"
        ).encode("utf-8"),
    )

    mgr = RAGEvalManager(workspace_root=tmp_path)
    ds_raw = json.dumps(
        [
            {
                "id": "t1",
                "query": "Doanh thu Quý 4 năm 2025 đạt bao nhiêu?",
                "bucket": "finance",
                "should_refuse": False,
                "gold_doc_names": ["finance_q4.md"],
                "gold_answer": "Tổng doanh thu Quý 4 năm 2025 đạt 148,5 tỷ VND, tăng 19,4% YoY.",
                "required_facts": ["148,5 tỷ VND", "19,4%"],
            },
            {
                "id": "t2",
                "query": "Công thức nấu phở bò Hà Nội gia truyền gồm những nguyên liệu gì?",
                "bucket": "out_of_scope",
                "should_refuse": True,
            },
        ],
        ensure_ascii=False,
    )
    saved_ds = mgr.save_custom_dataset(raw_text=ds_raw, name="Mini PDF/MD Eval")
    assert saved_ds["total_queries"] == 2
    assert any(d["dataset_id"] == saved_ds["dataset_id"] for d in mgr.list_datasets())

    report = mgr.run_comparison(
        live_engine=eng,
        dataset_id=saved_ds["dataset_id"],
        profile_id="full_architecture",
        doc_scope="active_kb",
    )
    assert report["run_id"].startswith("run_")
    assert report["configs"]["baseline"]["use_hybrid_retrieval"] is False
    assert report["configs"]["improved"]["use_hybrid_retrieval"] is True
    assert len(report["documents"]) == 2
    assert len(report["items"]) == 2
    assert report["metrics"]["latency_p50_ms"]["applicable"] is True
    assert report["metrics"]["pass_rate"]["applicable"] is True

    # Reload persisted run
    loaded = mgr.get_run(report["run_id"])
    assert loaded is not None and loaded["run_id"] == report["run_id"]
    assert loaded.get("result_file", "").endswith(f"{report['run_id']}.json")
    assert mgr.delete_run(report["run_id"]) is True
    assert mgr.delete_custom_dataset(saved_ds["dataset_id"]) is True


def test_all_datasets_comparison_reads_only_recorded_file(tmp_path: Path):
    mgr = RAGEvalManager(workspace_root=tmp_path)
    # Before running, must return None (zero fabricated numbers!)
    assert mgr.get_all_datasets_comparison() is None
    # Once a recorded file exists on disk, reads exact contents
    sample_file = mgr.all_datasets_result_path
    sample_file.parent.mkdir(parents=True, exist_ok=True)
    sample_file.write_text(json.dumps({"suite_id": "suite_test", "dataset_count": 2}), encoding="utf-8")
    loaded = mgr.get_all_datasets_comparison()
    assert loaded is not None and loaded["suite_id"] == "suite_test"
    assert loaded["result_file"] == "results/rag_all_datasets_comparison.json"
