"""
Hard Multi-Hop, Dual-Entity, Polarity & Paraphrase Stress Benchmark (Homegrown AI v5.0).

Evaluates 3 strictly controlled configurations on 16 hard unsaturated bilingual (VI + EN) questions
over multi-section, multi-document workspaces (zero context truncation, zero leakage):
  1. Legacy Baseline RAG (Hash, Single-Pass, 0 Heads)
  2. Homegrown AI v4.0 (Struct-HOPE + 6 Heads, Single-Pass — v5 2-Hop OFF)
  3. Homegrown AI v5.0 (Struct-HOPE + 6 Heads + Iterative 2-Hop Bridge & Dual-Entity + Precision Compression)

100% Homegrown, Zero External LLM / API.
Outputs:
  - `results/v5_hard_reasoning_eval.json`
  - `results/v5_hard_reasoning_eval.md`
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from webapp.hybrid_retrieval.reranker import HybridReranker
from webapp.rag_engine import DocumentRAGEngine
from webapp.rag_eval import COMPARISON_PROFILES, RAGEvalManager, evaluate_predictions


def _build_hard_corpus_and_queries() -> Tuple[List[Tuple[str, str, str]], List[Dict[str, Any]]]:
    doc_net = (
        "# Kiến trúc Hệ thống Mạng Nội bộ Thế hệ Mới\n\n"
        "## 1. Tổng quan Dự án Orion\n"
        "Dự án Orion là hạ tầng truyền thông nội bộ chạy trực tiếp trên nền tảng lõi Helios Core để đảm bảo độ tin cậy cao.\n\n"
        "## 2. Quy chuẩn Sao lưu Ngoại tuyến\n"
        "Mọi bản sao lưu hàng tuần được lưu trữ trên băng từ lạnh tại trung tâm dữ liệu dự phòng Đà Nẵng.\n\n"
        "## 3. Lịch Bảo trì Nguồn điện\n"
        "Hệ thống máy phát điện dự phòng được kiểm thử tải giả vào sáng Chủ nhật đầu tiên mỗi tháng.\n\n"
        "## 4. Tổ chức Ca trực Vận hành\n"
        "Đội ngũ kỹ sư hệ thống trực theo mô hình 3 ca 8 giờ liên tục 24/7.\n\n"
        "## 5. Chính sách Phân quyền Truy cập\n"
        "Mọi kết nối quản trị bắt buộc xác thực khóa phần cứng FIDO2 và ghi nhật ký bất biến.\n\n"
        "## 6. Thông số Kỹ thuật Lõi Helios Core\n"
        "Nền tảng lõi Helios Core sử dụng giao thức truyền tải QUIC-v3 với độ trễ trung bình 12ms và băng thông 40Gbps.\n\n"
        "## 7. Tổng quan Dự án Vega\n"
        "Dự án Vega là cổng xử lý thanh toán tức thời tích hợp trực tiếp mô-đun mã hóa Aurora Vault.\n\n"
        "## 8. Đặc tả Mô-đun Aurora Vault\n"
        "Mô-đun Aurora Vault áp dụng thuật toán AES-256-GCM kết hợp xoay vòng khóa tự động mỗi 6 giờ.\n"
    )

    doc_sci = (
        "# Hồ sơ Các Nhà Khoa Học và Công trình Nghiên cứu\n\n"
        "## 1. Tiến sĩ Elena Vance\n"
        "Elena Vance là một nhà vật lý người Đức chuyên nghiên cứu quang học laser và cảm biến lượng tử tại Munich.\n\n"
        "## 2. Quy định Phòng sạch Cấp 5\n"
        "Nhiệt độ phòng sạch duy trì ổn định ở 21 độ C với độ ẩm tương đối 45%.\n\n"
        "## 3. Danh mục Thiết bị Đo Quang phổ\n"
        "Các máy quang phổ Raman được hiệu chuẩn định kỳ vào quý 2 hàng năm.\n\n"
        "## 4. Quy trình An toàn Điện áp cao\n"
        "Kỹ thuật viên phải kiểm tra tiếp địa và mang găng tay cách điện trước khi vận hành.\n\n"
        "## 5. Giáo sư Lucas Reed\n"
        "Lucas Reed là một nhà vật lý người Mỹ phát triển hệ thống cộng hưởng laser công suất thấp tại Boston.\n\n"
        "## 6. Học giả Marcus Chen\n"
        "Marcus Chen là một kiến trúc sư người Canada nổi tiếng với các công trình xanh tại Vancouver.\n\n"
        "## 7. Viện Nghiên cứu Quang tử Bắc Âu\n"
        "Viện Nghiên cứu Quang tử Bắc Âu được sáng lập năm 2018 bởi Tiến sĩ Elena Vance với ngân sách khởi điểm 14 triệu EUR.\n"
    )

    doc_fin = (
        "# Báo cáo Quản trị Rủi ro và Kết quả Kinh doanh 2025\n\n"
        "## 1. Tăng trưởng Doanh thu Quý 4\n"
        "Doanh thu Quý 4 năm 2025 đạt 450 tỷ đồng, tăng 24% so với cùng kỳ năm 2024.\n"
        "Đội ngũ kinh doanh đã mở rộng mạng lưới phân phối tại nhiều tỉnh thành trong suốt năm.\n"
        "Biên lợi nhuận ròng đạt 18.5% nhờ tự động hóa vận hành kho bãi.\n\n"
        "## 2. Kiểm soát Dòng tiền và Thanh khoản\n"
        "Hệ số thanh toán hiện hành đạt 2.4 lần; chu kỳ thu hồi công nợ bình quân giảm từ 48 ngày xuống 31 ngày.\n"
        "Công ty không sử dụng nợ vay ngắn hạn bằng ngoại tệ để tránh rủi ro tỷ giá.\n\n"
        "## 3. Đầu tư Công nghệ R&D\n"
        "Chi phí R&D chiếm 32% tổng ngân sách năm 2025, tập trung vào hệ thống AI nội bộ không dùng API ngoài.\n"
        "Tỷ lệ giữ chân khách hàng doanh nghiệp đạt 94%.\n"
    )

    doc_med = (
        "# Hướng dẫn Lâm sàng Tim mạch Cập nhật 2025\n\n"
        "## 1. Ngưỡng Chẩn đoán Tăng huyết áp\n"
        "Tăng huyết áp được chẩn đoán khi huyết áp tâm thu >= 140 mmHg hoặc huyết áp tâm trương >= 90 mmHg qua hai lần đo chuẩn.\n\n"
        "## 2. Chống chỉ định Nhóm Thuốc Beta-Blocker\n"
        "Không sử dụng thuốc chẹn beta không chọn lọc ở bệnh nhân hen phế quản nặng hoặc block nhĩ thất độ 2–3.\n\n"
        "## 3. Mục tiêu Kiểm soát LDL-Cholesterol\n"
        "Ở bệnh nhân nguy cơ tim mạch rất cao, mục tiêu LDL-C là dưới 1.4 mmol/L và giảm ít nhất 50% so với mức nền.\n"
    )

    docs = [
        ("hard_net", "kien_truc_mang_orion.md", doc_net),
        ("hard_sci", "ho_so_khoa_hoc.md", doc_sci),
        ("hard_fin", "bao_cao_tai_chinh_2025.md", doc_fin),
        ("hard_med", "huong_dan_tim_mach_2025.md", doc_med),
    ]

    items: List[Dict[str, Any]] = [
        # --- Bucket 1: 2-Hop Bridge Chain (zero direct word overlap between subject and final fact!) ---
        {
            "id": "H_BRIDGE_01",
            "bucket": "2hop_bridge",
            "query": "Dự án Orion đạt độ trễ trung bình và giao thức truyền tải nào?",
            "gold_doc_ids": ["hard_net"],
            "required_facts": ["QUIC-v3", "12ms"],
            "gold_answer": "QUIC-v3 với độ trễ trung bình 12ms",
            "should_refuse": False,
        },
        {
            "id": "H_BRIDGE_02",
            "bucket": "2hop_bridge",
            "query": "Dự án Orion có băng thông bao nhiêu?",
            "gold_doc_ids": ["hard_net"],
            "required_facts": ["40Gbps"],
            "gold_answer": "40Gbps",
            "should_refuse": False,
        },
        {
            "id": "H_BRIDGE_03",
            "bucket": "2hop_bridge",
            "query": "Dự án Vega áp dụng thuật toán mã hóa nào và chu kỳ xoay vòng khóa bao lâu?",
            "gold_doc_ids": ["hard_net"],
            "required_facts": ["AES-256-GCM", "6 giờ"],
            "gold_answer": "AES-256-GCM xoay vòng mỗi 6 giờ",
            "should_refuse": False,
        },
        {
            "id": "H_BRIDGE_04",
            "bucket": "2hop_bridge",
            "query": "Người sáng lập Viện Nghiên cứu Quang tử Bắc Âu có quốc tịch nào và làm việc tại thành phố nào?",
            "gold_doc_ids": ["hard_sci"],
            "required_facts": ["Đức", "Munich"],
            "gold_answer": "người Đức tại Munich",
            "should_refuse": False,
        },
        # --- Bucket 2: Dual-Entity Comparison & Yes/No Polarity ---
        {
            "id": "H_YESNO_01",
            "bucket": "dual_entity_yesno",
            "query": "Are Elena Vance and Lucas Reed both physicists?",
            "gold_doc_ids": ["hard_sci"],
            "required_facts": ["Elena Vance", "Lucas Reed"],
            "gold_answer": "yes",
            "should_refuse": False,
        },
        {
            "id": "H_YESNO_02",
            "bucket": "dual_entity_yesno",
            "query": "Are Elena Vance and Marcus Chen both German physicists?",
            "gold_doc_ids": ["hard_sci"],
            "required_facts": ["Elena Vance", "Marcus Chen"],
            "gold_answer": "no",
            "should_refuse": False,
        },
        {
            "id": "H_YESNO_03",
            "bucket": "dual_entity_yesno",
            "query": "Công ty có sử dụng nợ vay ngắn hạn bằng ngoại tệ không?",
            "gold_doc_ids": ["hard_fin"],
            "required_facts": ["không sử dụng nợ vay ngắn hạn bằng ngoại tệ"],
            "gold_answer": "không",
            "should_refuse": False,
        },
        {
            "id": "H_YESNO_04",
            "bucket": "dual_entity_yesno",
            "query": "Có được sử dụng thuốc chẹn beta không chọn lọc ở bệnh nhân hen phế quản nặng không?",
            "gold_doc_ids": ["hard_med"],
            "required_facts": ["Không sử dụng", "hen phế quản nặng"],
            "gold_answer": "không",
            "should_refuse": False,
        },
        {
            "id": "H_YESNO_05",
            "bucket": "dual_entity_yesno",
            "query": "Hệ thống AI nội bộ trong báo cáo tài chính 2025 có chi phí R&D chiếm 32% tổng ngân sách không?",
            "gold_doc_ids": ["hard_fin"],
            "required_facts": ["32%"],
            "gold_answer": "có",
            "should_refuse": False,
        },
        # --- Bucket 3: Vietnamese Paraphrase & Concise Fact Retrieval ---
        {
            "id": "H_PARA_01",
            "bucket": "vi_paraphrase",
            "query": "Khả năng thu tiền khách hàng và sức khỏe thanh khoản năm 2025 diễn biến thế nào?",
            "gold_doc_ids": ["hard_fin"],
            "required_facts": ["2.4", "31 ngày"],
            "gold_answer": "Hệ số thanh toán hiện hành 2.4 lần, chu kỳ thu hồi công nợ giảm xuống 31 ngày",
            "should_refuse": False,
        },
        {
            "id": "H_PARA_02",
            "bucket": "vi_paraphrase",
            "query": "Hiệu suất sinh lời sau thuế và quy mô doanh số Quý 4 năm 2025 đạt bao nhiêu?",
            "gold_doc_ids": ["hard_fin"],
            "required_facts": ["450 tỷ đồng", "18.5%"],
            "gold_answer": "450 tỷ đồng và biên lợi nhuận ròng 18.5%",
            "should_refuse": False,
        },
        {
            "id": "H_PARA_03",
            "bucket": "vi_paraphrase",
            "query": "Ngưỡng huyết áp nào xác định bệnh nhân bị tăng huyết áp?",
            "gold_doc_ids": ["hard_med"],
            "required_facts": ["140 mmHg", "90 mmHg"],
            "gold_answer": "tâm thu >= 140 mmHg hoặc tâm trương >= 90 mmHg",
            "should_refuse": False,
        },
        {
            "id": "H_PARA_04",
            "bucket": "vi_paraphrase",
            "query": "Bệnh nhân nguy cơ tim mạch rất cao cần hạ chỉ số LDL-C về mức bao nhiêu?",
            "gold_doc_ids": ["hard_med"],
            "required_facts": ["1.4 mmol/L", "50%"],
            "gold_answer": "dưới 1.4 mmol/L và giảm ít nhất 50%",
            "should_refuse": False,
        },
        # --- Bucket 4: Hard Out-of-Scope Refusal (near-domain distractors!) ---
        {
            "id": "H_OOS_01",
            "bucket": "hard_oos",
            "query": "Liều lượng sử dụng thuốc kháng sinh Amoxicillin cho trẻ em dưới 5 tuổi là bao nhiêu?",
            "gold_doc_ids": [],
            "required_facts": [],
            "gold_answer": None,
            "should_refuse": True,
        },
        {
            "id": "H_OOS_02",
            "bucket": "hard_oos",
            "query": "Dự án Neptune sử dụng vệ tinh quỹ đạo địa tĩnh tần số bao nhiêu GHz?",
            "gold_doc_ids": [],
            "required_facts": [],
            "gold_answer": None,
            "should_refuse": True,
        },
        {
            "id": "H_OOS_03",
            "bucket": "hard_oos",
            "query": "Cổ tức tiền mặt năm 2026 của công ty dự kiến chi trả bao nhiêu phần trăm?",
            "gold_doc_ids": [],
            "required_facts": [],
            "gold_answer": None,
            "should_refuse": True,
        },
    ]
    return docs, items


def main() -> int:
    t0 = time.perf_counter()
    docs, items = _build_hard_corpus_and_queries()
    eng = DocumentRAGEngine(workspace_root=ROOT)
    mgr = RAGEvalManager(workspace_root=ROOT)

    legacy_spec = dict(COMPARISON_PROFILES["full_architecture"]["baseline"])
    full_spec = dict(COMPARISON_PROFILES["full_architecture"]["improved"])

    results: List[Dict[str, Any]] = []

    # 1. Legacy Baseline
    _, p_leg, ev_leg = mgr._run_variant_on_bundle(
        variant_spec=legacy_spec, docs=docs, items=items, live_engine=eng, top_k=3
    )
    results.append({"id": "legacy_baseline", "label": "Legacy Baseline RAG (0 Heads, Single-Pass)", "eval": ev_leg})

    # 2. Homegrown AI v4.0 (6 Heads, Single-Pass — temporarily disable v5 2-Hop & Stage-2)
    orig_2hop = HybridReranker._apply_iterative_2hop_recovery
    orig_h3_s2 = HybridReranker._apply_head3_stage2_rerank
    try:
        HybridReranker._apply_iterative_2hop_recovery = staticmethod(lambda **kw: kw["top"])  # type: ignore[assignment]
        HybridReranker._apply_head3_stage2_rerank = staticmethod(lambda *a, **kw: None)  # type: ignore[assignment]
        _, p_v4, ev_v4 = mgr._run_variant_on_bundle(
            variant_spec=full_spec, docs=docs, items=items, live_engine=eng, top_k=3
        )
        results.append({"id": "homegrown_v4_single_pass", "label": "Homegrown AI v4.0 (6 Heads, Single-Pass)", "eval": ev_v4})
    finally:
        HybridReranker._apply_iterative_2hop_recovery = orig_2hop
        HybridReranker._apply_head3_stage2_rerank = orig_h3_s2

    # 3. Homegrown AI v5.0 (6 Heads + Iterative 2-Hop Bridge & Dual-Entity + Gated Stage-2 Rerank + Precision Compression)
    _, p_v5, ev_v5 = mgr._run_variant_on_bundle(
        variant_spec=full_spec, docs=docs, items=items, live_engine=eng, top_k=3
    )
    results.append({"id": "homegrown_v5_2hop", "label": "Homegrown AI v5.0 (6 Heads + 2-Hop Bridge + Compression)", "eval": ev_v5})

    summary_rows: List[Dict[str, Any]] = []
    for r in results:
        m = r["eval"]["metrics"]
        row = {
            "id": r["id"],
            "label": r["label"],
            "pass_rate": m["pass_rate"]["value"],
            "strict_binary_pass_rate": m["strict_binary_pass_rate"]["value"],
            "binary_accuracy": m["binary_accuracy"]["value"],
            "recall_at_5": m["recall_at_5"]["value"],
            "cross_doc_contamination_rate": m["cross_doc_contamination_rate"]["value"],
            "token_f1": m["token_f1"]["value"],
            "required_fact_recall": m["required_fact_recall"]["value"],
            "refusal_precision": m["refusal_precision"]["value"],
            "refusal_recall": m["refusal_recall"]["value"],
            "output_tokens_avg": m["output_tokens_avg"]["value"],
            "latency_p50_ms": m["latency_p50_ms"]["value"],
            "bucket_pass_rates": r["eval"].get("bucket_pass_rates", {}),
        }
        summary_rows.append(row)
        print(
            f"[Hard-16] {row['label']:<56} | Pass={row['pass_rate']*100:5.1f}% "
            f"StrictBin={row['strict_binary_pass_rate']*100:5.1f}% BinAcc={row['binary_accuracy']*100:5.1f}% "
            f"FactRec={row['required_fact_recall']*100:5.1f}% TokF1={row['token_f1']:.4f} "
            f"Leak={row['cross_doc_contamination_rate']*100:.1f}%"
        )

    out_json = ROOT / "results" / "v5_hard_reasoning_eval.json"
    out_json.write_text(
        json.dumps(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "duration_sec": round(time.perf_counter() - t0, 2),
                "total_queries": len(items),
                "total_documents": len(docs),
                "variants": summary_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md = [
        "# Hard Multi-Hop, Dual-Entity, Polarity & Paraphrase Benchmark (16q / 4 Multi-Section Docs)",
        "",
        "| Variant | Pass Rate | Strict Binary | Binary Acc | Fact Recall | Token F1 | Leakage | p50 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['label']} | {r['pass_rate']*100:.2f}% | {r['strict_binary_pass_rate']*100:.2f}% | "
            f"{r['binary_accuracy']*100:.1f}% | {r['required_fact_recall']*100:.2f}% | "
            f"{r['token_f1']:.4f} | {r['cross_doc_contamination_rate']*100:.2f}% | {r['latency_p50_ms']:.1f} |"
        )
    out_md = ROOT / "results" / "v5_hard_reasoning_eval.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json} & {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
