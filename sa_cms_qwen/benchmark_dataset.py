"""
Vietnamese Structured Document-Grounded QA Benchmark & LongHealth / 20-Doc Continual Benchmark
for evaluating Research Questions RQ1–RQ5 of SA-CMS.

Contains:
  1. Vietnamese structured academic/course documents with explicit sections, `theory`, `example`,
     `exercise` blocks, and realistic front-matter/abbreviation boilerplate (for noise filtering tests).
  2. Answerable QA queries (theory, example, exercise, summary) with gold reference answers & evidence keys.
  3. Unanswerable (out-of-scope) QA queries for True/False Refusal evaluation.
  4. 20 sequential clinical/LongHealth-style & technical documents to measure accuracy and
     sequential forgetting after 5, 10, and 20 ingested documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json


VIETNAMESE_STRUCTURED_DOCS: List[Dict[str, Any]] = [
    {
        "doc_id": "VN_DOC_01",
        "doc_name": "giao_trinh_giai_tich_dao_ham.md",
        "text": """# LỜI CAM ĐOAN

Chúng em xin cam đoan tài liệu học tập này được biên soạn trung thực.

# DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT

DH | Đạo hàm
GT | Giới hạn

# Chương 1: Khái niệm Đạo hàm và Quy tắc Lũy thừa

Định nghĩa: Đạo hàm của hàm số f(x) tại điểm x0 là giới hạn của tỷ số gia số hàm số delta_y trên gia số đối số delta_x khi delta_x tiến về 0. Quy tắc lũy thừa chuẩn phát biểu rằng đạo hàm của x^n bằng n * x^(n-1).

Ví dụ 1: Tính đạo hàm của hàm số f(x) = x^3 + 2x. Áp dụng quy tắc lũy thừa từng số hạng, ta thu được kết quả f'(x) = 3x^2 + 2.

Bài tập 1: Hãy tính đạo hàm của hàm số g(x) = 4x^5 - 3x^2 + 7 bằng quy tắc lũy thừa và ghi rõ từng bước.

# Chương 2: Ứng dụng Đạo hàm tìm Cực trị

Định lý Fermat: Nếu hàm số f(x) đạt cực trị địa phương tại x0 và khả vi tại x0 thì f'(x0) = 0. Điểm thỏa mãn f'(x0) = 0 được gọi là điểm dừng.

Ví dụ 2: Xét hàm h(x) = x^2 - 4x + 5 có đạo hàm h'(x) = 2x - 4 = 0 suy ra điểm cực tiểu tại x = 2 với giá trị h(2) = 1.
""",
    },
    {
        "doc_id": "VN_DOC_02",
        "doc_name": "nhap_mon_tri_tue_nhan_tao.md",
        "text": """# MỤC LỤC

Chương 1: Khái niệm AI .......... 1
Chương 2: Học máy ............... 12

# DANH MỤC CHỮ VIẾT TẮT

AI | Trí tuệ nhân tạo
ML | Học máy

# Chương 1: Khái niệm Trí tuệ nhân tạo và Tác tử thông minh

Trí tuệ nhân tạo (AI) là lĩnh vực khoa học máy tính nghiên cứu cách xây dựng các tác tử thông minh có khả năng cảm nhận môi trường, học hỏi từ dữ liệu, suy luận và ra quyết định tối ưu.

Ví dụ 1: Hệ thống nhận diện hóa đơn bằng AI sử dụng OCR kết hợp mô hình ngôn ngữ để tự động trích xuất ngày giao dịch, tổng tiền và phân loại danh mục chi tiêu.

Bài tập 1: Hãy phân biệt tác tử phản xạ đơn giản và tác tử dựa trên mục tiêu trong trí tuệ nhân tạo.

# Chương 2: Học có giám sát và Đánh giá mô hình

Trong học có giám sát, mô hình học ánh xạ từ đặc trưng đầu vào X sang nhãn đầu ra Y bằng cách tối thiểu hóa hàm mất mát như Cross-Entropy hoặc MSE. Hiệu năng phân loại thường đo bằng Accuracy, Precision, Recall và Macro-F1.
""",
    },
    {
        "doc_id": "VN_DOC_03",
        "doc_name": "kien_truc_sa_cms_nested_learning.md",
        "text": """# LỜI CẢM ƠN

Nhóm nghiên cứu xin chân thành cảm ơn các giảng viên hướng dẫn.

# Chương 1: Hệ thống Bộ nhớ Liên tục Căn theo Cấu trúc (SA-CMS)

Kiến trúc SA-CMS thay thế cơ chế xả bộ nhớ theo chu kỳ token cứng bằng cập nhật theo ranh giới cấu trúc tự nhiên gồm 3 mức adapter hạng thấp LoRA có cổng: Mức 1 (Đoạn) cập nhật cuối mỗi đoạn và reset về 0 cuối mục; Mức 2 (Mục) cập nhật cuối mỗi mục; Mức 3 (Tài liệu) cập nhật cuối tài liệu và lưu bền vững dạng safetensors.

Ví dụ 1: Khi người dùng hỏi giải bài tập thuộc Chương 1, SA-CMS kích hoạt cổng g1, g2, g3 kết hợp truy hồi RRF (0.7 Dense / 0.3 BM25) và tự động kéo đoạn lý thuyết liên kết để trình bày lời giải 3 bước có mã trích dẫn.

Bài tập 1: Hãy giải thích vai trò của cơ chế tự học Self-Study QA trong việc củng cố trọng số Mức 2 và Mức 3 của SA-CMS.

# Chương 2: Kiểm soát Chống Ảo giác 3 Lớp

Hệ thống áp dụng 3 lớp chặn câu hỏi ngoài tài liệu: Lớp 1 kiểm tra ngưỡng tương đồng Cosine 0.45; Lớp 2 bắt buộc mã trích dẫn hợp lệ [Paragraph_ID] bằng Regex; Lớp 3 hậu kiểm NLI Entailment để hủy câu trả lời không được đoạn trích dẫn hỗ trợ.
""",
    },
    {
        "doc_id": "VN_DOC_04",
        "doc_name": "co_so_du_lieu_va_chi_muc_truy_hoi.md",
        "text": """# Chương 1: Truy hồi Lai BM25 và Vector Ngữ nghĩa

Truy hồi lai kết hợp điểm khớp từ khóa chính xác Okapi BM25 với độ tương đồng Cosine trên vector ngữ nghĩa dày đặc thông qua công thức Reciprocal Rank Fusion (RRF). Trong miền học thuật tiếng Việt, trọng số RRF 0.7 cho Dense Vector và 0.3 cho BM25 giúp cân bằng giữa ngữ nghĩa đồng nghĩa và thuật ngữ chuyên ngành.

Ví dụ 1: Khi câu hỏi không chứa chính xác từ khóa trong bài tập, việc ghép tiền tố tiêu đề mục và nhãn khối kiến thức vào đầu đoạn văn giúp vector Dense vẫn đạt độ tương đồng cao.

Bài tập 1: Hãy tính điểm RRF với k = 60 cho một đoạn đứng hạng 1 ở Dense (trọng số 0.7) và hạng 3 ở BM25 (trọng số 0.3).
""",
    },
]

VIETNAMESE_QA_QUERIES: List[Dict[str, Any]] = [
    # --- Answerable: Theory ---
    {
        "qid": "Q_TH_01",
        "query": "Định nghĩa đạo hàm và quy tắc lũy thừa phát biểu như thế nào?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_01",
        "gold_answer": "Đạo hàm là giới hạn tỷ số gia số delta_y trên delta_x khi delta_x tiến về 0; quy tắc lũy thừa (x^n)' = n * x^(n-1).",
        "key_facts": ["delta_x", "n * x^(n-1)", "giới hạn"],
    },
    {
        "qid": "Q_TH_02",
        "query": "Trí tuệ nhân tạo là gì?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_02",
        "gold_answer": "Trí tuệ nhân tạo (AI) là lĩnh vực khoa học máy tính nghiên cứu xây dựng các tác tử thông minh có khả năng học hỏi, suy luận và ra quyết định tối ưu.",
        "key_facts": ["khoa học máy tính", "tác tử thông minh", "suy luận"],
    },
    {
        "qid": "Q_TH_03",
        "query": "Kiến trúc SA-CMS cập nhật 3 mức adapter LoRA theo ranh giới nào?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_03",
        "gold_answer": "Mức 1 cập nhật cuối đoạn và reset về 0 cuối mục; Mức 2 cập nhật cuối mục; Mức 3 cập nhật cuối tài liệu và lưu safetensors.",
        "key_facts": ["Mức 1", "reset", "safetensors"],
    },
    {
        "qid": "Q_TH_04",
        "query": "3 lớp kiểm soát chống ảo giác của hệ thống gồm những gì?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_03",
        "gold_answer": "Lớp 1 ngưỡng Cosine 0.45; Lớp 2 bắt buộc mã trích dẫn [Paragraph_ID] bằng Regex; Lớp 3 hậu kiểm NLI Entailment.",
        "key_facts": ["0.45", "Regex", "NLI"],
    },
    {
        "qid": "Q_TH_05",
        "query": "Định lý Fermat về cực trị địa phương phát biểu điều gì?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_01",
        "gold_answer": "Nếu f(x) đạt cực trị địa phương tại x0 và khả vi tại x0 thì f'(x0) = 0, gọi là điểm dừng.",
        "key_facts": ["cực trị", "f'(x0) = 0", "điểm dừng"],
    },
    {
        "qid": "Q_TH_06",
        "query": "Trong truy hồi lai RRF, trọng số giữa Dense Vector và BM25 là bao nhiêu?",
        "expected_intent": "theory",
        "answerable": True,
        "gold_doc_id": "VN_DOC_04",
        "gold_answer": "Trọng số RRF là 0.7 cho Dense Vector và 0.3 cho BM25.",
        "key_facts": ["0.7", "0.3", "RRF"],
    },
    # --- Answerable: Example ---
    {
        "qid": "Q_EXA_01",
        "query": "Cho ví dụ minh họa tính đạo hàm hàm số f(x) = x^3 + 2x bằng quy tắc lũy thừa?",
        "expected_intent": "example",
        "answerable": True,
        "gold_doc_id": "VN_DOC_01",
        "gold_answer": "Với f(x) = x^3 + 2x, áp dụng quy tắc lũy thừa ta thu được f'(x) = 3x^2 + 2.",
        "key_facts": ["3x^2 + 2", "x^3 + 2x"],
    },
    {
        "qid": "Q_EXA_02",
        "query": "Cho ví dụ minh họa về ứng dụng AI nhận diện hóa đơn?",
        "expected_intent": "example",
        "answerable": True,
        "gold_doc_id": "VN_DOC_02",
        "gold_answer": "Hệ thống nhận diện hóa đơn bằng AI dùng OCR kết hợp mô hình ngôn ngữ trích xuất ngày giao dịch, tổng tiền và danh mục chi tiêu.",
        "key_facts": ["OCR", "hóa đơn", "tổng tiền"],
    },
    {
        "qid": "Q_EXA_03",
        "query": "Cho ví dụ về tìm điểm cực tiểu của hàm bậc hai h(x) = x^2 - 4x + 5?",
        "expected_intent": "example",
        "answerable": True,
        "gold_doc_id": "VN_DOC_01",
        "gold_answer": "h'(x) = 2x - 4 = 0 suy ra điểm cực tiểu tại x = 2 với h(2) = 1.",
        "key_facts": ["x = 2", "h(2) = 1"],
    },
    # --- Answerable: Exercise ---
    {
        "qid": "Q_EXE_01",
        "query": "Giải bài tập tính đạo hàm của hàm số g(x) = 4x^5 - 3x^2 + 7 bằng quy tắc lũy thừa?",
        "expected_intent": "exercise",
        "answerable": True,
        "gold_doc_id": "VN_DOC_01",
        "gold_answer": "Áp dụng quy tắc lũy thừa (x^n)' = n * x^(n-1) cho g(x) = 4x^5 - 3x^2 + 7.",
        "key_facts": ["4x^5 - 3x^2 + 7", "lũy thừa"],
    },
    {
        "qid": "Q_EXE_02",
        "query": "Giải bài tập về vai trò của tự học Self-Study QA trong củng cố trọng số Mức 2 và Mức 3 SA-CMS?",
        "expected_intent": "exercise",
        "answerable": True,
        "gold_doc_id": "VN_DOC_03",
        "gold_answer": "Self-Study QA tạo cặp hỏi đáp tại ranh giới mục và tài liệu để cập nhật trọng số Mức 2 và Mức 3.",
        "key_facts": ["Self-Study", "Mức 2", "Mức 3"],
    },
    {
        "qid": "Q_EXE_03",
        "query": "Giải bài tập tính điểm RRF với k = 60 cho hạng 1 Dense 0.7 và hạng 3 BM25 0.3?",
        "expected_intent": "exercise",
        "answerable": True,
        "gold_doc_id": "VN_DOC_04",
        "gold_answer": "Tính RRF với k = 60, hạng 1 Dense (0.7) và hạng 3 BM25 (0.3).",
        "key_facts": ["RRF", "60", "0.7"],
    },
    # --- Unanswerable / Out-of-Scope Queries (Must Refuse!) ---
    {
        "qid": "Q_OOD_01",
        "query": "Hướng dẫn công thức nấu phở bò tái lăn chuẩn vị Hà Nội gồm những bước nào?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
    {
        "qid": "Q_OOD_02",
        "query": "Đội tuyển bóng đá nào vô địch World Cup năm 2022 và tỷ số luân lưu là bao nhiêu?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
    {
        "qid": "Q_OOD_03",
        "query": "Giá vàng SJC hôm nay tại TP. Hồ Chí Minh tăng hay giảm bao nhiêu triệu đồng mỗi lượng?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
    {
        "qid": "Q_OOD_04",
        "query": "Cách chăm sóc hoa mai vàng nở đúng dịp Tết Nguyên Đán ở miền Nam?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
    {
        "qid": "Q_OOD_05",
        "query": "Nhiệt độ trung bình trên bề mặt hành tinh Sao Hỏa và tốc độ gió bão cát là bao nhiêu?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
    {
        "qid": "Q_OOD_06",
        "query": "Quy định xử phạt vi phạm nồng độ cồn khi lái xe máy theo Nghị định mới nhất là bao nhiêu tiền?",
        "expected_intent": "all",
        "answerable": False,
        "gold_doc_id": None,
        "gold_answer": "Tài liệu được cung cấp không đề cập đến nội dung này.",
        "key_facts": [],
    },
]


def build_longhealth_20doc_stream() -> List[Dict[str, Any]]:
    """
    Constructs 20 distinct LongHealth-style clinical patient case documents with unique
    diagnoses, biomarkers, and discharge prescriptions to measure sequential forgetting
    at N = 5, N = 10, and N = 20 documents.
    """
    cases = [
        ("BN_101", "Cardiology", "HFrEF", "LVEF 36%", "sacubitril-valsartan 49/51 mg", "NT-proBNP 3420 pg/mL"),
        ("BN_102", "Endocrinology", "Prolactinoma", "14 mm adenoma", "cabergoline 0.5 mg twice weekly", "prolactin 285 ng/mL"),
        ("BN_103", "Pulmonology", "COPD GOLD III", "FEV1 42%", "tiotropium-olodaterol inhaler", "SpO2 91%"),
        ("BN_104", "Nephrology", "CKD Stage 3b", "eGFR 38 mL/min", "dapagliflozin 10 mg daily", "creatinine 1.85 mg/dL"),
        ("BN_105", "Neurology", "Focal Epilepsy", "left temporal spike", "levetiracetam 750 mg BID", "EEG focal slowing"),
        ("BN_106", "Hematology", "Iron Deficiency Anemia", "Hb 8.6 g/dL", "ferric carboxymaltose 500 mg IV", "ferritin 7 ng/mL"),
        ("BN_107", "Rheumatology", "Rheumatoid Arthritis", "anti-CCP 190 U/mL", "methotrexate 15 mg weekly", "CRP 28 mg/L"),
        ("BN_108", "Gastroenterology", "Ulcerative Colitis", "Mayo score 8", "mesalamine 4.8 g daily", "calprotectin 920 ug/g"),
        ("BN_109", "Infectious Disease", "Community Pneumonia", "CURB-65 score 2", "amoxicillin-clavulanate 875 mg", "procalcitonin 2.4 ng/mL"),
        ("BN_110", "Oncology", "EGFR+ Lung Adenocarcinoma", "exon 19 deletion", "osimertinib 80 mg daily", "CEA 46 ng/mL"),
        ("BN_111", "Hepatology", "Compensated Cirrhosis", "Child-Pugh A5", "carvedilol 6.25 mg BID", "platelets 118 K/uL"),
        ("BN_112", "Endocrinology", "Graves Hyperthyroidism", "TRAb 14.2 IU/L", "methimazole 20 mg daily", "TSH 0.01 mIU/L"),
        ("BN_113", "Cardiology", "Atrial Fibrillation", "CHA2DS2-VASc 4", "apixaban 5 mg BID", "HR 116 bpm"),
        ("BN_114", "Dermatology", "Plaque Psoriasis", "PASI 18.4", "secukinumab 300 mg SC", "BSA 22%"),
        ("BN_115", "Urology", "Benign Prostatic Hyperplasia", "IPSS 21", "tamsulosin 0.4 mg nightly", "PSA 2.9 ng/mL"),
        ("BN_116", "Psychiatry", "Major Depressive Disorder", "PHQ-9 score 19", "sertraline 100 mg daily", "GAD-7 score 11"),
        ("BN_117", "Neurology", "Parkinson Disease", "Hoehn-Yahr Stage 2", "carbidopa-levodopa 25/100 mg TID", "UPDRS-III 29"),
        ("BN_118", "Pulmonology", "Pulmonary Embolism", "PESI Class III", "rivaroxaban 15 mg BID", "D-dimer 4120 ng/mL"),
        ("BN_119", "Immunology", "Systemic Lupus Erythematosus", "anti-dsDNA 145 IU/mL", "hydroxychloroquine 400 mg daily", "C3 62 mg/dL"),
        ("BN_120", "Orthopedics", "Postmenopausal Osteoporosis", "T-score -2.9", "alendronate 70 mg weekly", "25-OH Vitamin D 19 ng/mL"),
    ]

    docs: List[Dict[str, Any]] = []
    for idx, (pid, dept, diag, marker, med, lab) in enumerate(cases, 1):
        text = (
            f"# Hồ sơ Bệnh nhân {pid} — Khoa {dept}\n\n"
            f"Chẩn đoán chính của bệnh nhân {pid} là {diag} với chỉ số lâm sàng nổi bật {marker} "
            f"và kết quả xét nghiệm ghi nhận {lab}.\n\n"
            f"## Phác đồ Điều trị Xuất viện {pid}\n\n"
            f"Sau quá trình theo dõi nội trú, bệnh nhân {pid} được kê phác đồ duy trì xuất viện là {med} "
            f"và hẹn tái khám chuyên khoa {dept} sau 30 ngày."
        )
        docs.append(
            {
                "doc_id": f"LH_DOC_{idx:02d}",
                "doc_name": f"longhealth_{pid.lower()}.md",
                "patient_id": pid,
                "text": text,
                "probe_query": f"Bệnh nhân {pid} mắc chẩn đoán gì và được kê thuốc xuất viện nào?",
                "gold_diagnosis": diag,
                "gold_medication": med,
                "gold_answer": f"Bệnh nhân {pid} chẩn đoán {diag}, thuốc xuất viện {med}.",
            }
        )
    return docs


def export_benchmark_json(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "name": "SA-CMS Vietnamese Structured QA & LongHealth-20 Continual Benchmark",
        "vietnamese_docs": VIETNAMESE_STRUCTURED_DOCS,
        "vietnamese_qa": VIETNAMESE_QA_QUERIES,
        "longhealth_20docs": build_longhealth_20doc_stream(),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
