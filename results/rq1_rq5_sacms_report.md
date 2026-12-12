# Báo Cáo Đánh Giá Toàn Diện RQ1–RQ5 — SA-CMS (Structure-Aligned Continuum Memory System)

> **Nguồn dữ liệu:** `measured_run` (Đo thực tế đa seed `seeds=[42, 123, 2025]` — tách biệt hoàn toàn với số liệu tham chiếu gốc `arXiv:2512.24695v1`).
> **Phần cứng đo:** CPU `12th Gen Intel(R) Core(TM) i7-12700H` (14C/20T) | GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4.0 GB VRAM).

---

## 1. Bảng So Sánh Chính Cùng Ngân Sách: B1–B5 vs SA-CMS (RQ1 & RQ5)

| Mô hình / Mốc so sánh | Fact Acc (%) [95% CI] ↑ | Token F1 (%) ↑ | Faithfulness (%) ↑ | True Refusal (%) ↑ | False Refusal (%) ↓ | Ingest (ms/1k tok) ↓ | QA Latency (ms) ↓ | Avg Ans Toks | `.safetensors` (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_FullContext_Truncated` | **6.94** [6.94, 6.94] | 11.17 | 41.67 | 0.0 | 0.0 | 0.02 | 0.46 | 55.0 | 21.7 |
| `B2_Standard_RAG` | **83.33** [83.33, 83.33] | 53.9 | 100.0 | 0.0 | 0.0 | 0.03 | 0.47 | 41.1 | 21.7 |
| `B3_FixedChunk_CMS` | **91.67** [91.67, 91.67] | 28.62 | 91.67 | 100.0 | 8.33 | 366.49 | 8.61 | 76.9 | 21.7 |
| `B4_SA_CMS_NoSelfStudy` | **91.67** [91.67, 91.67] | 25.18 | 91.67 | 100.0 | 8.33 | 317.54 | 7.91 | 84.1 | 21.7 |
| `B5_RandomBoundary_Ctrl` | **91.67** [91.67, 91.67] | 25.18 | 91.67 | 100.0 | 8.33 | 311.25 | 8.35 | 84.1 | 21.7 |
| `SA_CMS_Memory_Only` | **63.89** [63.89, 63.89] | 41.48 | 83.33 | 100.0 | 16.67 | 906.36 | 6.43 | 24.1 | 21.7 |
| `SA_CMS_Hybrid_Full` | **91.67** [91.67, 91.67] | 24.64 | 91.67 | 100.0 | 8.33 | 980.54 | 9.86 | 83.4 | 21.7 |

### Kiểm định bắt cặp trên CPU (`SA_CMS_Hybrid_Full` vs các mốc đối chứng — Fact Accuracy):

| So sánh bắt cặp | Mean Diff (%) | 95% CI Diff | t-stat | p-value (perm) | Cohen's d | Ý nghĩa (p < 0.05) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SA_CMS_Hybrid_vs_B1_FullContext_Truncated_fact_acc` | +84.72 | [63.8892, 100.0] | 9.3621 | 0.0015 | 2.7026 | ✅ Có |
| `SA_CMS_Hybrid_vs_B2_Standard_RAG_fact_acc` | +8.33 | [-16.6667, 33.3333] | 0.5606 | 1.0 | 0.1618 | — |
| `SA_CMS_Hybrid_vs_B3_FixedChunk_CMS_fact_acc` | +0.00 | [0.0, 0.0] | 0.0 | 1.0 | 0.0 | — |
| `SA_CMS_Hybrid_vs_SA_CMS_Memory_Only_fact_acc` | +27.78 | [5.5558, 52.7783] | 2.2779 | 0.12944 | 0.6576 | — |

---

## 2. Đánh Giá LongHealth & Mức Quên Khi Nạp Tuần Tự 5 / 10 / 20 Tài Liệu (RQ2 & RQ4)

| Phương pháp | Acc @ 5 docs (%) | Forg @ 5 (%) | Acc @ 10 docs (%) | Forg @ 10 (%) | Acc @ 20 docs (%) | Forg @ 20 (%) | Retention @ 20 (%) | `.safetensors` (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_WindowLimited_3Docs` | 50.0 | 100.0 | 25.0 | 50.0 | **12.5** | **33.33** | 0.0 | 21.7 |
| `B3_FixedChunk_CMS` | 50.0 | 0.0 | 45.0 | 0.0 | **40.0** | **0.0** | 100.0 | 21.7 |
| `SA_CMS_Hybrid_Full` | 80.0 | 0.0 | 75.0 | 0.0 | **70.0** | **0.0** | 100.0 | 21.7 |

---

## 3. Nghiên Cứu Cắt Bỏ Từng Thành Phần — Ablation Study (RQ3)

| Biến thể Ablation | Mức (L) | Gated | Rank (r1,r2,r3) | Top-K | Adapter Params | `.safetensors` (KB) | NLL Gain [95% CI] ↑ | Ingest (ms/1k tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full SA-CMS (L=3, Gated, Self-Study, r=4/6/8, K=2) | [1, 2, 3] | Có | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0014 [0.0013, 0.0015] | 2001.81 |
| w/o Structure Boundaries (Random Same-Count) | [1, 2, 3] | Có | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0018 [0.0011, 0.0027] | 646.65 |
| Levels Ablation: L=1 (Paragraph only) | [1] | Có | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0 [0.0, 0.0] | 665.25 |
| Levels Ablation: L=2 (Paragraph + Section) | [1, 2] | Có | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0012 [0.0011, 0.0012] | 1364.75 |
| w/o Self-Study QA | [1, 2, 3] | Có | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0012 [0.0011, 0.0012] | 767.08 |
| w/o Context Gate (Plain Sum g_l = 1) | [1, 2, 3] | Không | (4, 6, 8) | 2 | 4,998 | 21.7 | 0.0028 [0.0027, 0.0029] | 2055.83 |
| Rank Sweep: Low Rank r=(2,4,8) | [1, 2, 3] | Có | (2, 4, 8) | 2 | 3,974 | 17.69 | 0.0012 [0.0011, 0.0014] | 2206.49 |
| Rank Sweep: High Rank r=(8,16,32) | [1, 2, 3] | Có | (8, 16, 32) | 2 | 14,726 | 59.72 | 0.0025 [0.002, 0.0028] | 2101.8 |
| Top-K Layers Sweep: K=1 | [1, 2, 3] | Có | (4, 6, 8) | 1 | 2,499 | 10.89 | 0.0008 [0.0003, 0.001] | 1421.09 |
| Top-K Layers Sweep: K=4 (All layers) | [1, 2, 3] | Có | (4, 6, 8) | 4 | 9,996 | 43.33 | 0.0022 [0.0019, 0.0025] | 3171.34 |

---

## 4. Lệnh Chạy Tái Lập (Reproducibility Commands)

```powershell
# 1. Quét phần cứng & lưu kế hoạch CPU/GPU
python run_paper.py --scan-only

# 2. Chạy toàn bộ bộ đánh giá RQ1–RQ5, B1–B5, LongHealth 5/10/20 docs & Ablations (đa seed)
python scripts/eval_rq1_rq5_sacms.py --seeds 42 123 2025

# 3. Chạy toàn bộ kiểm thử tự động (phương trình bài báo, hardware/scheduler, SA-CMS, Webapp)
python -m pytest tests/test_paper_equations.py tests/test_hardware_scheduler_and_eval.py tests/test_sa_cms_qwen.py tests/test_core_requirements.py tests/test_rq1_rq5_and_web_integration.py -v

# 4. Khởi chạy Webapp Chatbot thống nhất SA-CMS (chế độ Production với Qwen2.5-3B + BAAI/bge-m3 + NLI)
$env:SA_CMS_PROFILE='production'; python run_chatbot.py
```

---

## 5. Ghi Chú Đối Chiếu Danh Mục Tạp Chí Ứng Viên (Submission Target Notes)

| Tạp chí ứng viên | Nhà xuất bản | Mức độ phù hợp với đề tài SA-CMS | Điểm cần nhấn mạnh khi viết bản thảo |
| :--- | :--- | :--- | :--- |
| **Information Processing & Management (IPM)** | Elsevier | Rất phù hợp về truy hồi thông tin lai (RRF), trích dẫn có căn cứ, chống ảo giác và đánh giá thực nghiệm IR/QA | Làm sâu bảng phân tích RQ1 (Faithfulness, True/False Refusal), so sánh RRF + kéo lý thuyết liên kết và kiểm định thống kê bắt cặp |
| **Knowledge-Based Systems (KBS)** | Elsevier | Rất phù hợp về biểu diễn tri thức phân cấp (`Document→Section→Paragraph`), bộ nhớ liên tục đa thang & Self-Study QA | Nhấn mạnh công thức toán học SA-CMS ($g_\ell(x_t) B_\ell A_\ell x_t$), cơ chế chống quên khi nạp 5/10/20 tài liệu (RQ2/RQ4) và Ablation RQ3 |
| **Expert Systems with Applications (ESWA)** | Elsevier | Rất phù hợp với hướng ứng dụng thực tiễn trọn vẹn (Chatbot học thuật Việt–Anh, `.safetensors` Snapshot/Rollback, tối ưu chi phí GPU 4GB) | Nhấn mạnh kiến trúc hệ thống end-to-end, phân tích chi phí thời gian/VRAM/dung lượng (RQ5) và ca sử dụng trên tài liệu thực (PDF/DOCX, LongHealth) |

> **Lưu ý quan trọng trước khi nộp bài:** Bắt buộc tra cứu và đối chiếu trực tiếp xếp hạng **Scimago Journal Rank (SJR / Quartile Q1–Q4)**, **Clarivate JCR (SCIE/IF)**, danh mục quy đổi của nhà trường/Hội đồng chức danh, và **Aims & Scope** mới nhất trên trang chính thức của Scimago (https://www.scimagojr.com/) và nhà xuất bản Elsevier ngay tại thời điểm nộp bản thảo.
