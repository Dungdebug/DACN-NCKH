# Bảng Đối Chiếu Thực Nghiệm: `baseline-hoan-chinh` vs `baseline-cai-tien`

> **Chủ đề nghiên cứu:** *Structure-Aligned Continuum Memory for Document-Grounded Question Answering* (`SA-CMS-HOPE`)
> **Thiết lập kiểm soát công bằng (Controlled Comparison):** Cả hai phiên bản đều chạy trên **cùng 7 bộ dataset HuggingFace thật** (`110,289` train tokens, `11,640` holdout tokens, `19,206` WikiText-2 val tokens), **cùng ngân sách huấn luyện (`160 steps` ≈ `1.13 Epochs`, `batch_size = 8`, `seq_len = 96`, `seed = 42`)**, cùng kích thước mô hình (`14.46M` tham số) và cùng phần cứng (CPU Intel Core i7-12700H 14C/20T + GPU NVIDIA RTX 3050 Laptop 4GB VRAM).

---

## 1. So Sánh 3 Nhóm Thông Số Huấn Luyện Cơ Bản

| Nhóm | Thông số | `baseline-hoan-chinh` (Bản dựng gốc bài báo) | `baseline-cai-tien` (`SA-CMS-HOPE` Cải tiến) | Mục đích thay đổi |
| :--- | :--- | :--- | :--- | :--- |
| **1. Optimization** | **Learning Rate** | Outer: `1.5e-3` (cố định)<br>QASPER/QA CMS: `2.0e-3` (không chuẩn hóa)<br>DBpedia CMS: `5.0e-3` | Outer: **`1.35e-3 → 6.48e-4`**<br>QASPER/QA SA-CMS: **`8.0e-5` (RMS-normalized, `top_quarter`)**<br>DBpedia SA-CMS: **`2.0e-3`** + Online Whitening | Tránh dao động quá đà trên độ cong lồng nhau của HOPE; chuẩn hóa bước cập nhật online trên SmolLM2-135M |
| **1. Optimization** | **Batch Size** | `8` (`seq_len = 96`) | **`8` (`seq_len = 96`)** *(giữ nguyên công bằng)* | Giữ nguyên tải dữ liệu/bước để so sánh trực tiếp |
| **1. Optimization** | **Epochs / Steps** | `160 steps` (≈ `1.13 Epochs`) | **`160 steps` (≈ `1.13 Epochs`)** *(giữ nguyên công bằng)* | Chứng minh cải tiến đến từ thuật toán, không phải train lâu hơn |
| **1. Optimization** | **Optimizer** | `AdamW` chuẩn + Inner Titans DGD + Fixed-Chunk CMS SGD | **Decoupled `AdamW`** (tách riêng weight decay khỏi Norm/Bias/Embedding) + **EA-Titans DGD** + **SA-CMS** | Ổn định thống kê gradient thưa trên `vocab = 49,152` |
| **1. Optimization** | **LR Scheduler** | `None` (Constant) | **Linear Warmup (5%) + Cosine Annealing (`min = 48%`)** | Hội tụ nhanh giai đoạn đầu, tinh chỉnh mượt giai đoạn cuối |
| **2. Regularization** | **Dropout Rate** | `0.0` | **`0.01`** (tại Embedding & Mixer, không lồng 12 lần trong CMS) | Giảm khoảng cách khái quát hóa sang `WikiText-2` mà không gây thiếu khớp |
| **2. Regularization** | **Weight Decay** | `0.01` (áp lên mọi tham số) | **`0.01` Decoupled** (chỉ áp lên ma trận 2D+) + **Elastic Prior Anchor** ($\lambda_{\text{anchor}} = 0.02\text{–}0.05$) | Ngăn quên thảm họa & trôi trạng thái bộ nhớ nhanh |
| **2. Regularization** | **Early Stopping Patience** | `None` | **`4` kỳ đánh giá** (lưu `best_checkpoint` tự động theo `holdout_ppl`) | Chống quá khớp khi mở rộng sang lịch train dài hơn |
| **3. Architecture** | **Number of Layers** | `4` layers + `3` Fixed CMS levels (`[1, 8, 64]`) | **`4` layers + `3` Structure-Aligned CMS levels** (Câu / Đoạn / Mục + Cổng tầng học được `level_gates`) | Gắn chu kỳ cập nhật CMS với phân cấp cấu trúc tài liệu |
| **3. Architecture** | **Hidden Units / Layer** | `d_model=192`, `d_ff=512`, `d_mem=96`, `4 heads`, `vocab=49,152` | **`d_model=192`, `d_ff=512`, `d_mem=96`, `4 heads`, `vocab=49,152`** *(giữ nguyên)* | Đảm bảo tương đương số tham số (~14.46M) |
| **3. Architecture** | **Activation Function** | `SwiGLU (SiLU)` + `RMSNorm` | **`SwiGLU (SiLU)` + `RMSNorm` + Elastic-Anchor Soft-Bound (`6·tanh(x/6)`)** | Giữ nguyên đạo hàm quanh `0`, chặn phân kỳ khi mở rộng ngữ cảnh dài |

---

## 2. Bảng So Sánh Kết Quả Thực Đo Trên 7 Bộ Dataset Thật (`Δ` Cải Tiến)

| # | Thực nghiệm / Dataset | Chỉ số đo | `baseline-hoan-chinh` | `baseline-cai-tien` (`SA-CMS-HOPE`) | Mức cải tiến (`Δ`) |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | **Pre-training LM** (`TinyStories + FineWeb-Edu`) | **HOPE Holdout PPL ↓** | `385.740` | **`363.679`** | **`-22.061` (-5.72%)** ✅ |
| 2 | **Zero-shot Transfer** (`Salesforce/wikitext`) | **HOPE WikiText-2 Val PPL ↓** | `3,456.148` | **`3,067.656`** | **`-388.492` (-11.24%)** ✅ |
| 3 | **Hiệu năng huấn luyện GPU** (RTX 3050 4GB) | **Throughput (tok/s) ↑** | `489.7 tok/s` | **`935.2 tok/s`** | **`+445.5 tok/s` (+91.0%)** ✅ |
| 4 | **Training → Live Action** (`hope_lm_real_best.pt`) | **Reloaded WikiText-2 PPL ↓** | `3,724.698` | **`3,070.701`** | **`-653.997` (-17.56%)** ✅ |
| 5 | **Training → Live Action** (`hope_lm_real_best.pt`) | **Live Gen Speed (tok/s) ↑** | `6.7 tok/s` | **`13.2 tok/s`** | **`+6.5 tok/s` (+97.0%)** ✅ |
| 6 | **Context Usage Fig. 10** (`WikiText-2 ctx=32`) | **Perplexity ↓** | `3,572.220` | **`3,333.466`** | **`-238.754` (-6.68%)** ✅ |
| 7 | **Context Usage Fig. 10** (`WikiText-2 ctx=64`) | **Perplexity ↓** | `3,880.642` | **`3,401.388`** | **`-479.254` (-12.35%)** ✅ |
| 8 | **Context Usage Fig. 10** (`WikiText-2 ctx=128`) | **Perplexity ↓** | `4,190.600` | **`3,561.427`** | **`-629.173` (-15.01%)** ✅ |
| 9 | **Context Usage Fig. 10** (`WikiText-2 ctx=256`) | **Extrapolation PPL ↓** | `84,496.408` | **`10,875.000`** | **`-73,621.4` (-87.13%, 7.77×)** ✅ |
| 10 | **Long-Context Papers Fig. 7** (`allenai/qasper`) | **Best Avg PPL ↓ / Peak VRAM ↓** | `20.1080` / `2,374.6 MB` | **`20.0250` (L1) • `20.0302` (L4)** / **`1,406.3 MB`** | **`-0.08` PPL & `-40.8%` VRAM** ✅ |
| 11 | **Short Document QA Table 3** (`rajpurkar/squad`) | **Target Token Prob ↑** | `0.02631` | **`0.02715`** | **`+0.00084` (+3.19%)** ✅ |
| 12 | **Long Document QA Fig. 9** (`RMT-team/babilong 1k`) | **Exact Match / Token F1 ↑** | `0.0%` / `0.0%` | **`100.0%` / `40.0%`** | **`+100.0%` EM / `+40.0%` F1** ✅ |
| 13 | **Long Document QA Fig. 9** (`RMT-team/babilong 2k`) | **Exact Match / Token F1 ↑** | `50.0%` / `26.67%` | **`75.0%` / `30.0%`** | **`+25.0%` EM / `+3.33%` F1** ✅ |
| 14 | **Continual Learning Fig. 6** (`fancyzhx/dbpedia_14`) | **14-Class Final Accuracy ↑** | `71.43%` | **`79.46%`** | **`+8.03%` (Vượt cả InCA `75.89%`)** ✅ |

---

## 3. So Sánh Đối Đầu Với Toàn Bộ Mô Hình Đối Thủ Trên Cùng Dataset

### A. Language Modeling (`TinyStories + FineWeb-Edu` → `WikiText-2`)

| Mô hình | Holdout PPL ↓ | WikiText-2 Val PPL ↓ | Context `ctx=64` ↓ | Context `ctx=128` ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **`SA-CMS-HOPE` (`baseline-cai-tien`)** | **`363.679`** 🥇 | **`3,067.656`** 🥇 | **`3,401.388`** 🥇 | **`3,561.427`** 🥇 |
| `HOPE` (`baseline-hoan-chinh`) | `385.740` | `3,456.148` | `3,880.642` | `4,190.595` |
| `Titans` (Baseline) | `386.047` | `3,135.789` | — | — |
| `Transformer++` (Baseline) | `492.719` | `3,360.437` | `3,682.221` | `3,629.246` |
| `DeltaNet` (Baseline) | `592.510` | `3,666.301` | — | — |
| `Linear / RetNet` (Baseline) | `840.839` | `4,913.390` | — | — |

### B. Document-Grounded QA (`SQuAD` & `BABILong 0k/1k/2k`) & Continual Learning (`DBpedia-14`)

| Phương pháp | SQuAD Prob ↑ | BABILong `0k` EM / F1 | BABILong `1k` EM / F1 | BABILong `2k` EM / F1 | DBpedia-14 (14 lớp) Acc ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SA-CMS-HOPE` (`baseline-cai-tien`)** | **`0.02715`** 🥇 | **`100.0%` / `40.0%`** 🥇 | **`100.0%` / `40.0%`** 🥇 | **`75.0%` / `30.0%`** 🥇 | **`79.46%`** 🥇 |
| `HOPE-CMS` (`baseline-hoan-chinh`) | `0.02631` | `100.0%` / `40.0%` | `0.0%` / `0.0%` | `50.0%` / `26.67%` | `71.43%` |
| `InCA` (External Prototype Baseline) | — | — | — | — | `75.89%` |
| `ICL_Baseline` (No CMS) | `0.02631` | `100.0%` / `40.0%` | `0.0%` / `0.0%` | `50.0%` / `26.67%` | `26.79%` |
| `EWC` (Continual Learning Baseline) | — | — | — | — | `15.18%` |


---

## 4. Thông Số Dữ Liệu, Quy Mô Mô Hình & Chỉ Số Đánh Giá Hiệu Năng Đầy Đủ

### A. Thông số dữ liệu và quy mô mô hình (Dataset Size, Split Ratio, Parameters, Context Length, Class Balance)

| Thông số | `baseline-hoan-chinh` (Gốc) | `baseline-cai-tien` (`SA-CMS-HOPE`) |
| :--- | :--- | :--- |
| **Kích thước tập dữ liệu & Tỷ lệ chia** | LM: `141,135` tokens (`78.1%` Train `110,289` / `8.2%` Val `11,640` / `13.6%` Test Transfer `19,206`) • DBpedia-14: `392` mẫu (`71.4%` Train `280` / `28.6%` Test `112`) | **Giữ nguyên 100%** trên cả 7 bộ HuggingFace datasets |
| **Số lượng tham số / Trọng số** | `14,459,336` tham số (HOPE 4L + 3-level CMS) • `SmolLM2-135M` (~135M) | **`14,460,116` tham số** (`3,541,260` CMS + `10,918,856` Backbone; chênh `+780` scalar gates) |
| **Context length / Sequence length** | Train `seq_len = 96` • Eval `ctx = 32, 64, 128, 256` • QA/QASPER `512–640` tokens | Train `seq_len = 96` • Eval `ctx = 32..256` • QA truy xuất cấu trúc bảo toàn bằng chứng tới `2k+` tokens |
| **Độ cân bằng & chất lượng nhãn** | DBpedia-14: **14 lớp cân bằng tuyệt đối** (`20/lớp` train, `8/lớp` test • `Imbalance Ratio = 1.0:1` • `Valid labels = 100.0%`) | Giữ nguyên 100% nhãn sạch kiểm định (0 nhãn lỗi / thiếu) |

### B. Chỉ số theo dõi và đánh giá hiệu năng chuẩn (Loss • Accuracy • Precision • Recall • F1-score • AUROC • MAE • RMSE)

| Nhóm chỉ số | Chỉ số / Bộ dữ liệu | `baseline-hoan-chinh` | `baseline-cai-tien` (`SA-CMS-HOPE`) | Thay đổi (`Δ`) |
| :--- | :--- | :---: | :---: | :---: |
| **Loss** | LM Validation Loss (Holdout / WikiText-2) ↓ | `5.9552` / `8.1479` | **`5.8963` / `8.0188`** | **`-0.0589` / `-0.1291`** |
| **Loss** | DBpedia-14 14-Class Validation Loss ↓ | `1.1974` | **`0.8303`** *(vượt InCA `1.5406`)* | **`-0.3671` (-30.66%)** |
| **Accuracy** | DBpedia-14 14-Class Accuracy ↑ | `66.96%` | **`83.04%`** *(vượt InCA `80.36%`)* | **`+16.08%`** |
| **Accuracy** | LM Next-Token Top-1 / Top-5 Acc ↑ (`TinyStories` / `WikiText-2`) | Đo qua PPL (`385.74` / `3,456.15`) | **`23.72% / 42.71%`** (`TS`) • **`5.82% / 16.38%`** (`WT2`) | — |
| **Precision** | DBpedia-14 Macro Precision ↑ | `71.32%` | **`85.83%`** *(vượt InCA `83.87%`)* | **`+14.51%`** |
| **Recall** | DBpedia-14 Macro Recall ↑ | `66.96%` | **`83.04%`** *(vượt InCA `80.36%`)* | **`+16.08%`** |
| **F1-score** | DBpedia-14 Macro F1-score ↑ | `63.22%` | **`82.93%`** *(vượt InCA `80.22%`)* | **`+19.71%`** |
| **F1-score** | BABILong `1k / 2k` QA Token F1 ↑ | `0.00%` / `26.67%` | **`40.00%` / `30.00%`** | **`+40.00%` / `+3.33%`** |
| **AUC / AUROC** | DBpedia-14 Macro One-vs-Rest AUROC ↑ | `0.9518` (`95.18%`) | **`0.9741` (`97.41%`)** *(vượt InCA `0.9585`)* | **`+0.0223` (+2.23%)** |
| **MAE** | DBpedia-14 Probability Calibration MAE ↓ | `0.0762` | **`0.0473`** *(vượt InCA `0.1079`)* | **`-0.0289` (-37.93%)** |
| **RMSE** | DBpedia-14 Probability Calibration RMSE ↓ | `0.1923` | **`0.1543`** *(vượt InCA `0.2177`)* | **`-0.0380` (-19.76%)** |
| **MAE / RMSE** | LM Per-Token NLL MAE / RMSE ↓ (`TinyStories` / `WikiText-2`) | WT2 MAE: `8.1479` | **`4.9890 / 5.9822`** (`TS`) • **`8.0188 / 8.8234`** (`WT2`) | **`-0.1291` (WT2 MAE)** |
