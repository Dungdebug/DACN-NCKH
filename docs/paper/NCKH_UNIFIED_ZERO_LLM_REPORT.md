# Báo Cáo Tổng Kết NCKH / ĐACN: Kiến Trúc Zero-LLM Đa Nhiệm 100% Tự Chủ ("Cây Nhà Lá Vườn") Trên Nền `Struct-HOPE` Cho Hỏi Đáp Tài Liệu Tiếng Việt Ngoại Tuyến

> **Nhánh mã nguồn:** `feat/zero-llm-unified-encoder` (Commit `e699198f78cc4bb9169c00a97b438732f5612f30`)  
> **Cam kết chủ quyền mô hình:** **100% Homegrown AI (`homegrown_100pct = true`)** — **0 mô hình AI bên ngoài**, **0 trọng số pre-trained bên thứ ba**, loại bỏ hoàn toàn `transformers` và HuggingFace khỏi đường chạy.  
> **Môi trường thực nghiệm:** NVIDIA GeForce GTX 1650 Ti (4 GB VRAM) & chế độ CPU-only (`0.0 MB VRAM`) • Python `3.9.13` • Windows 10 (`AMD64`) • Huấn luyện đa hạt giống (`seeds = [42, 123, 2026]`).  
> **Nguyên tắc học thuật:** 100% số liệu trích xuất trực tiếp từ `.research/heads_train_log.json` và `.research/ablation/*`; kiểm toán tĩnh AST đạt **`0` vi phạm Zero-LLM** trên `34` tệp Python và **`0` rò rỉ dữ liệu** trên cả 3 lượt kiểm toán `lab_cli.py leakage`.

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Trong nhiều hệ thống hỏi đáp tài liệu tiếng Việt và song ngữ Anh–Việt (PDF, DOCX, Markdown) triển khai tại môi trường cách ly mạng (air-gapped), tổ chức không chỉ cấm gọi API đám mây hoặc chạy LLM sinh văn bản do nguy cơ ảo giác [9, 10] và giới hạn phần cứng 4 GB VRAM, mà còn yêu cầu **tự chủ hoàn toàn chuỗi cung ứng mô hình (100% homegrown)** — không phụ thuộc trọng số pre-trained bên thứ ba hay thư viện tải mô hình ngoài.

Báo cáo này trình bày kiến trúc **100% Homegrown Zero-LLM Multi-Task** được xây dựng hoàn toàn từ các mô hình tự huấn luyện trong kho mã nguồn:
- **Backbone 100% tự chủ (`StructHopeHomegrownEncoder`):** Tái sử dụng mô hình bộ nhớ liên tục tự huấn luyện từ đầu **`Struct-HOPE`** (`checkpoints/struct_hope_sft/best.pt`, `~15.16M` tham số, `d_model=384`, bộ tách từ BPE tự huấn luyện `bpe_8k_struct.json`, lấy cảm hứng từ *Nested Learning: The Illusion of Deep Learning Architectures* [1] và *Titans* [2]). Bộ mã hóa trích xuất trạng thái ẩn `384`-chiều ở chế độ đọc (`eta_scale=0.0`, `max_length=256` đồng nhất giữa huấn luyện và suy luận), khử thiên lệch bằng `ln_f.bias`, gộp trung bình có mặt nạ ở `FP32` và hợp nhất ($\alpha = 0.35$) với vector băm dấu tiếng Việt tất định `embed_text_local(384-d)`. Bộ mã hóa riêng lẻ chỉ tiêu thụ **`74.78 MB` đỉnh VRAM** (`18.39 ms/truy vấn`).
- **Huấn luyện đa hạt giống (`42, 123, 2026`) hai đầu mạng PyTorch nhẹ (`UnifiedZeroLLMHeads`):** Tổng cộng **`463,433` tham số** (`checkpoints/unified_zero_llm/heads.pt`, dung lượng **`1.775 MB`**), huấn luyện trên GTX 1650 Ti chỉ mất **`82.54 s`** với đỉnh VRAM **`339.3 MB`** trên tập dữ liệu tách biệt theo tài liệu (32 tài liệu train / 10 tài liệu val; **`0` rò rỉ dữ liệu** trên cả 3 lượt kiểm toán `lab_cli.py leakage`):
  - **Head 2 (Phân loại cấu trúc 6 lớp):** Val Macro-F1 3-seed đạt **`78.75% ± 0.45%`** (Accuracy `75.10% ± 0.23%`).
  - **Head 3 (Xác minh liên quan & Cổng từ chối có hiệu chuẩn):** Val Relevance-F1 3-seed **`94.81% ± 0.67%`**, Refusal-F1 **`97.17% ± 0.22%`**, FAR **`3.24% ± 0.00%`**, OOS-Hard FAR **`0.00% ± 0.00%`**; checkpoint tốt nhất triển khai (`seed=123`) có nhiệt độ hiệu chuẩn **`T = 1.0904`**.
- **Kết quả Ablation đơn biến (R0 $\to$ R3) & Chế độ CPU-only trên benchmark 36 câu hỏi 6 nhóm:** Sau khi nâng cấp bộ tổng hợp trích xuất trực tiếp (giữ quan hệ cha–con và anh em cùng tài liệu trong `exact_para`) và tăng trọng số thuật ngữ viết tắt viết hoa trong BM25/hash cục bộ, hệ thống **100% Homegrown R3** đạt tỷ lệ vượt qua **`97.22%` (35/36)** so với nền R0 `91.67%` (33/36; **`+5.56` điểm phần trăm**, McNemar `1/3` $p = 0.6171$, Paired Permutation $p = 0.6373$, Holm-Bonferroni $p = 1.0000$ — báo cáo trung thực: trần nền `91.67%` trên cỡ mẫu nhỏ $n=36$ giới hạn lực kiểm định tỷ lệ đạt nhị phân, trong khi đóng góp xác thực cốt lõi của Head 3 là **triệt tiêu 100% rò rỉ chéo tài liệu** `10.00%` $\to$ **`0.00%`** và đạt **`97.17% ± 0.22%`** Refusal F1 trên tập Val lớn hơn `n=450`!). Recall@5 đạt **`100.00%`**, Refusal-F1 đạt **`100.00%`**, chạy trên GPU chỉ tốn **`101.9 MB` VRAM** (`p50 = 115.5 ms`, `p95 = 472.8 ms`), và chạy **CPU-only đạt kết quả y hệt `97.22%` (35/36) cùng `0.00%` rò rỉ** với **`0.0 MB` VRAM** (`p50 = 170.0 ms`, `p95 = 784.2 ms`).

---

## 2. Ma Trận Minh Bạch Nguồn Gốc (100% Homegrown Provenance Matrix)

Khác với các hệ thống RAG phụ thuộc mô hình mã hóa đa ngôn ngữ pre-trained bên ngoài như `multilingual-e5` [3], toàn bộ thành phần AI trong hệ thống hiện tại đều do nhóm tự xây dựng và huấn luyện nội bộ (`external_pretrained_models = []`).

| Tầng | Thành phần | Nguồn gốc & Giấy phép | Quy mô tham số / Tài nguyên | Trạng thái trên nhánh | Tệp mã nguồn / Artifact chính |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **(a) Mô hình tự viết & huấn luyện từ đầu (Backbone)** | **`Struct-HOPE`** (ST-CMS + Structure-Gated Dual-Scale DGD + Asymmetric Lite-HOPE) | Nhóm tự triển khai & huấn luyện từ đầu trong repo dựa trên nền tảng Nested Learning [1] & Titans [2] | `~15.16M` tham số (`6` tầng, $d_{\text{model}}=384$, $d_{\text{mem}}=128$, `vocab=8192` BPE tự huấn luyện) | **Đóng băng làm backbone trích xuất đặc trưng (`eta_scale=0.0`)** | `src/struct_hope/models.py` (`StructHOPE`: dòng 518), `checkpoints/struct_hope_sft/best.pt`, `data/struct_hope_bin/bpe_8k_struct.json` |
| **(b) Bộ mã hóa hợp nhất 100% nội bộ** | **`StructHopeHomegrownEncoder`** (`Struct-HOPE` + `embed_text_local`) | Nhóm tự viết 100%, không `transformers`, không HuggingFace, không tải ngoài | Vector `384`-d (`max_length=256`, $\alpha=0.35$) • Encoder peak VRAM **`74.78 MB`** (`18.39 ms/query`) | **Bộ mã hóa mặc định (`EMBED_BACKEND=struct_hope`)** | `webapp/neural_encoder.py` (`StructHopeHomegrownEncoder`: dòng 88) |
| **(c) Hai đầu mạng đa nhiệm tự huấn luyện 3-seed** | **Head 2 (`StructureClassifierHead`)** & **Head 3 (`SentenceRefusalHead`)** | Nhóm tự thiết kế kiến trúc, tự tạo dữ liệu doc-disjoint và huấn luyện 3 seed trên GTX 1650 Ti | **`463,433`** tham số (`51,846` Head 2 + `411,587` Head 3) • **`1.775 MB`** (`seed=123`) | **Huấn luyện mới 3-seed & kiểm chứng nạp lại (`atol=1e-6`)** | `src/unified_encoder/model.py` (`UnifiedZeroLLMHeads`: dòng 416), `checkpoints/unified_zero_llm/heads.pt` |
| **(d) Thuật toán tất định / Heuristic** | **Hybrid Retrieval (Keyword + Okapi BM25 + Pruned Vector + Metadata) + RRF + 5-Level Evidence Verifier** | Okapi BM25 [5] ($k_1=1.5, b=0.75$), Weighted RRF [4] ($k_{\text{rrf}}=60$), lọc biên tương đối, xác minh 5 mức & tổng hợp trích xuất | `0` tham số học máy (100% tất định, 0 LLM) | **Tích hợp cờ bật/tắt Head 2 & Head 3** | `webapp/hybrid_retrieval/vector_retriever.py`, `webapp/section_pipeline.py`, `webapp/evidence_verifier.py` |

---

## 3. Cơ Sở Phương Pháp & Công Thức Toán Học

### 3.1. Bộ Mã Hóa 100% Tự Chủ `StructHopeHomegrownEncoder` & Lọc Biên Tương Đối
Mô hình nền `StructHOPE` (`src/struct_hope/models.py`) mở rộng khung *Nested Learning* [1] bằng ba cơ chế: (i) **ST-CMS** cập nhật bộ nhớ trung hạn $\mathbf{s}_{\text{mid}} \leftarrow 0.70\,\mathbf{s}_{\text{mid}} + 0.30\,\overline{\mathbf{h}}_{\text{mid}}$ tại `[H2]`/`[TABLE]` (hoặc chu kỳ `4`) và bộ nhớ dài hạn $\mathbf{s}_{\text{low}} \leftarrow 0.85\,\mathbf{s}_{\text{low}} + 0.15\,\overline{\mathbf{h}}_{\text{low}}$ tại `[H1]`/`[DOC]` (hoặc chu kỳ `16`); (ii) **Structure-Gated Dual-Scale DGD** với cặp ma trận FP32 $(\mathbf{M}_{\text{fast}}, \mathbf{M}_{\text{slow}}) \in \mathbb{R}^{128\times 128}$, làm mới mềm $\alpha_{\text{fast}} \leftarrow \alpha_{\text{fast}}(1 - 0.65\,b_t)$ tại ranh giới tài liệu và điều biến ghi chậm theo điểm ngạc nhiên cục bộ $\text{LSS}$; và (iii) **Asymmetric Lite-HOPE** đóng băng chiếu trực giao $\mathbf{W}_q$.

Khi dùng làm bộ mã hóa cho RAG trong `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py`), chuỗi văn bản được mã hóa bằng bộ BPE tự huấn luyện `bpe_8k_struct.json` với `max_length = 256` (đồng nhất tuyệt đối giữa huấn luyện và suy luận) và chạy qua 6 khối `HopeBlock` ở chế độ chỉ đọc (`eta_scale = 0.0`, bất biến theo kích thước batch và đệm phải). Để giảm tính dị hướng của mô hình ngôn ngữ nhân quả mà không gây rò rỉ dữ liệu, hệ thống trừ đi độ lệch `ln_f.bias` ($\boldsymbol{\beta}_{\text{ln}}$) từ chính trọng số checkpoint, gộp trung bình có mặt nạ ở `FP32`, chuẩn hóa $\ell_2$ và hợp nhất với vector băm dấu tiếng Việt + bigram tất định `embed_text_local`:

$$\tilde{\mathbf{h}}_t = \mathbf{h}_t - \boldsymbol{\beta}_{\text{ln}}, \qquad \mathbf{e}_{\text{hope}} = \operatorname{L2Norm}\!\left(\frac{\sum_{t=1}^{T} m_t \tilde{\mathbf{h}}_t}{\max\left(\sum_{t=1}^{T} m_t, 10^{-9}\right)}\right) \in \mathbb{R}^{384}$$

$$\mathbf{e} = \operatorname{L2Norm}\!\left(0.35\,\mathbf{e}_{\text{hope}} + 0.65\,\mathbf{e}_{\text{hash}}\right) \in \mathbb{R}^{384}$$

**Lọc biên tương đối cho không gian cosine tự chủ:** Khác với hiện tượng nén cosine ở mức ~0.80 của các mô hình pre-trained bên ngoài, chẩn đoán OOS trên không gian hợp nhất tự chủ cho ngưỡng nhiễu tách biệt rõ rệt: cosine top-1 của câu hỏi ngoài phạm vi chỉ đạt trung bình **`0.3282`** (p90 **`0.3734`**) trên train và **`0.2783`** (p90 **`0.3457`**) trên val. Trong `VectorRetriever` (`webapp/hybrid_retrieval/vector_retriever.py`), sau khi giảm trọng số boilerplate (`0.35x`), các kết quả vector được lọc theo ngưỡng biên tương đối:

$$\mathcal{H}_{\text{vec}} = \begin{cases} \emptyset, & \text{nếu } s_{(1)} < 0.22, \\ \{ i \mid s_i \ge \max(0.22,\; s_{(1)} - 0.16) \}, & \text{ngược lại.} \end{cases}$$

Bốn kênh truy xuất — Keyword (`w=0.28`), Okapi BM25 [5] (`k1=1.5, b=0.75, w=0.34`), Vector tự chủ đã lọc biên (`w=0.20`) và Metadata (`w=0.18`) — được hợp nhất qua Weighted RRF [4] ($k_{\text{rrf}}=60$) kèm hệ số đồng thuận đa kênh (`1.10x` cho 2 kênh, `1.20x` cho $\ge 3$ kênh).

### 3.2. Head 2 (`StructureClassifierHead`) & Head 3 (`SentenceRefusalHead`)
Thay vì dùng LLM sinh cây tóm tắt như RAPTOR [6] hay trích xuất mệnh đề như Dense X [7], hệ thống kế thừa hướng định tuyến theo bố cục của LAD-RAG [8] và bài toán đủ căn cứ/từ chối chọn lọc [9, 10] bằng hai đầu mạng MLP gọn nhẹ:
- **Head 2 (`51,846` tham số):** Ghép nối vector tự chủ 384-d với 12 đặc trưng bố cục tất định $\mathbf{z}_i = [\mathbf{e}_i \,\|\, \mathbf{f}_{\text{layout},i}] \in \mathbb{R}^{396} \xrightarrow{\text{396}\to\text{128}\to\text{6}} \hat{\mathbf{y}}_i \in \mathbb{R}^{6}$ (`CHAPTER`, `SECTION`, `SUBSECTION`, `BULLET_ITEM`, `BODY`, `TOC_FOOTNOTE`), tích hợp bộ nhớ đệm tiêu đề cha trong `SectionRoutingAdapter`.
- **Head 3 (`411,587` tham số):** Tạo vector tương tác 1,540 chiều $\mathbf{x} = [\mathbf{u}, \mathbf{v}, |\mathbf{u}-\mathbf{v}|, \mathbf{u}\odot\mathbf{v}, \mathbf{f}_{\text{lex}}] \in \mathbb{R}^{1540} \xrightarrow{\text{1540}\to\text{256}\to\text{64}\to\text{2}} [z_{\text{rel}}, z_{\text{ans}}]^{\top}$, huấn luyện với hàm mất mát $\mathcal{L}_{\text{rel}} + 1.25\,\mathcal{L}_{\text{ans}}$ kèm suy giảm ngẫu nhiên đặc trưng từ vựng trên 15% batch, sau đó hiệu chuẩn nhiệt độ hậu kiểm bằng LBFGS trên tập kiểm định ($T = 1.0904$ ở `seed=123`), phục vụ cứu đoạn biên, cổng từ chối kép và cắt tỉa chéo tài liệu trong `EvidenceVerifier`.

---

## 4. Tổng Kết Huấn Luyện 3-Seed Trên GTX 1650 Ti (`.research/heads_train_log.json`)

Tập dữ liệu (`src/unified_encoder/dataset_builder.py`) chia tách tuyệt đối theo `doc_id` thành **32 tài liệu Train** và **10 tài liệu Val** (Head 2: `1,565 / 415` dòng; Head 3: `1,519 / 450` cặp gồm `240 / 84` mẫu `neg_oos_hard` khai thác nội bộ từng phân tập bằng top-3 cosine tự chủ). Toàn bộ **3 lượt kiểm toán `lab_cli.py leakage`** xác nhận **`0` rò rỉ dữ liệu**.

### Bảng 2 — Tổng Hợp Huấn Luyện Đa Hạt Giống (`seeds = [42, 123, 2026]`) & Checkpoint Triển Khai (`seed = 123`)

| Hạng mục | Kết quả 3-Seed (Mean $\pm$ Std) | Checkpoint Triển Khai (`seed = 123`) |
| :--- | :---: | :---: |
| **Phần cứng / Peak VRAM / Tổng thời gian** | GTX 1650 Ti • **`339.3 MB`** Peak VRAM • **`82.54 s`** (`54.82 s` cache + `11.43 s` Head 2 + `9.21 s` Head 3) | `checkpoints/unified_zero_llm/heads.pt` (`1.775 MB`, `463,433` params, `reload_verified=true`) |
| **Head 2 — Val Macro-F1** | **`78.75% ± 0.45%`** (`78.40%`–`79.39%`) | `78.40%` (Best epoch `20/32`, loss `0.2086`) |
| **Head 2 — Val Accuracy / Weighted-F1** | `75.10% ± 0.23%` / `75.00% ± 0.23%` | `74.94%` / `74.91%` |
| **Head 3 — Val Relevance F1 / Accuracy** | **`94.81% ± 0.67%`** / `95.48% ± 0.58%` | `95.41%` / `96.00%` (Prec `96.39%`, Rec `94.44%`, $\tau_{\text{rel}}=0.53$) |
| **Head 3 — Val Refusal F1 / Accuracy** | **`97.17% ± 0.22%`** / `96.52% ± 0.28%` | `97.46%` / `96.89%` (Prec `98.18%`, Rec `96.76%`, Ans-F1 `95.98%`, $\tau_{\text{ref}}=0.52$) |
| **Head 3 — An toàn từ chối (FAR / FRR / OOS-Hard FAR)** | **`3.24% ± 0.00%`** / `3.88% ± 0.72%` / **`0.00% ± 0.00%`** | `3.24%` / `2.91%` / **`0.00%`** |
| **Head 3 — Hiệu chuẩn nhiệt độ $T$ (Val NLL)** | `T = 1.4687 ± 0.2803` (`1.0904`–`1.7604`) | **`T = 1.0904`** (Val NLL `0.1304 -> 0.1296`, Best epoch `3/15`) |

### Bảng 3 — Phân Rã F1 Từng Lớp Của Head 2 (`seed = 123`, Val `n = 415`)

| Lớp cấu trúc | Precision | Recall | F1-Score | Support ($n$) |
| :--- | :---: | :---: | :---: | :---: |
| `SUBSECTION` | 1.0000 | 1.0000 | **1.0000** | 24 |
| `TOC_FOOTNOTE` | 0.8429 | 0.8676 | **0.8551** | 68 |
| `CHAPTER` | 0.7255 | 0.7708 | **0.7475** | 48 |
| `BULLET_ITEM` | 0.8125 | 0.6341 | **0.7123** | 82 |
| `BODY` | 0.6736 | 0.7293 | **0.7004** | 133 |
| `SECTION` | 0.6774 | 0.7000 | **0.6885** | 60 |

---

## 5. Thực Nghiệm Ablation Đơn Biến (R0 $\to$ R3), Chế Độ CPU-Only & Kiểm Định Thống Kê

Đánh giá đầu-cuối thực hiện trên bộ benchmark độc lập `tests/benchmarks/vi_rag_6bucket_gold.jsonl` (5 tài liệu, 33 chunk, 36 câu hỏi chia đều 6 nhóm; đã loại bỏ gợi ý tự động khỏi `required_fact_recall` và chuẩn hóa `NDCG@5` về $[0,1]$).

### Bảng 4 — Kết Quả Ablation Đơn Biến Chính Thức R0–R3 & Thực Đo CPU-Only (`.research/ablation/ablation_table.tex`, `r0_eval.json`..`r3_eval.json`, `r3_cpu_eval.json`)

| Cấu hình (Method) | Pass Rate (%) $\uparrow$ | R@5 (%) $\uparrow$ | NDCG@5 (%) $\uparrow$ | FactRec (%) $\uparrow$ | Leakage (%) $\downarrow$ | Ref-F1 (%) $\uparrow$ | p50 (ms) $\downarrow$ | p95 (ms) $\downarrow$ | RSS RAM (MB) $\downarrow$ | VRAM (MB) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0: Baseline (Hash + Regex, CPU)** | <u>91.67</u> | **100.00** | <u>99.27</u> | 92.39 | <u>10.00</u> | **100.00** | **22.9** | **33.0** | **319.5** | **0.0** |
| **R1: +Struct-HOPE Homegrown Encoder** | <u>91.67</u> | **100.00** | **99.32** | 93.06 | <u>10.00</u> | **100.00** | <u>38.4</u> | <u>59.3</u> | 609.3 | 101.9 |
| **R2: +Head-2 Structure Classifier** | <u>91.67</u> | **100.00** | **99.32** | **95.83** | <u>10.00</u> | **100.00** | 99.1 | 378.5 | 610.6 | 101.9 |
| **R3: +Head-3 Rerank & Refusal (Full, GPU)** | **97.22** | **100.00** | 98.09 | <u>93.61</u> | **0.00** | **100.00** | 115.5 | 472.8 | 612.2 | 101.9 |
| **R3-CPU: Full Homegrown (CPU-only)** | **97.22** | **100.00** | 98.09 | <u>93.61</u> | **0.00** | **100.00** | 170.0 | 784.2 | 569.5 | **0.0** |

> *Ghi chú trung thực:* Không gắn dấu `*` vì trần nền R0 đã đạt `91.67%` trên cỡ mẫu nhỏ $n=36$, khiến $p_{\text{Holm}} = 1.0000$ trên chỉ số Pass Rate nhị phân (xem Bảng 5). MRR đạt `1.0000` (R0–R2) và `0.9833` (R3/R3-CPU); Token F1 đạt `0.2348` (R0) $\to$ `0.2466` (R3/R3-CPU); Exact Match `0.00%` do tổng hợp trích xuất nguyên văn; Refusal Guard đạt `TP=6, FP=0, FN=0, TN=30` (`FRR=0.00%`) trên mọi cấu hình.

### Bảng 5 — Kiểm Định Thống Kê Bắt Cặp So Với R0 (`.research/ablation/stats_holm.json`, $n = 36$)

| So sánh vs. R0 | $\Delta$ Pass Rate (pp) | 95% Bootstrap CI | Paired Perm. $p$ | Holm-Bonferroni $p$ | McNemar $\chi^2$ / $p$ ($b_{01}, b_{10}$) | Paired Cohen's $d$ | Kết luận trung thực ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **R1 vs. R0** | `0.00` | `[0.00, 0.00]` | `1.0000` | `1.0000` | `0.0000` / `1.0000` (`0, 0`) | `0.0000` | Bằng trần Pass Rate R0 (cải thiện nhẹ NDCG@5 & FactRec) |
| **R2 vs. R0** | `0.00` | `[0.00, 0.00]` | `1.0000` | `1.0000` | `0.0000` / `1.0000` (`0, 0`) | `0.0000` | Đạt đỉnh FactRec `95.83%` (+3.44 pp vs. R0) |
| **R3 vs. R0** | **`+5.56`** | `[-5.56, +16.67]` | `0.6373` | `1.0000` | `0.2500` / `0.6171` (`3, 1`) | `0.1667` | **Trần nền `91.67%` trên $n=36$ giới hạn lực kiểm định nhị phân; tác động xác thực chính của Head 3 là triệt tiêu 100% rò rỉ chéo tài liệu (`10.00% -> 0.00%`) & đạt `97.17% ± 0.22%` Refusal F1 trên tập Val `n=450`** |

### Bảng 6 — Phân Rã Tỷ Lệ Đạt Theo 6 Nhóm Câu Hỏi (Per-Bucket Breakdown, $n = 6$ câu/nhóm)

| Nhóm câu hỏi (`bucket`) | R0 (Hash+Regex) | R1 (+Struct-HOPE) | R2 (+Head 2) | R3 (Full GPU / CPU) | Nhận xét chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `exact_parent_heading` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** | Đạt tuyệt đối 6/6 trên toàn bộ cấu hình |
| `short_substring_query` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | 83.3% (5/6) | Còn duy nhất 1 lỗi `q09` do Head 3 cắt hơi chặt tiểu mục phụ |
| `parenthetical_bilingual` | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) | **100.0% (6/6)** | Tăng trọng số thuật ngữ viết hoa + Head 3 giúp đạt tuyệt đối 6/6 |
| `bullet_and_single_fact` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** | Đạt tuyệt đối 6/6 trên mọi cấu hình |
| `multidoc_disambiguation` | 66.7% (4/6) | 66.7% (4/6) | 66.7% (4/6) | **100.0% (6/6)** | Head 3 triệt tiêu hoàn toàn rò rỉ đa tài liệu (4/6 $\to$ 6/6) |
| `hard_out_of_scope` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** | Bảo toàn 100% từ chối chính xác (0 ảo giác) |
| **Tổng số câu sai / Loại lỗi** | **3 lỗi** (`3` leakage) | **3 lỗi** (`3` leakage) | **3 lỗi** (`3` leakage) | **1 lỗi** (`1` incomplete: `q09`) | **Triệt tiêu 100% rò rỉ chéo tài liệu (`10.00% -> 0.00%`), đạt 35/36 (97.22%)** |

---

## 6. Kiểm Toán Tuân Thủ Zero-LLM & Tính Tái Lập (`.research/ablation/audit_zero_llm.json`)

- **Kiểm toán AST tĩnh:** Quét `34` tệp Python $\to$ trạng thái **`PASS`**, `syntax_errors = []`, `zero_llm_audit.compliant = true`, **`findings_count = 0`**, `hardcoded_abs_paths_count = 0`.
- **Đối chiếu 5/5 ký hiệu kiến trúc (`missing = []`):**
  - `StructHOPE` (`src/struct_hope/models.py:518`)
  - `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py:88`)
  - `UnifiedZeroLLMHeads` (`src/unified_encoder/model.py:416`)
  - `SectionRoutingAdapter` (`webapp/section_pipeline.py:513`)
  - `EvidenceVerifier` (`webapp/evidence_verifier.py:198`)
- **Kiểm toán rò rỉ dữ liệu:** Toàn bộ 3 lượt `lab_cli.py leakage` (Train/Val Head 2, Train/Val Head 3, và Train+Val so với Gold Benchmark) đều xác nhận **`0` rò rỉ dữ liệu**. Gói tái lập `.research/ablation/REPRODUCIBILITY_MANIFEST.json` niêm phong SHA-256 cho toàn bộ các artifact thực nghiệm, trọng số checkpoint và bản thảo.

---

## 7. Phân Tích Lỗi Còn Lại & Hạn Chế Trung Thực (Honest Limitations)

Dựa trực tiếp trên `.research/ablation/r3_errors.jsonl`, `.research/ablation/stats_holm.json` và `.research/heads_train_log.json`, nhóm ghi nhận trung thực bốn hạn chế chính:

1. **Duy nhất 1 lỗi còn lại ở R3 (`q09`, `short_substring_query`):** R3 đạt `35/36` (`97.22%`) với `0` lỗi rò rỉ chéo tài liệu và `0` lỗi truy xuất sai, chỉ còn duy nhất 1 lỗi `incomplete_answer` tại **`q09`** (*"thoại VoIP"*, `fact_recall = 0.333`). Do cơ chế cắt tỉa chặt của Head 3 nhằm bảo đảm `0.00%` rò rỉ, một tiểu mục phụ chứa hai ngưỡng chất lượng VoIP còn lại bị lược bớt trên truy vấn ngắn 2 từ này.
2. **Trần hiệu năng nền cao (`91.67%`) và cỡ mẫu $n = 36$ giới hạn lực kiểm định:** Do R0 đã đạt `91.67%` (33/36), mức tăng `+5.56 pp` của R3 (35/36; McNemar `1/3` $p=0.6171$, Permutation $p=0.6373$, Holm-Bonferroni $p=1.0000$) chưa đủ lực thống kê để đạt ý nghĩa trên tỷ lệ đạt nhị phân ở $n=36$. Giá trị xác thực rõ nhất của Head 3 thể hiện ở việc **triệt tiêu 100% rò rỉ chéo tài liệu** (`10.00% -> 0.00%`) và đạt **`97.17% ± 0.22%` Refusal F1** (`0.00%` OOS-Hard FAR) trên tập kiểm định tách tài liệu lớn hơn (`n=450`).
3. **Độ khó lớp `SECTION` ở Head 2 & độ trễ đuôi p95:** Trên 3 seed, Head 2 đạt Macro-F1 `78.75% ± 0.45%` (`SECTION` thấp nhất với `0.6885` F1 ở `seed=123` do tiêu đề không đánh số dễ nhầm với `BODY`). Về độ trễ, dù R3 GPU giữ `p50 = 115.5 ms` (và CPU-only `170.0 ms`), độ trễ đuôi p95 tăng từ `33.0 ms` (R0) lên `472.8 ms` (GPU) và `784.2 ms` (CPU) khi Head 3 mã hóa trực tiếp nhiều đoạn ứng viên; việc tính sẵn embedding chunk khi nạp tài liệu sẽ giảm mạnh p95.
4. **Tính chất trích xuất nguyên văn vs. văn phong sinh tự nhiên:** Tuân thủ tuyệt đối Zero-LLM loại bỏ hoàn toàn ảo giác và đảm bảo trích dẫn chính xác vị trí trang/mục, nhưng không hỗ trợ diễn giải lại câu văn hay tổng hợp số học đa đoạn (Token F1 `0.2466`, Exact Match `0.00%`).

---

## 8. Kiến Trúc Triển Khai Thực Tế (`run_chatbot.py`)

Ứng dụng web FastAPI/SSE kích hoạt mặc định đường chạy **100% Homegrown Zero-LLM** trong `run_chatbot.py` mà không cần bất kỳ kết nối mạng hay kho mô hình bên thứ ba nào:

```text
[Tài liệu PDF/DOCX/MD]
        │
        ▼ (Ingest + Head 2 StructureClassifierHead: tách mục lục, tiêu đề, gạch đầu dòng)
[Kho chỉ mục cục bộ: BM25 + Keyword + NumPy/Qdrant Vector (StructHopeHomegrownEncoder, 384-d, alpha=0.35)]
        │
        ▼ Truy vấn người dùng
[SectionRoutingAdapter (Head 2 xác thực section_path + ancestor cache)] ──► Nếu khớp mục rõ ràng: trả về cây mục
        │ (Nếu là câu hỏi chi tiết / đa tài liệu)
        ▼
[4-Channel Hybrid Retrieval + Homegrown Margin Pruning (s_i >= max(0.22, s_1 - 0.16)) + RRF (k=60)]
        │
        ▼
[5-Level EvidenceVerifier + Head 3 SentenceRefusalHead (seed=123, T=1.0904, tau_rel=0.53, tau_ref=0.52)]
        ├──► Đủ căn cứ (direct_answer > 0) ──► Tổng hợp trích xuất nguyên văn + trích dẫn trang/mục
        └──► Thiếu căn cứ / Ngoài phạm vi  ──► Từ chối chuẩn xác (100% Refusal F1, 0 ảo giác)
```

- **Biến môi trường mặc định (`run_chatbot.py`):**
  - `EMBED_BACKEND=struct_hope` (100% homegrown `StructHopeHomegrownEncoder`; hỗ trợ cả `EMBED_DEVICE=cuda` tốn `101.9 MB` VRAM lẫn `EMBED_DEVICE=cpu` tốn `0.0 MB` VRAM)
  - `USE_HEAD2_STRUCTURE=1`
  - `USE_HEAD3_RERANK_REFUSAL=1`

---

## 9. Tài Liệu Tham Khảo

[1] A. Behrouz, M. Razaviyayn, P. Zhong, and V. Mirrokni, "Nested Learning: The Illusion of Deep Learning Architectures," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2025, arXiv:2512.24695.

[2] A. Behrouz, P. Zhong, and V. Mirrokni, "Titans: Learning to Memorize at Test Time," *arXiv preprint arXiv:2501.00663*, 2025.

[3] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 Text Embeddings: A Technical Report," *arXiv preprint arXiv:2402.05672*, 2024. *(Trích dẫn đối chiếu trong phần nghiên cứu liên quan về bộ mã hóa đa ngôn ngữ pre-trained bên ngoài; không sử dụng trong đường chạy 100% tự chủ của hệ thống.)*

[4] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," in *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*, pp. 758–759, 2009, doi:10.1145/1571941.1572114.

[5] S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009, doi:10.1561/1500000019.

[6] P. Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, and C. D. Manning, "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval," in *International Conference on Learning Representations (ICLR)*, 2024, arXiv:2401.18059.

[7] T. Chen, H. Wang, S. Chen, W. Yu, K. Ma, X. Zhao, H. Zhang, and D. Yu, "Dense X Retrieval: What Retrieval Granularity Should We Use?," in *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 15159–15177, 2024, arXiv:2312.06648.

[8] Z. Sourati, V. P. Prasanna Venkatesh, D. Deshpande, H. Rawlani, F. Ilievski, H.-Â. Sandlin, and A. Mermoud, "LAD-RAG: Layout-Aware Dynamic RAG for Comprehensive Document Understanding," *arXiv preprint*, 2025.

[9] J. Chen, H. Lin, X. Han, and L. Sun, "Benchmarking Large Language Models in Retrieval-Augmented Generation," in *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, vol. 38, no. 16, pp. 17754–17762, 2024, arXiv:2309.01431.

[10] H. Joren, J. Zhang, C.-S. Ferng, D.-C. Juan, A. Taly, and C. Rashtchian, "Sufficient Context: A New Lens on Retrieval Augmented Generation Systems," in *International Conference on Learning Representations (ICLR)*, 2025, arXiv:2411.06037.
