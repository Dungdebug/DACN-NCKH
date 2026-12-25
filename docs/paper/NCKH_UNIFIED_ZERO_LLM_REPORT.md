# Báo Cáo Tổng Kết NCKH / ĐACN: Kiến Trúc Zero-LLM Đa Nhiệm 100% Tự Chủ (**Homegrown AI v3.0**) Trên Nền `Struct-HOPE` & `SA-CMS` Cho Hỏi Đáp Tài Liệu Ngoại Tuyến

> **Phiên bản kiến trúc:** **Homegrown AI v3.0** (`format_version = 3` — 5 đầu mạng PyTorch tự huấn luyện gồm Head 1 v3, Head 2, Head 3 v3 Sentence-Level Answer-Span, Head 4 v3 `K=20` Hard DocRouter, **Head 5 `AnswerSpanHead` trích xuất span mức token trên `Struct-HOPE`** + tăng tốc LRU Prewarm + gắn nhãn miền/phiên bản `SA-CMS`). Nhánh `main`.  
> **Cam kết chủ quyền mô hình:** **100% Homegrown AI (`homegrown_100pct = true`, `zero_llm = true`)** — **0 mô hình AI pre-trained bên ngoài (`external_pretrained_models = []`)**, loại bỏ hoàn toàn `transformers`, HuggingFace và API LLM khỏi đường chạy suy luận.  
> **Minh bạch nguồn gốc lý thuyết:** Khung **CMS** (*Continuum Memory System*) và **HOPE** bắt nguồn từ Behrouz et al. (Google Research / NeurIPS 2025, `arXiv:2512.24695v1`) [1] cùng nền tảng **Titans** [2]. Các mở rộng **`SA-CMS`** (*Structure-Aligned CMS* kèm gắn nhãn miền/phiên bản Level-3), **`Struct-HOPE`** (`~15.16M` tham số), bộ mã hóa **`StructHopeHomegrownEncoder`** và **Homegrown AI v3.0 (5 đầu mạng đa nhiệm)** do nhóm tự thiết kế, tự cài đặt và tự huấn luyện 100% trong kho mã nguồn.  
> **Môi trường thực nghiệm:** NVIDIA GeForce GTX 1650 Ti (`4 GB VRAM`) & chế độ CPU-only (`0.0 MB VRAM`) • Python `3.9.13` • Windows 10 (`AMD64`) • Huấn luyện đa hạt giống (`seeds = [42, 123, 2026]`).  
> **Nguồn số liệu xác thực:** Trích xuất trực tiếp 100% từ `.research/heads_train_log.json` (`version = "v3.0"`), `results/rag_all_datasets_comparison.json` (`suite_20261223_202236_558029`), `results/struct_hope_eval_tables.md` và hồ sơ kiểm định Giai đoạn 1 `.research/ablation/*`.

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Trong các hệ thống hỏi đáp tài liệu tiếng Việt và song ngữ Anh–Việt (PDF, DOCX, Markdown) triển khai tại môi trường cách ly mạng (*air-gapped*), yêu cầu thực tiễn không chỉ dừng ở việc cấm gọi API đám mây hoặc chạy LLM sinh văn bản do nguy cơ ảo giác [9, 10] và giới hạn phần cứng 4 GB VRAM, mà còn đòi hỏi **tự chủ hoàn toàn chuỗi cung ứng mô hình (100% homegrown)** — không phụ thuộc trọng số pre-trained bên thứ ba hay thư viện tải mô hình ngoài.

Báo cáo này tổng kết lộ trình phát triển từ **Giai đoạn 1 (v1.0, 2 đầu mạng)** qua **v2.5 (4 đầu mạng)** đến phiên bản hoàn thiện **Homegrown AI v3.0 (5 đầu mạng đa nhiệm + con trỏ trích xuất span mức token trên `Struct-HOPE` + bộ đệm LRU Prewarm + gắn nhãn miền/phiên bản `SA-CMS`)**:

- **Backbone tự huấn luyện từ đầu (`Struct-HOPE`, `~15.16M` tham số):** Trên cùng ngân sách tiền huấn luyện `100M` tokens seen (5 epochs trên corpus gốc `20,001,503` token đã lọc zero-leakage; `results/struct_hope_eval_tables.md`), `Struct-HOPE` giảm Val PPL từ `27.946` (`baseline_hope`) xuống **`27.672`**; ở giai đoạn SFT, `struct_hope_sft` đạt Val PPL **`39.352`** (so với `39.864`), QA EM **`8.0%`** (so với `6.0%`) và QA F1 **`13.86%`** (so với `11.64%`). Đóng băng làm bộ trích xuất đặc trưng trong `StructHopeHomegrownEncoder` (`eta_scale=0.0`, `max_length=256`, khử `ln_f.bias`, hợp nhất $\alpha=0.35$ với `embed_text_local(384-d)`), bộ mã hóa riêng lẻ chỉ tốn **`74.78 MB` VRAM** (`18.39 ms/truy vấn`), đồng thời xuất trực tiếp chuỗi trạng thái ẩn từng token `[B, T, 384]` phục vụ Head 5. Mã nguồn `src/struct_hope/models.py` cũng bổ sung cờ tùy chọn `per_stream_cms=False` (tách trạng thái biên CMS độc lập theo từng mẫu trong batch cho thế hệ huấn luyện kế tiếp, tương thích ngược 100% với `best.pt`).
- **5 đầu mạng đa nhiệm Homegrown AI v3.0 (`UnifiedZeroLLMHeads`, `2,179,376` tham số, `8.34 MB` — chính xác `8.335 MB`):** Huấn luyện đa hạt giống (`42, 123, 2026`) trong `793.05 s` trên GTX 1650 Ti với đỉnh VRAM **`612.62 MB`** và kiểm toán **0 rò rỉ dữ liệu (`overlap_count = 0`)** trên toàn bộ `9` nguồn benchmark (`3,975` truy vấn duy nhất / `19,862` đoạn văn / `2,585` mã tài liệu; tách `2,185` train / `400` val docs):
  - **Head 1 v3 (`ContrastiveProjectionHead`, `384 -> 768 -> 384`, `591,745` tham số):** Chiếu đối sánh đối xứng phần dư, đạt 3-seed VI Val MRR@5 **`0.9460 ± 0.0146`** (`94.60% ± 1.46%`), EN Val MRR@5 **`0.6606 ± 0.0068`** (`seed=42`: **`0.6693`**) và EN Margin **`0.2152 ± 0.0075`**.
  - **Head 2 (`StructureClassifierHead`, `396 -> 128 -> 6`, `51,846` tham số):** Phân loại 6 cấu trúc dòng tài liệu đạt 3-seed Val Macro-F1 **`78.97% ± 0.75%`** (checkpoint triển khai `seed=42`: **`79.81%`**).
  - **Head 3 v3 (`SentenceRefusalHead`, `1540 -> 384 -> 96 -> 2`, `629,668` tham số):** Kết hợp cổng từ chối hiệu chuẩn nhiệt độ kép `[T_rel, T_ans]` và mất mát xếp hạng biên cặp mức câu (*Sentence-Level Answer-Span Ranking*, margin `0.35`), đạt 3-seed Chunk Rel-F1 **`92.87% ± 0.88%`**, Chunk Refusal-F1 **`93.96% ± 0.32%`** (`seed=42`: **`94.00%`**), **`OOS-Hard FAR = 0.00% ± 0.00%` trên cả 3 hạt giống**, và **VI Sent-Span Acc@1 `96.86% ± 0.89%`** (cao nhất **`98.11%`**).
  - **Head 4 v3 (`DocRouterHead`, `1160 -> 256 -> 64 -> 1`, `314,242` tham số, huấn luyện trên các episode khó `K=20` tài liệu):** Định tuyến tài liệu tầng SA-CMS Level-3 đạt 3-seed EN (`K=20`) Top-1 **`93.73% ± 0.61%`** (`seed=42`: **`94.16%`**), Top-3 **`99.89% ± 0.15%`** (`seed=42`: **`100.00%`**), MRR **`96.76% ± 0.31%`** (`seed=42`: **`97.02%`**); Overall Top-1 **`91.21% ± 0.78%`**, MRR **`94.70% ± 0.53%`**.
  - **Head 5 MỚI (`AnswerSpanHead`, `1536 -> 256 -> ResConv1d(k=3) -> 2`, `591,875` tham số trên trạng thái ẩn token `Struct-HOPE`):** Trích xuất cụm đáp án nguyên văn (*extractive sub-span pointer*) đạt 3-seed **VI Val Span EM `73.72% ± 0.91%`**, **VI Token-F1 `85.99% ± 0.95%`** (`seed=42`: **`86.16%`**); EN Val Span EM **`24.09% ± 2.60%`**, Token-F1 **`36.98% ± 2.64%`** (`seed=42`: **`40.70%`**); Overall Span EM **`32.00% ± 2.10%`**, Token-F1 **`44.80% ± 2.26%`** (`seed=42`: **`47.95%`**).
- **Tăng tốc hệ thống, cấu trúc sâu 9 tầng & độ ổn định triển khai:** Bổ sung bộ đệm vector LRU có giới hạn (`_MAX_CACHE_ENTRIES = 16,384`) kèm nạp ấm theo lô `prewarm_passages` (`batch_size = 64`), gắn nhãn miền (`finance`, `legal`, `medical`, `tech_ai`, `academic`, `general`) và phiên bản/kỳ hạn ở `SA-CMS` Level-3 (`webapp/cms_memory.py`), phân tách tiêu đề tới 9 tầng kèm `ancestor_ids`, khôi phục đánh số Word `word/numbering.xml`, hỏi làm rõ khi trùng tên mục giữa các chương, lớp bảo vệ luồng chính PyTorch Windows (`webapp/torch_guard.py`) cho đủ 5 đầu mạng (`H1–H5`) và kiểm toán đối chứng siêu tham số trực tiếp từ `.pt` (`parity_audit`) trên Dashboard.
- **Kết quả thực nghiệm đầu-cuối đa tập dữ liệu (`results/rag_all_datasets_comparison.json`, `suite_20261223_202236_558029`, 3 bộ dữ liệu — 114 câu hỏi / 69 tài liệu / 285 chunk):**
  - **Gộp cả 3 bộ dữ liệu (114q / 69 docs):** So với Bản gốc Legacy (`pass_rate=56.14%`, `recall@5=88.24%`, `fact_recall=49.76%`, `refusal_f1=62.86%`, `78.53 ms` p50), **Homegrown AI v3.0** nâng `pass_rate` lên **`74.56%` (+18.42 pp)** (chỉ số chấm chặt câu hỏi nhị phân Yes/No phụ `strict_binary_pass_rate = 69.30%` so với Baseline `52.63%`, `+16.67 pp`, do `0/6` câu Yes/No trên HotpotQA chưa có kết luận mở đầu nhị phân), `recall@5` và `MRR` lên **`99.02%` (101/102, +10.78 pp)**, `fact_recall` lên **`67.36%` (+17.60 pp)**, `refusal_f1` lên **`96.00%` (+33.14 pp; P=92.31%, R=100.00%, 0 lỗi bỏ sót từ chối)**, giữ **`0.00%` rò rỉ chéo tài liệu (0/102)**, đồng thời rút độ trễ xuống **`299.38 ms` p50 / `417.32 ms` p95 (`-26.6%` p50 và `-53.4%` p95 so với v2.5 `407.94 / 895.62 ms`)**.
  - **VI-RAG 6-Bucket Gold (36q / 5 docs):** Đạt tuyệt đối **`100.00%` (36/36, 0 lỗi)** so với Bản gốc `80.56%` (`69.16 ms` p50), `100%` Recall@5/MRR/Refusal-F1, `92.22%` Fact Recall, `0.00%` Leakage, `701.1` avg tok (`-26.8%` vs v1.0 `957.6`), với độ trễ **`181.14 ms` p50 (`364.51 ms` p95, nhanh hơn `-25.9%` so với v2.5 `244.44 ms`)**.
  - **VN SA-CMS Structured QA (18q / 4 docs):** Duy trì tuyệt đối **`100.00%`** ở Pass Rate, Recall@5, Fact Recall, Refusal-F1 và `0.00%` Leakage (`154.56 ms` p50).
  - **HotpotQA Multi-File EN (60q / 60 docs):** Nâng `pass_rate` từ `28.33%` lên **`51.67%` (31/60 — đạt `91.2%` trần lý thuyết Zero-Hallucination `56.67%`)**, **`98.33%` Recall@5/MRR**, **`46.30%` Fact Recall**, **`0.00%` Leakage**, giảm `false_refusal` từ `12` xuống **`1`**, và giảm mạnh độ trễ xuống **`330.31 ms` p50 / `424.40 ms` p95 (`-44.1%` p50 và `-56.4%` p95 so với v2.5 `590.79 / 973.36 ms`)**.

---

## 2. Ma Trận Minh Bạch Nguồn Gốc & Kiểm Chứng Backbone `Struct-HOPE`

### 2.1. Phân Tách Nguồn Gốc Học Thuật (Strict Provenance Matrix)

Hệ thống tuân thủ nguyên tắc minh bạch tuyệt đối giữa nền tảng lý thuyết tham khảo, mô hình nhóm tự cài đặt & huấn luyện từ đầu, và thuật toán tất định (`external_pretrained_models = []`).

| Tầng | Thành phần | Nguồn gốc & Phân tách đóng góp | Quy mô tham số / Tài nguyên | Trạng thái v3.0 | Tệp mã nguồn / Artifact chính |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **(0) Nền tảng lý thuyết gốc (Trích dẫn)** | **CMS** (*Continuum Memory System*) & **HOPE** | Behrouz et al., Google Research / NeurIPS 2025 (`arXiv:2512.24695v1`) [1]; nền tảng test-time memory từ Titans [2] | — (Nền tảng lý thuyết, không dùng trọng số ngoài) | Cơ sở thiết kế & đối chứng `baseline_hope` | `nested_learning/cms/`, `nested_learning/hope/` |
| **(a) Mô hình tự thiết kế & huấn luyện từ đầu (Backbone)** | **`Struct-HOPE`** (ST-CMS + Structure-Gated Dual-Scale DGD + Asymmetric Lite-HOPE) & **`SA-CMS`** | **Đề xuất mở rộng của nhóm**, tự cài đặt & huấn luyện từ đầu (`100M` pretrain + SFT) trên bộ BPE 8K tự huấn luyện | `~15.16M` tham số (`6` tầng, $d_{\text{model}}=384$, $d_{\text{mem}}=128$, `vocab=8192`) | **Đóng băng làm backbone trích xuất đặc trưng đoạn & từng token (`eta_scale=0.0`)** | `src/struct_hope/models.py` (`StructHOPE`: dòng 518), `checkpoints/struct_hope_sft/best.pt`, `data/struct_hope_bin/bpe_8k_struct.json` |
| **(b) Bộ mã hóa hợp nhất 100% nội bộ & LRU Prewarm** | **`StructHopeHomegrownEncoder`** (`Struct-HOPE` + `embed_text_local`) & `UnifiedEncoderRuntime` LRU Cache | **Nhóm tự viết 100%**, không `transformers`, không HuggingFace; hỗ trợ `encode_token_hidden_states` & `prewarm_passages` (`16,384` mục) | Vector `384`-d (`max_length=256`, $\alpha=0.35$) • Encoder peak VRAM **`74.78 MB`** (`18.39 ms/query`) | **Bộ mã hóa mặc định (`EMBED_BACKEND=struct_hope`) + LRU Prewarm** | `webapp/neural_encoder.py` (`StructHopeHomegrownEncoder`: dòng 88), `src/unified_encoder/runtime.py` (`prewarm_passages`: dòng 217) |
| **(c) 5 đầu mạng đa nhiệm tự huấn luyện 3-seed (v3.0)** | **H1 v3** (`591,745`) + **H2** (`51,846`) + **H3 v3** (`629,668`) + **H4 v3** (`314,242`) + **H5** `AnswerSpanHead` (`591,875`) | **Nhóm tự thiết kế kiến trúc**, tự xây tập dữ liệu tách tài liệu 0-rò-rỉ và huấn luyện 3 seed trên GTX 1650 Ti | **`2,179,376`** tham số • **`8.34 MB`** (`8.335 MB`, `seed=42`, `format_version=3`) • Peak VRAM train **`612.62 MB`** | **Huấn luyện 3-seed & kiểm chứng nạp lại (`reload_verified=true`)** | `src/unified_encoder/model.py` (`UnifiedZeroLLMHeads`), `src/unified_encoder/train_heads.py`, `checkpoints/unified_zero_llm/heads.pt` |
| **(d) Thuật toán tất định / Heuristic & `SA-CMS` Tagging** | **4-Channel Hybrid Retrieval (Keyword + Okapi BM25 + Pruned Vector + Metadata) + RRF + 5-Level Evidence Verifier + Extractive Synthesizer + `SA-CMS` Domain/Version Tagging** | Okapi BM25 [5] ($k_1=1.5, b=0.75$), Weighted RRF [4] ($k_{\text{rrf}}=60$), lọc biên tương đối, xác minh 5 mức, gắn nhãn `domain_tag`/`version_tags` & tổng hợp nguyên văn | `0` tham số học máy (100% tất định, 0 LLM) | **Tích hợp đầy đủ cả 5 Head + `SA-CMS` Domain/Version Tagging** | `webapp/hybrid_retrieval/vector_retriever.py`, `webapp/cms_memory.py`, `webapp/section_pipeline.py`, `webapp/evidence_verifier.py`, `webapp/synthesizer.py` |

### 2.2. Đánh Giá Định Lượng Mô Hình Nền `Struct-HOPE` (`results/struct_hope_eval_tables.md`)

Trước khi tái sử dụng `Struct-HOPE` làm backbone cho hệ thống Zero-LLM RAG, nhóm đã huấn luyện từ đầu và đối chứng trực tiếp `Struct-HOPE` với `baseline_hope` (cài đặt chuẩn HOPE [1] cùng số tham số `~15.16M`) trên tiền huấn luyện `100M` tokens seen (`5` epochs trên corpus gốc `20,001,503` token đã lọc zero-leakage), tinh chỉnh SFT và ablation công bằng `20M` token (`1` epoch).

### Bảng 1 — Đánh Giá Định Lượng `Struct-HOPE` (15.16M) So Với `baseline_hope` & Ablation Công Bằng 20M (`results/struct_hope_eval_tables.md`)

| Giai đoạn / Mô hình | Tokens | Val PPL $\downarrow$ | Doc Loss $\downarrow$ | Sec Loss $\downarrow$ | QA EM (%) $\uparrow$ | QA F1 (%) $\uparrow$ | ROUGE-L (%) $\uparrow$ | VRAM (MB) $\downarrow$ | tok/s $\uparrow$ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Tiền huấn luyện 100M:* `baseline_hope` | 100,003,840 | <u>27.946</u> | <u>3.34105</u> | <u>3.38586</u> | **5.0** | <u>8.55</u> | <u>0.51</u> | **310.41** | **10,374.1** |
| *Tiền huấn luyện 100M:* **`struct_hope`** | 100,003,840 | **27.672** | **3.33770** | **3.38120** | **5.0** | **9.17** | **0.60** | <u>310.46</u> | <u>9,933.0</u> |
| *Tinh chỉnh SFT:* `baseline_hope_sft` | 5,998,651 | <u>39.864</u> | <u>3.73836</u> | <u>3.77457</u> | <u>6.0</u> | <u>11.64</u> | <u>4.29</u> | <u>307.12</u> | **10,322.9** |
| *Tinh chỉnh SFT:* **`struct_hope_sft`** (Backbone RAG) | 3,817,289 | **39.352** | **3.73506** | **3.76930** | **8.0** | **13.86** | **4.69** | **306.59** | <u>10,026.7</u> |
| *Ablation 20M công bằng:* `struct_hope_20m_fair` | 20,008,960 | <u>108.518</u> | <u>4.69502</u> | **4.71463** | **4.0** | **4.00** | 2.68 | 311.21 | 8,315.8 |
| *Ablation 20M:* `ablation_no_st_cms` | 20,008,960 | 108.802 | 4.70406 | 4.72193 | **4.0** | **4.00** | <u>8.16</u> | **310.46** | **10,061.0** |
| *Ablation 20M:* `ablation_no_struct_dgd` | 20,008,960 | **108.328** | **4.69424** | <u>4.71573</u> | 1.0 | 1.11 | **10.66** | <u>311.18</u> | <u>9,886.6</u> |

> *Nhận xét:* `struct_hope_sft` cải thiện đồng thời Val PPL (`39.864 -> 39.352`), QA EM (`6.0% -> 8.0%`) và QA F1 (`11.64% -> 13.86%`) trong cùng ngưỡng `~307 MB` VRAM; ở ablation 20M công bằng, loại bỏ `Struct-DGD` khiến QA EM/F1 sụt mạnh (`4.0% -> 1.0%` và `4.00% -> 1.11%`), khẳng định vai trò ghi nhớ cấu trúc của bộ nhớ DGD hai thang đo.

---

## 3. Cơ Sở Phương Pháp & Công Thức Toán Học (Homegrown AI v3.0)

### 3.1. Bộ Mã Hóa 100% Tự Chủ `StructHopeHomegrownEncoder`, Trạng Thái Ẩn Mức Token & Lọc Biên Tương Đối
Mô hình nền `StructHOPE` (`src/struct_hope/models.py`) mở rộng khung *Nested Learning* [1] bằng ba cơ chế: (i) **ST-CMS** cập nhật bộ nhớ trung hạn $\mathbf{s}_{\text{mid}} \leftarrow 0.70\,\mathbf{s}_{\text{mid}} + 0.30\,\overline{\mathbf{h}}_{\text{mid}}$ tại `[H2]`/`[TABLE]` (hoặc chu kỳ `4`) và bộ nhớ dài hạn $\mathbf{s}_{\text{low}} \leftarrow 0.85\,\mathbf{s}_{\text{low}} + 0.15\,\overline{\mathbf{h}}_{\text{low}}$ tại `[H1]`/`[DOC]` (hoặc chu kỳ `16`); (ii) **Structure-Gated Dual-Scale DGD** với cặp ma trận FP32 $(\mathbf{M}_{\text{fast}}, \mathbf{M}_{\text{slow}}) \in \mathbb{R}^{128\times 128}$, làm mới mềm $\alpha_{\text{fast}} \leftarrow \alpha_{\text{fast}}(1 - 0.65\,b_t)$ tại ranh giới tài liệu và điều biến ghi chậm theo điểm ngạc nhiên cục bộ $\text{LSS}$; và (iii) **Asymmetric Lite-HOPE** đóng băng chiếu trực giao $\mathbf{W}_q$.

Trong `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py`), văn bản được tách từ bằng bộ BPE tự huấn luyện `bpe_8k_struct.json` (`max_length = 256` đồng nhất giữa huấn luyện và suy luận) và đi qua 6 khối `HopeBlock` ở chế độ chỉ đọc (`eta_scale = 0.0`, bất biến theo kích thước batch và đệm phải). Hệ thống khử thiên lệch dị hướng bằng cách trừ $\boldsymbol{\beta}_{\text{ln}} = \texttt{ln\_f.bias}$, xuất đồng thời (a) chuỗi trạng thái ẩn mức token chuẩn hóa $\ell_2$ $\hat{\mathbf{h}}_t = \operatorname{L2Norm}(\tilde{\mathbf{h}}_t) \cdot m_t \in \mathbb{R}^{384}$ kèm ánh xạ khoảng ký tự `(char_start, char_end)` qua `encode_token_hidden_states` phục vụ **Head 5**, và (b) biểu diễn đoạn văn gộp trung bình có mặt nạ ở `FP32`, hợp nhất với vector băm dấu tiếng Việt + bigram tất định `embed_text_local`:

$$\tilde{\mathbf{h}}_t = \mathbf{h}_t - \boldsymbol{\beta}_{\text{ln}}, \qquad \mathbf{e}_{\text{hope}} = \operatorname{L2Norm}\!\left(\frac{\sum_{t=1}^{T} m_t \tilde{\mathbf{h}}_t}{\max\left(\sum_{t=1}^{T} m_t, 10^{-9}\right)}\right) \in \mathbb{R}^{384}$$

$$\mathbf{e}_{\text{raw}} = \operatorname{L2Norm}\!\left(0.35\,\mathbf{e}_{\text{hope}} + 0.65\,\mathbf{e}_{\text{hash}}\right) \in \mathbb{R}^{384}$$

Sau giảm trọng số boilerplate (`0.35x`), các kết quả truy xuất vector được lọc biên tương đối trong `VectorRetriever` (`webapp/hybrid_retrieval/vector_retriever.py`):

$$\mathcal{H}_{\text{vec}} = \begin{cases} \emptyset, & \text{nếu } s_{(1)} < 0.22, \\ \{ i \mid s_i \ge \max(0.22,\; s_{(1)} - 0.16) \}, & \text{ngược lại.} \end{cases}$$

Bốn kênh truy xuất — Keyword (`w=0.28`), Okapi BM25 [5] (`k1=1.5, b=0.75, w=0.34`), Vector tự chủ sau Head 1 v3 + lọc biên (`w=0.20`) và Metadata (`w=0.18`) — được hợp nhất qua Weighted RRF [4] ($k_{\text{rrf}}=60$) kèm hệ số đồng thuận đa kênh (`1.10x` cho 2 kênh, `1.20x` cho $\ge 3$ kênh).

### 3.2. Head 1 v3 (`ContrastiveProjectionHead`, `384 -> 768 -> 384`, `591,745` tham số)
Mở rộng lớp ẩn từ `512` lên `768` để tăng sức biểu diễn song ngữ mà vẫn giữ neo tọa độ thực thể hiếm từ $\mathbf{e}_{\text{raw}}$, Head 1 v3 (`src/unified_encoder/model.py`) áp dụng phép chiếu phần dư chuẩn hóa $\ell_2$ với hệ số $\gamma = \operatorname{clamp}(\texttt{res\_scale}, 0, 2)$ (`seed=42`: $\gamma = 0.2386$):

$$\mathbf{z}(\mathbf{x}) = \operatorname{L2Norm}\!\left(\mathbf{x} + \gamma\,\mathbf{W}_2^{(1)}\operatorname{Drop}_{0.10}\!\left(\operatorname{GELU}\!\left(\mathbf{W}_1^{(1)}\operatorname{LN}(\mathbf{x}) + \mathbf{b}_1^{(1)}\right)\right) + \gamma\,\mathbf{b}_2^{(1)}\right) \in \mathbb{R}^{384}$$

với $\mathbf{W}_1^{(1)} \in \mathbb{R}^{768\times 384}$, $\mathbf{W}_2^{(1)} \in \mathbb{R}^{384\times 768}$. Hàm mất mát kết hợp InfoNCE đối xứng ($\tau = 0.07$, che mặt nạ âm tính giả cùng `doc_id`), mất mát biên âm khó (`margin = 0.25`) và neo bảo toàn danh tính (`anchor_weight = 2.0`):

$$\mathcal{L}_{\text{H1}} = \mathcal{L}_{\text{InfoNCE}}^{\text{sym}}(\tau=0.07) + \mathcal{L}_{\text{margin}}(m=0.25) + 2.0\,\mathcal{L}_{\text{anchor}}$$

Trong không gian Head 1 v3 (`seed=42`), nền nhiễu cosine OOS giảm còn trung bình **`0.2647`** (`p90 = 0.3072`) trên train và **`0.2117`** (`p90 = 0.2544`) trên val.

### 3.3. Head 2 (`StructureClassifierHead`, `396 -> 128 -> 6`, `51,846` tham số)
Thay vì dùng LLM sinh cây tóm tắt như RAPTOR [6] hay trích xuất mệnh đề như Dense X [7], Head 2 kế thừa hướng định tuyến theo bố cục của LAD-RAG [8] trên vector đóng băng $\mathbf{e}_{\text{raw}}$ ghép nối 12 đặc trưng bố cục tất định $\mathbf{f}_{\text{layout},i} \in \mathbb{R}^{12}$:

$$\mathbf{z}_i = [\mathbf{e}_{\text{raw},i} \,\|\, \mathbf{f}_{\text{layout},i}] \in \mathbb{R}^{396} \xrightarrow{\text{396}\to\text{128}\to\text{6}} \hat{\mathbf{y}}_i^{\text{struct}} \in \mathbb{R}^{6}$$

phân loại 6 lớp (`CHAPTER`, `SECTION`, `SUBSECTION`, `BULLET_ITEM`, `BODY`, `TOC_FOOTNOTE`), huấn luyện bằng cross-entropy có trọng số nghịch đảo làm mượt ($w_c \propto (N/(6 n_c))^{0.75}$, `label_smoothing=0.03`) và tích hợp bộ nhớ đệm tiêu đề cha trong `SectionRoutingAdapter`.

### 3.4. Head 3 v3 (`SentenceRefusalHead`, `1540 -> 384 -> 96 -> 2`, `629,668` tham số — Cổng Từ Chối 0% OOS-Hard FAR & Xếp Hạng Câu Chứa Đáp Án)
Trên cặp vector truy vấn–ứng viên đã qua Head 1 v3 $(\mathbf{u}, \mathbf{v}) \in \mathbb{R}^{384}\times\mathbb{R}^{384}$ và 4 đặc trưng từ vựng tiếng Việt $\mathbf{f}_{\text{lex}} \in [0,1]^4$, Head 3 v3 mở rộng dung lượng ẩn lên `384 -> 96` trên tương tác 1,540 chiều:

$$\mathbf{x} = [\mathbf{u},\; \mathbf{v},\; |\mathbf{u}-\mathbf{v}|,\; \mathbf{u}\odot\mathbf{v},\; \mathbf{f}_{\text{lex}}] \in \mathbb{R}^{1540} \xrightarrow{\text{1540}\to\text{384}\to\text{96}\to\text{2}} [z_{\text{rel}}, z_{\text{ans}}]^{\top}$$

Hàm mục tiêu đa tầng (`src/unified_encoder/train_heads.py`) kết hợp BCE có trọng số dương ($\mathcal{L}_{\text{rel}} + 1.25\,\mathcal{L}_{\text{ans}}$), xếp hạng biên cặp mức đoạn văn (`margin = 0.25`, `5,817` cặp) và **xếp hạng biên cặp mức câu (*Sentence-Level Answer-Span Margin Loss*, `margin = 0.35`, `3,738` cặp)** giữa câu chứa đáp án (`*_sent_pos_ans`) và câu nhiễu cùng đoạn văn (`*_sent_neg_same_para`):

$$\mathcal{L}_{\text{H3}} = \mathcal{L}_{\text{BCE}}^{\text{rel}} + 1.25\,\mathcal{L}_{\text{BCE}}^{\text{ans}} + \mathcal{L}_{\text{rank}}^{\text{chunk}}(m=0.25) + 1.25\,\mathcal{L}_{\text{sent}}^{\text{prob}}(m=0.35) + 0.35\,\mathcal{L}_{\text{sent}}^{\text{logit}}(m=0.35)$$

Hiệu chuẩn nhiệt độ kép $[T_{\text{rel}}, T_{\text{ans}}]$ bằng LBFGS trên tập kiểm định (`seed=42`: $T_{\text{rel}} = 2.5100$, $T_{\text{ans}} = 3.3444$; giảm Val NLL từ `0.4645` xuống `0.2759`) mang lại **`OOS-Hard FAR = 0.00% ± 0.00%`** tuyệt đối trên cả 3 hạt giống:

$$p_{\text{rel}} = \sigma\!\left(\frac{z_{\text{rel}}}{T_{\text{rel}}}\right), \qquad p_{\text{ans}} = \sigma\!\left(\frac{z_{\text{ans}}}{T_{\text{ans}}}\right)$$

### 3.5. Head 4 v3 (`DocRouterHead`, `1160 -> 256 -> 64 -> 1`, `314,242` tham số — Định Tuyến Đa Tài Liệu Khó `K=20`)
Ở v3.0, Head 4 v3 nâng dung lượng tầng ẩn lên `256 -> 64` và tăng độ khó tập huấn luyện lên **`K=20` tài liệu ứng viên mỗi episode** (Val: `K=20` cho EN, `K=10` cho VI) để mô phỏng sát kho tài liệu thực tế hàng chục tệp. Tại tầng `SA-CMS` Level-3, Head 4 v3 kết hợp vector truy vấn $\mathbf{u}$, vector đoạn tốt nhất $\mathbf{d}_{\max}$, vector trung bình tài liệu $\mathbf{d}_{\text{mean}}$ và 6 đặc trưng tài liệu $\mathbf{f}_{\text{doc}} \in \mathbb{R}^{6}$:

$$\mathbf{x}_{\text{doc}} = [\mathbf{u}\odot\mathbf{d}_{\max},\; |\mathbf{u}-\mathbf{d}_{\max}|,\; \mathbf{u}\odot\mathbf{d}_{\text{mean}},\; \mathbf{u}^{\top}\mathbf{d}_{\max},\; \mathbf{u}^{\top}\mathbf{d}_{\text{mean}},\; \mathbf{f}_{\text{doc}}] \in \mathbb{R}^{1160} \xrightarrow{\text{1160}\to\text{256}\to\text{64}\to\text{1}} z_{\text{doc}}$$

Huấn luyện theo từng *episode* bằng $\mathcal{L}_{\text{H4}} = \mathcal{L}_{\text{CE}}^{\text{listwise}} + 0.5\,\mathcal{L}_{\text{BCE}}^{\text{doc}}$ (kèm 15% dropout tín hiệu BM25) và hiệu chuẩn nhiệt độ $T_{\text{doc}}$ (`seed=42`: $T_{\text{doc}} = 2.3541$, Val NLL `0.0826 -> 0.0514`), Head 4 v3 đạt **`99.89% ± 0.15%`** EN Top-3 Recall (`100.00%` ở `seed=42`) trên các episode khó `K=20`.

### 3.6. Head 5 MỚI (`AnswerSpanHead`, `1536 -> 256 -> ResConv1d(k=3) -> 2`, `591,875` tham số — Con Trỏ Trích Xuất Cụm Đáp Án Nguyên Văn)
Điểm đột phá mới nhất của **Homegrown AI v3.0** là khai thác trực tiếp chuỗi trạng thái ẩn từng token đóng băng $\mathbf{H} = [\hat{\mathbf{h}}_1, \dots, \hat{\mathbf{h}}_T] \in \mathbb{R}^{T\times 384}$ (với mặt nạ token thật $m_t \in \{0, 1\}$) từ `Struct-HOPE` mà không gộp trung bình (*unpooled*), kết hợp với vector truy vấn $\mathbf{u} \in \mathbb{R}^{384}$ đã qua Head 1 v3 (`src/unified_encoder/model.py`):

$$\mathbf{x}_t = \left[\hat{\mathbf{h}}_t,\; \mathbf{u},\; \hat{\mathbf{h}}_t \odot \mathbf{u},\; |\hat{\mathbf{h}}_t - \mathbf{u}|\right] \in \mathbb{R}^{1536}$$

$$\mathbf{h}_t^{(1)} = m_t \cdot \operatorname{Drop}_{0.15}\!\left(\operatorname{GELU}\!\left(\operatorname{LN}\!\left(\mathbf{W}_{\text{proj}}\mathbf{x}_t + \mathbf{b}_{\text{proj}}\right)\right)\right) \in \mathbb{R}^{256}$$

$$\mathbf{H}^{(2)} = \operatorname{LN}\!\left(\mathbf{H}^{(1)} + \operatorname{GELU}\!\left(\operatorname{Conv1d}_{k=3,\text{pad}=1}\!\left(\mathbf{H}^{(1)}\right)\right)\right) \in \mathbb{R}^{T\times 256}, \qquad [z_t^{\text{start}}, z_t^{\text{end}}]^{\top} = \mathbf{W}_{\text{out}}\mathbf{h}_t^{(2)} + \mathbf{b}_{\text{out}}$$

Các vị trí đệm (`m_t <= 0.5`) được triệt tiêu trước `Conv1d` (ngăn rò rỉ biên đệm sang token cuối) và che bằng `-1e4` trên đầu ra logit. Head 5 được huấn luyện bằng tổng cross-entropy đối xứng $\mathcal{L}_{\text{H5}} = \frac{1}{2}(\mathcal{L}_{\text{CE}}^{\text{start}} + \mathcal{L}_{\text{CE}}^{\text{end}})$ và hiệu chuẩn nhiệt độ $T_{\text{span}}$ bằng LBFGS (`seed=42`: $T_{\text{span}} = 3.7252$, giảm Val NLL từ `4.6821` xuống `2.1907`).

Khi giải mã (`decode_answer_span_from_logits`), hệ thống chọn cặp chỉ số hợp lệ $0 \le s \le e < \min(L, s + L_{\max})$ cực đại hóa $\log p_{\text{start}}(s) + \log p_{\text{end}}(e)$, căn chỉnh nhẹ theo ranh giới từ để không cắt đôi âm tiết BPE và bảo đảm tuyệt đối `verbatim_span in text` (**0% ảo giác**). Trong `webapp/synthesizer.py`, Head 5 được mở cổng có kiểm soát cho truy vấn thực kiện (`conf >= 0.42`, độ dài `2–100` ký tự, `< 70%` đoạn gốc, không chứa bảng/xuống dòng) để gắn nhãn đáp án trọng tâm (`**Trọng tâm:**` / `**Key answer:**`) ngay đầu câu trả lời trích xuất.

### 3.7. Tối Ưu Hóa Độ Trễ (LRU Prewarm) & Gắn Nhãn Miền/Phiên Bản `SA-CMS` Level-3
- **Bộ đệm LRU + Nạp ấm theo lô (`src/unified_encoder/runtime.py`):** `UnifiedEncoderRuntime` duy trì bộ đệm trong bộ nhớ có giới hạn `_passage_cache` (`OrderedDict`, tối đa `16,384` mục, khóa `(head1_active, text)`) kết hợp hàm `prewarm_passages(texts)` mã hóa theo lô (`batch_size = 64`) một lượt duy nhất trên GPU khi nạp tài liệu. Nhờ loại bỏ mã hóa lặp lại ở Head 3 và Head 4 tại thời điểm truy vấn, độ trễ suy luận giảm mạnh trên toàn bộ 3 bộ dữ liệu: **Pooled p50 `-26.6%` (`407.94 -> 299.38 ms`)**, **Pooled p95 `-53.4%` (`895.62 -> 417.32 ms`)**, riêng **HotpotQA 60-tài-liệu p50 `-44.1%` (`590.79 -> 330.31 ms`) và p95 `-56.4%` (`973.36 -> 424.40 ms`)**.
- **Gắn nhãn miền & phiên bản `SA-CMS` Level-3 (`webapp/cms_memory.py`):** Hàm tất định `_infer_doc_domain_and_versions` tự động phân loại nút `DocumentMemoryNode` vào 5 miền chuyên ngành (`finance`, `legal`, `medical`, `tech_ai`, `academic`, mặc định `general`) và trích xuất danh sách `version_tags` (năm `202x/2030`, quý `Q1–Q4`, phiên bản `v1.x`), song hành cùng cơ chế `diff_document_versions` theo dõi thay đổi giữa các phiên bản tài liệu và tạo nền trực tiếp cho phân mảnh chỉ mục theo miền ở lộ trình v3.5–v4.0.

---

## 4. Kiểm Toán Không Rò Rỉ & Tổng Kết Huấn Luyện 3-Seed v3.0 (`.research/heads_train_log.json`)

### 4.1. Kiểm Toán Chống Rò Rỉ Dữ Liệu Toàn Diện (`overlap_count = 0`)
Bộ sinh dữ liệu (`src/unified_encoder/dataset_builder.py`) quét toàn bộ **`9` nguồn benchmark và kho tài liệu kiểm thử** (`194` câu hỏi benchmark, `554` tiêu đề, `132` mã tài liệu, `585` tiền tố đoạn văn — gồm `vi_rag_6bucket_gold.jsonl`, 5 tệp corpus benchmark, `vn_sacms_eval_benchmark.json`, `val_qa_benchmark.json` và `vi_qa_dashboard_val_sample.jsonl`). Khi lọc dữ liệu SFT (`6,900` dòng quét), hệ thống tự động loại `11` dòng trùng tiêu đề, `2,109` dòng QA bị cắt cụt không chứa đáp án và `52` dòng có nguy cơ rò rỉ H2 chéo phân tập, giữ lại `2,020` tài liệu QA và `523` tài liệu từ chối.

Toàn bộ tập huấn luyện/kiểm định chia tách tuyệt đối theo `doc_id` thành **`2,185` tài liệu Train** và **`400` tài liệu Val** (`26,931` văn bản duy nhất và `2,089` ngữ cảnh span duy nhất được mã hóa một lần). Kiểm toán cuối xác nhận **`zero_leakage_verified = true`** trên **`3,975` truy vấn duy nhất**, **`19,862` đoạn văn duy nhất** và **`2,585` mã tài liệu**: `question_overlaps = 0`, `doc_id_overlaps = 0`, `title_overlaps = 0`, `passage_prefix_overlaps = 0` (**`overlap_count = 0`**).

### Bảng 2 — Tổng Hợp Huấn Luyện Đa Hạt Giống Homegrown AI v3.0 (`seeds = [42, 123, 2026]`) & Checkpoint Triển Khai (`seed = 42`)

| Thành phần / Chỉ số kiểm định | Tập dữ liệu (Train / Val) | Kết quả 3-Seed (Mean $\pm$ Std) | Checkpoint Triển Khai (`seed = 42`) |
| :--- | :---: | :---: | :---: |
| **Phần cứng / VRAM / Thời gian tổng** | `2,185` / `400` docs (`26,931` texts; `2,089` span ctxs) | GTX 1650 Ti • **`612.62 MB`** Peak VRAM • **`793.05 s`** (`302.38 s` emb + `20.25 s` tok + `22.18 s` H1 + `7.17 s` H2 + `164.28 s` H3 + `143.69 s` H4 + `90.97 s` H5) | `checkpoints/unified_zero_llm/heads.pt` (**`8.34 MB`** [`8.335 MB`], **`2,179,376`** params, `format_version=3`, `reload_verified=true`) |
| **Head 1 v3 (`384->768->384`) — VI MRR@5 / Margin** | `4,192` (`6,672` bal.) / `814` pairs | **`0.9460 ± 0.0146`** / **`0.3719 ± 0.0012`** | `0.9272` (vs raw `0.9250`) / `0.3718` (vs raw `0.2973`) |
| **Head 1 v3 — EN MRR@5 / Margin** | (như trên) | **`0.6606 ± 0.0068`** / **`0.2152 ± 0.0075`** | **`0.6693`** / `0.2112` (vs raw `0.1781`; wrong-doc cos `0.1095 -> 0.0691`) |
| **Head 2 (`396->128->6`) — Val Macro-F1 / Acc / W-F1** | `1,565` / `415` dòng (6 lớp) | **`78.97% ± 0.75%`** / `75.18% ± 0.78%` / `74.96% ± 0.66%` | **`79.81%`** / `76.14%` / `75.66%` (Best epoch `3/15`) |
| **Head 3 v3 (`1540->384->96->2`) — Chunk Rel-F1 / Ref-F1** | `13,279` (`22,488` bal.) / `2,379` base (`5,817` chunk / `3,738` sent rank pairs) | **`92.87% ± 0.88%`** / **`93.96% ± 0.32%`** | `93.45%` / **`94.00%`** (VI Ref-F1 **`98.14%`**, EN `91.41%`) |
| **Head 3 v3 — An toàn (FAR / FRR / OOS-Hard FAR)** | (như trên) | `5.48% ± 1.21%` / `6.88% ± 1.08%` / **`0.00% ± 0.00%`** | `6.67%` / `5.41%` / **`0.00%`** ($\tau_{\text{rel}}=0.57$, $\tau_{\text{ref}}=0.505$) |
| **Head 3 v3 — Sentence-Span VI / EN (Acc@1 / MRR)** | `292` val queries (`53` VI / `239` EN) | **VI: `96.86% ± 0.89%` (max `98.11%`) / `98.32% ± 0.54%`** • EN: `61.51% ± 1.49%` / `78.89% ± 0.78%` | **VI: `96.23%` / `98.11%`** • EN: `60.67%` / `78.45%` (Overall: `67.12%` / `82.02%`) |
| **Head 3 v3 — Hiệu chuẩn kép $[T_{\text{rel}}, T_{\text{ans}}]$** | Val NLL hiệu chuẩn | `2.4463 ± 0.5867` / `3.0471 ± 0.8154` | **`[2.5100, 3.3444]`** (Val NLL `0.4645 -> 0.2759`) |
| **Head 4 v3 (`1160->256->64->1`, `K=20`) — Overall Top-1 / MRR** | `2,294` (`3,532` bal.) / `478` episodes | **`91.21% ± 0.78%`** / **`94.70% ± 0.53%`** | **`92.26%`** / **`95.35%`** (Top-3 **`98.12%`**, $T_{\text{doc}}=2.3541$, NLL `0.0826 -> 0.0514`) |
| **Head 4 v3 — EN (`K=20`) / VI (`K=10`) Top-1 / Top-3 / MRR** | `308` EN (`K=20`) / `170` VI (`K=10`) | **EN: `93.73% ± 0.61%` / `99.89% ± 0.15%` / `96.76% ± 0.31%`** • VI: `86.67% ± 2.27%` / `94.12% ± 0.83%` / `90.97% ± 1.53%` | **EN: `94.16%` / `100.00%` / `97.02%`** • VI: `88.82%` / `94.71%` / `92.33%` |
| **Head 5 MỚI (`AnswerSpanHead`, `1536->256->ResConv1d->2`) — VI EM / F1** | `1,748` aligned (`2,276` bal.) / `326` aligned (`52` VI / `274` EN) | **VI EM: `73.72% ± 0.91%` / VI F1: `85.99% ± 0.95%`** | **VI EM: `73.08%` / VI F1: `86.16%`** |
| **Head 5 MỚI — EN & Overall Span EM / Token-F1** | (như trên) | EN: `24.09% ± 2.60%` / `36.98% ± 2.64%` • **Overall: `32.00% ± 2.10%` / `44.80% ± 2.26%`** | EN: `27.74%` / **`40.70%`** • **Overall: `34.97%` / `47.95%`** ($T_{\text{span}}=3.7252$, NLL `4.6821 -> 2.1907`) |

### Bảng 3 — Phân Rã F1 Từng Lớp Của Head 2 Trong Checkpoint v3.0 (`seed = 42`, Val `n = 415`)

| Lớp cấu trúc | Precision | Recall | F1-Score | Support ($n$) |
| :--- | :---: | :---: | :---: | :---: |
| `SUBSECTION` | 1.0000 | 1.0000 | **1.0000** | 24 |
| `TOC_FOOTNOTE` | 0.7875 | 0.9265 | **0.8514** | 68 |
| `CHAPTER` | 0.7414 | 0.8958 | **0.8113** | 48 |
| `BULLET_ITEM` | 0.7159 | 0.7683 | **0.7412** | 82 |
| `SECTION` | 0.6875 | 0.7333 | **0.7097** | 60 |
| `BODY` | 0.7822 | 0.5940 | **0.6752** | 133 |

---

## 5. Kết Quả Thực Nghiệm Đầu-Cuối Đa Tập Dữ Liệu (v3.0) & Đối Chiếu Lịch Sử (`v1.0 -> v2.5 -> v3.0`)

### 5.1. Đánh Giá Chính Homegrown AI v3.0 Trên 3 Bộ Dữ Liệu (`results/rag_all_datasets_comparison.json`)

Bộ kiểm định tự động `suite_20261223_202236_558029` (`seed = 42`, `top_k = 5`, tổng thời gian chạy `88.1 s`) đối chiếu trực tiếp **Bản gốc (Baseline Legacy SA-CMS + Hash 384-d, CPU, tắt Hybrid RRF / Section Routing / OOS Guard / 5 Heads)** với **Homegrown AI v3.0 (4-Channel Hybrid RRF + `StructHopeHomegrownEncoder` + 5 Trained Heads + LRU Prewarm + `SA-CMS`, CUDA)** trên **3 bộ dữ liệu độc lập** (tổng **114 truy vấn / 69 tài liệu / 285 chunk**).

### Bảng 4 — So Sánh Đầu-Cuối Bản Gốc (Baseline Legacy) vs. Homegrown AI v3.0 Trên 3 Tập Dữ Liệu (`suite_20261223_202236_558029`)

| Tập dữ liệu (Quy mô) | Hệ thống | Pass Rate (%) $\uparrow$ | R@5 (%) $\uparrow$ | MRR (%) $\uparrow$ | FactRec (%) $\uparrow$ | Ref-F1 (%) $\uparrow$ | Leak (%) $\downarrow$ | False Ref. $\downarrow$ | Lỗi $\downarrow$ | Avg Tok $\downarrow$ | p50 / p95 (ms) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VI-RAG 6-Bucket Gold** | Baseline Legacy | 80.56 (29/36) | **100.00** | **100.00** | 75.89 | 90.91 | **0.00** | **0** | 7 | **455.0** | **69.16** / **95.33** |
| *(36q / 5 docs / 33 chunks)* | **Homegrown AI v3.0** | **100.00** (36/36) | **100.00** | **100.00** | **92.22** | **100.00** | **0.00** | **0** | **0** | 701.1 | 181.14 / 364.51 |
| **VN SA-CMS Structured QA** | Baseline Legacy | **100.00** (18/18) | **100.00** | **100.00** | **100.00** | **100.00** | **0.00** | **0** | **0** | **153.1** | **60.60** / **71.59** |
| *(18q / 4 docs / 12 chunks)* | **Homegrown AI v3.0** | **100.00** (18/18) | **100.00** | **100.00** | **100.00** | **100.00** | **0.00** | **0** | **0** | 156.7 | 154.56 / 250.46 |
| **HotpotQA Multi-File (EN)** | Baseline Legacy | 28.33 (17/60) | 80.00 | 80.00 | 24.07 | N/A | **0.00** | 12 | 43 | **182.0** | **91.84** / **136.69** |
| *(60q / 60 docs / 240 chunks)* | **Homegrown AI v3.0** | **51.67** (31/60)$^\dagger$ | **98.33** | **98.33** | **46.30** | N/A | **0.00** | **1** | **29** | 352.4 | 330.31 / 424.40 |
| **Gộp Cả 3 Tập (Pooled)** | Baseline Legacy | 56.14 (64/114) | 88.24 | 88.24 | 49.76 | 62.86 | **0.00** | 12 | 50 | **263.6** | **78.53** / **120.99** |
| *(114q / 69 docs / 285 chunks)* | **Homegrown AI v3.0** | **74.56** (85/114) | **99.02** | **99.02** | **67.36** | **96.00** | **0.00** | **1** | **29** | 431.6 | 299.38 / 417.32 |
| | *Chênh lệch ($\Delta$ v3.0 vs. Baseline)* | **`+18.42 pp`** | **`+10.78 pp`** | **`+10.78 pp`** | **`+17.60 pp`** | **`+33.14 pp`** | `0.00 pp` | **`-11`** | **`-42.0%`** | `+168.0` | `+220.85` / `+296.33` |

> $^\dagger$ Trên `hotpotqa_val_benchmark`, `21/60` mẫu bị cắt còn 4 đoạn đầu trong `val_qa_benchmark.json` (`scripts/build_struct_hope_corpus_60m.py:217`), thiết lập **trần lý thuyết Zero-Hallucination ở mức `34/60 = 56.67%`**. Mức **`31/60 = 51.67%`** của v3.0 đạt **`91.2%` trần lý thuyết** mà không phát sinh bất kỳ ảo giác hay nhiễm chéo tài liệu nào (`0/60`). Refusal F1 tính chính xác từ ma trận nhầm lẫn trong JSON (`vi_rag`: Baseline `TP=5,FP=0,FN=1,TN=30` $\to$ `90.91%`, v3.0 `TP=6,FP=0,FN=0,TN=30` $\to$ `100.00%`; Pooled: Baseline `TP=11,FP=12,FN=1,TN=90` $\to$ `62.86%`, v3.0 `TP=12,FP=1,FN=0,TN=101` $\to$ `P=92.31%, R=100.00%, F1=96.00%`). Không gắn p-value của Giai đoạn 1 v1.0 cho bảng v3.0 này.

### Bảng 5 — Tiến Hóa Kiến Trúc Qua Các Phiên Bản (`Baseline Legacy -> Stage-1 v1.0 -> v2.5 -> Homegrown AI v3.0`)

| Mốc kiến trúc | Thành phần AI tự huấn luyện | Quy mô Heads | VI-RAG Gold (36q) Pass / p50 (ms) / Avg Tok | HotpotQA 60-File (60q) Pass / R@5 / p50 / p95 (ms) | Pooled 3-Dataset (114q) Pass / Ref-F1 / p50 / p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Legacy (SA-CMS + Hash)** | `0` đầu mạng (Hash + Legacy SA-CMS) | `0` | `80.56%` / `69.16` / `455.0` | `28.33%` / `80.00%` / `91.84` / `136.69` | `56.14%` / `62.86%` / `78.53` / `120.99` |
| **Stage-1 v1.0 (R3, 2 Heads)** | `Struct-HOPE` + **H2** + **H3 v1.0** | `463,433` (`1.775 MB`) | `97.22%` (35/36) / `115.5` / `957.6` | *(Chưa có H1/H4 DocRouter)* | *(Đánh giá ở suite 36q)* |
| **Homegrown AI v2.5 (4 Heads)** | `Struct-HOPE` + **H1** + **H2** + **H3 v2.5** + **H4** | `1,094,029` (`4.191 MB`) | `100.00%` (36/36) / `244.44` / `693.7` | `51.67%` / `98.33%` / `590.79` / `973.36` | `74.56%` / `96.00%` / `407.94` / `895.62` |
| **Homegrown AI v3.0 (5 Heads + LRU Prewarm)** | `Struct-HOPE` + **H1 v3** + **H2** + **H3 v3** + **H4 v3 (`K=20`)** + **H5 (`AnswerSpanHead`)** + **LRU Prewarm** + **`SA-CMS` Tagging** | **`2,179,376`** (**`8.34 MB`**) | **`100.00%`** (36/36) / **`181.14`** (`-25.9%` vs v2.5) / `701.1` | **`51.67%`** (`91.2%` trần) / **`98.33%`** / **`330.31`** (`-44.1%`) / **`424.40`** (`-56.4%`) | **`74.56%`** / **`96.00%`** / **`299.38`** (`-26.6%`) / **`417.32`** (`-53.4%`) |

### 5.2. Đối Chiếu Giai Đoạn 1 — Ablation Đơn Biến (Chỉ Áp Dụng Cho v1.0, 2 Heads, `R0 -> R3` + `R3-CPU`, `n = 36`)

Để bảo toàn đầy đủ chuỗi bằng chứng lịch sử và không bóp méo bất kỳ kiểm định thống kê nào, các bảng dưới đây giữ nguyên kết quả **Ablation đơn biến Giai đoạn 1 (Homegrown AI v1.0, 2 Heads, Commit `e699198`, `.research/ablation/*`)** trên `vi_rag_6bucket_gold.jsonl` ($n=36$). Mọi giá trị $p$ trong Bảng 7 chỉ áp dụng riêng cho Giai đoạn 1 v1.0 và tuyệt đối không ngoại suy sang v3.0.

### Bảng 6 — Giai Đoạn 1 (v1.0, 2 Heads): Ablation Đơn Biến `R0–R3` & Thực Đo CPU-Only (`.research/ablation/ablation_table.tex`, `r0_eval.json`..`r3_cpu_eval.json`)

| Cấu hình Stage-1 (v1.0, 2 Heads) | Pass Rate (%) $\uparrow$ | R@5 (%) $\uparrow$ | NDCG@5 (%) $\uparrow$ | FactRec (%) $\uparrow$ | Leakage (%) $\downarrow$ | Ref-F1 (%) $\uparrow$ | p50 (ms) $\downarrow$ | p95 (ms) $\downarrow$ | RSS RAM (MB) $\downarrow$ | VRAM (MB) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0: Baseline (Hash + Regex, CPU)** | <u>91.67</u> | **100.00** | <u>99.27</u> | 92.39 | <u>10.00</u> | **100.00** | **22.9** | **33.0** | **319.5** | **0.0** |
| **R1: +Struct-HOPE Homegrown Encoder** | <u>91.67</u> | **100.00** | **99.32** | 93.06 | <u>10.00</u> | **100.00** | <u>38.4</u> | <u>59.3</u> | 609.3 | 101.9 |
| **R2: +Head-2 Structure Classifier** | <u>91.67</u> | **100.00** | **99.32** | **95.83** | <u>10.00</u> | **100.00** | 99.1 | 378.5 | 610.6 | 101.9 |
| **R3: +Head-3 v1.0 Rerank & Refusal (GPU)** | **97.22** | **100.00** | 98.09 | <u>93.61</u> | **0.00** | **100.00** | 115.5 | 472.8 | 612.2 | 101.9 |
| **R3-CPU: Full v1.0 Homegrown (CPU-only)** | **97.22** | **100.00** | 98.09 | <u>93.61</u> | **0.00** | **100.00** | 170.0 | 784.2 | 569.5 | **0.0** |

### Bảng 7 — Kiểm Định Thống Kê Bắt Cặp Giai Đoạn 1 (Chỉ Áp Dụng Cho v1.0 `R0 -> R3`, `.research/ablation/stats_holm.json`, $n = 36$)

| So sánh Stage-1 (v1.0) vs. R0 | $\Delta$ Pass Rate (pp) | 95% Bootstrap CI | Paired Perm. $p$ | Holm-Bonferroni $p$ | McNemar $\chi^2$ / $p$ ($b_{01}, b_{10}$) | Paired Cohen's $d$ | Kết luận trung thực ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **R1 vs. R0** | `0.00` | `[0.00, 0.00]` | `1.0000` | `1.0000` | `0.0000` / `1.0000` (`0, 0`) | `0.0000` | Bằng trần Pass Rate R0 (cải thiện nhẹ NDCG@5 & FactRec) |
| **R2 vs. R0** | `0.00` | `[0.00, 0.00]` | `1.0000` | `1.0000` | `0.0000` / `1.0000` (`0, 0`) | `0.0000` | Đạt đỉnh FactRec `95.83%` (+3.44 pp vs. R0) |
| **R3 (v1.0) vs. R0** | **`+5.56`** | `[-5.56, +16.67]` | `0.6373` | `1.0000` | `0.2500` / `0.6171` (`3, 1`) | `0.1667` | Trần nền `91.67%` ở $n=36$ giới hạn lực kiểm định nhị phân; tác động xác thực chính của H3 v1.0 là triệt tiêu 100% rò rỉ chéo tài liệu (`10.00% -> 0.00%`) |

### Bảng 8 — Phân Rã 6 Nhóm Câu Hỏi Trên `vi_rag_6bucket_gold` (Stage-1 v1.0 `R0–R3` vs. Homegrown AI v3.0)

| Nhóm câu hỏi (`bucket`, $n=6$/nhóm) | Stage-1 R0 (Hash+Regex) | Stage-1 R1 (+Struct-HOPE) | Stage-1 R2 (+Head 2) | Stage-1 R3 (v1.0, 2 Heads) | **Homegrown AI v3.0 (5 Heads)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exact_parent_heading` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** |
| `short_substring_query` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | 83.3% (5/6; lỗi `q09`) | **100.0% (6/6; đã sửa `q09`)** |
| `parenthetical_bilingual` | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) | 100.0% (6/6) | **100.0% (6/6)** |
| `bullet_and_single_fact` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** |
| `multidoc_disambiguation` | 66.7% (4/6) | 66.7% (4/6) | 66.7% (4/6) | 100.0% (6/6) | **100.0% (6/6)** |
| `hard_out_of_scope` | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | 100.0% (6/6) | **100.0% (6/6)** |
| **Tổng đạt / Số lỗi** | `91.67%` (3 lỗi leakage) | `91.67%` (3 lỗi leakage) | `91.67%` (3 lỗi leakage) | `97.22%` (1 lỗi `q09`) | **`100.00%` (36/36, 0 lỗi)** |

---

## 6. Kiểm Toán Tuân Thủ Zero-LLM & Tính Tái Lập

- **Kiểm toán AST tĩnh (`.research/ablation/audit_zero_llm.json`):** Quét `34` tệp Python $\to$ trạng thái **`PASS`**, `syntax_errors = []`, `zero_llm_audit.compliant = true`, **`findings_count = 0`**, `hardcoded_abs_paths_count = 0`.
- **Đối chiếu ký hiệu kiến trúc trong mã nguồn:**
  - `StructHOPE` (`src/struct_hope/models.py:518`)
  - `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py:88`, gồm `encode_token_hidden_states` ở dòng 287)
  - `UnifiedZeroLLMHeads` (`src/unified_encoder/model.py`, gồm `ContrastiveProjectionHead`, `StructureClassifierHead`, `SentenceRefusalHead`, `DocRouterHead` và `AnswerSpanHead`)
  - `UnifiedEncoderRuntime` (`src/unified_encoder/runtime.py`, gồm bộ đệm LRU `_passage_cache` và `prewarm_passages` ở dòng 217)
  - `_infer_doc_domain_and_versions` & `DocumentMemoryNode` (`webapp/cms_memory.py:164-230`)
  - `SectionRoutingAdapter` (`webapp/section_pipeline.py:513`) & `EvidenceVerifier` (`webapp/evidence_verifier.py:198`)
- **Kiểm toán không rò rỉ dữ liệu & tái lập trọng số (`.research/heads_train_log.json`):** Xác nhận **`overlap_count = 0`** (`zero_leakage_verified = true`) trên toàn bộ `9` nguồn benchmark (`3,975` truy vấn / `19,862` đoạn văn / `2,585` mã tài liệu); checkpoint `checkpoints/unified_zero_llm/heads.pt` (`format_version = 3`, `8.335 MB`, `2,179,376` tham số) vượt qua kiểm tra nạp lại khớp bit trên cả 5 đầu mạng (**`reload_verified = true`**).

---

## 7. Phân Tích Lỗi, Đánh Đổi & Hạn Chế Trung Thực (Honest Limitations & Trade-offs)

Dựa trực tiếp trên `results/rag_all_datasets_comparison.json`, `.research/heads_train_log.json` và mã nguồn tạo tập kiểm thử, nhóm ghi nhận trung thực năm hạn chế và đánh đổi cốt lõi của Homegrown AI v3.0:

1. **Trần lý thuyết `34/60 = 56.67%` trên `hotpotqa_val_benchmark` do cắt dữ liệu gốc (`21/60` mẫu):** Trong `scripts/build_struct_hope_corpus_60m.py:217`, mỗi tài liệu HotpotQA chỉ giữ tối đa 4 đoạn đầu (`titles[:4], sents_groups[:4]`), khiến `21/60` câu hỏi không còn chứa đáp án vàng trong văn bản đầu vào. Nhóm **giữ nguyên bất biến** bộ `val_qa_benchmark.json` này để bảo đảm đối chứng công bằng (*apples-to-apples*) với Baseline; dưới ràng buộc tuyệt đối Zero-Hallucination, v3.0 đạt **`31/60 = 51.67%`** (tương đương **`91.2%` trần oracle `34/60`**) với `0/60` nhiễm chéo tài liệu và chỉ `1` lỗi `false_refusal`.
2. **Đánh đổi độ trễ còn lại so với Baseline lexical (`78.53 ms -> 299.38 ms` p50 gộp):** Dù LRU Prewarm đã cắt giảm mạnh độ trễ so với v2.5 (`-26.6%` p50 và `-53.4%` p95 gộp; `-44.1%` p50 và `-56.4%` p95 trên HotpotQA 60-tài-liệu), việc chạy 5 đầu mạng thần kinh vẫn có chi phí cao hơn Baseline thuần Hash/BM25 (`78.53 ms` p50, `120.99 ms` p95) và cần thêm thời gian khởi tạo/prewarm ban đầu (`setup_ms = 38.6 s` cho 60 tài liệu HotpotQA trên GTX 1650 Ti).
3. **Đánh đổi nhẹ `token_f1` unigram (`0.1548 -> 0.1335`) để đổi lấy độ bao phủ sự kiện (`fact_recall +17.60 pp`):** Trên gộp 3 tập, `token_f1` giảm `-0.0213` (`0.1548 -> 0.1335`; trên `vi_rag_6bucket_gold` giảm `0.3399 -> 0.2730`) do v3.0 trích xuất đủ ngữ cảnh dẫn chứng hơn (`431.6` so với `263.6` token của Baseline; trên `vi_rag_6bucket_gold` `701.1` token, gọn hơn `-26.8%` so với v1.0 `957.6`) để nâng `required_fact_recall` từ `49.76%` lên **`67.36%`** (`+17.60 pp`) và `pass_rate` từ `56.14%` lên **`74.56%`** (`+18.42 pp`).
4. **Khoảng cách tiếng Anh vs. tiếng Việt ở Head 3/5 và hạn chế câu hỏi nhị phân Yes/No (`binary_accuracy = 0/6`):** Trên tập kiểm định v3.0, tiếng Việt đạt mức rất cao ở cả Head 3 Sent-Span (**`96.86% ± 0.89%`** Acc@1) và Head 5 AnswerSpan (**`73.72% ± 0.91%`** EM / **`85.99% ± 0.95%`** Token-F1), trong khi tiếng Anh mới đạt `61.51% ± 1.49%` Sent-Span Acc@1 và `24.09% ± 2.60%` EM / `36.98% ± 2.64%` F1 do từ vựng BPE 8K giới hạn và tính chất đa bước của HotpotQA. Ngoài ra, cơ chế trích xuất Zero-LLM (`exact_match = 0.00%`) bảo đảm 0 ảo giác nhưng không tự kết luận nhị phân *"Yes/No"* cho `6` câu hỏi so sánh Có/Không trên HotpotQA (`binary_accuracy = 0/6 = 0.0%`; khi chấm chặt theo `strict_binary_pass_rate`, điểm gộp là **`69.30%`** so với `52.63%` của Baseline và HotpotQA là **`41.67%`** so với `21.67%`). Hướng khắc phục khoa học là huấn luyện thêm **Head 6 Polarity / CrossDocNLI** trên dữ liệu độc lập ở giai đoạn tiếp theo thay vì viết luật cứng cho 6 câu kiểm thử.
5. **Kiểm định giả thuyết thống kê cho bộ 114 câu v3.0:** Khác với Stage-1 v1.0 đã có bảng `stats_holm.json` trên $n=36$, hiện chưa chạy kiểm định McNemar/Permutation bắt cặp riêng trên bộ 114 câu v3.0 (`suite_20261223_202236_558029`); báo cáo tuyệt đối không sao chép p-value của v1.0 sang v3.0 `[TODO: chạy paired bootstrap/McNemar trên 114 câu của suite_20261223_202236_558029]`.

---

## 8. Kiến Trúc Triển Khai Thực Tế (`run_chatbot.py`)

Ứng dụng web FastAPI/SSE kích hoạt đường chạy **Homegrown AI v3.0 (100% Homegrown Zero-LLM)** hoàn toàn ngoại tuyến mà không cần kết nối mạng hay kho mô hình bên thứ ba:

```text
[Tài liệu PDF / DOCX / MD]
        │
        ▼ (Ingest + Head 2 StructureClassifierHead + SA-CMS Domain/Version Tagging + LRU Prewarm batch=64)
[Kho chỉ mục cục bộ: BM25 + Keyword + Vector StructHopeHomegrownEncoder (384-d) -> Head 1 v3 Contrastive (768)]
        │
        ▼ Truy vấn người dùng
[Head 4 v3 DocRouterHead (K=20, Coarse-to-Fine SA-CMS Level-3)] ──► Lọc/xếp hạng ưu tiên tài liệu đích đa tệp
        │
        ▼
[SectionRoutingAdapter (Head 2 xác thực section_path) + 4-Channel Hybrid Retrieval + Margin Pruning + RRF (k=60)]
        │
        ▼
[5-Level EvidenceVerifier + Head 3 v3 SentenceRefusalHead (seed=42, T_rel=2.5100, T_ans=3.3444, tau_rel=0.57, tau_ref=0.505)]
        ├──► Đủ căn cứ (direct_answer > 0) ──► Chọn câu đích (H3 Sent-Span) + Trích xuất span nguyên văn (Head 5 AnswerSpanHead)
        │                                      + Tổng hợp trích xuất nguyên văn kèm trích dẫn nguồn
        └──► Thiếu căn cứ / Ngoài phạm vi  ──► Từ chối chuẩn xác (96.00% Pooled Refusal F1, 0% missed refusal, 0% OOS-Hard FAR)
```

- **Biến môi trường kiểm soát đường chạy (`run_chatbot.py`, `webapp/neural_encoder.py`, `src/unified_encoder/runtime.py`):**
  - `EMBED_BACKEND=struct_hope` (100% homegrown `StructHopeHomegrownEncoder`; hỗ trợ cả `EMBED_DEVICE=cuda` và `EMBED_DEVICE=cpu`)
  - `USE_HEAD1_CONTRASTIVE=1` (mặc định bật khi checkpoint có `contrastive_head`)
  - `USE_HEAD2_STRUCTURE=1`
  - `USE_HEAD3_RERANK_REFUSAL=1`
  - `USE_HEAD4_DOC_ROUTER=1` (mặc định bật khi checkpoint có `doc_router_head`)
  - `USE_HEAD5_SPAN=1` (mặc định bật khi checkpoint v3 có `answer_span_head`)

---

## 9. Hướng Phát Triển Tương Lai (Future Work / Roadmap `v3.5 -> v4.0`)

Trên nền tảng kiến trúc **Homegrown AI v3.0** (5 đầu mạng, `8.34 MB`, `0%` rò rỉ dữ liệu, `SA-CMS` gắn nhãn miền/phiên bản), nhóm xác định lộ trình nâng cấp hai giai đoạn **v3.5 $\to$ v4.0** theo hướng mở rộng quy mô doanh nghiệp mà vẫn giữ vững cam kết **100% tự chủ ngoại tuyến Zero-LLM**:

1. **Phân mảnh chỉ mục HNSW theo miền (`HNSW Domain-Sharded Indexing`, `1,000–10,000` tệp):** Tận dụng trực tiếp trường `domain_tag` và `version_tags` ở `SA-CMS` Level-3 để tổ chức đồ thị tìm kiếm lân cận HNSW phân mảnh theo miền chuyên ngành, giữ độ trễ tìm kiếm gần tuyến tính logarit $O(\log N)$ khi kho tài liệu vượt từ 60 lên hàng nghìn tệp.
2. **Head 6 — `CrossDocNLI` (Phát hiện mâu thuẫn & giải quyết xung đột phiên bản đa tài liệu):** Huấn luyện đầu mạng NLI 3 lớp (*Entailment / Contradiction / Neutral*) nhẹ trên không gian `Struct-HOPE` + Head 1 để tự động nhận diện xung đột số liệu/quy định giữa các tài liệu và ưu tiên phiên bản mới nhất qua `SA-CMS` Version-Delta.
3. **OCR tiếng Việt ngoại tuyến & Hỏi đáp ô bảng (*Offline Vietnamese OCR + Table-Aware Cell QA*):** Mở rộng tầng nạp liệu để xử lý tài liệu PDF quét (scan) và suy luận chính xác theo cấu trúc hàng–cột của bảng biểu tài chính, y tế và kỹ thuật.
4. **Các đầu mạng thích ứng miền cắm-là-chạy (*Plug-and-Play Domain Adapter Heads*):** Thiết kế bộ adapter gọn nhẹ (LoRA/bottleneck `< 1 MB`/miền) cho từng miền chuyên biệt (`legal`, `medical`, `finance`, `tech_ai`) gắn nóng lên cùng backbone `Struct-HOPE` đóng băng.
5. **Backbone `Struct-HOPE v2` ưu tiên tiếng Việt (BPE `24K/32K`):** Mở rộng bộ từ vựng BPE từ `8K` lên `24K/32K` nhằm giảm độ phân mảnh âm tiết tiếng Việt và thu hẹp khoảng cách tiếng Anh/Việt ở Head 3 Sentence-Span và Head 5 AnswerSpan.
6. **Học liên tục an toàn có hồi tưởng (*Safe Continual Learning with Experience Replay*):** Cho phép tinh chỉnh định kỳ các đầu mạng trên dữ liệu phản hồi nội bộ tại đơn vị triển khai kèm bộ đệm hồi tưởng và kiểm định tự động chống quên thảm khốc (*catastrophic forgetting*) trước khi phát hành trọng số mới.
7. **Kiểm định thống kê bắt cặp quy mô lớn (`UIT-ViQuAD 2.0` / `ViMQA`):** Mở rộng đánh giá ngoại tuyến sang các bộ benchmark đọc hiểu tiếng Việt quy mô lớn (như `UIT-ViQuAD 2.0`, `ViMQA`) kèm kiểm định thống kê bắt cặp Bootstrap CI, Permutation và McNemar với hiệu chỉnh Holm-Bonferroni cho toàn bộ 114 truy vấn hiện tại và các bộ dữ liệu mở rộng.

---

## 10. Tài Liệu Tham Khảo

[1] A. Behrouz, M. Razaviyayn, P. Zhong, and V. Mirrokni, "Nested Learning: The Illusion of Deep Learning Architectures," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2025, arXiv:2512.24695.

[2] A. Behrouz, P. Zhong, and V. Mirrokni, "Titans: Learning to Memorize at Test Time," *arXiv preprint arXiv:2501.00663*, 2025.

[3] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 Text Embeddings: A Technical Report," *arXiv preprint arXiv:2402.05672*, 2024. *(Trích dẫn đối chiếu trong nghiên cứu liên quan về bộ mã hóa đa ngôn ngữ pre-trained bên ngoài; không sử dụng trong đường chạy 100% tự chủ của hệ thống.)*

[4] G. V. Cormack, C. L. A. Clarke, and S. Buettcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," in *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*, pp. 758–759, 2009, doi:10.1145/1571941.1572114.

[5] S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333–389, 2009, doi:10.1561/1500000019.

[6] P. Sarthi, S. Abdullah, A. Tuli, S. Khanna, A. Goldie, and C. D. Manning, "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval," in *International Conference on Learning Representations (ICLR)*, 2024, arXiv:2401.18059.

[7] T. Chen, H. Wang, S. Chen, W. Yu, K. Ma, X. Zhao, H. Zhang, and D. Yu, "Dense X Retrieval: What Retrieval Granularity Should We Use?," in *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 15159–15177, 2024, arXiv:2312.06648.

[8] Z. Sourati, V. P. Prasanna Venkatesh, D. Deshpande, H. Rawlani, F. Ilievski, H.-Â. Sandlin, and A. Mermoud, "LAD-RAG: Layout-Aware Dynamic RAG for Comprehensive Document Understanding," *arXiv preprint*, 2025.

[9] J. Chen, H. Lin, X. Han, and L. Sun, "Benchmarking Large Language Models in Retrieval-Augmented Generation," in *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, vol. 38, no. 16, pp. 17754–17762, 2024, arXiv:2309.01431.

[10] H. Joren, J. Zhang, C.-S. Ferng, D.-C. Juan, A. Taly, and C. Rashtchian, "Sufficient Context: A New Lens on Retrieval Augmented Generation Systems," in *International Conference on Learning Representations (ICLR)*, 2025, arXiv:2411.06037.
