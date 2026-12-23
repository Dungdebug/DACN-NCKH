# Báo Cáo Tổng Kết NCKH / ĐACN: Kiến Trúc Zero-LLM Đa Nhiệm 100% Tự Chủ (**Homegrown AI v2.5**) Trên Nền `Struct-HOPE` & `SA-CMS` Cho Hỏi Đáp Tài Liệu Ngoại Tuyến

> **Phiên bản kiến trúc:** **Homegrown AI v2.5** (`format_version = 2` — 4 đầu mạng PyTorch tự huấn luyện + Head 3 v2.5 Sentence-Level Answer-Span + Head 4 Coarse-to-Fine DocRouter + `SA-CMS`) • Nhánh `main`.  
> **Cam kết chủ quyền mô hình:** **100% Homegrown AI (`homegrown_100pct = true`, `zero_llm = true`)** — **0 mô hình AI pre-trained bên ngoài (`external_pretrained_models = []`)**, loại bỏ hoàn toàn `transformers`, HuggingFace và API LLM khỏi đường chạy suy luận.  
> **Minh bạch nguồn gốc lý thuyết:** Khung **CMS** (*Continuum Memory System*) và **HOPE** bắt nguồn từ Behrouz et al. (Google Research / NeurIPS 2025, `arXiv:2512.24695v1`) [1] cùng nền tảng **Titans** [2]. Các mở rộng **`SA-CMS`** (*Structure-Aligned CMS*), **`Struct-HOPE`** (`~15.16M` tham số), bộ mã hóa **`StructHopeHomegrownEncoder`** và **Homegrown AI v2.5 (4 đầu mạng đa nhiệm)** do nhóm tự thiết kế, tự cài đặt và tự huấn luyện 100% trong kho mã nguồn.  
> **Môi trường thực nghiệm:** NVIDIA GeForce GTX 1650 Ti (`4 GB VRAM`) & chế độ CPU-only (`0.0 MB VRAM`) • Python `3.9.13` • Windows 10 (`AMD64`) • Huấn luyện đa hạt giống (`seeds = [42, 123, 2026]`).  
> **Nguồn số liệu xác thực:** Trích xuất trực tiếp 100% từ `.research/heads_train_log.json`, `results/rag_all_datasets_comparison.json` (`suite_20261223_190232_be2a0a`), `results/struct_hope_eval_tables.md` và hồ sơ kiểm định Giai đoạn 1 `.research/ablation/*`.

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Trong các hệ thống hỏi đáp tài liệu tiếng Việt và song ngữ Anh–Việt (PDF, DOCX, Markdown) triển khai tại môi trường cách ly mạng (*air-gapped*), yêu cầu thực tiễn không chỉ dừng ở việc cấm gọi API đám mây hoặc chạy LLM sinh văn bản do nguy cơ ảo giác [9, 10] và giới hạn phần cứng 4 GB VRAM, mà còn đòi hỏi **tự chủ hoàn toàn chuỗi cung ứng mô hình (100% homegrown)** — không phụ thuộc trọng số pre-trained bên thứ ba hay thư viện tải mô hình ngoài.

Báo cáo này tổng kết lộ trình phát triển từ **Giai đoạn 1 (v1.0, 2 đầu mạng)** đến phiên bản hoàn thiện **Homegrown AI v2.5 (4 đầu mạng + chấm điểm câu chứa đáp án + định tuyến tài liệu thô-đến-tinh)** trên nền **`Struct-HOPE`** và **`SA-CMS`**:

- **Backbone tự huấn luyện từ đầu (`Struct-HOPE`, `~15.16M` tham số):** Trên cùng ngân sách tiền huấn luyện `100M` token (`results/struct_hope_eval_tables.md`), `Struct-HOPE` giảm Val PPL từ `27.946` (`baseline_hope`) xuống **`27.672`**; ở giai đoạn SFT, `struct_hope_sft` đạt Val PPL **`39.352`** (so với `39.864`), QA EM **`8.0%`** (so với `6.0%`) và QA F1 **`13.86%`** (so với `11.64%`). Đóng băng làm bộ trích xuất đặc trưng trong `StructHopeHomegrownEncoder` (`eta_scale=0.0`, `max_length=256`, khử `ln_f.bias`, hợp nhất $\alpha=0.35$ với `embed_text_local(384-d)`), bộ mã hóa riêng lẻ chỉ tốn **`74.78 MB` VRAM** (`18.39 ms/truy vấn`).
- **4 đầu mạng đa nhiệm Homegrown AI v2.5 (`UnifiedZeroLLMHeads`, `1,094,029` tham số, `4.191 MB`):** Huấn luyện đa hạt giống (`42, 123, 2026`) trong `719.76 s` trên GTX 1650 Ti với đỉnh VRAM **`339.3 MB`** và kiểm toán **0 rò rỉ dữ liệu (`overlap_count = 0`)** trên **`3,593` truy vấn duy nhất / `19,715` đoạn văn / `2,590` mã tài liệu** (`2,194` train / `396` val):
  - **Head 1 (`ContrastiveProjectionHead`, `394,881` tham số):** Chiếu đối sánh đối xứng phần dư (InfoNCE + hard-negative margin + anchor giữ tọa độ), đạt 3-seed VI Val MRR@5 **`95.69% ± 0.89%`** (biên cosine `0.3735 ± 0.0004`) và EN Val MRR@5 **`65.05% ± 0.40%`** (biên cosine `0.2013 ± 0.0000`).
  - **Head 2 (`StructureClassifierHead`, `51,846` tham số):** Phân loại 6 cấu trúc dòng tài liệu đạt 3-seed Val Macro-F1 **`79.75% ± 0.46%`** (checkpoint triển khai `seed=42`: **`80.08%`**).
  - **Head 3 v2.5 (`SentenceRefusalHead`, `411,588` tham số):** Bổ sung **mất mát xếp hạng biên cặp mức câu (*Sentence-Level Answer-Span Ranking*, margin `0.35`)** và hiệu chuẩn nhiệt độ kép `[T_rel, T_ans]`, đạt 3-seed Val Relevance-F1 **`92.42% ± 0.24%`**, Refusal-F1 **`93.70% ± 0.39%`** (riêng tiếng Việt `seed=42`: **`98.48%`**, OOS-Hard FAR **`0.00%`**) và **Sentence-Span Acc@1 tiếng Việt `96.23% ± 0.00%`** (MRR **`97.90% ± 0.15%`**), tiếng Anh **`62.75% ± 1.44%`** (MRR **`79.37% ± 0.86%`**).
  - **Head 4 (`DocRouterHead`, `235,714` tham số):** Định tuyến tài liệu thô-đến-tinh ở tầng SA-CMS Level-3, đạt 3-seed Val Overall Top-1 Acc **`90.92% ± 0.59%`** (MRR **`94.49% ± 0.47%`**; `seed=42`: Top-1 **`91.68%`**, Top-3 Recall **`98.13%`**, riêng EN Top-3 Recall **`100.00%`**).
- **Kết quả thực nghiệm đầu-cuối đa tập dữ liệu (`results/rag_all_datasets_comparison.json`, `suite_20261223_190232_be2a0a`, 3 bộ dữ liệu — 114 câu hỏi / 69 tài liệu / 285 chunk):**
  - **Gộp cả 3 bộ dữ liệu (114q / 69 docs):** So với Bản gốc Legacy (`pass_rate=56.14%`, `recall@5=88.24%`, `fact_recall=49.76%`, `refusal_f1=62.86%`, `50` lỗi), **Homegrown AI v2.5** nâng `pass_rate` lên **`74.56%` (+18.42 pp)**, `recall@5` lên **`99.02%` (101/102, +10.78 pp)**, `fact_recall` lên **`67.36%` (+17.60 pp)**, `refusal_f1` lên **`96.00%` (+33.14 pp; P=92.31%, R=100.00%, 0 lỗi bỏ sót từ chối)**, giữ **`0.00%` rò rỉ chéo tài liệu (0/102)** và giảm **`42.0%`** tổng số lỗi (`50 -> 29`).
  - **VI-RAG 6-Bucket Gold (36q / 5 docs):** Đạt tuyệt đối **`100.00%` (36/36, 0 lỗi)** so với Bản gốc `80.56%` (+19.44 pp) và vượt qua lỗi cuối cùng `q09` của v1.0 (`97.22%`, 35/36), đồng thời giảm `-27.6%` độ dài câu trả lời trung bình so với v1.0 (`957.6 -> 693.7` token) nhờ chấm điểm câu mức Answer-Span.
  - **VN SA-CMS Structured QA (18q / 4 docs):** Duy trì tuyệt đối **`100.00%`** ở cả Pass Rate, Recall@5, Fact Recall, Refusal F1 và `0.00%` rò rỉ.
  - **HotpotQA Multi-File EN (60q / 60 docs):** Tăng mạnh `pass_rate` từ `28.33%` lên **`51.67%` (31/60, +23.34 pp — đạt `91.2%` trần lý thuyết Zero-Hallucination `34/60 = 56.67%`)**, `recall@5` từ `80.00%` lên **`98.33%` (59/60, +18.33 pp)**, `fact_recall` từ `24.07%` lên **`46.30%` (+22.23 pp)**, giảm lỗi từ chối nhầm (`false_refusal`) từ `12` xuống **`1`** và giữ **`0.00%` nhiễm chéo tài liệu (0/60)**.

---

## 2. Ma Trận Minh Bạch Nguồn Gốc & Kiểm Chứng Backbone `Struct-HOPE`

### 2.1. Phân Tách Nguồn Gốc Học Thuật (Strict Provenance Matrix)

Hệ thống tuân thủ nguyên tắc minh bạch tuyệt đối giữa nền tảng lý thuyết tham khảo, mô hình nhóm tự cài đặt & huấn luyện từ đầu, và thuật toán tất định (`external_pretrained_models = []`).

| Tầng | Thành phần | Nguồn gốc & Phân tách đóng góp | Quy mô tham số / Tài nguyên | Trạng thái v2.5 | Tệp mã nguồn / Artifact chính |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **(0) Nền tảng lý thuyết gốc (Trích dẫn)** | **CMS** (*Continuum Memory System*) & **HOPE** | Behrouz et al., Google Research / NeurIPS 2025 (`arXiv:2512.24695v1`) [1]; nền tảng test-time memory từ Titans [2] | — (Nền tảng lý thuyết, không dùng trọng số ngoài) | Cơ sở thiết kế & đối chứng `baseline_hope` | `nested_learning/cms/`, `nested_learning/hope/` |
| **(a) Mô hình tự thiết kế & huấn luyện từ đầu (Backbone)** | **`Struct-HOPE`** (ST-CMS + Structure-Gated Dual-Scale DGD + Asymmetric Lite-HOPE) & **`SA-CMS`** | **Đề xuất mở rộng của nhóm**, tự cài đặt & huấn luyện từ đầu (`100M` pretrain + SFT) trên bộ BPE 8K tự huấn luyện | `~15.16M` tham số (`6` tầng, $d_{\text{model}}=384$, $d_{\text{mem}}=128$, `vocab=8192`) | **Đóng băng làm backbone trích xuất đặc trưng (`eta_scale=0.0`)** | `src/struct_hope/models.py` (`StructHOPE`: dòng 518), `checkpoints/struct_hope_sft/best.pt`, `data/struct_hope_bin/bpe_8k_struct.json` |
| **(b) Bộ mã hóa hợp nhất 100% nội bộ** | **`StructHopeHomegrownEncoder`** (`Struct-HOPE` + `embed_text_local`) | **Nhóm tự viết 100%**, không `transformers`, không HuggingFace, không tải ngoài | Vector `384`-d (`max_length=256`, $\alpha=0.35$) • Encoder peak VRAM **`74.78 MB`** (`18.39 ms/query`) | **Bộ mã hóa mặc định (`EMBED_BACKEND=struct_hope`)** | `webapp/neural_encoder.py` (`StructHopeHomegrownEncoder`: dòng 88) |
| **(c) 4 đầu mạng đa nhiệm tự huấn luyện 3-seed (v2.5)** | **H1** `ContrastiveProjectionHead` (`394,881`) + **H2** `StructureClassifierHead` (`51,846`) + **H3 v2.5** `SentenceRefusalHead` (`411,588`) + **H4** `DocRouterHead` (`235,714`) | **Nhóm tự thiết kế kiến trúc**, tự xây tập dữ liệu tách tài liệu 0-rò-rỉ và huấn luyện 3 seed trên GTX 1650 Ti | **`1,094,029`** tham số • **`4.191 MB`** (`seed=42`, `format_version=2`) • Peak VRAM train **`339.3 MB`** | **Huấn luyện 3-seed & kiểm chứng nạp lại (`reload_verified=true`)** | `src/unified_encoder/model.py` (`UnifiedZeroLLMHeads`: dòng 416), `src/unified_encoder/train_heads.py`, `checkpoints/unified_zero_llm/heads.pt` |
| **(d) Thuật toán tất định / Heuristic** | **4-Channel Hybrid Retrieval (Keyword + Okapi BM25 + Pruned Vector + Metadata) + RRF + 5-Level Evidence Verifier + Extractive Synthesizer** | Okapi BM25 [5] ($k_1=1.5, b=0.75$), Weighted RRF [4] ($k_{\text{rrf}}=60$), lọc biên tương đối, xác minh 5 mức & tổng hợp trích xuất nguyên văn | `0` tham số học máy (100% tất định, 0 LLM) | **Tích hợp đầy đủ cả 4 Head + `SA-CMS`** | `webapp/hybrid_retrieval/vector_retriever.py`, `webapp/section_pipeline.py`, `webapp/evidence_verifier.py`, `webapp/synthesizer.py` |

### 2.2. Đánh Giá Định Lượng Mô Hình Nền `Struct-HOPE` (`results/struct_hope_eval_tables.md`)

Trước khi tái sử dụng `Struct-HOPE` làm backbone cho hệ thống Zero-LLM RAG, nhóm đã huấn luyện từ đầu và đối chứng trực tiếp `Struct-HOPE` với `baseline_hope` (cài đặt chuẩn HOPE [1] cùng số tham số `~15.16M`) trên tiền huấn luyện `100M` token, tinh chỉnh SFT và ablation công bằng `20M` token.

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

## 3. Cơ Sở Phương Pháp & Công Thức Toán Học (Homegrown AI v2.5)

### 3.1. Bộ Mã Hóa 100% Tự Chủ `StructHopeHomegrownEncoder` & Lọc Biên Tương Đối
Mô hình nền `StructHOPE` (`src/struct_hope/models.py`) mở rộng khung *Nested Learning* [1] bằng ba cơ chế: (i) **ST-CMS** cập nhật bộ nhớ trung hạn $\mathbf{s}_{\text{mid}} \leftarrow 0.70\,\mathbf{s}_{\text{mid}} + 0.30\,\overline{\mathbf{h}}_{\text{mid}}$ tại `[H2]`/`[TABLE]` (hoặc chu kỳ `4`) và bộ nhớ dài hạn $\mathbf{s}_{\text{low}} \leftarrow 0.85\,\mathbf{s}_{\text{low}} + 0.15\,\overline{\mathbf{h}}_{\text{low}}$ tại `[H1]`/`[DOC]` (hoặc chu kỳ `16`); (ii) **Structure-Gated Dual-Scale DGD** với cặp ma trận FP32 $(\mathbf{M}_{\text{fast}}, \mathbf{M}_{\text{slow}}) \in \mathbb{R}^{128\times 128}$, làm mới mềm $\alpha_{\text{fast}} \leftarrow \alpha_{\text{fast}}(1 - 0.65\,b_t)$ tại ranh giới tài liệu và điều biến ghi chậm theo điểm ngạc nhiên cục bộ $\text{LSS}$; và (iii) **Asymmetric Lite-HOPE** đóng băng chiếu trực giao $\mathbf{W}_q$.

Khi dùng làm bộ mã hóa cho RAG trong `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py`), văn bản được tách từ bằng bộ BPE tự huấn luyện `bpe_8k_struct.json` (`max_length = 256` đồng nhất tuyệt đối giữa huấn luyện và suy luận) và đi qua 6 khối `HopeBlock` ở chế độ chỉ đọc (`eta_scale = 0.0`, bất biến theo kích thước batch và đệm phải). Hệ thống khử thiên lệch dị hướng bằng cách trừ $\boldsymbol{\beta}_{\text{ln}} = \texttt{ln\_f.bias}$, gộp trung bình có mặt nạ ở `FP32`, chuẩn hóa $\ell_2$ và hợp nhất với vector băm dấu tiếng Việt + bigram tất định `embed_text_local`:

$$\tilde{\mathbf{h}}_t = \mathbf{h}_t - \boldsymbol{\beta}_{\text{ln}}, \qquad \mathbf{e}_{\text{hope}} = \operatorname{L2Norm}\!\left(\frac{\sum_{t=1}^{T} m_t \tilde{\mathbf{h}}_t}{\max\left(\sum_{t=1}^{T} m_t, 10^{-9}\right)}\right) \in \mathbb{R}^{384}$$

$$\mathbf{e}_{\text{raw}} = \operatorname{L2Norm}\!\left(0.35\,\mathbf{e}_{\text{hope}} + 0.65\,\mathbf{e}_{\text{hash}}\right) \in \mathbb{R}^{384}$$

Sau giảm trọng số boilerplate (`0.35x`), các kết quả truy xuất vector được lọc biên tương đối trong `VectorRetriever` (`webapp/hybrid_retrieval/vector_retriever.py`):

$$\mathcal{H}_{\text{vec}} = \begin{cases} \emptyset, & \text{nếu } s_{(1)} < 0.22, \\ \{ i \mid s_i \ge \max(0.22,\; s_{(1)} - 0.16) \}, & \text{ngược lại.} \end{cases}$$

Bốn kênh truy xuất — Keyword (`w=0.28`), Okapi BM25 [5] (`k1=1.5, b=0.75, w=0.34`), Vector tự chủ sau Head 1 + lọc biên (`w=0.20`) và Metadata (`w=0.18`) — được hợp nhất qua Weighted RRF [4] ($k_{\text{rrf}}=60$) kèm hệ số đồng thuận đa kênh (`1.10x` cho 2 kênh, `1.20x` cho $\ge 3$ kênh).

### 3.2. Head 1 (`ContrastiveProjectionHead`, `394,881` tham số)
Để tách biệt rõ hơn không gian truy hồi câu hỏi–đoạn văn song ngữ mà không làm mất thông tin thực thể hiếm trong vector băm $\mathbf{e}_{\text{raw}}$, Head 1 (`src/unified_encoder/model.py`) áp dụng phép chiếu phần dư chuẩn hóa $\ell_2$ với hệ số $\gamma = \operatorname{clamp}(\texttt{res\_scale}, 0, 2)$ (`res_scale = 0.24`):

$$\mathbf{z}(\mathbf{x}) = \operatorname{L2Norm}\!\left(\mathbf{x} + \gamma\,\mathbf{W}_2^{(1)}\operatorname{Drop}_{0.10}\!\left(\operatorname{GELU}\!\left(\mathbf{W}_1^{(1)}\operatorname{LN}(\mathbf{x}) + \mathbf{b}_1^{(1)}\right)\right) + \gamma\,\mathbf{b}_2^{(1)}\right) \in \mathbb{R}^{384}$$

với $\mathbf{W}_1^{(1)} \in \mathbb{R}^{512\times 384}$, $\mathbf{W}_2^{(1)} \in \mathbb{R}^{384\times 512}$. Head 1 được huấn luyện với hàm mất mát tổng hợp (`src/unified_encoder/train_heads.py`) kết hợp InfoNCE đối xứng ($\tau = 0.07$, che mặt nạ âm tính giả cùng `doc_id`), mất mát biên âm khó (`margin = 0.25` trên cả âm khó cùng tài liệu lẫn khác tài liệu) và neo bảo toàn danh tính (`anchor_weight = 2.0`):

$$\mathcal{L}_{\text{H1}} = \mathcal{L}_{\text{InfoNCE}}^{\text{sym}}(\tau=0.07) + \mathcal{L}_{\text{margin}}(m=0.25) + 2.0\,\mathcal{L}_{\text{anchor}}$$

Trong không gian Head 1, nền nhiễu cosine OOS giảm sâu xuống còn trung bình **`0.2600`** (`p90 = 0.3011`) trên train và **`0.2134`** (`p90 = 0.2631`) trên val (`seed=42`).

### 3.3. Head 2 (`StructureClassifierHead`, `51,846` tham số)
Thay vì dùng LLM sinh cây tóm tắt như RAPTOR [6] hay trích xuất mệnh đề như Dense X [7], Head 2 kế thừa hướng định tuyến theo bố cục của LAD-RAG [8] trên vector đóng băng $\mathbf{e}_{\text{raw}}$ ghép nối 12 đặc trưng bố cục tất định $\mathbf{f}_{\text{layout},i} \in \mathbb{R}^{12}$:

$$\mathbf{z}_i = [\mathbf{e}_{\text{raw},i} \,\|\, \mathbf{f}_{\text{layout},i}] \in \mathbb{R}^{396} \xrightarrow{\text{396}\to\text{128}\to\text{6}} \hat{\mathbf{y}}_i^{\text{struct}} \in \mathbb{R}^{6}$$

phân loại 6 lớp (`CHAPTER`, `SECTION`, `SUBSECTION`, `BULLET_ITEM`, `BODY`, `TOC_FOOTNOTE`), huấn luyện bằng cross-entropy có trọng số nghịch đảo làm mượt ($w_c \propto (N/(6 n_c))^{0.75}$, `label_smoothing=0.03`) và tích hợp bộ nhớ đệm tiêu đề cha trong `SectionRoutingAdapter`.

### 3.4. Head 3 v2.5 (`SentenceRefusalHead`, `411,588` tham số — Cổng Từ Chối & Xếp Hạng Câu Chứa Đáp Án)
Trên cặp vector truy vấn–ứng viên đã qua Head 1 $(\mathbf{u}, \mathbf{v}) \in \mathbb{R}^{384}\times\mathbb{R}^{384}$ và 4 đặc trưng từ vựng tiếng Việt $\mathbf{f}_{\text{lex}} \in [0,1]^4$, Head 3 v2.5 tính tương tác 1,540 chiều:

$$\mathbf{x} = [\mathbf{u},\; \mathbf{v},\; |\mathbf{u}-\mathbf{v}|,\; \mathbf{u}\odot\mathbf{v},\; \mathbf{f}_{\text{lex}}] \in \mathbb{R}^{1540} \xrightarrow{\text{1540}\to\text{256}\to\text{64}\to\text{2}} [z_{\text{rel}}, z_{\text{ans}}]^{\top}$$

Điểm đột phá của **v2.5** nằm ở hàm mục tiêu đa tầng (`src/unified_encoder/train_heads.py`): ngoài BCE có trọng số dương ($\mathcal{L}_{\text{rel}} + 1.25\,\mathcal{L}_{\text{ans}}$) và xếp hạng biên cặp mức đoạn văn (`margin = 0.25`, `5,834` cặp), Head 3 v2.5 bổ sung **xếp hạng biên cặp mức câu (*Sentence-Level Answer-Span Margin Loss*, `margin = 0.35`, `3,760` cặp)** tác động trực tiếp lên nhánh `ans` giữa câu chứa đáp án (`*_sent_pos_ans`) và các câu nhiễu cùng đoạn văn (`*_sent_neg_same_para`):

$$\mathcal{L}_{\text{H3}} = \mathcal{L}_{\text{BCE}}^{\text{rel}} + 1.25\,\mathcal{L}_{\text{BCE}}^{\text{ans}} + \mathcal{L}_{\text{rank}}^{\text{chunk}}(m=0.25) + 1.25\,\mathcal{L}_{\text{sent}}^{\text{prob}}(m=0.35) + 0.35\,\mathcal{L}_{\text{sent}}^{\text{logit}}(m=0.35)$$

Sau khi hội tụ, hai nhiệt độ riêng biệt $[T_{\text{rel}}, T_{\text{ans}}]$ được hiệu chuẩn hậu kiểm bằng LBFGS trên tập kiểm định (`seed=42`: $T_{\text{rel}} = 2.7268$, $T_{\text{ans}} = 3.5811$; giảm Val NLL từ `0.5028` xuống `0.2787`):

$$p_{\text{rel}} = \sigma\!\left(\frac{z_{\text{rel}}}{T_{\text{rel}}}\right), \qquad p_{\text{ans}} = \sigma\!\left(\frac{z_{\text{ans}}}{T_{\text{ans}}}\right)$$

Nhờ vậy, trong `EvidenceVerifier` và `StructuredExtractiveSynthesizer`, Head 3 v2.5 đồng thời thực hiện (i) cổng từ chối chọn lọc [9, 10] 0% bỏ sót, (ii) cắt tỉa chéo tài liệu giữ `0.00%` nhiễm chéo, và (iii) chọn lọc câu đích chứa đáp án giúp nén độ dài đầu ra gọn gàng hơn (`-27.6%` trên `vi_rag_6bucket_gold` so với v1.0).

### 3.5. Head 4 (`DocRouterHead`, `235,714` tham số — Định Tuyến Tài Liệu Thô-Đến-Tinh SA-CMS Level-3)
Khi kho tài liệu mở rộng lên hàng chục tệp (như 60 tài liệu HotpotQA), truy hồi phẳng dễ nhiễu giữa các tệp cùng chủ đề. Head 4 (`DocRouterHead`) thực hiện định tuyến tầng tài liệu (*coarse-to-fine*) bằng cách kết hợp vector truy vấn $\mathbf{u}$, vector đoạn tốt nhất $\mathbf{d}_{\max}$ và vector tóm tắt trung bình SA-CMS Level-3 $\mathbf{d}_{\text{mean}}$ cùng 6 đặc trưng tài liệu $\mathbf{f}_{\text{doc}} \in \mathbb{R}^{6}$ (`max_chunk_kw_cov`, `union_top2_kw_cov`, `max_bigram_cov`, `heading_exact_hit`, `bm25_norm`, `bm25_margin_vs_top1`):

$$\mathbf{x}_{\text{doc}} = [\mathbf{u}\odot\mathbf{d}_{\max},\; |\mathbf{u}-\mathbf{d}_{\max}|,\; \mathbf{u}\odot\mathbf{d}_{\text{mean}},\; \mathbf{u}^{\top}\mathbf{d}_{\max},\; \mathbf{u}^{\top}\mathbf{d}_{\text{mean}},\; \mathbf{f}_{\text{doc}}] \in \mathbb{R}^{1160} \xrightarrow{\text{1160}\to\text{192}\to\text{64}\to\text{1}} z_{\text{doc}}$$

Head 4 được huấn luyện theo từng *episode* đa tài liệu bằng $\mathcal{L}_{\text{H4}} = \mathcal{L}_{\text{CE}}^{\text{listwise}} + 0.5\,\mathcal{L}_{\text{BCE}}^{\text{doc}}$ (kèm 15% dropout tín hiệu BM25 để buộc mạng kết hợp ngữ nghĩa) và hiệu chuẩn nhiệt độ $T_{\text{doc}}$ (`seed=42`: $T_{\text{doc}} = 3.0175$, Val NLL `0.1496 -> 0.0823`).

---

## 4. Kiểm Toán Không Rò Rỉ & Tổng Kết Huấn Luyện 3-Seed v2.5 (`.research/heads_train_log.json`)

### 4.1. Kiểm Toán Chống Rò Rỉ Dữ Liệu Toàn Diện (`overlap_count = 0`)
Bộ sinh dữ liệu (`src/unified_encoder/dataset_builder.py`) quét toàn bộ **`9` nguồn benchmark và kho tài liệu kiểm thử** (`194` câu hỏi benchmark, `554` tiêu đề, `132` mã tài liệu, `585` tiền tố đoạn văn — gồm `vi_rag_6bucket_gold.jsonl`, 5 tệp corpus benchmark, `vn_sacms_eval_benchmark.json`, `val_qa_benchmark.json` và `vi_qa_dashboard_val_sample.jsonl`). Khi lọc dữ liệu SFT (`6,900` dòng quét), hệ thống tự động loại `11` dòng trùng tiêu đề, `2,109` dòng QA bị cắt cụt không chứa đáp án và `47` dòng có nguy cơ rò rỉ H2 chéo phân tập, giữ lại `2,022` tài liệu QA và `526` tài liệu từ chối.

Toàn bộ tập huấn luyện/kiểm định chia tách tuyệt đối theo `doc_id` thành **`2,194` tài liệu Train** và **`396` tài liệu Val** (`26,645` văn bản duy nhất được mã hóa một lần). Kiểm toán cuối xác nhận **`zero_leakage_verified = true`** trên **`3,593` truy vấn duy nhất**, **`19,715` đoạn văn duy nhất** và **`2,590` mã tài liệu**: `question_overlaps = 0`, `doc_id_overlaps = 0`, `title_overlaps = 0`, `passage_prefix_overlaps = 0` (**`overlap_count = 0`**).

### Bảng 2 — Tổng Hợp Huấn Luyện Đa Hạt Giống Homegrown AI v2.5 (`seeds = [42, 123, 2026]`) & Checkpoint Triển Khai (`seed = 42`)

| Thành phần / Chỉ số kiểm định | Tập dữ liệu (Train / Val) | Kết quả 3-Seed (Mean $\pm$ Std) | Checkpoint Triển Khai (`seed = 42`) |
| :--- | :---: | :---: | :---: |
| **Phần cứng / VRAM / Thời gian tổng** | `2,194` / `396` docs (`26,645` texts) | GTX 1650 Ti • **`339.3 MB`** Peak VRAM • **`719.76 s`** (`297.41 s` cache + `36.98 s` H1 + `9.19 s` H2 + `231.74 s` H3 + `112.09 s` H4) | `checkpoints/unified_zero_llm/heads.pt` (**`4.191 MB`**, **`1,094,029`** params, `reload_verified=true`) |
| **Head 1 — VI Val MRR@5 / Margin** | `4,201` (`6,689` bal.) / `813` pairs | **`95.69% ± 0.89%`** / **`0.3735 ± 0.0004`** | `94.45%` (vs raw `92.78%`) / `0.3735` (vs raw `0.3012`) |
| **Head 1 — EN Val MRR@5 / Margin** | (như trên) | **`65.05% ± 0.40%`** / **`0.2013 ± 0.0000`** | `64.59%` / `0.2013` (vs raw `0.1755`; wrong-doc cos `0.1035 -> 0.0613`) |
| **Head 2 — Val Macro-F1 / Acc / W-F1** | `1,565` / `415` dòng (6 lớp) | **`79.75% ± 0.46%`** / `76.39% ± 0.52%` / `76.22% ± 0.50%` | **`80.08%`** / `76.63%` / `76.43%` (Best epoch `26/38`) |
| **Head 3 v2.5 — Chunk Rel-F1 / Ref-F1** | `13,365` (`22,598` bal.) / `2,349` base (`1,660` chunk val) | **`92.42% ± 0.24%`** / **`93.70% ± 0.39%`** | `92.58%` / **`94.00%`** (VI Ref-F1 **`98.48%`**, EN `91.26%`) |
| **Head 3 v2.5 — An toàn (FAR / FRR / OOS-Hard FAR)** | (như trên) | `5.55% ± 1.18%` / `7.46% ± 1.31%` / **`0.25% ± 0.35%`** | `3.90%` / `8.73%` / **`0.00%`** ($\tau_{\text{rel}}=0.48$, $\tau_{\text{ref}}=0.55$) |
| **Head 3 v2.5 — Sentence-Span Overall (Acc@1 / MRR)** | `3,760` rank pairs / `283` val queries | **`69.02% ± 1.17%`** / **`82.84% ± 0.68%`** | `69.26%` / `82.92%` (margin `0.2764`) |
| **Head 3 v2.5 — Sentence-Span VI / EN (Acc@1 / MRR)** | `53` VI / `230` EN val queries | **VI: `96.23% ± 0.00%` / `97.90% ± 0.15%`** • EN: `62.75% ± 1.44%` / `79.37% ± 0.86%` | **VI: `96.23%` / `97.80%`** • EN: `63.04%` / `79.49%` |
| **Head 3 v2.5 — Hiệu chuẩn kép $[T_{\text{rel}}, T_{\text{ans}}]$** | Val NLL hiệu chuẩn | `2.8456 ± 0.1833` / `3.7014 ± 0.2002` | **`[2.7268, 3.5811]`** (Val NLL `0.5028 -> 0.2787`) |
| **Head 4 — DocRouter Overall (Top-1 / MRR / Top-3)** | `2,298` (`3,538` bal.) / `481` episodes | **`90.92% ± 0.59%`** / **`94.49% ± 0.47%`** / — | **`91.68%`** / **`95.08%`** / **`98.13%`** ($T_{\text{doc}}=3.0175$, NLL `0.1496 -> 0.0823`) |
| **Head 4 — DocRouter VI / EN (Top-1 / Top-3 / MRR)** | `172` VI / `309` EN val episodes | VI: `87.40%` / `93.41%` / `91.09%` • **EN: `92.88%` / `100.00%` / `96.39%`** | VI: `89.53%` / `94.77%` / `92.74%` • **EN: `92.88%` / `100.00%` / `96.39%`** |

### Bảng 3 — Phân Rã F1 Từng Lớp Của Head 2 v2.5 (`seed = 42`, Val `n = 415`)

| Lớp cấu trúc | Precision | Recall | F1-Score | Support ($n$) |
| :--- | :---: | :---: | :---: | :---: |
| `SUBSECTION` | 0.9600 | 1.0000 | **0.9796** | 24 |
| `CHAPTER` | 0.8269 | 0.8958 | **0.8600** | 48 |
| `TOC_FOOTNOTE` | 0.8000 | 0.8824 | **0.8392** | 68 |
| `BULLET_ITEM` | 0.7826 | 0.6585 | **0.7152** | 82 |
| `BODY` | 0.7266 | 0.6992 | **0.7126** | 133 |
| `SECTION` | 0.6667 | 0.7333 | **0.6984** | 60 |

---

## 5. Kết Quả Thực Nghiệm Đầu-Cuối Đa Tập Dữ Liệu (v2.5) & Đối Chiếu Giai Đoạn 1 (v1.0)

### 5.1. Đánh Giá Chính Homegrown AI v2.5 Trên 3 Bộ Dữ Liệu (`results/rag_all_datasets_comparison.json`)

Bộ kiểm định tự động `suite_20261223_190232_be2a0a` (`seed = 42`, `top_k = 5`, tổng thời gian chạy `67.5 s`) đối chiếu trực tiếp **Bản gốc (Baseline Legacy SA-CMS + Hash 384-d, CPU, tắt Hybrid RRF / Section Routing / OOS Guard / 4 Heads)** với **Homegrown AI v2.5 (4-Channel Hybrid RRF + `StructHopeHomegrownEncoder` + 4 Trained Heads + `SA-CMS`, CUDA)** trên **3 bộ dữ liệu độc lập** (tổng **114 truy vấn / 69 tài liệu / 285 chunk**).

### Bảng 4 — So Sánh Đầu-Cuối Bản Gốc (Baseline Legacy) vs. Homegrown AI v2.5 Trên 3 Tập Dữ Liệu (`suite_20261223_190232_be2a0a`)

| Tập dữ liệu (Quy mô) | Hệ thống | Pass Rate (%) $\uparrow$ | R@5 (%) $\uparrow$ | MRR (%) $\uparrow$ | FactRec (%) $\uparrow$ | Ref-F1 (%) $\uparrow$ | Leak (%) $\downarrow$ | False Ref. $\downarrow$ | Lỗi $\downarrow$ | Avg Tok $\downarrow$ | p50 (ms) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VI-RAG 6-Bucket Gold** | Baseline Legacy | 80.56 (29/36) | **100.00** | **100.00** | 75.89 | 90.91 | **0.00** | **0** | 7 | **455.0** | **84.05** |
| *(36q / 5 docs / 33 chunks)* | **Homegrown AI v2.5** | **100.00** (36/36) | **100.00** | **100.00** | **92.22** | **100.00** | **0.00** | **0** | **0** | 693.7 | 244.44 |
| **VN SA-CMS Structured QA** | Baseline Legacy | **100.00** (18/18) | **100.00** | **100.00** | **100.00** | **100.00** | **0.00** | **0** | **0** | **153.1** | **56.20** |
| *(18q / 4 docs / 12 chunks)* | **Homegrown AI v2.5** | **100.00** (18/18) | **100.00** | **100.00** | **100.00** | **100.00** | **0.00** | **0** | **0** | 156.7 | 128.35 |
| **HotpotQA Multi-File (EN)** | Baseline Legacy | 28.33 (17/60) | 80.00 | 80.00 | 24.07 | N/A | **0.00** | 12 | 43 | **182.0** | **87.94** |
| *(60q / 60 docs / 240 chunks)* | **Homegrown AI v2.5** | **51.67** (31/60)$^\dagger$ | **98.33** | **98.33** | **46.30** | N/A | **0.00** | **1** | **29** | 354.9 | 590.79 |
| **Gộp Cả 3 Tập (Pooled)** | Baseline Legacy | 56.14 (64/114) | 88.24 | 88.24 | 49.76 | 62.86 | **0.00** | 12 | 50 | **263.6** | **80.20** |
| *(114q / 69 docs / 285 chunks)* | **Homegrown AI v2.5** | **74.56** (85/114) | **99.02** | **99.02** | **67.36** | **96.00** | **0.00** | **1** | **29** | 430.6 | 407.94 |
| | *Chênh lệch ($\Delta$ v2.5 vs. Baseline)* | **`+18.42 pp`** | **`+10.78 pp`** | **`+10.78 pp`** | **`+17.60 pp`** | **`+33.14 pp`** | `0.00 pp` | **`-11`** | **`-42.0%`** | `+167.0` | `+327.74` |

> $^\dagger$ Trên `hotpotqa_val_benchmark`, `21/60` mẫu bị cắt còn 4 đoạn đầu trong `val_qa_benchmark.json` (`scripts/build_struct_hope_corpus_60m.py:217`), thiết lập **trần lý thuyết Zero-Hallucination ở mức `34/60 = 56.67%`**. Mức **`31/60 = 51.67%`** của v2.5 đạt **`91.2%` trần lý thuyết** mà không phát sinh bất kỳ ảo giác hay nhiễm chéo tài liệu nào (`0/60`). Refusal F1 tính chính xác từ ma trận nhầm lẫn trong JSON (`vi_rag`: Baseline `TP=5,FP=0,FN=1,TN=30` $\to$ `90.91%`, v2.5 `TP=6,FP=0,FN=0,TN=30` $\to$ `100.00%`; Pooled: Baseline `TP=11,FP=12,FN=1,TN=90` $\to$ `62.86%`, v2.5 `TP=12,FP=1,FN=0,TN=101` $\to$ `P=92.31%, R=100.00%, F1=96.00%`). Không gắn p-value của Giai đoạn 1 v1.0 cho bảng v2.5 này (kiểm định ý nghĩa bắt cặp riêng trên bộ 114 câu v2.5 được ghi nhận là hạng mục kế tiếp).

### Bảng 5 — Tiến Hóa Kiến Trúc Qua Các Giai Đoạn (`Baseline Legacy -> Stage-1 v1.0 -> Homegrown AI v2.5`)

| Mốc kiến trúc | Thành phần AI tự huấn luyện | Quy mô Heads | VI-RAG Gold (36q) Pass / Leak / Avg Tok | HotpotQA 60-File (60q) Pass / R@5 | Pooled 3-Dataset (114q) Pass / Ref-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Legacy (SA-CMS + Hash)** | `0` đầu mạng (Hash + Legacy SA-CMS) | `0` | `80.56%` / `0.00%` / `455.0` | `28.33%` / `80.00%` | `56.14%` / `62.86%` |
| **Stage-1 v1.0 (R3, 2 Heads)** | `Struct-HOPE` + **H2** + **H3 v1.0** | `463,433` (`1.775 MB`) | `97.22%` (35/36) / `0.00%` / `957.6` | *(Chưa có H1/H4 DocRouter)* | *(Đánh giá ở suite 36q)* |
| **Homegrown AI v2.5 (Full, 4 Heads)** | `Struct-HOPE` + **H1** + **H2** + **H3 v2.5 (Sent-Span)** + **H4 (DocRouter)** | **`1,094,029`** (**`4.191 MB`**) | **`100.00%`** (36/36) / **`0.00%`** / **`693.7`** (`-27.6%` vs v1.0) | **`51.67%`** (`91.2%` trần) / **`98.33%`** | **`74.56%`** / **`96.00%`** |

### 5.2. Đối Chiếu Giai Đoạn 1 — Ablation Đơn Biến (v1.0, 2 Heads, `R0 -> R3` + `R3-CPU`, `n = 36`)

Để bảo toàn đầy đủ chuỗi bằng chứng lịch sử và không bóp méo bất kỳ kiểm định thống kê nào, các bảng dưới đây giữ nguyên kết quả **Ablation đơn biến Giai đoạn 1 (Homegrown AI v1.0, 2 Heads, Commit `e699198`, `.research/ablation/*`)** trên `vi_rag_6bucket_gold.jsonl` ($n=36$), đồng thời chỉ rõ cách **v2.5** khép lại lỗi cuối cùng `q09`.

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

### Bảng 8 — Phân Rã 6 Nhóm Câu Hỏi Trên `vi_rag_6bucket_gold` (Stage-1 v1.0 `R0–R3` vs. Homegrown AI v2.5)

| Nhóm câu hỏi (`bucket`, $n=6$/nhóm) | Stage-1 R0 (Hash+Regex) | Stage-1 R1 (+Struct-HOPE) | Stage-1 R2 (+Head 2) | Stage-1 R3 (v1.0, 2 Heads) | **Homegrown AI v2.5 (4 Heads)** |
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
  - `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py:88`)
  - `UnifiedZeroLLMHeads` (`src/unified_encoder/model.py`, bao gồm `ContrastiveProjectionHead`, `StructureClassifierHead`, `SentenceRefusalHead` và `DocRouterHead`)
  - `SectionRoutingAdapter` (`webapp/section_pipeline.py:513`)
  - `EvidenceVerifier` (`webapp/evidence_verifier.py:198`)
- **Kiểm toán không rò rỉ dữ liệu & tái lập trọng số (`.research/heads_train_log.json`):** Xác nhận **`overlap_count = 0`** (`zero_leakage_verified = true`) trên toàn bộ `9` nguồn benchmark (`3,593` truy vấn / `19,715` đoạn văn / `2,590` mã tài liệu); checkpoint `checkpoints/unified_zero_llm/heads.pt` (`format_version = 2`, `4.191 MB`, `1,094,029` tham số) vượt qua kiểm tra nạp lại **`reload_verified = true`**.

---

## 7. Phân Tích Lỗi, Đánh Đổi & Hạn Chế Trung Thực (Honest Limitations & Trade-offs)

Dựa trực tiếp trên `results/rag_all_datasets_comparison.json`, `.research/heads_train_log.json` và mã nguồn tạo tập kiểm thử, nhóm ghi nhận trung thực năm hạn chế và đánh đổi cốt lõi của Homegrown AI v2.5:

1. **Trần lý thuyết `34/60 = 56.67%` trên `hotpotqa_val_benchmark` do cắt dữ liệu gốc (`21/60` mẫu):** Trong `scripts/build_struct_hope_corpus_60m.py:217`, mỗi tài liệu HotpotQA chỉ giữ tối đa 4 đoạn đầu (`titles[:4], sents_groups[:4]`), khiến `21/60` câu hỏi không còn chứa đáp án vàng trong văn bản đầu vào. Nhóm **giữ nguyên bất biến** bộ `val_qa_benchmark.json` này để bảo đảm đối chứng công bằng (*apples-to-apples*) với Baseline; dưới ràng buộc tuyệt đối Zero-Hallucination (không được bịa đáp án ngoài tài liệu), v2.5 đạt **`31/60 = 51.67%`** (tương đương **`91.2%` trần oracle `34/60`**) với `0/60` nhiễm chéo tài liệu và chỉ `1` lỗi `false_refusal`.
2. **Đánh đổi độ trễ suy luận (`80.20 ms -> 407.94 ms` p50 gộp):** Việc chạy tuần tự 4 đầu mạng (Head 1 chiếu đối sánh, Head 4 DocRouter trên kho đa tài liệu và Head 3 v2.5 chấm điểm mức câu Answer-Span) nâng độ trễ p50 gộp từ `80.20 ms` (Baseline) lên `407.94 ms` (p95 từ `115.03 ms` lên `895.62 ms`; trên bộ 60 tài liệu HotpotQA p50 đạt `590.79 ms`, p95 `973.36 ms`). Lưu đệm (*pre-caching*) vector đoạn văn và câu ngay tại pha nạp tài liệu (*ingest*) sẽ cắt giảm mạnh chi phí suy luận trực tuyến.
3. **Đánh đổi nhẹ `token_f1` unigram (`0.1548 -> 0.1343`) để đổi lấy độ bao phủ sự kiện (`fact_recall +17.60 pp`):** Trên gộp 3 tập, `token_f1` giảm `-0.0205` (`0.1548 -> 0.1343`; trên `vi_rag_6bucket_gold` giảm `0.3399 -> 0.2770`) do v2.5 trích xuất đủ ngữ cảnh dẫn chứng hơn (trung bình `430.6` so với `263.6` token của Baseline) để nâng `required_fact_recall` từ `49.76%` lên **`67.36%`** (`+17.60 pp`) và `pass_rate` từ `56.14%` lên **`74.56%`** (`+18.42 pp`). Đáng chú ý, trên `vi_rag_6bucket_gold`, Head 3 v2.5 đã rút gọn độ dài đầu ra `-27.6%` so với v1.0 (`957.6 -> 693.7` token).
4. **Khoảng cách tiếng Anh vs. tiếng Việt ở Sentence-Span & bản chất trích xuất nguyên văn:** Trên tập kiểm định Head 3 v2.5, Sentence-Span Acc@1 tiếng Việt đạt **`96.23% ± 0.00%`** (`n=53`), nhưng tiếng Anh mới đạt **`62.75% ± 1.44%`** (`n=230`; MRR `79.37%`) do bộ từ vựng BPE 8K và kho huấn luyện nghiêng về cấu trúc văn bản kỹ thuật tiếng Việt/song ngữ. Ngoài ra, cơ chế trích xuất Zero-LLM (`exact_match = 0.00%`) bảo đảm 0 ảo giác và trích dẫn đúng vị trí nhưng không hỗ trợ diễn giải lại câu chữ hay suy luận tổng hợp số học đa đoạn.
5. **Kiểm định giả thuyết thống kê cho bộ 114 câu v2.5:** Khác với Stage-1 v1.0 đã có bảng `stats_holm.json` trên $n=36$, hiện chưa chạy kiểm định McNemar/Permutation bắt cặp riêng trên bộ 114 câu v2.5 (`suite_20261223_190232_be2a0a`); báo cáo tuyệt đối không sao chép p-value của v1.0 sang v2.5 và ghi nhận đây là bước hoàn thiện thống kê tiếp theo `[TODO: chạy paired bootstrap/McNemar trên 114 câu của suite_20261223_190232_be2a0a]`.

---

## 8. Kiến Trúc Triển Khai Thực Tế (`run_chatbot.py`)

Ứng dụng web FastAPI/SSE kích hoạt đường chạy **Homegrown AI v2.5 (100% Homegrown Zero-LLM)** hoàn toàn ngoại tuyến mà không cần kết nối mạng hay kho mô hình bên thứ ba:

```text
[Tài liệu PDF / DOCX / MD]
        │
        ▼ (Ingest + Head 2 StructureClassifierHead: phân loại 6 cấu trúc dòng & cây mục SA-CMS)
[Kho chỉ mục cục bộ: BM25 + Keyword + Vector StructHopeHomegrownEncoder (384-d) -> Head 1 ContrastiveProjectionHead]
        │
        ▼ Truy vấn người dùng
[Head 4 DocRouterHead (Coarse-to-Fine SA-CMS Level-3)] ──► Lọc/xếp hạng ưu tiên tài liệu đích đa tệp
        │
        ▼
[SectionRoutingAdapter (Head 2 xác thực section_path) + 4-Channel Hybrid Retrieval + Margin Pruning + RRF (k=60)]
        │
        ▼
[5-Level EvidenceVerifier + Head 3 v2.5 SentenceRefusalHead (seed=42, T_rel=2.7268, T_ans=3.5811, tau_rel=0.48, tau_ref=0.55)]
        ├──► Đủ căn cứ (direct_answer > 0) ──► Chọn câu đích (Sentence-Span) + Tổng hợp trích xuất nguyên văn + trích dẫn
        └──► Thiếu căn cứ / Ngoài phạm vi  ──► Từ chối chuẩn xác (96.00% Pooled Refusal F1, 0% missed refusal, 0 ảo giác)
```

- **Biến môi trường kiểm soát đường chạy (`run_chatbot.py`, `webapp/neural_encoder.py`, `src/unified_encoder/runtime.py`):**
  - `EMBED_BACKEND=struct_hope` (100% homegrown `StructHopeHomegrownEncoder`; hỗ trợ cả `EMBED_DEVICE=cuda` và `EMBED_DEVICE=cpu`)
  - `USE_HEAD1_CONTRASTIVE=1` (mặc định bật khi checkpoint v2 có `contrastive_head`)
  - `USE_HEAD2_STRUCTURE=1`
  - `USE_HEAD3_RERANK_REFUSAL=1`
  - `USE_HEAD4_DOC_ROUTER=1` (mặc định bật khi checkpoint v2 có `doc_router_head`)

---

## 9. Tài Liệu Tham Khảo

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
