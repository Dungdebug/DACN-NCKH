# Báo Cáo Đầy Đủ Nội Dung, Số Liệu & Đối Chiếu Mã Nguồn (`arXiv:2512.24695v1`)

> **Tài liệu gốc:** *Nested Learning: The Illusion of Deep Learning Architecture* — Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni (Google Research / NeurIPS 2025, file `2512.24695v1.pdf`).

Tài liệu này tổng hợp **đầy đủ 100% các bảng số liệu (Table 1–6), thông số thiết lập và kết luận của tất cả hình vẽ thực nghiệm (Figure 4, 6, 7, 8, 9, 10, 11, 12)** trong báo cáo gốc, đồng thời đối chiếu trực tiếp với mã nguồn tái lập trong `nested_learning/`.

---

## 1. Bảng Số Liệu Gốc Đầy Đủ (Tables 1–6)

### Table 1 — Needle-In-A-Haystack (RULER) (Section 9.2, Trang 35)

Huấn luyện từ đầu trên ~50B token (FineWeb-Edu + long-context, `vocab=32K`, AdamW). Đánh giá trên 6 tác vụ ở 3 độ dài ngữ cảnh `4K`, `8K`, `16K`.

#### (A) Single-Needle Tasks (`S-NIAH-1`: pass-key, `S-NIAH-2`: number, `S-NIAH-3`: UUID)

| Model | S-NIAH-1 (4K) | S-NIAH-1 (8K) | S-NIAH-1 (16K) | S-NIAH-2 (4K) | S-NIAH-2 (8K) | S-NIAH-2 (16K) | S-NIAH-3 (4K) | S-NIAH-3 (8K) | S-NIAH-3 (16K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer** | 88.6 | 76.4 | 79.8 | 100.0 | 98.8 | 94.2 | 78.0 | 69.2 | 40.8 |
| **Hope-Attention** | **100.0** | **100.0** | **100.0** | **100.0** | 98.4 | **94.4** | 76.8 | 68.8 | **42.4** |
| **RWKV-7** | 100.0 | 100.0 | 99.6 | 93.8 | 44.8 | 12.6 | 63.8 | 13.2 | 5.8 |
| **Comba** | 100.0 | 100.0 | 99.4 | 92.6 | 47.2 | 13.4 | 62.4 | 13.8 | 7.4 |
| **DLA** | 96.4 | 71.2 | 44.0 | 79.6 | 42.6 | 28.2 | 18.2 | 8.8 | 4.0 |
| **Titans** | 100.0 | 100.0 | 100.0 | 99.6 | 84.6 | 75.4 | 74.2 | 42.8 | 21.2 |
| **Hope** | **100.0** | **100.0** | **100.0** | 99.2 | **88.4** | **78.2** | 73.2 | **46.2** | **24.8** |

#### (B) Multi-Needle Tasks (`MK-NIAH-1`: multi-key, `MQ-NIAH`: multi-query, `MV-NIAH`: multi-value)

| Model | MK-NIAH-1 (4K) | MK-NIAH-1 (8K) | MK-NIAH-1 (16K) | MQ-NIAH (4K) | MQ-NIAH (8K) | MQ-NIAH (16K) | MV-NIAH (4K) | MV-NIAH (8K) | MV-NIAH (16K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer** | 79.4 | 83.0 | 61.4 | 58.9 | 48.0 | 29.8 | 37.5 | 34.1 | 21.5 |
| **Hope-Attention** | **80.2** | **84.8** | 60.8 | **60.4** | 47.8 | **30.6** | 35.2 | **34.4** | **24.8** |
| **RWKV-7** | 21.4 | 18.8 | 9.6 | 20.4 | 14.8 | 8.6 | 16.2 | 13.4 | 6.8 |
| **Comba** | 21.4 | 19.4 | 8.2 | 21.8 | 15.2 | 6.4 | 16.5 | 13.5 | 7.2 |
| **DLA** | 27.4 | 20.0 | 11.8 | 26.4 | 22.0 | 6.4 | 25.6 | 12.8 | 9.6 |
| **Titans** | 26.4 | 23.6 | 8.2 | 22.8 | 19.8 | 9.4 | 24.6 | 15.1 | 8.2 |
| **Hope** | **29.4** | **24.8** | **14.8** | **31.7** | **24.8** | **14.2** | **31.4** | **17.2** | **11.4** |

---

### Table 2 — Language Modeling & Common-Sense Reasoning (Section 9.3, Trang 37)

#### (A) Quy mô 760M tham số / 30B tokens

| Model | Wiki. ppl↓ | LMB. ppl↓ | LMB. acc↑ | PIQA↑ | Hella. acc_n↑ | Wino.↑ | ARC-e↑ | ARC-c acc_n↑ | SIQA↑ | BoolQ↑ | Avg.↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer++** | 24.18 | 24.27 | 37.1 | 67.2 | 43.8 | 53.0 | 65.6 | 33.4 | 39.1 | 61.7 | 50.11 |
| **Samba\*** | 21.07 | 22.85 | 39.2 | 68.9 | 47.8 | 53.1 | 65.8 | 34.9 | 38.9 | 63.1 | 51.46 |
| **RetNet** | 25.77 | 24.19 | 34.5 | 66.8 | 41.2 | 51.9 | 63.6 | 32.5 | 38.8 | 56.2 | 48.19 |
| **DeltaNet** | 24.52 | 24.38 | 36.8 | 67.3 | 44.5 | 51.8 | 64.2 | 32.7 | 39.6 | 60.1 | 49.63 |
| **RWKV-7** | 23.75 | 23.08 | 37.1 | 67.3 | 47.6 | 52.2 | 64.7 | 34.2 | 39.4 | 61.9 | 50.55 |
| **Comba** | 22.41 | 22.19 | 37.5 | 66.9 | 48.2 | 52.4 | 65.1 | 34.1 | 40.1 | 62.8 | 50.89 |
| **TTT** | 24.17 | 23.51 | 34.7 | 67.3 | 43.9 | 51.0 | 64.5 | 33.8 | 40.2 | 59.6 | 47.32 |
| **Miras (Memora)** | 22.28 | 22.31 | 38.2 | 67.8 | 49.3 | 53.3 | 63.6 | 36.1 | 40.9 | 63.0 | 51.53 |
| **DLA** | 23.12 | 22.09 | 36.1 | 68.0 | 47.9 | 52.7 | 65.8 | 34.6 | 39.1 | 59.6 | 50.48 |
| **Titans** | 20.08 | 21.52 | 38.1 | 69.1 | 48.5 | 52.7 | 66.2 | 35.7 | 40.3 | 62.8 | 51.68 |
| **Hope** | **18.68** | **20.07** | **38.8** | **69.2** | **49.1** | **53.6** | **66.8** | **36.1** | **41.2** | **63.4** | **52.28** |

#### (B) Quy mô 1.3B tham số / 100B tokens

| Model | Wiki. ppl↓ | LMB. ppl↓ | LMB. acc↑ | PIQA↑ | Hella. acc_n↑ | Wino.↑ | ARC-e↑ | ARC-c acc_n↑ | SIQA↑ | BoolQ↑ | Avg.↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer++** | 17.92 | 17.73 | 42.6 | 71.4 | 52.3 | 54.1 | 69.9 | 36.5 | 41.8 | 58.4 | 53.38 |
| **Samba\*** | 16.15 | 13.21 | 45.2 | 71.5 | 53.8 | 55.8 | 69.1 | 36.7 | 40.6 | 63.0 | 54.46 |
| **RetNet** | 18.91 | 17.04 | 41.2 | 71.3 | 49.1 | 55.2 | 67.5 | 34.1 | 41.4 | 61.0 | 52.60 |
| **DeltaNet** | 18.62 | 17.10 | 41.6 | 70.1 | 49.4 | 52.7 | 67.6 | 35.2 | 39.7 | 54.8 | 51.39 |
| **RWKV-7** | 18.44 | 15.96 | 46.7 | 72.4 | 54.9 | 57.5 | 71.6 | 38.2 | 40.7 | 60.4 | 55.30 |
| **Comba** | 18.16 | 14.87 | 46.9 | 73.1 | 54.5 | 57.7 | 72.0 | 39.1 | 40.2 | 60.6 | 55.39 |
| **TTT** | 18.42 | 14.51 | 46.8 | 72.9 | 55.2 | 59.0 | 71.8 | 39.5 | 39.8 | 59.6 | 55.58 |
| **Miras (Memora)** | 15.90 | 12.04 | 48.7 | 73.1 | 56.0 | 57.4 | 71.5 | 37.9 | 40.2 | 61.3 | 55.76 |
| **DLA** | 16.31 | 12.29 | 44.5 | 70.6 | 53.9 | 54.2 | 69.6 | 36.0 | 40.8 | 60.2 | 53.72 |
| **Titans** | 15.60 | 11.41 | 49.1 | 73.1 | 56.3 | 59.8 | 72.4 | 40.8 | 42.1 | 61.0 | 56.82 |
| **Hope** | **14.39** | **10.08** | **51.0** | **73.9** | **57.5** | **61.2** | **73.8** | **42.7** | **42.8** | **61.4** | **58.04** |

> `*` Samba là mô hình lai Attention + Linear RNN (Ren et al. 2024).

---

### Table 3 — Short In-Context Recall Tasks (Section 9.4, Trang 38)

| Model | SWDE | NQ | DROP | FDA | SQUAD | TQA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformers** | 71.4 | 22.0 | 23.9 | 67.3 | 39.4 | 59.1 |
| **RWKV-7** | 52.3 | 17.8 | 21.7 | 32.8 | 28.5 | 56.2 |
| **Comba** | 53.9 | 19.1 | 21.9 | 35.5 | 30.2 | 56.4 |
| **Titans** | 60.8 | 20.3 | 22.0 | 37.6 | 31.8 | 57.5 |
| **Hope** | **65.9** | **21.2** | **22.8** | **41.9** | **33.0** | **57.7** |

---

### Table 4 — MAD Synthetic Benchmark (Poli et al. 2024) (Section 9.4, Trang 38)

| Model | Compression | ICR | Fuzzy ICR | Selective Copying | Memorization |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Transformers** | 49.4 | 100.0 | 47.9 | 96.2 | 83.7 |
| **RWKV-7** | 45.1 | 100.0 | 32.8 | 95.6 | 82.2 |
| **Comba** | 46.3 | 100.0 | 32.8 | 96.4 | 82.9 |
| **Titans** | 49.8 | 100.0 | 50.0 | 99.4 | 83.4 |
| **Hope** | **51.2** | **100.0** | **52.1** | **99.7** | **85.2** |

---

### Table 5 — Formal Language Recognition Tasks (Irie et al. 2023) (Section 9.5, Trang 38)

| Model | Parallel Training | Parity (Bin0 / Bin1) | `(aa)*` (Bin0 / Bin1) | `(abab)*` (Bin0 / Bin1) | $a^n b^n$ (Bin0 / Bin1) | $a^n b^n c^n$ (Bin0 / Bin1) | Shuffle-2 (Bin0 / Bin1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM** | ✗ | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| **Transformer** | ✓ | 46.4 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| **Linear** | ✓ | 78.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| **DeltaNet** | ✓ | 98.2 / 10.1 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| **SRWM** | ✗ | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| **Hope** | **✓** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** | **100.0 / 100.0** |

---

### Table 6 — Ablation Study on HOPE (Section 9.6, Trang 39)

| Variant | Language Modeling (ppl↓) | Reasoning (acc↑) |
| :--- | :---: | :---: |
| **Hope (Full)** | **12.24** | **58.1** |
| **w/o DGD** | 13.41 | 56.5 |
| **w/o Momentum** | 13.58 | 56.9 |
| **w/o weight decay** | 13.71 | 57.2 |
| **w/o CMS** | 13.04 | 57.3 |
| **w/o inner-projection $k$** | 13.77 | 56.9 |
| **w/o inner-projection $v$** | 13.90 | 55.1 |
| **w/o inner-projection $q$** | 12.19 | 57.4 |

---

## 2. Tổng Hợp Toàn Bộ Các Thực Nghiệm Dạng Biểu Đồ (Figures 4, 6, 7, 8, 9, 10, 11, 12)

| Hình | Mục / Trang | Thiết lập & Quy mô dữ liệu trong Bài báo | Kết luận chính của Bài báo | Hàm tái lập trong Code |
| :--- | :---: | :--- | :--- | :--- |
| **Figure 4** | §4.4 / p.20 | Hàm cong biến thiên $\psi(r,\theta) = r^2 + k(r - \theta + \alpha\sin(\omega r))^2$, xuất phát $(-3.5, 2.0)$ | Delta Momentum hội tụ nhanh hơn Standard Momentum nhờ suy giảm thích ứng phụ thuộc gradient. | `exp_optimizers.py::run_figure4_toy_curvature` |
| **Figure 6** | §9.1 / p.33 | Class-Incremental Learning trên **CLINC** (150 lớp, 23.7K queries), **Banking** (77 lớp, 3083 mẫu), **DBpedia** (70 lớp, 10K train / 1K test); backbone Llama-3-3B/8B + 15B continual pre-training | HOPE (CMS) đạt độ chính xác cao nhất, vượt qua ICL, EWC và InCA trên cả 3 bộ dữ liệu. | `exp_cms_and_niah.py::run_figure6_class_incremental_learning` |
| **Figure 7** | §9.1 / p.34 | Số mức bộ nhớ 1..4 & Lowest Freq `[512, 2K, 8K]` trên **MK-NIAH (RULER)**, **LongHealth** (20 bệnh án 5.1K–6.8K từ, 200 câu hỏi), **QASPER** (1.6K bài báo, 5K QA, đo PPL↓) so với ICL & DuoAttention | Tăng số mức bộ nhớ cải thiện rõ rệt cả 3 benchmark; `Lowest Frequency = 2K` là điểm cân bằng tối ưu tốc độ / độ chính xác. | `exp_cms_and_niah.py::run_cms_levels_experiment` |
| **Figure 8** | §9.1 / p.35 | **CTNL**: dịch ngôn ngữ mới **MTOB (Kalamang → En)** & **Manchu → En** đo bằng **ChrF** ở 2 chế độ: Đơn ngôn ngữ (Đỏ) vs Học tuần tự liên tục (Xanh) trên ICL, Hope-1, Hope-2, Hope-3 | ICL bị quên thảm khốc ở chế độ tuần tự; Hope-3 gần như khôi phục hoàn toàn hiệu năng đơn ngôn ngữ. | `exp_cms_and_niah.py::run_figure8_ctnl_translation` |
| **Figure 9** | §9.2 / p.35 | **BABILong** tới **10M tokens**: so sánh Zero-shot (GPT-4, GPT-4o-mini, Llama-8B, Llama-8B+RAG) vs Fine-tuned (RMT, ARMT, Titans, HOPE) | Mô hình lớn zero-shot sụp đổ quanh 128K–256K; Titans/ARMT giảm sau 1M; HOPE duy trì hiệu năng tốt đến 10M nhờ CMS. | `exp_long_context.py::run_figure9_babilong_benchmark` |
| **Figure 10** | §9.6 / p.39 | Ảnh hưởng của độ dài ngữ cảnh sử dụng (Context Usage) tới Perplexity của mô hình | Perplexity giảm đơn điệu khi ngữ cảnh tăng, khẳng định quản lý bộ nhớ hiệu quả của HOPE. | `exp_long_context.py::run_figure10_context_usage_perplexity` |
| **Figure 11** | §9.7 / p.39 | **ViT** trên **ImageNet-21K** (11M ảnh, 10,450 lớp), patch=16, quy mô **24M** (`mlp_dim=1536`) & **86M** (`mlp_dim=3072`), so sánh AdamW, Muon, M3 | M3 đạt cả train loss và test loss thấp nhất so với AdamW và Muon ở cả 2 quy mô. | `exp_optimizers.py::run_m3_vs_adamw_muon_benchmark` |
| **Figure 12** | §9.7 / p.39 | Thời gian huấn luyện mô hình ngôn ngữ Transformer quy mô **140M** và **1.3B** với **Muon**, **AdaMuon** và **M3** | M3 chậm hơn một chút so với Muon do duy trì đa tầng momentum, nhưng tốc độ tương đương AdaMuon. | `exp_optimizers.py::run_figure12_optimizer_efficiency` |
