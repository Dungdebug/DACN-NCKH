# Nested Learning: The Illusion of Deep Learning Architecture (`arXiv:2512.24695v1`)

Mã nguồn tái lập **100% đầy đủ** theo bài báo **Nested Learning: The Illusion of Deep Learning Architecture** (Behrouz et al., Google Research / NeurIPS 2025 — file [`2512.24695v1.pdf`](2512.24695v1.pdf)), bao gồm toàn bộ công thức toán học (Eq. 29–121), thuật toán (Algorithm 1), kiến trúc & mô hình baseline, toàn bộ **6 bảng số liệu (Table 1–6)** và **8 nhóm thực nghiệm biểu đồ (Figure 4, 6, 7, 8, 9, 10, 11, 12)**.

---

## Các Thành Phần Trong Bài Báo Đã Dựng Lại Đầy Đủ

1. **Expressive Optimizers (Section 4 & Section 7.2):**
   - **Delta Gradient Descent (`DeltaGD`)** — Section 4.5 (Eq. 56–57) & Appendix C (Eq. 113–121).
   - **Preconditioned & Delta Momentum (`DeltaMomentumOptimizer`)** — Section 4.4 (Eq. 46–49 & Fig. 4 Eq. 53).
   - **Higher-Order Feature Map Momentum (`FeatureMapMomentumOptimizer`)** — Section 4.4 (Eq. 51).
   - **Deep Momentum GD (`DeepMomentumGD`)** — Section 4.4 (Eq. 50 & Eq. 52, hỗ trợ `identity`, `tanh`, và `newton_schulz`).
   - **Muon (`MuonOptimizer`)**, **AdaMuon (`AdaMuonOptimizer`)**, **Multi-scale Momentum Muon (`M3Optimizer`)** & **Newton-Schulz** (`cubic_eq44` Eq. 44 + `quintic`) — Section 4.2 (Eq. 42–44), Section 7.2 (Algorithm 1, Eq. 75), Section 9.7 (Fig. 11 & Fig. 12).
2. **Continuum Multi-Timescale Memory System — CMS (Section 7):**
   - Đầy đủ 3 biến thể: **Sequential CMS** (Eq. 70 & 73), **Nested CMS** (Eq. 72), **Independent / Head-wise CMS** (Eq. 74).
   - Cài đặt chính xác **Equation (71)** tích lũy tổng gradient qua toàn bộ cửa sổ $C^{(\ell)}$ token.
   - **Section 7.3 (Ad-hoc Level Stacking)**: thay thế trực tiếp `SwiGLU MLP` trong mô hình pre-trained (`Llama-3-3B/8B` hoặc `SmolLM2-135M`) bằng CMS khởi tạo từ chính trọng số MLP gốc, khớp bit-level khi $\eta = 0$.
3. **Deep Self-Referential Titans, HOPE & Toàn Bộ Baselines (Section 5, 8 & 9):**
   - **Deep Self-Referential Titans** (Eq. 83–93): 6 mạng nhớ MLP 2 tầng tự sinh mục tiêu $\hat{\mathbf{v}}_{\square, t} = \mathcal{M}_{\square, t-1}(\mathbf{v}_t)$, tích chập nhân quả cửa sổ 4 (`Conv1d`), chuẩn hóa $L_2$ trên $q, k$, tích lũy chuẩn 2 kích thước chunk độc lập (`mem_chunk_size` & `proj_chunk_size`, Eq. 90), hỗ trợ cả dạng ma trận tuyến tính (Eq. 92–93).
   - **HOPE**, **Hope-Attention**, và đầy đủ các baseline trong bài báo: **Transformer++**, **Linear/RetNet**, **DeltaNet**, **Titans (non-self-referential)**, **LSTM**, **DuoAttention**, **EWC**, **InCA**.
4. **Đầy Đủ 100% Thực Nghiệm & Bảng Số Liệu Báo Cáo (Section 9.1–9.7):**
   - **§4.3 (Eq. 45)** & **§4.4 Fig. 4 (Eq. 53)**
   - **§9.1 Fig. 6** (Class-Incremental Learning: CLINC, Banking, DBpedia — ICL/EWC/InCA/HOPE)
   - **§9.1 Fig. 7** (CMS Levels 1..4 & Lowest Freq Sweep trên MK-NIAH, LongHealth, QASPER + DuoAttention)
   - **§9.1 Fig. 8** (CTNL: Kalamang & Manchu Continual Translation — ChrF)
   - **§9.2 Table 1** (6 tác vụ RULER NIAH: S-NIAH-1/2/3, MK/MQ/MV-NIAH) & **Fig. 9** (BABILong)
   - **§9.3 Table 2** (Language Modeling & Common-Sense Reasoning — 760M/30B & 1.3B/100B)
   - **§9.4 Table 3** (Short In-Context Recall) & **Table 4** (5 tác vụ MAD Synthetic Benchmark)
   - **§9.5 Table 5** (6 tác vụ Formal Language Recognition × Bin0/Bin1)
   - **§9.6 Table 6** (8 Ablations của HOPE) & **Fig. 10** (Context Usage vs Perplexity)
   - **§9.7 Fig. 11** (ViT M3 vs Muon vs AdamW) & **Fig. 12** (Efficiency 140M/1.3B: Muon vs AdaMuon vs M3)

Xem chi tiết ánh xạ tại [`docs/PAPER_EQUATION_MAPPING.md`](docs/PAPER_EQUATION_MAPPING.md) và toàn bộ bảng số liệu gốc tại [`docs/PAPER_COMPLETE_REPORT.md`](docs/PAPER_COMPLETE_REPORT.md).

---

## Cài Đặt & Chạy Nhanh

### 1. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 2. Chế độ Menu Tương Tác
```powershell
python run_paper.py
```

### 3. Chạy qua dòng lệnh (CLI) — Hỗ trợ Lưu Tiến Độ, Checkpoint & Tiếp Tục (`--resume`)
```powershell
# Chạy toàn bộ 10 giai đoạn (Train HOPE có Checkpoint + 9 nhóm thực nghiệm + cập nhật AI_HANDOFF_REPORT.md)
python run_paper.py --preset small_gpu --experiment all

# Nếu bị ngắt giữa chừng hoặc sang ngày hôm sau tiếp tục: tự bỏ qua các giai đoạn đã DONE & resume checkpoint
python run_paper.py --preset small_gpu --experiment all --resume

# Xem nhanh tiến độ huấn luyện hiện tại và các bước tiếp theo
python run_paper.py --preset small_gpu --experiment status

# Huấn luyện riêng HOPE LM với số bước tùy chọn & lưu checkpoint vào checkpoints/<preset>/
python run_paper.py --preset small_gpu --experiment train_hope --train-steps 200 --resume

# Kiểm tra cấu hình quy mô bài báo gốc (HOPE 760M/1.3B, Llama-3 3B/8B, ViT 24M/86M, LM 140M/1.3B)
python run_paper.py --preset paper_exact --experiment inspect

# Xuất toàn bộ bảng số liệu báo cáo gốc (Table 1–6 & Figure 4–12)
python run_paper.py --preset small_gpu --experiment paper_report

# Chạy riêng từng nhóm thực nghiệm
python run_paper.py --preset small_gpu --experiment optimizers      # §4.3, Fig. 4, Fig. 11 & Fig. 12
python run_paper.py --preset small_gpu --experiment continual_cl    # §9.1 Fig. 6 (CLINC/Banking/DBpedia)
python run_paper.py --preset small_gpu --experiment cms_levels      # §7.3 & §9.1 Fig. 7 (MK-NIAH/LongHealth/QASPER)
python run_paper.py --preset small_gpu --experiment ctnl            # §9.1 Fig. 8 (CTNL Kalamang/Manchu)
python run_paper.py --preset small_gpu --experiment niah_table1     # §9.2 Table 1 (6 NIAH tasks)
python run_paper.py --preset small_gpu --experiment babilong_ctx    # §9.2 Fig. 9 & §9.6 Fig. 10
python run_paper.py --preset small_gpu --experiment lm_benchmarks   # §9.3 Table 2, §9.4 Table 3 & Table 4 (MAD)
python run_paper.py --preset small_gpu --experiment formal_lang     # §9.5 Table 5 (6 Formal Languages Bin0/Bin1)
python run_paper.py --preset small_gpu --experiment hope_ablations  # §9.6 Table 6 (8 HOPE Ablations)
```

> **Tự động lưu bàn giao cho người sau / phiên AI sau:** Sau mỗi giai đoạn, hệ thống tự động lưu trạng thái vào `results/training_state.json`, lưu trọng số vào `checkpoints/<preset>/`, và cập nhật báo cáo bàn giao [`AI_HANDOFF_REPORT.md`](AI_HANDOFF_REPORT.md).

### 4. Chạy Bộ Kiểm Thử Toán Học Tự Động (Pytest)
```powershell
python -m pytest tests/test_paper_equations.py -v
```

---

## Cấu Trúc Thư Mục
```text
├── 2512.24695v1.pdf                         # Bài báo gốc Nested Learning
├── requirements.txt                         # Danh sách thư viện phụ thuộc
├── run_paper.py                             # Điểm vào CLI & Menu tương tác (toàn bộ 9 nhóm thực nghiệm)
├── configs/
│   ├── small_gpu.yaml                       # Cấu hình cho GPU ~4GB VRAM / CPU
│   └── paper_exact.yaml                     # Cấu hình chuẩn quy mô bài báo gốc
├── docs/
│   ├── PAPER_EQUATION_MAPPING.md            # Bảng đối chiếu phương trình & thực nghiệm PDF <-> Code
│   └── PAPER_COMPLETE_REPORT.md             # Tổng hợp 100% số liệu gốc Table 1–6 & Figure 4–12
├── nested_learning/
│   ├── configs.py                           # Quản lý cấu hình kép & các quy mô 760M/1.3B/ViT/LM
│   ├── paper_reference_data.py              # Registry số liệu gốc verbatim Table 1–6 & Figure 4–12
│   ├── optimizers/
│   │   ├── dgd.py                           # Delta Gradient Descent (Eq. 56–57, App. C Eq. 113–121)
│   │   ├── momentum_variants.py             # Delta Momentum (Eq. 46–49), FeatureMap (Eq. 51), DMGD (Eq. 50, 52)
│   │   └── m3.py                            # Newton-Schulz (Eq. 44), Muon (Eq. 42), AdaMuon, M3 (Alg. 1, Eq. 75)
│   ├── cms/
│   │   ├── blocks.py                        # SwiGLU & Standard FFN blocks
│   │   └── continuum_memory.py              # Sequential (Eq. 70), Exact Eq. 71, Nested (Eq. 72), Independent (Eq. 74)
│   ├── titans/
│   │   └── self_referential_titans.py       # Deep Self-Referential Titans + Dual-Chunk DGD (Eq. 83–93)
│   ├── hope/
│   │   ├── blocks.py                        # HOPEBlock, Hope-Attention & Causal RoPE Attention
│   │   ├── baselines.py                     # Linear/RetNet, DeltaNet, LSTM, DuoAttention, EWC, InCA
│   │   ├── model.py                         # HOPELanguageModel (hỗ trợ cả HOPE + toàn bộ baselines)
│   │   └── pretrained.py                    # Section 7.3 Ad-hoc Pre-trained MLP -> CMS replacement
│   └── experiments/
│       ├── exp_optimizers.py                # Fig. 4, §4.3, §9.7 Fig. 11 (ViT) & Fig. 12 (Efficiency)
│       ├── exp_cms_and_niah.py              # §9.1 Fig. 6 (CL), Fig. 7 (CMS Levels/LongHealth/QASPER), Fig. 8 (CTNL)
│       ├── exp_long_context.py              # §9.2 Table 1 (6 NIAH), Fig. 9 (BABILong) & §9.6 Fig. 10 (Context PPL)
│       ├── exp_lm_and_benchmarks.py         # §9.3 Table 2 (LM+Reasoning), §9.4 Table 3 (Short ICR) & Table 4 (MAD)
│       └── exp_hope_and_ablations.py        # §9.5 Table 5 (6 Formal Languages Bin0/Bin1) & §9.6 Table 6 (Ablations)
└── tests/
    └── test_paper_equations.py              # Bộ kiểm thử toán học & thực nghiệm toàn diện
```
