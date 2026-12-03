# Nested Learning: The Illusion of Deep Learning Architecture (`arXiv:2512.24695v1`)

Mã nguồn tái lập chuẩn xác 100% theo bài báo **Nested Learning: The Illusion of Deep Learning Architecture** (Behrouz et al., Google Research / NeurIPS 2025 — file [`2512.24695v1.pdf`](2512.24695v1.pdf)).

> Toàn bộ các file thử nghiệm cũ của đề tài mở rộng trước đây đã được lưu trữ an toàn vào thư mục `_archive_legacy_nckh/` để giữ thư mục gốc thuần khiết 100% theo bài báo.

---

## Các Đóng Góp Trong Bài Báo Đã Được Dựng Lại Đầy Đủ

1. **Expressive Optimizers (Section 4 & Section 7.2):**
   - **Delta Gradient Descent (`DeltaGD`)** — Section 4.5 (Eq. 56–57) & Appendix C (Eq. 113–121).
   - **Delta Momentum (`DeltaMomentumOptimizer`)** & **Deep Momentum GD (`DeepMomentumGD`)** — Section 4.4 (Eq. 48–52, Figure 4 Eq. 53).
   - **Multi-scale Momentum Muon (`M3Optimizer`)** & **Newton-Schulz Orthogonalization** — Section 4.2 (Eq. 43–44) & Section 7.2 (Algorithm 1, Eq. 75).
2. **Continuum Multi-Timescale Memory System — CMS (Section 7):**
   - Hỗ trợ cả 3 kiến trúc trong Section 7.1: **Sequential CMS** (Eq. 70 & 73), **Nested CMS** (Eq. 72), và **Independent / Head-wise CMS** (Eq. 74).
   - Cài đặt chính xác **Equation (71)**: cộng dồn đầy đủ gradient qua toàn bộ cửa sổ $C^{(\ell)}$ token trước khi cập nhật từng mức tần số.
   - Cài đặt chính xác **Section 7.3 (Ad-hoc Level Stacking)**: thay thế trực tiếp khối `SwiGLU MLP` trong từng tầng của mô hình pre-trained bằng CMS khởi tạo từ chính trọng số MLP đã pre-train ($\mathrm{MLP}_0^{(f_i)} = \mathrm{MLP}_{\text{pre-trained}_i}$), khớp bit-level tuyệt đối khi $\eta = 0$.
3. **Deep Self-Referential Titans & Kiến Trúc HOPE / Hope-Attention (Section 8):**
   - **Deep Self-Referential Titans** (Eq. 83–93): 6 mạng nhớ MLP 2 tầng ($\square \in \{k, v, q, \eta, \alpha, \text{memory}\}$) tự sinh mục tiêu $\hat{\mathbf{v}}_{\square, t} = \mathcal{M}_{\square, t-1}(\mathbf{v}_t)$, tích chập nhân quả cửa sổ 4 (`Conv1d`), chuẩn hóa $L_2$ trên $q, k$, huấn luyện song song theo chunk bằng DGD (Eq. 90), hỗ trợ cả dạng ma trận tuyến tính (Eq. 92–93).
   - **HOPE** (`Titans + CMS`, Eq. 94–97), **Hope-Attention** (`Softmax Attention + CMS`, Section 8.3), và toàn bộ 8 biến thể Ablation trong **Table 6** (Section 9.6).

Xem bảng đối chiếu chi tiết từng phương trình tại [`docs/PAPER_EQUATION_MAPPING.md`](docs/PAPER_EQUATION_MAPPING.md).

---

## Hai Phương Án Cấu Hình Tích Hợp Sẵn (Người Dùng Tự Chọn)

Hệ thống hỗ trợ song song **2 phương án quy mô** qua menu tương tác hoặc tham số `--preset`:

| Phương án (`--preset`) | Mô hình & Quy mô | Mục đích sử dụng |
| :--- | :--- | :--- |
| **`small_gpu`** | `HuggingFaceTB/SmolLM2-135M` + `HOPE` cỡ nhỏ (`d_model=192`, `4 layers`), Lowest Freq `[64, 128, 256]` | Chạy thực tế trọn vẹn mọi phương trình & thực nghiệm ngay trên GPU ~4GB VRAM (RTX 3050 / GTX 1650 Ti) hoặc CPU |
| **`paper_exact`** | `meta-llama/Llama-3.2-3B` (hoặc `Llama-3.1-8B`) + `HOPE 760M / 1.3B` (`vocab=32K`, `24 layers`), Lowest Freq `[512, 2048, 8192]`, NIAH `4K–16K` | Khớp nguyên bản các siêu tham số quy mô lớn báo cáo trong Section 9.1–9.3 của bài báo (dành cho máy chủ GPU $\ge 16\text{–}24\text{ GB}$ VRAM) |

---

## Hướng Dẫn Chạy Nhanh

### 1. Chế độ Menu Tương Tác (Cho phép chọn Phương án 1 hoặc 2 trực tiếp)
```powershell
python run_paper.py
```

### 2. Chạy bằng dòng lệnh (CLI)
```powershell
# Chạy toàn bộ thực nghiệm bài báo với phương án GPU nhỏ (RTX 3050 / 4GB VRAM)
python run_paper.py --preset small_gpu --experiment all

# Kiểm tra kiến trúc & đếm tham số chuẩn quy mô bài báo gốc (HOPE 760M/1.3B & Llama-3 3B)
python run_paper.py --preset paper_exact --experiment inspect

# Chạy riêng từng nhóm thực nghiệm trong bài báo
python run_paper.py --preset small_gpu --experiment optimizers      # Fig. 4, §4.3 & §9.7 M3
python run_paper.py --preset small_gpu --experiment parity          # §9.5 Table 5 State-Tracking
python run_paper.py --preset small_gpu --experiment hope_ablations  # §9.6 Table 6 Ablation Study
python run_paper.py --preset small_gpu --experiment cms_levels      # §7.3 & §9.1 Fig. 7 CMS Levels
```

### 3. Chạy Bộ Kiểm Thử Toán Học Tự Động (Pytest)
```powershell
python -m pytest tests/test_paper_equations.py -v
```

---

## Cấu Trúc Thư Mục
```text
├── 2512.24695v1.pdf                  # Bài báo gốc Nested Learning
├── run_paper.py                      # Điểm vào CLI & Menu chọn phương án (small_gpu / paper_exact)
├── configs/
│   ├── small_gpu.yaml                # Cấu hình cho GPU ~4GB VRAM / CPU
│   └── paper_exact.yaml              # Cấu hình chuẩn quy mô bài báo gốc (Llama-3 3B/8B, HOPE 760M)
├── nested_learning/
│   ├── configs.py                    # Quản lý cấu hình kép & tự động nhận diện phần cứng
│   ├── optimizers/
│   │   ├── dgd.py                    # Delta Gradient Descent (Eq. 56–57, App. C Eq. 113–121)
│   │   ├── momentum_variants.py      # Delta Momentum (Eq. 48–49) & Deep Momentum GD (Eq. 50–52)
│   │   └── m3.py                     # Multi-scale Momentum Muon M3 (Alg. 1, Eq. 44, Eq. 75)
│   ├── cms/
│   │   ├── blocks.py                 # SwiGLU & Standard FFN blocks
│   │   └── continuum_memory.py       # Sequential (Eq. 70), Exact Eq. 71, Nested (Eq. 72), Independent (Eq. 74)
│   ├── titans/
│   │   └── self_referential_titans.py# Deep Self-Referential Titans + Conv1d(k=4) + Chunk DGD (Eq. 83–93)
│   ├── hope/
│   │   ├── blocks.py                 # HOPEBlock, Hope-Attention & Causal RoPE Attention
│   │   ├── model.py                  # HOPELanguageModel (HOPE, Hope-Attention, Transformer++)
│   │   └── pretrained.py             # Section 7.3 Ad-hoc Pre-trained Layer MLP -> CMS replacement
│   └── experiments/
│       ├── exp_optimizers.py         # Thực nghiệm Fig. 4, Section 4.3 & Section 9.7 (M3)
│       ├── exp_cms_and_niah.py       # Thực nghiệm Section 9.1 Fig. 7 (Levels 1..4 trên QASPER & MK-NIAH)
│       └── exp_hope_and_ablations.py # Thực nghiệm Table 5 (Parity) & Table 6 (8 Ablations của HOPE)
├── tests/
│   └── test_paper_equations.py       # Kiểm thử xác minh chính xác từng phương trình toán học
├── docs/
│   └── PAPER_EQUATION_MAPPING.md     # Bảng đối chiếu phương trình PDF <-> Code
└── _archive_legacy_nckh/             # Lưu trữ an toàn toàn bộ code SA-CMS / Hybrid QA cũ
```
