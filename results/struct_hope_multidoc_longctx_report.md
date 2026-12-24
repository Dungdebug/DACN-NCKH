# Báo Cáo Benchmark Mở Rộng (100% Công Bằng): Ngữ Cảnh Dài 16K, Token-Exact Boundary & Đa Tài Liệu 1–20 File

> **Thiết bị đo:** `CUDA (NVIDIA GeForce RTX 3050 Laptop GPU)` | **Peak VRAM:** `295.32 MB / 3,072 MB` | **Thời gian chạy:** `197.6s`
> **Tính công bằng:** Cùng kiến trúc ~15.16M tham số, cùng dữ liệu kiểm thử zero-leakage (`val_uint16.bin`, `val_qa_benchmark.json`), cùng công thức SQuAD EM/F1 tuyệt đối.

---

## 1. Ổn Định Ngữ Cảnh Dài Liên Tục (512 → 16K Tokens, KHÔNG Reset State)

| Phân khúc vị trí | BaselineHOPE PPL | StructHOPE PPL | Δ PPL (%) |
| :--- | :---: | :---: | :---: |
| `0.5K-1K` | 88.774 | **84.445** | **-4.88%** |
| `1K-2K` | 71.127 | **69.043** | **-2.93%** |
| `2K-4K` | 59.410 | **58.669** | **-1.25%** |
| `4K-8K` | 66.174 | **65.900** | **-0.41%** |
| `8K-16K` | 41.656 | **41.434** | **-0.53%** |

| Chuẩn Ma Trận & Độ Trôi Hướng Bộ Nhớ (@ 16K) | BaselineHOPE | StructHOPE (Elastic Anchor) |
| :--- | :---: | :---: |
| `||M_fast||_F` (Start → 16K / Max) | 0.4067 → 0.7024 (max 0.7541) | **1.3763 → 1.6271 (max 1.6271)** |
| `||M_slow||_F` (Start → 16K / Max) | 0.1375 → 1.2003 (max 1.2003) | **0.5027 → 1.6271 (max 1.6271)** |
| `cos(M_slow(t), M_slow(1))` @ 8K → 16K | 0.9088 → 0.8501 | **0.9221 → 0.8469** |
| `cos(M_fast(t), M_fast(1))` @ 8K → 16K | 0.8556 → 0.7969 | **0.9131 → 0.8406** |

---

## 2. Token-Exact Post-Boundary Loss (16 / 32 / 64 Token Ngay Sau Biên Cấu Trúc)

| Thẻ biên | Cửa sổ | Số sự kiện | BaselineHOPE Loss (PPL) | StructHOPE Loss (PPL) | Δ Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[DOC]` | `first_16_tok` | 85 | 4.47410 (87.72) | **4.34224 (76.88)** | **-0.13186** |
| `[DOC]` | `first_32_tok` | 85 | 4.61978 (101.47) | **4.55977 (95.56)** | **-0.06001** |
| `[DOC]` | `first_64_tok` | 85 | 4.79336 (120.71) | **4.75112 (115.71)** | **-0.04224** |
| `[H2]` | `first_16_tok` | 335 | 4.62270 (101.77) | **4.63226 (102.75)** | **+0.00956** |
| `[H2]` | `first_32_tok` | 335 | 4.73165 (113.48) | **4.74325 (114.81)** | **+0.01160** |
| `[H2]` | `first_64_tok` | 335 | 4.88141 (131.82) | **4.88705 (132.56)** | **+0.00564** |

---

## 3. Đa Tài Liệu Tuần Tự, Chống Quên (BWT) & Struct-Bridge 2-Hop RRF (N = 1..20)

| Số file (N) | Base Flat (EM/F1 % • BWT ΔNLL) | Struct Flat (EM/F1 % • BWT ΔNLL) | Base Bank RRF (EM/F1 % • Route) | Struct Bank RRF (EM/F1 % • Route) | Δ F1 (Struct Bank vs Base Flat) [95% CI, p] |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.0 / 0.00 (+0.000) | 0.0 / 0.00 (+0.000) | 0.0 / 0.00 (100%) | **0.0 / 0.00 (100%)** | **+0.00 pp** ([+0.0, +0.0], p=1.000) |
| **4** | 0.0 / 0.00 (-0.040) | 0.0 / 0.00 (-0.012) | 0.0 / 0.00 (100%) | **0.0 / 0.00 (100%)** | **+0.00 pp** ([+0.0, +0.0], p=1.000) |
| **8** | 0.0 / 6.25 (-0.050) | 0.0 / 6.25 (-0.013) | 0.0 / 6.25 (100%) | **0.0 / 0.00 (100%)** | **-6.25 pp** ([-18.8, +0.0], p=1.000) |
| **16** | 0.0 / 3.12 (-0.036) | 0.0 / 3.12 (-0.012) | 0.0 / 0.00 (100%) | **0.0 / 0.00 (100%)** | **-3.12 pp** ([-9.4, +0.0], p=1.000) |
| **20** | 0.0 / 2.50 (-0.028) | 0.0 / 2.50 (-0.009) | 0.0 / 0.00 (100%) | **0.0 / 0.00 (100%)** | **-2.50 pp** ([-7.5, +0.0], p=1.000) |

---

## 4. Ablation 20M Công Bằng trên Ngữ Cảnh Dài 16K & Biên `[H2]`/`[DOC]` (0 Train Thêm)

| Checkpoint (20M Tokens) | 0.5K–1K PPL | 8K–16K PPL | `cos(M_slow@16K)` | `[DOC]` 16-tok Loss | `[H2]` 16-tok Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_hope_20m` | 333.614 | **224.950** | 0.9327 | 5.25906 | 5.19894 |
| `struct_hope_20m` | 305.249 | **226.009** | 0.9137 | 5.07110 | 5.28696 |

---

## 5. Chứng Minh Toán Học: Định Lý Ổn Định Co ISS cho Elastic Anchor & Cận Nhiễu Hợp Nhất Trực Giao

1. **Định lý Ổn định Co (Input-to-State Stability — ISS):** Xét quy tắc cập nhật `DualScaleDGDMemory` trong `src/struct_hope/models.py` với chuẩn hóa khóa $\|k_t\|_2 = 1 \Rightarrow \lambda_{\max}(\frac{1}{T} K^\top K) \le 1$, hệ số lưu giữ bị chặn $\alpha_t \in [0.50, 0.985]$, tốc độ học $\eta_t \in [0, 0.25]$, và cận động lượng $\|\text{mom}_t\|_F \le B_m = 2.5$. Khi đó sai lệch so với tâm neo $E_t = M_t - M_{\text{init}}$ thỏa mãn bất đẳng thức co:
   $$\|M_{t+1} - M_{\text{init}}\|_F \le \alpha_t \|M_t - M_{\text{init}}\|_F + \|\text{mom}_{t+1}\|_F \le 0.985 \|M_t - M_{\text{init}}\|_F + 2.5$$
   Suy ra với mọi chiều dài ngữ cảnh $T \to \infty$, trạng thái bộ nhớ luôn hội tụ vào tập bất biến bị chặn (compact positively invariant ball) không phân kỳ gradient ngay cả trong FP16 AMP.
2. **Cận Nhiễu Hợp Nhất Bộ Nhớ Trực Giao (`Asymmetric Lite-HOPE`):** Do $W_q$ được khởi tạo trực giao và đóng băng ($W_q W_q^\top = I$), phép đọc $q_t M_{\text{fuse}}$ trên tổ hợp lồi $M_{\text{fuse}} = \sum_d w_d M^{(d)}$ bảo toàn chuẩn góc (isometry) và giới hạn nhiễu giao thoa chéo tỷ lệ với $\max_{i \neq j} |\langle k^{(i)}, k^{(j)} \rangle|$, làm cơ sở trực tiếp cho chiến lược **Top-2 Elastic State Merge**.
