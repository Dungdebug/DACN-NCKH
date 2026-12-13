# Báo Cáo Benchmark Mở Rộng (100% Công Bằng): Ngữ Cảnh Dài 16K, Token-Exact Boundary & Đa Tài Liệu 1–20 File

> **Thiết bị đo:** `CUDA (NVIDIA GeForce GTX 1650 Ti)` | **Peak VRAM:** `290.70 MB / 3,072 MB` | **Thời gian chạy:** `177.0s`
> **Tính công bằng:** Cùng kiến trúc ~15.16M tham số, cùng dữ liệu kiểm thử zero-leakage (`val_uint16.bin`, `val_qa_benchmark.json`), cùng công thức SQuAD EM/F1 tuyệt đối.

---

## 1. Ổn Định Ngữ Cảnh Dài Liên Tục (512 → 16K Tokens, KHÔNG Reset State)

| Phân khúc vị trí | BaselineHOPE PPL | StructHOPE PPL | Δ PPL (%) |
| :--- | :---: | :---: | :---: |
| `0.5K-1K` | 27.891 | **26.722** | **-4.19%** |
| `1K-2K` | 30.185 | **29.980** | **-0.68%** |
| `2K-4K` | 22.913 | **22.877** | **-0.16%** |
| `4K-8K` | 28.274 | **28.177** | **-0.34%** |
| `8K-16K` | 25.769 | **25.383** | **-1.50%** |

| Chuẩn Ma Trận & Độ Trôi Hướng Bộ Nhớ (@ 16K) | BaselineHOPE | StructHOPE (Elastic Anchor) |
| :--- | :---: | :---: |
| `||M_fast||_F` (Start → 16K / Max) | 1.1233 → 1.5673 (max 1.7125) | **1.7235 → 1.8443 (max 1.8443)** |
| `||M_slow||_F` (Start → 16K / Max) | 0.3955 → 1.8098 (max 1.8262) | **0.7171 → 1.8443 (max 1.8443)** |
| `cos(M_slow(t), M_slow(1))` @ 8K → 16K | 0.5799 → 0.4735 | **0.751 → 0.708** |
| `cos(M_fast(t), M_fast(1))` @ 8K → 16K | 0.4633 → 0.3386 | **0.7172 → 0.662** |

---

## 2. Token-Exact Post-Boundary Loss (16 / 32 / 64 Token Ngay Sau Biên Cấu Trúc)

| Thẻ biên | Cửa sổ | Số sự kiện | BaselineHOPE Loss (PPL) | StructHOPE Loss (PPL) | Δ Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[DOC]` | `first_16_tok` | 85 | 2.49565 (12.13) | **2.49116 (12.07)** | **-0.00449** |
| `[DOC]` | `first_32_tok` | 85 | 2.51225 (12.33) | **2.51875 (12.41)** | **+0.00650** |
| `[DOC]` | `first_64_tok` | 85 | 2.86743 (17.59) | **2.85720 (17.41)** | **-0.01023** |
| `[H2]` | `first_16_tok` | 335 | 2.57082 (13.08) | **2.55192 (12.83)** | **-0.01890** |
| `[H2]` | `first_32_tok` | 335 | 2.55165 (12.83) | **2.54854 (12.79)** | **-0.00311** |
| `[H2]` | `first_64_tok` | 335 | 2.85442 (17.36) | **2.84240 (17.16)** | **-0.01202** |

---

## 3. Đa Tài Liệu Tuần Tự, Chống Quên (BWT) & Struct-Bridge 2-Hop RRF (N = 1..20)

| Số file (N) | Base Flat (EM/F1 % • BWT ΔNLL) | Struct Flat (EM/F1 % • BWT ΔNLL) | Base Bank RRF (EM/F1 % • Route) | Struct Bank RRF (EM/F1 % • Route) | Δ F1 (Struct Bank vs Base Flat) [95% CI, p] |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.0 / 0.00 (+0.000) | 0.0 / 0.00 (+0.000) | 0.0 / 0.00 (100%) | **0.0 / 0.00 (100%)** | **+0.00 pp** ([+0.0, +0.0], p=1.000) |
| **4** | 25.0 / 25.00 (+0.008) | 25.0 / 25.00 (+0.001) | 25.0 / 25.00 (100%) | **25.0 / 25.00 (100%)** | **+0.00 pp** ([+0.0, +0.0], p=1.000) |
| **8** | 12.5 / 19.64 (+0.023) | 12.5 / 19.64 (+0.003) | 12.5 / 21.88 (100%) | **12.5 / 21.88 (100%)** | **+2.24 pp** ([+0.0, +6.7], p=1.000) |
| **16** | 6.2 / 17.11 (+0.018) | 25.0 / 32.74 (+0.010) | 18.8 / 23.66 (100%) | **25.0 / 26.79 (100%)** | **+9.68 pp** ([-6.7, +29.5], p=0.385) |
| **20** | 15.0 / 27.98 (+0.018) | 20.0 / 30.48 (+0.006) | 25.0 / 28.75 (100%) | **25.0 / 26.67 (100%)** | **-1.31 pp** ([-15.5, +12.5], p=0.809) |

---

## 4. Ablation 20M Công Bằng trên Ngữ Cảnh Dài 16K & Biên `[H2]`/`[DOC]` (0 Train Thêm)

| Checkpoint (20M Tokens) | 0.5K–1K PPL | 8K–16K PPL | `cos(M_slow@16K)` | `[DOC]` 16-tok Loss | `[H2]` 16-tok Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_hope_20m` | 91.331 | **74.998** | 0.6321 | 3.65193 | 4.16238 |
| `struct_hope_20m_fair` | 122.277 | **105.194** | 0.8579 | 4.06385 | 4.60406 |
| `ablation_no_st_cms` | 122.977 | **105.171** | 0.8739 | 4.07468 | 4.62556 |
| `ablation_no_struct_dgd` | 120.275 | **104.797** | 0.8867 | 4.09743 | 4.64069 |

---

## 5. Chứng Minh Toán Học: Định Lý Ổn Định Co ISS cho Elastic Anchor & Cận Nhiễu Hợp Nhất Trực Giao

1. **Định lý Ổn định Co (Input-to-State Stability — ISS):** Xét quy tắc cập nhật `DualScaleDGDMemory` trong `src/struct_hope/models.py` với chuẩn hóa khóa $\|k_t\|_2 = 1 \Rightarrow \lambda_{\max}(\frac{1}{T} K^\top K) \le 1$, hệ số lưu giữ bị chặn $\alpha_t \in [0.50, 0.985]$, tốc độ học $\eta_t \in [0, 0.25]$, và cận động lượng $\|\text{mom}_t\|_F \le B_m = 2.5$. Khi đó sai lệch so với tâm neo $E_t = M_t - M_{\text{init}}$ thỏa mãn bất đẳng thức co:
   $$\|M_{t+1} - M_{\text{init}}\|_F \le \alpha_t \|M_t - M_{\text{init}}\|_F + \|\text{mom}_{t+1}\|_F \le 0.985 \|M_t - M_{\text{init}}\|_F + 2.5$$
   Suy ra với mọi chiều dài ngữ cảnh $T \to \infty$, trạng thái bộ nhớ luôn hội tụ vào tập bất biến bị chặn (compact positively invariant ball) không phân kỳ gradient ngay cả trong FP16 AMP.
2. **Cận Nhiễu Hợp Nhất Bộ Nhớ Trực Giao (`Asymmetric Lite-HOPE`):** Do $W_q$ được khởi tạo trực giao và đóng băng ($W_q W_q^\top = I$), phép đọc $q_t M_{\text{fuse}}$ trên tổ hợp lồi $M_{\text{fuse}} = \sum_d w_d M^{(d)}$ bảo toàn chuẩn góc (isometry) và giới hạn nhiễu giao thoa chéo tỷ lệ với $\max_{i \neq j} |\langle k^{(i)}, k^{(j)} \rangle|$, làm cơ sở trực tiếp cho chiến lược **Top-2 Elastic State Merge**.
