# Báo Cáo Benchmark Mở Rộng (100% Công Bằng): Ngữ Cảnh Dài 16K, Token-Exact Boundary & Đa Tài Liệu 1–20 File

> **Thiết bị đo:** `CUDA (NVIDIA GeForce GTX 1650 Ti)` | **Peak VRAM:** `290.70 MB / 3,072 MB` | **Thời gian chạy:** `99.7s`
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

| Chuẩn Ma Trận Bộ Nhớ (Frobenius Norm @ 16K) | BaselineHOPE | StructHOPE (Elastic Anchor) |
| :--- | :---: | :---: |
| `||M_fast||_F` (Start → 16K / Max) | 1.1233 → 1.5673 (max 1.7125) | **1.7235 → 1.8443 (max 1.8443)** |
| `||M_slow||_F` (Start → 16K / Max) | 0.3955 → 1.8098 (max 1.8262) | **0.7171 → 1.8443 (max 1.8443)** |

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

## 3. Đa Tài Liệu Tuần Tự & Chống Quên (N = 1, 4, 8, 16, 20 Tài Liệu Unseen)

| Số file (N) | Baseline Flat Stream (EM / F1 %) | StructHOPE Flat Stream (EM / F1 %) | Baseline Fixed Bank 384t (EM / F1 %) | StructHOPE Isolated Bank 384t (EM / F1 % / Route) | Δ F1 (Struct Bank vs Base Flat) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.0 / 0.00 | 0.0 / 0.00 | 0.0 / 0.00 | **0.0 / 0.00 (Route 100%)** | **+0.00 pp** |
| **4** | 25.0 / 25.00 | 25.0 / 25.00 | 25.0 / 25.00 | **25.0 / 25.00 (Route 100%)** | **+0.00 pp** |
| **8** | 12.5 / 19.64 | 12.5 / 19.64 | 12.5 / 21.88 | **12.5 / 21.88 (Route 88%)** | **+2.24 pp** |
| **16** | 6.2 / 17.11 | 25.0 / 32.74 | 25.0 / 32.81 | **18.8 / 25.22 (Route 69%)** | **+8.11 pp** |
| **20** | 15.0 / 27.98 | 20.0 / 30.48 | 20.0 / 26.25 | **20.0 / 27.18 (Route 55%)** | **-0.80 pp** |
