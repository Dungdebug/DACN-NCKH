# Struct-HOPE Study Studio v6.0 — Controlled Evaluation & Ablation Matrix
- **Git HEAD:** `259c945` • **Seed:** `42` • **Corpus:** `24` multi-section docs (`12` versioned pairs, 4 domains, Zero-Leakage)
- **Hardware:** `cuda` • **Peak VRAM:** `104.3 MB` • **Duration:** `38.07s`

| Study Studio Task | N | Baseline | Proposed (Struct-HOPE + H1–H6) | Δ & Statistical Significance | p50 / p95 (ms) |
| :--- | ---: | :--- | :--- | :--- | :---: |
| **1. Sơ đồ tư duy (Mindmap Hierarchy)** (Structural Hierarchy F1) | 24 | 0.00% (Flat) | **85.71% (SA-CMS+H2+H1)** | `+85.71 pp` (95% CI [85.7, 85.7] pp • p=0.0002) | 243.9 / 254.8 |
| **2. So sánh 2 Tài liệu (Diff & Conflict)** (Conflict Detection F1 (Align F1)) | 12 | 0.00% (Align 97.6%) | **92.78% (Align 100.0%)** | `+92.78 pp` (95% CI [84.5, 100.0] pp • p=0.0010) | 40.1 / 78.6 |
| **3. Trắc nghiệm & Đề kiểm tra Grounded** (Hard-Distractor Quality (N=43 câu, 100% Verbatim)) | 43 | 17.27% (Phủ 75%) | **74.77% (Phủ 69%)** | `+57.50 pp` (95% CI [42.3, 70.9] pp • p=0.0016) | 447.7 / 776.5 |
| **4. Tóm tắt phiên Chat (Study Digest)** (Grounded Fact Retention (0% OOS Leak)) | 24 | 0.69% (OOS Leak 100%) | **55.56% (OOS Leak 0%)** | `+54.86 pp` (95% CI [44.5, 64.6] pp • p=0.0002) | 265.5 / 276.5 |
| **5. Focus 1 Tài liệu (0% Cross-Doc Leak)** (Zero-Leakage Purity Rate (Twin Docs)) | 24 | 0.00% (Unscoped) | **100.00% (Focus Lock)** | `+100.00 pp` (95% CI [100.0, 100.0] pp • p=0.0002) | 13.5 / 19.5 |
