# Nhật Ký & Trạng Thái Huấn Luyện (Training Handoff)

- **Thời điểm dừng & lưu trạng thái:** `2026-12-24 20:43 (+07:00)`
- **Môi trường Python đã dùng:** `D:\Applaptrinh\Python\python.exe` (Python `3.15.2`, PyTorch `2.14.1+cu126`, CUDA `12.6`)
- **Phần cứng:** `12th Gen Intel Core i7-12700H` (14C/20T, 15.71 GB RAM) + `NVIDIA GeForce RTX 3050 Laptop GPU` (4.0 GB VRAM)
- **Trạng thái GPU lúc dừng:** `63.3°C`, `0%` tải, `0 MiB` VRAM, 0 tiến trình chạy ngầm, 19/19 checkpoint `.pt` toàn vẹn (không có tệp `.tmp`).

---

## 1. Bảng Tiến Độ Tổng Thể

| # | Giai đoạn | Trạng thái | Kết quả / Checkpoint đã lưu | Ước tính còn lại (`--thermal_safe`) |
| :-: | :--- | :---: | :--- | :--- |
| 1 | Cài thư viện thiếu (`requests`, `pymupdf`) | ✅ XONG | `requests 2.34.2`, `pymupdf 1.28.2`, CUDA OK | Đã xong |
| 2 | Train trọng số cục bộ Webapp (`layout` + `memory`) | ✅ XONG | `webapp/layout_weights.json` (855 dòng, 126 tiêu đề)<br>`webapp/memory_weights.json` (F1 = `0.71839`, 0 trùng lặp) | Đã xong |
| 3 | Tái lập 10 giai đoạn bài báo (`run_paper.py --preset small_gpu`) | ✅ XONG (10/10) | `checkpoints/small_gpu/{hope_lm_real_best.pt, hope_lm_real_latest.pt, transformer_real_best.pt}` (`HOPE Holdout PPL = 376.281`) | Đã xong |
| 4 | Build Corpus Struct-HOPE 20M tokens + Smoke test 100 bước | ✅ XONG | `data/struct_hope_bin/{train_uint16.bin, val_uint16.bin, bpe_8k_struct.json}` (`20,000,644` tokens, có UIT-ViQuAD 2.0 + ViMQA, `blocked_leak=0`) | Đã xong |
| 5 | **Stage 1A:** Pretrain `StructHOPE` (100M tokens) | ✅ XONG | `checkpoints/struct_hope/{best.pt, checkpoint_20m.pt, latest.pt}` (`100,007,936` tokens, best Val PPL = `72.666`, `nan_rollbacks=0`) | Đã xong |
| 6 | **Stage 2A:** SFT `StructHOPE` (6M tokens) | ✅ XONG | `checkpoints/struct_hope_sft/{best.pt, latest.pt}` (step `1516`, `6,010,224` tokens, `best_sft_loss = 0.47184`, `final_sft_loss = 1.08593`) | Đã xong |
| 7 | **Stage 3:** Unified Multi-Task Heads (`Head 1–4`, 3 seeds `42,123,2026`) | ✅ XONG | `checkpoints/unified_zero_llm/heads.pt` (4.19 MB, v2, `seed=2026`, reload verified) & `.research/heads_train_log.json`<br>H1 VI MRR@5=`0.7684` • H2 MacroF1=`0.9971` • H3 RefusalF1=`0.7994` (OOS FAR=`1.49%`) • H4 VI Top1=`100%`, Overall MRR=`0.8709` | Đã xong |
| 8 | **Stage 1B & 2B:** Pretrain + SFT `BaselineHOPE` (100M + 6M) | ✅ XONG | `checkpoints/baseline_hope/{best.pt, checkpoint_20m.pt, latest.pt}` (`100,007,936` tokens, best Val PPL = `72.679`)<br>`checkpoints/baseline_hope_sft/{best.pt, latest.pt}` (`6,010,224` tokens, `best_sft_loss = 0.51233`) | Đã xong |
| 9A | **Ablation 1:** `ablation_no_st_cms` (20M tokens) | ✅ XONG | `checkpoints/ablation_no_st_cms/{best.pt, checkpoint_20m.pt, latest.pt}` (`20,004,864` tokens, best Val PPL = `192.763`) | Đã xong |
| 9B | **Ablation 2:** `ablation_no_struct_dgd` (20M tokens) | ⏸️ TẠM DỪNG (38.2%) | `checkpoints/ablation_no_struct_dgd/latest.pt` tại **step `933 / 2442`** (`7,643,136 / 20,000,000` tokens, `best_val_loss = 5.97352`) | Còn ~12–14 phút (`--resume --thermal_safe`) |
| 9C | **Fair 20M Comparison:** `struct_hope_20m_fair` (20M tokens) | ⏳ CHƯA CHẠY | Cần tạo `checkpoints/struct_hope_20m_fair/best.pt` (so sánh công bằng cùng lịch LR 20M với 2 bản ablation) | ~20 phút (`--thermal_safe`) |
| 10 | **Đánh giá & Đối chứng tổng hợp** (`eval_struct_hope_suite.py`, `run_rag_ablation.py`, `benchmark_structure.py`) | ⏳ CHƯA CHẠY | Xuất bảng so sánh, biểu đồ hội tụ và báo cáo ablation | ~5 phút |

---

## 2. Chế Độ Giảm Nhiệt & Cân Bằng CPU/GPU Đã Tích Hợp

Đã bổ sung cờ `--thermal_safe` vào `src/struct_hope/trainer.py` và `scripts/train_struct_hope.py` (cũng đã sửa bộ lọc chống rò rỉ `vi_qa_dashboard_val_sample.jsonl` trong `src/unified_encoder/dataset_builder.py`):
- **CPU:** giới hạn `4` luồng (`--cpu_threads 4`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`) + hạ ưu tiên tiến trình sang `BELOW_NORMAL`.
- **GPU:** `micro_batch=4, grad_accum=4` (giữ nguyên batch hiệu dụng `8,192` tokens/step, giảm VRAM xuống ~1.4 GB), nghỉ `240 ms/bước` (~50% duty cycle) + **Thermal Guard** tự động tạm nghỉ khi GPU chạm `70°C` cho tới khi hạ về `≤ 64°C`.
- **An toàn checkpoint:** tự động lưu `latest.pt` mỗi **5 phút** (`save_interval_sec=300`) và hỗ trợ resume từ `best.pt` nếu thiếu `latest.pt`.

---

## 3. Lệnh Tiếp Tục Nốt Phần Còn Lại (~35–40 phút ở chế độ mát)

Mở PowerShell tại thư mục dự án:
```powershell
Set-Location "C:\Users\ACER\Downloads\Cai-tien-chatgpt\NCKH-DACN-Report\NCKH-DACN"
$PY = "D:\Applaptrinh\Python\python.exe"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
```

### Bước A — Tiếp tục nốt `ablation_no_struct_dgd` (từ step 933 → 2442, ~12–14 phút)
```powershell
& $PY -W ignore::FutureWarning -W ignore::SyntaxWarning -u scripts\train_struct_hope.py --mode train --arch ablation_no_struct_dgd --target_tokens 20000000 --resume --thermal_safe --cpu_threads 4 --step_cooldown_ms 240 --max_gpu_temp_c 70
```

### Bước B — Train `struct_hope_20m_fair` (20M tokens, ~20 phút)
```powershell
Start-Sleep -Seconds 15
& $PY -W ignore::FutureWarning -W ignore::SyntaxWarning -u scripts\train_struct_hope.py --mode train --arch struct_hope --run_name struct_hope_20m_fair --target_tokens 20000000 --resume --thermal_safe --cpu_threads 4 --step_cooldown_ms 240 --max_gpu_temp_c 70
```

### Bước C — Chạy đánh giá & xuất báo cáo đối chứng tổng hợp (~5 phút)
```powershell
& $PY -W ignore::FutureWarning -W ignore::SyntaxWarning -u scripts\eval_struct_hope_suite.py
& $PY -W ignore::FutureWarning -W ignore::SyntaxWarning -u scripts\run_rag_ablation.py --embed-backend struct_hope --use-head2 --use-head3 --run-name R3_vi_qa --out-pred .research/ablation/r3_viqa_pred.jsonl --out-eval .research/ablation/r3_viqa_eval.json --out-errors .research/ablation/r3_viqa_errors.jsonl --out-per-item .research/ablation/r3_viqa_items.json
& $PY -W ignore::FutureWarning -W ignore::SyntaxWarning -u benchmark_structure.py
```

> **Lưu ý Windows/PyTorch 2.14 + Python 3.15:** đôi khi tiến trình Python in lỗi access violation ở lúc đóng tiến trình (sau khi đã lưu xong checkpoint và in kết quả JSON). Khi chạy nối lệnh, nên kiểm tra sự tồn tại của file `best.pt` thay vì chỉ dựa vào `$LASTEXITCODE`.
