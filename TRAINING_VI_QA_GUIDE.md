# Hướng dẫn Huấn luyện với UIT-ViQuAD 2.0 & ViMQA

Tài liệu này tổng hợp toàn bộ dữ liệu đã bổ sung, cấu trúc thư mục và **các câu lệnh sẵn sàng chạy ngay** để bắt đầu huấn luyện bất cứ lúc nào cho cả 3 giai đoạn của hệ thống **Struct-HOPE + Unified Zero-LLM Heads**.

---

## 1. Các tập dữ liệu tiếng Việt đã bổ sung

| Tập dữ liệu | Nguồn Hugging Face | Vai trò trong huấn luyện | Số mẫu thực tế (sau lọc chống rò rỉ) |
| :--- | :--- | :--- | :--- |
| **UIT-ViQuAD 2.0** | `taidng/UIT-ViQuAD2.0` (`default`) | Đọc hiểu trích xuất tiếng Việt + **câu hỏi không thể trả lời (`is_impossible=True`)** giúp rèn cơ chế Từ chối (Refusal Gate) | Train: **28,454** (19,238 có đáp án + **9,216 không thể trả lời**)<br>Val: **3,814** (2,653 có đáp án + 1,161 không thể trả lời) |
| **ViMQA** | `nguyenlab/vimqa` (`default`) | Suy luận đa bước (Multi-hop QA) tiếng Việt kèm `supporting_facts` và đoạn gây nhiễu (hard distractors) giúp giảm trộn thông tin giữa tài liệu | Train: **7,946** (đã lọc trùng lặp)<br>Val: **1,003** |

### Kiểm soát chống rò rỉ dữ liệu (Zero-Leakage)
- Mọi mẫu tập `train` đều được lọc loại bỏ trùng lặp theo tiêu đề & câu hỏi chuẩn hóa với tập `validation` của cả 2 bộ dữ liệu, đồng thời cách ly hoàn toàn với bộ benchmark đánh giá nội bộ `tests/benchmarks/vi_rag_6bucket_gold.jsonl` và `data/struct_hope_bin/val_qa_benchmark.json` (**đã chặn 95 mẫu trùng**).

---

## 2. Dữ liệu đã chuẩn bị sẵn trên đĩa (`data/external_vi_qa/`)

Chạy script chuẩn hóa sẽ tạo đầy đủ các tệp sau (hiện **đã tải và tạo sẵn** trên máy):

| Tệp trong `data/external_vi_qa/` | Số dòng | Mục đích sử dụng |
| :--- | ---: | :--- |
| `uit_viquad2_train.jsonl` / `uit_viquad2_val.jsonl` | 28,454 / 3,814 | Dữ liệu UIT-ViQuAD 2.0 đã chuẩn hóa Unicode NFC |
| `vimqa_train.jsonl` / `vimqa_val.jsonl` | 7,946 / 1,003 | Dữ liệu ViMQA đã chuẩn hóa Unicode NFC |
| `vi_qa_pretrain_streams_train.jsonl` / `_val.jsonl` | 27,184 / 3,656 | Luồng cấu trúc `[DOC] [H2] ... [PARA] ... [/DOC] [Q] ... [A] ...` cho **Stage 1 Pretraining** |
| `vi_qa_sft_train.jsonl` | 36,400 | Tập mẫu QA + Refusal tiếng Việt cho **Stage 2 SFT** |
| `vi_qa_head3_train.jsonl` / `_val.jsonl` | 71,277 / 9,463 | Cặp `(query, candidate, rel_label, ans_label)` cho **Stage 3 Head 3 (Rerank + Refusal Gate)** |
| `vi_qa_dashboard_val_sample.jsonl` | 40 | Tập mẫu validation có thể tải thẳng lên Dashboard đối chiếu RAG |
| `manifest.json` | — | Báo cáo thống kê, số lượng mẫu và kiểm toán chống rò rỉ |

---

## 3. Bước 0 — Chuẩn bị môi trường & tải lại dữ liệu (khi chạy trên máy mới)

### Cài đặt thư viện cần thiết
```bash
pip install -r requirements.txt
pip install pymupdf pyarrow huggingface_hub
```

*(Tùy chọn)* Đặt token Hugging Face để tăng tốc tải nếu chạy nhiều lần:
```powershell
$env:HF_TOKEN = "hf_xxx"
```

### Tải & tái tạo toàn bộ tệp dữ liệu trong `data/external_vi_qa/`
```bash
python scripts/prepare_vi_qa_datasets.py
```

Tùy chỉnh số lượng cặp Head 3 nếu muốn huấn luyện trên toàn bộ dữ liệu (`0` = lấy tất cả):
```bash
python scripts/prepare_vi_qa_datasets.py \
  --max-head3-viquad-train 0 \
  --max-head3-viquad-val 0 \
  --max-head3-vimqa-train 0 \
  --max-head3-vimqa-val 0
```

---

## 4. Bắt đầu huấn luyện — 3 Giai đoạn

> **Lưu ý phần cứng (GTX 1650 Ti 4 GB VRAM / CPU):** Các trainer đã tích hợp sẵn giới hạn VRAM an toàn 75% (`3,072 MB`), FP16 AMP + FP32 Memory State, NaN Rollback và hỗ trợ `--resume` nếu cần tạm dừng rồi chạy tiếp.

### Giai đoạn 1: Xây dựng Corpus & Pretraining Backbone (`StructHOPE` / `BaselineHOPE`)

#### 1.1. Nạp UIT-ViQuAD 2.0 + ViMQA vào tập nhị phân `train_uint16.bin` / `val_uint16.bin`
Mặc định script `build_struct_hope_corpus_60m.py` **tự động nạp** `data/external_vi_qa/vi_qa_pretrain_streams_train.jsonl` (dùng `--no_vi_qa` nếu muốn bỏ qua):
```bash
python scripts/build_struct_hope_corpus_60m.py --target_tokens 20000000
```
*(Nếu muốn build lại từ đầu kèm cả `val_uint16.bin` có thêm mẫu validation tiếng Việt, thêm cờ `--force_rebuild`.)*

#### 1.2. Chạy kiểm tra nhanh (Smoke Test 100 bước trên GPU)
```bash
python scripts/train_struct_hope.py --mode smoke_both
```

#### 1.3. Chạy Pretraining chính thức
Huấn luyện **StructHOPE** (bản cải tiến):
```bash
python scripts/train_struct_hope.py --mode train --arch struct_hope --target_tokens 100000000 --resume
```

Huấn luyện **BaselineHOPE** (bản đối chứng):
```bash
python scripts/train_struct_hope.py --mode train --arch baseline_hope --target_tokens 100000000 --resume
```

- **Đầu ra checkpoint:** `checkpoints/struct_hope/best.pt` và `checkpoints/baseline_hope/best.pt`
- **Log theo dõi trực tiếp trên Dashboard:** `results/struct_hope_train_log.jsonl`, `results/baseline_hope_train_log.jsonl`

---

### Giai đoạn 2: SFT có che nhãn phần trả lời (Answer-Only Loss-Masked SFT)

Mặc định `scripts/train_sft_struct_hope.py` **tự động gộp** `data/external_vi_qa/vi_qa_sft_train.jsonl` (gồm QA trích xuất từ UIT-ViQuAD 2.0, câu từ chối `is_impossible=True` tiếng Việt và đa bước từ ViMQA) vào tệp `data/struct_hope_bin/sft_train.jsonl`.

#### 2.1. Chỉ tạo/cập nhật tệp trộn `sft_train.jsonl` (kiểm tra trước khi train)
```bash
python scripts/train_sft_struct_hope.py --build_sft_only --sft_tokens 6000000
```

#### 2.2. Smoke test SFT (20 bước)
```bash
python scripts/train_sft_struct_hope.py --arch struct_hope --smoke_steps 20
```

#### 2.3. Chạy SFT chính thức (yêu cầu đã có `checkpoints/struct_hope/best.pt`)
```bash
python scripts/train_sft_struct_hope.py \
  --arch struct_hope \
  --sft_tokens 6000000 \
  --lr 5e-5 \
  --grad_accum 8 \
  --resume
```

*(Hoặc huấn luyện trực tiếp chỉ trên tập SFT tiếng Việt `vi_qa_sft_train.jsonl`:)*
```bash
python scripts/train_sft_struct_hope.py \
  --arch struct_hope \
  --sft_jsonl data/external_vi_qa/vi_qa_sft_train.jsonl \
  --sft_tokens 6000000 \
  --resume
```

- **Đầu ra checkpoint:** `checkpoints/struct_hope_sft/best.pt`
- **Log:** `results/struct_hope_sft_train_log.jsonl`

---

### Giai đoạn 3: Huấn luyện Unified Multi-Task Heads (`Head 2` Structure + `Head 3` Rerank/Refusal)

Giai đoạn này đóng băng backbone `checkpoints/struct_hope_sft/best.pt` (hoặc fallback `checkpoints/struct_hope/best.pt`) và huấn luyện Head 2 + Head 3. Bật cờ `--include-vi-qa` để đưa trực tiếp các cặp từ **UIT-ViQuAD 2.0** (có nhãn `unanswerable` thật) và **ViMQA** (có đoạn gây nhiễu đa tài liệu thật) vào huấn luyện **Head 3**:

#### 3.1. Kiểm tra nhanh số lượng mẫu trước khi huấn luyện
```bash
python -m src.unified_encoder.dataset_builder --include-vi-qa
```

#### 3.2. Huấn luyện chính thức 3 seed (`42, 123, 2026`)
```bash
python -m src.unified_encoder.train_heads \
  --include-vi-qa \
  --vi-qa-max-train-pairs 8000 \
  --vi-qa-max-val-pairs 1600 \
  --seeds 42,123,2026 \
  --epochs 45 \
  --batch-size 64
```

- **Đầu ra checkpoint:** `checkpoints/unified_zero_llm/heads.pt`
- **Log metrics & calibration:** `.research/heads_train_log.json`

---

## 5. Kiểm chứng & So sánh sau khi huấn luyện

### Chạy ứng dụng Web + Dashboard đối chiếu
```bash
python run_chatbot.py
```
Truy cập `http://127.0.0.1:8000`, chuyển sang tab **So sánh Baseline vs Cải tiến**:
1. Chọn dataset sẵn có `VI-RAG 6-Bucket Gold` hoặc tải tệp `data/external_vi_qa/vi_qa_dashboard_val_sample.jsonl` qua nút **+ Thêm Dataset**.
2. Chọn profile **Bản gốc Legacy vs Bản cải tiến Full** hoặc **Ablation R0 vs R3** rồi bấm **Chạy đối chiếu**.

### Chạy script đánh giá ablation dòng lệnh (nếu cần xuất bảng báo cáo)
```bash
python scripts/run_rag_ablation.py --embed-backend struct_hope --use-head2 --use-head3 \
  --run-name R3_vi_qa \
  --out-pred .research/ablation/r3_viqa_pred.jsonl \
  --out-eval .research/ablation/r3_viqa_eval.json \
  --out-errors .research/ablation/r3_viqa_errors.jsonl \
  --out-per-item .research/ablation/r3_viqa_items.json
```

---

## 6. Xử lý nhanh các tình huống thường gặp

- **Thiếu `checkpoints/struct_hope_sft/best.pt` khi chạy Giai đoạn 3:** Hãy hoàn tất Giai đoạn 1 (`train_struct_hope.py`) + Giai đoạn 2 (`train_sft_struct_hope.py`) trước, hoặc đặt tệp `best.pt` đã huấn luyện sẵn vào `checkpoints/struct_hope_sft/best.pt`.
- **Thiếu `pymupdf` (`fitz`) khi build Head 2:** Cài `pip install pymupdf` để trích xuất thêm các mẫu bố cục PDF từ `webapp/uploads/`; nếu chưa cài, `dataset_builder.py` vẫn chạy bình thường trên các nguồn Markdown, tổng hợp và `UIT-ViQuAD2.0 + ViMQA`.
- **Cần tạm dừng huấn luyện giữa chừng:** Bấm `Ctrl+C`, lần sau chạy lại đúng lệnh kèm `--resume` để tiếp tục từ `latest.pt`.
