# CHƯƠNG 3: THIẾT KẾ PHẦN MỀM

## 3.1. Các thành phần chức năng của hệ thống

Hệ thống hỏi đáp tài liệu nội bộ **Struct-HOPE DocChat** (thư mục `D:\NCKH-DACN`) được thiết kế theo kiến trúc 3 tầng tách biệt (Giao diện – Chức năng – Xử lý & Lưu trữ), vận hành **100% nội bộ (Zero-LLM Offline)** mà không gọi API mô hình ngôn ngữ bên ngoài:

1. **Thành phần giao diện (`webapp/static/index.html`, `webapp/static/styles.css`, `webapp/static/app.js`):**
   - Gồm đầy đủ các màn hình làm việc cho người dùng và nghiên cứu viên: màn hình đăng nhập / đăng ký (hỗ trợ tài khoản cục bộ, 3 tài khoản mẫu và Google OAuth), màn hình chính **DocChat & SA-CMS** (màn hình chào mừng, khung hội thoại có trích dẫn, hộp soạn câu hỏi kèm chuyển chế độ `Pure SA-CMS Memory` / `Hybrid SA-CMS + RAG`), thanh bên quản lý lịch sử hội thoại và kho tài liệu (tải tệp, tải cả thư mục, kéo-thả, bật/tắt/xóa/khôi phục tài liệu), cửa sổ xem chi tiết nguồn trích dẫn, cửa sổ thông tin tài khoản / nâng cấp gói, và **Dashboard So sánh Baseline vs Cải tiến** (gồm 2 tab con: *Đối chiếu RAG Hỏi đáp* và *Huấn luyện 50M Tokens BaselineHOPE vs StructHOPE*).
   - Hỗ trợ chuyển đổi chế độ **Sáng / Tối (Light / Dark Mode)** và thiết kế đáp ứng (responsive) cho máy tính lẫn điện thoại di động.

2. **Thành phần chức năng (`webapp/server.py`):**
   - **Quản lý tài khoản & phiên làm việc:** đăng ký (`/api/auth/register`), đăng nhập (`/api/auth/login`), đăng nhập Google (`/api/auth/google`), xem và cập nhật hồ sơ (`/api/auth/me`, `/api/auth/profile`), đăng xuất (`/api/auth/logout`), chế độ khách không cần đăng nhập.
   - **Quản lý kho tài liệu & chỉ mục:** tải lên từng tệp (`/api/documents/upload`, `/api/documents/upload-async`), tải lên hàng loạt theo thư mục (`/api/documents/upload-batch`), theo dõi tiến trình nạp bất đồng bộ (`/api/jobs`), bật/tắt tài liệu đang tra cứu (`/api/documents/{doc_id}`, `/api/documents/batch-toggle`), cập nhật phiên bản tài liệu, xóa một hoặc toàn bộ tài liệu và khôi phục tài liệu mặc định (`/api/documents/restore`).
   - **Hỏi đáp tài liệu & bộ nhớ phân cấp SA-CMS:** hỏi đáp theo luồng thời gian thực (`/api/chat/stream`, `/api/chat`), tìm kiếm bằng chứng (`/api/evidence/search`), quản lý lịch sử chat (`/api/history`), sao lưu/khôi phục trạng thái bộ nhớ (`/api/snapshots`), xuất báo cáo phiên hỏi đáp ra tệp Word (`.doc`).
   - **Đối chiếu & đánh giá thực nghiệm trực quan:** đọc trực tiếp log huấn luyện và kiểm toán tham số từ checkpoint `.pt` (`/api/benchmark/compare`), quản lý và chạy đánh giá RAG trên nhiều tập dataset JSON/JSONL (`/api/rag-eval/*`).

3. **Thành phần xử lý & lưu trữ (`webapp/rag_engine.py`, `webapp/storage.py`, `webapp/cms_memory.py`, `webapp/neural_encoder.py`, `webapp/evidence_verifier.py`, `webapp/hybrid_retrieval/`, `src/struct_hope/`, `src/unified_encoder/`):**
   - **Lưu trữ CSDL SQLite (`webapp/data/storage_l0.sqlite3`):** gồm 9 bảng (`users`, `sessions`, `chat_history`, `memory_snapshots`, `conversation_state`, `user_context_memory`, `episodic_memory`, `cms_l3_deltas`, `ingestion_jobs`) quản lý bền vững tài khoản, phiên đăng nhập, lịch sử hỏi đáp và bộ nhớ đa tầng.
   - **Phân tích cấu trúc tài liệu (`webapp/doc_parser.py`):** bóc tách văn bản từ PDF, DOCX, DOC, Markdown, TXT, JSON, CSV, nhận diện phân cấp mục/đoạn/bảng (`[DOC]`, `[H1]`, `[H2]`, `[TABLE]`).
   - **Truy xuất lai & Mô hình nơ-ron tự huấn luyện:** kết hợp Hybrid Retrieval (BM25 + Keyword + Metadata + Vector RRF) với mô hình ngôn ngữ **Struct-HOPE (15.16M tham số)** và **4 Unified Multi-Task Heads (`heads.pt`, 4.19 MB)**:
     - *Head 1 (`ContrastiveProjectionHead`)*: chiếu vector tương phản song ngữ Việt–Anh.
     - *Head 2 (`StructureClassifierHead`)*: phân loại 6 nhãn cấu trúc dòng tài liệu.
     - *Head 3 (`SentenceRefusalHead`)*: tái xếp hạng câu bằng chứng và cổng từ chối câu hỏi ngoài phạm vi (Refusal Gate).
     - *Head 4 (`DocRouterHead`)*: định tuyến tài liệu đa tầng (Coarse-to-Fine SA-CMS Level-3).
   - **Xác minh bằng chứng (`webapp/evidence_verifier.py`) & Tổng hợp câu trả lời (`webapp/synthesizer.py`):** kiểm tra chéo nguồn trích dẫn, chống trộn thông tin giữa nhiều tài liệu và từ chối trả lời khi không đủ chứng cứ.

---

## 3.2. Thiết kế giao diện hệ thống

### 3.2.1. Form đăng nhập và đăng ký tài khoản
Người dùng có thể sử dụng chế độ khách hoặc đăng ký tài khoản thành viên để lưu trữ riêng lịch sử hội thoại và bộ nhớ ngữ cảnh.
- **Tab Đăng nhập:** Yêu cầu nhập **Email** và **Mật khẩu** (có nút hiện/ẩn mật khẩu), kèm nút *Quên mật khẩu?*, nút **Đăng nhập bằng Google**, vùng **Đăng nhập nhanh** với 3 tài khoản mẫu (`sinhvien@structhope.vn` – Cơ bản, `nghiencuu@structhope.vn` – Pro, `giangvien@structhope.vn` – Nhóm NCKH, mật khẩu `123456`) và nút *Tiếp tục không cần đăng nhập*.

> *[Chèn Hình 1. Form đăng nhập hệ thống Struct-HOPE DocChat (`#authOverlay` – Tab Đăng nhập)]*

- **Tab Đăng ký:** Khi người dùng chưa có tài khoản, nhấn chọn tab **Đăng ký** hoặc nút *Đăng ký ngay* ở phía dưới. Người dùng điền **Email**, **Mật khẩu** và **Xác nhận mật khẩu**. Sau khi đăng ký hợp lệ, hệ thống lưu thông tin vào bảng `users` trong SQLite, tạo phiên trong bảng `sessions` và hiển thị thông báo (Toast) đăng ký thành công.

> *[Chèn Hình 2. Form đăng ký tài khoản mới (`#authOverlay` – Tab Đăng ký)]*

> *[Chèn Hình 3. Thông báo đăng nhập / đăng ký thành công và chuyển vào giao diện chính]*

### 3.2.2. Giao diện chính của hệ thống (DocChat & SA-CMS)
Giao diện chính bao gồm 3 khu vực rõ ràng:
- **Thanh điều hướng trên cùng (Topbar):** Nút đóng/mở thanh bên, bộ chọn cơ chế suy luận (`Hybrid SA-CMS + RAG` / `Pure SA-CMS Memory`), thanh chuyển đổi giữa 2 không gian làm việc chính (**DocChat & SA-CMS** và **So sánh Baseline vs Cải tiến**), huy hiệu trạng thái **`Nội bộ 100%`** (khẳng định 0% AI bên ngoài), nút chuyển giao diện **Sáng / Tối**, và biểu tượng **Tài khoản** ở góc trên bên phải.
- **Thanh bên trái (Sidebar):** Nút **Cuộc trò chuyện mới**, danh sách lịch sử trò chuyện (**Gần đây**), khu vực **Kho tài liệu** kèm thanh công cụ quản lý tệp, và chỉ báo phần cứng thời gian thực (CPU/GPU, số tài liệu, số đoạn chỉ mục đọc từ `/api/health`).
- **Khu vực làm việc trung tâm (Chat Viewport & Composer):** Khi mới mở, hiển thị màn hình chào mừng kèm 4 thẻ gợi ý câu hỏi nhanh (*Bảng số liệu Table 2*, *Continuum Memory System*, *Tiến độ & Checkpoint GPU*, *Ablation Study Table 6*). Phía dưới là thanh chuyển chế độ `Pure SA-CMS Memory` / `Hybrid SA-CMS + RAG`, nút **Xuất Word**, nút đính kèm tài liệu và ô nhập câu hỏi.

> *[Chèn Hình 4. Giao diện chính của hệ thống Struct-HOPE DocChat (Chế độ Tối)]*

> *[Chèn Hình 5. Giao diện chính ở chế độ Sáng (Light Mode)]*

### 3.2.3. Giao diện quản lý kho tài liệu và tải lên (Upload / Kéo-thả)
Trong khu vực **Kho tài liệu** trên thanh bên, người dùng có thể:
- Nhấn **Tải lên** hoặc **+ Thư mục** (hoặc kéo-thả trực tiếp tệp vào màn hình qua lớp phủ `#dropOverlay`) để nạp tệp PDF, DOCX, DOC, Markdown, TXT, JSON, CSV (tối đa 25 MB/tệp).
- Bật/tắt từng tài liệu tham gia vào phạm vi truy vấn, chọn nhanh **Chỉ tải lên** (tắt tài liệu mặc định chống nhiễu), **Bỏ chọn**, **Khôi phục** tài liệu mặc định hoặc **Xóa hết**.

> *[Chèn Hình 6. Giao diện kéo-thả và tải lên tài liệu vào kho bộ nhớ (`#dropOverlay` & `#docList`)]*

### 3.2.4. Giao diện hỏi đáp tài liệu, trích dẫn nguồn và từ chối ngoài phạm vi
Khi người dùng nhập câu hỏi và nhấn gửi, hệ thống truyền trả lời theo thời gian thực (`/api/chat/stream`), đính kèm thẻ trích dẫn nguồn (tên tệp, tiêu đề mục, độ tin cậy) và thông số độ trễ/bộ nhớ.
- Khi câu hỏi nằm trong phạm vi tài liệu đang bật: hiển thị câu trả lời có cấu trúc và danh sách nguồn trích dẫn.
- Khi người dùng nhấp vào một thẻ trích dẫn: mở cửa sổ **Xem chi tiết nguồn trích dẫn (`#citationModal`)** hiển thị nguyên văn đoạn bằng chứng gốc.
- Khi câu hỏi nằm ngoài phạm vi tài liệu: cổng **Head 3 (Refusal Gate)** và `EvidenceVerifier` kích hoạt từ chối an toàn, tránh bịa đặt thông tin.
- Nút **Xuất Word** cho phép tải toàn bộ phiên hỏi đáp kèm nguồn trích dẫn và telemetry thành tệp `.doc`.

> *[Chèn Hình 7. Giao diện hỏi đáp tài liệu có trích dẫn nguồn trực tiếp]*

> *[Chèn Hình 8. Cửa sổ xem chi tiết nguyên văn đoạn trích dẫn (`#citationModal`)]*

> *[Chèn Hình 9. Giao diện phản hồi từ chối an toàn khi câu hỏi nằm ngoài phạm vi tài liệu]*

### 3.2.5. Giao diện thông tin tài khoản và đăng xuất
Nhấp vào biểu tượng tài khoản ở góc trên bên phải sẽ mở menu thả xuống (`#profileMenu`) gồm các mục: **Xem thông tin**, **Nâng cấp gói** và **Đăng xuất**.
- Khi chọn **Xem thông tin**, cửa sổ `#profileModal` hiển thị thông tin tài khoản hiện tại và cho phép cập nhật hồ sơ.
- Khi nhấn **Đăng xuất**, hệ thống hủy token phiên qua `/api/auth/logout`, xóa phiên cục bộ và hiển thị thông báo đăng xuất thành công.

> *[Chèn Hình 10. Menu tài khoản, cửa sổ xem thông tin và thao tác đăng xuất (`#profileMenu` & `#profileModal`)]*

### 3.2.6. Giao diện Dashboard So sánh Bản gốc vs Bản cải tiến — Tab Đối chiếu RAG Hỏi đáp
Khi chuyển sang tab **So sánh Baseline vs Cải tiến** → tab con **Đối chiếu RAG Hỏi đáp (Dataset JSON/JSONL)** (`#benchRagPanel`), hệ thống cho phép:
- Xem bảng tổng hợp chỉ số đánh giá (Pass Rate, Recall@5, MRR, NDCG@5, Required Fact Recall, Refusal Precision/Recall, Latency P50/P95) giữa **Bản gốc (Baseline)** và **Bản cải tiến** trên toàn bộ các bộ dataset trong mã nguồn (`results/rag_all_datasets_comparison.json`).
- Chọn hoặc tải lên/dán mới bộ dataset JSON/JSONL (`+ Dán JSON/JSONL`), chọn phạm vi tài liệu và bấm chạy đối chiếu trực tiếp.
- Nhấp vào từng câu hỏi trong bảng đối chiếu để mở cửa sổ **Chi tiết đối chiếu câu hỏi (`#ragItemModal`)** xem câu trả lời của cả 2 phiên bản và chênh lệch điểm số.

> *[Chèn Hình 11. Giao diện Dashboard đối chiếu RAG Hỏi đáp trên các tập Dataset JSON/JSONL (`#benchRagPanel`)]*

> *[Chèn Hình 12. Cửa sổ xem chi tiết kết quả đối chiếu từng câu hỏi RAG (`#ragItemModal`)]*

### 3.2.7. Giao diện Dashboard Huấn luyện Thực tế 50M Tokens (BaselineHOPE vs StructHOPE)
Tại tab con **Huấn luyện 50M Tokens (BaselineHOPE vs StructHOPE)** (`#benchTrainPanel`), toàn bộ số liệu được đọc trực tiếp 100% từ log huấn luyện thật (`results/*_train_log.jsonl`), kết quả đánh giá (`results/struct_hope_eval_comparison.json`, `results/struct_hope_multidoc_longctx_eval.json`) và metadata trong checkpoint `.pt` qua API `/api/benchmark/compare`:
- **4 thẻ KPI tổng quan:** `BaselineHOPE` (Best Val PPL, tiến độ 50M/50M), `StructHOPE` (Best Val PPL, tiến độ 50M/50M), **So sánh cùng Step (Công bằng)** (`Δ Val PPL` & `Δ Loss`), và **Hiệu năng & An toàn VRAM** (Peak VRAM thực tế so với trần 3,072 MB, số lỗi NaN).
- **2 biểu đồ SVG tương tác:** Đường hội tụ **Validation Perplexity** (hỗ trợ bật/tắt thang đo Log / Tuyến tính và tooltip khi di chuột) và quỹ đạo **Training Loss** từ `0 → 50M tokens`.
- **Bảng đối chiếu cùng mốc Validation (Same-Step):** Liệt kê toàn bộ 31 mốc chung (từ Step 200 đến Step 6,104) giữa `BaselineHOPE` và `StructHOPE`.
- **Khối Kiểm toán Đồng bộ Tham số & Đánh giá Tổng hợp:** Hiển thị bằng chứng xác thực trực tiếp từ file `.pt` (`100% KHỚP THAM SỐ`), kết quả đánh giá tổng hợp (`Val PPL`, `Summary ROUGE-L`, `QA F1`, `Doc/Section Loss`, kiểm toán Zero-Leakage), kết quả ngữ cảnh dài 16K và bảng **Edge Pareto** (0% Cloud).

> *[Chèn Hình 13. Giao diện Dashboard huấn luyện thực tế 50M Tokens — KPI và Biểu đồ hội tụ (`#benchTrainPanel`)]*

> *[Chèn Hình 14. Bảng đối chiếu Same-Step và khối Kiểm toán đồng bộ tham số 100% từ checkpoint `.pt`]*

---

# CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM

## 4.1. Môi trường thực nghiệm và vận hành trên localhost

### 4.1.1. Cấu hình phần cứng và phần mềm thử nghiệm
Toàn bộ quá trình huấn luyện, đánh giá và vận hành web ứng dụng được thực hiện trực tiếp trên máy cá nhân với cấu hình thực tế ghi nhận từ `results/hardware_plan.json`:
- **Hệ điều hành:** Windows 11 (AMD64) – Máy `DESKTOP-AHIJ3BG`.
- **CPU:** 12th Gen Intel(R) Core(TM) i7-12700H (14 nhân vật lý / 20 luồng).
- **RAM:** 15.71 GB.
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM, Compute Capability 8.6, hỗ trợ FP16 Tensor Cores, TF32, BF16).
- **Môi trường phần mềm:** Python `3.15.2`, PyTorch `2.14.1+cu126`, CUDA `12.6`, FastAPI + Uvicorn.

### 4.1.2. Vận hành ứng dụng trên localhost
Ứng dụng web được khởi chạy cục bộ bằng lệnh `python run_chatbot.py` (mặc định lắng nghe tại `http://127.0.0.1:8000`, hoặc cổng `7860` khi chạy container Docker). Sau khi khởi chạy, hệ thống tự động nạp kho tài liệu, bộ nhớ phân cấp SA-CMS, mô hình `Struct-HOPE` và 4 `UnifiedZeroLLMHeads`, đồng thời cung cấp giao diện hoàn chỉnh cho cả hỏi đáp tài liệu và bảng theo dõi thực nghiệm.

> *[Chèn Hình 15. Kết quả khởi chạy server FastAPI và vận hành ứng dụng trên localhost (`http://127.0.0.1:8000`)]*

---

## 4.2. Kết quả huấn luyện đối chứng công bằng 50M Tokens (`BaselineHOPE` vs `StructHOPE`)

### 4.2.1. Thiết lập kiểm soát công bằng (100% cùng tham số & cùng tập dữ liệu)
Để đảm bảo đánh giá khách quan, cả hai mô hình **BaselineHOPE** (bản đối chứng) và **StructHOPE** (bản cải tiến tích hợp ST-CMS, Structure-Gated DGD, Asymmetric Lite-HOPE và Elastic Anchor) được huấn luyện mới hoàn toàn từ bước 0 với **100% cùng siêu tham số và cùng tập dữ liệu** (đã được kiểm toán tự động từ trường `train_cfg` trong cả hai tệp `best.pt`):

| Tham số huấn luyện & Dữ liệu | `BaselineHOPE` | `StructHOPE` | Kiểm toán đồng bộ |
| :--- | :--- | :--- | :---: |
| **Tập huấn luyện / kiểm định** | `train_uint16.bin` (20,000,192 tok) / `val_uint16.bin` (239,500 tok) | `train_uint16.bin` (20,000,192 tok) / `val_uint16.bin` (239,500 tok) | Khớp 100% |
| **Nguồn dữ liệu tích hợp** | BPE 8,192 vocab • Đã nạp UIT-ViQuAD 2.0 + ViMQA (Zero-Leakage) | BPE 8,192 vocab • Đã nạp UIT-ViQuAD 2.0 + ViMQA (Zero-Leakage) | Khớp 100% |
| **Ngân sách & số bước** | `50,000,000` tokens (`6,104 steps` = `50,003,968` tok) | `50,000,000` tokens (`6,104 steps` = `50,003,968` tok) | Khớp 100% |
| **Batch & độ dài đoạn** | `micro_batch_size = 8`, `grad_accum_steps = 2`, `chunk_size = 512`, `tbptt = 2` | `micro_batch_size = 8`, `grad_accum_steps = 2`, `chunk_size = 512`, `tbptt = 2` | Khớp 100% |
| **Tối ưu hóa & LR Schedule** | AdamW (`β = (0.9, 0.95)`), `lr = 3e-4 → 3e-5` (Cosine, `warmup = 200`), `wd = 0.05` | AdamW (`β = (0.9, 0.95)`), `lr = 3e-4 → 3e-5` (Cosine, `warmup = 200`), `wd = 0.05` | Khớp 100% |
| **Seed & giới hạn VRAM** | `seed = 42`, `grad_clip = 1.0`, `VRAM cap = 3,072 MB` (75% GPU), FP16 AMP + FP32 State | `seed = 42`, `grad_clip = 1.0`, `VRAM cap = 3,072 MB` (75% GPU), FP16 AMP + FP32 State | Khớp 100% |
| **Khung kiến trúc nền** | `d_model=384, n_layers=6, n_heads=6, d_ff_cms=512, d_mem=128, dropout=0.05` | `d_model=384, n_layers=6, n_heads=6, d_ff_cms=512, d_mem=128, dropout=0.05` | Khớp 100% |
| **Tổng / Trainable / Frozen params** | `15,162,672` / `15,162,672` / `0` | `15,163,494` / `14,868,582` / `294,912` (`W_q` trực giao) | Chênh `+0.0054%` |

### 4.2.2. Kết quả huấn luyện và đánh giá tổng hợp sau 50M Tokens

| Chỉ số đo thực tế | `BaselineHOPE` | `StructHOPE` | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Initial Train Loss (TB 10 bước đầu)** | `9.01493` | `9.00218` | Tương đương khi khởi tạo |
| **Final Train Loss (TB 10 bước cuối, 50M)** | `2.27350` | **`2.25097`** | `StructHOPE` hội tụ sâu hơn (`-0.0225`) |
| **Best Val Loss / PPL (tại Step 5,000 = 40.96M)** | **`5.12302` / `167.841`** | `5.13459` / `169.795` | Cả 2 cùng đạt đỉnh tại Step 5,000 |
| **Final Val Loss / PPL (tại Step 6,104 = 50M)** | **`5.1386` / `170.475`** | `5.1570` / `173.635` | Chênh lệch nhỏ (~1.85%) |
| **Eval Suite (`best.pt`, 64 chunks) — Val PPL** | **`156.581`** | `157.329` | Xấp xỉ nhau (`+0.48%`) |
| **Eval Suite (`best.pt`) — QA F1 (%)** | `2.08%` | `2.08%` | Bằng nhau trước giai đoạn SFT |
| **Eval Suite (`best.pt`) — Summary ROUGE-L (%)** | `0.00%` | **`4.21%`** | **`StructHOPE` vượt trội `+4.21%`** |
| **Mốc 20M (`checkpoint_20m.pt`) — QA F1 (%)** | `0.00%` | **`1.33%`** | `StructHOPE` học trích xuất sớm hơn |
| **Peak VRAM huấn luyện / Số lỗi NaN** | `2,275.26 MB` / `0` | `2,348.67 MB` / `0` | An toàn tuyệt đối dưới trần `3,072 MB` |
| **Tốc độ TB / Thời gian chạy 50M tokens** | `37,288.5 tok/s` / `22m 21s` | `33,762.2 tok/s` / `24m 41s` | Chạy ổn định trọn vẹn trên GPU 4GB |

---

## 4.3. Kết quả đánh giá ngữ cảnh dài 16K và ranh giới cấu trúc

Chạy trực tiếp bộ kiểm thử `scripts/eval_struct_hope_long_multidoc.py` trên đúng 2 checkpoint `best.pt` từ đợt huấn luyện công bằng 50M tokens (luồng liên tục **512 → 16,384 tokens không reset trạng thái bộ nhớ**, `Peak VRAM = 295.32 MB / 3,072 MB` trên RTX 3050):

### 4.3.1. Ổn định Perplexity theo chiều dài ngữ cảnh (0.5K → 16K Tokens)

| Phân khúc vị trí ngữ cảnh | `BaselineHOPE` PPL ↓ | `StructHOPE` PPL ↓ | Mức cải thiện (`Δ PPL %`) |
| :--- | :---: | :---: | :---: |
| `0.5K – 1K` | `88.774` | **`84.445`** | **`-4.88%`** |
| `1K – 2K` | `71.127` | **`69.043`** | **`-2.93%`** |
| `2K – 4K` | `59.410` | **`58.669`** | **`-1.25%`** |
| `4K – 8K` | `66.174` | **`65.900`** | **`-0.41%`** |
| `8K – 16K` | `41.656` | **`41.434`** | **`-0.53%`** |

Kết quả cho thấy **`StructHOPE` vượt trội `BaselineHOPE` trên cả 5/5 phân khúc ngữ cảnh dài**, chứng minh hiệu quả của cơ chế `Elastic Anchor` và `Structure-Gated DGD` trong việc duy trì ổn định bộ nhớ khi xử lý văn bản dài gấp 32 lần `chunk_size` huấn luyện (`16K` vs `512`).

### 4.3.2. Token-Exact Post-Boundary Loss ngay sau biên tài liệu `[DOC]`

| Thẻ biên | Cửa sổ đo | Số sự kiện | `BaselineHOPE` Loss (PPL) ↓ | `StructHOPE` Loss (PPL) ↓ | Chênh lệch (`Δ Loss`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[DOC]` | `16 tokens đầu` | 85 | `4.47410` (`87.72`) | **`4.34224` (`76.88`)** | **`-0.13186`** |
| `[DOC]` | `32 tokens đầu` | 85 | `4.61978` (`101.47`) | **`4.55977` (`95.56`)** | **`-0.06001`** |
| `[DOC]` | `64 tokens đầu` | 85 | `4.79336` (`120.71`) | **`4.75112` (`115.71`)** | **`-0.04224`** |

Ngay khi chuyển sang tài liệu mới (`[DOC]`), **`StructHOPE` giảm mạnh `0.1319` Cross-Entropy Loss (giảm `10.84` PPL)** trong 16 token đầu tiên nhờ cơ chế làm mới mềm bộ nhớ nhanh tại ranh giới tài liệu.

---

## 4.4. Kết quả huấn luyện 4 Unified Multi-Task Heads (Zero-LLM)

Ghi nhận thực tế từ `.research/heads_train_log.json` (tổng `1,094,029` tham số, kích thước checkpoint `checkpoints/unified_zero_llm/heads.pt` chỉ **`4.19 MB`**, seed chọn `123`):

| Thành phần Head | Nhiệm vụ | Kết quả thực đo trên tập Validation |
| :--- | :--- | :--- |
| **Head 1 (`ContrastiveProjectionHead`)** | Chiếu vector tương phản song ngữ | Tiếng Việt: **MRR@5 = `75.10%`** (tăng từ `71.17%`), Cosine Margin tăng từ `0.2484` lên **`0.3283`** |
| **Head 2 (`StructureClassifierHead`)** | Phân loại 6 nhãn cấu trúc dòng | Accuracy = **`99.49%`**, Macro-F1 = **`99.57%`** |
| **Head 3 (`SentenceRefusalHead`)** | Tái xếp hạng & Cổng từ chối ngoài phạm vi | Relevance F1 = **`79.92%`** (VI: `81.28%`), Refusal F1 = **`81.78%`** (VI: `83.16%`), OOS Hard FAR = **`1.49%`** |
| **Head 4 (`DocRouterHead`)** | Định tuyến tài liệu SA-CMS Level-3 | Toàn bộ: Top-1 = **`79.95%`**, Top-3 Recall = **`96.14%`**, MRR = **`88.40%`** (Tiếng Việt đạt **`100%`**) |

---

## 4.5. Kết quả đối chiếu RAG tổng hợp trên đa tập dữ liệu

Ghi nhận thực tế từ `results/rag_all_datasets_comparison.json` (đối chiếu **3 bộ dataset**, tổng **`114` câu hỏi**, **`69` tài liệu**, **`285` phân đoạn**):

| Chỉ số đánh giá RAG | Bản gốc (Baseline) | Bản cải tiến (Struct-HOPE + Unified Heads) | Thay đổi (`Δ`) |
| :--- | :---: | :---: | :---: |
| **Tỷ lệ đạt (Pass Rate) ↑** | `55.26%` | **`68.42%`** | **`+13.16%`** |
| **Recall@5 ↑** | `87.25%` | **`95.10%`** | **`+7.85%`** |
| **MRR ↑** | `87.25%` | **`95.10%`** | **`+7.85%`** |
| **NDCG@5 ↑** | `87.25%` | **`95.10%`** | **`+7.85%`** |
| **Required Fact Recall ↑** | `48.72%` | **`61.11%`** | **`+12.39%`** |
| **Refusal Precision ↑** | `45.83%` | **`70.59%`** | **`+24.76%`** |
| **Refusal Recall ↑** | `91.67%` | **`100.00%`** | **`+8.33%`** |
| **Độ trễ trung vị (Latency P50)** | `94.06 ms` | `365.39 ms` | `+271.33 ms` (đánh đổi cho xác minh bằng chứng & 4 Heads) |

---

## 4.6. Vận hành trên các trình duyệt, thiết bị di động và triển khai trực tuyến

Hệ thống được đóng gói sẵn bằng `Dockerfile` (cổng `7860`), tích hợp sẵn SEO (`/robots.txt`, `/sitemap.xml`, OpenGraph & JSON-LD `SoftwareApplication`) và hỗ trợ triển khai trực tuyến không cần GPU chuyên dụng theo hướng dẫn tại `DEPLOY_GUIDE.md` trên **Hugging Face Spaces (Docker CPU Basic 16 GB RAM)** hoặc **Google Cloud Run** (`--memory 2Gi --cpu 2`).

- **Kiểm thử tương thích trên trình duyệt Google Chrome (Desktop):** Hiển thị đầy đủ thanh bên, khung chat streaming, cửa sổ trích dẫn và biểu đồ SVG tương tác trên Dashboard 50M Tokens.

> *[Chèn Hình 16. Kết quả vận hành Struct-HOPE DocChat trên trình duyệt Google Chrome]*

- **Kiểm thử tương thích trên trình duyệt Microsoft Edge / Firefox:** Hoạt động ổn định ở cả chế độ Sáng và Tối, các chức năng tải tệp PDF/DOCX và xuất báo cáo Word hoạt động bình thường.

> *[Chèn Hình 17. Kết quả vận hành Struct-HOPE DocChat trên trình duyệt Firefox / Microsoft Edge]*

- **Kiểm thử giao diện đáp ứng trên điện thoại di động (Smartphone):** Thanh bên tự động thu gọn thành ngăn kéo trượt (`#sidebarBackdrop`), các nút chọn chế độ và thẻ KPI tự động xếp dọc vừa khung màn hình nhỏ.

> *[Chèn Hình 18. Kết quả hiển thị giao diện responsive trên trình duyệt điện thoại di động]*
