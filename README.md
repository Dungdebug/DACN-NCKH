# Nested Learning Document Q&A Chatbot (`Struct-HOPE` + 5 Unified Heads — 100% Offline Zero-LLM)

Ứng dụng **Web Chatbot Hỏi-Đáp Tài liệu thông minh** xây dựng trên nền tảng bài báo **Nested Learning: The Illusion of Deep Learning Architecture** (`arXiv:2512.24695v1`), kết hợp mô hình tự huấn luyện nội bộ **Struct-HOPE (15.16M tham số)** và **5 Unified Heads (H1–H5)**.

- **100% Offline & Không dùng API LLM ngoài:** Chạy hoàn toàn bằng mô hình nội bộ (`checkpoints/struct_hope_sft/best.pt` + `checkpoints/unified_zero_llm/heads.pt`), không tải model từ Hugging Face, không cần API key bên thứ ba.
- **Hỗ trợ đa định dạng tài liệu:** `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, `.csv`.
- **Trích dẫn chính xác & chống bịa thông tin:** Hybrid Retrieval (BM25 + Vector + Keyword + Metadata + RRF) kết hợp cơ chế kiểm chứng chứng cứ và cổng từ chối (Refusal Gate) khi câu hỏi nằm ngoài tài liệu.
- **Giao diện hiện đại (Gemini / ChatGPT style):** Hỗ trợ streaming trả lời, quản lý tài liệu, lịch sử hội thoại, đăng nhập người dùng và Dashboard theo dõi đánh giá.

---

## Hướng dẫn Cài đặt & Khởi động (Từ lúc tải về đến khi chạy Web)

### 1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11, macOS hoặc Linux.
- **Python:** Phiên bản **3.10 trở lên** (khuyến nghị Python 3.10 hoặc 3.11).
  - *Lưu ý khi cài Python trên Windows:* Bắt buộc tích chọn **"Add python.exe to PATH"** ở màn hình cài đặt đầu tiên.
- **Git:** Dùng để clone mã nguồn (không bắt buộc nếu bạn tải bằng file `.zip`).
- **Phần cứng:**
  - **RAM:** Tối thiểu 4 GB (khuyến nghị 8 GB).
  - **GPU:** Không bắt buộc — hệ thống chạy tốt hoàn toàn trên **CPU**. Nếu máy có GPU NVIDIA hỗ trợ CUDA, có thể dùng để tăng tốc suy luận.

---

### 2. Bước 1 — Tải mã nguồn về máy

#### Cách 1: Tải bằng Git (Khuyên dùng)
Mở **PowerShell** (Windows) hoặc **Terminal** (macOS/Linux), di chuyển đến thư mục muốn lưu dự án và chạy:

```powershell
git clone https://github.com/Dungdebug/DACN-NCKH.git
cd DACN-NCKH
```

#### Cách 2: Tải trực tiếp file ZIP
1. Truy cập trang GitHub của dự án → nhấn nút **Code** → chọn **Download ZIP**.
2. Giải nén tệp `.zip` ra thư mục bất kỳ (ví dụ: `D:\NCKH-DACN`).
3. Mở **PowerShell / Terminal** ngay trong thư mục vừa giải nén (hoặc chạy `cd D:\NCKH-DACN`).

---

### 3. Bước 2 — Tạo và kích hoạt môi trường ảo (`.venv`)

Tạo môi trường ảo riêng giúp tránh xung đột thư viện Python với các dự án khác:

```powershell
# Tạo môi trường ảo (trên Windows nếu lệnh 'python' không nhận, thay bằng 'py')
python -m venv .venv
```

**Kích hoạt môi trường ảo:**
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  > **Nếu PowerShell báo lỗi chặn script (`PSSecurityException` / `ExecutionPolicy`):**
  > Chạy lệnh sau 1 lần để cho phép chạy script nội bộ, rồi kích hoạt lại:
  > ```powershell
  > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  > .\.venv\Scripts\Activate.ps1
  > ```
- **Windows (Command Prompt / CMD):**
  ```cmd
  .\.venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Khi thấy tiền tố `(.venv)` xuất hiện ở đầu dòng lệnh là đã kích hoạt thành công.

---

### 4. Bước 3 — Cài đặt các thư viện phụ thuộc

Cập nhật `pip` và cài đặt toàn bộ thư viện cần thiết:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Cài thêm 2 thư viện bổ trợ giúp đọc file PDF ổn định hơn (`pymupdf`) và đo thông số hệ thống (`psutil`):

```powershell
pip install pymupdf psutil
```

> **Tùy chọn — Tăng tốc bằng GPU NVIDIA (CUDA):**
> Nếu máy có GPU NVIDIA và bạn muốn chạy PyTorch trên GPU thay vì CPU, cài PyTorch bản CUDA (ví dụ CUDA 12.1):
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cu121
> ```

---

### 5. Bước 4 — Kiểm tra tệp trọng số mô hình (Checkpoint)

Để Web Chatbot hoạt động ở chế độ đầy đủ (**Struct-HOPE 15.16M + 5 Unified Heads**), hãy kiểm tra các tệp sau đã có trong thư mục dự án:

| Thành phần | Đường dẫn | Ghi chú |
| :--- | :--- | :--- |
| **Tokenizer BPE** | `data/struct_hope_bin/bpe_8k_struct.json` | Đã có sẵn trong mã nguồn |
| **5 Unified Heads (H1–H5)** | `checkpoints/unified_zero_llm/heads.pt` | Đã có sẵn trong mã nguồn (~8.5 MB) |
| **Backbone Struct-HOPE** | `checkpoints/struct_hope_sft/best.pt` | Tệp nặng (~171 MB), nếu clone từ GitHub không kèm sẵn thì chép vào đúng đường dẫn này |

> **Lưu ý:** Nếu máy bạn chưa có tệp `checkpoints/struct_hope_sft/best.pt`, Web Chatbot **vẫn khởi động và sử dụng bình thường** (hệ thống sẽ tự động chuyển sang bộ mã hóa `hash` nội bộ mà không báo lỗi).

---

### 6. Bước 5 — Khởi động Web Chatbot

Tại thư mục gốc của dự án (khi đang kích hoạt `.venv`), chạy lệnh:

```powershell
python run_chatbot.py
```
*(Nếu chạy ngoài `.venv` trên Windows mà lệnh `python` không nhận, dùng `py run_chatbot.py`.)*

Khi khởi động thành công, màn hình terminal sẽ hiện thông báo:
```text
============================================================================
  NESTED LEARNING DOCUMENT Q&A CHATBOT (Gemini / ChatGPT Modern UI)
============================================================================
  Truy cập trình duyệt tại : http://127.0.0.1:8000
  Nhấn Ctrl+C để dừng server.
============================================================================
```

1. Mở trình duyệt web (Chrome, Edge, Firefox...) và truy cập: **`http://127.0.0.1:8000`**
2. Để **dừng server**, quay lại cửa sổ terminal và nhấn **`Ctrl + C`**.

#### Các tùy chọn khởi động nâng cao
```powershell
# Đổi sang cổng khác (ví dụ 8080 nếu cổng 8000 đang bận)
python run_chatbot.py --port 8080

# Cho phép các thiết bị khác trong cùng mạng Wi-Fi / LAN truy cập
python run_chatbot.py --host 0.0.0.0 --port 8000

# Ép chạy hoàn toàn trên CPU (dùng khi GPU ít VRAM hoặc muốn tiết kiệm GPU)
$env:EMBED_DEVICE = "cpu"
python run_chatbot.py
```

#### Cách khác: Chạy bằng Docker (nếu đã cài Docker Desktop)
Xem chi tiết deploy lên Hugging Face Spaces / Google Cloud Run tại [`DEPLOY_GUIDE.md`](DEPLOY_GUIDE.md):
```powershell
docker build -t struct-hope-docqa .
docker run --rm -p 7860:7860 struct-hope-docqa
```
Sau đó mở trình duyệt tại **`http://localhost:7860`**.

---

### 7. Bước 6 — Sử dụng nhanh trên giao diện Web

1. **Đăng nhập (hoặc dùng nhanh tài khoản Demo tích hợp sẵn):**
   Hệ thống tự khởi tạo sẵn 3 tài khoản trong SQLite cục bộ (hoặc bạn có thể đăng ký tài khoản mới):

   | Tài khoản (Email) | Mật khẩu | Vai trò |
   | :--- | :--- | :--- |
   | `sinhvien@structhope.vn` | `123456` | Sinh viên |
   | `nghiencuu@structhope.vn` | `123456` | Nghiên cứu viên |
   | `giangvien@structhope.vn` | `123456` | Giảng viên hướng dẫn |

2. **Tải tài liệu lên để hỏi-đáp:**
   - Mở mục **Tài liệu / Kho tri thức** ở thanh bên → tải lên file `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, hoặc `.csv`.
   - Có thể bật/tắt phạm vi từng tài liệu muốn Chatbot tra cứu.
3. **Đặt câu hỏi:**
   - Nhập câu hỏi bằng tiếng Việt hoặc tiếng Anh vào ô chat → Chatbot sẽ truy xuất chứng cứ, tổng hợp câu trả lời và hiển thị đầy đủ nguồn trích dẫn.

---

## Cấu trúc thư mục dự án (Bản tinh gọn cho Web Chatbot)

```text
├── run_chatbot.py                         # File khởi động Web Chatbot (FastAPI + Uvicorn)
├── requirements.txt                       # Danh sách thư viện Python phụ thuộc
├── Dockerfile / .dockerignore             # Cấu hình đóng gói & chạy bằng Docker
├── DEPLOY_GUIDE.md                        # Hướng dẫn triển khai (HF Spaces / Cloud Run / SEO)
├── README.md                              # Tài liệu hướng dẫn cài đặt và sử dụng
├── paper_text.txt                         # Toàn văn bài báo Nested Learning (tài liệu tích hợp)
├── AI_HANDOFF_REPORT.md                   # Báo cáo tổng hợp tiến độ & mô hình (tài liệu tích hợp)
├── checkpoints/
│   ├── struct_hope_sft/best.pt            # Trọng số chính Struct-HOPE (15.16M)
│   └── unified_zero_llm/heads.pt          # Trọng số 5 Unified Heads (H1–H5)
├── data/
│   ├── struct_hope_bin/bpe_8k_struct.json # Bộ tokenizer BPE nội bộ
│   ├── struct_hope_bin/val_qa_benchmark.json
│   └── vn_sacms_eval_benchmark.json
├── docs/
│   ├── PAPER_COMPLETE_REPORT.md           # Bảng số liệu tổng hợp (tài liệu tích hợp)
│   └── PAPER_EQUATION_MAPPING.md          # Ánh xạ công thức bài báo (tài liệu tích hợp)
├── results/                               # Dữ liệu JSON/JSONL phục vụ biểu đồ Dashboard
├── src/
│   ├── struct_hope/                       # Kiến trúc lõi Struct-HOPE & Tokenizer BPE
│   └── unified_encoder/                   # Kiến trúc & runtime 5 Unified Heads (H1–H5)
└── webapp/
    ├── server.py                          # Backend FastAPI (API chat, upload, auth, dashboard)
    ├── rag_engine.py                      # Bộ máy RAG + SA-CMS Multi-Tier Memory
    ├── hybrid_retrieval/                  # Truy xuất lai (BM25, Vector, Keyword, Metadata, Reranker)
    ├── static/                            # Giao diện Frontend (HTML / CSS / JS)
    ├── data/                              # CSDL SQLite cục bộ & chỉ mục vector
    └── uploads/                           # Thư mục lưu tệp người dùng tải lên
```

---

## Khắc phục các lỗi thường gặp

| Lỗi gặp phải | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| `'python' is not recognized...` | Chưa thêm Python vào PATH. Cài lại Python 3.10+ và tích **Add python.exe to PATH**, hoặc dùng `py` thay cho `python` trên Windows. |
| `Cổng 8000 đang được tiến trình khác sử dụng` | Đã có một phiên server đang chạy. Tắt cửa sổ terminal cũ hoặc chạy `python run_chatbot.py --port 8001`. |
| PowerShell chặn chạy `Activate.ps1` | Chạy `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` rồi kích hoạt lại `.venv`. |
| `ModuleNotFoundError: No module named 'fastapi'` (hoặc `'uvicorn'`, `'torch'`) | Quên kích hoạt `.venv` hoặc chưa chạy `pip install -r requirements.txt`. |
| Lỗi thiếu bộ nhớ GPU (`CUDA out of memory`) | Chuyển sang chạy CPU bằng lệnh `$env:EMBED_DEVICE = "cpu"` trước khi chạy `python run_chatbot.py`. |
| Không đọc được một số file PDF scan / phức tạp | Cài bổ sung `pip install pymupdf` để cải thiện trích xuất văn bản PDF. |
