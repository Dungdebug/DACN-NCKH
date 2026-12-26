# TÀI LIỆU ĐẶC TẢ YÊU CẦU PHẦN MỀM (SRS)
## Hệ thống Web Chatbot Hỏi-Đáp Tài Liệu `Struct-HOPE DocChat` (100% Offline Zero-LLM)

| Thuộc tính | Thông tin |
| :--- | :--- |
| **Tên hệ thống** | Struct-HOPE DocChat — Nested Learning Document Q&A Chatbot |
| **Phiên bản tài liệu** | 1.0 |
| **Chuẩn áp dụng** | IEEE Std 830 / ISO/IEC/IEEE 29148 |
| **Nền tảng nghiên cứu** | *Nested Learning: The Illusion of Deep Learning Architecture* (`arXiv:2512.24695v1`) |
| **Kiến trúc lõi AI** | `Struct-HOPE` (15.16M tham số) + `UnifiedZeroLLMHeads` (5 Heads H1–H5) + `SA-CMS` |
| **Điểm khởi chạy chính** | `run_chatbot.py` → `webapp.server:app` (FastAPI + Uvicorn) |

---

## 1. Giới thiệu (Introduction)

### 1.1 Mục đích tài liệu
Tài liệu Đặc tả Yêu cầu Phần mềm (Software Requirements Specification — SRS) này mô tả đầy đủ, chính xác và có thể kiểm chứng các yêu cầu chức năng, yêu cầu phi chức năng, giao diện hệ thống, kiến trúc phần mềm và mô hình dữ liệu của ứng dụng **Struct-HOPE DocChat**.

Tài liệu phục vụ cho:
- Đội ngũ phát triển và bảo trì mã nguồn.
- Giảng viên hướng dẫn, hội đồng đánh giá Đồ án Chuyên ngành / Nghiên cứu Khoa học (NCKH-DACN).
- Người kiểm thử (QA) làm cơ sở xây dựng kịch bản nghiệm thu hệ thống.

### 1.2 Phạm vi hệ thống
**Struct-HOPE DocChat** là hệ thống Web Hỏi-Đáp Tài liệu (Document Q&A) chạy **100% cục bộ (offline / air-gapped)**, **không sử dụng bất kỳ API LLM bên ngoài** (OpenAI, Gemini, Claude...) và **không tải mô hình AI từ bên thứ ba (Hugging Face)** lúc vận hành.

Hệ thống cho phép người dùng:
- Đăng ký, đăng nhập và quản lý hồ sơ cá nhân, lịch sử hội thoại.
- Tải lên nhiều định dạng tài liệu (`.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, `.csv`), quản lý phiên bản và bật/tắt phạm vi tra cứu.
- Đặt câu hỏi bằng tiếng Việt hoặc tiếng Anh và nhận câu trả lời có trích dẫn cụ thể theo thời gian thực (SSE Streaming), có cơ chế **kiểm chứng chứng cứ 5 mức** và **tự động từ chối trả lời** khi tài liệu không đủ căn cứ.
- Quan sát trực quan hoạt động bộ nhớ đa thang thời gian (Oscilloscope XAI), sao lưu/khôi phục trạng thái bộ nhớ (Memory Snapshots) và chạy đánh giá định lượng chất lượng RAG trên Dashboard.

### 1.3 Thuật ngữ và chữ viết tắt (Glossary)

| Thuật ngữ | Giải thích |
| :--- | :--- |
| **Zero-LLM** | Kiến trúc xử lý RAG hoàn toàn không phụ thuộc vào mô hình ngôn ngữ lớn bên ngoài; mọi khâu mã hóa, phân loại cấu trúc, định tuyến tài liệu, tái xếp hạng và trích xuất câu trả lời đều thực hiện bằng mô hình gọn nhẹ tự huấn luyện nội bộ. |
| **Struct-HOPE** | Mô hình ngôn ngữ tự huấn luyện (~15.16M tham số, 6 tầng, `d_model=384`) kết hợp Structure-Gated DGD và Structure-Triggered Continuum Memory System (ST-CMS). |
| **Unified Heads (H1–H5)** | 5 đầu mạng đa nhiệm (`UnifiedZeroLLMHeads`) gồm: **H1** Contrastive Projection, **H2** Structure Classifier, **H3** Sentence Rerank & Refusal Gate, **H4** Multi-Doc Router, **H5** Extractive Answer Span. |
| **SA-CMS** | *Structure-Aligned Continuum Memory System* — hệ thống bộ nhớ phân cấp đa thang thời gian gồm L0 (SQLite), L1 (Segment Memory 384-d), L2 (Section Memory), L3 (Document Memory). |
| **Hybrid Retrieval & RRF** | Truy xuất lai kết hợp 4 kênh độc lập (BM25, Dense Vector, Keyword, Metadata) và hợp nhất thứ hạng bằng thuật toán *Reciprocal Rank Fusion*. |
| **SSE** | *Server-Sent Events* (`text/event-stream`) — giao thức đẩy dữ liệu phản hồi từng phần từ server về trình duyệt. |
| **BPE** | *Byte Pair Encoding* — bộ tách từ nội bộ (`data/struct_hope_bin/bpe_8k_struct.json`, kích thước từ vựng 8,192). |
| **XAI Oscilloscope** | Công cụ trực quan hóa năng lượng bộ nhớ ST-CMS và mức độ tập trung cấu trúc trên từng khối văn bản. |

### 1.4 Tài liệu tham chiếu
- Bài báo gốc: Behrouz et al. (2025), *Nested Learning: The Illusion of Deep Learning Architecture* (`arXiv:2512.24695v1`), toàn văn trích xuất tại `paper_text.txt`.
- Tài liệu ánh xạ toán học: `docs/PAPER_EQUATION_MAPPING.md` và `docs/PAPER_COMPLETE_REPORT.md`.
- Hướng dẫn cài đặt và triển khai: `README.md`, `DEPLOY_GUIDE.md`.

---

## 2. Mô tả tổng quan (Overall Description)

### 2.1 Kiến trúc tổng thể hệ thống
Hệ thống được thiết kế theo mô hình **Client–Server tách lớp (Modular Monolith)** gồm 4 tầng chính: Tầng Giao diện (SPA), Tầng Dịch vụ Web (FastAPI), Tầng Xử lý RAG & Bộ nhớ SA-CMS, và Tầng Lõi AI & Lưu trữ cục bộ.

```mermaid
flowchart TD
    UI["Web Frontend SPA (HTML/CSS/JS)\nChat View & Benchmark Dashboard"] -->|HTTP REST / SSE| API["FastAPI Server (webapp/server.py)\nAuth, Upload, Chat, Snapshots, Eval"]

    API --> RAG["Document RAG Engine (webapp/rag_engine.py)"]
    API --> L0["SQLite Storage L0 (webapp/storage.py)\nUsers, Sessions, History, Snapshots, Jobs"]
    API --> EVAL["RAG Eval & Comparison\n(rag_eval.py, comparison_data.py)"]

    RAG --> PARSER["Document Parser (doc_parser.py)\nPDF, DOCX, DOC, TXT, MD, JSON, CSV"]
    RAG --> CMS["SA-CMS Multi-Tier Memory (cms_memory.py)\nL1 Segment / L2 Section / L3 Document"]
    RAG --> HYBRID["Hybrid Retrieval (hybrid_retrieval/)\nBM25 + Vector + Keyword + Metadata + RRF"]
    RAG --> VERIFY["Evidence Verifier (evidence_verifier.py)\n5-Level Verification & Refusal Gate"]
    RAG --> SYNTH["Structured Extractive Synthesizer\n(synthesizer.py + section_pipeline.py)"]

    HYBRID --> VEC["Local Vector Store (vector_store.py)\nQdrant / Chroma / NumPy 384-d"]
    VEC --> ENC["Homegrown Neural Encoder (neural_encoder.py)\nStruct-HOPE 15.16M + Local Hash Fusion"]
    RAG --> BRIDGE["Neural Bridge (neural_bridge.py)\nST-CMS Tensor Oscilloscope & Self-Study"]

    ENC --> CORE["PyTorch Inference Core (src/)\nStructHOPE (best.pt) + 5 Unified Heads (heads.pt)\n+ BPE Tokenizer (bpe_8k_struct.json)"]
    VERIFY --> CORE
    SYNTH --> CORE
    BRIDGE --> CORE
```

### 2.2 Tóm tắt các nhóm chức năng chính
1. **Xác thực & Quản lý phiên người dùng:** Đăng ký, đăng nhập (email/mật khẩu, 3 tài khoản demo tích hợp sẵn, tùy chọn Google OAuth2), cập nhật hồ sơ cá nhân.
2. **Nạp & Quản lý kho tri thức tài liệu:** Tải đơn lẻ, tải bất đồng bộ theo Job có theo dõi tiến độ/hủy, tải hàng loạt thư mục, cập nhật phiên bản tài liệu, bật/tắt/xóa/khôi phục tài liệu tích hợp.
3. **Hỏi-Đáp có trích dẫn & Kiểm chứng chống bịa thông tin:** Hỗ trợ chế độ `hybrid_sa_cms` và `pure_sa_cms`, trả lời đồng bộ hoặc streaming SSE, giải đại từ theo ngữ cảnh hội thoại, từ chối an toàn khi ngoài phạm vi.
4. **Bộ nhớ đa thang thời gian & XAI:** Quản lý Snapshot bộ nhớ (sao lưu/khôi phục), biểu đồ XAI Oscilloscope, tự học củng cố câu hỏi tài liệu (`self-study`).
5. **Đánh giá & Đối chiếu thực nghiệm:** Bảng điều khiển so sánh Baseline vs Struct-HOPE, quản lý bộ dataset đánh giá tùy chỉnh (JSON/JSONL) và lưu lịch sử chạy đánh giá.

### 2.3 Phân loại người dùng

| Vai trò | Mô tả | Quyền hạn chính |
| :--- | :--- | :--- |
| **Khách (Guest / Chưa đăng nhập)** | Người dùng mở nhanh giao diện để trải nghiệm | Tra cứu hỏi-đáp tài liệu hiện hành, xem Dashboard đánh giá, sử dụng các tài khoản demo có sẵn. |
| **Người dùng đã đăng nhập (Sinh viên / Nghiên cứu viên)** | Người dùng có tài khoản trong hệ thống (`storage_l0.sqlite3`) | Đầy đủ quyền quản lý tài liệu, lưu/xóa lịch sử hội thoại riêng, cập nhật hồ sơ, tạo và khôi phục Memory Snapshots cá nhân. |
| **Giảng viên / Quản trị triển khai** | Người đánh giá đồ án hoặc vận hành server/Docker | Chạy đánh giá RAG trên nhiều bộ dataset, tinh chỉnh trọng số Hybrid Retrieval, kiểm tra sức khỏe hệ thống (`/api/health`) và triển khai container. |

### 2.4 Môi trường vận hành
- **Hệ điều hành:** Windows 10/11, Linux (Debian/Ubuntu), macOS.
- **Runtime:** Python 3.10+ (Docker base image: `python:3.10-slim`).
- **Thư viện lõi:** `fastapi`, `uvicorn`, `torch`, `numpy`, `pypdf`, `python-docx`, `qdrant-client`, `python-multipart`, `pyyaml` (tùy chọn bổ trợ: `pymupdf`, `psutil`, `pytesseract`).
- **Trình duyệt hỗ trợ:** Chrome, Edge, Firefox, Safari phiên bản hiện đại có hỗ trợ Fetch API và `ReadableStream` (SSE).
- **Phần cứng:** CPU tối thiểu 2 vCPU, RAM 4–8 GB; hỗ trợ tăng tốc GPU NVIDIA CUDA (an toàn trong ngưỡng VRAM 4 GB).

### 2.5 Ràng buộc thiết kế và cài đặt
- **Ràng buộc 100% Zero-LLM & Offline:** Tuyệt đối không thực hiện kết nối gọi API AI ngoài mạng trong luồng xử lý tài liệu và hỏi-đáp.
- **Ràng buộc an toàn luồng PyTorch (`webapp/torch_guard.py`):** Mọi thao tác nạp mô hình và suy luận PyTorch phải được điều phối an toàn trên luồng chính (`run_on_torch_thread`) để tránh deadlock/crash trên Windows và uvicorn worker threads.
- **Ràng buộc lưu trữ không cần server DB ngoài:** Sử dụng SQLite tích hợp sẵn trong Python stdlib (chế độ `WAL`) và Vector Store cục bộ (`qdrant-client` local / fallback `numpy_local`).
- **Ràng buộc cấu hình cổng:** Mặc định chạy tại `127.0.0.1:8000` (qua `run_chatbot.py`) hoặc cổng `${PORT:-7860}` trong Docker container; tự động phát hiện và cảnh báo nếu cổng đang bị chiếm.

### 2.6 Giả định và phụ thuộc
- Nếu tệp trọng số `checkpoints/struct_hope_sft/best.pt` không tồn tại (ví dụ trên bản clone Git sạch), hệ thống được phép chuyển dự phòng (graceful fallback) sang chế độ mã hóa `local_blake2b_hash` mà không sập server.
- Nếu tệp `checkpoints/unified_zero_llm/heads.pt` tồn tại, 5 biến môi trường `USE_HEAD1_CONTRASTIVE` đến `USE_HEAD5_SPAN` mặc định được bật (`1`).
- Tính năng đăng nhập Google OAuth2 chỉ kích hoạt khi biến môi trường `GOOGLE_CLIENT_ID` được cấu hình.
- Tính năng OCR cho trang PDF dạng ảnh quét chỉ hoạt động khi máy chủ có cài sẵn `pymupdf` và `pytesseract` cục bộ.

---

## 3. Yêu cầu giao diện bên ngoài (External Interface Requirements)

### 3.1 Giao diện người dùng (User Interface)
Ứng dụng cung cấp giao diện Single-Page Application (`webapp/static/index.html`, `styles.css`, `app.js`) theo phong cách ChatGPT / Gemini hiện đại gồm:
- **Màn hình xác thực:** Đăng nhập, đăng ký mới, chọn nhanh 1 trong 3 tài khoản demo (`sinhvien@structhope.vn`, `nghiencuu@structhope.vn`, `giangvien@structhope.vn` — mật khẩu `123456`), tùy chọn đăng nhập Google.
- **Thanh điều hướng & Thanh bên (Sidebar):**
  - Chuyển đổi 2 khu vực chính: **Hỏi-Đáp Tài liệu (`chat`)** và **Đánh giá & Đối chiếu (`benchmark`)**.
  - Danh sách kho tài liệu (tài liệu tích hợp sẵn + tài liệu người dùng tải lên) kèm công tắc bật/tắt phạm vi, nút tải file/thư mục, cập nhật phiên bản, xóa, khôi phục.
  - Lịch sử phiên trò chuyện và danh sách Memory Snapshots.
- **Khu vực Hỏi-Đáp (`chat`):**
  - Chọn chế độ suy luận (`hybrid_sa_cms` / `pure_sa_cms`), cấu hình Hybrid Retrieval.
  - Khung nhập câu hỏi, luồng hiển thị câu trả lời theo thời gian thực (SSE), thẻ nguồn trích dẫn có thể bấm mở Modal xem nguyên văn đoạn tài liệu.
  - Công cụ XAI Oscilloscope và Self-Study cho từng tài liệu.
- **Khu vực Đánh giá (`benchmark`):**
  - Bảng đối chiếu BaselineHOPE vs StructHOPE, biểu đồ hội tụ, cấu hình & chạy đánh giá RAG trên dataset có sẵn hoặc tải lên.

### 3.2 Giao diện phần mềm — Danh mục REST & SSE API (`webapp/server.py`)

| Nhóm | Method & Endpoint | Chức năng |
| :--- | :--- | :--- |
| **Hệ thống & SEO** | `GET /`, `GET /robots.txt`, `GET /sitemap.xml` | Phục vụ giao diện SPA và tệp SEO động. |
| | `GET /api/health`, `GET /api/network/status` | Báo cáo phần cứng (CPU/GPU/VRAM), số tài liệu/chunks, trạng thái Struct-HOPE, 5 Heads, bộ nhớ và trạng thái offline. |
| **Xác thực** | `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout` | Đăng ký, đăng nhập cấp Bearer Token (TTL 7 ngày), đăng xuất. |
| | `GET /api/auth/config`, `POST /api/auth/google` | Kiểm tra cấu hình Google OAuth2 và xác thực tài khoản Google. |
| | `GET /api/auth/me`, `PATCH /api/auth/profile` | Lấy thông tin người dùng hiện tại và cập nhật `display_name`, `bio`, `plan`. |
| **Quản lý Tài liệu** | `GET /api/documents` | Liệt kê toàn bộ tài liệu (built-in + uploaded) và tổng số chunk. |
| | `POST /api/documents/upload`, `POST /api/documents/upload-batch` | Tải lên đồng bộ 1 hoặc nhiều tài liệu (hỗ trợ giữ `relative_paths`). |
| | `POST /api/documents/upload-async` | Tải lên bất đồng bộ ở luồng nền, trả về `job_id`. |
| | `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs/{job_id}/cancel` | Theo dõi tiến độ từng trang PDF/DOCX và hủy tác vụ nạp đang chạy. |
| | `POST /api/documents/{doc_id}/update-version` | Nạp phiên bản mới của tài liệu và lưu sai khác `cms_l3_deltas`. |
| | `PATCH /api/documents/{doc_id}`, `POST /api/documents/batch-toggle` | Bật/tắt 1 hoặc hàng loạt tài liệu trong phạm vi truy xuất. |
| | `DELETE /api/documents/{doc_id}`, `DELETE /api/documents`, `POST /api/documents/restore` | Xóa tài liệu cụ thể, xóa toàn bộ hoặc khôi phục tài liệu tích hợp sẵn. |
| **Hỏi-Đáp & Chứng cứ** | `POST /api/chat` | Hỏi-đáp đồng bộ trả về JSON (`answer`, `citations`, `verification`, `memory_trace`...). |
| | `POST /api/chat/stream` | Hỏi-đáp streaming qua SSE (`text/event-stream`). |
| | `GET /api/evidence/search` | Tìm kiếm nhanh các đoạn chứng cứ phù hợp theo truy vấn `q` và `top_k`. |
| | `GET /api/retrieval/config`, `PATCH /api/retrieval/config` | Xem và tinh chỉnh bật/tắt kênh truy xuất lai & trọng số RRF. |
| **Lịch sử & Snapshot** | `GET /api/history`, `DELETE /api/history` | Truy xuất và xóa lịch sử hội thoại theo người dùng / `conversation_id`. |
| | `GET /api/snapshots`, `POST /api/snapshots`, `POST /api/snapshots/backup` | Liệt kê, tạo mới và sao lưu ảnh chụp trạng thái bộ nhớ SA-CMS. |
| | `POST /api/snapshots/{snapshot_id}/restore`, `DELETE /api/snapshots/{snapshot_id}` | Khôi phục hoặc xóa snapshot bộ nhớ. |
| **XAI & Self-Study** | `GET /api/documents/{doc_id}/oscilloscope` | Trả về dữ liệu XAI Oscilloscope & LSS Heatmap từ tensor Struct-HOPE thực tế. |
| | `GET /api/documents/{doc_id}/self-study`, `POST /api/documents/{doc_id}/self-study/consolidate` | Sinh và củng cố bộ câu hỏi tự học cho tài liệu. |
| **Đánh giá & Benchmark** | `GET /api/benchmark/compare` | Trả về số liệu đối chiếu thực nghiệm BaselineHOPE vs StructHOPE từ `results/`. |
| | `GET /api/rag-eval/meta`, `GET /api/rag-eval/suite/latest`, `POST /api/rag-eval/suite/run` | Metadata cấu hình đánh giá, kết quả suite mới nhất và chạy đánh giá tổng hợp. |
| | `GET/POST/DELETE /api/rag-eval/datasets*`, `GET/POST/DELETE /api/rag-eval/runs*` | Quản lý bộ dữ liệu kiểm thử (tạo tay / tải file JSON-JSONL) và quản lý các lượt chạy đánh giá. |

### 3.3 Giao diện truyền thông
- Giao thức: **HTTP/1.1**, dữ liệu trao đổi định dạng **JSON (UTF-8)** và **Multipart Form-Data** (khi upload tệp).
- Streaming: **Server-Sent Events (`text/event-stream`)** kèm header `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
- Xác thực HTTP: Header `Authorization: Bearer <session_token>`.
- CORS: Cho phép cấu hình `CORSMiddleware` linh hoạt cho frontend.

---

## 4. Yêu cầu chức năng (Functional Requirements)

### FR-01: Quản lý tài khoản và xác thực người dùng
- **FR-01.1:** Hệ thống phải hỗ trợ đăng ký tài khoản mới bằng `username` (chuẩn hóa chữ thường, không trùng lặp) và `password`.
- **FR-01.2:** Mật khẩu phải được băm bằng thuật toán **PBKDF2-HMAC-SHA256** kèm muối ngẫu nhiên trước khi lưu vào bảng `users`; không bao giờ lưu mật khẩu dạng bản rõ.
- **FR-01.3:** Khi khởi động lần đầu, hệ thống tự động khởi tạo idempotent 3 tài khoản demo (`sinhvien@structhope.vn`, `nghiencuu@structhope.vn`, `giangvien@structhope.vn`).
- **FR-01.4:** Đăng nhập thành công phải tạo phiên lưu trong bảng `sessions` có thời hạn mặc định 7 ngày (`ttl_seconds = 604800`) và trả về Bearer Token.
- **FR-01.5:** Người dùng đã đăng nhập có thể xem (`/api/auth/me`), cập nhật hồ sơ (`/api/auth/profile`) và đăng xuất hủy phiên (`/api/auth/logout`).

### FR-02: Nhập liệu, phân tách và quản lý tài liệu
- **FR-02.1:** Hệ thống hỗ trợ tải lên các định dạng: `.pdf`, `.docx`, `.doc`, `.txt`, `.md`, `.json`, `.csv`. Từ chối các định dạng không hỗ trợ kèm mã lỗi HTTP `400`.
- **FR-02.2:** Với `.pdf`, bộ phân tích (`webapp/doc_parser.py`) trích xuất văn bản theo từng trang bằng `pypdf`, tự động bổ trợ bằng `pymupdf` khi trang thiếu text và hỗ trợ fallback OCR cục bộ (`pytesseract`) nếu có, đồng thời tạo báo cáo độ đầy đủ (`total_pages`, `ocr_pages`, `failed_pages`, `warnings`).
- **FR-02.3:** Với tệp văn bản thuần (`.txt`, `.md`, `.csv`, `.json`), hệ thống tự động nhận diện bảng mã (UTF-8-SIG, UTF-8, UTF-16, Windows-1258/1252) để tránh lỗi tiếng Việt.
- **FR-02.4:** Hỗ trợ nạp bất đồng bộ (`/api/documents/upload-async`) ghi tiến độ thực vào bảng `ingestion_jobs` (`queued` → `parsing` → `indexing` → `completed` / `cancelled` / `failed`) và cho phép người dùng hủy giữa chừng.
- **FR-02.5:** Hỗ trợ cập nhật phiên bản tài liệu (`/update-version`), tự động lập chỉ mục lại và ghi nhật ký thay đổi cấu trúc mức L3 vào bảng `cms_l3_deltas`.
- **FR-02.6:** Cho phép bật/tắt trạng thái `enabled` của từng tài liệu hoặc hàng loạt; tài liệu bị tắt **tuyệt đối không được xuất hiện** trong kết quả truy xuất hoặc câu trả lời.

### FR-03: Bộ nhớ phân cấp SA-CMS và Memory Snapshots
- **FR-03.1:** Mỗi tài liệu khi nạp vào phải được phân rã và lưu trữ thành 3 tầng bộ nhớ tài liệu (`webapp/cms_memory.py`):
  - **Level 1 (Segment Memory):** Các đoạn văn bản (chunks), metadata vị trí/trang và vector nhúng 384 chiều.
  - **Level 2 (Section Memory):** Cấu trúc phân cấp đề mục (`section_id`, `parent_section_id`, tóm tắt mục, khái niệm khóa, danh sách `segment_ids`), hỗ trợ phân loại bằng **Head 2 (`StructureClassifierHead`)**.
  - **Level 3 (Document Memory):** Tổng quan tài liệu, chủ đề chính, phạm vi/mục tiêu, kết luận và quan hệ giữa các mục.
- **FR-03.2:** Bộ nhớ tài liệu (L1–L3) phải tách biệt chặt chẽ với Bộ nhớ ngữ cảnh hội thoại & người dùng (`conversation_state`, `user_context_memory`, `episodic_memory`) nhằm tránh nhiễm chéo dữ liệu.
- **FR-03.3:** Hỗ trợ sao lưu (`/api/snapshots/backup`) và khôi phục (`/api/snapshots/{snapshot_id}/restore`) các phiên bản ảnh chụp bộ nhớ.

### FR-04: Truy xuất lai Hybrid Retrieval & Cấu hình động
- **FR-04.1:** Hệ thống triển khai 4 kênh truy xuất độc lập trong `webapp/hybrid_retrieval/`:
  1. `BM25Retriever` (tính điểm TF-IDF / BM25 chuẩn hóa tiếng Việt có dấu & không dấu).
  2. `VectorRetriever` (tìm kiếm tương đồng cosine 384-d từ `LocalVectorStore`).
  3. `KeywordRetriever` (khớp cụm từ chính xác, mã số, thuật ngữ chuyên ngành).
  4. `MetadataRetriever` (khớp tín hiệu cấu trúc: Chương, Mục, Bảng, Hình, tiêu đề tài liệu).
- **FR-04.2:** Kết quả từ các kênh đang bật được hợp nhất bằng `ReciprocalRankFusion` (RRF) và tái xếp hạng bởi `HybridReranker` (có hỗ trợ **Head 4 `DocRouterHead`** để định tuyến đa tài liệu).
- **FR-04.3:** Người dùng có thể xem và cập nhật cấu hình bật/tắt từng kênh cũng như trọng số RRF qua `GET/PATCH /api/retrieval/config`.

### FR-05: Hỏi-Đáp tài liệu, Kiểm chứng chứng cứ 5 mức & Cổng từ chối
- **FR-05.1:** Hệ thống hỗ trợ 2 chế độ hỏi-đáp: `hybrid_sa_cms` (mặc định) và `pure_sa_cms`, qua cả API đồng bộ (`/api/chat`) và streaming SSE (`/api/chat/stream`).
- **FR-05.2:** Trước khi tổng hợp câu trả lời, mọi đoạn ứng viên đều phải đi qua tầng kiểm chứng `EvidenceVerifier` (`webapp/evidence_verifier.py`) kết hợp **Head 3 (`SentenceRefusalHead`)** để phân loại vào 5 mức:
  1. `direct_answer` (trả lời trực tiếp có bằng chứng rõ ràng).
  2. `supporting` (ngữ cảnh bổ trợ cho câu trả lời trực tiếp).
  3. `weak` (mức liên quan thấp / chỉ trùng từ khóa rời rạc).
  4. `irrelevant` (lạc đề, chỉ là mục lục/nhiễu, hoặc ngoài danh sách tài liệu được phép).
  5. `contradictory` (mâu thuẫn số liệu/đơn vị/cực tính quy định với bằng chứng khác).
- **FR-05.3 (Cổng chống bịa thông tin — Refusal Gate):** Nếu không có đoạn nào đạt mức `direct_answer`, hệ thống phải dừng tổng hợp và trả về đúng thông điệp từ chối chuẩn:
  > *"Không tìm thấy nội dung đủ căn cứ để trả lời câu hỏi này trong các tài liệu hiện đang hoạt động."*
- **FR-05.4:** Khi có đủ chứng cứ, `StructuredExtractiveSynthesizer` kết hợp **Head 5 (`AnswerSpanHead`)** tổng hợp câu trả lời có cấu trúc rõ ràng, đính kèm danh sách `citations` (tên tài liệu, mục/trang, đoạn trích dẫn gốc).

#### Sơ đồ tuần tự luồng xử lý Hỏi-Đáp (`POST /api/chat` / `/api/chat/stream`)

```mermaid
sequenceDiagram
    actor User as Người dùng (Browser)
    participant API as FastAPI Server
    participant RAG as DocumentRAGEngine
    participant CMS as SA-CMS & ContextResolver
    participant HR as HybridRetrieval + Struct-HOPE (H1, H4)
    participant EV as EvidenceVerifier (H3)
    participant SY as Synthesizer (H5)
    participant DB as SQLite L0

    User->>API: POST /api/chat/stream {query, mode, active_doc_ids}
    API->>DB: Xác thực Bearer Token & lấy conversation_state
    API->>RAG: answer_query(query, mode, user_context)
    RAG->>CMS: Phân tích truy vấn, giải đại từ & hợp nhất ngữ cảnh
    RAG->>HR: Truy xuất BM25 + Vector(Struct-HOPE+H1) + Keyword + Metadata
    HR-->>RAG: Top-K ứng viên sau RRF + DocRouter(H4) + Reranker
    RAG->>EV: Kiểm chứng chứng cứ 5 mức + Refusal Gate (H3)
    alt Không có đoạn đạt direct_answer
        EV-->>RAG: Refusal triggered
        RAG-->>API: Trả về thông điệp từ chối chuẩn
    else Có chứng cứ direct_answer
        EV-->>RAG: Danh sách chứng cứ đã kiểm chứng
        RAG->>SY: Tổng hợp câu trả lời trích xuất + Span Selection (H5)
        SY-->>RAG: Câu trả lời có cấu trúc + Citations
        RAG-->>API: Stream kết quả (SSE) + Metadata
    end
    API->>DB: Lưu chat_history, cập nhật conversation_state & episodic_memory
    API-->>User: Hiển thị câu trả lời & nguồn trích dẫn
```

### FR-06: Lõi suy luận AI nội bộ (`Struct-HOPE` + `5 Unified Heads`)
- **FR-06.1:** Bộ mã hóa `StructHopeHomegrownEncoder` (`webapp/neural_encoder.py`) nạp lười (lazy singleton) mô hình `StructHOPE` (~15.16M tham số: `vocab_size=8192`, `d_model=384`, `n_heads=6`, `n_layers=6`) cùng tokenizer BPE `bpe_8k_struct.json`, trích xuất vector ẩn 384-d (mean-pooling FP32, chuẩn hóa L2) và dung hợp với vector hash cục bộ theo hệ số `alpha = 0.35`.
- **FR-06.2:** Khi `checkpoints/unified_zero_llm/heads.pt` hiện diện, hệ thống kích hoạt 5 đầu mạng độc lập có thể bật/tắt qua biến môi trường (`USE_HEAD1_CONTRASTIVE` … `USE_HEAD5_SPAN`).
- **FR-06.3:** Nếu không tìm thấy `checkpoints/struct_hope_sft/best.pt`, `LocalVectorStore` tự động chuyển về `embed_backend="hash"` và ghi nhận lý do vào `embed_fallback_reason` để hệ thống vẫn vận hành bình thường.

### FR-07: Giải thích XAI Oscilloscope & Self-Study tài liệu
- **FR-07.1:** Endpoint `GET /api/documents/{doc_id}/oscilloscope` chạy forward thực tế qua `StructHopeNeuralBridge` để trả về phân bố năng lượng bộ nhớ theo tầng (`fast` / `mid` / `low`) và bản đồ nhiệt cấu trúc cho tối đa `max_blocks` khối văn bản.
- **FR-07.2:** Hệ thống cho phép sinh danh sách câu hỏi tự học (`GET /self-study`) và thực hiện củng cố bộ nhớ (`POST /self-study/consolidate`) cho từng tài liệu.

### FR-08: Lịch sử hội thoại và Bộ nhớ ngữ cảnh
- **FR-08.1:** Lưu trữ toàn bộ lượt hỏi-đáp (`user` / `assistant`), chế độ chạy, danh sách `citations_json` và `snapshot_id` vào bảng `chat_history`.
- **FR-08.2:** Hỗ trợ lọc lịch sử theo `conversation_id`, xóa lịch sử theo phiên hoặc toàn bộ, đồng thời duy trì trạng thái chủ đề & thực thể đang trao đổi (`conversation_state`, `user_context_memory`, `episodic_memory`).

### FR-09: Đánh giá RAG & Bảng điều khiển so sánh thực nghiệm
- **FR-09.1:** Endpoint `GET /api/benchmark/compare` đọc trực tiếp dữ liệu thật từ thư mục `results/` (`baseline_hope_train_log.jsonl`, `struct_hope_train_log.jsonl`, `struct_hope_eval_comparison.json`, `struct_hope_multidoc_longctx_eval.json`, `ablation_*.jsonl`) để dựng bảng so sánh BaselineHOPE vs StructHOPE mà không tạo số liệu giả.
- **FR-09.2:** Module `RAGEvalManager` (`webapp/rag_eval.py`) cho phép thêm mới/tải lên bộ dữ liệu kiểm thử dạng JSON/JSONL, chạy đánh giá so sánh giữa các profile cấu hình và lưu trữ/xem lại/xóa từng lượt chạy (`runs`).

---

## 5. Yêu cầu dữ liệu & Lược đồ CSDL (Data Requirements)

### 5.1 Lược đồ cơ sở dữ liệu quan hệ SQLite Level-0 (`webapp/data/storage_l0.sqlite3`)

```mermaid
erDiagram
    users ||--o{ sessions : "has"
    users ||--o{ chat_history : "owns"
    users ||--o{ memory_snapshots : "creates"

    users {
        INTEGER id PK
        TEXT username UK
        TEXT password_hash
        REAL created_at
        TEXT display_name
        TEXT bio
        TEXT plan
    }
    sessions {
        TEXT token PK
        INTEGER user_id FK
        REAL created_at
        REAL expires_at
    }
    chat_history {
        INTEGER id PK
        INTEGER user_id FK
        TEXT conversation_id
        TEXT role
        TEXT mode
        TEXT content
        TEXT citations_json
        TEXT snapshot_id
        REAL created_at
    }
    memory_snapshots {
        TEXT snapshot_id PK
        INTEGER user_id FK
        TEXT doc_id
        TEXT doc_name
        INTEGER version
        TEXT mem_path
        TEXT model_arch
        INTEGER tokens_ingested
        TEXT note
        REAL created_at
    }
    conversation_state {
        TEXT user_key PK
        TEXT conversation_id PK
        TEXT active_topic
        TEXT entities_json
        TEXT last_intent
        REAL updated_at
    }
    user_context_memory {
        TEXT user_key PK
        TEXT active_goal
        TEXT interested_topics_json
        TEXT working_terms_json
        TEXT active_doc_ids_json
        REAL updated_at
    }
    episodic_memory {
        TEXT user_key PK
        TEXT doc_id PK
        TEXT section_id PK
        TEXT section_name
        REAL ema_weight
        INTEGER hit_count
        REAL updated_at
    }
    cms_l3_deltas {
        INTEGER id PK
        TEXT doc_id
        TEXT doc_name
        INTEGER from_version
        INTEGER to_version
        TEXT delta_json
        REAL created_at
    }
    ingestion_jobs {
        TEXT job_id PK
        TEXT filename
        TEXT status
        TEXT stage
        INTEGER progress_pct
        INTEGER total_pages
        INTEGER processed_pages
        TEXT failed_pages_json
        TEXT ocr_pages_json
        TEXT warnings_json
        TEXT error
        TEXT doc_id
        REAL created_at
        REAL updated_at
    }
```

### 5.2 Kho lưu trữ Vector & Tệp tĩnh
- **Vector Index (`webapp/data/vectors_local_struct_hope/`):** Lưu 3 tệp `ids.json`, `meta.json`, `vectors.npy` (vector float32 384 chiều), hỗ trợ backend tự động theo thứ tự ưu tiên: `qdrant_local` → `chromadb` → `numpy_local`.
- **Tệp người dùng tải lên (`webapp/uploads/`):** Lưu bản gốc tài liệu để nạp lại bền vững sau khi khởi động lại server.
- **Trọng số & Tokenizer:** `checkpoints/struct_hope_sft/best.pt` (~171 MB), `checkpoints/unified_zero_llm/heads.pt` (~8.5 MB), `data/struct_hope_bin/bpe_8k_struct.json` (~574 KB).

---

## 6. Yêu cầu phi chức năng (Non-Functional Requirements)

### 6.1 Hiệu năng và Tài nguyên (Performance)
- **NFR-01 (Kiểm soát đồng thời):** Giới hạn tối đa 2 tác vụ nặng đồng thời (`_HEAVY_SEM = asyncio.Semaphore(2)`) và 2 luồng nạp tài liệu nền (`_INGEST_POOL`, `max_workers=2`) để tránh nghẽn CPU/RAM.
- **NFR-02 (Tối ưu bộ nhớ suy luận):** Hỗ trợ suy luận FP16 AMP trên CUDA (tự động chuyển FP32 nếu phát hiện giá trị không hữu hạn `NaN/Inf`) và chạy ổn định trong giới hạn 2 GB RAM container / 4 GB VRAM GPU.
- **NFR-03 (Phản hồi mượt mà):** Tác vụ nạp tài liệu dài không chặn giao diện nhờ API bất đồng bộ `/upload-async`; câu trả lời hiển thị tức thì qua luồng SSE `/api/chat/stream`.

### 6.2 Bảo mật và Quyền riêng tư (Security & Privacy)
- **NFR-04 (Air-Gapped 100% Offline):** Không gửi nội dung tài liệu hay câu hỏi của người dùng ra bất kỳ máy chủ AI bên ngoài nào (đáp ứng yêu cầu bảo mật dữ liệu nội bộ / NĐ 13/2023/NĐ-CP).
- **NFR-05 (Quyền được xóa — Right-to-Forget):** Khi người dùng xóa tài liệu (`DELETE /api/documents/{doc_id}`), tệp gốc, các chunk bộ nhớ SA-CMS và vector tương ứng phải bị loại bỏ khỏi phạm vi truy xuất.
- **NFR-06 (Bảo mật xác thực):** Mật khẩu băm bằng PBKDF2-HMAC-SHA256; phiên làm việc có thời hạn và khóa ngoại `ON DELETE CASCADE`; container Docker chạy dưới quyền người dùng không phải root (`USER appuser`, UID 1000).

### 6.3 Độ tin cậy và Khả năng chịu lỗi (Reliability)
- **NFR-07 (An toàn CSDL đa luồng):** SQLite bật `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout=15000` và `PRAGMA foreign_keys=ON` để giảm thiểu lỗi khóa file khi có nhiều yêu cầu đồng thời.
- **NFR-08 (Chống bịa thông tin):** Hệ thống ưu tiên từ chối an toàn thay vì ghép nội dung không liên quan khi điểm kiểm chứng không đạt `direct_answer`.
- **NFR-09 (Dự phòng khi thiếu checkpoint):** Hệ thống vẫn khởi động và trả lời được ngay cả khi thiếu `best.pt` hoặc thiếu tài liệu mẫu bổ sung.

### 6.4 Khả năng bảo trì và Triển khai (Maintainability & Portability)
- **NFR-10 (Kiến trúc mô-đun):** Tách biệt rõ ràng giữa lõi học sâu (`src/`), tầng truy xuất lai (`webapp/hybrid_retrieval/`), tầng bộ nhớ (`cms_memory.py`), tầng kiểm chứng (`evidence_verifier.py`), tầng tổng hợp (`synthesizer.py`) và tầng web (`server.py`).
- **NFR-11 (Cấu hình qua biến môi trường):** Hỗ trợ điều khiển linh hoạt bằng biến môi trường (`EMBED_BACKEND`, `EMBED_DEVICE`, `USE_HEAD1_CONTRASTIVE` … `USE_HEAD5_SPAN`, `STRUCT_HOPE_CKPT`, `UNIFIED_HEADS_CKPT`, `GOOGLE_CLIENT_ID`, `PORT`).
- **NFR-12 (Đóng gói container):** Hỗ trợ build và chạy ngay bằng `Dockerfile` (tương thích Hugging Face Spaces và Google Cloud Run).

---

## 7. Ma trận truy vết và Tiêu chí nghiệm thu (Acceptance Criteria)

| Mã tiêu chí | Yêu cầu liên kết | Kịch bản kiểm thử nghiệm thu | Kết quả mong đợi |
| :--- | :--- | :--- | :--- |
| **AC-01** | FR-06, NFR-11 | Chạy `python run_chatbot.py` và gọi `GET /api/health` | Trả về `200 OK`, `neural_bridge.available = true`, 5 Unified Heads (`H1–H5`) đều `true`. |
| **AC-02** | FR-01, NFR-06 | Đăng ký mới hoặc đăng nhập bằng `sinhvien@structhope.vn` / `123456` | Trả về `200 OK` kèm `token`; gọi `GET /api/auth/me` với Bearer Token trả đúng hồ sơ. |
| **AC-03** | FR-02, NFR-03 | Tải lên file `.pdf` / `.docx` qua `POST /api/documents/upload-async` | Nhận `job_id`, trạng thái chuyển đến `completed`, tài liệu xuất hiện trong `GET /api/documents`. |
| **AC-04** | FR-04, FR-05 | Gửi câu hỏi có thông tin trong tài liệu qua `POST /api/chat` (`mode=hybrid_sa_cms`) | Trả về `200 OK`, câu trả lời đúng nội dung kèm danh sách `citations` không rỗng. |
| **AC-05** | FR-05.3, NFR-08 | Gửi câu hỏi hoàn toàn ngoài phạm vi tài liệu đang bật | Hệ thống kích hoạt Refusal Gate và trả về thông điệp từ chối chuẩn, không bịa thông tin. |
| **AC-06** | FR-02.6, NFR-05 | Tắt hoặc xóa một tài liệu rồi hỏi lại thông tin chỉ có trong tài liệu đó | Tài liệu đã tắt/xóa không còn xuất hiện trong nguồn trích dẫn hoặc câu trả lời. |
| **AC-07** | FR-03.3, FR-07 | Gọi `GET /api/documents/{doc_id}/oscilloscope` và tạo/khôi phục snapshot | Trả về `200 OK`, dữ liệu năng lượng tầng bộ nhớ hợp lệ, snapshot lưu bền vững trong SQLite. |
| **AC-08** | FR-09 | Gọi `GET /api/benchmark/compare`, `GET /api/rag-eval/meta`, `GET /api/rag-eval/suite/latest` | Tất cả trả về `200 OK` với số liệu thật đọc từ `results/`. |
