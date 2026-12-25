# Hướng dẫn Deploy Web Chatbot (100% Homegrown Zero-LLM) & Lên Google Search

Hệ thống chạy hoàn toàn bằng **mô hình tự huấn luyện nội bộ** (`Struct-HOPE` `15.16M` tại `checkpoints/struct_hope_sft/best.pt` + `UnifiedZeroLLMHeads` `1.77 MB` tại `checkpoints/unified_zero_llm/heads.pt`), **không tải bất kỳ model AI nào từ HuggingFace, không dùng `transformers`, không gọi API LLM ngoài**.

> **Lưu ý:** Vercel Serverless giới hạn bundle 250 MB nên không chạy được PyTorch; hãy dùng container Docker miễn phí/chi phí thấp theo 1 trong 2 cách dưới đây.

---

## Bước 0 — Chạy thử Docker cục bộ (tùy chọn)

```bash
docker build -t struct-hope-docqa .
docker run --rm -p 7860:7860 struct-hope-docqa
```
Mở `http://localhost:7860`, kiểm tra `/robots.txt` và `/sitemap.xml` đều trả `200 OK`.

---

## Cách 1 (Khuyên dùng cho Demo / Bảo vệ — Miễn phí 16 GB RAM): Hugging Face Spaces (Docker)

1. Tạo Space mới trên Hugging Face chọn **SDK = Docker** (gói CPU Basic miễn phí: 2 vCPU, 16 GB RAM).
2. Trong file `README.md` của Space (YAML frontmatter), đặt `app_port: 7860`.
3. Push mã nguồn kèm `Dockerfile`, `.dockerignore`, `checkpoints/struct_hope_sft/best.pt`, `data/struct_hope_bin/bpe_8k_struct.json`, và `checkpoints/unified_zero_llm/heads.pt` (dùng Git LFS cho file `best.pt` 175 MB).
4. Hugging Face tự build & cấp URL HTTPS công khai (`https://<user>-<space>.hf.space`).

---

## Cách 2 (Tên miền riêng / Production): Google Cloud Run

```bash
gcloud run deploy struct-hope-docqa \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --port 7860 \
  --set-env-vars EMBED_BACKEND=struct_hope,EMBED_DEVICE=cpu,USE_HEAD2_STRUCTURE=1,USE_HEAD3_RERANK_REFUSAL=1
```

*(Tùy chọn bật đăng nhập Google: truyền thêm `GOOGLE_CLIENT_ID=...` và gắn Custom Domain trong Cloud Run.)*

---

## Bước 3 — Đưa Web lên Google Search (SEO đã tích hợp sẵn)

Hệ thống đã có sẵn:
- Meta description, OpenGraph, Canonical & JSON-LD `SoftwareApplication` trong `webapp/static/index.html`
- Route động `GET /robots.txt` và `GET /sitemap.xml` trong `webapp/server.py`

Thao tác trên **Google Search Console** (`https://search.google.com/search-console`):
1. Thêm **Property** (URL prefix `https://<domain-cua-ban>`).
2. Xác minh quyền sở hữu (HTML tag hoặc DNS TXT nếu dùng tên miền riêng).
3. Vào mục **Sitemaps** → gửi `https://<domain-cua-ban>/sitemap.xml` → dùng **URL Inspection** bấm **Request Indexing** cho trang chủ `/`.
