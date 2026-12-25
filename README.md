# Struct-HOPE DocChat — Homegrown AI v3.0 (100% Zero-LLM Offline Document Q&A)

Hệ thống hỏi đáp tài liệu tiếng Việt & song ngữ ngoại tuyến (**100% Homegrown, 0% LLM ngoài, 0% trọng số pre-trained bên thứ ba**), xây dựng trên nền tảng lý thuyết **Nested Learning** (Behrouz et al., Google Research / NeurIPS 2025 — [`docs/references/2512.24695v1.pdf`](docs/references/2512.24695v1.pdf)) cùng các mở rộng tự thiết kế và tự huấn luyện của nhóm: **`Struct-HOPE`**, **`SA-CMS`**, và **5 đầu mạng đa nhiệm PyTorch (`Homegrown AI v3.0`)**.

---

## Điểm Nổi Bật & Kết Quả Thực Đo (`Homegrown AI v3.0`)

| Hạng mục | Bản gốc Legacy RAG | **Homegrown AI v3.0 (5 Heads)** | Chênh lệch |
| :--- | ---: | ---: | ---: |
| **Pass Rate gộp (114 câu / 69 file)** *(chỉ số chính)* | `56.14%` | **`74.56%`** *(chấm chặt Yes/No phụ: `69.30%`)* | **`+18.42 pp`** |
| ↳ **VI-RAG 6-Bucket Gold (36 câu TV / 5 file)** | `80.56%` | **`100.00%`** (`36/36`, `0` lỗi) | **`+19.44 pp`** |
| ↳ **VN SA-CMS Structured QA (18 câu TV / 4 file)** | `100.00%` | **`100.00%`** (`18/18`, `0` lỗi) | Giữ tuyệt đối |
| ↳ **HotpotQA Multi-File (60 câu EN / 60 file)** | `28.33%` | **`51.67%`** *(91.2% trần oracle `56.67%`; Yes/No: `0/6`)* | **`+23.34 pp`** |
| **Recall@5 / MRR (102 câu có nhãn)** | `88.24%` | **`99.02%`** (`101/102`) | **`+10.78 pp`** |
| **Required Fact Recall** | `49.76%` | **`67.36%`** | **`+17.60 pp`** |
| **Refusal-F1 (Chống bịa ngoài tài liệu)** | `62.86%` | **`96.00%`** (`0` missed refusal, `1` false refusal) | **`+33.14 pp`** |
| **Cross-Doc Leakage (Trộn nhầm file)** | `0.00%` | **`0.00%`** | Tuyệt đối sạch |
| **Độ trễ p50 / p95 (GTX 1650 Ti 4 GB)** | `78.53 / 120.99 ms` | **`299.38 / 417.32 ms`** *(`-26.6%` / `-53.4%` vs v2.5)* | Đánh đổi neural |

*Nguồn số liệu xác thực 100% từ đĩa: [`results/rag_all_datasets_comparison.json`](results/rag_all_datasets_comparison.json), [`results/struct_hope_eval_tables.md`](results/struct_hope_eval_tables.md), [`.research/heads_train_log.json`](.research/heads_train_log.json).*

### Minh Bạch Nguồn Gốc Học Thuật (Strict Provenance)

| Lớp | Thành phần | Nguồn gốc | Quy mô & Vai trò |
| :--- | :--- | :--- | :--- |
| **Lý thuyết gốc** | **Nested Learning / CMS / HOPE** | Behrouz et al., NeurIPS 2025 (`arXiv:2512.24695v1`) | Cơ sở lý thuyết & mô hình đối chứng `baseline_hope` |
| **Backbone tự train** | **`Struct-HOPE`** (`ST-CMS` + `Dual-Scale DGD` + `per_stream_cms`) | Nhóm tự thiết kế & train từ đầu (`100M` tokens seen = 5 epochs × 20M corpus + SFT) | `~15.16M` params (`Val PPL 27.672` vs `27.946`; SFT QA F1 `13.86%` vs `11.64%`), đóng băng làm encoder (`74.78 MB` VRAM) |
| **Bộ nhớ tài liệu** | **`SA-CMS`** (Structure-Aligned CMS) | Nhóm tự thiết kế | Cây mục 9 tầng (`ancestor_ids`), đọc số mục `word/numbering.xml`, hỏi làm rõ khi trùng tên mục, gắn nhãn miền/phiên bản Level-3 |
| **5 Heads đa nhiệm** | **`UnifiedZeroLLMHeads`** (`H1` Contrastive, `H2` Structure, `H3` SentenceRefusal, `H4` DocRouter `K=20`, `H5` `AnswerSpanHead`) | Nhóm tự thiết kế & train 3 seeds (`42, 123, 2026`, `0` rò rỉ dữ liệu) | **`2,179,376`** params (**`8.34 MB`**, Peak VRAM train `612.62 MB`), bảo vệ luồng chính PyTorch Windows (`webapp/torch_guard.py`) |

---

## Tài Liệu & Báo Cáo NCKH / ĐACN

* **Báo cáo tổng kết kỹ thuật (Markdown):** [`docs/paper/NCKH_UNIFIED_ZERO_LLM_REPORT.md`](docs/paper/NCKH_UNIFIED_ZERO_LLM_REPORT.md)
* **Bài báo hội nghị (LaTeX IEEE):** [`docs/paper/main.tex`](docs/paper/main.tex) & [`docs/paper/refs.bib`](docs/paper/refs.bib)
* **Báo cáo đối chứng bảo vệ (Word `.docx`):** [`docs/paper/SO_SANH_MO_HINH_GOC_VS_HOMEGROWN_AI_V2.docx`](docs/paper/SO_SANH_MO_HINH_GOC_VS_HOMEGROWN_AI_V2.docx)
* **Hướng dẫn triển khai Docker / Web:** [`docs/DEPLOY_GUIDE.md`](docs/DEPLOY_GUIDE.md)
* **Hướng dẫn chuẩn bị dữ liệu VI-QA:** [`docs/TRAINING_VI_QA_GUIDE.md`](docs/TRAINING_VI_QA_GUIDE.md)
* **Đối chiếu phương trình bài báo gốc:** [`docs/PAPER_EQUATION_MAPPING.md`](docs/PAPER_EQUATION_MAPPING.md) & [`docs/PAPER_COMPLETE_REPORT.md`](docs/PAPER_COMPLETE_REPORT.md)

---

## Cài Đặt & Chạy Nhanh

### 1. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 2. Chạy Ứng Dụng Web Chatbot & Dashboard (Homegrown AI v3.0 — 5 Heads)
```powershell
python run_chatbot.py
# Mở trình duyệt tại http://127.0.0.1:8000
```
`run_chatbot.py` tự kích hoạt `EMBED_BACKEND=struct_hope` và đủ 5 đầu mạng (`USE_HEAD1..5=1`), tự kiểm tra cổng bận và bảo vệ luồng chính PyTorch trên Windows.

### 3. Chạy Bộ Kiểm Thử Tự Động (`pytest`)
```powershell
python -m pytest -q tests/test_stream_cms.py tests/test_pdf_and_polarity.py tests/test_section_tree_memory.py tests/test_hierarchy_scoping.py tests/test_doc_parser.py tests/test_core_requirements.py tests/test_unified_heads_v2.py tests/test_rag_eval.py
```

### 4. Tái Lập Thực Nghiệm Bài Báo Gốc `Nested Learning` (`run_paper.py`)
```powershell
# Chế độ menu tương tác hoặc chạy CLI đầy đủ 9 nhóm thực nghiệm (Eq. 29–121, Table 1–6, Fig. 4–12)
python run_paper.py
python run_paper.py --preset small_gpu --experiment all --resume
python run_paper.py --preset paper_exact --experiment inspect
python -m pytest tests/test_paper_equations.py -v
```
*(Trạng thái huấn luyện và bàn giao tự động lưu vào `results/training_state.json`, `checkpoints/<preset>/`, và [`results/AI_HANDOFF_REPORT.md`](results/AI_HANDOFF_REPORT.md).)*

---

## Cấu Trúc Dự Án

```text
├── run_chatbot.py                           # Khởi chạy Web UI Struct-HOPE DocChat + Dashboard 5-Head
├── run_paper.py                             # CLI tái lập đầy đủ bài báo gốc Nested Learning (Eq. 29–121)
├── requirements.txt / Dockerfile            # Phụ thuộc & đóng gói triển khai ngoại tuyến
├── docs/
│   ├── paper/                               # 3 bản báo cáo đồng bộ v3.0 (MD, LaTeX IEEE, Word DOCX)
│   ├── references/                          # Bài báo gốc 2512.24695v1.pdf & paper_text.txt
│   ├── DEPLOY_GUIDE.md / TRAINING_VI_QA_GUIDE.md
│   └── PAPER_COMPLETE_REPORT.md / PAPER_EQUATION_MAPPING.md
├── src/
│   ├── struct_hope/                         # Backbone Struct-HOPE (ST-CMS, Dual-Scale DGD, BPE 8K, Trainer)
│   └── unified_encoder/                     # 5 Multi-Task Heads v3.0 (H1–H5), Dataset Builder & LRU Runtime
├── webapp/
│   ├── server.py                            # FastAPI + SSE Chat, Auth, Upload, Dashboard & Parity Audit
│   ├── rag_engine.py / cms_memory.py        # SA-CMS 3 tầng (ancestor_ids 9 cấp) & bộ điều phối RAG
│   ├── doc_parser.py / section_pipeline.py  # Parser PDF/DOCX (word/numbering.xml), Section Router & OOS Guard
│   ├── hybrid_retrieval/                    # Truy hồi lai 4 kênh (Keyword + BM25 + Vector + Metadata + RRF)
│   ├── evidence_verifier.py / synthesizer.py# Xác minh bằng chứng 5 mức, Head 3/5 span & tổng hợp nguyên văn
│   ├── neural_encoder.py / torch_guard.py   # StructHopeHomegrownEncoder & bảo vệ luồng chính Windows PyTorch
│   ├── rag_eval.py                          # Bộ đánh giá đa tập + chỉ số phụ Yes/No (binary_accuracy)
│   └── static/                              # Giao diện Chat & Dashboard 5-Head (HTML/CSS/JS)
├── nested_learning/                         # Tái lập đầy đủ Optimizers (DGD, DMGD, Muon, M3), CMS, Titans & HOPE
├── scripts/                                 # Script dựng corpus zero-leakage, train Struct-HOPE/SFT & eval
├── checkpoints/                             # Trọng số tự huấn luyện (`heads.pt` 8.34 MB; `.pt` lớn nằm cục bộ)
├── results/                                 # Bảng đối chứng, log đo thực tế & AI_HANDOFF_REPORT.md
└── tests/                                   # Bộ kiểm thử tự động (Hierarchy, CMS, PDF/Polarity, 5 Heads, RAG Eval)
```
