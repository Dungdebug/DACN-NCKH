# AI & Developer Handoff Report — Nested Learning (`arXiv:2512.24695v1`)

> **Chính sách dữ liệu:** 100% số liệu thực chạy trực tiếp trên 7 bộ dataset HuggingFace chính thức (`TinyStories`, `FineWeb-Edu`, `WikiText-2`, `QASPER`, `BABILong`, `SQuAD`, `DBpedia-14`) & các chuẩn toán học của bài báo — **KHÔNG ảo hóa / KHÔNG dùng văn bản giả lập**.
> Báo cáo tự động cập nhật sau mỗi giai đoạn cho người sau hoặc phiên AI tiếp theo.

- **Cập nhật lần cuối:** `2026-12-07 13:55:03`
- **Preset hiện tại:** `small_gpu`
- **Tiến độ tổng thể (small_gpu):** **10/10 giai đoạn hoàn tất (100.0%)** (Đang chạy: 0 | Chờ: 0 | Lỗi: 0)
- **Phân chia phần cứng thực tế:** CPU `14 nhân / 20 luồng` (`15.71 GB RAM`) + GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (`4.0 GB VRAM`, PyTorch `2.14.1+cu126`)
- **Trạng thái kiểm thử (`pytest`):** `passed` — 15/15 tests passed (Pre-training CPU/GPU Hardware Scanner, ComputeScheduler, 7 real HF datasets & all paper equations)

## 1. Phân Chia Công Việc Thực Tế Giữa CPU và GPU

| Bộ xử lý | Nhiệm vụ đảm nhận |
| :--- | :--- |
| **CPU (Đa luồng + Pinned RAM)** | Async HF dataset streaming (TinyStories, FineWeb-Edu, WikiText-2, QASPER, BABILong, SQuAD, DBpedia-14) • BPE tokenization, sequence packing & pinned-memory DMA staging • Low-dimensional math benchmarks (Fig. 4 2D curvature, §4.3 16-dim orthogonal tasks) • Atomic JSON/Checkpoint/AI_HANDOFF_REPORT.md I/O |
| **GPU (CUDA + TF32)** | HOPE & Baseline LM real pre-training + WikiText-2 evaluation (with TF32 + non_blocking DMA) • SmolLM2-135M + Multi-level CMS online gradient adaptation (QASPER, SQuAD, BABILong) • SmolLM2-135M real DBpedia-14 embedding extraction & continual learning • Real-text 8-variant Table 6 Ablations, Table 5 Formal Languages, Table 4 MAD, Fig. 10-12 • Live autoregressive inference from saved checkpoint (.pt) |

## 2. Trạng Thái 10 Giai Đoạn Huấn Luyện & Thực Nghiệm Thực Tế

| # | Stage ID | Phân bổ CPU/GPU | Trạng thái | Thời gian | Peak VRAM / RAM | Kết quả đo thực tế |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `real_pretrain_table2` | CPU (Stream/BPE/Pin) + GPU (Train/Eval) | ✅ DONE | 459.4s | 1276.3 MB / 1698.7 MB | HOPE Holdout PPL 51672.577->385.74 (Tr=492.719); WikiText-2=3456.148 (Tr=3360.437); 489.7 tok/s |
| 2 | `live_checkpoint_action` | GPU (RTX 3050 Inference) | ✅ DONE | 15.8s | 547.6 MB / 1716.1 MB | Reloaded ckpt step 160: WikiText-2 PPL=3724.698, Gen=6.7 tok/s |
| 3 | `real_context_ppl_fig10` | CPU (Prep) + GPU (Eval) | ✅ DONE | 2.87s | 1126.6 MB / 1745.1 MB | Real WikiText-2 Context PPL HOPE={'ctx=32': 3572.22, 'ctx=64': 3880.642, 'ctx=128': 4190.595, 'ctx=256': 84496.408} |
| 4 | `real_ablations_table6` | GPU (RTX 3050 Training) | ✅ DONE | 135.23s | 682.2 MB / 1722.2 MB | 8 real-text variants done; Full HOPE Holdout PPL=544.851, WikiText-2 PPL=6662.009 |
| 5 | `real_qasper_cms_fig7` | CPU (Parquet Stream) + GPU (SmolLM2-135M + CMS) | ✅ DONE | 624.62s | 2374.6 MB / 2260.8 MB | 10 real QASPER CMS configs done; Best PPL=20.108 (L=2, F=256) |
| 6 | `real_squad_babilong` | CPU (Async Stream) + GPU (SmolLM2-135M + CMS) | ✅ DONE | 453.01s | 1768.3 MB / 2236.9 MB | Real SQuAD target_prob: HOPE-CMS=0.02631 vs ICL=0.02631; BABILong 0k/1k/2k done |
| 7 | `real_dbpedia_cl_fig6` | CPU (Stream) + GPU (SmolLM2 Embed & CMS) | ✅ DONE | 45.7s | 726.6 MB / 1895.3 MB | Real DBpedia-14 (14 cls): ICL=26.79%, EWC=15.18%, InCA=75.89%, HOPE-CMS=71.43% |
| 8 | `optimizers_cpu_gpu` | CPU (Fig.4/§4.3) + GPU (Fig.11/Fig.12) | ✅ DONE | 21.86s | 736.3 MB / 1927.7 MB | CPU Fig4+§4.3 done; GPU Fig11 M3=0.0022; Real LM M3=139.984ms (5486.3 tok/s) |
| 9 | `formal_languages_table5` | GPU (RTX 3050 Training) | ✅ DONE | 331.41s | 107.8 MB / 1436.1 MB | 6 formal languages x 5 models done; HOPE Parity Bin0=62.76% Bin1=58.28% |
| 10 | `mad_benchmark_table4` | GPU (RTX 3050 Training) | ✅ DONE | 70.68s | 79.5 MB / 1439.3 MB | 5 MAD algorithmic tasks x 4 models done; HOPE Mem=100.0% |

## 3. Model Checkpoints Thực Tế Đã Lưu (Training → Action)

| Tên Checkpoint | Đường dẫn | Step | Dung lượng | Trạng thái | Chỉ số thực đo | Lưu lúc |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `hope_lm_real_latest` | `checkpoints/small_gpu/hope_lm_real_latest.pt` | 160/160 | 165.65 MB | ✅ Ready | holdout_ppl=385.74, wikitext2_ppl=3456.148, tok_per_sec=506.2 | 2026-12-07 13:13:10 |
| `hope_lm_real_best` | `checkpoints/small_gpu/hope_lm_real_best.pt` | 160/160 | 165.65 MB | ✅ Ready | best_holdout_ppl=385.74, wikitext2_ppl=3456.148 | 2026-12-07 13:13:10 |
| `transformer_real_best` | `checkpoints/small_gpu/transformer_real_best.pt` | 160/160 | 42.77 MB | ✅ Ready | holdout_ppl=492.719, wikitext2_ppl=3360.437 | 2026-12-07 13:13:25 |

## 4. Các Hạng Mục Mã Nguồn Đã Hoàn Thiện (Do Not Redo)

- **Core Expressive Optimizers:** DeltaGD (Eq. 56–57, App. C), Preconditioned & Delta Momentum (Eq. 46–49), FeatureMapMomentum (Eq. 51), DMGD + Newton-Schulz (Eq. 50 & 52), Muon (Eq. 42), AdaMuon (Fig. 12), and M3 (Alg. 1, Eq. 75). (`nested_learning/optimizers/{dgd.py, momentum_variants.py, m3.py}`)
- **Continuum Memory System (CMS):** Sequential (Eq. 70/73), Exact Chunk-Accumulated Eq. 71, Nested (Eq. 72), Independent (Eq. 74), and Section 7.3 Pre-trained SwiGLU Ad-hoc Level Stacking (bit-exact at eta=0). (`nested_learning/cms/{blocks.py, continuum_memory.py}, nested_learning/hope/pretrained.py`)
- **Deep Self-Referential Titans, HOPE & Baselines:** 6 self-modifying 2-layer MLP memories, Conv1d(k=4), L2 q/k norm, dual-chunk accumulation (Eq. 90), linear memory forms (Eq. 92–93), HOPE/Hope-Attention, and baselines (Transformer++, Linear/RetNet, DeltaNet, Titans, LSTM, DuoAttention, EWC, InCA). (`nested_learning/titans/self_referential_titans.py, nested_learning/hope/{blocks.py, model.py, baselines.py}`)
- **Heterogeneous CPU/GPU Scheduler & 7 Official HuggingFace Datasets:** Zero-mock real pipeline partitioning CPU (concurrent HF streaming, BPE tokenization, pinned-memory DMA, Fig. 4/§4.3) and GPU (RTX 3050 Ampere TF32 training/eval/inference) across TinyStories, FineWeb-Edu, WikiText-2, QASPER, BABILong, SQuAD, DBpedia-14. (`nested_learning/compute_scheduler.py, nested_learning/datasets_loader.py, nested_learning/experiments/exp_real_datasets.py`)
- **Document Q&A Chatbot Website (Gemini/ChatGPT Style):** FastAPI SSE streaming webapp with Light/Dark Mode, document upload/toggle/delete/clear-all/restore, bilingual BM25 RAG + SmolLM2-135M HOPE-CMS online adaptation. (`run_chatbot.py, webapp/{server.py, rag_engine.py, static/*}`)

## 5. Hướng Dẫn Tiếp Tục Cho Người Sau / Phiên AI Tiếp Theo

Toàn bộ **10/10 giai đoạn thực tế trên preset `small_gpu` ĐÃ HOÀN TẤT (0 dữ liệu giả lập)**.

- **Khi chuyển sang máy khác — Quét CPU/GPU trước khi train:** `python run_paper.py --experiment scan` (lưu tại `results/hardware_plan.json`)
- **Tự động quét máy & huấn luyện tiếp từ checkpoint thật (`hope_lm_real_latest.pt`):** `python run_paper.py --experiment real_pretrain --resume` (tự động điều chỉnh `batch_size`, `seq_len`, `train_steps`, `cpu_workers`, `precision` theo GPU/CPU máy mới)
- **Bật website Chatbot hỏi đáp tài liệu:** `python run_chatbot.py` (truy cập `http://127.0.0.1:8000`)
- **Chạy lại toàn bộ từ đầu đè kết quả cũ:** `python run_paper.py --experiment all --fresh`

## 6. Nhật Ký Phiên Huấn Luyện

- `2026-12-07 13:45:03` — 100% REAL CPU+GPU run (`--preset small_gpu --experiment all --fresh=True`) in 2181.37s — Progress: 10/10 (100.0%).
