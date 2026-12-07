# Bảng Thông Số Huấn Luyện & Kết Quả Chuẩn — `baseline-hoan-chinh`

> **Mục đích:** Bảng tổng hợp đầy đủ 3 nhóm siêu tham số cơ bản (**Optimization**, **Regularization**, **Model Architecture**) đi kèm **kết quả thực đo 100% trên dữ liệu thật** của nhánh `baseline-hoan-chinh` (commit `c5df3d0`, preset `small_gpu`, CPU Intel Core i7-12700H 14C/20T + GPU NVIDIA RTX 3050 Laptop 4GB VRAM) để đối chiếu trực tiếp với nhánh cải tiến `baseline-cai-tien`.

---

## 1. Bảng 3 Nhóm Thông Số Huấn Luyện Cốt Lõi (`baseline-hoan-chinh`)

| Nhóm | Thông số | Pre-training LM (`HOPE` / `Transformer++` / `Titans` / `DeltaNet` / `Linear`) | Pre-trained Online CMS (`SmolLM2-135M` trên `QASPER` / `SQuAD` / `BABILong`) | Continual Learning (`fancyzhx/dbpedia_14` — `HOPE-CMS` / `EWC`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Optimization** | **Learning Rate** | Outer: `1.5e-3` (`0.0015`)<br>Inner CMS (`HOPE`): `5e-3` (`0.005`), Inner Titans `max_inner_lr = 0.1` | Online CMS `base_lr = 2e-3` (`0.002`) | `HOPE-CMS`: `5e-3` (`0.005`)<br>`EWC`: `5e-3` (`0.005`) |
| **1. Optimization** | **Batch Size** | `8` chuỗi/bước (`seq_len = 96` → `768 tokens/step`) | `1` tài liệu streaming (`step_chunk_size = 32` tokens/chunk) | `40` mẫu/task (full-task batch; 20 mẫu × 2 lớp/task) |
| **1. Optimization** | **Epochs (Số vòng lặp)** | `160 steps` (`HOPE`, `Transformer++`) ≈ **1.13 Epochs** (`1,280 / 1,137` chuỗi, `122,880 tokens`)<br>`100 steps` (`Titans`, `DeltaNet`, `Linear`) ≈ **0.70 Epochs** (`76,800 tokens`) | **1 Epoch** online streaming (single-pass test-time adaptation) | `HOPE-CMS`: **12 Epochs/task** × 7 tasks (`84 steps`)<br>`EWC`: **30 Epochs/task** × 7 tasks (`210 steps`) |
| **1. Optimization** | **Optimizer** | Outer: **AdamW** (`β1=0.9, β2=0.999`)<br>Inner CMS: **SGD / Eq. 71** • Inner Titans: **DeltaGD + Momentum** | **CMS Multi-Timescale Online SGD** (Eq. 71/74, `independent`) | `HOPE-CMS`: **CMS Online SGD** (`chunk_sizes=[1, 2, 4]`)<br>`EWC`: **AdamW** |
| **1. Optimization** | **Learning Rate Scheduler** | **Constant (Không dùng Scheduler — `None`)** *(điểm tiềm năng để cải tiến bằng Cosine Annealing + Warmup ở `baseline-cai-tien`)* | **Constant** theo tầng tần số CMS | **Constant** |
| **2. Regularization** | **Dropout Rate** | **`0.0`** (Không dùng Dropout ở baseline hiện tại) | **`0.0`** (`attention_dropout = 0.0`, `ffn_dropout = 0.0`) | **`0.0`** |
| **2. Regularization** | **Weight Decay** | **`0.01`** (AdamW L2 decoupled) + **Gradient Clipping `max_norm = 1.0`** | `0.0` (Online CMS cập nhật theo chunk) | `EWC`: **`0.01`** + Fisher penalty `λ = 80.0`<br>`HOPE-CMS`: **`0.0`** (chuẩn hóa L2 cosine) |
| **2. Regularization** | **Early Stopping Patience** | **Không bật (`None`)** — chạy cố định đủ `160`/`100` steps và lưu `best_checkpoint` mỗi `40 steps` theo `holdout_ppl` thấp nhất | **Không bật (`None`)** (1 pass online) | **Không bật (`None`)** |
| **3. Architecture** | **Number of Layers** | **`4` lớp** (`n_layers = 4`) • `HOPE` có thêm **`3` tầng CMS** (`cms_num_levels = 3`, chu kỳ `[1, 8, 64]`) | **`30` lớp Transformer** (`SmolLM2-135M`) + **`1..4` tầng CMS** (tần số `[64, 128, 256]`) | `HOPE-CMS`: **`3` tầng CMS**<br>`EWC`: **`2` lớp MLP ẩn** + Linear head |
| **3. Architecture** | **Hidden Units / Neurons per Layer** | `d_model = 192` • `d_ff = 512` • `d_mem = 96` • `n_heads = 4` (`head_dim = 48`) • `vocab_size = 49,152` | `hidden_size = 576` • `intermediate_size = 1,536` • `n_heads = 9` (`3 KV heads`) • `vocab_size = 49,152` | `d_in = 576` (SmolLM2 emb)<br>`HOPE-CMS`: `d_ff = 256`<br>`EWC`: `d_hidden = 128`, `14 classes` |
| **3. Architecture** | **Activation Function** | **SwiGLU (`SiLU`)** ở FFN/CMS & **SiLU** trong bộ nhớ Titans + **RMSNorm** | **SwiGLU (`SiLU`)** + **RMSNorm** | `HOPE-CMS`: **SwiGLU (`SiLU`)** + **RMSNorm**<br>`EWC`: **SiLU** + **LayerNorm** |

---

## 2. Bảng Kết Quả Thực Đo Để So Sánh (`baseline-hoan-chinh`)

### A. Language Modeling trên Dữ Liệu Thật (`TinyStories` + `FineWeb-Edu` → `WikiText-2`, 110,289 train tokens)

| Mô hình | Tổng Tham Số | Learning Rate | Batch Size | Steps (≈ Epochs) | Dropout | Weight Decay | Holdout PPL ↓ | WikiText-2 Val PPL ↓ | Tốc độ GPU (tok/s) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HOPE (Full)** | `14,459,336` | `1.5e-3` | `8` | `160` (`1.13 ep`) | `0.0` | `0.01` | **385.740** | `3456.148` | `489.7` |
| **Transformer++** | `11,208,384` | `1.5e-3` | `8` | `160` (`1.13 ep`) | `0.0` | `0.01` | `492.719` | `3360.437` | `19,817.7` |
| **Titans** | `12,098,504` | `1.5e-3` | `8` | `100` (`0.70 ep`) | `0.0` | `0.01` | `386.047` | **3135.789** | `2,252.4` |
| **DeltaNet** | `11,211,472` | `1.5e-3` | `8` | `100` (`0.70 ep`) | `0.0` | `0.01` | `592.510` | `3666.301` | `766.7` |
| **Linear / RetNet** | `11,208,384` | `1.5e-3` | `8` | `100` (`0.70 ep`) | `0.0` | `0.01` | `840.839` | `4913.390` | `1,246.7` |

**Đường cong hội tụ thực tế của `HOPE (Full)` (`baseline-hoan-chinh`):**

| Step | ≈ Epochs | Train Loss ↓ | Holdout PPL ↓ | WikiText-2 Val PPL ↓ | Thời gian tích lũy (s) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `0` (Khởi tạo) | `0.00` | — | `51,672.577` | `51,817.008` | `0.00s` |
| `40` | `0.28` | `7.0253` | `1,025.772` | `6,397.700` | `38.78s` |
| `80` | `0.56` | `6.6215` | `690.099` | `4,580.728` | `102.15s` |
| `120` | `0.84` | `6.3484` | `526.124` | `4,093.770` | `176.53s` |
| `160` (Best) | `1.13` | **`5.4709`** | **`385.740`** | **`3,456.148`** | `242.74s` |

---

### B. Các Benchmark Thực Tế Khác Trên 7 Bộ Dataset (`baseline-hoan-chinh`)

| Thực nghiệm / Dataset | Chỉ số đo chính | Kết quả `baseline-hoan-chinh` | Peak VRAM / RAM | Thời gian |
| :--- | :--- | :--- | :---: | :---: |
| **Live Checkpoint Action** (`hope_lm_real_best.pt`) | Reload WikiText-2 Sample PPL / Gen speed | `3724.698` / `6.7 tok/s` | `547.6 / 1716.1 MB` | `15.80s` |
| **Real Context PPL** (`Salesforce/wikitext`) | HOPE PPL (`ctx=32/64/128/256`) | `3572.22 / 3880.64 / 4190.60 / 84496.41` | `1126.6 / 1745.1 MB` | `2.87s` |
| **Real Table 6 Ablations** (`TinyStories+FineWeb-Edu`, 45 steps) | HOPE Full vs `w/o CMS` (Holdout PPL ↓) | `544.851` vs `721.914` | `682.2 / 1722.2 MB` | `135.23s` |
| **Real QASPER CMS** (`allenai/qasper`, `SmolLM2-135M`) | Best Avg PPL (10 cấu hình Levels 1..4 × F=64/128/256) | **`20.1080`** (`L=2, F=256`) | `2374.6 / 2260.8 MB` | `624.62s` |
| **Real SQuAD & BABILong** (`rajpurkar/squad`, `RMT-team/babilong`) | SQuAD `avg_target_token_prob` | `0.02631` (HOPE-CMS & ICL) | `1768.3 / 2236.9 MB` | `453.01s` |
| **Real DBpedia-14 Continual Learning** (`fancyzhx/dbpedia_14`, 14 lớp) | Final 14-class Accuracy ↑ | **HOPE-CMS: `71.43%`** • InCA: `75.89%` • ICL: `26.79%` • EWC: `15.18%` | `726.6 / 1895.3 MB` | `45.70s` |
| **Optimizers** (CPU Fig.4 + GPU Fig.11 & Real LM Fig.12) | Fig.11 M3 test loss / Fig.12 M3 speed | `0.0022` / `139.98 ms` (`5486.3 tok/s`) | `736.3 / 1927.7 MB` | `21.86s` |
| **Formal Languages Table 5** (6 ngôn ngữ × Bin0/Bin1) | HOPE `aa*` / `(ab)*` / `a^n b^n` / `Parity` | `100/92.5%` • `99.35/92.73%` • `94.27/92.66%` • `62.76/58.28%` | `107.8 / 1436.1 MB` | `331.41s` |
| **MAD Algorithmic Table 4** (5 tác vụ) | HOPE `Memorization` / `ICR` | `100.0%` / `6.25%` | `79.5 / 1439.3 MB` | `70.68s` |

---

## 3. Mẫu Bảng So Sánh Trực Tiếp `baseline-hoan-chinh` vs `baseline-cai-tien`

Bạn có thể điền trực tiếp cột `baseline-cai-tien` sau khi cải tiến để làm bảng báo cáo:

| Hạng mục / Thông số | `baseline-hoan-chinh` (Chuẩn hiện tại) | `baseline-cai-tien` (Đề xuất / Sau cải tiến) | Chênh lệch (`Δ`) |
| :--- | :--- | :--- | :---: |
| **Learning Rate** | `1.5e-3` (Outer) / `5e-3` (CMS) | *(điền sau khi cải tiến)* | — |
| **Batch Size** | `8` (`seq_len = 96`) | *(điền sau khi cải tiến)* | — |
| **Epochs / Steps** | `1.13 Epochs` (`160 steps`) | *(điền sau khi cải tiến)* | — |
| **Optimizer** | `AdamW` (Outer) + `SGD/DeltaGD` (Inner) | *(vd: M3 / Muon / AdamW)* | — |
| **LR Scheduler** | `None` (Constant) | *(vd: Warmup + Cosine Annealing)* | — |
| **Dropout Rate** | `0.0` | *(vd: 0.1)* | — |
| **Weight Decay** | `0.01` | *(vd: 0.01 – 0.05)* | — |
| **Early Stopping Patience** | `None` | *(vd: 3 – 5 eval intervals)* | — |
| **Number of Layers** | `4` layers + `3` CMS levels | *(điền cấu hình mới)* | — |
| **Hidden Units (`d_model` / `d_ff` / `d_mem`)** | `192` / `512` / `96` (`4 heads`) | *(điền cấu hình mới)* | — |
| **Activation Function** | `SwiGLU (SiLU)` + `RMSNorm` | *(điền cấu hình mới)* | — |
| **HOPE Holdout PPL ↓** | **`385.740`** | *(điền kết quả mới)* | — |
| **HOPE WikiText-2 Val PPL ↓** | **`3456.148`** | *(điền kết quả mới)* | — |
| **HOPE Context PPL (`ctx=256`) ↓** | `84,496.408` | *(điền kết quả mới)* | — |
| **DBpedia-14 Continual Acc ↑** | **`71.43%`** | *(điền kết quả mới)* | — |
| **QASPER Best PPL ↓** | **`20.1080`** | *(điền kết quả mới)* | — |
| **Peak VRAM (GPU)** | `1,276.3 MB` (LM) / `2,374.6 MB` (QASPER) | *(điền kết quả mới)* | — |
