# Đối Chiếu Toàn Diện: Bài Báo `2512.24695v1.pdf` ↔ Mã Nguồn Tái Lập (100% Coverage)

> **Bài báo gốc:** *Nested Learning: The Illusion of Deep Learning Architecture* — Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni (Google Research / NeurIPS 2025, arXiv:2512.24695v1).

Tài liệu này ánh xạ **toàn bộ phương trình toán học, thuật toán, kiến trúc, mô hình baseline, bảng số liệu (Table 1–6) và hình vẽ thực nghiệm (Figure 4–12)** trong bài báo sang mã nguồn `nested_learning/`.

---

## 1. Expressive Optimizers (Section 4, Section 7.2, Appendix B & C)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Delta Gradient Descent (DGD)** | §4.5 (Eq. 56–57), App. C (Eq. 113–121) | `nested_learning/optimizers/dgd.py` (`dgd_step_matrix`, `DeltaGD`) | Bổ đề Sherman-Morrison $\eta'_t = \frac{\eta_t}{1 + \eta_t \|x_t\|_2^2}$ và $W_{t+1} = W_t(\alpha_t I - \eta'_t x_t x_t^\top) - \eta'_t \nabla_W \mathcal{L}$, tự động bắt $x_t$ qua forward pre-hooks. |
| **Preconditioned & Delta Momentum** | §4.4 (Eq. 46–49) & Fig. 4 (Eq. 53) | `nested_learning/optimizers/momentum_variants.py` (`DeltaMomentumOptimizer`) | Hỗ trợ đầy đủ preconditioner $P_i$ (`identity` / `rms`) và luật Delta $m_{i+1} = m_i(\alpha_{i+1} I - \tilde{g}_i^\top \tilde{g}_i) - \eta_t P_i g_i$. |
| **Higher-Order Feature Map Momentum** | §4.4 (Eq. 51, trang 19) | `nested_learning/optimizers/momentum_variants.py` (`FeatureMapMomentumOptimizer`) | Cài đặt $m_{i+1} = \alpha_{i+1} m_i - \eta_t P_i \phi(\nabla \mathcal{L}(W_i; x_i))$ với các ánh xạ bậc cao `poly2`, `poly3`, `elu_plus`, `tanh`. |
| **Deep Momentum GD (DMGD) + Nonlinear Outputs** | §4.4 (Eq. 50 & Eq. 52, trang 19) | `nested_learning/optimizers/momentum_variants.py` (`DeepMomentumGD`) | Mạng nhớ MLP 2 tầng nén lịch sử gradient qua mục tiêu nội tại $\mathcal{L}^{(2)}$, hỗ trợ phi tuyến đầu ra $\sigma \in \{\text{identity}, \text{tanh}, \text{newton\_schulz}\}$. |
| **Newton-Schulz Preconditioning & Muon** | §4.2 (Eq. 42–44, trang 17) | `nested_learning/optimizers/m3.py` (`newton_schulz_orthogonalize`, `MuonOptimizer`) | Hỗ trợ đa thức bậc 3 suy diễn trực tiếp từ bước GD (Eq. 44) lẫn đa thức bậc 5 chuẩn Muon, cùng `MuonOptimizer` nguyên bản (Eq. 42) và `AdaMuonOptimizer` (§9.7 Fig. 12). |
| **Multi-scale Momentum Muon (M3)** | §7.2 (Algorithm 1 & Eq. 75, trang 29) | `nested_learning/optimizers/m3.py` (`M3Optimizer`) | Cài đặt nguyên bản Algorithm 1: bộ nhớ nhanh $M^{(1)}$ cập nhật mỗi bước, bộ nhớ chậm $M^{(2)}$ tích lũy $\sum g_i$ và trực giao hóa Newton-Schulz mỗi $f$ bước, kết hợp $(O^{(1)} + \alpha O^{(2)}) / (\sqrt{V_t} + \epsilon)$. |

---

## 2. Existing Architectures & Baselines (Section 5 & Section 9)

| Mô hình / Baseline | Mục / Phương trình (PDF) | File & Lớp tương ứng | Vai trò thực nghiệm |
| :--- | :--- | :--- | :--- |
| **Transformer++ (Causal RoPE Softmax Attn)** | §5 (Eq. 61–62) | `nested_learning/hope/blocks.py` (`CausalSoftmaxAttention`) | Baseline cho Table 1, 2, 3, 4, 5 & Fig. 9, 10. |
| **Linear Attention / RetNet** | §5 (Eq. 64–65) | `nested_learning/hope/baselines.py` (`LinearAttentionMixer`) | Baseline Hebbian cho Table 2 & Table 5 (`Linear`). |
| **DeltaNet** | §5 (Eq. 66–67) | `nested_learning/hope/baselines.py` (`DeltaNetMixer`) | Baseline Delta-rule cho Table 1, 2, 3, 4, 5. |
| **Standard Titans (Non-Self-Referential)** | §8.1 (Eq. 76–78) | `nested_learning/titans/self_referential_titans.py` (`self_referential=False`) | Baseline deep memory cho Table 1, 2, 3, 4 & Fig. 9, 10. |
| **LSTM** | §9.5 (Table 5) | `nested_learning/hope/baselines.py` (`LSTMSequenceMixer`) | Baseline hồi quy phi tuyến cho Table 5. |
| **DuoAttention** | §9.1 (Fig. 7) | `nested_learning/hope/baselines.py` (`DuoAttentionMixer`) | Baseline retrieval + streaming sink/window cho Fig. 7. |
| **EWC & InCA** | §9.1 (Fig. 6) | `nested_learning/hope/baselines.py` (`EWCRegularizer`, `InCAExternalLearner`) | Baseline continual learning cho Fig. 6 (CLINC, Banking, DBpedia). |

---

## 3. Continuum Multi-Timescale Memory System — CMS (Section 7)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Sequential CMS** | §7.1 (Eq. 70 & Eq. 73) | `nested_learning/cms/continuum_memory.py` (`variant="sequential"`) | Chuỗi tuần tự $y_t = \mathrm{MLP}^{(f_k)}(\cdots \mathrm{MLP}^{(f_1)}(x_t))$ từ tần số cao đến thấp (khớp Figure 5). |
| **Multi-timescale Chunked Update** | §7.1 (Eq. 71, trang 27) | `ContinuumMemorySystem.accumulate_and_step` | Tích lũy đầy đủ gradient qua toàn bộ cửa sổ $C^{(\ell)}$ vào `_grad_accum[l]` và chỉ cập nhật khi đủ chu kỳ $C^{(\ell)}$. |
| **Nested CMS** | §7.1 (Eq. 72, trang 28) | `ContinuumMemorySystem` (`variant="nested"`) | Khi mức chậm $s$ cập nhật xong chu kỳ $C^{(s)}$, các mức nhanh hơn được khởi tạo lại về trạng thái meta-learned $\theta_0$. |
| **Independent (Head-wise) CMS** | §7.1 (Eq. 74, trang 28) | `ContinuumMemorySystem` (`variant="independent"`) | Tính song song các nhánh $\mathrm{MLP}^{(f_\ell)}(x_t)$ và tổng hợp bằng trọng số học được `softmax(agg_logits)`. |
| **Ad-hoc Level Stacking (Pre-trained Init)** | §7.3 (trang 29–30) & §9.1 | `nested_learning/hope/pretrained.py` (`PretrainedCMSLanguageModel`) | Thay thế trực tiếp `SwiGLU MLP` của `Llama-3-3B/8B` hoặc `SmolLM2-135M` bằng CMS sao chép nguyên vẹn trọng số, khớp bit-level khi $\eta = 0$. |

---

## 4. Deep Self-Referential Titans & HOPE (Section 8)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Local Causal Conv1D & $L_2$ Norm** | §8.3 (trang 33, dưới Eq. 97) | `nested_learning/titans/self_referential_titans.py` (`CausalLocalConv1d`) | Tích chập nhân quả chiều sâu cửa sổ 4 có cache streaming + chuẩn hóa $L_2$ trên $q, k$. |
| **6 Bộ nhớ MLP 2 tầng tự sửa đổi** | §8.1 (Eq. 83–89) | `DeepSelfReferentialTitans`, `Residual2LayerMemoryInit` | Đầy đủ 6 mô-đun $\square \in \{k, v, q, \eta, \alpha, \text{memory}\}$ tự sinh $\hat{v}_{\square, t} = \mathcal{M}_{\square, t-1}(v_t)$. |
| **Dual-Chunk Parallel DGD Training** | §8.2 (Eq. 90–93, trang 32–33) | `DeepSelfReferentialTitans.forward` | Tích lũy đầy đủ bộ đệm cho 2 kích thước chunk độc lập (`mem_chunk_size` & `proj_chunk_size`), hỗ trợ cả 2 biến thể tuyến tính Eq. (92) & Eq. (93). |
| **HOPE & Hope-Attention** | §8.3 (Eq. 94–97, Figure 5) | `nested_learning/hope/blocks.py`, `nested_learning/hope/model.py` | Tích hợp hoàn chỉnh `HOPE`, `Hope-Attention`, toàn bộ 8 cấu hình Ablation Table 6 và các mô hình baseline. |

---

## 5. Toàn Bộ Thực Nghiệm, Bảng & Hình Vẽ (Section 4 & Section 9.1–9.7)

| Mục / Bảng / Hình (PDF) | Mô tả thực nghiệm | Hàm thực nghiệm & Dữ liệu đối chiếu |
| :--- | :--- | :--- |
| **§4.3 (Eq. 45)** | Orthogonal Continual Tasks | `exp_optimizers.py::run_orthogonal_continual_tasks` |
| **§4.4 Fig. 4 (Eq. 53)** | Toy curvature $\psi(r,\theta)$ Standard vs Delta Momentum | `exp_optimizers.py::run_figure4_toy_curvature` |
| **§9.1 Fig. 6** | Class-Incremental Learning (CLINC, Banking, DBpedia — ICL/EWC/InCA/HOPE) | `exp_cms_and_niah.py::run_figure6_class_incremental_learning` |
| **§9.1 Fig. 7** | CMS Memory Levels (1..4) & Lowest Freq (512/2K/8K) trên MK-NIAH, LongHealth, QASPER + DuoAttention | `exp_cms_and_niah.py::run_cms_levels_experiment` |
| **§9.1 Fig. 8** | Continual Translation of a Novel Language (CTNL: Kalamang & Manchu, ChrF) | `exp_cms_and_niah.py::run_figure8_ctnl_translation` |
| **§9.2 Table 1** | 6 tác vụ RULER NIAH (`S-NIAH-1/2/3`, `MK-NIAH-1`, `MQ-NIAH`, `MV-NIAH`) | `exp_long_context.py::run_table1_niah_suite` + `PAPER_TABLE_1_NIAH` |
| **§9.2 Fig. 9** | BABILong Multi-Hop Fact Reasoning Benchmark (zero-shot vs fine-tuned) | `exp_long_context.py::run_figure9_babilong_benchmark` |
| **§9.3 Table 2** | Language Modeling & Common-Sense Reasoning (760M/30B & 1.3B/100B) | `exp_lm_and_benchmarks.py::run_table2_lm_and_reasoning` + `PAPER_TABLE_2_LM_REASONING` |
| **§9.4 Table 3** | Short In-Context Recall (SWDE, NQ, DROP, FDA, SQuAD, TQA) | `exp_lm_and_benchmarks.py::run_table3_short_in_context_recall` + `PAPER_TABLE_3_SHORT_ICR` |
| **§9.4 Table 4** | MAD Synthetic Benchmark (5 tác vụ: Compression, ICR, Fuzzy ICR, Selective Copying, Memorization) | `exp_lm_and_benchmarks.py::run_table4_mad_synthetic` + `PAPER_TABLE_4_MAD` |
| **§9.5 Table 5** | Formal Language Recognition (6 ngôn ngữ × Bin0/Bin1: Parity, `(aa)*`, `(abab)*`, $a^nb^n$, $a^nb^nc^n$, Shuffle-2) | `exp_hope_and_ablations.py::run_table5_formal_language_recognition` + `PAPER_TABLE_5_FORMAL_LANG` |
| **§9.6 Table 6** | Ablation Study on HOPE (8 cấu hình) | `exp_hope_and_ablations.py::run_table6_hope_ablation_study` + `PAPER_TABLE_6_ABLATIONS` |
| **§9.6 Fig. 10** | Effect of Context Usage on Model Perplexity | `exp_long_context.py::run_figure10_context_usage_perplexity` |
| **§9.7 Fig. 11** | ViT Train & Test Loss trên ImageNet-21K (24M & 86M) — AdamW, Muon, M3 | `exp_optimizers.py::run_m3_vs_adamw_muon_benchmark` |
| **§9.7 Fig. 12** | Large-Model Training Time Efficiency (140M & 1.3B) — Muon, AdaMuon, M3 | `exp_optimizers.py::run_figure12_optimizer_efficiency` |
| **Registry Số Liệu Gốc** | Lưu trữ nguyên văn 100% Table 1–6 & Figure 4–12 | `nested_learning/paper_reference_data.py` & `docs/PAPER_COMPLETE_REPORT.md` |
