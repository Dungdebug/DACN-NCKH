# Đối Chiếu Toàn Diện: Bài Báo `2512.24695v1.pdf` ↔ Mã Nguồn Tái Lập

> **Bài báo gốc:** *Nested Learning: The Illusion of Deep Learning Architecture* — Ali Behrouz, Meisam Razaviyayn, Peilin Zhong, Vahab Mirrokni (Google Research / NeurIPS 2025, arXiv:2512.24695v1).

Tài liệu này ánh xạ **từng công thức toán học, thuật toán và kiến trúc** trong bài báo sang đúng file và hàm trong mã nguồn mới (`nested_learning/`).

---

## 1. Expressive Optimizers (Section 4, Section 7.2, Appendix B & C)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Delta Gradient Descent (DGD)** | §4.5 (Eq. 56–57), App. C (Eq. 113–121) | `nested_learning/optimizers/dgd.py` (`dgd_step_matrix`, `DeltaGD`) | Cài đặt công thức bổ đề Sherman-Morrison $\eta'_t = \frac{\eta_t}{1 + \eta_t \|x_t\|_2^2}$ và quy tắc $W_{t+1} = W_t(\alpha_t I - \eta'_t x_t x_t^\top) - \eta'_t \nabla_W \mathcal{L}$. Tự động bắt đầu vào $x_t$ của các lớp `nn.Linear` qua forward pre-hooks. |
| **Delta Momentum** | §4.4 (Eq. 48–49) & Toy Fig. 4 (Eq. 53) | `nested_learning/optimizers/momentum_variants.py` (`DeltaMomentumOptimizer`) | Tối ưu hóa mục tiêu hồi quy $L_2$ nội tại trên momentum: $m_{i+1} = m_i(\alpha I - \tilde{g}_i^\top \tilde{g}_i) - \eta g_i, W_{i+1} = W_i + m_{i+1}$, triệt tiêu dao động vuông góc thành hẻm núi tần số cao ở hàm $\psi(r, \theta)$ (Eq. 53). |
| **Deep Momentum Gradient Descent (DMGD)** | §4.4 (Eq. 50–52) | `nested_learning/optimizers/momentum_variants.py` (`DeepMomentumGD`) | Thay thế ma trận momentum tuyến tính bằng mạng MLP 2 tầng nén lịch sử gradient qua mục tiêu nội tại $\mathcal{L}^{(2)}$, kèm phi tuyến đầu ra $\sigma(\cdot)$. |
| **Newton-Schulz Preconditioning** | §4.2 (Eq. 43–44) | `nested_learning/optimizers/m3.py` (`newton_schulz_orthogonalize`) | Hỗ trợ cả đa thức bậc 3 suy diễn trực tiếp từ bước GD trên $\|O^\top O - I\|_F^2$ (Eq. 44) và đa thức bậc 5 chuẩn Muon. |
| **Multi-scale Momentum Muon (M3)** | §7.2 (Algorithm 1 & Eq. 75, trang 29) | `nested_learning/optimizers/m3.py` (`M3Optimizer`) | Cài đặt nguyên bản Algorithm 1: bộ nhớ nhanh $M^{(1)}$ cập nhật mỗi bước, bộ nhớ chậm $M^{(2)}$ tích lũy tổng gradient $\sum g_i$ và cập nhật + trực giao hóa Newton-Schulz mỗi $f$ bước, kết hợp $O^{(1)} + \alpha O^{(2)}$ chia cho $\sqrt{V_t} + \epsilon$. |

---

## 2. Continuum Multi-Timescale Memory System — CMS (Section 7)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Sequential CMS** | §7.1 (Eq. 70 & Eq. 73) | `nested_learning/cms/continuum_memory.py` (`variant="sequential"`) | Chuỗi tuần tự các khối MLP dư $y_t = \mathrm{MLP}^{(f_k)}(\cdots \mathrm{MLP}^{(f_1)}(x_t))$ từ tần số cao đến tần số thấp (khớp Figure 5 trang 30), không bị cộng lặp nhánh residual. |
| **Multi-timescale Chunked Update** | §7.1 (Eq. 71, trang 27) | `ContinuumMemorySystem.accumulate_and_step` | Tích lũy **đầy đủ tổng gradient của toàn bộ các token** nằm trong chu kỳ $C^{(\ell)}$ vào bộ đệm `_grad_accum[l]`; chỉ cập nhật $\theta^{(f_\ell)}$ khi số token chia hết cho $C^{(\ell)}$, giữ bất biến trọng số ở các bước trung gian. |
| **Nested CMS** | §7.1 (Eq. 72, trang 28) | `ContinuumMemorySystem` (`variant="nested"`) | Khi mức chậm $s$ hoàn tất chu kỳ $C^{(s)}$ và cập nhật, các mức nhanh hơn được khởi tạo lại về trạng thái meta-learned $\theta_0$. |
| **Independent (Head-wise) CMS** | §7.1 (Eq. 74, trang 28) | `ContinuumMemorySystem` (`variant="independent"`) | Tính song song các nhánh $\mathrm{MLP}^{(f_\ell)}(x_t)$ và tổng hợp bằng trọng số học được $\mathrm{Agg}(\cdot)$. |
| **Ad-hoc Level Stacking (Pre-trained Init)** | §7.3 (trang 29–30) & §9.1 | `nested_learning/hope/pretrained.py` (`PretrainedCMSLanguageModel`) | Thay thế trực tiếp khối `SwiGLU MLP` bên trong các tầng của mô hình pre-trained (`Llama-3-3B/8B` hoặc `SmolLM2-135M`) bằng CMS sao chép nguyên vẹn trọng số `gate_proj`, `up_proj`, `down_proj` ($\mathrm{MLP}_0^{(f_i)} = \mathrm{MLP}_{\text{pre-trained}_i}$). Bảo toàn khớp từng bit (`max_diff < 1e-6`) khi $\eta \to 0$. |

---

## 3. Deep Self-Referential Titans & Kiến Trúc HOPE (Section 8 & Section 9)

| Thành phần trong Bài báo | Mục / Phương trình (PDF) | File & Hàm tương ứng | Chi tiết cài đặt chính xác |
| :--- | :--- | :--- | :--- |
| **Local Causal Conv1D & $L_2$ Norm** | §8.3 (trang 33, dưới Eq. 97) | `nested_learning/titans/self_referential_titans.py` (`CausalLocalConv1d`) | Tích chập nhân quả chiều sâu cửa sổ `kernel_size=4` có bộ nhớ đệm streaming và chuẩn hóa $L_2$ trên $\mathbf{q}_t, \mathbf{k}_t$. |
| **6 Bộ nhớ MLP 2 tầng tự sửa đổi** | §8.1 (Eq. 83–89) | `DeepSelfReferentialTitans`, `Residual2LayerMemoryInit` | Đầy đủ 6 mô-đun $\square \in \{k, v, q, \eta, \alpha, \text{memory}\}$ có dạng $\mathcal{M}_\square(z) = z + W_{\square,1}\sigma(W_{\square,2}z)$, tự sinh giá trị mục tiêu $\hat{\mathbf{v}}_{\square, t} = \mathcal{M}_{\square, t-1}(\mathbf{v}_t)$ (Eq. 84/87/95), cho phép gradient outer-loop truyền ngược về toàn bộ $\mathcal{M}_{\square, 0}$. |
| **Chunk-wise Parallel DGD Training** | §8.2 (Eq. 90–93, trang 32–33) | `DeepSelfReferentialTitans.forward` | Hỗ trợ 2 kích thước chunk độc lập (`mem_chunk_size` cho $\mathcal{M}_{\text{memory}}$ và `proj_chunk_size` cho các bộ nhớ còn lại), cập nhật song song theo chunk bằng DGD + momentum + retention gate $\alpha_t$, kèm cả 2 biến thể bộ nhớ ma trận tuyến tính (Eq. 92 dot-product & Eq. 93 $L_2$ regression). |
| **HOPE & Hope-Attention** | §8.3 (Eq. 94–97, Figure 5) | `nested_learning/hope/blocks.py`, `nested_learning/hope/model.py` | Tích hợp hoàn chỉnh `HOPE` (`Titans + CMS`), `Hope-Attention` (`Causal Softmax Attention + RoPE + KV-cache + CMS`), và toàn bộ 8 cấu hình Ablation ở **Table 6** (§9.6). |
