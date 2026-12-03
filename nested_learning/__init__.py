"""
Nested Learning: The Illusion of Deep Learning Architecture (arXiv:2512.24695v1)
Complete PyTorch Reproduction Package.

Core Contributions Implemented:
1. Expressive Optimizers (Section 4 & Section 7.2):
   - Delta Gradient Descent (DGD) — Section 4.5 (Eq. 56-57) & Appendix C (Eq. 113-121)
   - Delta Momentum & Deep Momentum Gradient Descent (DMGD) — Section 4.4 (Eq. 48-52)
   - Multi-scale Momentum Muon (M3) — Section 7.2 (Algorithm 1, Eq. 75) & Section 4.2 (Eq. 43-44)
2. Continuum Memory System (CMS) (Section 7):
   - Sequential CMS (Eq. 70), Independent/Head-wise CMS (Eq. 74), Nested CMS (Eq. 72)
   - Exact Multi-timescale Chunked Gradient Accumulation (Eq. 71)
   - Ad-hoc Level Stacking from Pre-trained Models (Section 7.3)
3. Deep Self-Referential Titans & HOPE Architecture (Section 8):
   - Deep Self-Referential Titans with 2-layer residual MLP memories (Eq. 83-91)
   - Linear memory dual/recurrent forms for Dot-product & L2 objectives (Eq. 92-93)
   - HOPE Neural Learning Module (Eq. 94-97, Figure 5) with L2 norm on q,k and Conv1d(k=4)
   - Hope-Attention variant (Section 8.3) & Pre-trained Transformer-to-HOPE conversion (Section 7.3, 9.1)
"""

__version__ = "1.0.0"
