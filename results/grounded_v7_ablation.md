# Grounded-v7 Controlled Evaluation & Ablation (74q / 8 Docs, sha256=`d4052c238ba8542e`)

- **R4 vs R0 Pass Rate:** `67.57% -> 83.78%` (**`+16.21 pp`**, 95% CI `[5.41, 28.38] pp`, exact McNemar `p=0.016901`)
- **R4 vs R0 Binary Accuracy:** `24.0% -> 88.0%` (**`+64.0 pp`**)

| Variant | Pass Rate | Binary Acc | Binary Prec | Binary Cov | Fact Recall | Refusal Rec | H5 Accepted | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| R0: v6 Baseline (w/o v7 Fusion/Executor) | 67.57% | 24.0% | 54.5% | 44.0% | 96.9% | 70.0% | 0/0 | 301 / 372 |
| R4: Full v7 (Fusion + H5 + H6 + Executor) | 83.78% | 88.0% | 88.0% | 100.0% | 96.9% | 80.0% | 3/32 | 274 / 334 |
| R5: v7 w/o Head 5 (AnswerSpan) | 86.49% | 88.0% | 88.0% | 100.0% | 96.9% | 80.0% | 0/0 | 220 / 274 |
| R6: v7 w/o Head 6 (Polarity) | 83.78% | 88.0% | 88.0% | 100.0% | 96.9% | 80.0% | 3/32 | 228 / 280 |
| R8: v7 w/o Typed Relation Executor (Neural Only) | 70.27% | 48.0% | 48.0% | 100.0% | 96.9% | 70.0% | 6/39 | 253 / 286 |
