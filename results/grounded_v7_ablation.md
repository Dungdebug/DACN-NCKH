# Grounded-v7 Controlled Evaluation & Ablation (74q / 8 Docs, sha256=`d4052c238ba8542e`)

- **R4 vs R0 Pass Rate:** `67.57% -> 89.19%` (**`+21.62 pp`**, 95% CI `[12.16, 32.43] pp`, exact McNemar `p=0.000145`)
- **R4 vs R0 Binary Accuracy:** `24.0% -> 84.0%` (**`+60.0 pp`**)

| Variant | Pass Rate | Binary Acc | Binary Prec | Binary Cov | Fact Recall | Refusal Rec | H5 Accepted | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| R0: v6 Baseline (w/o v7 Fusion/Executor) | 67.57% | 24.0% | 54.5% | 44.0% | 96.8% | 80.0% | 0/0 | 303 / 397 |
| R4: Full v7 (Fusion + H5 + H6 + Executor) | 89.19% | 84.0% | 84.0% | 100.0% | 96.8% | 90.0% | 1/30 | 297 / 370 |
| R5: v7 w/o Head 5 (AnswerSpan) | 89.19% | 84.0% | 84.0% | 100.0% | 96.8% | 90.0% | 0/0 | 212 / 283 |
| R6: v7 w/o Head 6 (Polarity) | 90.54% | 88.0% | 88.0% | 100.0% | 96.8% | 90.0% | 1/30 | 226 / 285 |
| R8: v7 w/o Typed Relation Executor (Neural Only) | 72.97% | 40.0% | 43.5% | 92.0% | 96.8% | 80.0% | 8/39 | 310 / 442 |
