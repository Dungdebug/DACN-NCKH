# Grounded-v7 Controlled Evaluation & Ablation (74q / 8 Docs, sha256=`d4052c238ba8542e`)

- **R4 vs R0 Pass Rate:** `58.11% -> 86.49%` (**`+28.38 pp`**, 95% CI `[18.92, 39.19] pp`, exact McNemar `p=1e-06`)
- **R4 vs R0 Binary Accuracy:** `24.0% -> 100.0%` (**`+76.0 pp`**)

| Variant | Pass Rate | Binary Acc | Binary Prec | Binary Cov | Fact Recall | Refusal Rec | H5 Accepted | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| R0: v6 Baseline (w/o v7 Fusion/Executor) | 58.11% | 24.0% | 60.0% | 40.0% | 91.4% | 70.0% | 0/0 | 249 / 404 |
| R4: Full v7 (Fusion + H5 + H6 + Executor) | 86.49% | 100.0% | 100.0% | 100.0% | 93.1% | 80.0% | 19/32 | 345 / 469 |
| R5: v7 w/o Head 5 (AnswerSpan) | 86.49% | 100.0% | 100.0% | 100.0% | 93.9% | 80.0% | 0/0 | 237 / 367 |
| R6: v7 w/o Head 6 (Polarity) | 86.49% | 100.0% | 100.0% | 100.0% | 93.1% | 80.0% | 19/32 | 226 / 283 |
| R8: v7 w/o Typed Relation Executor (Neural Only) | 56.76% | 28.0% | 58.3% | 48.0% | 91.4% | 70.0% | 8/51 | 260 / 304 |
