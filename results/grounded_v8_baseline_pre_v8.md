# Grounded-v8 Strict Evaluation (240q / 16 Unseen Docs, sha256=`e7bbb6ff8c0a1f7d`)

| Variant | Strict Pass | Full FR | Binary Acc | Refusal P/R (F1) | H5 Raw (Ovr) | H6 Dec (Corr) | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| B1: Deterministic Control (Hash + Rules, 0 Neural) | 62.08% | 76.1% | 67.5% | 28.1/51.4% (36.4%) | 0/0 (0) | 0/0 (0) | 17 / 23 |
| Full Struct-HOPE Pipeline (All Active Heads) | 62.50% | 83.7% | 70.0% | 27.9/34.3% (30.8%) | 11/152 (27) | 0/34 (18) | 288 / 359 |

## Paired Statistical Significance (Full vs Baseline/Ablations, 10,000 Bootstrap + Holm)

- **Full vs `b1_det`:** `+0.42 pp` (95% CI `[-5.0, 5.83] pp`, W/L/T=`21/20/199`, `p_raw=1.0`, `p_holm=1.0`)
