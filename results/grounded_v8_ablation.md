# Grounded-v8 Strict Evaluation (240q / 16 Unseen Docs, sha256=`e7bbb6ff8c0a1f7d`)

| Variant | Strict Pass | Full FR | Binary Acc | Refusal P/R (F1) | H5 Raw (Ovr) | H6 Dec (Corr) | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| B0: Pre-v8 Deterministic Control (Hash + v7 Rules, 0 Neural) | 70.42% | 79.0% | 77.5% | 31.0/51.4% (38.7%) | 0/0 (0) | 0/0 (0) | 18 / 23 |
| B1: Strongest Deterministic Control (Hash + v8 Rules, 0 Neural) | 75.42% | 79.5% | 77.5% | 44.4/91.4% (59.8%) | 0/0 (0) | 0/0 (0) | 19 / 41 |
| Full Struct-HOPE v8.0 Pipeline (All Active Heads) | 82.92% | 89.3% | 85.0% | 61.5/91.4% (73.6%) | 6/126 (13) | 1/34 (21) | 336 / 434 |
| Ablation: w/o Head 7 (MaxSim + Cross-Attn) | 83.75% | 88.3% | 82.5% | 57.4/88.6% (69.7%) | 0/125 (34) | 0/33 (22) | 206 / 250 |
| Ablation: w/o Head 5 (AnswerSpan) | 84.58% | 89.3% | 85.0% | 61.5/91.4% (73.6%) | 0/0 (0) | 1/34 (21) | 227 / 263 |
| Ablation: w/o Head 6 (Polarity) | 82.50% | 89.3% | 82.5% | 61.5/91.4% (73.6%) | 6/127 (13) | 0/0 (0) | 250 / 312 |
| Ablation: w/o Iterative 2-Hop Controller | 81.25% | 87.9% | 82.5% | 59.3/91.4% (71.9%) | 6/125 (14) | 1/34 (21) | 253 / 289 |
| Ablation: Neural-Primary (w/o Symbolic Executor) | 80.83% | 89.3% | 60.0% | 61.5/91.4% (73.6%) | 6/132 (0) | 37/37 (0) | 259 / 300 |

## Paired Statistical Significance (Full vs Baseline/Ablations, 10,000 Bootstrap + Holm)

- **Full vs `b0_det`:** `+12.50 pp` (95% CI `[7.5, 17.5] pp`, W/L/T=`36/6/198`, `p_raw=3e-06`, `p_holm=2.1e-05`)
- **Full vs `b1_det`:** `+7.50 pp` (95% CI `[3.33, 12.08] pp`, W/L/T=`24/6/210`, `p_raw=0.001431`, `p_holm=0.008586`)
- **Full vs `wo_h7`:** `-0.83 pp` (95% CI `[-3.75, 2.08] pp`, W/L/T=`6/8/226`, `p_raw=0.790527`, `p_holm=1.0`)
- **Full vs `wo_h5`:** `-1.66 pp` (95% CI `[-3.75, 0.0] pp`, W/L/T=`1/5/234`, `p_raw=0.21875`, `p_holm=0.875`)
- **Full vs `wo_h6`:** `+0.42 pp` (95% CI `[0.0, 1.25] pp`, W/L/T=`1/0/239`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_2hop`:** `+1.67 pp` (95% CI `[0.42, 3.33] pp`, W/L/T=`4/0/236`, `p_raw=0.125`, `p_holm=0.625`)
- **Full vs `wo_exec`:** `+2.09 pp` (95% CI `[-1.67, 6.25] pp`, W/L/T=`14/9/217`, `p_raw=0.404873`, `p_holm=1.0`)
