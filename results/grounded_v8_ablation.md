# Grounded-v8 Strict Evaluation (240q / 16 Unseen Docs, sha256=`e7bbb6ff8c0a1f7d`)

| Variant | Strict Pass | Full FR | Binary Acc | Refusal P/R (F1) | H5 Raw (Ovr) | H6 Dec (Corr) | p50 / p95 (ms) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| B0: Pre-v8 Deterministic Control (Hash + v7 Rules, 0 Neural) | 73.75% | 80.5% | 80.0% | 32.7/51.4% (40.0%) | 0/0 (0) | 0/0 (0) | 19 / 30 |
| B1: Strongest Deterministic Control (Hash + v8 Rules, 0 Neural) | 80.00% | 81.0% | 80.0% | 46.4/91.4% (61.5%) | 0/0 (0) | 0/0 (0) | 19 / 46 |
| Full Struct-HOPE v8.0 Pipeline (All Active Heads) | 87.08% | 89.3% | 87.5% | 62.0/88.6% (72.9%) | 9/122 (21) | 1/34 (22) | 330 / 481 |
| Ablation: w/o Head 7A MaxSim Rerank (Downstream Heads ON) | 87.08% | 89.3% | 87.5% | 62.0/88.6% (72.9%) | 9/122 (21) | 1/34 (22) | 221 / 276 |
| Ablation: w/o Head 3 v4 (6-Signal Sufficiency ONLY) | 86.67% | 88.8% | 87.5% | 59.6/88.6% (71.3%) | 9/120 (21) | 1/34 (22) | 210 / 262 |
| Ablation: w/o Entire v8/v9 Suite (H7A+H3v4+H5v2+H6v6) | 86.67% | 89.3% | 85.0% | 59.6/88.6% (71.3%) | 0/121 (35) | 0/33 (22) | 188 / 226 |
| Ablation: w/o Head 5 (AnswerSpan) | 87.08% | 89.3% | 87.5% | 62.0/88.6% (72.9%) | 0/0 (0) | 1/34 (22) | 214 / 258 |
| Ablation: w/o Head 6 (Polarity) | 86.67% | 89.3% | 85.0% | 62.0/88.6% (72.9%) | 9/123 (21) | 0/0 (0) | 242 / 290 |
| Ablation: w/o Iterative 2-Hop Controller | 84.58% | 87.6% | 85.0% | 58.5/88.6% (70.5%) | 9/122 (23) | 1/34 (22) | 241 / 286 |
| Ablation: Neural-Primary (w/o Symbolic Executor) | 76.67% | 89.3% | 62.5% | 62.0/88.6% (72.9%) | 13/142 (0) | 35/35 (0) | 252 / 298 |

## Paired Statistical Significance (Full vs Baseline/Ablations, 10,000 Bootstrap + Holm)

- **Full vs `b0_det`:** `+13.33 pp` (95% CI `[8.33, 18.75] pp`, W/L/T=`38/6/196`, `p_raw=1e-06`, `p_holm=9e-06`)
- **Full vs `b1_det`:** `+7.08 pp` (95% CI `[2.92, 11.67] pp`, W/L/T=`23/6/211`, `p_raw=0.002316`, `p_holm=0.016212`)
- **Full vs `wo_h7a`:** `+0.00 pp` (95% CI `[0.0, 0.0] pp`, W/L/T=`0/0/240`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_h3v4`:** `+0.41 pp` (95% CI `[0.0, 1.25] pp`, W/L/T=`1/0/239`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_h7`:** `+0.41 pp` (95% CI `[-0.83, 2.08] pp`, W/L/T=`2/1/237`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_h5`:** `+0.00 pp` (95% CI `[0.0, 0.0] pp`, W/L/T=`0/0/240`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_h6`:** `+0.41 pp` (95% CI `[0.0, 1.25] pp`, W/L/T=`1/0/239`, `p_raw=1.0`, `p_holm=1.0`)
- **Full vs `wo_2hop`:** `+2.50 pp` (95% CI `[0.83, 4.58] pp`, W/L/T=`6/0/234`, `p_raw=0.03125`, `p_holm=0.1875`)
- **Full vs `wo_exec`:** `+10.41 pp` (95% CI `[6.25, 15.0] pp`, W/L/T=`27/2/211`, `p_raw=2e-06`, `p_holm=1.6e-05`)
