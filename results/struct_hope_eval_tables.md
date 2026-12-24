# Struct-HOPE Quantitative Evaluation Report

## Table 1: Main Fair Comparison — 50M Pretrain & Milestones

| Model | Tokens | Val PPL | Doc Loss | Sec Loss | QA EM (%) | QA F1 (%) | ROUGE-L (%) | VRAM (MB) | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_hope` | 40,960,000 | 156.581 | 5.13124 | 5.14171 | 0.0 | 2.08 | 0.0 | 310.41 | 24078.6 |
| `struct_hope` | 40,960,000 | 157.329 | 5.13324 | 5.14338 | 0.0 | 2.08 | 4.21 | 311.21 | 20711.9 |
| `baseline_hope_20m` | 20,004,864 | 238.533 | 5.52493 | 5.52447 | 0.0 | 0.0 | 0.0 | 311.72 | 26520.1 |
| `struct_hope_20m` | 20,004,864 | 240.484 | 5.53151 | 5.52857 | 0.0 | 1.33 | 0.0 | 311.21 | 20509.5 |
| `struct_hope_sft` | 5,668,127 | 176.985 | 5.3246 | 5.32827 | 0.0 | 1.85 | 7.08 | 305.84 | 19570.7 |

## Table 2: Fair 20M Ablation Study (Identical 20M Cosine LR Schedule)

| Model | Tokens | Val PPL | Doc Loss | Sec Loss | QA EM (%) | QA F1 (%) | ROUGE-L (%) | VRAM (MB) | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
