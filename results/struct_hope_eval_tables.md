# Struct-HOPE Quantitative Evaluation Report

## Table 1: Main Comparison — 100M Pretrain & Stage 2 SFT

| Model | Tokens | Val PPL | Doc Loss | Sec Loss | QA EM (%) | QA F1 (%) | ROUGE-L (%) | VRAM (MB) | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_hope` | 100,003,840 | 27.946 | 3.34105 | 3.38586 | 5.0 | 8.55 | 0.51 | 310.41 | 10374.1 |
| `struct_hope` | 100,003,840 | 27.672 | 3.3377 | 3.3812 | 5.0 | 9.17 | 0.6 | 310.46 | 9933.0 |
| `baseline_hope_sft` | 5,998,651 | 39.864 | 3.73836 | 3.77457 | 6.0 | 11.64 | 4.29 | 307.12 | 10322.9 |
| `struct_hope_sft` | 3,817,289 | 39.352 | 3.73506 | 3.7693 | 8.0 | 13.86 | 4.69 | 306.59 | 10026.7 |

## Table 2: Fair 20M Ablation Study (Identical 20M Cosine LR Schedule)

| Model | Tokens | Val PPL | Doc Loss | Sec Loss | QA EM (%) | QA F1 (%) | ROUGE-L (%) | VRAM (MB) | tok/s |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `struct_hope_20m_fair` | 20,008,960 | 108.518 | 4.69502 | 4.71463 | 4.0 | 4.0 | 2.68 | 311.21 | 8315.8 |
| `ablation_no_st_cms` | 20,008,960 | 108.802 | 4.70406 | 4.72193 | 4.0 | 4.0 | 8.16 | 310.46 | 10061.0 |
| `ablation_no_struct_dgd` | 20,008,960 | 108.328 | 4.69424 | 4.71573 | 1.0 | 1.11 | 10.66 | 311.18 | 9886.6 |
