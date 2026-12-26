# Head-by-Head Ablation Study — Homegrown AI v4.0 (6 Trained Heads, 114q / 69 Docs)

| Variant | Pass Rate | Strict Binary | Binary Acc | Recall@5 | Token F1 | Out Tokens | Leakage | H3 Fallback Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Homegrown AI v4.0 (H1-H6) | 73.68% | 69.30% | 16.7% | 99.02% | 0.1635 | 431.9 | 0.00% | 0 |
| w/o Head 6 (Polarity Yes/No) | 73.68% | 68.42% | 0.0% | 99.02% | 0.1634 | 431.6 | 0.00% | 0 |
| w/o Head 5 (AnswerSpan) | 73.68% | 69.30% | 16.7% | 99.02% | 0.1637 | 430.6 | 0.00% | 0 |
| w/o Head 4 (DocRouter) | 71.05% | 67.54% | 16.7% | 95.10% | 0.1634 | 426.7 | 3.92% | 0 |
| w/o Head 3 (SentenceRefusal) | 68.42% | 64.91% | 0.0% | 88.24% | 0.1643 | 382.4 | 0.00% | 0 |
| w/o Head 2 (Structure) | 73.68% | 69.30% | 16.7% | 99.02% | 0.1640 | 429.9 | 0.00% | 0 |
| w/o Head 1 (Contrastive) | 72.81% | 68.42% | 16.7% | 99.02% | 0.1623 | 434.0 | 0.00% | 0 |
| Struct-HOPE + Hybrid (0 Heads) | 64.04% | 60.53% | 0.0% | 87.25% | 0.1521 | 412.3 | 5.88% | 0 |
| Legacy Baseline RAG (Hash, 0 Heads) | 56.14% | 52.63% | 0.0% | 88.24% | 0.1843 | 263.6 | 0.00% | 0 |
