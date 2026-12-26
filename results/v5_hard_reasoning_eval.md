# Hard Multi-Hop, Dual-Entity, Polarity & Paraphrase Benchmark (16q / 4 Multi-Section Docs)

| Variant | Pass Rate | Strict Binary | Binary Acc | Fact Recall | Token F1 | Leakage | p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy Baseline RAG (0 Heads, Single-Pass) | 75.00% | 50.00% | 0.0% | 69.23% | 0.1927 | 0.00% | 73.7 |
| Homegrown AI v4.0 (6 Heads, Single-Pass) | 75.00% | 43.75% | 0.0% | 69.23% | 0.0875 | 0.00% | 264.5 |
| Homegrown AI v5.0 (6 Heads + 2-Hop Bridge + Compression) | 81.25% | 50.00% | 0.0% | 76.92% | 0.1300 | 0.00% | 252.4 |
