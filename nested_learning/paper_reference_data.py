"""
Complete Numerical Reference Registry from Nested Learning: The Illusion of Deep Learning Architecture
(Behrouz, Razaviyayn, Zhong, Mirrokni — Google Research / NeurIPS 2025, arXiv:2512.24695v1).

Contains 100% verbatim numbers from Tables 1, 2, 3, 4, 5, 6 and exact experimental metadata /
conclusions from Figures 4, 6, 7, 8, 9, 10, 11, 12 in `2512.24695v1.pdf`.
"""

from typing import Any, Dict, List

PAPER_METADATA: Dict[str, Any] = {
    "title": "Nested Learning: The Illusion of Deep Learning Architecture",
    "authors": [
        "Ali Behrouz",
        "Meisam Razaviyayn",
        "Peilin Zhong",
        "Vahab Mirrokni",
    ],
    "affiliation": "Google Research",
    "venue": "NeurIPS 2025",
    "arxiv_id": "2512.24695v1",
}

# =============================================================================
# TABLE 1 (Section 9.2, Page 35): Needle-In-A-Haystack (RULER) — 6 Tasks x 3 Context Lengths
# =============================================================================
PAPER_TABLE_1_NIAH: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {
    "single_needle": {
        "S-NIAH-1 (pass-key retrieval)": {
            "Transformer":    {"4K": 88.6, "8K": 76.4, "16K": 79.8},
            "Hope-Attention": {"4K": 100.0, "8K": 100.0, "16K": 100.0},
            "RWKV-7":         {"4K": 100.0, "8K": 100.0, "16K": 99.6},
            "Comba":          {"4K": 100.0, "8K": 100.0, "16K": 99.4},
            "DLA":            {"4K": 96.4, "8K": 71.2, "16K": 44.0},
            "Titans":         {"4K": 100.0, "8K": 100.0, "16K": 100.0},
            "Hope":           {"4K": 100.0, "8K": 100.0, "16K": 100.0},
        },
        "S-NIAH-2 (number in haystack)": {
            "Transformer":    {"4K": 100.0, "8K": 98.8, "16K": 94.2},
            "Hope-Attention": {"4K": 100.0, "8K": 98.4, "16K": 94.4},
            "RWKV-7":         {"4K": 93.8, "8K": 44.8, "16K": 12.6},
            "Comba":          {"4K": 92.6, "8K": 47.2, "16K": 13.4},
            "DLA":            {"4K": 79.6, "8K": 42.6, "16K": 28.2},
            "Titans":         {"4K": 99.6, "8K": 84.6, "16K": 75.4},
            "Hope":           {"4K": 99.2, "8K": 88.4, "16K": 78.2},
        },
        "S-NIAH-3 (uuid in haystack)": {
            "Transformer":    {"4K": 78.0, "8K": 69.2, "16K": 40.8},
            "Hope-Attention": {"4K": 76.8, "8K": 68.8, "16K": 42.4},
            "RWKV-7":         {"4K": 63.8, "8K": 13.2, "16K": 5.8},
            "Comba":          {"4K": 62.4, "8K": 13.8, "16K": 7.4},
            "DLA":            {"4K": 18.2, "8K": 8.8, "16K": 4.0},
            "Titans":         {"4K": 74.2, "8K": 42.8, "16K": 21.2},
            "Hope":           {"4K": 73.2, "8K": 46.2, "16K": 24.8},
        },
    },
    "multi_needle": {
        "MK-NIAH-1 (multi-key line retrieval)": {
            "Transformer":    {"4K": 79.4, "8K": 83.0, "16K": 61.4},
            "Hope-Attention": {"4K": 80.2, "8K": 84.8, "16K": 60.8},
            "RWKV-7":         {"4K": 21.4, "8K": 18.8, "16K": 9.6},
            "Comba":          {"4K": 21.4, "8K": 19.4, "16K": 8.2},
            "DLA":            {"4K": 27.4, "8K": 20.0, "16K": 11.8},
            "Titans":         {"4K": 26.4, "8K": 23.6, "16K": 8.2},
            "Hope":           {"4K": 29.4, "8K": 24.8, "16K": 14.8},
        },
        "MQ-NIAH (multi-query)": {
            "Transformer":    {"4K": 58.9, "8K": 48.0, "16K": 29.8},
            "Hope-Attention": {"4K": 60.4, "8K": 47.8, "16K": 30.6},
            "RWKV-7":         {"4K": 20.4, "8K": 14.8, "16K": 8.6},
            "Comba":          {"4K": 21.8, "8K": 15.2, "16K": 6.4},
            "DLA":            {"4K": 26.4, "8K": 22.0, "16K": 6.4},
            "Titans":         {"4K": 22.8, "8K": 19.8, "16K": 9.4},
            "Hope":           {"4K": 31.7, "8K": 24.8, "16K": 14.2},
        },
        "MV-NIAH (multi-value)": {
            "Transformer":    {"4K": 37.5, "8K": 34.1, "16K": 21.5},
            "Hope-Attention": {"4K": 35.2, "8K": 34.4, "16K": 24.8},
            "RWKV-7":         {"4K": 16.2, "8K": 13.4, "16K": 6.8},
            "Comba":          {"4K": 16.5, "8K": 13.5, "16K": 7.2},
            "DLA":            {"4K": 25.6, "8K": 12.8, "16K": 9.6},
            "Titans":         {"4K": 24.6, "8K": 15.1, "16K": 8.2},
            "Hope":           {"4K": 31.4, "8K": 17.2, "16K": 11.4},
        },
    },
}

# =============================================================================
# TABLE 2 (Section 9.3, Page 37): Language Modeling & Common-Sense Reasoning
# =============================================================================
PAPER_TABLE_2_LM_REASONING: Dict[str, List[Dict[str, Any]]] = {
    "760M_30B": [
        {"model": "Transformer++",  "wiki_ppl": 24.18, "lmb_ppl": 24.27, "lmb_acc": 37.1, "piqa": 67.2, "hellaswag": 43.8, "winogrande": 53.0, "arc_e": 65.6, "arc_c": 33.4, "siqa": 39.1, "boolq": 61.7, "avg": 50.11},
        {"model": "Samba*",         "wiki_ppl": 21.07, "lmb_ppl": 22.85, "lmb_acc": 39.2, "piqa": 68.9, "hellaswag": 47.8, "winogrande": 53.1, "arc_e": 65.8, "arc_c": 34.9, "siqa": 38.9, "boolq": 63.1, "avg": 51.46},
        {"model": "RetNet",         "wiki_ppl": 25.77, "lmb_ppl": 24.19, "lmb_acc": 34.5, "piqa": 66.8, "hellaswag": 41.2, "winogrande": 51.9, "arc_e": 63.6, "arc_c": 32.5, "siqa": 38.8, "boolq": 56.2, "avg": 48.19},
        {"model": "DeltaNet",       "wiki_ppl": 24.52, "lmb_ppl": 24.38, "lmb_acc": 36.8, "piqa": 67.3, "hellaswag": 44.5, "winogrande": 51.8, "arc_e": 64.2, "arc_c": 32.7, "siqa": 39.6, "boolq": 60.1, "avg": 49.63},
        {"model": "RWKV-7",         "wiki_ppl": 23.75, "lmb_ppl": 23.08, "lmb_acc": 37.1, "piqa": 67.3, "hellaswag": 47.6, "winogrande": 52.2, "arc_e": 64.7, "arc_c": 34.2, "siqa": 39.4, "boolq": 61.9, "avg": 50.55},
        {"model": "Comba",          "wiki_ppl": 22.41, "lmb_ppl": 22.19, "lmb_acc": 37.5, "piqa": 66.9, "hellaswag": 48.2, "winogrande": 52.4, "arc_e": 65.1, "arc_c": 34.1, "siqa": 40.1, "boolq": 62.8, "avg": 50.89},
        {"model": "TTT",            "wiki_ppl": 24.17, "lmb_ppl": 23.51, "lmb_acc": 34.7, "piqa": 67.3, "hellaswag": 43.9, "winogrande": 51.0, "arc_e": 64.5, "arc_c": 33.8, "siqa": 40.2, "boolq": 59.6, "avg": 47.32},
        {"model": "Miras (Memora)", "wiki_ppl": 22.28, "lmb_ppl": 22.31, "lmb_acc": 38.2, "piqa": 67.8, "hellaswag": 49.3, "winogrande": 53.3, "arc_e": 63.6, "arc_c": 36.1, "siqa": 40.9, "boolq": 63.0, "avg": 51.53},
        {"model": "DLA",            "wiki_ppl": 23.12, "lmb_ppl": 22.09, "lmb_acc": 36.1, "piqa": 68.0, "hellaswag": 47.9, "winogrande": 52.7, "arc_e": 65.8, "arc_c": 34.6, "siqa": 39.1, "boolq": 59.6, "avg": 50.48},
        {"model": "Titans",         "wiki_ppl": 20.08, "lmb_ppl": 21.52, "lmb_acc": 38.1, "piqa": 69.1, "hellaswag": 48.5, "winogrande": 52.7, "arc_e": 66.2, "arc_c": 35.7, "siqa": 40.3, "boolq": 62.8, "avg": 51.68},
        {"model": "Hope",           "wiki_ppl": 18.68, "lmb_ppl": 20.07, "lmb_acc": 38.8, "piqa": 69.2, "hellaswag": 49.1, "winogrande": 53.6, "arc_e": 66.8, "arc_c": 36.1, "siqa": 41.2, "boolq": 63.4, "avg": 52.28},
    ],
    "1.3B_100B": [
        {"model": "Transformer++",  "wiki_ppl": 17.92, "lmb_ppl": 17.73, "lmb_acc": 42.6, "piqa": 71.4, "hellaswag": 52.3, "winogrande": 54.1, "arc_e": 69.9, "arc_c": 36.5, "siqa": 41.8, "boolq": 58.4, "avg": 53.38},
        {"model": "Samba*",         "wiki_ppl": 16.15, "lmb_ppl": 13.21, "lmb_acc": 45.2, "piqa": 71.5, "hellaswag": 53.8, "winogrande": 55.8, "arc_e": 69.1, "arc_c": 36.7, "siqa": 40.6, "boolq": 63.0, "avg": 54.46},
        {"model": "RetNet",         "wiki_ppl": 18.91, "lmb_ppl": 17.04, "lmb_acc": 41.2, "piqa": 71.3, "hellaswag": 49.1, "winogrande": 55.2, "arc_e": 67.5, "arc_c": 34.1, "siqa": 41.4, "boolq": 61.0, "avg": 52.60},
        {"model": "DeltaNet",       "wiki_ppl": 18.62, "lmb_ppl": 17.10, "lmb_acc": 41.6, "piqa": 70.1, "hellaswag": 49.4, "winogrande": 52.7, "arc_e": 67.6, "arc_c": 35.2, "siqa": 39.7, "boolq": 54.8, "avg": 51.39},
        {"model": "RWKV-7",         "wiki_ppl": 18.44, "lmb_ppl": 15.96, "lmb_acc": 46.7, "piqa": 72.4, "hellaswag": 54.9, "winogrande": 57.5, "arc_e": 71.6, "arc_c": 38.2, "siqa": 40.7, "boolq": 60.4, "avg": 55.30},
        {"model": "Comba",          "wiki_ppl": 18.16, "lmb_ppl": 14.87, "lmb_acc": 46.9, "piqa": 73.1, "hellaswag": 54.5, "winogrande": 57.7, "arc_e": 72.0, "arc_c": 39.1, "siqa": 40.2, "boolq": 60.6, "avg": 55.39},
        {"model": "TTT",            "wiki_ppl": 18.42, "lmb_ppl": 14.51, "lmb_acc": 46.8, "piqa": 72.9, "hellaswag": 55.2, "winogrande": 59.0, "arc_e": 71.8, "arc_c": 39.5, "siqa": 39.8, "boolq": 59.6, "avg": 55.58},
        {"model": "Miras (Memora)", "wiki_ppl": 15.90, "lmb_ppl": 12.04, "lmb_acc": 48.7, "piqa": 73.1, "hellaswag": 56.0, "winogrande": 57.4, "arc_e": 71.5, "arc_c": 37.9, "siqa": 40.2, "boolq": 61.3, "avg": 55.76},
        {"model": "DLA",            "wiki_ppl": 16.31, "lmb_ppl": 12.29, "lmb_acc": 44.5, "piqa": 70.6, "hellaswag": 53.9, "winogrande": 54.2, "arc_e": 69.6, "arc_c": 36.0, "siqa": 40.8, "boolq": 60.2, "avg": 53.72},
        {"model": "Titans",         "wiki_ppl": 15.60, "lmb_ppl": 11.41, "lmb_acc": 49.1, "piqa": 73.1, "hellaswag": 56.3, "winogrande": 59.8, "arc_e": 72.4, "arc_c": 40.8, "siqa": 42.1, "boolq": 61.0, "avg": 56.82},
        {"model": "Hope",           "wiki_ppl": 14.39, "lmb_ppl": 10.08, "lmb_acc": 51.0, "piqa": 73.9, "hellaswag": 57.5, "winogrande": 61.2, "arc_e": 73.8, "arc_c": 42.7, "siqa": 42.8, "boolq": 61.4, "avg": 58.04},
    ],
}

# =============================================================================
# TABLE 3 (Section 9.4, Page 38): Short In-Context Recall Tasks
# =============================================================================
PAPER_TABLE_3_SHORT_ICR: List[Dict[str, Any]] = [
    {"model": "Transformers", "SWDE": 71.4, "NQ": 22.0, "DROP": 23.9, "FDA": 67.3, "SQUAD": 39.4, "TQA": 59.1},
    {"model": "RWKV-7",       "SWDE": 52.3, "NQ": 17.8, "DROP": 21.7, "FDA": 32.8, "SQUAD": 28.5, "TQA": 56.2},
    {"model": "Comba",        "SWDE": 53.9, "NQ": 19.1, "DROP": 21.9, "FDA": 35.5, "SQUAD": 30.2, "TQA": 56.4},
    {"model": "Titans",       "SWDE": 60.8, "NQ": 20.3, "DROP": 22.0, "FDA": 37.6, "SQUAD": 31.8, "TQA": 57.5},
    {"model": "Hope",         "SWDE": 65.9, "NQ": 21.2, "DROP": 22.8, "FDA": 41.9, "SQUAD": 33.0, "TQA": 57.7},
]

# =============================================================================
# TABLE 4 (Section 9.4, Page 38): MAD Synthetic Benchmark (Poli et al. 2024)
# =============================================================================
PAPER_TABLE_4_MAD: List[Dict[str, Any]] = [
    {"model": "Transformers", "Compression": 49.4, "ICR": 100.0, "Fuzzy_ICR": 47.9, "Selective_Copying": 96.2, "Memorization": 83.7},
    {"model": "RWKV-7",       "Compression": 45.1, "ICR": 100.0, "Fuzzy_ICR": 32.8, "Selective_Copying": 95.6, "Memorization": 82.2},
    {"model": "Comba",        "Compression": 46.3, "ICR": 100.0, "Fuzzy_ICR": 32.8, "Selective_Copying": 96.4, "Memorization": 82.9},
    {"model": "Titans",       "Compression": 49.8, "ICR": 100.0, "Fuzzy_ICR": 50.0, "Selective_Copying": 99.4, "Memorization": 83.4},
    {"model": "Hope",         "Compression": 51.2, "ICR": 100.0, "Fuzzy_ICR": 52.1, "Selective_Copying": 99.7, "Memorization": 85.2},
]

# =============================================================================
# TABLE 5 (Section 9.5, Page 38): Formal Language Recognition (Irie et al. 2023)
# =============================================================================
PAPER_TABLE_5_FORMAL_LANG: List[Dict[str, Any]] = [
    {"model": "LSTM",        "parallel_training": False, "Parity": [100.0, 100.0], "aa_star": [100.0, 100.0], "abab_star": [100.0, 100.0], "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
    {"model": "Transformer", "parallel_training": True,  "Parity": [46.4, 0.0],    "aa_star": [0.0, 0.0],     "abab_star": [0.0, 0.0],     "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
    {"model": "Linear",      "parallel_training": True,  "Parity": [78.1, 0.0],    "aa_star": [0.0, 0.0],     "abab_star": [0.0, 0.0],     "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
    {"model": "DeltaNet",    "parallel_training": True,  "Parity": [98.2, 10.1],   "aa_star": [0.0, 0.0],     "abab_star": [0.0, 0.0],     "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
    {"model": "SRWM",        "parallel_training": False, "Parity": [100.0, 100.0], "aa_star": [100.0, 100.0], "abab_star": [100.0, 100.0], "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
    {"model": "Hope",        "parallel_training": True,  "Parity": [100.0, 100.0], "aa_star": [100.0, 100.0], "abab_star": [100.0, 100.0], "an_bn": [100.0, 100.0], "an_bn_cn": [100.0, 100.0], "Shuffle_2": [100.0, 100.0]},
]

# =============================================================================
# TABLE 6 (Section 9.6, Page 39): Ablation Study on HOPE
# =============================================================================
PAPER_TABLE_6_ABLATIONS: List[Dict[str, Any]] = [
    {"variant": "Hope",                   "lm_ppl": 12.24, "reasoning_acc": 58.1},
    {"variant": "w/o DGD",                "lm_ppl": 13.41, "reasoning_acc": 56.5},
    {"variant": "w/o Momentum",           "lm_ppl": 13.58, "reasoning_acc": 56.9},
    {"variant": "w/o weight decay",       "lm_ppl": 13.71, "reasoning_acc": 57.2},
    {"variant": "w/o CMS",                "lm_ppl": 13.04, "reasoning_acc": 57.3},
    {"variant": "w/o inner-projection k", "lm_ppl": 13.77, "reasoning_acc": 56.9},
    {"variant": "w/o inner-projection v", "lm_ppl": 13.90, "reasoning_acc": 55.1},
    {"variant": "w/o inner-projection q", "lm_ppl": 12.19, "reasoning_acc": 57.4},
]

# =============================================================================
# FIGURES METADATA & EXPERIMENTAL SPECIFICATIONS (Figures 4, 6, 7, 8, 9, 10, 11, 12)
# =============================================================================
PAPER_FIGURES_SPEC: Dict[str, Dict[str, Any]] = {
    "Figure 4": {
        "section": "4.4",
        "page": 20,
        "equation": "Eq. (53)",
        "title": "Optimization of time-varying curvature function psi(r, theta) = r^2 + k*(r - theta + alpha*sin(omega*r))^2",
        "initial_point": (-3.5, 2.0),
        "methods": ["Standard Momentum", "Delta Momentum"],
        "key_finding": "Delta Momentum converges faster to (0, 0) via gradient-dependent adaptive decay.",
    },
    "Figure 6": {
        "section": "9.1",
        "page": 33,
        "title": "Class-Incremental Learning in Text Classification",
        "backbones": ["Llama-3-3B", "Llama-3-8B"],
        "continual_pretraining_tokens": "15B tokens",
        "datasets": {
            "CLINC": {"in_scope_classes": 150, "domains": 10, "total_queries": 23700, "in_scope": 22500, "oos": 1200},
            "Banking": {"classes": 77, "total_examples": 3083, "note": "heavily imbalanced"},
            "DBpedia": {"classes": 70, "total_examples": 340000, "sampled_train": 10000, "sampled_test": 1000},
        },
        "baselines": ["ICL", "EWC (Kirkpatrick et al. 2017)", "InCA (Momeni et al. 2025)", "Hope (CMS)"],
        "key_finding": "HOPE achieves the highest accuracy across CLINC, Banking, and DBpedia over ICL, EWC, and InCA.",
    },
    "Figure 7": {
        "section": "9.1",
        "page": 34,
        "title": "Effect of Memory Levels (1..4) and Lowest Frequency (512, 2K, 8K) on In-Context Learning",
        "benchmarks": {
            "MK-NIAH (RULER)": {"metric": "Accuracy (higher is better)"},
            "LongHealth": {"docs": 20, "words_per_doc": "5.1K-6.8K", "questions": 200, "metric": "Accuracy (higher is better)"},
            "QASPER": {"papers": 1600, "qa_pairs": 5000, "metric": "Perplexity (lower is better)"},
        },
        "baselines": ["ICL (1-level)", "DuoAttention (Xiao et al. 2025)", "Hope-Attention (2, 3, 4 levels)"],
        "lowest_frequencies": [512, 2048, 8192],
        "key_finding": "More CMS levels improve ICL & long-context; Lowest Frequency = 2K offers optimal accuracy/speed tradeoff.",
    },
    "Figure 8": {
        "section": "9.1",
        "page": 35,
        "title": "Continual Translation of a Novel Language (CTNL) — MTOB (Kalamang) & Manchu -> English",
        "metric": "ChrF (x-axis: Manchu -> English, y-axis: Kalamang -> English)",
        "setups": [
            "Single-Language Baseline (Red points)",
            "Sequential Continual Learning (Blue points)",
        ],
        "models": ["ICL", "Hope-1", "Hope-2", "Hope-3"],
        "key_finding": "ICL suffers severe catastrophic forgetting in sequential setup; Hope-3 almost recovers single-language performance.",
    },
    "Figure 9": {
        "section": "9.2",
        "page": 35,
        "title": "BABILong Benchmark up to 10M Context Length",
        "models_zero_shot": ["GPT-4", "GPT-4o-mini", "Llama-3-8B", "Llama-3-8B + RAG"],
        "models_finetuned": ["RMT", "ARMT", "Titans", "Hope"],
        "context_range": "0K -> 10M tokens",
        "key_finding": "Large zero-shot models fail around 128K-256K; Titans/ARMT drop past 1M; Hope maintains strong performance up to 10M via CMS.",
    },
    "Figure 10": {
        "section": "9.6",
        "page": 39,
        "title": "Effect of Context Usage on Model Perplexity",
        "key_finding": "HOPE perplexity decreases monotonically as more context length is provided, confirming effective memory management.",
    },
    "Figure 11": {
        "section": "9.7",
        "page": 39,
        "title": "ViT Train and Test Loss on ImageNet-21K (11M images, 10,450 classes)",
        "scales": {
            "ViT-24M": {"patch_size": 16, "mlp_dim": 1536},
            "ViT-86M": {"patch_size": 16, "mlp_dim": 3072},
        },
        "optimizers": ["AdamW", "Muon", "M3"],
        "key_finding": "M3 achieves the lowest train and test loss compared to both AdamW and Muon across both ViT scales.",
    },
    "Figure 12": {
        "section": "9.7",
        "page": 39,
        "title": "Training Time Efficiency of Optimizers on 140M and 1.3B Transformer Language Models",
        "scales": ["140M", "1.3B"],
        "optimizers": ["Muon", "AdaMuon", "M3"],
        "key_finding": "M3 is slightly slower than Muon due to multi-scale momentum states, and achieves on-par efficiency with AdaMuon.",
    },
}


def get_complete_paper_reference() -> Dict[str, Any]:
    """Returns a unified dictionary containing every reported table and figure spec from arXiv:2512.24695v1."""
    return {
        "metadata": PAPER_METADATA,
        "table_1_niah": PAPER_TABLE_1_NIAH,
        "table_2_lm_reasoning": PAPER_TABLE_2_LM_REASONING,
        "table_3_short_icr": PAPER_TABLE_3_SHORT_ICR,
        "table_4_mad": PAPER_TABLE_4_MAD,
        "table_5_formal_languages": PAPER_TABLE_5_FORMAL_LANG,
        "table_6_ablations": PAPER_TABLE_6_ABLATIONS,
        "figures_spec": PAPER_FIGURES_SPEC,
    }


def render_paper_tables_markdown() -> str:
    """Renders all 6 numerical tables from arXiv:2512.24695v1 as clean GitHub-Flavored Markdown."""
    lines: List[str] = []
    lines.append("# Tổng Hợp Toàn Bộ Bảng Số Liệu Báo Cáo Gốc (`arXiv:2512.24695v1`)")
    lines.append("")

    # Table 1
    lines.append("## Table 1 — Needle-In-A-Haystack (RULER) (Section 9.2, Page 35)")
    lines.append("| Model | S-NIAH-1 (4K/8K/16K) | S-NIAH-2 (4K/8K/16K) | S-NIAH-3 (4K/8K/16K) | MK-NIAH-1 (4K/8K/16K) | MQ-NIAH (4K/8K/16K) | MV-NIAH (4K/8K/16K) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    models_t1 = ["Transformer", "Hope-Attention", "RWKV-7", "Comba", "DLA", "Titans", "Hope"]
    s_keys = list(PAPER_TABLE_1_NIAH["single_needle"].keys())
    m_keys = list(PAPER_TABLE_1_NIAH["multi_needle"].keys())
    for m in models_t1:
        cells = []
        for k in s_keys:
            d = PAPER_TABLE_1_NIAH["single_needle"][k][m]
            cells.append(f"{d['4K']} / {d['8K']} / {d['16K']}")
        for k in m_keys:
            d = PAPER_TABLE_1_NIAH["multi_needle"][k][m]
            cells.append(f"{d['4K']} / {d['8K']} / {d['16K']}")
        lines.append(f"| **{m}** | " + " | ".join(cells) + " |")
    lines.append("")

    # Table 2
    lines.append("## Table 2 — Language Modeling & Common-Sense Reasoning (Section 9.3, Page 37)")
    for scale_label, rows in [("760M params / 30B tokens", PAPER_TABLE_2_LM_REASONING["760M_30B"]),
                              ("1.3B params / 100B tokens", PAPER_TABLE_2_LM_REASONING["1.3B_100B"])]:
        lines.append(f"### {scale_label}")
        lines.append("| Model | Wiki. ppl↓ | LMB. ppl↓ | LMB. acc↑ | PIQA↑ | Hella.↑ | Wino.↑ | ARC-e↑ | ARC-c↑ | SIQA↑ | BoolQ↑ | Avg.↑ |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            lines.append(
                f"| **{r['model']}** | {r['wiki_ppl']:.2f} | {r['lmb_ppl']:.2f} | {r['lmb_acc']:.1f} | "
                f"{r['piqa']:.1f} | {r['hellaswag']:.1f} | {r['winogrande']:.1f} | {r['arc_e']:.1f} | "
                f"{r['arc_c']:.1f} | {r['siqa']:.1f} | {r['boolq']:.1f} | **{r['avg']:.2f}** |"
            )
        lines.append("")

    # Table 3
    lines.append("## Table 3 — Short In-Context Recall Tasks (Section 9.4, Page 38)")
    lines.append("| Model | SWDE | NQ | DROP | FDA | SQUAD | TQA |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in PAPER_TABLE_3_SHORT_ICR:
        lines.append(f"| **{r['model']}** | {r['SWDE']} | {r['NQ']} | {r['DROP']} | {r['FDA']} | {r['SQUAD']} | {r['TQA']} |")
    lines.append("")

    # Table 4
    lines.append("## Table 4 — MAD Synthetic Benchmark (Section 9.4, Page 38)")
    lines.append("| Model | Compression | ICR | Fuzzy ICR | Selective Copying | Memorization |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in PAPER_TABLE_4_MAD:
        lines.append(f"| **{r['model']}** | {r['Compression']} | {r['ICR']} | {r['Fuzzy_ICR']} | {r['Selective_Copying']} | {r['Memorization']} |")
    lines.append("")

    # Table 5
    lines.append("## Table 5 — Formal Language Recognition (Section 9.5, Page 38)")
    lines.append("| Model | Parallel | Parity (B0/B1) | (aa)* (B0/B1) | (abab)* (B0/B1) | a^n b^n (B0/B1) | a^n b^n c^n (B0/B1) | Shuffle-2 (B0/B1) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in PAPER_TABLE_5_FORMAL_LANG:
        par = "✓" if r["parallel_training"] else "✗"
        lines.append(
            f"| **{r['model']}** | {par} | {r['Parity'][0]}/{r['Parity'][1]} | "
            f"{r['aa_star'][0]}/{r['aa_star'][1]} | {r['abab_star'][0]}/{r['abab_star'][1]} | "
            f"{r['an_bn'][0]}/{r['an_bn'][1]} | {r['an_bn_cn'][0]}/{r['an_bn_cn'][1]} | "
            f"{r['Shuffle_2'][0]}/{r['Shuffle_2'][1]} |"
        )
    lines.append("")

    # Table 6
    lines.append("## Table 6 — Ablation Study on HOPE (Section 9.6, Page 39)")
    lines.append("| Variant | Language Modeling (ppl↓) | Reasoning (acc↑) |")
    lines.append("| :--- | :---: | :---: |")
    for r in PAPER_TABLE_6_ABLATIONS:
        lines.append(f"| **{r['variant']}** | {r['lm_ppl']:.2f} | {r['reasoning_acc']:.1f} |")
    lines.append("")

    return "\n".join(lines)
