"""
Complete Paper Reproduction Experiment Suite (arXiv:2512.24695v1 — Sections 4 & 9.1–9.7).
"""

from nested_learning.experiments.exp_optimizers import (
    run_figure4_toy_curvature,
    run_orthogonal_continual_tasks,
    run_m3_vs_adamw_muon_benchmark,
    run_figure12_optimizer_efficiency,
)
from nested_learning.experiments.exp_cms_and_niah import (
    compute_chrf,
    run_figure6_class_incremental_learning,
    run_cms_levels_experiment,
    run_figure8_ctnl_translation,
)
from nested_learning.experiments.exp_long_context import (
    run_table1_niah_suite,
    run_figure9_babilong_benchmark,
    run_figure10_context_usage_perplexity,
)
from nested_learning.experiments.exp_lm_and_benchmarks import (
    train_hope_lm_with_checkpoint,
    run_table2_lm_and_reasoning,
    run_table3_short_in_context_recall,
    run_table4_mad_synthetic,
)
from nested_learning.experiments.exp_hope_and_ablations import (
    run_table5_formal_language_recognition,
    run_table5_parity_state_tracking,
    run_table6_hope_ablation_study,
)
from nested_learning.experiments.exp_real_datasets import (
    prepare_real_lm_corpus_on_cpu,
    run_real_pretrain_and_wikitext,
    run_live_checkpoint_inference_action,
    run_real_context_usage_fig10,
    run_real_table6_ablations,
    run_real_qasper_cms,
    run_real_squad_and_babilong,
    run_real_dbpedia_continual_learning,
    run_real_figure12_optimizer_efficiency,
)

__all__ = [
    "run_figure4_toy_curvature",
    "run_orthogonal_continual_tasks",
    "run_m3_vs_adamw_muon_benchmark",
    "run_figure12_optimizer_efficiency",
    "compute_chrf",
    "run_figure6_class_incremental_learning",
    "run_cms_levels_experiment",
    "run_figure8_ctnl_translation",
    "run_table1_niah_suite",
    "run_figure9_babilong_benchmark",
    "run_figure10_context_usage_perplexity",
    "train_hope_lm_with_checkpoint",
    "run_table2_lm_and_reasoning",
    "run_table3_short_in_context_recall",
    "run_table4_mad_synthetic",
    "run_table5_formal_language_recognition",
    "run_table5_parity_state_tracking",
    "run_table6_hope_ablation_study",
    "prepare_real_lm_corpus_on_cpu",
    "run_real_pretrain_and_wikitext",
    "run_live_checkpoint_inference_action",
    "run_real_context_usage_fig10",
    "run_real_table6_ablations",
    "run_real_qasper_cms",
    "run_real_squad_and_babilong",
    "run_real_dbpedia_continual_learning",
    "run_real_figure12_optimizer_efficiency",
]
