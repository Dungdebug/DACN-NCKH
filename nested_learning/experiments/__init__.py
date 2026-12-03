"""
Paper Reproduction Experiment Suite (arXiv:2512.24695v1).
"""

from nested_learning.experiments.exp_optimizers import (
    run_figure4_toy_curvature,
    run_orthogonal_continual_tasks,
    run_m3_vs_adamw_muon_benchmark,
)
from nested_learning.experiments.exp_cms_and_niah import run_cms_levels_experiment
from nested_learning.experiments.exp_hope_and_ablations import (
    run_table5_parity_state_tracking,
    run_table6_hope_ablation_study,
)

__all__ = [
    "run_figure4_toy_curvature",
    "run_orthogonal_continual_tasks",
    "run_m3_vs_adamw_muon_benchmark",
    "run_cms_levels_experiment",
    "run_table5_parity_state_tracking",
    "run_table6_hope_ablation_study",
]
