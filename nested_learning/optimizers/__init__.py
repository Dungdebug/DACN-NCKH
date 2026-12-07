"""
Expressive Optimizers from Nested Learning (arXiv:2512.24695v1).
"""

from nested_learning.optimizers.dgd import DeltaGD, dgd_step_matrix
from nested_learning.optimizers.momentum_variants import (
    DeltaMomentumOptimizer,
    FeatureMapMomentumOptimizer,
    DeepMomentumGD,
)
from nested_learning.optimizers.m3 import (
    M3Optimizer,
    MuonOptimizer,
    AdaMuonOptimizer,
    newton_schulz_orthogonalize,
)

__all__ = [
    "DeltaGD",
    "dgd_step_matrix",
    "DeltaMomentumOptimizer",
    "FeatureMapMomentumOptimizer",
    "DeepMomentumGD",
    "M3Optimizer",
    "MuonOptimizer",
    "AdaMuonOptimizer",
    "newton_schulz_orthogonalize",
]
