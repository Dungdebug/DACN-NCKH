"""
Deep Self-Referential Titans module (Section 8.1 & 8.2 of arXiv:2512.24695v1).
"""

from nested_learning.titans.self_referential_titans import (
    DeepSelfReferentialTitans,
    CausalLocalConv1d,
    Residual2LayerMemoryInit,
    MEMORY_KEYS,
)

__all__ = [
    "DeepSelfReferentialTitans",
    "CausalLocalConv1d",
    "Residual2LayerMemoryInit",
    "MEMORY_KEYS",
]
