"""
Continuum Multi-Timescale Memory System (Section 7 of arXiv:2512.24695v1).
"""

from nested_learning.cms.blocks import StandardFFN, SwiGLUFFN, ResidualMLPBlock
from nested_learning.cms.continuum_memory import ContinuumMemorySystem
from nested_learning.cms.structure_aligned_cms import (
    DocumentUnit,
    DocumentStructureParser,
    StructureAlignedCMS,
    compute_qa_em_f1,
    normalize_qa_answer,
)

__all__ = [
    "StandardFFN",
    "SwiGLUFFN",
    "ResidualMLPBlock",
    "ContinuumMemorySystem",
    "DocumentUnit",
    "DocumentStructureParser",
    "StructureAlignedCMS",
    "compute_qa_em_f1",
    "normalize_qa_answer",
]
