"""
HOPE & Hope-Attention Architectures (Section 8 & Section 9.1 of arXiv:2512.24695v1).
"""

from nested_learning.hope.blocks import CausalSoftmaxAttention, HOPEBlock
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel

__all__ = [
    "CausalSoftmaxAttention",
    "HOPEBlock",
    "HOPELanguageModel",
    "PretrainedCMSLanguageModel",
]
