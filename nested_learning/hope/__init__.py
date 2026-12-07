"""
HOPE & Hope-Attention Architectures + Paper Baselines (Section 5, 7.3, 8 & 9 of arXiv:2512.24695v1).
"""

from nested_learning.hope.blocks import CausalSoftmaxAttention, HOPEBlock
from nested_learning.hope.model import HOPELanguageModel
from nested_learning.hope.pretrained import PretrainedCMSLanguageModel
from nested_learning.hope.baselines import (
    LinearAttentionMixer,
    DeltaNetMixer,
    LSTMSequenceMixer,
    DuoAttentionMixer,
    EWCRegularizer,
    InCAExternalLearner,
)

__all__ = [
    "CausalSoftmaxAttention",
    "HOPEBlock",
    "HOPELanguageModel",
    "PretrainedCMSLanguageModel",
    "LinearAttentionMixer",
    "DeltaNetMixer",
    "LSTMSequenceMixer",
    "DuoAttentionMixer",
    "EWCRegularizer",
    "InCAExternalLearner",
]
