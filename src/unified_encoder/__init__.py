"""
Unified Zero-LLM Homegrown Multi-Task Heads (`src.unified_encoder`).

Exports:
  - Constants: `STRUCTURE_LABELS`, `STRUCTURE_LABEL_TO_ID`, `STRUCTURE_ID_TO_LABEL`,
    `EMBED_DIM`, `LAYOUT_FEATURE_DIM`, `PAIR_LEXICAL_FEATURE_DIM`
  - Feature extractors: `extract_layout_features`, `extract_pair_lexical_features`
  - Models: `StructureClassifierHead`, `SentenceRefusalHead`, `UnifiedZeroLLMHeads`
  - Utilities: `set_deterministic_seed`, `normalize_vi_ascii`
"""

from src.unified_encoder.model import (
    DEFAULT_PROVENANCE,
    EMBED_DIM,
    LAYOUT_FEATURE_DIM,
    NUM_STRUCTURE_LABELS,
    PAIR_LEXICAL_FEATURE_DIM,
    STRUCTURE_ID_TO_LABEL,
    STRUCTURE_LABEL_TO_ID,
    STRUCTURE_LABELS,
    SentenceRefusalHead,
    StructureClassifierHead,
    UnifiedZeroLLMHeads,
    extract_layout_features,
    extract_pair_lexical_features,
    normalize_vi_ascii,
    set_deterministic_seed,
)

__all__ = [
    "DEFAULT_PROVENANCE",
    "EMBED_DIM",
    "LAYOUT_FEATURE_DIM",
    "NUM_STRUCTURE_LABELS",
    "PAIR_LEXICAL_FEATURE_DIM",
    "STRUCTURE_ID_TO_LABEL",
    "STRUCTURE_LABEL_TO_ID",
    "STRUCTURE_LABELS",
    "SentenceRefusalHead",
    "StructureClassifierHead",
    "UnifiedZeroLLMHeads",
    "extract_layout_features",
    "extract_pair_lexical_features",
    "normalize_vi_ascii",
    "set_deterministic_seed",
]
