"""
Verification test for `struct_hope_stream` Bilingual 100M VI/EN checkpoint loader & tokenizer SHA-256 guard.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.struct_hope.models import HopeConfig, build_model
from webapp.neural_encoder import DEFAULT_STRUCT_HOPE_TOKENIZER, StructHopeHomegrownEncoder


BI_CKPT = ROOT / ".research" / "bilingual_100m_vi50" / "checkpoints" / "struct_hope_stream" / "best.pt"
BI_TOK = ROOT / ".research" / "bilingual_100m_vi50" / "data" / "bpe_8k_struct.json"


def test_build_model_supports_struct_hope_stream():
    cfg = HopeConfig(use_st_cms=True, use_struct_dgd=True, use_asymmetric_lite=True, use_elastic_anchor=False, per_stream_cms=True)
    m = build_model("struct_hope_stream", cfg)
    assert m.cfg.per_stream_cms is True
    assert m.cfg.use_elastic_anchor is False


@pytest.mark.skipif(not (BI_CKPT.is_file() and BI_TOK.is_file()), reason="Local bilingual 100M VI/EN checkpoint not present")
def test_bilingual_100m_checkpoint_loads_strictly_and_differs_in_tokenizer_sha256():
    enc = StructHopeHomegrownEncoder(checkpoint_path=BI_CKPT, tokenizer_path=BI_TOK, device="cpu", fusion_alpha=1.0)
    enc.ensure_loaded()
    vecs = enc.encode_passages(
        [
            "Chương trình kỹ sư khóa 2024 yêu cầu hoàn thành tối thiểu 150 tín chỉ.",
            "Virginia Commonwealth University was founded in 1838.",
        ],
        max_length=128,
        batch_size=2,
    )
    assert vecs.shape == (2, 384)
    assert np.isfinite(vecs).all()
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Confirm distinct tokenizer SHA-256 so incompatible heads are never silently mixed
    sha_default = hashlib.sha256(DEFAULT_STRUCT_HOPE_TOKENIZER.read_bytes()).hexdigest()[:16]
    sha_bi = hashlib.sha256(BI_TOK.read_bytes()).hexdigest()[:16]
    assert sha_default != sha_bi
