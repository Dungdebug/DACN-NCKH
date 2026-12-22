"""Tests for UIT-ViQuAD2.0 & ViMQA normalization, Head 3 integration, and SFT integration."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_vi_qa_datasets import (
    _build_head3_pairs_from_vimqa,
    _build_head3_pairs_from_viquad,
    _build_vimqa_sft_and_streams,
    _build_viquad_sft_and_streams,
    normalize_vimqa_row,
    normalize_viquad_row,
)
from src.unified_encoder.dataset_builder import _load_external_vi_qa_pairs


def test_normalize_viquad_answerable_and_unanswerable():
    raw_ans = {
        "id": "0001-0001-0001",
        "title": "Phạm Văn Đồng",
        "context": "Phạm Văn Đồng là Thủ tướng đầu tiên của nước CHXHCN Việt Nam. Ông từng dùng tên gọi Lâm Bá Kiệt tại Quế Lâm.",
        "question": "Tên gọi nào được Phạm Văn Đồng sử dụng tại Quế Lâm?",
        "answers": {"text": ["Lâm Bá Kiệt"], "answer_start": [85]},
        "is_impossible": False,
        "plausible_answers": None,
    }
    norm_ans = normalize_viquad_row(raw_ans, "train", 0)
    assert norm_ans is not None
    assert norm_ans["is_impossible"] is False
    assert norm_ans["answer"] == "Lâm Bá Kiệt"

    raw_unans = {
        "id": "0001-0001-0009",
        "title": "Phạm Văn Đồng",
        "context": "Phạm Văn Đồng là Thủ tướng đầu tiên của nước CHXHCN Việt Nam.",
        "question": "Ông học đại học nào tại Mỹ?",
        "answers": {"text": [], "answer_start": []},
        "is_impossible": True,
        "plausible_answers": {"text": ["Việt Nam"], "answer_start": [52]},
    }
    norm_unans = normalize_viquad_row(raw_unans, "train", 1)
    assert norm_unans is not None
    assert norm_unans["is_impossible"] is True
    assert norm_unans["answer"] == ""

    rng = random.Random(42)
    h3_pairs = _build_head3_pairs_from_viquad([norm_ans, norm_unans], "train", max_rows=10, rng=rng)
    pair_types = {p["pair_type"] for p in h3_pairs}
    assert "pos_viquad_span" in pair_types
    assert "partial_viquad_unans" in pair_types
    unans_pair = next(p for p in h3_pairs if p["pair_type"] == "partial_viquad_unans")
    assert unans_pair["rel_label"] == 1 and unans_pair["ans_label"] == 0

    sft_rows, pre_streams = _build_viquad_sft_and_streams([norm_ans, norm_unans])
    assert any(r["task"] == "QA" for r in sft_rows)
    assert any(r["task"] == "REFUSAL" for r in sft_rows)
    assert len(pre_streams) == 1


def test_normalize_vimqa_and_head3_loader(tmp_path: Path):
    raw_vm = {
        "id": "vm-001",
        "question": "Bộ phim năm 2001 của Maggie Gyllenhaal có kinh phí 4,5 triệu USD phải không?",
        "answer": "đúng",
        "type": "bridge",
        "context": {
            "title": ["Donnie Darko", "Kinh tế Việt Nam", "Maggie Gyllenhaal"],
            "sentences": [
                ["Donnie Darko là phim năm 2001.", "Bộ phim có kinh phí sản xuất 4,5 triệu USD."],
                ["Kinh tế Việt Nam tăng trưởng ổn định trong giai đoạn 2020-2025."],
                ["Maggie Gyllenhaal đóng vai phụ trong bộ phim Donnie Darko năm 2001."],
            ],
        },
        "supporting_facts": {
            "title": ["Maggie Gyllenhaal", "Donnie Darko"],
            "sent_id": [0, 1],
        },
    }
    norm = normalize_vimqa_row(raw_vm, "train", 0)
    assert norm is not None
    assert len(norm["paragraphs"]) == 3

    rng = random.Random(42)
    h3_pairs = _build_head3_pairs_from_vimqa([norm], "train", max_rows=10, rng=rng)
    assert any(p["pair_type"] == "pos_vimqa_support" and p["ans_label"] == 1 for p in h3_pairs)
    assert any(p["pair_type"] == "neg_vimqa_distractor" and p["ans_label"] == 0 for p in h3_pairs)

    sft_rows, pre_streams = _build_vimqa_sft_and_streams([norm])
    assert len(sft_rows) == 1 and sft_rows[0]["answer"] == "đúng"
    assert len(pre_streams) == 1

    # Verify dataset_builder external loader reads the exported JSONL cleanly
    out_file = tmp_path / "vi_qa_head3_train.jsonl"
    out_file.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in h3_pairs) + "\n", encoding="utf-8")
    loaded = _load_external_vi_qa_pairs(tmp_path, "train", max_pairs=100, rng=rng)
    assert len(loaded) == len(h3_pairs)
    assert all(len(p.lex_features) > 0 for p in loaded)
