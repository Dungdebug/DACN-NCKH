"""
Unit & Integration Tests for Struct-HOPE v7.0 Grounded Reasoning:
  - Sentence Evidence Fusion (exact Unicode offsets, dual-entity coverage)
  - Per-Entity Claim Verifier + Typed Relation Executor (3-state YES/NO/UNKNOWN, dates, numbers, city levels)
  - Missing-Entity Abstention (no guessing when Entity B is absent)
  - Upstream Batch Head 5 Lead Answer + VCU 1838 vs 1854 role disambiguation
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.reasoning import (
    build_grounded_lead_answer,
    build_sentence_evidence_pool,
    plan_query,
    select_evidence_chain,
)
from webapp.reasoning.evidence_fusion import split_sentences_with_offsets


def test_sentence_offsets_exact_unicode_vietnamese():
    txt = (
        "# Quy chế 2024\n\n"
        "Học bổng loại Giỏi yêu cầu điểm trung bình từ 3.20 trở lên và điểm rèn luyện từ 80 điểm. "
        "Giảng viên hướng dẫn là TS. Phạm Minh Tuấn tại tòa nhà H6."
    )
    sents = split_sentences_with_offsets(txt)
    assert len(sents) == 2, f"Expected 2 clean body sentences (protected 3.20 and TS.), got: {sents}"
    for s_txt, start, end in sents:
        assert txt[start:end] == s_txt, f"Offset mismatch: {txt[start:end]!r} != {s_txt!r}"


def test_dual_entity_binary_and_typed_comparisons():
    cits_geo = [
        {
            "index": 1,
            "doc_id": "d_geo",
            "doc_name": "Geo.md",
            "chunk_id": "c1",
            "section": "Cities",
            "text": (
                "Yingkou is a prefecture-level city in Liaoning province, China. "
                "Fuding is a county-level city under Ningde in Fujian province, China. "
                "Elko Regional Airport is located in Elko, Nevada, United States. "
                "Gerald R. Ford International Airport is located near Grand Rapids, Michigan, United States. "
                "Virginia Commonwealth University (VCU) was founded in 1838 as the medical department of Hampden-Sydney College, becoming the Medical College of Virginia in 1854."
            ),
        }
    ]
    # 1. Yingkou vs Fuding -> NO (typed category compare)
    r1 = build_grounded_lead_answer("Are Yingkou and Fuding the same level of city?", cits_geo)
    assert r1.verdict == "NO"
    assert "prefecture-level" in r1.lead_answer and "county-level" in r1.lead_answer

    # 2. Elko (Nevada) + Gerald R. Ford (Michigan) both in Michigan? -> NO
    r2 = build_grounded_lead_answer(
        "Are Elko Regional Airport and Gerald R. Ford International Airport both located in Michigan?",
        cits_geo,
    )
    assert r2.verdict == "NO"

    # 3. VCU founding year (1838 vs 1854) -> MUST pick 1838!
    r3 = build_grounded_lead_answer("In what year was Virginia Commonwealth University (VCU) founded?", cits_geo)
    assert r3.lead_span == "1838"
    assert r3.highlight_target is not None
    sp_a, sp_b = r3.highlight_target["span_start"], r3.highlight_target["span_end"]
    assert cits_geo[0]["text"][sp_a:sp_b] == "1838"


def test_age_comparison_and_missing_entity_abstention():
    cits_bio = [
        {
            "index": 1,
            "doc_id": "d_bio",
            "doc_name": "Bio.md",
            "chunk_id": "c1",
            "section": "Biographies",
            "text": (
                "Terry Richardson is an American fashion photographer born on August 14, 1965 in New York City. "
                "Annie Morton is an American fashion model born on October 8, 1970 in Pennsylvania."
            ),
        }
    ]
    r_old = build_grounded_lead_answer("Who is older, Annie Morton or Terry Richardson?", cits_bio)
    assert "Terry Richardson" in r_old.lead_answer
    assert "1965" in r_old.lead_answer and "1970" in r_old.lead_answer

    # Missing entity (Ansel Adams not in corpus) -> MUST abstain cleanly!
    r_miss = build_grounded_lead_answer("Who is older, Terry Richardson or Ansel Adams?", cits_bio)
    assert r_miss.abstain_missing_entity is True
    assert r_miss.verdict == "UNKNOWN"
    assert any("Ansel Adams" in m for m in r_miss.missing_entities)


def test_single_entity_negation_alignment_vi_and_en():
    cits_vi = [
        {
            "index": 1,
            "doc_id": "d_edge",
            "doc_name": "Edge.md",
            "chunk_id": "c1",
            "section": "Edge",
            "text": (
                "Nút biên Gamma-3 chỉ hỗ trợ bộ nhớ eMMC dung lượng 64 GB và không hỗ trợ tăng tốc GPU. "
                "Atlas-Mini was trained exclusively on local Vietnamese and English corpora without external LLM APIs."
            ),
        }
    ]
    r_no = build_grounded_lead_answer("Nút biên Gamma-3 có hỗ trợ tăng tốc GPU không?", cits_vi)
    assert r_no.verdict == "NO"
    assert r_no.lead_answer.startswith("**Không.**")

    # Double negation alignment: "trained without external LLM APIs?" matches "without external LLM APIs" -> YES!
    r_yes = build_grounded_lead_answer("Was Atlas-Mini trained without external LLM APIs?", cits_vi)
    assert r_yes.verdict == "YES"
    assert r_yes.lead_answer.startswith("**Yes.**")

    # P0-2 Numeric contradiction guard: query asks "32 GB" while source says "16 GB" -> MUST be NO!
    cits_ram = [
        {
            "index": 1,
            "doc_id": "d_hw",
            "doc_name": "HW.md",
            "chunk_id": "c1",
            "section": "Specs",
            "text": "Máy chủ EdgeFlow hỗ trợ bộ nhớ RAM 16 GB và ổ cứng NVMe 512 GB.",
        }
    ]
    r_contra = build_grounded_lead_answer("Máy chủ EdgeFlow có hỗ trợ bộ nhớ RAM 32 GB không?", cits_ram)
    assert r_contra.verdict == "NO", f"Expected NO for 32 GB vs 16 GB contradiction, got {r_contra}"

    # P0-2 QUIC vs TCP TLS latency discrimination (18 ms vs 45 ms in same sentence)
    cits_net = [
        {
            "index": 1,
            "doc_id": "d_net",
            "doc_name": "Net.md",
            "chunk_id": "c1",
            "section": "Transport",
            "text": "Hệ thống sử dụng giao thức QUIC trên nền UDP để giảm độ trễ bắt tay xuống 18 ms so với 45 ms của TCP TLS.",
        }
    ]
    r_quic = build_grounded_lead_answer("Độ trễ bắt tay của giao thức QUIC trong EdgeFlow v3 là bao nhiêu ms?", cits_net)
    assert r_quic.lead_span == "18 ms" or "18 ms" in r_quic.lead_answer
