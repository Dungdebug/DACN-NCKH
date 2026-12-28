"""
Unit & Integration Tests for Struct-HOPE AI v8.0 Core Components:
  - TokenInteractionSuite (Head 7A MaxSim, Head 7B Cross-Attn, H3v4, H5v2 Multi-Span/Null, H6v6 Clause NLI)
  - FactGraphIndex (Rigid Code/Version/Dimension Grounding, Superlatives, Comparison Tables)
  - Iterative 2-Hop Bridge Controller (Hop-1 -> Hop-2 -> Hop-3 bounded recovery)
  - ContextResolver v2 (3-turn contrast shift & pronoun resolution)
  - Conversational NotebookLM Studio Router (Quiz / Audio / 2-Doc Compare / Synthesis Directives)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.unified_encoder.token_interaction import TokenInteractionSuite, decode_multispan_from_outputs
from webapp.cms_memory import ContextResolver
from webapp.rag_engine import DocChunk
from webapp.reasoning.fact_graph import FactGraphIndex
from webapp.reasoning.multihop_controller import run_iterative_multihop_recovery
from webapp.studio.chat_router import detect_synthesis_directives


def test_token_interaction_suite_shapes_and_multispan_decoder() -> None:
    suite = TokenInteractionSuite()
    B, Lq, Lp, D = 2, 10, 24, 384
    qh = torch.randn(B, Lq, D)
    qm = torch.ones(B, Lq)
    ph = torch.randn(B, Lp, D)
    pm = torch.ones(B, Lp)
    lex = torch.zeros(B, 4)
    pol = torch.zeros(B, 12)

    q_ctx, q_64, q_w = suite.encode_query_tokens(qh, qm)
    p_ctx, p_64 = suite.encode_bi_tokens(ph, pm)
    out = suite.forward_pair(
        q_ctx, q_64, q_w, qm, p_ctx, p_64, pm,
        lex_feats=lex, pol_feats=pol, run_sufficiency=True, run_span=True, run_nli=True,
    )
    assert out["maxsim_score"].shape == (B,)
    assert out["maxsim_stats"].shape == (B, 6)
    assert out["sufficiency_logits"].shape == (B, 6)
    assert out["nli_logits"].shape == (B, 3)
    assert out["span"]["start_logits"].shape == (B, Lp)
    assert out["span"]["bio_logits"].shape == (B, Lp, 3)

    # Verify Null-Span abstention when null_logit dominates
    passage = "Biến tần Helios-K7 đạt hiệu suất 94.5% và công suất 18 kW."
    spans = [(0, 4), (5, 14), (15, 20), (21, 26)]
    s_log = torch.tensor([0.1, 0.2, 0.1, 0.0])
    e_log = torch.tensor([0.1, 0.2, 0.1, 0.0])
    bio_log = torch.zeros(4, 3)
    dec_null = decode_multispan_from_outputs(passage, spans, s_log, e_log, bio_log, null_logit=8.0)
    assert dec_null["abstained"] is True


def test_fact_graph_grounding_superlative_and_table() -> None:
    chunks = [
        DocChunk(
            chunk_id="c1",
            doc_id="d1",
            doc_name="solar_2024.md",
            section="Biến tần 2024",
            text="Bản 2024 dùng biến tần Helios-K5 đạt hiệu suất 94.5% và công suất 18 kW.",
            page_number=1,
        ),
        DocChunk(
            chunk_id="c2",
            doc_id="d2",
            doc_name="solar_2026.md",
            section="Biến tần 2026",
            text="Bản 2026 nâng cấp biến tần Helios-K7 đạt hiệu suất 97.2% và công suất 24 kW.",
            page_number=1,
        ),
    ]
    fg = FactGraphIndex.build_from_chunks(chunks)

    # Grounded entity passes; unseen rigid code, future year, and missing monetary dimension refuse
    assert fg.audit_query_grounding("Hiệu suất biến tần Helios-K7 bản 2026 là bao nhiêu?").ok is True
    assert fg.audit_query_grounding("Biến tần Helios-K9 có hiệu suất bao nhiêu?").ok is False
    assert fg.audit_query_grounding("Bản 2028 có hiệu suất bao nhiêu?").ok is False
    assert fg.audit_query_grounding("Giá bán biến tần Helios-K7 là bao nhiêu đồng?").ok is False

    # Superlative resolution + SI unit normalization (1 kW MUST beat 900 W!)
    sup = fg.resolve_superlative_entity("Mẫu biến tần nào có hiệu suất cao nhất?")
    assert sup is not None
    assert "Helios-K7" in sup[0]

    fg_units = FactGraphIndex.build_from_chunks([
        DocChunk(chunk_id="u1", doc_id="u", doc_name="u.md", section="Power", text="Node-A consumes 900 W.", page_number=1),
        DocChunk(chunk_id="u2", doc_id="u", doc_name="u.md", section="Power", text="Node-B consumes 1 kW.", page_number=1),
    ])
    sup_pw = fg_units.resolve_superlative_entity("Which node has the highest power?")
    assert sup_pw is not None and "Node-B" in sup_pw[0]

    # Comparison table with deltas
    tbl = fg.build_comparison_table(["Helios-K5", "Helios-K7"], is_vi=True)
    assert tbl is not None
    assert "94.5%" in tbl and "97.2%" in tbl and "+2.7 %" in tbl


def test_iterative_multihop_2hop_recovery() -> None:
    chunks = [
        DocChunk(
            chunk_id="h1",
            doc_id="port",
            doc_name="port.md",
            section="Bến cảng",
            text="Cầu tàu số 7 tại Cảng Cái Mép lắp đặt cẩu giàn Mariner-C7 chuyên bốc dỡ container.",
            page_number=1,
        ),
        DocChunk(
            chunk_id="h2",
            doc_id="port",
            doc_name="port.md",
            section="Thông số cẩu giàn",
            text="Cẩu giàn Mariner-C7 có sức nâng tối đa 65 tấn và tầm với 22 hàng container.",
            page_number=2,
        ),
    ]
    initial_cits = [
        {
            "index": 1,
            "doc_id": "port",
            "doc_name": "port.md",
            "chunk_id": "h1",
            "section": "Bến cảng",
            "text": chunks[0].text,
        }
    ]
    updated, bridges, tel = run_iterative_multihop_recovery(
        "Cẩu giàn lắp đặt tại Cầu tàu số 7 có sức nâng tối đa bao nhiêu tấn?",
        initial_cits,
        chunks,
        {"port": "port.md"},
    )
    assert any("Mariner-C7" in b for b in bridges)
    assert any(c["chunk_id"] == "h2" for c in updated)
    assert tel["hops_executed"] >= 1


def test_context_resolver_v2_contrast_shift_and_pronoun() -> None:
    history = [
        {"role": "user", "content": "Hiệu suất biến tần bản 2024 là bao nhiêu?"},
        {"role": "assistant", "content": "**Trọng tâm:** 94.5% — Bản 2024 dùng biến tần Helios-K5."},
    ]
    conv_state = {
        "active_topic": "Biến tần 2024",
        "entities": ["Helios-K5"],
        "last_query": "Hiệu suất biến tần bản 2024 là bao nhiêu?",
        "last_answer": "**Trọng tâm:** 94.5% — Bản 2024 dùng biến tần Helios-K5.",
        "comparison_winner": "Helios-K7",
    }
    res_shift = ContextResolver.resolve(
        query="Còn bản 2026 thì sao?",
        history=history,
        conv_state=conv_state,
    )
    assert res_shift["was_contextualized"] is True
    assert "2026" in res_shift["resolved_query"]
    assert "2024" not in res_shift["resolved_query"]

    res_pron = ContextResolver.resolve(
        query="Nó tiêu thụ bao nhiêu kW?",
        history=[
            {"role": "user", "content": "So sánh Helios-K5 và Helios-K7, mẫu nào hiệu suất cao hơn?"},
            {"role": "assistant", "content": "**Helios-K7** (97.2%) cao hơn Helios-K5 (94.5%)."},
        ],
        conv_state=conv_state,
    )
    assert res_pron["was_contextualized"] is True
    assert "Helios-K7" in res_pron["resolved_query"]


def test_synthesis_directives_detection() -> None:
    d1 = detect_synthesis_directives("Giải thích dễ hiểu hơn và lập bảng so sánh")
    assert d1["depth_mode"] == "simple"
    assert d1["force_table"] is True
    d2 = detect_synthesis_directives("Giải thích sâu hơn về cơ chế MaxSim")
    assert d2["depth_mode"] == "deep"
    assert d2["force_table"] is False
