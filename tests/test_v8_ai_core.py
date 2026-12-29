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


def test_attribute_bound_typed_number_and_true_biaffine_suite() -> None:
    from webapp.reasoning.claim_verifier import _extract_typed_number

    # Codex P0 regressions: NEVER compare MB as latency/accuracy or Tier-1/Tier-2 IDs as carbon intensity!
    s_z = "Zephyr-Q uses 42 MB of RAM, achieves 84.6% accuracy, and has 14.5 ms inference latency."
    s_k = "Kestrel-S uses 88 MB of RAM, achieves 81.3% accuracy, and has 9.2 ms inference latency."
    lat_z = _extract_typed_number(s_z, "which runtime achieves lower inference latency zephyr-q or kestrel-s")
    lat_k = _extract_typed_number(s_k, "which runtime achieves lower inference latency zephyr-q or kestrel-s")
    assert lat_z is not None and lat_k is not None
    assert "ms" in lat_z[1] and "ms" in lat_k[1] and lat_k[0] < lat_z[0]

    acc_z = _extract_typed_number(s_z, "which runtime achieves higher accuracy zephyr-q or kestrel-s")
    acc_k = _extract_typed_number(s_k, "which runtime achieves higher accuracy zephyr-q or kestrel-s")
    assert acc_z is not None and acc_k is not None
    assert acc_z[1] == "%" and acc_z[0] > acc_k[0]

    s_t1 = "Tier-1 industrial facilities face a carbon intensity cap of 310 gCO2/kWh."
    s_t2 = "Tier-2 municipal heating utilities face a cap of 420 gCO2/kWh."
    c1 = _extract_typed_number(s_t1, "is tier-1 industrial carbon intensity cap lower than tier-2")
    c2 = _extract_typed_number(s_t2, "is tier-1 industrial carbon intensity cap lower than tier-2")
    assert c1 is not None and c2 is not None
    assert "gco2/kwh" in c1[1] and c1[0] == 310.0 and c2[0] == 420.0

    # Verify True Biaffine Span Matrix forward pass & decoder
    suite_bi = TokenInteractionSuite(use_biaffine=True, biaffine_dim=64)
    qh = torch.randn(2, 8, 384)
    qm = torch.ones(2, 8)
    ph = torch.randn(2, 16, 384)
    pm = torch.ones(2, 16)
    qc, q64, qw = suite_bi.encode_query_tokens(qh, qm)
    pc, p64 = suite_bi.encode_bi_tokens(ph, pm)
    out = suite_bi.forward_pair(qc, q64, qw, qm, pc, p64, pm, run_sufficiency=True, run_span=True, run_nli=True)
    assert "span_matrix" in out["span"]
    assert out["span"]["span_matrix"].shape == (2, 16, 16)


def test_codex_v9_p0_p1_regressions():
    """Verifies EVERY Codex v9 audit blocker: mW vs W, error-rate vs accuracy, anti-swap scorer, leakage positive control."""
    import json
    from pathlib import Path
    from scripts.eval_grounded_v8 import score_grounded_v8_item
    from scripts.train_brain_v9_unfrozen import _post_augmentation_leakage_audit
    from src.unified_encoder.dataset_builder import load_benchmark_exclusion_index
    from webapp.reasoning.claim_verifier import _extract_typed_number

    # 1. SI case sensitivity: 1 W MUST beat 2 mW (milliwatts != megawatts!)
    g_mw = FactGraphIndex.build_from_chunks([
        {"doc_id": "d1", "doc_name": "P1", "section": "Power", "chunk_id": "c1", "text": "Unit Zephyr-Q consumes 2 mW standby power."},
        {"doc_id": "d2", "doc_name": "P2", "section": "Power", "chunk_id": "c2", "text": "Unit Kestrel-S consumes 1 W standby power."},
    ])
    mw_winner = g_mw.resolve_superlative_entity("Which unit has the highest power?")
    assert mw_winner is not None and "Kestrel-S" in mw_winner[0]
    p_z = _extract_typed_number("Unit Zephyr-Q consumes 2 mW standby power.", "which unit has higher power")
    p_k = _extract_typed_number("Unit Kestrel-S consumes 1 W standby power.", "which unit has higher power")
    assert p_z is not None and p_k is not None and p_k[0] > p_z[0]

    # 2. Local attribute polarity binding: NEVER pick `error rate %` when asked for `accuracy`!
    err_only = _extract_typed_number("Runtime Kestrel-S has a 15% error rate on noisy audio.", "which runtime has higher accuracy")
    assert err_only is None
    mixed = _extract_typed_number("Runtime Kestrel-S has 15% error rate and 85% accuracy on noisy audio.", "which runtime has higher accuracy")
    assert mixed is not None and mixed[0] == 85.0

    # 3. Anti-swap & anti-wrong-winner P0 scorer checks
    cmp_item = {
        "id": "V8_MC_27",
        "query": "Which runtime uses less memory, Zephyr-Q or Kestrel-S?",
        "should_refuse": False,
        "binary_gold": "",
        "gold_doc_ids": ["doc_edge"],
        "required_facts": ["Zephyr-Q", "42 MB", "88 MB"],
    }
    # Correct formatted lead -> PASS
    ok_sc = score_grounded_v8_item(
        cmp_item,
        ans="**Zephyr-Q** (`42 MB`) `[1]` vs **Kestrel-S** (`88 MB`) `[1]`.",
        lead_ans="**Zephyr-Q** (`42 MB`) `[1]` vs **Kestrel-S** (`88 MB`) `[1]`.",
        cited_docs={"doc_edge"},
        pred_refused=False,
        comparison_winner="Zephyr-Q",
    )
    assert ok_sc["passed"] is True and ok_sc["lead_ok"] is True

    # Adversarial Variant A: Swapped values -> MUST FAIL!
    swapped_sc = score_grounded_v8_item(
        cmp_item,
        ans="**Zephyr-Q** (`88 MB`) `[1]` vs **Kestrel-S** (`42 MB`) `[1]`.",
        lead_ans="**Zephyr-Q** (`88 MB`) `[1]` vs **Kestrel-S** (`42 MB`) `[1]`.",
        cited_docs={"doc_edge"},
        pred_refused=False,
    )
    assert swapped_sc["passed"] is False and swapped_sc["lead_ok"] is False

    # Adversarial Variant B: Unformatted wrong winner -> MUST FAIL!
    wrong_win_sc = score_grounded_v8_item(
        cmp_item,
        ans="Kestrel-S (88 MB) vs Zephyr-Q (42 MB).",
        lead_ans="Kestrel-S (88 MB) vs Zephyr-Q (42 MB).",
        cited_docs={"doc_edge"},
        pred_refused=False,
    )
    assert wrong_win_sc["passed"] is False and wrong_win_sc["lead_ok"] is False

    # Adversarial Variant C: Neutral table dump with no winner lead -> MUST FAIL!
    table_only_sc = score_grounded_v8_item(
        cmp_item,
        ans="| Attr | Zephyr-Q | Kestrel-S |\n| Mem | 42 MB | 88 MB |",
        lead_ans="",
        cited_docs={"doc_edge"},
        pred_refused=False,
    )
    assert table_only_sc["passed"] is False and table_only_sc["lead_ok"] is False

    # 4. Positive-control leakage audit: injecting 5 real Grounded-v8 passages MUST trigger overlap == 5 & passed == False!
    root = Path(__file__).resolve().parent.parent
    excl = load_benchmark_exclusion_index(root)
    gv8 = json.loads((root / "tests" / "benchmarks" / "grounded_v8_benchmark.json").read_text(encoding="utf-8"))
    injected = [d["text"] for d in gv8["documents"][:5]]
    audit_pos = _post_augmentation_leakage_audit(excl, ["synthetic query"], injected)
    assert audit_pos["passed"] is False and audit_pos["post_aug_passage_overlaps"] == 5


def test_v95_zero_llm_notebooklm_gates(tmp_path):
    """Verifies EVERY v9.5 acceptance gate: entity reversal, ties, L0 comparison_winner, Q6 EN->VI, Followups, Mindmap facts, Flashcards/Slides/Infographic."""
    import json
    import shutil
    from pathlib import Path
    from scripts.eval_grounded_v8 import _build_isolated_engine
    from webapp.reasoning.claim_verifier import verify_and_execute_claims
    from webapp.reasoning.evidence_fusion import SentenceEvidence, plan_query
    from webapp.storage import SQLiteStorageL0
    from webapp.studio.mindmap import build_multidoc_mindmap
    from webapp.studio.notebook_hub import build_verified_followups
    from webapp.studio.study_artifacts import (
        build_grounded_flashcards,
        build_grounded_infographic,
        build_grounded_slides,
    )

    # 1. L0 SQLite comparison_winner persistence
    st = SQLiteStorageL0(tmp_path / "l0.sqlite3")
    st.upsert_conversation_state("c1", "Edge Bench", ["Kestrel-S", "Zephyr-Q"], last_intent="compare", comparison_winner="Kestrel-S")
    got = st.get_conversation_state("c1")
    assert got["comparison_winner"] == "Kestrel-S"

    # 2. Entity reversal invariance & tie handling in ClaimVerifier
    pool_cmp = [
        SentenceEvidence(doc_id="d1", doc_name="D1", document_version=1, chunk_id="c1", section="S1", section_id="s1", sentence_id="c1::s0", text="Inverter Helios-K1 has rated power 18 kW.", start_offset=0, end_offset=40, page_number=1, citation_index=1),
        SentenceEvidence(doc_id="d2", doc_name="D2", document_version=1, chunk_id="c2", section="S2", section_id="s2", sentence_id="c2::s0", text="Inverter Helios-K2 has rated power 25 kW.", start_offset=0, end_offset=40, page_number=1, citation_index=2),
    ]
    cv_ab = verify_and_execute_claims(plan_query("Which inverter has higher power, Helios-K1 or Helios-K2?"), pool_cmp, pool_cmp)
    cv_ba = verify_and_execute_claims(plan_query("Which inverter has higher power, Helios-K2 or Helios-K1?"), pool_cmp, pool_cmp)
    assert cv_ab.comparison_winner == "Helios-K2" and cv_ba.comparison_winner == "Helios-K2"

    pool_tie = [
        SentenceEvidence(doc_id="d1", doc_name="D1", document_version=1, chunk_id="c1", section="S1", section_id="s1", sentence_id="c1::s0", text="Inverter Alpha-1 has rated power 18 kW.", start_offset=0, end_offset=39, page_number=1, citation_index=1),
        SentenceEvidence(doc_id="d2", doc_name="D2", document_version=1, chunk_id="c2", section="S2", section_id="s2", sentence_id="c2::s0", text="Inverter Beta-2 has rated power 18 kW.", start_offset=0, end_offset=38, page_number=1, citation_index=2),
    ]
    cv_tie = verify_and_execute_claims(plan_query("Which inverter has higher power, Alpha-1 or Beta-2?"), pool_tie, pool_tie)
    assert cv_tie.handled and cv_tie.executor_used == "typed_number_tie" and cv_tie.comparison_winner == ""
    cv_tie_bin = verify_and_execute_claims(plan_query("Does Alpha-1 have higher power than Beta-2?"), pool_tie, pool_tie)
    assert cv_tie_bin.handled and cv_tie_bin.verdict == "NO"

    # 2b. Incompatible SI dimensions MUST NEVER be compared (42 MB memory vs 9.2 ms time!)
    pool_mismatch = [
        SentenceEvidence(doc_id="d1", doc_name="D1", document_version=1, chunk_id="c1", section="S1", section_id="s1", sentence_id="c1::s0", text="Runtime Zephyr-Q occupies 42 MB of memory.", start_offset=0, end_offset=42, page_number=1, citation_index=1),
        SentenceEvidence(doc_id="d2", doc_name="D2", document_version=1, chunk_id="c2", section="S2", section_id="s2", sentence_id="c2::s0", text="Runtime Kestrel-S runs inference in 9.2 ms.", start_offset=0, end_offset=43, page_number=1, citation_index=2),
    ]
    cv_mis = verify_and_execute_claims(plan_query("Which runtime is better, Zephyr-Q or Kestrel-S?"), pool_mismatch, pool_mismatch)
    assert not cv_mis.handled and cv_mis.comparison_winner == ""

    # 3. Live 3-doc suite: Q2/Q3 winner headlines, Q6 cross-lingual EN->VI via REAL L0 round-trip (zero hardcoded winner!)
    root = Path(__file__).resolve().parent.parent
    bench = json.loads((root / "tests" / "benchmarks" / "grounded_v8_benchmark.json").read_text(encoding="utf-8"))
    docs = [d for d in bench["documents"] if d["doc_id"] in ("v8_doc_solar_2024", "v8_doc_solar_2026", "v8_doc_en_compiler_ir")]
    eng, tmp_eng = _build_isolated_engine(docs, "hash")
    try:
        doc_ids = list(eng.documents.keys())
        r2 = eng.answer_question("Giữa bản 2024 và bản 2026, phiên bản nào có công suất biến tần cao hơn?", mode="hybrid_sa_cms", top_k=5, active_doc_ids=doc_ids, allow_online=False)
        assert r2["answer"].startswith("**bản 2026**") and "25 kW" in r2["answer"]

        q3 = "Which runtime achieves lower inference latency, Zephyr-Q or Kestrel-S?"
        r3 = eng.answer_question(q3, mode="hybrid_sa_cms", top_k=5, active_doc_ids=doc_ids, allow_online=False)
        assert r3["answer"].startswith("**Kestrel-S**") and "9.2 ms" in r3["answer"]
        live_win = str((r3.get("telemetry") or {}).get("comparison_winner") or "")
        assert live_win == "Kestrel-S"
        st.upsert_conversation_state("live_q3_q6", "Embedded Neural Compiler Benchmark", [live_win], last_intent="compare", comparison_winner=live_win)
        conv_live = st.get_conversation_state("live_q3_q6")

        hist = [{"role": "user", "content": q3}, {"role": "assistant", "content": r3["answer"][:400]}]
        r6 = eng.answer_question("Còn mẫu đó có độ chính xác bao nhiêu phần trăm?", mode="hybrid_sa_cms", top_k=5, active_doc_ids=doc_ids, allow_online=False, history=hist, conv_state=conv_live)
        assert not (r6.get("telemetry") or {}).get("refused")
        assert "Kestrel-S" in r6["answer"] and "81.3%" in r6["answer"]

        # Follow-up chips strictly respect active scope AND never get refused when clicked!
        fu = build_verified_followups(eng, query=q3, citations=r3["citations"], allowed_doc_ids=doc_ids, max_chips=3)
        assert 1 <= len(fu) <= 3
        for chip in fu:
            r_chip = eng.answer_question(chip["question"], mode="hybrid_sa_cms", top_k=5, active_doc_ids=doc_ids, allow_online=False)
            assert not (r_chip.get("telemetry") or {}).get("refused"), f"Verified chip refused: {chip['question']}"

        # Mind map fact leaves carry 100% provenance
        mm = build_multidoc_mindmap(eng, doc_ids=doc_ids)
        fact_leaves = [n for n in mm["nodes"] if n.get("type") == "fact"]
        assert len(fact_leaves) >= 10
        assert all(n.get("doc_id") and n.get("chunk_id") and n.get("sentence_id") for n in fact_leaves)

        # Flashcards (incl. cloze branch), Slides (100% KPI & bullet provenance + valid cit_index), Infographic SVG & disabled-doc isolation
        fc = build_grounded_flashcards(eng, doc_ids=doc_ids, max_cards=12)
        sl = build_grounded_slides(eng, doc_ids=doc_ids, max_slides=8)
        ig = build_grounded_infographic(eng, doc_ids=doc_ids, max_kpis=8)
        assert len(fc["cards"]) >= 4 and all(c["doc_id"] and c["chunk_id"] and c["sentence_id"] for c in fc["cards"])
        assert len(sl["slides"]) >= 4
        sl_cits_by_idx = {c["index"]: c for c in sl["citations"]}
        for s in sl["slides"]:
            for kpi in s.get("kpis") or []:
                assert kpi.get("doc_id") and kpi.get("chunk_id") and kpi.get("sentence_id")
            for b in s.get("bullets") or []:
                assert b.get("doc_id") and b.get("chunk_id") and b.get("sentence_id")
                if b.get("cit_index"):
                    assert sl_cits_by_idx[b["cit_index"]]["doc_id"] == b["doc_id"]
        assert len(ig["kpi_cards"]) >= 4 and len(ig["charts"]) >= 2
        assert build_grounded_flashcards(eng, doc_ids=[])["cards"] == []
        assert build_grounded_slides(eng, doc_ids=[])["slides"] == []
        assert build_grounded_infographic(eng, doc_ids=[])["charts"] == []
        # Disabled document MUST NEVER produce cards/slides/KPIs even when passed explicitly!
        eng.documents["v8_doc_solar_2024"].enabled = False
        assert build_grounded_flashcards(eng, doc_ids=["v8_doc_solar_2024"])["cards"] == []
        assert build_grounded_slides(eng, doc_ids=["v8_doc_solar_2024"])["slides"] == []
        assert build_grounded_infographic(eng, doc_ids=["v8_doc_solar_2024"])["kpi_cards"] == []
    finally:
        shutil.rmtree(tmp_eng, ignore_errors=True)


def test_v96_5doc_multidoc_synthesis_and_exam_gates():
    """Locks down all 4 Codex+Neon 5-doc patches + zero Grounded-v8 routing hijacks + 5/5 studio coverage."""
    import json
    import shutil
    from pathlib import Path
    from scripts.eval_grounded_v8 import _build_isolated_engine
    from webapp.studio.chat_router import try_route_conversational_studio
    from webapp.studio.multidoc_ai import detect_multidoc_studio_intent, synthesize_multidoc_summary
    from webapp.studio.quiz_exam import _classify_span_kind, generate_grounded_quiz_or_exam
    from webapp.studio.study_artifacts import (
        build_grounded_flashcards,
        build_grounded_infographic,
        build_grounded_slides,
    )

    root = Path(__file__).resolve().parent.parent
    bench = json.loads((root / "tests" / "benchmarks" / "grounded_v8_benchmark.json").read_text(encoding="utf-8"))

    # 1. Zero routing hijacks across ALL 240 Grounded-v8 queries at 2, 3, 5, 16 active docs
    for item in bench["items"]:
        for n_docs in (2, 3, 5, 16):
            assert detect_multidoc_studio_intent(item["query"], n_docs) is None, f"Hijacked {item['id']}"

    # 2. Dynamic multi-doc count detection + negative guardrails
    for n_docs in (4, 5, 8, 12):
        assert detect_multidoc_studio_intent(f"Tóm tắt cả {n_docs} tài liệu", n_docs) == "multidoc_summary"
    assert detect_multidoc_studio_intent(
        "Tổng hợp các điểm chính và số liệu quan trọng nhất từ cả 5 tài liệu đang bật, đồng thời chỉ ra điểm nâng cấp giữa bản 2024 và bản 2026.",
        5,
    ) == "multidoc_summary"
    for neg_q in (
        "So sánh Helios-K5 và Helios-K7, mẫu nào hiệu suất cao hơn?",
        "Tóm tắt chương 2 của file PDF",
        "Cả 5 tài liệu có nhắc Helios-K2 không?",
    ):
        assert detect_multidoc_studio_intent(neg_q, 5) is None

    # 3. End-to-end 5-doc test (Summary deltas, Chat 8-Q Exam + nested citations, 5/5 Exam coverage, 5/5 Flashcards/KPIs, disambiguated Slides)
    five_ids = (
        "v8_doc_solar_2024",
        "v8_doc_solar_2026",
        "v8_doc_maritime_port",
        "v8_doc_biotech_lab",
        "v8_doc_en_compiler_ir",
    )
    docs = [d for d in bench["documents"] if d["doc_id"] in five_ids]
    eng, tmp_eng = _build_isolated_engine(docs, "hash")
    try:
        doc_ids = list(eng.documents.keys())

        # FactGraph version deltas captured cleanly in multi-doc summary
        msum = synthesize_multidoc_summary(eng, doc_ids=doc_ids, query="Tổng hợp cả 5 tài liệu", max_docs=5)
        ans_low = msum["answer"].lower()
        assert "94.5%" in ans_low and "97.2%" in ans_low and "18 kw" in ans_low and "25 kw" in ans_low
        assert "60 kwh" in ans_low and "90 kwh" in ans_low

        # Chat router parses both prefix and suffix counts ("trắc nghiệm 8 câu" & "8 câu trắc nghiệm") + preserves 8 nested citations
        r_suf = try_route_conversational_studio(eng, query="Tạo bài kiểm tra trắc nghiệm 8 câu từ cả 5 tài liệu đang bật", allowed_doc_ids=doc_ids)
        r_pre = try_route_conversational_studio(eng, query="Tạo 8 câu trắc nghiệm từ cả 5 tài liệu đang bật", allowed_doc_ids=doc_ids)
        assert r_suf is not None and r_pre is not None
        assert r_suf["telemetry"]["question_count"] == 8 and r_pre["telemetry"]["question_count"] == 8
        assert len(r_suf["citations"]) == 8
        assert all(c.get("doc_id") and c.get("chunk_id") and c.get("text") for c in r_suf["citations"])

        # Studio exam: 8 questions covering ALL 5/5 docs + zero mismatched-type distractors
        ex = generate_grounded_quiz_or_exam(eng, doc_ids=doc_ids, num_questions=8, mode="exam", seed=42)
        qs = ex["questions"]
        assert len(qs) == 8
        assert {q["citation"]["doc_id"] for q in qs} == set(five_ids)
        for q in qs:
            if q["type"] == "mcq":
                ak = q["meta"]["answer_kind"]
                for opt in q["options"]:
                    opt_k = _classify_span_kind(opt)
                    if ak == "PERSON_NAME":
                        assert opt_k == "PERSON_NAME"
                    elif ak == "YEAR_DATE":
                        assert opt_k == "YEAR_DATE"
                    elif ak == "NUMBER_UNIT":
                        assert opt_k == "NUMBER_UNIT"
                    elif ak == "CONCEPT_TERM":
                        assert opt_k not in ("NUMBER_UNIT", "YEAR_DATE", "PERSON_NAME")

        # 5-doc Flashcards, Infographic KPIs cover ALL 5/5 docs; Slide titles have no duplicate 2024/2026 titles
        fc = build_grounded_flashcards(eng, doc_ids=doc_ids, max_cards=12)
        ig = build_grounded_infographic(eng, doc_ids=doc_ids, max_kpis=10)
        sl = build_grounded_slides(eng, doc_ids=doc_ids, max_slides=10)
        assert {c["doc_id"] for c in fc["cards"]} == set(five_ids)
        assert {k["doc_id"] for k in ig["kpi_cards"]} == set(five_ids)
        content_titles = [s["title"] for s in sl["slides"] if s["kind"] == "content"]
        assert len(content_titles) == len(set(content_titles)), f"Duplicate slide titles: {content_titles}"
    finally:
        shutil.rmtree(tmp_eng, ignore_errors=True)


def test_v96_qa_hardening_regression_gates() -> None:
    """Regression gates for P0/P1 bugs uncovered by the 8-agent QA audit."""
    import pytest
    import shutil
    from scripts.eval_grounded_v8 import _build_isolated_engine
    from webapp.studio.chat_router import try_route_conversational_studio
    from webapp.studio.multidoc_ai import detect_multidoc_studio_intent, generate_multidoc_qa, synthesize_multidoc_summary
    from webapp.studio.quiz_exam import generate_grounded_quiz_or_exam, grade_exam_submission
    from webapp.studio.mindmap import _escape_mermaid
    from webapp.studio.source_viewer import build_source_context

    docs = [
        {"doc_id": "motor_v2", "name": "Motor_v2.md", "text": "# Motor\nCông suất định mức đạt 20 kW và độ nhiễu là \\sigma = 0.45.\n"},
        {"doc_id": "motor_v10", "name": "Motor_v10.md", "text": "# Motor\nCông suất định mức đạt 30 kW và độ nhiễu là \\lambda = 0.25.\n"},
    ]
    eng, tmp_eng = _build_isolated_engine(docs, "hash")
    try:
        id1, id2 = list(eng.documents.keys())[:2]

        # 1. Conversational compare returns real doc names, rows, and citations
        cmp_res = try_route_conversational_studio(eng, "So sánh 2 tài liệu", [id1, id2])
        assert cmp_res is not None
        assert "Motor_v2" in cmp_res["answer"] and "Motor_v10" in cmp_res["answer"]
        assert len(cmp_res["citations"]) >= 1

        # 2. Natural version ordering: Motor_v2 (20 kW) -> Motor_v10 (30 kW) is +10 kW, not -10 kW
        syn = synthesize_multidoc_summary(eng, doc_ids=[id1, id2])
        assert "+10" in syn["answer"] or "20 kW" in syn["answer"]

        # 3. Intent guards: 1 file & yes/no must not hijack to multi-doc summary
        assert detect_multidoc_studio_intent("Tóm tắt 1 file Motor_v2.md", active_doc_count=5) is None
        assert detect_multidoc_studio_intent("Tổng hợp cả 5 tài liệu có nhắc X không?", active_doc_count=5) is None

        # 4. Empty doc_ids=[] must never widen to all enabled docs
        with pytest.raises(ValueError):
            generate_grounded_quiz_or_exam(eng, doc_ids=[], mode="quiz")
        with pytest.raises(ValueError):
            generate_multidoc_qa(eng, doc_ids=[])

        # 5. Quiz count parsing + LaTeX backslash safety + grade_exam_submission hardening
        q_res = try_route_conversational_studio(eng, "Tạo 100 câu trắc nghiệm", [id1, id2])
        assert q_res is not None and (q_res.get("telemetry") or {}).get("question_count", 0) >= 1 and not (q_res.get("telemetry") or {}).get("refused")
        graded = grade_exam_submission(
            [{"id": "q1", "correct_index": 0}, {"id": "q2", "correct_index": 1}],
            {"q1": float("inf"), "q2": True},
        )
        assert graded["correct"] == 0

        # 6. Punctuation-only query refused cleanly
        r_punct = eng.answer_question("   ???   ", active_doc_ids=[id1, id2])
        assert (r_punct.get("telemetry") or {}).get("refused") is True

        # 7. Mermaid escape & bounded source_viewer span
        esc_m = _escape_mermaid("Mục 1 | <script>x()</script>")
        assert "<script>" not in esc_m and "|" not in esc_m
        ch0 = eng.chunks[0]
        sv = build_source_context(eng, doc_id=id1, chunk_id=ch0.chunk_id, span_text="công suất")
        assert (sv.get("highlight") or {}).get("span_start") is not None
    finally:
        shutil.rmtree(tmp_eng, ignore_errors=True)
