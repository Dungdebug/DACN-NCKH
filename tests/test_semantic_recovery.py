"""
Independent Offline Unit & Adversarial Counterexample Tests for VI/EN Semantic Recovery.

100% offline, deterministic, zero external APIs/models/checkpoints.
Tests positive paraphrase recovery (VI<->VI, EN<->EN, VI<->EN, EN<->VI),
ablation toggle `USE_SEMANTIC_RECOVERY=0/1`, 2-tier Head 1+7A and 6-signal Head 7B+3v4
consensus gates, and strict safety preservation (entity/version, units, homographs, negation, OOS).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Sequence
import pytest

from webapp.evidence_verifier import EvidenceVerifier
from webapp.hybrid_retrieval.bm25_retriever import BM25Retriever
from webapp.hybrid_retrieval.models import CorpusView, FusedCandidate
from webapp.hybrid_retrieval.reranker import HybridReranker
from webapp.reasoning.claim_verifier import verify_and_execute_claims
from webapp.reasoning.evidence_fusion import (
    build_sentence_evidence_pool,
    fold_vi,
    plan_query,
    select_evidence_chain,
)
from webapp.reasoning.fact_graph import FactGraphIndex
from webapp.reasoning.semantic_recovery import (
    check_neural_paraphrase_consensus,
    compute_concept_bridge_hits,
    expand_concept_terms,
    is_semantic_recovery_enabled,
)
from webapp.section_pipeline import OutOfScopeGuard


@dataclass
class _FakeChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    section: str
    text: str
    section_path: str = ""
    page_number: int = 1
    is_boilerplate: bool = False
    tokens: List[str] = field(default_factory=list)
    token_counts: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.section_path:
            self.section_path = self.section
        if not self.tokens:
            self.tokens = [
                t for t in re.findall(r"[a-z0-9]+", fold_vi(f"{self.section} {self.text}"))
                if len(t) >= 2 or t.isdigit()
            ]
        if not self.token_counts:
            counts: Dict[str, int] = {}
            for tok in self.tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self.token_counts = counts


def _to_citation(chunk: _FakeChunk, ass: Any, index: int = 1) -> Dict[str, Any]:
    return {
        "index": index,
        "doc_id": chunk.doc_id,
        "doc_name": chunk.doc_name,
        "chunk_id": chunk.chunk_id,
        "section": chunk.section,
        "section_path": chunk.section_path,
        "page_number": chunk.page_number,
        "text": chunk.text,
        "evidence_label": ass.label,
        "evidence_score": ass.evidence_score,
        "evidence_reason": ass.reason,
    }


def _disable_real_neural_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_HEAD3_RERANK_REFUSAL", "0")
    monkeypatch.setenv("USE_HEAD7_TOKEN_INTERACTION", "0")
    monkeypatch.setenv("USE_HEAD3_V4", "0")
    monkeypatch.setenv("USE_HEAD6_POLARITY", "0")


def test_toggle_flag_disables_semantic_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    assert is_semantic_recovery_enabled() is False
    assert expand_concept_terms("Mức tiêu thụ điện của Kora-7 là bao nhiêu?") == []
    assert compute_concept_bridge_hits(
        "Mức tiêu thụ điện của Kora-7 là bao nhiêu?",
        "Thiết bị Kora-7 có công suất 45 W.",
        {"muc", "tieu", "thu", "dien", "kora", "7"},
        {"thiet", "bi", "kora", "7", "co", "cong", "suat", "45"},
    ) == (set(), [])
    assert check_neural_paraphrase_consensus(
        {"p_relevant": 0.9, "p_entity": 0.9, "p_attribute": 0.9, "p_compatible": 0.95, "p_answerable": 0.8},
        0.5,
        0.3,
        has_num_ok=True,
        rigid_code_mismatch=False,
        structural_marker_mismatch=False,
        vi_short_oos_block=False,
    ) == (False, "")

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    assert is_semantic_recovery_enabled() is True
    exp = expand_concept_terms("Mức tiêu thụ điện của Kora-7 là bao nhiêu?")
    assert "power" in exp or "suat" in exp


def test_vi_vi_paraphrase_recovery_and_ablation(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_real_neural_heads(monkeypatch)
    ch = _FakeChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_name="kora_spec.md",
        section="Thông số kỹ thuật",
        text="Thiết bị Kora-7 có công suất 45 W và tuổi thọ 4,000 chu kỳ sạc xả.",
    )
    query = "Mức tiêu thụ điện của Kora-7 là bao nhiêu?"

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    ver_off = EvidenceVerifier.verify(query, [(ch, 1.0)], allowed_doc_ids={"d1"})
    assert ver_off.should_answer is False

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    ver_on = EvidenceVerifier.verify(query, [(ch, 1.0)], allowed_doc_ids={"d1"})
    assert ver_on.should_answer is True
    assert ver_on.assessments[0].label == "direct_answer"
    assert "[sem_recovery_concept=power]" in ver_on.assessments[0].reason

    cit = _to_citation(ch, ver_on.assessments[0])
    assert OutOfScopeGuard.should_refuse(query, [cit]) is False

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    assert OutOfScopeGuard.should_refuse(query, [cit]) is True


def test_en_en_and_bilingual_paraphrase_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_real_neural_heads(monkeypatch)
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")

    cases = [
        (
            "What is the response time of Relay-4?",
            _FakeChunk("c_en", "d_en", "relay.md", "Performance", "Relay-4 achieves an inference latency of 12 ms under nominal load."),
        ),
        (
            "What is the lifting capacity of Crane-9?",
            _FakeChunk("c_envi", "d_envi", "crane.md", "Thông số", "Cẩu giàn Crane-9 có tải trọng tối đa 65 tấn tại cầu cảng."),
        ),
        (
            "Tuoi tho cua Cell-8 la bao nhieu?",
            _FakeChunk("c_vien", "d_vien", "cell.md", "Endurance", "Cell-8 maintains 3,500 full cycles before dropping below 80% retention."),
        ),
    ]
    for query, ch in cases:
        ver = EvidenceVerifier.verify(query, [(ch, 1.0)], allowed_doc_ids={ch.doc_id})
        assert ver.should_answer is True, f"Expected direct answer for paraphrase: {query}"
        cit = _to_citation(ch, ver.assessments[0])
        assert OutOfScopeGuard.should_refuse(query, [cit]) is False, f"OOS guard falsely refused: {query}"


def test_bm25_secondary_concept_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    ch_power = _FakeChunk("c1", "d1", "spec.md", "Power", "Thiết bị Kora-7 có công suất định mức 45 W.")
    ch_speed = _FakeChunk("c2", "d1", "spec.md", "Motion", "Tàu đạt vận tốc tối đa 180 km/h trên đường thử.")
    chunks = [ch_power, ch_speed]
    df: Dict[str, int] = {}
    for ch in chunks:
        for t in set(ch.tokens):
            df[t] = df.get(t, 0) + 1
    corpus = CorpusView(
        chunks=chunks,
        chunk_by_id={c.chunk_id: c for c in chunks},
        documents={},
        df=df,
        avg_dl=sum(len(c.tokens) for c in chunks) / len(chunks),
    )
    bm25 = BM25Retriever()

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    hits_off_speed = bm25.search("Top speed?", corpus, {"d1"})
    hits_off_power = bm25.search("Power consumption of Kora-7?", corpus, {"d1"})
    assert hits_off_speed == []
    assert len(hits_off_power) == 1

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    hits_on_speed = bm25.search("Top speed?", corpus, {"d1"})
    hits_on_power = bm25.search("Power consumption of Kora-7?", corpus, {"d1"})
    assert len(hits_on_speed) == 1 and hits_on_speed[0].chunk_id == "c2"
    assert hits_on_power[0].raw_score > hits_off_power[0].raw_score
    assert any(sig.startswith("~") for sig in hits_on_power[0].matched_signals)


def test_head1_head7a_two_tier_vector_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    from webapp.hybrid_retrieval import reranker as reranker_mod

    class _StubHead7A:
        def __init__(self) -> None:
            self.last_batch_len = 0

        def score_maxsim_batch(self, query: str, passages: Sequence[str]) -> List[Dict[str, Any]]:
            self.last_batch_len = len(passages)
            out: List[Dict[str, Any]] = []
            for p in passages:
                if "GOLD_PARAPHRASE" in p:
                    out.append({"maxsim": 0.42, "min_salient_sim": 0.22, "low_match_frac": 0.15})
                else:
                    out.append({"maxsim": 0.12, "min_salient_sim": 0.04, "low_match_frac": 0.70})
            return out

    def _build_candidates() -> List[FusedCandidate]:
        cands: List[FusedCandidate] = []
        for i in range(16):
            ch = _FakeChunk(f"lex_{i}", "d1", "doc.md", "Sec", f"Lexical candidate number {i}.")
            cands.append(
                FusedCandidate(
                    chunk_id=ch.chunk_id,
                    chunk=ch,
                    rrf_score=0.020 - i * 0.0004,
                    final_score=0.020 - i * 0.0004,
                    channel_scores={"bm25": 3.0},
                )
            )
        ch_good = _FakeChunk("vec_good", "d1", "doc.md", "Sec", "GOLD_PARAPHRASE semantic match.")
        ch_bad = _FakeChunk("vec_bad", "d1", "doc.md", "Sec", "Weak distractor vector match.")
        cands.append(
            FusedCandidate(
                chunk_id="vec_good",
                chunk=ch_good,
                rrf_score=0.0045,
                final_score=0.0045,
                channel_scores={"vector": 0.27},
            )
        )
        cands.append(
            FusedCandidate(
                chunk_id="vec_bad",
                chunk=ch_bad,
                rrf_score=0.0044,
                final_score=0.0044,
                channel_scores={"vector": 0.25},
            )
        )
        return cands

    stub = _StubHead7A()
    monkeypatch.setattr(reranker_mod, "_get_head7_runtime", lambda: stub)

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    cands_on = _build_candidates()
    HybridReranker._apply_head7_maxsim_rerank("semantic paraphrase query", cands_on, top_n=16)
    by_id_on = {c.chunk_id: c for c in cands_on}
    assert stub.last_batch_len == 18
    assert "h7_vec_recover" in by_id_on["vec_good"].matched_signals
    assert "h7_vec_recover" not in by_id_on["vec_bad"].matched_signals
    assert by_id_on["vec_good"].final_score > by_id_on["vec_bad"].final_score * 1.5

    # Monotonic recovery: penalized vector-only inside top_n ALSO recovers when Head 1+7A agree
    cands_mono = _build_candidates()
    ch_in_top = _FakeChunk("vec_top", "d1", "doc.md", "Sec", "GOLD_PARAPHRASE inside top pool.")
    cands_mono[10] = FusedCandidate(
        chunk_id="vec_top",
        chunk=ch_in_top,
        rrf_score=0.0048,
        final_score=0.0048,
        channel_scores={"vector": 0.28},
    )
    HybridReranker._apply_head7_maxsim_rerank("semantic paraphrase query", cands_mono, top_n=16)
    by_id_mono = {c.chunk_id: c for c in cands_mono}
    assert "h7_vec_recover" in by_id_mono["vec_top"].matched_signals
    assert by_id_mono["vec_top"].final_score >= by_id_mono["vec_good"].final_score

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    cands_off = _build_candidates()
    HybridReranker._apply_head7_maxsim_rerank("semantic paraphrase query", cands_off, top_n=16)
    by_id_off = {c.chunk_id: c for c in cands_off}
    assert stub.last_batch_len == 16
    assert "h7_vec_recover" not in by_id_off["vec_good"].matched_signals


def test_head7b_head3v4_6signal_consensus_rescue_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from webapp import evidence_verifier as ev_mod

    monkeypatch.setenv("USE_HEAD3_RERANK_REFUSAL", "0")
    monkeypatch.setenv("USE_HEAD7_TOKEN_INTERACTION", "1")
    monkeypatch.setenv("USE_HEAD3_V4", "1")

    class _StubHead7B:
        def __init__(self, row: Dict[str, Any]) -> None:
            self._row = row

        def verify_and_extract_batch(self, query: str, passages: Sequence[str], **kwargs: Any) -> List[Dict[str, Any]]:
            return [dict(self._row) for _ in passages]

    strong_row = {
        "maxsim": 0.34,
        "min_salient_sim": 0.14,
        "sufficiency": {
            "p_relevant": 0.82,
            "p_entity": 0.78,
            "p_attribute": 0.74,
            "p_compatible": 0.88,
            "p_answerable": 0.62,
            "p_bridge": 0.10,
        },
    }
    monkeypatch.setattr(ev_mod, "_get_head7_runtime", lambda: _StubHead7B(strong_row))

    ch = _FakeChunk(
        "c_para",
        "d1",
        "thermal.md",
        "Acoustics",
        "Thermal circulation operates silently in idle mode via magnetic bearings.",
    )
    q_para = "How does the cooling loop stay quiet during standby?"

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    ver_off = EvidenceVerifier.verify(q_para, [(ch, 1.0)], allowed_doc_ids={"d1"})
    assert ver_off.should_answer is False

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    ver_on = EvidenceVerifier.verify(q_para, [(ch, 1.0)], allowed_doc_ids={"d1"})
    assert ver_on.should_answer is True
    assert "[sem_recovery_h7_h3v4" in ver_on.assessments[0].reason
    cit = _to_citation(ch, ver_on.assessments[0])
    assert OutOfScopeGuard.should_refuse(q_para, [cit]) is False

    # Guard 1: Weak p_attribute blocks consensus rescue
    weak_attr = {
        "maxsim": 0.34,
        "min_salient_sim": 0.14,
        "sufficiency": {**strong_row["sufficiency"], "p_attribute": 0.20},
    }
    monkeypatch.setattr(ev_mod, "_get_head7_runtime", lambda: _StubHead7B(weak_attr))
    assert EvidenceVerifier.verify(q_para, [(ch, 1.0)], allowed_doc_ids={"d1"}).should_answer is False

    # Guard 2: rigid_code_mismatch blocks rescue even with high neural scores
    monkeypatch.setattr(ev_mod, "_get_head7_runtime", lambda: _StubHead7B(strong_row))
    ch_a1 = _FakeChunk("c_a1", "d1", "spec.md", "Spec", "Unit Alpha-1 operates quietly via magnetic bearings.")
    assert EvidenceVerifier.verify("How does Alpha-2 stay quiet?", [(ch_a1, 1.0)], allowed_doc_ids={"d1"}).should_answer is False

    # Guard 3: numeric query without numbers in passage blocks rescue
    assert EvidenceVerifier.verify(
        "How many watts does the cooling loop draw?",
        [(ch, 1.0)],
        allowed_doc_ids={"d1"},
    ).should_answer is False


def test_adversarial_counterexamples_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_real_neural_heads(monkeypatch)
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")

    ch_kora7 = _FakeChunk(
        "c1",
        "d1",
        "kora_2025.md",
        "Thông số",
        "Thiết bị Kora-7 bản 2025 có công suất 45 W và tỷ lệ lỗi 2%.",
    )

    # 1. Sibling rigid code, unseen version tag, and unseen year
    assert EvidenceVerifier.verify(
        "Mức tiêu thụ điện của Kora-8 là bao nhiêu?", [(ch_kora7, 1.0)], allowed_doc_ids={"d1"}
    ).should_answer is False
    fg = FactGraphIndex.build_from_chunks([ch_kora7])
    assert fg.audit_query_grounding("Thông số của Kora-7 phiên bản v5.4 là gì?").ok is False
    assert fg.audit_query_grounding("Công suất bản 2029 của Kora-7 là bao nhiêu?").ok is False

    # 2. Incompatible physical/economic dimensions (monetary cost, warranty, energy vs power, accuracy vs error rate)
    assert fg.audit_query_grounding("Giá bán của Kora-7 là bao nhiêu?").ok is False
    assert fg.audit_query_grounding("Thời hạn bảo hành của Kora-7 là bao lâu?").ok is False
    assert compute_concept_bridge_hits(
        "Dung lượng pin của Kora-7 là bao nhiêu?",
        ch_kora7.text,
        {"dung", "luong", "pin", "kora", "7"},
        set(ch_kora7.tokens),
    ) == (set(), [])
    assert compute_concept_bridge_hits(
        "Độ chính xác của Kora-7 là bao nhiêu?",
        ch_kora7.text,
        {"chinh", "xac", "kora", "7"},
        set(ch_kora7.tokens),
    ) == (set(), [])

    # 3. Unrelated topic sharing a stray syllable ("sao" in "sao Hỏa" vs "Sao-Việt")
    ch_train = _FakeChunk("c_tr", "d2", "train.md", "Vận tốc", "Đoàn tàu Sao-Việt S1 có vận tốc tối đa 160 km/h.")
    assert EvidenceVerifier.verify(
        "Tốc độ mạng 5G ở sao Hỏa là bao nhiêu?", [(ch_train, 1.0)], allowed_doc_ids={"d2"}
    ).should_answer is False

    # 4. Vietnamese homograph traps ("tần số" != "tấn", "thiết bị cảm biến" != "bị cấm", "bán" != "bản")
    ch_freq = _FakeChunk("c_fr", "d3", "radio.md", "Tần số", "Kora-7 dùng thiết bị cảm biến quang học hoạt động ở tần số 50 Hz.")
    assert compute_concept_bridge_hits(
        "Khối lượng của Kora-7 là bao nhiêu?",
        ch_freq.text,
        {"khoi", "luong", "kora", "7"},
        set(ch_freq.tokens),
    ) == (set(), [])
    assert EvidenceVerifier.verify(
        "Khối lượng của Kora-7 là bao nhiêu?", [(ch_freq, 1.0)], allowed_doc_ids={"d3"}
    ).should_answer is False
    assert compute_concept_bridge_hits(
        "Is Kora-7 prohibited from running outdoors?",
        ch_freq.text,
        {"prohibited", "running", "outdoors", "kora", "7"},
        set(ch_freq.tokens),
    ) == (set(), [])

    # 5. Dimension isolation ("dung lượng RAM" != battery energy capacity, "chu kỳ kiểm định" != battery cycles)
    ch_batt = _FakeChunk("c_bt", "d3b", "batt.md", "Battery", "Nova-1 has battery capacity 50 kWh and 4,000 full cycles.")
    assert compute_concept_bridge_hits(
        "Dung lượng RAM của Nova-1 là bao nhiêu?",
        ch_batt.text,
        {"dung", "luong", "ram", "nova", "1"},
        set(ch_batt.tokens),
    ) == (set(), [])
    assert compute_concept_bridge_hits(
        "Chu kỳ kiểm định của Nova-1 là bao lâu?",
        ch_batt.text,
        {"chu", "ky", "kiem", "dinh", "nova", "1"},
        set(ch_batt.tokens),
    ) == (set(), [])

    ch_sales = _FakeChunk("c_sa", "d4", "sales.md", "Kinh doanh", "Báo cáo bán hàng năm 2026 ghi nhận công suất kho 45 W.")
    assert compute_concept_bridge_hits(
        "Mức tiêu thụ điện bản 2026 là bao nhiêu?",
        ch_sales.text,
        {"muc", "tieu", "thu", "dien", "ban", "2026"},
        set(ch_sales.tokens),
    ) == (set(), [])

    # 6. Noise / SQL injection & strict 2-word accented definition guard remain intact
    dummy_cit = {
        "doc_id": "d5",
        "doc_name": "doc.md",
        "section": "Chất lượng",
        "section_path": "Chất lượng",
        "text": "Tài liệu trình bày chất lượng linh kiện điện tử công nghiệp.",
        "evidence_label": "direct_answer",
        "evidence_score": 0.60,
        "evidence_reason": "",
    }
    assert OutOfScopeGuard.should_refuse("' OR '1'='1", [dummy_cit]) is True
    assert OutOfScopeGuard.should_refuse("khái niệm lượng tử", [dummy_cit]) is True


def test_negation_and_polarity_preserved_with_synonym(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_real_neural_heads(monkeypatch)
    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")

    ch = _FakeChunk(
        "c_neg",
        "d1",
        "edge.md",
        "Chế độ hoạt động",
        "Thiết bị Kora-7 không hỗ trợ chế độ ngoại tuyến.",
    )
    query = "Kora-7 có hỗ trợ offline không?"

    ver = EvidenceVerifier.verify(query, [(ch, 1.0)], allowed_doc_ids={"d1"})
    assert ver.should_answer is True
    cit = _to_citation(ch, ver.assessments[0])
    assert OutOfScopeGuard.should_refuse(query, [cit]) is False

    plan = plan_query(query)
    assert plan.answer_type == "binary"
    pool = build_sentence_evidence_pool(query, [cit])
    chain, missing = select_evidence_chain(plan, pool)
    assert missing == []
    cv = verify_and_execute_claims(plan, chain, pool, head6_rt=None, head7_rt=None, use_relation_executor=True)
    assert cv.handled is True
    assert cv.verdict == "NO"


def test_sentence_pool_head7_maxsim_rerank_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    class _CountingHead7:
        def __init__(self) -> None:
            self.calls = 0

        def score_maxsim_batch(self, query: str, passages: Sequence[str]) -> List[Dict[str, Any]]:
            self.calls += 1
            return [
                {"maxsim": 0.78 if "magnetic bearings" in p else 0.08}
                for p in passages
            ]

    cit = {
        "index": 1,
        "doc_id": "d1",
        "doc_name": "thermal.md",
        "chunk_id": "c1",
        "section": "Acoustics",
        "text": (
            "General housing dimensions follow standard industrial rack specifications. "
            "Thermal circulation operates silently in idle mode via magnetic bearings."
        ),
    }
    q_low_lex = "How does the cooling loop stay quiet during standby?"
    q_high_lex = "How do magnetic bearings keep thermal circulation operating silently?"

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    h7_on = _CountingHead7()
    pool_on = build_sentence_evidence_pool(q_low_lex, [cit], head7_rt=h7_on)
    assert h7_on.calls == 1
    assert "magnetic bearings" in pool_on[0].text

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "0")
    h7_off = _CountingHead7()
    build_sentence_evidence_pool(q_low_lex, [cit], head7_rt=h7_off)
    assert h7_off.calls == 0

    monkeypatch.setenv("USE_SEMANTIC_RECOVERY", "1")
    h7_high = _CountingHead7()
    build_sentence_evidence_pool(q_high_lex, [cit], head7_rt=h7_high)
    assert h7_high.calls == 0
